use crate::cache::{nudge_router_logits, select_top_k, ExpertCache, ExpertKey};
use crate::gguf::GgufModel;
use crate::moe_compute::OxfLiveMoeBackend;
use crate::profile::CoActivationProfiler;
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::ffi::CString;
use std::io::{self, Write};
use std::os::raw::{c_char, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicI32, Ordering};

/// Callbacks exposed by the C++ bridge.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct OxideMoeCallbacks {
    pub user_data: *mut c_void,
    pub on_probs: Option<extern "C" fn(*mut c_void, i32, *const f32, i32, i32)>,
    pub on_topk: Option<extern "C" fn(*mut c_void, i32, *mut i32, i32, i32) -> bool>,
    /// Called once per host-resident routed expert weight tensor.
    /// `kind`: 0 = gate, 1 = up, 2 = down.
    pub on_expert_tensor:
        Option<extern "C" fn(*mut c_void, i32, i32, *mut c_void, u64, u64)>,
    pub on_external_moe: Option<
        extern "C" fn(
            i32,
            *const f32,
            *const i32,
            *const f32,
            *mut f32,
            i32,
            i32,
            i32,
            *mut c_void,
        ),
    >,
    pub on_external_moe_cuda: Option<
        extern "C" fn(
            i32,
            *const f32,
            *const i32,
            *const f32,
            *mut f32,
            *mut c_void,
            i32,
            i32,
            i32,
            i32,
            *mut c_void,
        ) -> i32,
    >,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct OxideGenStats {
    pub n_prompt: i32,
    pub n_gen: i32,
    pub pp_ms: f64,
    pub tg_ms: f64,
    pub mtp_drafted: i32,
    pub mtp_accepted: i32,
    pub mtp_rounds: i32,
    pub mtp_ms: f64,
    pub verify_ms: f64,
    pub n_cached: i32,
}

#[repr(C)]
pub struct OxideEngine {
    _private: [u8; 0],
}

extern "C" {
    fn oxide_engine_create(
        model_path: *const c_char,
        cpu_moe_regex: *const c_char,
        n_gpu_layers: i32,
        n_ctx: i32,
        n_threads: i32,
        use_mmap: bool,
        defer_experts: bool,
        external_moe_first_layer: i32,
        mtp_drafts: i32,
        cbs: OxideMoeCallbacks,
        lora_path: *const c_char,
        kv_type: *const c_char,
    ) -> *mut OxideEngine;

    fn oxide_engine_generate(
        eng: *mut OxideEngine,
        prompt: *const c_char,
        max_tokens: i32,
        on_piece: Option<extern "C" fn(*mut c_void, *const c_char, i32)>,
        ud: *mut c_void,
        stats: *mut OxideGenStats,
    ) -> i32;

    fn oxide_engine_generate_sampled(
        eng: *mut OxideEngine,
        prompt: *const c_char,
        max_tokens: i32,
        temperature: f32,
        top_p: f32,
        top_k: i32,
        repeat_penalty: f32,
        seed: i64,
        cancel_flag: *const AtomicI32,
        on_piece: Option<extern "C" fn(*mut c_void, *const c_char, i32)>,
        ud: *mut c_void,
        stats: *mut OxideGenStats,
    ) -> i32;

    fn oxide_engine_set_prompt_lookup(eng: *mut OxideEngine, max_drafts: i32);

    fn oxide_engine_load_draft_model(
        eng: *mut OxideEngine,
        draft_path: *const c_char,
        draft_max: i32,
        n_ctx: i32,
        n_threads: i32,
        n_gpu_layers: i32,
        kv_type: i32,
    ) -> i32;

    fn oxide_engine_cached_tokens(eng: *const OxideEngine) -> i32;

    fn oxide_engine_save_session(eng: *mut OxideEngine, path: *const c_char) -> i64;

    fn oxide_engine_load_session(
        eng: *mut OxideEngine,
        path: *const c_char,
        out_tokens: *mut i32,
    ) -> i64;

    fn oxide_engine_tokenize(
        eng: *mut OxideEngine,
        text: *const c_char,
        add_bos: bool,
        out: *mut i32,
        cap: i32,
    ) -> i32;

    fn oxide_engine_eval_logits(
        eng: *mut OxideEngine,
        tokens: *const i32,
        n_tokens: i32,
        batch: i32,
        on_logits: Option<extern "C" fn(*mut c_void, i32, *const f32, i32) -> bool>,
        ud: *mut c_void,
        out_ms: *mut f64,
    ) -> i32;

    #[cfg(test)]
    fn oxide_prompt_lookup_draft(
        history: *const i32,
        len: i32,
        max_draft: i32,
        out_drafts: *mut i32,
    ) -> i32;

    fn oxide_engine_destroy(eng: *mut OxideEngine);
}

/// Owns the raw C++ engine pointer until `LoadedEngine` is fully constructed.
/// Any `?` error between `oxide_engine_create` and the final `Ok` destroys the
/// engine exactly once instead of leaking its VRAM/model allocations.
struct EngineCreationGuard {
    ptr: *mut OxideEngine,
}

impl EngineCreationGuard {
    fn new(ptr: *mut OxideEngine) -> Self {
        Self { ptr }
    }

    fn into_raw(self) -> *mut OxideEngine {
        let ptr = self.ptr;
        std::mem::forget(self);
        ptr
    }
}

impl Drop for EngineCreationGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { oxide_engine_destroy(self.ptr) };
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct MoeStats {
    pub total_routes: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub evictions: u64,
    pub experts_changed_by_nudge: u64,
    pub total_expert_slots: u64,
    pub miss_bytes: u64,
    pub madvise_evictions: u64,
    pub madvise_prefetches: u64,
}

/// Address and layout of one host-mapped routed expert weight tensor.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExpertTensor {
    pub base: usize,
    pub stride: usize,
    pub total: usize,
}

pub struct LiveMoeController {
    pub cache: ExpertCache,
    pub first_cpu_layer: u32,
    pub beta: f32,
    pub expert_bytes: Vec<usize>,
    pub fallback_expert_bytes: usize,
    pub last_probs: Vec<f32>,
    pub last_probs_layer: i32,
    pub stats: MoeStats,
    pub expert_tensors: HashMap<(u32, u8), ExpertTensor>,
    pub last_token_experts: HashMap<u32, Vec<u32>>,
    pub profiler: CoActivationProfiler,
    pub madvise_evict: bool,
    pub prefetch: bool,
    pub profile: bool,
    pub oxf_backend: Option<OxfLiveMoeBackend>,
    nudged: Vec<f32>,
}

impl LiveMoeController {
    pub fn new(
        expert_bytes: Vec<usize>,
        cache_bytes: usize,
        first_cpu_layer: u32,
        beta: f32,
    ) -> Self {
        let mut sum = 0usize;
        let mut count = 0usize;
        for &bytes in &expert_bytes {
            if bytes > 0 {
                sum = sum.saturating_add(bytes);
                count += 1;
            }
        }
        let fallback_expert_bytes = if count > 0 {
            (sum / count).max(1)
        } else {
            1
        };

        Self {
            cache: ExpertCache::new(cache_bytes),
            first_cpu_layer,
            beta,
            expert_bytes,
            fallback_expert_bytes,
            last_probs: Vec::new(),
            last_probs_layer: -1,
            stats: MoeStats::default(),
            expert_tensors: HashMap::new(),
            last_token_experts: HashMap::new(),
            profiler: CoActivationProfiler::new(),
            madvise_evict: false,
            prefetch: false,
            profile: false,
            oxf_backend: None,
            nudged: Vec::new(),
        }
    }

    /// Register the host mmap layout of a routed expert weight tensor.
    pub fn register_expert_tensor(
        &mut self,
        layer: u32,
        kind: u8,
        base: usize,
        stride: usize,
        total: usize,
    ) {
        if kind > 2 || base == 0 || stride == 0 || total == 0 {
            return;
        }
        self.expert_tensors.insert(
            (layer, kind),
            ExpertTensor {
                base,
                stride,
                total,
            },
        );
    }

    /// Apply an `madvise` hint to the page-aligned range of one expert in all
    /// registered tensors of `layer`.
    ///
    /// Returns `true` if at least one `madvise` call was issued. The range is
    /// clamped to the registered tensor's total byte size; callers only use
    /// this for host mmap-backed expert tensors.
    pub fn madvise_expert(&self, layer: u32, expert: u32, advice: i32) -> bool {
        let page = page_size();
        if page == 0 {
            return false;
        }
        let mask = page - 1;
        let mut issued = false;
        for kind in 0..3u8 {
            let Some(tensor) = self.expert_tensors.get(&(layer, kind)) else {
                continue;
            };
            if tensor.base == 0 || tensor.stride == 0 || tensor.total == 0 {
                continue;
            }
            let offset = (expert as usize).saturating_mul(tensor.stride);
            if offset >= tensor.total {
                continue;
            }
            let len = tensor.stride.min(tensor.total - offset);
            let start = tensor.base.saturating_add(offset);
            let end = start.saturating_add(len);
            let addr_down = start & !mask;
            let end_up = (end.saturating_add(mask)) & !mask;
            let range_len = end_up.saturating_sub(addr_down);
            if range_len == 0 {
                continue;
            }
            let rc = unsafe { libc::madvise(addr_down as *mut c_void, range_len, advice) };
            if rc == 0 {
                issued = true;
            }
        }
        issued
    }

    pub fn from_model(
        model: &GgufModel,
        cache_mb: usize,
        first_cpu_layer: u32,
        beta: f32,
    ) -> Self {
        let total_layers = model.info.block_count;
        let expert_bytes: Vec<usize> = (0..total_layers)
            .map(|layer| {
                model
                    .experts
                    .expert_slices(layer, 0)
                    .map(|s| s.total_len() as usize)
                    .unwrap_or(0)
            })
            .collect();
        Self::new(
            expert_bytes,
            cache_mb.saturating_mul(1024 * 1024),
            first_cpu_layer,
            beta,
        )
    }

    pub fn handle_probs(
        &mut self,
        layer: i32,
        probs: &[f32],
        n_expert: usize,
        n_tokens: usize,
    ) {
        if n_tokens != 1 || self.beta <= 0.0 || layer < 0 {
            return;
        }
        if (layer as u32) < self.first_cpu_layer {
            return;
        }
        if n_expert == 0 || probs.len() < n_expert {
            return;
        }
        self.last_probs.clear();
        self.last_probs.extend_from_slice(&probs[..n_expert]);
        self.last_probs_layer = layer;
    }

    pub fn handle_topk(&mut self, layer: i32, ids: &mut [i32], n_used: usize) -> bool {
        if layer < 0 || n_used == 0 || ids.len() < n_used {
            return false;
        }
        let layer_u = layer as u32;
        if layer_u < self.first_cpu_layer {
            return false;
        }

        self.stats.total_routes += 1;
        self.stats.total_expert_slots += n_used as u64;

        let mut changed = 0u64;
        if self.beta > 0.0 && self.last_probs_layer == layer && !self.last_probs.is_empty() {
            let n_expert = self.last_probs.len();
            self.nudged.clear();
            self.nudged.extend_from_slice(&self.last_probs);
            if let Some(ref oxf) = self.oxf_backend {
                for (expert, logit) in self.nudged.iter_mut().enumerate() {
                    let key = ExpertKey {
                        layer: layer_u,
                        expert: expert as u32,
                    };
                    let bonus = oxf.nudge_bonus(&key, self.beta);
                    if bonus > 0.0 {
                        *logit += bonus;
                    }
                }
            } else {
                nudge_router_logits(layer_u, &mut self.nudged, &self.cache, self.beta);
            }
            let selected = select_top_k(&self.nudged, n_used);
            if selected.len() == n_used && selected.iter().all(|&e| e < n_expert) {
                let original = &ids[..n_used];
                for &expert in &selected {
                    let expert_id = expert as i32;
                    if !original.contains(&expert_id) {
                        changed += 1;
                    }
                }
                for (slot, &expert) in selected.iter().enumerate() {
                    ids[slot] = expert as i32;
                }
                if changed > 0 {
                    self.stats.experts_changed_by_nudge += changed;
                }
            }
        }

        let fallback = self.fallback_expert_bytes;
        let selected: Vec<u32> = ids[..n_used]
            .iter()
            .filter(|&&id| id >= 0)
            .map(|&id| id as u32)
            .collect();
        for &expert in &selected {
            let key = ExpertKey {
                layer: layer_u,
                expert,
            };
            let size = self
                .expert_bytes
                .get(layer as usize)
                .copied()
                .unwrap_or(0);
            let size = if size == 0 { fallback } else { size };
            let (hit, evicted) = self.cache.touch_with_evicted(key, size);
            if hit {
                self.stats.cache_hits += 1;
            } else {
                self.stats.cache_misses += 1;
                self.stats.miss_bytes = self.stats.miss_bytes.saturating_add(size as u64);
            }
            if self.madvise_evict {
                for ev in &evicted {
                    let _ = self.madvise_expert(ev.layer, ev.expert, libc::MADV_DONTNEED);
                    self.stats.madvise_evictions += 1;
                }
            }
        }
        self.stats.evictions = self.cache.evictions;

        if self.profile {
            self.profiler.record(layer_u, &ids[..n_used]);
        }

        if self.prefetch {
            let next_layer = layer_u.saturating_add(1);
            if let Some(next_experts) = self.last_token_experts.get(&next_layer).cloned() {
                for expert in next_experts {
                    let key = ExpertKey {
                        layer: next_layer,
                        expert,
                    };
                    if self.cache.contains(&key) {
                        continue;
                    }
                    let _ = self.madvise_expert(next_layer, expert, libc::MADV_WILLNEED);
                    self.stats.madvise_prefetches += 1;
                }
            }
        }
        self.last_token_experts.insert(layer_u, selected);

        changed > 0
    }
}

fn page_size() -> usize {
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if size > 0 {
        size as usize
    } else {
        4096
    }
}

extern "C" fn on_probs_cb(
    ud: *mut c_void,
    layer: i32,
    probs: *const f32,
    n_expert: i32,
    n_tokens: i32,
) {
    if ud.is_null() || probs.is_null() || layer < 0 || n_expert <= 0 || n_tokens <= 0 {
        return;
    }
    let ctrl = unsafe { &mut *(ud as *mut LiveMoeController) };
    let len = n_expert as usize * n_tokens as usize;
    let slice = unsafe { std::slice::from_raw_parts(probs, len) };
    ctrl.handle_probs(layer, slice, n_expert as usize, n_tokens as usize);
}

extern "C" fn on_topk_cb(
    ud: *mut c_void,
    layer: i32,
    topk_ids: *mut i32,
    n_used: i32,
    n_tokens: i32,
) -> bool {
    if ud.is_null() || topk_ids.is_null() || layer < 0 || n_used <= 0 || n_tokens != 1 {
        return false;
    }
    let ctrl = unsafe { &mut *(ud as *mut LiveMoeController) };
    let ids = unsafe { std::slice::from_raw_parts_mut(topk_ids, n_used as usize) };
    ctrl.handle_topk(layer, ids, n_used as usize)
}

extern "C" fn on_expert_tensor_cb(
    ud: *mut c_void,
    layer: i32,
    kind: i32,
    base_ptr: *mut c_void,
    stride_bytes: u64,
    total_bytes: u64,
) {
    if ud.is_null()
        || layer < 0
        || !(0..=2).contains(&kind)
        || base_ptr.is_null()
        || stride_bytes == 0
        || total_bytes == 0
    {
        return;
    }
    let ctrl = unsafe { &mut *(ud as *mut LiveMoeController) };
    ctrl.register_expert_tensor(
        layer as u32,
        kind as u8,
        base_ptr as usize,
        stride_bytes as usize,
        total_bytes as usize,
    );
}

extern "C" fn on_piece_cb(_ud: *mut c_void, ptr: *const c_char, len: i32) {
    if ptr.is_null() || len <= 0 {
        return;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, len as usize) };
    let mut out = io::stdout().lock();
    let _ = out.write_all(bytes);
    let _ = out.flush();
}

/// Build a regex matching the routed-expert tensors of the last `cpu_layers`
/// transformer blocks (`blk.(L1|L2|...).ffn_.*_exps.`).
fn gather_selected_weights(ids: &[i32], probs_tok: &[f32], out: &mut Vec<f32>) {
    out.clear();
    for &id in ids {
        let w = if id >= 0 {
            probs_tok.get(id as usize).copied().unwrap_or(0.0)
        } else {
            0.0
        };
        out.push(w);
    }
}

extern "C" fn on_external_moe_cb(
    layer: i32,
    x: *const f32,
    topk_ids: *const i32,
    weights: *const f32,
    out: *mut f32,
    n_embd: i32,
    n_used: i32,
    n_tokens: i32,
    ud: *mut c_void,
) {
    if ud.is_null()
        || x.is_null()
        || topk_ids.is_null()
        || weights.is_null()
        || out.is_null()
        || layer < 0
        || n_embd <= 0
        || n_used <= 0
        || n_tokens <= 0
    {
        return;
    }
    let ctrl = unsafe { &mut *(ud as *mut LiveMoeController) };
    let Some(ref mut backend) = ctrl.oxf_backend else {
        return;
    };
    let h = n_embd as usize;
    let k = n_used as usize;
    let nt = n_tokens as usize;
    let n_expert = backend.oxf.header.expert_count as usize;
    if n_expert == 0 {
        return;
    }
    let beta = ctrl.beta;
    let x_slice = unsafe { std::slice::from_raw_parts(x, h * nt) };
    let ids_slice = unsafe { std::slice::from_raw_parts(topk_ids, k * nt) };
    let probs_slice = unsafe { std::slice::from_raw_parts(weights, n_expert * nt) };
    let out_slice = unsafe { std::slice::from_raw_parts_mut(out, h * nt) };
    if ctrl.profile {
        let mut selected_weights: Vec<f32> = Vec::with_capacity(k);
        for t in 0..nt {
            let ids_tok = &ids_slice[t * k..(t + 1) * k];
            let probs_tok = &probs_slice[t * n_expert..(t + 1) * n_expert];
            gather_selected_weights(ids_tok, probs_tok, &mut selected_weights);
            ctrl.profiler.record_weighted(layer as u32, ids_tok, &selected_weights);
        }
    }
    match backend.forward_layer(
        layer as u32,
        x_slice,
        ids_slice,
        probs_slice,
        out_slice,
        k,
        n_expert,
        nt,
        beta,
    ) {
        Ok((changed, total)) => {
            ctrl.stats.experts_changed_by_nudge += changed;
            ctrl.stats.total_expert_slots += total;
            ctrl.stats.total_routes += 1;
        }
        Err(err) => {
            eprintln!("oxide-flash external MoE error at layer {layer}: {err:#}");
        }
    }
}

extern "C" fn on_external_moe_cuda_cb(
    layer: i32,
    x_dev: *const f32,
    topk_ids_dev: *const i32,
    probs_dev: *const f32,
    out_dev: *mut f32,
    cuda_stream: *mut c_void,
    n_embd: i32,
    n_used: i32,
    n_expert: i32,
    n_tokens: i32,
    ud: *mut c_void,
) -> i32 {
    if ud.is_null()
        || x_dev.is_null()
        || topk_ids_dev.is_null()
        || probs_dev.is_null()
        || out_dev.is_null()
        || layer < 0
        || n_embd <= 0
        || n_used <= 0
        || n_expert <= 0
        || n_tokens <= 0
    {
        return -1;
    }
    let ctrl = unsafe { &mut *(ud as *mut LiveMoeController) };
    let Some(ref mut backend) = ctrl.oxf_backend else {
        return -1;
    };
    let expected_expert = backend.oxf.header.expert_count as usize;
    let out_elems = (n_embd as usize).saturating_mul(n_tokens as usize);
    if expected_expert == 0 || n_expert as usize != expected_expert {
        eprintln!(
            "oxide-flash CUDA external MoE expert_count mismatch at layer {layer}: got {n_expert}, expected {expected_expert}"
        );
        let _ = crate::cuda_moe::cuda_zero_dev(cuda_stream, out_dev, out_elems);
        return -1;
    }
    let beta = ctrl.beta;
    match backend.forward_layer_cuda_direct(
        layer as u32,
        x_dev,
        topk_ids_dev,
        probs_dev,
        out_dev,
        cuda_stream,
        n_used as usize,
        expected_expert,
        n_tokens as usize,
        beta,
    ) {
        Ok((changed, total)) => {
            ctrl.stats.experts_changed_by_nudge += changed;
            ctrl.stats.total_expert_slots += total;
            ctrl.stats.total_routes += 1;
            0
        }
        Err(err) => {
            eprintln!("oxide-flash CUDA external MoE error at layer {layer}: {err:#}");
            let _ = crate::cuda_moe::cuda_zero_dev(cuda_stream, out_dev, out_elems);
            -1
        }
    }
}

pub fn build_cpu_layer_regex(total_layers: u32, cpu_layers: u32) -> String {
    let cpu_layers = cpu_layers.min(total_layers) as usize;
    if cpu_layers == 0 || total_layers == 0 {
        return String::new();
    }
    let first = total_layers as usize - cpu_layers;
    let layers: Vec<String> = (first..total_layers as usize)
        .map(|layer| layer.to_string())
        .collect();
    format!(r"^blk\.({})\.ffn_.*_exps\.", layers.join("|"))
}

#[derive(Debug, Default, Clone, Copy)]
pub struct KernelTelemetry {
    pub vm_rss_kb: u64,
    pub vm_hwm_kb: u64,
    pub read_bytes: u64,
    pub rchar: u64,
}

impl KernelTelemetry {
    /// Read ground-truth Linux kernel accounting for this process.
    pub fn read() -> Self {
        let mut telemetry = Self::default();
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            let (rss_kb, hwm_kb) = parse_proc_status(&status);
            telemetry.vm_rss_kb = rss_kb;
            telemetry.vm_hwm_kb = hwm_kb;
        }
        if let Ok(io) = std::fs::read_to_string("/proc/self/io") {
            let (read_bytes, rchar) = parse_proc_io(&io);
            telemetry.read_bytes = read_bytes;
            telemetry.rchar = rchar;
        }
        telemetry
    }
}

fn first_u64(field: &str) -> u64 {
    field
        .split_whitespace()
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0)
}

pub fn parse_proc_status(status: &str) -> (u64, u64) {
    let mut rss_kb = 0u64;
    let mut hwm_kb = 0u64;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss_kb = first_u64(rest);
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm_kb = first_u64(rest);
        }
    }
    (rss_kb, hwm_kb)
}

pub fn parse_proc_io(io: &str) -> (u64, u64) {
    let mut read_bytes = 0u64;
    let mut rchar = 0u64;
    for line in io.lines() {
        if let Some(rest) = line.strip_prefix("read_bytes:") {
            read_bytes = first_u64(rest);
        } else if let Some(rest) = line.strip_prefix("rchar:") {
            rchar = first_u64(rest);
        }
    }
    (read_bytes, rchar)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramCacheBudget {
    Disabled,
    FixedMb(usize),
    Auto,
}

impl std::str::FromStr for VramCacheBudget {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            Ok(Self::Auto)
        } else {
            let mb: usize = trimmed
                .parse()
                .map_err(|_| format!("invalid --vram-cache-mb '{s}': expected integer MiB or 'auto'"))?;
            if mb == 0 {
                Ok(Self::Disabled)
            } else {
                Ok(Self::FixedMb(mb))
            }
        }
    }
}

impl std::fmt::Display for VramCacheBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Disabled => write!(f, "0"),
            Self::FixedMb(mb) => write!(f, "{mb}"),
            Self::Auto => write!(f, "auto"),
        }
    }
}

pub struct InferenceParams {
    pub prompt: String,
    pub max_tokens: i32,
    pub cpu_layers: u32,
    pub cache_mb: usize,
    pub beta: f32,
    pub beta_rel: f32,
    pub threads: i32,
    pub n_ctx: i32,
    pub ssd_stream: bool,
    pub madvise_evict: bool,
    pub prefetch: bool,
    pub profile: bool,
    pub save_profile: Option<PathBuf>,
    pub oxf: Option<PathBuf>,
    pub drop_miss_weight: f32,
    pub vram_cache_mb: VramCacheBudget,
    pub prewarm_profile: Option<PathBuf>,
    pub mtp_drafts: i32,
    pub prompt_lookup: i32,
    pub draft_model: Option<PathBuf>,
    pub draft_max: i32,
    pub lora: Option<PathBuf>,
    pub kv_type: String,
    pub load_session: Option<PathBuf>,
    pub save_session: Option<PathBuf>,
}

/// Engine-construction parameters shared by `run` and `serve`.
#[derive(Debug, Clone)]
pub struct RunParams {
    pub cpu_layers: u32,
    pub cache_mb: usize,
    pub beta: f32,
    pub beta_rel: f32,
    pub threads: i32,
    pub n_ctx: i32,
    pub ssd_stream: bool,
    pub madvise_evict: bool,
    pub prefetch: bool,
    pub profile: bool,
    pub save_profile: Option<PathBuf>,
    pub oxf: Option<PathBuf>,
    pub drop_miss_weight: f32,
    pub vram_cache_mb: VramCacheBudget,
    pub prewarm_profile: Option<PathBuf>,
    pub mtp_drafts: i32,
    pub prompt_lookup: i32,
    pub draft_model: Option<PathBuf>,
    pub draft_max: i32,
    pub lora: Option<PathBuf>,
    pub kv_type: String,
}

impl RunParams {
    pub fn from_inference(params: &InferenceParams) -> Self {
        Self {
            cpu_layers: params.cpu_layers,
            cache_mb: params.cache_mb,
            beta: params.beta,
            beta_rel: params.beta_rel,
            threads: params.threads,
            n_ctx: params.n_ctx,
            ssd_stream: params.ssd_stream,
            madvise_evict: params.madvise_evict,
            prefetch: params.prefetch,
            profile: params.profile,
            save_profile: params.save_profile.clone(),
            oxf: params.oxf.clone(),
            drop_miss_weight: params.drop_miss_weight,
            vram_cache_mb: params.vram_cache_mb,
            prewarm_profile: params.prewarm_profile.clone(),
            mtp_drafts: params.mtp_drafts,
            prompt_lookup: params.prompt_lookup,
            draft_model: params.draft_model.clone(),
            draft_max: params.draft_max,
            lora: params.lora.clone(),
            kv_type: params.kv_type.clone(),
        }
    }
}

/// Streaming UTF-8 decoder that retains incomplete trailing sequences between
/// token pieces so multi-byte characters are never split across callbacks.
#[derive(Default)]
pub struct Utf8StreamBuffer {
    pending: Vec<u8>,
}

impl Utf8StreamBuffer {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// Append raw bytes and return every complete, valid UTF-8 string available.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<String> {
        self.pending.extend_from_slice(bytes);
        let mut out = Vec::new();
        loop {
            let err_info = match std::str::from_utf8(&self.pending) {
                Ok(_) => None,
                Err(err) => Some((err.valid_up_to(), err.error_len())),
            };
            match err_info {
                None => {
                    if !self.pending.is_empty() {
                        let valid = std::str::from_utf8(&self.pending)
                            .expect("validated UTF-8 buffer");
                        out.push(valid.to_string());
                        self.pending.clear();
                    }
                    break;
                }
                Some((valid_len, error_len)) => {
                    if valid_len > 0 {
                        let valid = std::str::from_utf8(&self.pending[..valid_len])
                            .expect("validated UTF-8 prefix");
                        out.push(valid.to_string());
                    }
                    let consumed = match error_len {
                        Some(invalid_len) => {
                            let end = valid_len + invalid_len;
                            let lossy = String::from_utf8_lossy(&self.pending[valid_len..end])
                                .into_owned();
                            out.push(lossy);
                            end
                        }
                        None => valid_len,
                    };
                    if consumed > 0 {
                        self.pending.drain(..consumed);
                    }
                    if error_len.is_none() {
                        break;
                    }
                }
            }
        }
        out
    }

    /// Flush any trailing incomplete bytes lossily.
    pub fn finish(&mut self) -> Option<String> {
        if self.pending.is_empty() {
            return None;
        }
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        Some(out)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StreamGenReport {
    pub n_prompt: i32,
    pub n_cached: i32,
    pub n_gen: i32,
    pub pp_ms: f64,
    pub tg_ms: f64,
    pub vram_hit_pct: f64,
    #[allow(dead_code)]
    pub ram_hit_pct: f64,
    pub io_ms: f64,
    pub io_service_ms: f64,
    pub io_overlap_ms: f64,
    pub rss_mib: f64,
}

#[allow(dead_code)]
pub type GenerationStats = StreamGenReport;

struct ChunkState<'a, F: FnMut(&str) -> bool> {
    utf8: Utf8StreamBuffer,
    on_chunk: &'a mut F,
    cancel_flag: &'a AtomicI32,
    failed: bool,
}

extern "C" fn on_chunk_trampoline<F: FnMut(&str) -> bool>(
    ud: *mut c_void,
    ptr: *const c_char,
    len: i32,
) {
    if ud.is_null() || ptr.is_null() || len <= 0 {
        return;
    }
    let state = unsafe { &mut *(ud as *mut ChunkState<'_, F>) };
    if state.failed {
        return;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, len as usize) };
    for piece in state.utf8.push(bytes) {
        if !(state.on_chunk)(&piece) {
            state.failed = true;
            state.cancel_flag.store(1, Ordering::Relaxed);
            break;
        }
    }
}

struct LogitsState<'a, F: FnMut(usize, &[f32]) -> bool> {
    on_logits: &'a mut F,
    failed: bool,
}

extern "C" fn on_logits_trampoline<F: FnMut(usize, &[f32]) -> bool>(
    ud: *mut c_void,
    pos: i32,
    logits: *const f32,
    n_vocab: i32,
) -> bool {
    if ud.is_null() || logits.is_null() || pos < 0 || n_vocab < 0 {
        return false;
    }
    let state = unsafe { &mut *(ud as *mut LogitsState<'_, F>) };
    if state.failed {
        return false;
    }
    let slice = unsafe { std::slice::from_raw_parts(logits, n_vocab as usize) };
    let keep = (state.on_logits)(pos as usize, slice);
    if !keep {
        state.failed = true;
    }
    keep
}

/// A persistently loaded model/engine that can serve multiple generations.
pub struct LoadedEngine {
    engine: *mut OxideEngine,
    pub controller: Box<LiveMoeController>,
    pub model_name: String,
    pub model_path: PathBuf,
    pub arch: String,
    pub chat_template: Option<String>,
    pub total_layers: u32,
    pub cpu_layers: u32,
    pub first_cpu_layer: u32,
    pub total_experts: u32,
    pub expert_used_count: u32,
    pub ssd_stream: bool,
    pub madvise_evict: bool,
    pub prefetch: bool,
    pub profile: bool,
    pub direct_io: bool,
    pub cache_mb: usize,
    pub beta: f32,
    pub threads: i32,
    pub n_ctx: i32,
    pub load_telemetry: KernelTelemetry,
    _path_c: CString,
    _regex_c: CString,
    _lora_c: Option<CString>,
}

// Safety: generation is serialized by the caller (e.g. a Mutex), and the
// boxed controller address stays stable for the lifetime of the wrapper.
unsafe impl Send for LoadedEngine {}

impl LoadedEngine {
    pub fn load(path: &Path, params: &RunParams) -> Result<Self> {
        let model = crate::gguf::load(path)
            .with_context(|| format!("failed to load {}", path.display()))?;
        let total_layers = model.info.block_count;
        if total_layers == 0 {
            bail!("model has block_count == 0");
        }
        if model.info.expert_count == 0 {
            bail!("model has no MoE experts (expert_count is 0)");
        }

        let model_name = model
            .metadata
            .get("general.name")
            .and_then(|value| value.as_str_for_display())
            .filter(|name| !name.is_empty())
            .map(|name| name.to_string())
            .unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("oxide-flash")
                    .to_string()
            });
        let arch = model.info.arch.clone();
        let chat_template = match model.metadata.get("tokenizer.chat_template") {
            Some(crate::gguf::MetaValue::String(s)) if !s.is_empty() => Some(s.clone()),
            _ => None,
        };
        let total_experts = model.info.expert_count;
        let expert_used_count = model.info.expert_used_count;

        let mut oxf_backend = if let Some(ref oxf_path) = params.oxf {
            let mut backend = OxfLiveMoeBackend::open(
                &model,
                oxf_path,
                params.cache_mb,
                params.threads.max(1) as usize,
                params.drop_miss_weight,
                0,
            )
            .with_context(|| format!("failed to open .oxf backend {}", oxf_path.display()))?;
            backend.beta_rel = params.beta_rel;
            Some(backend)
        } else {
            None
        };

        let (cpu_layers, first_cpu_layer, external_moe_first_layer, cpu_regex) =
            if let Some(ref backend) = oxf_backend {
                let first = backend.first_layer();
                let count = backend.oxf.header.num_layers;
                (count, first, first as i32, String::new())
            } else {
                let count = params.cpu_layers.min(total_layers);
                let first = total_layers - count;
                (count, first, -1, build_cpu_layer_regex(total_layers, count))
            };
        let ssd_stream = params.ssd_stream && oxf_backend.is_none();
        let madvise_evict = params.madvise_evict && ssd_stream;
        let prefetch = params.prefetch && ssd_stream;
        let profile = params.profile || params.save_profile.is_some();
        if (params.madvise_evict || params.prefetch) && !ssd_stream && oxf_backend.is_none() {
            eprintln!(
                "warning: --madvise-evict/--prefetch require --ssd-stream (host mmap expert tensors); ignoring"
            );
        }
        let direct_io = oxf_backend.as_ref().map(|b| b.direct_io()).unwrap_or(false);

        let path_c = CString::new(path.as_os_str().as_bytes())
            .with_context(|| format!("model path contains NUL: {}", path.display()))?;
        let regex_c = CString::new(cpu_regex.as_str()).context("cpu layer regex contains NUL")?;
        let lora_c = match params.lora {
            Some(ref lora_path) => Some(
                CString::new(lora_path.as_os_str().as_bytes()).with_context(|| {
                    format!("lora path contains NUL: {}", lora_path.display())
                })?,
            ),
            None => None,
        };

        let mut controller = Box::new(LiveMoeController::from_model(
            &model,
            params.cache_mb,
            first_cpu_layer,
            params.beta,
        ));
        controller.madvise_evict = madvise_evict;
        controller.prefetch = prefetch;
        controller.profile = profile;
        controller.oxf_backend = oxf_backend.take();
        controller.profiler.set_total_experts(total_experts);
        let has_oxf = controller.oxf_backend.is_some();
        let use_cuda_direct = has_oxf
            && !profile
            && params.vram_cache_mb != VramCacheBudget::Disabled
            && crate::cuda_moe::cuda_free_vram_bytes() > 0
            && std::env::var_os("OXIDE_DISABLE_CUDA_DIRECT").is_none();
        let user_data = (&mut *controller as *mut LiveMoeController).cast::<c_void>();
        let cbs = OxideMoeCallbacks {
            user_data,
            on_probs: Some(on_probs_cb),
            on_topk: Some(on_topk_cb),
            on_expert_tensor: if has_oxf {
                None
            } else {
                Some(on_expert_tensor_cb)
            },
            on_external_moe: if has_oxf {
                Some(on_external_moe_cb)
            } else {
                None
            },
            on_external_moe_cuda: if use_cuda_direct {
                Some(on_external_moe_cuda_cb)
            } else {
                None
            },
        };

        let regex_ptr = if cpu_regex.is_empty() {
            ptr::null()
        } else {
            regex_c.as_ptr()
        };

        let kv_type_c =
            CString::new(params.kv_type.as_str()).context("kv_type contains NUL")?;
        let load_telemetry = KernelTelemetry::read();
        // When all MoE layers use the external pure-Rust backend (with its own
        // `MoeThreadPool` on `params.threads` cores) and CUDA handles all dense
        // attention/DeltaNet layers, GGML CPU only executes `token_embd` lookup
        // and single-threaded `ggml_map_custom3` callbacks. Running GGML CPU with
        // 1 thread avoids 40x/token OpenMP fork/join + barrier spin contention.
        let ggml_threads = if has_oxf
            && external_moe_first_layer == 0
            && cpu_regex.is_empty()
            && crate::cuda_moe::cuda_free_vram_bytes() > 0
        {
            1
        } else {
            params.threads
        };
        let engine = unsafe {
            oxide_engine_create(
                path_c.as_ptr(),
                regex_ptr,
                99,
                params.n_ctx,
                ggml_threads,
                ssd_stream,
                ssd_stream,
                external_moe_first_layer,
                params.mtp_drafts,
                cbs,
                lora_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                kv_type_c.as_ptr(),
            )
        };
        if engine.is_null() {
            bail!("failed to initialize llama engine for {}", path.display());
        }
        let engine_guard = EngineCreationGuard::new(engine);
        if params.prompt_lookup > 0 {
            unsafe {
                oxide_engine_set_prompt_lookup(engine, params.prompt_lookup);
            }
        }

        // Load optional draft model BEFORE auto VRAM expert cache sizing so
        // `cuda_free_vram_bytes()` sees exact remaining free VRAM.
        if let Some(ref draft_path) = params.draft_model {
            let draft_c = CString::new(draft_path.to_string_lossy().as_bytes())
                .context("draft_model path contains NUL")?;
            let draft_max = params.draft_max.clamp(1, 12);
            let n_gpu_layers = 99;
            let kv_code = match params.kv_type.to_ascii_lowercase().as_str() {
                "q4_0" => 1,
                "q8_0" => 2,
                "q4_1" => 3,
                "q5_0" => 4,
                "q5_1" => 5,
                "iq4_nl" => 6,
                _ => 0,
            };
            let rc = unsafe {
                oxide_engine_load_draft_model(
                    engine,
                    draft_c.as_ptr(),
                    draft_max,
                    params.n_ctx,
                    params.threads,
                    n_gpu_layers,
                    kv_code,
                )
            };
            if rc != 0 {
                drop(engine_guard);
                match rc {
                    -2 => bail!(
                        "draft model vocab size does not match target model ({}): draft and target must share the same tokenizer family",
                        draft_path.display()
                    ),
                    -3 => bail!(
                        "failed to create draft model context for {}",
                        draft_path.display()
                    ),
                    _ => bail!(
                        "failed to load draft model from {} (rc={})",
                        draft_path.display(),
                        rc
                    ),
                }
            }
            println!(
                "  draft model: {} (draft_max={}, gpu_layers={}, kv={})",
                draft_path
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| draft_path.display().to_string()),
                draft_max,
                n_gpu_layers,
                params.kv_type
            );
        }

        // Allocate Tier-1 VRAM expert cache AFTER the base model + KV cache + LoRA + draft model
        // are resident in GPU VRAM so `auto` sees exact remaining free VRAM.
        if let Some(ref mut backend) = controller.oxf_backend {
            let target_mb = match params.vram_cache_mb {
                VramCacheBudget::Disabled => 0,
                VramCacheBudget::FixedMb(mb) => mb,
                VramCacheBudget::Auto => {
                    let free_bytes = crate::cuda_moe::cuda_free_vram_bytes();
                    let free_mb = free_bytes / (1024 * 1024);
                    let headroom_mb = if params.draft_model.is_some() {
                        let d = params.draft_max.clamp(1, 12) as usize;
                        512 + 80 * (d + 1)
                    } else if params.mtp_drafts > 0 {
                        512
                    } else {
                        512
                    };
                    free_mb.saturating_sub(headroom_mb)
                }
            };
            if target_mb > 0 {
                match backend.init_vram(target_mb) {
                    Ok(slots) if slots >= 8 || params.vram_cache_mb != VramCacheBudget::Auto => {
                        if params.vram_cache_mb == VramCacheBudget::Auto {
                            let free_mb = crate::cuda_moe::cuda_free_vram_bytes() / (1024 * 1024);
                            println!(
                                "  auto VRAM cache: {} MiB ({} slots, {} MiB free remaining)",
                                target_mb, slots, free_mb
                            );
                        }
                    }
                    Ok(_slots) => {
                        eprintln!(
                            "warning: auto VRAM budget of {} MiB yielded fewer than 8 slots; disabling VRAM expert cache (RAM + NVMe only)",
                            target_mb
                        );
                        backend.vram = None;
                    }
                    Err(err) => {
                        eprintln!(
                            "warning: failed to initialize auto VRAM cache ({} MiB): {err:#}; disabling VRAM expert cache",
                            target_mb
                        );
                        backend.vram = None;
                    }
                }
            }
            if let Some(ref prof_path) = params.prewarm_profile {
                let (v_loaded, r_loaded, ms) = backend.prewarm_from_profile(prof_path)?;
                println!(
                    "  prewarm: {} VRAM + {} RAM hot experts loaded from {} in {:.1} ms",
                    v_loaded,
                    r_loaded,
                    prof_path.display(),
                    ms
                );
            }
        }

        let engine = engine_guard.into_raw();
        Ok(Self {
            engine,
            controller,
            model_name,
            model_path: path.to_path_buf(),
            arch,
            chat_template,
            total_layers,
            cpu_layers,
            first_cpu_layer,
            total_experts,
            expert_used_count,
            ssd_stream,
            madvise_evict,
            prefetch,
            profile,
            direct_io,
            cache_mb: params.cache_mb,
            beta: params.beta,
            threads: params.threads,
            n_ctx: params.n_ctx,
            load_telemetry,
            _path_c: path_c,
            _regex_c: regex_c,
            _lora_c: lora_c,
        })
    }

    /// Persist the live `.oxf` expert frequency profile to `path`.
    ///
    /// Returns the number of non-zero experts written, or `Ok(0)` when the
    /// engine has no `.oxf` backend or has not processed any tokens yet.
    pub fn save_live_profile(&self, path: &std::path::Path) -> Result<usize> {
        match self.controller.oxf_backend.as_ref() {
            Some(oxf) => oxf.save_frequency_profile(path),
            None => Ok(0),
        }
    }

    /// Number of tokens currently cached in KV / DeltaNet state.
    pub fn cached_token_count(&self) -> usize {
        if self.engine.is_null() {
            return 0;
        }
        let n = unsafe { oxide_engine_cached_tokens(self.engine) };
        n.max(0) as usize
    }

    /// Save the active KV + recurrent (DeltaNet/SSM) session state to `path`.
    /// Returns `(bytes_written, token_count)`.
    pub fn save_session(&mut self, path: &Path) -> Result<(usize, usize)> {
        if self.engine.is_null() {
            bail!("engine is not initialized");
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create session directory {}", parent.display())
                })?;
            }
        }
        let path_c = CString::new(path.to_string_lossy().as_bytes())
            .context("session path contains NUL")?;
        let tokens = self.cached_token_count();
        let rc = unsafe { oxide_engine_save_session(self.engine, path_c.as_ptr()) };
        if rc == 0 {
            bail!("no cached tokens in session to save");
        }
        if rc < 0 {
            bail!("failed to save session to {} (code {rc})", path.display());
        }
        Ok((rc as usize, tokens))
    }

    /// Load a previously saved KV + recurrent session state from `path`.
    /// Returns `(bytes_read, token_count)`.
    pub fn load_session(&mut self, path: &Path) -> Result<(usize, usize)> {
        if self.engine.is_null() {
            bail!("engine is not initialized");
        }
        if !path.is_file() {
            bail!("session file not found: {}", path.display());
        }
        let path_c = CString::new(path.to_string_lossy().as_bytes())
            .context("session path contains NUL")?;
        let mut n_tokens: i32 = 0;
        let rc =
            unsafe { oxide_engine_load_session(self.engine, path_c.as_ptr(), &mut n_tokens) };
        if rc <= 0 {
            bail!(
                "failed to load session from {} (code {rc}; model/ctx/kv-type mismatch?)",
                path.display()
            );
        }
        Ok((rc as usize, n_tokens.max(0) as usize))
    }

    pub(crate) fn raw_engine(&self) -> *mut OxideEngine {
        self.engine
    }

    /// Tokenize `text` with the model vocabulary, adding BOS when requested.
    pub fn tokenize(&self, text: &str, add_bos: bool) -> Result<Vec<i32>> {
        if self.engine.is_null() {
            bail!("engine is not initialized");
        }
        let text_c = CString::new(text.as_bytes()).context("text contains NUL")?;
        let raw_cap = text.len().saturating_add(8).min(i32::MAX as usize);
        let mut cap = if raw_cap < 8 { 8 } else { raw_cap as i32 };
        loop {
            let mut out = vec![0i32; cap as usize];
            let n = unsafe {
                oxide_engine_tokenize(
                    self.engine,
                    text_c.as_ptr(),
                    add_bos,
                    out.as_mut_ptr(),
                    cap,
                )
            };
            if n > 0 {
                out.truncate(n as usize);
                return Ok(out);
            }
            if n < 0 && n != -1 {
                let needed = match n.checked_neg() {
                    Some(v) if v > 0 && v as usize > cap as usize => v,
                    _ => bail!("tokenize failed with bridge error code {n}"),
                };
                cap = needed;
                continue;
            }
            bail!("tokenize failed with bridge error code {n}");
        }
    }

    /// Teacher-forced evaluation over `tokens`, returning decode-loop time in milliseconds.
    pub fn eval_logits<F: FnMut(usize, &[f32]) -> bool>(
        &mut self,
        tokens: &[i32],
        batch: i32,
        mut f: F,
    ) -> Result<f64> {
        if self.engine.is_null() {
            bail!("engine is not initialized");
        }
        if tokens.is_empty() {
            bail!("eval_logits requires at least one token");
        }
        if tokens.len() > i32::MAX as usize {
            bail!("too many tokens for eval_logits");
        }
        let mut state = LogitsState {
            on_logits: &mut f,
            failed: false,
        };
        let mut out_ms = 0.0f64;
        let rc = unsafe {
            oxide_engine_eval_logits(
                self.engine,
                tokens.as_ptr(),
                tokens.len() as i32,
                batch,
                Some(on_logits_trampoline::<F>),
                (&mut state as *mut LogitsState<'_, F>).cast::<c_void>(),
                &mut out_ms,
            )
        };
        if rc != 0 && rc != 1 {
            bail!("eval_logits failed with bridge error code {rc}");
        }
        Ok(out_ms)
    }

    fn destroy_engine(&mut self) {
        if !self.engine.is_null() {
            unsafe { oxide_engine_destroy(self.engine) };
            self.engine = ptr::null_mut();
        }
    }

    /// Stream a single generation, invoking `on_chunk` with complete UTF-8
    /// text pieces. Returning `false` from `on_chunk` sets the native cancel
    /// flag immediately so the bridge aborts before the next decode step.
    pub fn generate_stream<F: FnMut(&str) -> bool>(
        &mut self,
        prompt: &str,
        max_tokens: i32,
        temperature: f32,
        top_p: f32,
        top_k: i32,
        repeat_penalty: f32,
        seed: Option<i64>,
        mut on_chunk: F,
    ) -> Result<StreamGenReport> {
        let prompt_c = CString::new(prompt.as_bytes()).context("prompt contains NUL")?;
        let cancel_flag = AtomicI32::new(0);
        let mut state = ChunkState {
            utf8: Utf8StreamBuffer::new(),
            on_chunk: &mut on_chunk,
            cancel_flag: &cancel_flag,
            failed: false,
        };
        let mut gen_stats = OxideGenStats::default();
        let rc = unsafe {
            oxide_engine_generate_sampled(
                self.engine,
                prompt_c.as_ptr(),
                max_tokens,
                temperature,
                top_p,
                top_k,
                repeat_penalty,
                seed.unwrap_or(-1),
                &cancel_flag,
                Some(on_chunk_trampoline::<F>),
                (&mut state as *mut ChunkState<'_, F>).cast::<c_void>(),
                &mut gen_stats,
            )
        };
        if !state.failed {
            if let Some(rest) = state.utf8.finish() {
                if !(state.on_chunk)(&rest) {
                    state.failed = true;
                    cancel_flag.store(1, Ordering::Relaxed);
                }
            }
        }
        if rc != 0 {
            bail!("generation failed with bridge error code {rc}");
        }

        let (vram_hit_pct, ram_hit_pct, io_ms, io_service_ms, io_overlap_ms) =
            if let Some(ref oxf) = self.controller.oxf_backend {
                let vram_hit_pct = oxf
                    .vram
                    .as_ref()
                    .map(|vram| {
                        let total = vram.vram_hits + vram.vram_misses;
                        if total > 0 {
                            vram.vram_hits as f64 * 100.0 / total as f64
                        } else {
                            0.0
                        }
                    })
                    .unwrap_or(0.0);
                let total = oxf.cache.hits + oxf.cache.misses;
                let ram_hit_pct = if total > 0 {
                    oxf.cache.hits as f64 * 100.0 / total as f64
                } else {
                    0.0
                };
                (
                    vram_hit_pct,
                    ram_hit_pct,
                    oxf.io_time.as_secs_f64() * 1000.0,
                    oxf.io_service_time.as_secs_f64() * 1000.0,
                    oxf.io_overlap_time.as_secs_f64() * 1000.0,
                )
            } else {
                let st = self.controller.stats;
                let total = st.cache_hits + st.cache_misses;
                let ram_hit_pct = if total > 0 {
                    st.cache_hits as f64 * 100.0 / total as f64
                } else {
                    0.0
                };
                (0.0, ram_hit_pct, 0.0, 0.0, 0.0)
            };
        let rss_mib = KernelTelemetry::read().vm_rss_kb as f64 / 1024.0;
        Ok(StreamGenReport {
            n_prompt: gen_stats.n_prompt,
            n_cached: gen_stats.n_cached,
            n_gen: gen_stats.n_gen,
            pp_ms: gen_stats.pp_ms,
            tg_ms: gen_stats.tg_ms,
            vram_hit_pct,
            ram_hit_pct,
            io_ms,
            io_service_ms,
            io_overlap_ms,
            rss_mib,
        })
    }
}

impl Drop for LoadedEngine {
    fn drop(&mut self) {
        self.destroy_engine();
    }
}

pub fn run_inference(path: &Path, params: &InferenceParams) -> Result<()> {
    let run_params = RunParams::from_inference(params);
    let mut loaded = LoadedEngine::load(path, &run_params)?;

    println!("oxide-flash inference");
    println!("  model: {}", loaded.model_path.display());
    if let Some(ref oxf_path) = params.oxf {
        println!(
            "  oxf:   {} (pure-Rust external MoE for layers {}..{}, O_DIRECT: {})",
            oxf_path.display(),
            loaded.first_cpu_layer,
            loaded.total_layers.saturating_sub(1),
            loaded.direct_io
        );
    }
    println!(
        "  arch: {}, layers: {}, cpu layers: {} (layers {}..{}), experts: {} (top_k {})",
        loaded.arch,
        loaded.total_layers,
        loaded.cpu_layers,
        loaded.first_cpu_layer,
        loaded.total_layers.saturating_sub(1),
        loaded.total_experts,
        loaded.expert_used_count
    );
    println!(
        "  cache: {} MiB, beta: {:.3}, threads: {}, n_ctx: {}, mmap: {}, madvise_evict: {}, prefetch: {}, profile: {}",
        loaded.cache_mb,
        loaded.beta,
        loaded.threads,
        loaded.n_ctx,
        loaded.ssd_stream,
        loaded.madvise_evict,
        loaded.prefetch,
        loaded.profile
    );

    let prompt_c = CString::new(params.prompt.as_bytes()).context("prompt contains NUL")?;
    if let Some(ref load_path) = params.load_session {
        let t0 = std::time::Instant::now();
        let (bytes, tokens) = loaded.load_session(load_path)?;
        println!(
            "  session loaded: {} ({} tok, {:.2} MiB in {:.1} ms)",
            load_path.display(),
            tokens,
            bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }
    let telemetry_before = loaded.load_telemetry;

    print!("output: ");
    let _ = io::stdout().flush();

    let mut gen_stats = OxideGenStats::default();
    let rc = unsafe {
        oxide_engine_generate(
            loaded.raw_engine(),
            prompt_c.as_ptr(),
            params.max_tokens,
            Some(on_piece_cb),
            ptr::null_mut(),
            &mut gen_stats,
        )
    };
    let saved_info = if rc == 0 {
        if let Some(ref save_path) = params.save_session {
            let t0 = std::time::Instant::now();
            let (bytes, tokens) = loaded.save_session(save_path)?;
            Some((
                save_path.clone(),
                bytes,
                tokens,
                t0.elapsed().as_secs_f64() * 1000.0,
            ))
        } else {
            None
        }
    } else {
        None
    };
    let telemetry_after = KernelTelemetry::read();
    loaded.destroy_engine();

    println!();
    if rc != 0 {
        bail!("generation failed with bridge error code {rc}");
    }
    if let Some((save_path, bytes, tokens, ms)) = saved_info {
        println!(
            "  session saved: {} ({} tok, {:.2} MiB in {:.1} ms)",
            save_path.display(),
            tokens,
            bytes as f64 / (1024.0 * 1024.0),
            ms
        );
    }

    let pp_tps = if gen_stats.pp_ms > 0.0 {
        gen_stats.n_prompt as f64 / (gen_stats.pp_ms / 1000.0)
    } else {
        0.0
    };
    let tg_tps = if gen_stats.tg_ms > 0.0 {
        gen_stats.n_gen as f64 / (gen_stats.tg_ms / 1000.0)
    } else {
        0.0
    };

    let st = loaded.controller.stats;
    let accesses = st.cache_hits + st.cache_misses;
    let hit_pct = if accesses > 0 {
        st.cache_hits as f64 * 100.0 / accesses as f64
    } else {
        0.0
    };
    let nvme_mb = st.miss_bytes as f64 / (1024.0 * 1024.0);
    const MIB: f64 = 1024.0 * 1024.0;

    println!("summary:");
    if gen_stats.n_cached > 0 {
        println!(
            "  prefill: {} tok (+ {} cached) in {:.1} ms ({:.1} tok/s)",
            gen_stats.n_prompt, gen_stats.n_cached, gen_stats.pp_ms, pp_tps
        );
    } else {
        println!(
            "  prefill: {} tok in {:.1} ms ({:.1} tok/s)",
            gen_stats.n_prompt, gen_stats.pp_ms, pp_tps
        );
    }
    println!(
        "  decode:  {} tok in {:.1} ms ({:.1} tok/s)",
        gen_stats.n_gen, gen_stats.tg_ms, tg_tps
    );
    if gen_stats.mtp_rounds > 0 {
        let acc_pct = if gen_stats.mtp_drafted > 0 {
            100.0 * gen_stats.mtp_accepted as f64 / gen_stats.mtp_drafted as f64
        } else {
            0.0
        };
        let toks_per_round =
            (gen_stats.mtp_accepted + gen_stats.mtp_rounds) as f64 / gen_stats.mtp_rounds as f64;
        println!(
            "  mtp:     rounds={} drafted={} accepted={} ({:.1}%, {:.2} tok/round), draft+upd={:.1} ms, verify={:.1} ms",
            gen_stats.mtp_rounds,
            gen_stats.mtp_drafted,
            gen_stats.mtp_accepted,
            acc_pct,
            toks_per_round,
            gen_stats.mtp_ms,
            gen_stats.verify_ms,
        );
    }
    if let Some(ref oxf) = loaded.controller.oxf_backend {
        let total_acc = oxf.cache.hits + oxf.cache.misses;
        let oxf_hit_pct = if total_acc > 0 {
            oxf.cache.hits as f64 * 100.0 / total_acc as f64
        } else {
            0.0
        };
        println!(
            "  .oxf live MoE: {:.1}% hit ({} hits, {} misses), {} evictions, {} recycled slots, {:.1} / {} MiB cache",
            oxf_hit_pct,
            oxf.cache.hits,
            oxf.cache.misses,
            oxf.cache.evictions,
            oxf.cache.recycled,
            oxf.cache.used_bytes() as f64 / MIB,
            loaded.cache_mb
        );
        let compute_label = if oxf.vram.is_some() {
            "CUDA VRAM compute+PCIe"
        } else {
            "pure-Rust AVX2 compute"
        };
        let pf_wait_ms = oxf.io_prefetch_wait_time.as_secs_f64() * 1000.0;
        let miss_wait_ms = (oxf.io_time.saturating_sub(oxf.io_prefetch_wait_time)).as_secs_f64() * 1000.0;
        println!(
            "  .oxf timing: I/O stall {:.1} ms (pf_wait {:.1} ms, miss_wait {:.1} ms, service {:.1} ms, overlap {:.1} ms, {:.2} MiB, {} SQEs) | {} {:.1} ms ({} layer calls)",
            oxf.io_time.as_secs_f64() * 1000.0,
            pf_wait_ms,
            miss_wait_ms,
            oxf.io_service_time.as_secs_f64() * 1000.0,
            oxf.io_overlap_time.as_secs_f64() * 1000.0,
            oxf.bytes_read as f64 / MIB,
            oxf.sqes,
            compute_label,
            oxf.compute_time.as_secs_f64() * 1000.0,
            oxf.calls
        );
        let rf_sqes = oxf.read_fixed_sqes();
        let total_reader_sqes = rf_sqes + oxf.read_normal_sqes();
        let d2h_wait_ms = oxf.d2h_wait_time.as_secs_f64() * 1000.0;
        println!(
            "  .oxf breakdown (host): CPU pool {:.1} ms | GPU launch {:.1} ms | GPU finish wait {:.1} ms | d2h_wait {:.1} ms | pf_launch {:.1} ms | VRAM upload {:.1} ms | stage acquire {:.1} ms | ReadFixed {} / {} SQEs (fallbacks {})",
            oxf.cpu_compute_time.as_secs_f64() * 1000.0,
            oxf.gpu_launch_host_time.as_secs_f64() * 1000.0,
            oxf.gpu_finish_wait_time.as_secs_f64() * 1000.0,
            d2h_wait_ms,
            oxf.prefetch_launch_time.as_secs_f64() * 1000.0,
            oxf.vram_upload_time.as_secs_f64() * 1000.0,
            oxf.stage_acquire_wait_time.as_secs_f64() * 1000.0,
            rf_sqes,
            total_reader_sqes,
            oxf.vram_stage_fallbacks
        );
        let pf_eval = oxf.prefetch_useful + oxf.prefetch_wasted;
        let pf_pct = if pf_eval > 0 {
            oxf.prefetch_useful as f64 * 100.0 / pf_eval as f64
        } else {
            0.0
        };
        let total_wall_ms = gen_stats.pp_ms + gen_stats.tg_ms;
        let moe_wall_ms = (oxf.io_time + oxf.compute_time).as_secs_f64() * 1000.0;
        let forward_layer_ms = oxf.forward_layer_time.as_secs_f64() * 1000.0;
        let rust_overhead_ms = (forward_layer_ms - moe_wall_ms - d2h_wait_ms).max(0.0);
        let true_non_moe_ms = (total_wall_ms - (forward_layer_ms - d2h_wait_ms)).max(0.0);
        println!(
            "  .oxf prefetch & layout: prefetch {:.1}% useful ({} / {}) | coalescing: {} exact-adj, {} <=64KiB of {} miss reads ({} batches) | rust host {:.1} ms | true non-MoE: ~{:.1} ms",
            pf_pct,
            oxf.prefetch_useful,
            pf_eval,
            oxf.coalesceable_adjacent,
            oxf.coalesceable_within_64k,
            oxf.miss_requests,
            oxf.miss_batches,
            rust_overhead_ms,
            true_non_moe_ms
        );
        if let Some(ref vram) = oxf.vram {
            let v_tot = vram.vram_hits + vram.vram_misses;
            let v_hit_pct = if v_tot > 0 {
                vram.vram_hits as f64 * 100.0 / v_tot as f64
            } else {
                0.0
            };
            let (payload_b, cap_b) = vram.payload_utilization();
            let util_pct = if cap_b > 0 {
                payload_b as f64 * 100.0 / cap_b as f64
            } else {
                0.0
            };
            println!(
                "  Tier-1 VRAM cache: {:.1}% hit ({} hits, {} misses), {} uploads ({:.1} MiB PCIe), {} evictions, {} slots ({:.1} MiB), payload util {:.1}% ({:.1} / {:.1} MiB)",
                v_hit_pct,
                vram.vram_hits,
                vram.vram_misses,
                vram.vram_uploads,
                vram.vram_bytes_uploaded as f64 / MIB,
                vram.vram_evictions,
                vram.num_slots(),
                vram.allocated_mib(),
                util_pct,
                payload_b as f64 / MIB,
                cap_b as f64 / MIB
            );
        }
        if oxf.drop_miss_weight > 0.0 {
            let drop_pct = if oxf.total_routed_slots > 0 {
                oxf.dropped_tail_misses as f64 * 100.0 / oxf.total_routed_slots as f64
            } else {
                0.0
            };
            println!(
                "  elastic top-k (drop_miss_weight={:.3}): dropped {} / {} slots ({:.2}%)",
                oxf.drop_miss_weight, oxf.dropped_tail_misses, oxf.total_routed_slots, drop_pct
            );
        }
    } else {
        println!(
            "  MoE cache: {:.1}% hit ({} hits, {} misses), {} evictions, {:.1} MiB used / {} MiB budget, estimated NVMe read: {:.2} MiB",
            hit_pct,
            st.cache_hits,
            st.cache_misses,
            st.evictions,
            loaded.controller.cache.used_bytes() as f64 / (1024.0 * 1024.0),
            loaded.cache_mb,
            nvme_mb
        );
    }
    if loaded.madvise_evict {
        println!(
            "  madvise: {} MADV_DONTNEED evictions",
            st.madvise_evictions
        );
    }
    if loaded.prefetch {
        println!("  madvise: {} MADV_WILLNEED prefetches", st.madvise_prefetches);
    }
    println!(
        "  kernel telemetry: VmRSS {:.1} -> {:.1} MiB, VmHWM {:.1} MiB, read_bytes +{:.2} MiB ({:.2} MiB total), rchar +{:.2} MiB",
        telemetry_before.vm_rss_kb as f64 / 1024.0,
        telemetry_after.vm_rss_kb as f64 / 1024.0,
        telemetry_after.vm_hwm_kb as f64 / 1024.0,
        telemetry_after
            .read_bytes
            .saturating_sub(telemetry_before.read_bytes) as f64
            / MIB,
        telemetry_after.read_bytes as f64 / MIB,
        telemetry_after
            .rchar
            .saturating_sub(telemetry_before.rchar) as f64
            / MIB,
    );
    if loaded.beta > 0.0 {
        let nudged_pct = if st.total_expert_slots > 0 {
            st.experts_changed_by_nudge as f64 * 100.0 / st.total_expert_slots as f64
        } else {
            0.0
        };
        println!(
            "  router nudge (beta={:.3}): {} of {} expert slots changed ({:.2}%)",
            loaded.beta, st.experts_changed_by_nudge, st.total_expert_slots, nudged_pct
        );
    }
    if st.total_routes == 0 {
        println!("  warning: no MoE router callbacks observed during decode");
    }
    if loaded.profile {
        print!("{}", loaded.controller.profiler.summary(5));
    }
    if let Some(save_path) = &params.save_profile {
        loaded
            .controller
            .profiler
            .save_profile(
                save_path,
                loaded.first_cpu_layer,
                loaded.total_layers,
                loaded.total_experts,
            )
            .with_context(|| format!("failed to save profile to {}", save_path.display()))?;
        println!("  profile saved: {}", save_path.display());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_layer_regex_lists_trailing_layers() {
        let regex = build_cpu_layer_regex(41, 21);
        assert_eq!(
            regex,
            r"^blk\.(20|21|22|23|24|25|26|27|28|29|30|31|32|33|34|35|36|37|38|39|40)\.ffn_.*_exps\."
        );
        assert!(build_cpu_layer_regex(41, 0).is_empty());
        assert!(build_cpu_layer_regex(4, 10).starts_with(r"^blk\.(0|1|2|3)\."));
    }

    #[test]
    fn topk_callback_nudges_and_tracks_cache() {
        let mut ctrl = LiveMoeController::new(vec![1000; 4], 2000, 1, 0.15);

        // Seed layer 2 experts 1 and 2 into the cache.
        let mut ids = [1i32, 2i32];
        assert!(!ctrl.handle_topk(2, &mut ids, 2));
        assert_eq!(ctrl.stats.cache_misses, 2);
        assert_eq!(ctrl.stats.cache_hits, 0);

        // Layers below first_cpu_layer and prompt batches are ignored.
        let mut ignored = [0i32, 2i32];
        assert!(!ctrl.handle_topk(0, &mut ignored, 2));
        ctrl.handle_probs(2, &[0.1f32, 0.9, 0.2, 0.1, 0.1], 5, 2);

        // Decode probs: cached expert 1 is slightly behind uncached expert 0.
        ctrl.handle_probs(2, &[0.50f32, 0.48, 0.95, 0.10, 0.05], 5, 1);
        let mut ids = [0i32, 2i32];
        assert!(ctrl.handle_topk(2, &mut ids, 2));
        assert_eq!(ids, [2, 1]);
        assert_eq!(ctrl.stats.experts_changed_by_nudge, 1);
        assert_eq!(ctrl.stats.total_routes, 2);
        assert_eq!(ctrl.stats.total_expert_slots, 4);
        assert_eq!(ctrl.stats.cache_hits, 2);
    }

    #[test]
    fn cache_touch_evicts_lru_without_payloads() {
        let mut ctrl = LiveMoeController::new(vec![600; 3], 1000, 0, 0.0);
        let mut ids = [0i32];
        ctrl.handle_topk(0, &mut ids, 1);
        let mut ids = [1i32];
        ctrl.handle_topk(0, &mut ids, 1);
        let mut ids = [0i32];
        ctrl.handle_topk(0, &mut ids, 1);
        assert_eq!(ctrl.stats.cache_hits, 0);
        assert_eq!(ctrl.stats.cache_misses, 3);
        assert_eq!(ctrl.stats.evictions, 2);
        assert_eq!(ids, [0]);
    }

    #[test]
    fn parses_linux_proc_telemetry() {
        let status = "Name:\toxide-flash\nVmHWM:\t  204800 kB\nVmRSS:\t  102400 kB\n";
        assert_eq!(parse_proc_status(status), (102_400, 204_800));
        let io = "rchar: 123456\nwchar: 1\nread_bytes: 654321\nwrite_bytes: 0\n";
        assert_eq!(parse_proc_io(io), (654_321, 123_456));
        assert_eq!(parse_proc_status(""), (0, 0));
        assert_eq!(parse_proc_io(""), (0, 0));
    }

    #[test]
    fn madvise_evictions_and_prefetch_counters() {
        let mut ctrl = LiveMoeController::new(vec![600; 4], 1000, 0, 0.0);
        ctrl.madvise_evict = true;
        ctrl.prefetch = true;

        // First decode token: layer 0 then layer 1.
        let mut ids = [0i32];
        ctrl.handle_topk(0, &mut ids, 1);
        let mut ids = [2i32];
        ctrl.handle_topk(1, &mut ids, 1);
        // No lookahead data for layer 1 when layer 0 ran first.
        assert_eq!(ctrl.stats.madvise_prefetches, 0);

        // Evictions happened as the small cache cycled: one per insert after
        // the first, each reported to madvise as MADV_DONTNEED.
        assert_eq!(ctrl.stats.evictions, 1);
        assert_eq!(ctrl.stats.madvise_evictions, 1);

        // Second token: layer 0 evicts layer 1's expert 2, then prefetches it
        // because it is absent from the cache.
        let mut ids = [1i32];
        ctrl.handle_topk(0, &mut ids, 1);
        assert_eq!(ctrl.stats.madvise_prefetches, 1);
        assert_eq!(ctrl.stats.madvise_evictions, 2);
    }

    #[test]
    fn profiler_records_only_when_enabled() {
        let mut ctrl = LiveMoeController::new(vec![100; 2], 1000, 0, 0.0);
        let mut ids = [0i32, 1i32];
        ctrl.handle_topk(0, &mut ids, 2);
        assert_eq!(ctrl.profiler.token_count(), 0);

        ctrl.profile = true;
        let mut ids = [0i32, 1i32];
        ctrl.handle_topk(0, &mut ids, 2);
        assert_eq!(ctrl.profiler.token_count(), 1);
        assert_eq!(ctrl.profiler.pair_count(0, 0, 1), 1);
        assert_eq!(ctrl.profiler.expert_activation_count(0, 1), 1);
    }

    #[test]
    fn prompt_lookup_ngram_drafter_matches_longest_suffix() {
        // History has "10, 20, 30, 40, 50, 60" earlier, and ends with "10, 20, 30"
        let history = [1, 10, 20, 30, 40, 50, 60, 2, 3, 10, 20, 30];
        let mut drafts = [0i32; 4];
        let n = unsafe {
            oxide_prompt_lookup_draft(
                history.as_ptr(),
                history.len() as i32,
                3,
                drafts.as_mut_ptr(),
            )
        };
        assert_eq!(n, 3);
        assert_eq!(&drafts[..3], &[40, 50, 60]);

        // No match -> returns 0 cleanly
        let no_match = [1, 2, 3, 4, 5, 6];
        let n0 = unsafe {
            oxide_prompt_lookup_draft(
                no_match.as_ptr(),
                no_match.len() as i32,
                3,
                drafts.as_mut_ptr(),
            )
        };
        assert_eq!(n0, 0);
    }

    #[test]
    fn gather_selected_weights_fixes_multitoken_profiler_stride_and_invalid_ids() {
        let n_expert = 16usize;
        let k = 3usize;
        let nt = 2usize;

        // Distinct probabilities for low IDs (0..6) vs high selected IDs (10..15).
        let mut probs = vec![0.01f32; n_expert * nt];
        // Token 0: selected [12, 15, -1] with weights [0.6, 0.2, invalid]
        probs[0 * n_expert + 0] = 0.99; // trap if k-strided
        probs[0 * n_expert + 1] = 0.01;
        probs[0 * n_expert + 12] = 0.6;
        probs[0 * n_expert + 15] = 0.2;

        // Token 1: selected [10, 14, 999] with weights [0.1, 0.3, out-of-range]
        probs[1 * n_expert + 3] = 0.88; // trap if k-strided
        probs[1 * n_expert + 10] = 0.1;
        probs[1 * n_expert + 14] = 0.3;

        let ids: Vec<i32> = vec![12, 15, -1, 10, 14, 999];
        let mut profiler = crate::profile::CoActivationProfiler::new();
        let mut selected = Vec::with_capacity(k);
        for t in 0..nt {
            let ids_tok = &ids[t * k..(t + 1) * k];
            let probs_tok = &probs[t * n_expert..(t + 1) * n_expert];
            gather_selected_weights(ids_tok, probs_tok, &mut selected);
            profiler.record_weighted(5, ids_tok, &selected);
        }

        // Token 0 normalized mass: 12 -> 0.6/0.8 = 0.75, 15 -> 0.2/0.8 = 0.25
        // Token 1 normalized mass: 10 -> 0.1/0.4 = 0.25, 14 -> 0.3/0.4 = 0.75
        assert!((profiler.expert_router_mass(5, 12) - 0.75).abs() < 1e-6);
        assert!((profiler.expert_router_mass(5, 15) - 0.25).abs() < 1e-6);
        assert!((profiler.expert_router_mass(5, 10) - 0.25).abs() < 1e-6);
        assert!((profiler.expert_router_mass(5, 14) - 0.75).abs() < 1e-6);
        // Low trap experts must have zero mass, and out-of-range ID 999 must have zero mass.
        assert_eq!(profiler.expert_router_mass(5, 0), 0.0);
        assert_eq!(profiler.expert_router_mass(5, 3), 0.0);
        assert_eq!(profiler.expert_router_mass(5, 999), 0.0);
        // Hot-expert ranking by router mass puts 12 and 14 ahead of 10 and 15.
        assert!(profiler.expert_router_mass(5, 12) > profiler.expert_router_mass(5, 15));
        assert!(profiler.expert_router_mass(5, 14) > profiler.expert_router_mass(5, 10));
    }
}
