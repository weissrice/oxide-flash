use crate::cache::{nudge_router_logits, select_top_k, ExpertCache, ExpertKey};
use crate::gguf::{FileSlice, GgufModel};
use crate::io::{AlignedBuf, DirectUringReader};
use crate::oxf::{coalesce_slices, OxfFile};
use crate::profile::load_profile;
use anyhow::{anyhow, bail, Context, Result};
use std::path::Path;
use std::time::{Duration, Instant};

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        // Uniform in [0, 1).
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

struct PhaseResult {
    elapsed: Duration,
    bytes_read: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    cache_used_bytes: usize,
    cache_entries: usize,
    tokens: usize,
}

impl PhaseResult {
    fn secs(&self) -> f64 {
        self.elapsed.as_secs_f64()
    }

    fn mb_read(&self) -> f64 {
        self.bytes_read as f64 / (1024.0 * 1024.0)
    }

    fn gb_per_sec(&self) -> f64 {
        let s = self.secs();
        if s > 0.0 {
            self.bytes_read as f64 / s / 1e9
        } else {
            0.0
        }
    }

    fn ms_per_token(&self) -> f64 {
        if self.tokens > 0 {
            self.secs() * 1000.0 / self.tokens as f64
        } else {
            0.0
        }
    }

    fn tokens_per_sec(&self) -> f64 {
        let s = self.secs();
        if s > 0.0 {
            self.tokens as f64 / s
        } else {
            0.0
        }
    }

    fn hit_pct(&self) -> f64 {
        let total = self.hits + self.misses;
        if total > 0 {
            self.hits as f64 * 100.0 / total as f64
        } else {
            0.0
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_cached_phase(
    model: &GgufModel,
    reader: &mut DirectUringReader,
    scratch: &mut Vec<AlignedBuf>,
    active_layers: &[u32],
    top_k: usize,
    cluster_size: usize,
    steps: usize,
    cache_bytes: usize,
    beta: f32,
    seed: u64,
) -> Result<PhaseResult> {
    let expert_count = model.info.expert_count as usize;
    let mut rng = XorShift64::new(seed);
    let mut cache = ExpertCache::new(cache_bytes);
    let mut bytes_read = 0u64;
    let mut logits = vec![0.0f32; expert_count];
    let mut layer_slices: Vec<FileSlice> = Vec::with_capacity(top_k * 3);
    let mut insert_queue: Vec<(ExpertKey, usize)> = Vec::with_capacity(top_k);

    let start = Instant::now();
    for _step in 0..steps {
        for &layer in active_layers {
            let hot_start = ((layer as usize).wrapping_mul(17) + 3) % expert_count;
            for (expert, logit) in logits.iter_mut().enumerate() {
                let noise = rng.next_f32() * 0.35;
                let hot = (expert + expert_count - hot_start) % expert_count < cluster_size;
                *logit = noise + if hot { 1.25 } else { 0.0 };
            }

            if beta != 0.0 {
                nudge_router_logits(layer, &mut logits, &cache, beta);
            }
            let selected = select_top_k(&logits, top_k);

            layer_slices.clear();
            insert_queue.clear();
            for expert in selected {
                let key = ExpertKey {
                    layer,
                    expert: expert as u32,
                };
                if cache.get(&key).is_some() {
                    continue;
                }
                let slices = model
                    .experts
                    .expert_slices(layer, expert as u32)
                    .ok_or_else(|| {
                        anyhow::anyhow!("missing expert slices for layer {layer}, expert {expert}")
                    })?;
                let arr = slices.as_array();
                layer_slices.extend_from_slice(&arr);
                insert_queue.push((key, slices.total_len() as usize));
            }

            if !layer_slices.is_empty() {
                bytes_read += reader.read_slices(&layer_slices, scratch)?;
            }
            for (key, size) in insert_queue.drain(..) {
                cache.insert(key, vec![0u8; size]);
            }
        }
    }
    let elapsed = start.elapsed();

    Ok(PhaseResult {
        elapsed,
        bytes_read,
        hits: cache.hits,
        misses: cache.misses,
        evictions: cache.evictions,
        cache_used_bytes: cache.used_bytes(),
        cache_entries: cache.len(),
        tokens: steps,
    })
}

pub fn run_bench(
    model: &GgufModel,
    path: &Path,
    layers: usize,
    cache_mb: usize,
    steps: usize,
    beta: f32,
) -> Result<()> {
    if steps == 0 {
        bail!("steps must be greater than zero");
    }
    let expert_count = model.info.expert_count;
    if expert_count == 0 {
        bail!("model has no MoE experts (expert_count is 0)");
    }
    if model.info.block_count == 0 {
        bail!("model has block_count == 0");
    }

    let layers = layers.min(model.info.block_count as usize);
    if layers == 0 {
        bail!("layers must be greater than zero");
    }
    let start_layer = model.info.block_count - layers as u32;

    let active_layers: Vec<u32> = (start_layer..model.info.block_count)
        .filter(|&l| model.experts.has_layer(l))
        .collect();
    if active_layers.is_empty() {
        bail!("no routed MoE layers found in the last {layers} layers");
    }

    let top_k = (model.info.expert_used_count.max(1) as usize).min(expert_count as usize);
    // A hot topic cluster larger than top_k creates realistic per-token choice
    // variation inside the cluster while keeping all non-hot experts cold.
    let cluster_size = (top_k * 2 + 1).max(4).min(expert_count as usize);
    let cache_bytes = cache_mb.saturating_mul(1024 * 1024);

    let mut reader = DirectUringReader::open(path)?;
    let mut scratch: Vec<AlignedBuf> = Vec::new();

    println!("oxide-flash benchmark");
    println!("  model: {}", path.display());
    println!(
        "  arch: {}, layers: {}..{} ({} active MoE layers of {}), top_k: {}, experts: {}",
        model.info.arch,
        start_layer,
        model.info.block_count,
        active_layers.len(),
        model.info.block_count,
        top_k,
        expert_count
    );
    println!(
        "  cache: {} MiB, steps: {}, beta: {:.3}, O_DIRECT: {}",
        cache_mb, steps, beta, reader.direct_io
    );

    // Phase A: cold random top-k, no cache.
    let mut rng = XorShift64::new(0xA11CE_5EED);
    let mut random_logits = vec![0.0f32; expert_count as usize];
    let mut slices_buf: Vec<FileSlice> = Vec::with_capacity(top_k * 3);
    let mut phase_a_bytes = 0u64;

    let a_start = Instant::now();
    for _step in 0..steps {
        for &layer in &active_layers {
            for logit in random_logits.iter_mut() {
                *logit = rng.next_f32();
            }
            let selected = select_top_k(&random_logits, top_k);
            slices_buf.clear();
            for expert in selected {
                let slices = model
                    .experts
                    .expert_slices(layer, expert as u32)
                    .ok_or_else(|| {
                        anyhow::anyhow!("missing expert slices for layer {layer}, expert {expert}")
                    })?;
                slices_buf.extend_from_slice(&slices.as_array());
            }
            phase_a_bytes += reader.read_slices(&slices_buf, &mut scratch)?;
        }
    }
    let a_elapsed = a_start.elapsed();

    let result_a = PhaseResult {
        elapsed: a_elapsed,
        bytes_read: phase_a_bytes,
        hits: 0,
        misses: steps as u64 * active_layers.len() as u64 * top_k as u64,
        evictions: 0,
        cache_used_bytes: 0,
        cache_entries: 0,
        tokens: steps,
    };

    // Phase B: clustered workload, LRU cache, beta = 0.0.
    let result_b = run_cached_phase(
        model,
        &mut reader,
        &mut scratch,
        &active_layers,
        top_k,
        cluster_size,
        steps,
        cache_bytes,
        0.0,
        0xB_B1A5E_5EED,
    )?;

    // Phase C: same clustered workload, cache-aware nudged routing.
    let result_c = run_cached_phase(
        model,
        &mut reader,
        &mut scratch,
        &active_layers,
        top_k,
        cluster_size,
        steps,
        cache_bytes,
        beta,
        0xB_B1A5E_5EED,
    )?;

    println!();
    println!("Phase A: Cold Random Top-K (no cache)");
    println!(
        "  total read: {:.2} MiB | time: {:.3} s | NVMe: {:.3} GB/s | {:.3} ms/token | {:.1} tok/s",
        result_a.mb_read(),
        result_a.secs(),
        result_a.gb_per_sec(),
        result_a.ms_per_token(),
        result_a.tokens_per_sec()
    );

    println!();
    println!("Phase B: Clustered/Topic Workload + LRU Cache (beta = 0.0)");
    println!(
        "  cache hit: {:.1}% | misses: {} | evictions: {} | cache: {} bytes/{} entries | NVMe read: {:.2} MiB | NVMe: {:.3} GB/s | {:.3} ms/token | {:.1} tok/s",
        result_b.hit_pct(),
        result_b.misses,
        result_b.evictions,
        result_b.cache_used_bytes,
        result_b.cache_entries,
        result_b.mb_read(),
        result_b.gb_per_sec(),
        result_b.ms_per_token(),
        result_b.tokens_per_sec()
    );

    let misses_avoided = result_b.misses.saturating_sub(result_c.misses);
    let mb_saved = result_b.mb_read() - result_c.mb_read();
    let speedup_a = if result_c.secs() > 0.0 {
        result_a.secs() / result_c.secs()
    } else {
        0.0
    };
    let speedup_b = if result_c.secs() > 0.0 {
        result_b.secs() / result_c.secs()
    } else {
        0.0
    };

    println!();
    println!(
        "Phase C: Clustered/Topic Workload + LRU Cache + Cache-Aware Nudged Routing (beta = {:.3})",
        beta
    );
    println!(
        "  cache hit: {:.1}% | misses: {} | evictions: {} | cache: {} bytes/{} entries | NVMe read: {:.2} MiB | NVMe: {:.3} GB/s | {:.3} ms/token | {:.1} tok/s",
        result_c.hit_pct(),
        result_c.misses,
        result_c.evictions,
        result_c.cache_used_bytes,
        result_c.cache_entries,
        result_c.mb_read(),
        result_c.gb_per_sec(),
        result_c.ms_per_token(),
        result_c.tokens_per_sec()
    );
    println!(
        "  misses avoided vs B: {} | NVMe saved vs B: {:.2} MiB | speedup vs A: {:.2}x | speedup vs B: {:.2}x",
        misses_avoided,
        mb_saved,
        speedup_a,
        speedup_b
    );

    Ok(())
}

/// I/O accounting for one head-to-head replay phase.
#[derive(Debug, Default, Clone, Copy)]
struct IoRun {
    elapsed: Duration,
    /// Transport bytes charged against the reader (page rounded).
    bytes_read: u64,
    /// Useful tensor payload bytes (excludes .oxf page padding).
    payload_bytes: u64,
    /// Total io_uring read operations (SQEs) issued.
    sqes: u64,
    /// Number of read bursts actually submitted (equals SQEs here).
    bursts: u64,
    /// Physical expert blocks requested before coalescing.
    blocks: u64,
    experts: u64,
    hits: u64,
    misses: u64,
}

impl IoRun {
    fn secs(&self) -> f64 {
        self.elapsed.as_secs_f64()
    }

    fn mb_read(&self) -> f64 {
        self.bytes_read as f64 / (1024.0 * 1024.0)
    }

    fn payload_mb(&self) -> f64 {
        self.payload_bytes as f64 / (1024.0 * 1024.0)
    }

    fn gb_per_sec(&self) -> f64 {
        let s = self.secs();
        if s > 0.0 {
            self.bytes_read as f64 / s / 1e9
        } else {
            0.0
        }
    }

    fn ms_per_token(&self, steps: usize) -> f64 {
        if steps > 0 {
            self.secs() * 1000.0 / steps as f64
        } else {
            0.0
        }
    }

    fn tokens_per_sec(&self, steps: usize) -> f64 {
        let s = self.secs();
        if s > 0.0 {
            steps as f64 / s
        } else {
            0.0
        }
    }

    fn hit_pct(&self) -> f64 {
        let total = self.hits + self.misses;
        if total > 0 {
            self.hits as f64 * 100.0 / total as f64
        } else {
            0.0
        }
    }
}

fn replay_gguf_plan(
    model: &GgufModel,
    reader: &mut DirectUringReader,
    scratch: &mut Vec<AlignedBuf>,
    plan: &[(u32, Vec<u32>)],
    cache_bytes: usize,
) -> Result<IoRun> {
    let mut cache = ExpertCache::new(cache_bytes);
    let mut run = IoRun::default();
    let mut slices: Vec<FileSlice> = Vec::new();
    let start = Instant::now();

    for (layer, experts) in plan {
        slices.clear();
        for &expert in experts {
            run.experts += 1;
            let slices_for_expert = model
                .experts
                .expert_slices(*layer, expert)
                .ok_or_else(|| anyhow!("missing expert slices for layer {layer}, expert {expert}"))?;
            let key = ExpertKey {
                layer: *layer,
                expert,
            };
            let (hit, _) = cache.touch_with_evicted(key, slices_for_expert.total_len() as usize);
            if hit {
                run.hits += 1;
                continue;
            }
            run.misses += 1;
            run.payload_bytes += slices_for_expert.total_len();
            run.sqes += 3;
            slices.extend_from_slice(&slices_for_expert.as_array());
        }
        if !slices.is_empty() {
            run.bytes_read += reader.read_slices(&slices, scratch)?;
        }
    }

    run.elapsed = start.elapsed();
    run.bursts = run.sqes;
    run.blocks = run.misses;
    Ok(run)
}

fn replay_oxf_plan(
    oxf: &OxfFile,
    reader: &mut DirectUringReader,
    scratch: &mut Vec<AlignedBuf>,
    plan: &[(u32, Vec<u32>)],
    cache_bytes: usize,
) -> Result<IoRun> {
    let mut cache = ExpertCache::new(cache_bytes);
    let mut run = IoRun::default();
    let start = Instant::now();

    for (layer, experts) in plan {
        let mut slices: Vec<FileSlice> = Vec::with_capacity(experts.len());
        for &expert in experts {
            run.experts += 1;
            let key = ExpertKey {
                layer: *layer,
                expert,
            };
            let slot = oxf
                .slot(*layer, expert)
                .ok_or_else(|| anyhow!(".oxf is missing layer {layer}, expert {expert}"))?;
            if slot.slot_index >= oxf.header.expert_count {
                bail!(
                    ".oxf slot for layer {layer}, expert {expert} has invalid slot_index {}",
                    slot.slot_index
                );
            }
            let (hit, _) = cache.touch_with_evicted(key, slot.padded_len as usize);
            if hit {
                run.hits += 1;
                continue;
            }
            run.misses += 1;
            run.payload_bytes += slot.payload_len();
            if slot.padded_len > 0 {
                slices.push(FileSlice {
                    offset: slot.offset,
                    len: slot.padded_len as u64,
                });
            }
        }
        if !slices.is_empty() {
            run.blocks += slices.len() as u64;
            let coalesced = coalesce_slices(slices, 0);
            run.bursts += coalesced.len() as u64;
            run.sqes += coalesced.len() as u64;
            run.bytes_read += reader.read_slices(&coalesced, scratch)?;
        }
    }

    run.elapsed = start.elapsed();
    Ok(run)
}

fn build_trace_plan(
    traces: &[(u32, Vec<u32>)],
    active_layers: &[u32],
    steps: usize,
    expert_count: u32,
) -> Vec<(u32, Vec<u32>)> {
    let mut plan = Vec::with_capacity(steps * active_layers.len());
    if traces.is_empty() {
        return plan;
    }
    let mut cursor = 0usize;
    for _ in 0..steps {
        for &layer in active_layers {
            let mut ids = Vec::new();
            for _ in 0..traces.len() {
                let (_, observed) = &traces[cursor % traces.len()];
                cursor += 1;
                let mut filtered: Vec<u32> = observed
                    .iter()
                    .copied()
                    .filter(|&expert| expert < expert_count)
                    .collect();
                filtered.sort_unstable();
                filtered.dedup();
                if !filtered.is_empty() {
                    ids = filtered;
                    break;
                }
            }
            if !ids.is_empty() {
                plan.push((layer, ids));
            }
        }
    }
    plan
}

#[allow(clippy::too_many_arguments)]
fn build_clustered_plan(
    model: &GgufModel,
    active_layers: &[u32],
    top_k: usize,
    cluster_size: usize,
    steps: usize,
    cache_bytes: usize,
    beta: f32,
    seed: u64,
) -> Vec<(u32, Vec<u32>)> {
    let expert_count = model.info.expert_count as usize;
    let mut rng = XorShift64::new(seed);
    let mut cache = ExpertCache::new(cache_bytes);
    let mut logits = vec![0.0f32; expert_count];
    let mut plan = Vec::with_capacity(steps * active_layers.len());

    for _ in 0..steps {
        for &layer in active_layers {
            let hot_start = ((layer as usize).wrapping_mul(17) + 3) % expert_count;
            for (expert, logit) in logits.iter_mut().enumerate() {
                let noise = rng.next_f32() * 0.35;
                let hot = (expert + expert_count - hot_start) % expert_count < cluster_size;
                *logit = noise + if hot { 1.25 } else { 0.0 };
            }
            if beta != 0.0 {
                nudge_router_logits(layer, &mut logits, &cache, beta);
            }
            let selected = select_top_k(&logits, top_k);
            let experts: Vec<u32> = selected.iter().map(|&expert| expert as u32).collect();
            // Mirror the replay cache state so nudged plans match a real run.
            for &expert in &experts {
                let size = model
                    .experts
                    .expert_slices(layer, expert)
                    .map(|s| s.total_len() as usize)
                    .unwrap_or(1);
                let _ = cache.touch(ExpertKey { layer, expert }, size);
            }
            plan.push((layer, experts));
        }
    }
    plan
}

fn print_oxf_phase(label: &str, steps: usize, gguf: &IoRun, oxf: &IoRun) {
    println!();
    println!("{label}");
    println!(
        "  Raw GGUF   : SQEs {:<8} | bursts {:<8} | cache hit {:.1}% ({} hit / {} miss) | read {:.2} MiB | {:.3} GB/s | {:.3} ms/token | {:.1} tok/s",
        gguf.sqes,
        gguf.bursts,
        gguf.hit_pct(),
        gguf.hits,
        gguf.misses,
        gguf.mb_read(),
        gguf.gb_per_sec(),
        gguf.ms_per_token(steps),
        gguf.tokens_per_sec(steps)
    );
    println!(
        "  Packed .oxf: SQEs {:<8} | coalesced bursts {:<8} (from {} fused blocks, {:.2} MiB payload in {:.2} MiB bursts) | cache hit {:.1}% ({} hit / {} miss) | read {:.2} MiB | {:.3} GB/s | {:.3} ms/token | {:.1} tok/s",
        oxf.sqes,
        oxf.bursts,
        oxf.blocks,
        oxf.payload_mb(),
        oxf.mb_read(),
        oxf.hit_pct(),
        oxf.hits,
        oxf.misses,
        oxf.mb_read(),
        oxf.gb_per_sec(),
        oxf.ms_per_token(steps),
        oxf.tokens_per_sec(steps)
    );
    let speedup = if oxf.secs() > 0.0 {
        gguf.secs() / oxf.secs()
    } else {
        0.0
    };
    let io_reduction = if oxf.sqes > 0 {
        gguf.sqes as f64 / oxf.sqes as f64
    } else {
        0.0
    };
    println!(
        "  .oxf speedup vs GGUF: {:.2}x | I/O ops reduced: {:.2}x ({} -> {} SQEs)",
        speedup, io_reduction, gguf.sqes, oxf.sqes
    );
}

/// Head-to-head GGUF vs packed `.oxf` benchmark using io_uring `O_DIRECT`.
///
/// Both formats are opened with `O_DIRECT` and replayed over the exact same
/// expert access sequence (real traces from a profile when available, else a
/// clustered synthetic workload), across cold, LRU, and LRU+nudge phases.
pub fn run_bench_oxf(
    model: &GgufModel,
    gguf_path: &Path,
    oxf_path: &Path,
    profile_path: Option<&Path>,
    cache_mb: usize,
    steps: usize,
    beta: f32,
) -> Result<()> {
    if steps == 0 {
        bail!("steps must be greater than zero");
    }
    let expert_count = model.info.expert_count;
    if expert_count == 0 {
        bail!("model has no MoE experts (expert_count is 0)");
    }
    if model.info.block_count == 0 {
        bail!("model has block_count == 0");
    }

    let oxf = OxfFile::open_header(oxf_path)
        .with_context(|| format!("failed to open .oxf file {}", oxf_path.display()))?;
    if oxf.header.expert_count != expert_count {
        bail!(
            ".oxf expert_count {} does not match model expert_count {expert_count}",
            oxf.header.expert_count
        );
    }
    let first_layer = oxf.header.first_layer;
    let end_layer = first_layer
        .checked_add(oxf.header.num_layers)
        .ok_or_else(|| anyhow!(".oxf layer range overflow"))?;
    let mut active_layers = Vec::with_capacity(oxf.header.num_layers as usize);
    for layer in first_layer..end_layer {
        if !model.experts.has_layer(layer) {
            bail!("model is missing routed MoE layer {layer} packed in .oxf");
        }
        active_layers.push(layer);
    }
    if active_layers.is_empty() {
        bail!(".oxf contains no routed MoE layers");
    }

    let top_k = (model.info.expert_used_count.max(1) as usize).min(expert_count as usize);
    let cluster_size = (top_k * 2 + 1).max(4).min(expert_count as usize);
    let cache_bytes = cache_mb.saturating_mul(1024 * 1024);

    let saved = match profile_path {
        Some(path) => Some(
            load_profile(path)
                .with_context(|| format!("failed to load profile {}", path.display()))?,
        ),
        None => None,
    };
    if let Some(saved) = &saved {
        if saved.expert_count != expert_count {
            eprintln!(
                "warning: profile expert_count {} differs from model expert_count {expert_count}",
                saved.expert_count
            );
        }
    }
    let saved_traces: Vec<(u32, Vec<u32>)> = saved
        .as_ref()
        .map(|profile| profile.traces.clone())
        .unwrap_or_default();
    let trace_plan = build_trace_plan(&saved_traces, &active_layers, steps, expert_count);
    let (plan_base, plan_nudge, workload_desc) = if !trace_plan.is_empty() {
        let desc = format!(
            "real observed router traces ({} saved, replayed cyclically)",
            saved_traces.len()
        );
        let nudged = trace_plan.clone();
        (trace_plan, nudged, desc)
    } else {
        let base = build_clustered_plan(
            model,
            &active_layers,
            top_k,
            cluster_size,
            steps,
            cache_bytes,
            0.0,
            0xB_B1A5E_5EED,
        );
        let nudged = if beta != 0.0 {
            build_clustered_plan(
                model,
                &active_layers,
                top_k,
                cluster_size,
                steps,
                cache_bytes,
                beta,
                0xB_B1A5E_5EED,
            )
        } else {
            base.clone()
        };
        (base, nudged, "synthetic clustered workload".to_string())
    };

    let mut gguf_reader = DirectUringReader::open(gguf_path)
        .with_context(|| format!("failed to open {}", gguf_path.display()))?;
    let mut oxf_reader = DirectUringReader::open(oxf_path)
        .with_context(|| format!("failed to open {}", oxf_path.display()))?;
    if !gguf_reader.direct_io {
        eprintln!(
            "warning: O_DIRECT unavailable for {}; falling back to buffered I/O",
            gguf_path.display()
        );
    }
    if !oxf_reader.direct_io {
        eprintln!(
            "warning: O_DIRECT unavailable for {}; falling back to buffered I/O",
            oxf_path.display()
        );
    }

    let mut gguf_scratch: Vec<AlignedBuf> = Vec::new();
    let mut oxf_scratch: Vec<AlignedBuf> = Vec::new();

    let gguf_cold = replay_gguf_plan(
        model,
        &mut gguf_reader,
        &mut gguf_scratch,
        &plan_base,
        0,
    )?;
    let oxf_cold = replay_oxf_plan(
        &oxf,
        &mut oxf_reader,
        &mut oxf_scratch,
        &plan_base,
        0,
    )?;

    let gguf_lru = replay_gguf_plan(
        model,
        &mut gguf_reader,
        &mut gguf_scratch,
        &plan_base,
        cache_bytes,
    )?;
    let oxf_lru = replay_oxf_plan(
        &oxf,
        &mut oxf_reader,
        &mut oxf_scratch,
        &plan_base,
        cache_bytes,
    )?;

    let gguf_nudge = replay_gguf_plan(
        model,
        &mut gguf_reader,
        &mut gguf_scratch,
        &plan_nudge,
        cache_bytes,
    )?;
    let oxf_nudge = replay_oxf_plan(
        &oxf,
        &mut oxf_reader,
        &mut oxf_scratch,
        &plan_nudge,
        cache_bytes,
    )?;

    println!("oxide-flash .oxf head-to-head benchmark");
    println!("  model: {}", gguf_path.display());
    println!(
        "  oxf:   {} ({} bytes, v{}, page {} B, layers {}..{}, {} layers, {} experts/layer, top_k {})",
        oxf_path.display(),
        oxf.file_size,
        oxf.header.version,
        oxf.header.page_size,
        oxf.header.first_layer,
        end_layer,
        oxf.header.num_layers,
        oxf.header.expert_count,
        oxf.header.expert_used_count
    );
    println!(
        "  .oxf slot table: {} entries at byte {}",
        oxf.header.table_entries, oxf.header.table_offset
    );
    println!(
        "  arch: {}, active MoE layers: {}..{} ({} layers), top_k: {}, experts: {}",
        model.info.arch,
        first_layer,
        end_layer.saturating_sub(1),
        active_layers.len(),
        top_k,
        expert_count
    );
    if let Some(path) = profile_path {
        println!("  profile: {}", path.display());
    }
    println!("  workload: {}", workload_desc);
    println!(
        "  cache: {} MiB, steps: {}, beta: {:.3}",
        cache_mb, steps, beta
    );
    println!(
        "  O_DIRECT: gguf={}, oxf={}",
        gguf_reader.direct_io, oxf_reader.direct_io
    );

    print_oxf_phase(
        "Phase 1: Cold (same access sequence, no cache)",
        steps,
        &gguf_cold,
        &oxf_cold,
    );
    print_oxf_phase(
        "Phase 2: Same access sequence + LRU Cache (beta = 0.0)",
        steps,
        &gguf_lru,
        &oxf_lru,
    );
    print_oxf_phase(
        &format!("Phase 3: LRU Cache + Cache-Aware Nudged Routing (beta = {beta:.3})"),
        steps,
        &gguf_nudge,
        &oxf_nudge,
    );

    Ok(())
}
