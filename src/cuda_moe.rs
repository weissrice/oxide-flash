//! Safe Rust wrapper and scan-resistant Tier-1 VRAM Expert Cache for the
//! fused CUDA `IQ3_S`/`Q4_K` SwiGLU MoE kernel (`csrc/cuda_moe.cu`).

use crate::cache::ExpertKey;
#[cfg(oxide_cuda)]
use crate::cache::LayerBitset;
use crate::moe_compute::{MoeGeometry, SlotPrecision};
use anyhow::{anyhow, bail, Result};
use std::collections::BTreeMap;

/// Maximum number of distinct VRAM slab size classes.
const MAX_VRAM_SLAB_CLASSES: usize = 4;

fn align_up_256(n: usize) -> Result<usize> {
    n.checked_add(255)
        .map(|v| v & !255)
        .ok_or_else(|| anyhow!("expert size overflow while aligning to 256 bytes"))
}

/// Deterministic planned layout for a size-class VRAM slab pool.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub(crate) struct SlabLayout {
    pub class_caps: Vec<usize>,
    pub class_slot_ranges: Vec<(usize, usize)>,
    pub slot_offsets: Vec<usize>,
    pub slot_caps: Vec<usize>,
    pub slot_class: Vec<u8>,
    pub total_slab_bytes: usize,
    pub max_slot_bytes: usize,
}

/// Plan deterministic, 256-byte-aligned, non-overlapping size-class VRAM slabs
/// from a `(payload_bytes, expert_count)` histogram and total `budget_bytes`.
pub(crate) fn plan_vram_slabs(
    budget_bytes: usize,
    size_counts: &[(usize, usize)],
    max_expert_bytes: usize,
) -> Result<SlabLayout> {
    if max_expert_bytes == 0 {
        bail!("max_expert_bytes must be > 0");
    }
    let mut max_cap = align_up_256(max_expert_bytes)?;
    let mut hist: BTreeMap<usize, usize> = BTreeMap::new();
    for &(raw_size, count) in size_counts {
        if raw_size == 0 || count == 0 {
            continue;
        }
        let aligned = align_up_256(raw_size)?;
        if aligned > max_cap {
            max_cap = aligned;
        }
        *hist.entry(aligned).or_insert(0) += count;
    }
    hist.entry(max_cap).or_insert(1);

    let mut classes: Vec<(usize, usize)> = hist.into_iter().collect();
    // Deterministically merge > MAX_VRAM_SLAB_CLASSES by minimizing wasted padding bytes.
    while classes.len() > MAX_VRAM_SLAB_CLASSES {
        let mut best_idx = 0usize;
        let mut best_waste = u128::MAX;
        for i in 0..(classes.len() - 1) {
            let waste = (classes[i + 1].0 - classes[i].0) as u128 * (classes[i].1 as u128);
            if waste < best_waste {
                best_waste = waste;
                best_idx = i;
            }
        }
        let merged_cap = classes[best_idx + 1].0;
        let merged_cnt = classes[best_idx].1.saturating_add(classes[best_idx + 1].1);
        classes[best_idx] = (merged_cap, merged_cnt);
        classes.remove(best_idx + 1);
    }

    let slot_counts: Vec<usize> = if classes.len() == 1 {
        vec![budget_bytes / classes[0].0.max(1)]
    } else {
        // Reserve minimum slots per class: prefer min(8, count), relax to 1 if tight,
        // or collapse to uniform max_cap if budget cannot fit 1 slot per class.
        let mut mins: Vec<usize> = classes.iter().map(|&(_, c)| c.min(8).max(1)).collect();
        let min_bytes = |ms: &[usize]| -> Option<usize> {
            let mut sum = 0usize;
            for (i, &m) in ms.iter().enumerate() {
                sum = sum.checked_add(m.checked_mul(classes[i].0)?)?;
            }
            Some(sum)
        };
        if min_bytes(&mins).map_or(true, |b| b > budget_bytes) {
            mins.fill(1);
        }
        if min_bytes(&mins).map_or(true, |b| b > budget_bytes) {
            classes = vec![(max_cap, 1)];
            vec![budget_bytes / max_cap.max(1)]
        } else {
            let reserved = min_bytes(&mins).unwrap_or(0);
            let rem = budget_bytes.saturating_sub(reserved);
            let total_weight: u128 = classes
                .iter()
                .map(|&(cap, cnt)| (cap as u128) * (cnt as u128))
                .sum::<u128>()
                .max(1);
            let mut counts = mins;
            let mut used = reserved;
            for (i, &(cap, cnt)) in classes.iter().enumerate() {
                let share = (rem as u128) * ((cap as u128) * (cnt as u128)) / total_weight;
                let extra = (share as usize) / cap.max(1);
                counts[i] += extra;
                used += extra * cap;
            }
            // Spend leftover bytes greedily on the smallest fitting class (preferring
            // classes that haven't yet exceeded their model expert count).
            let mut leftover = budget_bytes.saturating_sub(used);
            while leftover >= classes[0].0 {
                let pick = classes
                    .iter()
                    .enumerate()
                    .find(|&(i, &(cap, cnt))| cap <= leftover && counts[i] < cnt)
                    .or_else(|| {
                        classes
                            .iter()
                            .enumerate()
                            .find(|&(_, &(cap, _))| cap <= leftover)
                    })
                    .map(|(i, _)| i);
                let Some(i) = pick else { break };
                counts[i] += 1;
                leftover -= classes[i].0;
            }
            counts
        }
    };

    // Drop any zero-slot classes (should not happen except tiny budgets)
    let mut final_classes: Vec<(usize, usize)> = Vec::with_capacity(classes.len());
    for (i, &(cap, _)) in classes.iter().enumerate() {
        if slot_counts[i] > 0 {
            final_classes.push((cap, slot_counts[i]));
        }
    }
    let num_slots: usize = final_classes.iter().map(|&(_, n)| n).sum();
    if num_slots < 8 {
        bail!(
            "vram-cache-mb ({:.1} MiB) too small: fits only {num_slots} expert slots (need >= 8)",
            budget_bytes as f64 / (1024.0 * 1024.0)
        );
    }

    let mut class_caps = Vec::with_capacity(final_classes.len());
    let mut class_slot_ranges = Vec::with_capacity(final_classes.len());
    let mut slot_offsets = Vec::with_capacity(num_slots);
    let mut slot_caps = Vec::with_capacity(num_slots);
    let mut slot_class = Vec::with_capacity(num_slots);
    let mut offset = 0usize;
    let mut slot_idx = 0usize;
    for (c_idx, &(cap, count)) in final_classes.iter().enumerate() {
        class_caps.push(cap);
        let start = slot_idx;
        for _ in 0..count {
            slot_offsets.push(offset);
            slot_caps.push(cap);
            slot_class.push(c_idx as u8);
            offset = offset
                .checked_add(cap)
                .ok_or_else(|| anyhow!("VRAM slab offset overflow"))?;
            slot_idx += 1;
        }
        class_slot_ranges.push((start, slot_idx));
    }
    let max_slot_bytes = *class_caps.last().unwrap_or(&max_cap);
    Ok(SlabLayout {
        class_caps,
        class_slot_ranges,
        slot_offsets,
        slot_caps,
        slot_class,
        total_slab_bytes: offset,
        max_slot_bytes,
    })
}

#[cfg(oxide_cuda)]
use crate::quant::IQ3S_GRID;
#[cfg(oxide_cuda)]
use std::collections::HashMap;
#[cfg(oxide_cuda)]
use std::ffi::c_void;

#[cfg(oxide_cuda)]
extern "C" {
    fn oxide_cuda_moe_create(
        iq3s_grid_512: *const u32,
        num_slots: usize,
        slot_offsets: *const usize,
        slot_caps: *const usize,
        total_slab_bytes: usize,
        max_expert_bytes: usize,
        max_hidden: usize,
        max_inter: usize,
    ) -> *mut c_void;

    fn oxide_cuda_moe_destroy(ctx: *mut c_void);

    fn oxide_cuda_moe_upload_slot(
        ctx: *mut c_void,
        slot_idx: usize,
        host_data: *const u8,
        bytes: usize,
    ) -> bool;

    fn oxide_cuda_moe_get_stage_buffers(
        ctx: *mut c_void,
        ptr0: *mut *mut u8,
        ptr1: *mut *mut u8,
        buf_bytes: *mut usize,
    ) -> bool;

    fn oxide_cuda_moe_acquire_stage(
        ctx: *mut c_void,
        out_idx: *mut i32,
        out_ptr: *mut *mut u8,
    ) -> bool;

    fn oxide_cuda_moe_release_stage(ctx: *mut c_void, stage_idx: i32);

    fn oxide_cuda_moe_commit_stage_upload(
        ctx: *mut c_void,
        slot_idx: usize,
        stage_idx: i32,
        bytes: usize,
    ) -> bool;

    fn oxide_cuda_moe_launch_async(
        ctx: *mut c_void,
        slot_indices: *const u32,
        weights: *const f32,
        k: i32,
        x_host: *const f32,
        hidden_dim: i32,
        inter_dim: i32,
        gate_ttype: u32,
        up_ttype: u32,
        down_ttype: u32,
        gate_len: usize,
        up_len: usize,
    ) -> bool;

    fn oxide_cuda_moe_launch_mixed_async(
        ctx: *mut c_void,
        slot_indices: *const u32,
        weights: *const f32,
        k: i32,
        x_host: *const f32,
        hidden_dim: i32,
        inter_dim: i32,
        gate_ttypes: *const u32,
        up_ttypes: *const u32,
        down_ttypes: *const u32,
        gate_lens: *const usize,
        up_lens: *const usize,
    ) -> bool;

    fn oxide_cuda_moe_forward_mixed(
        ctx: *mut c_void,
        slot_indices: *const u32,
        weights: *const f32,
        k: i32,
        x_host: *const f32,
        out_host: *mut f32,
        hidden_dim: i32,
        inter_dim: i32,
        gate_ttypes: *const u32,
        up_ttypes: *const u32,
        down_ttypes: *const u32,
        gate_lens: *const usize,
        up_lens: *const usize,
    ) -> bool;

    fn oxide_cuda_moe_launch_batched_mixed_async(
        ctx: *mut c_void,
        unique_slots: *const u32,
        unique_tok_masks: *const u32,
        unique_pair_offs: *const u16,
        num_unique: i32,
        pair_toks: *const u8,
        pair_weights: *const f32,
        num_pairs: i32,
        x_batched_host: *const f32,
        n_tokens: i32,
        hidden_dim: i32,
        inter_dim: i32,
        u_gate_ttypes: *const u32,
        u_up_ttypes: *const u32,
        u_down_ttypes: *const u32,
        u_gate_lens: *const usize,
        u_up_lens: *const usize,
    ) -> bool;

    fn oxide_cuda_moe_finish(
        ctx: *mut c_void,
        out_host: *mut f32,
        hidden_dim: i32,
        accumulate: bool,
    ) -> bool;

    fn oxide_cuda_moe_forward(
        ctx: *mut c_void,
        slot_indices: *const u32,
        weights: *const f32,
        k: i32,
        x_host: *const f32,
        out_host: *mut f32,
        hidden_dim: i32,
        inter_dim: i32,
        gate_ttype: u32,
        up_ttype: u32,
        down_ttype: u32,
        gate_len: usize,
        up_len: usize,
    ) -> bool;

    fn oxide_cuda_moe_launch_batched_async(
        ctx: *mut c_void,
        unique_slots: *const u32,
        unique_tok_masks: *const u32,
        unique_pair_offs: *const u16,
        num_unique: i32,
        pair_toks: *const u8,
        pair_weights: *const f32,
        num_pairs: i32,
        x_batched_host: *const f32,
        n_tokens: i32,
        hidden_dim: i32,
        inter_dim: i32,
        gate_ttype: u32,
        up_ttype: u32,
        down_ttype: u32,
        gate_len: usize,
        up_len: usize,
    ) -> bool;

    fn oxide_cuda_moe_finish_batched(
        ctx: *mut c_void,
        out_batched_host: *mut f32,
        n_tokens: i32,
        hidden_dim: i32,
        accumulate: bool,
    ) -> bool;

    fn oxide_cuda_free_vram_bytes() -> usize;

    fn oxide_cuda_moe_begin_d2h(
        ctx: *mut c_void,
        stream_ptr: *mut c_void,
        x_dev: *const f32,
        ids_dev: *const i32,
        probs_dev: *const f32,
        hidden_dim: i32,
        n_used: i32,
        n_expert: i32,
        out_h_x: *mut *const f32,
        out_h_ids: *mut *const i32,
        out_h_probs: *mut *const f32,
    ) -> bool;

    fn oxide_cuda_moe_wait_d2h(ctx: *mut c_void) -> bool;

    fn oxide_cuda_moe_launch_direct_mixed_async(
        ctx: *mut c_void,
        stream_ptr: *mut c_void,
        x_dev: *const f32,
        dst_dev: *mut f32,
        accumulate: bool,
        slot_indices: *const u32,
        weights: *const f32,
        k: i32,
        hidden_dim: i32,
        inter_dim: i32,
        gate_ttypes: *const u32,
        up_ttypes: *const u32,
        down_ttypes: *const u32,
        gate_lens: *const usize,
        up_lens: *const usize,
    ) -> bool;

    fn oxide_cuda_moe_acquire_cpu_out(ctx: *mut c_void, hidden_dim: i32) -> *mut f32;

    fn oxide_cuda_moe_commit_cpu_out(
        ctx: *mut c_void,
        stream_ptr: *mut c_void,
        dst_dev: *mut f32,
        hidden_dim: i32,
        accumulate: bool,
    ) -> bool;

    fn oxide_cuda_moe_zero_dev(stream_ptr: *mut c_void, dst_dev: *mut f32, n_floats: i32) -> bool;

    fn oxide_cuda_moe_d2h_sync(
        stream_ptr: *mut c_void,
        dev_src: *const c_void,
        host_dst: *mut c_void,
        bytes: usize,
    ) -> bool;

    fn oxide_cuda_moe_h2d_sync(
        stream_ptr: *mut c_void,
        host_src: *const c_void,
        dev_dst: *mut c_void,
        bytes: usize,
    ) -> bool;
}

#[cfg(oxide_cuda)]
pub fn cuda_zero_dev(stream: *mut std::ffi::c_void, dst_dev: *mut f32, n_floats: usize) -> Result<()> {
    if n_floats == 0 {
        return Ok(());
    }
    let ok = unsafe { oxide_cuda_moe_zero_dev(stream, dst_dev, n_floats as i32) };
    if !ok {
        bail!("oxide_cuda_moe_zero_dev failed");
    }
    Ok(())
}

#[cfg(oxide_cuda)]
pub fn cuda_d2h_sync<T>(
    stream: *mut std::ffi::c_void,
    dev_src: *const T,
    host_dst: &mut [T],
) -> Result<()> {
    let bytes = std::mem::size_of_val(host_dst);
    if bytes == 0 {
        return Ok(());
    }
    let ok = unsafe {
        oxide_cuda_moe_d2h_sync(
            stream,
            dev_src as *const c_void,
            host_dst.as_mut_ptr() as *mut c_void,
            bytes,
        )
    };
    if !ok {
        bail!("oxide_cuda_moe_d2h_sync failed");
    }
    Ok(())
}

#[cfg(oxide_cuda)]
pub fn cuda_h2d_sync<T>(
    stream: *mut std::ffi::c_void,
    host_src: &[T],
    dev_dst: *mut T,
) -> Result<()> {
    let bytes = std::mem::size_of_val(host_src);
    if bytes == 0 {
        return Ok(());
    }
    let ok = unsafe {
        oxide_cuda_moe_h2d_sync(
            stream,
            host_src.as_ptr() as *const c_void,
            dev_dst as *mut c_void,
            bytes,
        )
    };
    if !ok {
        bail!("oxide_cuda_moe_h2d_sync failed");
    }
    Ok(())
}

/// Query currently free GPU VRAM in bytes (0 if CUDA is unavailable).
#[cfg(oxide_cuda)]
pub fn cuda_free_vram_bytes() -> usize {
    unsafe { oxide_cuda_free_vram_bytes() }
}

#[cfg(oxide_cuda)]
struct VramEntry {
    slot: u32,
    class_idx: u8,
    last_used: u64,
    hits: u16,
}

#[cfg(oxide_cuda)]
struct SlabClass {
    cap: usize,
    slot_range: (usize, usize),
    free_slots: Vec<u32>,
    hit_counts: std::collections::BTreeMap<u16, u32>,
}

/// Tier-1 GPU VRAM slab cache + fused CUDA SwiGLU MoE executor.
#[cfg(oxide_cuda)]
pub struct VramExpertPool {
    ctx: *mut c_void,
    num_slots: usize,
    max_slot_bytes: usize,
    total_slab_bytes: usize,
    stage_bytes: usize,
    tick: u64,
    entries: HashMap<ExpertKey, VramEntry>,
    resident: LayerBitset,
    classes: Vec<SlabClass>,
    slot_caps: Vec<usize>,
    /// Contiguous L1-resident slot metadata mirroring `entries` for fast exact eviction scans.
    slot_keys: Vec<Option<ExpertKey>>,
    slot_hits: Vec<u16>,
    slot_last_used: Vec<u64>,
    pub vram_hits: u64,
    pub vram_misses: u64,
    pub vram_uploads: u64,
    pub vram_evictions: u64,
    pub vram_bytes_uploaded: u64,
    slot_precisions: Vec<Option<SlotPrecision>>,
    scratch_gate_ttypes: Vec<u32>,
    scratch_up_ttypes: Vec<u32>,
    scratch_down_ttypes: Vec<u32>,
    scratch_gate_lens: Vec<usize>,
    scratch_up_lens: Vec<usize>,
}

#[cfg(oxide_cuda)]
unsafe impl Send for VramExpertPool {}

#[cfg(oxide_cuda)]
impl VramExpertPool {
    #[allow(dead_code)]
    pub fn new(
        vram_budget_mb: usize,
        max_expert_bytes: usize,
        max_hidden: usize,
        max_inter: usize,
    ) -> Result<Self> {
        Self::new_with_size_histogram(
            vram_budget_mb,
            &[(max_expert_bytes, 1)],
            max_expert_bytes,
            max_hidden,
            max_inter,
        )
    }

    pub fn new_with_size_histogram(
        vram_budget_mb: usize,
        size_counts: &[(usize, usize)],
        max_expert_bytes: usize,
        max_hidden: usize,
        max_inter: usize,
    ) -> Result<Self> {
        let budget_bytes = vram_budget_mb.saturating_mul(1024 * 1024);
        let layout = plan_vram_slabs(budget_bytes, size_counts, max_expert_bytes)?;
        let stage_source = max_expert_bytes.max(layout.max_slot_bytes);
        let aligned_stage = stage_source
            .checked_add(4095)
            .map(|v| v & !4095)
            .ok_or_else(|| anyhow!("max_expert_bytes overflow while aligning staging buffer"))?;
        let num_slots = layout.slot_offsets.len();

        let ctx = unsafe {
            oxide_cuda_moe_create(
                IQ3S_GRID.as_ptr(),
                num_slots,
                layout.slot_offsets.as_ptr(),
                layout.slot_caps.as_ptr(),
                layout.total_slab_bytes,
                stage_source,
                max_hidden,
                max_inter,
            )
        };
        if ctx.is_null() {
            bail!(
                "oxide_cuda_moe_create failed (requested {} slots across {} classes = {:.1} MiB VRAM)",
                num_slots,
                layout.class_caps.len(),
                layout.total_slab_bytes as f64 / (1024.0 * 1024.0)
            );
        }

        let classes = layout
            .class_caps
            .iter()
            .zip(layout.class_slot_ranges.iter())
            .map(|(&cap, &(start, end))| SlabClass {
                cap,
                slot_range: (start, end),
                free_slots: (start as u32..end as u32).rev().collect(),
                hit_counts: std::collections::BTreeMap::new(),
            })
            .collect();

        Ok(Self {
            ctx,
            num_slots,
            max_slot_bytes: layout.max_slot_bytes,
            total_slab_bytes: layout.total_slab_bytes,
            stage_bytes: aligned_stage,
            tick: 0,
            entries: HashMap::with_capacity(num_slots),
            resident: LayerBitset::new(),
            classes,
            slot_caps: layout.slot_caps,
            slot_keys: vec![None; num_slots],
            slot_hits: vec![u16::MAX; num_slots],
            slot_last_used: vec![0; num_slots],
            slot_precisions: vec![None; num_slots],
            scratch_gate_ttypes: Vec::with_capacity(num_slots.max(8)),
            scratch_up_ttypes: Vec::with_capacity(num_slots.max(8)),
            scratch_down_ttypes: Vec::with_capacity(num_slots.max(8)),
            scratch_gate_lens: Vec::with_capacity(num_slots.max(8)),
            scratch_up_lens: Vec::with_capacity(num_slots.max(8)),
            vram_hits: 0,
            vram_misses: 0,
            vram_uploads: 0,
            vram_evictions: 0,
            vram_bytes_uploaded: 0,
        })
    }

    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    /// Maximum expert blob size (bytes) that fits in the largest VRAM slab class.
    pub fn slot_bytes(&self) -> usize {
        self.max_slot_bytes
    }

    /// Maximum 4 KiB-aligned staging size (bytes) for direct NVMe reads into pinned host memory.
    pub fn stage_bytes(&self) -> usize {
        self.stage_bytes
    }

    pub fn release_stage(&mut self, stage_idx: usize) {
        if stage_idx > 1 {
            return;
        }
        unsafe { oxide_cuda_moe_release_stage(self.ctx, stage_idx as i32) };
    }

    fn min_class_for_size(&self, bytes: usize) -> Option<usize> {
        self.classes.iter().position(|c| c.cap >= bytes)
    }

    /// Returns true if at least one free VRAM slot exists that can hold `bytes`.
    pub fn has_free_slot_for(&self, bytes: usize) -> bool {
        let Some(min_c) = self.min_class_for_size(bytes) else {
            return false;
        };
        self.classes[min_c..]
            .iter()
            .any(|c| !c.free_slots.is_empty())
    }

    /// Snapshot of `(class_cap_bytes, free_slot_count)` in ascending class order.
    pub fn free_slot_counts_by_class(&self) -> Vec<(usize, usize)> {
        self.classes
            .iter()
            .map(|c| (c.cap, c.free_slots.len()))
            .collect()
    }

    /// Returns `(resident_payload_bytes, resident_slot_capacity_bytes)`.
    pub fn payload_utilization(&self) -> (u64, u64) {
        let mut payload: u64 = 0;
        let mut cap: u64 = 0;
        for entry in self.entries.values() {
            let slot = entry.slot as usize;
            let slot_cap = self.slot_caps.get(slot).copied().unwrap_or(self.max_slot_bytes) as u64;
            let p = self
                .slot_precisions
                .get(slot)
                .copied()
                .flatten()
                .map(|sp| sp.payload_len() as u64)
                .unwrap_or(slot_cap);
            payload += p;
            cap += slot_cap;
        }
        (payload, cap)
    }

    pub fn allocated_mib(&self) -> f64 {
        self.total_slab_bytes as f64 / (1024.0 * 1024.0)
    }

    #[inline]
    pub fn contains(&self, key: &ExpertKey) -> bool {
        let hit = self.resident.contains(*key);
        debug_assert_eq!(hit, self.entries.contains_key(key));
        hit
    }

    #[inline]
    pub fn resident_layer_words(&self, layer: u32) -> &[u64] {
        self.resident.layer_words(layer)
    }

    fn inc_class_hit(&mut self, class_idx: u8, hits: u16) {
        let class = &mut self.classes[class_idx as usize];
        *class.hit_counts.entry(hits).or_insert(0) += 1;
    }

    fn dec_class_hit(&mut self, class_idx: u8, hits: u16) {
        let class = &mut self.classes[class_idx as usize];
        if let Some(cnt) = class.hit_counts.get_mut(&hits) {
            debug_assert!(*cnt > 0, "hit_counts underflow for class {class_idx} hits {hits}");
            *cnt -= 1;
            if *cnt == 0 {
                class.hit_counts.remove(&hits);
            }
        } else {
            debug_assert!(false, "hit_counts missing for class {class_idx} hits {hits}");
        }
    }

    /// Halve all tracked VRAM hit counts to match TinyLFU periodic aging.
    pub fn decay_hits(&mut self) {
        for entry in self.entries.values_mut() {
            entry.hits >>= 1;
            self.slot_hits[entry.slot as usize] = entry.hits;
        }
        for class in &mut self.classes {
            class.hit_counts.clear();
        }
        for entry in self.entries.values() {
            *self.classes[entry.class_idx as usize]
                .hit_counts
                .entry(entry.hits)
                .or_insert(0) += 1;
        }
    }

    /// Synchronize a resident VRAM entry's hit count with persistent TinyLFU frequency.
    pub fn set_hits(&mut self, key: &ExpertKey, hits: u16) {
        let change = if let Some(entry) = self.entries.get_mut(key) {
            let old_hits = entry.hits;
            if old_hits != hits {
                let class_idx = entry.class_idx;
                entry.hits = hits;
                self.slot_hits[entry.slot as usize] = hits;
                Some((class_idx, old_hits))
            } else {
                None
            }
        } else {
            None
        };
        if let Some((class_idx, old_hits)) = change {
            self.dec_class_hit(class_idx, old_hits);
            self.inc_class_hit(class_idx, hits);
        }
    }

    fn protected_count_in_bucket(
        &self,
        protected: &[ExpertKey],
        class_idx: u8,
        hits: u16,
    ) -> u32 {
        let mut count = 0u32;
        for (i, k) in protected.iter().enumerate() {
            if protected[..i].iter().any(|p| p == k) {
                continue;
            }
            if let Some(entry) = self.entries.get(k) {
                if entry.class_idx == class_idx && entry.hits == hits {
                    count += 1;
                }
            }
        }
        count
    }

    fn min_unprotected_hits_in_class(
        &self,
        class_idx: usize,
        protected: &[ExpertKey],
    ) -> Option<u16> {
        let class = &self.classes[class_idx];
        for (&h, &cnt) in &class.hit_counts {
            let prot_cnt = self.protected_count_in_bucket(protected, class_idx as u8, h);
            if cnt > prot_cnt {
                return Some(h);
            }
        }
        None
    }

    /// Return the lowest `(hits)` among unprotected VRAM slots eligible for `bytes`
    /// (or `None` if an eligible free slot is still available; `Some(u16::MAX)` if
    /// no eligible slot is free or evictable).
    pub fn min_unprotected_hits_for(&self, bytes: usize, protected: &[ExpertKey]) -> Option<u16> {
        let Some(min_c) = self.min_class_for_size(bytes) else {
            return Some(u16::MAX);
        };
        if self.classes[min_c..]
            .iter()
            .any(|c| !c.free_slots.is_empty())
        {
            return None;
        }
        // Prefer evicting from the exact-fit class first so small experts do not
        // crowd out larger classes unless every slot in the exact class is protected.
        if let Some(exact_min) = self.min_unprotected_hits_in_class(min_c, protected) {
            return Some(exact_min);
        }
        let mut spill_min: Option<u16> = None;
        for c in (min_c + 1)..self.classes.len() {
            if let Some(h) = self.min_unprotected_hits_in_class(c, protected) {
                spill_min = Some(match spill_min {
                    Some(m) => m.min(h),
                    None => h,
                });
            }
        }
        Some(spill_min.unwrap_or(u16::MAX))
    }

    /// Backward-compatible wrapper checking the largest slab class.
    #[allow(dead_code)]
    pub fn min_unprotected_hits(&self, protected: &[ExpertKey]) -> Option<u16> {
        self.min_unprotected_hits_for(self.max_slot_bytes, protected)
    }

    /// Select a free slot (exact-fit first, then upward spill) or the coldest
    /// unprotected victim (exact class first, then upward spill) without mutating
    /// pool state until the CUDA upload succeeds.
    fn select_slot_for_upload(
        &self,
        bytes: usize,
        protected: &[ExpertKey],
    ) -> Result<(u32, u8, Option<ExpertKey>)> {
        let min_c = self.min_class_for_size(bytes).ok_or_else(|| {
            anyhow!(
                "upload size {bytes} exceeds max VRAM slot capacity {}",
                self.max_slot_bytes
            )
        })?;
        for c in min_c..self.classes.len() {
            if let Some(&slot) = self.classes[c].free_slots.last() {
                return Ok((slot, c as u8, None));
            }
        }
        // Exact-class eviction first, then upward spill only if exact class is fully protected.
        // Use the class hit-count BTreeMap to find the exact minimum unprotected hit count
        // in O(1), then scan only the contiguous L1-resident `slot_hits[start..end]` slice.
        if let Some(target_hits) = self.min_unprotected_hits_in_class(min_c, protected) {
            let (start, end) = self.classes[min_c].slot_range;
            let mut best: Option<(u32, ExpertKey, u64)> = None;
            for s in start..end {
                if self.slot_hits[s] != target_hits {
                    continue;
                }
                let Some(k) = self.slot_keys[s] else {
                    continue;
                };
                if protected.contains(&k) {
                    continue;
                }
                let lu = self.slot_last_used[s];
                let replace = match best {
                    None => true,
                    Some((_, bk, blu)) => (lu, k.layer, k.expert) < (blu, bk.layer, bk.expert),
                };
                if replace {
                    best = Some((s as u32, k, lu));
                }
            }
            if let Some((slot, k, _)) = best {
                return Ok((slot, min_c as u8, Some(k)));
            }
        }
        // Upward spill: find the minimum hit count across all larger classes.
        let mut spill_best: Option<(u32, u8, ExpertKey, u16, u64)> = None;
        for c in (min_c + 1)..self.classes.len() {
            let Some(target_hits) = self.min_unprotected_hits_in_class(c, protected) else {
                continue;
            };
            if let Some((_, _, _, bh, _)) = spill_best {
                if target_hits > bh {
                    continue;
                }
            }
            let (start, end) = self.classes[c].slot_range;
            for s in start..end {
                if self.slot_hits[s] != target_hits {
                    continue;
                }
                let Some(k) = self.slot_keys[s] else {
                    continue;
                };
                if protected.contains(&k) {
                    continue;
                }
                let lu = self.slot_last_used[s];
                let replace = match spill_best {
                    None => true,
                    Some((_, _, bk, bh, blu)) => {
                        (target_hits, lu, k.layer, k.expert) < (bh, blu, bk.layer, bk.expert)
                    }
                };
                if replace {
                    spill_best = Some((s as u32, c as u8, k, target_hits, lu));
                }
            }
        }
        if let Some((slot, c_idx, k, _, _)) = spill_best {
            return Ok((slot, c_idx, Some(k)));
        }
        bail!("no evictable VRAM slot available for {bytes} bytes")
    }

    fn commit_selected_slot(
        &mut self,
        slot: u32,
        class_idx: u8,
        evicted_victim: Option<ExpertKey>,
    ) {
        if let Some(victim) = evicted_victim {
            let evicted = self.entries.remove(&victim).expect("victim existed");
            self.resident.clear(victim);
            debug_assert_eq!(evicted.slot, slot);
            debug_assert_eq!(evicted.class_idx, class_idx);
            self.dec_class_hit(evicted.class_idx, evicted.hits);
            self.slot_keys[slot as usize] = None;
            self.slot_hits[slot as usize] = u16::MAX;
            self.slot_last_used[slot as usize] = 0;
            self.slot_precisions[slot as usize] = None;
            self.vram_evictions += 1;
        } else {
            let popped = self.classes[class_idx as usize]
                .free_slots
                .pop()
                .expect("selected free slot existed");
            debug_assert_eq!(popped, slot);
        }
    }

    /// Look up an expert in Tier-1 VRAM. Updates recency & frequency on hit.
    pub fn get_slot(&mut self, key: &ExpertKey) -> Option<u32> {
        let hit_change = if let Some(entry) = self.entries.get_mut(key) {
            self.tick = self.tick.wrapping_add(1);
            entry.last_used = self.tick;
            let old_hits = entry.hits;
            let new_hits = entry.hits.saturating_add(1);
            let slot = entry.slot;
            let class_idx = entry.class_idx;
            self.slot_last_used[slot as usize] = self.tick;
            if new_hits != old_hits {
                entry.hits = new_hits;
                self.slot_hits[slot as usize] = new_hits;
                Some((slot, Some((class_idx, old_hits, new_hits))))
            } else {
                Some((slot, None))
            }
        } else {
            None
        };
        match hit_change {
            Some((slot, change)) => {
                if let Some((class_idx, old_hits, new_hits)) = change {
                    self.dec_class_hit(class_idx, old_hits);
                    self.inc_class_hit(class_idx, new_hits);
                }
                self.vram_hits += 1;
                Some(slot)
            }
            None => {
                self.vram_misses += 1;
                None
            }
        }
    }

    /// Upload an expert blob from host RAM into a VRAM slot (evicting the
    /// coldest unprotected VRAM entry if the slab is full).
    #[allow(dead_code)]
    pub fn upload_expert(
        &mut self,
        key: ExpertKey,
        blob: &[u8],
        protected: &[ExpertKey],
        initial_hits: u16,
    ) -> Result<u32> {
        self.upload_expert_impl(key, blob, None, protected, initial_hits)
    }

    pub fn upload_expert_with_precision(
        &mut self,
        key: ExpertKey,
        blob: &[u8],
        precision: SlotPrecision,
        protected: &[ExpertKey],
        initial_hits: u16,
    ) -> Result<u32> {
        self.upload_expert_impl(key, blob, Some(precision), protected, initial_hits)
    }

    fn upload_expert_impl(
        &mut self,
        key: ExpertKey,
        blob: &[u8],
        precision: Option<SlotPrecision>,
        protected: &[ExpertKey],
        initial_hits: u16,
    ) -> Result<u32> {
        if blob.len() > self.max_slot_bytes {
            bail!(
                "upload size {} exceeds max VRAM slot capacity {}",
                blob.len(),
                self.max_slot_bytes
            );
        }
        if let Some(p) = precision {
            if p.payload_len() > blob.len() {
                bail!(
                    "upload size {} smaller than precision payload {}",
                    blob.len(),
                    p.payload_len()
                );
            }
        }
        if let Some(entry) = self.entries.get_mut(&key) {
            let slot = entry.slot;
            let cap = self.slot_caps[slot as usize];
            if blob.len() > cap {
                bail!(
                    "existing VRAM slot {slot} capacity {cap} too small for {} bytes",
                    blob.len()
                );
            }
            if let (Some(recorded), Some(req)) = (self.slot_precisions[slot as usize], precision) {
                if recorded != req {
                    bail!(
                        "existing VRAM slot {slot} precision mismatch: resident {recorded:?} vs requested {req:?}"
                    );
                }
            } else if precision.is_some() {
                self.slot_precisions[slot as usize] = precision;
            }
            self.tick = self.tick.wrapping_add(1);
            entry.last_used = self.tick;
            self.slot_last_used[slot as usize] = self.tick;
            return Ok(slot);
        }

        let (slot, class_idx, evicted_victim) =
            self.select_slot_for_upload(blob.len(), protected)?;

        let ok = unsafe {
            oxide_cuda_moe_upload_slot(self.ctx, slot as usize, blob.as_ptr(), blob.len())
        };
        if !ok {
            bail!("oxide_cuda_moe_upload_slot failed for slot {slot}");
        }

        self.commit_selected_slot(slot, class_idx, evicted_victim);
        self.tick = self.tick.wrapping_add(1);
        self.entries.insert(
            key,
            VramEntry {
                slot,
                class_idx,
                last_used: self.tick,
                hits: initial_hits,
            },
        );
        self.slot_keys[slot as usize] = Some(key);
        self.slot_hits[slot as usize] = initial_hits;
        self.slot_last_used[slot as usize] = self.tick;
        self.resident.set(key);
        self.inc_class_hit(class_idx, initial_hits);
        self.slot_precisions[slot as usize] = precision;
        self.vram_uploads += 1;
        self.vram_bytes_uploaded += blob.len() as u64;
        Ok(slot)
    }

    #[allow(dead_code)]
    pub fn slot_precision(&self, slot: u32) -> Option<SlotPrecision> {
        self.slot_precisions.get(slot as usize).copied().flatten()
    }

    /// Reject mixed-precision launches whose requested precision disagrees with
    /// the precision recorded when the slot was uploaded or exceeds slot capacity.
    fn validate_slot_precisions(
        &self,
        slot_indices: &[u32],
        precisions: &[SlotPrecision],
    ) -> Result<()> {
        if slot_indices.len() != precisions.len() {
            bail!("mixed-precision launch length mismatch");
        }
        for (i, &slot) in slot_indices.iter().enumerate() {
            let slot_idx = slot as usize;
            let Some(&cap) = self.slot_caps.get(slot_idx) else {
                bail!("mixed-precision launch slot index {slot} out of range");
            };
            if precisions[i].payload_len() > cap {
                bail!(
                    "mixed-precision launch payload {} exceeds slot {slot} capacity {cap}",
                    precisions[i].payload_len()
                );
            }
            if let Some(recorded) = self.slot_precisions.get(slot_idx).copied().flatten() {
                if recorded != precisions[i] {
                    bail!(
                        "mixed-precision launch precision mismatch for slot {slot}: uploaded expert has {recorded:?}, launch requested {:?}",
                        precisions[i]
                    );
                }
            }
        }
        Ok(())
    }

    fn fill_mixed_scratch(&mut self, precisions: &[SlotPrecision]) {
        self.scratch_gate_ttypes.clear();
        self.scratch_up_ttypes.clear();
        self.scratch_down_ttypes.clear();
        self.scratch_gate_lens.clear();
        self.scratch_up_lens.clear();
        self.scratch_gate_ttypes.extend(precisions.iter().map(|p| p.gate_ttype));
        self.scratch_up_ttypes.extend(precisions.iter().map(|p| p.up_ttype));
        self.scratch_down_ttypes.extend(precisions.iter().map(|p| p.down_ttype));
        self.scratch_gate_lens.extend(precisions.iter().map(|p| p.gate_len));
        self.scratch_up_lens.extend(precisions.iter().map(|p| p.up_len));
    }

    /// Return the two CUDA-pinned staging buffers (ptr, capacity bytes) used for
    /// zero-copy NVMe->GPU uploads. The pointers are valid for the pool lifetime.
    pub fn stage_buffers(&self) -> Option<[(*mut u8, usize); 2]> {
        let mut p0: *mut u8 = std::ptr::null_mut();
        let mut p1: *mut u8 = std::ptr::null_mut();
        let mut bytes: usize = 0;
        let ok = unsafe {
            oxide_cuda_moe_get_stage_buffers(self.ctx, &mut p0, &mut p1, &mut bytes)
        };
        if !ok || p0.is_null() || p1.is_null() || bytes == 0 {
            None
        } else {
            Some([(p0, bytes), (p1, bytes)])
        }
    }

    /// Acquire the next pinned staging buffer for a direct NVMe read.
    /// Waits for any in-flight DMA that previously used this buffer.
    /// Returns (stage_idx, ptr, stage_capacity_bytes).
    pub fn acquire_stage(&mut self) -> Result<(usize, *mut u8, usize)> {
        let mut idx: i32 = 0;
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let ok = unsafe { oxide_cuda_moe_acquire_stage(self.ctx, &mut idx, &mut ptr) };
        if !ok || ptr.is_null() || idx < 0 || idx > 1 {
            bail!("oxide_cuda_moe_acquire_stage failed");
        }
        Ok((idx as usize, ptr, self.stage_bytes))
    }

    /// Commit a staging buffer (filled by the caller, e.g. via io_uring read)
    /// as an async H2D upload into a VRAM slot for `key`. Allocates/evicts a slot
    /// like `upload_expert`, then launches cudaMemcpyAsync on the copy stream.
    #[allow(dead_code)]
    pub fn commit_stage_upload(
        &mut self,
        key: ExpertKey,
        stage_idx: usize,
        bytes: usize,
        protected: &[ExpertKey],
        initial_hits: u16,
    ) -> Result<u32> {
        self.commit_stage_upload_impl(key, stage_idx, bytes, None, protected, initial_hits)
    }

    pub fn commit_stage_upload_with_precision(
        &mut self,
        key: ExpertKey,
        stage_idx: usize,
        bytes: usize,
        precision: SlotPrecision,
        protected: &[ExpertKey],
        initial_hits: u16,
    ) -> Result<u32> {
        self.commit_stage_upload_impl(key, stage_idx, bytes, Some(precision), protected, initial_hits)
    }

    fn commit_stage_upload_impl(
        &mut self,
        key: ExpertKey,
        stage_idx: usize,
        bytes: usize,
        precision: Option<SlotPrecision>,
        protected: &[ExpertKey],
        initial_hits: u16,
    ) -> Result<u32> {
        if bytes > self.max_slot_bytes {
            self.release_stage(stage_idx);
            bail!(
                "stage upload size {bytes} exceeds slot capacity {}",
                self.max_slot_bytes
            );
        }
        if let Some(p) = precision {
            if p.payload_len() > bytes {
                self.release_stage(stage_idx);
                bail!(
                    "stage upload size {bytes} smaller than precision payload {}",
                    p.payload_len()
                );
            }
        }

        if let Some(entry) = self.entries.get_mut(&key) {
            let slot = entry.slot;
            let cap = self.slot_caps[slot as usize];
            if bytes > cap {
                self.release_stage(stage_idx);
                bail!(
                    "existing VRAM slot {slot} capacity {cap} too small for staged {bytes} bytes"
                );
            }
            if let (Some(recorded), Some(req)) = (self.slot_precisions[slot as usize], precision) {
                if recorded != req {
                    self.release_stage(stage_idx);
                    bail!(
                        "existing VRAM slot {slot} precision mismatch: resident {recorded:?} vs staged {req:?}"
                    );
                }
            } else if precision.is_some() {
                self.slot_precisions[slot as usize] = precision;
            }
            self.tick = self.tick.wrapping_add(1);
            entry.last_used = self.tick;
            self.slot_last_used[slot as usize] = self.tick;
            self.release_stage(stage_idx);
            return Ok(slot);
        }

        let (slot, class_idx, evicted_victim) = match self.select_slot_for_upload(bytes, protected) {
            Ok(triple) => triple,
            Err(e) => {
                self.release_stage(stage_idx);
                return Err(e);
            }
        };

        let ok = unsafe {
            oxide_cuda_moe_commit_stage_upload(self.ctx, slot as usize, stage_idx as i32, bytes)
        };
        if !ok {
            // C++ commit clears stage_in_use on failure; release is idempotent.
            self.release_stage(stage_idx);
            bail!("oxide_cuda_moe_commit_stage_upload failed for slot {slot}");
        }

        self.commit_selected_slot(slot, class_idx, evicted_victim);
        self.tick = self.tick.wrapping_add(1);
        self.entries.insert(
            key,
            VramEntry {
                slot,
                class_idx,
                last_used: self.tick,
                hits: initial_hits,
            },
        );
        self.slot_keys[slot as usize] = Some(key);
        self.slot_hits[slot as usize] = initial_hits;
        self.slot_last_used[slot as usize] = self.tick;
        self.resident.set(key);
        self.inc_class_hit(class_idx, initial_hits);
        self.slot_precisions[slot as usize] = precision;
        self.vram_uploads += 1;
        self.vram_bytes_uploaded += bytes as u64;
        Ok(slot)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_async(
        &mut self,
        slot_indices: &[u32],
        weights: &[f32],
        x: &[f32],
        geom: &MoeGeometry,
        gate_len: usize,
        up_len: usize,
    ) -> Result<()> {
        if slot_indices.is_empty() {
            return Ok(());
        }
        let ok = unsafe {
            oxide_cuda_moe_launch_async(
                self.ctx,
                slot_indices.as_ptr(),
                weights.as_ptr(),
                slot_indices.len() as i32,
                x.as_ptr(),
                geom.hidden_dim as i32,
                geom.inter_dim as i32,
                geom.gate_ttype,
                geom.up_ttype,
                geom.down_ttype,
                gate_len,
                up_len,
            )
        };
        if !ok {
            bail!("oxide_cuda_moe_launch_async failed");
        }
        Ok(())
    }

    pub fn finish(&mut self, out: &mut [f32], accumulate: bool) -> Result<()> {
        let ok = unsafe {
            oxide_cuda_moe_finish(self.ctx, out.as_mut_ptr(), out.len() as i32, accumulate)
        };
        if !ok {
            bail!("oxide_cuda_moe_finish failed");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_batched_async(
        &mut self,
        unique_slots: &[u32],
        unique_tok_masks: &[u32],
        unique_pair_offs: &[u16],
        pair_toks: &[u8],
        pair_weights: &[f32],
        x_batched: &[f32],
        n_tokens: usize,
        geom: &MoeGeometry,
        gate_len: usize,
        up_len: usize,
    ) -> Result<()> {
        if unique_slots.is_empty() || pair_toks.is_empty() || n_tokens == 0 {
            return Ok(());
        }
        let ok = unsafe {
            oxide_cuda_moe_launch_batched_async(
                self.ctx,
                unique_slots.as_ptr(),
                unique_tok_masks.as_ptr(),
                unique_pair_offs.as_ptr(),
                unique_slots.len() as i32,
                pair_toks.as_ptr(),
                pair_weights.as_ptr(),
                pair_toks.len() as i32,
                x_batched.as_ptr(),
                n_tokens as i32,
                geom.hidden_dim as i32,
                geom.inter_dim as i32,
                geom.gate_ttype,
                geom.up_ttype,
                geom.down_ttype,
                gate_len,
                up_len,
            )
        };
        if !ok {
            bail!("oxide_cuda_moe_launch_batched_async failed");
        }
        Ok(())
    }

    pub fn finish_batched(
        &mut self,
        out_batched: &mut [f32],
        n_tokens: usize,
        hidden_dim: usize,
        accumulate: bool,
    ) -> Result<()> {
        let ok = unsafe {
            oxide_cuda_moe_finish_batched(
                self.ctx,
                out_batched.as_mut_ptr(),
                n_tokens as i32,
                hidden_dim as i32,
                accumulate,
            )
        };
        if !ok {
            bail!("oxide_cuda_moe_finish_batched failed");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mixed_async(
        &mut self,
        slot_indices: &[u32],
        weights: &[f32],
        precisions: &[SlotPrecision],
        x: &[f32],
        geom: &MoeGeometry,
    ) -> Result<()> {
        if slot_indices.is_empty() {
            return Ok(());
        }
        if slot_indices.len() != weights.len() || slot_indices.len() != precisions.len() {
            bail!("mixed-precision launch length mismatch");
        }
        self.validate_slot_precisions(slot_indices, precisions)?;
        self.fill_mixed_scratch(precisions);
        let ok = unsafe {
            oxide_cuda_moe_launch_mixed_async(
                self.ctx,
                slot_indices.as_ptr(),
                weights.as_ptr(),
                slot_indices.len() as i32,
                x.as_ptr(),
                geom.hidden_dim as i32,
                geom.inter_dim as i32,
                self.scratch_gate_ttypes.as_ptr(),
                self.scratch_up_ttypes.as_ptr(),
                self.scratch_down_ttypes.as_ptr(),
                self.scratch_gate_lens.as_ptr(),
                self.scratch_up_lens.as_ptr(),
            )
        };
        if !ok {
            bail!("oxide_cuda_moe_launch_mixed_async failed");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_batched_mixed_async(
        &mut self,
        unique_slots: &[u32],
        unique_tok_masks: &[u32],
        unique_pair_offs: &[u16],
        pair_toks: &[u8],
        pair_weights: &[f32],
        precisions: &[SlotPrecision],
        x_batched: &[f32],
        n_tokens: usize,
        geom: &MoeGeometry,
    ) -> Result<()> {
        if unique_slots.is_empty() || pair_toks.is_empty() || n_tokens == 0 {
            return Ok(());
        }
        if unique_slots.len() != unique_tok_masks.len()
            || unique_slots.len() != unique_pair_offs.len()
            || unique_slots.len() != precisions.len()
        {
            bail!("mixed-precision batched launch length mismatch");
        }
        self.validate_slot_precisions(unique_slots, precisions)?;
        self.fill_mixed_scratch(precisions);
        let ok = unsafe {
            oxide_cuda_moe_launch_batched_mixed_async(
                self.ctx,
                unique_slots.as_ptr(),
                unique_tok_masks.as_ptr(),
                unique_pair_offs.as_ptr(),
                unique_slots.len() as i32,
                pair_toks.as_ptr(),
                pair_weights.as_ptr(),
                pair_toks.len() as i32,
                x_batched.as_ptr(),
                n_tokens as i32,
                geom.hidden_dim as i32,
                geom.inter_dim as i32,
                self.scratch_gate_ttypes.as_ptr(),
                self.scratch_up_ttypes.as_ptr(),
                self.scratch_down_ttypes.as_ptr(),
                self.scratch_gate_lens.as_ptr(),
                self.scratch_up_lens.as_ptr(),
            )
        };
        if !ok {
            bail!("oxide_cuda_moe_launch_batched_mixed_async failed");
        }
        Ok(())
    }

    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_mixed(
        &mut self,
        slot_indices: &[u32],
        weights: &[f32],
        precisions: &[SlotPrecision],
        x: &[f32],
        out: &mut [f32],
        geom: &MoeGeometry,
    ) -> Result<()> {
        if slot_indices.is_empty() {
            out.fill(0.0);
            return Ok(());
        }
        if slot_indices.len() != weights.len() || slot_indices.len() != precisions.len() {
            bail!("mixed-precision launch length mismatch");
        }
        self.validate_slot_precisions(slot_indices, precisions)?;
        self.fill_mixed_scratch(precisions);
        let ok = unsafe {
            oxide_cuda_moe_forward_mixed(
                self.ctx,
                slot_indices.as_ptr(),
                weights.as_ptr(),
                slot_indices.len() as i32,
                x.as_ptr(),
                out.as_mut_ptr(),
                geom.hidden_dim as i32,
                geom.inter_dim as i32,
                self.scratch_gate_ttypes.as_ptr(),
                self.scratch_up_ttypes.as_ptr(),
                self.scratch_down_ttypes.as_ptr(),
                self.scratch_gate_lens.as_ptr(),
                self.scratch_up_lens.as_ptr(),
            )
        };
        if !ok {
            bail!("oxide_cuda_moe_forward_mixed failed");
        }
        Ok(())
    }

    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer(
        &mut self,
        slot_indices: &[u32],
        weights: &[f32],
        x: &[f32],
        out: &mut [f32],
        geom: &MoeGeometry,
        gate_len: usize,
        up_len: usize,
    ) -> Result<()> {
        if slot_indices.is_empty() {
            out.fill(0.0);
            return Ok(());
        }
        let ok = unsafe {
            oxide_cuda_moe_forward(
                self.ctx,
                slot_indices.as_ptr(),
                weights.as_ptr(),
                slot_indices.len() as i32,
                x.as_ptr(),
                out.as_mut_ptr(),
                geom.hidden_dim as i32,
                geom.inter_dim as i32,
                geom.gate_ttype,
                geom.up_ttype,
                geom.down_ttype,
                gate_len,
                up_len,
            )
        };
        if !ok {
            bail!("oxide_cuda_moe_forward failed");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn begin_d2h_inputs(
        &mut self,
        stream: *mut std::ffi::c_void,
        x_dev: *const f32,
        ids_dev: *const i32,
        probs_dev: *const f32,
        hidden_dim: usize,
        n_used: usize,
        n_expert: usize,
    ) -> Result<(*const f32, *const i32, *const f32)> {
        let mut h_x: *const f32 = std::ptr::null();
        let mut h_ids: *const i32 = std::ptr::null();
        let mut h_probs: *const f32 = std::ptr::null();
        let ok = unsafe {
            oxide_cuda_moe_begin_d2h(
                self.ctx,
                stream,
                x_dev,
                ids_dev,
                probs_dev,
                hidden_dim as i32,
                n_used as i32,
                n_expert as i32,
                &mut h_x,
                &mut h_ids,
                &mut h_probs,
            )
        };
        if !ok || h_x.is_null() || h_ids.is_null() || h_probs.is_null() {
            bail!("oxide_cuda_moe_begin_d2h failed");
        }
        Ok((h_x, h_ids, h_probs))
    }

    pub fn wait_d2h_inputs(&mut self) -> Result<()> {
        let ok = unsafe { oxide_cuda_moe_wait_d2h(self.ctx) };
        if !ok {
            bail!("oxide_cuda_moe_wait_d2h failed");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_direct_mixed_async(
        &mut self,
        stream: *mut std::ffi::c_void,
        x_dev: *const f32,
        dst_dev: *mut f32,
        accumulate: bool,
        slot_indices: &[u32],
        weights: &[f32],
        precisions: &[SlotPrecision],
        geom: &MoeGeometry,
    ) -> Result<()> {
        if slot_indices.is_empty() {
            return Ok(());
        }
        if slot_indices.len() != weights.len() || slot_indices.len() != precisions.len() {
            bail!("mixed-precision direct launch length mismatch");
        }
        self.validate_slot_precisions(slot_indices, precisions)?;
        self.fill_mixed_scratch(precisions);
        let ok = unsafe {
            oxide_cuda_moe_launch_direct_mixed_async(
                self.ctx,
                stream,
                x_dev,
                dst_dev,
                accumulate,
                slot_indices.as_ptr(),
                weights.as_ptr(),
                slot_indices.len() as i32,
                geom.hidden_dim as i32,
                geom.inter_dim as i32,
                self.scratch_gate_ttypes.as_ptr(),
                self.scratch_up_ttypes.as_ptr(),
                self.scratch_down_ttypes.as_ptr(),
                self.scratch_gate_lens.as_ptr(),
                self.scratch_up_lens.as_ptr(),
            )
        };
        if !ok {
            bail!("oxide_cuda_moe_launch_direct_mixed_async failed");
        }
        Ok(())
    }

    pub fn acquire_cpu_out(&mut self, hidden_dim: usize) -> Result<*mut f32> {
        let ptr = unsafe { oxide_cuda_moe_acquire_cpu_out(self.ctx, hidden_dim as i32) };
        if ptr.is_null() {
            bail!("oxide_cuda_moe_acquire_cpu_out failed");
        }
        Ok(ptr)
    }

    pub fn commit_cpu_out(
        &mut self,
        stream: *mut std::ffi::c_void,
        dst_dev: *mut f32,
        hidden_dim: usize,
        accumulate: bool,
    ) -> Result<()> {
        let ok = unsafe {
            oxide_cuda_moe_commit_cpu_out(
                self.ctx,
                stream,
                dst_dev,
                hidden_dim as i32,
                accumulate,
            )
        };
        if !ok {
            bail!("oxide_cuda_moe_commit_cpu_out failed");
        }
        Ok(())
    }
}

#[cfg(oxide_cuda)]
impl Drop for VramExpertPool {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                oxide_cuda_moe_destroy(self.ctx);
            }
            self.ctx = std::ptr::null_mut();
        }
    }
}

#[cfg(oxide_cuda)]
#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe_compute::forward_expert;
    use crate::moe_compute::forward_expert_with_precision;
    use crate::quant::{
        row_bytes_for, TTYPE_IQ2_S, TTYPE_IQ3_S, TTYPE_IQ3_XXS, TTYPE_IQ4_NL, TTYPE_IQ4_XS,
        TTYPE_Q2_K, TTYPE_Q3_K, TTYPE_Q4_K, TTYPE_Q5_K, TTYPE_Q6_K, TTYPE_Q8_0,
    };

    fn make_fake_blob(seed: u64, bytes: usize) -> Vec<u8> {
        let mut state = seed;
        let mut out = vec![0u8; bytes];
        for b in &mut out {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (state >> 56) as u8;
        }
        out
    }

    fn set_safe_f16_scales(blob: &mut [u8], block_bytes: usize, has_dmin: bool) {
        // Set f16 scale = 0x2c00 (0.0625) so random blocks never produce NaN/Inf.
        let mut off = 0usize;
        while off + block_bytes <= blob.len() {
            blob[off] = 0x00;
            blob[off + 1] = 0x2c;
            if has_dmin {
                blob[off + 2] = 0x00;
                blob[off + 3] = 0x28; // 0.03125
            }
            off += block_bytes;
        }
    }

    #[test]
    fn cuda_moe_matches_cpu_for_iq3_s_and_q4_k() -> Result<()> {
        let hidden = 512usize;
        let inter = 256usize;
        for &(ttype, blk_bytes, has_dmin) in &[
            (TTYPE_IQ3_S, 110usize, false),
            (TTYPE_Q4_K, 144usize, true),
        ] {
            let geom = MoeGeometry {
                hidden_dim: hidden,
                inter_dim: inter,
                gate_ttype: ttype,
                up_ttype: ttype,
                down_ttype: ttype,
            };
            let gate_len = inter * row_bytes_for(ttype, hidden)?;
            let up_len = inter * row_bytes_for(ttype, hidden)?;
            let down_len = hidden * row_bytes_for(ttype, inter)?;
            let total = gate_len + up_len + down_len;

            let mut blob0 = make_fake_blob(0x1111_2222_3333_4444 + ttype as u64, total);
            let mut blob1 = make_fake_blob(0x5555_6666_7777_8888 + ttype as u64, total);
            set_safe_f16_scales(&mut blob0[..gate_len], blk_bytes, has_dmin);
            set_safe_f16_scales(&mut blob0[gate_len..gate_len + up_len], blk_bytes, has_dmin);
            set_safe_f16_scales(&mut blob0[gate_len + up_len..], blk_bytes, has_dmin);
            set_safe_f16_scales(&mut blob1[..gate_len], blk_bytes, has_dmin);
            set_safe_f16_scales(&mut blob1[gate_len..gate_len + up_len], blk_bytes, has_dmin);
            set_safe_f16_scales(&mut blob1[gate_len + up_len..], blk_bytes, has_dmin);

            let x: Vec<f32> = (0..hidden)
                .map(|i| ((i as f32 * 0.037).sin()) * 0.5)
                .collect();
            let weights = [0.65f32, 0.35f32];

            let mut cpu_out = vec![0.0f32; hidden];
            forward_expert(&blob0, &geom, &x, weights[0], &mut cpu_out)?;
            forward_expert(&blob1, &geom, &x, weights[1], &mut cpu_out)?;

            let mut pool = VramExpertPool::new(16, total, hidden, inter)?;
            let k0 = ExpertKey { layer: 20, expert: 0 };
            let k1 = ExpertKey { layer: 20, expert: 1 };
            let s0 = pool.upload_expert(k0, &blob0, &[], 0)?;
            let s1 = pool.upload_expert(k1, &blob1, &[k0], 0)?;

            let mut gpu_out = vec![0.0f32; hidden];
            pool.forward_layer(&[s0, s1], &weights, &x, &mut gpu_out, &geom, gate_len, up_len)?;

            let mut max_diff = 0.0f32;
            let mut max_mag = 0.0f32;
            for i in 0..hidden {
                max_diff = max_diff.max((cpu_out[i] - gpu_out[i]).abs());
                max_mag = max_mag.max(cpu_out[i].abs());
            }
            let rel = max_diff / max_mag.max(1e-3);
            assert!(
                rel < 4e-2,
                "CUDA vs CPU mismatch for ttype={ttype}: max_diff={max_diff:.5}, max_mag={max_mag:.5}, rel={rel:.5}"
            );
        }
        Ok(())
    }

    #[test]
    fn cuda_moe_matches_cpu_for_iq4_xs_and_q8_0() -> Result<()> {
        let hidden = 512usize;
        let inter = 256usize;
        for &(ttype, blk_bytes) in &[(TTYPE_IQ4_XS, 136usize), (TTYPE_Q8_0, 34usize)] {
            let geom = MoeGeometry {
                hidden_dim: hidden,
                inter_dim: inter,
                gate_ttype: ttype,
                up_ttype: ttype,
                down_ttype: ttype,
            };
            let gate_len = inter * row_bytes_for(ttype, hidden)?;
            let up_len = inter * row_bytes_for(ttype, hidden)?;
            let down_len = hidden * row_bytes_for(ttype, inter)?;
            let total = gate_len + up_len + down_len;

            let mut blob0 = make_fake_blob(0x1234_5678_9abc_def0u64 ^ ttype as u64, total);
            let mut blob1 = make_fake_blob(0x0fed_cba9_8765_4321u64 ^ ttype as u64, total);
            for blob in [&mut blob0, &mut blob1] {
                if ttype == TTYPE_Q8_0 {
                    // Valid Q8_0 quantizer output is clamped to -127..=127; the
                    // AVX2 Q8_0 x Q8_K reference path relies on the absence of
                    // -128 bytes (which random Q8_0 blobs can otherwise contain).
                    for off in (0..total).step_by(blk_bytes) {
                        for j in 2..34 {
                            if blob[off + j] == 0x80 {
                                blob[off + j] = 0x81;
                            }
                        }
                    }
                }
                set_safe_f16_scales(&mut blob[..gate_len], blk_bytes, false);
                set_safe_f16_scales(&mut blob[gate_len..gate_len + up_len], blk_bytes, false);
                set_safe_f16_scales(&mut blob[gate_len + up_len..], blk_bytes, false);
            }

            let x0: Vec<f32> = (0..hidden)
                .map(|i| ((i as f32 * 0.037).sin()) * 0.5)
                .collect();
            let x1: Vec<f32> = (0..hidden)
                .map(|i| ((i as f32 * 0.051 + 0.7).cos()) * 0.4)
                .collect();
            let weights = [0.65f32, 0.35f32];

            // CPU reference for single-token and T=2.
            let mut cpu_single = vec![0.0f32; hidden];
            forward_expert(&blob0, &geom, &x0, weights[0], &mut cpu_single)?;
            forward_expert(&blob1, &geom, &x0, weights[1], &mut cpu_single)?;

            let mut cpu_batched = vec![0.0f32; 2 * hidden];
            for (tok, x) in [&x0, &x1].iter().enumerate() {
                let dst = &mut cpu_batched[tok * hidden..(tok + 1) * hidden];
                forward_expert(&blob0, &geom, x, weights[0], dst)?;
                forward_expert(&blob1, &geom, x, weights[1], dst)?;
            }

            let mut pool = VramExpertPool::new(16, total, hidden, inter)?;
            assert!(total <= pool.slot_bytes(), "test expert blob must fit a VRAM slot");
            let k0 = ExpertKey { layer: 20, expert: 0 };
            let k1 = ExpertKey { layer: 20, expert: 1 };
            let s0 = pool.upload_expert(k0, &blob0, &[], 0)?;
            let s1 = pool.upload_expert(k1, &blob1, &[k0], 0)?;

            // Single-token path (Q8_1 shared-memory __dp4a kernels).
            let mut gpu_single = vec![0.0f32; hidden];
            pool.forward_layer(&[s0, s1], &weights, &x0, &mut gpu_single, &geom, gate_len, up_len)?;
            let mut max_diff = 0.0f32;
            let mut max_mag = 0.0f32;
            for i in 0..hidden {
                max_diff = max_diff.max((cpu_single[i] - gpu_single[i]).abs());
                max_mag = max_mag.max(cpu_single[i].abs());
            }
            let rel = max_diff / max_mag.max(1e-3);
            assert!(
                rel < 4e-2,
                "single CUDA vs CPU mismatch for ttype={ttype}: max_diff={max_diff:.5}, max_mag={max_mag:.5}, rel={rel:.5}"
            );

            // Batched T=2 path (4-way register-blocked __dp4a kernels).
            let mut x_batched = Vec::with_capacity(2 * hidden);
            x_batched.extend_from_slice(&x0);
            x_batched.extend_from_slice(&x1);
            let unique_slots = [s0, s1];
            let unique_tok_masks = [0b11u32, 0b11u32];
            let unique_pair_offs = [0u16, 2u16];
            let pair_toks = [0u8, 1u8, 0u8, 1u8];
            let pair_weights = [weights[0], weights[0], weights[1], weights[1]];
            let mut gpu_batched = vec![0.0f32; 2 * hidden];
            pool.launch_batched_async(
                &unique_slots,
                &unique_tok_masks,
                &unique_pair_offs,
                &pair_toks,
                &pair_weights,
                &x_batched,
                2,
                &geom,
                gate_len,
                up_len,
            )?;
            pool.finish_batched(&mut gpu_batched, 2, hidden, false)?;

            let mut max_diff = 0.0f32;
            let mut max_mag = 0.0f32;
            for i in 0..2 * hidden {
                max_diff = max_diff.max((cpu_batched[i] - gpu_batched[i]).abs());
                max_mag = max_mag.max(cpu_batched[i].abs());
            }
            let rel = max_diff / max_mag.max(1e-3);
            assert!(
                rel < 4e-2,
                "batched CUDA vs CPU mismatch for ttype={ttype}: max_diff={max_diff:.5}, max_mag={max_mag:.5}, rel={rel:.5}"
            );
        }
        Ok(())
    }

    fn set_safe_scales_at(
        blob: &mut [u8],
        block_bytes: usize,
        d_off: usize,
        dmin_off: Option<usize>,
    ) {
        let mut off = 0usize;
        while off + block_bytes <= blob.len() {
            blob[off + d_off] = 0x00;
            blob[off + d_off + 1] = 0x2c; // 0.0625
            if let Some(m) = dmin_off {
                blob[off + m] = 0x00;
                blob[off + m + 1] = 0x28; // 0.03125
            }
            off += block_bytes;
        }
    }

    #[test]
    fn cuda_moe_matches_cpu_for_q3_k_q5_k_q6_k() -> Result<()> {
        let hidden = 512usize;
        let inter = 256usize;
        for &(ttype, blk_bytes, d_off, dmin_off) in &[
            (TTYPE_Q3_K, 110usize, 108usize, None),
            (TTYPE_Q5_K, 176usize, 0usize, Some(2usize)),
            (TTYPE_Q6_K, 210usize, 208usize, None),
        ] {
            let geom = MoeGeometry {
                hidden_dim: hidden,
                inter_dim: inter,
                gate_ttype: ttype,
                up_ttype: ttype,
                down_ttype: ttype,
            };
            let gate_len = inter * row_bytes_for(ttype, hidden)?;
            let up_len = inter * row_bytes_for(ttype, hidden)?;
            let down_len = hidden * row_bytes_for(ttype, inter)?;
            let total = gate_len + up_len + down_len;

            let mut blob0 = make_fake_blob(0x2468_ace0_1357_9bdfu64 ^ ttype as u64, total);
            let mut blob1 =
                make_fake_blob(0x0fed_cba9_8765_4321u64 ^ ((ttype as u64) << 8), total);
            for blob in [&mut blob0, &mut blob1] {
                if ttype == TTYPE_Q6_K {
                    // Keep the Q6_K per-subblock scales small but valid (i8).
                    for off in (0..total).step_by(blk_bytes) {
                        for j in 192..208 {
                            blob[off + j] = (blob[off + j] % 7) + 1;
                        }
                    }
                }
                set_safe_scales_at(&mut blob[..gate_len], blk_bytes, d_off, dmin_off);
                set_safe_scales_at(
                    &mut blob[gate_len..gate_len + up_len],
                    blk_bytes,
                    d_off,
                    dmin_off,
                );
                set_safe_scales_at(&mut blob[gate_len + up_len..], blk_bytes, d_off, dmin_off);
            }

            let x0: Vec<f32> = (0..hidden)
                .map(|i| ((i as f32 * 0.037).sin()) * 0.5)
                .collect();
            let x1: Vec<f32> = (0..hidden)
                .map(|i| ((i as f32 * 0.051 + 0.7).cos()) * 0.4)
                .collect();
            let weights = [0.65f32, 0.35f32];

            let mut cpu_single = vec![0.0f32; hidden];
            forward_expert(&blob0, &geom, &x0, weights[0], &mut cpu_single)?;
            forward_expert(&blob1, &geom, &x0, weights[1], &mut cpu_single)?;

            let mut cpu_batched = vec![0.0f32; 2 * hidden];
            for (tok, x) in [&x0, &x1].iter().enumerate() {
                let dst = &mut cpu_batched[tok * hidden..(tok + 1) * hidden];
                forward_expert(&blob0, &geom, x, weights[0], dst)?;
                forward_expert(&blob1, &geom, x, weights[1], dst)?;
            }

            let mut pool = VramExpertPool::new(16, total, hidden, inter)?;
            assert!(total <= pool.slot_bytes(), "test expert blob must fit a VRAM slot");
            let k0 = ExpertKey { layer: 21, expert: 0 };
            let k1 = ExpertKey { layer: 21, expert: 1 };
            let s0 = pool.upload_expert(k0, &blob0, &[], 0)?;
            let s1 = pool.upload_expert(k1, &blob1, &[k0], 0)?;

            let mut gpu_single = vec![0.0f32; hidden];
            pool.forward_layer(
                &[s0, s1],
                &weights,
                &x0,
                &mut gpu_single,
                &geom,
                gate_len,
                up_len,
            )?;
            let mut max_diff = 0.0f32;
            let mut max_mag = 0.0f32;
            for i in 0..hidden {
                max_diff = max_diff.max((cpu_single[i] - gpu_single[i]).abs());
                max_mag = max_mag.max(cpu_single[i].abs());
            }
            let rel = max_diff / max_mag.max(1e-3);
            assert!(
                rel < 4e-2,
                "single CUDA vs CPU mismatch for ttype={ttype}: max_diff={max_diff:.5}, max_mag={max_mag:.5}, rel={rel:.5}"
            );

            let mut x_batched = Vec::with_capacity(2 * hidden);
            x_batched.extend_from_slice(&x0);
            x_batched.extend_from_slice(&x1);
            let unique_slots = [s0, s1];
            let unique_tok_masks = [0b11u32, 0b11u32];
            let unique_pair_offs = [0u16, 2u16];
            let pair_toks = [0u8, 1u8, 0u8, 1u8];
            let pair_weights = [weights[0], weights[0], weights[1], weights[1]];
            let mut gpu_batched = vec![0.0f32; 2 * hidden];
            pool.launch_batched_async(
                &unique_slots,
                &unique_tok_masks,
                &unique_pair_offs,
                &pair_toks,
                &pair_weights,
                &x_batched,
                2,
                &geom,
                gate_len,
                up_len,
            )?;
            pool.finish_batched(&mut gpu_batched, 2, hidden, false)?;

            let mut max_diff = 0.0f32;
            let mut max_mag = 0.0f32;
            for i in 0..2 * hidden {
                max_diff = max_diff.max((cpu_batched[i] - gpu_batched[i]).abs());
                max_mag = max_mag.max(cpu_batched[i].abs());
            }
            let rel = max_diff / max_mag.max(1e-3);
            assert!(
                rel < 4e-2,
                "batched CUDA vs CPU mismatch for ttype={ttype}: max_diff={max_diff:.5}, max_mag={max_mag:.5}, rel={rel:.5}"
            );
        }
        Ok(())
    }

    #[test]
    fn cuda_moe_matches_cpu_for_q2_k_and_iq4_nl() -> Result<()> {
        let hidden = 512usize;
        let inter = 256usize;
        for &(ttype, blk_bytes, d_off, dmin_off) in &[
            (TTYPE_Q2_K, 84usize, 80usize, Some(82usize)),
            (TTYPE_IQ4_NL, 18usize, 0usize, None),
        ] {
            let geom = MoeGeometry {
                hidden_dim: hidden,
                inter_dim: inter,
                gate_ttype: ttype,
                up_ttype: ttype,
                down_ttype: ttype,
            };
            let gate_len = inter * row_bytes_for(ttype, hidden)?;
            let up_len = inter * row_bytes_for(ttype, hidden)?;
            let down_len = hidden * row_bytes_for(ttype, inter)?;
            let total = gate_len + up_len + down_len;

            let mut blob0 = make_fake_blob(0x1357_9bdf_2468_ace0u64 ^ ttype as u64, total);
            let mut blob1 =
                make_fake_blob(0x0fed_cba9_8765_4321u64 ^ ((ttype as u64) << 8), total);
            for blob in [&mut blob0, &mut blob1] {
                set_safe_scales_at(&mut blob[..gate_len], blk_bytes, d_off, dmin_off);
                set_safe_scales_at(
                    &mut blob[gate_len..gate_len + up_len],
                    blk_bytes,
                    d_off,
                    dmin_off,
                );
                set_safe_scales_at(&mut blob[gate_len + up_len..], blk_bytes, d_off, dmin_off);
            }

            let x0: Vec<f32> = (0..hidden)
                .map(|i| ((i as f32 * 0.037).sin()) * 0.5)
                .collect();
            let x1: Vec<f32> = (0..hidden)
                .map(|i| ((i as f32 * 0.051 + 0.7).cos()) * 0.4)
                .collect();
            let weights = [0.65f32, 0.35f32];

            let mut cpu_single = vec![0.0f32; hidden];
            forward_expert(&blob0, &geom, &x0, weights[0], &mut cpu_single)?;
            forward_expert(&blob1, &geom, &x0, weights[1], &mut cpu_single)?;

            let mut cpu_batched = vec![0.0f32; 2 * hidden];
            for (tok, x) in [&x0, &x1].iter().enumerate() {
                let dst = &mut cpu_batched[tok * hidden..(tok + 1) * hidden];
                forward_expert(&blob0, &geom, x, weights[0], dst)?;
                forward_expert(&blob1, &geom, x, weights[1], dst)?;
            }

            let mut pool = VramExpertPool::new(16, total, hidden, inter)?;
            assert!(total <= pool.slot_bytes(), "test expert blob must fit a VRAM slot");
            let k0 = ExpertKey { layer: 22, expert: 0 };
            let k1 = ExpertKey { layer: 22, expert: 1 };
            let s0 = pool.upload_expert(k0, &blob0, &[], 0)?;
            let s1 = pool.upload_expert(k1, &blob1, &[k0], 0)?;

            let mut gpu_single = vec![0.0f32; hidden];
            pool.forward_layer(
                &[s0, s1],
                &weights,
                &x0,
                &mut gpu_single,
                &geom,
                gate_len,
                up_len,
            )?;
            let mut max_diff = 0.0f32;
            let mut max_mag = 0.0f32;
            for i in 0..hidden {
                max_diff = max_diff.max((cpu_single[i] - gpu_single[i]).abs());
                max_mag = max_mag.max(cpu_single[i].abs());
            }
            let rel = max_diff / max_mag.max(1e-3);
            assert!(
                rel < 4e-2,
                "single CUDA vs CPU mismatch for ttype={ttype}: max_diff={max_diff:.5}, max_mag={max_mag:.5}, rel={rel:.5}"
            );

            let mut x_batched = Vec::with_capacity(2 * hidden);
            x_batched.extend_from_slice(&x0);
            x_batched.extend_from_slice(&x1);
            let unique_slots = [s0, s1];
            let unique_tok_masks = [0b11u32, 0b11u32];
            let unique_pair_offs = [0u16, 2u16];
            let pair_toks = [0u8, 1u8, 0u8, 1u8];
            let pair_weights = [weights[0], weights[0], weights[1], weights[1]];
            let mut gpu_batched = vec![0.0f32; 2 * hidden];
            pool.launch_batched_async(
                &unique_slots,
                &unique_tok_masks,
                &unique_pair_offs,
                &pair_toks,
                &pair_weights,
                &x_batched,
                2,
                &geom,
                gate_len,
                up_len,
            )?;
            pool.finish_batched(&mut gpu_batched, 2, hidden, false)?;

            let mut max_diff = 0.0f32;
            let mut max_mag = 0.0f32;
            for i in 0..2 * hidden {
                max_diff = max_diff.max((cpu_batched[i] - gpu_batched[i]).abs());
                max_mag = max_mag.max(cpu_batched[i].abs());
            }
            let rel = max_diff / max_mag.max(1e-3);
            assert!(
                rel < 4e-2,
                "batched CUDA vs CPU mismatch for ttype={ttype}: max_diff={max_diff:.5}, max_mag={max_mag:.5}, rel={rel:.5}"
            );
        }
        Ok(())
    }

    #[test]
    fn cuda_moe_matches_cpu_for_iq3_xxs_and_iq2_s() -> Result<()> {
        let hidden = 512usize;
        let inter = 256usize;
        for &(ttype, blk_bytes, d_off, dmin_off) in &[
            (TTYPE_IQ3_XXS, 98usize, 0usize, None),
            (TTYPE_IQ2_S, 82usize, 0usize, None),
        ] {
            let geom = MoeGeometry {
                hidden_dim: hidden,
                inter_dim: inter,
                gate_ttype: ttype,
                up_ttype: ttype,
                down_ttype: ttype,
            };
            let gate_len = inter * row_bytes_for(ttype, hidden)?;
            let up_len = inter * row_bytes_for(ttype, hidden)?;
            let down_len = hidden * row_bytes_for(ttype, inter)?;
            let total = gate_len + up_len + down_len;

            let mut blob0 = make_fake_blob(0x2468_ace0_1357_9bdfu64 ^ ttype as u64, total);
            let mut blob1 =
                make_fake_blob(0x0fed_cba9_8765_4321u64 ^ ((ttype as u64) << 8), total);
            for blob in [&mut blob0, &mut blob1] {
                set_safe_scales_at(&mut blob[..gate_len], blk_bytes, d_off, dmin_off);
                set_safe_scales_at(
                    &mut blob[gate_len..gate_len + up_len],
                    blk_bytes,
                    d_off,
                    dmin_off,
                );
                set_safe_scales_at(&mut blob[gate_len + up_len..], blk_bytes, d_off, dmin_off);
            }

            let x0: Vec<f32> = (0..hidden)
                .map(|i| ((i as f32 * 0.037).sin()) * 0.5)
                .collect();
            let x1: Vec<f32> = (0..hidden)
                .map(|i| ((i as f32 * 0.051 + 0.7).cos()) * 0.4)
                .collect();
            let weights = [0.65f32, 0.35f32];

            let mut cpu_single = vec![0.0f32; hidden];
            forward_expert(&blob0, &geom, &x0, weights[0], &mut cpu_single)?;
            forward_expert(&blob1, &geom, &x0, weights[1], &mut cpu_single)?;

            let mut cpu_batched = vec![0.0f32; 2 * hidden];
            for (tok, x) in [&x0, &x1].iter().enumerate() {
                let dst = &mut cpu_batched[tok * hidden..(tok + 1) * hidden];
                forward_expert(&blob0, &geom, x, weights[0], dst)?;
                forward_expert(&blob1, &geom, x, weights[1], dst)?;
            }

            let mut pool = VramExpertPool::new(16, total, hidden, inter)?;
            assert!(total <= pool.slot_bytes(), "test expert blob must fit a VRAM slot");
            let k0 = ExpertKey { layer: 24, expert: 0 };
            let k1 = ExpertKey { layer: 24, expert: 1 };
            let s0 = pool.upload_expert(k0, &blob0, &[], 0)?;
            let s1 = pool.upload_expert(k1, &blob1, &[k0], 0)?;

            let mut gpu_single = vec![0.0f32; hidden];
            pool.forward_layer(
                &[s0, s1],
                &weights,
                &x0,
                &mut gpu_single,
                &geom,
                gate_len,
                up_len,
            )?;
            let mut max_diff = 0.0f32;
            let mut max_mag = 0.0f32;
            for i in 0..hidden {
                max_diff = max_diff.max((cpu_single[i] - gpu_single[i]).abs());
                max_mag = max_mag.max(cpu_single[i].abs());
            }
            let rel = max_diff / max_mag.max(1e-3);
            assert!(
                rel < 4e-2,
                "single CUDA vs CPU mismatch for ttype={ttype}: max_diff={max_diff:.5}, max_mag={max_mag:.5}, rel={rel:.5}"
            );

            let mut x_batched = Vec::with_capacity(2 * hidden);
            x_batched.extend_from_slice(&x0);
            x_batched.extend_from_slice(&x1);
            let unique_slots = [s0, s1];
            let unique_tok_masks = [0b11u32, 0b11u32];
            let unique_pair_offs = [0u16, 2u16];
            let pair_toks = [0u8, 1u8, 0u8, 1u8];
            let pair_weights = [weights[0], weights[0], weights[1], weights[1]];
            let mut gpu_batched = vec![0.0f32; 2 * hidden];
            pool.launch_batched_async(
                &unique_slots,
                &unique_tok_masks,
                &unique_pair_offs,
                &pair_toks,
                &pair_weights,
                &x_batched,
                2,
                &geom,
                gate_len,
                up_len,
            )?;
            pool.finish_batched(&mut gpu_batched, 2, hidden, false)?;

            let mut max_diff = 0.0f32;
            let mut max_mag = 0.0f32;
            for i in 0..2 * hidden {
                max_diff = max_diff.max((cpu_batched[i] - gpu_batched[i]).abs());
                max_mag = max_mag.max(cpu_batched[i].abs());
            }
            let rel = max_diff / max_mag.max(1e-3);
            assert!(
                rel < 4e-2,
                "batched CUDA vs CPU mismatch for ttype={ttype}: max_diff={max_diff:.5}, max_mag={max_mag:.5}, rel={rel:.5}"
            );
        }
        Ok(())
    }

    fn mixed_slot_precision(
        hidden: usize,
        inter: usize,
        gate_ttype: u32,
        up_ttype: u32,
        down_ttype: u32,
    ) -> Result<SlotPrecision> {
        let gate_len = inter * row_bytes_for(gate_ttype, hidden)?;
        let up_len = inter * row_bytes_for(up_ttype, hidden)?;
        let down_len = hidden * row_bytes_for(down_ttype, inter)?;
        Ok(SlotPrecision {
            gate_ttype,
            up_ttype,
            down_ttype,
            gate_len,
            up_len,
            down_len,
        })
    }

    fn set_safe_scales_for_ttype(blob: &mut [u8], ttype: u32) -> Result<()> {
        let (block_bytes, d_off, dmin_off) = match ttype {
            TTYPE_Q2_K => (84usize, 80usize, Some(82usize)),
            TTYPE_Q4_K => (144usize, 0usize, Some(2usize)),
            TTYPE_IQ4_XS => (136usize, 0usize, None),
            TTYPE_IQ3_S => (110usize, 0usize, None),
            TTYPE_IQ2_S => (82usize, 0usize, None),
            _ => bail!("unsupported ttype in test helper: {ttype}"),
        };
        set_safe_scales_at(blob, block_bytes, d_off, dmin_off);
        Ok(())
    }

    fn make_mixed_blob(seed: u64, precision: &SlotPrecision) -> Result<Vec<u8>> {
        let mut blob = make_fake_blob(seed, precision.payload_len());
        let gate_end = precision.gate_len;
        let up_end = gate_end + precision.up_len;
        set_safe_scales_for_ttype(&mut blob[..gate_end], precision.gate_ttype)?;
        set_safe_scales_for_ttype(&mut blob[gate_end..up_end], precision.up_ttype)?;
        set_safe_scales_for_ttype(&mut blob[up_end..], precision.down_ttype)?;
        Ok(blob)
    }

    fn mixed_test_experts(
        hidden: usize,
        inter: usize,
    ) -> Result<(Vec<SlotPrecision>, Vec<Vec<u8>>)> {
        let specs = [
            (TTYPE_IQ4_XS, TTYPE_IQ4_XS, TTYPE_IQ4_XS),
            (TTYPE_Q2_K, TTYPE_Q2_K, TTYPE_IQ4_XS),
            (TTYPE_IQ3_S, TTYPE_IQ2_S, TTYPE_Q4_K),
        ];
        let mut precisions = Vec::with_capacity(specs.len());
        let mut blobs = Vec::with_capacity(specs.len());
        for (i, &(gate, up, down)) in specs.iter().enumerate() {
            let precision = mixed_slot_precision(hidden, inter, gate, up, down)?;
            let seed = 0x7777_1234_0000_0000u64 ^ ((i as u64 + 1).wrapping_mul(0x9e37_79b9));
            let blob = make_mixed_blob(seed, &precision)?;
            precisions.push(precision);
            blobs.push(blob);
        }
        Ok((precisions, blobs))
    }

    #[test]
    fn cuda_moe_mixed_precision_single_token_matches_cpu() -> Result<()> {
        let hidden = 512usize;
        let inter = 256usize;
        let geom = MoeGeometry {
            hidden_dim: hidden,
            inter_dim: inter,
            gate_ttype: TTYPE_IQ4_XS,
            up_ttype: TTYPE_IQ4_XS,
            down_ttype: TTYPE_IQ4_XS,
        };
        let (precisions, blobs) = mixed_test_experts(hidden, inter)?;
        let max_len = precisions
            .iter()
            .map(SlotPrecision::payload_len)
            .max()
            .unwrap();
        let weights = [0.5f32, 0.3, 0.2];
        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32 * 0.037).sin()) * 0.5)
            .collect();

        let mut cpu_out = vec![0.0f32; hidden];
        for (i, blob) in blobs.iter().enumerate() {
            forward_expert_with_precision(
                blob,
                &geom,
                &precisions[i],
                &x,
                weights[i],
                &mut cpu_out,
            )?;
        }

        let mut pool = VramExpertPool::new(16, max_len, hidden, inter)?;
        assert!(max_len <= pool.slot_bytes());
        let mut slots = Vec::with_capacity(blobs.len());
        let mut protected: Vec<ExpertKey> = Vec::new();
        for (i, blob) in blobs.iter().enumerate() {
            let key = ExpertKey {
                layer: 20,
                expert: i as u32,
            };
            let slot =
                pool.upload_expert_with_precision(key, blob, precisions[i], &protected, 0)?;
            slots.push(slot);
            protected.push(key);
        }
        let mut gpu_out = vec![0.0f32; hidden];
        pool.forward_layer_mixed(&slots, &weights, &precisions, &x, &mut gpu_out, &geom)?;

        let mut max_diff = 0.0f32;
        let mut max_mag = 0.0f32;
        for i in 0..hidden {
            max_diff = max_diff.max((cpu_out[i] - gpu_out[i]).abs());
            max_mag = max_mag.max(cpu_out[i].abs());
        }
        let rel = max_diff / max_mag.max(1e-3);
        assert!(
            rel < 4e-2,
            "mixed single-token CUDA vs CPU mismatch: max_diff={max_diff:.5}, max_mag={max_mag:.5}, rel={rel:.5}"
        );
        Ok(())
    }

    #[test]
    fn cuda_moe_mixed_precision_batched_matches_cpu() -> Result<()> {
        let hidden = 512usize;
        let inter = 256usize;
        let n_tokens = 4usize;
        let geom = MoeGeometry {
            hidden_dim: hidden,
            inter_dim: inter,
            gate_ttype: TTYPE_IQ4_XS,
            up_ttype: TTYPE_IQ4_XS,
            down_ttype: TTYPE_IQ4_XS,
        };
        let (precisions, blobs) = mixed_test_experts(hidden, inter)?;
        let max_len = precisions
            .iter()
            .map(SlotPrecision::payload_len)
            .max()
            .unwrap();
        let weights = [0.5f32, 0.3, 0.2];
        let x_batched: Vec<f32> = (0..n_tokens * hidden)
            .map(|i| ((i as f32 * 0.017).sin() * 0.4) + ((i / hidden) as f32) * 0.05)
            .collect();
        let unique_tok_masks = [0b0011u32, 0b0110u32, 0b1110u32];
        let mut unique_pair_offs = Vec::with_capacity(unique_tok_masks.len());
        let mut pair_toks = Vec::new();
        let mut pair_weights = Vec::new();
        for (u, &mask) in unique_tok_masks.iter().enumerate() {
            unique_pair_offs.push(pair_toks.len() as u16);
            for t in 0..n_tokens {
                if mask & (1u32 << t) != 0 {
                    pair_toks.push(t as u8);
                    pair_weights.push(weights[u]);
                }
            }
        }

        let mut cpu_batched = vec![0.0f32; n_tokens * hidden];
        for t in 0..n_tokens {
            let x_tok = &x_batched[t * hidden..(t + 1) * hidden];
            let dst = &mut cpu_batched[t * hidden..(t + 1) * hidden];
            for u in 0..blobs.len() {
                if unique_tok_masks[u] & (1u32 << t) != 0 {
                    forward_expert_with_precision(
                        &blobs[u],
                        &geom,
                        &precisions[u],
                        x_tok,
                        weights[u],
                        dst,
                    )?;
                }
            }
        }

        let mut pool = VramExpertPool::new(16, max_len, hidden, inter)?;
        assert!(max_len <= pool.slot_bytes());
        let mut slots = Vec::with_capacity(blobs.len());
        let mut protected: Vec<ExpertKey> = Vec::new();
        for (i, blob) in blobs.iter().enumerate() {
            let key = ExpertKey {
                layer: 21,
                expert: i as u32,
            };
            let slot =
                pool.upload_expert_with_precision(key, blob, precisions[i], &protected, 0)?;
            slots.push(slot);
            protected.push(key);
        }
        let mut gpu_batched = vec![0.0f32; n_tokens * hidden];
        pool.launch_batched_mixed_async(
            &slots,
            &unique_tok_masks,
            &unique_pair_offs,
            &pair_toks,
            &pair_weights,
            &precisions,
            &x_batched,
            n_tokens,
            &geom,
        )?;
        pool.finish_batched(&mut gpu_batched, n_tokens, hidden, false)?;

        let mut max_diff = 0.0f32;
        let mut max_mag = 0.0f32;
        for i in 0..n_tokens * hidden {
            max_diff = max_diff.max((cpu_batched[i] - gpu_batched[i]).abs());
            max_mag = max_mag.max(cpu_batched[i].abs());
        }
        let rel = max_diff / max_mag.max(1e-3);
        assert!(
            rel < 4e-2,
            "mixed batched CUDA vs CPU mismatch: max_diff={max_diff:.5}, max_mag={max_mag:.5}, rel={rel:.5}"
        );
        Ok(())
    }

    #[test]
    fn cuda_moe_mixed_rejects_unsupported_ttype() -> Result<()> {
        let hidden = 512usize;
        let inter = 256usize;
        let geom = MoeGeometry {
            hidden_dim: hidden,
            inter_dim: inter,
            gate_ttype: TTYPE_IQ4_XS,
            up_ttype: TTYPE_IQ4_XS,
            down_ttype: TTYPE_IQ4_XS,
        };
        let (precisions, blobs) = mixed_test_experts(hidden, inter)?;
        let max_len = precisions
            .iter()
            .map(SlotPrecision::payload_len)
            .max()
            .unwrap();
        let mut pool = VramExpertPool::new(16, max_len, hidden, inter)?;
        let key = ExpertKey {
            layer: 22,
            expert: 0,
        };
        let mut bad = precisions[0];
        bad.gate_ttype = 99;
        let slot = pool.upload_expert_with_precision(key, &blobs[0], bad, &[], 0)?;
        let x = vec![0.5f32; hidden];
        let mut out = vec![0.0f32; hidden];
        let res = pool.forward_layer_mixed(&[slot], &[1.0f32], &[bad], &x, &mut out, &geom);
        assert!(
            res.is_err(),
            "unsupported gate ttype 99 must be rejected by mixed CUDA launch"
        );
        Ok(())
    }

    #[test]
    fn cuda_moe_mixed_rejects_mismatched_slot_precision() -> Result<()> {
        let hidden = 512usize;
        let inter = 256usize;
        let geom = MoeGeometry {
            hidden_dim: hidden,
            inter_dim: inter,
            gate_ttype: TTYPE_IQ4_XS,
            up_ttype: TTYPE_IQ4_XS,
            down_ttype: TTYPE_IQ4_XS,
        };
        let (precisions, blobs) = mixed_test_experts(hidden, inter)?;
        let max_len = precisions
            .iter()
            .map(SlotPrecision::payload_len)
            .max()
            .unwrap();
        let mut pool = VramExpertPool::new(16, max_len, hidden, inter)?;
        let key = ExpertKey {
            layer: 23,
            expert: 0,
        };
        let slot = pool.upload_expert_with_precision(key, &blobs[0], precisions[0], &[], 0)?;
        let mut mismatched = precisions[0];
        mismatched.down_ttype = TTYPE_Q4_K;
        let x = vec![0.5f32; hidden];
        let mut out = vec![0.0f32; hidden];

        let err = pool
            .launch_mixed_async(&[slot], &[1.0f32], &[mismatched], &x, &geom)
            .expect_err("mismatched precision must be rejected by launch_mixed_async");
        assert!(
            err.to_string().contains("precision mismatch"),
            "unexpected error: {err}"
        );

        let err = pool
            .launch_batched_mixed_async(
                &[slot],
                &[0b1u32],
                &[0u16],
                &[0u8],
                &[1.0f32],
                &[mismatched],
                &x,
                1,
                &geom,
            )
            .expect_err("mismatched precision must be rejected by launch_batched_mixed_async");
        assert!(
            err.to_string().contains("precision mismatch"),
            "unexpected error: {err}"
        );

        let err = pool
            .forward_layer_mixed(&[slot], &[1.0f32], &[mismatched], &x, &mut out, &geom)
            .expect_err("mismatched precision must be rejected by forward_layer_mixed");
        assert!(
            err.to_string().contains("precision mismatch"),
            "unexpected error: {err}"
        );
        Ok(())
    }

    #[test]
    fn cuda_staging_ring_4k_alignment_ownership_and_payload_utilization() -> Result<()> {
        let hidden = 256usize;
        let inter = 256usize;
        let geom = MoeGeometry {
            hidden_dim: hidden,
            inter_dim: inter,
            gate_ttype: TTYPE_IQ4_XS,
            up_ttype: TTYPE_IQ4_XS,
            down_ttype: TTYPE_IQ4_XS,
        };
        // Non-4K-multiple expert size: 3 * 256 * 136 = 104,448 bytes (104448 % 4096 = 2048 != 0)
        // -> slot_bytes = 104,448 (256-aligned), stage_bytes = 106,496 (4096-aligned).
        let native_prec = SlotPrecision::from_uniform(&geom)?;
        let max_len = native_prec.payload_len();
        assert_ne!(max_len % 4096, 0, "fixture must be non-4K-multiple");

        let mut pool = VramExpertPool::new(16, max_len, hidden, inter)?;
        assert_eq!(pool.slot_bytes() % 256, 0);
        assert_eq!(pool.stage_bytes() % 4096, 0);
        assert!(pool.stage_bytes() > pool.slot_bytes());

        // 1. Two consecutive acquire_stage calls yield distinct 4K-aligned buffers (0 and 1).
        let (idx0, ptr0, cap0) = pool.acquire_stage()?;
        let (idx1, ptr1, cap1) = pool.acquire_stage()?;
        assert_ne!(idx0, idx1);
        assert_eq!(cap0, pool.stage_bytes());
        assert_eq!(cap1, pool.stage_bytes());
        assert_eq!((ptr0 as usize) % 4096, 0);
        assert_eq!((ptr1 as usize) % 4096, 0);

        // 2. Third acquire_stage and upload_expert both fail cleanly while both stages are in use.
        assert!(pool.acquire_stage().is_err());
        let dummy = vec![0u8; max_len];
        let k_blocked = ExpertKey { layer: 1, expert: 99 };
        assert!(pool
            .upload_expert_with_precision(k_blocked, &dummy, native_prec, &[], 1)
            .is_err());

        // 3. release_stage reclaims idx0 without committing, allowing acquire_stage & upload_expert.
        pool.release_stage(idx0);
        let (re_idx, _, _) = pool.acquire_stage()?;
        assert_eq!(re_idx, idx0);
        pool.release_stage(re_idx);
        let _ = pool.upload_expert_with_precision(k_blocked, &dummy, native_prec, &[], 1)?;

        // 4. Over-capacity commit is rejected and releases idx1.
        let k_over = ExpertKey { layer: 1, expert: 100 };
        assert!(pool
            .commit_stage_upload_with_precision(k_over, idx1, pool.slot_bytes() + 1, native_prec, &[], 1)
            .is_err());

        // 5. Commit two real mixed-precision experts via stages 0 and 1 and verify GPU parity + payload_utilization.
        let (precisions, blobs) = mixed_test_experts(hidden, inter)?;
        // precisions[0] is native IQ4_XS; find a smaller compressed precision (e.g. Q2_K / IQ2_S).
        let small_idx = precisions
            .iter()
            .position(|p| p.payload_len() < max_len)
            .expect("mixed_test_experts must include a compressed precision");

        let (s0, p0, _) = pool.acquire_stage()?;
        let (s1, p1, _) = pool.acquire_stage()?;
        assert_ne!(s0, s1);
        unsafe {
            std::ptr::copy_nonoverlapping(blobs[0].as_ptr(), p0, blobs[0].len());
            std::ptr::copy_nonoverlapping(blobs[small_idx].as_ptr(), p1, blobs[small_idx].len());
        }
        let k0 = ExpertKey { layer: 2, expert: 0 };
        let k1 = ExpertKey { layer: 2, expert: 1 };
        let slot0 = pool.commit_stage_upload_with_precision(k0, s0, blobs[0].len(), precisions[0], &[], 1)?;
        let slot1 = pool.commit_stage_upload_with_precision(k1, s1, blobs[small_idx].len(), precisions[small_idx], &[], 1)?;

        // Duplicate-key early Ok path must release the stage cleanly.
        let (s_dup, _, _) = pool.acquire_stage()?;
        let slot0_dup = pool.commit_stage_upload_with_precision(k0, s_dup, blobs[0].len(), precisions[0], &[], 1)?;
        assert_eq!(slot0_dup, slot0);
        // Both stages must be free again now.
        let (a0, _, _) = pool.acquire_stage()?;
        let (a1, _, _) = pool.acquire_stage()?;
        pool.release_stage(a0);
        pool.release_stage(a1);

        // Verify GPU math matches CPU reference on the committed mixed-precision experts.
        let x: Vec<f32> = (0..hidden).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let weights = [0.6f32, 0.4f32];
        let mut cpu_out = vec![0.0f32; hidden];
        forward_expert_with_precision(&blobs[0], &geom, &precisions[0], &x, weights[0], &mut cpu_out)?;
        forward_expert_with_precision(&blobs[small_idx], &geom, &precisions[small_idx], &x, weights[1], &mut cpu_out)?;

        let mut gpu_out = vec![0.0f32; hidden];
        pool.forward_layer_mixed(
            &[slot0, slot1],
            &weights,
            &[precisions[0], precisions[small_idx]],
            &x,
            &mut gpu_out,
            &geom,
        )?;
        let max_diff = cpu_out
            .iter()
            .zip(gpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_mag = cpu_out
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max)
            .max(1e-3);
        assert!(
            max_diff / max_mag < 4e-2,
            "staged upload GPU/CPU mismatch: max_diff={max_diff}, max_mag={max_mag}"
        );

        // Verify payload_utilization reflects mixed-precision Q2_K savings (< 100%).
        let (payload_b, cap_b) = pool.payload_utilization();
        assert_eq!(cap_b, 3 * pool.slot_bytes() as u64);
        assert!(payload_b < cap_b, "expected mixed Q2_K payload {payload_b} < capacity {cap_b}");
        Ok(())
    }

    #[test]
    fn cuda_size_class_slabs_pack_spill_evict_and_compute_parity() -> Result<()> {
        let hidden = 256usize;
        let inter = 256usize;
        let geom = MoeGeometry {
            hidden_dim: hidden,
            inter_dim: inter,
            gate_ttype: TTYPE_Q4_K,
            up_ttype: TTYPE_Q4_K,
            down_ttype: TTYPE_Q4_K,
        };
        let native_gu_len = inter * 144; // Q4_K: 144 B per 256 weights
        let q2k_gu_len = inter * 84; // Q2_K: 84 B per 256 weights
        let native_down_len = hidden * 144;
        let native_total = native_gu_len + native_gu_len + native_down_len;
        let cold_total = q2k_gu_len + q2k_gu_len + native_down_len;
        assert!(cold_total < native_total);

        let native_prec = SlotPrecision {
            gate_ttype: TTYPE_Q4_K,
            up_ttype: TTYPE_Q4_K,
            down_ttype: TTYPE_Q4_K,
            gate_len: native_gu_len,
            up_len: native_gu_len,
            down_len: native_down_len,
        };
        let cold_prec = SlotPrecision {
            gate_ttype: TTYPE_Q2_K,
            up_ttype: TTYPE_Q2_K,
            down_ttype: TTYPE_Q4_K,
            gate_len: q2k_gu_len,
            up_len: q2k_gu_len,
            down_len: native_down_len,
        };

        // 2 MiB budget with 35% native / 65% cold histogram -> fits strictly more slots than uniform.
        let uniform_pool = VramExpertPool::new(2, native_total, hidden, inter)?;
        let mut pool = VramExpertPool::new_with_size_histogram(
            2,
            &[(cold_total, 65), (native_total, 35)],
            native_total,
            hidden,
            inter,
        )?;
        assert!(
            pool.num_slots() > uniform_pool.num_slots(),
            "size-class pool ({} slots) should hold more experts than uniform ({} slots)",
            pool.num_slots(),
            uniform_pool.num_slots()
        );
        let counts = pool.free_slot_counts_by_class();
        assert_eq!(counts.len(), 2);
        let (small_cap, small_free) = counts[0];
        let (large_cap, large_free) = counts[1];
        assert!(small_cap >= cold_total && small_cap < large_cap);
        assert!(large_cap >= native_total);
        assert!(small_free >= 8 && large_free >= 8);

        // Build deterministic Q4_K + Q2_K expert payloads.
        let native_blob = vec![0u8; native_total];
        let cold_blob = vec![0u8; cold_total];

        // Fill all small slots + 1 large slot, then verify a small expert spills upward only when small is full.
        let mut small_keys = Vec::new();
        for i in 0..small_free {
            let k = ExpertKey { layer: 0, expert: i as u32 };
            let slot = pool.upload_expert_with_precision(k, &cold_blob, cold_prec, &[], 5)?;
            assert_eq!(pool.slot_caps[slot as usize], small_cap);
            small_keys.push(k);
        }
        assert_eq!(pool.free_slot_counts_by_class()[0].1, 0);

        // Next small upload spills into a free large slot (not evicting small_keys).
        let spill_k = ExpertKey { layer: 0, expert: 999 };
        let spill_slot = pool.upload_expert_with_precision(spill_k, &cold_blob, cold_prec, &[], 2)?;
        assert_eq!(pool.slot_caps[spill_slot as usize], large_cap);
        assert_eq!(pool.vram_evictions, 0);

        // Repeated-key upload with mismatched precision must fail cleanly.
        assert!(pool
            .upload_expert_with_precision(small_keys[0], &cold_blob, native_prec, &[], 5)
            .is_err());

        // Fill remaining large slots with native experts (hits = 10).
        for i in 0..(large_free - 1) {
            let k = ExpertKey { layer: 1, expert: i as u32 };
            let slot = pool.upload_expert_with_precision(k, &native_blob, native_prec, &[], 10)?;
            assert_eq!(pool.slot_caps[slot as usize], large_cap);
        }
        assert!(!pool.has_free_slot_for(cold_total));
        assert!(!pool.has_free_slot_for(native_total));

        // Evicting for a new small expert must evict from the small class (not the large class),
        // even though spill_k in the large class has lower hits (2 < 5)!
        let evict_small_k = ExpertKey { layer: 2, expert: 0 };
        let evict_small_slot =
            pool.upload_expert_with_precision(evict_small_k, &cold_blob, cold_prec, &[], 8)?;
        assert_eq!(pool.slot_caps[evict_small_slot as usize], small_cap);
        assert!(pool.contains(&spill_k), "large-class resident must not be evicted when exact small class is unprotected");

        // Evicting for a new native expert must reclaim spill_k (coldest in large class, hits=2).
        let new_native_k = ExpertKey { layer: 2, expert: 1 };
        let new_native_slot =
            pool.upload_expert_with_precision(new_native_k, &native_blob, native_prec, &[], 10)?;
        assert_eq!(new_native_slot, spill_slot);
        assert!(!pool.contains(&spill_k));

        // Staged upload into mixed-slab pool + mixed forward launch succeeds with zero output on zero weights.
        let (st_idx, st_ptr, st_cap) = pool.acquire_stage()?;
        assert!(st_cap >= cold_total);
        unsafe { std::ptr::write_bytes(st_ptr, 0, cold_total) };
        let staged_k = ExpertKey { layer: 3, expert: 0 };
        let staged_slot = pool.commit_stage_upload_with_precision(
            staged_k,
            st_idx,
            cold_total,
            cold_prec,
            &[evict_small_k, new_native_k],
            9,
        )?;
        assert_eq!(pool.slot_caps[staged_slot as usize], small_cap);

        let x = vec![1.0f32; hidden];
        let mut out = vec![1.0f32; hidden];
        pool.forward_layer_mixed(
            &[new_native_slot, staged_slot],
            &[0.6, 0.4],
            &[native_prec, cold_prec],
            &x,
            &mut out,
            &geom,
        )?;
        assert!(out.iter().all(|&v| v.abs() < 1e-5));

        // Payload utilization on matched slab entries should be near 100% (>= 98%).
        let (payload_b, cap_b) = pool.payload_utilization();
        assert!(
            (payload_b as f64 / cap_b as f64) >= 0.98,
            "expected >= 98% slab utilization, got {:.2}% ({payload_b}/{cap_b})",
            100.0 * payload_b as f64 / cap_b as f64
        );
        Ok(())
    }

    #[cfg(oxide_cuda)]
    #[test]
    fn min_unprotected_hits_for_matches_bruteforce() {
        fn brute_force(
            pool: &VramExpertPool,
            bytes: usize,
            protected: &[ExpertKey],
        ) -> Option<u16> {
            let min_c = pool.classes.iter().position(|c| c.cap >= bytes)?;
            if pool.classes[min_c..].iter().any(|c| !c.free_slots.is_empty()) {
                return None;
            }
            let exact_min = pool
                .entries
                .iter()
                .filter(|(k, e)| e.class_idx as usize == min_c && !protected.contains(k))
                .map(|(_, e)| e.hits)
                .min();
            if exact_min.is_some() {
                return exact_min;
            }
            let spill_min = pool
                .entries
                .iter()
                .filter(|(k, e)| e.class_idx as usize > min_c && !protected.contains(k))
                .map(|(_, e)| e.hits)
                .min();
            Some(spill_min.unwrap_or(u16::MAX))
        }

        fn brute_force_select(
            pool: &VramExpertPool,
            bytes: usize,
            protected: &[ExpertKey],
        ) -> Option<(u32, u8, Option<ExpertKey>)> {
            let min_c = pool.classes.iter().position(|c| c.cap >= bytes)?;
            for c in min_c..pool.classes.len() {
                if let Some(&slot) = pool.classes[c].free_slots.last() {
                    return Some((slot, c as u8, None));
                }
            }
            let exact = pool
                .entries
                .iter()
                .filter(|(k, e)| e.class_idx as usize == min_c && !protected.contains(k))
                .min_by_key(|(k, e)| (e.hits, e.last_used, k.layer, k.expert))
                .map(|(k, e)| (e.slot, e.class_idx, Some(*k)));
            if exact.is_some() {
                return exact;
            }
            pool.entries
                .iter()
                .filter(|(k, e)| e.class_idx as usize > min_c && !protected.contains(k))
                .min_by_key(|(k, e)| (e.hits, e.last_used, k.layer, k.expert))
                .map(|(k, e)| (e.slot, e.class_idx, Some(*k)))
        }

        fn assert_eq_bf(pool: &VramExpertPool, bytes: usize, protected: &[ExpertKey]) {
            let got = pool.min_unprotected_hits_for(bytes, protected);
            let expected = brute_force(pool, bytes, protected);
            assert_eq!(got, expected, "bytes={bytes} protected={protected:?}");
            let got_sel = pool.select_slot_for_upload(bytes, protected).ok();
            let exp_sel = brute_force_select(pool, bytes, protected);
            assert_eq!(
                got_sel, exp_sel,
                "select_slot_for_upload mismatch bytes={bytes} protected={protected:?}"
            );
        }

        fn insert_test_entry(
            pool: &mut VramExpertPool,
            key: ExpertKey,
            slot: u32,
            class_idx: u8,
            last_used: u64,
            hits: u16,
        ) {
            pool.entries.insert(
                key,
                VramEntry {
                    slot,
                    class_idx,
                    last_used,
                    hits,
                },
            );
            pool.resident.set(key);
            pool.inc_class_hit(class_idx, hits);
            pool.slot_keys[slot as usize] = Some(key);
            pool.slot_hits[slot as usize] = hits;
            pool.slot_last_used[slot as usize] = last_used;
        }

        // Two classes: class 0 has 2 slots (cap 128), class 1 has 2 slots (cap 256).
        let mut pool = VramExpertPool {
            ctx: std::ptr::null_mut(),
            num_slots: 4,
            max_slot_bytes: 256,
            total_slab_bytes: 768,
            stage_bytes: 256,
            tick: 0,
            entries: std::collections::HashMap::new(),
            resident: LayerBitset::new(),
            classes: vec![
                SlabClass {
                    cap: 128,
                    slot_range: (0, 2),
                    free_slots: vec![1, 0], // pop() gives 0 then 1
                    hit_counts: std::collections::BTreeMap::new(),
                },
                SlabClass {
                    cap: 256,
                    slot_range: (2, 4),
                    free_slots: vec![3, 2],
                    hit_counts: std::collections::BTreeMap::new(),
                },
            ],
            slot_caps: vec![128, 128, 256, 256],
            slot_keys: vec![None; 4],
            slot_hits: vec![u16::MAX; 4],
            slot_last_used: vec![0; 4],
            vram_hits: 0,
            vram_misses: 0,
            vram_uploads: 0,
            vram_evictions: 0,
            vram_bytes_uploaded: 0,
            slot_precisions: vec![None; 4],
            scratch_gate_ttypes: Vec::new(),
            scratch_up_ttypes: Vec::new(),
            scratch_down_ttypes: Vec::new(),
            scratch_gate_lens: Vec::new(),
            scratch_up_lens: Vec::new(),
        };

        let k = |layer: u32, expert: u32| ExpertKey { layer, expert };

        // Empty pool: free slots available.
        assert_eq_bf(&pool, 64, &[]);
        assert_eq_bf(&pool, 128, &[]);
        assert_eq_bf(&pool, 200, &[]);
        assert_eq!(pool.min_unprotected_hits_for(512, &[]), Some(u16::MAX));

        // Insert into class 0 (simulate upload insert path).
        let slot0 = pool.classes[0].free_slots.pop().unwrap();
        insert_test_entry(&mut pool, k(0, 0), slot0, 0, 1, 5);
        assert_eq_bf(&pool, 64, &[]);

        // Insert second class 0 entry.
        let slot1 = pool.classes[0].free_slots.pop().unwrap();
        insert_test_entry(&mut pool, k(0, 1), slot1, 0, 2, 2);
        // class 0 full, class 1 still has free slots => eligible free slot exists.
        assert_eq_bf(&pool, 64, &[]);
        assert_eq_bf(&pool, 200, &[]); // exact class 1 has free slots

        // Fill class 1.
        let slot2 = pool.classes[1].free_slots.pop().unwrap();
        insert_test_entry(&mut pool, k(1, 0), slot2, 1, 3, 10);
        let slot3 = pool.classes[1].free_slots.pop().unwrap();
        insert_test_entry(&mut pool, k(1, 1), slot3, 1, 4, 1);
        // All full now.
        assert_eq_bf(&pool, 64, &[]);
        assert_eq_bf(&pool, 200, &[]);

        // Protected set including duplicates and a missing key.
        let prot = vec![k(0, 1), k(0, 1), k(9, 9)];
        assert_eq_bf(&pool, 64, &prot);
        assert_eq_bf(&pool, 200, &prot);

        // Protect all exact-class entries => spill min.
        let prot_all_exact = vec![k(0, 0), k(0, 1)];
        assert_eq_bf(&pool, 64, &prot_all_exact);

        // Protect everything.
        let prot_all = vec![k(0, 0), k(0, 1), k(1, 0), k(1, 1)];
        assert_eq!(pool.min_unprotected_hits_for(64, &prot_all), Some(u16::MAX));
        assert_eq!(pool.min_unprotected_hits_for(200, &prot_all), Some(u16::MAX));

        // get_slot increments hits (saturating) and should keep histogram in sync.
        let _ = pool.get_slot(&k(0, 1)); // hits 2 -> 3
        assert_eq!(pool.entries.get(&k(0, 1)).unwrap().hits, 3);
        assert_eq_bf(&pool, 64, &[]);
        let _ = pool.get_slot(&k(0, 1)); // 3 -> 4
        let _ = pool.get_slot(&k(0, 1)); // 4 -> 5
        let _ = pool.get_slot(&k(0, 1)); // 5 -> 6
        assert_eq!(pool.entries.get(&k(0, 1)).unwrap().hits, 6);
        assert_eq_bf(&pool, 64, &[]);

        // set_hits updates histogram.
        pool.set_hits(&k(1, 0), 0);
        assert_eq!(pool.entries.get(&k(1, 0)).unwrap().hits, 0);
        assert_eq_bf(&pool, 200, &[]);
        // protected with duplicate should still see unprotected min correctly.
        assert_eq_bf(&pool, 200, &[k(1, 1), k(1, 1)]);

        // decay_hits halves all and rebuilds histogram.
        pool.decay_hits();
        assert_eq!(pool.entries.get(&k(0, 0)).unwrap().hits, 2); // 5>>1
        assert_eq!(pool.entries.get(&k(0, 1)).unwrap().hits, 3); // 6>>1
        assert_eq!(pool.entries.get(&k(1, 0)).unwrap().hits, 0); // 0>>1
        assert_eq!(pool.entries.get(&k(1, 1)).unwrap().hits, 0); // 1>>1
        assert_eq_bf(&pool, 64, &[]);
        assert_eq_bf(&pool, 200, &[]);

        // Eviction from exact class via commit_selected_slot.
        // Simulate selecting victim k(0,0) (hits 2) vs k(0,1) (hits 3) - k(0,0) is colder.
        pool.commit_selected_slot(0, 0, Some(k(0, 0)));
        assert!(!pool.entries.contains_key(&k(0, 0)));
        // slot 0 is now logically free for reuse; mirror real insert path.
        insert_test_entry(&mut pool, k(2, 0), 0, 0, 10, 7);
        assert_eq_bf(&pool, 64, &[]);

        // Eviction from spill class: free class 0 slot by evicting k(0,1), then force spill scenario.
        pool.commit_selected_slot(1, 0, Some(k(0, 1)));
        insert_test_entry(&mut pool, k(2, 1), 1, 0, 11, 1);
        // Now class 0 has hits 7 and 1; class 1 has hits 0 and 0.
        assert_eq_bf(&pool, 64, &[]);
        // Protect exact class so answer must come from spill.
        assert_eq_bf(&pool, 64, &[k(2, 0), k(2, 1)]);
        // Duplicate protected keys should not change result.
        assert_eq_bf(
            &pool,
            64,
            &[k(2, 0), k(2, 0), k(2, 1), k(2, 1)],
        );

        // Upward spill eviction case: evict from class 1.
        pool.commit_selected_slot(2, 1, Some(k(1, 0)));
        assert!(!pool.entries.contains_key(&k(1, 0)));
        insert_test_entry(&mut pool, k(3, 0), 2, 1, 12, 4);
        assert_eq_bf(&pool, 200, &[]);
        assert_eq_bf(&pool, 64, &[k(2, 0), k(2, 1), k(1, 1), k(1, 1)]);
    }
}

#[cfg(not(oxide_cuda))]
pub fn cuda_free_vram_bytes() -> usize {
    0
}

#[cfg(not(oxide_cuda))]
pub fn cuda_zero_dev(
    _stream: *mut std::ffi::c_void,
    _dst_dev: *mut f32,
    _n_floats: usize,
) -> Result<()> {
    bail!("oxide-flash was built without CUDA support")
}

#[cfg(not(oxide_cuda))]
pub fn cuda_d2h_sync<T>(
    _stream: *mut std::ffi::c_void,
    _dev_src: *const T,
    _host_dst: &mut [T],
) -> Result<()> {
    bail!("oxide-flash was built without CUDA support")
}

#[cfg(not(oxide_cuda))]
pub fn cuda_h2d_sync<T>(
    _stream: *mut std::ffi::c_void,
    _host_src: &[T],
    _dev_dst: *mut T,
) -> Result<()> {
    bail!("oxide-flash was built without CUDA support")
}

/// Tier-1 GPU VRAM slab cache + fused CUDA SwiGLU MoE executor.
///
/// Stubbed when oxide-flash is built without CUDA support.
#[cfg(not(oxide_cuda))]
pub struct VramExpertPool {
    _private: (),
    pub vram_hits: u64,
    pub vram_misses: u64,
    pub vram_uploads: u64,
    pub vram_evictions: u64,
    pub vram_bytes_uploaded: u64,
}

#[cfg(not(oxide_cuda))]
impl VramExpertPool {
    #[allow(dead_code)]
    pub fn new(
        _vram_budget_mb: usize,
        _max_expert_bytes: usize,
        _max_hidden: usize,
        _max_inter: usize,
    ) -> Result<Self> {
        bail!(
            "oxide-flash was built without CUDA support (nvcc not found or OXIDE_DISABLE_CUDA=1); \
             rebuild with CUDA available or omit --vram-cache-mb / set it to 0"
        )
    }

    pub fn new_with_size_histogram(
        _vram_budget_mb: usize,
        _size_counts: &[(usize, usize)],
        _max_expert_bytes: usize,
        _max_hidden: usize,
        _max_inter: usize,
    ) -> Result<Self> {
        bail!(
            "oxide-flash was built without CUDA support (nvcc not found or OXIDE_DISABLE_CUDA=1); \
             rebuild with CUDA available or omit --vram-cache-mb / set it to 0"
        )
    }

    pub fn num_slots(&self) -> usize {
        0
    }

    /// Maximum expert blob size (bytes) that fits in one VRAM slot.
    pub fn slot_bytes(&self) -> usize {
        0
    }

    pub fn stage_bytes(&self) -> usize {
        0
    }

    pub fn release_stage(&mut self, _stage_idx: usize) {}

    pub fn has_free_slot_for(&self, _bytes: usize) -> bool {
        false
    }

    pub fn free_slot_counts_by_class(&self) -> Vec<(usize, usize)> {
        Vec::new()
    }

    pub fn payload_utilization(&self) -> (u64, u64) {
        (0, 0)
    }

    pub fn allocated_mib(&self) -> f64 {
        0.0
    }

    pub fn contains(&self, _key: &ExpertKey) -> bool {
        false
    }

    pub fn resident_layer_words(&self, _layer: u32) -> &[u64] {
        &[]
    }

    /// Halve all tracked VRAM hit counts to match TinyLFU periodic aging.
    pub fn decay_hits(&mut self) {}

    /// Synchronize a resident VRAM entry's hit count with persistent TinyLFU frequency.
    pub fn set_hits(&mut self, _key: &ExpertKey, _hits: u16) {}

    pub fn min_unprotected_hits_for(&self, _bytes: usize, _protected: &[ExpertKey]) -> Option<u16> {
        Some(u16::MAX)
    }

    /// Return the lowest `(hits)` among unprotected VRAM slots (or `None` if a
    /// free slot is still available). Used for LFU-gated promotion so cold/warm
    /// RAM experts never ping-pong evict hotter VRAM experts.
    #[allow(dead_code)]
    pub fn min_unprotected_hits(&self, _protected: &[ExpertKey]) -> Option<u16> {
        None
    }

    /// Look up an expert in Tier-1 VRAM. Updates recency & frequency on hit.
    pub fn get_slot(&mut self, _key: &ExpertKey) -> Option<u32> {
        None
    }

    /// Upload an expert blob from host RAM into a VRAM slot.
    #[allow(dead_code)]
    pub fn upload_expert(
        &mut self,
        _key: ExpertKey,
        _blob: &[u8],
        _protected: &[ExpertKey],
        _initial_hits: u16,
    ) -> Result<u32> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    pub fn upload_expert_with_precision(
        &mut self,
        _key: ExpertKey,
        _blob: &[u8],
        _precision: SlotPrecision,
        _protected: &[ExpertKey],
        _initial_hits: u16,
    ) -> Result<u32> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    #[allow(dead_code)]
    pub fn slot_precision(&self, _slot: u32) -> Option<SlotPrecision> {
        None
    }

    pub fn stage_buffers(&self) -> Option<[(*mut u8, usize); 2]> {
        None
    }

    pub fn acquire_stage(&mut self) -> Result<(usize, *mut u8, usize)> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    #[allow(dead_code)]
    pub fn commit_stage_upload(
        &mut self,
        _key: ExpertKey,
        _stage_idx: usize,
        _bytes: usize,
        _protected: &[ExpertKey],
        _initial_hits: u16,
    ) -> Result<u32> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    pub fn commit_stage_upload_with_precision(
        &mut self,
        _key: ExpertKey,
        _stage_idx: usize,
        _bytes: usize,
        _precision: SlotPrecision,
        _protected: &[ExpertKey],
        _initial_hits: u16,
    ) -> Result<u32> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mixed_async(
        &mut self,
        _slot_indices: &[u32],
        _weights: &[f32],
        _precisions: &[SlotPrecision],
        _x: &[f32],
        _geom: &MoeGeometry,
    ) -> Result<()> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_batched_mixed_async(
        &mut self,
        _unique_slots: &[u32],
        _unique_tok_masks: &[u32],
        _unique_pair_offs: &[u16],
        _pair_toks: &[u8],
        _pair_weights: &[f32],
        _precisions: &[SlotPrecision],
        _x_batched: &[f32],
        _n_tokens: usize,
        _geom: &MoeGeometry,
    ) -> Result<()> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_mixed(
        &mut self,
        _slot_indices: &[u32],
        _weights: &[f32],
        _precisions: &[SlotPrecision],
        _x: &[f32],
        _out: &mut [f32],
        _geom: &MoeGeometry,
    ) -> Result<()> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_async(
        &mut self,
        _slot_indices: &[u32],
        _weights: &[f32],
        _x: &[f32],
        _geom: &MoeGeometry,
        _gate_len: usize,
        _up_len: usize,
    ) -> Result<()> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    pub fn finish(&mut self, _out: &mut [f32], _accumulate: bool) -> Result<()> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_batched_async(
        &mut self,
        _unique_slots: &[u32],
        _unique_tok_masks: &[u32],
        _unique_pair_offs: &[u16],
        _pair_toks: &[u8],
        _pair_weights: &[f32],
        _x_batched: &[f32],
        _n_tokens: usize,
        _geom: &MoeGeometry,
        _gate_len: usize,
        _up_len: usize,
    ) -> Result<()> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    pub fn finish_batched(
        &mut self,
        _out_batched: &mut [f32],
        _n_tokens: usize,
        _hidden_dim: usize,
        _accumulate: bool,
    ) -> Result<()> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer(
        &mut self,
        _slot_indices: &[u32],
        _weights: &[f32],
        _x: &[f32],
        _out: &mut [f32],
        _geom: &MoeGeometry,
        _gate_len: usize,
        _up_len: usize,
    ) -> Result<()> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn begin_d2h_inputs(
        &mut self,
        _stream: *mut std::ffi::c_void,
        _x_dev: *const f32,
        _ids_dev: *const i32,
        _probs_dev: *const f32,
        _hidden_dim: usize,
        _n_used: usize,
        _n_expert: usize,
    ) -> Result<(*const f32, *const i32, *const f32)> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    pub fn wait_d2h_inputs(&mut self) -> Result<()> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_direct_mixed_async(
        &mut self,
        _stream: *mut std::ffi::c_void,
        _x_dev: *const f32,
        _dst_dev: *mut f32,
        _accumulate: bool,
        _slot_indices: &[u32],
        _weights: &[f32],
        _precisions: &[SlotPrecision],
        _geom: &MoeGeometry,
    ) -> Result<()> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    pub fn acquire_cpu_out(&mut self, _hidden_dim: usize) -> Result<*mut f32> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }

    pub fn commit_cpu_out(
        &mut self,
        _stream: *mut std::ffi::c_void,
        _dst_dev: *mut f32,
        _hidden_dim: usize,
        _accumulate: bool,
    ) -> Result<()> {
        bail!("oxide-flash was built without CUDA support; VRAM cache is unavailable")
    }
}

#[cfg(test)]
mod slab_planner_tests {
    use super::*;

    #[test]
    fn plan_vram_slabs_uniform_mixed_merge_and_bounds() -> Result<()> {
        // 1. Uniform single-class (native v1) matches exact floor(budget / align_up(max, 256)).
        let u = plan_vram_slabs(16 * 1024 * 1024, &[(1_759_000, 100)], 1_759_000)?;
        assert_eq!(u.class_caps.len(), 1);
        assert_eq!(u.class_caps[0] % 256, 0);
        assert_eq!(u.slot_offsets.len(), (16 * 1024 * 1024) / u.class_caps[0]);

        // 2. Two-class mixed (Qwen3.6-35B-A3B realistic sizes at 2200 MiB) reclaims ~200-300+ slots.
        let budget = 2200 * 1024 * 1024;
        let native = 1_759_232;
        let cold = 1_310_720;
        let mixed = plan_vram_slabs(budget, &[(cold, 6500), (native, 3500)], native)?;
        let uniform_slots = budget / native;
        assert_eq!(mixed.class_caps, vec![cold, native]);
        assert!(mixed.slot_offsets.len() > uniform_slots + 200);
        assert!(mixed.total_slab_bytes <= budget);
        // Verify strict 256B alignment and non-overlap.
        for i in 0..mixed.slot_offsets.len() {
            assert_eq!(mixed.slot_offsets[i] % 256, 0);
            assert_eq!(mixed.slot_caps[i] % 256, 0);
            if i > 0 {
                assert!(mixed.slot_offsets[i] >= mixed.slot_offsets[i - 1] + mixed.slot_caps[i - 1]);
            }
        }

        // 3. >4 distinct sizes deterministically merge to <= 4 classes with top class == max_cap.
        let many = plan_vram_slabs(
            64 * 1024 * 1024,
            &[
                (100_000, 10),
                (102_400, 10),
                (200_000, 20),
                (300_000, 30),
                (400_000, 40),
                (500_000, 50),
            ],
            500_000,
        )?;
        assert_eq!(many.class_caps.len(), MAX_VRAM_SLAB_CLASSES);
        assert_eq!(*many.class_caps.last().unwrap(), align_up_256(500_000)?);

        // 4. Budget too small (<8 slots) returns hard error.
        assert!(plan_vram_slabs(4 * 1024 * 1024, &[(1_000_000, 10)], 1_000_000).is_err());
        Ok(())
    }
}
