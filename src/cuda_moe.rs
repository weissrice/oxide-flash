//! Safe Rust wrapper and scan-resistant Tier-1 VRAM Expert Cache for the
//! fused CUDA `IQ3_S`/`Q4_K` SwiGLU MoE kernel (`csrc/cuda_moe.cu`).

use crate::cache::ExpertKey;
use crate::moe_compute::{MoeGeometry, SlotPrecision};
use anyhow::{bail, Result};

#[cfg(oxide_cuda)]
use crate::quant::IQ3S_GRID;
#[cfg(oxide_cuda)]
use anyhow::anyhow;
#[cfg(oxide_cuda)]
use std::collections::HashMap;
#[cfg(oxide_cuda)]
use std::ffi::c_void;

#[cfg(oxide_cuda)]
extern "C" {
    fn oxide_cuda_moe_create(
        iq3s_grid_512: *const u32,
        num_slots: usize,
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
}

/// Query currently free GPU VRAM in bytes (0 if CUDA is unavailable).
#[cfg(oxide_cuda)]
pub fn cuda_free_vram_bytes() -> usize {
    unsafe { oxide_cuda_free_vram_bytes() }
}

#[cfg(oxide_cuda)]
struct VramEntry {
    slot: u32,
    last_used: u64,
    hits: u16,
}

/// Tier-1 GPU VRAM slab cache + fused CUDA SwiGLU MoE executor.
#[cfg(oxide_cuda)]
pub struct VramExpertPool {
    ctx: *mut c_void,
    num_slots: usize,
    slot_bytes: usize,
    stage_bytes: usize,
    tick: u64,
    entries: HashMap<ExpertKey, VramEntry>,
    free_slots: Vec<u32>,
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
    pub fn new(
        vram_budget_mb: usize,
        max_expert_bytes: usize,
        max_hidden: usize,
        max_inter: usize,
    ) -> Result<Self> {
        let aligned_slot = (max_expert_bytes + 255) & !255;
        let aligned_stage = max_expert_bytes
            .checked_add(4095)
            .map(|v| v & !4095)
            .ok_or_else(|| anyhow!("max_expert_bytes overflow while aligning staging buffer"))?;
        let budget_bytes = vram_budget_mb.saturating_mul(1024 * 1024);
        let num_slots = budget_bytes / aligned_slot.max(1);
        if num_slots < 8 {
            bail!(
                "vram-cache-mb ({vram_budget_mb} MiB) too small: fits only {num_slots} expert slots (need >= 8)"
            );
        }

        let ctx = unsafe {
            oxide_cuda_moe_create(
                IQ3S_GRID.as_ptr(),
                num_slots,
                max_expert_bytes,
                max_hidden,
                max_inter,
            )
        };
        if ctx.is_null() {
            bail!(
                "oxide_cuda_moe_create failed (requested {} slots x {:.2} MiB = {:.1} MiB VRAM)",
                num_slots,
                aligned_slot as f64 / (1024.0 * 1024.0),
                (num_slots * aligned_slot) as f64 / (1024.0 * 1024.0)
            );
        }

        let free_slots = (0..num_slots as u32).rev().collect();
        Ok(Self {
            ctx,
            num_slots,
            slot_bytes: aligned_slot,
            stage_bytes: aligned_stage,
            tick: 0,
            entries: HashMap::with_capacity(num_slots),
            slot_precisions: vec![None; num_slots],
            scratch_gate_ttypes: Vec::with_capacity(num_slots.max(8)),
            scratch_up_ttypes: Vec::with_capacity(num_slots.max(8)),
            scratch_down_ttypes: Vec::with_capacity(num_slots.max(8)),
            scratch_gate_lens: Vec::with_capacity(num_slots.max(8)),
            scratch_up_lens: Vec::with_capacity(num_slots.max(8)),
            free_slots,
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

    /// Maximum expert blob size (bytes) that fits in one VRAM slot.
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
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

    /// Returns (payload_bytes_sum, slot_capacity_bytes_sum) for resident entries.
    pub fn payload_utilization(&self) -> (u64, u64) {
        let mut payload: u64 = 0;
        for entry in self.entries.values() {
            let slot = entry.slot as usize;
            let p = self
                .slot_precisions
                .get(slot)
                .copied()
                .flatten()
                .map(|sp| sp.payload_len() as u64)
                .unwrap_or(self.slot_bytes as u64);
            payload += p;
        }
        let cap = (self.entries.len() as u64) * (self.slot_bytes as u64);
        (payload, cap)
    }

    pub fn allocated_mib(&self) -> f64 {
        (self.num_slots * self.slot_bytes) as f64 / (1024.0 * 1024.0)
    }

    pub fn contains(&self, key: &ExpertKey) -> bool {
        self.entries.contains_key(key)
    }

    /// Halve all tracked VRAM hit counts to match TinyLFU periodic aging.
    pub fn decay_hits(&mut self) {
        for entry in self.entries.values_mut() {
            entry.hits >>= 1;
        }
    }

    /// Synchronize a resident VRAM entry's hit count with persistent TinyLFU frequency.
    pub fn set_hits(&mut self, key: &ExpertKey, hits: u16) {
        if let Some(entry) = self.entries.get_mut(key) {
            entry.hits = hits;
        }
    }

    /// Return the lowest `(hits)` among unprotected VRAM slots (or `None` if a
    /// free slot is still available). Used for LFU-gated promotion so cold/warm
    /// RAM experts never ping-pong evict hotter VRAM experts.
    pub fn min_unprotected_hits(&self, protected: &[ExpertKey]) -> Option<u16> {
        if !self.free_slots.is_empty() {
            return None;
        }
        self.entries
            .iter()
            .filter(|(k, _)| !protected.contains(k))
            .map(|(_, e)| e.hits)
            .min()
    }

    /// Look up an expert in Tier-1 VRAM. Updates recency & frequency on hit.
    pub fn get_slot(&mut self, key: &ExpertKey) -> Option<u32> {
        if let Some(entry) = self.entries.get_mut(key) {
            self.tick = self.tick.wrapping_add(1);
            entry.last_used = self.tick;
            entry.hits = entry.hits.saturating_add(1);
            self.vram_hits += 1;
            Some(entry.slot)
        } else {
            self.vram_misses += 1;
            None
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
        if let Some(entry) = self.entries.get_mut(&key) {
            self.tick = self.tick.wrapping_add(1);
            entry.last_used = self.tick;
            let slot = entry.slot;
            self.slot_precisions[slot as usize] = precision;
            return Ok(slot);
        }

        let slot = if let Some(s) = self.free_slots.pop() {
            s
        } else {
            let victim = self
                .entries
                .iter()
                .filter(|(k, _)| !protected.contains(k))
                .min_by_key(|(k, e)| (e.hits, e.last_used, k.layer, k.expert))
                .map(|(k, _)| *k)
                .ok_or_else(|| anyhow!("no evictable VRAM slot available"))?;
            let evicted = self.entries.remove(&victim).expect("victim existed");
            self.slot_precisions[evicted.slot as usize] = None;
            self.vram_evictions += 1;
            evicted.slot
        };

        let ok = unsafe {
            oxide_cuda_moe_upload_slot(self.ctx, slot as usize, blob.as_ptr(), blob.len())
        };
        if !ok {
            self.free_slots.push(slot);
            bail!("oxide_cuda_moe_upload_slot failed for slot {slot}");
        }

        self.tick = self.tick.wrapping_add(1);
        self.entries.insert(
            key,
            VramEntry {
                slot,
                last_used: self.tick,
                hits: initial_hits,
            },
        );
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
    /// the precision recorded when the slot was uploaded.
    fn validate_slot_precisions(
        &self,
        slot_indices: &[u32],
        precisions: &[SlotPrecision],
    ) -> Result<()> {
        if slot_indices.len() != precisions.len() {
            bail!("mixed-precision launch length mismatch");
        }
        for (i, &slot) in slot_indices.iter().enumerate() {
            if let Some(recorded) = self.slot_precisions.get(slot as usize).copied().flatten() {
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
        if bytes > self.slot_bytes {
            self.release_stage(stage_idx);
            bail!("stage upload size {bytes} exceeds slot capacity {}", self.slot_bytes);
        }

        if let Some(entry) = self.entries.get_mut(&key) {
            self.tick = self.tick.wrapping_add(1);
            entry.last_used = self.tick;
            let slot = entry.slot;
            self.slot_precisions[slot as usize] = precision;
            self.release_stage(stage_idx);
            return Ok(slot);
        }

        let slot = if let Some(s) = self.free_slots.pop() {
            s
        } else {
            let victim = self
                .entries
                .iter()
                .filter(|(k, _)| !protected.contains(k))
                .min_by_key(|(k, e)| (e.hits, e.last_used, k.layer, k.expert))
                .map(|(k, _)| *k);
            match victim {
                Some(victim) => {
                    let evicted = self.entries.remove(&victim).expect("victim existed");
                    self.slot_precisions[evicted.slot as usize] = None;
                    self.vram_evictions += 1;
                    evicted.slot
                }
                None => {
                    self.release_stage(stage_idx);
                    bail!("no evictable VRAM slot available");
                }
            }
        };

        let ok = unsafe {
            oxide_cuda_moe_commit_stage_upload(self.ctx, slot as usize, stage_idx as i32, bytes)
        };
        if !ok {
            self.free_slots.push(slot);
            // C++ commit clears stage_in_use on failure; release is idempotent.
            self.release_stage(stage_idx);
            bail!("oxide_cuda_moe_commit_stage_upload failed for slot {slot}");
        }

        self.tick = self.tick.wrapping_add(1);
        self.entries.insert(
            key,
            VramEntry {
                slot,
                last_used: self.tick,
                hits: initial_hits,
            },
        );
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
}

#[cfg(not(oxide_cuda))]
pub fn cuda_free_vram_bytes() -> usize {
    0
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

    pub fn payload_utilization(&self) -> (u64, u64) {
        (0, 0)
    }

    pub fn allocated_mib(&self) -> f64 {
        0.0
    }

    pub fn contains(&self, _key: &ExpertKey) -> bool {
        false
    }

    /// Halve all tracked VRAM hit counts to match TinyLFU periodic aging.
    pub fn decay_hits(&mut self) {}

    /// Synchronize a resident VRAM entry's hit count with persistent TinyLFU frequency.
    pub fn set_hits(&mut self, _key: &ExpertKey, _hits: u16) {}

    /// Return the lowest `(hits)` among unprotected VRAM slots (or `None` if a
    /// free slot is still available). Used for LFU-gated promotion so cold/warm
    /// RAM experts never ping-pong evict hotter VRAM experts.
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
}
