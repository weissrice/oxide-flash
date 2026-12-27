//! Pure-Rust SwiGLU MoE forward pass over packed `.oxf` expert blobs.

use crate::cache::{select_top_k, select_top_k_into, AlignedExpertCache, ExpertCache, ExpertKey};
use crate::cuda_moe::VramExpertPool;
use crate::engine::KernelTelemetry;
use crate::gguf::{FileSlice, GgufModel, MetaValue, TensorInfo};
use crate::io::{AlignedBuf, DirectReadTarget, DirectUringReader, RING_DEPTH};
use crate::oxf::{coalesce_slices, OxfFile, OxfSlot};
use crate::profile::load_profile;
use crate::quant::{
    block_bytes_for_ttype, dequantize_row_iq2_s, dequantize_row_iq3_s, dequantize_row_iq3_xxs,
    dequantize_row_iq4_nl, dequantize_row_q2_k, dequantize_row_q3_k, dequantize_row_q4_k,
    dequantize_row_q5_k, dequantize_row_q6_k, ggml_dequantize_row, matvec_quant, matvec_quant_q8,
    qk_for_ttype, quantize_row_q8_k, row_bytes_for, BlockQ8K, QK_K, TTYPE_IQ2_S, TTYPE_IQ3_S,
    TTYPE_IQ3_XXS, TTYPE_IQ4_NL, TTYPE_Q2_K, TTYPE_Q3_K, TTYPE_Q4_K, TTYPE_Q5_K, TTYPE_Q6_K,
};
use anyhow::{anyhow, bail, Context, Result};
use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeGeometry {
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub gate_ttype: u32,
    pub up_ttype: u32,
    pub down_ttype: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotPrecision {
    pub gate_ttype: u32,
    pub up_ttype: u32,
    pub down_ttype: u32,
    pub gate_len: usize,
    pub up_len: usize,
    pub down_len: usize,
}

impl SlotPrecision {
    pub fn from_uniform(geom: &MoeGeometry) -> Result<Self> {
        let (gate_len, up_len, down_len) = expected_expert_lengths(geom)?;
        Ok(Self {
            gate_ttype: geom.gate_ttype,
            up_ttype: geom.up_ttype,
            down_ttype: geom.down_ttype,
            gate_len,
            up_len,
            down_len,
        })
    }

    pub fn from_oxf_slot(slot: &OxfSlot, geom: &MoeGeometry) -> Result<Self> {
        let gate_ttype = slot.resolved_gate_ttype(geom.gate_ttype);
        let up_ttype = slot.resolved_up_ttype(geom.up_ttype);
        let down_ttype = slot.resolved_down_ttype(geom.down_ttype);
        let gate_len = checked_rows_bytes(gate_ttype, geom.inter_dim, geom.hidden_dim)?;
        let up_len = checked_rows_bytes(up_ttype, geom.inter_dim, geom.hidden_dim)?;
        let down_len = checked_rows_bytes(down_ttype, geom.hidden_dim, geom.inter_dim)?;
        if slot.gate_len as usize != gate_len
            || slot.up_len as usize != up_len
            || slot.down_len as usize != down_len
        {
            bail!(
                "slot precision length mismatch: slot has gate={} up={} down={}, expected gate={gate_len} up={up_len} down={down_len} for ttypes ({gate_ttype}, {up_ttype}, {down_ttype})",
                slot.gate_len,
                slot.up_len,
                slot.down_len
            );
        }
        Ok(Self {
            gate_ttype,
            up_ttype,
            down_ttype,
            gate_len,
            up_len,
            down_len,
        })
    }

    pub fn payload_len(&self) -> usize {
        self.gate_len + self.up_len + self.down_len
    }
}

fn oxf_slot_precision(oxf: &OxfFile, key: ExpertKey, geom: &MoeGeometry) -> Result<SlotPrecision> {
    let slot = oxf
        .slot(key.layer, key.expert)
        .ok_or_else(|| anyhow!("missing .oxf slot ({}, {})", key.layer, key.expert))?;
    SlotPrecision::from_oxf_slot(slot, geom)
}

/// O(1) lookup into the validated per-(layer, expert) precision table built at
/// open time. Falls back to parsing the `.oxf` slot only when the table has no
/// entry (e.g. zero-padded slots that were not pre-validated).
#[inline]
fn cached_slot_precision(
    oxf: &OxfFile,
    cache: &[Option<SlotPrecision>],
    key: ExpertKey,
    geom: &MoeGeometry,
) -> Result<SlotPrecision> {
    if let Some(rel_layer) = key.layer.checked_sub(oxf.header.first_layer) {
        let idx = rel_layer as usize * oxf.header.expert_count as usize + key.expert as usize;
        if let Some(precision) = cache.get(idx).copied().flatten() {
            return Ok(precision);
        }
    }
    oxf_slot_precision(oxf, key, geom)
}

fn checked_rows_bytes(ttype: u32, n_rows: usize, n_cols: usize) -> Result<usize> {
    let row_bytes = row_bytes_for(ttype, n_cols)?;
    n_rows
        .checked_mul(row_bytes)
        .ok_or_else(|| anyhow!("quantized tensor byte size overflow"))
}

fn expected_expert_lengths(geom: &MoeGeometry) -> Result<(usize, usize, usize)> {
    let gate = checked_rows_bytes(geom.gate_ttype, geom.inter_dim, geom.hidden_dim)?;
    let up = checked_rows_bytes(geom.up_ttype, geom.inter_dim, geom.hidden_dim)?;
    let down = checked_rows_bytes(geom.down_ttype, geom.hidden_dim, geom.inter_dim)?;
    Ok((gate, up, down))
}

/// Number of trailing MTP (NextN) layers declared by `{arch}.nextn_predict_layers`.
fn nextn_predict_layers(model: &GgufModel) -> u32 {
    let key = format!("{}.nextn_predict_layers", model.info.arch);
    model
        .metadata
        .get(&key)
        .and_then(|v| match v {
            MetaValue::U8(x) => Some(*x as u32),
            MetaValue::U16(x) => Some(*x as u32),
            MetaValue::U32(x) => Some(*x),
            MetaValue::U64(x) => Some(*x as u32),
            MetaValue::I8(x) if *x >= 0 => Some(*x as u32),
            MetaValue::I16(x) if *x >= 0 => Some(*x as u32),
            MetaValue::I32(x) if *x >= 0 => Some(*x as u32),
            MetaValue::I64(x) if *x >= 0 => Some(*x as u32),
            _ => None,
        })
        .unwrap_or(0)
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Compute a TinyLFU admission/priority delta from router weight and layer depth.
/// Shallower layers get a small multiplier (1.35x at layer 0 tapering to 1.0x at
/// the deepest layer) so early-layer experts are preferentially retained in VRAM.
/// Compact per-row symmetric INT8 (`[-127, 127]`) router weight matrix for
/// fast Fate-style next-layer expert lookahead prefetch. Cuts router memory
/// 4x (e.g., 80 MiB -> 20 MiB on 40L x 256E x 2048H) and uses AVX2 `maddubs`
/// so prefetch prediction stays well under 0.03 ms/layer.
pub struct QuantizedRouterWeights {
    pub n_expert: usize,
    pub hidden_dim: usize,
    pub scales: Vec<f32>,
    pub qs: Vec<i8>,
}

impl QuantizedRouterWeights {
    pub fn from_f32(n_expert: usize, hidden_dim: usize, weights: &[f32]) -> Self {
        let count = n_expert.saturating_mul(hidden_dim);
        debug_assert!(weights.len() >= count);
        let mut scales = Vec::with_capacity(n_expert);
        let mut qs = Vec::with_capacity(count);
        for e in 0..n_expert {
            let row = &weights[e * hidden_dim..(e + 1) * hidden_dim];
            let mut amax = 0.0f32;
            for &v in row {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            if amax > 0.0 {
                let scale = amax / 127.0;
                let inv = 127.0 / amax;
                scales.push(scale);
                for &v in row {
                    qs.push((v * inv).round().clamp(-127.0, 127.0) as i8);
                }
            } else {
                scales.push(0.0);
                qs.resize(qs.len() + hidden_dim, 0);
            }
        }
        Self {
            n_expert,
            hidden_dim,
            scales,
            qs,
        }
    }
}

#[inline]
fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    let mut sum = 0i32;
    for (&av, &bv) in a.iter().zip(b.iter()) {
        sum += (av as i32) * (bv as i32);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32(sum128, 0b01_00_11_10);
    let sum64 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32(sum64, 0b00_01_00_01);
    let sum32 = _mm_add_epi32(sum64, shuf2);
    _mm_cvtsi128_si32(sum32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let len = a.len().min(b.len());
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    let n32 = len & !31;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i < n32 {
        let va = _mm256_loadu_si256(ap.add(i) as *const __m256i);
        let vb = _mm256_loadu_si256(bp.add(i) as *const __m256i);
        // Both va and vb are quantized into [-127, 127], so abs(va) in [0, 127]
        // and sign(va)*vb in [-127, 127] never overflow maddubs_epi16.
        let abs_a = _mm256_sign_epi8(va, va);
        let sgn_b = _mm256_sign_epi8(vb, va);
        let prod16 = _mm256_maddubs_epi16(abs_a, sgn_b);
        let prod32 = _mm256_madd_epi16(prod16, ones16);
        acc = _mm256_add_epi32(acc, prod32);
        i += 32;
    }
    let mut sum = hsum256_epi32(acc);
    while i < len {
        sum += (*ap.add(i) as i32) * (*bp.add(i) as i32);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_2rows_avx2(r0: &[i8], r1: &[i8], x: &[i8]) -> (i32, i32) {
    use std::arch::x86_64::*;
    let len = x.len().min(r0.len()).min(r1.len());
    let ones16 = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut i = 0usize;
    let n32 = len & !31;
    let p0 = r0.as_ptr();
    let p1 = r1.as_ptr();
    let px = x.as_ptr();
    while i < n32 {
        let vx = _mm256_loadu_si256(px.add(i) as *const __m256i);
        let abs_x = _mm256_sign_epi8(vx, vx);
        let v0 = _mm256_loadu_si256(p0.add(i) as *const __m256i);
        let v1 = _mm256_loadu_si256(p1.add(i) as *const __m256i);
        let s0 = _mm256_sign_epi8(v0, vx);
        let s1 = _mm256_sign_epi8(v1, vx);
        let m0 = _mm256_maddubs_epi16(abs_x, s0);
        let m1 = _mm256_maddubs_epi16(abs_x, s1);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(m0, ones16));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(m1, ones16));
        i += 32;
    }
    let mut s0 = hsum256_epi32(acc0);
    let mut s1 = hsum256_epi32(acc1);
    while i < len {
        let xv = *px.add(i) as i32;
        s0 += (*p0.add(i) as i32) * xv;
        s1 += (*p1.add(i) as i32) * xv;
        i += 1;
    }
    (s0, s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_4rows_avx2(
    r0: &[i8],
    r1: &[i8],
    r2: &[i8],
    r3: &[i8],
    x: &[i8],
) -> (i32, i32, i32, i32) {
    use std::arch::x86_64::*;
    let len = x.len().min(r0.len()).min(r1.len()).min(r2.len()).min(r3.len());
    let ones16 = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();
    let mut i = 0usize;
    let n32 = len & !31;
    let p0 = r0.as_ptr();
    let p1 = r1.as_ptr();
    let p2 = r2.as_ptr();
    let p3 = r3.as_ptr();
    let px = x.as_ptr();
    while i < n32 {
        let vx = _mm256_loadu_si256(px.add(i) as *const __m256i);
        let abs_x = _mm256_sign_epi8(vx, vx);
        let v0 = _mm256_loadu_si256(p0.add(i) as *const __m256i);
        let v1 = _mm256_loadu_si256(p1.add(i) as *const __m256i);
        let v2 = _mm256_loadu_si256(p2.add(i) as *const __m256i);
        let v3 = _mm256_loadu_si256(p3.add(i) as *const __m256i);
        let m0 = _mm256_maddubs_epi16(abs_x, _mm256_sign_epi8(v0, vx));
        let m1 = _mm256_maddubs_epi16(abs_x, _mm256_sign_epi8(v1, vx));
        let m2 = _mm256_maddubs_epi16(abs_x, _mm256_sign_epi8(v2, vx));
        let m3 = _mm256_maddubs_epi16(abs_x, _mm256_sign_epi8(v3, vx));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(m0, ones16));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(m1, ones16));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(m2, ones16));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(m3, ones16));
        i += 32;
    }
    let mut s0 = hsum256_epi32(acc0);
    let mut s1 = hsum256_epi32(acc1);
    let mut s2 = hsum256_epi32(acc2);
    let mut s3 = hsum256_epi32(acc3);
    while i < len {
        let xv = *px.add(i) as i32;
        s0 += (*p0.add(i) as i32) * xv;
        s1 += (*p1.add(i) as i32) * xv;
        s2 += (*p2.add(i) as i32) * xv;
        s3 += (*p3.add(i) as i32) * xv;
        i += 1;
    }
    (s0, s1, s2, s3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_f32_to_i8_avx2(x: &[f32], out: &mut [i8]) -> bool {
    use std::arch::x86_64::*;
    let len = x.len().min(out.len());
    let p = x.as_ptr();
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let mut vmax0 = _mm256_setzero_ps();
    let mut vmax1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let n16 = len & !15;
    while i < n16 {
        let a0 = _mm256_and_ps(_mm256_loadu_ps(p.add(i)), abs_mask);
        let a1 = _mm256_and_ps(_mm256_loadu_ps(p.add(i + 8)), abs_mask);
        vmax0 = _mm256_max_ps(a0, vmax0);
        vmax1 = _mm256_max_ps(a1, vmax1);
        i += 16;
    }
    let vmax = _mm256_max_ps(vmax0, vmax1);
    let hi = _mm256_extractf128_ps(vmax, 1);
    let lo = _mm256_castps256_ps128(vmax);
    let m128 = _mm_max_ps(lo, hi);
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
    let mut amax = _mm_cvtss_f32(m32);
    while i < len {
        let a = (*p.add(i)).abs();
        if a > amax {
            amax = a;
        }
        i += 1;
    }
    if !(amax > 0.0) {
        return false;
    }
    let inv = 127.0 / amax;
    let vinv = _mm256_set1_ps(inv);
    let vmin_f = _mm256_set1_ps(-127.0);
    let vmax_f = _mm256_set1_ps(127.0);
    let vmin_i = _mm256_set1_epi32(-127);
    let vmax_i = _mm256_set1_epi32(127);
    let op = out.as_mut_ptr();
    i = 0;
    while i < n16 {
        let v0 = _mm256_mul_ps(_mm256_loadu_ps(p.add(i)), vinv);
        let v1 = _mm256_mul_ps(_mm256_loadu_ps(p.add(i + 8)), vinv);
        let c0 = _mm256_max_ps(_mm256_min_ps(v0, vmax_f), vmin_f);
        let c1 = _mm256_max_ps(_mm256_min_ps(v1, vmax_f), vmin_f);
        let q0 = _mm256_max_epi32(vmin_i, _mm256_min_epi32(_mm256_cvtps_epi32(c0), vmax_i));
        let q1 = _mm256_max_epi32(vmin_i, _mm256_min_epi32(_mm256_cvtps_epi32(c1), vmax_i));
        let p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0b11_01_10_00);
        let q8 = _mm_packs_epi16(
            _mm256_castsi256_si128(p16),
            _mm256_extracti128_si256(p16, 1),
        );
        _mm_storeu_si128(op.add(i) as *mut __m128i, q8);
        i += 16;
    }
    while i < len {
        *op.add(i) = ((*p.add(i)) * inv).round().clamp(-127.0, 127.0) as i8;
        i += 1;
    }
    true
}

#[inline]
fn quantize_f32_to_i8_symmetric(x: &[f32], out: &mut [i8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability verified above.
        return unsafe { quantize_f32_to_i8_avx2(x, out) };
    }
    let mut amax = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if !(amax > 0.0) {
        return false;
    }
    let inv = 127.0 / amax;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        *dst = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    true
}

/// Predict the top-`top_k` expert IDs for layer `L+1` into `out` using
/// quantized INT8 router weights and 4-row unrolled AVX2 `maddubs` dot products.
pub fn predict_next_layer_experts_q8_into(
    router: &QuantizedRouterWeights,
    x: &[f32],
    top_k: usize,
    out: &mut Vec<u32>,
) {
    out.clear();
    let n_expert = router.n_expert;
    let hidden_dim = router.hidden_dim;
    if n_expert == 0
        || hidden_dim == 0
        || x.len() < hidden_dim
        || router.qs.len() < n_expert * hidden_dim
        || router.scales.len() < n_expert
        || top_k == 0
    {
        return;
    }
    let x_slice = &x[..hidden_dim];
    let mut stack_q = [0i8; 4096];
    let mut heap_q: Vec<i8>;
    let x_q: &mut [i8] = if hidden_dim <= stack_q.len() {
        &mut stack_q[..hidden_dim]
    } else {
        heap_q = vec![0i8; hidden_dim];
        &mut heap_q[..]
    };
    if !quantize_f32_to_i8_symmetric(x_slice, x_q) {
        out.extend(0..top_k.min(n_expert) as u32);
        return;
    }

    let mut stack_scores = [0.0f32; 512];
    let mut heap_scores: Vec<f32>;
    let scores: &mut [f32] = if n_expert <= stack_scores.len() {
        &mut stack_scores[..n_expert]
    } else {
        heap_scores = vec![0.0f32; n_expert];
        &mut heap_scores[..]
    };
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    if use_avx2 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let mut e = 0usize;
            while e + 3 < n_expert {
                let r0 = &router.qs[e * hidden_dim..(e + 1) * hidden_dim];
                let r1 = &router.qs[(e + 1) * hidden_dim..(e + 2) * hidden_dim];
                let r2 = &router.qs[(e + 2) * hidden_dim..(e + 3) * hidden_dim];
                let r3 = &router.qs[(e + 3) * hidden_dim..(e + 4) * hidden_dim];
                let (d0, d1, d2, d3) = dot_i8_4rows_avx2(r0, r1, r2, r3, x_q);
                scores[e] = (d0 as f32) * router.scales[e];
                scores[e + 1] = (d1 as f32) * router.scales[e + 1];
                scores[e + 2] = (d2 as f32) * router.scales[e + 2];
                scores[e + 3] = (d3 as f32) * router.scales[e + 3];
                e += 4;
            }
            while e + 1 < n_expert {
                let r0 = &router.qs[e * hidden_dim..(e + 1) * hidden_dim];
                let r1 = &router.qs[(e + 1) * hidden_dim..(e + 2) * hidden_dim];
                let (d0, d1) = dot_i8_2rows_avx2(r0, r1, x_q);
                scores[e] = (d0 as f32) * router.scales[e];
                scores[e + 1] = (d1 as f32) * router.scales[e + 1];
                e += 2;
            }
            if e < n_expert {
                let r0 = &router.qs[e * hidden_dim..(e + 1) * hidden_dim];
                let d0 = dot_i8_avx2(r0, x_q);
                scores[e] = (d0 as f32) * router.scales[e];
            }
        }
    } else {
        for e in 0..n_expert {
            let r = &router.qs[e * hidden_dim..(e + 1) * hidden_dim];
            let d = dot_i8_scalar(r, x_q);
            scores[e] = (d as f32) * router.scales[e];
        }
    }

    let k = top_k.min(n_expert);
    let mut picked = Vec::with_capacity(k);
    select_top_k_into(scores, k, &mut picked);
    out.extend(picked.into_iter().map(|id| id as u32));
}

/// Predict the top-`top_k` expert IDs for layer `L+1` using quantized INT8
/// router weights and 4-row unrolled AVX2 `maddubs` integer dot products.
#[cfg_attr(not(test), allow(dead_code))]
pub fn predict_next_layer_experts_q8(
    router: &QuantizedRouterWeights,
    x: &[f32],
    top_k: usize,
) -> Vec<u32> {
    let mut out = Vec::with_capacity(top_k.min(router.n_expert));
    predict_next_layer_experts_q8_into(router, x, top_k, &mut out);
    out
}

/// Load tiny F32/F16 router gate matrices (`blk.{L}.ffn_gate_inp.weight`) from
/// the GGUF and quantize them to compact symmetric INT8 so layer `L` can
/// predict layer `L+1`'s top experts with zero training (Fate-style lookahead).
fn load_router_weights(
    model: &GgufModel,
    first_layer: u32,
    end_layer: u32,
) -> HashMap<u32, QuantizedRouterWeights> {
    let mut out = HashMap::new();
    for layer in first_layer..end_layer {
        let name = format!("blk.{layer}.ffn_gate_inp.weight");
        let Some(t) = model.tensors.iter().find(|t| t.name == name) else {
            continue;
        };
        if t.dims.len() != 2 || (t.ttype != 0 && t.ttype != 1) {
            continue;
        }
        let hidden_dim = t.dims[0] as usize;
        let n_expert = t.dims[1] as usize;
        let count = hidden_dim.saturating_mul(n_expert);
        let Some(shard_path) = model.shard_paths.get(t.shard_index as usize) else {
            continue;
        };
        let Ok(mut f) = std::fs::File::open(shard_path) else {
            continue;
        };
        use std::io::{Read, Seek, SeekFrom};
        if f.seek(SeekFrom::Start(t.abs_offset)).is_err() {
            continue;
        }
        let mut raw = vec![0u8; t.byte_size as usize];
        if f.read_exact(&mut raw).is_err() {
            continue;
        }
        let mut weights = Vec::with_capacity(count);
        if t.ttype == 0 && raw.len() >= count * 4 {
            for chunk in raw[..count * 4].chunks_exact(4) {
                weights.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        } else if t.ttype == 1 && raw.len() >= count * 2 {
            for chunk in raw[..count * 2].chunks_exact(2) {
                weights.push(crate::quant::f16_to_f32(u16::from_le_bytes([
                    chunk[0], chunk[1],
                ])));
            }
        } else {
            continue;
        }
        out.insert(
            layer,
            QuantizedRouterWeights::from_f32(n_expert, hidden_dim, &weights),
        );
    }
    out
}

/// Predict the top-`top_k` expert IDs for layer `L+1` by dotting layer `L`'s
/// hidden state `x` against layer `L+1`'s router matrix `[n_expert, hidden_dim]`.
#[allow(dead_code)]
pub fn predict_next_layer_experts(
    router_w: &[f32],
    n_expert: usize,
    hidden_dim: usize,
    x: &[f32],
    top_k: usize,
) -> Vec<u32> {
    if n_expert == 0 || hidden_dim == 0 || x.len() < hidden_dim || router_w.len() < n_expert * hidden_dim || top_k == 0 {
        return Vec::new();
    }
    let x_slice = &x[..hidden_dim];
    let mut scores: Vec<(u32, f32)> = Vec::with_capacity(n_expert);
    for e in 0..n_expert {
        let row = &router_w[e * hidden_dim..(e + 1) * hidden_dim];
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut i = 0usize;
        let n4 = hidden_dim & !3;
        while i < n4 {
            acc0 += row[i] * x_slice[i];
            acc1 += row[i + 1] * x_slice[i + 1];
            acc2 += row[i + 2] * x_slice[i + 2];
            acc3 += row[i + 3] * x_slice[i + 3];
            i += 4;
        }
        let mut sum = (acc0 + acc1) + (acc2 + acc3);
        while i < hidden_dim {
            sum += row[i] * x_slice[i];
            i += 1;
        }
        scores.push((e as u32, sum));
    }
    let k = top_k.min(n_expert);
    scores.select_nth_unstable_by(k.saturating_sub(1), |a, b| {
        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
    });
    scores.truncate(k);
    scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scores.into_iter().map(|(id, _)| id).collect()
}

pub fn compute_lfu_delta(weight: f32, layer: u32, total_layers: u32) -> u16 {
    let base = ((weight.clamp(0.0, 1.0) * 16.0).round() as u16).max(1);
    let shallow_mult = if total_layers > 1 {
        let depth = (layer as f32) / ((total_layers - 1) as f32);
        1.35 - 0.35 * depth.clamp(0.0, 1.0)
    } else {
        1.0
    };
    ((base as f32) * shallow_mult).round().max(1.0) as u16
}

#[allow(clippy::too_many_arguments)]
fn forward_expert_with_buffers_precision(
    blob: &[u8],
    geom: &MoeGeometry,
    precision: &SlotPrecision,
    x: &[f32],
    weight: f32,
    gate_out: &mut [f32],
    up_out: &mut [f32],
    act: &mut [f32],
    down_out: &mut [f32],
    layer_out: &mut [f32],
) -> Result<()> {
    let total = precision
        .gate_len
        .checked_add(precision.up_len)
        .and_then(|v| v.checked_add(precision.down_len))
        .ok_or_else(|| anyhow!("fused expert blob size overflow"))?;
    if blob.len() < total {
        bail!(
            "fused expert blob too small: need {total} bytes, got {}",
            blob.len()
        );
    }
    if x.len() != geom.hidden_dim
        || layer_out.len() != geom.hidden_dim
        || gate_out.len() != geom.inter_dim
        || up_out.len() != geom.inter_dim
        || act.len() != geom.inter_dim
        || down_out.len() != geom.hidden_dim
    {
        bail!("MoE forward buffer dimensions do not match geometry");
    }

    let gate_bytes = &blob[..precision.gate_len];
    let up_bytes =
        &blob[precision.gate_len..precision.gate_len + precision.up_len];
    let down_bytes = &blob[precision.gate_len + precision.up_len
        ..precision.gate_len + precision.up_len + precision.down_len];

    matvec_quant(
        gate_bytes,
        precision.gate_ttype,
        geom.inter_dim,
        geom.hidden_dim,
        x,
        gate_out,
    )?;
    matvec_quant(
        up_bytes,
        precision.up_ttype,
        geom.inter_dim,
        geom.hidden_dim,
        x,
        up_out,
    )?;
    for i in 0..geom.inter_dim {
        act[i] = silu(gate_out[i]) * up_out[i];
    }
    matvec_quant(
        down_bytes,
        precision.down_ttype,
        geom.hidden_dim,
        geom.inter_dim,
        act,
        down_out,
    )?;
    for i in 0..geom.hidden_dim {
        layer_out[i] += weight * down_out[i];
    }
    Ok(())
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
fn forward_expert_with_buffers(
    blob: &[u8],
    geom: &MoeGeometry,
    x: &[f32],
    weight: f32,
    gate_out: &mut [f32],
    up_out: &mut [f32],
    act: &mut [f32],
    down_out: &mut [f32],
    layer_out: &mut [f32],
) -> Result<()> {
    let precision = SlotPrecision::from_uniform(geom)?;
    forward_expert_with_buffers_precision(
        blob,
        geom,
        &precision,
        x,
        weight,
        gate_out,
        up_out,
        act,
        down_out,
        layer_out,
    )
}

/// Run one full mixed-precision SwiGLU MoE expert on a contiguous
/// `gate || up || down` blob and accumulate `weight * down_out` into `layer_out`.
#[allow(clippy::too_many_arguments)]
pub fn forward_expert_with_precision(
    blob: &[u8],
    geom: &MoeGeometry,
    precision: &SlotPrecision,
    x: &[f32],
    weight: f32,
    layer_out: &mut [f32],
) -> Result<()> {
    if x.len() != geom.hidden_dim {
        bail!(
            "expert input length {} does not match hidden_dim {}",
            x.len(),
            geom.hidden_dim
        );
    }
    if layer_out.len() != geom.hidden_dim {
        bail!(
            "layer output length {} does not match hidden_dim {}",
            layer_out.len(),
            geom.hidden_dim
        );
    }
    let mut gate_out = vec![0.0f32; geom.inter_dim];
    let mut up_out = vec![0.0f32; geom.inter_dim];
    let mut act = vec![0.0f32; geom.inter_dim];
    let mut down_out = vec![0.0f32; geom.hidden_dim];
    forward_expert_with_buffers_precision(
        blob,
        geom,
        precision,
        x,
        weight,
        &mut gate_out,
        &mut up_out,
        &mut act,
        &mut down_out,
        layer_out,
    )
}

/// Run one full SwiGLU MoE expert on a contiguous `gate || up || down` blob and
/// accumulate `weight * down_out` into `layer_out`.
#[allow(dead_code)]
pub fn forward_expert(
    blob: &[u8],
    geom: &MoeGeometry,
    x: &[f32],
    weight: f32,
    layer_out: &mut [f32],
) -> Result<()> {
    let precision = SlotPrecision::from_uniform(geom)?;
    forward_expert_with_precision(blob, geom, &precision, x, weight, layer_out)
}

#[allow(clippy::too_many_arguments)]
fn forward_expert_with_buffers_q8_precision(
    blob: &[u8],
    geom: &MoeGeometry,
    precision: &SlotPrecision,
    x_q8: &[BlockQ8K],
    weight: f32,
    gate_out: &mut [f32],
    up_out: &mut [f32],
    act: &mut [f32],
    act_q8: &mut Vec<BlockQ8K>,
    down_out: &mut [f32],
    layer_out: &mut [f32],
) -> Result<()> {
    let total = precision
        .gate_len
        .checked_add(precision.up_len)
        .and_then(|v| v.checked_add(precision.down_len))
        .ok_or_else(|| anyhow!("fused expert blob size overflow"))?;
    if blob.len() < total {
        bail!(
            "fused expert blob too small: need {total} bytes, got {}",
            blob.len()
        );
    }

    let gate_bytes = &blob[..precision.gate_len];
    let up_bytes =
        &blob[precision.gate_len..precision.gate_len + precision.up_len];
    let down_bytes = &blob[precision.gate_len + precision.up_len
        ..precision.gate_len + precision.up_len + precision.down_len];

    matvec_quant_q8(
        gate_bytes,
        precision.gate_ttype,
        geom.inter_dim,
        geom.hidden_dim,
        x_q8,
        gate_out,
    )?;
    matvec_quant_q8(
        up_bytes,
        precision.up_ttype,
        geom.inter_dim,
        geom.hidden_dim,
        x_q8,
        up_out,
    )?;
    for i in 0..geom.inter_dim {
        act[i] = silu(gate_out[i]) * up_out[i];
    }
    quantize_row_q8_k(act, act_q8);
    matvec_quant_q8(
        down_bytes,
        precision.down_ttype,
        geom.hidden_dim,
        geom.inter_dim,
        act_q8,
        down_out,
    )?;
    for i in 0..geom.hidden_dim {
        layer_out[i] += weight * down_out[i];
    }
    Ok(())
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
fn forward_expert_with_buffers_q8(
    blob: &[u8],
    geom: &MoeGeometry,
    x_q8: &[BlockQ8K],
    weight: f32,
    gate_out: &mut [f32],
    up_out: &mut [f32],
    act: &mut [f32],
    act_q8: &mut Vec<BlockQ8K>,
    down_out: &mut [f32],
    layer_out: &mut [f32],
) -> Result<()> {
    let precision = SlotPrecision::from_uniform(geom)?;
    forward_expert_with_buffers_q8_precision(
        blob,
        geom,
        &precision,
        x_q8,
        weight,
        gate_out,
        up_out,
        act,
        act_q8,
        down_out,
        layer_out,
    )
}

#[derive(Debug, Clone, Copy)]
struct ExpertInput {
    addr: usize,
    len: usize,
    weight: f32,
    precision: SlotPrecision,
}

/// Persistent zero-allocation worker pool for MoE expert compute.
/// Supports BOTH expert-parallel mode (`entries.len() >= 4`) AND 8-thread
/// intra-expert row-parallel mode (`entries.len() <= 3`, the common case at
/// 80%+ VRAM hit rate where 1–2 experts run on CPU while the GPU computes the
/// VRAM-resident experts in parallel!).
#[derive(Clone, Copy)]
enum MoePoolJob {
    ExpertParallel {
        entries_ptr: usize,
        entries_len: usize,
        geom: MoeGeometry,
        x_q8_ptr: usize,
        x_q8_len: usize,
        active_workers: usize,
    },
    RowParallelGateUp {
        gate_ptr: usize,
        up_ptr: usize,
        gate_row_bytes: usize,
        up_row_bytes: usize,
        gate_ttype: u32,
        up_ttype: u32,
        hidden_dim: usize,
        inter_dim: usize,
        x_q8_ptr: usize,
        x_q8_len: usize,
        gate_out_ptr: usize,
        up_out_ptr: usize,
        active_workers: usize,
    },
    RowParallelDown {
        down_ptr: usize,
        down_row_bytes: usize,
        down_ttype: u32,
        hidden_dim: usize,
        inter_dim: usize,
        act_q8_ptr: usize,
        act_q8_len: usize,
        weight: f32,
        layer_out_ptr: usize,
        active_workers: usize,
    },
}

struct MoePoolShared {
    /// Single-writer, multi-reader job slot synchronized via `gen_atomic`
    /// (`SeqCst`/`Acquire`) and `done_count` (`Release`/`Acquire`).
    /// The main thread only writes `job_slot` after `wait_workers()` has
    /// confirmed every worker finished the prior generation.
    job_slot: UnsafeCell<Option<MoePoolJob>>,
    sleep_lock: Mutex<()>,
    cv: Condvar,
    sleeping_workers: AtomicUsize,
    gen_atomic: AtomicUsize,
    done_count: AtomicUsize,
    shutdown: AtomicBool,
    partials: Mutex<Vec<Vec<f32>>>,
}

// SAFETY: `job_slot` is exclusively written by the owning `MoeThreadPool`
// (`&mut self`) while no worker is active (`done_count == worker_count`),
// published via `gen_atomic.store(..., SeqCst)`, and only read by workers
// after `gen_atomic.load(Acquire)` observes the new generation and before
// `done_count.fetch_add(1, Release)` releases it.
unsafe impl Sync for MoePoolShared {}

#[inline]
fn exec_row_gate_up(
    worker_idx: usize,
    active_workers: usize,
    gate_ptr: usize,
    up_ptr: usize,
    gate_row_bytes: usize,
    up_row_bytes: usize,
    gate_ttype: u32,
    up_ttype: u32,
    hidden_dim: usize,
    inter_dim: usize,
    x_q8: &[BlockQ8K],
    gate_out_ptr: usize,
    up_out_ptr: usize,
) {
    let chunk = inter_dim.div_ceil(active_workers);
    let start = worker_idx * chunk;
    let end = (start + chunk).min(inter_dim);
    if start >= end {
        return;
    }
    let rows = end - start;
    unsafe {
        let g_slice = std::slice::from_raw_parts(
            (gate_ptr as *const u8).add(start * gate_row_bytes),
            rows * gate_row_bytes,
        );
        let u_slice = std::slice::from_raw_parts(
            (up_ptr as *const u8).add(start * up_row_bytes),
            rows * up_row_bytes,
        );
        let g_out = std::slice::from_raw_parts_mut((gate_out_ptr as *mut f32).add(start), rows);
        let u_out = std::slice::from_raw_parts_mut((up_out_ptr as *mut f32).add(start), rows);
        let _ = matvec_quant_q8(g_slice, gate_ttype, rows, hidden_dim, x_q8, g_out);
        let _ = matvec_quant_q8(u_slice, up_ttype, rows, hidden_dim, x_q8, u_out);
    }
}

#[inline]
fn exec_row_down(
    worker_idx: usize,
    active_workers: usize,
    down_ptr: usize,
    down_row_bytes: usize,
    down_ttype: u32,
    hidden_dim: usize,
    inter_dim: usize,
    act_q8: &[BlockQ8K],
    weight: f32,
    layer_out_ptr: usize,
    tmp_down: &mut [f32],
) {
    let chunk = hidden_dim.div_ceil(active_workers);
    let start = worker_idx * chunk;
    let end = (start + chunk).min(hidden_dim);
    if start >= end {
        return;
    }
    let rows = end - start;
    unsafe {
        let d_slice = std::slice::from_raw_parts(
            (down_ptr as *const u8).add(start * down_row_bytes),
            rows * down_row_bytes,
        );
        let out_slice =
            std::slice::from_raw_parts_mut((layer_out_ptr as *mut f32).add(start), rows);
        let tmp = &mut tmp_down[..rows];
        let _ = matvec_quant_q8(d_slice, down_ttype, rows, inter_dim, act_q8, tmp);
        for i in 0..rows {
            out_slice[i] += weight * tmp[i];
        }
    }
}

struct MoeThreadPool {
    shared: Arc<MoePoolShared>,
    handles: Vec<std::thread::JoinHandle<()>>,
    num_threads: usize,
    cur_gen: usize,
    /// Scratch buffers for worker 0 (main thread) so we never allocate per layer.
    x_q8: Vec<BlockQ8K>,
    main_acc: Vec<f32>,
    main_gate: Vec<f32>,
    main_up: Vec<f32>,
    main_act: Vec<f32>,
    main_act_q8: Vec<BlockQ8K>,
    main_down: Vec<f32>,
}

impl MoeThreadPool {
    fn new(num_threads: usize, hidden_dim: usize, inter_dim: usize) -> Self {
        let num_threads = num_threads.max(1);
        let worker_count = num_threads.saturating_sub(1);
        let mut initial_partials = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            initial_partials.push(vec![0.0f32; hidden_dim]);
        }
        let shared = Arc::new(MoePoolShared {
            job_slot: UnsafeCell::new(None),
            sleep_lock: Mutex::new(()),
            cv: Condvar::new(),
            sleeping_workers: AtomicUsize::new(0),
            gen_atomic: AtomicUsize::new(0),
            done_count: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            partials: Mutex::new(initial_partials),
        });

        let mut handles = Vec::with_capacity(worker_count);
        for worker_idx in 1..num_threads {
            let shared_ref = Arc::clone(&shared);
            handles.push(std::thread::spawn(move || {
                let mut acc = vec![0.0f32; hidden_dim];
                let mut gate_out = vec![0.0f32; inter_dim];
                let mut up_out = vec![0.0f32; inter_dim];
                let mut act = vec![0.0f32; inter_dim];
                let mut act_q8 = Vec::with_capacity(inter_dim / QK_K);
                let mut down_out = vec![0.0f32; hidden_dim];
                let mut seen_gen: usize = 0;

                loop {
                    // Lock-free spin-wait (~4000 PAUSE iterations ~= 40-60 us) so
                    // back-to-back GateUp -> Down -> RouterPredict dispatches wake
                    // workers without a futex syscall or mutex contention.
                    let mut spins = 0usize;
                    let cur_gen = loop {
                        let g = shared_ref.gen_atomic.load(Ordering::Acquire);
                        if g != seen_gen {
                            break g;
                        }
                        if shared_ref.shutdown.load(Ordering::Acquire) {
                            return;
                        }
                        if spins < 4000 {
                            std::hint::spin_loop();
                            spins += 1;
                        } else {
                            shared_ref.sleeping_workers.fetch_add(1, Ordering::SeqCst);
                            let g2 = shared_ref.gen_atomic.load(Ordering::SeqCst);
                            if g2 != seen_gen {
                                shared_ref.sleeping_workers.fetch_sub(1, Ordering::Relaxed);
                                break g2;
                            }
                            if shared_ref.shutdown.load(Ordering::SeqCst) {
                                shared_ref.sleeping_workers.fetch_sub(1, Ordering::Relaxed);
                                return;
                            }
                            {
                                let guard = shared_ref.sleep_lock.lock().unwrap();
                                drop(shared_ref.cv.wait_while(guard, |_| {
                                    shared_ref.gen_atomic.load(Ordering::Acquire) == seen_gen
                                        && !shared_ref.shutdown.load(Ordering::Acquire)
                                }));
                            }
                            shared_ref.sleeping_workers.fetch_sub(1, Ordering::Relaxed);
                            spins = 0;
                        }
                    };
                    if shared_ref.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    seen_gen = cur_gen;

                    // SAFETY: `gen_atomic` Acquire/SeqCst load synchronized-with the
                    // main thread's SeqCst store after writing `job_slot`, and the
                    // main thread will not overwrite `job_slot` until all workers
                    // finish and signal `done_count` via `DoneGuard`.
                    let job_opt = unsafe { *shared_ref.job_slot.get() };

                    if let Some(job) = job_opt {
                        // Even a worker panic marks the generation done so the
                        // caller's `wait_workers` cannot hang forever.
                        struct DoneGuard<'a>(&'a AtomicUsize);
                        impl Drop for DoneGuard<'_> {
                            fn drop(&mut self) {
                                self.0.fetch_add(1, Ordering::Release);
                            }
                        }
                        let _done = DoneGuard(&shared_ref.done_count);
                        match job {
                            MoePoolJob::ExpertParallel {
                                entries_ptr,
                                entries_len,
                                geom,
                                x_q8_ptr,
                                x_q8_len,
                                active_workers,
                            } => {
                                if worker_idx < active_workers {
                                    let entries = unsafe {
                                        std::slice::from_raw_parts(
                                            entries_ptr as *const ExpertInput,
                                            entries_len,
                                        )
                                    };
                                    let x_q8 = unsafe {
                                        std::slice::from_raw_parts(
                                            x_q8_ptr as *const BlockQ8K,
                                            x_q8_len,
                                        )
                                    };
                                    if acc.len() != geom.hidden_dim {
                                        acc.resize(geom.hidden_dim, 0.0);
                                        down_out.resize(geom.hidden_dim, 0.0);
                                    }
                                    if gate_out.len() != geom.inter_dim {
                                        gate_out.resize(geom.inter_dim, 0.0);
                                        up_out.resize(geom.inter_dim, 0.0);
                                        act.resize(geom.inter_dim, 0.0);
                                    }
                                    acc.fill(0.0);

                                    let chunk_size = entries.len().div_ceil(active_workers);
                                    let start = (worker_idx * chunk_size).min(entries.len());
                                    let end = (start + chunk_size).min(entries.len());
                                    for entry in &entries[start..end] {
                                        let blob = unsafe {
                                            std::slice::from_raw_parts(
                                                entry.addr as *const u8,
                                                entry.len,
                                            )
                                        };
                                        let _ = forward_expert_with_buffers_q8_precision(
                                            blob,
                                            &geom,
                                            &entry.precision,
                                            x_q8,
                                            entry.weight,
                                            &mut gate_out,
                                            &mut up_out,
                                            &mut act,
                                            &mut act_q8,
                                            &mut down_out,
                                            &mut acc,
                                        );
                                    }
                                    {
                                        let mut partials = shared_ref.partials.lock().unwrap();
                                        let slot = &mut partials[worker_idx - 1];
                                        slot.resize(acc.len(), 0.0);
                                        slot.copy_from_slice(&acc);
                                    }
                                }
                            }
                            MoePoolJob::RowParallelGateUp {
                                gate_ptr,
                                up_ptr,
                                gate_row_bytes,
                                up_row_bytes,
                                gate_ttype,
                                up_ttype,
                                hidden_dim,
                                inter_dim,
                                x_q8_ptr,
                                x_q8_len,
                                gate_out_ptr,
                                up_out_ptr,
                                active_workers,
                            } => {
                                if worker_idx < active_workers {
                                    let x_q8 = unsafe {
                                        std::slice::from_raw_parts(
                                            x_q8_ptr as *const BlockQ8K,
                                            x_q8_len,
                                        )
                                    };
                                    exec_row_gate_up(
                                        worker_idx,
                                        active_workers,
                                        gate_ptr,
                                        up_ptr,
                                        gate_row_bytes,
                                        up_row_bytes,
                                        gate_ttype,
                                        up_ttype,
                                        hidden_dim,
                                        inter_dim,
                                        x_q8,
                                        gate_out_ptr,
                                        up_out_ptr,
                                    );
                                }
                            }
                            MoePoolJob::RowParallelDown {
                                down_ptr,
                                down_row_bytes,
                                down_ttype,
                                hidden_dim,
                                inter_dim,
                                act_q8_ptr,
                                act_q8_len,
                                weight,
                                layer_out_ptr,
                                active_workers,
                            } => {
                                if worker_idx < active_workers {
                                    if down_out.len() < hidden_dim {
                                        down_out.resize(hidden_dim, 0.0);
                                    }
                                    let act_q8 = unsafe {
                                        std::slice::from_raw_parts(
                                            act_q8_ptr as *const BlockQ8K,
                                            act_q8_len,
                                        )
                                    };
                                    exec_row_down(
                                        worker_idx,
                                        active_workers,
                                        down_ptr,
                                        down_row_bytes,
                                        down_ttype,
                                        hidden_dim,
                                        inter_dim,
                                        act_q8,
                                        weight,
                                        layer_out_ptr,
                                        &mut down_out,
                                    );
                                }
                            }
                        }
                    }
                }
            }));
        }

        Self {
            shared,
            handles,
            num_threads,
            cur_gen: 0,
            x_q8: Vec::with_capacity(hidden_dim / QK_K),
            main_acc: vec![0.0f32; hidden_dim],
            main_gate: vec![0.0f32; inter_dim],
            main_up: vec![0.0f32; inter_dim],
            main_act: vec![0.0f32; inter_dim],
            main_act_q8: Vec::with_capacity(inter_dim / QK_K),
            main_down: vec![0.0f32; hidden_dim],
        }
    }

    fn dispatch_and_wait(&mut self, job: MoePoolJob) {
        let worker_count = self.handles.len();
        if worker_count == 0 {
            return;
        }
        self.shared.done_count.store(0, Ordering::Relaxed);
        // SAFETY: All workers completed the previous generation before `wait_workers`
        // returned, so no worker is reading `job_slot`.
        unsafe {
            *self.shared.job_slot.get() = Some(job);
        }
        let next_gen = self.cur_gen.wrapping_add(1);
        self.cur_gen = next_gen;
        self.shared.gen_atomic.store(next_gen, Ordering::SeqCst);
        if self.shared.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.sleep_lock.lock().unwrap();
            self.shared.cv.notify_all();
        }
    }

    fn wait_workers(&self) {
        let worker_count = self.handles.len();
        loop {
            let done = self.shared.done_count.load(Ordering::Acquire);
            if done >= worker_count {
                return;
            }
            // A panicking worker would otherwise leave `done_count` short and
            // spin this caller forever; report the dead worker instead.
            if self
                .handles
                .iter()
                .any(|handle| handle.is_finished() && done < worker_count)
            {
                let finished = self
                    .handles
                    .iter()
                    .filter(|handle| handle.is_finished())
                    .count();
                panic!("MoE worker thread finished early ({finished}/{worker_count} done)");
            }
            std::hint::spin_loop();
        }
    }

    fn run(
        &mut self,
        entries: &[ExpertInput],
        geom: &MoeGeometry,
        x: &[f32],
        layer_out: &mut [f32],
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        quantize_row_q8_k(x, &mut self.x_q8);

        if self.main_acc.len() != geom.hidden_dim {
            self.main_acc.resize(geom.hidden_dim, 0.0);
            self.main_down.resize(geom.hidden_dim, 0.0);
        }
        if self.main_gate.len() != geom.inter_dim {
            self.main_gate.resize(geom.inter_dim, 0.0);
            self.main_up.resize(geom.inter_dim, 0.0);
            self.main_act.resize(geom.inter_dim, 0.0);
        }

        // Intra-expert row-parallel fast path when fewer than 4 experts run on CPU
        // (keeps all 8 threads saturated instead of 1-3 threads working while 5-7 sit idle!).
        if entries.len() < 4 && self.num_threads > entries.len() {
            let active_workers = self.num_threads;

            for entry in entries {
                let precision = &entry.precision;
                let gate_row_bytes = row_bytes_for(precision.gate_ttype, geom.hidden_dim)?;
                let up_row_bytes = row_bytes_for(precision.up_ttype, geom.hidden_dim)?;
                let down_row_bytes = row_bytes_for(precision.down_ttype, geom.inter_dim)?;
                let gate_ptr = entry.addr;
                let up_ptr = entry.addr + precision.gate_len;
                let down_ptr = entry.addr + precision.gate_len + precision.up_len;

                // Pass 1: all threads split inter_dim rows of gate + up
                let gate_out_ptr = self.main_gate.as_mut_ptr() as usize;
                let up_out_ptr = self.main_up.as_mut_ptr() as usize;
                let x_q8_ptr = self.x_q8.as_ptr() as usize;
                let x_q8_len = self.x_q8.len();
                self.dispatch_and_wait(MoePoolJob::RowParallelGateUp {
                    gate_ptr,
                    up_ptr,
                    gate_row_bytes,
                    up_row_bytes,
                    gate_ttype: precision.gate_ttype,
                    up_ttype: precision.up_ttype,
                    hidden_dim: geom.hidden_dim,
                    inter_dim: geom.inter_dim,
                    x_q8_ptr,
                    x_q8_len,
                    gate_out_ptr,
                    up_out_ptr,
                    active_workers,
                });
                exec_row_gate_up(
                    0,
                    active_workers,
                    gate_ptr,
                    up_ptr,
                    gate_row_bytes,
                    up_row_bytes,
                    precision.gate_ttype,
                    precision.up_ttype,
                    geom.hidden_dim,
                    geom.inter_dim,
                    &self.x_q8,
                    gate_out_ptr,
                    up_out_ptr,
                );
                self.wait_workers();

                // SiLU + Q8_K quantize act (512 floats = ~2 us)
                for i in 0..geom.inter_dim {
                    self.main_act[i] = silu(self.main_gate[i]) * self.main_up[i];
                }
                quantize_row_q8_k(&self.main_act, &mut self.main_act_q8);

                // Pass 2: all threads split hidden_dim rows of down & accumulate directly into layer_out
                self.dispatch_and_wait(MoePoolJob::RowParallelDown {
                    down_ptr,
                    down_row_bytes,
                    down_ttype: precision.down_ttype,
                    hidden_dim: geom.hidden_dim,
                    inter_dim: geom.inter_dim,
                    act_q8_ptr: self.main_act_q8.as_ptr() as usize,
                    act_q8_len: self.main_act_q8.len(),
                    weight: entry.weight,
                    layer_out_ptr: layer_out.as_mut_ptr() as usize,
                    active_workers,
                });
                exec_row_down(
                    0,
                    active_workers,
                    down_ptr,
                    down_row_bytes,
                    precision.down_ttype,
                    geom.hidden_dim,
                    geom.inter_dim,
                    &self.main_act_q8,
                    entry.weight,
                    layer_out.as_mut_ptr() as usize,
                    &mut self.main_down,
                );
                self.wait_workers();
            }
            return Ok(());
        }

        let active_workers = self.num_threads.min(entries.len()).max(1);
        let worker_count = self.handles.len();

        if worker_count > 0 && active_workers > 1 {
            self.dispatch_and_wait(MoePoolJob::ExpertParallel {
                entries_ptr: entries.as_ptr() as usize,
                entries_len: entries.len(),
                geom: *geom,
                x_q8_ptr: self.x_q8.as_ptr() as usize,
                x_q8_len: self.x_q8.len(),
                active_workers,
            });
        }

        // A worker error/panic must never leave dispatched NVMe/expert data in
        // flight: wait for every worker before propagating any compute error.
        let main_result = (|| -> Result<()> {
            // Main thread computes worker 0's chunk directly
            self.main_acc.fill(0.0);
            let chunk_size = entries.len().div_ceil(active_workers);
            let end0 = chunk_size.min(entries.len());
            for entry in &entries[..end0] {
                let blob =
                    unsafe { std::slice::from_raw_parts(entry.addr as *const u8, entry.len) };
                forward_expert_with_buffers_q8_precision(
                    blob,
                    geom,
                    &entry.precision,
                    &self.x_q8,
                    entry.weight,
                    &mut self.main_gate,
                    &mut self.main_up,
                    &mut self.main_act,
                    &mut self.main_act_q8,
                    &mut self.main_down,
                    &mut self.main_acc,
                )?;
            }
            Ok(())
        })();

        if worker_count > 0 && active_workers > 1 {
            // Always reaped, even when the main-thread compute failed.
            self.wait_workers();
        }
        main_result?;

        for i in 0..geom.hidden_dim {
            layer_out[i] += self.main_acc[i];
        }

        if worker_count > 0 && active_workers > 1 {
            let partials = self.shared.partials.lock().unwrap();
            for w in 1..active_workers {
                let p = &partials[w - 1];
                for i in 0..geom.hidden_dim {
                    layer_out[i] += p[i];
                }
            }
        }
        Ok(())
    }
}

impl Drop for MoeThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _guard = self.shared.sleep_lock.lock().unwrap();
            self.shared.cv.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn run_layer_experts(
    entries: &[ExpertInput],
    geom: &MoeGeometry,
    x: &[f32],
    layer_out: &mut [f32],
    threads: usize,
) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    let workers = threads.max(1).min(entries.len());
    let chunk_size = (entries.len() + workers - 1) / workers;

    let partials = std::thread::scope(|scope| -> Result<Vec<Vec<f32>>> {
        let mut handles = Vec::with_capacity(workers);
        for chunk in entries.chunks(chunk_size) {
            let geom = *geom;
            let x_ref = x;
            handles.push(scope.spawn(move || -> Result<Vec<f32>> {
                let mut acc = vec![0.0f32; geom.hidden_dim];
                let mut gate_out = vec![0.0f32; geom.inter_dim];
                let mut up_out = vec![0.0f32; geom.inter_dim];
                let mut act = vec![0.0f32; geom.inter_dim];
                let mut down_out = vec![0.0f32; geom.hidden_dim];
                for entry in chunk {
                    let blob = unsafe {
                        std::slice::from_raw_parts(entry.addr as *const u8, entry.len)
                    };
                    forward_expert_with_buffers_precision(
                        blob,
                        &geom,
                        &entry.precision,
                        x_ref,
                        entry.weight,
                        &mut gate_out,
                        &mut up_out,
                        &mut act,
                        &mut down_out,
                        &mut acc,
                    )?;
                }
                Ok(acc)
            }));
        }
        let mut partials = Vec::with_capacity(handles.len());
        for handle in handles {
            let partial = handle
                .join()
                .map_err(|_| anyhow!("MoE worker thread panicked"))??;
            partials.push(partial);
        }
        Ok(partials)
    })?;

    for partial in partials {
        for i in 0..geom.hidden_dim {
            layer_out[i] += partial[i];
        }
    }
    Ok(())
}

/// Scoped-thread SwiGLU compute over borrowed `&[u8]` expert payloads.
///
/// Unlike [`run_layer_experts`], the blobs are plain immutable slices (for the
/// pipelined engine they point straight at `AlignedBuf` storage owned by
/// [`AlignedExpertCache`]), so no intermediate `Vec<u8>` copy exists anywhere.
fn run_layer_experts_slices(
    entries: &[(&[u8], f32, SlotPrecision)],
    geom: &MoeGeometry,
    x: &[f32],
    layer_out: &mut [f32],
    threads: usize,
) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    let workers = threads.max(1).min(entries.len());
    let chunk_size = entries.len().div_ceil(workers);

    let partials = std::thread::scope(|scope| -> Result<Vec<Vec<f32>>> {
        let mut handles = Vec::with_capacity(workers);
        for chunk in entries.chunks(chunk_size) {
            let geom = *geom;
            let x_ref = x;
            handles.push(scope.spawn(move || -> Result<Vec<f32>> {
                let mut acc = vec![0.0f32; geom.hidden_dim];
                let mut gate_out = vec![0.0f32; geom.inter_dim];
                let mut up_out = vec![0.0f32; geom.inter_dim];
                let mut act = vec![0.0f32; geom.inter_dim];
                let mut down_out = vec![0.0f32; geom.hidden_dim];
                for &(blob, weight, precision) in chunk {
                    forward_expert_with_buffers_precision(
                        blob,
                        &geom,
                        &precision,
                        x_ref,
                        weight,
                        &mut gate_out,
                        &mut up_out,
                        &mut act,
                        &mut down_out,
                        &mut acc,
                    )?;
                }
                Ok(acc)
            }));
        }
        let mut partials = Vec::with_capacity(handles.len());
        for handle in handles {
            let partial = handle
                .join()
                .map_err(|_| anyhow!("MoE worker thread panicked"))??;
            partials.push(partial);
        }
        Ok(partials)
    })?;

    for partial in partials {
        for i in 0..geom.hidden_dim {
            layer_out[i] += partial[i];
        }
    }
    Ok(())
}

fn find_tensor<'a>(model: &'a GgufModel, layer: u32, suffix: &str) -> Result<&'a TensorInfo> {
    let name = format!("blk.{layer}.ffn_{suffix}_exps.weight");
    model
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| anyhow!("model is missing tensor {name}"))
}

fn geometry_for_layer(model: &GgufModel, layer: u32) -> Result<MoeGeometry> {
    let gate = find_tensor(model, layer, "gate")?;
    let up = find_tensor(model, layer, "up")?;
    let down = find_tensor(model, layer, "down")?;
    if gate.dims.len() < 2 || up.dims.len() < 2 || down.dims.len() < 2 {
        bail!("expert tensors for layer {layer} have fewer than 2 dimensions");
    }
    let hidden = usize::try_from(gate.dims[0]).context("hidden_dim does not fit usize")?;
    let inter = usize::try_from(gate.dims[1]).context("inter_dim does not fit usize")?;
    if up.dims[0] != gate.dims[0] || up.dims[1] != gate.dims[1] {
        bail!(
            "layer {layer} up tensor dims {:?} do not match gate dims {:?}",
            up.dims,
            gate.dims
        );
    }
    if down.dims[0] != gate.dims[1] || down.dims[1] != gate.dims[0] {
        bail!(
            "layer {layer} down tensor dims {:?} do not match gate dims {:?}",
            down.dims,
            gate.dims
        );
    }
    Ok(MoeGeometry {
        hidden_dim: hidden,
        inter_dim: inter,
        gate_ttype: gate.ttype,
        up_ttype: up.ttype,
        down_ttype: down.ttype,
    })
}

struct ParityResult {
    ttype: u32,
    max_abs_diff: f32,
    elements: usize,
}

fn check_tensor_parity(
    label: &str,
    ttype: u32,
    src: &[u8],
    expected_elements: usize,
) -> Result<ParityResult> {
    let qk = qk_for_ttype(ttype)
        .ok_or_else(|| anyhow!("{label}: unsupported quant type {ttype}"))?;
    let block_bytes = block_bytes_for_ttype(ttype)
        .ok_or_else(|| anyhow!("{label}: unsupported quant type {ttype}"))?;
    if src.len() % block_bytes != 0 {
        bail!(
            "{label}: source length {} is not a multiple of block size {block_bytes}",
            src.len()
        );
    }
    let elements = (src.len() / block_bytes) * qk;
    if elements != expected_elements {
        bail!(
            "{label}: quantized payload yields {elements} elements, expected {expected_elements}"
        );
    }

    let mut rust_out = vec![0.0f32; elements];
    let mut ggml_out = vec![0.0f32; elements];
    match ttype {
        TTYPE_Q2_K => dequantize_row_q2_k(src, &mut rust_out),
        TTYPE_Q3_K => dequantize_row_q3_k(src, &mut rust_out),
        TTYPE_Q4_K => dequantize_row_q4_k(src, &mut rust_out),
        TTYPE_Q5_K => dequantize_row_q5_k(src, &mut rust_out),
        TTYPE_Q6_K => dequantize_row_q6_k(src, &mut rust_out),
        TTYPE_IQ3_S => dequantize_row_iq3_s(src, &mut rust_out),
        TTYPE_IQ4_NL => dequantize_row_iq4_nl(src, &mut rust_out),
        TTYPE_IQ3_XXS => dequantize_row_iq3_xxs(src, &mut rust_out),
        TTYPE_IQ2_S => dequantize_row_iq2_s(src, &mut rust_out),
        _ => bail!("{label}: unsupported quant type {ttype}"),
    }
    if !ggml_dequantize_row(ttype, src, &mut ggml_out) {
        bail!("{label}: ggml dequantize_row unavailable for type {ttype}");
    }

    let mut max_abs_diff = 0.0f32;
    for i in 0..elements {
        let diff = (rust_out[i] - ggml_out[i]).abs();
        if diff.is_nan() {
            bail!("{label}: NaN parity difference at element {i}");
        }
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
    }
    Ok(ParityResult {
        ttype,
        max_abs_diff,
        elements,
    })
}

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
        ((self.next_u64() >> 40) as f32) / (1u64 << 24) as f32
    }
}

#[derive(Default)]
struct BenchStats {
    bytes_read: u64,
    sqes: u64,
    blocks: u64,
    io_time: Duration,
    compute_time: Duration,
}

fn rank_weights(n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    let total = (n * (n + 1) / 2) as f32;
    (0..n).map(|i| (n - i) as f32 / total).collect()
}

fn softmax_selected(logits: &[f32], selected: &[usize]) -> Vec<f32> {
    if selected.is_empty() {
        return Vec::new();
    }
    let max_logit = selected
        .iter()
        .map(|&i| logits[i])
        .fold(f32::NEG_INFINITY, f32::max);
    let mut weights: Vec<f32> = selected
        .iter()
        .map(|&i| (logits[i] - max_logit).exp())
        .collect();
    let sum: f32 = weights.iter().sum();
    let len = weights.len() as f32;
    if sum > 0.0 && sum.is_finite() {
        for w in &mut weights {
            *w /= sum;
        }
    } else {
        for w in &mut weights {
            *w = 1.0 / len;
        }
    }
    weights
}

/// Pick the routed experts (and their weights) for one layer of one token.
///
/// The benchmark workload (recorded traces or synthetic noise logits) does not
/// depend on the hidden state, so the same helper serves the serial loop and
/// the pipelined engine that pre-plans a whole token up front.
#[allow(clippy::too_many_arguments)]
fn select_experts(
    layer: u32,
    step: usize,
    expert_count: u32,
    top_k: usize,
    cluster_size: usize,
    beta: f32,
    layer_traces: &HashMap<u32, Vec<Vec<u32>>>,
    logits: &mut [f32],
    rng: &mut XorShift64,
    is_cached: impl Fn(&ExpertKey) -> bool,
    selected: &mut Vec<usize>,
    weights: &mut Vec<f32>,
) {
    selected.clear();
    weights.clear();

    let trace = layer_traces
        .get(&layer)
        .and_then(|list| list.get(step % list.len()));
    if let Some(ids) = trace {
        for &id in ids {
            let expert = id as usize;
            if expert < expert_count as usize && !selected.contains(&expert) {
                selected.push(expert);
            }
        }
        if !selected.is_empty() {
            *weights = rank_weights(selected.len());
        }
    }
    if selected.is_empty() {
        let hot_start = ((layer as usize).wrapping_mul(17) + 3) % expert_count as usize;
        for (expert, logit) in logits.iter_mut().enumerate() {
            let noise = rng.next_f32() * 0.35;
            let hot = (expert + expert_count as usize - hot_start) % (expert_count as usize)
                < cluster_size;
            *logit = noise + if hot { 1.25 } else { 0.0 };
        }
        if beta != 0.0 {
            let mut nudged = 0usize;
            for (expert, logit) in logits.iter_mut().enumerate() {
                let key = ExpertKey {
                    layer,
                    expert: expert as u32,
                };
                if is_cached(&key) {
                    *logit += beta;
                    nudged += 1;
                }
            }
            let _ = nudged;
        }
        let top = select_top_k(logits, top_k);
        selected.extend(top.iter().copied());
        *weights = softmax_selected(logits, &top);
    }
}

/// One expert buffer that is in flight or staged for the next layer.
struct StagedRead {
    key: ExpertKey,
    buf: Option<AlignedBuf>,
    payload_len: usize,
}

/// Direct-read every cache miss for `selected` into freshly checked-out slots.
///
/// Returns the number of reads left in flight for the caller to reap with
/// [`wait_staged`]. If a layer has more than [`RING_DEPTH`] misses the earlier
/// chunks are waited on mid-flight so the ring never overflows.
fn prefetch_layer(
    layer: u32,
    selected: &[usize],
    oxf: &OxfFile,
    cache: &mut AlignedExpertCache,
    reader: &mut DirectUringReader,
    stats: &mut BenchStats,
    staged: &mut Vec<StagedRead>,
) -> Result<usize> {
    staged.clear();
    let mut misses: Vec<(ExpertKey, OxfSlot)> = Vec::with_capacity(selected.len());
    for &expert in selected {
        let key = ExpertKey {
            layer,
            expert: expert as u32,
        };
        // Hits are counted (and LRU-refreshed) here; misses are counted too.
        if cache.get_slice(&key).is_some() {
            continue;
        }
        let slot = *oxf
            .slot(layer, expert as u32)
            .ok_or_else(|| anyhow!(".oxf is missing layer {layer}, expert {expert}"))?;
        if slot.padded_len == 0 {
            continue;
        }
        misses.push((key, slot));
    }
    if misses.is_empty() {
        return Ok(0);
    }

    staged.reserve(misses.len());
    let mut inflight = 0usize;
    for chunk in misses.chunks(RING_DEPTH as usize) {
        if inflight > 0 {
            let io_start = Instant::now();
            let bytes = reader.wait_direct_reads(inflight)?;
            stats.io_time += io_start.elapsed();
            stats.bytes_read += bytes;
        }

        let mut targets = Vec::with_capacity(chunk.len());
        for (key, slot) in chunk {
            let padded = slot.padded_len as usize;
            let mut buf = cache.checkout_slot(padded)?;
            targets.push(DirectReadTarget {
                file_offset: slot.offset,
                read_len: padded,
                buf_ptr: buf.as_mut_ptr(),
                fixed_buf_index: None,
            });
            staged.push(StagedRead {
                key: *key,
                buf: Some(buf),
                payload_len: slot.payload_len() as usize,
            });
        }

        stats.sqes += targets.len() as u64;
        stats.blocks += targets.len() as u64;
        let submitted = reader.submit_direct_reads(&targets)?;
        if submitted != targets.len() {
            bail!(
                "io_uring ring accepted {submitted} of {} direct reads for layer {layer}",
                targets.len()
            );
        }
        inflight = submitted;
    }
    Ok(inflight)
}

/// Wait for the prefetched layer's DMA to finish and publish the buffers into
/// the cache. Active keys are protected from eviction; any buffer the cache
/// cannot hold is kept in `local` so compute can still read it.
fn wait_staged(
    staged: &mut [StagedRead],
    inflight: usize,
    cache: &mut AlignedExpertCache,
    active: &[ExpertKey],
    reader: &mut DirectUringReader,
    stats: &mut BenchStats,
    local: &mut Vec<(ExpertKey, usize, AlignedBuf)>,
) -> Result<()> {
    if inflight > 0 {
        let io_start = Instant::now();
        let bytes = reader.wait_direct_reads(inflight)?;
        stats.io_time += io_start.elapsed();
        stats.bytes_read += bytes;
    }

    for (_, _, buf) in local.drain(..) {
        cache.recycle(buf);
    }
    for entry in staged.iter_mut() {
        let buf = entry
            .buf
            .take()
            .ok_or_else(|| anyhow!("staged expert buffer was already consumed"))?;
        let payload_len = entry.payload_len;
        if let Some(handed_back) =
            cache.insert_aligned_protecting(entry.key, buf, payload_len, active)
        {
            local.push((entry.key, payload_len, handed_back));
        }
    }
    Ok(())
}

/// Resolve a stable pointer to an expert's payload, preferring the cache and
/// falling back to the per-layer local buffers when the budget is too small.
fn resolve_expert_ptr(
    cache: &mut AlignedExpertCache,
    local: &[(ExpertKey, usize, AlignedBuf)],
    key: &ExpertKey,
) -> Result<(usize, usize)> {
    if let Some(slice) = cache.peek_slice(key) {
        return Ok((slice.as_ptr() as usize, slice.len()));
    }
    if let Some((_, payload_len, buf)) = local.iter().find(|(candidate, _, _)| candidate == key) {
        return Ok((buf.as_ptr() as usize, *payload_len));
    }
    bail!("pipelined MoE: expert {key:?} is neither cached nor staged")
}

struct PipelineTimings {
    io_wait: Duration,
    compute: Duration,
    bytes_read: u64,
    sqes: u64,
}

/// Double-buffered pipelined benchmark body: layer L+1's NVMe reads run
/// concurrently with layer L's 6-thread AVX2+FMA SwiGLU compute.
#[allow(clippy::too_many_arguments)]
fn run_pipelined_moe(
    oxf: &OxfFile,
    active_layers: &[u32],
    geometries: &[MoeGeometry],
    base: &MoeGeometry,
    cache_bytes: usize,
    steps: usize,
    threads: usize,
    beta: f32,
    layer_traces: &HashMap<u32, Vec<Vec<u32>>>,
    expert_count: u32,
    top_k: usize,
    cluster_size: usize,
    reader: &mut DirectUringReader,
) -> Result<()> {
    let mut cache = AlignedExpertCache::new(cache_bytes);
    let mut stats = BenchStats::default();
    let mut rng = XorShift64::new(0xC0FF_EE5E_ED12_3456);
    let hidden_dim = base.hidden_dim;
    let mut x = vec![0.0f32; hidden_dim];
    let mut layer_out = vec![0.0f32; hidden_dim];
    let mut logits = vec![0.0f32; expert_count as usize];

    let mut token_selection: Vec<(Vec<usize>, Vec<f32>)> =
        Vec::with_capacity(active_layers.len());
    let mut staged: Vec<StagedRead> = Vec::with_capacity(top_k.max(1));
    let mut local: Vec<(ExpertKey, usize, AlignedBuf)> = Vec::with_capacity(top_k.max(1));
    let mut active_keys: Vec<ExpertKey> = Vec::with_capacity(top_k.max(1));
    let mut inputs: Vec<(&[u8], f32, SlotPrecision)> = Vec::with_capacity(top_k.max(1));

    let bench_start = Instant::now();
    for step in 0..steps {
        for v in x.iter_mut() {
            *v = (rng.next_f32() - 0.5) * 0.5;
        }

        // Pre-plan every layer's routed experts for this token. The benchmark
        // workload (traces / synthetic noise logits) is known ahead of the
        // hidden state, which lets layer L+1 be fetched while layer L computes.
        token_selection.clear();
        for &layer in active_layers {
            let mut sel = Vec::with_capacity(top_k.max(1));
            let mut weights = Vec::with_capacity(top_k.max(1));
            select_experts(
                layer,
                step,
                expert_count,
                top_k,
                cluster_size,
                beta,
                layer_traces,
                &mut logits,
                &mut rng,
                |key| cache.contains(key),
                &mut sel,
                &mut weights,
            );
            token_selection.push((sel, weights));
        }

        // Prime the double buffer: layer 0's misses go straight into recycled
        // AlignedBuf slots via O_DIRECT DMA.
        let mut inflight = {
            let (sel0, _) = &token_selection[0];
            prefetch_layer(
                active_layers[0],
                sel0,
                oxf,
                &mut cache,
                reader,
                &mut stats,
                &mut staged,
            )?
        };

        for (layer_idx, &layer) in active_layers.iter().enumerate() {
            let geom = &geometries[layer_idx];
            let (selected, weights) = &token_selection[layer_idx];
            layer_out.fill(0.0);
            active_keys.clear();
            for &expert in selected {
                active_keys.push(ExpertKey {
                    layer,
                    expert: expert as u32,
                });
            }

            // 1. Wait for this layer's NVMe DMA and publish its buffers.
            wait_staged(
                &mut staged,
                inflight,
                &mut cache,
                &active_keys,
                reader,
                &mut stats,
                &mut local,
            )?;

            // 2. Kick off layer L+1's misses before computing layer L. The
            //    cache itself is not mutated during compute: the next layer's
            //    buffers stay in checked-out slots until they are waited on.
            if layer_idx + 1 < active_layers.len() {
                let (next_selected, _) = &token_selection[layer_idx + 1];
                inflight = prefetch_layer(
                    active_layers[layer_idx + 1],
                    next_selected,
                    oxf,
                    &mut cache,
                    reader,
                    &mut stats,
                    &mut staged,
                )?;
            } else {
                inflight = 0;
            }

            // 3. Run the 6-thread AVX2+FMA SwiGLU compute on immutable refs
            //    into the cache. `active_keys` are protected so none of these
            //    entries can be evicted while the workers read them.
            inputs.clear();
            for (i, key) in active_keys.iter().enumerate() {
                let (addr, len) = resolve_expert_ptr(&mut cache, &local, key)?;
                // SAFETY: `addr` points into an AlignedBuf owned either by the
                // cache or by `local`. Both stay alive and unmutated until the
                // scoped compute threads below join, and `active_keys` blocks
                // eviction of the cache entries.
                let blob: &[u8] = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
                let slot = oxf.slot(layer, key.expert).ok_or_else(|| {
                    anyhow!("missing .oxf slot ({}, {})", layer, key.expert)
                })?;
                let precision = SlotPrecision::from_oxf_slot(slot, geom)?;
                inputs.push((blob, weights[i], precision));
            }
            let compute_start = Instant::now();
            run_layer_experts_slices(&inputs, geom, &x, &mut layer_out, threads)?;
            stats.compute_time += compute_start.elapsed();

            for i in 0..hidden_dim {
                x[i] += layer_out[i];
            }
        }
        // The final layer has no in-token successor, and the next token's
        // layer 0 routing depends on this token's output, so its reads cannot
        // be overlapped without speculating on router output.
    }
    let total_elapsed = bench_start.elapsed();
    let telemetry = KernelTelemetry::read();

    let timings = PipelineTimings {
        io_wait: stats.io_time,
        compute: stats.compute_time,
        bytes_read: stats.bytes_read,
        sqes: stats.sqes,
    };
    print_moe_results(
        true,
        steps,
        total_elapsed,
        &timings,
        &cache,
        cache_bytes,
        &telemetry,
    );
    Ok(())
}

fn print_moe_results(
    pipelined: bool,
    steps: usize,
    total_elapsed: Duration,
    timings: &PipelineTimings,
    cache: &AlignedExpertCache,
    cache_bytes: usize,
    telemetry: &KernelTelemetry,
) {
    let secs = total_elapsed.as_secs_f64();
    let io_ms_per_token = timings.io_wait.as_secs_f64() * 1000.0 / steps as f64;
    let compute_ms_per_token = timings.compute.as_secs_f64() * 1000.0 / steps as f64;
    let total_ms_per_token = secs * 1000.0 / steps as f64;
    let tok_per_sec = if secs > 0.0 {
        steps as f64 / secs
    } else {
        0.0
    };
    let total_accesses = cache.hits + cache.misses;
    let hit_pct = if total_accesses > 0 {
        cache.hits as f64 * 100.0 / total_accesses as f64
    } else {
        0.0
    };
    let nvme_mb = timings.bytes_read as f64 / (1024.0 * 1024.0);
    let nvme_gbps = if secs > 0.0 {
        timings.bytes_read as f64 / secs / 1e9
    } else {
        0.0
    };

    println!();
    if pipelined {
        println!("Pipelined MoE forward benchmark results:");
        println!(
            "  Mode: Pipelined (double-buffered async io_uring + zero-copy cache)"
        );
    } else {
        println!("Pure-Rust MoE forward benchmark results:");
        println!("  Mode: Serial");
    }
    println!(
        "  cache hit: {:.1}% ({} hits / {} misses), evictions: {}, cache used: {:.2} / {:.2} MiB ({} entries)",
        hit_pct,
        cache.hits,
        cache.misses,
        cache.evictions,
        cache.used_bytes() as f64 / (1024.0 * 1024.0),
        cache_bytes as f64 / (1024.0 * 1024.0),
        cache.len()
    );
    println!(
        "  Recycled buffer hits: {} ({} allocations avoided, {} fresh allocations, {} free slots)",
        cache.recycled,
        cache.recycled,
        cache.allocations,
        cache.free_pool_len()
    );
    println!(
        "  NVMe MB read: {:.2} MiB | SQEs: {} | NVMe GB/s: {:.3}",
        nvme_mb, timings.sqes, nvme_gbps
    );
    println!("  Wait I/O ms/token: {:.3}", io_ms_per_token);
    println!("  Pure Rust Compute ms/token: {:.3}", compute_ms_per_token);
    println!("  Total ms/token: {:.3}", total_ms_per_token);
    println!("  End-to-End tok/s: {:.2}", tok_per_sec);
    println!(
        "  Linux VmRSS: {:.1} MiB | VmHWM: {:.1} MiB",
        telemetry.vm_rss_kb as f64 / 1024.0,
        telemetry.vm_hwm_kb as f64 / 1024.0
    );
}

/// Pure-Rust SwiGLU MoE forward-pass benchmark streaming experts from `.oxf`.
#[allow(clippy::too_many_arguments)]
pub fn run_bench_moe(
    model: &GgufModel,
    oxf_path: &Path,
    profile_path: Option<&Path>,
    cache_mb: usize,
    steps: usize,
    threads: usize,
    beta: f32,
    pipeline: bool,
) -> Result<()> {
    if steps == 0 {
        bail!("steps must be greater than zero");
    }
    if threads == 0 {
        bail!("threads must be greater than zero");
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

    let mut geometries = Vec::with_capacity(active_layers.len());
    for &layer in &active_layers {
        geometries.push(geometry_for_layer(model, layer)?);
    }
    let base = geometries[0];
    for (idx, geom) in geometries.iter().enumerate() {
        if geom.hidden_dim != base.hidden_dim || geom.inter_dim != base.inter_dim {
            bail!(
                "layer {} has inconsistent expert dims hidden={} inter={} (expected hidden={} inter={})",
                active_layers[idx],
                geom.hidden_dim,
                geom.inter_dim,
                base.hidden_dim,
                base.inter_dim
            );
        }
        expected_expert_lengths(geom)?;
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
    if let Some(profile) = &saved {
        if profile.expert_count != expert_count {
            eprintln!(
                "warning: profile expert_count {} differs from model expert_count {expert_count}",
                profile.expert_count
            );
        }
    }
    let mut layer_traces: HashMap<u32, Vec<Vec<u32>>> = HashMap::new();
    let mut trace_count = 0usize;
    if let Some(profile) = &saved {
        for (layer, ids) in &profile.traces {
            layer_traces.entry(*layer).or_default().push(ids.clone());
            trace_count += 1;
        }
    }

    let mut reader = DirectUringReader::open(oxf_path)
        .with_context(|| format!("failed to open {}", oxf_path.display()))?;
    if !reader.direct_io {
        eprintln!(
            "warning: O_DIRECT unavailable for {}; falling back to buffered I/O",
            oxf_path.display()
        );
    }
    let mut scratch: Vec<AlignedBuf> = Vec::new();

    // Real-model bit-exactness self-check against ggml's own dequantizers.
    let check_layer = active_layers[0];
    let check_geom = geometries[0];
    let check_slot = *oxf
        .slot(check_layer, 0)
        .ok_or_else(|| anyhow!(".oxf is missing layer {check_layer}, expert 0"))?;
    let check_slice = FileSlice {
        offset: check_slot.offset,
        len: check_slot.padded_len as u64, shard_index: 0 };
    reader.read_slices(&[check_slice], &mut scratch)?;
    let payload_len = check_slot.payload_len() as usize;
    let check_blob = &scratch[0].as_slice()[..payload_len];
    let gate_len = check_slot.gate_len as usize;
    let up_len = check_slot.up_len as usize;
    let down_len = check_slot.down_len as usize;
    if gate_len + up_len + down_len != payload_len {
        bail!("first .oxf expert slot has inconsistent fused lengths");
    }
    let gate_parity = check_tensor_parity(
        "gate",
        check_slot.resolved_gate_ttype(check_geom.gate_ttype),
        &check_blob[..gate_len],
        check_geom.inter_dim * check_geom.hidden_dim,
    )?;
    let up_parity = check_tensor_parity(
        "up",
        check_slot.resolved_up_ttype(check_geom.up_ttype),
        &check_blob[gate_len..gate_len + up_len],
        check_geom.inter_dim * check_geom.hidden_dim,
    )?;
    let down_parity = check_tensor_parity(
        "down",
        check_slot.resolved_down_ttype(check_geom.down_ttype),
        &check_blob[gate_len + up_len..payload_len],
        check_geom.hidden_dim * check_geom.inter_dim,
    )?;

    println!("oxide-flash pure-Rust SwiGLU MoE forward benchmark");
    println!("  model: {}", oxf_path.display());
    println!(
        "  geometry: hidden_dim {}, inter_dim {}, layers {}..{} ({} active), experts {}, top_k {}",
        base.hidden_dim,
        base.inter_dim,
        first_layer,
        end_layer.saturating_sub(1),
        active_layers.len(),
        expert_count,
        top_k
    );
    let gate_types = geometries.iter().map(|g| g.gate_ttype).max().unwrap_or(0);
    let _ = gate_types;
    println!(
        "  quant types: layer {} gate={}, up={}, down={} (per-layer ttypes read from GGUF)",
        check_layer, check_geom.gate_ttype, check_geom.up_ttype, check_geom.down_ttype
    );
    if let Some(path) = profile_path {
        println!("  profile: {}", path.display());
    }
    let workload = if trace_count > 0 {
        format!("real observed router traces ({trace_count} traces, cyclic per layer)")
    } else {
        "synthetic clustered workload".to_string()
    };
    println!("  workload: {workload}");
    println!(
        "  mode: {}",
        if pipeline {
            "Pipelined (double-buffered async io_uring + zero-copy cache)"
        } else {
            "Serial"
        }
    );
    println!(
        "  cache: {} MiB ({} bytes), steps: {}, threads: {}, beta: {:.3}, O_DIRECT: {}",
        cache_mb, cache_bytes, steps, threads, beta, reader.direct_io
    );
    println!();
    println!(
        "Real dequant parity check (layer {} expert 0 vs oxide_ggml_dequantize_row):",
        check_layer
    );
    println!(
        "  gate (ttype {}): max_abs_diff = {:.3e} ({} elements)",
        gate_parity.ttype, gate_parity.max_abs_diff, gate_parity.elements
    );
    println!(
        "  up   (ttype {}): max_abs_diff = {:.3e} ({} elements)",
        up_parity.ttype, up_parity.max_abs_diff, up_parity.elements
    );
    println!(
        "  down (ttype {}): max_abs_diff = {:.3e} ({} elements)",
        down_parity.ttype, down_parity.max_abs_diff, down_parity.elements
    );

    if pipeline {
        return run_pipelined_moe(
            &oxf,
            &active_layers,
            &geometries,
            &base,
            cache_bytes,
            steps,
            threads,
            beta,
            &layer_traces,
            expert_count,
            top_k,
            cluster_size,
            &mut reader,
        );
    }

    let mut cache = ExpertCache::new(cache_bytes);
    let mut stats = BenchStats::default();
    let mut rng = XorShift64::new(0xC0FF_EE5E_ED12_3456);
    let hidden_dim = base.hidden_dim;
    let mut x = vec![0.0f32; hidden_dim];
    let mut layer_out = vec![0.0f32; hidden_dim];
    let mut logits = vec![0.0f32; expert_count as usize];
    let mut selected: Vec<usize> = Vec::with_capacity(top_k.max(1));
    let mut weights: Vec<f32> = Vec::with_capacity(top_k.max(1));
    let mut miss_list: Vec<(ExpertKey, OxfSlot)> = Vec::new();
    let mut was_hit: Vec<bool> = Vec::new();
    let mut slices: Vec<FileSlice> = Vec::new();
    let mut expert_inputs: Vec<ExpertInput> = Vec::with_capacity(top_k.max(1));
    let mut fallback_buffers: Vec<Vec<u8>> = Vec::new();

    let bench_start = Instant::now();
    for step in 0..steps {
        for v in x.iter_mut() {
            *v = (rng.next_f32() - 0.5) * 0.5;
        }

        for (layer_idx, &layer) in active_layers.iter().enumerate() {
            let geom = &geometries[layer_idx];
            select_experts(
                layer,
                step,
                expert_count,
                top_k,
                cluster_size,
                beta,
                &layer_traces,
                &mut logits,
                &mut rng,
                |key| cache.contains(key),
                &mut selected,
                &mut weights,
            );

            layer_out.fill(0.0);
            miss_list.clear();
            was_hit.clear();
            slices.clear();

            // Pass 1: touch every selected expert in router order (hits/misses
            // counted here) and collect cache misses for coalesced fetching.
            for &expert in &selected {
                let key = ExpertKey {
                    layer,
                    expert: expert as u32,
                };
                let hit = cache.get(&key).is_some();
                was_hit.push(hit);
                if !hit {
                    let slot = *oxf.slot(layer, expert as u32).ok_or_else(|| {
                        anyhow!(".oxf is missing layer {layer}, expert {expert}")
                    })?;
                    miss_list.push((key, slot));
                    if slot.padded_len > 0 {
                        slices.push(FileSlice {
                            offset: slot.offset,
                            len: slot.padded_len as u64, shard_index: 0 });
                    }
                }
            }

            // Fetch only misses, coalescing physically adjacent fused blocks.
            if !slices.is_empty() {
                let coalesced = coalesce_slices(std::mem::take(&mut slices), 0);
                let mut processed = vec![false; miss_list.len()];
                for batch in coalesced.chunks(64) {
                    stats.sqes += batch.len() as u64;
                    stats.blocks += batch.len() as u64;
                    let io_start = Instant::now();
                    let read = reader.read_slices(batch, &mut scratch)?;
                    stats.io_time += io_start.elapsed();
                    stats.bytes_read += read;

                    for (idx, (key, slot)) in miss_list.iter().enumerate() {
                        if processed[idx] {
                            continue;
                        }
                        let slot_end = slot.offset + slot.padded_len as u64;
                        let burst_pos = batch.iter().position(|slice| {
                            slot.offset >= slice.offset
                                && slot_end <= slice.offset + slice.len
                        });
                        if let Some(burst_idx) = burst_pos {
                            let burst = &batch[burst_idx];
                            let delta = (slot.offset - burst.offset) as usize;
                            let expert_payload = slot.payload_len() as usize;
                            let data = scratch[burst_idx].as_slice()
                                [delta..delta + expert_payload]
                                .to_vec();
                            cache.insert(*key, data);
                            processed[idx] = true;
                        }
                    }
                }
                if processed.iter().any(|&done| !done) {
                    bail!("failed to map a requested .oxf expert into its coalesced burst");
                }
            }

            // Pass 2: collect stable pointers into cached/fallback buffers for
            // the multi-threaded compute phase.
            expert_inputs.clear();
            fallback_buffers.clear();
            for (i, &expert) in selected.iter().enumerate() {
                let key = ExpertKey {
                    layer,
                    expert: expert as u32,
                };
                let weight = weights[i];
                let precision = SlotPrecision::from_oxf_slot(
                    oxf.slot(layer, expert as u32).ok_or_else(|| {
                        anyhow!(".oxf is missing layer {layer}, expert {expert}")
                    })?,
                    geom,
                )?;
                if let Some(data) = cache.get(&key) {
                    let addr = data.as_ptr() as usize;
                    let len = data.len();
                    // Undo the accounting side effect of this retrieval; the
                    // pass-1 access already decided hit/miss.
                    cache.hits = cache.hits.saturating_sub(1);
                    expert_inputs.push(ExpertInput {
                        addr,
                        len,
                        weight,
                        precision,
                    });
                } else {
                    // Entry was evicted/rejected because the cache budget is
                    // smaller than the active working set: stream a private
                    // copy for this layer instead of exceeding the budget.
                    cache.misses = cache.misses.saturating_sub(1);
                    if was_hit[i] {
                        cache.hits = cache.hits.saturating_sub(1);
                        cache.misses += 1;
                    }
                    let slot = *oxf
                        .slot(layer, expert as u32)
                        .ok_or_else(|| anyhow!(".oxf is missing layer {layer}, expert {expert}"))?;
                    let slice = FileSlice {
                        offset: slot.offset,
                        len: slot.padded_len as u64, shard_index: 0 };
                    stats.sqes += 1;
                    stats.blocks += 1;
                    let io_start = Instant::now();
                    let read = reader.read_slices(&[slice], &mut scratch)?;
                    stats.io_time += io_start.elapsed();
                    stats.bytes_read += read;
                    let payload = slot.payload_len() as usize;
                    let data = scratch[0].as_slice()[..payload].to_vec();
                    fallback_buffers.push(data);
                    let buf = fallback_buffers
                        .last()
                        .expect("fallback buffer was just pushed");
                    expert_inputs.push(ExpertInput {
                        addr: buf.as_ptr() as usize,
                        len: buf.len(),
                        weight,
                        precision,
                    });
                }
            }

            let compute_start = Instant::now();
            run_layer_experts(&expert_inputs, geom, &x, &mut layer_out, threads)?;
            stats.compute_time += compute_start.elapsed();

            // Residual stream update for the next layer / token.
            for i in 0..hidden_dim {
                x[i] += layer_out[i];
            }
        }
    }
    let total_elapsed = bench_start.elapsed();
    let telemetry = KernelTelemetry::read();

    let secs = total_elapsed.as_secs_f64();
    let io_ms_per_token = stats.io_time.as_secs_f64() * 1000.0 / steps as f64;
    let compute_ms_per_token = stats.compute_time.as_secs_f64() * 1000.0 / steps as f64;
    let total_ms_per_token = secs * 1000.0 / steps as f64;
    let tok_per_sec = if secs > 0.0 {
        steps as f64 / secs
    } else {
        0.0
    };
    let total_accesses = cache.hits + cache.misses;
    let hit_pct = if total_accesses > 0 {
        cache.hits as f64 * 100.0 / total_accesses as f64
    } else {
        0.0
    };
    let nvme_mb = stats.bytes_read as f64 / (1024.0 * 1024.0);
    let nvme_gbps = if secs > 0.0 {
        stats.bytes_read as f64 / secs / 1e9
    } else {
        0.0
    };

    println!();
    println!("Pure-Rust MoE forward benchmark results:");
    println!("  Mode: Serial");
    println!(
        "  cache hit: {:.1}% ({} hits / {} misses), evictions: {}, cache used: {:.2} / {:.2} MiB ({} entries)",
        hit_pct,
        cache.hits,
        cache.misses,
        cache.evictions,
        cache.used_bytes() as f64 / (1024.0 * 1024.0),
        cache_bytes as f64 / (1024.0 * 1024.0),
        cache.len()
    );
    println!(
        "  NVMe MB read: {:.2} MiB | SQEs: {} | NVMe GB/s: {:.3}",
        nvme_mb, stats.sqes, nvme_gbps
    );
    println!("  Pure I/O ms/token: {:.3}", io_ms_per_token);
    println!("  Pure Rust Compute ms/token: {:.3}", compute_ms_per_token);
    println!("  Total ms/token: {:.3}", total_ms_per_token);
    println!("  End-to-End tok/s: {:.2}", tok_per_sec);
    println!(
        "  Linux VmRSS: {:.1} MiB | VmHWM: {:.1} MiB",
        telemetry.vm_rss_kb as f64 / 1024.0,
        telemetry.vm_hwm_kb as f64 / 1024.0
    );

    Ok(())
}

struct InflightPrefetch {
    staged: Vec<(ExpertKey, AlignedBuf, usize)>,
    submitted: usize,
    submitted_at: Instant,
    submitted_bytes: u64,
}

/// Live pure-Rust `.oxf` MoE backend invoked directly by `ik_llama.cpp` via
/// `llama_external_moe_fn` for overflow layers (`layer >= oxf.header.first_layer`).
pub struct OxfLiveMoeBackend {
    pub oxf: OxfFile,
    reader: DirectUringReader,
    pub cache: AlignedExpertCache,
    pub vram: Option<VramExpertPool>,
    cache_bytes: usize,
    max_expert_bytes: usize,
    /// Deterministic `(256B_aligned_payload_bytes, expert_count)` histogram over main layers,
    /// used to partition Tier-1 VRAM into size-class slabs.
    vram_size_histogram: Vec<(usize, usize)>,
    max_hidden: usize,
    max_inter: usize,
    geoms: HashMap<u32, MoeGeometry>,
    layer_uniform_native: HashMap<u32, bool>,
    /// Validated slot precision per `(layer - first_layer) * expert_count + expert`,
    /// populated during `open()` so hot routing never re-parses `.oxf` slots.
    slot_precisions: Vec<Option<SlotPrecision>>,
    pool: MoeThreadPool,
    /// Persistent TinyLFU frequency table (`num_layers * expert_count`, ~20 KB)
    /// that survives RAM cache eviction so genuinely hot experts earn VRAM admission.
    expert_freq: Vec<u16>,
    freq_routes: u64,
    /// Previous token's selected experts per layer, used as fallback for
    /// cross-layer `io_uring` lookahead prefetch during decode.
    last_layer_experts: HashMap<u32, Vec<u32>>,
    /// Compact INT8 router matrices (`blk.{L}.ffn_gate_inp.weight`) for Fate-style
    /// zero-training next-layer hidden-state lookahead prefetch.
    router_weights: HashMap<u32, QuantizedRouterWeights>,
    inflight_prefetch: Option<InflightPrefetch>,
    fixed_io_active: bool,
    total_layers: u32,
    pub io_time: Duration,
    pub io_prefetch_wait_time: Duration,
    pub io_service_time: Duration,
    pub io_overlap_time: Duration,
    pub prefetch_bytes_submitted: u64,
    pub compute_time: Duration,
    pub forward_layer_time: Duration,
    pub d2h_wait_time: Duration,
    pub prefetch_launch_time: Duration,
    pub bytes_read: u64,
    pub sqes: u64,
    pub calls: u64,
    pub tokens_processed: u64,
    pub drop_miss_weight: f32,
    pub beta_rel: f32,
    pub dropped_tail_misses: u64,
    pub total_routed_slots: u64,
    pub prefetch_submitted: u64,
    routing_trace: Option<HashMap<u32, Vec<Vec<u16>>>>,
    pub cpu_compute_time: Duration,
    pub gpu_launch_host_time: Duration,
    pub gpu_finish_wait_time: Duration,
    pub vram_upload_time: Duration,
    pub stage_acquire_wait_time: Duration,
    pub vram_stage_fallbacks: u64,
    pub prefetch_useful: u64,
    pub prefetch_wasted: u64,
    last_prefetch_keys: Option<(u32, Vec<ExpertKey>)>,
    prefetch_width: usize,
    prefetch_win_useful: u64,
    prefetch_win_total: u64,
    pub miss_batches: u64,
    pub miss_requests: u64,
    pub coalesceable_adjacent: u64,
    pub coalesceable_within_64k: u64,
    /// Reusable scratch buffers for zero-allocation hot-path router nudging.
    scratch_nudged: Vec<f32>,
    scratch_picked: Vec<usize>,
}

fn count_coalesceable_ranges(
    ranges_iter: impl ExactSizeIterator<Item = (u64, u64)>,
) -> (u64, u64) {
    let total = ranges_iter.len();
    if total < 2 {
        return (0, 0);
    }
    let mut ranges: [(u64, u64); 64] = [(0, 0); 64];
    let n = total.min(64);
    for (i, (start, len)) in ranges_iter.take(n).enumerate() {
        ranges[i] = (start, start.saturating_add(len));
    }
    for i in 1..n {
        let key = ranges[i];
        let mut j = i;
        while j > 0 && ranges[j - 1].0 > key.0 {
            ranges[j] = ranges[j - 1];
            j -= 1;
        }
        ranges[j] = key;
    }
    let mut adjacent = 0u64;
    let mut within_64k = 0u64;
    for i in 1..n {
        let prev = ranges[i - 1];
        let next = ranges[i];
        if next.0 < prev.1 {
            continue;
        }
        if next.0 == prev.1 {
            adjacent += 1;
        } else if next.0 - prev.1 <= 65_536 {
            within_64k += 1;
        }
    }
    (adjacent, within_64k)
}

fn evaluate_prefetch_outcome(
    last_prefetch_keys: &mut Option<(u32, Vec<ExpertKey>)>,
    layer: u32,
    active_keys: &[ExpertKey],
) -> (u64, u64) {
    let mut useful = 0u64;
    let mut wasted = 0u64;
    if let Some((pf_layer, pf_keys)) = last_prefetch_keys.take() {
        if pf_layer == layer {
            for key in pf_keys {
                if active_keys.contains(&key) {
                    useful += 1;
                } else {
                    wasted += 1;
                }
            }
        }
    }
    (useful, wasted)
}

fn adapt_prefetch_width(
    width: &mut usize,
    win_useful: &mut u64,
    win_total: &mut u64,
    useful: u64,
    wasted: u64,
) {
    let evaluated = useful + wasted;
    if evaluated == 0 {
        return;
    }
    *win_useful += useful;
    *win_total += evaluated;
    if *win_total >= 64 {
        if *win_useful * 100 >= 88 * *win_total {
            *width = (*width + 1).min(6);
        } else if *win_useful * 100 < 78 * *win_total {
            *width = (*width - 1).max(2);
        }
        *win_useful = 0;
        *win_total = 0;
    }
}

impl Drop for OxfLiveMoeBackend {
    fn drop(&mut self) {
        // Ensure any in-flight io_uring prefetch completes before buffers are freed.
        if let Some(pf) = self.inflight_prefetch.take() {
            let _ = self.reader.wait_direct_reads(pf.submitted);
            for (_, buf, _) in pf.staged {
                self.cache.recycle(buf);
            }
        }
    }
}

impl OxfLiveMoeBackend {
    pub fn open(
        model: &GgufModel,
        oxf_path: &Path,
        cache_mb: usize,
        threads: usize,
        drop_miss_weight: f32,
        vram_cache_mb: usize,
    ) -> Result<Self> {
        let oxf = OxfFile::open_header(oxf_path)
            .with_context(|| format!("failed to open .oxf header {}", oxf_path.display()))?;
        let mut reader = DirectUringReader::open(oxf_path)
            .with_context(|| format!("failed to open .oxf for io_uring {}", oxf_path.display()))?;
        let mut geoms = HashMap::with_capacity(oxf.header.num_layers as usize);
        let mut layer_uniform_native = HashMap::with_capacity(oxf.header.num_layers as usize);
        let first = oxf.header.first_layer;
        let end = first + oxf.header.num_layers;
        let num_layers = oxf.header.num_layers as usize;
        let expert_count = oxf.header.expert_count as usize;
        let expert_used = oxf.header.expert_used_count as usize;
        let mut max_hidden = 0usize;
        let mut max_inter = 0usize;
        let mut max_expert_bytes = 0usize;
        let mut max_expert_bytes_all = 0usize;
        let mut vram_hist_main: std::collections::BTreeMap<usize, usize> =
            std::collections::BTreeMap::new();
        let mut vram_hist_all: std::collections::BTreeMap<usize, usize> =
            std::collections::BTreeMap::new();
        let mut slot_precisions = vec![None; num_layers.saturating_mul(expert_count)];
        // Exclude trailing MTP/NextN layers from VRAM slot sizing: a larger-quant
        // MTP expert (e.g. Q8_0 blk.40) must not inflate the slot size for every
        // main layer (observable in `nvidia-smi` as doubled VRAM consumption).
        let nextn = nextn_predict_layers(model).min(end - first);
        let main_end = end - nextn;
        for layer in first..end {
            let g = geometry_for_layer(model, layer)?;
            let rel_layer = (layer - first) as usize;
            let (gl, ul, dl) = expected_expert_lengths(&g)?;
            let expert_bytes = gl + ul + dl;
            max_expert_bytes_all = max_expert_bytes_all.max(expert_bytes);
            if layer < main_end {
                max_expert_bytes = max_expert_bytes.max(expert_bytes);
            }
            for e in 0..oxf.header.expert_count {
                if let Some(slot) = oxf.slot(layer, e) {
                    if slot.padded_len > 0 {
                        let prec = SlotPrecision::from_oxf_slot(slot, &g)?;
                        let bytes = prec.payload_len();
                        let idx = rel_layer * expert_count + e as usize;
                        if let Some(entry) = slot_precisions.get_mut(idx) {
                            *entry = Some(prec);
                        }
                        let aligned_bytes = (bytes + 255) & !255;
                        *vram_hist_all.entry(aligned_bytes).or_insert(0) += 1;
                        max_expert_bytes_all = max_expert_bytes_all.max(bytes);
                        if layer < main_end {
                            *vram_hist_main.entry(aligned_bytes).or_insert(0) += 1;
                            max_expert_bytes = max_expert_bytes.max(bytes);
                        }
                    }
                }
            }
            layer_uniform_native.insert(
                layer,
                oxf.is_layer_uniform_native(layer, g.gate_ttype, g.up_ttype, g.down_ttype),
            );
            max_hidden = max_hidden.max(g.hidden_dim);
            max_inter = max_inter.max(g.inter_dim);
            geoms.insert(layer, g);
        }
        let vram_size_histogram: Vec<(usize, usize)> = if max_expert_bytes == 0 {
            max_expert_bytes = max_expert_bytes_all;
            vram_hist_all.into_iter().collect()
        } else {
            vram_hist_main.into_iter().collect()
        };
        let cache_bytes = cache_mb.saturating_mul(1024 * 1024);
        let pool = MoeThreadPool::new(threads.max(1), max_hidden, max_inter);
        let vram = if vram_cache_mb > 0 {
            Some(VramExpertPool::new_with_size_histogram(
                vram_cache_mb,
                &vram_size_histogram,
                max_expert_bytes,
                max_hidden,
                max_inter,
            )?)
        } else {
            None
        };
        let fixed_io_active = if let Some(ref v) = vram {
            if let Some(bufs) = v.stage_buffers() {
                reader.register_fixed_buffers(&bufs)
            } else {
                false
            }
        } else {
            false
        };
        let router_weights = load_router_weights(model, first, end);
        Ok(Self {
            oxf,
            reader,
            cache: AlignedExpertCache::new(cache_bytes),
            vram,
            cache_bytes,
            max_expert_bytes,
            vram_size_histogram,
            max_hidden,
            max_inter,
            geoms,
            layer_uniform_native,
            slot_precisions,
            pool,
            expert_freq: vec![0u16; num_layers.saturating_mul(expert_count)],
            freq_routes: 0,
            last_layer_experts: HashMap::with_capacity(num_layers),
            router_weights,
            inflight_prefetch: None,
            fixed_io_active,
            total_layers: model.info.block_count,
            io_time: Duration::ZERO,
            io_prefetch_wait_time: Duration::ZERO,
            io_service_time: Duration::ZERO,
            io_overlap_time: Duration::ZERO,
            prefetch_bytes_submitted: 0,
            compute_time: Duration::ZERO,
            forward_layer_time: Duration::ZERO,
            d2h_wait_time: Duration::ZERO,
            prefetch_launch_time: Duration::ZERO,
            bytes_read: 0,
            sqes: 0,
            calls: 0,
            tokens_processed: 0,
            drop_miss_weight,
            beta_rel: 0.0,
            dropped_tail_misses: 0,
            total_routed_slots: 0,
            prefetch_submitted: 0,
            routing_trace: None,
            cpu_compute_time: Duration::from_secs(0),
            gpu_launch_host_time: Duration::from_secs(0),
            gpu_finish_wait_time: Duration::from_secs(0),
            vram_upload_time: Duration::from_secs(0),
            stage_acquire_wait_time: Duration::from_secs(0),
            vram_stage_fallbacks: 0,
            prefetch_useful: 0,
            prefetch_wasted: 0,
            last_prefetch_keys: None,
            prefetch_width: 4,
            prefetch_win_useful: 0,
            prefetch_win_total: 0,
            miss_batches: 0,
            miss_requests: 0,
            coalesceable_adjacent: 0,
            coalesceable_within_64k: 0,
            scratch_nudged: Vec::with_capacity(expert_count),
            scratch_picked: Vec::with_capacity(expert_used),
        })
    }

    pub fn enable_routing_trace(&mut self) {
        self.routing_trace = Some(HashMap::new());
    }

    pub fn take_routing_trace(&mut self) -> Option<HashMap<u32, Vec<Vec<u16>>>> {
        self.routing_trace.take()
    }

    /// Initialize (or re-initialize) Tier-1 VRAM expert cache after the base model
    /// has been loaded into GPU VRAM. Returns the number of allocated VRAM slots.
    pub fn init_vram(&mut self, vram_cache_mb: usize) -> Result<usize> {
        if vram_cache_mb == 0 {
            self.vram = None;
            return Ok(0);
        }
        let pool = VramExpertPool::new_with_size_histogram(
            vram_cache_mb,
            &self.vram_size_histogram,
            self.max_expert_bytes,
            self.max_hidden,
            self.max_inter,
        )?;
        let slots = pool.num_slots();
        if !self.fixed_io_active {
            if let Some(bufs) = pool.stage_buffers() {
                self.fixed_io_active = self.reader.register_fixed_buffers(&bufs);
            }
        }
        self.vram = Some(pool);
        Ok(slots)
    }

    fn slot_precision(&self, key: ExpertKey, geom: &MoeGeometry) -> Result<SlotPrecision> {
        cached_slot_precision(&self.oxf, &self.slot_precisions, key, geom)
    }

    #[inline]
    fn freq_index(&self, key: ExpertKey) -> Option<usize> {
        let rel_layer = key.layer.checked_sub(self.oxf.header.first_layer)? as usize;
        let idx = rel_layer * (self.oxf.header.expert_count as usize) + (key.expert as usize);
        if idx < self.expert_freq.len() {
            Some(idx)
        } else {
            None
        }
    }

    #[inline]
    fn record_freq(&mut self, key: ExpertKey, weight: f32) -> u16 {
        let delta = compute_lfu_delta(weight, key.layer, self.total_layers);
        if let Some(idx) = self.freq_index(key) {
            let v = self.expert_freq[idx].saturating_add(delta);
            self.expert_freq[idx] = v;
            v
        } else {
            delta
        }
    }

    fn maybe_age_freq(&mut self) {
        self.freq_routes = self.freq_routes.saturating_add(1);
        let period = 256u64.saturating_mul((self.oxf.header.num_layers as u64).max(1));
        if self.freq_routes % period == 0 {
            for f in &mut self.expert_freq {
                *f >>= 1;
            }
            if let Some(ref mut vram) = self.vram {
                vram.decay_hits();
            }
        }
    }

    fn record_miss_ranges(&mut self, ranges_iter: impl ExactSizeIterator<Item = (u64, u64)>) {
        let total = ranges_iter.len();
        if total == 0 {
            return;
        }
        self.miss_batches += 1;
        self.miss_requests += total as u64;
        let (adj, within_64k) = count_coalesceable_ranges(ranges_iter);
        self.coalesceable_adjacent += adj;
        self.coalesceable_within_64k += within_64k;
    }

    fn record_miss_coalescing(&mut self, targets: &[DirectReadTarget]) {
        self.record_miss_ranges(targets.iter().map(|t| (t.file_offset, t.read_len as u64)));
    }

    fn record_prefetch_outcome(&mut self, layer: u32, active_keys: &[ExpertKey]) {
        let (useful, wasted) =
            evaluate_prefetch_outcome(&mut self.last_prefetch_keys, layer, active_keys);
        self.prefetch_useful += useful;
        self.prefetch_wasted += wasted;
        adapt_prefetch_width(
            &mut self.prefetch_width,
            &mut self.prefetch_win_useful,
            &mut self.prefetch_win_total,
            useful,
            wasted,
        );
    }

    #[inline]
    fn effective_beta(probs_tok: &[f32], orig_ids: &[i32], beta: f32, beta_rel: f32) -> f32 {
        if beta_rel <= 0.0 {
            return beta;
        }
        let mut kth_prob = f32::INFINITY;
        for &id in orig_ids {
            if id >= 0 && (id as usize) < probs_tok.len() {
                kth_prob = kth_prob.min(probs_tok[id as usize]);
            }
        }
        if !kth_prob.is_finite() {
            kth_prob = 0.0;
        }
        beta + beta_rel * kth_prob
    }

    /// Apply tier-aware router nudging using O(1) per-layer residency bitsets
    /// and zero-allocation single-pass top-k selection, writing selected expert
    /// IDs into `selected_ids` and returning how many slots changed vs `orig_ids`.
    #[allow(clippy::too_many_arguments)]
    fn nudge_and_select_into(
        &mut self,
        layer: u32,
        probs_tok: &[f32],
        eff_beta: f32,
        n_expert: usize,
        n_used: usize,
        orig_ids: &[i32],
        selected_ids: &mut Vec<i32>,
    ) -> u64 {
        self.scratch_nudged.clear();
        self.scratch_nudged.extend_from_slice(&probs_tok[..n_expert]);
        if let Some(ref vram) = self.vram {
            let vwords = vram.resident_layer_words(layer);
            let rwords = self.cache.resident_layer_words(layer);
            let ram_bonus = eff_beta * 0.5;
            let max_w = vwords.len().max(rwords.len());
            for w in 0..max_w {
                let base = w * 64;
                if base >= n_expert {
                    break;
                }
                let mut vb = vwords.get(w).copied().unwrap_or(0);
                let mut rb = rwords.get(w).copied().unwrap_or(0) & !vb;
                while vb != 0 {
                    let idx = base + vb.trailing_zeros() as usize;
                    if idx < n_expert {
                        self.scratch_nudged[idx] += eff_beta;
                    }
                    vb &= vb - 1;
                }
                while rb != 0 {
                    let idx = base + rb.trailing_zeros() as usize;
                    if idx < n_expert {
                        self.scratch_nudged[idx] += ram_bonus;
                    }
                    rb &= rb - 1;
                }
            }
        } else {
            for (w, &bits_orig) in self.cache.resident_layer_words(layer).iter().enumerate() {
                let base = w * 64;
                if base >= n_expert {
                    break;
                }
                let mut rb = bits_orig;
                while rb != 0 {
                    let idx = base + rb.trailing_zeros() as usize;
                    if idx < n_expert {
                        self.scratch_nudged[idx] += eff_beta;
                    }
                    rb &= rb - 1;
                }
            }
        }
        select_top_k_into(&self.scratch_nudged[..n_expert], n_used, &mut self.scratch_picked);
        let mut changed = 0u64;
        for &eid in &self.scratch_picked {
            let id = eid as i32;
            if !orig_ids.contains(&id) {
                changed += 1;
            }
            selected_ids.push(id);
        }
        changed
    }

    fn record_last_layer_and_prefetch(
        &mut self,
        layer: u32,
        active_keys: &[ExpertKey],
        active_weights: &[f32],
        x_tok: &[f32],
    ) -> Result<()> {
        self.record_last_layer_and_prefetch_with_pred(
            layer,
            active_keys,
            active_weights,
            Some(x_tok),
            None,
        )
    }

    fn record_last_layer_and_prefetch_with_pred(
        &mut self,
        layer: u32,
        active_keys: &[ExpertKey],
        active_weights: &[f32],
        x_tok: Option<&[f32]>,
        precomputed_next: Option<&[u32]>,
    ) -> Result<()> {
        let pf_t0 = Instant::now();
        // `last_layer_experts` is only ever read when `router_weights` lacks `layer`.
        if !self.router_weights.contains_key(&layer) {
            let mut ranked: Vec<(u32, f32)> = active_keys
                .iter()
                .zip(active_weights.iter())
                .map(|(k, &w)| (k.expert, w))
                .collect();
            ranked.sort_by(|a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            self.last_layer_experts
                .insert(layer, ranked.into_iter().map(|(id, _)| id).collect());
        }
        let res = match precomputed_next {
            Some(predicted) => self.launch_next_layer_prefetch_from_predicted(layer + 1, predicted),
            None => self.launch_next_layer_prefetch(layer + 1, x_tok),
        };
        self.prefetch_launch_time += pf_t0.elapsed();
        res
    }

    pub fn is_cached(&self, key: &ExpertKey) -> bool {
        self.vram.as_ref().is_some_and(|v| v.contains(key)) || self.cache.contains(key)
    }

    /// Tier-aware router nudge bonus: prefer VRAM-resident experts (full `beta`,
    /// ~0.014 ms on GPU) over RAM-resident experts (`0.5 * beta`, ~0.13 ms on CPU)
    /// over NVMe misses (`0.0`).
    pub fn nudge_bonus(&self, key: &ExpertKey, beta: f32) -> f32 {
        if self.vram.as_ref().is_some_and(|v| v.contains(key)) {
            beta
        } else if self.cache.contains(key) {
            if self.vram.is_some() {
                beta * 0.5
            } else {
                beta
            }
        } else {
            0.0
        }
    }

    /// Pre-warm Tier-1 VRAM and Tier-2 RAM caches at model startup using real
    /// activation frequencies from a saved `.prof` file. Eliminates cold-start
    /// NVMe reads and PCIe uploads during inference.
    pub fn prewarm_from_profile(&mut self, profile_path: &Path) -> Result<(usize, usize, f64)> {
        let t0 = Instant::now();
        let saved = load_profile(profile_path)
            .with_context(|| format!("failed to load prewarm profile {}", profile_path.display()))?;

        // Prefer Profile v2 per-expert router mass (and activation count),
        // falling back to Profile v1 trace frequencies when expert_stats is empty.
        let mut ranked: Vec<(ExpertKey, f64, u32)> = if !saved.expert_stats.is_empty() {
            saved
                .expert_stats
                .iter()
                .filter_map(|(&(layer, expert), &(count, mass))| {
                    if !self.geoms.contains_key(&layer) {
                        return None;
                    }
                    let mass = if mass.is_finite() && mass > 0.0 {
                        mass
                    } else {
                        0.0
                    };
                    if count == 0 && mass == 0.0 {
                        return None;
                    }
                    Some((ExpertKey { layer, expert }, mass, count))
                })
                .collect()
        } else {
            let mut freq: HashMap<ExpertKey, u32> = HashMap::new();
            for (layer, experts) in &saved.traces {
                if !self.geoms.contains_key(layer) {
                    continue;
                }
                for &eid in experts {
                    *freq
                        .entry(ExpertKey {
                            layer: *layer,
                            expert: eid,
                        })
                        .or_insert(0) += 1;
                }
            }
            freq.into_iter().map(|(k, c)| (k, 0.0, c)).collect()
        };

        ranked.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.layer.cmp(&b.0.layer))
                .then_with(|| a.0.expert.cmp(&b.0.expert))
        });

        let mut vram_loaded = 0usize;
        let mut ram_loaded = 0usize;

        // Read in bursts of 32 SQEs via io_uring O_DIRECT.
        let mut idx = 0usize;
        while idx < ranked.len() {
            let mut rem_vram_classes = self
                .vram
                .as_ref()
                .map(|v| v.free_slot_counts_by_class())
                .unwrap_or_default();
            let need_vram = rem_vram_classes.iter().any(|&(_, free)| free > 0);
            let need_ram = self.cache.used_bytes() < self.cache_bytes;
            if !need_vram && !need_ram {
                break;
            }

            let mut batch: Vec<(ExpertKey, AlignedBuf, usize, u64, usize, bool)> = Vec::new();
            while idx < ranked.len() && batch.len() < 32 {
                let (key, _mass, _cnt) = ranked[idx];
                idx += 1;
                if self.is_cached(&key) {
                    continue;
                }
                let Some(slot) = self.oxf.slot(key.layer, key.expert) else {
                    continue;
                };
                let payload_len =
                    (slot.gate_len as usize) + (slot.up_len as usize) + (slot.down_len as usize);
                let read_len = slot.padded_len as usize;
                // Reserve a free slot in the smallest eligible VRAM slab class for this batch
                // so preloading never evicts hotter already-preloaded experts.
                let mut to_vram = false;
                for (cap, free) in &mut rem_vram_classes {
                    if *cap >= payload_len && *free > 0 {
                        *free -= 1;
                        to_vram = true;
                        break;
                    }
                }
                if !to_vram {
                    let pending_ram_bytes: usize =
                        batch.iter().filter(|x| !x.5).map(|x| x.2).sum();
                    if self.cache.used_bytes() + pending_ram_bytes + payload_len > self.cache_bytes
                    {
                        // Do not abort prewarm when large-class VRAM + RAM fill up with
                        // native experts: keep scanning so colder smaller-payload experts
                        // (e.g. mixed Q2_K/Q3_K) can fill remaining smaller VRAM slab classes.
                        if rem_vram_classes.iter().any(|&(_, free)| free > 0)
                            || self.cache.used_bytes() + pending_ram_bytes < self.cache_bytes
                        {
                            continue;
                        }
                        break;
                    }
                }
                let buf = self.cache.checkout_slot(read_len)?;
                batch.push((key, buf, payload_len, slot.offset, read_len, to_vram));
            }
            if batch.is_empty() {
                break;
            }

            let targets: Vec<DirectReadTarget> = batch
                .iter_mut()
                .map(|(_, buf, _, file_offset, read_len, _)| DirectReadTarget {
                    file_offset: *file_offset,
                    read_len: *read_len,
                    buf_ptr: buf.as_mut_ptr(),
                    fixed_buf_index: None,
                })
                .collect();
            let submitted = self.reader.submit_direct_reads(&targets)?;
            let _ = self.reader.wait_direct_reads(submitted)?;

            for (key, buf, payload_len, _, _, to_vram) in batch {
                // Only upload to VRAM if a free slot still exists for this payload size;
                // otherwise fall back cleanly to Tier-2 RAM without evicting preloaded experts.
                let can_vram = to_vram
                    && self
                        .vram
                        .as_ref()
                        .map_or(false, |v| v.has_free_slot_for(payload_len));
                if can_vram {
                    let geom = *self
                        .geoms
                        .get(&key.layer)
                        .ok_or_else(|| anyhow!("layer {} not present in .oxf file", key.layer))?;
                    let precision = self.slot_precision(key, &geom)?;
                    if let Some(ref mut vram) = self.vram {
                        let up_t0 = Instant::now();
                        // Seed prewarmed slots with 0 live hits so they serve instant
                        // token-1 hits and climb immediately when actually used, while
                        // unused profile entries yield quickly to the live prompt's
                        // working set without creating a 5-hit admission barrier.
                        let _ = vram.upload_expert_with_precision(
                            key,
                            &buf.as_slice()[..payload_len],
                            precision,
                            &[],
                            0,
                        )?;
                        self.vram_upload_time += up_t0.elapsed();
                        vram_loaded += 1;
                    }
                    self.cache.recycle(buf);
                } else {
                    if let Some(ret) = self
                        .cache
                        .insert_aligned_protecting(key, buf, payload_len, &[])
                    {
                        self.cache.recycle(ret);
                    } else {
                        ram_loaded += 1;
                    }
                }
            }
        }

        // Reset runtime counters so inference summary reflects decode/prefill only.
        if let Some(ref mut vram) = self.vram {
            vram.vram_uploads = 0;
            vram.vram_bytes_uploaded = 0;
            vram.vram_evictions = 0;
        }
        self.vram_upload_time = Duration::ZERO;
        Ok((vram_loaded, ram_loaded, t0.elapsed().as_secs_f64() * 1000.0))
    }

    /// Save the live per-layer expert frequency table as a valid `.prof` file.
    ///
    /// Written to `<path>.tmp` and atomically renamed into place. Returns the
    /// number of experts with a non-zero frequency, or `Ok(0)` without writing
    /// when no tokens have been processed yet.
    pub fn save_frequency_profile(&self, path: &Path) -> Result<usize> {
        if self.tokens_processed == 0 {
            return Ok(0);
        }
        let header = &self.oxf.header;
        let nonzero = self.expert_freq.iter().filter(|&&count| count > 0).count();
        if nonzero == 0 || header.expert_count == 0 || header.num_layers == 0 {
            return Ok(0);
        }
        let profiler = crate::profile::CoActivationProfiler::from_activation_counts(
            header.first_layer,
            header.num_layers,
            header.expert_count,
            &self.expert_freq,
        );
        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let tmp_path = PathBuf::from(tmp_os);
        let total_layers = header.first_layer.saturating_add(header.num_layers);
        let save_result = profiler
            .save_profile(&tmp_path, header.first_layer, total_layers, header.expert_count)
            .with_context(|| {
                format!(
                    "failed to write temporary frequency profile {}",
                    tmp_path.display()
                )
            })
            .and_then(|()| {
                std::fs::rename(&tmp_path, path).with_context(|| {
                    format!(
                        "failed to rename {} to {}",
                        tmp_path.display(),
                        path.display()
                    )
                })
            });
        if let Err(err) = save_result {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err);
        }
        Ok(nonzero)
    }

    pub fn first_layer(&self) -> u32 {
        self.oxf.header.first_layer
    }

    pub fn direct_io(&self) -> bool {
        self.reader.direct_io
    }

    pub fn read_fixed_sqes(&self) -> u64 {
        self.reader.read_fixed_sqes()
    }

    pub fn read_normal_sqes(&self) -> u64 {
        self.reader.read_normal_sqes()
    }

    fn reap_inflight_prefetch(&mut self, protected: &[ExpertKey]) -> Result<()> {
        if let Some(pf) = self.inflight_prefetch.take() {
            let io_t0 = Instant::now();
            let bytes = self.reader.wait_direct_reads(pf.submitted)?;
            let wait_elapsed = io_t0.elapsed();
            let service_elapsed = pf.submitted_at.elapsed();
            self.io_time += wait_elapsed;
            self.io_prefetch_wait_time += wait_elapsed;
            self.io_service_time += service_elapsed;
            self.io_overlap_time += service_elapsed.saturating_sub(wait_elapsed);
            self.prefetch_bytes_submitted += pf.submitted_bytes;
            self.bytes_read += bytes;
            self.sqes += pf.submitted as u64;
            for (key, buf, payload_len) in pf.staged {
                if payload_len <= self.cache_bytes {
                    if let Some(returned) = self
                        .cache
                        .insert_aligned_protecting(key, buf, payload_len, protected)
                    {
                        self.cache.recycle(returned);
                    }
                } else {
                    self.cache.recycle(buf);
                }
            }
        }
        Ok(())
    }

    fn predict_next_layer_into(
        &mut self,
        next_layer: u32,
        hidden_state: Option<&[f32]>,
        predicted: &mut Vec<u32>,
    ) -> bool {
        const MAX_PREFETCH_SQES: usize = 1;
        predicted.clear();
        if let (Some(x), Some(rw)) = (hidden_state, self.router_weights.get(&next_layer)) {
            let top_k = self.prefetch_width.clamp(2, 6).min(rw.n_expert);
            predict_next_layer_experts_q8_into(rw, x, top_k, predicted);
            true
        } else if let Some(prev_ids) = self.last_layer_experts.get(&next_layer) {
            predicted.extend(prev_ids.iter().copied().take(MAX_PREFETCH_SQES));
            true
        } else {
            false
        }
    }

    fn launch_next_layer_prefetch(
        &mut self,
        next_layer: u32,
        hidden_state: Option<&[f32]>,
    ) -> Result<()> {
        if self.inflight_prefetch.is_some() || !self.geoms.contains_key(&next_layer) {
            return Ok(());
        }
        let mut predicted: Vec<u32> = Vec::with_capacity(6);
        if !self.predict_next_layer_into(next_layer, hidden_state, &mut predicted) {
            return Ok(());
        }
        self.launch_next_layer_prefetch_from_predicted(next_layer, &predicted)
    }

    fn launch_next_layer_prefetch_from_predicted(
        &mut self,
        next_layer: u32,
        predicted: &[u32],
    ) -> Result<()> {
        if self.inflight_prefetch.is_some() || !self.geoms.contains_key(&next_layer) {
            return Ok(());
        }
        // Submit at most 1 lookahead prefetch SQE per layer: on single-NVMe laptops
        // a single cold expert (~1.25 MiB) finishes completely hidden inside layer L's
        // compute window (~0.5 ms), whereas >=2 SQEs spill past the overlap window,
        // thrash Tier-2 RAM, and pull --beta-rel nudging away from VRAM.
        const MAX_PREFETCH_SQES: usize = 1;
        let mut staged: Vec<(ExpertKey, AlignedBuf, usize)> = Vec::new();
        let mut targets: Vec<DirectReadTarget> = Vec::new();
        let mut submitted_bytes = 0u64;
        for &eid in predicted {
            if targets.len() >= MAX_PREFETCH_SQES {
                break;
            }
            let key = ExpertKey {
                layer: next_layer,
                expert: eid,
            };
            if self.is_cached(&key) || staged.iter().any(|(k, _, _)| *k == key) {
                continue;
            }
            if let Some(slot) = self.oxf.slot(next_layer, eid) {
                let payload_len =
                    (slot.gate_len as usize) + (slot.up_len as usize) + (slot.down_len as usize);
                let read_len = slot.padded_len as usize;
                let mut buf = self.cache.checkout_slot(read_len)?;
                targets.push(DirectReadTarget {
                    file_offset: slot.offset,
                    read_len,
                    buf_ptr: buf.as_mut_ptr(),
                    fixed_buf_index: None,
                });
                submitted_bytes += read_len as u64;
                staged.push((key, buf, payload_len));
            }
        }
        if !targets.is_empty() {
            let submitted_at = Instant::now();
            let submitted = self.reader.submit_direct_reads(&targets)?;
            self.prefetch_submitted += submitted as u64;
            let pf_keys: Vec<ExpertKey> = staged.iter().map(|(k, _, _)| *k).collect();
            self.last_prefetch_keys = Some((next_layer, pf_keys));
            self.inflight_prefetch = Some(InflightPrefetch {
                staged,
                submitted,
                submitted_at,
                submitted_bytes,
            });
        }
        Ok(())
    }

    /// Batched multi-token Split-Brain GPU+CPU forward pass for `n_tokens` (up to 32).
    /// Deduplicates NVMe misses across the entire batch, groups VRAM hits by unique
    /// expert so each expert's weights are read ONCE from GDDR6 across all tokens in
    /// the batch, and executes cold RAM experts simultaneously on the AVX2 CPU pool.
    #[allow(clippy::too_many_arguments)]
    fn forward_layer_batched_vram(
        &mut self,
        layer: u32,
        geom: MoeGeometry,
        x: &[f32],
        topk_ids: &[i32],
        probs: &[f32],
        out: &mut [f32],
        n_used: usize,
        n_expert: usize,
        n_tokens: usize,
        beta: f32,
    ) -> Result<(u64, u64)> {
        let h = geom.hidden_dim;
        out.fill(0.0);

        let mut nudge_changed = 0u64;
        let mut nudge_total = 0u64;

        let mut tok_keys: Vec<Vec<ExpertKey>> = Vec::with_capacity(n_tokens);
        let mut tok_weights: Vec<Vec<f32>> = Vec::with_capacity(n_tokens);
        let mut tok_is_miss: Vec<Vec<bool>> = Vec::with_capacity(n_tokens);
        let mut all_protected: Vec<ExpertKey> = Vec::with_capacity(n_tokens * n_used);
        let mut staged: Vec<(ExpertKey, AlignedBuf, usize, u64, usize)> = Vec::new();
        let mut uncached_fallback: Vec<(ExpertKey, AlignedBuf, usize)> = Vec::new();
        let mut has_resident = false;

        for t in 0..n_tokens {
            let orig_ids = &topk_ids[t * n_used..(t + 1) * n_used];
            let probs_tok = &probs[t * n_expert..(t + 1) * n_expert];

            let mut selected_ids: Vec<i32> = Vec::with_capacity(n_used);
            let mut norm_weights: Vec<f32> = Vec::with_capacity(n_used);
            let eff_beta = Self::effective_beta(probs_tok, orig_ids, beta, self.beta_rel);
            if eff_beta > 0.0 {
                nudge_changed += self.nudge_and_select_into(
                    layer,
                    probs_tok,
                    eff_beta,
                    n_expert,
                    n_used,
                    orig_ids,
                    &mut selected_ids,
                );
                nudge_total += n_used as u64;
            } else {
                selected_ids.extend_from_slice(orig_ids);
            }
            let mut w_sum = 0.0f32;
            for &id in &selected_ids {
                let p = if id >= 0 && (id as usize) < n_expert {
                    probs_tok[id as usize]
                } else {
                    0.0
                };
                norm_weights.push(p);
                w_sum += p;
            }
            if w_sum > 1e-8 {
                let inv = 1.0 / w_sum;
                for w in &mut norm_weights {
                    *w *= inv;
                }
            }
            for (&id, &w) in selected_ids.iter().zip(norm_weights.iter()) {
                if id >= 0 {
                    self.record_freq(
                        ExpertKey {
                            layer,
                            expert: id as u32,
                        },
                        w,
                    );
                }
            }
            self.maybe_age_freq();

            let mut best_idx = 0usize;
            for (i, &w) in norm_weights.iter().enumerate() {
                if w > norm_weights[best_idx] {
                    best_idx = i;
                }
            }

            let mut active_keys: Vec<ExpertKey> = Vec::with_capacity(n_used);
            let mut active_weights: Vec<f32> = Vec::with_capacity(n_used);
            let mut active_is_miss: Vec<bool> = Vec::with_capacity(n_used);
            let mut dropped_any = false;

            for (k_idx, &raw_id) in selected_ids.iter().enumerate() {
                if raw_id < 0 {
                    continue;
                }
                self.total_routed_slots += 1;
                let key = ExpertKey {
                    layer,
                    expert: raw_id as u32,
                };
                let w = norm_weights[k_idx];
                if let Some(ref vram) = self.vram {
                    if vram.contains(&key) {
                        active_keys.push(key);
                        active_weights.push(w);
                        active_is_miss.push(false);
                        has_resident = true;
                        if !all_protected.contains(&key) {
                            all_protected.push(key);
                        }
                        continue;
                    }
                }
                if self.cache.get_slice(&key).is_some() {
                    active_keys.push(key);
                    active_weights.push(w);
                    active_is_miss.push(false);
                    has_resident = true;
                    if !all_protected.contains(&key) {
                        all_protected.push(key);
                    }
                    continue;
                }
                if self.drop_miss_weight > 0.0
                    && k_idx != best_idx
                    && w < self.drop_miss_weight
                {
                    self.dropped_tail_misses += 1;
                    dropped_any = true;
                    continue;
                }
                active_keys.push(key);
                active_weights.push(w);
                active_is_miss.push(true);
                if !all_protected.contains(&key) {
                    all_protected.push(key);
                }
                if staged.iter().any(|(k, _, _, _, _)| *k == key) {
                    continue;
                }
                let slot = self
                    .oxf
                    .slot(layer, key.expert)
                    .ok_or_else(|| anyhow!("missing .oxf slot ({layer}, {})", key.expert))?;
                let payload_len =
                    (slot.gate_len as usize) + (slot.up_len as usize) + (slot.down_len as usize);
                let read_len = slot.padded_len as usize;
                let buf = self.cache.checkout_slot(read_len)?;
                staged.push((key, buf, payload_len, slot.offset, read_len));
            }

            if dropped_any {
                let w_sum: f32 = active_weights.iter().sum();
                if w_sum > 1e-8 {
                    let inv = 1.0 / w_sum;
                    for w in &mut active_weights {
                        *w *= inv;
                    }
                }
            }

            tok_keys.push(active_keys);
            if let Some(ref mut trace) = self.routing_trace {
                let ids: Vec<u16> = tok_keys[t]
                    .iter()
                    .map(|key| key.expert as u16)
                    .collect();
                trace.entry(layer).or_default().push(ids);
            }
            tok_weights.push(active_weights);
            tok_is_miss.push(active_is_miss);
        }

        let (gate_len, up_len, _) = expected_expert_lengths(&geom)?;
        let is_uniform_native = self
            .layer_uniform_native
            .get(&layer)
            .copied()
            .unwrap_or(false);

        if !staged.is_empty() && has_resident {
            // -----------------------------------------------------------------
            // Same-Layer I/O + Compute Overlap for Batched Prefill / Spec Verify:
            // Submit the first RING_DEPTH NVMe misses asynchronously, launch GPU
            // + CPU execution for all resident experts while DMA is in flight,
            // reap NVMe misses, finish Phase 1 GPU, then execute missed experts.
            // -----------------------------------------------------------------
            self.record_miss_ranges(
                staged
                    .iter()
                    .map(|(_, _, _, file_offset, read_len)| (*file_offset, *read_len as u64)),
            );
            let first_chunk = staged.len().min(RING_DEPTH as usize);
            let io_submit_t0 = Instant::now();
            let first_targets: Vec<DirectReadTarget> = staged[..first_chunk]
                .iter_mut()
                .map(|(_, buf, _, file_offset, read_len)| DirectReadTarget {
                    file_offset: *file_offset,
                    read_len: *read_len,
                    buf_ptr: buf.as_mut_ptr(),
                    fixed_buf_index: None,
                })
                .collect();
            let submitted = self.reader.submit_direct_reads(&first_targets)?;

            // Phase 1: execute resident experts (`miss_filter = Some(false)`) while
            // NVMe DMA runs. Every `?` must reap `submitted` reads before unwinding
            // so `staged` buffers are never dropped while DMA targets them.
            let phase1_res = (|| -> Result<(bool, bool)> {
                let comp1_t0 = Instant::now();
                let res = self.launch_and_run_batched_phase(
                    &geom,
                    x,
                    out,
                    n_used,
                    n_expert,
                    n_tokens,
                    gate_len,
                    up_len,
                    is_uniform_native,
                    &tok_keys,
                    &tok_weights,
                    &tok_is_miss,
                    Some(false),
                    &all_protected,
                    &uncached_fallback,
                )?;
                self.compute_time += comp1_t0.elapsed();
                Ok(res)
            })();

            let (launched_res_gpu, any_res_cpu) = match phase1_res {
                Ok(r) => r,
                Err(err) => {
                    let _ = self.reader.wait_direct_reads(submitted);
                    return Err(err);
                }
            };

            // Reap overlapped first chunk.
            let wait_t0 = Instant::now();
            let first_bytes = self.reader.wait_direct_reads(submitted)?;
            let wait_elapsed = wait_t0.elapsed();
            let service_elapsed = io_submit_t0.elapsed();
            self.io_time += wait_elapsed;
            self.io_prefetch_wait_time += wait_elapsed;
            self.io_service_time += service_elapsed;
            self.io_overlap_time += service_elapsed.saturating_sub(wait_elapsed);
            self.bytes_read += first_bytes;
            self.sqes += submitted as u64;

            // Synchronously read any remaining staged chunks (> RING_DEPTH).
            if first_chunk < staged.len() {
                let rem_t0 = Instant::now();
                let mut offset = first_chunk;
                while offset < staged.len() {
                    let end = (offset + RING_DEPTH as usize).min(staged.len());
                    let targets: Vec<DirectReadTarget> = staged[offset..end]
                        .iter_mut()
                        .map(|(_, buf, _, file_offset, read_len)| DirectReadTarget {
                            file_offset: *file_offset,
                            read_len: *read_len,
                            buf_ptr: buf.as_mut_ptr(),
                            fixed_buf_index: None,
                        })
                        .collect();
                    let sub = self.reader.submit_direct_reads(&targets)?;
                    let b = self.reader.wait_direct_reads(sub)?;
                    self.bytes_read += b;
                    self.sqes += sub as u64;
                    offset = end;
                }
                let rem_elapsed = rem_t0.elapsed();
                self.io_time += rem_elapsed;
                self.io_service_time += rem_elapsed;
            }

            // Finish Phase 1 GPU before inserting/promoting misses so no Phase 1
            // VRAM slot can be evicted while the GPU kernel is still reading it.
            let comp2_t0 = Instant::now();
            let mut out_has_data = any_res_cpu;
            if launched_res_gpu {
                let finish_t0 = Instant::now();
                self.vram
                    .as_mut()
                    .unwrap()
                    .finish_batched(out, n_tokens, h, out_has_data)?;
                self.gpu_finish_wait_time += finish_t0.elapsed();
                out_has_data = true;
            }

            for (key, buf, payload_len, _, _) in staged {
                let handed_back = if payload_len <= self.cache_bytes {
                    self.cache
                        .insert_aligned_protecting(key, buf, payload_len, &all_protected)
                } else {
                    Some(buf)
                };
                if let Some(handed_back) = handed_back {
                    uncached_fallback.push((key, handed_back, payload_len));
                }
            }

            // Phase 2: execute missed experts (`miss_filter = Some(true)`),
            // accumulating onto Phase 1's output.
            let (launched_miss_gpu, any_miss_cpu) = self.launch_and_run_batched_phase(
                &geom,
                x,
                out,
                n_used,
                n_expert,
                n_tokens,
                gate_len,
                up_len,
                is_uniform_native,
                &tok_keys,
                &tok_weights,
                &tok_is_miss,
                Some(true),
                &all_protected,
                &uncached_fallback,
            )?;
            if any_miss_cpu {
                out_has_data = true;
            }
            if launched_miss_gpu {
                let finish_t0 = Instant::now();
                self.vram
                    .as_mut()
                    .unwrap()
                    .finish_batched(out, n_tokens, h, out_has_data)?;
                self.gpu_finish_wait_time += finish_t0.elapsed();
            }
            self.compute_time += comp2_t0.elapsed();
        } else {
            // All-resident or all-miss batch: single compute pass.
            if !staged.is_empty() {
                self.record_miss_ranges(
                    staged
                        .iter()
                        .map(|(_, _, _, file_offset, read_len)| (*file_offset, *read_len as u64)),
                );
                let io_t0 = Instant::now();
                let mut offset = 0usize;
                while offset < staged.len() {
                    let end = (offset + RING_DEPTH as usize).min(staged.len());
                    let targets: Vec<DirectReadTarget> = staged[offset..end]
                        .iter_mut()
                        .map(|(_, buf, _, file_offset, read_len)| DirectReadTarget {
                            file_offset: *file_offset,
                            read_len: *read_len,
                            buf_ptr: buf.as_mut_ptr(),
                            fixed_buf_index: None,
                        })
                        .collect();
                    let submitted = self.reader.submit_direct_reads(&targets)?;
                    let bytes = self.reader.wait_direct_reads(submitted)?;
                    self.bytes_read += bytes;
                    self.sqes += submitted as u64;
                    offset = end;
                }
                let io_elapsed = io_t0.elapsed();
                self.io_time += io_elapsed;
                self.io_service_time += io_elapsed;

                for (key, buf, payload_len, _, _) in staged {
                    let handed_back = if payload_len <= self.cache_bytes {
                        self.cache
                            .insert_aligned_protecting(key, buf, payload_len, &all_protected)
                    } else {
                        Some(buf)
                    };
                    if let Some(handed_back) = handed_back {
                        uncached_fallback.push((key, handed_back, payload_len));
                    }
                }
            }

            let comp_t0 = Instant::now();
            let (gpu_launched, any_cpu) = self.launch_and_run_batched_phase(
                &geom,
                x,
                out,
                n_used,
                n_expert,
                n_tokens,
                gate_len,
                up_len,
                is_uniform_native,
                &tok_keys,
                &tok_weights,
                &tok_is_miss,
                None,
                &all_protected,
                &uncached_fallback,
            )?;
            if gpu_launched {
                let finish_t0 = Instant::now();
                self.vram
                    .as_mut()
                    .unwrap()
                    .finish_batched(out, n_tokens, h, any_cpu)?;
                self.gpu_finish_wait_time += finish_t0.elapsed();
            }
            self.compute_time += comp_t0.elapsed();
        }

        for (_, buf, _) in uncached_fallback {
            self.cache.recycle(buf);
        }

        Ok((nudge_changed, nudge_total))
    }

    /// Group, launch GPU, and execute CPU experts for either all tokens (`miss_filter = None`),
    /// resident-only (`Some(false)`), or missed-only (`Some(true)`). Returns `(gpu_launched, any_cpu)`.
    /// Caller owns calling `vram.finish_batched(...)` when `gpu_launched` is true.
    #[allow(clippy::too_many_arguments)]
    fn launch_and_run_batched_phase(
        &mut self,
        geom: &MoeGeometry,
        x: &[f32],
        out: &mut [f32],
        n_used: usize,
        n_expert: usize,
        n_tokens: usize,
        gate_len: usize,
        up_len: usize,
        is_uniform_native: bool,
        tok_keys: &[Vec<ExpertKey>],
        tok_weights: &[Vec<f32>],
        tok_is_miss: &[Vec<bool>],
        miss_filter: Option<bool>,
        all_protected: &[ExpertKey],
        uncached_fallback: &[(ExpertKey, AlignedBuf, usize)],
    ) -> Result<(bool, bool)> {
        let h = geom.hidden_dim;
        let cap = n_tokens * n_used;
        let mut unique_slots: Vec<u32> = Vec::with_capacity(cap);
        let mut unique_precisions: Vec<SlotPrecision> = Vec::with_capacity(cap);
        let mut unique_tok_masks: Vec<u32> = Vec::with_capacity(cap);
        let mut unique_tok_weights: Vec<[f32; 32]> = Vec::with_capacity(cap);
        let mut cpu_per_tok: Vec<Vec<ExpertInput>> = vec![Vec::new(); n_tokens];

        // O(1) expert -> unique_slots index map (sentinel u16::MAX so index 0 is valid).
        let use_dense_map = n_expert <= 1024;
        let mut dense_unique: Vec<u16> = if use_dense_map {
            vec![u16::MAX; n_expert]
        } else {
            Vec::new()
        };
        let mut sparse_unique: HashMap<u32, usize> = if use_dense_map {
            HashMap::new()
        } else {
            HashMap::with_capacity(cap)
        };
        // Track RAM experts already referenced by `cpu_per_tok` in this phase so a later
        // token in the same loop cannot promote & remove_and_recycle their backing buffer.
        let mut dense_cpu_pinned: Vec<bool> = if use_dense_map {
            vec![false; n_expert]
        } else {
            Vec::new()
        };
        let mut sparse_cpu_pinned: std::collections::HashSet<u32> =
            std::collections::HashSet::new();

        {
            let first_layer = self.oxf.header.first_layer;
            let expert_count = self.oxf.header.expert_count as usize;
            let expert_freq = &self.expert_freq;
            let freq_of = |key: ExpertKey| -> u16 {
                key.layer
                    .checked_sub(first_layer)
                    .and_then(|rl| expert_freq.get(rl as usize * expert_count + key.expert as usize))
                    .copied()
                    .unwrap_or(1)
            };
            let vram = self.vram.as_mut().unwrap();
            for t in 0..n_tokens {
                for (idx, &key) in tok_keys[t].iter().enumerate() {
                    if let Some(want_miss) = miss_filter {
                        if tok_is_miss[t][idx] != want_miss {
                            continue;
                        }
                    }
                    let w = tok_weights[t][idx];
                    let eid = key.expert as usize;
                    let existing_u = if use_dense_map && eid < dense_unique.len() {
                        let v = dense_unique[eid];
                        if v != u16::MAX {
                            Some(v as usize)
                        } else {
                            None
                        }
                    } else {
                        sparse_unique.get(&key.expert).copied()
                    };
                    if let Some(u_idx) = existing_u {
                        unique_tok_masks[u_idx] |= 1u32 << t;
                        unique_tok_weights[u_idx][t] += w;
                        vram.vram_hits += 1;
                        continue;
                    }
                    let freq = freq_of(key);
                    let precision =
                        cached_slot_precision(&self.oxf, &self.slot_precisions, key, geom)?;
                    if let Some(slot) = vram.get_slot(&key) {
                        vram.set_hits(&key, freq);
                        let u_idx = unique_slots.len();
                        if use_dense_map && eid < dense_unique.len() {
                            dense_unique[eid] = u_idx as u16;
                        } else {
                            sparse_unique.insert(key.expert, u_idx);
                        }
                        unique_slots.push(slot);
                        unique_precisions.push(precision);
                        unique_tok_masks.push(1u32 << t);
                        let mut tw = [0.0f32; 32];
                        tw[t] = w;
                        unique_tok_weights.push(tw);
                    } else if let Some(slice) = self.cache.peek_slice(&key) {
                        let is_cpu_pinned = if use_dense_map && eid < dense_cpu_pinned.len() {
                            dense_cpu_pinned[eid]
                        } else {
                            sparse_cpu_pinned.contains(&key.expert)
                        };
                        let promote = !is_cpu_pinned
                            && freq >= 2
                            && match vram.min_unprotected_hits_for(slice.len(), all_protected) {
                                None => true,
                                Some(min_vram_hits) => freq > min_vram_hits.saturating_add(1),
                            };
                        if promote && slice.len() <= vram.slot_bytes() {
                            let up_t0 = Instant::now();
                            let slot = vram.upload_expert_with_precision(
                                key,
                                slice,
                                precision,
                                all_protected,
                                freq,
                            )?;
                            self.vram_upload_time += up_t0.elapsed();
                            self.cache.remove_and_recycle(&key);
                            let u_idx = unique_slots.len();
                            if use_dense_map && eid < dense_unique.len() {
                                dense_unique[eid] = u_idx as u16;
                            } else {
                                sparse_unique.insert(key.expert, u_idx);
                            }
                            unique_slots.push(slot);
                            unique_precisions.push(precision);
                            unique_tok_masks.push(1u32 << t);
                            let mut tw = [0.0f32; 32];
                            tw[t] = w;
                            unique_tok_weights.push(tw);
                        } else {
                            if use_dense_map && eid < dense_cpu_pinned.len() {
                                dense_cpu_pinned[eid] = true;
                            } else {
                                sparse_cpu_pinned.insert(key.expert);
                            }
                            cpu_per_tok[t].push(ExpertInput {
                                addr: slice.as_ptr() as usize,
                                len: slice.len(),
                                weight: w,
                                precision,
                            });
                        }
                    } else if let Some((_, buf, len)) =
                        uncached_fallback.iter().find(|(k, _, _)| *k == key)
                    {
                        cpu_per_tok[t].push(ExpertInput {
                            addr: buf.as_ptr() as usize,
                            len: *len,
                            weight: w,
                            precision,
                        });
                    }
                }
            }
        }

        // Pack compact pair arrays in ascending bit order matching kernel's __ffs traversal.
        let mut unique_pair_offs: Vec<u16> = Vec::with_capacity(unique_slots.len());
        let mut pair_toks: Vec<u8> = Vec::with_capacity(cap);
        let mut pair_weights: Vec<f32> = Vec::with_capacity(cap);
        for (u_idx, &mask) in unique_tok_masks.iter().enumerate() {
            unique_pair_offs.push(pair_toks.len() as u16);
            let mut m = mask;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                pair_toks.push(bit as u8);
                pair_weights.push(unique_tok_weights[u_idx][bit]);
                m &= m - 1;
            }
        }

        let gpu_launched = !unique_slots.is_empty();
        if gpu_launched {
            let vram = self.vram.as_mut().unwrap();
            if is_uniform_native {
                let t0 = Instant::now();
                vram.launch_batched_async(
                    &unique_slots,
                    &unique_tok_masks,
                    &unique_pair_offs,
                    &pair_toks,
                    &pair_weights,
                    x,
                    n_tokens,
                    geom,
                    gate_len,
                    up_len,
                )?;
                self.gpu_launch_host_time += t0.elapsed();
            } else {
                let t0 = Instant::now();
                vram.launch_batched_mixed_async(
                    &unique_slots,
                    &unique_tok_masks,
                    &unique_pair_offs,
                    &pair_toks,
                    &pair_weights,
                    &unique_precisions,
                    x,
                    n_tokens,
                    geom,
                )?;
                self.gpu_launch_host_time += t0.elapsed();
            }
        }

        let mut any_cpu = false;
        for (t, entries) in cpu_per_tok.iter().enumerate() {
            if !entries.is_empty() {
                any_cpu = true;
                let x_tok = &x[t * h..(t + 1) * h];
                let out_tok = &mut out[t * h..(t + 1) * h];
                let cpu_t0 = Instant::now();
                self.pool.run(entries, geom, x_tok, out_tok)?;
                self.cpu_compute_time += cpu_t0.elapsed();
            }
        }

        Ok((gpu_launched, any_cpu))
    }

    /// Execute one MoE layer for a batch of `n_tokens` tokens (works for both
    /// prefill `n_tokens > 1` and decode `n_tokens == 1`), streaming cache misses
    /// directly from `.oxf` via `io_uring` + `O_DIRECT` into recycled `AlignedBuf`
    /// slots and running persistent-pool AVX2 int8 SwiGLU compute with cross-layer
    /// async lookahead prefetch.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer(
        &mut self,
        layer: u32,
        x: &[f32],
        topk_ids: &[i32],
        probs: &[f32],
        out: &mut [f32],
        n_used: usize,
        n_expert: usize,
        n_tokens: usize,
        beta: f32,
    ) -> Result<(u64, u64)> {
        let fl_t0 = Instant::now();
        let res = self.forward_layer_inner(
            layer, x, topk_ids, probs, out, n_used, n_expert, n_tokens, beta,
        );
        self.forward_layer_time += fl_t0.elapsed();
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer_inner(
        &mut self,
        layer: u32,
        x: &[f32],
        topk_ids: &[i32],
        probs: &[f32],
        out: &mut [f32],
        n_used: usize,
        n_expert: usize,
        n_tokens: usize,
        beta: f32,
    ) -> Result<(u64, u64)> {
        // Reap any async lookahead prefetch that was running while the previous
        // layer computed (usually already finished -> ~0ms wait!).
        self.reap_inflight_prefetch(&[])?;

        let geom = *self
            .geoms
            .get(&layer)
            .ok_or_else(|| anyhow!("layer {layer} not present in .oxf file"))?;
        let h = geom.hidden_dim;
        self.calls += 1;
        self.tokens_processed += n_tokens as u64;

        if n_tokens != 1 {
            self.last_prefetch_keys = None;
        }

        if n_tokens > 1 && self.vram.is_some() {
            const MAX_BATCH_T: usize = 32;
            let mut total_changed = 0u64;
            let mut total_slots = 0u64;
            let mut t_start = 0usize;
            while t_start < n_tokens {
                let t_end = (t_start + MAX_BATCH_T).min(n_tokens);
                let chunk_t = t_end - t_start;
                let (c, s) = self.forward_layer_batched_vram(
                    layer,
                    geom,
                    &x[t_start * h..t_end * h],
                    &topk_ids[t_start * n_used..t_end * n_used],
                    &probs[t_start * n_expert..t_end * n_expert],
                    &mut out[t_start * h..t_end * h],
                    n_used,
                    n_expert,
                    chunk_t,
                    beta,
                )?;
                total_changed += c;
                total_slots += s;
                t_start = t_end;
            }
            return Ok((total_changed, total_slots));
        }

        let is_uniform_native = self
            .layer_uniform_native
            .get(&layer)
            .copied()
            .unwrap_or(false);

        let mut nudge_changed = 0u64;
        let mut nudge_total = 0u64;
        let mut selected_ids: Vec<i32> = Vec::with_capacity(n_used);
        let mut norm_weights: Vec<f32> = Vec::with_capacity(n_used);

        for t in 0..n_tokens {
            let x_tok = &x[t * h..(t + 1) * h];
            let out_tok = &mut out[t * h..(t + 1) * h];
            out_tok.fill(0.0);

            let orig_ids = &topk_ids[t * n_used..(t + 1) * n_used];
            let probs_tok = &probs[t * n_expert..(t + 1) * n_expert];

            selected_ids.clear();
            norm_weights.clear();
            let eff_beta = Self::effective_beta(probs_tok, orig_ids, beta, self.beta_rel);
            if eff_beta > 0.0 {
                nudge_changed += self.nudge_and_select_into(
                    layer,
                    probs_tok,
                    eff_beta,
                    n_expert,
                    n_used,
                    orig_ids,
                    &mut selected_ids,
                );
                nudge_total += n_used as u64;
            } else {
                selected_ids.extend_from_slice(orig_ids);
            }
            let mut w_sum = 0.0f32;
            for &id in &selected_ids {
                let p = if id >= 0 && (id as usize) < n_expert {
                    probs_tok[id as usize]
                } else {
                    0.0
                };
                norm_weights.push(p);
                w_sum += p;
            }
            if w_sum > 1e-8 {
                let inv = 1.0 / w_sum;
                for w in &mut norm_weights {
                    *w *= inv;
                }
            }
            for (&id, &w) in selected_ids.iter().zip(norm_weights.iter()) {
                if id >= 0 {
                    self.record_freq(
                        ExpertKey {
                            layer,
                            expert: id as u32,
                        },
                        w,
                    );
                }
            }
            self.maybe_age_freq();

            let ids_tok = selected_ids.as_slice();
            let w_tok = norm_weights.as_slice();

            let mut active_keys: Vec<ExpertKey> = Vec::with_capacity(n_used);
            let mut active_weights: Vec<f32> = Vec::with_capacity(n_used);
            let mut active_is_miss: Vec<bool> = Vec::with_capacity(n_used);
            let mut staged: Vec<(ExpertKey, AlignedBuf, usize, u64, usize)> = Vec::new();
            let mut uncached_fallback: Vec<(ExpertKey, AlignedBuf, usize)> = Vec::new();
            let mut vram_staged: Vec<(ExpertKey, usize, *mut u8, usize, u64, usize, u16)> =
                Vec::new();
            let mut used_vram_stages = [false; 2];

            // Keep at least 1 expert (the strongest) even if drop_miss_weight is aggressive.
            let mut best_idx = 0usize;
            for (i, &w) in w_tok.iter().enumerate() {
                if w > w_tok[best_idx] {
                    best_idx = i;
                }
            }

            let mut dropped_any = false;
            for (k_idx, &raw_id) in ids_tok.iter().enumerate() {
                if raw_id < 0 {
                    continue;
                }
                self.total_routed_slots += 1;
                let key = ExpertKey {
                    layer,
                    expert: raw_id as u32,
                };
                let w = w_tok[k_idx];
                // Tier-1 VRAM hit: zero NVMe I/O and zero PCIe upload!
                if let Some(ref mut vram) = self.vram {
                    if vram.contains(&key) {
                        active_keys.push(key);
                        active_weights.push(w);
                        active_is_miss.push(false);
                        continue;
                    }
                }
                // Tier-2 Host RAM hit: zero NVMe I/O!
                if self.cache.get_slice(&key).is_some() {
                    active_keys.push(key);
                    active_weights.push(w);
                    active_is_miss.push(false);
                    continue;
                }
                // Cache-Aware Elastic Top-K: drop weak tail experts that are SSD misses.
                if self.drop_miss_weight > 0.0
                    && k_idx != best_idx
                    && w < self.drop_miss_weight
                {
                    self.dropped_tail_misses += 1;
                    dropped_any = true;
                    continue;
                }
                active_keys.push(key);
                active_weights.push(w);
                active_is_miss.push(true);
                // Avoid duplicate reads if same expert appears twice
                if staged.iter().any(|(k, _, _, _, _)| *k == key)
                    || vram_staged.iter().any(|(k, _, _, _, _, _, _)| *k == key)
                {
                    continue;
                }
                let slot = self
                    .oxf
                    .slot(layer, key.expert)
                    .ok_or_else(|| anyhow!("missing .oxf slot ({layer}, {})", key.expert))?;
                let payload_len =
                    (slot.gate_len as usize) + (slot.up_len as usize) + (slot.down_len as usize);
                let read_len = slot.padded_len as usize;

                // Zero-copy NVMe -> io_uring ReadFixed -> CUDA pinned staging -> VRAM!
                // Stage at most 2 VRAM reads (VramExpertPool has 2 pinned staging buffers).
                if self.fixed_io_active && vram_staged.len() < 2 {
                    let freq = self
                        .freq_index(key)
                        .map(|idx| self.expert_freq[idx])
                        .unwrap_or(1);
                    if let Some(ref mut vram) = self.vram {
                        let promote = match vram.min_unprotected_hits_for(payload_len, &active_keys) {
                            None => true,
                            Some(min_vram_hits) => freq > min_vram_hits.saturating_add(1),
                        };
                        if promote && read_len <= vram.stage_bytes() && payload_len <= vram.slot_bytes() {
                            let acq_t0 = Instant::now();
                            let acquired = vram.acquire_stage();
                            self.stage_acquire_wait_time += acq_t0.elapsed();
                            if let Ok((stage_idx, stage_ptr, stage_cap)) = acquired {
                                if read_len <= stage_cap && !used_vram_stages[stage_idx] {
                                    used_vram_stages[stage_idx] = true;
                                    vram_staged.push((
                                        key,
                                        stage_idx,
                                        stage_ptr,
                                        payload_len,
                                        slot.offset,
                                        read_len,
                                        freq,
                                    ));
                                    continue;
                                } else {
                                    vram.release_stage(stage_idx);
                                }
                            }
                        }
                    }
                }

                let buf = self.cache.checkout_slot(read_len)?;
                staged.push((key, buf, payload_len, slot.offset, read_len));
            }

            if dropped_any {
                let w_sum: f32 = active_weights.iter().sum();
                if w_sum > 1e-8 {
                    let inv = 1.0 / w_sum;
                    for w in &mut active_weights {
                        *w *= inv;
                    }
                }
            }

            if n_tokens == 1 {
                self.record_prefetch_outcome(layer, &active_keys);
            }

            if let Some(ref mut trace) = self.routing_trace {
                let ids: Vec<u16> = active_keys
                    .iter()
                    .map(|key| key.expert as u16)
                    .collect();
                trace.entry(layer).or_default().push(ids);
            }

            let has_misses = !vram_staged.is_empty() || !staged.is_empty();
            let has_resident = active_is_miss.iter().any(|&m| !m);
            let can_overlap = has_misses
                && has_resident
                && (vram_staged.len() + staged.len()) <= RING_DEPTH as usize;

            if can_overlap {
                // ---------------------------------------------------------
                // Same-Layer I/O + Compute Overlap:
                // Submit NVMe reads, compute resident experts while DMA is
                // in flight, reap the misses, then compute missed experts.
                // ---------------------------------------------------------

                // (a) Submit NVMe reads asynchronously without waiting yet.
                let io_submit_t0 = Instant::now();
                let mut targets: Vec<DirectReadTarget> =
                    Vec::with_capacity(vram_staged.len() + staged.len());
                for (_, stage_idx, stage_ptr, _, file_offset, read_len, _) in &vram_staged {
                    targets.push(DirectReadTarget {
                        file_offset: *file_offset,
                        read_len: *read_len,
                        buf_ptr: *stage_ptr,
                        fixed_buf_index: Some(*stage_idx as u16),
                    });
                }
                for (_, buf, _, file_offset, read_len) in staged.iter_mut() {
                    targets.push(DirectReadTarget {
                        file_offset: *file_offset,
                        read_len: *read_len,
                        buf_ptr: buf.as_mut_ptr(),
                        fixed_buf_index: None,
                    });
                }
                self.record_miss_coalescing(&targets);
                let submitted = match self.reader.submit_direct_reads(&targets) {
                    Ok(n) => n,
                    Err(err) => {
                        if let Some(ref mut vram) = self.vram {
                            for (_, stage_idx, _, _, _, _, _) in &vram_staged {
                                vram.release_stage(*stage_idx);
                            }
                        }
                        return Err(err);
                    }
                };

                // Every `?` below must reap the submitted reads before it can
                // return: otherwise NVMe DMA could still target buffers that
                // unwind drops. The closure keeps all state in `self` so no
                // borrow of `self` survives the wait.
                let phase1 = (|| -> Result<(bool, bool)> {
                    // (b) Phase 1 Compute: resident experts only.
                    let comp1_t0 = Instant::now();
                    let mut out_has_data = false;
                    let mut launched_res_gpu = false;
                    if let Some(ref mut vram) = self.vram {
                        let (gate_len, up_len, _) = expected_expert_lengths(&geom)?;
                        let first_layer = self.oxf.header.first_layer;
                        let expert_count = self.oxf.header.expert_count as usize;
                        let expert_freq = &self.expert_freq;
                        let freq_of = |key: ExpertKey| -> u16 {
                            key.layer
                                .checked_sub(first_layer)
                                .and_then(|rl| {
                                    expert_freq.get(rl as usize * expert_count + key.expert as usize)
                                })
                                .copied()
                                .unwrap_or(1)
                        };
                        let mut res_gpu_slots: Vec<u32> =
                            Vec::with_capacity(active_keys.len());
                        let mut res_gpu_weights: Vec<f32> =
                            Vec::with_capacity(active_keys.len());
                        let mut res_gpu_precisions: Vec<SlotPrecision> =
                            Vec::with_capacity(active_keys.len());
                        let mut res_cpu_entries: Vec<ExpertInput> =
                            Vec::with_capacity(active_keys.len());

                        for (idx, &key) in active_keys.iter().enumerate() {
                            if active_is_miss[idx] {
                                continue;
                            }
                            let w = active_weights[idx];
                            let freq = freq_of(key);
                            let precision = cached_slot_precision(&self.oxf, &self.slot_precisions, key, &geom)?;
                            if let Some(slot) = vram.get_slot(&key) {
                                vram.set_hits(&key, freq);
                                res_gpu_slots.push(slot);
                                res_gpu_weights.push(w);
                                res_gpu_precisions.push(precision);
                            } else {
                                if let Some(slice) = self.cache.peek_slice(&key) {
                                    let promote =
                                        match vram.min_unprotected_hits_for(slice.len(), &active_keys) {
                                            None => true,
                                            Some(min_vram_hits) => {
                                                freq > min_vram_hits.saturating_add(1)
                                            }
                                        };
                                    // `oxide_cuda_moe_upload_slot` reuses CUDA's
                                    // `h_stage` buffers, so only promote RAM hits
                                    // when no vram_staged transfer is in flight.
                                    if vram_staged.is_empty()
                                        && promote
                                        && slice.len() <= vram.slot_bytes()
                                    {
                                        let up_t0 = Instant::now();
                                        let slot = vram.upload_expert_with_precision(
                                            key,
                                            slice,
                                            precision,
                                            &active_keys,
                                            freq,
                                        )?;
                                        self.vram_upload_time += up_t0.elapsed();
                                        self.cache.remove_and_recycle(&key);
                                        res_gpu_slots.push(slot);
                                        res_gpu_weights.push(w);
                                        res_gpu_precisions.push(precision);
                                    } else {
                                        res_cpu_entries.push(ExpertInput {
                                            addr: slice.as_ptr() as usize,
                                            len: slice.len(),
                                            weight: w,
                                            precision,
                                        });
                                    }
                                } else if let Some((_, buf, payload_len)) =
                                    uncached_fallback.iter().find(|(k, _, _)| *k == key)
                                {
                                    res_cpu_entries.push(ExpertInput {
                                        addr: buf.as_slice().as_ptr() as usize,
                                        len: *payload_len,
                                        weight: w,
                                        precision,
                                    });
                                }
                            }
                        }

                        if !res_gpu_slots.is_empty() {
                            if is_uniform_native {
                                let t0 = Instant::now();
                                vram.launch_async(
                                    &res_gpu_slots,
                                    &res_gpu_weights,
                                    x_tok,
                                    &geom,
                                    gate_len,
                                    up_len,
                                )?;
                                self.gpu_launch_host_time += t0.elapsed();
                            } else {
                                let t0 = Instant::now();
                                vram.launch_mixed_async(
                                    &res_gpu_slots,
                                    &res_gpu_weights,
                                    &res_gpu_precisions,
                                    x_tok,
                                    &geom,
                                )?;
                                self.gpu_launch_host_time += t0.elapsed();
                            }
                            launched_res_gpu = true;
                        }
                        if !res_cpu_entries.is_empty() {
                            let cpu_t0 = Instant::now();
                            self.pool
                                .run(&res_cpu_entries, &geom, x_tok, out_tok)?;
                            self.cpu_compute_time += cpu_t0.elapsed();
                            out_has_data = true;
                        }
                    } else {
                        let mut res_cpu_entries: Vec<ExpertInput> =
                            Vec::with_capacity(active_keys.len());
                        for (idx, &key) in active_keys.iter().enumerate() {
                            if active_is_miss[idx] {
                                continue;
                            }
                            let w = active_weights[idx];
                            let precision = cached_slot_precision(&self.oxf, &self.slot_precisions, key, &geom)?;
                            if let Some(slice) = self.cache.peek_slice(&key) {
                                res_cpu_entries.push(ExpertInput {
                                    addr: slice.as_ptr() as usize,
                                    len: slice.len(),
                                    weight: w,
                                    precision,
                                });
                            } else if let Some((_, buf, payload_len)) =
                                uncached_fallback.iter().find(|(k, _, _)| *k == key)
                            {
                                res_cpu_entries.push(ExpertInput {
                                    addr: buf.as_slice().as_ptr() as usize,
                                    len: *payload_len,
                                    weight: w,
                                    precision,
                                });
                            }
                        }
                        if !res_cpu_entries.is_empty() {
                            let cpu_t0 = Instant::now();
                            self.pool
                                .run(&res_cpu_entries, &geom, x_tok, out_tok)?;
                            self.cpu_compute_time += cpu_t0.elapsed();
                            out_has_data = true;
                        }
                    }
                    self.compute_time += comp1_t0.elapsed();
                    Ok((launched_res_gpu, out_has_data))
                })();
                let (launched_res_gpu, mut out_has_data) = match phase1 {
                    Ok(result) => result,
                    Err(err) => {
                        let _ = self.reader.wait_direct_reads(submitted);
                        if let Some(ref mut vram) = self.vram {
                            for (_, stage_idx, _, _, _, _, _) in &vram_staged {
                                vram.release_stage(*stage_idx);
                            }
                        }
                        return Err(err);
                    }
                };

                // (c) Reap NVMe misses (overlaps with Phase 1 GPU if still running).
                let wait_t0 = Instant::now();
                let bytes = match self.reader.wait_direct_reads(submitted) {
                    Ok(b) => b,
                    Err(err) => {
                        if let Some(ref mut vram) = self.vram {
                            for (_, stage_idx, _, _, _, _, _) in &vram_staged {
                                vram.release_stage(*stage_idx);
                            }
                        }
                        return Err(err);
                    }
                };
                let wait_elapsed = wait_t0.elapsed();
                let service_elapsed = io_submit_t0.elapsed();
                self.io_time += wait_elapsed;
                self.io_service_time += service_elapsed;
                self.io_overlap_time += service_elapsed.saturating_sub(wait_elapsed);
                self.bytes_read += bytes;
                self.sqes += submitted as u64;

                // (d) Finish Phase 1 GPU, commit misses, and launch prefetch.
                let comp2_t0 = Instant::now();
                if launched_res_gpu {
                    let finish_t0 = Instant::now();
                    let finish_res = self.vram.as_mut().unwrap().finish(out_tok, out_has_data);
                    self.gpu_finish_wait_time += finish_t0.elapsed();
                    if let Err(err) = finish_res {
                        if let Some(ref mut vram) = self.vram {
                            for (_, stage_idx, _, _, _, _, _) in &vram_staged {
                                vram.release_stage(*stage_idx);
                            }
                        }
                        return Err(err);
                    }
                    out_has_data = true;
                }

                for (key, stage_idx, stage_ptr, payload_len, _file_offset, read_len, freq) in
                    &vram_staged
                {
                    let mut committed = false;
                    if let Some(ref mut vram) = self.vram {
                        let precision = cached_slot_precision(&self.oxf, &self.slot_precisions, *key, &geom)?;
                        let up_t0 = Instant::now();
                        let res = vram.commit_stage_upload_with_precision(
                            *key,
                            *stage_idx,
                            *payload_len,
                            precision,
                            &active_keys,
                            *freq,
                        );
                        self.vram_upload_time += up_t0.elapsed();
                        committed = res.is_ok();
                    }
                    if !committed {
                        // Fallback: keep the read bytes in host cache if VRAM commit failed.
                        let mut buf = self.cache.checkout_slot(*read_len)?;
                        unsafe {
                            std::ptr::copy_nonoverlapping(*stage_ptr, buf.as_mut_ptr(), *read_len);
                        }
                        if let Some(ref mut vram) = self.vram {
                            vram.release_stage(*stage_idx);
                        }
                        self.vram_stage_fallbacks += 1;
                        let handed_back = if *payload_len <= self.cache_bytes {
                            self.cache.insert_aligned_protecting(
                                *key,
                                buf,
                                *payload_len,
                                &active_keys,
                            )
                        } else {
                            Some(buf)
                        };
                        if let Some(handed_back) = handed_back {
                            uncached_fallback.push((*key, handed_back, *payload_len));
                        }
                    }
                }

                for (key, buf, payload_len, _, _) in staged {
                    let handed_back = if payload_len <= self.cache_bytes {
                        self.cache
                            .insert_aligned_protecting(key, buf, payload_len, &active_keys)
                    } else {
                        Some(buf)
                    };
                    if let Some(handed_back) = handed_back {
                        uncached_fallback.push((key, handed_back, payload_len));
                    }
                }

                // (e) Phase 2 Compute: missed experts, accumulating into `out_tok`.
                // When Phase 2 launches GPU, overlap next-layer INT8 router prediction
                // + io_uring prefetch submission with the running GPU kernel; when
                // Phase 2 is CPU-only, start next-layer NVMe prefetch before CPU work.
                if self.vram.is_some() {
                    let (gate_len, up_len, _) = expected_expert_lengths(&geom)?;
                    let mut miss_cpu_entries: Vec<ExpertInput> =
                        Vec::with_capacity(active_keys.len());
                    let launched_miss_gpu = {
                        let first_layer = self.oxf.header.first_layer;
                        let expert_count = self.oxf.header.expert_count as usize;
                        let expert_freq = &self.expert_freq;
                        let freq_of = |key: ExpertKey| -> u16 {
                            key.layer
                                .checked_sub(first_layer)
                                .and_then(|rl| {
                                    expert_freq.get(rl as usize * expert_count + key.expert as usize)
                                })
                                .copied()
                                .unwrap_or(1)
                        };
                        let vram = self.vram.as_mut().unwrap();
                        let mut miss_gpu_slots: Vec<u32> =
                            Vec::with_capacity(active_keys.len());
                        let mut miss_gpu_weights: Vec<f32> =
                            Vec::with_capacity(active_keys.len());
                        let mut miss_gpu_precisions: Vec<SlotPrecision> =
                            Vec::with_capacity(active_keys.len());

                        for (idx, &key) in active_keys.iter().enumerate() {
                            if !active_is_miss[idx] {
                                continue;
                            }
                            let w = active_weights[idx];
                            let freq = freq_of(key);
                            let precision =
                                cached_slot_precision(&self.oxf, &self.slot_precisions, key, &geom)?;
                            if let Some(slot) = vram.get_slot(&key) {
                                vram.set_hits(&key, freq);
                                miss_gpu_slots.push(slot);
                                miss_gpu_weights.push(w);
                                miss_gpu_precisions.push(precision);
                            } else if let Some(slice) = self.cache.peek_slice(&key) {
                                let promote =
                                    match vram.min_unprotected_hits_for(slice.len(), &active_keys) {
                                        None => true,
                                        Some(min_vram_hits) => {
                                            freq > min_vram_hits.saturating_add(1)
                                        }
                                    };
                                if promote && slice.len() <= vram.slot_bytes() {
                                    let up_t0 = Instant::now();
                                    let slot = vram.upload_expert_with_precision(
                                        key,
                                        slice,
                                        precision,
                                        &active_keys,
                                        freq,
                                    )?;
                                    self.vram_upload_time += up_t0.elapsed();
                                    self.cache.remove_and_recycle(&key);
                                    miss_gpu_slots.push(slot);
                                    miss_gpu_weights.push(w);
                                    miss_gpu_precisions.push(precision);
                                } else {
                                    miss_cpu_entries.push(ExpertInput {
                                        addr: slice.as_ptr() as usize,
                                        len: slice.len(),
                                        weight: w,
                                        precision,
                                    });
                                }
                            } else if let Some((_, buf, payload_len)) =
                                uncached_fallback.iter().find(|(k, _, _)| *k == key)
                            {
                                miss_cpu_entries.push(ExpertInput {
                                    addr: buf.as_slice().as_ptr() as usize,
                                    len: *payload_len,
                                    weight: w,
                                    precision,
                                });
                            }
                        }

                        let launched = !miss_gpu_slots.is_empty();
                        if launched {
                            if is_uniform_native {
                                let t0 = Instant::now();
                                vram.launch_async(
                                    &miss_gpu_slots,
                                    &miss_gpu_weights,
                                    x_tok,
                                    &geom,
                                    gate_len,
                                    up_len,
                                )?;
                                self.gpu_launch_host_time += t0.elapsed();
                            } else {
                                let t0 = Instant::now();
                                vram.launch_mixed_async(
                                    &miss_gpu_slots,
                                    &miss_gpu_weights,
                                    &miss_gpu_precisions,
                                    x_tok,
                                    &geom,
                                )?;
                                self.gpu_launch_host_time += t0.elapsed();
                            }
                        }
                        launched
                    };
                    if n_tokens == 1 {
                        self.record_last_layer_and_prefetch(
                            layer,
                            &active_keys,
                            &active_weights,
                            x_tok,
                        )?;
                    }
                    if !miss_cpu_entries.is_empty() {
                        let cpu_t0 = Instant::now();
                        self.pool
                            .run(&miss_cpu_entries, &geom, x_tok, out_tok)?;
                        self.cpu_compute_time += cpu_t0.elapsed();
                        out_has_data = true;
                    }
                    if launched_miss_gpu {
                        let t0 = Instant::now();
                        self.vram.as_mut().unwrap().finish(out_tok, out_has_data)?;
                        self.gpu_finish_wait_time += t0.elapsed();
                    }
                } else {
                    if n_tokens == 1 {
                        self.record_last_layer_and_prefetch(
                            layer,
                            &active_keys,
                            &active_weights,
                            x_tok,
                        )?;
                    }
                    let mut miss_cpu_entries: Vec<ExpertInput> =
                        Vec::with_capacity(active_keys.len());
                    for (idx, &key) in active_keys.iter().enumerate() {
                        if !active_is_miss[idx] {
                            continue;
                        }
                        let w = active_weights[idx];
                        let precision = cached_slot_precision(&self.oxf, &self.slot_precisions, key, &geom)?;
                        if let Some(slice) = self.cache.peek_slice(&key) {
                            miss_cpu_entries.push(ExpertInput {
                                addr: slice.as_ptr() as usize,
                                len: slice.len(),
                                weight: w,
                                precision,
                            });
                        } else if let Some((_, buf, payload_len)) =
                            uncached_fallback.iter().find(|(k, _, _)| *k == key)
                        {
                            miss_cpu_entries.push(ExpertInput {
                                addr: buf.as_slice().as_ptr() as usize,
                                len: *payload_len,
                                weight: w,
                                precision,
                            });
                        }
                    }
                    if !miss_cpu_entries.is_empty() {
                        let cpu_t0 = Instant::now();
                        self.pool
                            .run(&miss_cpu_entries, &geom, x_tok, out_tok)?;
                        self.cpu_compute_time += cpu_t0.elapsed();
                    }
                }
                self.compute_time += comp2_t0.elapsed();
            } else {
                // Existing synchronous I/O + compute path.
                if !vram_staged.is_empty() || !staged.is_empty() {
                    let io_t0 = Instant::now();
                    let mut targets: Vec<DirectReadTarget> =
                        Vec::with_capacity(vram_staged.len() + staged.len());
                    for (_, stage_idx, stage_ptr, _, file_offset, read_len, _) in &vram_staged {
                        targets.push(DirectReadTarget {
                            file_offset: *file_offset,
                            read_len: *read_len,
                            buf_ptr: *stage_ptr,
                            fixed_buf_index: Some(*stage_idx as u16),
                        });
                    }
                    for (_, buf, _, file_offset, read_len) in staged.iter_mut() {
                        targets.push(DirectReadTarget {
                            file_offset: *file_offset,
                            read_len: *read_len,
                            buf_ptr: buf.as_mut_ptr(),
                            fixed_buf_index: None,
                        });
                    }

                    self.record_miss_coalescing(&targets);
                    let mut offset = 0usize;
                    let mut io_err: Option<anyhow::Error> = None;
                    while offset < targets.len() {
                        let end = (offset + RING_DEPTH as usize).min(targets.len());
                        let submitted = match self.reader.submit_direct_reads(&targets[offset..end]) {
                            Ok(n) => n,
                            Err(err) => {
                                io_err = Some(err);
                                break;
                            }
                        };
                        match self.reader.wait_direct_reads(submitted) {
                            Ok(bytes) => {
                                self.bytes_read += bytes;
                                self.sqes += submitted as u64;
                            }
                            Err(err) => {
                                io_err = Some(err);
                                break;
                            }
                        }
                        offset = end;
                    }
                    let io_elapsed = io_t0.elapsed();
                    self.io_time += io_elapsed;
                    self.io_service_time += io_elapsed;
                    if let Some(err) = io_err {
                        if let Some(ref mut vram) = self.vram {
                            for (_, stage_idx, _, _, _, _, _) in &vram_staged {
                                vram.release_stage(*stage_idx);
                            }
                        }
                        return Err(err);
                    }

                    for (key, stage_idx, stage_ptr, payload_len, _file_offset, read_len, freq) in
                        &vram_staged
                    {
                        let mut committed = false;
                        if let Some(ref mut vram) = self.vram {
                            let precision = cached_slot_precision(&self.oxf, &self.slot_precisions, *key, &geom)?;
                            let up_t0 = Instant::now();
                            let res = vram.commit_stage_upload_with_precision(
                                *key,
                                *stage_idx,
                                *payload_len,
                                precision,
                                &active_keys,
                                *freq,
                            );
                            self.vram_upload_time += up_t0.elapsed();
                            committed = res.is_ok();
                        }
                        if !committed {
                            // Fallback: keep the read bytes in host cache if VRAM commit failed.
                            let mut buf = self.cache.checkout_slot(*read_len)?;
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    *stage_ptr,
                                    buf.as_mut_ptr(),
                                    *read_len,
                                );
                            }
                            if let Some(ref mut vram) = self.vram {
                                vram.release_stage(*stage_idx);
                            }
                            self.vram_stage_fallbacks += 1;
                            if *payload_len <= self.cache_bytes {
                                self.cache.insert_aligned_protecting(
                                    *key,
                                    buf,
                                    *payload_len,
                                    &active_keys,
                                );
                            } else {
                                uncached_fallback.push((*key, buf, *payload_len));
                            }
                        }
                    }

                    for (key, buf, payload_len, _, _) in staged {
                        if payload_len <= self.cache_bytes {
                            self.cache
                                .insert_aligned_protecting(key, buf, payload_len, &active_keys);
                        } else {
                            uncached_fallback.push((key, buf, payload_len));
                        }
                    }
                }

                let comp_t0 = Instant::now();
                if self.vram.is_some() {
                    // Split-Brain Heterogeneous GPU+CPU Execution:
                    // 1. VRAM-resident experts (and hot experts promoted when VRAM has free slots
                    //    or ram_hits >= 2) run asynchronously on the RTX 4050 CUDA kernel.
                    // 2. While the GPU executes, run cold/1-hit RAM experts on the AVX2 CPU pool
                    //    AND overlap next-layer INT8 router prediction + io_uring prefetch!
                    let (gate_len, up_len, _) = expected_expert_lengths(&geom)?;
                    let mut cpu_entries: Vec<ExpertInput> = Vec::with_capacity(active_keys.len());
                    let launched_gpu = {
                        let first_layer = self.oxf.header.first_layer;
                        let expert_count = self.oxf.header.expert_count as usize;
                        let expert_freq = &self.expert_freq;
                        let freq_of = |key: ExpertKey| -> u16 {
                            key.layer
                                .checked_sub(first_layer)
                                .and_then(|rl| {
                                    expert_freq
                                        .get(rl as usize * expert_count + key.expert as usize)
                                })
                                .copied()
                                .unwrap_or(1)
                        };
                        let vram = self.vram.as_mut().unwrap();
                        let mut gpu_slots: Vec<u32> = Vec::with_capacity(active_keys.len());
                        let mut gpu_weights: Vec<f32> = Vec::with_capacity(active_keys.len());
                        let mut gpu_precisions: Vec<SlotPrecision> =
                            Vec::with_capacity(active_keys.len());

                        for (idx, &key) in active_keys.iter().enumerate() {
                            let w = active_weights[idx];
                            let freq = freq_of(key);
                            let precision = cached_slot_precision(
                                &self.oxf,
                                &self.slot_precisions,
                                key,
                                &geom,
                            )?;
                            if let Some(slot) = vram.get_slot(&key) {
                                vram.set_hits(&key, freq);
                                gpu_slots.push(slot);
                                gpu_weights.push(w);
                                gpu_precisions.push(precision);
                            } else if let Some(slice) = self.cache.peek_slice(&key) {
                                let promote =
                                    match vram.min_unprotected_hits_for(slice.len(), &active_keys) {
                                        None => true,
                                        Some(min_vram_hits) => {
                                            freq > min_vram_hits.saturating_add(1)
                                        }
                                    };
                                if promote && slice.len() <= vram.slot_bytes() {
                                    let up_t0 = Instant::now();
                                    let slot = vram.upload_expert_with_precision(
                                        key,
                                        slice,
                                        precision,
                                        &active_keys,
                                        freq,
                                    )?;
                                    self.vram_upload_time += up_t0.elapsed();
                                    self.cache.remove_and_recycle(&key);
                                    gpu_slots.push(slot);
                                    gpu_weights.push(w);
                                    gpu_precisions.push(precision);
                                } else {
                                    cpu_entries.push(ExpertInput {
                                        addr: slice.as_ptr() as usize,
                                        len: slice.len(),
                                        weight: w,
                                        precision,
                                    });
                                }
                            } else if let Some((_, buf, payload_len)) =
                                uncached_fallback.iter().find(|(k, _, _)| *k == key)
                            {
                                cpu_entries.push(ExpertInput {
                                    addr: buf.as_slice().as_ptr() as usize,
                                    len: *payload_len,
                                    weight: w,
                                    precision,
                                });
                            }
                        }

                        let launched = !gpu_slots.is_empty();
                        if launched {
                            if is_uniform_native {
                                let t0 = Instant::now();
                                vram.launch_async(
                                    &gpu_slots,
                                    &gpu_weights,
                                    x_tok,
                                    &geom,
                                    gate_len,
                                    up_len,
                                )?;
                                self.gpu_launch_host_time += t0.elapsed();
                            } else {
                                let t0 = Instant::now();
                                vram.launch_mixed_async(
                                    &gpu_slots,
                                    &gpu_weights,
                                    &gpu_precisions,
                                    x_tok,
                                    &geom,
                                )?;
                                self.gpu_launch_host_time += t0.elapsed();
                            }
                        }
                        launched
                    };
                    // Launch next-layer INT8 router prediction + io_uring prefetch
                    // immediately after launching GPU and BEFORE CPU pool execution so
                    // prediction overlaps with the running GPU kernel AND next-layer NVMe
                    // DMA overlaps with BOTH GPU and CPU compute!
                    if n_tokens == 1 {
                        self.record_last_layer_and_prefetch(
                            layer,
                            &active_keys,
                            &active_weights,
                            x_tok,
                        )?;
                    }
                    // ...while GPU computes VRAM experts and NVMe fetches layer L+1,
                    // run CPU experts in parallel!
                    if !cpu_entries.is_empty() {
                        let cpu_t0 = Instant::now();
                        self.pool.run(&cpu_entries, &geom, x_tok, out_tok)?;
                        self.cpu_compute_time += cpu_t0.elapsed();
                    }
                    if launched_gpu {
                        let t0 = Instant::now();
                        self.vram
                            .as_mut()
                            .unwrap()
                            .finish(out_tok, !cpu_entries.is_empty())?;
                        self.gpu_finish_wait_time += t0.elapsed();
                    }
                } else {
                    if n_tokens == 1 {
                        self.record_last_layer_and_prefetch(
                            layer,
                            &active_keys,
                            &active_weights,
                            x_tok,
                        )?;
                    }
                    let mut entries: Vec<ExpertInput> = Vec::with_capacity(active_keys.len());
                    for (idx, &key) in active_keys.iter().enumerate() {
                        let w = active_weights[idx];
                        let precision = cached_slot_precision(&self.oxf, &self.slot_precisions, key, &geom)?;
                        if let Some(slice) = self.cache.peek_slice(&key) {
                            entries.push(ExpertInput {
                                addr: slice.as_ptr() as usize,
                                len: slice.len(),
                                weight: w,
                                precision,
                            });
                        } else if let Some((_, buf, payload_len)) =
                            uncached_fallback.iter().find(|(k, _, _)| *k == key)
                        {
                            entries.push(ExpertInput {
                                addr: buf.as_slice().as_ptr() as usize,
                                len: *payload_len,
                                weight: w,
                                precision,
                            });
                        }
                    }
                    let cpu_t0 = Instant::now();
                    self.pool.run(&entries, &geom, x_tok, out_tok)?;
                    self.cpu_compute_time += cpu_t0.elapsed();
                }
                self.compute_time += comp_t0.elapsed();
            }

            for (_, buf, _) in uncached_fallback {
                self.cache.recycle(buf);
            }
        }
        Ok((nudge_changed, nudge_total))
    }

    /// GPU-direct MoE forward pass invoked on `ik_llama.cpp`'s CUDA stream via
    /// `llama_external_moe_cuda_fn`. Keeps `x_dev` and `dst_dev` resident in VRAM
    /// throughout decode (`n_tokens == 1`), overlaps previous-layer NVMe prefetch
    /// reaping with the GPU's DeltaNet/attention pass, and returns with zero
    /// post-MoE host synchronization so `ik_llama` immediately enqueues the next
    /// CUDA graph. Multi-token batches (`n_tokens > 1`) or VRAM-disabled fallback
    /// transparently bridge through `forward_layer_inner`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_cuda_direct(
        &mut self,
        layer: u32,
        x_dev: *const f32,
        ids_dev: *const i32,
        probs_dev: *const f32,
        dst_dev: *mut f32,
        stream: *mut std::ffi::c_void,
        n_used: usize,
        n_expert: usize,
        n_tokens: usize,
        beta: f32,
    ) -> Result<(u64, u64)> {
        let fl_t0 = Instant::now();
        let res = self.forward_layer_cuda_direct_inner(
            layer, x_dev, ids_dev, probs_dev, dst_dev, stream, n_used, n_expert, n_tokens, beta,
        );
        self.forward_layer_time += fl_t0.elapsed();
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer_cuda_direct_inner(
        &mut self,
        layer: u32,
        x_dev: *const f32,
        ids_dev: *const i32,
        probs_dev: *const f32,
        dst_dev: *mut f32,
        stream: *mut std::ffi::c_void,
        n_used: usize,
        n_expert: usize,
        n_tokens: usize,
        beta: f32,
    ) -> Result<(u64, u64)> {
        let geom = *self
            .geoms
            .get(&layer)
            .ok_or_else(|| anyhow!("layer {layer} not present in .oxf file"))?;
        let h = geom.hidden_dim;

        // Multi-token prefill/spec-verify or VRAM-disabled fallback: sync D2H ->
        // batched/CPU forward_layer_inner -> sync H2D on ik_llama's stream.
        if n_tokens != 1 || self.vram.is_none() {
            let mut x_host = vec![0.0f32; h * n_tokens];
            let mut ids_host = vec![0i32; n_used * n_tokens];
            let mut probs_host = vec![0.0f32; n_expert * n_tokens];
            let mut out_host = vec![0.0f32; h * n_tokens];
            crate::cuda_moe::cuda_d2h_sync(stream, x_dev, &mut x_host)?;
            crate::cuda_moe::cuda_d2h_sync(stream, ids_dev, &mut ids_host)?;
            crate::cuda_moe::cuda_d2h_sync(stream, probs_dev, &mut probs_host)?;
            let res = self.forward_layer_inner(
                layer,
                &x_host,
                &ids_host,
                &probs_host,
                &mut out_host,
                n_used,
                n_expert,
                n_tokens,
                beta,
            )?;
            crate::cuda_moe::cuda_h2d_sync(stream, &out_host, dst_dev)?;
            return Ok(res);
        }

        // 1. Enqueue tiny async D2H of routing inputs (x, ids, probs ~10 KB) onto
        //    ik_llama's stream, then overlap reaping the prior layer's NVMe prefetch
        //    while the GPU finishes prior MoE + DeltaNet/attention + D2H.
        let (hx_ptr, hids_ptr, hprobs_ptr) = self.vram.as_mut().unwrap().begin_d2h_inputs(
            stream, x_dev, ids_dev, probs_dev, h, n_used, n_expert,
        )?;
        self.reap_inflight_prefetch(&[])?;
        let d2h_t0 = Instant::now();
        self.vram.as_mut().unwrap().wait_d2h_inputs()?;
        self.d2h_wait_time += d2h_t0.elapsed();

        self.calls += 1;
        self.tokens_processed += 1;

        // SAFETY: `wait_d2h_inputs` synchronized `d2h_done`; these pinned host buffers
        // are owned by `self.vram` and are not written again until the next `begin_d2h_inputs`.
        let x_tok = unsafe { std::slice::from_raw_parts(hx_ptr, h) };
        let orig_ids = unsafe { std::slice::from_raw_parts(hids_ptr, n_used) };
        let probs_tok = unsafe { std::slice::from_raw_parts(hprobs_ptr, n_expert) };

        let mut nudge_changed = 0u64;
        let mut nudge_total = 0u64;
        let mut selected_ids: Vec<i32> = Vec::with_capacity(n_used);
        let mut norm_weights: Vec<f32> = Vec::with_capacity(n_used);

        let eff_beta = Self::effective_beta(probs_tok, orig_ids, beta, self.beta_rel);
        if eff_beta > 0.0 {
            nudge_changed += self.nudge_and_select_into(
                layer,
                probs_tok,
                eff_beta,
                n_expert,
                n_used,
                orig_ids,
                &mut selected_ids,
            );
            nudge_total += n_used as u64;
        } else {
            selected_ids.extend_from_slice(orig_ids);
        }

        let mut w_sum = 0.0f32;
        for &id in &selected_ids {
            let p = if id >= 0 && (id as usize) < n_expert {
                probs_tok[id as usize]
            } else {
                0.0
            };
            norm_weights.push(p);
            w_sum += p;
        }
        if w_sum > 1e-8 {
            let inv = 1.0 / w_sum;
            for w in &mut norm_weights {
                *w *= inv;
            }
        }
        for (&id, &w) in selected_ids.iter().zip(norm_weights.iter()) {
            if id >= 0 {
                self.record_freq(
                    ExpertKey {
                        layer,
                        expert: id as u32,
                    },
                    w,
                );
            }
        }
        self.maybe_age_freq();

        let ids_tok = selected_ids.as_slice();
        let w_tok = norm_weights.as_slice();

        let mut active_keys: Vec<ExpertKey> = Vec::with_capacity(n_used);
        let mut active_weights: Vec<f32> = Vec::with_capacity(n_used);
        let mut active_is_miss: Vec<bool> = Vec::with_capacity(n_used);
        let mut staged: Vec<(ExpertKey, AlignedBuf, usize, u64, usize)> = Vec::new();
        let mut uncached_fallback: Vec<(ExpertKey, AlignedBuf, usize)> = Vec::new();
        let mut vram_staged: Vec<(ExpertKey, usize, *mut u8, usize, u64, usize, u16)> = Vec::new();
        let mut used_vram_stages = [false; 2];

        let mut best_idx = 0usize;
        for (i, &w) in w_tok.iter().enumerate() {
            if w > w_tok[best_idx] {
                best_idx = i;
            }
        }

        let mut dropped_any = false;
        for (k_idx, &raw_id) in ids_tok.iter().enumerate() {
            if raw_id < 0 {
                continue;
            }
            self.total_routed_slots += 1;
            let key = ExpertKey {
                layer,
                expert: raw_id as u32,
            };
            let w = w_tok[k_idx];
            if self.vram.as_ref().unwrap().contains(&key) {
                active_keys.push(key);
                active_weights.push(w);
                active_is_miss.push(false);
                continue;
            }
            if self.cache.get_slice(&key).is_some() {
                active_keys.push(key);
                active_weights.push(w);
                active_is_miss.push(false);
                continue;
            }
            if self.drop_miss_weight > 0.0 && k_idx != best_idx && w < self.drop_miss_weight {
                self.dropped_tail_misses += 1;
                dropped_any = true;
                continue;
            }
            active_keys.push(key);
            active_weights.push(w);
            active_is_miss.push(true);
            if staged.iter().any(|(k, _, _, _, _)| *k == key)
                || vram_staged.iter().any(|(k, _, _, _, _, _, _)| *k == key)
            {
                continue;
            }
            let slot = self
                .oxf
                .slot(layer, key.expert)
                .ok_or_else(|| anyhow!("missing .oxf slot ({layer}, {})", key.expert))?;
            let payload_len =
                (slot.gate_len as usize) + (slot.up_len as usize) + (slot.down_len as usize);
            let read_len = slot.padded_len as usize;

            if self.fixed_io_active && vram_staged.len() < 2 {
                let freq = self
                    .freq_index(key)
                    .map(|idx| self.expert_freq[idx])
                    .unwrap_or(1);
                let vram = self.vram.as_mut().unwrap();
                let promote = match vram.min_unprotected_hits_for(payload_len, &active_keys) {
                    None => true,
                    Some(min_vram_hits) => freq > min_vram_hits.saturating_add(1),
                };
                if promote && read_len <= vram.stage_bytes() && payload_len <= vram.slot_bytes() {
                    let acq_t0 = Instant::now();
                    let acquired = vram.acquire_stage();
                    self.stage_acquire_wait_time += acq_t0.elapsed();
                    if let Ok((stage_idx, stage_ptr, stage_cap)) = acquired {
                        if read_len <= stage_cap && !used_vram_stages[stage_idx] {
                            used_vram_stages[stage_idx] = true;
                            vram_staged.push((
                                key,
                                stage_idx,
                                stage_ptr,
                                payload_len,
                                slot.offset,
                                read_len,
                                freq,
                            ));
                            continue;
                        } else {
                            vram.release_stage(stage_idx);
                        }
                    }
                }
            }

            let buf = self.cache.checkout_slot(read_len)?;
            staged.push((key, buf, payload_len, slot.offset, read_len));
        }

        if dropped_any {
            let w_sum: f32 = active_weights.iter().sum();
            if w_sum > 1e-8 {
                let inv = 1.0 / w_sum;
                for w in &mut active_weights {
                    *w *= inv;
                }
            }
        }

        self.record_prefetch_outcome(layer, &active_keys);

        if let Some(ref mut trace) = self.routing_trace {
            let ids: Vec<u16> = active_keys.iter().map(|key| key.expert as u16).collect();
            trace.entry(layer).or_default().push(ids);
        }

        let has_misses = !vram_staged.is_empty() || !staged.is_empty();
        let has_resident = active_is_miss.iter().any(|&m| !m);
        let can_overlap = has_misses
            && has_resident
            && (vram_staged.len() + staged.len()) <= RING_DEPTH as usize;

        if can_overlap {
            // (a) Submit NVMe reads asynchronously without waiting yet.
            let io_submit_t0 = Instant::now();
            let mut targets: Vec<DirectReadTarget> =
                Vec::with_capacity(vram_staged.len() + staged.len());
            for (_, stage_idx, stage_ptr, _, file_offset, read_len, _) in &vram_staged {
                targets.push(DirectReadTarget {
                    file_offset: *file_offset,
                    read_len: *read_len,
                    buf_ptr: *stage_ptr,
                    fixed_buf_index: Some(*stage_idx as u16),
                });
            }
            for (_, buf, _, file_offset, read_len) in staged.iter_mut() {
                targets.push(DirectReadTarget {
                    file_offset: *file_offset,
                    read_len: *read_len,
                    buf_ptr: buf.as_mut_ptr(),
                    fixed_buf_index: None,
                });
            }
            self.record_miss_coalescing(&targets);
            let submitted = match self.reader.submit_direct_reads(&targets) {
                Ok(n) => n,
                Err(err) => {
                    let vram = self.vram.as_mut().unwrap();
                    for (_, stage_idx, _, _, _, _, _) in &vram_staged {
                        vram.release_stage(*stage_idx);
                    }
                    return Err(err);
                }
            };

            // (b) Phase 1 Compute: resident experts directly on ik_stream + CPU pool.
            // Every `?` must reap `submitted` reads before returning.
            let phase1 = (|| -> Result<(bool, Option<*mut f32>)> {
                let comp1_t0 = Instant::now();
                let first_layer = self.oxf.header.first_layer;
                let expert_count = self.oxf.header.expert_count as usize;
                let expert_freq = &self.expert_freq;
                let freq_of = |key: ExpertKey| -> u16 {
                    key.layer
                        .checked_sub(first_layer)
                        .and_then(|rl| {
                            expert_freq.get(rl as usize * expert_count + key.expert as usize)
                        })
                        .copied()
                        .unwrap_or(1)
                };
                let mut res_gpu_slots: Vec<u32> = Vec::with_capacity(active_keys.len());
                let mut res_gpu_weights: Vec<f32> = Vec::with_capacity(active_keys.len());
                let mut res_gpu_precisions: Vec<SlotPrecision> =
                    Vec::with_capacity(active_keys.len());
                let mut res_cpu_entries: Vec<ExpertInput> = Vec::with_capacity(active_keys.len());

                let vram = self.vram.as_mut().unwrap();
                for (idx, &key) in active_keys.iter().enumerate() {
                    if active_is_miss[idx] {
                        continue;
                    }
                    let w = active_weights[idx];
                    let freq = freq_of(key);
                    let precision =
                        cached_slot_precision(&self.oxf, &self.slot_precisions, key, &geom)?;
                    if let Some(slot) = vram.get_slot(&key) {
                        vram.set_hits(&key, freq);
                        res_gpu_slots.push(slot);
                        res_gpu_weights.push(w);
                        res_gpu_precisions.push(precision);
                    } else if let Some(slice) = self.cache.peek_slice(&key) {
                        let promote =
                            match vram.min_unprotected_hits_for(slice.len(), &active_keys) {
                                None => true,
                                Some(min_vram_hits) => freq > min_vram_hits.saturating_add(1),
                            };
                        if vram_staged.is_empty() && promote && slice.len() <= vram.slot_bytes() {
                            let up_t0 = Instant::now();
                            let slot = vram.upload_expert_with_precision(
                                key,
                                slice,
                                precision,
                                &active_keys,
                                freq,
                            )?;
                            self.vram_upload_time += up_t0.elapsed();
                            self.cache.remove_and_recycle(&key);
                            res_gpu_slots.push(slot);
                            res_gpu_weights.push(w);
                            res_gpu_precisions.push(precision);
                        } else {
                            res_cpu_entries.push(ExpertInput {
                                addr: slice.as_ptr() as usize,
                                len: slice.len(),
                                weight: w,
                                precision,
                            });
                        }
                    }
                }

                let mut launched_res_gpu = false;
                if !res_gpu_slots.is_empty() {
                    let t0 = Instant::now();
                    vram.launch_direct_mixed_async(
                        stream,
                        x_dev,
                        dst_dev,
                        false,
                        &res_gpu_slots,
                        &res_gpu_weights,
                        &res_gpu_precisions,
                        &geom,
                    )?;
                    self.gpu_launch_host_time += t0.elapsed();
                    launched_res_gpu = true;
                }

                let mut cpu_out_ptr: Option<*mut f32> = None;
                if !res_cpu_entries.is_empty() {
                    let ptr = vram.acquire_cpu_out(h)?;
                    let cpu_out = unsafe { std::slice::from_raw_parts_mut(ptr, h) };
                    cpu_out.fill(0.0);
                    let cpu_t0 = Instant::now();
                    self.pool.run(&res_cpu_entries, &geom, x_tok, cpu_out)?;
                    self.cpu_compute_time += cpu_t0.elapsed();
                    cpu_out_ptr = Some(ptr);
                }

                self.compute_time += comp1_t0.elapsed();
                Ok((launched_res_gpu, cpu_out_ptr))
            })();

            let (launched_res_gpu, mut cpu_out_ptr) = match phase1 {
                Ok(result) => result,
                Err(err) => {
                    let _ = self.reader.wait_direct_reads(submitted);
                    let vram = self.vram.as_mut().unwrap();
                    for (_, stage_idx, _, _, _, _, _) in &vram_staged {
                        vram.release_stage(*stage_idx);
                    }
                    return Err(err);
                }
            };

            // Overlap next-layer INT8 router prediction with the in-flight NVMe miss DMA
            // while worker pool threads are still spinning warm from Phase 1 CPU compute.
            let mut precomputed_next_pred: Option<Vec<u32>> = None;
            if self.inflight_prefetch.is_none() && self.geoms.contains_key(&(layer + 1)) {
                let mut pred = Vec::with_capacity(6);
                if self.predict_next_layer_into(layer + 1, Some(x_tok), &mut pred) {
                    precomputed_next_pred = Some(pred);
                }
            }

            // (c) Reap NVMe misses (overlapped with Phase 1 GPU + CPU + router lookahead!).
            let wait_t0 = Instant::now();
            let bytes = match self.reader.wait_direct_reads(submitted) {
                Ok(b) => b,
                Err(err) => {
                    let vram = self.vram.as_mut().unwrap();
                    for (_, stage_idx, _, _, _, _, _) in &vram_staged {
                        vram.release_stage(*stage_idx);
                    }
                    return Err(err);
                }
            };
            let wait_elapsed = wait_t0.elapsed();
            let service_elapsed = io_submit_t0.elapsed();
            self.io_time += wait_elapsed;
            self.io_service_time += service_elapsed;
            self.io_overlap_time += service_elapsed.saturating_sub(wait_elapsed);
            self.bytes_read += bytes;
            self.sqes += submitted as u64;

            // (d) Commit staged misses without host-syncing Phase 1 GPU:
            //     copy_stream automatically waits on `compute_done` before writing d_slab!
            let comp2_t0 = Instant::now();
            for (key, stage_idx, stage_ptr, payload_len, _file_offset, read_len, freq) in
                &vram_staged
            {
                let precision =
                    cached_slot_precision(&self.oxf, &self.slot_precisions, *key, &geom)?;
                let up_t0 = Instant::now();
                let res = self
                    .vram
                    .as_mut()
                    .unwrap()
                    .commit_stage_upload_with_precision(
                        *key,
                        *stage_idx,
                        *payload_len,
                        precision,
                        &active_keys,
                        *freq,
                    );
                self.vram_upload_time += up_t0.elapsed();
                if res.is_err() {
                    let mut buf = self.cache.checkout_slot(*read_len)?;
                    unsafe {
                        std::ptr::copy_nonoverlapping(*stage_ptr, buf.as_mut_ptr(), *read_len);
                    }
                    self.vram.as_mut().unwrap().release_stage(*stage_idx);
                    self.vram_stage_fallbacks += 1;
                    let handed_back = if *payload_len <= self.cache_bytes {
                        self.cache.insert_aligned_protecting(
                            *key,
                            buf,
                            *payload_len,
                            &active_keys,
                        )
                    } else {
                        Some(buf)
                    };
                    if let Some(handed_back) = handed_back {
                        uncached_fallback.push((*key, handed_back, *payload_len));
                    }
                }
            }

            for (key, buf, payload_len, _, _) in staged {
                let handed_back = if payload_len <= self.cache_bytes {
                    self.cache
                        .insert_aligned_protecting(key, buf, payload_len, &active_keys)
                } else {
                    Some(buf)
                };
                if let Some(handed_back) = handed_back {
                    uncached_fallback.push((key, handed_back, payload_len));
                }
            }

            // (e) Phase 2 Compute: missed experts, accumulating onto `dst_dev` / `cpu_out_ptr`.
            let mut miss_cpu_entries: Vec<ExpertInput> = Vec::with_capacity(active_keys.len());
            let launched_miss_gpu = {
                let first_layer = self.oxf.header.first_layer;
                let expert_count = self.oxf.header.expert_count as usize;
                let expert_freq = &self.expert_freq;
                let freq_of = |key: ExpertKey| -> u16 {
                    key.layer
                        .checked_sub(first_layer)
                        .and_then(|rl| {
                            expert_freq.get(rl as usize * expert_count + key.expert as usize)
                        })
                        .copied()
                        .unwrap_or(1)
                };
                let vram = self.vram.as_mut().unwrap();
                let mut miss_gpu_slots: Vec<u32> = Vec::with_capacity(active_keys.len());
                let mut miss_gpu_weights: Vec<f32> = Vec::with_capacity(active_keys.len());
                let mut miss_gpu_precisions: Vec<SlotPrecision> =
                    Vec::with_capacity(active_keys.len());

                for (idx, &key) in active_keys.iter().enumerate() {
                    if !active_is_miss[idx] {
                        continue;
                    }
                    let w = active_weights[idx];
                    let freq = freq_of(key);
                    let precision =
                        cached_slot_precision(&self.oxf, &self.slot_precisions, key, &geom)?;
                    if let Some(slot) = vram.get_slot(&key) {
                        vram.set_hits(&key, freq);
                        miss_gpu_slots.push(slot);
                        miss_gpu_weights.push(w);
                        miss_gpu_precisions.push(precision);
                    } else if let Some(slice) = self.cache.peek_slice(&key) {
                        let promote =
                            match vram.min_unprotected_hits_for(slice.len(), &active_keys) {
                                None => true,
                                Some(min_vram_hits) => freq > min_vram_hits.saturating_add(1),
                            };
                        if promote && slice.len() <= vram.slot_bytes() {
                            let up_t0 = Instant::now();
                            let slot = vram.upload_expert_with_precision(
                                key,
                                slice,
                                precision,
                                &active_keys,
                                freq,
                            )?;
                            self.vram_upload_time += up_t0.elapsed();
                            self.cache.remove_and_recycle(&key);
                            miss_gpu_slots.push(slot);
                            miss_gpu_weights.push(w);
                            miss_gpu_precisions.push(precision);
                        } else {
                            miss_cpu_entries.push(ExpertInput {
                                addr: slice.as_ptr() as usize,
                                len: slice.len(),
                                weight: w,
                                precision,
                            });
                        }
                    } else if let Some((_, buf, payload_len)) =
                        uncached_fallback.iter().find(|(k, _, _)| *k == key)
                    {
                        miss_cpu_entries.push(ExpertInput {
                            addr: buf.as_slice().as_ptr() as usize,
                            len: *payload_len,
                            weight: w,
                            precision,
                        });
                    }
                }

                let launched = !miss_gpu_slots.is_empty();
                if launched {
                    let t0 = Instant::now();
                    vram.launch_direct_mixed_async(
                        stream,
                        x_dev,
                        dst_dev,
                        launched_res_gpu,
                        &miss_gpu_slots,
                        &miss_gpu_weights,
                        &miss_gpu_precisions,
                        &geom,
                    )?;
                    self.gpu_launch_host_time += t0.elapsed();
                }
                launched
            };

            // Submit next-layer NVMe prefetch (using precomputed router lookahead) while GPU/CPU finish.
            self.record_last_layer_and_prefetch_with_pred(
                layer,
                &active_keys,
                &active_weights,
                Some(x_tok),
                precomputed_next_pred.as_deref(),
            )?;

            if !miss_cpu_entries.is_empty() {
                let ptr = match cpu_out_ptr {
                    Some(p) => p,
                    None => {
                        let p = self.vram.as_mut().unwrap().acquire_cpu_out(h)?;
                        unsafe {
                            std::slice::from_raw_parts_mut(p, h).fill(0.0);
                        }
                        cpu_out_ptr = Some(p);
                        p
                    }
                };
                let cpu_out = unsafe { std::slice::from_raw_parts_mut(ptr, h) };
                let cpu_t0 = Instant::now();
                self.pool.run(&miss_cpu_entries, &geom, x_tok, cpu_out)?;
                self.cpu_compute_time += cpu_t0.elapsed();
            }

            let any_gpu = launched_res_gpu || launched_miss_gpu;
            if cpu_out_ptr.is_some() {
                self.vram
                    .as_mut()
                    .unwrap()
                    .commit_cpu_out(stream, dst_dev, h, any_gpu)?;
            } else if !any_gpu {
                crate::cuda_moe::cuda_zero_dev(stream, dst_dev, h)?;
            }
            self.compute_time += comp2_t0.elapsed();
        } else {
            // Non-overlap path (all-resident, all-miss, or > RING_DEPTH misses).
            if !vram_staged.is_empty() || !staged.is_empty() {
                let io_t0 = Instant::now();
                let mut targets: Vec<DirectReadTarget> =
                    Vec::with_capacity(vram_staged.len() + staged.len());
                for (_, stage_idx, stage_ptr, _, file_offset, read_len, _) in &vram_staged {
                    targets.push(DirectReadTarget {
                        file_offset: *file_offset,
                        read_len: *read_len,
                        buf_ptr: *stage_ptr,
                        fixed_buf_index: Some(*stage_idx as u16),
                    });
                }
                for (_, buf, _, file_offset, read_len) in staged.iter_mut() {
                    targets.push(DirectReadTarget {
                        file_offset: *file_offset,
                        read_len: *read_len,
                        buf_ptr: buf.as_mut_ptr(),
                        fixed_buf_index: None,
                    });
                }
                self.record_miss_coalescing(&targets);
                let mut offset = 0usize;
                let mut io_err: Option<anyhow::Error> = None;
                while offset < targets.len() {
                    let end = (offset + RING_DEPTH as usize).min(targets.len());
                    let submitted = match self.reader.submit_direct_reads(&targets[offset..end]) {
                        Ok(n) => n,
                        Err(err) => {
                            io_err = Some(err);
                            break;
                        }
                    };
                    match self.reader.wait_direct_reads(submitted) {
                        Ok(bytes) => {
                            self.bytes_read += bytes;
                            self.sqes += submitted as u64;
                        }
                        Err(err) => {
                            io_err = Some(err);
                            break;
                        }
                    }
                    offset = end;
                }
                let io_elapsed = io_t0.elapsed();
                self.io_time += io_elapsed;
                self.io_service_time += io_elapsed;
                if let Some(err) = io_err {
                    let vram = self.vram.as_mut().unwrap();
                    for (_, stage_idx, _, _, _, _, _) in &vram_staged {
                        vram.release_stage(*stage_idx);
                    }
                    return Err(err);
                }

                for (key, stage_idx, stage_ptr, payload_len, _file_offset, read_len, freq) in
                    &vram_staged
                {
                    let precision =
                        cached_slot_precision(&self.oxf, &self.slot_precisions, *key, &geom)?;
                    let up_t0 = Instant::now();
                    let res = self
                        .vram
                        .as_mut()
                        .unwrap()
                        .commit_stage_upload_with_precision(
                            *key,
                            *stage_idx,
                            *payload_len,
                            precision,
                            &active_keys,
                            *freq,
                        );
                    self.vram_upload_time += up_t0.elapsed();
                    if res.is_err() {
                        let mut buf = self.cache.checkout_slot(*read_len)?;
                        unsafe {
                            std::ptr::copy_nonoverlapping(*stage_ptr, buf.as_mut_ptr(), *read_len);
                        }
                        self.vram.as_mut().unwrap().release_stage(*stage_idx);
                        self.vram_stage_fallbacks += 1;
                        let handed_back = if *payload_len <= self.cache_bytes {
                            self.cache.insert_aligned_protecting(
                                *key,
                                buf,
                                *payload_len,
                                &active_keys,
                            )
                        } else {
                            Some(buf)
                        };
                        if let Some(handed_back) = handed_back {
                            uncached_fallback.push((*key, handed_back, *payload_len));
                        }
                    }
                }

                for (key, buf, payload_len, _, _) in staged {
                    let handed_back = if payload_len <= self.cache_bytes {
                        self.cache
                            .insert_aligned_protecting(key, buf, payload_len, &active_keys)
                    } else {
                        Some(buf)
                    };
                    if let Some(handed_back) = handed_back {
                        uncached_fallback.push((key, handed_back, payload_len));
                    }
                }
            }

            let comp_t0 = Instant::now();
            let mut cpu_entries: Vec<ExpertInput> = Vec::with_capacity(active_keys.len());
            let launched_gpu = {
                let first_layer = self.oxf.header.first_layer;
                let expert_count = self.oxf.header.expert_count as usize;
                let expert_freq = &self.expert_freq;
                let freq_of = |key: ExpertKey| -> u16 {
                    key.layer
                        .checked_sub(first_layer)
                        .and_then(|rl| {
                            expert_freq.get(rl as usize * expert_count + key.expert as usize)
                        })
                        .copied()
                        .unwrap_or(1)
                };
                let vram = self.vram.as_mut().unwrap();
                let mut gpu_slots: Vec<u32> = Vec::with_capacity(active_keys.len());
                let mut gpu_weights: Vec<f32> = Vec::with_capacity(active_keys.len());
                let mut gpu_precisions: Vec<SlotPrecision> = Vec::with_capacity(active_keys.len());

                for (idx, &key) in active_keys.iter().enumerate() {
                    let w = active_weights[idx];
                    let freq = freq_of(key);
                    let precision =
                        cached_slot_precision(&self.oxf, &self.slot_precisions, key, &geom)?;
                    if let Some(slot) = vram.get_slot(&key) {
                        vram.set_hits(&key, freq);
                        gpu_slots.push(slot);
                        gpu_weights.push(w);
                        gpu_precisions.push(precision);
                    } else if let Some(slice) = self.cache.peek_slice(&key) {
                        let promote =
                            match vram.min_unprotected_hits_for(slice.len(), &active_keys) {
                                None => true,
                                Some(min_vram_hits) => freq > min_vram_hits.saturating_add(1),
                            };
                        if promote && slice.len() <= vram.slot_bytes() {
                            let up_t0 = Instant::now();
                            let slot = vram.upload_expert_with_precision(
                                key,
                                slice,
                                precision,
                                &active_keys,
                                freq,
                            )?;
                            self.vram_upload_time += up_t0.elapsed();
                            self.cache.remove_and_recycle(&key);
                            gpu_slots.push(slot);
                            gpu_weights.push(w);
                            gpu_precisions.push(precision);
                        } else {
                            cpu_entries.push(ExpertInput {
                                addr: slice.as_ptr() as usize,
                                len: slice.len(),
                                weight: w,
                                precision,
                            });
                        }
                    } else if let Some((_, buf, payload_len)) =
                        uncached_fallback.iter().find(|(k, _, _)| *k == key)
                    {
                        cpu_entries.push(ExpertInput {
                            addr: buf.as_slice().as_ptr() as usize,
                            len: *payload_len,
                            weight: w,
                            precision,
                        });
                    }
                }

                let launched = !gpu_slots.is_empty();
                if launched {
                    let t0 = Instant::now();
                    vram.launch_direct_mixed_async(
                        stream,
                        x_dev,
                        dst_dev,
                        false,
                        &gpu_slots,
                        &gpu_weights,
                        &gpu_precisions,
                        &geom,
                    )?;
                    self.gpu_launch_host_time += t0.elapsed();
                }
                launched
            };

            // Start next-layer lookahead prefetch immediately after GPU launch and before CPU pool.
            self.record_last_layer_and_prefetch(layer, &active_keys, &active_weights, x_tok)?;

            if !cpu_entries.is_empty() {
                let ptr = self.vram.as_mut().unwrap().acquire_cpu_out(h)?;
                let cpu_out = unsafe { std::slice::from_raw_parts_mut(ptr, h) };
                cpu_out.fill(0.0);
                let cpu_t0 = Instant::now();
                self.pool.run(&cpu_entries, &geom, x_tok, cpu_out)?;
                self.cpu_compute_time += cpu_t0.elapsed();
                self.vram
                    .as_mut()
                    .unwrap()
                    .commit_cpu_out(stream, dst_dev, h, launched_gpu)?;
            } else if !launched_gpu {
                crate::cuda_moe::cuda_zero_dev(stream, dst_dev, h)?;
            }
            self.compute_time += comp_t0.elapsed();
        }

        for (_, buf, _) in uncached_fallback {
            self.cache.recycle(buf);
        }

        Ok((nudge_changed, nudge_total))
    }
}

#[cfg(test)]
mod m15_tests {
    use super::*;

    #[test]
    fn effective_beta_scales_with_kth_probability_across_expert_counts() {
        // 112-expert distribution where k-th prob is 0.08
        let mut p112 = vec![0.005f32; 112];
        let ids112 = [0, 1, 2, 3];
        p112[0] = 0.25;
        p112[1] = 0.15;
        p112[2] = 0.10;
        p112[3] = 0.08;
        let eb112 = OxfLiveMoeBackend::effective_beta(&p112, &ids112, 0.0, 0.5);
        assert!((eb112 - 0.04).abs() < 1e-6, "got {eb112}");

        // 256-expert distribution where k-th prob is 0.02 (4x smaller)
        let mut p256 = vec![0.002f32; 256];
        let ids256 = [10, 20, 30, 40];
        p256[10] = 0.08;
        p256[20] = 0.05;
        p256[30] = 0.03;
        p256[40] = 0.02;
        let eb256 = OxfLiveMoeBackend::effective_beta(&p256, &ids256, 0.0, 0.5);
        assert!((eb256 - 0.01).abs() < 1e-6, "got {eb256}");

        // Additive with explicit beta
        let eb_combo = OxfLiveMoeBackend::effective_beta(&p256, &ids256, 0.005, 0.5);
        assert!((eb_combo - 0.015).abs() < 1e-6, "got {eb_combo}");
    }

    #[test]
    fn router_weighted_shallow_lfu_prioritizes_dominant_and_early_experts() {
        let low_w = compute_lfu_delta(0.04, 10, 40);
        let high_w = compute_lfu_delta(0.45, 10, 40);
        assert!(low_w >= 1);
        assert!(high_w > low_w, "expected high_w={high_w} > low_w={low_w}");

        let shallow = compute_lfu_delta(0.25, 0, 40);
        let deep = compute_lfu_delta(0.25, 39, 40);
        assert!(
            shallow > deep,
            "expected shallow={shallow} > deep={deep}"
        );
        assert_eq!(compute_lfu_delta(0.0, 39, 40), 1);
    }

    #[test]
    fn zero_training_router_lookahead_predicts_exact_top_k_experts() {
        // 4 experts x 8 hidden dims
        let n_expert = 4;
        let hidden_dim = 8;
        let mut router_w = vec![0.0f32; n_expert * hidden_dim];
        // Expert 2 strongly aligned with x, expert 0 second, expert 3 negative, expert 1 neutral
        for i in 0..hidden_dim {
            router_w[0 * hidden_dim + i] = 0.5;
            router_w[1 * hidden_dim + i] = 0.1;
            router_w[2 * hidden_dim + i] = 2.0;
            router_w[3 * hidden_dim + i] = -1.0;
        }
        let x = vec![1.0f32; hidden_dim];
        let top2 = predict_next_layer_experts(&router_w, n_expert, hidden_dim, &x, 2);
        assert_eq!(top2, vec![2, 0]);
        let qrouter = QuantizedRouterWeights::from_f32(n_expert, hidden_dim, &router_w);
        assert_eq!(predict_next_layer_experts_q8(&qrouter, &x, 2), vec![2, 0]);
    }

    #[test]
    fn quantized_router_q8_avx2_matches_scalar_and_fp32_ranking() {
        // Test realistic MoE shape (256 experts x 2048 hidden) + non-32-multiple tail (7 x 73)
        for &(n_expert, hidden_dim, top_k) in &[(256usize, 2048usize, 6usize), (7, 73, 3)] {
            let mut router_w = vec![0.0f32; n_expert * hidden_dim];
            let mut x = vec![0.0f32; hidden_dim];
            let mut state = 0x1234_5678_9abc_def0u64;
            let mut next_f32 = || -> f32 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
                u * 2.0 - 1.0
            };
            for v in &mut x {
                *v = next_f32();
            }
            for e in 0..n_expert {
                let bias = if e == 5 {
                    0.35
                } else if e == 2 {
                    0.25
                } else if e == 0 {
                    0.18
                } else {
                    0.0
                };
                for j in 0..hidden_dim {
                    router_w[e * hidden_dim + j] = next_f32() * 0.25 + bias * x[j];
                }
            }
            let fp32_top = predict_next_layer_experts(&router_w, n_expert, hidden_dim, &x, top_k);
            let qrouter = QuantizedRouterWeights::from_f32(n_expert, hidden_dim, &router_w);
            let q8_top = predict_next_layer_experts_q8(&qrouter, &x, top_k);
            assert_eq!(
                q8_top[..3],
                fp32_top[..3],
                "top-3 mismatch for {n_expert}x{hidden_dim}: q8={q8_top:?} vs fp32={fp32_top:?}"
            );

            // Also verify exact integer parity between AVX2 and scalar dot products.
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let x_amax = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let x_q: Vec<i8> = x
                    .iter()
                    .map(|&v| (v * (127.0 / x_amax)).round().clamp(-127.0, 127.0) as i8)
                    .collect();
                for e in 0..n_expert {
                    let row = &qrouter.qs[e * hidden_dim..(e + 1) * hidden_dim];
                    let sc = dot_i8_scalar(row, &x_q);
                    let avx = unsafe { dot_i8_avx2(row, &x_q) };
                    assert_eq!(avx, sc, "avx2 single-row dot mismatch at row {e}");
                }
                if n_expert >= 2 {
                    let r0 = &qrouter.qs[0..hidden_dim];
                    let r1 = &qrouter.qs[hidden_dim..2 * hidden_dim];
                    let (a0, a1) = unsafe { dot_i8_2rows_avx2(r0, r1, &x_q) };
                    assert_eq!(a0, dot_i8_scalar(r0, &x_q));
                    assert_eq!(a1, dot_i8_scalar(r1, &x_q));
                }
            }
        }
    }

    #[test]
    fn forward_layer_overlaps_resident_ram_with_nvme_misses() -> Result<()> {
        use crate::gguf::{ExpertLayout, ModelInfo};
        use crate::quant::TTYPE_Q8_0;

        const LAYER: u32 = 0;
        const N_EXPERT: usize = 4;
        const N_USED: usize = 2;
        const H: usize = 256;
        const INTER: usize = 256;
        const ROW_BYTES: usize = 34; // Q8_0: 2-byte scale + 32 int8 weights
        const BLOCKS_PER_ROW: usize = H / 32;
        const PART_BLOCKS: usize = H * BLOCKS_PER_ROW; // 2048 blocks per tensor
        const PART_LEN: usize = PART_BLOCKS * ROW_BYTES; // 69632
        const PAYLOAD_LEN: usize = 3 * PART_LEN; // 208896
        const PADDED_LEN: u32 = PAYLOAD_LEN as u32; // already page aligned
        const DATA_OFFSET: u64 = 8192;

        fn put_u32(buf: &mut [u8], off: usize, v: u32) {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        fn put_u64(buf: &mut [u8], off: usize, v: u64) {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
        fn q8_blob(seed: usize) -> Vec<u8> {
            let mut blob = vec![0u8; PAYLOAD_LEN];
            for b in 0..3 * PART_BLOCKS {
                let off = b * ROW_BYTES;
                // f16 scale = 1.0
                blob[off..off + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
                for j in 0..32 {
                    let q = (((seed * 17 + b * 7 + j * 3) % 11) as i32 - 5) as i8;
                    blob[off + 2 + j] = q as u8;
                }
            }
            blob
        }

        let blobs: Vec<Vec<u8>> = (0..N_EXPERT).map(q8_blob).collect();

        // Write a minimal synthetic .oxf file: one layer, four Q8_0 experts.
        let oxf_path = std::env::temp_dir().join(format!(
            "oxide-flash-m15-overlap-{}.oxf",
            std::process::id()
        ));
        let mut file_bytes = vec![0u8; 4096];
        file_bytes[0..4].copy_from_slice(b"OXF1");
        put_u32(&mut file_bytes, 4, 1); // version
        put_u32(&mut file_bytes, 8, 4096); // page size
        put_u32(&mut file_bytes, 12, LAYER); // first_layer
        put_u32(&mut file_bytes, 16, 1); // num_layers
        put_u32(&mut file_bytes, 20, N_EXPERT as u32); // expert_count
        put_u32(&mut file_bytes, 24, N_USED as u32); // expert_used_count
        put_u64(&mut file_bytes, 28, 4096); // table_offset
        put_u64(&mut file_bytes, 36, N_EXPERT as u64); // table_entries
        file_bytes.resize(4096 + N_EXPERT * 28, 0);
        for e in 0..N_EXPERT {
            let off = 4096 + e * 28;
            let slot_off = DATA_OFFSET + (e as u64) * PADDED_LEN as u64;
            put_u64(&mut file_bytes, off, slot_off);
            put_u32(&mut file_bytes, off + 8, PART_LEN as u32); // gate_len
            put_u32(&mut file_bytes, off + 12, PART_LEN as u32); // up_len
            put_u32(&mut file_bytes, off + 16, PART_LEN as u32); // down_len
            put_u32(&mut file_bytes, off + 20, PADDED_LEN); // padded_len
            put_u32(&mut file_bytes, off + 24, e as u32); // slot_index
        }
        file_bytes.resize(DATA_OFFSET as usize, 0);
        for blob in &blobs {
            let mut padded = blob.clone();
            padded.resize(PADDED_LEN as usize, 0);
            file_bytes.extend_from_slice(&padded);
        }
        std::fs::write(&oxf_path, &file_bytes)?;

        let result = (|| -> Result<()> {
            let tensor_meta = |name: &str, dims: Vec<u64>| TensorInfo {
                name: name.to_string(),
                dims,
                ttype: TTYPE_Q8_0,
                rel_offset: 0,
                abs_offset: 0,
                byte_size: (N_EXPERT * PART_LEN) as u64,
                shard_index: 0,
            };
            let tensors = vec![
                tensor_meta(
                    &format!("blk.{LAYER}.ffn_gate_exps.weight"),
                    vec![H as u64, INTER as u64],
                ),
                tensor_meta(
                    &format!("blk.{LAYER}.ffn_up_exps.weight"),
                    vec![H as u64, INTER as u64],
                ),
                tensor_meta(
                    &format!("blk.{LAYER}.ffn_down_exps.weight"),
                    vec![H as u64, INTER as u64],
                ),
            ];
            let model = GgufModel {
                info: ModelInfo {
                    arch: "testmoe".to_string(),
                    block_count: 1,
                    embedding_length: H as u32,
                    expert_count: N_EXPERT as u32,
                    expert_used_count: N_USED as u32,
                    ..Default::default()
                },
                tensors,
                experts: ExpertLayout::default(),
                metadata: HashMap::new(),
                shard_paths: Vec::new(),
            };

            // No VRAM cache: exercises the RAM resident + NVMe miss overlap path.
            let mut backend =
                OxfLiveMoeBackend::open(&model, &oxf_path, 64, 2, 0.0, 0)?;

            // Pre-populate expert 0 in Tier-2 host RAM; expert 1 is an NVMe miss.
            let mut buf = backend.cache.checkout_slot(blobs[0].len())?;
            buf.as_mut_slice()[..blobs[0].len()].copy_from_slice(&blobs[0]);
            assert!(backend
                .cache
                .insert_aligned(ExpertKey { layer: LAYER, expert: 0 }, buf, blobs[0].len())
                .is_none());

            let x: Vec<f32> = (0..H)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.125)
                .collect();
            let mut probs = vec![0.0f32; N_EXPERT];
            probs[0] = 0.6;
            probs[1] = 0.4;
            let topk_ids = vec![0i32, 1];

            let geom = MoeGeometry {
                hidden_dim: H,
                inter_dim: INTER,
                gate_ttype: TTYPE_Q8_0,
                up_ttype: TTYPE_Q8_0,
                down_ttype: TTYPE_Q8_0,
            };
            let precision = SlotPrecision::from_uniform(&geom)?;
            let mut x_q8 = Vec::new();
            quantize_row_q8_k(&x, &mut x_q8);
            let (mut gate_out, mut up_out, mut act, mut act_q8, mut down_out) =
                (vec![0.0f32; INTER], vec![0.0f32; INTER], vec![0.0f32; INTER], Vec::new(), vec![0.0f32; H]);
            let mut expected = vec![0.0f32; H];
            for &(idx, w) in &[(0usize, 0.6f32), (1usize, 0.4f32)] {
                forward_expert_with_buffers_q8_precision(
                    &blobs[idx], &geom, &precision, &x_q8, w,
                    &mut gate_out, &mut up_out, &mut act, &mut act_q8, &mut down_out, &mut expected,
                )?;
            }

            let mut out = vec![0.0f32; H];
            backend.forward_layer(
                LAYER,
                &x,
                &topk_ids,
                &probs,
                &mut out,
                N_USED,
                N_EXPERT,
                1,
                0.0,
            )?;

            let max_diff = expected
                .iter()
                .zip(out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff <= 1e-4,
                "forward_layer output differs from forward_expert sum: max_diff={max_diff}"
            );
            assert!(
                backend.bytes_read > 0,
                "expected NVMe miss to read bytes, got {}",
                backend.bytes_read
            );
            assert!(
                backend.io_service_time >= backend.io_time,
                "io_service_time {:?} < io_time {:?}",
                backend.io_service_time,
                backend.io_time
            );
            Ok(())
        })();

        let _ = std::fs::remove_file(&oxf_path);
        result
    }

    use crate::quant::TTYPE_IQ4_XS;

    fn mixed_test_precision(
        hidden: usize,
        inter: usize,
        gate_ttype: u32,
        up_ttype: u32,
        down_ttype: u32,
    ) -> Result<SlotPrecision> {
        let gate_len = checked_rows_bytes(gate_ttype, inter, hidden)?;
        let up_len = checked_rows_bytes(up_ttype, inter, hidden)?;
        let down_len = checked_rows_bytes(down_ttype, hidden, inter)?;
        Ok(SlotPrecision {
            gate_ttype,
            up_ttype,
            down_ttype,
            gate_len,
            up_len,
            down_len,
        })
    }

    fn apply_safe_scales_for_ttype(blob: &mut [u8], ttype: u32) -> Result<()> {
        let (block_bytes, d_off, dmin_off) = match ttype {
            TTYPE_Q2_K => (84usize, 80usize, Some(82usize)),
            TTYPE_Q4_K => (144usize, 0usize, Some(2usize)),
            TTYPE_IQ4_XS => (136usize, 0usize, None),
            TTYPE_IQ3_S => (110usize, 0usize, None),
            TTYPE_IQ2_S => (82usize, 0usize, None),
            _ => bail!("unsupported ttype in test helper: {ttype}"),
        };
        let mut off = 0usize;
        while off + block_bytes <= blob.len() {
            blob[off + d_off] = 0x00;
            blob[off + d_off + 1] = 0x2c;
            if let Some(m) = dmin_off {
                blob[off + m] = 0x00;
                blob[off + m + 1] = 0x28;
            }
            off += block_bytes;
        }
        Ok(())
    }

    fn make_mixed_test_blob(seed: u64, precision: &SlotPrecision) -> Result<Vec<u8>> {
        let mut state = seed;
        let mut blob = vec![0u8; precision.payload_len()];
        for b in &mut blob {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (state >> 56) as u8;
        }
        let gate_end = precision.gate_len;
        let up_end = gate_end + precision.up_len;
        apply_safe_scales_for_ttype(&mut blob[..gate_end], precision.gate_ttype)?;
        apply_safe_scales_for_ttype(&mut blob[gate_end..up_end], precision.up_ttype)?;
        apply_safe_scales_for_ttype(&mut blob[up_end..], precision.down_ttype)?;
        Ok(blob)
    }

    #[test]
    fn moe_thread_pool_mixed_precision_row_and_expert_parallel_parity() -> Result<()> {
        let hidden = 256usize;
        let inter = 256usize;
        let geom = MoeGeometry {
            hidden_dim: hidden,
            inter_dim: inter,
            gate_ttype: TTYPE_IQ4_XS,
            up_ttype: TTYPE_IQ4_XS,
            down_ttype: TTYPE_IQ4_XS,
        };
        let precisions = vec![
            mixed_test_precision(hidden, inter, TTYPE_IQ4_XS, TTYPE_IQ4_XS, TTYPE_IQ4_XS)?,
            mixed_test_precision(hidden, inter, TTYPE_Q2_K, TTYPE_Q2_K, TTYPE_IQ4_XS)?,
            mixed_test_precision(hidden, inter, TTYPE_IQ2_S, TTYPE_IQ4_XS, TTYPE_Q2_K)?,
            mixed_test_precision(hidden, inter, TTYPE_IQ3_S, TTYPE_IQ2_S, TTYPE_IQ4_XS)?,
        ];
        let blobs: Vec<Vec<u8>> = precisions
            .iter()
            .enumerate()
            .map(|(i, p)| make_mixed_test_blob(0x9000_0000 + (i as u64) * 7919, p))
            .collect::<Result<Vec<_>>>()?;
        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32 * 0.037).sin()) * 0.5)
            .collect();
        let weights = [0.45f32, 0.30, 0.15, 0.10];

        let entries_for = |n: usize| -> Vec<ExpertInput> {
            (0..n)
                .map(|i| ExpertInput {
                    addr: blobs[i].as_ptr() as usize,
                    len: blobs[i].len(),
                    weight: weights[i],
                    precision: precisions[i],
                })
                .collect()
        };
        let sequential = |n: usize| -> Result<Vec<f32>> {
            let mut out = vec![0.0f32; hidden];
            for i in 0..n {
                forward_expert_with_precision(
                    &blobs[i],
                    &geom,
                    &precisions[i],
                    &x,
                    weights[i],
                    &mut out,
                )?;
            }
            Ok(out)
        };

        // Fused RowParallel path: test k = 1, 2, 3 mixed experts on 6 threads,
        // including an idle gap so workers park on Condvar and exercise the
        // SeqCst sleep/wake handshake cleanly.
        let mut pool = MoeThreadPool::new(6, hidden, inter);
        for k in [1usize, 2, 3] {
            if k == 3 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            let row_entries = entries_for(k);
            let mut row_out = vec![0.0f32; hidden];
            pool.run(&row_entries, &geom, &x, &mut row_out)?;
            let row_expected = sequential(k)?;
            let (row_diff, row_mag) = row_out
                .iter()
                .zip(row_expected.iter())
                .fold((0.0f32, 0.0f32), |(md, mm), (a, b)| {
                    (md.max((a - b).abs()), mm.max(b.abs()))
                });
            let row_rel = row_diff / row_mag.max(1e-3);
            assert!(
                row_rel < 4e-2,
                "row-parallel mixed precision mismatch (k={k}): max_diff={row_diff:.6}, max_mag={row_mag:.6}, rel={row_rel:.6}"
            );
        }

        // ExpertParallel path: 4 mixed experts on 4 threads.
        let expert_entries = entries_for(4);
        let mut expert_out = vec![0.0f32; hidden];
        pool.run(&expert_entries, &geom, &x, &mut expert_out)?;
        let expert_expected = sequential(4)?;
        let (expert_diff, expert_mag) = expert_out
            .iter()
            .zip(expert_expected.iter())
            .fold((0.0f32, 0.0f32), |(md, mm), (a, b)| {
                (md.max((a - b).abs()), mm.max(b.abs()))
            });
        let expert_rel = expert_diff / expert_mag.max(1e-3);
        assert!(
            expert_rel < 4e-2,
            "expert-parallel mixed precision mismatch: max_diff={expert_diff:.6}, max_mag={expert_mag:.6}, rel={expert_rel:.6}"
        );
        Ok(())
    }

    #[test]
    fn slot_precision_rejects_mismatched_lengths_and_unsupported_ttype() -> Result<()> {
        let hidden = 256usize;
        let inter = 256usize;
        let geom = MoeGeometry {
            hidden_dim: hidden,
            inter_dim: inter,
            gate_ttype: TTYPE_Q4_K,
            up_ttype: TTYPE_Q4_K,
            down_ttype: TTYPE_Q4_K,
        };
        let gate_len = checked_rows_bytes(TTYPE_IQ4_XS, inter, hidden)?;
        let up_len = checked_rows_bytes(TTYPE_IQ4_XS, inter, hidden)?;
        let down_len = checked_rows_bytes(TTYPE_IQ4_XS, hidden, inter)?;
        let payload_len = gate_len + up_len + down_len;
        let mut slot = OxfSlot {
            offset: 0,
            gate_len: gate_len as u32,
            up_len: up_len as u32,
            down_len: down_len as u32,
            padded_len: (payload_len as u32).div_ceil(4096) * 4096,
            slot_index: 0,
            gate_ttype: TTYPE_IQ4_XS as u8,
            up_ttype: TTYPE_IQ4_XS as u8,
            down_ttype: TTYPE_IQ4_XS as u8,
            flags: 0,
        };
        assert!(SlotPrecision::from_oxf_slot(&slot, &geom).is_ok());

        slot.gate_len = (gate_len - 1) as u32;
        assert!(
            SlotPrecision::from_oxf_slot(&slot, &geom).is_err(),
            "mismatched gate_len must be rejected"
        );

        slot.gate_len = gate_len as u32;
        slot.gate_ttype = 99;
        assert!(
            SlotPrecision::from_oxf_slot(&slot, &geom).is_err(),
            "unsupported gate ttype 99 must be rejected"
        );
        Ok(())
    }

    #[test]
    fn adaptive_prefetch_width_controller() {
        let mut width = 4usize;
        let mut win_useful = 0u64;
        let mut win_total = 0u64;

        // No evaluated keys => no change.
        adapt_prefetch_width(&mut width, &mut win_useful, &mut win_total, 0, 0);
        assert_eq!((width, win_useful, win_total), (4, 0, 0));

        // Below 64 evaluated keys => accumulate but do not adjust.
        adapt_prefetch_width(&mut width, &mut win_useful, &mut win_total, 30, 10);
        assert_eq!((width, win_useful, win_total), (4, 30, 40));

        // Reach 64 with 81.25% precision (steady, between 78% and 88%).
        adapt_prefetch_width(&mut width, &mut win_useful, &mut win_total, 22, 2); // total 64, useful 52
        assert_eq!(width, 4);
        assert_eq!((win_useful, win_total), (0, 0));

        // Scale up on >=88% precision.
        adapt_prefetch_width(&mut width, &mut win_useful, &mut win_total, 57, 7); // 89.06%
        assert_eq!(width, 5);
        assert_eq!((win_useful, win_total), (0, 0));
        adapt_prefetch_width(&mut width, &mut win_useful, &mut win_total, 88, 12); // 88.0%
        assert_eq!(width, 6);
        assert_eq!((win_useful, win_total), (0, 0));
        // Saturates at 6.
        adapt_prefetch_width(&mut width, &mut win_useful, &mut win_total, 64, 0);
        assert_eq!(width, 6);
        assert_eq!((win_useful, win_total), (0, 0));

        // Scale down on <78% precision.
        width = 4;
        adapt_prefetch_width(&mut width, &mut win_useful, &mut win_total, 0, 64); // 0%
        assert_eq!(width, 3);
        adapt_prefetch_width(&mut width, &mut win_useful, &mut win_total, 49, 15); // 76.56%
        assert_eq!(width, 2);
        // Saturates at 2.
        adapt_prefetch_width(&mut width, &mut win_useful, &mut win_total, 0, 64);
        assert_eq!(width, 2);
        assert_eq!((win_useful, win_total), (0, 0));

        // Boundary: exactly 78% is not <78% (steady).
        width = 4;
        adapt_prefetch_width(&mut width, &mut win_useful, &mut win_total, 78, 22);
        assert_eq!(width, 4);
        assert_eq!((win_useful, win_total), (0, 0));
    }

    #[test]
    fn coalescing_and_prefetch_telemetry_counters() {
        // Unsorted miss ranges:
        // [0..4096], [4096..8192] (exact adjacent),
        // [16384..20480] (gap 8192 <= 64KiB),
        // [200000..204096] (distant > 64KiB)
        let ranges = [
            (200_000u64, 4096u64),
            (4096u64, 4096u64),
            (16_384u64, 4096u64),
            (0u64, 4096u64),
        ];
        let (adj, within_64k) = count_coalesceable_ranges(ranges.into_iter());
        assert_eq!(adj, 1);
        assert_eq!(within_64k, 1);

        // Overlapping ranges are ignored (not counted as adjacent or within 64KiB).
        let overlapping = [(0u64, 8192u64), (4096u64, 4096u64)];
        assert_eq!(count_coalesceable_ranges(overlapping.into_iter()), (0, 0));

        // Prefetch outcome: matching layer counts useful & wasted.
        let mut last_pf = Some((
            0u32,
            vec![
                ExpertKey { layer: 0, expert: 1 },
                ExpertKey { layer: 0, expert: 3 },
            ],
        ));
        let (useful, wasted) = evaluate_prefetch_outcome(
            &mut last_pf,
            0,
            &[
                ExpertKey { layer: 0, expert: 1 },
                ExpertKey { layer: 0, expert: 2 },
            ],
        );
        assert_eq!((useful, wasted), (1, 1));
        assert!(last_pf.is_none());

        // Layer mismatch clears without miscounting.
        let mut last_pf = Some((1u32, vec![ExpertKey { layer: 1, expert: 0 }]));
        let (useful2, wasted2) =
            evaluate_prefetch_outcome(&mut last_pf, 2, &[ExpertKey { layer: 2, expert: 0 }]);
        assert_eq!((useful2, wasted2), (0, 0));
        assert!(last_pf.is_none());
    }

    #[cfg(oxide_cuda)]
    #[test]
    fn batched_vram_overlap_matches_sequential_with_resident_ram_vram_and_misses() -> Result<()> {
        use crate::gguf::{ExpertLayout, ModelInfo};
        use crate::quant::TTYPE_Q8_0;

        const LAYER: u32 = 0;
        const N_EXPERT: usize = 4;
        const N_USED: usize = 2;
        const H: usize = 256;
        const INTER: usize = 256;
        const ROW_BYTES: usize = 34;
        const BLOCKS_PER_ROW: usize = H / 32;
        const PART_BLOCKS: usize = H * BLOCKS_PER_ROW;
        const PART_LEN: usize = PART_BLOCKS * ROW_BYTES;
        const PAYLOAD_LEN: usize = 3 * PART_LEN;
        const PADDED_LEN: u32 = PAYLOAD_LEN as u32;
        const DATA_OFFSET: u64 = 8192;

        fn put_u32(buf: &mut [u8], off: usize, v: u32) {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        fn put_u64(buf: &mut [u8], off: usize, v: u64) {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
        fn build_q8_blob(scale_bits: u16, q: i8) -> Vec<u8> {
            let mut blk = [0u8; 34];
            blk[0..2].copy_from_slice(&scale_bits.to_le_bytes());
            for byte in &mut blk[2..] {
                *byte = q as u8;
            }
            let mut blob = Vec::with_capacity(PAYLOAD_LEN);
            for _ in 0..(3 * PART_BLOCKS) {
                blob.extend_from_slice(&blk);
            }
            blob
        }

        let blobs = [
            build_q8_blob(0x3400, 1),  // expert 0 (will be in VRAM)
            build_q8_blob(0x3400, -1), // expert 1 (will be in RAM)
            build_q8_blob(0x3800, 1),  // expert 2 (NVMe miss, shared across tokens)
            build_q8_blob(0x3800, -1), // expert 3 (NVMe miss)
        ];

        let mut file_bytes = vec![0u8; DATA_OFFSET as usize + N_EXPERT * PAYLOAD_LEN];
        file_bytes[0..4].copy_from_slice(b"OXF1");
        put_u32(&mut file_bytes, 4, 1);
        put_u32(&mut file_bytes, 8, 4096);
        put_u32(&mut file_bytes, 12, LAYER);
        put_u32(&mut file_bytes, 16, 1);
        put_u32(&mut file_bytes, 20, N_EXPERT as u32);
        put_u32(&mut file_bytes, 24, N_USED as u32);
        put_u64(&mut file_bytes, 28, 4096);
        put_u64(&mut file_bytes, 36, N_EXPERT as u64);
        for e in 0..N_EXPERT {
            let slot_off = 4096 + e * 28;
            let data_off = DATA_OFFSET + (e * PAYLOAD_LEN) as u64;
            put_u64(&mut file_bytes, slot_off, data_off);
            put_u32(&mut file_bytes, slot_off + 8, PART_LEN as u32);
            put_u32(&mut file_bytes, slot_off + 12, PART_LEN as u32);
            put_u32(&mut file_bytes, slot_off + 16, PART_LEN as u32);
            put_u32(&mut file_bytes, slot_off + 20, PADDED_LEN);
            put_u32(&mut file_bytes, slot_off + 24, e as u32);
            file_bytes[data_off as usize..data_off as usize + PAYLOAD_LEN]
                .copy_from_slice(&blobs[e]);
        }

        let oxf_path = std::env::temp_dir().join(format!(
            "oxide_batched_overlap_test_{}.oxf",
            std::process::id()
        ));
        std::fs::write(&oxf_path, &file_bytes)?;

        let result = (|| -> Result<()> {
            let tensor_meta = |name: &str, dims: Vec<u64>| crate::gguf::TensorInfo {
                name: name.to_string(),
                dims,
                ttype: TTYPE_Q8_0,
                rel_offset: 0,
                abs_offset: 0,
                byte_size: (N_EXPERT * PART_LEN) as u64,
                shard_index: 0,
            };
            let tensors = vec![
                tensor_meta(
                    &format!("blk.{LAYER}.ffn_gate_exps.weight"),
                    vec![H as u64, INTER as u64],
                ),
                tensor_meta(
                    &format!("blk.{LAYER}.ffn_up_exps.weight"),
                    vec![H as u64, INTER as u64],
                ),
                tensor_meta(
                    &format!("blk.{LAYER}.ffn_down_exps.weight"),
                    vec![H as u64, INTER as u64],
                ),
            ];
            let model = GgufModel {
                info: ModelInfo {
                    arch: "testmoe".to_string(),
                    block_count: 1,
                    embedding_length: H as u32,
                    expert_count: N_EXPERT as u32,
                    expert_used_count: N_USED as u32,
                    ..Default::default()
                },
                tensors,
                experts: ExpertLayout::default(),
                metadata: HashMap::new(),
                shard_paths: Vec::new(),
            };

            let mut backend = OxfLiveMoeBackend::open(&model, &oxf_path, 64, 4, 0.0, 4)?;

            // Seed expert 0 into Tier-1 VRAM and expert 1 into Tier-2 RAM;
            // leave experts 2 and 3 cold on disk to trigger overlapped Phase 1 + Phase 2.
            let geom = *backend.geoms.get(&LAYER).unwrap();
            let prec = SlotPrecision::from_oxf_slot(backend.oxf.slot(LAYER, 0).unwrap(), &geom)?;
            backend.vram.as_mut().unwrap().upload_expert_with_precision(
                ExpertKey { layer: LAYER, expert: 0 },
                &blobs[0],
                prec,
                &[],
                5,
            )?;
            let mut ram_buf = backend.cache.checkout_slot(PAYLOAD_LEN)?;
            ram_buf.as_mut_slice()[..PAYLOAD_LEN].copy_from_slice(&blobs[1]);
            assert!(backend
                .cache
                .insert_aligned_protecting(
                    ExpertKey { layer: LAYER, expert: 1 },
                    ram_buf,
                    PAYLOAD_LEN,
                    &[],
                )
                .is_none());

            // 3-token batch:
            //   tok 0: experts (0 VRAM, 2 miss)
            //   tok 1: experts (1 RAM, 2 miss)  -> exercises duplicate miss + RAM hit
            //   tok 2: experts (0 VRAM, 3 miss) -> exercises duplicate VRAM hit + 2nd miss
            let n_tokens = 3usize;
            let mut x = vec![0.0f32; n_tokens * H];
            for t in 0..n_tokens {
                for j in 0..H {
                    x[t * H + j] = ((t + 1) as f32) * 0.25 * (((j % 7) as f32) - 3.0);
                }
            }
            let topk_ids = [0i32, 2, 1, 2, 0, 3];
            let probs = [
                0.7f32, 0.0, 0.3, 0.0,
                0.0, 0.6, 0.4, 0.0,
                0.5, 0.0, 0.0, 0.5,
            ];
            let mut out = vec![0.0f32; n_tokens * H];
            backend.forward_layer(
                LAYER,
                &x,
                &topk_ids,
                &probs,
                &mut out,
                N_USED,
                N_EXPERT,
                n_tokens,
                0.0,
            )?;

            // Compare each token against exact single-expert CPU reference sum.
            for t in 0..n_tokens {
                let mut expected = vec![0.0f32; H];
                let e0 = topk_ids[t * 2] as usize;
                let e1 = topk_ids[t * 2 + 1] as usize;
                let w0 = probs[t * N_EXPERT + e0];
                let w1 = probs[t * N_EXPERT + e1];
                let inv = 1.0 / (w0 + w1);
                forward_expert(&blobs[e0], &geom, &x[t * H..(t + 1) * H], w0 * inv, &mut expected)?;
                forward_expert(&blobs[e1], &geom, &x[t * H..(t + 1) * H], w1 * inv, &mut expected)?;
                let (max_diff, max_mag) = out[t * H..(t + 1) * H]
                    .iter()
                    .zip(expected.iter())
                    .fold((0.0f32, 0.0f32), |(md, mm), (a, b)| {
                        (md.max((a - b).abs()), mm.max(b.abs()))
                    });
                let rel = max_diff / max_mag.max(1e-3);
                assert!(
                    rel < 5e-2,
                    "batched overlapped token {t} mismatch: max_diff={max_diff:.6}, max_mag={max_mag:.6}, rel={rel:.6}"
                );
            }
            assert_eq!(backend.sqes, 2, "expected exactly 2 deduplicated NVMe miss SQEs");
            assert!(backend.io_service_time >= backend.io_time);
            Ok(())
        })();

        let _ = std::fs::remove_file(&oxf_path);
        result
    }

    #[cfg(oxide_cuda)]
    #[test]
    fn prewarm_from_profile_fills_all_slab_classes_with_v2_stats() -> Result<()> {
        use crate::gguf::{ExpertLayout, ModelInfo};
        use crate::quant::{TTYPE_Q2_K, TTYPE_Q8_0};

        // Build a mixed-precision OXF v2 file with 24 experts:
        //   experts 0..14: large native Q8_0 (3 * 256 * 8 * 34 = 208,896 B, padded 208,896 B)
        //   experts 14..24: small mixed Q2_K gate/up + Q8_0 down
        //                   (2 * 256 * 84 + 256 * 8 * 34 = 112,640 B, padded 114,688 B)
        // With 2 MiB VRAM budget (~12 slots split across small+large classes) and 1 MiB RAM (~5 native),
        // native experts 0..14 completely fill the large VRAM class AND overflow Tier-2 RAM;
        // prewarm MUST keep scanning past the remaining native experts to fill the small VRAM class
        // with experts 14..24, and MUST rank using Profile v2 router mass (`S:` lines).
        const LAYER: u32 = 0;
        const N_EXPERT: usize = 24;
        const N_NATIVE: usize = 14;
        const H: usize = 256;
        const INTER: usize = 256;
        const Q8_PART: usize = H * (H / 32) * 34; // 69,632 B
        const Q2_PART: usize = H * (H / 256) * 84; // 21,504 B
        const NATIVE_PAYLOAD: usize = 3 * Q8_PART; // 208,896 B (exact multiple of 4096)
        const NATIVE_PADDED: usize = (NATIVE_PAYLOAD + 4095) & !4095;
        const MIXED_PAYLOAD: usize = 2 * Q2_PART + Q8_PART; // 112,640 B
        const MIXED_PADDED: usize = (MIXED_PAYLOAD + 4095) & !4095; // 114,688 B
        const DATA_OFFSET: u64 = 8192;

        fn put_u32(buf: &mut [u8], off: usize, v: u32) {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        fn put_u64(buf: &mut [u8], off: usize, v: u64) {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }

        let total_data = N_NATIVE * NATIVE_PADDED + (N_EXPERT - N_NATIVE) * MIXED_PADDED;
        let mut file_bytes = vec![0u8; DATA_OFFSET as usize + total_data];
        file_bytes[0..4].copy_from_slice(b"OXF1");
        put_u32(&mut file_bytes, 4, 2); // OXF v2
        put_u32(&mut file_bytes, 8, 4096);
        put_u32(&mut file_bytes, 12, LAYER);
        put_u32(&mut file_bytes, 16, 1);
        put_u32(&mut file_bytes, 20, N_EXPERT as u32);
        put_u32(&mut file_bytes, 24, 2);
        put_u64(&mut file_bytes, 28, 4096);
        put_u64(&mut file_bytes, 36, N_EXPERT as u64);
        put_u32(&mut file_bytes, 44, 0); // mixed precision

        let mut cursor = DATA_OFFSET;
        for e in 0..N_EXPERT {
            let is_native = e < N_NATIVE;
            let (g_len, u_len, d_len, pad, g_t, u_t, flags) = if is_native {
                (
                    Q8_PART as u32,
                    Q8_PART as u32,
                    Q8_PART as u32,
                    NATIVE_PADDED as u32,
                    TTYPE_Q8_0 as u8,
                    TTYPE_Q8_0 as u8,
                    0u8,
                )
            } else {
                (
                    Q2_PART as u32,
                    Q2_PART as u32,
                    Q8_PART as u32,
                    MIXED_PADDED as u32,
                    TTYPE_Q2_K as u8,
                    TTYPE_Q2_K as u8,
                    1u8,
                )
            };
            let slot_off = 4096 + e * 32;
            put_u64(&mut file_bytes, slot_off, cursor);
            put_u32(&mut file_bytes, slot_off + 8, g_len);
            put_u32(&mut file_bytes, slot_off + 12, u_len);
            put_u32(&mut file_bytes, slot_off + 16, d_len);
            put_u32(&mut file_bytes, slot_off + 20, pad);
            put_u32(&mut file_bytes, slot_off + 24, e as u32);
            file_bytes[slot_off + 28] = g_t;
            file_bytes[slot_off + 29] = u_t;
            file_bytes[slot_off + 30] = TTYPE_Q8_0 as u8;
            file_bytes[slot_off + 31] = flags;
            cursor += pad as u64;
        }

        let pid = std::process::id();
        let oxf_path = std::env::temp_dir().join(format!("oxide_prewarm_v2_test_{pid}.oxf"));
        let prof_path = std::env::temp_dir().join(format!("oxide_prewarm_v2_test_{pid}.prof"));
        std::fs::write(&oxf_path, &file_bytes)?;

        // Profile v2: native experts 0..14 have highest router mass (100..87);
        // mixed Q2_K experts 14..24 have lower mass (50..41) except expert 23 has mass 60
        // (higher than 14..22) to verify v2 router-mass ranking over trace order.
        let mut prof = String::from(
            "# oxide-flash profile v2\nfirst_layer 0\ntotal_layers 1\nexpert_count 24\nL:0",
        );
        for e in 0..N_EXPERT {
            prof.push_str(&format!(" {e}"));
        }
        prof.push_str("\nS:0");
        for e in 0..N_NATIVE {
            let mass = 100.0 - (e as f64);
            prof.push_str(&format!(" {e}:10:{mass:.3}"));
        }
        for e in N_NATIVE..N_EXPERT {
            let mass = if e == 23 { 60.0 } else { 50.0 - ((e - N_NATIVE) as f64) };
            prof.push_str(&format!(" {e}:5:{mass:.3}"));
        }
        // Intentionally conflicting single trace entry so v1 fallback would rank differently.
        prof.push_str("\nT:0 14\n");
        std::fs::write(&prof_path, &prof)?;

        let result = (|| -> Result<()> {
            let tensor_meta = |name: &str, dims: Vec<u64>| crate::gguf::TensorInfo {
                name: name.to_string(),
                dims,
                ttype: TTYPE_Q8_0,
                rel_offset: 0,
                abs_offset: 0,
                byte_size: (N_EXPERT * Q8_PART) as u64,
                shard_index: 0,
            };
            let model = GgufModel {
                info: ModelInfo {
                    arch: "testmoe".to_string(),
                    block_count: 1,
                    embedding_length: H as u32,
                    expert_count: N_EXPERT as u32,
                    expert_used_count: 2,
                    ..Default::default()
                },
                tensors: vec![
                    tensor_meta("blk.0.ffn_gate_exps.weight", vec![H as u64, INTER as u64]),
                    tensor_meta("blk.0.ffn_up_exps.weight", vec![H as u64, INTER as u64]),
                    tensor_meta("blk.0.ffn_down_exps.weight", vec![H as u64, INTER as u64]),
                ],
                experts: ExpertLayout::default(),
                metadata: HashMap::new(),
                shard_paths: Vec::new(),
            };

            // 1 MiB RAM fits ~5 native experts; 2 MiB VRAM splits into both small and large classes.
            let mut backend = OxfLiveMoeBackend::open(&model, &oxf_path, 1, 2, 0.0, 2)?;
            let before_classes = backend.vram.as_ref().unwrap().free_slot_counts_by_class();
            assert!(
                before_classes.len() >= 2,
                "expected multi-class VRAM slabs, got {before_classes:?}"
            );
            let small_cap = before_classes[0].0;
            let small_free_before = before_classes[0].1;
            let large_free_before = before_classes[1].1;
            assert!(small_cap >= MIXED_PAYLOAD && small_cap < NATIVE_PAYLOAD);
            assert!(small_free_before > 0 && large_free_before > 0);
            assert!(
                large_free_before + 5 < N_NATIVE,
                "test setup must overflow both large VRAM ({large_free_before}) and 1 MiB RAM (~5)"
            );

            let (vram_loaded, ram_loaded, _ms) = backend.prewarm_from_profile(&prof_path)?;
            let after_classes = backend.vram.as_ref().unwrap().free_slot_counts_by_class();

            // Large class MUST be completely filled by hottest native experts (0..).
            assert_eq!(after_classes[1].1, 0, "large VRAM class not filled: {after_classes:?}");
            // Small class MUST also have been filled (did not break early when RAM filled!).
            let expected_small_loaded = small_free_before.min(N_EXPERT - N_NATIVE);
            assert_eq!(
                small_free_before - after_classes[0].1,
                expected_small_loaded,
                "small VRAM class underfilled (early break bug): before={before_classes:?} after={after_classes:?}"
            );
            assert_eq!(vram_loaded, large_free_before + expected_small_loaded);
            assert!(ram_loaded > 0, "expected spillover native experts in Tier-2 RAM");
            // Expert 23 had higher v2 router mass than experts 14..22 -> must be in VRAM!
            assert!(
                backend
                    .vram
                    .as_ref()
                    .unwrap()
                    .contains(&ExpertKey { layer: 0, expert: 23 }),
                "expected highest-mass small expert 23 to be prewarmed into VRAM"
            );
            assert_eq!(
                backend.vram_upload_time,
                Duration::ZERO,
                "prewarm must reset vram_upload_time"
            );
            Ok(())
        })();

        let _ = std::fs::remove_file(&oxf_path);
        let _ = std::fs::remove_file(&prof_path);
        result
    }

    #[cfg(oxide_cuda)]
    #[test]
    fn cuda_direct_forward_matches_host_forward_with_vram_ram_and_misses() -> Result<()> {
        use crate::gguf::{ExpertLayout, ModelInfo};
        use crate::quant::TTYPE_Q8_0;

        extern "C" {
            fn cudaMalloc(dev_ptr: *mut *mut std::ffi::c_void, size: usize) -> i32;
            fn cudaFree(dev_ptr: *mut std::ffi::c_void) -> i32;
            fn cudaStreamCreate(stream: *mut *mut std::ffi::c_void) -> i32;
            fn cudaStreamDestroy(stream: *mut std::ffi::c_void) -> i32;
            fn cudaStreamSynchronize(stream: *mut std::ffi::c_void) -> i32;
        }

        const LAYER: u32 = 0;
        const N_EXPERT: usize = 4;
        const N_USED: usize = 3;
        const H: usize = 256;
        const INTER: usize = 256;
        const ROW_BYTES: usize = 34;
        const BLOCKS_PER_ROW: usize = H / 32;
        const PART_BLOCKS: usize = H * BLOCKS_PER_ROW;
        const PART_LEN: usize = PART_BLOCKS * ROW_BYTES;
        const PAYLOAD_LEN: usize = 3 * PART_LEN;
        const PADDED_LEN: u32 = PAYLOAD_LEN as u32;
        const DATA_OFFSET: u64 = 8192;

        fn put_u32(buf: &mut [u8], off: usize, v: u32) {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        fn put_u64(buf: &mut [u8], off: usize, v: u64) {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
        fn build_q8_blob(scale_bits: u16, q: i8) -> Vec<u8> {
            let mut blk = [0u8; 34];
            blk[0..2].copy_from_slice(&scale_bits.to_le_bytes());
            for byte in &mut blk[2..] {
                *byte = q as u8;
            }
            let mut blob = Vec::with_capacity(PAYLOAD_LEN);
            for _ in 0..(3 * PART_BLOCKS) {
                blob.extend_from_slice(&blk);
            }
            blob
        }

        let blobs = [
            build_q8_blob(0x3400, 1),  // expert 0 (VRAM)
            build_q8_blob(0x3400, -1), // expert 1 (RAM)
            build_q8_blob(0x3800, 1),  // expert 2 (NVMe miss -> overlapped)
            build_q8_blob(0x3800, -1), // expert 3 (NVMe miss -> non-overlap)
        ];

        let mut file_bytes = vec![0u8; DATA_OFFSET as usize + N_EXPERT * PAYLOAD_LEN];
        file_bytes[0..4].copy_from_slice(b"OXF1");
        put_u32(&mut file_bytes, 4, 1);
        put_u32(&mut file_bytes, 8, 4096);
        put_u32(&mut file_bytes, 12, LAYER);
        put_u32(&mut file_bytes, 16, 1);
        put_u32(&mut file_bytes, 20, N_EXPERT as u32);
        put_u32(&mut file_bytes, 24, N_USED as u32);
        put_u64(&mut file_bytes, 28, 4096);
        put_u64(&mut file_bytes, 36, N_EXPERT as u64);
        for e in 0..N_EXPERT {
            let slot_off = 4096 + e * 28;
            let data_off = DATA_OFFSET + (e * PAYLOAD_LEN) as u64;
            put_u64(&mut file_bytes, slot_off, data_off);
            put_u32(&mut file_bytes, slot_off + 8, PART_LEN as u32);
            put_u32(&mut file_bytes, slot_off + 12, PART_LEN as u32);
            put_u32(&mut file_bytes, slot_off + 16, PART_LEN as u32);
            put_u32(&mut file_bytes, slot_off + 20, PADDED_LEN);
            put_u32(&mut file_bytes, slot_off + 24, e as u32);
            file_bytes[data_off as usize..data_off as usize + PAYLOAD_LEN]
                .copy_from_slice(&blobs[e]);
        }

        let oxf_path = std::env::temp_dir().join(format!(
            "oxide_cuda_direct_test_{}.oxf",
            std::process::id()
        ));
        std::fs::write(&oxf_path, &file_bytes)?;

        let result = (|| -> Result<()> {
            let tensor_meta = |name: &str, dims: Vec<u64>| crate::gguf::TensorInfo {
                name: name.to_string(),
                dims,
                ttype: TTYPE_Q8_0,
                rel_offset: 0,
                abs_offset: 0,
                byte_size: (N_EXPERT * PART_LEN) as u64,
                shard_index: 0,
            };
            let model = GgufModel {
                info: ModelInfo {
                    arch: "testmoe".to_string(),
                    block_count: 1,
                    embedding_length: H as u32,
                    expert_count: N_EXPERT as u32,
                    expert_used_count: N_USED as u32,
                    ..Default::default()
                },
                tensors: vec![
                    tensor_meta("blk.0.ffn_gate_exps.weight", vec![H as u64, INTER as u64]),
                    tensor_meta("blk.0.ffn_up_exps.weight", vec![H as u64, INTER as u64]),
                    tensor_meta("blk.0.ffn_down_exps.weight", vec![H as u64, INTER as u64]),
                ],
                experts: ExpertLayout::default(),
                metadata: HashMap::new(),
                shard_paths: Vec::new(),
            };

            let mut backend = OxfLiveMoeBackend::open(&model, &oxf_path, 64, 4, 0.0, 4)?;
            let geom = *backend.geoms.get(&LAYER).unwrap();
            let prec = SlotPrecision::from_oxf_slot(backend.oxf.slot(LAYER, 0).unwrap(), &geom)?;

            // Seed expert 0 in VRAM and expert 1 in RAM.
            backend.vram.as_mut().unwrap().upload_expert_with_precision(
                ExpertKey { layer: LAYER, expert: 0 },
                &blobs[0],
                prec,
                &[],
                5,
            )?;
            let mut ram_buf = backend.cache.checkout_slot(PAYLOAD_LEN)?;
            ram_buf.as_mut_slice()[..PAYLOAD_LEN].copy_from_slice(&blobs[1]);
            assert!(backend
                .cache
                .insert_aligned_protecting(
                    ExpertKey { layer: LAYER, expert: 1 },
                    ram_buf,
                    PAYLOAD_LEN,
                    &[],
                )
                .is_none());

            let x: Vec<f32> = (0..H)
                .map(|j| 0.25 * (((j % 9) as f32) - 4.0))
                .collect();

            let mut stream: *mut std::ffi::c_void = std::ptr::null_mut();
            let mut d_x: *mut std::ffi::c_void = std::ptr::null_mut();
            let mut d_ids: *mut std::ffi::c_void = std::ptr::null_mut();
            let mut d_probs: *mut std::ffi::c_void = std::ptr::null_mut();
            let mut d_dst: *mut std::ffi::c_void = std::ptr::null_mut();
            unsafe {
                assert_eq!(cudaStreamCreate(&mut stream), 0);
                assert_eq!(cudaMalloc(&mut d_x, H * std::mem::size_of::<f32>()), 0);
                assert_eq!(cudaMalloc(&mut d_ids, N_USED * std::mem::size_of::<i32>()), 0);
                assert_eq!(cudaMalloc(&mut d_probs, N_EXPERT * std::mem::size_of::<f32>()), 0);
                assert_eq!(cudaMalloc(&mut d_dst, H * std::mem::size_of::<f32>()), 0);
            }

            let run_case = |backend: &mut OxfLiveMoeBackend,
                            ids: &[i32],
                            probs: &[f32]|
             -> Result<Vec<f32>> {
                crate::cuda_moe::cuda_h2d_sync(stream, &x, d_x as *mut f32)?;
                crate::cuda_moe::cuda_h2d_sync(stream, ids, d_ids as *mut i32)?;
                crate::cuda_moe::cuda_h2d_sync(stream, probs, d_probs as *mut f32)?;
                backend.forward_layer_cuda_direct(
                    LAYER,
                    d_x as *const f32,
                    d_ids as *const i32,
                    d_probs as *const f32,
                    d_dst as *mut f32,
                    stream,
                    ids.len(),
                    N_EXPERT,
                    1,
                    0.0,
                )?;
                let mut got = vec![0.0f32; H];
                crate::cuda_moe::cuda_d2h_sync(stream, d_dst as *const f32, &mut got)?;
                Ok(got)
            };

            let check_vs_cpu = |label: &str, got: &[f32], ids: &[i32], probs: &[f32]| -> Result<()> {
                let mut expected = vec![0.0f32; H];
                let w_sum: f32 = ids.iter().map(|&e| probs[e as usize]).sum();
                for &e in ids {
                    let w = probs[e as usize] / w_sum;
                    forward_expert(&blobs[e as usize], &geom, &x, w, &mut expected)?;
                }
                let (max_diff, max_mag) = got.iter().zip(expected.iter()).fold(
                    (0.0f32, 0.0f32),
                    |(md, mm), (a, b)| (md.max((a - b).abs()), mm.max(b.abs())),
                );
                let rel = max_diff / max_mag.max(1e-3);
                assert!(
                    rel < 5e-2,
                    "{label}: max_diff={max_diff:.6}, max_mag={max_mag:.6}, rel={rel:.6}"
                );
                Ok(())
            };

            let test_res = (|| -> Result<()> {
                // Case 1: Overlap path (VRAM hit 0 + RAM hit 1 + NVMe miss 2).
                let ids1 = [0i32, 1, 2];
                let probs1 = [0.5f32, 0.3, 0.2, 0.0];
                let out1 = run_case(&mut backend, &ids1, &probs1)?;
                check_vs_cpu("overlap (VRAM+RAM+miss)", &out1, &ids1, &probs1)?;

                // Case 2: Non-overlap all-resident hybrid path (0 VRAM + 1 RAM + 2 now cached).
                let ids2 = [0i32, 1, 2];
                let probs2 = [0.4f32, 0.4, 0.2, 0.0];
                let out2 = run_case(&mut backend, &ids2, &probs2)?;
                check_vs_cpu("all-resident hybrid", &out2, &ids2, &probs2)?;

                // Case 3: Pure VRAM path (expert 0 only, k=1).
                let ids3 = [0i32];
                let probs3 = [1.0f32, 0.0, 0.0, 0.0];
                let out3 = run_case(&mut backend, &ids3, &probs3)?;
                check_vs_cpu("pure VRAM", &out3, &ids3, &probs3)?;

                // Case 4: Non-overlap all-miss path (expert 3 only, k=1).
                let ids4 = [3i32];
                let probs4 = [0.0f32, 0.0, 0.0, 1.0];
                let out4 = run_case(&mut backend, &ids4, &probs4)?;
                check_vs_cpu("all-miss", &out4, &ids4, &probs4)?;

                assert!(backend.calls >= 4);
                Ok(())
            })();

            unsafe {
                let _ = cudaStreamSynchronize(stream);
                let _ = cudaFree(d_x);
                let _ = cudaFree(d_ids);
                let _ = cudaFree(d_probs);
                let _ = cudaFree(d_dst);
                let _ = cudaStreamDestroy(stream);
            }
            test_res
        })();

        let _ = std::fs::remove_file(&oxf_path);
        result
    }

    #[test]
    fn predict_router_q8_4row_avx2_matches_scalar_reference() {
        for &(n_expert, hidden_dim, top_k) in &[
            (1usize, 31usize, 1usize),
            (3, 64, 2),
            (7, 128, 4),
            (17, 256, 6),
            (256, 2048, 6),
        ] {
            let mut weights = vec![0.0f32; n_expert * hidden_dim];
            for (i, w) in weights.iter_mut().enumerate() {
                *w = (((i * 37 + 13) % 251) as f32 - 125.0) * 0.01;
            }
            let mut x = vec![0.0f32; hidden_dim];
            for (i, v) in x.iter_mut().enumerate() {
                *v = (((i * 53 + 7) % 199) as f32 - 99.0) * 0.02;
            }
            let router = QuantizedRouterWeights::from_f32(n_expert, hidden_dim, &weights);
            let mut got = Vec::new();
            predict_next_layer_experts_q8_into(&router, &x, top_k, &mut got);

            // Compute exact scalar reference over the same quantized x_q.
            let mut x_q = vec![0i8; hidden_dim];
            assert!(quantize_f32_to_i8_symmetric(&x, &mut x_q));
            let mut scores = vec![0.0f32; n_expert];
            for e in 0..n_expert {
                let row = &router.qs[e * hidden_dim..(e + 1) * hidden_dim];
                scores[e] = (dot_i8_scalar(row, &x_q) as f32) * router.scales[e];
            }
            let mut expected = Vec::new();
            select_top_k_into(&scores, top_k.min(n_expert), &mut expected);
            let expected: Vec<u32> = expected.into_iter().map(|id| id as u32).collect();
            assert_eq!(
                got, expected,
                "4-row AVX2 mismatch for n_expert={n_expert} hidden_dim={hidden_dim}"
            );
        }
    }

    #[test]
    fn lockfree_moe_thread_pool_handles_spin_and_sleep_wakeups() -> Result<()> {
        let geom = MoeGeometry {
            hidden_dim: QK_K,
            inter_dim: QK_K,
            gate_ttype: TTYPE_Q2_K,
            up_ttype: TTYPE_Q2_K,
            down_ttype: TTYPE_Q2_K,
        };
        let precision = SlotPrecision::from_uniform(&geom)?;
        let blob_len = precision.payload_len();
        let mut blobs: Vec<Vec<u8>> = Vec::new();
        for e in 0..4usize {
            let mut blob = vec![0u8; blob_len];
            for (blk_idx, blk) in blob.chunks_exact_mut(84).enumerate() {
                for (i, b) in blk[..80].iter_mut().enumerate() {
                    *b = ((i * 19 + blk_idx * 11 + e * 7 + 3) % 251) as u8;
                }
                // Valid small finite FP16 scales d = 0.0625 (0x2C00), dmin = 0.03125 (0x2800).
                blk[80..82].copy_from_slice(&0x2C00u16.to_le_bytes());
                blk[82..84].copy_from_slice(&0x2800u16.to_le_bytes());
            }
            blobs.push(blob);
        }
        let entries: Vec<ExpertInput> = blobs
            .iter()
            .enumerate()
            .map(|(i, b)| ExpertInput {
                addr: b.as_ptr() as usize,
                len: b.len(),
                weight: 0.25 + 0.05 * i as f32,
                precision,
            })
            .collect();
        let x: Vec<f32> = (0..QK_K).map(|i| ((i as f32) - 128.0) * 0.01).collect();

        let mut ref_pool = MoeThreadPool::new(1, QK_K, QK_K);
        let mut ref_row = vec![0.0f32; QK_K];
        ref_pool.run(&entries[..2], &geom, &x, &mut ref_row)?;
        let mut ref_exp = vec![0.0f32; QK_K];
        ref_pool.run(&entries[..4], &geom, &x, &mut ref_exp)?;

        let mut pool = MoeThreadPool::new(4, QK_K, QK_K);
        // Rapid consecutive runs (spin-wake path) + pause (sleep-wake Dekker path).
        for iter in 0..6 {
            if iter == 3 {
                std::thread::sleep(Duration::from_millis(5));
            }
            let mut out_row = vec![0.0f32; QK_K];
            pool.run(&entries[..2], &geom, &x, &mut out_row)?;
            let mut out_exp = vec![0.0f32; QK_K];
            pool.run(&entries[..4], &geom, &x, &mut out_exp)?;
            for i in 0..QK_K {
                assert!((out_row[i] - ref_row[i]).abs() < 1e-4, "row mismatch at {i}");
                assert!((out_exp[i] - ref_exp[i]).abs() < 1e-4, "exp mismatch at {i}");
            }
        }
        Ok(())
    }
}
