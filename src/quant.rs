//! Bit-exact pure-Rust dequantizers and fused mat-vec dot products for the
//! Q4_K and IQ3_S block quantization formats used by ggml.

use anyhow::{bail, Result};

pub const QK_K: usize = 256;
pub const BLOCK_Q4_K_BYTES: usize = 144;
pub const BLOCK_IQ3_S_BYTES: usize = 110;

pub const TTYPE_Q3_K: u32 = 11;
/// 32-byte `hmask` + 64-byte `qs` + 12-byte packed 6-bit `scales` + 2-byte f16 `d`.
pub const BLOCK_Q3_K_BYTES: usize = 110;

pub const TTYPE_Q4_K: u32 = 12;
pub const TTYPE_IQ3_S: u32 = 21;

pub const TTYPE_Q5_K: u32 = 13;
/// 2-byte f16 `d` + 2-byte f16 `dmin` + 12-byte `scales` + 32-byte `qh` + 128-byte `qs`.
pub const BLOCK_Q5_K_BYTES: usize = 176;

pub const TTYPE_Q6_K: u32 = 14;
/// 128-byte `ql` + 64-byte `qh` + 16 x i8 `scales` + 2-byte f16 `d`.
pub const BLOCK_Q6_K_BYTES: usize = 210;

pub const TTYPE_Q8_0: u32 = 8;
pub const QK8_0: usize = 32;
/// 2-byte f16 `d` + 32 x i8 `qs`.
pub const BLOCK_Q8_0_BYTES: usize = 34;

pub const TTYPE_IQ4_XS: u32 = 23;
/// 2-byte f16 `d` + 2-byte u16 `scales_h` + 4-byte `scales_l[4]` + 128-byte `qs[128]`.
pub const BLOCK_IQ4_XS_BYTES: usize = 136;
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Exact IEEE-754 binary16 -> binary32 conversion, including subnormals.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;

    match exp {
        0 => {
            if frac == 0 {
                f32::from_bits(sign)
            } else {
                // Binary16 subnormal: frac * 2^-24. This product is exact in f32.
                let scale = f32::from_bits((127 - 24) << 23);
                let mag = (frac as f32) * scale;
                f32::from_bits(mag.to_bits() | sign)
            }
        }
        0x1f => {
            if frac == 0 {
                f32::from_bits(sign | 0x7f80_0000)
            } else {
                // Preserve payload and return a quiet NaN.
                f32::from_bits(sign | 0x7fc0_0000 | (frac << 13))
            }
        }
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13)),
    }
}

#[inline]
fn load_f16(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub const IQ3S_GRID: [u32; 512] = [
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
];

#[inline]
fn grid_byte(grid: u32, j: usize) -> f32 {
    ((grid >> (8 * j)) & 0xff) as f32
}

/// Dequantize `src.len() / 144` Q4_K blocks into `dst`.
pub fn dequantize_row_q4_k(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len() % BLOCK_Q4_K_BYTES,
        0,
        "Q4_K source length must be a multiple of {BLOCK_Q4_K_BYTES}"
    );
    let nb = src.len() / BLOCK_Q4_K_BYTES;
    assert_eq!(
        dst.len(),
        nb * QK_K,
        "Q4_K destination length must equal blocks * {QK_K}"
    );

    for b in 0..nb {
        let block = &src[b * BLOCK_Q4_K_BYTES..(b + 1) * BLOCK_Q4_K_BYTES];
        let out = &mut dst[b * QK_K..(b + 1) * QK_K];

        let d = load_f16(&block[0..2]);
        let min = load_f16(&block[2..4]);
        let scales = &block[4..16];
        let qs = &block[16..144];

        let mut qoff = 0usize;
        let mut is = 0usize;
        let mut o = 0usize;
        for _chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * sc1 as f32;
            let min1 = min * m1 as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let min2 = min * m2 as f32;

            for l in 0..32 {
                out[o + l] = d1 * ((qs[qoff + l] & 0x0f) as f32) - min1;
            }
            for l in 0..32 {
                out[o + 32 + l] = d2 * ((qs[qoff + l] >> 4) as f32) - min2;
            }
            qoff += 32;
            o += 64;
            is += 2;
        }
    }
}

/// Dequantize `src.len() / 110` IQ3_S blocks into `dst`.
pub fn dequantize_row_iq3_s(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len() % BLOCK_IQ3_S_BYTES,
        0,
        "IQ3_S source length must be a multiple of {BLOCK_IQ3_S_BYTES}"
    );
    let nb = src.len() / BLOCK_IQ3_S_BYTES;
    assert_eq!(
        dst.len(),
        nb * QK_K,
        "IQ3_S destination length must equal blocks * {QK_K}"
    );

    for b in 0..nb {
        let block = &src[b * BLOCK_IQ3_S_BYTES..(b + 1) * BLOCK_IQ3_S_BYTES];
        let out = &mut dst[b * QK_K..(b + 1) * QK_K];

        let d = load_f16(&block[0..2]);
        let qs = &block[2..66];
        let qh = &block[66..74];
        let signs = &block[74..106];
        let scales = &block[106..110];

        let mut qs_off = 0usize;
        let mut qh_off = 0usize;
        let mut signs_off = 0usize;
        let mut out_off = 0usize;

        for ib32 in (0..8usize).step_by(2) {
            let sc = scales[ib32 / 2];
            let db1 = d * (1 + 2 * (sc & 0x0f) as i32) as f32;
            let db2 = d * (1 + 2 * (sc >> 4) as i32) as f32;

            let qh0 = qh[qh_off] as usize;
            for l in 0..4 {
                let idx1 =
                    qs[qs_off + 2 * l] as usize | ((qh0 << (8 - 2 * l)) & 256);
                let idx2 =
                    qs[qs_off + 2 * l + 1] as usize | ((qh0 << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[idx1];
                let g2 = IQ3S_GRID[idx2];
                let sign = signs[signs_off + l];
                for j in 0..4 {
                    let s1 = if sign & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                    let s2 = if sign & (1u8 << (j + 4)) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    out[out_off + j] = db1 * grid_byte(g1, j) * s1;
                    out[out_off + j + 4] = db1 * grid_byte(g2, j) * s2;
                }
                out_off += 8;
            }
            qs_off += 8;
            signs_off += 4;

            let qh1 = qh[qh_off + 1] as usize;
            for l in 0..4 {
                let idx1 =
                    qs[qs_off + 2 * l] as usize | ((qh1 << (8 - 2 * l)) & 256);
                let idx2 =
                    qs[qs_off + 2 * l + 1] as usize | ((qh1 << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[idx1];
                let g2 = IQ3S_GRID[idx2];
                let sign = signs[signs_off + l];
                for j in 0..4 {
                    let s1 = if sign & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                    let s2 = if sign & (1u8 << (j + 4)) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    out[out_off + j] = db2 * grid_byte(g1, j) * s1;
                    out[out_off + j + 4] = db2 * grid_byte(g2, j) * s2;
                }
                out_off += 8;
            }
            qh_off += 2;
            qs_off += 8;
            signs_off += 4;
        }
    }
}

/// Dequantize `src.len() / 136` IQ4_XS blocks into `dst`.
#[allow(dead_code)]
pub fn dequantize_iq4_xs(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len() % BLOCK_IQ4_XS_BYTES,
        0,
        "IQ4_XS source length must be a multiple of {BLOCK_IQ4_XS_BYTES}"
    );
    let nb = src.len() / BLOCK_IQ4_XS_BYTES;
    assert_eq!(
        dst.len(),
        nb * QK_K,
        "IQ4_XS destination length must equal blocks * {QK_K}"
    );

    for b in 0..nb {
        let block = &src[b * BLOCK_IQ4_XS_BYTES..(b + 1) * BLOCK_IQ4_XS_BYTES];
        let out = &mut dst[b * QK_K..(b + 1) * QK_K];

        let d = load_f16(&block[0..2]);
        let scales_h = u16::from_le_bytes([block[2], block[3]]);
        let scales_l = &block[4..8];
        let qs = &block[8..136];

        for ib in 0..8usize {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * ((ls - 32) as f32);
            for j in 0..16usize {
                let q = qs[ib * 16 + j];
                out[ib * 32 + j] = dl * KVALUES_IQ4NL[(q & 0x0f) as usize] as f32;
                out[ib * 32 + j + 16] = dl * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
            }
        }
    }
}

/// Dequantize `src.len() / 34` Q8_0 blocks into `dst`.
#[allow(dead_code)]
pub fn dequantize_q8_0(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len() % BLOCK_Q8_0_BYTES,
        0,
        "Q8_0 source length must be a multiple of {BLOCK_Q8_0_BYTES}"
    );
    let nb = src.len() / BLOCK_Q8_0_BYTES;
    assert_eq!(
        dst.len(),
        nb * QK8_0,
        "Q8_0 destination length must equal blocks * {QK8_0}"
    );

    for b in 0..nb {
        let block = &src[b * BLOCK_Q8_0_BYTES..(b + 1) * BLOCK_Q8_0_BYTES];
        let out = &mut dst[b * QK8_0..(b + 1) * QK8_0];
        let d = load_f16(&block[0..2]);
        for j in 0..QK8_0 {
            out[j] = d * (block[2 + j] as i8) as f32;
        }
    }
}

/// Unpack the 12 packed scale bytes of a Q3_K block into 16 six-bit scales,
/// exactly mirroring the `aux` bit shuffling in `dequantize_row_q3_K`.
#[inline]
fn q3_k_scales(block: &[u8]) -> [u8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;

    let aux0 = u32::from_le_bytes([block[96], block[97], block[98], block[99]]);
    let aux1 = u32::from_le_bytes([block[100], block[101], block[102], block[103]]);
    let tmp = u32::from_le_bytes([block[104], block[105], block[106], block[107]]);

    let a0 = (aux0 & KMASK2) | (((tmp >> 0) & KMASK1) << 4);
    let a1 = (aux1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let a2 = ((aux0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    let a3 = ((aux1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);

    let mut scales = [0u8; 16];
    scales[0..4].copy_from_slice(&a0.to_le_bytes());
    scales[4..8].copy_from_slice(&a1.to_le_bytes());
    scales[8..12].copy_from_slice(&a2.to_le_bytes());
    scales[12..16].copy_from_slice(&a3.to_le_bytes());
    scales
}

/// Dequantize `src.len() / 110` Q3_K blocks into `dst`.
pub fn dequantize_row_q3_k(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len() % BLOCK_Q3_K_BYTES,
        0,
        "Q3_K source length must be a multiple of {BLOCK_Q3_K_BYTES}"
    );
    let nb = src.len() / BLOCK_Q3_K_BYTES;
    assert_eq!(
        dst.len(),
        nb * QK_K,
        "Q3_K destination length must equal blocks * {QK_K}"
    );

    for b in 0..nb {
        let block = &src[b * BLOCK_Q3_K_BYTES..(b + 1) * BLOCK_Q3_K_BYTES];
        let out = &mut dst[b * QK_K..(b + 1) * QK_K];

        let d_all = load_f16(&block[108..110]);
        let hm = &block[0..32];
        let q = &block[32..96];
        let scales = q3_k_scales(block);

        let mut is = 0usize;
        let mut o = 0usize;
        let mut m = 1u8;
        for half in 0..2usize {
            let mut shift = 0u32;
            for _j in 0..4 {
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = ((q[half * 32 + l] >> shift) & 3) as i32;
                    let sub = if hm[l] & m != 0 { 0 } else { 4 };
                    out[o] = dl * (qv - sub) as f32;
                    o += 1;
                }

                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = ((q[half * 32 + l + 16] >> shift) & 3) as i32;
                    let sub = if hm[l + 16] & m != 0 { 0 } else { 4 };
                    out[o] = dl * (qv - sub) as f32;
                    o += 1;
                }

                shift += 2;
                m <<= 1;
            }
        }
    }
}

/// Dequantize `src.len() / 176` Q5_K blocks into `dst`.
pub fn dequantize_row_q5_k(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len() % BLOCK_Q5_K_BYTES,
        0,
        "Q5_K source length must be a multiple of {BLOCK_Q5_K_BYTES}"
    );
    let nb = src.len() / BLOCK_Q5_K_BYTES;
    assert_eq!(
        dst.len(),
        nb * QK_K,
        "Q5_K destination length must equal blocks * {QK_K}"
    );

    for b in 0..nb {
        let block = &src[b * BLOCK_Q5_K_BYTES..(b + 1) * BLOCK_Q5_K_BYTES];
        let out = &mut dst[b * QK_K..(b + 1) * QK_K];

        let d = load_f16(&block[0..2]);
        let min = load_f16(&block[2..4]);
        let scales = &block[4..16];
        let qh = &block[16..48];
        let qs = &block[48..176];

        let mut qoff = 0usize;
        let mut is = 0usize;
        let mut o = 0usize;
        for chunk in 0..4usize {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * sc1 as f32;
            let min1 = min * m1 as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let min2 = min * m2 as f32;

            let bit1 = 1u8 << (2 * chunk);
            let bit2 = 1u8 << (2 * chunk + 1);
            for l in 0..32 {
                let hi = if qh[l] & bit1 != 0 { 16 } else { 0 };
                out[o + l] = d1 * ((qs[qoff + l] & 0x0f) as f32 + hi as f32) - min1;
            }
            for l in 0..32 {
                let hi = if qh[l] & bit2 != 0 { 16 } else { 0 };
                out[o + 32 + l] = d2 * ((qs[qoff + l] >> 4) as f32 + hi as f32) - min2;
            }
            qoff += 32;
            o += 64;
            is += 2;
        }
    }
}

/// Dequantize `src.len() / 210` Q6_K blocks into `dst`.
pub fn dequantize_row_q6_k(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len() % BLOCK_Q6_K_BYTES,
        0,
        "Q6_K source length must be a multiple of {BLOCK_Q6_K_BYTES}"
    );
    let nb = src.len() / BLOCK_Q6_K_BYTES;
    assert_eq!(
        dst.len(),
        nb * QK_K,
        "Q6_K destination length must equal blocks * {QK_K}"
    );

    for b in 0..nb {
        let block = &src[b * BLOCK_Q6_K_BYTES..(b + 1) * BLOCK_Q6_K_BYTES];
        let out = &mut dst[b * QK_K..(b + 1) * QK_K];

        let d = load_f16(&block[208..210]);
        let ql = &block[0..128];
        let qh = &block[128..192];
        let sc = &block[192..208];

        let mut o = 0usize;
        let mut ql_off = 0usize;
        let mut qh_off = 0usize;
        let mut sc_off = 0usize;
        for _half in 0..2usize {
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[ql_off + l] & 0x0f) as i32
                    | (((qh[qh_off + l] >> 0) & 3) as i32) << 4)
                    - 32;
                let q2 = ((ql[ql_off + l + 32] & 0x0f) as i32
                    | (((qh[qh_off + l] >> 2) & 3) as i32) << 4)
                    - 32;
                let q3 = ((ql[ql_off + l] >> 4) as i32
                    | (((qh[qh_off + l] >> 4) & 3) as i32) << 4)
                    - 32;
                let q4 = ((ql[ql_off + l + 32] >> 4) as i32
                    | (((qh[qh_off + l] >> 6) & 3) as i32) << 4)
                    - 32;

                out[o + l] = d * (sc[sc_off + is] as i8) as f32 * q1 as f32;
                out[o + l + 32] = d * (sc[sc_off + is + 2] as i8) as f32 * q2 as f32;
                out[o + l + 64] = d * (sc[sc_off + is + 4] as i8) as f32 * q3 as f32;
                out[o + l + 96] = d * (sc[sc_off + is + 6] as i8) as f32 * q4 as f32;
            }
            o += 128;
            ql_off += 64;
            qh_off += 32;
            sc_off += 8;
        }
    }
}

/// Scalar fused Q4_K dot product (dequantizes on the fly).
pub fn vec_dot_q4_k_f32_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len() % BLOCK_Q4_K_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_Q4_K_BYTES;
    assert_eq!(x.len(), nb * QK_K);

    let mut sum = 0.0f32;
    for b in 0..nb {
        let block = &row_bytes[b * BLOCK_Q4_K_BYTES..(b + 1) * BLOCK_Q4_K_BYTES];
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        let d = load_f16(&block[0..2]);
        let min = load_f16(&block[2..4]);
        let scales = &block[4..16];
        let qs = &block[16..144];

        let mut qoff = 0usize;
        let mut is = 0usize;
        let mut o = 0usize;
        for _chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * sc1 as f32;
            let min1 = min * m1 as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let min2 = min * m2 as f32;

            for l in 0..32 {
                let y = d1 * ((qs[qoff + l] & 0x0f) as f32) - min1;
                sum += y * xb[o + l];
            }
            for l in 0..32 {
                let y = d2 * ((qs[qoff + l] >> 4) as f32) - min2;
                sum += y * xb[o + 32 + l];
            }
            qoff += 32;
            o += 64;
            is += 2;
        }
    }
    sum
}

/// Scalar fused IQ3_S dot product (dequantizes on the fly).
pub fn vec_dot_iq3_s_f32_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len() % BLOCK_IQ3_S_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_IQ3_S_BYTES;
    assert_eq!(x.len(), nb * QK_K);

    let mut sum = 0.0f32;
    for b in 0..nb {
        let block = &row_bytes[b * BLOCK_IQ3_S_BYTES..(b + 1) * BLOCK_IQ3_S_BYTES];
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        let d = load_f16(&block[0..2]);
        let qs = &block[2..66];
        let qh = &block[66..74];
        let signs = &block[74..106];
        let scales = &block[106..110];

        let mut qs_off = 0usize;
        let mut qh_off = 0usize;
        let mut signs_off = 0usize;
        let mut o = 0usize;

        for ib32 in (0..8usize).step_by(2) {
            let sc = scales[ib32 / 2];
            let db1 = d * (1 + 2 * (sc & 0x0f) as i32) as f32;
            let db2 = d * (1 + 2 * (sc >> 4) as i32) as f32;

            let qh0 = qh[qh_off] as usize;
            for l in 0..4 {
                let idx1 = qs[qs_off + 2 * l] as usize | ((qh0 << (8 - 2 * l)) & 256);
                let idx2 =
                    qs[qs_off + 2 * l + 1] as usize | ((qh0 << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[idx1];
                let g2 = IQ3S_GRID[idx2];
                let sign = signs[signs_off + l];
                let mut y = [0.0f32; 8];
                for j in 0..4 {
                    let s1 = if sign & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                    let s2 = if sign & (1u8 << (j + 4)) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y[j] = db1 * grid_byte(g1, j) * s1;
                    y[j + 4] = db1 * grid_byte(g2, j) * s2;
                }
                for j in 0..8 {
                    sum += y[j] * xb[o + j];
                }
                o += 8;
            }
            qs_off += 8;
            signs_off += 4;

            let qh1 = qh[qh_off + 1] as usize;
            for l in 0..4 {
                let idx1 = qs[qs_off + 2 * l] as usize | ((qh1 << (8 - 2 * l)) & 256);
                let idx2 =
                    qs[qs_off + 2 * l + 1] as usize | ((qh1 << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[idx1];
                let g2 = IQ3S_GRID[idx2];
                let sign = signs[signs_off + l];
                let mut y = [0.0f32; 8];
                for j in 0..4 {
                    let s1 = if sign & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                    let s2 = if sign & (1u8 << (j + 4)) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    y[j] = db2 * grid_byte(g1, j) * s1;
                    y[j + 4] = db2 * grid_byte(g2, j) * s2;
                }
                for j in 0..8 {
                    sum += y[j] * xb[o + j];
                }
                o += 8;
            }
            qh_off += 2;
            qs_off += 8;
            signs_off += 4;
        }
    }
    sum
}

/// Scalar fused IQ4_XS dot product (dequantizes on the fly).
pub fn vec_dot_iq4_xs_f32_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len() % BLOCK_IQ4_XS_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_IQ4_XS_BYTES;
    assert_eq!(x.len(), nb * QK_K);

    let mut sum = 0.0f32;
    for b in 0..nb {
        let block = &row_bytes[b * BLOCK_IQ4_XS_BYTES..(b + 1) * BLOCK_IQ4_XS_BYTES];
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        let d = load_f16(&block[0..2]);
        let scales_h = u16::from_le_bytes([block[2], block[3]]);
        let scales_l = &block[4..8];
        let qs = &block[8..136];

        for ib in 0..8usize {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * ((ls - 32) as f32);
            for j in 0..16usize {
                let q = qs[ib * 16 + j];
                let lo = KVALUES_IQ4NL[(q & 0x0f) as usize] as f32;
                let hi = KVALUES_IQ4NL[(q >> 4) as usize] as f32;
                sum += dl * lo * xb[ib * 32 + j];
                sum += dl * hi * xb[ib * 32 + j + 16];
            }
        }
    }
    sum
}

/// Scalar fused Q8_0 dot product (dequantizes on the fly).
pub fn vec_dot_q8_0_f32_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len() % BLOCK_Q8_0_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_Q8_0_BYTES;
    assert_eq!(x.len(), nb * QK8_0);

    let mut sum = 0.0f32;
    for b in 0..nb {
        let block = &row_bytes[b * BLOCK_Q8_0_BYTES..(b + 1) * BLOCK_Q8_0_BYTES];
        let xb = &x[b * QK8_0..(b + 1) * QK8_0];
        let d = load_f16(&block[0..2]);
        for j in 0..QK8_0 {
            sum += (d * (block[2 + j] as i8) as f32) * xb[j];
        }
    }
    sum
}

/// Scalar fused Q3_K dot product (dequantizes on the fly).
pub fn vec_dot_q3_k_f32_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len() % BLOCK_Q3_K_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_Q3_K_BYTES;
    assert_eq!(x.len(), nb * QK_K);

    let mut sum = 0.0f32;
    for b in 0..nb {
        let block = &row_bytes[b * BLOCK_Q3_K_BYTES..(b + 1) * BLOCK_Q3_K_BYTES];
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        let d_all = load_f16(&block[108..110]);
        let hm = &block[0..32];
        let q = &block[32..96];
        let scales = q3_k_scales(block);

        let mut is = 0usize;
        let mut o = 0usize;
        let mut m = 1u8;
        for half in 0..2usize {
            let mut shift = 0u32;
            for _j in 0..4 {
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = ((q[half * 32 + l] >> shift) & 3) as i32;
                    let sub = if hm[l] & m != 0 { 0 } else { 4 };
                    sum += (dl * (qv - sub) as f32) * xb[o];
                    o += 1;
                }

                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = ((q[half * 32 + l + 16] >> shift) & 3) as i32;
                    let sub = if hm[l + 16] & m != 0 { 0 } else { 4 };
                    sum += (dl * (qv - sub) as f32) * xb[o];
                    o += 1;
                }

                shift += 2;
                m <<= 1;
            }
        }
    }
    sum
}

/// Scalar fused Q5_K dot product (dequantizes on the fly).
pub fn vec_dot_q5_k_f32_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len() % BLOCK_Q5_K_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_Q5_K_BYTES;
    assert_eq!(x.len(), nb * QK_K);

    let mut sum = 0.0f32;
    for b in 0..nb {
        let block = &row_bytes[b * BLOCK_Q5_K_BYTES..(b + 1) * BLOCK_Q5_K_BYTES];
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        let d = load_f16(&block[0..2]);
        let min = load_f16(&block[2..4]);
        let scales = &block[4..16];
        let qh = &block[16..48];
        let qs = &block[48..176];

        let mut qoff = 0usize;
        let mut is = 0usize;
        let mut o = 0usize;
        for chunk in 0..4usize {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * sc1 as f32;
            let min1 = min * m1 as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let min2 = min * m2 as f32;

            let bit1 = 1u8 << (2 * chunk);
            let bit2 = 1u8 << (2 * chunk + 1);
            for l in 0..32 {
                let hi = if qh[l] & bit1 != 0 { 16 } else { 0 };
                sum += (d1 * ((qs[qoff + l] & 0x0f) as f32 + hi as f32) - min1) * xb[o + l];
            }
            for l in 0..32 {
                let hi = if qh[l] & bit2 != 0 { 16 } else { 0 };
                sum +=
                    (d2 * ((qs[qoff + l] >> 4) as f32 + hi as f32) - min2) * xb[o + 32 + l];
            }
            qoff += 32;
            o += 64;
            is += 2;
        }
    }
    sum
}

/// Scalar fused Q6_K dot product (dequantizes on the fly).
pub fn vec_dot_q6_k_f32_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len() % BLOCK_Q6_K_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_Q6_K_BYTES;
    assert_eq!(x.len(), nb * QK_K);

    let mut sum = 0.0f32;
    for b in 0..nb {
        let block = &row_bytes[b * BLOCK_Q6_K_BYTES..(b + 1) * BLOCK_Q6_K_BYTES];
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        let d = load_f16(&block[208..210]);
        let ql = &block[0..128];
        let qh = &block[128..192];
        let sc = &block[192..208];

        let mut o = 0usize;
        let mut ql_off = 0usize;
        let mut qh_off = 0usize;
        let mut sc_off = 0usize;
        for _half in 0..2usize {
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[ql_off + l] & 0x0f) as i32
                    | (((qh[qh_off + l] >> 0) & 3) as i32) << 4)
                    - 32;
                let q2 = ((ql[ql_off + l + 32] & 0x0f) as i32
                    | (((qh[qh_off + l] >> 2) & 3) as i32) << 4)
                    - 32;
                let q3 = ((ql[ql_off + l] >> 4) as i32
                    | (((qh[qh_off + l] >> 4) & 3) as i32) << 4)
                    - 32;
                let q4 = ((ql[ql_off + l + 32] >> 4) as i32
                    | (((qh[qh_off + l] >> 6) & 3) as i32) << 4)
                    - 32;

                sum += (d * (sc[sc_off + is] as i8) as f32 * q1 as f32) * xb[o + l];
                sum += (d * (sc[sc_off + is + 2] as i8) as f32 * q2 as f32) * xb[o + l + 32];
                sum += (d * (sc[sc_off + is + 4] as i8) as f32 * q3 as f32) * xb[o + l + 64];
                sum += (d * (sc[sc_off + is + 6] as i8) as f32 * q4 as f32) * xb[o + l + 96];
            }
            o += 128;
            ql_off += 64;
            qh_off += 32;
            sc_off += 8;
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(acc: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(sum, sum);
    let sum2 = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_shuffle_ps(sum2, sum2, 1);
    _mm_cvtss_f32(_mm_add_ss(sum2, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_q4_k_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    assert_eq!(row_bytes.len() % BLOCK_Q4_K_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_Q4_K_BYTES;
    assert_eq!(x.len(), nb * QK_K);

    let nibble_mask = _mm256_set1_epi32(0x0f);
    let mut acc = _mm256_setzero_ps();

    for b in 0..nb {
        let block = &row_bytes[b * BLOCK_Q4_K_BYTES..(b + 1) * BLOCK_Q4_K_BYTES];
        let base = b * QK_K;
        let d = load_f16(&block[0..2]);
        let min = load_f16(&block[2..4]);
        let scales = &block[4..16];
        let qs = &block[16..144];

        let mut qoff = 0usize;
        let mut is = 0usize;
        let mut o = 0usize;
        for _chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * sc1 as f32;
            let min1 = min * m1 as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let min2 = min * m2 as f32;

            let vd1 = _mm256_set1_ps(d1);
            let vm1 = _mm256_set1_ps(min1);
            let vd2 = _mm256_set1_ps(d2);
            let vm2 = _mm256_set1_ps(min2);

            for g in 0..4 {
                let p = qs.as_ptr().add(qoff + g * 8);
                let bytes = _mm_loadl_epi64(p as *const __m128i);
                let vals = _mm256_cvtepu8_epi32(bytes);
                let lo = _mm256_and_si256(vals, nibble_mask);
                let hi = _mm256_and_si256(_mm256_srli_epi32(vals, 4), nibble_mask);
                let qlo = _mm256_cvtepi32_ps(lo);
                let qhi = _mm256_cvtepi32_ps(hi);

                let ylo = _mm256_fmsub_ps(vd1, qlo, vm1);
                let xlo = _mm256_loadu_ps(x.as_ptr().add(base + o + g * 8));
                acc = _mm256_fmadd_ps(ylo, xlo, acc);

                let yhi = _mm256_fmsub_ps(vd2, qhi, vm2);
                let xhi = _mm256_loadu_ps(x.as_ptr().add(base + o + 32 + g * 8));
                acc = _mm256_fmadd_ps(yhi, xhi, acc);
            }
            qoff += 32;
            o += 64;
            is += 2;
        }
    }

    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_iq3_s_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    assert_eq!(row_bytes.len() % BLOCK_IQ3_S_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_IQ3_S_BYTES;
    assert_eq!(x.len(), nb * QK_K);

    let bit_masks = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let sign_bit = _mm256_set1_epi32(0x8000_0000u32 as i32);
    let zero = _mm256_setzero_si256();
    let mut acc = _mm256_setzero_ps();

    for b in 0..nb {
        let block = &row_bytes[b * BLOCK_IQ3_S_BYTES..(b + 1) * BLOCK_IQ3_S_BYTES];
        let base = b * QK_K;
        let d = load_f16(&block[0..2]);
        let qs = &block[2..66];
        let qh = &block[66..74];
        let signs = &block[74..106];
        let scales = &block[106..110];

        let mut qs_off = 0usize;
        let mut qh_off = 0usize;
        let mut signs_off = 0usize;
        let mut o = 0usize;

        for ib32 in (0..8usize).step_by(2) {
            let sc = scales[ib32 / 2];
            let db1 = d * (1 + 2 * (sc & 0x0f) as i32) as f32;
            let db2 = d * (1 + 2 * (sc >> 4) as i32) as f32;
            let vdb1 = _mm256_set1_ps(db1);
            let vdb2 = _mm256_set1_ps(db2);

            let qh0 = qh[qh_off] as usize;
            for l in 0..4 {
                let idx1 = qs[qs_off + 2 * l] as usize | ((qh0 << (8 - 2 * l)) & 256);
                let idx2 =
                    qs[qs_off + 2 * l + 1] as usize | ((qh0 << (7 - 2 * l)) & 256);
                let g1 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(IQ3S_GRID[idx1] as i32));
                let g2 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(IQ3S_GRID[idx2] as i32));
                let gv = _mm256_inserti128_si256(_mm256_castsi128_si256(g1), g2, 1);
                let gf = _mm256_cvtepi32_ps(gv);

                let s = _mm256_set1_epi32(signs[signs_off + l] as i32);
                let bits = _mm256_and_si256(s, bit_masks);
                let unset = _mm256_cmpeq_epi32(bits, zero);
                let sgn = _mm256_andnot_si256(unset, sign_bit);
                let signed = _mm256_castsi256_ps(_mm256_xor_si256(
                    _mm256_castps_si256(gf),
                    sgn,
                ));
                let scaled = _mm256_mul_ps(signed, vdb1);
                let xv = _mm256_loadu_ps(x.as_ptr().add(base + o));
                acc = _mm256_fmadd_ps(scaled, xv, acc);
                o += 8;
            }
            qs_off += 8;
            signs_off += 4;

            let qh1 = qh[qh_off + 1] as usize;
            for l in 0..4 {
                let idx1 = qs[qs_off + 2 * l] as usize | ((qh1 << (8 - 2 * l)) & 256);
                let idx2 =
                    qs[qs_off + 2 * l + 1] as usize | ((qh1 << (7 - 2 * l)) & 256);
                let g1 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(IQ3S_GRID[idx1] as i32));
                let g2 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(IQ3S_GRID[idx2] as i32));
                let gv = _mm256_inserti128_si256(_mm256_castsi128_si256(g1), g2, 1);
                let gf = _mm256_cvtepi32_ps(gv);

                let s = _mm256_set1_epi32(signs[signs_off + l] as i32);
                let bits = _mm256_and_si256(s, bit_masks);
                let unset = _mm256_cmpeq_epi32(bits, zero);
                let sgn = _mm256_andnot_si256(unset, sign_bit);
                let signed = _mm256_castsi256_ps(_mm256_xor_si256(
                    _mm256_castps_si256(gf),
                    sgn,
                ));
                let scaled = _mm256_mul_ps(signed, vdb2);
                let xv = _mm256_loadu_ps(x.as_ptr().add(base + o));
                acc = _mm256_fmadd_ps(scaled, xv, acc);
                o += 8;
            }
            qh_off += 2;
            qs_off += 8;
            signs_off += 4;
        }
    }

    hsum256_ps(acc)
}

/// AVX2 Q3_K f32 dot product (dequantizes 8 weights per vector step).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_q3_k_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    assert_eq!(row_bytes.len() % BLOCK_Q3_K_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_Q3_K_BYTES;
    assert_eq!(x.len(), nb * QK_K);

    let nibble2 = _mm256_set1_epi32(3);
    let four = _mm256_set1_epi32(4);
    let zero = _mm256_setzero_si256();
    let mut acc = _mm256_setzero_ps();

    for b in 0..nb {
        let block = &row_bytes[b * BLOCK_Q3_K_BYTES..(b + 1) * BLOCK_Q3_K_BYTES];
        let base = b * QK_K;
        let d = load_f16(&block[108..110]);
        let scales = q3_k_scales(block);
        let hm = block.as_ptr();
        let q = block.as_ptr().add(32);
        let x_ptr = x.as_ptr();

        let mut o = 0usize;
        let mut m = 1i32;
        for half in 0..2usize {
            let mut shift = 0i32;
            for j in 0..4usize {
                let dl1 = d * (scales[half * 8 + 2 * j] as i32 - 32) as f32;
                let dl2 = d * (scales[half * 8 + 2 * j + 1] as i32 - 32) as f32;
                let vbit = _mm256_set1_epi32(m);
                for sub in 0..2usize {
                    let vd = if sub == 0 {
                        _mm256_set1_ps(dl1)
                    } else {
                        _mm256_set1_ps(dl2)
                    };
                    for g in 0..2usize {
                        let l = g * 8;
                        let qbytes = _mm_loadl_epi64(
                            q.add(half * 32 + sub * 16 + l) as *const __m128i
                        );
                        let vals = _mm256_cvtepu8_epi32(qbytes);
                        let qv = _mm256_and_si256(
                            _mm256_srlv_epi32(vals, _mm256_set1_epi32(shift)),
                            nibble2,
                        );
                        let hbytes =
                            _mm_loadl_epi64(hm.add(sub * 16 + l) as *const __m128i);
                        let hv = _mm256_cvtepu8_epi32(hbytes);
                        let unset =
                            _mm256_cmpeq_epi32(_mm256_and_si256(hv, vbit), zero);
                        let sub4 = _mm256_and_si256(unset, four);
                        let qf = _mm256_cvtepi32_ps(_mm256_sub_epi32(qv, sub4));
                        let xv = _mm256_loadu_ps(x_ptr.add(base + o));
                        acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, qf), xv, acc);
                        o += 8;
                    }
                }
                shift += 2;
                m <<= 1;
            }
        }
    }

    hsum256_ps(acc)
}

/// AVX2 Q5_K f32 dot product (dequantizes 8 weights per vector step).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_q5_k_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    assert_eq!(row_bytes.len() % BLOCK_Q5_K_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_Q5_K_BYTES;
    assert_eq!(x.len(), nb * QK_K);

    let nibble = _mm256_set1_epi32(0x0f);
    let sixteen = _mm256_set1_epi32(16);
    let zero = _mm256_setzero_si256();
    let mut acc = _mm256_setzero_ps();

    for b in 0..nb {
        let block = &row_bytes[b * BLOCK_Q5_K_BYTES..(b + 1) * BLOCK_Q5_K_BYTES];
        let base = b * QK_K;
        let d = load_f16(&block[0..2]);
        let min = load_f16(&block[2..4]);
        let scales = &block[4..16];
        let qh = block.as_ptr().add(16);
        let qs = block.as_ptr().add(48);
        let x_ptr = x.as_ptr();

        let mut qoff = 0usize;
        let mut o = 0usize;
        for chunk in 0..4usize {
            let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
            let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
            let vd1 = _mm256_set1_ps(d * sc1 as f32);
            let vm1 = _mm256_set1_ps(min * m1 as f32);
            let vd2 = _mm256_set1_ps(d * sc2 as f32);
            let vm2 = _mm256_set1_ps(min * m2 as f32);

            for sub in 0..2usize {
                let vd = if sub == 0 { vd1 } else { vd2 };
                let vm = if sub == 0 { vm1 } else { vm2 };
                let vbit = _mm256_set1_epi32(1i32 << (2 * chunk + sub));
                for g in 0..4usize {
                    let l = g * 8;
                    let qbytes = _mm_loadl_epi64(qs.add(qoff + l) as *const __m128i);
                    let vals = _mm256_cvtepu8_epi32(qbytes);
                    let lo = if sub == 0 {
                        _mm256_and_si256(vals, nibble)
                    } else {
                        _mm256_and_si256(_mm256_srli_epi32(vals, 4), nibble)
                    };
                    let hbytes = _mm_loadl_epi64(qh.add(l) as *const __m128i);
                    let hv = _mm256_cvtepu8_epi32(hbytes);
                    let set =
                        _mm256_cmpgt_epi32(_mm256_and_si256(hv, vbit), zero);
                    let hi16 = _mm256_and_si256(set, sixteen);
                    let qf = _mm256_cvtepi32_ps(_mm256_add_epi32(lo, hi16));
                    let y = _mm256_fmsub_ps(vd, qf, vm);
                    let xv = _mm256_loadu_ps(x_ptr.add(base + o + sub * 32 + l));
                    acc = _mm256_fmadd_ps(y, xv, acc);
                }
            }
            qoff += 32;
            o += 64;
        }
    }

    hsum256_ps(acc)
}

/// AVX2 Q6_K f32 dot product (dequantizes 8 weights per vector step).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_q6_k_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    assert_eq!(row_bytes.len() % BLOCK_Q6_K_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_Q6_K_BYTES;
    assert_eq!(x.len(), nb * QK_K);

    let nibble = _mm256_set1_epi32(0x0f);
    let three = _mm256_set1_epi32(3);
    let thirty_two = _mm256_set1_epi32(32);
    let mut acc = _mm256_setzero_ps();

    for b in 0..nb {
        let block = &row_bytes[b * BLOCK_Q6_K_BYTES..(b + 1) * BLOCK_Q6_K_BYTES];
        let base = b * QK_K;
        let d = load_f16(&block[208..210]);
        let ql = block.as_ptr();
        let qh = block.as_ptr().add(128);
        let sc = block.as_ptr().add(192);
        let x_ptr = x.as_ptr();

        for half in 0..2usize {
            for qd in 0..4usize {
                let ql_base = half * 64 + (qd & 1) * 32;
                let qh_base = half * 32;
                let shift = (2 * qd) as i32;
                let high = qd >= 2;
                for is in 0..2usize {
                    let scv = *sc.add(half * 8 + is + 2 * qd) as i8 as f32;
                    let vd = _mm256_set1_ps(d * scv);
                    for g in 0..2usize {
                        let l = is * 16 + g * 8;
                        let qbytes =
                            _mm_loadl_epi64(ql.add(ql_base + l) as *const __m128i);
                        let vals = _mm256_cvtepu8_epi32(qbytes);
                        let lo = if high {
                            _mm256_and_si256(_mm256_srli_epi32(vals, 4), nibble)
                        } else {
                            _mm256_and_si256(vals, nibble)
                        };
                        let hbytes =
                            _mm_loadl_epi64(qh.add(qh_base + l) as *const __m128i);
                        let hv = _mm256_cvtepu8_epi32(hbytes);
                        let hi = _mm256_and_si256(
                            _mm256_srlv_epi32(hv, _mm256_set1_epi32(shift)),
                            three,
                        );
                        let q = _mm256_sub_epi32(
                            _mm256_or_si256(lo, _mm256_slli_epi32(hi, 4)),
                            thirty_two,
                        );
                        let y = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(q));
                        let xv =
                            _mm256_loadu_ps(x_ptr.add(base + half * 128 + qd * 32 + l));
                        acc = _mm256_fmadd_ps(y, xv, acc);
                    }
                }
            }
        }
    }

    hsum256_ps(acc)
}

/// Quantized activation block (256 weights -> 256 i8 + f32 scale + 16 sub-block sums)
/// for fast AVX2 integer dot products (`_mm256_maddubs_epi16` + `_mm256_madd_epi16`).
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    /// Sum of each 16-element group in `qs` (matches ggml `block_q8_K::bsums`).
    pub bsums: [i16; 16],
}

pub fn quantize_row_q8_k(x: &[f32], dst: &mut Vec<BlockQ8K>) {
    assert_eq!(x.len() % QK_K, 0);
    let nb = x.len() / QK_K;
    dst.clear();
    dst.reserve(nb);
    for b in 0..nb {
        let slice = &x[b * QK_K..(b + 1) * QK_K];
        let mut amax = 0.0f32;
        for &v in slice {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 {
            dst.push(BlockQ8K {
                d: 0.0,
                qs: [0i8; QK_K],
                bsums: [0i16; 16],
            });
            continue;
        }
        let inv = 127.0 / amax;
        let mut qs = [0i8; QK_K];
        let mut bsums = [0i16; 16];
        for g in 0..16 {
            let base = g * 16;
            let mut s = 0i16;
            for j in 0..16 {
                // Clamp to -127..=127 so `-(-128)` never overflows in `_mm256_sign_epi8`.
                let q = (slice[base + j] * inv).round().clamp(-127.0, 127.0) as i8;
                qs[base + j] = q;
                s += q as i16;
            }
            bsums[g] = s;
        }
        dst.push(BlockQ8K {
            d: amax / 127.0,
            qs,
            bsums,
        });
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let sum64 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
    let sum32 = _mm_add_epi32(sum64, _mm_srli_si128(sum64, 4));
    _mm_cvtsi128_si32(sum32)
}

/// High-throughput AVX2 int8 dot product for `Q4_K` x `Q8_K`:
/// processes 64 weights (32 low nibbles + 32 high nibbles) per iteration using
/// `_mm256_maddubs_epi16` + `_mm256_madd_epi16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q4_k_q8_k_avx2(row_bytes: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    debug_assert_eq!(row_bytes.len(), x_q8.len() * BLOCK_Q4_K_BYTES);
    let nb = x_q8.len();
    let nibble_mask = _mm256_set1_epi8(0x0f);
    let ones_16 = _mm256_set1_epi16(1);
    let mut total = 0.0f32;

    for b in 0..nb {
        let block = row_bytes.as_ptr().add(b * BLOCK_Q4_K_BYTES);
        let xq = x_q8.get_unchecked(b);
        let d_x = xq.d;
        if d_x == 0.0 {
            continue;
        }
        let d_w = load_f16(std::slice::from_raw_parts(block, 2));
        let dmin_w = load_f16(std::slice::from_raw_parts(block.add(2), 2));
        let scales = std::slice::from_raw_parts(block.add(4), 12);
        let qs = block.add(16);
        let x_ptr = xq.qs.as_ptr();

        let mut block_acc = _mm256_setzero_si256();
        let mut min_sum: i32 = 0;

        for chunk in 0..4usize {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);

            let bsum1 = xq.bsums[chunk * 4] as i32 + xq.bsums[chunk * 4 + 1] as i32;
            let bsum2 = xq.bsums[chunk * 4 + 2] as i32 + xq.bsums[chunk * 4 + 3] as i32;
            min_sum += (m1 as i32) * bsum1 + (m2 as i32) * bsum2;

            let q_bytes = _mm256_loadu_si256(qs.add(chunk * 32) as *const __m256i);
            let q_lo = _mm256_and_si256(q_bytes, nibble_mask);
            let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_bytes, 4), nibble_mask);

            let x_lo = _mm256_loadu_si256(x_ptr.add(chunk * 64) as *const __m256i);
            let x_hi = _mm256_loadu_si256(x_ptr.add(chunk * 64 + 32) as *const __m256i);

            let prod_lo = _mm256_maddubs_epi16(q_lo, x_lo);
            let sum_lo = _mm256_madd_epi16(prod_lo, ones_16);
            block_acc =
                _mm256_add_epi32(block_acc, _mm256_mullo_epi32(sum_lo, _mm256_set1_epi32(sc1 as i32)));

            let prod_hi = _mm256_maddubs_epi16(q_hi, x_hi);
            let sum_hi = _mm256_madd_epi16(prod_hi, ones_16);
            block_acc =
                _mm256_add_epi32(block_acc, _mm256_mullo_epi32(sum_hi, _mm256_set1_epi32(sc2 as i32)));
        }

        total += d_x * (d_w * (hsum256_epi32(block_acc) as f32) - dmin_w * (min_sum as f32));
    }

    total
}

/// High-throughput AVX2 int8 dot product for `IQ3_S` x `Q8_K`:
/// processes 32 weights per iteration using `_mm256_maddubs_epi16` +
/// `_mm256_madd_epi16` with pure SIMD sign expansion and zero float math
/// inside the sub-block loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq3_s_q8_k_avx2(row_bytes: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    debug_assert_eq!(row_bytes.len(), x_q8.len() * BLOCK_IQ3_S_BYTES);
    let nb = x_q8.len();

    let bit_mask = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let sign_shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    );
    let ones_8 = _mm256_set1_epi8(1);
    let ones_16 = _mm256_set1_epi16(1);
    let mut total = 0.0f32;

    for b in 0..nb {
        let block = row_bytes.as_ptr().add(b * BLOCK_IQ3_S_BYTES);
        let xq = x_q8.get_unchecked(b);
        let d_x = xq.d;
        if d_x == 0.0 {
            continue;
        }
        let d_w = load_f16(std::slice::from_raw_parts(block, 2));
        if d_w == 0.0 {
            continue;
        }

        let qs = block.add(2);
        let qh = block.add(66);
        let signs = block.add(74);
        let scales = block.add(106);
        let x_ptr = xq.qs.as_ptr();

        let mut qs_off = 0usize;
        let mut qh_off = 0usize;
        let mut signs_off = 0usize;
        let mut o = 0usize;
        let mut block_acc = _mm256_setzero_si256();

        for ib32 in 0..4usize {
            let sc = *scales.add(ib32);
            let sc1 = 1 + 2 * (sc & 0x0f) as i32;
            let sc2 = 1 + 2 * (sc >> 4) as i32;

            // Sub-block 0 (32 weights)
            let qh0 = *qh.add(qh_off) as usize;
            let q_u8_0 = _mm256_setr_epi32(
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off) as usize | ((qh0 << 8) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off + 1) as usize | ((qh0 << 7) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off + 2) as usize | ((qh0 << 6) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off + 3) as usize | ((qh0 << 5) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off + 4) as usize | ((qh0 << 4) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off + 5) as usize | ((qh0 << 3) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off + 6) as usize | ((qh0 << 2) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off + 7) as usize | ((qh0 << 1) & 256)) as i32,
            );
            let s0_32 = _mm_cvtsi32_si128(std::ptr::read_unaligned(signs.add(signs_off) as *const i32));
            let s0_raw = _mm256_set_m128i(_mm_srli_epi32(s0_32, 16), s0_32);
            let s0_vec = _mm256_shuffle_epi8(s0_raw, sign_shuf);
            let is_neg0 = _mm256_cmpeq_epi8(_mm256_and_si256(s0_vec, bit_mask), bit_mask);
            let sign0 = _mm256_or_si256(is_neg0, ones_8);
            let x0 = _mm256_loadu_si256(x_ptr.add(o) as *const __m256i);
            let x0_signed = _mm256_sign_epi8(x0, sign0);
            let prod0 = _mm256_maddubs_epi16(q_u8_0, x0_signed);
            let sum0 = _mm256_madd_epi16(prod0, ones_16);
            block_acc = _mm256_add_epi32(block_acc, _mm256_mullo_epi32(sum0, _mm256_set1_epi32(sc1)));

            qs_off += 8;
            signs_off += 4;
            o += 32;

            // Sub-block 1 (32 weights)
            let qh1 = *qh.add(qh_off + 1) as usize;
            let q_u8_1 = _mm256_setr_epi32(
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off) as usize | ((qh1 << 8) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off + 1) as usize | ((qh1 << 7) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off + 2) as usize | ((qh1 << 6) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off + 3) as usize | ((qh1 << 5) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off + 4) as usize | ((qh1 << 4) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off + 5) as usize | ((qh1 << 3) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off + 6) as usize | ((qh1 << 2) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs.add(qs_off + 7) as usize | ((qh1 << 1) & 256)) as i32,
            );
            let s1_32 = _mm_cvtsi32_si128(std::ptr::read_unaligned(signs.add(signs_off) as *const i32));
            let s1_raw = _mm256_set_m128i(_mm_srli_epi32(s1_32, 16), s1_32);
            let s1_vec = _mm256_shuffle_epi8(s1_raw, sign_shuf);
            let is_neg1 = _mm256_cmpeq_epi8(_mm256_and_si256(s1_vec, bit_mask), bit_mask);
            let sign1 = _mm256_or_si256(is_neg1, ones_8);
            let x1 = _mm256_loadu_si256(x_ptr.add(o) as *const __m256i);
            let x1_signed = _mm256_sign_epi8(x1, sign1);
            let prod1 = _mm256_maddubs_epi16(q_u8_1, x1_signed);
            let sum1 = _mm256_madd_epi16(prod1, ones_16);
            block_acc = _mm256_add_epi32(block_acc, _mm256_mullo_epi32(sum1, _mm256_set1_epi32(sc2)));

            qh_off += 2;
            qs_off += 8;
            signs_off += 4;
            o += 32;
        }

        total += d_w * d_x * (hsum256_epi32(block_acc) as f32);
    }

    total
}

/// 2-row register-blocked `IQ3_S` x `Q8_K` AVX2 dot product:
/// loads each 32-byte `x_q8` vector ONCE and feeds two independent row
/// accumulators simultaneously, doubling ILP and halving activation loads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq3_s_q8_k_avx2_2rows(
    row0: &[u8],
    row1: &[u8],
    x_q8: &[BlockQ8K],
) -> (f32, f32) {
    use std::arch::x86_64::*;

    debug_assert_eq!(row0.len(), x_q8.len() * BLOCK_IQ3_S_BYTES);
    debug_assert_eq!(row1.len(), x_q8.len() * BLOCK_IQ3_S_BYTES);
    let nb = x_q8.len();

    let bit_mask = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let sign_shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    );
    let ones_8 = _mm256_set1_epi8(1);
    let ones_16 = _mm256_set1_epi16(1);
    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;

    for b in 0..nb {
        let xq = x_q8.get_unchecked(b);
        let d_x = xq.d;
        if d_x == 0.0 {
            continue;
        }
        let b0 = row0.as_ptr().add(b * BLOCK_IQ3_S_BYTES);
        let b1 = row1.as_ptr().add(b * BLOCK_IQ3_S_BYTES);
        let d_w0 = load_f16(std::slice::from_raw_parts(b0, 2));
        let d_w1 = load_f16(std::slice::from_raw_parts(b1, 2));

        let qs0 = b0.add(2);
        let qh0_p = b0.add(66);
        let signs0 = b0.add(74);
        let scales0 = b0.add(106);

        let qs1 = b1.add(2);
        let qh1_p = b1.add(66);
        let signs1 = b1.add(74);
        let scales1 = b1.add(106);

        let x_ptr = xq.qs.as_ptr();
        let mut qs_off = 0usize;
        let mut qh_off = 0usize;
        let mut signs_off = 0usize;
        let mut o = 0usize;
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();

        for ib32 in 0..4usize {
            let sc0 = *scales0.add(ib32);
            let sc0_a = 1 + 2 * (sc0 & 0x0f) as i32;
            let sc0_b = 1 + 2 * (sc0 >> 4) as i32;
            let sc1 = *scales1.add(ib32);
            let sc1_a = 1 + 2 * (sc1 & 0x0f) as i32;
            let sc1_b = 1 + 2 * (sc1 >> 4) as i32;

            // Sub-block 0 (32 weights) — share x0 load across row0 and row1
            let x0 = _mm256_loadu_si256(x_ptr.add(o) as *const __m256i);

            let qh0a = *qh0_p.add(qh_off) as usize;
            let q0a = _mm256_setr_epi32(
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off) as usize | ((qh0a << 8) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off + 1) as usize | ((qh0a << 7) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off + 2) as usize | ((qh0a << 6) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off + 3) as usize | ((qh0a << 5) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off + 4) as usize | ((qh0a << 4) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off + 5) as usize | ((qh0a << 3) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off + 6) as usize | ((qh0a << 2) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off + 7) as usize | ((qh0a << 1) & 256)) as i32,
            );
            let s0a_32 = _mm_cvtsi32_si128(std::ptr::read_unaligned(signs0.add(signs_off) as *const i32));
            let s0a = _mm256_shuffle_epi8(_mm256_set_m128i(_mm_srli_epi32(s0a_32, 16), s0a_32), sign_shuf);
            let sign0a = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(s0a, bit_mask), bit_mask), ones_8);
            let sum0a = _mm256_madd_epi16(_mm256_maddubs_epi16(q0a, _mm256_sign_epi8(x0, sign0a)), ones_16);
            acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(sum0a, _mm256_set1_epi32(sc0_a)));

            let qh1a = *qh1_p.add(qh_off) as usize;
            let q1a = _mm256_setr_epi32(
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off) as usize | ((qh1a << 8) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off + 1) as usize | ((qh1a << 7) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off + 2) as usize | ((qh1a << 6) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off + 3) as usize | ((qh1a << 5) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off + 4) as usize | ((qh1a << 4) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off + 5) as usize | ((qh1a << 3) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off + 6) as usize | ((qh1a << 2) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off + 7) as usize | ((qh1a << 1) & 256)) as i32,
            );
            let s1a_32 = _mm_cvtsi32_si128(std::ptr::read_unaligned(signs1.add(signs_off) as *const i32));
            let s1a = _mm256_shuffle_epi8(_mm256_set_m128i(_mm_srli_epi32(s1a_32, 16), s1a_32), sign_shuf);
            let sign1a = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(s1a, bit_mask), bit_mask), ones_8);
            let sum1a = _mm256_madd_epi16(_mm256_maddubs_epi16(q1a, _mm256_sign_epi8(x0, sign1a)), ones_16);
            acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(sum1a, _mm256_set1_epi32(sc1_a)));

            qs_off += 8;
            signs_off += 4;
            o += 32;

            // Sub-block 1 (32 weights) — share x1 load across row0 and row1
            let x1 = _mm256_loadu_si256(x_ptr.add(o) as *const __m256i);

            let qh0b = *qh0_p.add(qh_off + 1) as usize;
            let q0b = _mm256_setr_epi32(
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off) as usize | ((qh0b << 8) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off + 1) as usize | ((qh0b << 7) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off + 2) as usize | ((qh0b << 6) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off + 3) as usize | ((qh0b << 5) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off + 4) as usize | ((qh0b << 4) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off + 5) as usize | ((qh0b << 3) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off + 6) as usize | ((qh0b << 2) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs0.add(qs_off + 7) as usize | ((qh0b << 1) & 256)) as i32,
            );
            let s0b_32 = _mm_cvtsi32_si128(std::ptr::read_unaligned(signs0.add(signs_off) as *const i32));
            let s0b = _mm256_shuffle_epi8(_mm256_set_m128i(_mm_srli_epi32(s0b_32, 16), s0b_32), sign_shuf);
            let sign0b = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(s0b, bit_mask), bit_mask), ones_8);
            let sum0b = _mm256_madd_epi16(_mm256_maddubs_epi16(q0b, _mm256_sign_epi8(x1, sign0b)), ones_16);
            acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(sum0b, _mm256_set1_epi32(sc0_b)));

            let qh1b = *qh1_p.add(qh_off + 1) as usize;
            let q1b = _mm256_setr_epi32(
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off) as usize | ((qh1b << 8) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off + 1) as usize | ((qh1b << 7) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off + 2) as usize | ((qh1b << 6) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off + 3) as usize | ((qh1b << 5) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off + 4) as usize | ((qh1b << 4) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off + 5) as usize | ((qh1b << 3) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off + 6) as usize | ((qh1b << 2) & 256)) as i32,
                *IQ3S_GRID.get_unchecked(*qs1.add(qs_off + 7) as usize | ((qh1b << 1) & 256)) as i32,
            );
            let s1b_32 = _mm_cvtsi32_si128(std::ptr::read_unaligned(signs1.add(signs_off) as *const i32));
            let s1b = _mm256_shuffle_epi8(_mm256_set_m128i(_mm_srli_epi32(s1b_32, 16), s1b_32), sign_shuf);
            let sign1b = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(s1b, bit_mask), bit_mask), ones_8);
            let sum1b = _mm256_madd_epi16(_mm256_maddubs_epi16(q1b, _mm256_sign_epi8(x1, sign1b)), ones_16);
            acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(sum1b, _mm256_set1_epi32(sc1_b)));

            qh_off += 2;
            qs_off += 8;
            signs_off += 4;
            o += 32;
        }

        total0 += d_w0 * d_x * (hsum256_epi32(acc0) as f32);
        total1 += d_w1 * d_x * (hsum256_epi32(acc1) as f32);
    }

    (total0, total1)
}

/// High-throughput AVX2 int8 dot product for `Q8_0` x `Q8_K`:
/// 8 Q8_0 blocks cover 256 weights = one Q8_K activation block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q8_0_q8_k_avx2(row_bytes: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    debug_assert_eq!(row_bytes.len(), x_q8.len() * 8 * BLOCK_Q8_0_BYTES);
    let nb = x_q8.len();
    let ones_16 = _mm256_set1_epi16(1);
    let mut total = 0.0f32;

    for b in 0..nb {
        let xq = x_q8.get_unchecked(b);
        let d_x = xq.d;
        if d_x == 0.0 {
            continue;
        }
        for sub in 0..8usize {
            let block = row_bytes
                .as_ptr()
                .add((b * 8 + sub) * BLOCK_Q8_0_BYTES);
            let d_w = load_f16(std::slice::from_raw_parts(block, 2));
            if d_w == 0.0 {
                continue;
            }
            let w = _mm256_loadu_si256(block.add(2) as *const __m256i);
            let xv = _mm256_loadu_si256(
                xq.qs.as_ptr().add(sub * QK8_0) as *const __m256i
            );
            let ax = _mm256_sign_epi8(xv, xv);
            let sy = _mm256_sign_epi8(w, xv);
            let prod16 = _mm256_maddubs_epi16(ax, sy);
            let prod32 = _mm256_madd_epi16(prod16, ones_16);
            total += d_w * d_x * (hsum256_epi32(prod32) as f32);
        }
    }

    total
}

/// High-throughput AVX2 int8 dot product for `IQ4_XS` x `Q8_K`.
/// Uses `_mm256_shuffle_epi8` with the 16-entry `KVALUES_IQ4NL` lookup table.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_iq4_xs_q8_k_avx2(row_bytes: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    debug_assert_eq!(row_bytes.len(), x_q8.len() * BLOCK_IQ4_XS_BYTES);
    let nb = x_q8.len();

    let values128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let mask4 = _mm_set1_epi8(0x0f);
    let ones_16 = _mm256_set1_epi16(1);
    let mut total = 0.0f32;

    for b in 0..nb {
        let block = row_bytes.as_ptr().add(b * BLOCK_IQ4_XS_BYTES);
        let xq = x_q8.get_unchecked(b);
        let d_x = xq.d;
        if d_x == 0.0 {
            continue;
        }
        let d_w = load_f16(std::slice::from_raw_parts(block, 2));
        if d_w == 0.0 {
            continue;
        }
        let scales_h =
            u16::from_le_bytes([*block.add(2), *block.add(3)]);
        let scales_l = block.add(4);
        let qs = block.add(8);
        let x_ptr = xq.qs.as_ptr();

        let mut block_acc = _mm256_setzero_si256();
        for ib in 0..8usize {
            let ls = ((*scales_l.add(ib / 2) >> (4 * (ib % 2))) & 0x0f) as i32
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let scale = ls - 32;
            if scale == 0 {
                continue;
            }

            let q4bits = _mm_loadu_si128(qs.add(ib * 16) as *const __m128i);
            let lo = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits, mask4));
            let hi = _mm_shuffle_epi8(
                values128,
                _mm_and_si128(_mm_srli_epi16(q4bits, 4), mask4),
            );
            let q4b = _mm256_set_m128i(hi, lo);
            let xv = _mm256_loadu_si256(x_ptr.add(ib * 32) as *const __m256i);
            let ax = _mm256_sign_epi8(xv, xv);
            let sy = _mm256_sign_epi8(q4b, xv);
            let prod16 = _mm256_maddubs_epi16(ax, sy);
            let prod32 = _mm256_madd_epi16(prod16, ones_16);
            block_acc = _mm256_add_epi32(
                block_acc,
                _mm256_mullo_epi32(prod32, _mm256_set1_epi32(scale)),
            );
        }

        total += d_w * d_x * (hsum256_epi32(block_acc) as f32);
    }

    total
}

pub fn vec_dot_q4_k_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len() % BLOCK_Q4_K_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_Q4_K_BYTES;
    assert_eq!(x.len(), nb * QK_K);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { vec_dot_q4_k_f32_avx2(row_bytes, x) };
        }
    }
    vec_dot_q4_k_f32_scalar(row_bytes, x)
}

pub fn vec_dot_iq3_s_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len() % BLOCK_IQ3_S_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_IQ3_S_BYTES;
    assert_eq!(x.len(), nb * QK_K);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { vec_dot_iq3_s_f32_avx2(row_bytes, x) };
        }
    }
    vec_dot_iq3_s_f32_scalar(row_bytes, x)
}

pub fn vec_dot_q3_k_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len() % BLOCK_Q3_K_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_Q3_K_BYTES;
    assert_eq!(x.len(), nb * QK_K);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { vec_dot_q3_k_f32_avx2(row_bytes, x) };
        }
    }
    vec_dot_q3_k_f32_scalar(row_bytes, x)
}

pub fn vec_dot_q5_k_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len() % BLOCK_Q5_K_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_Q5_K_BYTES;
    assert_eq!(x.len(), nb * QK_K);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { vec_dot_q5_k_f32_avx2(row_bytes, x) };
        }
    }
    vec_dot_q5_k_f32_scalar(row_bytes, x)
}

pub fn vec_dot_q6_k_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len() % BLOCK_Q6_K_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_Q6_K_BYTES;
    assert_eq!(x.len(), nb * QK_K);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { vec_dot_q6_k_f32_avx2(row_bytes, x) };
        }
    }
    vec_dot_q6_k_f32_scalar(row_bytes, x)
}

pub fn vec_dot_iq4_xs_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len() % BLOCK_IQ4_XS_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_IQ4_XS_BYTES;
    assert_eq!(x.len(), nb * QK_K);
    vec_dot_iq4_xs_f32_scalar(row_bytes, x)
}

pub fn vec_dot_q8_0_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row_bytes.len() % BLOCK_Q8_0_BYTES, 0);
    let nb = row_bytes.len() / BLOCK_Q8_0_BYTES;
    assert_eq!(x.len(), nb * QK8_0);
    vec_dot_q8_0_f32_scalar(row_bytes, x)
}

/// Number of weights covered by one block of `ttype`.
pub fn qk_for_ttype(ttype: u32) -> Option<usize> {
    match ttype {
        TTYPE_Q8_0 => Some(QK8_0),
        TTYPE_Q3_K | TTYPE_Q4_K | TTYPE_Q5_K | TTYPE_Q6_K | TTYPE_IQ3_S | TTYPE_IQ4_XS => {
            Some(QK_K)
        }
        _ => None,
    }
}

pub fn block_bytes_for_ttype(ttype: u32) -> Option<usize> {
    match ttype {
        TTYPE_Q8_0 => Some(BLOCK_Q8_0_BYTES),
        TTYPE_Q3_K => Some(BLOCK_Q3_K_BYTES),
        TTYPE_Q4_K => Some(BLOCK_Q4_K_BYTES),
        TTYPE_Q5_K => Some(BLOCK_Q5_K_BYTES),
        TTYPE_Q6_K => Some(BLOCK_Q6_K_BYTES),
        TTYPE_IQ3_S => Some(BLOCK_IQ3_S_BYTES),
        TTYPE_IQ4_XS => Some(BLOCK_IQ4_XS_BYTES),
        _ => None,
    }
}

pub fn row_bytes_for(ttype: u32, n_cols: usize) -> Result<usize> {
    let qk = qk_for_ttype(ttype)
        .ok_or_else(|| anyhow::anyhow!("unsupported quantization type {ttype}"))?;
    if n_cols % qk != 0 {
        bail!("column count {n_cols} is not a multiple of QK={qk}");
    }
    let block_bytes = block_bytes_for_ttype(ttype)
        .ok_or_else(|| anyhow::anyhow!("unsupported quantization type {ttype}"))?;
    Ok((n_cols / qk) * block_bytes)
}

pub fn matvec_quant(
    weight_bytes: &[u8],
    ttype: u32,
    n_rows: usize,
    n_cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    if x.len() != n_cols {
        bail!(
            "matvec input length {} does not match n_cols {n_cols}",
            x.len()
        );
    }
    if out.len() != n_rows {
        bail!(
            "matvec output length {} does not match n_rows {n_rows}",
            out.len()
        );
    }
    let row_bytes = row_bytes_for(ttype, n_cols)?;
    let needed = n_rows
        .checked_mul(row_bytes)
        .ok_or_else(|| anyhow::anyhow!("matvec weight size overflow"))?;
    if weight_bytes.len() < needed {
        bail!(
            "matvec weight buffer too small: need {needed} bytes, got {}",
            weight_bytes.len()
        );
    }

    #[cfg(target_arch = "x86_64")]
    if matches!(
        ttype,
        TTYPE_IQ3_S | TTYPE_Q4_K | TTYPE_IQ4_XS | TTYPE_Q8_0
    ) && n_cols % QK_K == 0
        && is_x86_feature_detected!("avx2")
    {
        let mut x_q8 = Vec::with_capacity(n_cols / QK_K);
        quantize_row_q8_k(x, &mut x_q8);
        return matvec_quant_q8(weight_bytes, ttype, n_rows, n_cols, &x_q8, out);
    }

    for row in 0..n_rows {
        let row_slice = &weight_bytes[row * row_bytes..(row + 1) * row_bytes];
        out[row] = match ttype {
            TTYPE_Q3_K => vec_dot_q3_k_f32(row_slice, x),
            TTYPE_Q4_K => vec_dot_q4_k_f32(row_slice, x),
            TTYPE_Q5_K => vec_dot_q5_k_f32(row_slice, x),
            TTYPE_Q6_K => vec_dot_q6_k_f32(row_slice, x),
            TTYPE_IQ3_S => vec_dot_iq3_s_f32(row_slice, x),
            TTYPE_IQ4_XS => vec_dot_iq4_xs_f32(row_slice, x),
            TTYPE_Q8_0 => vec_dot_q8_0_f32(row_slice, x),
            _ => unreachable!(),
        };
    }
    Ok(())
}

/// Fast matrix-vector multiply using pre-quantized `Q8_K` activations.
/// Avoids re-quantizing `x` across `gate` and `up` projections and across
/// multiple experts in the same layer.
pub fn matvec_quant_q8(
    weight_bytes: &[u8],
    ttype: u32,
    n_rows: usize,
    n_cols: usize,
    x_q8: &[BlockQ8K],
    out: &mut [f32],
) -> Result<()> {
    if x_q8.len() * QK_K != n_cols {
        bail!(
            "matvec_quant_q8 input blocks {} do not match n_cols {n_cols}",
            x_q8.len()
        );
    }
    if out.len() != n_rows {
        bail!(
            "matvec_quant_q8 output length {} does not match n_rows {n_rows}",
            out.len()
        );
    }
    let row_bytes = row_bytes_for(ttype, n_cols)?;
    let needed = n_rows
        .checked_mul(row_bytes)
        .ok_or_else(|| anyhow::anyhow!("matvec weight size overflow"))?;
    if weight_bytes.len() < needed {
        bail!(
            "matvec weight buffer too small: need {needed} bytes, got {}",
            weight_bytes.len()
        );
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        match ttype {
            TTYPE_IQ3_S => {
                let mut row = 0usize;
                while row + 1 < n_rows {
                    let r0 = &weight_bytes[row * row_bytes..(row + 1) * row_bytes];
                    let r1 = &weight_bytes[(row + 1) * row_bytes..(row + 2) * row_bytes];
                    let (v0, v1) = unsafe { vec_dot_iq3_s_q8_k_avx2_2rows(r0, r1, x_q8) };
                    out[row] = v0;
                    out[row + 1] = v1;
                    row += 2;
                }
                if row < n_rows {
                    let r0 = &weight_bytes[row * row_bytes..(row + 1) * row_bytes];
                    out[row] = unsafe { vec_dot_iq3_s_q8_k_avx2(r0, x_q8) };
                }
                return Ok(());
            }
            TTYPE_Q4_K => {
                for row in 0..n_rows {
                    let r0 = &weight_bytes[row * row_bytes..(row + 1) * row_bytes];
                    out[row] = unsafe { vec_dot_q4_k_q8_k_avx2(r0, x_q8) };
                }
                return Ok(());
            }
            TTYPE_IQ4_XS => {
                for row in 0..n_rows {
                    let r0 = &weight_bytes[row * row_bytes..(row + 1) * row_bytes];
                    out[row] = unsafe { vec_dot_iq4_xs_q8_k_avx2(r0, x_q8) };
                }
                return Ok(());
            }
            TTYPE_Q8_0 => {
                for row in 0..n_rows {
                    let r0 = &weight_bytes[row * row_bytes..(row + 1) * row_bytes];
                    out[row] = unsafe { vec_dot_q8_0_q8_k_avx2(r0, x_q8) };
                }
                return Ok(());
            }
            _ => {}
        }
    }

    // Fallback: dequantize x_q8 to f32 for non-AVX2 platforms.
    let mut x_f32 = Vec::with_capacity(n_cols);
    for blk in x_q8 {
        for &q in &blk.qs {
            x_f32.push(blk.d * q as f32);
        }
    }
    for row in 0..n_rows {
        let row_slice = &weight_bytes[row * row_bytes..(row + 1) * row_bytes];
        out[row] = match ttype {
            TTYPE_Q3_K => vec_dot_q3_k_f32(row_slice, &x_f32),
            TTYPE_Q4_K => vec_dot_q4_k_f32(row_slice, &x_f32),
            TTYPE_Q5_K => vec_dot_q5_k_f32(row_slice, &x_f32),
            TTYPE_Q6_K => vec_dot_q6_k_f32(row_slice, &x_f32),
            TTYPE_IQ3_S => vec_dot_iq3_s_f32(row_slice, &x_f32),
            TTYPE_IQ4_XS => vec_dot_iq4_xs_f32(row_slice, &x_f32),
            TTYPE_Q8_0 => vec_dot_q8_0_f32(row_slice, &x_f32),
            _ => unreachable!(),
        };
    }
    Ok(())
}

extern "C" {
    fn oxide_ggml_dequantize_row(
        ttype: i32,
        src: *const std::ffi::c_void,
        dst: *mut f32,
        k: i64,
    ) -> bool;
}

/// Call ggml's own `to_float` trait for the given type. Used for parity tests
/// and the runtime self-check.
pub fn ggml_dequantize_row(ttype: u32, src: &[u8], dst: &mut [f32]) -> bool {
    if dst.is_empty() {
        return false;
    }
    let Some(qk) = qk_for_ttype(ttype) else {
        return false;
    };
    if dst.len() % qk != 0 {
        return false;
    }
    let Some(block_bytes) = block_bytes_for_ttype(ttype) else {
        return false;
    };
    let blocks = dst.len() / qk;
    let needed = match blocks.checked_mul(block_bytes) {
        Some(n) => n,
        None => return false,
    };
    if src.len() < needed {
        return false;
    }
    unsafe {
        oxide_ggml_dequantize_row(
            ttype as i32,
            src.as_ptr() as *const std::ffi::c_void,
            dst.as_mut_ptr(),
            dst.len() as i64,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.max(1))
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_u32(&mut self) -> u32 {
            (self.next_u64() >> 32) as u32
        }
        fn next_f32(&mut self) -> f32 {
            let v = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
            v * 2.0 - 1.0
        }
    }

    fn random_q4_k_blocks(rng: &mut Rng, blocks: usize) -> Vec<u8> {
        let mut out = vec![0u8; blocks * BLOCK_Q4_K_BYTES];
        for b in 0..blocks {
            let block = &mut out[b * BLOCK_Q4_K_BYTES..(b + 1) * BLOCK_Q4_K_BYTES];
            for byte in block.iter_mut().skip(4) {
                *byte = rng.next_u32() as u8;
            }
            // Small finite positive half scales.
            let d_bits: u16 = [0x1c00, 0x2000, 0x2400, 0x2800, 0x3000][rng.next_u32() as usize % 5];
            let m_bits: u16 = [0x1800, 0x1c00, 0x2000, 0x2400, 0x2800][rng.next_u32() as usize % 5];
            block[0..2].copy_from_slice(&d_bits.to_le_bytes());
            block[2..4].copy_from_slice(&m_bits.to_le_bytes());
        }
        out
    }

    fn random_iq3_s_blocks(rng: &mut Rng, blocks: usize) -> Vec<u8> {
        let mut out = vec![0u8; blocks * BLOCK_IQ3_S_BYTES];
        for b in 0..blocks {
            let block = &mut out[b * BLOCK_IQ3_S_BYTES..(b + 1) * BLOCK_IQ3_S_BYTES];
            for byte in block.iter_mut().skip(2) {
                *byte = rng.next_u32() as u8;
            }
            let d_bits: u16 = [0x1c00, 0x2000, 0x2400, 0x2800, 0x3000][rng.next_u32() as usize % 5];
            block[0..2].copy_from_slice(&d_bits.to_le_bytes());
        }
        out
    }

    fn random_iq4_xs_blocks(rng: &mut Rng, blocks: usize) -> Vec<u8> {
        let mut out = vec![0u8; blocks * BLOCK_IQ4_XS_BYTES];
        for b in 0..blocks {
            let block =
                &mut out[b * BLOCK_IQ4_XS_BYTES..(b + 1) * BLOCK_IQ4_XS_BYTES];
            for byte in block.iter_mut().skip(2) {
                *byte = rng.next_u32() as u8;
            }
            let d_bits: u16 = [0x1c00, 0x2000, 0x2400, 0x2800, 0x3000]
                [rng.next_u32() as usize % 5];
            block[0..2].copy_from_slice(&d_bits.to_le_bytes());
        }
        out
    }

    fn random_q8_0_blocks(rng: &mut Rng, blocks: usize) -> Vec<u8> {
        let mut out = vec![0u8; blocks * BLOCK_Q8_0_BYTES];
        for b in 0..blocks {
            let block = &mut out[b * BLOCK_Q8_0_BYTES..(b + 1) * BLOCK_Q8_0_BYTES];
            let d_bits: u16 = [0x1c00, 0x2000, 0x2400, 0x2800, 0x3000]
                [rng.next_u32() as usize % 5];
            block[0..2].copy_from_slice(&d_bits.to_le_bytes());
            for j in 0..QK8_0 {
                // Match valid Q8_0 quantizer output (-127..=127).
                let v = (rng.next_u32() % 255) as i32 - 127;
                block[2 + j] = (v as i8) as u8;
            }
        }
        out
    }

    fn random_q3_k_blocks(rng: &mut Rng, blocks: usize) -> Vec<u8> {
        let mut out = vec![0u8; blocks * BLOCK_Q3_K_BYTES];
        for b in 0..blocks {
            let block = &mut out[b * BLOCK_Q3_K_BYTES..(b + 1) * BLOCK_Q3_K_BYTES];
            for byte in block.iter_mut() {
                *byte = rng.next_u32() as u8;
            }
            let d_bits: u16 = [0x1c00, 0x2000, 0x2400, 0x2800, 0x3000]
                [rng.next_u32() as usize % 5];
            block[108..110].copy_from_slice(&d_bits.to_le_bytes());
        }
        out
    }

    fn random_q5_k_blocks(rng: &mut Rng, blocks: usize) -> Vec<u8> {
        let mut out = vec![0u8; blocks * BLOCK_Q5_K_BYTES];
        for b in 0..blocks {
            let block = &mut out[b * BLOCK_Q5_K_BYTES..(b + 1) * BLOCK_Q5_K_BYTES];
            for byte in block.iter_mut().skip(4) {
                *byte = rng.next_u32() as u8;
            }
            let d_bits: u16 = [0x1c00, 0x2000, 0x2400, 0x2800, 0x3000]
                [rng.next_u32() as usize % 5];
            let m_bits: u16 = [0x1800, 0x1c00, 0x2000, 0x2400, 0x2800]
                [rng.next_u32() as usize % 5];
            block[0..2].copy_from_slice(&d_bits.to_le_bytes());
            block[2..4].copy_from_slice(&m_bits.to_le_bytes());
        }
        out
    }

    fn random_q6_k_blocks(rng: &mut Rng, blocks: usize) -> Vec<u8> {
        let mut out = vec![0u8; blocks * BLOCK_Q6_K_BYTES];
        for b in 0..blocks {
            let block = &mut out[b * BLOCK_Q6_K_BYTES..(b + 1) * BLOCK_Q6_K_BYTES];
            for byte in block.iter_mut() {
                *byte = rng.next_u32() as u8;
            }
            let d_bits: u16 = [0x1c00, 0x2000, 0x2400, 0x2800, 0x3000]
                [rng.next_u32() as usize % 5];
            block[208..210].copy_from_slice(&d_bits.to_le_bytes());
        }
        out
    }

    fn random_x(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.next_f32()).collect()
    }

    fn dequant_q8_k_to_f32(x_q8: &[BlockQ8K]) -> Vec<f32> {
        let mut out = Vec::with_capacity(x_q8.len() * QK_K);
        for blk in x_q8 {
            for &q in &blk.qs {
                out.push(blk.d * q as f32);
            }
        }
        out
    }

    #[test]
    fn f16_to_f32_edge_cases() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0xc100), -2.5);
        assert_eq!(f16_to_f32(0x3555), 0.33325195);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
        // Smallest positive/negative subnormals and largest subnormal.
        let min_sub = 2.0f32.powi(-24);
        assert_eq!(f16_to_f32(0x0001), min_sub);
        assert_eq!(f16_to_f32(0x8001), -min_sub);
        assert_eq!(f16_to_f32(0x03ff), 1023.0 * min_sub);
    }

    #[test]
    fn scalar_and_avx2_dot_agree_within_tolerance() {
        let mut rng = Rng::new(0x1234_5678_9abc_def0);
        let nblocks = 4;

        let q4 = random_q4_k_blocks(&mut rng, nblocks);
        let x4 = random_x(&mut rng, nblocks * QK_K);
        let q4_scalar = vec_dot_q4_k_f32_scalar(&q4, &x4);
        let q4_public = vec_dot_q4_k_f32(&q4, &x4);
        let q4_tol = 1e-4 * q4_scalar.abs().max(1.0);
        assert!(
            (q4_scalar - q4_public).abs() < q4_tol,
            "q4 scalar {q4_scalar} vs public {q4_public}"
        );
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let q4_avx = unsafe { vec_dot_q4_k_f32_avx2(&q4, &x4) };
            let tol = 1e-4 * q4_scalar.abs().max(q4_avx.abs()).max(1.0);
            assert!(
                (q4_scalar - q4_avx).abs() < tol,
                "q4 scalar {} vs avx2 {}",
                q4_scalar,
                q4_avx
            );
        }

        let iq = random_iq3_s_blocks(&mut rng, nblocks);
        let xi = random_x(&mut rng, nblocks * QK_K);
        let iq_scalar = vec_dot_iq3_s_f32_scalar(&iq, &xi);
        let iq_public = vec_dot_iq3_s_f32(&iq, &xi);
        let iq_tol = 1e-4 * iq_scalar.abs().max(1.0);
        assert!((iq_scalar - iq_public).abs() < iq_tol);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let iq_avx = unsafe { vec_dot_iq3_s_f32_avx2(&iq, &xi) };
            let tol = 1e-4 * iq_scalar.abs().max(iq_avx.abs()).max(1.0);
            assert!(
                (iq_scalar - iq_avx).abs() < tol,
                "iq3_s scalar {} vs avx2 {}",
                iq_scalar,
                iq_avx
            );
        }
    }

    #[test]
    fn dequantize_then_dot_matches_fused_dot() {
        let mut rng = Rng::new(0xdead_beef_cafe_f00d);
        let nblocks = 3;
        let n = nblocks * QK_K;

        let q4 = random_q4_k_blocks(&mut rng, nblocks);
        let x4 = random_x(&mut rng, n);
        let mut y4 = vec![0.0f32; n];
        dequantize_row_q4_k(&q4, &mut y4);
        let dot4: f32 = y4.iter().zip(&x4).map(|(w, a)| w * a).sum();
        let fused4 = vec_dot_q4_k_f32(&q4, &x4);
        assert!(
            (dot4 - fused4).abs() < 1e-4,
            "q4 dequant+dot {} vs fused {}",
            dot4,
            fused4
        );

        let iq = random_iq3_s_blocks(&mut rng, nblocks);
        let xi = random_x(&mut rng, n);
        let mut yi = vec![0.0f32; n];
        dequantize_row_iq3_s(&iq, &mut yi);
        let doti: f32 = yi.iter().zip(&xi).map(|(w, a)| w * a).sum();
        let fusedi = vec_dot_iq3_s_f32(&iq, &xi);
        assert!(
            (doti - fusedi).abs() < 1e-4,
            "iq3_s dequant+dot {} vs fused {}",
            doti,
            fusedi
        );
    }

    #[test]
    fn ggml_dequant_parity_is_bit_exact() {
        let mut rng = Rng::new(0x0bad_5eed_1357_2468);
        let blocks = 4;
        let n = blocks * QK_K;

        let q4_bytes = random_q4_k_blocks(&mut rng, blocks);
        let mut q4_rust = vec![0.0f32; n];
        let mut q4_ggml = vec![0.0f32; n];
        dequantize_row_q4_k(&q4_bytes, &mut q4_rust);
        assert!(
            ggml_dequantize_row(TTYPE_Q4_K, &q4_bytes, &mut q4_ggml),
            "ggml to_float missing for Q4_K"
        );
        let mut max_diff_q4 = 0.0f32;
        for i in 0..n {
            max_diff_q4 = max_diff_q4.max((q4_rust[i] - q4_ggml[i]).abs());
        }
        assert!(
            max_diff_q4 < 1e-5,
            "Q4_K max_abs_diff vs ggml = {max_diff_q4:e}, rust={:?}, ggml={:?}",
            &q4_rust[..8],
            &q4_ggml[..8]
        );

        let iq_bytes = random_iq3_s_blocks(&mut rng, blocks);
        let mut iq_rust = vec![0.0f32; n];
        let mut iq_ggml = vec![0.0f32; n];
        dequantize_row_iq3_s(&iq_bytes, &mut iq_rust);
        assert!(
            ggml_dequantize_row(TTYPE_IQ3_S, &iq_bytes, &mut iq_ggml),
            "ggml to_float missing for IQ3_S"
        );
        let mut max_diff_iq = 0.0f32;
        for i in 0..n {
            max_diff_iq = max_diff_iq.max((iq_rust[i] - iq_ggml[i]).abs());
        }
        assert!(
            max_diff_iq < 1e-5,
            "IQ3_S max_abs_diff vs ggml = {max_diff_iq:e}"
        );
        eprintln!(
            "ggml parity max_abs_diff: Q4_K={max_diff_q4:e}, IQ3_S={max_diff_iq:e}"
        );
    }

    #[test]
    fn matvec_quant_checks_shapes_and_values() {
        let mut rng = Rng::new(42);
        let n_cols = 512;
        let n_rows = 3;
        let row_q4 = row_bytes_for(TTYPE_Q4_K, n_cols).unwrap();
        let weights = random_q4_k_blocks(&mut rng, n_rows * (n_cols / QK_K));
        assert_eq!(weights.len(), n_rows * row_q4);
        let x = random_x(&mut rng, n_cols);
        let mut out = vec![0.0f32; n_rows];
        matvec_quant(&weights, TTYPE_Q4_K, n_rows, n_cols, &x, &mut out).unwrap();
        for r in 0..n_rows {
            let ref_val = vec_dot_q4_k_f32(&weights[r * row_q4..(r + 1) * row_q4], &x);
            let rel = (out[r] - ref_val).abs() / ref_val.abs().max(1.0);
            assert!(
                rel < 2e-2,
                "row {r}: matvec={} vs f32 ref={} (rel={rel})",
                out[r],
                ref_val
            );
        }
        assert!(matvec_quant(&weights, TTYPE_Q4_K, n_rows, n_cols, &x, &mut out[..1]).is_err());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_k_avx2_kernels_match_f32_and_2rows_exact() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Rng::new(0x1234_5678_9abc_def0);
        let nblocks = 4;
        let n = nblocks * QK_K;
        let x = random_x(&mut rng, n);
        let mut x_q8 = Vec::new();
        quantize_row_q8_k(&x, &mut x_q8);

        // Dequantize x_q8 back to f32 to verify zero SIMD/sign/scale bugs (exact math parity!)
        let mut x_from_q8 = Vec::with_capacity(n);
        for blk in &x_q8 {
            for &q in &blk.qs {
                x_from_q8.push(blk.d * q as f32);
            }
        }

        // Q4_K x Q8_K vs f32(dequant(x_q8)) — must match to float rounding (~1e-3)
        let q4 = random_q4_k_blocks(&mut rng, nblocks);
        let ref_q4 = vec_dot_q4_k_f32(&q4, &x_from_q8);
        let fast_q4 = unsafe { vec_dot_q4_k_q8_k_avx2(&q4, &x_q8) };
        let diff_q4 = (fast_q4 - ref_q4).abs();
        assert!(
            diff_q4 < 1e-2,
            "Q4_K Q8_K={fast_q4} vs exact f32(x_q8)={ref_q4} (diff={diff_q4})"
        );

        // IQ3_S 2-row vs 1-row exact equality, and vs f32(dequant(x_q8))
        let iq0 = random_iq3_s_blocks(&mut rng, nblocks);
        let iq1 = random_iq3_s_blocks(&mut rng, nblocks);
        let s0 = unsafe { vec_dot_iq3_s_q8_k_avx2(&iq0, &x_q8) };
        let s1 = unsafe { vec_dot_iq3_s_q8_k_avx2(&iq1, &x_q8) };
        let (p0, p1) = unsafe { vec_dot_iq3_s_q8_k_avx2_2rows(&iq0, &iq1, &x_q8) };
        assert_eq!(s0, p0, "2-row row0 mismatch: {s0} vs {p0}");
        assert_eq!(s1, p1, "2-row row1 mismatch: {s1} vs {p1}");

        let ref_iq0 = vec_dot_iq3_s_f32(&iq0, &x_from_q8);
        let diff_iq0 = (s0 - ref_iq0).abs();
        assert!(
            diff_iq0 < 1e-2,
            "IQ3_S Q8_K={s0} vs exact f32(x_q8)={ref_iq0} (diff={diff_iq0})"
        );
    }

    #[test]
    fn ggml_dequant_parity_iq4_xs_and_q8_0() {
        let mut rng = Rng::new(0x51a7_0000_1234_abcd);

        let blocks = 4;
        let n = blocks * QK_K;
        let iq_bytes = random_iq4_xs_blocks(&mut rng, blocks);
        let mut iq_rust = vec![0.0f32; n];
        let mut iq_ggml = vec![0.0f32; n];
        dequantize_iq4_xs(&iq_bytes, &mut iq_rust);
        assert!(
            ggml_dequantize_row(TTYPE_IQ4_XS, &iq_bytes, &mut iq_ggml),
            "ggml to_float missing for IQ4_XS"
        );
        let mut max_diff_iq = 0.0f32;
        for i in 0..n {
            max_diff_iq = max_diff_iq.max((iq_rust[i] - iq_ggml[i]).abs());
        }
        assert!(
            max_diff_iq < 1e-6,
            "IQ4_XS max_abs_diff vs ggml = {max_diff_iq:e}"
        );

        let q8_blocks = 4;
        let nq = q8_blocks * QK8_0;
        let q8_bytes = random_q8_0_blocks(&mut rng, q8_blocks);
        let mut q8_rust = vec![0.0f32; nq];
        let mut q8_ggml = vec![0.0f32; nq];
        dequantize_q8_0(&q8_bytes, &mut q8_rust);
        assert!(
            ggml_dequantize_row(TTYPE_Q8_0, &q8_bytes, &mut q8_ggml),
            "ggml to_float missing for Q8_0"
        );
        let mut max_diff_q8 = 0.0f32;
        for i in 0..nq {
            max_diff_q8 = max_diff_q8.max((q8_rust[i] - q8_ggml[i]).abs());
        }
        assert!(
            max_diff_q8 < 1e-6,
            "Q8_0 max_abs_diff vs ggml = {max_diff_q8:e}"
        );

        // Row byte sizes use the right elements-per-block for each type.
        assert_eq!(row_bytes_for(TTYPE_Q8_0, 64).unwrap(), 2 * BLOCK_Q8_0_BYTES);
        assert_eq!(row_bytes_for(TTYPE_IQ4_XS, 512).unwrap(), 2 * BLOCK_IQ4_XS_BYTES);
        assert!(row_bytes_for(TTYPE_Q8_0, 33).is_err());
    }

    #[test]
    fn iq4_xs_and_q8_0_matvec_and_q8_k_dots_match_scalar_f32() {
        let mut rng = Rng::new(0x77aa_55cc_1234_9876);
        let n_cols = 512;
        let n_rows = 3;
        let x = random_x(&mut rng, n_cols);
        let mut x_q8 = Vec::new();
        quantize_row_q8_k(&x, &mut x_q8);
        let x_from_q8 = dequant_q8_k_to_f32(&x_q8);

        // --- IQ4_XS ---
        let row_iq = row_bytes_for(TTYPE_IQ4_XS, n_cols).unwrap();
        let w_iq = random_iq4_xs_blocks(&mut rng, n_rows * (n_cols / QK_K));
        assert_eq!(w_iq.len(), n_rows * row_iq);
        let mut out = vec![0.0f32; n_rows];
        matvec_quant(&w_iq, TTYPE_IQ4_XS, n_rows, n_cols, &x, &mut out).unwrap();
        for r in 0..n_rows {
            let row = &w_iq[r * row_iq..(r + 1) * row_iq];
            // Compare against a scalar f32 dot over the same Q8_K activation
            // representation used internally by matvec_quant.
            let ref_q8 = vec_dot_iq4_xs_f32_scalar(row, &x_from_q8);
            let tol = 1e-2 * ref_q8.abs().max(1.0);
            assert!(
                (out[r] - ref_q8).abs() < tol,
                "IQ4_XS row {r}: matvec={} vs scalar f32 ref={ref_q8}",
                out[r]
            );
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                let fast = unsafe { vec_dot_iq4_xs_q8_k_avx2(row, &x_q8) };
                assert!(
                    (fast - ref_q8).abs() < tol,
                    "IQ4_XS AVX2 Q8_K={fast} vs scalar f32={ref_q8}"
                );
            }
        }

        // --- Q8_0 (n_cols multiple of QK_K so the Q8_K fast path is used) ---
        let row_q8 = row_bytes_for(TTYPE_Q8_0, n_cols).unwrap();
        assert_eq!(row_q8, (n_cols / QK8_0) * BLOCK_Q8_0_BYTES);
        let w_q8 = random_q8_0_blocks(&mut rng, n_rows * (n_cols / QK8_0));
        assert_eq!(w_q8.len(), n_rows * row_q8);
        let mut out_q8 = vec![0.0f32; n_rows];
        matvec_quant(&w_q8, TTYPE_Q8_0, n_rows, n_cols, &x, &mut out_q8).unwrap();
        for r in 0..n_rows {
            let row = &w_q8[r * row_q8..(r + 1) * row_q8];
            let ref_q8 = vec_dot_q8_0_f32_scalar(row, &x_from_q8);
            let tol = 1e-2 * ref_q8.abs().max(1.0);
            assert!(
                (out_q8[r] - ref_q8).abs() < tol,
                "Q8_0 row {r}: matvec={} vs scalar f32 ref={ref_q8}",
                out_q8[r]
            );
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                let fast = unsafe { vec_dot_q8_0_q8_k_avx2(row, &x_q8) };
                assert!(
                    (fast - ref_q8).abs() < tol,
                    "Q8_0 AVX2 Q8_K={fast} vs scalar f32={ref_q8}"
                );
            }
        }

        // Q8_0 also supports column counts that are not multiples of QK_K
        // (fallback scalar path must not panic or mis-index).
        let cols_small = 64;
        let row_small = row_bytes_for(TTYPE_Q8_0, cols_small).unwrap();
        let w_small = random_q8_0_blocks(&mut rng, 2 * (cols_small / QK8_0));
        let x_small = random_x(&mut rng, cols_small);
        let mut out_small = vec![0.0f32; 2];
        matvec_quant(&w_small, TTYPE_Q8_0, 2, cols_small, &x_small, &mut out_small).unwrap();
        for r in 0..2 {
            let ref_f32 = vec_dot_q8_0_f32_scalar(
                &w_small[r * row_small..(r + 1) * row_small],
                &x_small,
            );
            assert!((out_small[r] - ref_f32).abs() < 1e-4);
        }
    }

    #[test]
    fn ggml_dequant_parity_q3_k_q5_k_q6_k() {
        let mut rng = Rng::new(0x0bad_5eed_1357_2468);
        let blocks = 4;
        let n = blocks * QK_K;

        let q3_bytes = random_q3_k_blocks(&mut rng, blocks);
        let mut q3_rust = vec![0.0f32; n];
        let mut q3_ggml = vec![0.0f32; n];
        dequantize_row_q3_k(&q3_bytes, &mut q3_rust);
        assert!(
            ggml_dequantize_row(TTYPE_Q3_K, &q3_bytes, &mut q3_ggml),
            "ggml to_float missing for Q3_K"
        );
        let mut max_diff_q3 = 0.0f32;
        for i in 0..n {
            max_diff_q3 = max_diff_q3.max((q3_rust[i] - q3_ggml[i]).abs());
        }
        assert!(
            max_diff_q3 < 1e-5,
            "Q3_K max_abs_diff vs ggml = {max_diff_q3:e}"
        );

        let q5_bytes = random_q5_k_blocks(&mut rng, blocks);
        let mut q5_rust = vec![0.0f32; n];
        let mut q5_ggml = vec![0.0f32; n];
        dequantize_row_q5_k(&q5_bytes, &mut q5_rust);
        assert!(
            ggml_dequantize_row(TTYPE_Q5_K, &q5_bytes, &mut q5_ggml),
            "ggml to_float missing for Q5_K"
        );
        let mut max_diff_q5 = 0.0f32;
        for i in 0..n {
            max_diff_q5 = max_diff_q5.max((q5_rust[i] - q5_ggml[i]).abs());
        }
        assert!(
            max_diff_q5 < 1e-5,
            "Q5_K max_abs_diff vs ggml = {max_diff_q5:e}"
        );

        let q6_bytes = random_q6_k_blocks(&mut rng, blocks);
        let mut q6_rust = vec![0.0f32; n];
        let mut q6_ggml = vec![0.0f32; n];
        dequantize_row_q6_k(&q6_bytes, &mut q6_rust);
        assert!(
            ggml_dequantize_row(TTYPE_Q6_K, &q6_bytes, &mut q6_ggml),
            "ggml to_float missing for Q6_K"
        );
        let mut max_diff_q6 = 0.0f32;
        for i in 0..n {
            max_diff_q6 = max_diff_q6.max((q6_rust[i] - q6_ggml[i]).abs());
        }
        assert!(
            max_diff_q6 < 1e-5,
            "Q6_K max_abs_diff vs ggml = {max_diff_q6:e}"
        );
        eprintln!(
            "Q3_K/Q5_K/Q6_K ggml parity: {max_diff_q3:e}/{max_diff_q5:e}/{max_diff_q6:e}"
        );
    }

    #[test]
    fn dequantize_then_dot_matches_fused_q3_k_q5_k_q6_k() {
        let mut rng = Rng::new(0xdead_beef_cafe_f00d);
        let nblocks = 3;
        let n = nblocks * QK_K;
        let x = random_x(&mut rng, n);

        let q3 = random_q3_k_blocks(&mut rng, nblocks);
        let mut y3 = vec![0.0f32; n];
        dequantize_row_q3_k(&q3, &mut y3);
        let naive3: f32 = y3.iter().zip(&x).map(|(w, a)| w * a).sum();
        let scalar3 = vec_dot_q3_k_f32_scalar(&q3, &x);
        let public3 = vec_dot_q3_k_f32(&q3, &x);
        let rel3 = (naive3 - scalar3).abs() / naive3.abs().max(1e-3);
        let rel3p = (naive3 - public3).abs() / naive3.abs().max(1e-3);
        assert!(rel3 < 1e-4, "Q3_K naive {naive3} vs scalar {scalar3} rel={rel3}");
        assert!(rel3p < 1e-4, "Q3_K naive {naive3} vs public {public3} rel={rel3p}");

        let q5 = random_q5_k_blocks(&mut rng, nblocks);
        let mut y5 = vec![0.0f32; n];
        dequantize_row_q5_k(&q5, &mut y5);
        let naive5: f32 = y5.iter().zip(&x).map(|(w, a)| w * a).sum();
        let scalar5 = vec_dot_q5_k_f32_scalar(&q5, &x);
        let public5 = vec_dot_q5_k_f32(&q5, &x);
        let rel5 = (naive5 - scalar5).abs() / naive5.abs().max(1e-3);
        let rel5p = (naive5 - public5).abs() / naive5.abs().max(1e-3);
        assert!(rel5 < 1e-4, "Q5_K naive {naive5} vs scalar {scalar5} rel={rel5}");
        assert!(rel5p < 1e-4, "Q5_K naive {naive5} vs public {public5} rel={rel5p}");

        let q6 = random_q6_k_blocks(&mut rng, nblocks);
        let mut y6 = vec![0.0f32; n];
        dequantize_row_q6_k(&q6, &mut y6);
        let naive6: f32 = y6.iter().zip(&x).map(|(w, a)| w * a).sum();
        let scalar6 = vec_dot_q6_k_f32_scalar(&q6, &x);
        let public6 = vec_dot_q6_k_f32(&q6, &x);
        let rel6 = (naive6 - scalar6).abs() / naive6.abs().max(1e-3);
        let rel6p = (naive6 - public6).abs() / naive6.abs().max(1e-3);
        assert!(rel6 < 1e-4, "Q6_K naive {naive6} vs scalar {scalar6} rel={rel6}");
        assert!(rel6p < 1e-4, "Q6_K naive {naive6} vs public {public6} rel={rel6p}");
    }

    #[test]
    fn q3_k_q5_k_q6_k_matvec_paths() {
        let mut rng = Rng::new(0x77aa_55cc_1234_9876);
        let n_cols = 512;
        let n_rows = 3;
        let x = random_x(&mut rng, n_cols);
        let mut x_q8 = Vec::new();
        quantize_row_q8_k(&x, &mut x_q8);
        let x_from_q8 = dequant_q8_k_to_f32(&x_q8);

        for &ttype in &[TTYPE_Q3_K, TTYPE_Q5_K, TTYPE_Q6_K] {
            let row_bytes = row_bytes_for(ttype, n_cols).unwrap();
            let block_bytes = block_bytes_for_ttype(ttype).unwrap();
            let weights = match ttype {
                TTYPE_Q3_K => random_q3_k_blocks(&mut rng, n_rows * (n_cols / QK_K)),
                TTYPE_Q5_K => random_q5_k_blocks(&mut rng, n_rows * (n_cols / QK_K)),
                TTYPE_Q6_K => random_q6_k_blocks(&mut rng, n_rows * (n_cols / QK_K)),
                _ => unreachable!(),
            };
            assert_eq!(row_bytes, (n_cols / QK_K) * block_bytes);
            assert_eq!(weights.len(), n_rows * row_bytes);

            let mut out = vec![0.0f32; n_rows];
            matvec_quant(&weights, ttype, n_rows, n_cols, &x, &mut out).unwrap();
            for r in 0..n_rows {
                let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                let mut deq = vec![0.0f32; n_cols];
                match ttype {
                    TTYPE_Q3_K => dequantize_row_q3_k(row, &mut deq),
                    TTYPE_Q5_K => dequantize_row_q5_k(row, &mut deq),
                    TTYPE_Q6_K => dequantize_row_q6_k(row, &mut deq),
                    _ => unreachable!(),
                }
                let ref_f32: f32 = deq.iter().zip(&x).map(|(w, a)| w * a).sum();
                let rel = (out[r] - ref_f32).abs() / ref_f32.abs().max(1e-3);
                assert!(
                    rel < 1e-4,
                    "ttype={ttype} row {r}: matvec={} vs ref={ref_f32} rel={rel}",
                    out[r]
                );
            }

            let mut out_q8 = vec![0.0f32; n_rows];
            matvec_quant_q8(&weights, ttype, n_rows, n_cols, &x_q8, &mut out_q8).unwrap();
            for r in 0..n_rows {
                let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                let ref_scalar = match ttype {
                    TTYPE_Q3_K => vec_dot_q3_k_f32_scalar(row, &x_from_q8),
                    TTYPE_Q5_K => vec_dot_q5_k_f32_scalar(row, &x_from_q8),
                    TTYPE_Q6_K => vec_dot_q6_k_f32_scalar(row, &x_from_q8),
                    _ => unreachable!(),
                };
                let rel = (out_q8[r] - ref_scalar).abs() / ref_scalar.abs().max(1e-3);
                assert!(
                    rel < 1e-4,
                    "ttype={ttype} row {r}: q8 matvec={} vs scalar={ref_scalar} rel={rel}",
                    out_q8[r]
                );
            }
        }
    }
}
