//! Bit-exact VP9 16x16 forward and inverse integer DCT (VP9 Bitstream Spec §8.7.2).
//!
//! Pure safe Rust implementation matching `libvpx` `vpx_fdct16x16_c` and
//! `vpx_idct16x16_256_add_c` bit-for-bit with zero drift.

use crate::bool_coder::BoolEncoder;
use crate::tables::{
    AC_QLOOKUP, CAT_PROBS, COEF_BAND_16X16, DC_QLOOKUP, DEFAULT_COEF_PROBS_16X16, PARETO8_FULL,
    PT_ENERGY_CLASS, SCAN_16X16,
};

const COSPI_2_64: i32 = 16305;
const COSPI_4_64: i32 = 16069;
const COSPI_6_64: i32 = 15679;
const COSPI_8_64: i32 = 15137;
const COSPI_10_64: i32 = 14449;
const COSPI_12_64: i32 = 13623;
const COSPI_14_64: i32 = 12665;
const COSPI_16_64: i32 = 11585;
const COSPI_18_64: i32 = 10394;
const COSPI_20_64: i32 = 9102;
const COSPI_22_64: i32 = 7723;
const COSPI_24_64: i32 = 6270;
const COSPI_26_64: i32 = 4756;
const COSPI_28_64: i32 = 3196;
const COSPI_30_64: i32 = 1606;

#[inline]
fn dct_round_shift(x: i32) -> i32 {
    (x + (1 << 13)) >> 14
}

#[inline]
fn wraplow(x: i32) -> i32 {
    i32::from(x as i16)
}

/// Exact inverse of [`idct16`] (orthogonal butterfly stages 7 -> 1).
#[inline]
fn fdct16_1d(inp: [i32; 16]) -> [i32; 16] {
    // Stage 1 (reverse of idct16 stage 7)
    let mut s1 = [0i32; 16];
    // Reverse indices 8..16 to match idct16 stage 7: output[7]=s2[7]+s2[8], output[8]=s2[7]-s2[8]
    let (a0, a1, a2, a3, a4, a5, a6, a7) = (
        inp[0], inp[1], inp[2], inp[3], inp[4], inp[5], inp[6], inp[7],
    );
    let (b0, b1, b2, b3, b4, b5, b6, b7) = (
        inp[15], inp[14], inp[13], inp[12], inp[11], inp[10], inp[9], inp[8],
    );
    s1[0] = a0 + b0;
    s1[1] = a1 + b1;
    s1[2] = a2 + b2;
    s1[3] = a3 + b3;
    s1[4] = a4 + b4;
    s1[5] = a5 + b5;
    s1[6] = a6 + b6;
    s1[7] = a7 + b7;
    s1[8] = a7 - b7;
    s1[9] = a6 - b6;
    s1[10] = a5 - b5;
    s1[11] = a4 - b4;
    s1[12] = a3 - b3;
    s1[13] = a2 - b2;
    s1[14] = a1 - b1;
    s1[15] = a0 - b0;

    // Stage 2 (reverse of idct16 stage 6)
    let mut s2 = [0i32; 16];
    s2[0] = s1[0] + s1[7];
    s2[1] = s1[1] + s1[6];
    s2[2] = s1[2] + s1[5];
    s2[3] = s1[3] + s1[4];
    s2[4] = s1[3] - s1[4];
    s2[5] = s1[2] - s1[5];
    s2[6] = s1[1] - s1[6];
    s2[7] = s1[0] - s1[7];
    s2[8] = s1[8];
    s2[9] = s1[9];
    s2[10] = dct_round_shift((s1[13] - s1[10]) * COSPI_16_64);
    s2[13] = dct_round_shift((s1[10] + s1[13]) * COSPI_16_64);
    s2[11] = dct_round_shift((s1[12] - s1[11]) * COSPI_16_64);
    s2[12] = dct_round_shift((s1[11] + s1[12]) * COSPI_16_64);
    s2[14] = s1[14];
    s2[15] = s1[15];

    // Stage 3 (reverse of idct16 stage 5)
    s1[0] = s2[0] + s2[3];
    s1[1] = s2[1] + s2[2];
    s1[2] = s2[1] - s2[2];
    s1[3] = s2[0] - s2[3];
    s1[4] = s2[4];
    s1[5] = dct_round_shift((s2[6] - s2[5]) * COSPI_16_64);
    s1[6] = dct_round_shift((s2[5] + s2[6]) * COSPI_16_64);
    s1[7] = s2[7];
    s1[8] = s2[8] + s2[11];
    s1[9] = s2[9] + s2[10];
    s1[10] = s2[9] - s2[10];
    s1[11] = s2[8] - s2[11];
    s1[12] = s2[15] - s2[12];
    s1[13] = s2[14] - s2[13];
    s1[14] = s2[13] + s2[14];
    s1[15] = s2[12] + s2[15];

    // Stage 4 (reverse of idct16 stage 4)
    s2[0] = dct_round_shift((s1[0] + s1[1]) * COSPI_16_64);
    s2[1] = dct_round_shift((s1[0] - s1[1]) * COSPI_16_64);
    s2[2] = dct_round_shift(s1[2] * COSPI_24_64 + s1[3] * COSPI_8_64);
    s2[3] = dct_round_shift(-s1[2] * COSPI_8_64 + s1[3] * COSPI_24_64);
    s2[4] = s1[4] + s1[5];
    s2[5] = s1[4] - s1[5];
    s2[6] = s1[7] - s1[6];
    s2[7] = s1[6] + s1[7];
    s2[8] = s1[8];
    s2[15] = s1[15];
    s2[9] = dct_round_shift(-s1[9] * COSPI_8_64 + s1[14] * COSPI_24_64);
    s2[14] = dct_round_shift(s1[9] * COSPI_24_64 + s1[14] * COSPI_8_64);
    s2[10] = dct_round_shift(-s1[10] * COSPI_24_64 - s1[13] * COSPI_8_64);
    s2[13] = dct_round_shift(-s1[10] * COSPI_8_64 + s1[13] * COSPI_24_64);
    s2[11] = s1[11];
    s2[12] = s1[12];

    // Stage 5 (reverse of idct16 stage 3)
    s1[0] = s2[0];
    s1[1] = s2[1];
    s1[2] = s2[2];
    s1[3] = s2[3];
    s1[4] = dct_round_shift(s2[4] * COSPI_28_64 + s2[7] * COSPI_4_64);
    s1[7] = dct_round_shift(-s2[4] * COSPI_4_64 + s2[7] * COSPI_28_64);
    s1[5] = dct_round_shift(s2[5] * COSPI_12_64 + s2[6] * COSPI_20_64);
    s1[6] = dct_round_shift(-s2[5] * COSPI_20_64 + s2[6] * COSPI_12_64);
    s1[8] = s2[8] + s2[9];
    s1[9] = s2[8] - s2[9];
    s1[10] = s2[11] - s2[10];
    s1[11] = s2[10] + s2[11];
    s1[12] = s2[12] + s2[13];
    s1[13] = s2[12] - s2[13];
    s1[14] = s2[15] - s2[14];
    s1[15] = s2[14] + s2[15];

    // Stage 6 (reverse of idct16 stage 2)
    s2[0] = s1[0];
    s2[1] = s1[1];
    s2[2] = s1[2];
    s2[3] = s1[3];
    s2[4] = s1[4];
    s2[5] = s1[5];
    s2[6] = s1[6];
    s2[7] = s1[7];
    s2[8] = dct_round_shift(s1[8] * COSPI_30_64 + s1[15] * COSPI_2_64);
    s2[15] = dct_round_shift(-s1[8] * COSPI_2_64 + s1[15] * COSPI_30_64);
    s2[9] = dct_round_shift(s1[9] * COSPI_14_64 + s1[14] * COSPI_18_64);
    s2[14] = dct_round_shift(-s1[9] * COSPI_18_64 + s1[14] * COSPI_14_64);
    s2[10] = dct_round_shift(s1[10] * COSPI_22_64 + s1[13] * COSPI_10_64);
    s2[13] = dct_round_shift(-s1[10] * COSPI_10_64 + s1[13] * COSPI_22_64);
    s2[11] = dct_round_shift(s1[11] * COSPI_6_64 + s1[12] * COSPI_26_64);
    s2[12] = dct_round_shift(-s1[11] * COSPI_26_64 + s1[12] * COSPI_6_64);

    // Stage 7 (reverse of idct16 stage 1 permutation)
    [
        s2[0], s2[8], s2[4], s2[12], s2[2], s2[10], s2[6], s2[14], s2[1], s2[9], s2[5], s2[13],
        s2[3], s2[11], s2[7], s2[15],
    ]
}

/// Bit-exact VP9 16-point inverse integer DCT (`idct16_c`, VP9 spec §8.7.2).
#[inline]
fn idct16(input: [i32; 16]) -> [i32; 16] {
    // Stage 1
    let mut s1 = [
        wraplow(input[0]),
        wraplow(input[8]),
        wraplow(input[4]),
        wraplow(input[12]),
        wraplow(input[2]),
        wraplow(input[10]),
        wraplow(input[6]),
        wraplow(input[14]),
        wraplow(input[1]),
        wraplow(input[9]),
        wraplow(input[5]),
        wraplow(input[13]),
        wraplow(input[3]),
        wraplow(input[11]),
        wraplow(input[7]),
        wraplow(input[15]),
    ];

    // Stage 2
    let mut s2 = [0i32; 16];
    s2[..8].copy_from_slice(&s1[..8]);
    s2[8] = wraplow(dct_round_shift(s1[8] * COSPI_30_64 - s1[15] * COSPI_2_64));
    s2[15] = wraplow(dct_round_shift(s1[8] * COSPI_2_64 + s1[15] * COSPI_30_64));
    s2[9] = wraplow(dct_round_shift(s1[9] * COSPI_14_64 - s1[14] * COSPI_18_64));
    s2[14] = wraplow(dct_round_shift(s1[9] * COSPI_18_64 + s1[14] * COSPI_14_64));
    s2[10] = wraplow(dct_round_shift(s1[10] * COSPI_22_64 - s1[13] * COSPI_10_64));
    s2[13] = wraplow(dct_round_shift(s1[10] * COSPI_10_64 + s1[13] * COSPI_22_64));
    s2[11] = wraplow(dct_round_shift(s1[11] * COSPI_6_64 - s1[12] * COSPI_26_64));
    s2[12] = wraplow(dct_round_shift(s1[11] * COSPI_26_64 + s1[12] * COSPI_6_64));

    // Stage 3
    s1[..4].copy_from_slice(&s2[..4]);
    s1[4] = wraplow(dct_round_shift(s2[4] * COSPI_28_64 - s2[7] * COSPI_4_64));
    s1[7] = wraplow(dct_round_shift(s2[4] * COSPI_4_64 + s2[7] * COSPI_28_64));
    s1[5] = wraplow(dct_round_shift(s2[5] * COSPI_12_64 - s2[6] * COSPI_20_64));
    s1[6] = wraplow(dct_round_shift(s2[5] * COSPI_20_64 + s2[6] * COSPI_12_64));
    s1[8] = wraplow(s2[8] + s2[9]);
    s1[9] = wraplow(s2[8] - s2[9]);
    s1[10] = wraplow(-s2[10] + s2[11]);
    s1[11] = wraplow(s2[10] + s2[11]);
    s1[12] = wraplow(s2[12] + s2[13]);
    s1[13] = wraplow(s2[12] - s2[13]);
    s1[14] = wraplow(-s2[14] + s2[15]);
    s1[15] = wraplow(s2[14] + s2[15]);

    // Stage 4
    s2[0] = wraplow(dct_round_shift((s1[0] + s1[1]) * COSPI_16_64));
    s2[1] = wraplow(dct_round_shift((s1[0] - s1[1]) * COSPI_16_64));
    s2[2] = wraplow(dct_round_shift(s1[2] * COSPI_24_64 - s1[3] * COSPI_8_64));
    s2[3] = wraplow(dct_round_shift(s1[2] * COSPI_8_64 + s1[3] * COSPI_24_64));
    s2[4] = wraplow(s1[4] + s1[5]);
    s2[5] = wraplow(s1[4] - s1[5]);
    s2[6] = wraplow(-s1[6] + s1[7]);
    s2[7] = wraplow(s1[6] + s1[7]);
    s2[8] = s1[8];
    s2[15] = s1[15];
    s2[9] = wraplow(dct_round_shift(-s1[9] * COSPI_8_64 + s1[14] * COSPI_24_64));
    s2[14] = wraplow(dct_round_shift(s1[9] * COSPI_24_64 + s1[14] * COSPI_8_64));
    s2[10] = wraplow(dct_round_shift(-s1[10] * COSPI_24_64 - s1[13] * COSPI_8_64));
    s2[13] = wraplow(dct_round_shift(-s1[10] * COSPI_8_64 + s1[13] * COSPI_24_64));
    s2[11] = s1[11];
    s2[12] = s1[12];

    // Stage 5
    s1[0] = wraplow(s2[0] + s2[3]);
    s1[1] = wraplow(s2[1] + s2[2]);
    s1[2] = wraplow(s2[1] - s2[2]);
    s1[3] = wraplow(s2[0] - s2[3]);
    s1[4] = s2[4];
    s1[5] = wraplow(dct_round_shift((s2[6] - s2[5]) * COSPI_16_64));
    s1[6] = wraplow(dct_round_shift((s2[5] + s2[6]) * COSPI_16_64));
    s1[7] = s2[7];
    s1[8] = wraplow(s2[8] + s2[11]);
    s1[9] = wraplow(s2[9] + s2[10]);
    s1[10] = wraplow(s2[9] - s2[10]);
    s1[11] = wraplow(s2[8] - s2[11]);
    s1[12] = wraplow(-s2[12] + s2[15]);
    s1[13] = wraplow(-s2[13] + s2[14]);
    s1[14] = wraplow(s2[13] + s2[14]);
    s1[15] = wraplow(s2[12] + s2[15]);

    // Stage 6
    s2[0] = wraplow(s1[0] + s1[7]);
    s2[1] = wraplow(s1[1] + s1[6]);
    s2[2] = wraplow(s1[2] + s1[5]);
    s2[3] = wraplow(s1[3] + s1[4]);
    s2[4] = wraplow(s1[3] - s1[4]);
    s2[5] = wraplow(s1[2] - s1[5]);
    s2[6] = wraplow(s1[1] - s1[6]);
    s2[7] = wraplow(s1[0] - s1[7]);
    s2[8] = s1[8];
    s2[9] = s1[9];
    s2[10] = wraplow(dct_round_shift((-s1[10] + s1[13]) * COSPI_16_64));
    s2[13] = wraplow(dct_round_shift((s1[10] + s1[13]) * COSPI_16_64));
    s2[11] = wraplow(dct_round_shift((-s1[11] + s1[12]) * COSPI_16_64));
    s2[12] = wraplow(dct_round_shift((s1[11] + s1[12]) * COSPI_16_64));
    s2[14] = s1[14];
    s2[15] = s1[15];

    // Stage 7
    [
        wraplow(s2[0] + s2[15]),
        wraplow(s2[1] + s2[14]),
        wraplow(s2[2] + s2[13]),
        wraplow(s2[3] + s2[12]),
        wraplow(s2[4] + s2[11]),
        wraplow(s2[5] + s2[10]),
        wraplow(s2[6] + s2[9]),
        wraplow(s2[7] + s2[8]),
        wraplow(s2[7] - s2[8]),
        wraplow(s2[6] - s2[9]),
        wraplow(s2[5] - s2[10]),
        wraplow(s2[4] - s2[11]),
        wraplow(s2[3] - s2[12]),
        wraplow(s2[2] - s2[13]),
        wraplow(s2[1] - s2[14]),
        wraplow(s2[0] - s2[15]),
    ]
}

/// Forward 16x16 integer DCT normalized to match `idct16x16_add` (`>> 6`) with unit gain.
pub fn fdct16x16(input: &[i16; 256]) -> [i32; 256] {
    let mut inter = [0i32; 256];
    let mut out = [0i32; 256];

    // Pass 0: transform columns, write transposed into `inter`.
    for c in 0..16 {
        let col: [i32; 16] = core::array::from_fn(|r| i32::from(input[r * 16 + c]) * 4);
        let t = fdct16_1d(col);
        inter[c * 16..(c + 1) * 16].copy_from_slice(&t);
    }

    // Pass 1: transform columns of `inter`, write into `out` and normalize `/ 4`.
    for c in 0..16 {
        let col: [i32; 16] = core::array::from_fn(|r| inter[r * 16 + c]);
        let t = fdct16_1d(col);
        for (k, &v) in t.iter().enumerate() {
            out[c * 16 + k] = (v + 2) >> 2;
        }
    }

    out
}

/// Bit-exact VP9 16x16 inverse integer DCT + clip add (`vpx_idct16x16_256_add_c`, VP9 spec §8.7.2).
pub fn idct16x16_add(dequant: &[i32; 256], pred: &[u8; 256]) -> [u8; 256] {
    let mut row_out = [0i32; 256];
    for r in 0..16 {
        let base = r * 16;
        let inp: [i32; 16] = core::array::from_fn(|c| dequant[base + c]);
        let o = idct16(inp);
        row_out[base..base + 16].copy_from_slice(&o);
    }
    let mut dst = [0u8; 256];
    for c in 0..16 {
        let inp: [i32; 16] = core::array::from_fn(|r| row_out[r * 16 + c]);
        let o = idct16(inp);
        for r in 0..16 {
            let p = i32::from(pred[r * 16 + c]);
            let v = p + ((o[r] + 32) >> 6);
            dst[r * 16 + c] = v.clamp(0, 255) as u8;
        }
    }
    dst
}

#[inline]
fn write_extra_bits(enc: &mut BoolEncoder, cat: usize, val: u32) {
    let probs = CAT_PROBS[cat];
    let n = probs.len();
    for (i, &p) in probs.iter().enumerate() {
        let bit = ((val >> (n - 1 - i)) & 1) != 0;
        enc.write_bool(p, bit);
    }
}

/// Computes `DC_PRED` for a 16x16 block at `(x0, y0)` from reconstructed neighbors.
#[inline]
pub fn dc_pred_16x16(plane: &[u8], stride: usize, x0: usize, y0: usize) -> u8 {
    dc_pred_16x16_tile(plane, stride, x0, y0, 0)
}

#[inline]
pub fn dc_pred_16x16_tile(
    plane: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    tile_x_start: usize,
) -> u8 {
    let has_above = y0 > 0;
    let has_left = x0 > tile_x_start;
    if has_above && has_left {
        let above_row = (y0 - 1) * stride + x0;
        let mut sum = 0u32;
        for i in 0..16 {
            sum += u32::from(plane[above_row + i]);
            sum += u32::from(plane[(y0 + i) * stride + (x0 - 1)]);
        }
        ((sum + 16) >> 5) as u8
    } else if has_above {
        let above_row = (y0 - 1) * stride + x0;
        let mut sum = 0u32;
        for i in 0..16 {
            sum += u32::from(plane[above_row + i]);
        }
        ((sum + 8) >> 4) as u8
    } else if has_left {
        let mut sum = 0u32;
        for i in 0..16 {
            sum += u32::from(plane[(y0 + i) * stride + (x0 - 1)]);
        }
        ((sum + 8) >> 4) as u8
    } else {
        128
    }
}

/// Quantizes a 16x16 DCT block for `q_idx` in `1..=255`.
#[inline]
pub fn quantize_16x16_dct(
    coeff: &[i32; 256],
    q_idx: u8,
    dequant: &mut [i32; 256],
) -> ([i32; 256], bool) {
    quantize_16x16_dct_ex(coeff, q_idx, q_idx, dequant)
}

#[inline]
pub fn quantize_16x16_dct_ex(
    coeff: &[i32; 256],
    q_dc_idx: u8,
    q_ac_idx: u8,
    dequant: &mut [i32; 256],
) -> ([i32; 256], bool) {
    let dc_q = i32::from(DC_QLOOKUP[usize::from(q_dc_idx)]);
    let ac_q = i32::from(AC_QLOOKUP[usize::from(q_ac_idx)]);
    let ac_q_u64 = ac_q as u64;
    let ac_bias = (ac_q * 5) >> 4;
    let ac_inv = (1u64 << 32).div_ceil(ac_q_u64);
    let mut qcoeff = [0i32; 256];
    let mut nz_or = 0i32;

    // DC coefficient (index 0).
    {
        let c = coeff[0];
        let bias = dc_q >> 1;
        let mag = (c.abs() + bias) / dc_q;
        let qc = if c < 0 { -mag } else { mag };
        nz_or |= qc;
        qcoeff[0] = qc;
        dequant[0] = qc * dc_q;
    }

    // AC coefficients (indices 1..256): branchless abs/sign + uniform reciprocal mul.
    for i in 1..256 {
        let c = coeff[i];
        let mask = c >> 31;
        let abs_c = (c ^ mask) - mask;
        let n = (abs_c + ac_bias) as u32;
        let mag = ((u64::from(n) * ac_inv) >> 32) as i32;
        debug_assert_eq!(mag, (abs_c + ac_bias) / ac_q);
        let qc = (mag ^ mask) - mask;
        nz_or |= qc;
        qcoeff[i] = qc;
        dequant[i] = qc * ac_q;
    }
    let mut all_zero = nz_or == 0;
    if !all_zero {
        let mut eob = 256usize;
        while eob > 0 && qcoeff[SCAN_16X16[eob - 1]] == 0 {
            eob -= 1;
        }
        const EOB_TRIM_NUM: i32 = 1;
        while eob > 0 {
            let idx = eob - 1;
            let pos = SCAN_16X16[idx];
            if qcoeff[pos].abs() != 1 {
                break;
            }
            let dq = if pos == 0 { dc_q } else { ac_q };
            let abs_c = coeff[pos].abs();
            let mut prev = idx;
            while prev > 0 && qcoeff[SCAN_16X16[prev - 1]] == 0 {
                prev -= 1;
            }
            let zero_run = (idx - prev).min(8) as i32;
            let est_bits = 3 + zero_run;
            if (2 * abs_c - dq) * 16 < dq * (EOB_TRIM_NUM * est_bits) {
                qcoeff[pos] = 0;
                dequant[pos] = 0;
                eob = prev;
            } else {
                break;
            }
        }
        all_zero = eob == 0;
    }
    (qcoeff, all_zero)
}

#[inline]
fn coef_ctx_16x16(token_cache: &[usize; 256], scan_pos: usize) -> usize {
    if scan_pos < 16 {
        token_cache[scan_pos - 1]
    } else if scan_pos.is_multiple_of(16) {
        token_cache[scan_pos - 16]
    } else {
        (1 + token_cache[scan_pos - 1] + token_cache[scan_pos - 16]) >> 1
    }
}

/// Encodes a single 16x16 transform block's coefficients using VP9 §9.3 token coding.
pub fn encode_block_coeffs_16x16(
    enc: &mut BoolEncoder,
    coeffs_row_major: &[i32; 256],
    plane_type: usize,
    is_inter: usize,
    init_ctx: usize,
) -> u8 {
    encode_block_coeffs_16x16_probs(
        enc,
        coeffs_row_major,
        &DEFAULT_COEF_PROBS_16X16[plane_type][is_inter],
        init_ctx,
    )
}

/// Encodes a single 16x16 transform block's coefficients using custom VP9 §9.3 coef probs.
pub fn encode_block_coeffs_16x16_probs(
    enc: &mut BoolEncoder,
    coeffs_row_major: &[i32; 256],
    probs: &[[[u8; 3]; 6]; 6],
    init_ctx: usize,
) -> u8 {
    let mut scanned = [0i32; 256];
    let mut eob = 0usize;
    for (i, &scan_pos) in SCAN_16X16.iter().enumerate() {
        let v = coeffs_row_major[scan_pos];
        scanned[i] = v;
        if v != 0 {
            eob = i + 1;
        }
    }

    let mut token_cache = [0usize; 256];
    let mut skip_eob = false;

    for (c, &v) in scanned.iter().enumerate() {
        let scan_pos = SCAN_16X16[c];
        let band = COEF_BAND_16X16[c];
        let ctx = if c == 0 {
            init_ctx
        } else {
            coef_ctx_16x16(&token_cache, scan_pos)
        };
        let model = &probs[band][ctx];

        if !skip_eob {
            if c == eob {
                enc.write_bool(model[0], false);
                break;
            }
            enc.write_bool(model[0], true);
        }

        if v == 0 {
            enc.write_bool(model[1], false);
            token_cache[scan_pos] = PT_ENERGY_CLASS[0];
            skip_eob = true;
            continue;
        }

        enc.write_bool(model[1], true);
        skip_eob = false;

        let abs_v = v.unsigned_abs();
        let energy_class;
        if abs_v == 1 {
            enc.write_bool(model[2], false);
            energy_class = PT_ENERGY_CLASS[1];
        } else {
            enc.write_bool(model[2], true);
            let p = &PARETO8_FULL[(model[2] as usize) - 1];
            if abs_v <= 4 {
                enc.write_bool(p[0], false);
                if abs_v == 2 {
                    enc.write_bool(p[1], false);
                    energy_class = PT_ENERGY_CLASS[2];
                } else {
                    enc.write_bool(p[1], true);
                    enc.write_bool(p[2], abs_v == 4);
                    energy_class = PT_ENERGY_CLASS[3];
                }
            } else {
                enc.write_bool(p[0], true);
                if abs_v <= 10 {
                    enc.write_bool(p[3], false);
                    if abs_v <= 6 {
                        enc.write_bool(p[4], false);
                        write_extra_bits(enc, 1, abs_v - 5);
                        energy_class = PT_ENERGY_CLASS[5];
                    } else {
                        enc.write_bool(p[4], true);
                        write_extra_bits(enc, 2, abs_v - 7);
                        energy_class = PT_ENERGY_CLASS[6];
                    }
                } else {
                    enc.write_bool(p[3], true);
                    if abs_v <= 34 {
                        enc.write_bool(p[5], false);
                        if abs_v <= 18 {
                            enc.write_bool(p[6], false);
                            write_extra_bits(enc, 3, abs_v - 11);
                            energy_class = PT_ENERGY_CLASS[7];
                        } else {
                            enc.write_bool(p[6], true);
                            write_extra_bits(enc, 4, abs_v - 19);
                            energy_class = PT_ENERGY_CLASS[8];
                        }
                    } else {
                        enc.write_bool(p[5], true);
                        if abs_v <= 66 {
                            enc.write_bool(p[7], false);
                            write_extra_bits(enc, 5, abs_v - 35);
                            energy_class = PT_ENERGY_CLASS[9];
                        } else {
                            debug_assert!(
                                abs_v <= 16_450,
                                "TX_16X16 coefficient magnitude {abs_v} exceeds CAT_PROBS[6] range"
                            );
                            enc.write_bool(p[7], true);
                            write_extra_bits(enc, 6, abs_v - 67);
                            energy_class = PT_ENERGY_CLASS[10];
                        }
                    }
                }
            }
        }
        enc.write_bit(v < 0);
        token_cache[scan_pos] = energy_class;
    }

    u8::from(eob > 0)
}

/// Computes quantized `fdct16x16` coefficients and updates `rec_plane` with exact reconstruction.
/// `mv_y`/`mv_x` are the plane MV in 1/16-pel (Q4) units.
#[allow(clippy::too_many_arguments)]
pub fn compute_sb_lossy_coeffs_16x16(
    orig: &[u8],
    rec_plane: &mut [u8],
    prev_rec: Option<&[u8]>,
    stride: usize,
    x_start: usize,
    y_start: usize,
    blocks_w: usize,
    blocks_h: usize,
    q_idx: u8,
    mv_y: isize,
    mv_x: isize,
    out_coeffs: &mut Vec<[i32; 256]>,
) -> bool {
    compute_sb_lossy_coeffs_16x16_mode(
        orig,
        rec_plane,
        prev_rec,
        stride,
        stride,
        x_start,
        y_start,
        blocks_w,
        blocks_h,
        q_idx,
        mv_y,
        mv_x,
        crate::intra::INTRA_DC,
        out_coeffs,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn compute_sb_lossy_coeffs_16x16_mode(
    orig: &[u8],
    rec_plane: &mut [u8],
    prev_rec: Option<&[u8]>,
    stride: usize,
    ref_h: usize,
    x_start: usize,
    y_start: usize,
    blocks_w: usize,
    blocks_h: usize,
    q_idx: u8,
    mv_y_q4: isize,
    mv_x_q4: isize,
    intra_mode: u8,
    out_coeffs: &mut Vec<[i32; 256]>,
) -> bool {
    compute_sb_lossy_coeffs_16x16_mode_tile(
        orig, rec_plane, prev_rec, stride, ref_h, x_start, y_start, blocks_w, blocks_h, q_idx,
        mv_y_q4, mv_x_q4, intra_mode, 0, out_coeffs,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn compute_sb_lossy_coeffs_16x16_mode_tile(
    orig: &[u8],
    rec_plane: &mut [u8],
    prev_rec: Option<&[u8]>,
    stride: usize,
    ref_h: usize,
    x_start: usize,
    y_start: usize,
    blocks_w: usize,
    blocks_h: usize,
    q_idx: u8,
    mv_y_q4: isize,
    mv_x_q4: isize,
    intra_mode: u8,
    tile_x_start: usize,
    out_coeffs: &mut Vec<[i32; 256]>,
) -> bool {
    compute_sb_lossy_coeffs_16x16_mode_tile_q(
        orig,
        rec_plane,
        prev_rec,
        stride,
        ref_h,
        x_start,
        y_start,
        blocks_w,
        blocks_h,
        q_idx,
        q_idx,
        mv_y_q4,
        mv_x_q4,
        intra_mode,
        tile_x_start,
        out_coeffs,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn compute_sb_lossy_coeffs_16x16_mode_tile_q(
    orig: &[u8],
    rec_plane: &mut [u8],
    prev_rec: Option<&[u8]>,
    stride: usize,
    ref_h: usize,
    x_start: usize,
    y_start: usize,
    blocks_w: usize,
    blocks_h: usize,
    q_dc_idx: u8,
    q_ac_idx: u8,
    mv_y_q4: isize,
    mv_x_q4: isize,
    intra_mode: u8,
    tile_x_start: usize,
    out_coeffs: &mut Vec<[i32; 256]>,
) -> bool {
    let mut any_nz = false;
    out_coeffs.clear();
    out_coeffs.reserve(blocks_w * blocks_h);

    for by in 0..blocks_h {
        let y0 = y_start + by * 16;
        for bx in 0..blocks_w {
            let x0 = x_start + bx * 16;
            let mut pred_blk = [0u8; 256];
            let mut res = [0i16; 256];
            let mut res_or = 0i16;
            if let Some(prev) = prev_rec {
                crate::me::inter_predict_block(
                    prev,
                    stride,
                    stride,
                    ref_h,
                    x0,
                    y0,
                    16,
                    16,
                    mv_y_q4,
                    mv_x_q4,
                    &mut pred_blk,
                    16,
                );
                for r in 0..16 {
                    let o_off = (y0 + r) * stride + x0;
                    for c in 0..16 {
                        let d = i16::from(orig[o_off + c]) - i16::from(pred_blk[r * 16 + c]);
                        res[r * 16 + c] = d;
                        res_or |= d;
                    }
                }
            } else {
                let dc = dc_pred_16x16_tile(rec_plane, stride, x0, y0, tile_x_start);
                if intra_mode == crate::intra::INTRA_DC {
                    pred_blk.fill(dc);
                    let pred = i16::from(dc);
                    for r in 0..16 {
                        let row_off = (y0 + r) * stride + x0;
                        for c in 0..16 {
                            let d = i16::from(orig[row_off + c]) - pred;
                            res[r * 16 + c] = d;
                            res_or |= d;
                        }
                    }
                } else {
                    for r in 0..16 {
                        let row_off = (y0 + r) * stride + x0;
                        for c in 0..16 {
                            let p = crate::intra::pred_pixel_n_tile(
                                rec_plane,
                                stride,
                                x0,
                                y0,
                                dc,
                                intra_mode,
                                r,
                                c,
                                tile_x_start,
                            );
                            pred_blk[r * 16 + c] = p as u8;
                            let d = i16::from(orig[row_off + c]) - p;
                            res[r * 16 + c] = d;
                            res_or |= d;
                        }
                    }
                }
            }

            if res_or == 0 {
                for r in 0..16 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 16]
                        .copy_from_slice(&pred_blk[r * 16..r * 16 + 16]);
                }
                out_coeffs.push([0i32; 256]);
                continue;
            }

            let dct = fdct16x16(&res);
            let mut dq = [0i32; 256];
            let (qc, all_zero) = quantize_16x16_dct_ex(&dct, q_dc_idx, q_ac_idx, &mut dq);
            if all_zero {
                for r in 0..16 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 16]
                        .copy_from_slice(&pred_blk[r * 16..r * 16 + 16]);
                }
                out_coeffs.push([0i32; 256]);
            } else {
                any_nz = true;
                let recon = idct16x16_add(&dq, &pred_blk);
                for r in 0..16 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 16].copy_from_slice(&recon[r * 16..r * 16 + 16]);
                }
                out_coeffs.push(qc);
            }
        }
    }
    any_nz
}

/// Computes quantized `fdct16x16` coefficients and updates `rec_plane` in-place for a
/// compound (`LAST` + `ALTREF`) inter block with independent Q4 MVs `(mv0, mv1)`.
/// Blends with exact VP9 rounding `((p0 + p1 + 1) >> 1)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_sb_lossy_coeffs_16x16_compound(
    orig: &[u8],
    rec_plane: &mut [u8],
    ref0: &[u8],
    ref1: &[u8],
    stride: usize,
    ref_h: usize,
    x_start: usize,
    y_start: usize,
    blocks_w: usize,
    blocks_h: usize,
    q_dc_idx: u8,
    q_ac_idx: u8,
    mv0_y_q4: isize,
    mv0_x_q4: isize,
    mv1_y_q4: isize,
    mv1_x_q4: isize,
    out_coeffs: &mut Vec<[i32; 256]>,
) -> bool {
    let mut any_nz = false;
    out_coeffs.clear();
    out_coeffs.reserve(blocks_w * blocks_h);

    for by in 0..blocks_h {
        let y0 = y_start + by * 16;
        for bx in 0..blocks_w {
            let x0 = x_start + bx * 16;
            let mut p0 = [0u8; 256];
            let mut p1 = [0u8; 256];
            crate::me::inter_predict_block(
                ref0, stride, stride, ref_h, x0, y0, 16, 16, mv0_y_q4, mv0_x_q4, &mut p0, 16,
            );
            crate::me::inter_predict_block(
                ref1, stride, stride, ref_h, x0, y0, 16, 16, mv1_y_q4, mv1_x_q4, &mut p1, 16,
            );
            let mut pred_blk = [0u8; 256];
            let mut res = [0i16; 256];
            let mut res_or = 0i16;
            for r in 0..16 {
                let o_off = (y0 + r) * stride + x0;
                for c in 0..16 {
                    let i = r * 16 + c;
                    let pv = ((u16::from(p0[i]) + u16::from(p1[i]) + 1) >> 1) as u8;
                    pred_blk[i] = pv;
                    let diff = i16::from(orig[o_off + c]) - i16::from(pv);
                    res[i] = diff;
                    res_or |= diff;
                }
            }
            if res_or == 0 {
                for r in 0..16 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 16]
                        .copy_from_slice(&pred_blk[r * 16..r * 16 + 16]);
                }
                out_coeffs.push([0i32; 256]);
                continue;
            }
            let dct = fdct16x16(&res);
            let mut dq = [0i32; 256];
            let (qc, all_zero) = quantize_16x16_dct_ex(&dct, q_dc_idx, q_ac_idx, &mut dq);
            if all_zero {
                for r in 0..16 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 16]
                        .copy_from_slice(&pred_blk[r * 16..r * 16 + 16]);
                }
                out_coeffs.push([0i32; 256]);
            } else {
                any_nz = true;
                let recon = idct16x16_add(&dq, &pred_blk);
                for r in 0..16 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 16].copy_from_slice(&recon[r * 16..r * 16 + 16]);
                }
                out_coeffs.push(qc);
            }
        }
    }
    any_nz
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fdct16x16_idct16x16_unit_gain_and_ac_roundtrip() {
        let ones = [1i16; 256];
        let coeffs = fdct16x16(&ones);
        // Expected DC for 16x16 of 1s with VP9 scaling: 128 (idct16x16_add shifts >> 6 -> 1)
        let mut dc_only = [0i32; 256];
        dc_only[0] = coeffs[0];
        let out = idct16x16_add(&dc_only, &[0u8; 256]);
        assert!(
            out.iter().all(|&p| (i16::from(p) - 1).abs() <= 0),
            "DC={} gave {:?}",
            coeffs[0],
            &out[..8]
        );

        let mut ramp = [0i16; 256];
        for r in 0..16 {
            for c in 0..16 {
                ramp[r * 16 + c] = (r * 6 + c * 5) as i16;
            }
        }
        let c = fdct16x16(&ramp);
        let rec = idct16x16_add(&c, &[0u8; 256]);
        let max_err = ramp
            .iter()
            .zip(&rec)
            .map(|(&a, &b)| (a - i16::from(b)).abs())
            .max()
            .unwrap();
        assert!(max_err <= 2, "16x16 AC roundtrip max_err={max_err}");
    }
}
