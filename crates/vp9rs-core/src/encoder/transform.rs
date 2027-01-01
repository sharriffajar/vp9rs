//! Forward/inverse transforms (FWHT 4x4, DCT 4x4, DCT 8x8) and scalar quantization.

use crate::tables::{AC_QLOOKUP, DC_QLOOKUP};

pub(super) const COSPI_4_64: i32 = 16069;
pub(super) const COSPI_8_64: i32 = 15137;
pub(super) const COSPI_12_64: i32 = 13623;
pub(super) const COSPI_16_64: i32 = 11585;
pub(super) const COSPI_20_64: i32 = 9102;
pub(super) const COSPI_24_64: i32 = 6270;
pub(super) const COSPI_28_64: i32 = 3196;

/// Bit-exact VP9 8x8 forward integer DCT (`vpx_fdct8x8_c`, VP9 spec §8.7.2).
/// Input is row-major 8x8 residuals (`int16`). Output is row-major 8x8 coefficients.
pub fn fdct8x8(input: &[i16; 64]) -> [i32; 64] {
    let mut inter = [0i32; 64];
    let mut out = [0i32; 64];

    for pass in 0..2 {
        for i in 0..8 {
            let (s0, s1, s2, s3, s4, s5, s6, s7) = if pass == 0 {
                (
                    (i32::from(input[i]) + i32::from(input[56 + i])) * 4,
                    (i32::from(input[8 + i]) + i32::from(input[48 + i])) * 4,
                    (i32::from(input[16 + i]) + i32::from(input[40 + i])) * 4,
                    (i32::from(input[24 + i]) + i32::from(input[32 + i])) * 4,
                    (i32::from(input[24 + i]) - i32::from(input[32 + i])) * 4,
                    (i32::from(input[16 + i]) - i32::from(input[40 + i])) * 4,
                    (i32::from(input[8 + i]) - i32::from(input[48 + i])) * 4,
                    (i32::from(input[i]) - i32::from(input[56 + i])) * 4,
                )
            } else {
                (
                    inter[i] + inter[56 + i],
                    inter[8 + i] + inter[48 + i],
                    inter[16 + i] + inter[40 + i],
                    inter[24 + i] + inter[32 + i],
                    inter[24 + i] - inter[32 + i],
                    inter[16 + i] - inter[40 + i],
                    inter[8 + i] - inter[48 + i],
                    inter[i] - inter[56 + i],
                )
            };

            let x0 = s0 + s3;
            let x1 = s1 + s2;
            let x2 = s1 - s2;
            let x3 = s0 - s3;
            let dst = if pass == 0 { &mut inter } else { &mut out };
            let base = i * 8;
            dst[base] = dct_round_shift((x0 + x1) * COSPI_16_64);
            dst[base + 2] = dct_round_shift(x2 * COSPI_24_64 + x3 * COSPI_8_64);
            dst[base + 4] = dct_round_shift((x0 - x1) * COSPI_16_64);
            dst[base + 6] = dct_round_shift(-x2 * COSPI_8_64 + x3 * COSPI_24_64);

            let t2 = dct_round_shift((s6 - s5) * COSPI_16_64);
            let t3 = dct_round_shift((s6 + s5) * COSPI_16_64);
            let x0 = s4 + t2;
            let x1 = s4 - t2;
            let x2 = s7 - t3;
            let x3 = s7 + t3;
            dst[base + 1] = dct_round_shift(x0 * COSPI_28_64 + x3 * COSPI_4_64);
            dst[base + 3] = dct_round_shift(x2 * COSPI_12_64 - x1 * COSPI_20_64);
            dst[base + 5] = dct_round_shift(x1 * COSPI_12_64 + x2 * COSPI_20_64);
            dst[base + 7] = dct_round_shift(x3 * COSPI_28_64 - x0 * COSPI_4_64);
        }
    }

    for v in &mut out {
        *v /= 2;
    }
    out
}

#[inline]
pub(crate) fn fdct8(input: [i32; 8]) -> [i32; 8] {
    let s0 = input[0] + input[7];
    let s1 = input[1] + input[6];
    let s2 = input[2] + input[5];
    let s3 = input[3] + input[4];
    let s4 = input[3] - input[4];
    let s5 = input[2] - input[5];
    let s6 = input[1] - input[6];
    let s7 = input[0] - input[7];

    let x0 = s0 + s3;
    let x1 = s1 + s2;
    let x2 = s1 - s2;
    let x3 = s0 - s3;
    let mut out = [0i32; 8];
    out[0] = dct_round_shift((x0 + x1) * COSPI_16_64);
    out[2] = dct_round_shift(x2 * COSPI_24_64 + x3 * COSPI_8_64);
    out[4] = dct_round_shift((x0 - x1) * COSPI_16_64);
    out[6] = dct_round_shift(-x2 * COSPI_8_64 + x3 * COSPI_24_64);

    let t2 = dct_round_shift((s6 - s5) * COSPI_16_64);
    let t3 = dct_round_shift((s6 + s5) * COSPI_16_64);
    let x0 = s4 + t2;
    let x1 = s4 - t2;
    let x2 = s7 - t3;
    let x3 = s7 + t3;
    out[1] = dct_round_shift(x0 * COSPI_28_64 + x3 * COSPI_4_64);
    out[3] = dct_round_shift(x2 * COSPI_12_64 - x1 * COSPI_20_64);
    out[5] = dct_round_shift(x1 * COSPI_12_64 + x2 * COSPI_20_64);
    out[7] = dct_round_shift(x3 * COSPI_28_64 - x0 * COSPI_4_64);
    out
}

#[inline]
pub(crate) fn idct8(in_v: [i32; 8]) -> [i32; 8] {
    let i0 = wraplow(in_v[0]);
    let i1 = wraplow(in_v[1]);
    let i2 = wraplow(in_v[2]);
    let i3 = wraplow(in_v[3]);
    let i4 = wraplow(in_v[4]);
    let i5 = wraplow(in_v[5]);
    let i6 = wraplow(in_v[6]);
    let i7 = wraplow(in_v[7]);

    // Stage 1
    let mut s1 = [0i32; 8];
    s1[0] = i0;
    s1[2] = i4;
    s1[1] = i2;
    s1[3] = i6;
    s1[4] = wraplow(dct_round_shift(i1 * COSPI_28_64 - i7 * COSPI_4_64));
    s1[7] = wraplow(dct_round_shift(i1 * COSPI_4_64 + i7 * COSPI_28_64));
    s1[5] = wraplow(dct_round_shift(i5 * COSPI_12_64 - i3 * COSPI_20_64));
    s1[6] = wraplow(dct_round_shift(i5 * COSPI_20_64 + i3 * COSPI_12_64));

    // Stage 2
    let mut s2 = [0i32; 8];
    s2[0] = wraplow(dct_round_shift((s1[0] + s1[2]) * COSPI_16_64));
    s2[1] = wraplow(dct_round_shift((s1[0] - s1[2]) * COSPI_16_64));
    s2[2] = wraplow(dct_round_shift(s1[1] * COSPI_24_64 - s1[3] * COSPI_8_64));
    s2[3] = wraplow(dct_round_shift(s1[1] * COSPI_8_64 + s1[3] * COSPI_24_64));
    s2[4] = wraplow(s1[4] + s1[5]);
    s2[5] = wraplow(s1[4] - s1[5]);
    s2[6] = wraplow(-s1[6] + s1[7]);
    s2[7] = wraplow(s1[6] + s1[7]);

    // Stage 3
    s1[0] = wraplow(s2[0] + s2[3]);
    s1[1] = wraplow(s2[1] + s2[2]);
    s1[2] = wraplow(s2[1] - s2[2]);
    s1[3] = wraplow(s2[0] - s2[3]);
    s1[4] = s2[4];
    s1[5] = wraplow(dct_round_shift((s2[6] - s2[5]) * COSPI_16_64));
    s1[6] = wraplow(dct_round_shift((s2[5] + s2[6]) * COSPI_16_64));
    s1[7] = s2[7];

    // Stage 4
    [
        wraplow(s1[0] + s1[7]),
        wraplow(s1[1] + s1[6]),
        wraplow(s1[2] + s1[5]),
        wraplow(s1[3] + s1[4]),
        wraplow(s1[3] - s1[4]),
        wraplow(s1[2] - s1[5]),
        wraplow(s1[1] - s1[6]),
        wraplow(s1[0] - s1[7]),
    ]
}

/// Bit-exact VP9 8x8 inverse integer DCT + clip add (`vpx_idct8x8_64_add_c`, VP9 spec §8.7.2).
pub fn idct8x8_add(dequant: &[i32; 64], pred: &[u8; 64]) -> [u8; 64] {
    let mut row_out = [0i32; 64];
    for r in 0..8 {
        let base = r * 8;
        let o = idct8([
            dequant[base],
            dequant[base + 1],
            dequant[base + 2],
            dequant[base + 3],
            dequant[base + 4],
            dequant[base + 5],
            dequant[base + 6],
            dequant[base + 7],
        ]);
        row_out[base..base + 8].copy_from_slice(&o);
    }
    let mut dst = [0u8; 64];
    for c in 0..8 {
        let o = idct8([
            row_out[c],
            row_out[8 + c],
            row_out[16 + c],
            row_out[24 + c],
            row_out[32 + c],
            row_out[40 + c],
            row_out[48 + c],
            row_out[56 + c],
        ]);
        for r in 0..8 {
            let p = i32::from(pred[r * 8 + c]);
            let v = p + ((o[r] + 16) >> 5);
            dst[r * 8 + c] = v.clamp(0, 255) as u8;
        }
    }
    dst
}

/// Quantizes an 8x8 DCT block for `q_idx` in `1..=255` and returns `(qcoeffs, all_zero)`.
#[inline]
pub(super) fn quantize_8x8_dct_ex(
    coeff: &[i32; 64],
    q_dc_idx: u8,
    q_ac_idx: u8,
    dequant: &mut [i32; 64],
) -> ([i32; 64], bool) {
    let dc_q = i32::from(DC_QLOOKUP[usize::from(q_dc_idx)]);
    let ac_q = i32::from(AC_QLOOKUP[usize::from(q_ac_idx)]);
    let ac_q_u64 = ac_q as u64;
    let ac_bias = (ac_q * 5) >> 4;
    // Exact magic reciprocal for unsigned division by ac_q (4..=1828) on 0..2_349_544.
    let ac_inv = (1u64 << 32).div_ceil(ac_q_u64);
    let mut qcoeff = [0i32; 64];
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

    // AC coefficients (indices 1..64): branchless abs/sign + uniform reciprocal mul
    // lets LLVM autovectorize with packed vpmuludq / no branches / no idiv.
    for i in 1..64 {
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

    // RD-aware EOB tail trimming: walk backwards from the last nonzero scan coefficient
    // and zero trailing |qc| == 1 entries when delta_D < lambda * est_bits_saved.
    if nz_or != 0 {
        let scan_order = crate::adst::scan_8x8_for_tx_type(crate::adst::TxType::DctDct);
        let mut eob = 64usize;
        while eob > 0 && qcoeff[scan_order[eob - 1]] == 0 {
            eob -= 1;
        }
        // Only trim trailing |qc| == 1 entries (cheap, hits the largest EOB/zero-run savings).
        const EOB_TRIM_NUM: i32 = 1;
        while eob > 0 {
            let idx = eob - 1;
            let pos = scan_order[idx];
            if qcoeff[pos].abs() != 1 {
                break;
            }
            let dq = if pos == 0 { dc_q } else { ac_q };
            let abs_c = coeff[pos].abs();
            // Count preceding zero run that would be skipped if this tail entry is zeroed.
            let mut prev = idx;
            while prev > 0 && qcoeff[scan_order[prev - 1]] == 0 {
                prev -= 1;
            }
            let zero_run = (idx - prev).min(8) as i32;
            let est_bits = 3 + zero_run;
            // delta_D = abs_c^2 - (abs_c - dq)^2 = dq * (2*abs_c - dq)
            // Zero when: 2*abs_c - dq < dq * (EOB_TRIM_NUM * est_bits) / 16
            if (2 * abs_c - dq) * 16 < dq * (EOB_TRIM_NUM * est_bits) {
                qcoeff[pos] = 0;
                dequant[pos] = 0;
                eob = prev;
            } else {
                break;
            }
        }
        let all_zero = eob == 0;
        return (qcoeff, all_zero);
    }

    (qcoeff, true)
}

#[inline]
pub(super) fn dct_round_shift(x: i32) -> i32 {
    (x + (1 << 13)) >> 14
}

#[inline]
pub(super) fn wraplow(x: i32) -> i32 {
    (x as i16) as i32
}

/// Bit-exact VP9 4x4 forward integer DCT (`vpx_fdct4x4_c`, VP9 spec §8.7.2).
/// Input is row-major 4x4 residuals (`int16`). Output is row-major 4x4 coefficients.
pub fn fdct4x4(input: &[i16; 16]) -> [i32; 16] {
    let mut inter = [0i32; 16];
    let mut out = [0i32; 16];

    // Pass 0: columns -> transpose into `inter`
    for i in 0..4 {
        let mut h0 = i32::from(input[i]) * 16;
        let h1 = i32::from(input[4 + i]) * 16;
        let h2 = i32::from(input[8 + i]) * 16;
        let h3 = i32::from(input[12 + i]) * 16;
        if i == 0 && h0 != 0 {
            h0 += 1;
        }
        let s0 = h0 + h3;
        let s1 = h1 + h2;
        let s2 = h1 - h2;
        let s3 = h0 - h3;
        inter[i * 4] = dct_round_shift((s0 + s1) * COSPI_16_64);
        inter[i * 4 + 2] = dct_round_shift((s0 - s1) * COSPI_16_64);
        inter[i * 4 + 1] = dct_round_shift(s2 * COSPI_24_64 + s3 * COSPI_8_64);
        inter[i * 4 + 3] = dct_round_shift(s3 * COSPI_24_64 - s2 * COSPI_8_64);
    }

    // Pass 1: rows (stored as columns of `inter`) -> transpose into `out`,
    // normalized by 1/4 so `fdct4x4([1; 16])[0] == 32` and `idct4x4_add([32, 0..]) == [1; 16]`.
    for i in 0..4 {
        let h0 = inter[i];
        let h1 = inter[4 + i];
        let h2 = inter[8 + i];
        let h3 = inter[12 + i];
        let s0 = h0 + h3;
        let s1 = h1 + h2;
        let s2 = h1 - h2;
        let s3 = h0 - h3;
        out[i * 4] = (dct_round_shift((s0 + s1) * COSPI_16_64) + 2) >> 2;
        out[i * 4 + 2] = (dct_round_shift((s0 - s1) * COSPI_16_64) + 2) >> 2;
        out[i * 4 + 1] = (dct_round_shift(s2 * COSPI_24_64 + s3 * COSPI_8_64) + 2) >> 2;
        out[i * 4 + 3] = (dct_round_shift(s3 * COSPI_24_64 - s2 * COSPI_8_64) + 2) >> 2;
    }

    out
}

#[inline]
pub(super) fn idct4(in_v: [i32; 4]) -> [i32; 4] {
    let i0 = wraplow(in_v[0]);
    let i1 = wraplow(in_v[1]);
    let i2 = wraplow(in_v[2]);
    let i3 = wraplow(in_v[3]);
    let s0 = wraplow(dct_round_shift((i0 + i2) * COSPI_16_64));
    let s1 = wraplow(dct_round_shift((i0 - i2) * COSPI_16_64));
    let s2 = wraplow(dct_round_shift(i1 * COSPI_24_64 - i3 * COSPI_8_64));
    let s3 = wraplow(dct_round_shift(i1 * COSPI_8_64 + i3 * COSPI_24_64));
    [
        wraplow(s0 + s3),
        wraplow(s1 + s2),
        wraplow(s1 - s2),
        wraplow(s0 - s3),
    ]
}

/// Bit-exact VP9 4x4 inverse integer DCT + clip add (`vpx_idct4x4_16_add_c`, VP9 spec §8.7.2).
pub fn idct4x4_add(dequant: &[i32; 16], pred: &[u8; 16]) -> [u8; 16] {
    let mut row_out = [0i32; 16];
    for r in 0..4 {
        let o = idct4([
            dequant[r * 4],
            dequant[r * 4 + 1],
            dequant[r * 4 + 2],
            dequant[r * 4 + 3],
        ]);
        row_out[r * 4..r * 4 + 4].copy_from_slice(&o);
    }
    let mut dst = [0u8; 16];
    for c in 0..4 {
        let o = idct4([row_out[c], row_out[4 + c], row_out[8 + c], row_out[12 + c]]);
        for r in 0..4 {
            let p = i32::from(pred[r * 4 + c]);
            let v = p + ((o[r] + 8) >> 4);
            dst[r * 4 + c] = v.clamp(0, 255) as u8;
        }
    }
    dst
}

/// Quantizes a 4x4 DCT block for `q_idx` in `1..=255` and returns `(qcoeffs, all_zero)`.
/// Also writes the dequantized coefficients (`qcoeff * q`) into `dequant`.
#[inline]
pub(super) fn quantize_4x4_dct_ex(
    coeff: &[i32; 16],
    q_dc_idx: u8,
    q_ac_idx: u8,
    dequant: &mut [i32; 16],
) -> ([i32; 16], bool) {
    let dc_q = i32::from(DC_QLOOKUP[usize::from(q_dc_idx)]);
    let ac_q = i32::from(AC_QLOOKUP[usize::from(q_ac_idx)]);
    let ac_bias = (ac_q * 5) >> 4;
    let ac_inv = (1u64 << 32).div_ceil(ac_q as u64);
    let mut qcoeff = [0i32; 16];
    let mut nz_or = 0i32;

    {
        let c = coeff[0];
        let mag = (c.abs() + (dc_q >> 1)) / dc_q;
        let qc = if c < 0 { -mag } else { mag };
        nz_or |= qc;
        qcoeff[0] = qc;
        dequant[0] = qc * dc_q;
    }
    for i in 1..16 {
        let c = coeff[i];
        let abs_c = c.abs();
        let n = (abs_c + ac_bias) as u64;
        let mag = ((n * ac_inv) >> 32) as i32;
        debug_assert_eq!(mag, (abs_c + ac_bias) / ac_q);
        let qc = if c < 0 { -mag } else { mag };
        nz_or |= qc;
        qcoeff[i] = qc;
        dequant[i] = qc * ac_q;
    }
    (qcoeff, nz_or == 0)
}

/// Forward 4x4 reversible Walsh-Hadamard Transform used by VP9 lossless mode (`lossless = 1`).
///
/// Exact integer bijection matching VP9 spec §8.6.2 / `vp9_fwht4x4`:
/// `iwht4x4(&fwht4x4(&r)) == r` for every `i16` residual.
/// For a constant block of value `1`, emits DC coefficient `4` (AC coefficients `0`).
///
/// Pass order: vertical (columns) first, then horizontal (rows), matching the
/// exact inverse order of `iwht4x4_16_add` (horizontal first, then vertical).
#[inline]
pub fn fwht4x4(input: &[i16; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    // Vertical pass (columns) first
    for col in 0..4 {
        let mut a = i32::from(input[col]);
        let mut b = i32::from(input[col + 4]);
        let mut c = i32::from(input[col + 8]);
        let mut d = i32::from(input[col + 12]);

        a += b;
        d -= c;
        let e = (a - d) >> 1;
        b = e - b;
        c = e - c;
        a -= c;
        d += b;

        tmp[col] = a;
        tmp[col + 4] = c;
        tmp[col + 8] = d;
        tmp[col + 12] = b;
    }
    // Horizontal pass (rows) second
    let mut out = [0i32; 16];
    for r in 0..4 {
        let base = r * 4;
        let mut a = tmp[base];
        let mut b = tmp[base + 1];
        let mut c = tmp[base + 2];
        let mut d = tmp[base + 3];

        a += b;
        d -= c;
        let e = (a - d) >> 1;
        b = e - b;
        c = e - c;
        a -= c;
        d += b;

        out[base] = a;
        out[base + 1] = c;
        out[base + 2] = d;
        out[base + 3] = b;
    }
    out
}

/// Inverse 4x4 reversible Walsh-Hadamard Transform matching [`fwht4x4`] and VP9 spec §8.6.2.
///
/// Exact integer inverse: `iwht4x4(&fwht4x4(&r)) == r` for every `i16` residual.
#[inline]
pub fn iwht4x4(input: &[i32; 16]) -> [i16; 16] {
    let mut tmp = [0i32; 16];
    // Horizontal inverse (rows) first
    for r in 0..4 {
        let base = r * 4;
        let mut a = input[base];
        let mut c = input[base + 1];
        let mut d = input[base + 2];
        let mut b = input[base + 3];

        a += c;
        d -= b;
        let e = (a - d) >> 1;
        b = e - b;
        c = e - c;
        a -= b;
        d += c;

        tmp[base] = a;
        tmp[base + 1] = b;
        tmp[base + 2] = c;
        tmp[base + 3] = d;
    }
    // Vertical inverse (columns) second
    let mut out = [0i16; 16];
    for col in 0..4 {
        let mut a = tmp[col];
        let mut c = tmp[col + 4];
        let mut d = tmp[col + 8];
        let mut b = tmp[col + 12];

        a += c;
        d -= b;
        let e = (a - d) >> 1;
        b = e - b;
        c = e - c;
        a -= b;
        d += c;

        out[col] = a as i16;
        out[col + 4] = b as i16;
        out[col + 8] = c as i16;
        out[col + 12] = d as i16;
    }
    out
}

/// Exact VP9 lossless `fwht4x4` forward transform (alias of [`fwht4x4`]).
#[inline]
pub(super) fn vp9_fwht4x4_lossless(input: &[i16; 16]) -> [i32; 16] {
    fwht4x4(input)
}
