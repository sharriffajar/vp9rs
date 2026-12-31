//! Clean-room VP9 Profile 0 8-bit 4:2:0 intra-only lossless keyframe encoder.
//!
//! Produces FFmpeg- and libvpx-decodable VP9 keyframes (`base_q_idx = 0`, lossless mode,
//! single tile, `tx_mode = ONLY_4X4`, `DC_PRED` intra prediction) for arbitrary YUV420P frames.

use crate::bool_coder::BoolEncoder;
use crate::error::{Result, Vp9Error, MAX_FRAME_DIMENSION, MAX_SINGLE_TILE_WIDTH};
use crate::header::{
    write_uncompressed_header, ColorConfig, ColorRange, ColorSpace, FrameType, InterpolationFilter,
    LoopFilterParams, QuantizationParams, SegmentationParams, UncompressedFrameHeader,
};
use crate::ivf::mux_ivf;
use crate::tables::{
    AC_QLOOKUP, CAT_PROBS, COEF_BAND_4X4, COEF_BAND_8X8, DC_QLOOKUP, DEFAULT_COEF_PROBS_4X4,
    DEFAULT_COEF_PROBS_8X8, PARETO8_FULL, PT_ENERGY_CLASS, SCAN_4X4,
};

/// Default VP9 partition probabilities (`default_partition_probs[16][3]`, VP9 spec §10.5).
///
/// Indexed by `bsl * 4 + (left_split << 1) + above_split` where:
/// - `bsl = 0`: 8x8 -> 4x4 (unused for `BLOCK_8X8` coding)
/// - `bsl = 1`: 16x16 -> 8x8
/// - `bsl = 2`: 32x32 -> 16x16
/// - `bsl = 3`: 64x64 -> 32x32
pub const DEFAULT_PARTITION_PROBS: [[u8; 3]; 16] = [
    // 8x8 -> 4x4
    [199, 122, 141],
    [147, 63, 159],
    [148, 133, 118],
    [121, 104, 114],
    // 16x16 -> 8x8
    [174, 73, 87],
    [92, 41, 83],
    [82, 99, 50],
    [53, 39, 39],
    // 32x32 -> 16x16
    [177, 58, 59],
    [68, 26, 63],
    [52, 79, 25],
    [17, 14, 12],
    // 64x64 -> 32x32
    [222, 34, 30],
    [72, 16, 44],
    [58, 32, 12],
    [10, 7, 6],
];

/// Verified `64x64` `PARTITION_NONE` probability when above/left are not split.
/// Matches both `libvpx-vp9` and FFmpeg native `vp9` byte-for-byte.
const PARTITION_64X64_NONE_PROB: u8 = 174;

/// Owned YUV420P 8-bit frame buffer returned by lossy encoders for drift-free inter prediction.
#[derive(Debug, Clone)]
pub struct Yuv420Buf {
    pub width: u32,
    pub height: u32,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

impl Yuv420Buf {
    /// Returns a borrowed [`Yuv420Frame`] view of this buffer.
    pub fn as_frame(&self) -> Yuv420Frame<'_> {
        Yuv420Frame {
            width: self.width,
            height: self.height,
            y: &self.y,
            u: &self.u,
            v: &self.v,
        }
    }
}

const COSPI_4_64: i32 = 16069;
const COSPI_8_64: i32 = 15137;
const COSPI_12_64: i32 = 13623;
const COSPI_16_64: i32 = 11585;
const COSPI_20_64: i32 = 9102;
const COSPI_24_64: i32 = 6270;
const COSPI_28_64: i32 = 3196;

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
fn quantize_8x8_dct(coeff: &[i32; 64], q_idx: u8, dequant: &mut [i32; 64]) -> ([i32; 64], bool) {
    let dc_q = i32::from(DC_QLOOKUP[usize::from(q_idx)]);
    let ac_q = i32::from(AC_QLOOKUP[usize::from(q_idx)]);
    let ac_q_u64 = ac_q as u64;
    let ac_bias = (ac_q * 3) >> 3;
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

    // AC coefficients (indices 1..64): uniform divisor lets LLVM autovectorize without idiv.
    for i in 1..64 {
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

/// Encodes a single 8x8 transform block's coefficients using VP9 §9.3 token coding.
#[inline]
fn encode_block_coeffs_8x8(
    enc: &mut BoolEncoder,
    coeffs_row_major: &[i32; 64],
    plane_type: usize,
    is_inter: usize,
    init_ctx: usize,
) -> u8 {
    encode_block_coeffs_8x8_probs(
        enc,
        coeffs_row_major,
        &DEFAULT_COEF_PROBS_8X8[plane_type][is_inter],
        init_ctx,
    )
}

#[inline]
fn encode_block_coeffs_8x8_probs(
    enc: &mut BoolEncoder,
    coeffs_row_major: &[i32; 64],
    probs: &[[[u8; 3]; 6]; 6],
    init_ctx: usize,
) -> u8 {
    encode_block_coeffs_8x8_probs_tx(
        enc,
        coeffs_row_major,
        crate::adst::TxType::DctDct,
        probs,
        init_ctx,
    )
}

fn encode_block_coeffs_8x8_probs_tx(
    enc: &mut BoolEncoder,
    coeffs_row_major: &[i32; 64],
    tx_type: crate::adst::TxType,
    probs: &[[[u8; 3]; 6]; 6],
    init_ctx: usize,
) -> u8 {
    let scan_order = crate::adst::scan_8x8_for_tx_type(tx_type);
    let mut eob = 0usize;
    for (i, &scan_pos) in scan_order.iter().enumerate() {
        if coeffs_row_major[scan_pos] != 0 {
            eob = i + 1;
        }
    }

    if eob == 0 {
        enc.write_bool(probs[COEF_BAND_8X8[0]][init_ctx][0], false);
        return 0;
    }

    let mut token_cache = [0u8; 64];
    let mut skip_eob = false;

    for (c, &scan_pos) in scan_order.iter().enumerate() {
        let v = coeffs_row_major[scan_pos];
        let band = COEF_BAND_8X8[c];
        let ctx = if c == 0 {
            init_ctx
        } else {
            crate::adst::coef_ctx_8x8_tx(&token_cache, scan_pos, tx_type)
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
            token_cache[scan_pos] = PT_ENERGY_CLASS[0] as u8;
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
                            enc.write_bool(p[7], true);
                            write_extra_bits(enc, 6, abs_v - 67);
                            energy_class = PT_ENERGY_CLASS[10];
                        }
                    }
                }
            }
        }
        enc.write_bit(v < 0);
        token_cache[scan_pos] = energy_class as u8;
    }

    u8::from(eob > 0)
}

/// Computes `DC_PRED` for an 8x8 block at `(x0, y0)` from reconstructed neighbors.
#[inline]
fn dc_pred_8x8(plane: &[u8], stride: usize, x0: usize, y0: usize) -> u8 {
    let has_above = y0 > 0;
    let has_left = x0 > 0;
    if has_above && has_left {
        let ar = (y0 - 1) * stride + x0;
        let mut sum = 0u32;
        for c in 0..8 {
            sum += u32::from(plane[ar + c]);
        }
        for r in 0..8 {
            sum += u32::from(plane[(y0 + r) * stride + (x0 - 1)]);
        }
        ((sum + 8) >> 4) as u8
    } else if has_above {
        let ar = (y0 - 1) * stride + x0;
        let mut sum = 0u32;
        for c in 0..8 {
            sum += u32::from(plane[ar + c]);
        }
        ((sum + 4) >> 3) as u8
    } else if has_left {
        let mut sum = 0u32;
        for r in 0..8 {
            sum += u32::from(plane[(y0 + r) * stride + (x0 - 1)]);
        }
        ((sum + 4) >> 3) as u8
    } else {
        128
    }
}

/// Configuration for lossy VP9 encoding (`q_idx` in `1..=255`).
#[derive(Debug, Clone, Copy)]
pub struct LossyConfig {
    pub q_idx: u8,
    pub tx_8x8: bool,
    pub tx_16x16: bool,
    pub tx_32x32: bool,
    pub tx_select: bool,
    pub intra_modes: bool,
    pub adaptive_split: bool,
    /// Allow RD-based inter `16 -> 8` (`BLOCK_8X8`) partition splitting. Off by default
    /// to preserve `64 -> 32 -> 16` compatibility with GPU backends and fast presets.
    pub split_8x8: bool,
    pub loop_filter_level: u8,
    pub adaptive_probs: bool,
    pub inter_me: bool,
    /// Sub-pixel (half-pel then quarter-pel) refinement of the integer ME winner
    /// with the exact VP9 8-tap interpolation filter. Off by default.
    pub subpel_me: bool,
    /// Speed-tuned integer diamond search (early-skip on low `zero_sad`, `max_range <= 16`).
    /// Off by default to preserve exact output unless opted in.
    pub fast_me: bool,
}

impl LossyConfig {
    /// Default lossy configuration enabling `TX_8X8`, adaptive `skip_probs`, adaptive `coef_probs`,
    /// `NEWMV` inter ME, and adaptive block partitioning (`64 -> 32 -> 16`).
    /// `tx_16x16`, `tx_32x32`, `tx_select`, and `intra_modes` are opt-in.
    pub fn new(q_idx: u8) -> Self {
        // Quadratic loop filter curve (matches libvpx ac_q scaling): gentle at low q
        // to preserve detail (q=64 -> 7, q=96 -> 15), stronger at high q to remove
        // blocking (q=128 -> 26, q=160 -> 41).
        let loop_filter_level = if q_idx == 0 {
            0
        } else {
            let q = u32::from(q_idx);
            (((q * q * 105 + 32_512) / 65_025).clamp(1, 63)) as u8
        };
        Self {
            q_idx,
            tx_8x8: true,
            tx_16x16: false,
            tx_32x32: false,
            tx_select: false,
            intra_modes: false,
            adaptive_split: true,
            split_8x8: false,
            loop_filter_level,
            adaptive_probs: true,
            inter_me: true,
            subpel_me: false,
            fast_me: false,
        }
    }

    /// Validates that the configuration fields are consistent and supported.
    pub fn validate(&self) -> Result<()> {
        if self.q_idx == 0 {
            return Err(Vp9Error::InvalidParameter(
                "LossyConfig::q_idx must be in 1..=255 (use lossless API for q=0)",
            ));
        }
        if self.loop_filter_level > 63 {
            return Err(Vp9Error::InvalidParameter(
                "LossyConfig::loop_filter_level must be in 0..=63",
            ));
        }
        if self.intra_modes && !self.tx_8x8 && !self.tx_16x16 && !self.tx_32x32 && !self.tx_select {
            return Err(Vp9Error::InvalidParameter(
                "LossyConfig::intra_modes requires TX_8X8 or larger transform",
            ));
        }
        Ok(())
    }
}

#[inline]
fn dct_round_shift(x: i32) -> i32 {
    (x + (1 << 13)) >> 14
}

#[inline]
fn wraplow(x: i32) -> i32 {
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
fn idct4(in_v: [i32; 4]) -> [i32; 4] {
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
fn quantize_4x4_dct(coeff: &[i32; 16], q_idx: u8, dequant: &mut [i32; 16]) -> ([i32; 16], bool) {
    let dc_q = i32::from(DC_QLOOKUP[usize::from(q_idx)]);
    let ac_q = i32::from(AC_QLOOKUP[usize::from(q_idx)]);
    let mut qcoeff = [0i32; 16];
    let mut all_zero = true;
    for i in 0..16 {
        let q = if i == 0 { dc_q } else { ac_q };
        // Deadzone rounding: DC rounds at 1/2, AC slightly tighter at 3/8 for better RD.
        let bias = if i == 0 { q >> 1 } else { (q * 3) >> 3 };
        let c = coeff[i];
        let mag = (c.abs() + bias) / q;
        let qc = if c < 0 { -mag } else { mag };
        if qc != 0 {
            all_zero = false;
        }
        qcoeff[i] = qc;
        dequant[i] = qc * q;
    }
    (qcoeff, all_zero)
}

/// Computes quantized `fdct4x4` coefficients for a block plane AND updates `rec_plane`
/// in-place with the exact decoder-matched reconstruction (zero drift).
/// `mv_y_q4`/`mv_x_q4` are the plane MV in 1/16-pel (Q4) units; integer-only MVs
/// (multiples of 16) remain exact integer copies.
#[allow(clippy::too_many_arguments)]
fn compute_sb_lossy_coeffs_mode(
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
    out_coeffs: &mut Vec<[i32; 16]>,
) -> bool {
    let mut any_nz = false;
    out_coeffs.clear();
    out_coeffs.reserve(blocks_w * blocks_h);

    for by in 0..blocks_h {
        let y0 = y_start + by * 4;
        for bx in 0..blocks_w {
            let x0 = x_start + bx * 4;
            let mut pred_blk = [0u8; 16];
            let mut res = [0i16; 16];
            if let Some(prev) = prev_rec {
                crate::me::inter_predict_block(
                    prev,
                    stride,
                    stride,
                    ref_h,
                    x0,
                    y0,
                    4,
                    4,
                    mv_y_q4,
                    mv_x_q4,
                    &mut pred_blk,
                    4,
                );
                for r in 0..4 {
                    let o_off = (y0 + r) * stride + x0;
                    for c in 0..4 {
                        res[r * 4 + c] =
                            i16::from(orig[o_off + c]) - i16::from(pred_blk[r * 4 + c]);
                    }
                }
            } else {
                let dc = dc_pred_4x4(rec_plane, stride, x0, y0);
                if intra_mode == crate::intra::INTRA_DC {
                    pred_blk.fill(dc);
                    let pred = i16::from(dc);
                    for r in 0..4 {
                        let row_off = (y0 + r) * stride + x0;
                        for c in 0..4 {
                            res[r * 4 + c] = i16::from(orig[row_off + c]) - pred;
                        }
                    }
                } else {
                    for r in 0..4 {
                        let row_off = (y0 + r) * stride + x0;
                        for c in 0..4 {
                            let p = crate::intra::pred_pixel_n(
                                rec_plane, stride, x0, y0, dc, intra_mode, r, c,
                            );
                            pred_blk[r * 4 + c] = p as u8;
                            res[r * 4 + c] = i16::from(orig[row_off + c]) - p;
                        }
                    }
                }
            }

            let dct = fdct4x4(&res);
            let mut dq = [0i32; 16];
            let (qc, all_zero) = quantize_4x4_dct(&dct, q_idx, &mut dq);
            if all_zero {
                for r in 0..4 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 4].copy_from_slice(&pred_blk[r * 4..r * 4 + 4]);
                }
                out_coeffs.push([0i32; 16]);
            } else {
                any_nz = true;
                let recon = idct4x4_add(&dq, &pred_blk);
                for r in 0..4 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 4].copy_from_slice(&recon[r * 4..r * 4 + 4]);
                }
                out_coeffs.push(qc);
            }
        }
    }
    any_nz
}

/// Extracts the unpadded `width x height` frame from padded encoder reconstruction planes.
fn unpad_yuv420(
    width: u32,
    height: u32,
    y_plane: &[u8],
    y_stride: usize,
    u_plane: &[u8],
    v_plane: &[u8],
    uv_stride: usize,
) -> Yuv420Buf {
    let w = width as usize;
    let h = height as usize;
    let uw = width.div_ceil(2) as usize;
    let uh = height.div_ceil(2) as usize;
    let mut y = Vec::with_capacity(w * h);
    let mut u = Vec::with_capacity(uw * uh);
    let mut v = Vec::with_capacity(uw * uh);
    for r in 0..h {
        y.extend_from_slice(&y_plane[r * y_stride..r * y_stride + w]);
    }
    for r in 0..uh {
        u.extend_from_slice(&u_plane[r * uv_stride..r * uv_stride + uw]);
        v.extend_from_slice(&v_plane[r * uv_stride..r * uv_stride + uw]);
    }
    Yuv420Buf {
        width,
        height,
        y,
        u,
        v,
    }
}

/// Computes quantized `fdct8x8` coefficients for a block plane AND updates `rec_plane`
/// in-place with the exact decoder-matched reconstruction (zero drift).
#[allow(clippy::too_many_arguments)]
fn compute_sb_lossy_coeffs_8x8_mode(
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
    is_luma: bool,
    out_coeffs: &mut Vec<[i32; 64]>,
) -> bool {
    let tx_type = if prev_rec.is_none() && is_luma {
        crate::adst::intra_mode_to_tx_type(intra_mode)
    } else {
        crate::adst::TxType::DctDct
    };
    let int_mv = (mv_y_q4 & 15) == 0 && (mv_x_q4 & 15) == 0;
    let fy = mv_y_q4.div_euclid(16);
    let fx = mv_x_q4.div_euclid(16);
    let mut any_nz = false;
    out_coeffs.clear();
    out_coeffs.reserve(blocks_w * blocks_h);

    for by in 0..blocks_h {
        let y0 = y_start + by * 8;
        for bx in 0..blocks_w {
            let x0 = x_start + bx * 8;
            let mut pred_blk = [0u8; 64];
            let mut res = [0i16; 64];
            let mut res_or = 0i16;
            if let Some(prev) = prev_rec {
                let ry0_i = y0 as isize + fy;
                let rx0_i = x0 as isize + fx;
                if int_mv
                    && ry0_i >= 0
                    && rx0_i >= 0
                    && (ry0_i as usize) + 8 <= ref_h
                    && (rx0_i as usize) + 8 <= stride
                {
                    let ry0 = ry0_i as usize;
                    let rx0 = rx0_i as usize;
                    for r in 0..8 {
                        let o_off = (y0 + r) * stride + x0;
                        let p_off = (ry0 + r) * stride + rx0;
                        let pr = &prev[p_off..p_off + 8];
                        let orow = &orig[o_off..o_off + 8];
                        let dst = &mut pred_blk[r * 8..r * 8 + 8];
                        let rdst = &mut res[r * 8..r * 8 + 8];
                        for c in 0..8 {
                            let pv = pr[c];
                            dst[c] = pv;
                            let diff = i16::from(orow[c]) - i16::from(pv);
                            rdst[c] = diff;
                            res_or |= diff;
                        }
                    }
                } else {
                    crate::me::inter_predict_block(
                        prev,
                        stride,
                        stride,
                        ref_h,
                        x0,
                        y0,
                        8,
                        8,
                        mv_y_q4,
                        mv_x_q4,
                        &mut pred_blk,
                        8,
                    );
                    for r in 0..8 {
                        let o_off = (y0 + r) * stride + x0;
                        let orow = &orig[o_off..o_off + 8];
                        let prow = &pred_blk[r * 8..r * 8 + 8];
                        let rdst = &mut res[r * 8..r * 8 + 8];
                        for c in 0..8 {
                            let diff = i16::from(orow[c]) - i16::from(prow[c]);
                            rdst[c] = diff;
                            res_or |= diff;
                        }
                    }
                }
            } else {
                let dc = dc_pred_8x8(rec_plane, stride, x0, y0);
                if intra_mode == crate::intra::INTRA_DC {
                    pred_blk.fill(dc);
                    let pred = i16::from(dc);
                    for r in 0..8 {
                        let row_off = (y0 + r) * stride + x0;
                        let orow = &orig[row_off..row_off + 8];
                        let rdst = &mut res[r * 8..r * 8 + 8];
                        for c in 0..8 {
                            let diff = i16::from(orow[c]) - pred;
                            rdst[c] = diff;
                            res_or |= diff;
                        }
                    }
                } else {
                    for r in 0..8 {
                        let row_off = (y0 + r) * stride + x0;
                        for c in 0..8 {
                            let p = crate::intra::pred_pixel_n(
                                rec_plane, stride, x0, y0, dc, intra_mode, r, c,
                            );
                            pred_blk[r * 8 + c] = p as u8;
                            let diff = i16::from(orig[row_off + c]) - p;
                            res[r * 8 + c] = diff;
                            res_or |= diff;
                        }
                    }
                }
            }

            if res_or == 0 {
                for r in 0..8 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 8].copy_from_slice(&pred_blk[r * 8..r * 8 + 8]);
                }
                out_coeffs.push([0i32; 64]);
                continue;
            }

            let dct = crate::adst::fht8x8(&res, tx_type);
            let mut dq = [0i32; 64];
            let (qc, all_zero) = quantize_8x8_dct(&dct, q_idx, &mut dq);
            if all_zero {
                for r in 0..8 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 8].copy_from_slice(&pred_blk[r * 8..r * 8 + 8]);
                }
                out_coeffs.push([0i32; 64]);
            } else {
                any_nz = true;
                let recon = crate::adst::iht8x8_add(&dq, &pred_blk, tx_type);
                for r in 0..8 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 8].copy_from_slice(&recon[r * 8..r * 8 + 8]);
                }
                out_coeffs.push(qc);
            }
        }
    }
    any_nz
}

#[inline]
fn coeff_has_nz<const N: usize>(coeff: &[i32; N]) -> u8 {
    u8::from(coeff.iter().any(|&v| v != 0))
}

/// Encodes a single VP9 Profile 0 8-bit 4:2:0 lossy intra keyframe using [`LossyConfig`].
pub fn encode_intra_keyframe_lossy_cfg(
    frame: &Yuv420Frame<'_>,
    cfg: LossyConfig,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    encode_intra_keyframe_lossy_lf(frame, cfg, crate::loopfilter::LoopFilterTuning::default())
}

/// Validates frame dimensions, single-tile width limit, and plane buffer lengths
/// even when a caller constructs `Yuv420Frame` directly via public fields.
fn validate_encode_frame(frame: &Yuv420Frame<'_>) -> Result<()> {
    Yuv420Frame::new(frame.width, frame.height, frame.y, frame.u, frame.v)?;
    if frame.width > MAX_SINGLE_TILE_WIDTH {
        return Err(Vp9Error::Unsupported(
            "width > 4096 requires multiple tile columns",
        ));
    }
    Ok(())
}

/// Validates `LossyConfig` flag combinations that cannot produce a conformant bitstream.
fn validate_lossy_cfg(cfg: LossyConfig) -> Result<()> {
    if cfg.intra_modes && !cfg.tx_8x8 && !cfg.tx_16x16 && !cfg.tx_32x32 && !cfg.tx_select {
        return Err(Vp9Error::InvalidParameter(
            "intra_modes requires TX_8X8 or larger transform",
        ));
    }
    Ok(())
}

/// Encodes a single VP9 Profile 0 8-bit 4:2:0 lossy intra keyframe with explicit
/// [`crate::loopfilter::LoopFilterTuning`] (sharpness and optional `ref_deltas`/`mode_deltas`).
pub fn encode_intra_keyframe_lossy_lf(
    frame: &Yuv420Frame<'_>,
    cfg: LossyConfig,
    lf: crate::loopfilter::LoopFilterTuning,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    validate_encode_frame(frame)?;
    validate_lossy_cfg(cfg)?;
    let q_idx = cfg.q_idx;
    if q_idx == 0 {
        let pkt = encode_intra_keyframe(frame)?;
        let rec = Yuv420Buf {
            width: frame.width,
            height: frame.height,
            y: frame.y.to_vec(),
            u: frame.u.to_vec(),
            v: frame.v.to_vec(),
        };
        return Ok((pkt, rec));
    }
    let comp_bytes = build_keyframe_compressed_header_full_tx_cp_sel_32(
        true,
        cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select,
        cfg.tx_16x16,
        cfg.tx_32x32,
        cfg.tx_select,
        DEFAULT_SKIP_PROBS,
        None,
        None,
        None,
        None,
    );
    let hdr = UncompressedFrameHeader {
        profile: 0,
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        frame_type: FrameType::KeyFrame,
        show_frame: true,
        error_resilient_mode: true,
        intra_only: false,
        reset_frame_context: 0,
        color_config: ColorConfig {
            bit_depth: 8,
            color_space: ColorSpace::Bt601,
            color_range: ColorRange::Limited,
            subsampling_x: 1,
            subsampling_y: 1,
        },
        refresh_frame_flags: 0xFF,
        ref_frame_idx: [0; 3],
        ref_frame_sign_bias: [false; 3],
        frame_size_from_ref: None,
        width: frame.width,
        height: frame.height,
        render_and_frame_size_different: false,
        render_width: frame.width,
        render_height: frame.height,
        allow_high_precision_mv: false,
        interpolation_filter: InterpolationFilter::EightTap,
        refresh_frame_context: false,
        frame_parallel_decoding_mode: true,
        frame_context_idx: 0,
        loop_filter: LoopFilterParams {
            level: cfg.loop_filter_level.min(63),
            sharpness: lf.sharpness.min(7),
            delta_enabled: lf.delta_enabled,
            delta_update: lf.has_delta_update(),
            ref_deltas: lf.ref_deltas,
            mode_deltas: lf.mode_deltas,
        },
        quantizer: QuantizationParams {
            base_q_idx: q_idx,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        },
        segmentation: SegmentationParams::default(),
        tile_cols_log2: 0,
        tile_rows_log2: 0,
        header_size_in_bytes: u16::try_from(comp_bytes.len())
            .map_err(|_| Vp9Error::Unsupported("compressed header exceeds u16::MAX"))?,
        uncompressed_header_bytes: 0,
    };

    let mi_cols = frame.width.div_ceil(8) as usize;
    let mi_rows = frame.height.div_ceil(8) as usize;
    let sb_cols = mi_cols.div_ceil(8);
    let sb_rows = mi_rows.div_ceil(8);

    let y_stride = mi_cols * 8;
    let y_padded_h = mi_rows * 8;
    let uv_src_w = frame.width.div_ceil(2) as usize;
    let uv_src_h = frame.height.div_ceil(2) as usize;
    let uv_stride = mi_cols * 4;
    let uv_padded_h = mi_rows * 4;

    let y_plane = pad_plane(
        frame.y,
        frame.width as usize,
        frame.height as usize,
        y_stride,
        y_padded_h,
    );
    let u_plane = pad_plane(frame.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let v_plane = pad_plane(frame.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let mut rec_y = vec![128u8; y_stride * y_padded_h];
    let mut rec_u = vec![128u8; uv_stride * uv_padded_h];
    let mut rec_v = vec![128u8; uv_stride * uv_padded_h];

    let mut te = TileEncoder::new_lossy_cfg(
        mi_cols,
        mi_rows,
        y_stride,
        uv_stride,
        &y_plane,
        &u_plane,
        &v_plane,
        &mut rec_y,
        &mut rec_u,
        &mut rec_v,
        None,
        q_idx,
        cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select,
        sb_cols * sb_rows * 48 + 64,
    );
    te.tx_16x16 = cfg.tx_16x16 && !cfg.tx_select;
    te.tx_32x32 = cfg.tx_32x32;
    te.tx_select = cfg.tx_select;
    te.intra_modes = cfg.intra_modes;
    te.adaptive_split = cfg.adaptive_split;
    te.allow_8x8_split =
        cfg.adaptive_split && cfg.split_8x8 && cfg.inter_me && q_idx > 0 && te.is_inter_frame;
    if cfg.intra_modes {
        te.y_mode_mi = vec![crate::intra::INTRA_DC; mi_cols * mi_rows];
    }
    if cfg.tx_32x32 {
        te.y_coeffs_32 = Vec::with_capacity(4);
        te.u_coeffs_32 = Vec::with_capacity(1);
        te.v_coeffs_32 = Vec::with_capacity(1);
    }
    if cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select {
        te.y_coeffs_16 = Vec::with_capacity(16);
        te.u_coeffs_16 = Vec::with_capacity(4);
        te.v_coeffs_16 = Vec::with_capacity(4);
        te.tx_size_mi = vec![0u8; mi_cols * mi_rows];
    }
    if cfg.adaptive_probs
        && (cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select || q_idx > 0)
    {
        if cfg.tx_8x8 || cfg.tx_select {
            te.coef_counts_8 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
        }
        if cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select {
            te.coef_counts_16 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
        }
        if cfg.tx_32x32 {
            te.coef_counts_32 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
        }
        te.coef_counts_4 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
        te.record_cache = Some(Pass1Cache::default());
        te.skip_tile_coding = true;
    }
    for sb_r in 0..sb_rows {
        for sb_c in 0..sb_cols {
            te.encode_superblock(sb_r, sb_c);
        }
    }
    let te_counts_32 = te.coef_counts_32.take();
    let (
        tile_bytes,
        te_bs,
        _te_skip,
        te_tx_size,
        te_counts,
        te_counts_16,
        te_counts_4,
        te_cache,
        _im_c,
        _mv_c,
    ) = te.finish_with_meta_and_cache();
    let new_coef_8 = te_counts
        .as_deref()
        .and_then(|c| crate::coef_probs::optimize_coef_probs_8x8(c, 0));
    let new_coef_16 = te_counts_16
        .as_deref()
        .and_then(|c| crate::coef_probs::optimize_coef_probs_16x16(c, 0));
    let new_coef_32 = te_counts_32
        .as_deref()
        .and_then(|c| crate::coef_probs::optimize_coef_probs_32x32(c, 0));
    let new_coef_4 = te_counts_4
        .as_deref()
        .and_then(|c| crate::coef_probs::optimize_coef_probs_4x4(c, 0));
    let (tile_bytes, comp_bytes, hdr) = if cfg.adaptive_probs {
        let new_comp = build_keyframe_compressed_header_full_tx_cp_sel_32(
            true,
            cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select,
            cfg.tx_16x16,
            cfg.tx_32x32,
            cfg.tx_select,
            DEFAULT_SKIP_PROBS,
            new_coef_8.as_ref(),
            new_coef_16.as_ref(),
            new_coef_32.as_ref(),
            new_coef_4.as_ref(),
        );
        let mut new_hdr = hdr;
        new_hdr.header_size_in_bytes = new_comp.len() as u16;
        let mut te2 = TileEncoder::new_replay(
            mi_cols,
            mi_rows,
            y_stride,
            uv_stride,
            &y_plane,
            &u_plane,
            &v_plane,
            false,
            q_idx,
            cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select,
            false,
            DEFAULT_SKIP_PROBS,
            new_coef_8,
            crate::tables::DEFAULT_INTER_MODE_PROBS,
            crate::me::NmvContext::default(),
            te_cache.expect("pass1 cache"),
            sb_cols * sb_rows * 48 + 64,
        );
        te2.coef_probs_16 = new_coef_16;
        te2.coef_probs_32 = new_coef_32;
        te2.coef_probs_4 = new_coef_4;
        te2.tx_16x16 = cfg.tx_16x16 && !cfg.tx_select;
        te2.tx_32x32 = cfg.tx_32x32;
        te2.tx_select = cfg.tx_select;
        te2.intra_modes = cfg.intra_modes;
        te2.adaptive_split = cfg.adaptive_split;
        if cfg.intra_modes {
            te2.y_mode_mi = vec![crate::intra::INTRA_DC; mi_cols * mi_rows];
        }
        if cfg.tx_32x32 {
            te2.y_coeffs_32 = Vec::with_capacity(4);
            te2.u_coeffs_32 = Vec::with_capacity(1);
            te2.v_coeffs_32 = Vec::with_capacity(1);
        }
        if cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select {
            te2.y_coeffs_16 = Vec::with_capacity(16);
            te2.u_coeffs_16 = Vec::with_capacity(4);
            te2.v_coeffs_16 = Vec::with_capacity(4);
        }
        if cfg.tx_select {
            te2.tx_size_mi = vec![0u8; mi_cols * mi_rows];
            te2.skip_mi = vec![false; mi_cols * mi_rows];
        }
        for sb_r in 0..sb_rows {
            for sb_c in 0..sb_cols {
                te2.encode_superblock(sb_r, sb_c);
            }
        }
        (te2.finish(), new_comp, new_hdr)
    } else {
        (tile_bytes, comp_bytes, hdr)
    };
    if cfg.loop_filter_level > 0 {
        let base_lvl = cfg.loop_filter_level.min(63);
        let eff_lvl = lf.effective_level(base_lvl, 0, true);
        crate::loopfilter::apply_loop_filter_tx(
            &mut rec_y,
            y_stride,
            &mut rec_u,
            &mut rec_v,
            uv_stride,
            mi_cols,
            mi_rows,
            &te_bs,
            None,
            if te_tx_size.is_empty() {
                None
            } else {
                Some(&te_tx_size)
            },
            eff_lvl,
            lf.sharpness.min(7),
            cfg.tx_8x8,
        );
    }
    let rec = unpad_yuv420(
        frame.width,
        frame.height,
        &rec_y,
        y_stride,
        &rec_u,
        &rec_v,
        uv_stride,
    );
    let mut out = write_uncompressed_header(&hdr)?;
    out.extend_from_slice(&comp_bytes);
    out.extend_from_slice(&tile_bytes);
    Ok((out, rec))
}

/// Encodes a single VP9 Profile 0 8-bit 4:2:0 lossy inter P-frame using [`LossyConfig`]
/// and only `LAST_FRAME` as reference (refreshes all slots with `refresh_frame_flags = 0xFF`).
pub fn encode_inter_frame_lossy_cfg(
    frame: &Yuv420Frame<'_>,
    prev_rec: &Yuv420Frame<'_>,
    cfg: LossyConfig,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    encode_inter_frame_lossy_refs(frame, prev_rec, None, None, [0, 0, 0], 0xFF, cfg)
}

/// Builds the 1-byte VP9 Profile 0 `show_existing_frame` packet displaying
/// reference buffer `slot` (`0..=7`).
pub fn build_show_existing_frame_packet(slot: u8) -> Result<Vec<u8>> {
    if slot > 7 {
        return Err(Vp9Error::InvalidParameter(
            "show_existing_frame slot must be in 0..=7",
        ));
    }
    Ok(vec![0x88 | slot])
}

/// Encodes a single VP9 Profile 0 8-bit 4:2:0 lossy inter P-frame with optional
/// `GOLDEN_FRAME` and `ALTREF_FRAME` single-reference prediction.
///
/// `ref_frame_idx` maps `[LAST_FRAME, GOLDEN_FRAME, ALTREF_FRAME]` to reference
/// buffer slots `0..=7`. `refresh_frame_flags` is the 8-bit VP9 slot refresh mask.
/// `ref_frame_sign_bias` stays all-false (implicit `SINGLE_REFERENCE`).
pub fn encode_inter_frame_lossy_refs(
    frame: &Yuv420Frame<'_>,
    prev_rec: &Yuv420Frame<'_>,
    golden_rec: Option<&Yuv420Frame<'_>>,
    altref_rec: Option<&Yuv420Frame<'_>>,
    ref_frame_idx: [u8; 3],
    refresh_frame_flags: u8,
    cfg: LossyConfig,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    encode_inter_frame_lossy_refs_show(
        frame,
        prev_rec,
        golden_rec,
        altref_rec,
        ref_frame_idx,
        refresh_frame_flags,
        true,
        cfg,
    )
}

/// Variant of [`encode_inter_frame_lossy_refs`] with explicit `show_frame` control
/// for invisible lookahead `ALTREF_FRAME` coding (`show_frame = false`), paired
/// with [`build_show_existing_frame_packet`] when displayed.
#[allow(clippy::too_many_arguments)]
pub fn encode_inter_frame_lossy_refs_show(
    frame: &Yuv420Frame<'_>,
    prev_rec: &Yuv420Frame<'_>,
    golden_rec: Option<&Yuv420Frame<'_>>,
    altref_rec: Option<&Yuv420Frame<'_>>,
    ref_frame_idx: [u8; 3],
    refresh_frame_flags: u8,
    show_frame: bool,
    cfg: LossyConfig,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    encode_inter_frame_lossy_refs_lf(
        frame,
        prev_rec,
        golden_rec,
        altref_rec,
        ref_frame_idx,
        refresh_frame_flags,
        show_frame,
        cfg,
        crate::loopfilter::LoopFilterTuning::default(),
    )
}

/// Full-control inter P-frame encoder accepting explicit
/// [`crate::loopfilter::LoopFilterTuning`] (sharpness and `ref_deltas`/`mode_deltas`).
#[allow(clippy::too_many_arguments)]
pub fn encode_inter_frame_lossy_refs_lf(
    frame: &Yuv420Frame<'_>,
    prev_rec: &Yuv420Frame<'_>,
    golden_rec: Option<&Yuv420Frame<'_>>,
    altref_rec: Option<&Yuv420Frame<'_>>,
    ref_frame_idx: [u8; 3],
    refresh_frame_flags: u8,
    show_frame: bool,
    cfg: LossyConfig,
    lf: crate::loopfilter::LoopFilterTuning,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    validate_encode_frame(frame)?;
    validate_encode_frame(prev_rec)?;
    validate_lossy_cfg(cfg)?;
    let q_idx = cfg.q_idx;
    if frame.width != prev_rec.width || frame.height != prev_rec.height {
        return Err(Vp9Error::InvalidDimensions {
            width: frame.width,
            height: frame.height,
        });
    }
    if let Some(g) = golden_rec {
        validate_encode_frame(g)?;
        if g.width != frame.width || g.height != frame.height {
            return Err(Vp9Error::InvalidDimensions {
                width: g.width,
                height: g.height,
            });
        }
    }
    if let Some(a) = altref_rec {
        validate_encode_frame(a)?;
        if a.width != frame.width || a.height != frame.height {
            return Err(Vp9Error::InvalidDimensions {
                width: a.width,
                height: a.height,
            });
        }
    }
    let multi_ref_active = golden_rec.is_some() || altref_rec.is_some();
    for &slot in &ref_frame_idx {
        if slot > 7 {
            return Err(Vp9Error::InvalidParameter(
                "ref_frame_idx slot must be in 0..=7",
            ));
        }
    }
    if q_idx == 0 {
        if multi_ref_active || !show_frame || lf.delta_enabled {
            return Err(Vp9Error::InvalidParameter(
                "lossless q_idx=0 does not support multi-ref, show_frame=false, or loop filter deltas",
            ));
        }
        let pkt = encode_inter_frame(frame, prev_rec)?;
        let rec = Yuv420Buf {
            width: frame.width,
            height: frame.height,
            y: frame.y.to_vec(),
            u: frame.u.to_vec(),
            v: frame.v.to_vec(),
        };
        return Ok((pkt, rec));
    }
    let comp_bytes = write_frame_coef_probs_section(
        true,
        cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select,
        cfg.tx_16x16,
        cfg.tx_32x32,
        cfg.tx_select,
        None,
        None,
        None,
        None,
        true,
        DEFAULT_SKIP_PROBS,
        crate::tables::DEFAULT_INTER_MODE_PROBS,
        None,
        None,
        true,
    );
    let hdr = UncompressedFrameHeader {
        profile: 0,
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        frame_type: FrameType::InterFrame,
        show_frame,
        error_resilient_mode: true,
        intra_only: false,
        reset_frame_context: 0,
        color_config: ColorConfig {
            bit_depth: 8,
            color_space: ColorSpace::Bt601,
            color_range: ColorRange::Limited,
            subsampling_x: 1,
            subsampling_y: 1,
        },
        refresh_frame_flags,
        ref_frame_idx,
        ref_frame_sign_bias: [false; 3],
        frame_size_from_ref: Some(ref_frame_idx[0]),
        width: frame.width,
        height: frame.height,
        render_and_frame_size_different: false,
        render_width: frame.width,
        render_height: frame.height,
        allow_high_precision_mv: false,
        interpolation_filter: InterpolationFilter::EightTap,
        refresh_frame_context: false,
        frame_parallel_decoding_mode: true,
        frame_context_idx: 0,
        loop_filter: LoopFilterParams {
            level: cfg.loop_filter_level.min(63),
            sharpness: lf.sharpness.min(7),
            delta_enabled: lf.delta_enabled,
            delta_update: lf.has_delta_update(),
            ref_deltas: lf.ref_deltas,
            mode_deltas: lf.mode_deltas,
        },
        quantizer: QuantizationParams {
            base_q_idx: q_idx,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        },
        segmentation: SegmentationParams::default(),
        tile_cols_log2: 0,
        tile_rows_log2: 0,
        header_size_in_bytes: u16::try_from(comp_bytes.len())
            .map_err(|_| Vp9Error::Unsupported("compressed header exceeds u16::MAX"))?,
        uncompressed_header_bytes: 0,
    };

    let mi_cols = frame.width.div_ceil(8) as usize;
    let mi_rows = frame.height.div_ceil(8) as usize;
    let sb_cols = mi_cols.div_ceil(8);
    let sb_rows = mi_rows.div_ceil(8);

    let y_stride = mi_cols * 8;
    let y_padded_h = mi_rows * 8;
    let uv_src_w = frame.width.div_ceil(2) as usize;
    let uv_src_h = frame.height.div_ceil(2) as usize;
    let uv_stride = mi_cols * 4;
    let uv_padded_h = mi_rows * 4;

    let y_plane = pad_plane(
        frame.y,
        frame.width as usize,
        frame.height as usize,
        y_stride,
        y_padded_h,
    );
    let u_plane = pad_plane(frame.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let v_plane = pad_plane(frame.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let py_plane = pad_plane(
        prev_rec.y,
        prev_rec.width as usize,
        prev_rec.height as usize,
        y_stride,
        y_padded_h,
    );
    let pu_plane = pad_plane(prev_rec.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let pv_plane = pad_plane(prev_rec.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let golden_planes = golden_rec.map(|g| {
        (
            pad_plane(
                g.y,
                g.width as usize,
                g.height as usize,
                y_stride,
                y_padded_h,
            ),
            pad_plane(g.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h),
            pad_plane(g.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h),
        )
    });
    let altref_planes = altref_rec.map(|a| {
        (
            pad_plane(
                a.y,
                a.width as usize,
                a.height as usize,
                y_stride,
                y_padded_h,
            ),
            pad_plane(a.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h),
            pad_plane(a.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h),
        )
    });
    let mut rec_y = vec![128u8; y_stride * y_padded_h];
    let mut rec_u = vec![128u8; uv_stride * uv_padded_h];
    let mut rec_v = vec![128u8; uv_stride * uv_padded_h];

    let mut te = TileEncoder::new_lossy_cfg(
        mi_cols,
        mi_rows,
        y_stride,
        uv_stride,
        &y_plane,
        &u_plane,
        &v_plane,
        &mut rec_y,
        &mut rec_u,
        &mut rec_v,
        Some((&py_plane, &pu_plane, &pv_plane)),
        q_idx,
        cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select,
        sb_cols * sb_rows * 24 + 64,
    );
    if let Some((gy, gu, gv)) = golden_planes.as_ref() {
        te.golden_y = Some(gy);
        te.golden_u = Some(gu);
        te.golden_v = Some(gv);
    }
    if let Some((ay, au, av)) = altref_planes.as_ref() {
        te.altref_y = Some(ay);
        te.altref_u = Some(au);
        te.altref_v = Some(av);
    }
    te.multi_ref_active = multi_ref_active;
    te.allow_intra_fallback = cfg.inter_me && q_idx > 0;
    if multi_ref_active || te.allow_intra_fallback {
        te.ref_mi = vec![0u8; mi_cols * mi_rows];
    }
    if lf.delta_enabled {
        te.lf_tuning = Some(lf);
        te.lf_base_level = cfg.loop_filter_level.min(63);
        te.lf_level_mi = vec![cfg.loop_filter_level.min(63); mi_cols * mi_rows];
    }
    te.tx_16x16 = cfg.tx_16x16 && !cfg.tx_select;
    te.tx_32x32 = cfg.tx_32x32;
    te.tx_select = cfg.tx_select;
    te.intra_modes = cfg.intra_modes;
    te.adaptive_split = cfg.adaptive_split;
    te.allow_8x8_split =
        cfg.adaptive_split && cfg.split_8x8 && cfg.inter_me && q_idx > 0 && te.is_inter_frame;
    if cfg.intra_modes {
        te.y_mode_mi = vec![crate::intra::INTRA_DC; mi_cols * mi_rows];
    }
    if cfg.tx_32x32 {
        te.y_coeffs_32 = Vec::with_capacity(4);
        te.u_coeffs_32 = Vec::with_capacity(1);
        te.v_coeffs_32 = Vec::with_capacity(1);
    }
    if cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select {
        te.y_coeffs_16 = Vec::with_capacity(16);
        te.u_coeffs_16 = Vec::with_capacity(4);
        te.v_coeffs_16 = Vec::with_capacity(4);
        te.tx_size_mi = vec![0u8; mi_cols * mi_rows];
    }
    te.inter_me = cfg.inter_me;
    te.subpel_me = cfg.subpel_me;
    te.fast_me = cfg.fast_me;
    if cfg.adaptive_probs {
        te.mv_counts = Some(crate::me::MvCounts::default());
    }
    if cfg.adaptive_probs
        && (cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select || q_idx > 0)
    {
        if cfg.tx_8x8 || cfg.tx_select {
            te.coef_counts_8 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
        }
        if cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select {
            te.coef_counts_16 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
        }
        if cfg.tx_32x32 {
            te.coef_counts_32 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
        }
        te.coef_counts_4 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
        te.record_cache = Some(Pass1Cache::default());
        te.skip_tile_coding = true;
    }
    for sb_r in 0..sb_rows {
        for sb_c in 0..sb_cols {
            te.encode_superblock(sb_r, sb_c);
        }
    }
    let te_counts_32 = te.coef_counts_32.take();
    let te_lf_level = std::mem::take(&mut te.lf_level_mi);
    let te_ref = std::mem::take(&mut te.ref_mi);
    let sr_counts = te.single_ref_counts;
    let (
        tile_bytes,
        te_bs,
        te_skip,
        te_tx_size,
        te_counts,
        te_counts_16,
        te_counts_4,
        te_cache,
        im_counts,
        mv_counts,
    ) = te.finish_with_meta_and_cache();
    let (tile_bytes, comp_bytes, hdr) = if cfg.adaptive_probs {
        let mut counts = [[0u32; 2]; 3];
        // Replay exact block skip contexts over the partition grid.
        let mut above_s = vec![0u8; mi_cols];
        for sb_r in 0..sb_rows {
            let mut left_s = [0u8; 8];
            for sb_c in 0..sb_cols {
                let mut visit = [(sb_r * 8, sb_c * 8, 8usize); 64];
                let mut sp = 1usize;
                while sp > 0 {
                    sp -= 1;
                    let (mr, mc, bs) = visit[sp];
                    if mr >= mi_rows || mc >= mi_cols {
                        continue;
                    }
                    let split = bs > 1
                        && (mr + bs > mi_rows
                            || mc + bs > mi_cols
                            || (te_bs[mr * mi_cols + mc] as usize) < bs);
                    if split {
                        let h = bs / 2;
                        visit[sp] = (mr + h, mc + h, h);
                        visit[sp + 1] = (mr + h, mc, h);
                        visit[sp + 2] = (mr, mc + h, h);
                        visit[sp + 3] = (mr, mc, h);
                        sp += 4;
                    } else {
                        let s = te_skip[mr * mi_cols + mc];
                        let a = if mr > 0 { above_s[mc] } else { 0 };
                        let l = if mc > 0 { left_s[mr % 8] } else { 0 };
                        let ctx = usize::from(a + l);
                        counts[ctx][usize::from(s)] += 1;
                        let sb_v = u8::from(s);
                        let er = (mr + bs).min(mi_rows);
                        let ec = (mc + bs).min(mi_cols);
                        above_s[mc..ec].fill(sb_v);
                        left_s[mr % 8..(er - sb_r * 8).min(8)].fill(sb_v);
                    }
                }
            }
        }
        let mut new_skip = DEFAULT_SKIP_PROBS;
        let mut changed = false;
        for i in 0..3 {
            if let Some(p) = crate::prob_update::choose_updated_prob(
                counts[i][0],
                counts[i][1],
                DEFAULT_SKIP_PROBS[i],
                2.0,
            ) {
                new_skip[i] = p;
                changed = true;
            }
        }
        let new_coef_8 = te_counts
            .as_deref()
            .and_then(|c| crate::coef_probs::optimize_coef_probs_8x8(c, 1));
        let new_coef_16 = te_counts_16
            .as_deref()
            .and_then(|c| crate::coef_probs::optimize_coef_probs_16x16(c, 1));
        let new_coef_32 = te_counts_32
            .as_deref()
            .and_then(|c| crate::coef_probs::optimize_coef_probs_32x32(c, 1));
        let new_coef_4 = te_counts_4
            .as_deref()
            .and_then(|c| crate::coef_probs::optimize_coef_probs_4x4(c, 1));
        // Adaptive inter_mode_probs (VP9 §6.3.10) across ZEROMV/NEARESTMV/NEARMV/NEWMV.
        let new_inter_mode = optimize_inter_mode_probs(&im_counts);
        // Adaptive mv_probs (VP9 §6.3.12, 7-bit literal updates, odd probs only).
        let mut new_mv_ctx = crate::me::NmvContext::default();
        if let Some(mc) = mv_counts.as_ref() {
            // joints
            for i in 0..3 {
                if let Some(p) = crate::prob_update::choose_updated_odd(
                    mc.joints[i][0],
                    mc.joints[i][1],
                    crate::tables::DEFAULT_MV_JOINT_PROBS[i],
                ) {
                    new_mv_ctx.joints[i] = p;
                }
            }
            for c in 0..2 {
                if let Some(p) = crate::prob_update::choose_updated_odd(
                    mc.sign[c][0],
                    mc.sign[c][1],
                    crate::tables::DEFAULT_MV_SIGN_PROB[c],
                ) {
                    new_mv_ctx.sign[c] = p;
                }
                for i in 0..10 {
                    if let Some(p) = crate::prob_update::choose_updated_odd(
                        mc.classes[c][i][0],
                        mc.classes[c][i][1],
                        crate::tables::DEFAULT_MV_CLASS_PROBS[c][i],
                    ) {
                        new_mv_ctx.classes[c][i] = p;
                    }
                }
                if let Some(p) = crate::prob_update::choose_updated_odd(
                    mc.class0[c][0],
                    mc.class0[c][1],
                    crate::tables::DEFAULT_MV_CLASS0_PROBS[c],
                ) {
                    new_mv_ctx.class0[c] = p;
                }
                for i in 0..10 {
                    if let Some(p) = crate::prob_update::choose_updated_odd(
                        mc.bits[c][i][0],
                        mc.bits[c][i][1],
                        crate::tables::DEFAULT_MV_BITS_PROBS[c][i],
                    ) {
                        new_mv_ctx.bits[c][i] = p;
                    }
                }
                for j in 0..2 {
                    for k in 0..3 {
                        if let Some(p) = crate::prob_update::choose_updated_odd(
                            mc.class0_fp[c][j][k][0],
                            mc.class0_fp[c][j][k][1],
                            crate::tables::DEFAULT_MV_CLASS0_FP_PROBS[c][j][k],
                        ) {
                            new_mv_ctx.class0_fp[c][j][k] = p;
                        }
                    }
                }
                for k in 0..3 {
                    if let Some(p) = crate::prob_update::choose_updated_odd(
                        mc.fp[c][k][0],
                        mc.fp[c][k][1],
                        crate::tables::DEFAULT_MV_FP_PROBS[c][k],
                    ) {
                        new_mv_ctx.fp[c][k] = p;
                    }
                }
            }
        }
        let inter_mode_changed = new_inter_mode != crate::tables::DEFAULT_INTER_MODE_PROBS;
        let mv_changed = {
            let d = crate::me::NmvContext::default();
            new_mv_ctx.joints != d.joints
                || new_mv_ctx.sign != d.sign
                || new_mv_ctx.classes != d.classes
                || new_mv_ctx.class0 != d.class0
                || new_mv_ctx.bits != d.bits
                || new_mv_ctx.class0_fp != d.class0_fp
                || new_mv_ctx.fp != d.fp
        };
        let new_single_ref = if multi_ref_active {
            optimize_single_ref_probs(&sr_counts)
        } else {
            DEFAULT_SINGLE_REF_PROBS
        };
        let single_ref_changed = multi_ref_active && new_single_ref != DEFAULT_SINGLE_REF_PROBS;
        if changed
            || new_coef_8.is_some()
            || new_coef_16.is_some()
            || new_coef_32.is_some()
            || new_coef_4.is_some()
            || inter_mode_changed
            || mv_changed
            || single_ref_changed
            || te_cache.is_some()
        {
            // Re-encode with the adapted probabilities (reuses pass-1 cached coeffs & MVs).
            let new_comp = write_frame_coef_probs_section(
                true,
                cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select,
                cfg.tx_16x16,
                cfg.tx_32x32,
                cfg.tx_select,
                new_coef_8.as_ref(),
                new_coef_16.as_ref(),
                new_coef_32.as_ref(),
                new_coef_4.as_ref(),
                true,
                new_skip,
                new_inter_mode,
                Some(&new_mv_ctx),
                multi_ref_active.then_some(&new_single_ref),
                true,
            );
            let mut new_hdr = hdr;
            new_hdr.header_size_in_bytes = new_comp.len() as u16;
            if let Some(cache) = te_cache {
                let mut te2 = TileEncoder::new_replay(
                    mi_cols,
                    mi_rows,
                    y_stride,
                    uv_stride,
                    &y_plane,
                    &u_plane,
                    &v_plane,
                    true,
                    q_idx,
                    cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select,
                    cfg.inter_me,
                    new_skip,
                    new_coef_8,
                    new_inter_mode,
                    new_mv_ctx,
                    cache,
                    sb_cols * sb_rows * 24 + 64,
                );
                te2.multi_ref_active = multi_ref_active;
                te2.allow_intra_fallback = cfg.inter_me && q_idx > 0;
                if multi_ref_active || te2.allow_intra_fallback {
                    te2.ref_mi = vec![0u8; mi_cols * mi_rows];
                }
                if multi_ref_active {
                    te2.single_ref_probs = new_single_ref;
                }
                te2.coef_probs_16 = new_coef_16;
                te2.coef_probs_32 = new_coef_32;
                te2.coef_probs_4 = new_coef_4;
                te2.tx_16x16 = cfg.tx_16x16 && !cfg.tx_select;
                te2.tx_32x32 = cfg.tx_32x32;
                te2.tx_select = cfg.tx_select;
                te2.intra_modes = cfg.intra_modes;
                te2.adaptive_split = cfg.adaptive_split;
                te2.allow_8x8_split =
                    cfg.adaptive_split && cfg.split_8x8 && cfg.inter_me && q_idx > 0;
                if cfg.tx_32x32 {
                    te2.y_coeffs_32 = Vec::with_capacity(4);
                    te2.u_coeffs_32 = Vec::with_capacity(1);
                    te2.v_coeffs_32 = Vec::with_capacity(1);
                }
                if cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select {
                    te2.y_coeffs_16 = Vec::with_capacity(16);
                    te2.u_coeffs_16 = Vec::with_capacity(4);
                    te2.v_coeffs_16 = Vec::with_capacity(4);
                }
                if cfg.tx_select {
                    te2.tx_size_mi = vec![0u8; mi_cols * mi_rows];
                    te2.skip_mi = vec![false; mi_cols * mi_rows];
                }
                for sb_r in 0..sb_rows {
                    for sb_c in 0..sb_cols {
                        te2.encode_superblock(sb_r, sb_c);
                    }
                }
                (te2.finish(), new_comp, new_hdr)
            } else {
                let mut rec_y2 = rec_y.clone();
                let mut rec_u2 = rec_u.clone();
                let mut rec_v2 = rec_v.clone();
                let mut te2 = TileEncoder::new_lossy_cfg(
                    mi_cols,
                    mi_rows,
                    y_stride,
                    uv_stride,
                    &y_plane,
                    &u_plane,
                    &v_plane,
                    &mut rec_y2,
                    &mut rec_u2,
                    &mut rec_v2,
                    Some((&py_plane, &pu_plane, &pv_plane)),
                    q_idx,
                    cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32,
                    sb_cols * sb_rows * 24 + 64,
                );
                te2.tx_16x16 = cfg.tx_16x16 && !cfg.tx_select;
                te2.tx_32x32 = cfg.tx_32x32;
                te2.tx_select = cfg.tx_select;
                te2.intra_modes = cfg.intra_modes;
                te2.adaptive_split = cfg.adaptive_split;
                te2.allow_8x8_split =
                    cfg.adaptive_split && cfg.split_8x8 && cfg.inter_me && q_idx > 0;
                if cfg.tx_32x32 {
                    te2.y_coeffs_32 = Vec::with_capacity(4);
                    te2.u_coeffs_32 = Vec::with_capacity(1);
                    te2.v_coeffs_32 = Vec::with_capacity(1);
                }
                if cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select {
                    te2.y_coeffs_16 = Vec::with_capacity(16);
                    te2.u_coeffs_16 = Vec::with_capacity(4);
                    te2.v_coeffs_16 = Vec::with_capacity(4);
                }
                if cfg.tx_select {
                    te2.tx_size_mi = vec![0u8; mi_cols * mi_rows];
                    te2.skip_mi = vec![false; mi_cols * mi_rows];
                }
                te2.skip_probs = new_skip;
                te2.coef_probs_8 = new_coef_8;
                te2.coef_probs_16 = new_coef_16;
                te2.coef_probs_32 = new_coef_32;
                te2.coef_probs_4 = new_coef_4;
                te2.allow_intra_fallback = cfg.inter_me && q_idx > 0;
                if multi_ref_active || te2.allow_intra_fallback {
                    te2.ref_mi = vec![0u8; mi_cols * mi_rows];
                }
                te2.inter_me = cfg.inter_me;
                te2.subpel_me = cfg.subpel_me;
                te2.fast_me = cfg.fast_me;
                if let Some((gy, gu, gv)) = golden_planes.as_ref() {
                    te2.golden_y = Some(gy);
                    te2.golden_u = Some(gu);
                    te2.golden_v = Some(gv);
                }
                if let Some((ay, au, av)) = altref_planes.as_ref() {
                    te2.altref_y = Some(ay);
                    te2.altref_u = Some(au);
                    te2.altref_v = Some(av);
                }
                te2.multi_ref_active = multi_ref_active;
                if multi_ref_active {
                    te2.single_ref_probs = new_single_ref;
                }
                for sb_r in 0..sb_rows {
                    for sb_c in 0..sb_cols {
                        te2.encode_superblock(sb_r, sb_c);
                    }
                }
                (te2.finish(), new_comp, new_hdr)
            }
        } else {
            (tile_bytes, comp_bytes, hdr)
        }
    } else {
        (tile_bytes, comp_bytes, hdr)
    };
    if cfg.loop_filter_level > 0 || !te_lf_level.is_empty() {
        // Intra blocks in inter frames are always loop-filtered even when skip = true,
        // while skip_mi keeps the true skip flag for tx_size_context and skip_probs.
        let mut lf_skip = te_skip;
        if !te_ref.is_empty() {
            for (s, &r) in lf_skip.iter_mut().zip(te_ref.iter()) {
                if r == 0 {
                    *s = false;
                }
            }
        }
        crate::loopfilter::apply_loop_filter_tx_ex(
            &mut rec_y,
            y_stride,
            &mut rec_u,
            &mut rec_v,
            uv_stride,
            mi_cols,
            mi_rows,
            &te_bs,
            Some(&lf_skip),
            if te_tx_size.is_empty() {
                None
            } else {
                Some(&te_tx_size)
            },
            if te_lf_level.is_empty() {
                None
            } else {
                Some(&te_lf_level)
            },
            cfg.loop_filter_level.min(63),
            lf.sharpness.min(7),
            cfg.tx_8x8,
        );
    }
    let rec = unpad_yuv420(
        frame.width,
        frame.height,
        &rec_y,
        y_stride,
        &rec_u,
        &rec_v,
        uv_stride,
    );
    let mut out = write_uncompressed_header(&hdr)?;
    out.extend_from_slice(&comp_bytes);
    out.extend_from_slice(&tile_bytes);
    Ok((out, rec))
}

/// Default `comp_ref_prob[5]` (`webmproject/libvpx` `vp9/common/vp9_entropymode.c`).
const DEFAULT_COMP_REF_PROBS: [u8; 5] = [50, 126, 123, 221, 226];

/// Exact `vp9_get_pred_context_comp_ref_p` for all-compound frames where
/// `comp_fixed_ref = ALTREF_FRAME` and `comp_var_ref = [LAST_FRAME, GOLDEN_FRAME]`.
#[inline]
fn comp_ref_ctx(above: Option<u8>, left: Option<u8>) -> usize {
    match (above, left) {
        (Some(a), Some(l)) => {
            if a == l && a == 2 {
                0
            } else if a == l {
                4
            } else {
                2
            }
        }
        (Some(e), None) | (None, Some(e)) => 4 * usize::from(e != 2),
        (None, None) => 2,
    }
}

/// Averages two padded reference planes pixel-by-pixel with VP9 rounding `(a + b + 1) >> 1`.
fn average_planes(a: &[u8], b: &[u8]) -> Vec<u8> {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| ((u16::from(x) + u16::from(y) + 1) >> 1) as u8)
        .collect()
}

/// Encodes a VP9 Profile 0 8-bit 4:2:0 lossy inter frame using `COMPOUND_REFERENCE`
/// mode (`ref_frame_sign_bias = [false, false, true]`, blending `LAST_FRAME` or
/// `GOLDEN_FRAME` with `ALTREF_FRAME` via `(a + b + 1) >> 1`).
///
/// Uses zero motion vectors (`ZEROMV`) on both references for exact cross-fade /
/// dissolve prediction with zero encoder/decoder drift. Sets
/// `error_resilient_mode = false` (required by VP9 so `ref_frame_sign_bias` is
/// honored instead of masked off) while keeping `frame_parallel_decoding_mode = true`
/// and `refresh_frame_context = false`.
#[allow(clippy::too_many_arguments)]
pub fn encode_inter_frame_lossy_compound(
    frame: &Yuv420Frame<'_>,
    last_rec: &Yuv420Frame<'_>,
    golden_rec: &Yuv420Frame<'_>,
    altref_rec: &Yuv420Frame<'_>,
    ref_frame_idx: [u8; 3],
    refresh_frame_flags: u8,
    cfg: LossyConfig,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    let q_idx = cfg.q_idx;
    if q_idx == 0 {
        return Err(Vp9Error::InvalidParameter(
            "encode_inter_frame_lossy_compound requires lossy q_idx in 1..=255",
        ));
    }
    validate_encode_frame(frame)?;
    validate_lossy_cfg(cfg)?;
    for r in [last_rec, golden_rec, altref_rec] {
        validate_encode_frame(r)?;
        if frame.width != r.width || frame.height != r.height {
            return Err(Vp9Error::InvalidDimensions {
                width: r.width,
                height: r.height,
            });
        }
    }
    for &slot in &ref_frame_idx {
        if slot > 7 {
            return Err(Vp9Error::InvalidParameter(
                "ref_frame_idx slot must be in 0..=7",
            ));
        }
    }
    let tx_any = cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select;
    let comp_bytes = build_compound_compressed_header(
        tx_any,
        cfg.tx_16x16,
        cfg.tx_32x32,
        cfg.tx_select,
        DEFAULT_SKIP_PROBS,
        None,
        None,
        None,
        None,
        crate::tables::DEFAULT_INTER_MODE_PROBS,
    );
    let hdr = UncompressedFrameHeader {
        profile: 0,
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        frame_type: FrameType::InterFrame,
        show_frame: true,
        error_resilient_mode: false,
        intra_only: false,
        reset_frame_context: 0,
        color_config: ColorConfig {
            bit_depth: 8,
            color_space: ColorSpace::Bt601,
            color_range: ColorRange::Limited,
            subsampling_x: 1,
            subsampling_y: 1,
        },
        refresh_frame_flags,
        ref_frame_idx,
        ref_frame_sign_bias: [false, false, true],
        frame_size_from_ref: Some(ref_frame_idx[0]),
        width: frame.width,
        height: frame.height,
        render_and_frame_size_different: false,
        render_width: frame.width,
        render_height: frame.height,
        allow_high_precision_mv: false,
        interpolation_filter: InterpolationFilter::EightTap,
        refresh_frame_context: false,
        frame_parallel_decoding_mode: true,
        frame_context_idx: 0,
        loop_filter: LoopFilterParams {
            level: cfg.loop_filter_level.min(63),
            sharpness: 0,
            delta_enabled: false,
            delta_update: false,
            ref_deltas: [None; 4],
            mode_deltas: [None; 2],
        },
        quantizer: QuantizationParams {
            base_q_idx: q_idx,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        },
        segmentation: SegmentationParams::default(),
        tile_cols_log2: 0,
        tile_rows_log2: 0,
        header_size_in_bytes: u16::try_from(comp_bytes.len())
            .map_err(|_| Vp9Error::Unsupported("compressed header exceeds u16::MAX"))?,
        uncompressed_header_bytes: 0,
    };

    let mi_cols = frame.width.div_ceil(8) as usize;
    let mi_rows = frame.height.div_ceil(8) as usize;
    let sb_cols = mi_cols.div_ceil(8);
    let sb_rows = mi_rows.div_ceil(8);
    let y_stride = mi_cols * 8;
    let y_padded_h = mi_rows * 8;
    let uv_src_w = frame.width.div_ceil(2) as usize;
    let uv_src_h = frame.height.div_ceil(2) as usize;
    let uv_stride = mi_cols * 4;
    let uv_padded_h = mi_rows * 4;

    let y_plane = pad_plane(
        frame.y,
        frame.width as usize,
        frame.height as usize,
        y_stride,
        y_padded_h,
    );
    let u_plane = pad_plane(frame.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let v_plane = pad_plane(frame.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);

    let ly = pad_plane(
        last_rec.y,
        last_rec.width as usize,
        last_rec.height as usize,
        y_stride,
        y_padded_h,
    );
    let lu = pad_plane(last_rec.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let lv = pad_plane(last_rec.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let gy = pad_plane(
        golden_rec.y,
        golden_rec.width as usize,
        golden_rec.height as usize,
        y_stride,
        y_padded_h,
    );
    let gu = pad_plane(golden_rec.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let gv = pad_plane(golden_rec.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let ay = pad_plane(
        altref_rec.y,
        altref_rec.width as usize,
        altref_rec.height as usize,
        y_stride,
        y_padded_h,
    );
    let au = pad_plane(altref_rec.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let av = pad_plane(altref_rec.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);

    let la_y = average_planes(&ly, &ay);
    let la_u = average_planes(&lu, &au);
    let la_v = average_planes(&lv, &av);
    let ga_y = average_planes(&gy, &ay);
    let ga_u = average_planes(&gu, &au);
    let ga_v = average_planes(&gv, &av);

    let mut rec_y = vec![128u8; y_stride * y_padded_h];
    let mut rec_u = vec![128u8; uv_stride * uv_padded_h];
    let mut rec_v = vec![128u8; uv_stride * uv_padded_h];

    let mut te = TileEncoder::new_lossy_cfg(
        mi_cols,
        mi_rows,
        y_stride,
        uv_stride,
        &y_plane,
        &u_plane,
        &v_plane,
        &mut rec_y,
        &mut rec_u,
        &mut rec_v,
        Some((&la_y, &la_u, &la_v)),
        q_idx,
        tx_any,
        sb_cols * sb_rows * 24 + 64,
    );
    te.golden_y = Some(&ga_y);
    te.golden_u = Some(&ga_u);
    te.golden_v = Some(&ga_v);
    te.multi_ref_active = true;
    te.comp_ref_mode = true;
    te.mv_row_mi = vec![0i16; mi_cols * mi_rows];
    te.mv_col_mi = vec![0i16; mi_cols * mi_rows];
    te.mode_mi = vec![0u8; mi_cols * mi_rows];
    te.ref_mi = vec![0u8; mi_cols * mi_rows];
    te.tx_16x16 = cfg.tx_16x16 && !cfg.tx_select;
    te.tx_32x32 = cfg.tx_32x32;
    te.tx_select = cfg.tx_select;
    te.adaptive_split = cfg.adaptive_split;
    if cfg.tx_32x32 {
        te.y_coeffs_32 = Vec::with_capacity(4);
        te.u_coeffs_32 = Vec::with_capacity(1);
        te.v_coeffs_32 = Vec::with_capacity(1);
    }
    if cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select {
        te.y_coeffs_16 = Vec::with_capacity(16);
        te.u_coeffs_16 = Vec::with_capacity(4);
        te.v_coeffs_16 = Vec::with_capacity(4);
        te.tx_size_mi = vec![0u8; mi_cols * mi_rows];
    }
    for sb_r in 0..sb_rows {
        for sb_c in 0..sb_cols {
            te.encode_superblock(sb_r, sb_c);
        }
    }
    let (tile_bytes, te_bs, te_skip, te_tx_size, _, _, _, _, _, _) =
        te.finish_with_meta_and_cache();
    if cfg.loop_filter_level > 0 {
        crate::loopfilter::apply_loop_filter_tx(
            &mut rec_y,
            y_stride,
            &mut rec_u,
            &mut rec_v,
            uv_stride,
            mi_cols,
            mi_rows,
            &te_bs,
            Some(&te_skip),
            if te_tx_size.is_empty() {
                None
            } else {
                Some(&te_tx_size)
            },
            cfg.loop_filter_level.min(63),
            0,
            cfg.tx_8x8,
        );
    }
    let rec = unpad_yuv420(
        frame.width,
        frame.height,
        &rec_y,
        y_stride,
        &rec_u,
        &rec_v,
        uv_stride,
    );
    let mut out = write_uncompressed_header(&hdr)?;
    out.extend_from_slice(&comp_bytes);
    out.extend_from_slice(&tile_bytes);
    Ok((out, rec))
}

#[allow(clippy::too_many_arguments)]
fn build_compound_compressed_header(
    tx_8x8: bool,
    tx_16x16: bool,
    tx_32x32: bool,
    tx_select: bool,
    skip_probs: [u8; 3],
    coef_probs_8: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_16: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_32: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_4: Option<&crate::coef_probs::CoefProbs2D>,
    inter_mode_probs: [[u8; 3]; 7],
) -> Vec<u8> {
    let mut enc = BoolEncoder::with_capacity(64);
    enc.write_bit(false); // §9.2.1 marker bit
    if tx_select {
        enc.write_lit(2, 3);
        enc.write_bit(true);
        for _ in 0..12 {
            enc.write_bool(252, false);
        }
    } else {
        let mode = if tx_32x32 {
            3
        } else if tx_16x16 {
            2
        } else if tx_8x8 {
            1
        } else {
            0
        };
        enc.write_lit(2, mode);
        if mode == 3 {
            enc.write_bit(false);
        }
    }
    if let Some(cp) = coef_probs_4 {
        crate::coef_probs::write_coef_probs_update_4x4(&mut enc, 1, cp);
    } else {
        enc.write_bit(false);
    }
    if tx_8x8 || tx_16x16 || tx_32x32 || tx_select {
        if let Some(cp) = coef_probs_8 {
            crate::coef_probs::write_coef_probs_update_8x8(&mut enc, 1, cp);
        } else {
            enc.write_bit(false);
        }
    }
    if tx_16x16 || tx_32x32 || tx_select {
        if let Some(cp) = coef_probs_16 {
            crate::coef_probs::write_coef_probs_update_16x16(&mut enc, 1, cp);
        } else {
            enc.write_bit(false);
        }
    }
    if tx_32x32 || tx_select {
        if let Some(cp) = coef_probs_32 {
            crate::coef_probs::write_coef_probs_update_32x32(&mut enc, 1, cp);
        } else {
            enc.write_bit(false);
        }
    }
    for i in 0..3 {
        if skip_probs[i] != DEFAULT_SKIP_PROBS[i] {
            crate::prob_update::write_diff_update_prob(
                &mut enc,
                DEFAULT_SKIP_PROBS[i],
                skip_probs[i],
            );
        } else {
            enc.write_bool(252, false);
        }
    }
    for (ctx_probs, def_probs) in inter_mode_probs
        .iter()
        .zip(crate::tables::DEFAULT_INTER_MODE_PROBS.iter())
    {
        for (&p, &def) in ctx_probs.iter().zip(def_probs.iter()) {
            if p != def {
                crate::prob_update::write_diff_update_prob(&mut enc, def, p);
            } else {
                enc.write_bool(252, false);
            }
        }
    }
    // is_inter_probs (4)
    for _ in 0..4 {
        enc.write_bool(252, false);
    }
    // reference_mode = COMPOUND_REFERENCE (10b): ref_frame_sign_bias allows compound.
    enc.write_bit(true);
    enc.write_bit(false);
    // comp_ref_probs (5)
    for _ in 0..5 {
        enc.write_bool(252, false);
    }
    // y_mode_probs (4 x 9)
    for _ in 0..36 {
        enc.write_bool(252, false);
    }
    // partition_probs (16 x 3)
    for _ in 0..48 {
        enc.write_bool(252, false);
    }
    // mv_probs (3 joint + 2 * (1 sign + 10 class + 1 class0 + 10 bits + 6 class0_fp + 3 fp))
    for _ in 0..65 {
        enc.write_bool(252, false);
    }
    let mut out = enc.finish();
    // Ensure libvpx's vpx_reader always has sufficient lookahead bytes when
    // all probability update flags are false.
    if out.len() < 8 {
        out.resize(8, 0);
    }
    out
}

/// Encodes a single VP9 Profile 0 8-bit 4:2:0 lossy intra keyframe at `q_idx` (`1..=255`).
///
/// Returns `(packet_bytes, reconstructed_frame)`. Pass `reconstructed_frame` into subsequent
/// [`encode_inter_frame_lossy`] calls to prevent encoder/decoder drift.
pub fn encode_intra_keyframe_lossy(
    frame: &Yuv420Frame<'_>,
    q_idx: u8,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    validate_encode_frame(frame)?;
    if q_idx == 0 {
        let pkt = encode_intra_keyframe(frame)?;
        let rec = Yuv420Buf {
            width: frame.width,
            height: frame.height,
            y: frame.y.to_vec(),
            u: frame.u.to_vec(),
            v: frame.v.to_vec(),
        };
        return Ok((pkt, rec));
    }
    let comp_bytes = build_lossy_keyframe_compressed_header();
    let hdr = UncompressedFrameHeader {
        profile: 0,
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        frame_type: FrameType::KeyFrame,
        show_frame: true,
        error_resilient_mode: true,
        intra_only: false,
        reset_frame_context: 0,
        color_config: ColorConfig {
            bit_depth: 8,
            color_space: ColorSpace::Bt601,
            color_range: ColorRange::Limited,
            subsampling_x: 1,
            subsampling_y: 1,
        },
        refresh_frame_flags: 0xFF,
        ref_frame_idx: [0; 3],
        ref_frame_sign_bias: [false; 3],
        frame_size_from_ref: None,
        width: frame.width,
        height: frame.height,
        render_and_frame_size_different: false,
        render_width: frame.width,
        render_height: frame.height,
        allow_high_precision_mv: false,
        interpolation_filter: InterpolationFilter::EightTap,
        refresh_frame_context: false,
        frame_parallel_decoding_mode: true,
        frame_context_idx: 0,
        loop_filter: LoopFilterParams {
            level: 0,
            sharpness: 0,
            delta_enabled: false,
            delta_update: false,
            ref_deltas: [None; 4],
            mode_deltas: [None; 2],
        },
        quantizer: QuantizationParams {
            base_q_idx: q_idx,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        },
        segmentation: SegmentationParams::default(),
        tile_cols_log2: 0,
        tile_rows_log2: 0,
        header_size_in_bytes: u16::try_from(comp_bytes.len())
            .map_err(|_| Vp9Error::Unsupported("compressed header exceeds u16::MAX"))?,
        uncompressed_header_bytes: 0,
    };

    let mi_cols = frame.width.div_ceil(8) as usize;
    let mi_rows = frame.height.div_ceil(8) as usize;
    let sb_cols = mi_cols.div_ceil(8);
    let sb_rows = mi_rows.div_ceil(8);

    let y_stride = mi_cols * 8;
    let y_padded_h = mi_rows * 8;
    let uv_src_w = frame.width.div_ceil(2) as usize;
    let uv_src_h = frame.height.div_ceil(2) as usize;
    let uv_stride = mi_cols * 4;
    let uv_padded_h = mi_rows * 4;

    let y_plane = pad_plane(
        frame.y,
        frame.width as usize,
        frame.height as usize,
        y_stride,
        y_padded_h,
    );
    let u_plane = pad_plane(frame.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let v_plane = pad_plane(frame.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let mut rec_y = vec![128u8; y_stride * y_padded_h];
    let mut rec_u = vec![128u8; uv_stride * uv_padded_h];
    let mut rec_v = vec![128u8; uv_stride * uv_padded_h];

    let mut te = TileEncoder::new_lossy(
        mi_cols,
        mi_rows,
        y_stride,
        uv_stride,
        &y_plane,
        &u_plane,
        &v_plane,
        &mut rec_y,
        &mut rec_u,
        &mut rec_v,
        None,
        q_idx,
        sb_cols * sb_rows * 48 + 64,
    );
    for sb_r in 0..sb_rows {
        for sb_c in 0..sb_cols {
            te.encode_superblock(sb_r, sb_c);
        }
    }
    let tile_bytes = te.finish();
    let rec = unpad_yuv420(
        frame.width,
        frame.height,
        &rec_y,
        y_stride,
        &rec_u,
        &rec_v,
        uv_stride,
    );
    let mut out = write_uncompressed_header(&hdr)?;
    out.extend_from_slice(&comp_bytes);
    out.extend_from_slice(&tile_bytes);
    Ok((out, rec))
}

/// Encodes a single VP9 Profile 0 8-bit 4:2:0 lossy inter P-frame at `q_idx` (`1..=255`).
///
/// `prev_rec` MUST be the reconstructed frame returned by the previous frame's encoder call
/// (so encoder and decoder reference planes stay identical).
pub fn encode_inter_frame_lossy(
    frame: &Yuv420Frame<'_>,
    prev_rec: &Yuv420Frame<'_>,
    q_idx: u8,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    validate_encode_frame(frame)?;
    validate_encode_frame(prev_rec)?;
    if frame.width != prev_rec.width || frame.height != prev_rec.height {
        return Err(Vp9Error::InvalidDimensions {
            width: frame.width,
            height: frame.height,
        });
    }
    if q_idx == 0 {
        let pkt = encode_inter_frame(frame, prev_rec)?;
        let rec = Yuv420Buf {
            width: frame.width,
            height: frame.height,
            y: frame.y.to_vec(),
            u: frame.u.to_vec(),
            v: frame.v.to_vec(),
        };
        return Ok((pkt, rec));
    }
    let comp_bytes = build_lossy_inter_compressed_header();
    let hdr = UncompressedFrameHeader {
        profile: 0,
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        frame_type: FrameType::InterFrame,
        show_frame: true,
        error_resilient_mode: true,
        intra_only: false,
        reset_frame_context: 0,
        color_config: ColorConfig {
            bit_depth: 8,
            color_space: ColorSpace::Bt601,
            color_range: ColorRange::Limited,
            subsampling_x: 1,
            subsampling_y: 1,
        },
        refresh_frame_flags: 0xFF,
        ref_frame_idx: [0, 0, 0],
        ref_frame_sign_bias: [false; 3],
        frame_size_from_ref: Some(0),
        width: frame.width,
        height: frame.height,
        render_and_frame_size_different: false,
        render_width: frame.width,
        render_height: frame.height,
        allow_high_precision_mv: false,
        interpolation_filter: InterpolationFilter::EightTap,
        refresh_frame_context: false,
        frame_parallel_decoding_mode: true,
        frame_context_idx: 0,
        loop_filter: LoopFilterParams {
            level: 0,
            sharpness: 0,
            delta_enabled: false,
            delta_update: false,
            ref_deltas: [None; 4],
            mode_deltas: [None; 2],
        },
        quantizer: QuantizationParams {
            base_q_idx: q_idx,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        },
        segmentation: SegmentationParams::default(),
        tile_cols_log2: 0,
        tile_rows_log2: 0,
        header_size_in_bytes: u16::try_from(comp_bytes.len())
            .map_err(|_| Vp9Error::Unsupported("compressed header exceeds u16::MAX"))?,
        uncompressed_header_bytes: 0,
    };

    let mi_cols = frame.width.div_ceil(8) as usize;
    let mi_rows = frame.height.div_ceil(8) as usize;
    let sb_cols = mi_cols.div_ceil(8);
    let sb_rows = mi_rows.div_ceil(8);

    let y_stride = mi_cols * 8;
    let y_padded_h = mi_rows * 8;
    let uv_src_w = frame.width.div_ceil(2) as usize;
    let uv_src_h = frame.height.div_ceil(2) as usize;
    let uv_stride = mi_cols * 4;
    let uv_padded_h = mi_rows * 4;

    let y_plane = pad_plane(
        frame.y,
        frame.width as usize,
        frame.height as usize,
        y_stride,
        y_padded_h,
    );
    let u_plane = pad_plane(frame.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let v_plane = pad_plane(frame.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let py_plane = pad_plane(
        prev_rec.y,
        prev_rec.width as usize,
        prev_rec.height as usize,
        y_stride,
        y_padded_h,
    );
    let pu_plane = pad_plane(prev_rec.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let pv_plane = pad_plane(prev_rec.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let mut rec_y = vec![128u8; y_stride * y_padded_h];
    let mut rec_u = vec![128u8; uv_stride * uv_padded_h];
    let mut rec_v = vec![128u8; uv_stride * uv_padded_h];

    let mut te = TileEncoder::new_lossy(
        mi_cols,
        mi_rows,
        y_stride,
        uv_stride,
        &y_plane,
        &u_plane,
        &v_plane,
        &mut rec_y,
        &mut rec_u,
        &mut rec_v,
        Some((&py_plane, &pu_plane, &pv_plane)),
        q_idx,
        sb_cols * sb_rows * 24 + 64,
    );
    for sb_r in 0..sb_rows {
        for sb_c in 0..sb_cols {
            te.encode_superblock(sb_r, sb_c);
        }
    }
    let tile_bytes = te.finish();
    let rec = unpad_yuv420(
        frame.width,
        frame.height,
        &rec_y,
        y_stride,
        &rec_u,
        &rec_v,
        uv_stride,
    );
    let mut out = write_uncompressed_header(&hdr)?;
    out.extend_from_slice(&comp_bytes);
    out.extend_from_slice(&tile_bytes);
    Ok((out, rec))
}

/// Default keyframe partition probabilities (`vp9_kf_partition_probs[16][3]`, BSD-3-Clause
/// `webmproject/libvpx` `vp9/common/vp9_entropymode.c`, VP9 spec §10.5).
const KF_PARTITION_PROBS: [[u8; 3]; 16] = [
    // 8x8 -> 4x4
    [158, 97, 94],
    [93, 24, 99],
    [85, 119, 44],
    [62, 59, 67],
    // 16x16 -> 8x8
    [149, 53, 53],
    [94, 20, 48],
    [83, 53, 24],
    [52, 18, 18],
    // 32x32 -> 16x16
    [150, 40, 39],
    [78, 12, 26],
    [67, 33, 11],
    [24, 7, 5],
    // 64x64 -> 32x32
    [PARTITION_64X64_NONE_PROB, 35, 49],
    [68, 11, 27],
    [57, 15, 9],
    [12, 3, 3],
];

#[derive(Default)]
struct Pass1Cache {
    // Last field: tx_code (0 = <=8x8, 2 = 16x16, 3 = 32x32)
    blocks: Vec<(isize, isize, bool, bool, bool, u8)>,
    ref_ids: Vec<u8>,
    splits: Vec<bool>,
    modes: Vec<(u8, u8)>,
    y_32: Vec<[i32; 1024]>,
    u_32: Vec<[i32; 1024]>,
    v_32: Vec<[i32; 1024]>,
    y_16: Vec<[i32; 256]>,
    u_16: Vec<[i32; 256]>,
    v_16: Vec<[i32; 256]>,
    y_8: Vec<[i32; 64]>,
    u_8: Vec<[i32; 64]>,
    v_8: Vec<[i32; 64]>,
    y_4: Vec<[i32; 16]>,
    u_4: Vec<[i32; 16]>,
    v_4: Vec<[i32; 16]>,
    blk_idx: usize,
    split_idx: usize,
    y32_idx: usize,
    u32_idx: usize,
    v32_idx: usize,
    y16_idx: usize,
    u16_idx: usize,
    v16_idx: usize,
    y8_idx: usize,
    u8_idx: usize,
    v8_idx: usize,
    y4_idx: usize,
    u4_idx: usize,
    v4_idx: usize,
}

impl Pass1Cache {
    fn reset_cursors(&mut self) {
        self.blk_idx = 0;
        self.split_idx = 0;
        self.y32_idx = 0;
        self.u32_idx = 0;
        self.v32_idx = 0;
        self.y16_idx = 0;
        self.u16_idx = 0;
        self.v16_idx = 0;
        self.y8_idx = 0;
        self.u8_idx = 0;
        self.v8_idx = 0;
        self.y4_idx = 0;
        self.u4_idx = 0;
        self.v4_idx = 0;
    }
}

#[derive(Clone, Copy)]
struct CachedMv {
    nearest: (i32, i32),
    result: (isize, isize, u32),
}

#[inline]
fn mv_sb_slot(mi_row: usize, mi_col: usize, bs_mi: usize) -> usize {
    let lr = mi_row & 7;
    let lc = mi_col & 7;
    match bs_mi {
        8 => 0,
        4 => 1 + (lr >> 2) * 2 + (lc >> 2),
        2 => 5 + (lr >> 1) * 4 + (lc >> 1),
        _ => 21 + lr * 8 + lc,
    }
}

struct TileEncoder<'a> {
    tile: BoolEncoder,
    mi_cols: usize,
    mi_rows: usize,
    y_stride: usize,
    uv_stride: usize,
    y_plane: &'a [u8],
    u_plane: &'a [u8],
    v_plane: &'a [u8],
    rec_y: Option<&'a mut [u8]>,
    rec_u: Option<&'a mut [u8]>,
    rec_v: Option<&'a mut [u8]>,
    q_idx: u8,
    tx_8x8: bool,
    tx_16x16: bool,
    tx_32x32: bool,
    tx_select: bool,
    tx_size_mi: Vec<u8>,
    intra_modes: bool,
    adaptive_split: bool,
    allow_8x8_split: bool,
    allow_intra_fallback: bool,
    mv_sb_cache: [Option<CachedMv>; 85],
    y_mode_mi: Vec<u8>,
    inter_me: bool,
    subpel_me: bool,
    fast_me: bool,
    skip_probs: [u8; 3],
    coef_probs_8: Option<crate::coef_probs::CoefProbs2D>,
    coef_counts_8: Option<Box<crate::coef_probs::CoefCounts>>,
    coef_probs_16: Option<crate::coef_probs::CoefProbs2D>,
    coef_counts_16: Option<Box<crate::coef_probs::CoefCounts>>,
    coef_probs_32: Option<crate::coef_probs::CoefProbs2D>,
    coef_counts_32: Option<Box<crate::coef_probs::CoefCounts>>,
    coef_probs_4: Option<crate::coef_probs::CoefProbs2D>,
    coef_counts_4: Option<Box<crate::coef_probs::CoefCounts>>,
    record_cache: Option<Pass1Cache>,
    replay_cache: Option<Pass1Cache>,
    inter_mode_probs: [[u8; 3]; 7],
    mv_ctx: crate::me::NmvContext,
    inter_mode_counts: [[[u32; 2]; 3]; 7],
    mv_counts: Option<crate::me::MvCounts>,
    mv_row_mi: Vec<i16>,
    mv_col_mi: Vec<i16>,
    mode_mi: Vec<u8>,
    ref_mi: Vec<u8>,
    lf_tuning: Option<crate::loopfilter::LoopFilterTuning>,
    lf_base_level: u8,
    lf_level_mi: Vec<u8>,
    multi_ref_active: bool,
    comp_ref_mode: bool,
    skip_tile_coding: bool,
    single_ref_probs: [[u8; 2]; 5],
    single_ref_counts: [[[u32; 2]; 2]; 5],
    prev_y: Option<&'a [u8]>,
    prev_u: Option<&'a [u8]>,
    prev_v: Option<&'a [u8]>,
    golden_y: Option<&'a [u8]>,
    golden_u: Option<&'a [u8]>,
    golden_v: Option<&'a [u8]>,
    altref_y: Option<&'a [u8]>,
    altref_u: Option<&'a [u8]>,
    altref_v: Option<&'a [u8]>,
    is_inter_frame: bool,
    above_part: Vec<u8>,
    left_part: [u8; 8],
    above_skip: Vec<u8>,
    left_skip: [u8; 8],
    above_nz_y: Vec<u8>,
    left_nz_y: [u8; 16],
    above_nz_u: Vec<u8>,
    left_nz_u: [u8; 8],
    above_nz_v: Vec<u8>,
    left_nz_v: [u8; 8],
    y_coeffs: Vec<[i32; 16]>,
    u_coeffs: Vec<[i32; 16]>,
    v_coeffs: Vec<[i32; 16]>,
    y_coeffs_8: Vec<[i32; 64]>,
    u_coeffs_8: Vec<[i32; 64]>,
    v_coeffs_8: Vec<[i32; 64]>,
    y_coeffs_16: Vec<[i32; 256]>,
    u_coeffs_16: Vec<[i32; 256]>,
    v_coeffs_16: Vec<[i32; 256]>,
    y_coeffs_32: Vec<[i32; 1024]>,
    u_coeffs_32: Vec<[i32; 1024]>,
    v_coeffs_32: Vec<[i32; 1024]>,
    bs_mi_map: Vec<u8>,
    skip_mi: Vec<bool>,
}

#[allow(clippy::too_many_arguments)]
fn should_use_tx_thresh(
    src: &[u8],
    prev: Option<&[u8]>,
    stride: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    mv_y_q4: isize,
    mv_x_q4: isize,
    max_avg_grad: u64,
    max_single_grad: i32,
) -> bool {
    let mv_y = mv_y_q4.div_euclid(16);
    let mv_x = mv_x_q4.div_euclid(16);
    let mut sum_grad = 0u64;
    let mut max_grad = 0i32;
    let mut count = 0u64;
    let mut r = 0usize;
    while r + 2 <= h {
        let row_src = (y0 + r) * stride + x0;
        let row_src2 = (y0 + r + 1) * stride + x0;
        let (row_ref, row_ref2, ref_h) = if let Some(p) = prev {
            let rh = (p.len() / stride).max(1) as isize;
            let ry = (y0 as isize + mv_y + r as isize).clamp(0, rh - 1) as usize;
            let ry2 = (y0 as isize + mv_y + r as isize + 1).clamp(0, rh - 1) as usize;
            (Some(ry * stride), Some(ry2 * stride), rh)
        } else {
            (None, None, 0)
        };
        let _ = ref_h;
        let mut c = 0usize;
        while c + 2 <= w {
            let (v00, v01, v10) = match (prev, row_ref, row_ref2) {
                (Some(p), Some(rr), Some(rr2)) => {
                    let rx0 =
                        (x0 as isize + mv_x + c as isize).clamp(0, stride as isize - 1) as usize;
                    let rx1 = (x0 as isize + mv_x + c as isize + 1).clamp(0, stride as isize - 1)
                        as usize;
                    (
                        i32::from(src[row_src + c]) - i32::from(p[rr + rx0]),
                        i32::from(src[row_src + c + 1]) - i32::from(p[rr + rx1]),
                        i32::from(src[row_src2 + c]) - i32::from(p[rr2 + rx0]),
                    )
                }
                _ => (
                    i32::from(src[row_src + c]),
                    i32::from(src[row_src + c + 1]),
                    i32::from(src[row_src2 + c]),
                ),
            };
            let gx = (v01 - v00).abs();
            let gy = (v10 - v00).abs();
            sum_grad += (gx + gy) as u64;
            max_grad = max_grad.max(gx).max(gy);
            count += 2;
            c += 2;
        }
        r += 2;
    }
    count > 0 && sum_grad <= count * max_avg_grad && max_grad <= max_single_grad
}

#[allow(clippy::too_many_arguments)]
fn should_use_tx16(
    src: &[u8],
    prev: Option<&[u8]>,
    stride: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    mv_y_q4: isize,
    mv_x_q4: isize,
) -> bool {
    should_use_tx_thresh(src, prev, stride, x0, y0, w, h, mv_y_q4, mv_x_q4, 8, 32)
}

#[allow(clippy::too_many_arguments)]
fn should_use_tx32(
    src: &[u8],
    prev: Option<&[u8]>,
    stride: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    mv_y_q4: isize,
    mv_x_q4: isize,
) -> bool {
    should_use_tx_thresh(src, prev, stride, x0, y0, w, h, mv_y_q4, mv_x_q4, 3, 16)
}

impl<'a> TileEncoder<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        mi_cols: usize,
        mi_rows: usize,
        y_stride: usize,
        uv_stride: usize,
        y_plane: &'a [u8],
        u_plane: &'a [u8],
        v_plane: &'a [u8],
        prev: Option<(&'a [u8], &'a [u8], &'a [u8])>,
        capacity: usize,
    ) -> Self {
        let mut tile = BoolEncoder::with_capacity(capacity);
        // VP9 spec §9.2.1: init_bool() reads and asserts a leading 0 marker bit.
        tile.write_bit(false);
        let (prev_y, prev_u, prev_v, is_inter_frame) = match prev {
            Some((py, pu, pv)) => (Some(py), Some(pu), Some(pv), true),
            None => (None, None, None, false),
        };
        Self {
            tile,
            mi_cols,
            mi_rows,
            y_stride,
            uv_stride,
            y_plane,
            u_plane,
            v_plane,
            rec_y: None,
            rec_u: None,
            rec_v: None,
            q_idx: 0,
            tx_8x8: false,
            tx_16x16: false,
            tx_32x32: false,
            tx_select: false,
            tx_size_mi: Vec::new(),
            intra_modes: false,
            adaptive_split: false,
            allow_8x8_split: false,
            allow_intra_fallback: false,
            mv_sb_cache: [None; 85],
            y_mode_mi: Vec::new(),
            inter_me: false,
            subpel_me: false,
            fast_me: false,
            skip_probs: DEFAULT_SKIP_PROBS,
            coef_probs_8: None,
            coef_counts_8: None,
            coef_probs_16: None,
            coef_counts_16: None,
            coef_probs_32: None,
            coef_counts_32: None,
            coef_probs_4: None,
            coef_counts_4: None,
            record_cache: None,
            replay_cache: None,
            inter_mode_probs: crate::tables::DEFAULT_INTER_MODE_PROBS,
            mv_ctx: crate::me::NmvContext::default(),
            inter_mode_counts: [[[0u32; 2]; 3]; 7],
            mv_counts: None,
            mv_row_mi: Vec::new(),
            mv_col_mi: Vec::new(),
            mode_mi: Vec::new(),
            ref_mi: Vec::new(),
            lf_tuning: None,
            lf_base_level: 0,
            lf_level_mi: Vec::new(),
            multi_ref_active: false,
            comp_ref_mode: false,
            skip_tile_coding: false,
            single_ref_probs: DEFAULT_SINGLE_REF_PROBS,
            single_ref_counts: [[[0u32; 2]; 2]; 5],
            prev_y,
            prev_u,
            prev_v,
            golden_y: None,
            golden_u: None,
            golden_v: None,
            altref_y: None,
            altref_u: None,
            altref_v: None,
            is_inter_frame,
            above_part: vec![3u8; mi_cols],
            left_part: [3u8; 8],
            above_skip: vec![0u8; mi_cols],
            left_skip: [0u8; 8],
            above_nz_y: vec![0u8; mi_cols * 2],
            left_nz_y: [0u8; 16],
            above_nz_u: vec![0u8; mi_cols],
            left_nz_u: [0u8; 8],
            above_nz_v: vec![0u8; mi_cols],
            left_nz_v: [0u8; 8],
            y_coeffs: Vec::with_capacity(256),
            u_coeffs: Vec::with_capacity(64),
            v_coeffs: Vec::with_capacity(64),
            y_coeffs_8: Vec::new(),
            u_coeffs_8: Vec::new(),
            v_coeffs_8: Vec::new(),
            y_coeffs_16: Vec::new(),
            u_coeffs_16: Vec::new(),
            v_coeffs_16: Vec::new(),
            y_coeffs_32: Vec::new(),
            u_coeffs_32: Vec::new(),
            v_coeffs_32: Vec::new(),
            bs_mi_map: Vec::new(),
            skip_mi: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn new_lossy(
        mi_cols: usize,
        mi_rows: usize,
        y_stride: usize,
        uv_stride: usize,
        y_plane: &'a [u8],
        u_plane: &'a [u8],
        v_plane: &'a [u8],
        rec_y: &'a mut [u8],
        rec_u: &'a mut [u8],
        rec_v: &'a mut [u8],
        prev: Option<(&'a [u8], &'a [u8], &'a [u8])>,
        q_idx: u8,
        capacity: usize,
    ) -> Self {
        Self::new_lossy_cfg(
            mi_cols, mi_rows, y_stride, uv_stride, y_plane, u_plane, v_plane, rec_y, rec_u, rec_v,
            prev, q_idx, false, capacity,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_lossy_cfg(
        mi_cols: usize,
        mi_rows: usize,
        y_stride: usize,
        uv_stride: usize,
        y_plane: &'a [u8],
        u_plane: &'a [u8],
        v_plane: &'a [u8],
        rec_y: &'a mut [u8],
        rec_u: &'a mut [u8],
        rec_v: &'a mut [u8],
        prev: Option<(&'a [u8], &'a [u8], &'a [u8])>,
        q_idx: u8,
        tx_8x8: bool,
        capacity: usize,
    ) -> Self {
        let mut te = Self::new(
            mi_cols, mi_rows, y_stride, uv_stride, y_plane, u_plane, v_plane, prev, capacity,
        );
        te.rec_y = Some(rec_y);
        te.rec_u = Some(rec_u);
        te.rec_v = Some(rec_v);
        te.q_idx = q_idx;
        te.tx_8x8 = tx_8x8;
        if tx_8x8 {
            te.y_coeffs_8 = Vec::with_capacity(64);
            te.u_coeffs_8 = Vec::with_capacity(16);
            te.v_coeffs_8 = Vec::with_capacity(16);
        }
        te.bs_mi_map = vec![8u8; mi_cols * mi_rows];
        te.skip_mi = vec![false; mi_cols * mi_rows];
        te.mv_row_mi = vec![0i16; mi_cols * mi_rows];
        te.mv_col_mi = vec![0i16; mi_cols * mi_rows];
        te.mode_mi = vec![0u8; mi_cols * mi_rows];
        te
    }

    #[allow(clippy::too_many_arguments)]
    fn new_replay(
        mi_cols: usize,
        mi_rows: usize,
        y_stride: usize,
        uv_stride: usize,
        y_plane: &'a [u8],
        u_plane: &'a [u8],
        v_plane: &'a [u8],
        is_inter_frame: bool,
        q_idx: u8,
        tx_8x8: bool,
        inter_me: bool,
        skip_probs: [u8; 3],
        coef_probs_8: Option<crate::coef_probs::CoefProbs2D>,
        inter_mode_probs: [[u8; 3]; 7],
        mv_ctx: crate::me::NmvContext,
        mut cache: Pass1Cache,
        capacity: usize,
    ) -> Self {
        cache.reset_cursors();
        let mut te = Self::new(
            mi_cols, mi_rows, y_stride, uv_stride, y_plane, u_plane, v_plane, None, capacity,
        );
        te.is_inter_frame = is_inter_frame;
        te.q_idx = q_idx;
        te.tx_8x8 = tx_8x8;
        te.inter_me = inter_me;
        te.skip_probs = skip_probs;
        te.coef_probs_8 = coef_probs_8;
        te.inter_mode_probs = inter_mode_probs;
        te.mv_ctx = mv_ctx;
        if tx_8x8 {
            te.y_coeffs_8 = Vec::with_capacity(64);
            te.u_coeffs_8 = Vec::with_capacity(16);
            te.v_coeffs_8 = Vec::with_capacity(16);
        }
        te.mv_row_mi = vec![0i16; mi_cols * mi_rows];
        te.mv_col_mi = vec![0i16; mi_cols * mi_rows];
        te.mode_mi = vec![0u8; mi_cols * mi_rows];
        te.replay_cache = Some(cache);
        te
    }

    fn write_selected_tx_size(&mut self, mi_row: usize, mi_col: usize, bs_mi: usize, tx_size: u8) {
        // Match libvpx max_txsize_lookup[sb_type]: 8x8 -> 1, 16x16 -> 2, 32x32/64x64 -> 3.
        let max_tx_size: i32 = match bs_mi {
            1 => 1,
            2 => 2,
            _ => 3,
        };
        let has_above = mi_row > 0;
        let has_left = mi_col > 0;
        let mut above_ctx = if has_above {
            let idx = (mi_row - 1) * self.mi_cols + mi_col;
            if self.skip_mi[idx] {
                max_tx_size
            } else {
                i32::from(self.tx_size_mi[idx])
            }
        } else {
            max_tx_size
        };
        let mut left_ctx = if has_left {
            let idx = mi_row * self.mi_cols + mi_col - 1;
            if self.skip_mi[idx] {
                max_tx_size
            } else {
                i32::from(self.tx_size_mi[idx])
            }
        } else {
            max_tx_size
        };
        if !has_left {
            left_ctx = above_ctx;
        }
        if !has_above {
            above_ctx = left_ctx;
        }
        let ctx = usize::from((above_ctx + left_ctx) > max_tx_size);
        match max_tx_size {
            1 => {
                // Only TX_4X4 (0) or TX_8X8 (1).
                let p = crate::tables::DEFAULT_TX_PROBS_8X8[ctx];
                self.tile.write_bool(p[0], tx_size >= 1);
            }
            2 => {
                // TX_4X4 (0), TX_8X8 (1), TX_16X16 (2).
                let p = crate::tables::DEFAULT_TX_PROBS_16X16[ctx];
                self.tile.write_bool(p[0], tx_size >= 1);
                if tx_size >= 1 {
                    self.tile.write_bool(p[1], tx_size >= 2);
                }
            }
            _ => {
                // TX_4X4 (0), TX_8X8 (1), TX_16X16 (2), TX_32X32 (3).
                let p = crate::tables::DEFAULT_TX_PROBS_32X32[ctx];
                self.tile.write_bool(p[0], tx_size >= 1);
                if tx_size >= 1 {
                    self.tile.write_bool(p[1], tx_size >= 2);
                    if tx_size >= 2 {
                        self.tile.write_bool(p[2], tx_size >= 3);
                    }
                }
            }
        }
    }

    fn encode_superblock(&mut self, sb_r: usize, sb_c: usize) {
        if sb_c == 0 {
            self.left_part = [3u8; 8];
            self.left_skip = [0u8; 8];
            self.left_nz_y = [0u8; 16];
            self.left_nz_u = [0u8; 8];
            self.left_nz_v = [0u8; 8];
        }
        if self.inter_me && self.q_idx > 0 && self.is_inter_frame {
            self.mv_sb_cache = [None; 85];
        }
        self.encode_partition(sb_r * 8, sb_c * 8, 8);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn pick_mv_last_cached(
        &mut self,
        prev: &[u8],
        mi_row: usize,
        mi_col: usize,
        bs_mi: usize,
        blk_w_px: usize,
        blk_h_px: usize,
        nearest_mv: (i32, i32),
        lambda_sad: u32,
    ) -> (isize, isize, u32) {
        if blk_w_px == bs_mi * 8 && blk_h_px == bs_mi * 8 {
            let slot = mv_sb_slot(mi_row, mi_col, bs_mi);
            if let Some(c) = self.mv_sb_cache[slot] {
                if c.nearest == nearest_mv {
                    return c.result;
                }
            }
            let res = self.pick_mv_for_ref(
                prev, mi_row, mi_col, blk_w_px, blk_h_px, nearest_mv, lambda_sad,
            );
            self.mv_sb_cache[slot] = Some(CachedMv {
                nearest: nearest_mv,
                result: res,
            });
            res
        } else {
            self.pick_mv_for_ref(
                prev, mi_row, mi_col, blk_w_px, blk_h_px, nearest_mv, lambda_sad,
            )
        }
    }

    /// Recursively encodes a block partition (`bs_mi` in `{8, 4, 2, 1}` for `64, 32, 16, 8` px).
    ///
    /// Uses `PARTITION_NONE` whenever the block fits within VP9 §6.4.6's half-block boundary
    /// check (`has_rows && has_cols`), and splits recursively (`PARTITION_SPLIT`) along right
    /// and bottom edges so arbitrary dimensions (including `352x288`, `1280x720`, and `100x70`)
    /// decode bit-exact in both FFmpeg native `vp9` and `libvpx-vp9`.
    fn should_split_block(&mut self, mi_row: usize, mi_col: usize, bs_mi: usize) -> bool {
        // Blocks overhanging the frame bottom/right (e.g. 1920x1080 where mi_rows=135)
        // must split so quadrant sampling stays in-bounds and leaf TX blocks fit cleanly.
        if mi_row + bs_mi > self.mi_rows || mi_col + bs_mi > self.mi_cols {
            return true;
        }
        let half_px = (bs_mi >> 1) * 8;
        let x0 = mi_col * 8;
        let y0 = mi_row * 8;
        let stride = self.y_stride;
        if let Some(prev) = self.prev_y {
            // Inter frame RD split: compare motion-compensated cost(parent) vs
            // sum(cost(4 children)) + lambda * partition_bits.
            if self.inter_me && self.q_idx > 0 {
                let bs_px = bs_mi * 8;
                let half = bs_mi >> 1;
                let ac_q = crate::tables::AC_QLOOKUP[usize::from(self.q_idx)].max(0) as u32;
                let lambda_sad = ((ac_q * 35) / 100).max(1);
                let (_, nearest_p, _) = self.find_ref_mvs(mi_row, mi_col, bs_mi, 1);
                let (p_my, p_mx, p_sad) = self.pick_mv_last_cached(
                    prev, mi_row, mi_col, bs_mi, bs_px, bs_px, nearest_p, lambda_sad,
                );
                let p_r8 = (p_my / 2) as i32;
                let p_c8 = (p_mx / 2) as i32;
                let p_bits = if p_r8 == 0 && p_c8 == 0 {
                    1u32
                } else {
                    3 + crate::me::est_mv_diff_bits(p_r8 - nearest_p.0, p_c8 - nearest_p.1)
                };
                // PARTITION_NONE ~ 1 bit
                let parent_cost = u64::from(p_sad) + u64::from(lambda_sad) * u64::from(p_bits + 1);

                // PARTITION_SPLIT ~ 3 bits + 4 child blocks (each >= 1 bit partition flag)
                let mut split_cost = u64::from(lambda_sad) * 7;
                for qi in 0..4usize {
                    let cr = mi_row + (qi >> 1) * half;
                    let cc = mi_col + (qi & 1) * half;
                    let (_, nearest_c, _) = self.find_ref_mvs(cr, cc, half, 1);
                    let (c_my, c_mx, c_sad) = self.pick_mv_last_cached(
                        prev, cr, cc, half, half_px, half_px, nearest_c, lambda_sad,
                    );
                    let c_r8 = (c_my / 2) as i32;
                    let c_c8 = (c_mx / 2) as i32;
                    let c_bits = if c_r8 == 0 && c_c8 == 0 {
                        1u32
                    } else if (c_r8, c_c8) == (p_r8, p_c8) {
                        2u32
                    } else {
                        3 + crate::me::est_mv_diff_bits(c_r8 - nearest_c.0, c_c8 - nearest_c.1)
                    };
                    split_cost += u64::from(c_sad) + u64::from(lambda_sad) * u64::from(c_bits);
                    if split_cost >= parent_cost {
                        return false;
                    }
                }
                return split_cost < parent_cost;
            }
            // Fallback when inter_me is disabled: stride-2 zero-MV SAD heuristic.
            let mut max_q = 0u64;
            let mut min_q = u64::MAX;
            for qi in 0..4usize {
                let qx = x0 + (qi & 1) * half_px;
                let qy = y0 + (qi >> 1) * half_px;
                let mut sad = 0u64;
                let mut r = 0usize;
                while r < half_px {
                    let row = (qy + r) * stride + qx;
                    let mut c = 0usize;
                    while c < half_px {
                        sad += (i32::from(self.y_plane[row + c]) - i32::from(prev[row + c]))
                            .unsigned_abs() as u64;
                        c += 2;
                    }
                    r += 2;
                }
                max_q = max_q.max(sad);
                min_q = min_q.min(sad);
            }
            let samples = ((half_px / 2) * (half_px / 2)) as u64;
            let thresh = samples * 3;
            let high_thresh = samples * 10;
            // Split if some quadrants are static while others changed, or localized high motion.
            (max_q >= thresh && (min_q == 0 || min_q * 4 < max_q))
                || (max_q >= high_thresh && max_q > min_q * 2)
        } else {
            // Keyframe: split if quadrants have noticeably different mean luma or texture.
            let samples = ((half_px / 2) * (half_px / 2)) as u64;
            if samples == 0 {
                return false;
            }
            let mut means = [0i64; 4];
            let mut mads = [0u64; 4];
            for qi in 0..4usize {
                let qx = x0 + (qi & 1) * half_px;
                let qy = y0 + (qi >> 1) * half_px;
                let mut sum = 0u64;
                let mut r = 0usize;
                while r < half_px {
                    let row = (qy + r) * stride + qx;
                    let mut c = 0usize;
                    while c < half_px {
                        sum += u64::from(self.y_plane[row + c]);
                        c += 2;
                    }
                    r += 2;
                }
                let mean = (sum / samples) as i64;
                means[qi] = mean;
                let mut mad = 0u64;
                let mut r = 0usize;
                while r < half_px {
                    let row = (qy + r) * stride + qx;
                    let mut c = 0usize;
                    while c < half_px {
                        mad += (i64::from(self.y_plane[row + c]) - mean).unsigned_abs();
                        c += 2;
                    }
                    r += 2;
                }
                mads[qi] = mad / samples;
            }
            let min_mean = *means.iter().min().unwrap_or(&0);
            let max_mean = *means.iter().max().unwrap_or(&0);
            let min_mad = *mads.iter().min().unwrap_or(&0);
            let max_mad = *mads.iter().max().unwrap_or(&0);
            (max_mean - min_mean) >= 20 || (max_mad >= 14 && min_mad * 3 < max_mad)
        }
    }

    fn encode_partition(&mut self, mi_row: usize, mi_col: usize, bs_mi: usize) {
        if mi_row >= self.mi_rows || mi_col >= self.mi_cols {
            return;
        }
        let bsl = bs_mi.trailing_zeros() as usize;
        let r_in_sb = mi_row % 8;
        let a_split = usize::from(mi_row > 0 && (self.above_part[mi_col] as usize) < bsl);
        let l_split = usize::from(mi_col > 0 && (self.left_part[r_in_sb] as usize) < bsl);
        let p_ctx = bsl * 4 + (l_split << 1) + a_split;
        let probs = if self.is_inter_frame {
            &DEFAULT_PARTITION_PROBS[p_ctx]
        } else {
            &KF_PARTITION_PROBS[p_ctx]
        };

        let half = bs_mi >> 1;
        let has_rows = mi_row + half < self.mi_rows;
        let has_cols = mi_col + half < self.mi_cols;

        if bs_mi == 1 || (has_rows && has_cols) {
            let overhangs = mi_row + bs_mi > self.mi_rows || mi_col + bs_mi > self.mi_cols;
            let can_adaptive_split = bs_mi >= 4 || (bs_mi == 2 && self.allow_8x8_split);
            let do_split = if has_rows
                && has_cols
                && can_adaptive_split
                && self.adaptive_split
                && self.q_idx > 0
            {
                if let Some(cache) = self.replay_cache.as_mut() {
                    let s = cache.splits[cache.split_idx];
                    cache.split_idx += 1;
                    s
                } else {
                    let s = self.should_split_block(mi_row, mi_col, bs_mi);
                    if let Some(cache) = self.record_cache.as_mut() {
                        cache.splits.push(s);
                    }
                    s
                }
            } else {
                has_rows && has_cols && bs_mi >= 2 && overhangs && self.q_idx > 0
            };
            if do_split {
                // PARTITION_SPLIT = (1, 1, 1)
                self.tile.write_bool(probs[0], true);
                self.tile.write_bool(probs[1], true);
                self.tile.write_bool(probs[2], true);
                self.encode_partition(mi_row, mi_col, half);
                self.encode_partition(mi_row, mi_col + half, half);
                self.encode_partition(mi_row + half, mi_col, half);
                self.encode_partition(mi_row + half, mi_col + half, half);
            } else {
                self.tile.write_bool(probs[0], false);
                self.encode_block(mi_row, mi_col, bs_mi, bsl as u8);
            }
            return;
        }

        // Edge block requires splitting (VP9 spec §6.4.6).
        if !has_rows && has_cols {
            self.tile.write_bool(probs[1], true);
        } else if has_rows && !has_cols {
            self.tile.write_bool(probs[2], true);
        }
        // When !has_rows && !has_cols, PARTITION_SPLIT is implicit (no bit coded).

        self.encode_partition(mi_row, mi_col, half);
        self.encode_partition(mi_row, mi_col + half, half);
        self.encode_partition(mi_row + half, mi_col, half);
        self.encode_partition(mi_row + half, mi_col + half, half);
    }

    /// Exact libvpx `find_mv_refs_idx()` helper shared by inter-mode RD selection
    /// and entropy coding so both always agree on `(mode_ctx, nearest_mv, near_mv)`.
    fn find_ref_mvs(
        &self,
        mi_row: usize,
        mi_col: usize,
        bs_mi: usize,
        chosen_ref: u8,
    ) -> (usize, (i32, i32), (i32, i32)) {
        const MV_REF_64X64: [(isize, isize); 8] = [
            (-1, 3),
            (3, -1),
            (-1, 4),
            (4, -1),
            (-1, -1),
            (-1, 0),
            (0, -1),
            (-1, 6),
        ];
        const MV_REF_32X32: [(isize, isize); 8] = [
            (-1, 1),
            (1, -1),
            (-1, 2),
            (2, -1),
            (-1, -1),
            (-3, 0),
            (0, -3),
            (-3, -3),
        ];
        const MV_REF_16X16: [(isize, isize); 8] = [
            (-1, 0),
            (0, -1),
            (-1, 1),
            (1, -1),
            (-1, -1),
            (-3, 0),
            (0, -3),
            (-3, -3),
        ];
        const MV_REF_8X8: [(isize, isize); 8] = [
            (-1, 0),
            (0, -1),
            (-1, -1),
            (-2, 0),
            (0, -2),
            (-2, -1),
            (-1, -2),
            (-2, -2),
        ];
        const COUNTER_TO_CTX: [usize; 19] =
            [2, 3, 4, 1, 3, 9, 0, 9, 9, 5, 5, 9, 5, 9, 9, 9, 9, 9, 6];
        const MODE_2_COUNTER: [usize; 4] = [3, 0, 0, 1];
        let mv_ref_search = match bs_mi {
            8 => &MV_REF_64X64,
            4 => &MV_REF_32X32,
            2 => &MV_REF_16X16,
            _ => &MV_REF_8X8,
        };
        let mut context_counter = 0usize;
        let mut mv_list = [(0i32, 0i32); 2];
        let mut refmv_count = 0usize;
        let mut done = false;
        let mut different_ref_found = false;
        for (i, &(dr, dc)) in mv_ref_search.iter().enumerate() {
            let nr = mi_row as isize + dr;
            let nc = mi_col as isize + dc;
            if nr >= 0 && nc >= 0 && (nr as usize) < self.mi_rows && (nc as usize) < self.mi_cols {
                let idx = (nr as usize) * self.mi_cols + (nc as usize);
                let cand = if !self.mv_row_mi.is_empty() {
                    (
                        i32::from(self.mv_row_mi[idx]),
                        i32::from(self.mv_col_mi[idx]),
                    )
                } else {
                    (0, 0)
                };
                let cand_ref = if !self.ref_mi.is_empty() {
                    self.ref_mi[idx]
                } else {
                    1
                };
                if i < 2 {
                    if cand_ref == 0 {
                        context_counter += 9;
                    } else {
                        let cand_mode = if !self.mode_mi.is_empty() {
                            usize::from(self.mode_mi[idx]).min(3)
                        } else if cand != (0, 0) {
                            3
                        } else {
                            0
                        };
                        context_counter += MODE_2_COUNTER[cand_mode];
                    }
                }
                if cand_ref != 0 {
                    different_ref_found = true;
                }
                if !done && cand_ref == chosen_ref && cand_ref != 0 {
                    if refmv_count == 0 {
                        mv_list[0] = cand;
                        refmv_count = 1;
                    } else if cand != mv_list[0] {
                        mv_list[1] = cand;
                        done = true;
                    }
                }
            }
        }
        if !done && different_ref_found && self.multi_ref_active {
            for &(dr, dc) in mv_ref_search.iter() {
                let nr = mi_row as isize + dr;
                let nc = mi_col as isize + dc;
                if nr >= 0
                    && nc >= 0
                    && (nr as usize) < self.mi_rows
                    && (nc as usize) < self.mi_cols
                {
                    let idx = (nr as usize) * self.mi_cols + (nc as usize);
                    let cand_ref = if !self.ref_mi.is_empty() {
                        self.ref_mi[idx]
                    } else {
                        1
                    };
                    if cand_ref != chosen_ref && cand_ref != 0 {
                        let cand = (
                            i32::from(self.mv_row_mi[idx]),
                            i32::from(self.mv_col_mi[idx]),
                        );
                        if refmv_count == 0 {
                            mv_list[0] = cand;
                            refmv_count = 1;
                        } else if cand != mv_list[0] {
                            mv_list[1] = cand;
                            break;
                        }
                    }
                }
            }
        }
        let mode_ctx = COUNTER_TO_CTX[context_counter];
        let mv_border = 16 << 3;
        let min_r = -(mi_row as i32 * 64) - mv_border;
        let max_r = (self.mi_rows as i32 - (mi_row + bs_mi) as i32) * 64 + mv_border;
        let min_c = -(mi_col as i32 * 64) - mv_border;
        let max_c = (self.mi_cols as i32 - (mi_col + bs_mi) as i32) * 64 + mv_border;
        let lower_hp = |v: i32| {
            if (v & 1) != 0 {
                v + if v > 0 { -1 } else { 1 }
            } else {
                v
            }
        };
        let nearest_mv = (
            lower_hp(mv_list[0].0.clamp(min_r, max_r)),
            lower_hp(mv_list[0].1.clamp(min_c, max_c)),
        );
        let near_mv = (
            lower_hp(mv_list[1].0.clamp(min_r, max_r)),
            lower_hp(mv_list[1].1.clamp(min_c, max_c)),
        );
        (mode_ctx, nearest_mv, near_mv)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_mv_sad_e8(
        &self,
        ref_y: &[u8],
        mi_row: usize,
        mi_col: usize,
        blk_w_px: usize,
        blk_h_px: usize,
        mv_r8: i32,
        mv_c8: i32,
    ) -> u32 {
        let x0 = mi_col * 8;
        let y0 = mi_row * 8;
        let ref_w = self.mi_cols * 8;
        let ref_h = self.mi_rows * 8;
        if mv_r8 & 7 == 0 && mv_c8 & 7 == 0 {
            let fy = (mv_r8 >> 3) as isize;
            let fx = (mv_c8 >> 3) as isize;
            let mut sad = 0u32;
            for r in 0..blk_h_px {
                let yy = (y0 as isize + r as isize + fy).clamp(0, ref_h as isize - 1) as usize;
                let o_row = &self.y_plane[(y0 + r) * self.y_stride + x0..][..blk_w_px];
                let r_base = yy * self.y_stride;
                for (c, &a) in o_row.iter().enumerate() {
                    let xx = (x0 as isize + c as isize + fx).clamp(0, ref_w as isize - 1) as usize;
                    sad += u32::from(a.abs_diff(ref_y[r_base + xx]));
                }
            }
            return sad;
        }
        let mut pred = [0u8; 64 * 64];
        let p_slice = &mut pred[..blk_w_px * blk_h_px];
        crate::me::inter_predict_block(
            ref_y,
            self.y_stride,
            ref_w,
            ref_h,
            x0,
            y0,
            blk_w_px,
            blk_h_px,
            (mv_r8 * 2) as isize,
            (mv_c8 * 2) as isize,
            p_slice,
            blk_w_px,
        );
        let mut sad = 0u32;
        for r in 0..blk_h_px {
            let o_row = &self.y_plane[(y0 + r) * self.y_stride + x0..][..blk_w_px];
            let p_row = &p_slice[r * blk_w_px..][..blk_w_px];
            for (&a, &b) in o_row.iter().zip(p_row.iter()) {
                sad += u32::from(a.abs_diff(b));
            }
        }
        sad
    }

    #[allow(clippy::too_many_arguments)]
    fn pick_mv_for_ref(
        &self,
        ref_y: &[u8],
        mi_row: usize,
        mi_col: usize,
        blk_w_px: usize,
        blk_h_px: usize,
        nearest_mv_e8: (i32, i32),
        lambda_sad: u32,
    ) -> (isize, isize, u32) {
        let seed_px = (
            (nearest_mv_e8.0 / 8) as isize,
            (nearest_mv_e8.1 / 8) as isize,
        );
        let ((dy, dx), best_sad, zero_sad) = crate::me::diamond_search_even_pel_seeded(
            self.y_plane,
            ref_y,
            self.y_stride,
            self.mi_cols * 8,
            self.mi_rows * 8,
            mi_col * 8,
            mi_row * 8,
            blk_w_px,
            blk_h_px,
            32,
            self.fast_me,
            seed_px,
        );
        if zero_sad == 0 {
            return (0, 0, 0);
        }
        if self.subpel_me && best_sad > 0 {
            let (mv8, sad8) = crate::me::refine_subpel_8tap_rd(
                self.y_plane,
                ref_y,
                self.y_stride,
                self.mi_cols * 8,
                self.mi_rows * 8,
                mi_col * 8,
                mi_row * 8,
                blk_w_px,
                blk_h_px,
                dy,
                dx,
                nearest_mv_e8,
                lambda_sad,
            );
            let mv8 = (((mv8.0 + 1) >> 1) << 1, ((mv8.1 + 1) >> 1) << 1);
            // Unified RD gate against ZEROMV using the exact same SAD + lambda * mv_bits cost.
            let sub_cost = sad8.saturating_add(lambda_sad.saturating_mul(
                3 + crate::me::est_mv_diff_bits(
                    mv8.0 as i32 - nearest_mv_e8.0,
                    mv8.1 as i32 - nearest_mv_e8.1,
                ),
            ));
            let zero_cost = zero_sad.saturating_add(lambda_sad);
            let int_cost = if dy != 0 || dx != 0 {
                best_sad.saturating_add(lambda_sad.saturating_mul(
                    3 + crate::me::est_mv_diff_bits(
                        (dy * 8) as i32 - nearest_mv_e8.0,
                        (dx * 8) as i32 - nearest_mv_e8.1,
                    ),
                ))
            } else {
                zero_cost
            };
            if sub_cost <= int_cost && sub_cost < zero_cost {
                (mv8.0 * 2, mv8.1 * 2, sad8)
            } else if (dy != 0 || dx != 0) && int_cost < zero_cost {
                (dy * 16, dx * 16, best_sad)
            } else {
                (0, 0, zero_sad)
            }
        } else if (dy != 0 || dx != 0) && best_sad.saturating_add(128) < zero_sad * 7 / 8 {
            (dy * 16, dx * 16, best_sad)
        } else {
            (0, 0, zero_sad)
        }
    }

    #[allow(clippy::type_complexity)]
    fn ref_planes(&self, ref_id: u8) -> (Option<&'a [u8]>, Option<&'a [u8]>, Option<&'a [u8]>) {
        match ref_id {
            2 => {
                debug_assert!(self.golden_y.is_some(), "GOLDEN_FRAME plane missing");
                if self.golden_y.is_some() {
                    (self.golden_y, self.golden_u, self.golden_v)
                } else {
                    (self.prev_y, self.prev_u, self.prev_v)
                }
            }
            3 => {
                debug_assert!(self.altref_y.is_some(), "ALTREF_FRAME plane missing");
                if self.altref_y.is_some() {
                    (self.altref_y, self.altref_u, self.altref_v)
                } else {
                    (self.prev_y, self.prev_u, self.prev_v)
                }
            }
            _ => (self.prev_y, self.prev_u, self.prev_v),
        }
    }

    fn encode_block(&mut self, mi_row: usize, mi_col: usize, bs_mi: usize, bsl: u8) {
        let r_in_sb = mi_row % 8;
        let end_col = (mi_col + bs_mi).min(self.mi_cols);
        let end_r_in_sb = (r_in_sb + bs_mi).min(8);
        self.above_part[mi_col..end_col].fill(bsl);
        self.left_part[r_in_sb..end_r_in_sb].fill(bsl);

        let y_blocks_w = (bs_mi * 2).min((self.mi_cols - mi_col) * 2);
        let y_blocks_h = (bs_mi * 2).min((self.mi_rows - mi_row) * 2);
        let uv_blocks_w = bs_mi.min(self.mi_cols - mi_col);
        let uv_blocks_h = bs_mi.min(self.mi_rows - mi_row);

        let (
            mv_y_q4,
            mv_x_q4,
            chosen_ref,
            nz_y,
            nz_u,
            nz_v,
            is_inter_flag,
            use_y_32,
            use_uv_32,
            use_y_16,
            use_uv_16,
            use_y_8,
            use_uv_8,
            y_mode,
            uv_mode,
        ) = if let Some(cache) = self.replay_cache.as_mut() {
            let blk_i = cache.blk_idx;
            let (my, mx, ny, nu, nv, tx_code) = cache.blocks[blk_i];
            let ref_id = cache.ref_ids.get(blk_i).copied().unwrap_or(1);
            let (ym, uvm) = if blk_i < cache.modes.len() {
                cache.modes[blk_i]
            } else {
                (crate::intra::INTRA_DC, crate::intra::INTRA_DC)
            };
            cache.blk_idx += 1;
            let use_y_32 = tx_code == 3 && self.q_idx > 0 && bs_mi >= 4;
            let use_uv_32 = use_y_32 && bs_mi >= 8;
            let use_y_16 = !use_y_32 && tx_code == 2 && self.q_idx > 0 && bs_mi >= 2;
            let use_uv_16 = !use_uv_32 && (use_y_32 || use_y_16) && bs_mi >= 4;
            let use_y_8 = !use_y_32
                && !use_y_16
                && (self.tx_8x8 || self.tx_16x16 || self.tx_32x32 || self.tx_select)
                && self.q_idx > 0;
            let use_uv_8 = !use_uv_32
                && !use_uv_16
                && (self.tx_8x8 || self.tx_16x16 || self.tx_32x32 || self.tx_select)
                && self.q_idx > 0
                && bs_mi >= 2;
            if ny || nu || nv {
                if use_y_32 {
                    let n = (y_blocks_w / 8) * (y_blocks_h / 8);
                    self.y_coeffs_32.clear();
                    self.y_coeffs_32
                        .extend_from_slice(&cache.y_32[cache.y32_idx..cache.y32_idx + n]);
                    cache.y32_idx += n;
                } else if use_y_16 {
                    let n = (y_blocks_w / 4) * (y_blocks_h / 4);
                    self.y_coeffs_16.clear();
                    self.y_coeffs_16
                        .extend_from_slice(&cache.y_16[cache.y16_idx..cache.y16_idx + n]);
                    cache.y16_idx += n;
                } else if use_y_8 {
                    let n = (y_blocks_w / 2) * (y_blocks_h / 2);
                    self.y_coeffs_8.clear();
                    self.y_coeffs_8
                        .extend_from_slice(&cache.y_8[cache.y8_idx..cache.y8_idx + n]);
                    cache.y8_idx += n;
                } else {
                    let n = y_blocks_w * y_blocks_h;
                    self.y_coeffs.clear();
                    self.y_coeffs
                        .extend_from_slice(&cache.y_4[cache.y4_idx..cache.y4_idx + n]);
                    cache.y4_idx += n;
                }
                if use_uv_32 {
                    let n = (uv_blocks_w / 8) * (uv_blocks_h / 8);
                    self.u_coeffs_32.clear();
                    self.u_coeffs_32
                        .extend_from_slice(&cache.u_32[cache.u32_idx..cache.u32_idx + n]);
                    cache.u32_idx += n;
                    self.v_coeffs_32.clear();
                    self.v_coeffs_32
                        .extend_from_slice(&cache.v_32[cache.v32_idx..cache.v32_idx + n]);
                    cache.v32_idx += n;
                } else if use_uv_16 {
                    let n = (uv_blocks_w / 4) * (uv_blocks_h / 4);
                    self.u_coeffs_16.clear();
                    self.u_coeffs_16
                        .extend_from_slice(&cache.u_16[cache.u16_idx..cache.u16_idx + n]);
                    cache.u16_idx += n;
                    self.v_coeffs_16.clear();
                    self.v_coeffs_16
                        .extend_from_slice(&cache.v_16[cache.v16_idx..cache.v16_idx + n]);
                    cache.v16_idx += n;
                } else if use_uv_8 {
                    let n = (uv_blocks_w / 2) * (uv_blocks_h / 2);
                    self.u_coeffs_8.clear();
                    self.u_coeffs_8
                        .extend_from_slice(&cache.u_8[cache.u8_idx..cache.u8_idx + n]);
                    cache.u8_idx += n;
                    self.v_coeffs_8.clear();
                    self.v_coeffs_8
                        .extend_from_slice(&cache.v_8[cache.v8_idx..cache.v8_idx + n]);
                    cache.v8_idx += n;
                } else {
                    let n = uv_blocks_w * uv_blocks_h;
                    self.u_coeffs.clear();
                    self.u_coeffs
                        .extend_from_slice(&cache.u_4[cache.u4_idx..cache.u4_idx + n]);
                    cache.u4_idx += n;
                    self.v_coeffs.clear();
                    self.v_coeffs
                        .extend_from_slice(&cache.v_4[cache.v4_idx..cache.v4_idx + n]);
                    cache.v4_idx += n;
                }
            }
            (
                my,
                mx,
                ref_id,
                ny,
                nu,
                nv,
                usize::from(self.is_inter_frame && ref_id != 0),
                use_y_32,
                use_uv_32,
                use_y_16,
                use_uv_16,
                use_y_8,
                use_uv_8,
                ym,
                uvm,
            )
        } else {
            let (mv_y_q4, mv_x_q4, chosen_ref) = if let Some(py) = self.prev_y {
                let blk_w_px = y_blocks_w * 4;
                let blk_h_px = y_blocks_h * 4;
                let do_me = self.inter_me && self.q_idx > 0;
                let ac_q = crate::tables::AC_QLOOKUP[usize::from(self.q_idx)].max(0) as u32;
                let lambda_sad = ((ac_q * 35) / 100).max(1);
                let (mut best_my, mut best_mx, mut best_sad) = if do_me {
                    let (_, nearest_last, _) = self.find_ref_mvs(mi_row, mi_col, bs_mi, 1);
                    self.pick_mv_last_cached(
                        py,
                        mi_row,
                        mi_col,
                        bs_mi,
                        blk_w_px,
                        blk_h_px,
                        nearest_last,
                        lambda_sad,
                    )
                } else if self.multi_ref_active {
                    let zs = crate::me::sad_block(
                        self.y_plane,
                        py,
                        self.y_stride,
                        mi_col * 8,
                        mi_row * 8,
                        0,
                        0,
                        blk_w_px,
                        blk_h_px,
                    );
                    (0, 0, zs)
                } else {
                    (0, 0, 0)
                };
                let last_sad = best_sad;
                let mut best_ref = 1u8;
                if self.multi_ref_active {
                    for (cand_ref, ref_opt, bias) in
                        [(2u8, self.golden_y, 16u32), (3u8, self.altref_y, 32u32)]
                    {
                        if let Some(ry_ref) = ref_opt {
                            let z_sad = crate::me::sad_block(
                                self.y_plane,
                                ry_ref,
                                self.y_stride,
                                mi_col * 8,
                                mi_row * 8,
                                0,
                                0,
                                blk_w_px,
                                blk_h_px,
                            );
                            if z_sad.saturating_add(bias) < best_sad {
                                best_sad = z_sad;
                                best_my = 0;
                                best_mx = 0;
                                best_ref = cand_ref;
                            }
                            if do_me && z_sad <= last_sad.saturating_mul(3) / 2 + 512 {
                                let (_, nearest_cand, _) =
                                    self.find_ref_mvs(mi_row, mi_col, bs_mi, cand_ref);
                                let (cy, cx, csad) = self.pick_mv_for_ref(
                                    ry_ref,
                                    mi_row,
                                    mi_col,
                                    blk_w_px,
                                    blk_h_px,
                                    nearest_cand,
                                    lambda_sad,
                                );
                                if csad.saturating_add(bias) < best_sad {
                                    best_sad = csad;
                                    best_my = cy;
                                    best_mx = cx;
                                    best_ref = cand_ref;
                                }
                            }
                        }
                    }
                }
                if do_me {
                    if let Some(sel_py) = self.ref_planes(best_ref).0 {
                        let (_mode_ctx, nearest_mv, near_mv) =
                            self.find_ref_mvs(mi_row, mi_col, bs_mi, best_ref);
                        let new_r8 = (best_my / 2) as i32;
                        let new_c8 = (best_mx / 2) as i32;
                        let new_bits = if new_r8 == 0 && new_c8 == 0 {
                            1u32
                        } else if (new_r8, new_c8) == nearest_mv {
                            2u32
                        } else if (new_r8, new_c8) == near_mv {
                            3u32
                        } else {
                            3 + crate::me::est_mv_diff_bits(
                                new_r8 - nearest_mv.0,
                                new_c8 - nearest_mv.1,
                            )
                        };
                        let mut best_cost =
                            best_sad.saturating_add(lambda_sad.saturating_mul(new_bits));
                        // Check ZEROMV (1 bit)
                        if new_r8 != 0 || new_c8 != 0 {
                            let zs = self
                                .eval_mv_sad_e8(sel_py, mi_row, mi_col, blk_w_px, blk_h_px, 0, 0);
                            let z_cost = zs.saturating_add(lambda_sad);
                            if z_cost < best_cost {
                                best_cost = z_cost;
                                best_my = 0;
                                best_mx = 0;
                            }
                        }
                        // Check NEARESTMV (2 bits)
                        if nearest_mv != (0, 0) && nearest_mv != (new_r8, new_c8) {
                            let ns = self.eval_mv_sad_e8(
                                sel_py,
                                mi_row,
                                mi_col,
                                blk_w_px,
                                blk_h_px,
                                nearest_mv.0,
                                nearest_mv.1,
                            );
                            let n_cost = ns.saturating_add(lambda_sad.saturating_mul(2));
                            if n_cost < best_cost {
                                best_cost = n_cost;
                                best_my = (nearest_mv.0 * 2) as isize;
                                best_mx = (nearest_mv.1 * 2) as isize;
                            }
                        }
                        // Check NEARMV (3 bits)
                        if near_mv != (0, 0) && near_mv != nearest_mv && near_mv != (new_r8, new_c8)
                        {
                            let ms = self.eval_mv_sad_e8(
                                sel_py, mi_row, mi_col, blk_w_px, blk_h_px, near_mv.0, near_mv.1,
                            );
                            let m_cost = ms.saturating_add(lambda_sad.saturating_mul(3));
                            if m_cost < best_cost {
                                best_my = (near_mv.0 * 2) as isize;
                                best_mx = (near_mv.1 * 2) as isize;
                            }
                        }
                    }
                }
                let mut chosen_r = best_ref;
                if self.allow_intra_fallback && do_me && !self.comp_ref_mode {
                    if let Some(ry) = self.rec_y.as_deref() {
                        let x0 = mi_col * 8;
                        let y0 = mi_row * 8;
                        let dc = crate::intra::dc_pred_n(ry, self.y_stride, x0, y0, blk_w_px);
                        let mut intra_sad = 0u32;
                        for r in 0..blk_h_px {
                            let row = (y0 + r) * self.y_stride + x0;
                            for c in 0..blk_w_px {
                                intra_sad += u32::from(self.y_plane[row + c].abs_diff(dc));
                            }
                        }
                        if let Some(sel_py) = self.ref_planes(best_ref).0 {
                            let cur_r8 = (best_my / 2) as i32;
                            let cur_c8 = (best_mx / 2) as i32;
                            let inter_sad = self.eval_mv_sad_e8(
                                sel_py, mi_row, mi_col, blk_w_px, blk_h_px, cur_r8, cur_c8,
                            );
                            let (_, nearest_mv, near_mv) =
                                self.find_ref_mvs(mi_row, mi_col, bs_mi, best_ref);
                            let mode_bits = if cur_r8 == 0 && cur_c8 == 0 {
                                1u32
                            } else if (cur_r8, cur_c8) == nearest_mv {
                                2u32
                            } else if (cur_r8, cur_c8) == near_mv {
                                3u32
                            } else {
                                3 + crate::me::est_mv_diff_bits(
                                    cur_r8 - nearest_mv.0,
                                    cur_c8 - nearest_mv.1,
                                )
                            };
                            let intra_cost = intra_sad.saturating_add(lambda_sad.saturating_mul(6));
                            let inter_cost =
                                inter_sad.saturating_add(lambda_sad.saturating_mul(mode_bits + 1));
                            if intra_cost < inter_cost {
                                chosen_r = 0;
                                best_my = 0;
                                best_mx = 0;
                            }
                        }
                    }
                }
                (best_my, best_mx, chosen_r)
            } else {
                (0, 0, 1u8)
            };
            let (sel_py, sel_pu, sel_pv) = if chosen_ref == 0 {
                (None, None, None)
            } else {
                self.ref_planes(chosen_ref)
            };
            let use_y_32 = if self.tx_select && self.q_idx > 0 && bs_mi >= 4 {
                self.tx_32x32
                    && should_use_tx32(
                        self.y_plane,
                        sel_py,
                        self.y_stride,
                        mi_col * 8,
                        mi_row * 8,
                        y_blocks_w * 4,
                        y_blocks_h * 4,
                        mv_y_q4,
                        mv_x_q4,
                    )
            } else {
                self.tx_32x32 && self.q_idx > 0 && bs_mi >= 4
            };
            let use_uv_32 = use_y_32 && bs_mi >= 8;
            let use_y_16 = if use_y_32 {
                false
            } else if self.tx_select && self.q_idx > 0 && bs_mi >= 2 {
                should_use_tx16(
                    self.y_plane,
                    sel_py,
                    self.y_stride,
                    mi_col * 8,
                    mi_row * 8,
                    y_blocks_w * 4,
                    y_blocks_h * 4,
                    mv_y_q4,
                    mv_x_q4,
                )
            } else {
                (self.tx_16x16 || self.tx_32x32) && self.q_idx > 0 && bs_mi >= 2
            };
            let use_uv_16 = !use_uv_32 && (use_y_32 || use_y_16) && bs_mi >= 4;
            let use_y_8 = !use_y_32
                && !use_y_16
                && (self.tx_8x8 || self.tx_16x16 || self.tx_32x32 || self.tx_select)
                && self.q_idx > 0;
            let use_uv_8 = !use_uv_32
                && !use_uv_16
                && (self.tx_8x8 || self.tx_16x16 || self.tx_32x32 || self.tx_select)
                && self.q_idx > 0
                && bs_mi >= 2;
            let (ny, nu, nv, flag, ym, uvm) = if self.q_idx > 0 {
                let ry = self.rec_y.as_deref_mut().expect("lossy rec_y");
                let ru = self.rec_u.as_deref_mut().expect("lossy rec_u");
                let rv = self.rec_v.as_deref_mut().expect("lossy rec_v");
                let (py, pu, pv, flag) =
                    if let (Some(py), Some(pu), Some(pv)) = (sel_py, sel_pu, sel_pv) {
                        (Some(py), Some(pu), Some(pv), 1usize)
                    } else {
                        (None, None, None, 0usize)
                    };
                let (ym, uvm) = if flag == 0 && self.intra_modes {
                    let ym = if !use_y_16 && !use_y_32 {
                        crate::intra::pick_best_intra_mode(
                            self.y_plane,
                            ry,
                            self.y_stride,
                            mi_col * 8,
                            mi_row * 8,
                            y_blocks_w * 4,
                            y_blocks_h * 4,
                        )
                    } else {
                        crate::intra::INTRA_DC
                    };
                    let uvm = crate::intra::pick_best_intra_mode(
                        self.u_plane,
                        ru,
                        self.uv_stride,
                        mi_col * 4,
                        mi_row * 4,
                        uv_blocks_w * 4,
                        uv_blocks_h * 4,
                    );
                    (ym, uvm)
                } else {
                    (crate::intra::INTRA_DC, crate::intra::INTRA_DC)
                };
                let ny = if use_y_32 {
                    crate::tx32::compute_sb_lossy_coeffs_32x32_mode(
                        self.y_plane,
                        ry,
                        py,
                        self.y_stride,
                        self.mi_rows * 8,
                        mi_col * 8,
                        mi_row * 8,
                        y_blocks_w / 8,
                        y_blocks_h / 8,
                        self.q_idx,
                        mv_y_q4,
                        mv_x_q4,
                        ym,
                        &mut self.y_coeffs_32,
                    )
                } else if use_y_16 {
                    crate::tx16::compute_sb_lossy_coeffs_16x16_mode(
                        self.y_plane,
                        ry,
                        py,
                        self.y_stride,
                        self.mi_rows * 8,
                        mi_col * 8,
                        mi_row * 8,
                        y_blocks_w / 4,
                        y_blocks_h / 4,
                        self.q_idx,
                        mv_y_q4,
                        mv_x_q4,
                        ym,
                        &mut self.y_coeffs_16,
                    )
                } else if use_y_8 {
                    compute_sb_lossy_coeffs_8x8_mode(
                        self.y_plane,
                        ry,
                        py,
                        self.y_stride,
                        self.mi_rows * 8,
                        mi_col * 8,
                        mi_row * 8,
                        y_blocks_w / 2,
                        y_blocks_h / 2,
                        self.q_idx,
                        mv_y_q4,
                        mv_x_q4,
                        ym,
                        true,
                        &mut self.y_coeffs_8,
                    )
                } else {
                    compute_sb_lossy_coeffs_mode(
                        self.y_plane,
                        ry,
                        py,
                        self.y_stride,
                        self.mi_rows * 8,
                        mi_col * 8,
                        mi_row * 8,
                        y_blocks_w,
                        y_blocks_h,
                        self.q_idx,
                        mv_y_q4,
                        mv_x_q4,
                        ym,
                        &mut self.y_coeffs,
                    )
                };
                // 4:2:0 chroma Q4 MV = luma 1/8-pel MV numerically = luma Q4 / 2
                // (libvpx: chroma mv_q4 = luma_mv_1_8pel * 2; chroma pixels are
                // half-size so displacement is automatically halved).
                let (mv_cy_q4, mv_cx_q4) = (mv_y_q4.div_euclid(2), mv_x_q4.div_euclid(2));
                let (nu, nv) = if use_uv_32 {
                    (
                        crate::tx32::compute_sb_lossy_coeffs_32x32_mode(
                            self.u_plane,
                            ru,
                            pu,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 8,
                            uv_blocks_h / 8,
                            self.q_idx,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            &mut self.u_coeffs_32,
                        ),
                        crate::tx32::compute_sb_lossy_coeffs_32x32_mode(
                            self.v_plane,
                            rv,
                            pv,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 8,
                            uv_blocks_h / 8,
                            self.q_idx,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            &mut self.v_coeffs_32,
                        ),
                    )
                } else if use_uv_16 {
                    (
                        crate::tx16::compute_sb_lossy_coeffs_16x16_mode(
                            self.u_plane,
                            ru,
                            pu,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 4,
                            uv_blocks_h / 4,
                            self.q_idx,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            &mut self.u_coeffs_16,
                        ),
                        crate::tx16::compute_sb_lossy_coeffs_16x16_mode(
                            self.v_plane,
                            rv,
                            pv,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 4,
                            uv_blocks_h / 4,
                            self.q_idx,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            &mut self.v_coeffs_16,
                        ),
                    )
                } else if use_uv_8 {
                    (
                        compute_sb_lossy_coeffs_8x8_mode(
                            self.u_plane,
                            ru,
                            pu,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 2,
                            uv_blocks_h / 2,
                            self.q_idx,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            false,
                            &mut self.u_coeffs_8,
                        ),
                        compute_sb_lossy_coeffs_8x8_mode(
                            self.v_plane,
                            rv,
                            pv,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 2,
                            uv_blocks_h / 2,
                            self.q_idx,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            false,
                            &mut self.v_coeffs_8,
                        ),
                    )
                } else {
                    (
                        compute_sb_lossy_coeffs_mode(
                            self.u_plane,
                            ru,
                            pu,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w,
                            uv_blocks_h,
                            self.q_idx,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            &mut self.u_coeffs,
                        ),
                        compute_sb_lossy_coeffs_mode(
                            self.v_plane,
                            rv,
                            pv,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w,
                            uv_blocks_h,
                            self.q_idx,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            &mut self.v_coeffs,
                        ),
                    )
                };
                (ny, nu, nv, flag, ym, uvm)
            } else if let (Some(py), Some(pu), Some(pv)) = (self.prev_y, self.prev_u, self.prev_v) {
                let ny = compute_sb_inter_coeffs(
                    self.y_plane,
                    py,
                    self.y_stride,
                    mi_col * 8,
                    mi_row * 8,
                    y_blocks_w,
                    y_blocks_h,
                    &mut self.y_coeffs,
                );
                let nu = compute_sb_inter_coeffs(
                    self.u_plane,
                    pu,
                    self.uv_stride,
                    mi_col * 4,
                    mi_row * 4,
                    uv_blocks_w,
                    uv_blocks_h,
                    &mut self.u_coeffs,
                );
                let nv = compute_sb_inter_coeffs(
                    self.v_plane,
                    pv,
                    self.uv_stride,
                    mi_col * 4,
                    mi_row * 4,
                    uv_blocks_w,
                    uv_blocks_h,
                    &mut self.v_coeffs,
                );
                (
                    ny,
                    nu,
                    nv,
                    1usize,
                    crate::intra::INTRA_DC,
                    crate::intra::INTRA_DC,
                )
            } else {
                let ny = compute_sb_plane_coeffs(
                    self.y_plane,
                    self.y_stride,
                    mi_col * 8,
                    mi_row * 8,
                    y_blocks_w,
                    y_blocks_h,
                    &mut self.y_coeffs,
                );
                let nu = compute_sb_plane_coeffs(
                    self.u_plane,
                    self.uv_stride,
                    mi_col * 4,
                    mi_row * 4,
                    uv_blocks_w,
                    uv_blocks_h,
                    &mut self.u_coeffs,
                );
                let nv = compute_sb_plane_coeffs(
                    self.v_plane,
                    self.uv_stride,
                    mi_col * 4,
                    mi_row * 4,
                    uv_blocks_w,
                    uv_blocks_h,
                    &mut self.v_coeffs,
                );
                (
                    ny,
                    nu,
                    nv,
                    0usize,
                    crate::intra::INTRA_DC,
                    crate::intra::INTRA_DC,
                )
            };
            if let Some(cache) = self.record_cache.as_mut() {
                let tx_code: u8 = if use_y_32 {
                    3
                } else if use_y_16 {
                    2
                } else {
                    0
                };
                cache.blocks.push((mv_y_q4, mv_x_q4, ny, nu, nv, tx_code));
                if self.multi_ref_active || self.allow_intra_fallback {
                    cache.ref_ids.push(chosen_ref);
                }
                cache.modes.push((ym, uvm));
                if ny || nu || nv {
                    if use_y_32 {
                        cache.y_32.extend_from_slice(&self.y_coeffs_32);
                    } else if use_y_16 {
                        cache.y_16.extend_from_slice(&self.y_coeffs_16);
                    } else if use_y_8 {
                        cache.y_8.extend_from_slice(&self.y_coeffs_8);
                    } else {
                        cache.y_4.extend_from_slice(&self.y_coeffs);
                    }
                    if use_uv_32 {
                        cache.u_32.extend_from_slice(&self.u_coeffs_32);
                        cache.v_32.extend_from_slice(&self.v_coeffs_32);
                    } else if use_uv_16 {
                        cache.u_16.extend_from_slice(&self.u_coeffs_16);
                        cache.v_16.extend_from_slice(&self.v_coeffs_16);
                    } else if use_uv_8 {
                        cache.u_8.extend_from_slice(&self.u_coeffs_8);
                        cache.v_8.extend_from_slice(&self.v_coeffs_8);
                    } else {
                        cache.u_4.extend_from_slice(&self.u_coeffs);
                        cache.v_4.extend_from_slice(&self.v_coeffs);
                    }
                }
            }
            (
                mv_y_q4, mv_x_q4, chosen_ref, ny, nu, nv, flag, use_y_32, use_uv_32, use_y_16,
                use_uv_16, use_y_8, use_uv_8, ym, uvm,
            )
        };

        let tx_size_val: u8 = if use_y_32 {
            3
        } else if use_y_16 {
            2
        } else {
            1
        };
        let skip = !(nz_y || nz_u || nz_v);
        let a_skip = if mi_row > 0 {
            self.above_skip[mi_col]
        } else {
            0
        };
        let l_skip = if mi_col > 0 {
            self.left_skip[r_in_sb]
        } else {
            0
        };
        let skip_ctx = usize::from(a_skip + l_skip);
        self.tile.write_bool(self.skip_probs[skip_ctx], skip);
        if !self.bs_mi_map.is_empty() {
            let max_r = (mi_row + bs_mi).min(self.mi_rows);
            let max_c = (mi_col + bs_mi).min(self.mi_cols);
            for r in mi_row..max_r {
                let row_off = r * self.mi_cols;
                self.bs_mi_map[row_off + mi_col..row_off + max_c].fill(bs_mi as u8);
            }
        }
        if !self.skip_mi.is_empty() {
            let max_r = (mi_row + bs_mi).min(self.mi_rows);
            let max_c = (mi_col + bs_mi).min(self.mi_cols);
            for r in mi_row..max_r {
                let row_off = r * self.mi_cols;
                self.skip_mi[row_off + mi_col..row_off + max_c].fill(skip);
            }
        }
        if is_inter_flag == 0 && !self.is_inter_frame && self.tx_select {
            self.write_selected_tx_size(mi_row, mi_col, bs_mi, tx_size_val);
        }
        if !self.tx_size_mi.is_empty() {
            let max_r = (mi_row + bs_mi).min(self.mi_rows);
            let max_c = (mi_col + bs_mi).min(self.mi_cols);
            for r in mi_row..max_r {
                let row_off = r * self.mi_cols;
                self.tx_size_mi[row_off + mi_col..row_off + max_c].fill(tx_size_val);
            }
        }

        let is_inter_ctx = if self.is_inter_frame {
            let has_a = mi_row > 0;
            let has_l = mi_col > 0;
            let a_intra = has_a
                && !self.ref_mi.is_empty()
                && self.ref_mi[(mi_row - 1) * self.mi_cols + mi_col] == 0;
            let l_intra = has_l
                && !self.ref_mi.is_empty()
                && self.ref_mi[mi_row * self.mi_cols + mi_col - 1] == 0;
            if has_a && has_l {
                if a_intra && l_intra {
                    3
                } else if a_intra || l_intra {
                    1
                } else {
                    0
                }
            } else if has_a || has_l {
                2 * usize::from(if has_a { a_intra } else { l_intra })
            } else {
                0
            }
        } else {
            0
        };
        if is_inter_flag == 1 {
            self.tile
                .write_bool(DEFAULT_IS_INTER_PROBS[is_inter_ctx], true);
            if self.tx_select && !skip {
                self.write_selected_tx_size(mi_row, mi_col, bs_mi, tx_size_val);
            }
            if self.comp_ref_mode {
                let above_ref = (mi_row > 0 && !self.ref_mi.is_empty())
                    .then(|| self.ref_mi[(mi_row - 1) * self.mi_cols + mi_col]);
                let left_ref = (mi_col > 0 && !self.ref_mi.is_empty())
                    .then(|| self.ref_mi[mi_row * self.mi_cols + mi_col - 1]);
                let ctx = comp_ref_ctx(above_ref, left_ref);
                self.tile
                    .write_bool(DEFAULT_COMP_REF_PROBS[ctx], chosen_ref == 2);
            } else if self.multi_ref_active {
                let above_ref = (mi_row > 0 && !self.ref_mi.is_empty())
                    .then(|| self.ref_mi[(mi_row - 1) * self.mi_cols + mi_col]);
                let left_ref = (mi_col > 0 && !self.ref_mi.is_empty())
                    .then(|| self.ref_mi[mi_row * self.mi_cols + mi_col - 1]);
                let ctx0 = single_ref_ctx_p1(above_ref, left_ref);
                let bit0 = chosen_ref != 1;
                self.tile.write_bool(self.single_ref_probs[ctx0][0], bit0);
                self.single_ref_counts[ctx0][0][usize::from(bit0)] += 1;
                if bit0 {
                    let ctx1 = single_ref_ctx_p2(above_ref, left_ref);
                    let bit1 = chosen_ref == 3;
                    self.tile.write_bool(self.single_ref_probs[ctx1][1], bit1);
                    self.single_ref_counts[ctx1][1][usize::from(bit1)] += 1;
                }
            } else {
                let above_ref = (mi_row > 0 && !self.ref_mi.is_empty())
                    .then(|| self.ref_mi[(mi_row - 1) * self.mi_cols + mi_col]);
                let left_ref = (mi_col > 0 && !self.ref_mi.is_empty())
                    .then(|| self.ref_mi[mi_row * self.mi_cols + mi_col - 1]);
                let ref_ctx = if self.ref_mi.is_empty() {
                    match (mi_row > 0, mi_col > 0) {
                        (false, false) => 2,
                        _ => 4,
                    }
                } else {
                    single_ref_ctx_p1(above_ref, left_ref)
                };
                self.tile
                    .write_bool(DEFAULT_SINGLE_REF_PROB_0[ref_ctx], false);
            }
            let (mode_ctx, nearest_mv, near_mv) =
                self.find_ref_mvs(mi_row, mi_col, bs_mi, chosen_ref);
            // Cached MVs are already in Q4 (1/16-pel) units; 1/8-pel units for
            // entropy coding are Q4 / 2.
            let mv_r8 = (mv_y_q4 / 2) as i32;
            let mv_c8 = (mv_x_q4 / 2) as i32;
            let mv_cur = (mv_r8, mv_c8);
            let mp = self.inter_mode_probs[mode_ctx];
            let chosen_mode = if mv_r8 == 0 && mv_c8 == 0 {
                // ZEROMV (0)
                self.tile.write_bool(mp[0], false);
                self.inter_mode_counts[mode_ctx][0][0] += 1;
                0u8
            } else if mv_cur == nearest_mv {
                // NEARESTMV (1, 0)
                self.tile.write_bool(mp[0], true);
                self.tile.write_bool(mp[1], false);
                self.inter_mode_counts[mode_ctx][0][1] += 1;
                self.inter_mode_counts[mode_ctx][1][0] += 1;
                1u8
            } else if mv_cur == near_mv {
                // NEARMV (1, 1, 0)
                self.tile.write_bool(mp[0], true);
                self.tile.write_bool(mp[1], true);
                self.tile.write_bool(mp[2], false);
                self.inter_mode_counts[mode_ctx][0][1] += 1;
                self.inter_mode_counts[mode_ctx][1][1] += 1;
                self.inter_mode_counts[mode_ctx][2][0] += 1;
                2u8
            } else {
                // NEWMV (1, 1, 1)
                self.tile.write_bool(mp[0], true);
                self.tile.write_bool(mp[1], true);
                self.tile.write_bool(mp[2], true);
                self.inter_mode_counts[mode_ctx][0][1] += 1;
                self.inter_mode_counts[mode_ctx][1][1] += 1;
                self.inter_mode_counts[mode_ctx][2][1] += 1;
                if let Some(mc) = self.mv_counts.as_mut() {
                    crate::me::write_mv_ctx(
                        &mut self.tile,
                        mv_r8 - nearest_mv.0,
                        mv_c8 - nearest_mv.1,
                        &self.mv_ctx,
                        Some(mc),
                    );
                } else {
                    crate::me::write_mv_ctx(
                        &mut self.tile,
                        mv_r8 - nearest_mv.0,
                        mv_c8 - nearest_mv.1,
                        &self.mv_ctx,
                        None,
                    );
                }
                3u8
            };
            if !self.mv_row_mi.is_empty() {
                let max_r_mi = (mi_row + bs_mi).min(self.mi_rows);
                let max_c_mi = (mi_col + bs_mi).min(self.mi_cols);
                for r in mi_row..max_r_mi {
                    let row_off = r * self.mi_cols;
                    self.mv_row_mi[row_off + mi_col..row_off + max_c_mi].fill(mv_r8 as i16);
                    self.mv_col_mi[row_off + mi_col..row_off + max_c_mi].fill(mv_c8 as i16);
                    if !self.mode_mi.is_empty() {
                        self.mode_mi[row_off + mi_col..row_off + max_c_mi].fill(chosen_mode);
                    }
                    if !self.ref_mi.is_empty() {
                        self.ref_mi[row_off + mi_col..row_off + max_c_mi].fill(chosen_ref);
                    }
                    if let Some(lft) = self.lf_tuning {
                        let eff = lft.effective_level(
                            self.lf_base_level,
                            usize::from(chosen_ref),
                            chosen_mode == 0,
                        );
                        self.lf_level_mi[row_off + mi_col..row_off + max_c_mi].fill(eff);
                    }
                }
            }
        } else if self.is_inter_frame {
            // Intra DC_PRED block inside an inter-frame (VP9 §6.4.12 / default_if_y/uv_probs).
            self.tile
                .write_bool(DEFAULT_IS_INTER_PROBS[is_inter_ctx], false);
            if self.tx_select {
                // VP9 read_inter_frame_mode_info: allow_update = !skip || !inter_block.
                self.write_selected_tx_size(mi_row, mi_col, bs_mi, tx_size_val);
            }
            let size_group = (usize::from(bsl) + 1).min(3);
            let y_dc_prob = crate::intra::DEFAULT_IF_Y_MODE_DC_PROB[size_group];
            self.tile.write_bool(y_dc_prob, false);
            self.tile
                .write_bool(crate::intra::DEFAULT_IF_UV_MODE_DC_PROB, false);
            let max_r_mi = (mi_row + bs_mi).min(self.mi_rows);
            let max_c_mi = (mi_col + bs_mi).min(self.mi_cols);
            for r in mi_row..max_r_mi {
                let row_off = r * self.mi_cols;
                if !self.ref_mi.is_empty() {
                    self.ref_mi[row_off + mi_col..row_off + max_c_mi].fill(0);
                }
                if !self.mv_row_mi.is_empty() {
                    self.mv_row_mi[row_off + mi_col..row_off + max_c_mi].fill(0);
                    self.mv_col_mi[row_off + mi_col..row_off + max_c_mi].fill(0);
                }
                if !self.mode_mi.is_empty() {
                    self.mode_mi[row_off + mi_col..row_off + max_c_mi].fill(0);
                }
                if let Some(lft) = self.lf_tuning {
                    let eff = lft.effective_level(self.lf_base_level, 0, false);
                    self.lf_level_mi[row_off + mi_col..row_off + max_c_mi].fill(eff);
                }
            }
        } else if self.intra_modes {
            let above_mode = if mi_row > 0 && !self.y_mode_mi.is_empty() {
                self.y_mode_mi[(mi_row - 1) * self.mi_cols + mi_col]
            } else {
                crate::intra::INTRA_DC
            };
            let left_mode = if mi_col > 0 && !self.y_mode_mi.is_empty() {
                self.y_mode_mi[mi_row * self.mi_cols + mi_col - 1]
            } else {
                crate::intra::INTRA_DC
            };
            let y_probs = &crate::intra::KF_Y_MODE_PROBS_4
                [crate::intra::mode_to_compact(above_mode)]
                [crate::intra::mode_to_compact(left_mode)];
            crate::intra::write_intra_mode(&mut self.tile, y_probs, y_mode);
            let uv_probs = &crate::intra::KF_UV_MODE_PROBS_4[crate::intra::mode_to_compact(y_mode)];
            crate::intra::write_intra_mode(&mut self.tile, uv_probs, uv_mode);
            if !self.y_mode_mi.is_empty() {
                let max_r = (mi_row + bs_mi).min(self.mi_rows);
                let max_c = (mi_col + bs_mi).min(self.mi_cols);
                for r in mi_row..max_r {
                    let row_off = r * self.mi_cols;
                    self.y_mode_mi[row_off + mi_col..row_off + max_c].fill(y_mode);
                }
            }
        } else {
            // Keyframe intra mode info: y_mode = DC_PRED, uv_mode = DC_PRED
            self.tile.write_bool(KF_Y_MODE_DC_DC_PROB, false);
            self.tile.write_bool(KF_UV_MODE_DC_PROB, false);
        }

        let intra_in_inter = self.is_inter_frame && is_inter_flag == 0;
        let y_r0 = r_in_sb * 2;
        if skip {
            self.above_skip[mi_col..end_col].fill(1);
            self.left_skip[r_in_sb..end_r_in_sb].fill(1);
            self.above_nz_y[mi_col * 2..mi_col * 2 + y_blocks_w].fill(0);
            self.left_nz_y[y_r0..y_r0 + y_blocks_h].fill(0);
            self.above_nz_u[mi_col..mi_col + uv_blocks_w].fill(0);
            self.left_nz_u[r_in_sb..r_in_sb + uv_blocks_h].fill(0);
            self.above_nz_v[mi_col..mi_col + uv_blocks_w].fill(0);
            self.left_nz_v[r_in_sb..r_in_sb + uv_blocks_h].fill(0);
        } else {
            self.above_skip[mi_col..end_col].fill(0);
            self.left_skip[r_in_sb..end_r_in_sb].fill(0);
            if use_y_32 {
                let bw32 = y_blocks_w / 8;
                let bh32 = y_blocks_h / 8;
                for by in 0..bh32 {
                    for bx in 0..bw32 {
                        let gx = mi_col * 2 + bx * 8;
                        let gy = y_r0 + by * 8;
                        let a_nz = self.above_nz_y[gx..gx + 8].iter().fold(0u8, |a, &b| a | b);
                        let l_nz = self.left_nz_y[gy..gy + 8].iter().fold(0u8, |a, &b| a | b);
                        let ctx = usize::from(a_nz + l_nz);
                        let coeff = &self.y_coeffs_32[by * bw32 + bx];
                        if !intra_in_inter {
                            if let Some(counts) = self.coef_counts_32.as_deref_mut() {
                                crate::coef_probs::count_block_coeffs_32x32(counts, coeff, 0, ctx);
                            }
                        }
                        let nz = if self.skip_tile_coding {
                            coeff_has_nz(coeff)
                        } else if !intra_in_inter && self.coef_probs_32.is_some() {
                            let cp = self.coef_probs_32.as_ref().unwrap();
                            crate::tx32::encode_block_coeffs_32x32_probs(
                                &mut self.tile,
                                coeff,
                                &cp[0],
                                ctx,
                            )
                        } else {
                            crate::tx32::encode_block_coeffs_32x32(
                                &mut self.tile,
                                coeff,
                                0,
                                is_inter_flag,
                                ctx,
                            )
                        };
                        self.above_nz_y[gx..gx + 8].fill(nz);
                        self.left_nz_y[gy..gy + 8].fill(nz);
                    }
                }
            } else if use_y_16 {
                let bw16 = y_blocks_w / 4;
                let bh16 = y_blocks_h / 4;
                for by in 0..bh16 {
                    for bx in 0..bw16 {
                        let gx = mi_col * 2 + bx * 4;
                        let gy = y_r0 + by * 4;
                        let a_nz = self.above_nz_y[gx]
                            | self.above_nz_y[gx + 1]
                            | self.above_nz_y[gx + 2]
                            | self.above_nz_y[gx + 3];
                        let l_nz = self.left_nz_y[gy]
                            | self.left_nz_y[gy + 1]
                            | self.left_nz_y[gy + 2]
                            | self.left_nz_y[gy + 3];
                        let ctx = usize::from(a_nz + l_nz);
                        let coeff = &self.y_coeffs_16[by * bw16 + bx];
                        if !intra_in_inter {
                            if let Some(counts) = self.coef_counts_16.as_deref_mut() {
                                crate::coef_probs::count_block_coeffs_16x16(counts, coeff, 0, ctx);
                            }
                        }
                        let nz = if self.skip_tile_coding {
                            coeff_has_nz(coeff)
                        } else if !intra_in_inter && self.coef_probs_16.is_some() {
                            let cp = self.coef_probs_16.as_ref().unwrap();
                            crate::tx16::encode_block_coeffs_16x16_probs(
                                &mut self.tile,
                                coeff,
                                &cp[0],
                                ctx,
                            )
                        } else {
                            crate::tx16::encode_block_coeffs_16x16(
                                &mut self.tile,
                                coeff,
                                0,
                                is_inter_flag,
                                ctx,
                            )
                        };
                        self.above_nz_y[gx..gx + 4].fill(nz);
                        self.left_nz_y[gy..gy + 4].fill(nz);
                    }
                }
            } else if use_y_8 {
                let bw8 = y_blocks_w / 2;
                let bh8 = y_blocks_h / 2;
                let tx_type = if is_inter_flag == 0 && self.intra_modes {
                    crate::adst::intra_mode_to_tx_type(y_mode)
                } else {
                    crate::adst::TxType::DctDct
                };
                for by in 0..bh8 {
                    for bx in 0..bw8 {
                        let gx = mi_col * 2 + bx * 2;
                        let gy = y_r0 + by * 2;
                        let ctx = usize::from(
                            (self.above_nz_y[gx] | self.above_nz_y[gx + 1])
                                + (self.left_nz_y[gy] | self.left_nz_y[gy + 1]),
                        );
                        let coeff = &self.y_coeffs_8[by * bw8 + bx];
                        if !intra_in_inter {
                            if let Some(counts) = self.coef_counts_8.as_deref_mut() {
                                crate::coef_probs::count_block_coeffs_8x8_tx(
                                    counts, coeff, tx_type, 0, ctx,
                                );
                            }
                        }
                        let nz = if self.skip_tile_coding {
                            coeff_has_nz(coeff)
                        } else if !intra_in_inter && self.coef_probs_8.is_some() {
                            let cp = self.coef_probs_8.as_ref().unwrap();
                            encode_block_coeffs_8x8_probs_tx(
                                &mut self.tile,
                                coeff,
                                tx_type,
                                &cp[0],
                                ctx,
                            )
                        } else {
                            encode_block_coeffs_8x8_probs_tx(
                                &mut self.tile,
                                coeff,
                                tx_type,
                                &DEFAULT_COEF_PROBS_8X8[0][is_inter_flag],
                                ctx,
                            )
                        };
                        self.above_nz_y[gx] = nz;
                        self.above_nz_y[gx + 1] = nz;
                        self.left_nz_y[gy] = nz;
                        self.left_nz_y[gy + 1] = nz;
                    }
                }
            } else {
                for by in 0..y_blocks_h {
                    for bx in 0..y_blocks_w {
                        let gx = mi_col * 2 + bx;
                        let gy = y_r0 + by;
                        let ctx = usize::from(self.above_nz_y[gx] + self.left_nz_y[gy]);
                        let coeff = &self.y_coeffs[by * y_blocks_w + bx];
                        if !intra_in_inter {
                            if let Some(counts) = self.coef_counts_4.as_deref_mut() {
                                crate::coef_probs::count_block_coeffs_4x4(counts, coeff, 0, ctx);
                            }
                        }
                        let cp4 = if intra_in_inter {
                            &DEFAULT_COEF_PROBS_4X4[0][0]
                        } else {
                            self.coef_probs_4.as_ref().map_or_else(
                                || &DEFAULT_COEF_PROBS_4X4[0][is_inter_flag],
                                |cp| &cp[0],
                            )
                        };
                        let nz = if self.skip_tile_coding {
                            coeff_has_nz(coeff)
                        } else {
                            encode_block_coeffs_4x4(&mut self.tile, coeff, cp4, ctx)
                        };
                        self.above_nz_y[gx] = nz;
                        self.left_nz_y[gy] = nz;
                    }
                }
            }
            if use_uv_32 {
                let bw32 = uv_blocks_w / 8;
                let bh32 = uv_blocks_h / 8;
                for by in 0..bh32 {
                    for bx in 0..bw32 {
                        let gx = mi_col + bx * 8;
                        let gy = r_in_sb + by * 8;
                        let a_nz = self.above_nz_u[gx..gx + 8].iter().fold(0u8, |a, &b| a | b);
                        let l_nz = self.left_nz_u[gy..gy + 8].iter().fold(0u8, |a, &b| a | b);
                        let ctx = usize::from(a_nz + l_nz);
                        let coeff = &self.u_coeffs_32[by * bw32 + bx];
                        if !intra_in_inter {
                            if let Some(counts) = self.coef_counts_32.as_deref_mut() {
                                crate::coef_probs::count_block_coeffs_32x32(counts, coeff, 1, ctx);
                            }
                        }
                        let nz = if self.skip_tile_coding {
                            coeff_has_nz(coeff)
                        } else if !intra_in_inter && self.coef_probs_32.is_some() {
                            let cp = self.coef_probs_32.as_ref().unwrap();
                            crate::tx32::encode_block_coeffs_32x32_probs(
                                &mut self.tile,
                                coeff,
                                &cp[1],
                                ctx,
                            )
                        } else {
                            crate::tx32::encode_block_coeffs_32x32(
                                &mut self.tile,
                                coeff,
                                1,
                                is_inter_flag,
                                ctx,
                            )
                        };
                        self.above_nz_u[gx..gx + 8].fill(nz);
                        self.left_nz_u[gy..gy + 8].fill(nz);
                    }
                }
                for by in 0..bh32 {
                    for bx in 0..bw32 {
                        let gx = mi_col + bx * 8;
                        let gy = r_in_sb + by * 8;
                        let a_nz = self.above_nz_v[gx..gx + 8].iter().fold(0u8, |a, &b| a | b);
                        let l_nz = self.left_nz_v[gy..gy + 8].iter().fold(0u8, |a, &b| a | b);
                        let ctx = usize::from(a_nz + l_nz);
                        let coeff = &self.v_coeffs_32[by * bw32 + bx];
                        if !intra_in_inter {
                            if let Some(counts) = self.coef_counts_32.as_deref_mut() {
                                crate::coef_probs::count_block_coeffs_32x32(counts, coeff, 1, ctx);
                            }
                        }
                        let nz = if self.skip_tile_coding {
                            coeff_has_nz(coeff)
                        } else if !intra_in_inter && self.coef_probs_32.is_some() {
                            let cp = self.coef_probs_32.as_ref().unwrap();
                            crate::tx32::encode_block_coeffs_32x32_probs(
                                &mut self.tile,
                                coeff,
                                &cp[1],
                                ctx,
                            )
                        } else {
                            crate::tx32::encode_block_coeffs_32x32(
                                &mut self.tile,
                                coeff,
                                1,
                                is_inter_flag,
                                ctx,
                            )
                        };
                        self.above_nz_v[gx..gx + 8].fill(nz);
                        self.left_nz_v[gy..gy + 8].fill(nz);
                    }
                }
            } else if use_uv_16 {
                let bw16 = uv_blocks_w / 4;
                let bh16 = uv_blocks_h / 4;
                for by in 0..bh16 {
                    for bx in 0..bw16 {
                        let gx = mi_col + bx * 4;
                        let gy = r_in_sb + by * 4;
                        let a_nz = self.above_nz_u[gx]
                            | self.above_nz_u[gx + 1]
                            | self.above_nz_u[gx + 2]
                            | self.above_nz_u[gx + 3];
                        let l_nz = self.left_nz_u[gy]
                            | self.left_nz_u[gy + 1]
                            | self.left_nz_u[gy + 2]
                            | self.left_nz_u[gy + 3];
                        let ctx = usize::from(a_nz + l_nz);
                        let coeff = &self.u_coeffs_16[by * bw16 + bx];
                        if !intra_in_inter {
                            if let Some(counts) = self.coef_counts_16.as_deref_mut() {
                                crate::coef_probs::count_block_coeffs_16x16(counts, coeff, 1, ctx);
                            }
                        }
                        let nz = if self.skip_tile_coding {
                            coeff_has_nz(coeff)
                        } else if !intra_in_inter && self.coef_probs_16.is_some() {
                            let cp = self.coef_probs_16.as_ref().unwrap();
                            crate::tx16::encode_block_coeffs_16x16_probs(
                                &mut self.tile,
                                coeff,
                                &cp[1],
                                ctx,
                            )
                        } else {
                            crate::tx16::encode_block_coeffs_16x16(
                                &mut self.tile,
                                coeff,
                                1,
                                is_inter_flag,
                                ctx,
                            )
                        };
                        self.above_nz_u[gx..gx + 4].fill(nz);
                        self.left_nz_u[gy..gy + 4].fill(nz);
                    }
                }
                for by in 0..bh16 {
                    for bx in 0..bw16 {
                        let gx = mi_col + bx * 4;
                        let gy = r_in_sb + by * 4;
                        let a_nz = self.above_nz_v[gx]
                            | self.above_nz_v[gx + 1]
                            | self.above_nz_v[gx + 2]
                            | self.above_nz_v[gx + 3];
                        let l_nz = self.left_nz_v[gy]
                            | self.left_nz_v[gy + 1]
                            | self.left_nz_v[gy + 2]
                            | self.left_nz_v[gy + 3];
                        let ctx = usize::from(a_nz + l_nz);
                        let coeff = &self.v_coeffs_16[by * bw16 + bx];
                        if !intra_in_inter {
                            if let Some(counts) = self.coef_counts_16.as_deref_mut() {
                                crate::coef_probs::count_block_coeffs_16x16(counts, coeff, 1, ctx);
                            }
                        }
                        let nz = if self.skip_tile_coding {
                            coeff_has_nz(coeff)
                        } else if !intra_in_inter && self.coef_probs_16.is_some() {
                            let cp = self.coef_probs_16.as_ref().unwrap();
                            crate::tx16::encode_block_coeffs_16x16_probs(
                                &mut self.tile,
                                coeff,
                                &cp[1],
                                ctx,
                            )
                        } else {
                            crate::tx16::encode_block_coeffs_16x16(
                                &mut self.tile,
                                coeff,
                                1,
                                is_inter_flag,
                                ctx,
                            )
                        };
                        self.above_nz_v[gx..gx + 4].fill(nz);
                        self.left_nz_v[gy..gy + 4].fill(nz);
                    }
                }
            } else if use_uv_8 {
                let bw8 = uv_blocks_w / 2;
                let bh8 = uv_blocks_h / 2;
                for by in 0..bh8 {
                    for bx in 0..bw8 {
                        let gx = mi_col + bx * 2;
                        let gy = r_in_sb + by * 2;
                        let ctx = usize::from(
                            (self.above_nz_u[gx] | self.above_nz_u[gx + 1])
                                + (self.left_nz_u[gy] | self.left_nz_u[gy + 1]),
                        );
                        let coeff = &self.u_coeffs_8[by * bw8 + bx];
                        if !intra_in_inter {
                            if let Some(counts) = self.coef_counts_8.as_deref_mut() {
                                crate::coef_probs::count_block_coeffs_8x8(counts, coeff, 1, ctx);
                            }
                        }
                        let nz = if self.skip_tile_coding {
                            coeff_has_nz(coeff)
                        } else if !intra_in_inter && self.coef_probs_8.is_some() {
                            let cp = self.coef_probs_8.as_ref().unwrap();
                            encode_block_coeffs_8x8_probs(&mut self.tile, coeff, &cp[1], ctx)
                        } else {
                            encode_block_coeffs_8x8(&mut self.tile, coeff, 1, is_inter_flag, ctx)
                        };
                        self.above_nz_u[gx] = nz;
                        self.above_nz_u[gx + 1] = nz;
                        self.left_nz_u[gy] = nz;
                        self.left_nz_u[gy + 1] = nz;
                    }
                }
                for by in 0..bh8 {
                    for bx in 0..bw8 {
                        let gx = mi_col + bx * 2;
                        let gy = r_in_sb + by * 2;
                        let ctx = usize::from(
                            (self.above_nz_v[gx] | self.above_nz_v[gx + 1])
                                + (self.left_nz_v[gy] | self.left_nz_v[gy + 1]),
                        );
                        let coeff = &self.v_coeffs_8[by * bw8 + bx];
                        if !intra_in_inter {
                            if let Some(counts) = self.coef_counts_8.as_deref_mut() {
                                crate::coef_probs::count_block_coeffs_8x8(counts, coeff, 1, ctx);
                            }
                        }
                        let nz = if self.skip_tile_coding {
                            coeff_has_nz(coeff)
                        } else if !intra_in_inter && self.coef_probs_8.is_some() {
                            let cp = self.coef_probs_8.as_ref().unwrap();
                            encode_block_coeffs_8x8_probs(&mut self.tile, coeff, &cp[1], ctx)
                        } else {
                            encode_block_coeffs_8x8(&mut self.tile, coeff, 1, is_inter_flag, ctx)
                        };
                        self.above_nz_v[gx] = nz;
                        self.above_nz_v[gx + 1] = nz;
                        self.left_nz_v[gy] = nz;
                        self.left_nz_v[gy + 1] = nz;
                    }
                }
            } else {
                for by in 0..uv_blocks_h {
                    for bx in 0..uv_blocks_w {
                        let gx = mi_col + bx;
                        let gy = r_in_sb + by;
                        let ctx = usize::from(self.above_nz_u[gx] + self.left_nz_u[gy]);
                        let coeff = &self.u_coeffs[by * uv_blocks_w + bx];
                        if !intra_in_inter {
                            if let Some(counts) = self.coef_counts_4.as_deref_mut() {
                                crate::coef_probs::count_block_coeffs_4x4(counts, coeff, 1, ctx);
                            }
                        }
                        let cp4 = if intra_in_inter {
                            &DEFAULT_COEF_PROBS_4X4[1][0]
                        } else {
                            self.coef_probs_4.as_ref().map_or_else(
                                || &DEFAULT_COEF_PROBS_4X4[1][is_inter_flag],
                                |cp| &cp[1],
                            )
                        };
                        let nz = if self.skip_tile_coding {
                            coeff_has_nz(coeff)
                        } else {
                            encode_block_coeffs_4x4(&mut self.tile, coeff, cp4, ctx)
                        };
                        self.above_nz_u[gx] = nz;
                        self.left_nz_u[gy] = nz;
                    }
                }
                for by in 0..uv_blocks_h {
                    for bx in 0..uv_blocks_w {
                        let gx = mi_col + bx;
                        let gy = r_in_sb + by;
                        let ctx = usize::from(self.above_nz_v[gx] + self.left_nz_v[gy]);
                        let coeff = &self.v_coeffs[by * uv_blocks_w + bx];
                        if !intra_in_inter {
                            if let Some(counts) = self.coef_counts_4.as_deref_mut() {
                                crate::coef_probs::count_block_coeffs_4x4(counts, coeff, 1, ctx);
                            }
                        }
                        let cp4 = if intra_in_inter {
                            &DEFAULT_COEF_PROBS_4X4[1][0]
                        } else {
                            self.coef_probs_4.as_ref().map_or_else(
                                || &DEFAULT_COEF_PROBS_4X4[1][is_inter_flag],
                                |cp| &cp[1],
                            )
                        };
                        let nz = if self.skip_tile_coding {
                            coeff_has_nz(coeff)
                        } else {
                            encode_block_coeffs_4x4(&mut self.tile, coeff, cp4, ctx)
                        };
                        self.above_nz_v[gx] = nz;
                        self.left_nz_v[gy] = nz;
                    }
                }
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn finish_with_meta_and_cache(
        self,
    ) -> (
        Vec<u8>,
        Vec<u8>,
        Vec<bool>,
        Vec<u8>,
        Option<Box<crate::coef_probs::CoefCounts>>,
        Option<Box<crate::coef_probs::CoefCounts>>,
        Option<Box<crate::coef_probs::CoefCounts>>,
        Option<Pass1Cache>,
        [[[u32; 2]; 3]; 7],
        Option<crate::me::MvCounts>,
    ) {
        let bs = self.bs_mi_map;
        let skip = self.skip_mi;
        let tx_size = self.tx_size_mi;
        let counts = self.coef_counts_8;
        let counts_16 = self.coef_counts_16;
        let counts_4 = self.coef_counts_4;
        let cache = self.record_cache;
        let im_counts = self.inter_mode_counts;
        let mv_counts = self.mv_counts;
        let mut out = self.tile.finish();
        if out.last().is_some_and(|&b| (b & 0xE0) == 0xC0) {
            out.push(0);
        }
        (
            out, bs, skip, tx_size, counts, counts_16, counts_4, cache, im_counts, mv_counts,
        )
    }

    fn finish(self) -> Vec<u8> {
        let mut out = self.tile.finish();
        // Prevent trailing byte from matching the VP9 Annex B superframe marker (0b110_xxxxx),
        // which causes libvpx-vp9 to treat a standalone frame as a corrupt superframe.
        if out.last().is_some_and(|&b| (b & 0xE0) == 0xC0) {
            out.push(0);
        }
        out
    }
}

/// Default keyframe `y_mode` probability for `DC_PRED` when above=`DC_PRED`, left=`DC_PRED`.
/// First node of `default_kf_y_mode_probs[0][0]` (VP9 spec §10.5).
const KF_Y_MODE_DC_DC_PROB: u8 = 137;

/// Default keyframe `uv_mode` probability for `DC_PRED` when `y_mode`=`DC_PRED`.
/// First node of `default_kf_uv_mode_probs[0]` (VP9 spec §10.5).
const KF_UV_MODE_DC_PROB: u8 = 144;

/// Default skip flag probabilities (`default_skip_probs[3]`, VP9 spec §10.5).
const DEFAULT_SKIP_PROBS: [u8; 3] = [192, 128, 64];

/// Default `is_inter` probabilities (`default_is_inter_probs[4]`, VP9 spec §10.5).
const DEFAULT_IS_INTER_PROBS: [u8; 4] = [9, 102, 187, 225];

fn optimize_inter_mode_probs(im_counts: &[[[u32; 2]; 3]; 7]) -> [[u8; 3]; 7] {
    let mut out = crate::tables::DEFAULT_INTER_MODE_PROBS;
    for ctx in 0..7 {
        for node in 0..3 {
            if let Some(p) = crate::prob_update::choose_updated_prob(
                im_counts[ctx][node][0],
                im_counts[ctx][node][1],
                crate::tables::DEFAULT_INTER_MODE_PROBS[ctx][node],
                0.0,
            ) {
                out[ctx][node] = p;
            }
        }
    }
    out
}

/// Default `single_ref` probabilities (`default_single_ref_p[5][2]`, `webmproject/libvpx` `vp9_entropymode.c`).
const DEFAULT_SINGLE_REF_PROB_0: [u8; 5] = [33, 77, 142, 172, 238];
const DEFAULT_SINGLE_REF_PROBS: [[u8; 2]; 5] =
    [[33, 16], [77, 74], [142, 142], [172, 170], [238, 247]];

/// Exact `vp9_get_pred_context_single_ref_p1` for all-inter single-reference frames.
/// Exact `vp9_get_pred_context_single_ref_p1` (supports `0 = INTRA_FRAME`, `1 = LAST`, `2 = GOLDEN`, `3 = ALTREF`).
fn single_ref_ctx_p1(above: Option<u8>, left: Option<u8>) -> usize {
    match (above, left) {
        (Some(0), Some(0)) => 2,
        (Some(0), Some(l)) => 4 * usize::from(l == 1),
        (Some(a), Some(0)) => 4 * usize::from(a == 1),
        (Some(a), Some(l)) => 2 * usize::from(a == 1) + 2 * usize::from(l == 1),
        (Some(0), None) | (None, Some(0)) => 2,
        (Some(e), None) | (None, Some(e)) => 4 * usize::from(e == 1),
        (None, None) => 2,
    }
}

/// Exact `vp9_get_pred_context_single_ref_p2` (supports `0 = INTRA_FRAME`, `1 = LAST`, `2 = GOLDEN`, `3 = ALTREF`).
fn single_ref_ctx_p2(above: Option<u8>, left: Option<u8>) -> usize {
    match (above, left) {
        (Some(0), Some(0)) => 2,
        (Some(0), Some(1)) | (Some(1), Some(0)) => 3,
        (Some(0), Some(l)) => 4 * usize::from(l == 2),
        (Some(a), Some(0)) => 4 * usize::from(a == 2),
        (Some(1), Some(1)) => 3,
        (Some(1), Some(l)) => 4 * usize::from(l == 2),
        (Some(a), Some(1)) => 4 * usize::from(a == 2),
        (Some(a), Some(l)) => 2 * usize::from(a == 2) + 2 * usize::from(l == 2),
        (Some(0), None) | (None, Some(0)) => 2,
        (Some(1), None) | (None, Some(1)) => 2,
        (Some(e), None) | (None, Some(e)) => 4 * usize::from(e == 2),
        (None, None) => 2,
    }
}

fn optimize_single_ref_probs(counts: &[[[u32; 2]; 2]; 5]) -> [[u8; 2]; 5] {
    let mut out = DEFAULT_SINGLE_REF_PROBS;
    for ctx in 0..5 {
        for node in 0..2 {
            if let Some(p) = crate::prob_update::choose_updated_prob(
                counts[ctx][node][0],
                counts[ctx][node][1],
                DEFAULT_SINGLE_REF_PROBS[ctx][node],
                0.0,
            ) {
                out[ctx][node] = p;
            }
        }
    }
    out
}

/// Builds the VP9 compressed header (§6.3) for a Profile 0 lossless inter frame
/// (`error_resilient_mode = true`, `tx_mode = ONLY_4X4`, `allow_comp_inter_inter = false`,
/// `interpolation_filter = EightTap`, no probability updates).
pub fn build_lossless_inter_compressed_header() -> Vec<u8> {
    build_inter_compressed_header(false)
}

/// Builds the VP9 compressed header (§6.3) for a Profile 0 lossy inter frame (`tx_mode = ONLY_4X4`).
pub fn build_lossy_inter_compressed_header() -> Vec<u8> {
    build_inter_compressed_header(true)
}

fn build_inter_compressed_header(lossy: bool) -> Vec<u8> {
    build_inter_compressed_header_opts(lossy, false)
}

fn build_inter_compressed_header_opts(lossy: bool, tx_8x8: bool) -> Vec<u8> {
    build_inter_compressed_header_full(lossy, tx_8x8, DEFAULT_SKIP_PROBS)
}

fn build_inter_compressed_header_full(lossy: bool, tx_8x8: bool, skip_probs: [u8; 3]) -> Vec<u8> {
    build_inter_compressed_header_full_tx(lossy, tx_8x8, false, skip_probs)
}

fn build_inter_compressed_header_full_tx(
    lossy: bool,
    tx_8x8: bool,
    tx_16x16: bool,
    skip_probs: [u8; 3],
) -> Vec<u8> {
    build_inter_compressed_header_full_tx_cp(lossy, tx_8x8, tx_16x16, skip_probs, None)
}

fn build_inter_compressed_header_full_tx_cp(
    lossy: bool,
    tx_8x8: bool,
    tx_16x16: bool,
    skip_probs: [u8; 3],
    coef_probs_8: Option<&crate::coef_probs::CoefProbs2D>,
) -> Vec<u8> {
    build_inter_compressed_header_full_tx_cp_sel(
        lossy,
        tx_8x8,
        tx_16x16,
        false,
        skip_probs,
        coef_probs_8,
    )
}

fn build_inter_compressed_header_full_tx_cp_sel(
    lossy: bool,
    tx_8x8: bool,
    tx_16x16: bool,
    tx_select: bool,
    skip_probs: [u8; 3],
    coef_probs_8: Option<&crate::coef_probs::CoefProbs2D>,
) -> Vec<u8> {
    build_inter_compressed_header_full_tx_cp_sel_16(
        lossy,
        tx_8x8,
        tx_16x16,
        tx_select,
        skip_probs,
        coef_probs_8,
        None,
        None,
        crate::tables::DEFAULT_INTER_MODE_PROBS,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_inter_compressed_header_full_tx_cp_sel_16(
    lossy: bool,
    tx_8x8: bool,
    tx_16x16: bool,
    tx_select: bool,
    skip_probs: [u8; 3],
    coef_probs_8: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_16: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_4: Option<&crate::coef_probs::CoefProbs2D>,
    inter_mode_probs: [[u8; 3]; 7],
    mv_ctx: Option<&crate::me::NmvContext>,
) -> Vec<u8> {
    build_inter_compressed_header_full_tx_cp_sel_32(
        lossy,
        tx_8x8,
        tx_16x16,
        false,
        tx_select,
        skip_probs,
        coef_probs_8,
        coef_probs_16,
        None,
        coef_probs_4,
        inter_mode_probs,
        mv_ctx,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_inter_compressed_header_full_tx_cp_sel_32(
    lossy: bool,
    tx_8x8: bool,
    tx_16x16: bool,
    tx_32x32: bool,
    tx_select: bool,
    skip_probs: [u8; 3],
    coef_probs_8: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_16: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_32: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_4: Option<&crate::coef_probs::CoefProbs2D>,
    inter_mode_probs: [[u8; 3]; 7],
    mv_ctx: Option<&crate::me::NmvContext>,
) -> Vec<u8> {
    write_frame_coef_probs_section(
        lossy,
        tx_8x8,
        tx_16x16,
        tx_32x32,
        tx_select,
        coef_probs_8,
        coef_probs_16,
        coef_probs_32,
        coef_probs_4,
        true,
        skip_probs,
        inter_mode_probs,
        mv_ctx,
        None,
        true,
    )
}

/// Computes `fwht4x4` coefficients for `orig - ref` across all in-bounds 4x4 blocks of a
/// superblock plane (zero-motion inter residual). Returns `true` if any coefficient is non-zero.
#[allow(clippy::too_many_arguments)]
fn compute_sb_inter_coeffs(
    orig: &[u8],
    prev: &[u8],
    stride: usize,
    x_start: usize,
    y_start: usize,
    blocks_w: usize,
    blocks_h: usize,
    out_coeffs: &mut Vec<[i32; 16]>,
) -> bool {
    let mut any_nz = false;
    out_coeffs.clear();
    out_coeffs.reserve(blocks_w * blocks_h);

    for by in 0..blocks_h {
        let y0 = y_start + by * 4;
        for bx in 0..blocks_w {
            let x0 = x_start + bx * 4;
            let mut res = [0i16; 16];
            let mut all_zero = true;
            for r in 0..4 {
                let row_off = (y0 + r) * stride + x0;
                for c in 0..4 {
                    let v = i16::from(orig[row_off + c]) - i16::from(prev[row_off + c]);
                    res[r * 4 + c] = v;
                    if v != 0 {
                        all_zero = false;
                    }
                }
            }
            if all_zero {
                out_coeffs.push([0i32; 16]);
            } else {
                any_nz = true;
                out_coeffs.push(vp9_fwht4x4_lossless(&res));
            }
        }
    }
    any_nz
}

/// Encodes a single VP9 Profile 0 8-bit 4:2:0 lossless inter P-frame referencing `prev` as
/// `LAST_FRAME` using `BLOCK_64X64` `PARTITION_NONE`, `ZEROMV`, and `skip = 1` for exact-match
/// superblocks.
pub fn encode_inter_frame(frame: &Yuv420Frame<'_>, prev: &Yuv420Frame<'_>) -> Result<Vec<u8>> {
    validate_encode_frame(frame)?;
    validate_encode_frame(prev)?;
    if frame.width != prev.width || frame.height != prev.height {
        return Err(Vp9Error::InvalidDimensions {
            width: frame.width,
            height: frame.height,
        });
    }
    let comp_bytes = build_lossless_inter_compressed_header();
    if comp_bytes.len() > usize::from(u16::MAX) {
        return Err(Vp9Error::Unsupported("compressed header exceeds u16::MAX"));
    }

    let hdr = UncompressedFrameHeader {
        profile: 0,
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        frame_type: FrameType::InterFrame,
        show_frame: true,
        error_resilient_mode: true,
        intra_only: false,
        reset_frame_context: 0,
        color_config: ColorConfig {
            bit_depth: 8,
            color_space: ColorSpace::Bt601,
            color_range: ColorRange::Limited,
            subsampling_x: 1,
            subsampling_y: 1,
        },
        refresh_frame_flags: 0xFF,
        ref_frame_idx: [0, 0, 0],
        ref_frame_sign_bias: [false; 3],
        frame_size_from_ref: Some(0),
        width: frame.width,
        height: frame.height,
        render_and_frame_size_different: false,
        render_width: frame.width,
        render_height: frame.height,
        allow_high_precision_mv: false,
        interpolation_filter: InterpolationFilter::EightTap,
        refresh_frame_context: false,
        frame_parallel_decoding_mode: true,
        frame_context_idx: 0,
        loop_filter: LoopFilterParams {
            level: 0,
            sharpness: 0,
            delta_enabled: false,
            delta_update: false,
            ref_deltas: [None; 4],
            mode_deltas: [None; 2],
        },
        quantizer: QuantizationParams {
            base_q_idx: 0,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        },
        segmentation: SegmentationParams::default(),
        tile_cols_log2: 0,
        tile_rows_log2: 0,
        header_size_in_bytes: u16::try_from(comp_bytes.len())
            .map_err(|_| Vp9Error::Unsupported("compressed header exceeds u16::MAX"))?,
        uncompressed_header_bytes: 0,
    };

    let mi_cols = frame.width.div_ceil(8) as usize;
    let mi_rows = frame.height.div_ceil(8) as usize;
    let sb_cols = mi_cols.div_ceil(8);
    let sb_rows = mi_rows.div_ceil(8);

    let y_stride = mi_cols * 8;
    let y_padded_h = mi_rows * 8;
    let uv_src_w = frame.width.div_ceil(2) as usize;
    let uv_src_h = frame.height.div_ceil(2) as usize;
    let uv_stride = mi_cols * 4;
    let uv_padded_h = mi_rows * 4;

    let y_plane = pad_plane(
        frame.y,
        frame.width as usize,
        frame.height as usize,
        y_stride,
        y_padded_h,
    );
    let u_plane = pad_plane(frame.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let v_plane = pad_plane(frame.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let py_plane = pad_plane(
        prev.y,
        prev.width as usize,
        prev.height as usize,
        y_stride,
        y_padded_h,
    );
    let pu_plane = pad_plane(prev.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let pv_plane = pad_plane(prev.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);

    let mut te = TileEncoder::new(
        mi_cols,
        mi_rows,
        y_stride,
        uv_stride,
        &y_plane,
        &u_plane,
        &v_plane,
        Some((&py_plane, &pu_plane, &pv_plane)),
        sb_cols * sb_rows * 32 + 64,
    );
    for sb_r in 0..sb_rows {
        for sb_c in 0..sb_cols {
            te.encode_superblock(sb_r, sb_c);
        }
    }
    let tile_bytes = te.finish();
    let mut out = write_uncompressed_header(&hdr)?;
    out.extend_from_slice(&comp_bytes);
    out.extend_from_slice(&tile_bytes);
    Ok(out)
}

/// Validated YUV420P 8-bit frame view for encoding.
#[derive(Debug, Clone, Copy)]
pub struct Yuv420Frame<'a> {
    pub width: u32,
    pub height: u32,
    pub y: &'a [u8],
    pub u: &'a [u8],
    pub v: &'a [u8],
}

impl<'a> Yuv420Frame<'a> {
    /// Creates a validated YUV420P frame view.
    ///
    /// `y` must have length `width * height`.
    /// `u` and `v` must each have length `ceil(width / 2) * ceil(height / 2)`.
    pub fn new(width: u32, height: u32, y: &'a [u8], u: &'a [u8], v: &'a [u8]) -> Result<Self> {
        if width == 0 || height == 0 || width > MAX_FRAME_DIMENSION || height > MAX_FRAME_DIMENSION
        {
            return Err(Vp9Error::InvalidDimensions { width, height });
        }
        let y_len = (width as usize)
            .checked_mul(height as usize)
            .ok_or(Vp9Error::InvalidDimensions { width, height })?;
        let uv_w = width.div_ceil(2) as usize;
        let uv_h = height.div_ceil(2) as usize;
        let uv_len = uv_w
            .checked_mul(uv_h)
            .ok_or(Vp9Error::InvalidDimensions { width, height })?;
        if y.len() < y_len {
            return Err(Vp9Error::Truncated {
                needed: y_len,
                available: y.len(),
            });
        }
        if u.len() < uv_len {
            return Err(Vp9Error::Truncated {
                needed: uv_len,
                available: u.len(),
            });
        }
        if v.len() < uv_len {
            return Err(Vp9Error::Truncated {
                needed: uv_len,
                available: v.len(),
            });
        }
        Ok(Self {
            width,
            height,
            y: &y[..y_len],
            u: &u[..uv_len],
            v: &v[..uv_len],
        })
    }

    /// Creates a YUV420P frame view from a tightly packed `yuv420p` buffer.
    pub fn from_packed(width: u32, height: u32, data: &'a [u8]) -> Result<Self> {
        if width == 0 || height == 0 || width > MAX_FRAME_DIMENSION || height > MAX_FRAME_DIMENSION
        {
            return Err(Vp9Error::InvalidDimensions { width, height });
        }
        let y_len = (width as usize)
            .checked_mul(height as usize)
            .ok_or(Vp9Error::InvalidDimensions { width, height })?;
        let uv_w = width.div_ceil(2) as usize;
        let uv_h = height.div_ceil(2) as usize;
        let uv_len = uv_w
            .checked_mul(uv_h)
            .ok_or(Vp9Error::InvalidDimensions { width, height })?;
        let total = y_len
            .checked_add(uv_len * 2)
            .ok_or(Vp9Error::InvalidDimensions { width, height })?;
        if data.len() < total {
            return Err(Vp9Error::Truncated {
                needed: total,
                available: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            y: &data[..y_len],
            u: &data[y_len..y_len + uv_len],
            v: &data[y_len + uv_len..total],
        })
    }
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
fn vp9_fwht4x4_lossless(input: &[i16; 16]) -> [i32; 16] {
    fwht4x4(input)
}

/// Builds the VP9 compressed header (§6.3) for a Profile 0 lossless keyframe.
///
/// Signals:
/// - `tx_mode = ONLY_4X4` (implicit when `lossless = true`, 0 bits)
/// - `coef_probs` update flag = `false` (prob 252) for `TX_4X4`
/// - `skip_probs` update flags = `false` (prob 252) for all 3 skip contexts
pub fn build_lossless_keyframe_compressed_header() -> Vec<u8> {
    build_keyframe_compressed_header(false)
}

/// Builds the VP9 compressed header (§6.3) for a Profile 0 lossy keyframe (`tx_mode = ONLY_4X4`).
pub fn build_lossy_keyframe_compressed_header() -> Vec<u8> {
    build_keyframe_compressed_header(true)
}

fn build_keyframe_compressed_header(lossy: bool) -> Vec<u8> {
    build_keyframe_compressed_header_opts(lossy, false)
}

fn build_keyframe_compressed_header_opts(lossy: bool, tx_8x8: bool) -> Vec<u8> {
    build_keyframe_compressed_header_full(lossy, tx_8x8, DEFAULT_SKIP_PROBS)
}

fn build_keyframe_compressed_header_full(
    lossy: bool,
    tx_8x8: bool,
    skip_probs: [u8; 3],
) -> Vec<u8> {
    build_keyframe_compressed_header_full_tx(lossy, tx_8x8, false, skip_probs)
}

fn build_keyframe_compressed_header_full_tx(
    lossy: bool,
    tx_8x8: bool,
    tx_16x16: bool,
    skip_probs: [u8; 3],
) -> Vec<u8> {
    build_keyframe_compressed_header_full_tx_cp(lossy, tx_8x8, tx_16x16, skip_probs, None)
}

fn build_keyframe_compressed_header_full_tx_cp(
    lossy: bool,
    tx_8x8: bool,
    tx_16x16: bool,
    skip_probs: [u8; 3],
    coef_probs_8: Option<&crate::coef_probs::CoefProbs2D>,
) -> Vec<u8> {
    build_keyframe_compressed_header_full_tx_cp_sel(
        lossy,
        tx_8x8,
        tx_16x16,
        false,
        skip_probs,
        coef_probs_8,
    )
}

fn build_keyframe_compressed_header_full_tx_cp_sel(
    lossy: bool,
    tx_8x8: bool,
    tx_16x16: bool,
    tx_select: bool,
    skip_probs: [u8; 3],
    coef_probs_8: Option<&crate::coef_probs::CoefProbs2D>,
) -> Vec<u8> {
    build_keyframe_compressed_header_full_tx_cp_sel_16(
        lossy,
        tx_8x8,
        tx_16x16,
        tx_select,
        skip_probs,
        coef_probs_8,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_keyframe_compressed_header_full_tx_cp_sel_16(
    lossy: bool,
    tx_8x8: bool,
    tx_16x16: bool,
    tx_select: bool,
    skip_probs: [u8; 3],
    coef_probs_8: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_16: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_4: Option<&crate::coef_probs::CoefProbs2D>,
) -> Vec<u8> {
    build_keyframe_compressed_header_full_tx_cp_sel_32(
        lossy,
        tx_8x8,
        tx_16x16,
        false,
        tx_select,
        skip_probs,
        coef_probs_8,
        coef_probs_16,
        None,
        coef_probs_4,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_keyframe_compressed_header_full_tx_cp_sel_32(
    lossy: bool,
    tx_8x8: bool,
    tx_16x16: bool,
    tx_32x32: bool,
    tx_select: bool,
    skip_probs: [u8; 3],
    coef_probs_8: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_16: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_32: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_4: Option<&crate::coef_probs::CoefProbs2D>,
) -> Vec<u8> {
    write_frame_coef_probs_section(
        lossy,
        tx_8x8,
        tx_16x16,
        tx_32x32,
        tx_select,
        coef_probs_8,
        coef_probs_16,
        coef_probs_32,
        coef_probs_4,
        false,
        skip_probs,
        crate::tables::DEFAULT_INTER_MODE_PROBS,
        None,
        None,
        false,
    )
}

/// Writes the shared VP9 §6.3.3-§6.3.12 compressed-header probability-update section
/// (tx_mode through mv_probs) for both keyframes and inter frames.
#[allow(clippy::too_many_arguments)]
fn write_frame_coef_probs_section(
    lossy: bool,
    tx_8x8: bool,
    tx_16x16: bool,
    tx_32x32: bool,
    tx_select: bool,
    coef_probs_8: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_16: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_32: Option<&crate::coef_probs::CoefProbs2D>,
    coef_probs_4: Option<&crate::coef_probs::CoefProbs2D>,
    is_inter_frame: bool,
    skip_probs: [u8; 3],
    inter_mode_probs: [[u8; 3]; 7],
    mv_ctx: Option<&crate::me::NmvContext>,
    single_ref_probs: Option<&[[u8; 2]; 5]>,
    write_inter_sections: bool,
) -> Vec<u8> {
    let cap = if coef_probs_8.is_some()
        || coef_probs_16.is_some()
        || coef_probs_32.is_some()
        || coef_probs_4.is_some()
    {
        256
    } else {
        8
    };
    let mut enc = BoolEncoder::with_capacity(cap);
    if lossy {
        // VP9 §9.2.1 bool-coder marker bit (must be 0) before tx_mode.
        enc.write_bit(false);
        if tx_select {
            // VP9 §6.3.1: TX_MODE_SELECT = 4 (2 bits 0b11 + 1 bit 1).
            enc.write_lit(2, 3);
            enc.write_bit(true);
            for _ in 0..12 {
                enc.write_bool(252, false);
            }
        } else {
            // VP9 §6.3.1: tx_mode (2 bits): 0=ONLY_4X4, 1=ALLOW_8X8, 2=ALLOW_16X16, 3=ALLOW_32X32
            let mode = if tx_32x32 {
                3
            } else if tx_16x16 {
                2
            } else if tx_8x8 {
                1
            } else {
                0
            };
            enc.write_lit(2, mode);
            if mode == 3 {
                // VP9 §6.3.1: when tx_mode bits == 0b11, a trailing 0 bit selects ALLOW_32X32 (3).
                enc.write_bit(false);
            }
        }
    }
    // coef_probs update flags (VP9 §6.3.7 uses read_bit = prob 128)
    if let Some(cp) = coef_probs_4 {
        crate::coef_probs::write_coef_probs_update_4x4(&mut enc, usize::from(is_inter_frame), cp);
    } else {
        enc.write_bit(false); // TX_4X4
    }
    if tx_8x8 || tx_16x16 || tx_32x32 || tx_select {
        if let Some(cp) = coef_probs_8 {
            crate::coef_probs::write_coef_probs_update_8x8(
                &mut enc,
                usize::from(is_inter_frame),
                cp,
            );
        } else {
            enc.write_bit(false);
        }
    }
    if tx_16x16 || tx_32x32 || tx_select {
        if let Some(cp) = coef_probs_16 {
            crate::coef_probs::write_coef_probs_update_16x16(
                &mut enc,
                usize::from(is_inter_frame),
                cp,
            );
        } else {
            enc.write_bit(false);
        }
    }
    if tx_32x32 || tx_select {
        if let Some(cp) = coef_probs_32 {
            crate::coef_probs::write_coef_probs_update_32x32(
                &mut enc,
                usize::from(is_inter_frame),
                cp,
            );
        } else {
            enc.write_bit(false); // TX_32X32
        }
    }
    // skip_probs update flags (SKIP_CONTEXTS = 3, VP9 §6.3.8: diff_update_prob)
    for i in 0..3 {
        if skip_probs[i] != DEFAULT_SKIP_PROBS[i] {
            crate::prob_update::write_diff_update_prob(
                &mut enc,
                DEFAULT_SKIP_PROBS[i],
                skip_probs[i],
            );
        } else {
            enc.write_bool(252, false);
        }
    }
    if !write_inter_sections {
        let mut out = enc.finish();
        if lossy && out.len() < 4 {
            out.resize(4, 0);
        }
        return out;
    }
    // inter_mode_probs update flags (INTER_MODE_CONTEXTS = 7, 3 probs each)
    for (ctx_probs, def_probs) in inter_mode_probs
        .iter()
        .zip(crate::tables::DEFAULT_INTER_MODE_PROBS.iter())
    {
        for (&p, &def) in ctx_probs.iter().zip(def_probs.iter()) {
            if p != def {
                crate::prob_update::write_diff_update_prob(&mut enc, def, p);
            } else {
                enc.write_bool(252, false);
            }
        }
    }
    // is_inter_probs update flags (IS_INTER_CONTEXTS = 4)
    for _ in 0..4 {
        enc.write_bool(252, false);
    }
    // comp_mode is implicit SINGLE_REFERENCE because ref_frame_sign_bias is all false.
    // single_ref_probs update flags (REF_CONTEXTS = 5, 2 probs each)
    for i in 0..5 {
        for j in 0..2 {
            let def = DEFAULT_SINGLE_REF_PROBS[i][j];
            let p = single_ref_probs.map_or(def, |sr| sr[i][j]);
            if p != def {
                crate::prob_update::write_diff_update_prob(&mut enc, def, p);
            } else {
                enc.write_bool(252, false);
            }
        }
    }
    // y_mode_probs update flags (BLOCK_SIZE_GROUPS = 4, 9 probs each)
    for _ in 0..4 {
        for _ in 0..9 {
            enc.write_bool(252, false);
        }
    }
    // partition_probs update flags (16 contexts, 3 probs each)
    for _ in 0..16 {
        for _ in 0..3 {
            enc.write_bool(252, false);
        }
    }
    // mv_probs update flags (VP9 §6.3.12, 7-bit literal updates, odd probs only):
    let mv = mv_ctx;
    // 3 joint probs
    for i in 0..3 {
        if let Some(p) = mv.map(|m| m.joints[i]) {
            if p != crate::tables::DEFAULT_MV_JOINT_PROBS[i] {
                enc.write_bool(252, true);
                enc.write_lit(7, u32::from(p) >> 1);
                continue;
            }
        }
        enc.write_bool(252, false);
    }
    // 2 components: sign(1), classes(10), class0(1), bits(10)
    for c in 0..2 {
        if let Some(p) = mv.map(|m| m.sign[c]) {
            if p != crate::tables::DEFAULT_MV_SIGN_PROB[c] {
                enc.write_bool(252, true);
                enc.write_lit(7, u32::from(p) >> 1);
            } else {
                enc.write_bool(252, false);
            }
        } else {
            enc.write_bool(252, false);
        }
        for i in 0..10 {
            if let Some(p) = mv.map(|m| m.classes[c][i]) {
                if p != crate::tables::DEFAULT_MV_CLASS_PROBS[c][i] {
                    enc.write_bool(252, true);
                    enc.write_lit(7, u32::from(p) >> 1);
                    continue;
                }
            }
            enc.write_bool(252, false);
        }
        if let Some(p) = mv.map(|m| m.class0[c]) {
            if p != crate::tables::DEFAULT_MV_CLASS0_PROBS[c] {
                enc.write_bool(252, true);
                enc.write_lit(7, u32::from(p) >> 1);
            } else {
                enc.write_bool(252, false);
            }
        } else {
            enc.write_bool(252, false);
        }
        for i in 0..10 {
            if let Some(p) = mv.map(|m| m.bits[c][i]) {
                if p != crate::tables::DEFAULT_MV_BITS_PROBS[c][i] {
                    enc.write_bool(252, true);
                    enc.write_lit(7, u32::from(p) >> 1);
                    continue;
                }
            }
            enc.write_bool(252, false);
        }
    }
    // allow_high_precision_mv = false => 2 components: class0_fp(2*3=6), fp(3)
    for c in 0..2 {
        for j in 0..2 {
            for k in 0..3 {
                if let Some(p) = mv.map(|m| m.class0_fp[c][j][k]) {
                    if p != crate::tables::DEFAULT_MV_CLASS0_FP_PROBS[c][j][k] {
                        enc.write_bool(252, true);
                        enc.write_lit(7, u32::from(p) >> 1);
                        continue;
                    }
                }
                enc.write_bool(252, false);
            }
        }
        for k in 0..3 {
            if let Some(p) = mv.map(|m| m.fp[c][k]) {
                if p != crate::tables::DEFAULT_MV_FP_PROBS[c][k] {
                    enc.write_bool(252, true);
                    enc.write_lit(7, u32::from(p) >> 1);
                    continue;
                }
            }
            enc.write_bool(252, false);
        }
    }
    let mut out = enc.finish();
    if lossy && out.len() < 4 {
        // Ensure libvpx-vp9's bool reader has enough trailing zero bytes for tx_mode + flag reads.
        out.resize(4, 0);
    }
    out
}

/// Computes `DC_PRED` for a 4x4 block at `(x0, y0)` from already-reconstructed neighbors
/// inside a padded plane buffer of stride `stride`.
#[inline]
fn dc_pred_4x4(plane: &[u8], stride: usize, x0: usize, y0: usize) -> u8 {
    let has_above = y0 > 0;
    let has_left = x0 > 0;
    if has_above && has_left {
        let above_row = (y0 - 1) * stride + x0;
        let mut sum = 0u32;
        for i in 0..4 {
            sum += u32::from(plane[above_row + i]);
            sum += u32::from(plane[(y0 + i) * stride + (x0 - 1)]);
        }
        ((sum + 4) >> 3) as u8
    } else if has_above {
        let above_row = (y0 - 1) * stride + x0;
        let mut sum = 0u32;
        for i in 0..4 {
            sum += u32::from(plane[above_row + i]);
        }
        ((sum + 2) >> 2) as u8
    } else if has_left {
        let mut sum = 0u32;
        for i in 0..4 {
            sum += u32::from(plane[(y0 + i) * stride + (x0 - 1)]);
        }
        ((sum + 2) >> 2) as u8
    } else {
        128
    }
}

/// Copies a source plane of size `(src_w, src_h)` into an edge-replicated buffer of size
/// `(dst_w, dst_h)`.
fn pad_plane(src: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dst_w * dst_h];
    for y in 0..dst_h {
        let sy = y.min(src_h - 1);
        let src_row = &src[sy * src_w..(sy + 1) * src_w];
        let dst_row = &mut dst[y * dst_w..(y + 1) * dst_w];
        dst_row[..src_w].copy_from_slice(src_row);
        if dst_w > src_w {
            let edge = src_row[src_w - 1];
            dst_row[src_w..].fill(edge);
        }
    }
    dst
}

/// Encodes category extra bits MSB-first using VP9 spec probabilities.
#[inline]
fn write_extra_bits(enc: &mut BoolEncoder, cat: usize, offset: u32) {
    let probs = CAT_PROBS[cat];
    let n = probs.len();
    for (i, &p) in probs.iter().enumerate() {
        let bit = ((offset >> (n - 1 - i)) & 1) != 0;
        enc.write_bool(p, bit);
    }
}

/// Computes VP9 §9.3.1 coefficient token context from `token_cache` for a 4x4 grid position.
#[inline]
pub(crate) fn coef_ctx_4x4(token_cache: &[usize; 16], scan_pos: usize) -> usize {
    let r = scan_pos / 4;
    let col = scan_pos % 4;
    if r == 0 {
        token_cache[scan_pos - 1]
    } else if col == 0 {
        token_cache[scan_pos - 4]
    } else {
        (1 + token_cache[scan_pos - 1] + token_cache[scan_pos - 4]) >> 1
    }
}

/// Encodes a single 4x4 transform block's coefficients using VP9 §9.3 token coding.
///
/// Returns `1` if the block contains at least one non-zero coefficient, else `0`.
#[inline]
fn encode_block_coeffs_4x4(
    enc: &mut BoolEncoder,
    coeffs_row_major: &[i32; 16],
    probs: &[[[u8; 3]; 6]],
    init_ctx: usize,
) -> u8 {
    let mut scanned = [0i32; 16];
    let mut eob = 0usize;
    for (i, &scan_pos) in SCAN_4X4.iter().enumerate() {
        let v = coeffs_row_major[scan_pos];
        scanned[i] = v;
        if v != 0 {
            eob = i + 1;
        }
    }

    let model_table = probs;
    let mut token_cache = [0usize; 16];
    let mut skip_eob = false;

    for (c, &v) in scanned.iter().enumerate() {
        let scan_pos = SCAN_4X4[c];
        let band = COEF_BAND_4X4[c];
        let ctx = if c == 0 {
            init_ctx
        } else {
            coef_ctx_4x4(&token_cache, scan_pos)
        };
        let model = &model_table[band][ctx];

        if !skip_eob {
            if c == eob {
                // EOB_TOKEN
                enc.write_bool(model[0], false);
                break;
            }
            // Not EOB
            enc.write_bool(model[0], true);
        }

        if v == 0 {
            // ZERO_TOKEN
            enc.write_bool(model[1], false);
            token_cache[scan_pos] = PT_ENERGY_CLASS[0];
            skip_eob = true;
            continue;
        }

        // Non-zero coefficient
        enc.write_bool(model[1], true);
        skip_eob = false;

        let abs_v = v.unsigned_abs();
        let energy_class;
        if abs_v == 1 {
            // ONE_TOKEN
            enc.write_bool(model[2], false);
            energy_class = PT_ENERGY_CLASS[1];
        } else {
            // More than ONE: extend model[2] via PARETO8_FULL
            enc.write_bool(model[2], true);
            let p = &PARETO8_FULL[(model[2] as usize) - 1];
            if abs_v <= 4 {
                // LOW_VAL branch = false
                enc.write_bool(p[0], false);
                if abs_v == 2 {
                    // TWO_TOKEN
                    enc.write_bool(p[1], false);
                    energy_class = PT_ENERGY_CLASS[2];
                } else {
                    enc.write_bool(p[1], true);
                    // THREE_TOKEN (false) or FOUR_TOKEN (true)
                    enc.write_bool(p[2], abs_v == 4);
                    energy_class = PT_ENERGY_CLASS[3];
                }
            } else {
                // HIGH_LOW branch = true
                enc.write_bool(p[0], true);
                if abs_v <= 10 {
                    // CAT_ONE branch = false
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
                    // CAT_THREEFOUR branch = true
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
                            enc.write_bool(p[7], true);
                            write_extra_bits(enc, 6, abs_v - 67);
                            energy_class = PT_ENERGY_CLASS[10];
                        }
                    }
                }
            }
        }

        // Sign bit (equiprobable)
        enc.write_bit(v < 0);
        token_cache[scan_pos] = energy_class;
    }

    u8::from(eob > 0)
}

/// Computes `fwht4x4` coefficients for all in-bounds 4x4 blocks inside a superblock plane.
/// Returns `true` if any coefficient in the region is non-zero.
#[allow(clippy::too_many_arguments)]
fn compute_sb_plane_coeffs(
    plane: &[u8],
    stride: usize,
    x_start: usize,
    y_start: usize,
    blocks_w: usize,
    blocks_h: usize,
    out_coeffs: &mut Vec<[i32; 16]>,
) -> bool {
    let mut any_nz = false;
    out_coeffs.clear();
    out_coeffs.reserve(blocks_w * blocks_h);

    for by in 0..blocks_h {
        let y0 = y_start + by * 4;
        for bx in 0..blocks_w {
            let x0 = x_start + bx * 4;
            let pred = i16::from(dc_pred_4x4(plane, stride, x0, y0));
            let mut res = [0i16; 16];
            let mut all_zero = true;
            for r in 0..4 {
                let row_off = (y0 + r) * stride + x0;
                for c in 0..4 {
                    let v = i16::from(plane[row_off + c]) - pred;
                    res[r * 4 + c] = v;
                    if v != 0 {
                        all_zero = false;
                    }
                }
            }
            if all_zero {
                out_coeffs.push([0i32; 16]);
            } else {
                any_nz = true;
                out_coeffs.push(vp9_fwht4x4_lossless(&res));
            }
        }
    }
    any_nz
}

/// Encodes a single VP9 Profile 0 8-bit 4:2:0 intra-only lossless keyframe.
///
/// Produces a real FFmpeg- and libvpx-decodable VP9 keyframe for arbitrary YUV420P frames:
/// - Uncompressed header (§6.2): Profile 0, 8-bit, 4:2:0, BT.601, `base_q_idx = 0` (lossless),
///   loop filter disabled, single tile.
/// - Compressed header (§6.3): implicit `tx_mode = ONLY_4X4`, default `coef_probs` and
///   default `skip_probs` (no probability updates).
/// - Tile data (§6.4): leading `0` marker bit, `BLOCK_64X64` `PARTITION_NONE`, `y_mode = DC_PRED`,
///   `uv_mode = DC_PRED`, `skip = 1` fast path for zero-residual superblocks, and exact VP9 §9.3
///   4x4 WHT coefficient token coding for non-zero superblocks.
pub fn encode_intra_keyframe(frame: &Yuv420Frame<'_>) -> Result<Vec<u8>> {
    validate_encode_frame(frame)?;
    let comp_bytes = build_lossless_keyframe_compressed_header();
    if comp_bytes.len() > usize::from(u16::MAX) {
        return Err(Vp9Error::Unsupported("compressed header exceeds u16::MAX"));
    }

    let hdr = UncompressedFrameHeader {
        profile: 0,
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        frame_type: FrameType::KeyFrame,
        show_frame: true,
        error_resilient_mode: true,
        intra_only: false,
        reset_frame_context: 0,
        color_config: ColorConfig {
            bit_depth: 8,
            color_space: ColorSpace::Bt601,
            color_range: ColorRange::Limited,
            subsampling_x: 1,
            subsampling_y: 1,
        },
        refresh_frame_flags: 0xFF,
        ref_frame_idx: [0; 3],
        ref_frame_sign_bias: [false; 3],
        frame_size_from_ref: None,
        width: frame.width,
        height: frame.height,
        render_and_frame_size_different: false,
        render_width: frame.width,
        render_height: frame.height,
        allow_high_precision_mv: false,
        interpolation_filter: InterpolationFilter::EightTap,
        refresh_frame_context: false,
        frame_parallel_decoding_mode: true,
        frame_context_idx: 0,
        loop_filter: LoopFilterParams {
            level: 0,
            sharpness: 0,
            delta_enabled: false,
            delta_update: false,
            ref_deltas: [None; 4],
            mode_deltas: [None; 2],
        },
        quantizer: QuantizationParams {
            base_q_idx: 0,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        },
        segmentation: SegmentationParams::default(),
        tile_cols_log2: 0,
        tile_rows_log2: 0,
        header_size_in_bytes: u16::try_from(comp_bytes.len())
            .map_err(|_| Vp9Error::Unsupported("compressed header exceeds u16::MAX"))?,
        uncompressed_header_bytes: 0,
    };

    let mi_cols = frame.width.div_ceil(8) as usize;
    let mi_rows = frame.height.div_ceil(8) as usize;
    let sb_cols = mi_cols.div_ceil(8);
    let sb_rows = mi_rows.div_ceil(8);

    let y_stride = mi_cols * 8;
    let y_padded_h = mi_rows * 8;
    let uv_src_w = frame.width.div_ceil(2) as usize;
    let uv_src_h = frame.height.div_ceil(2) as usize;
    let uv_stride = mi_cols * 4;
    let uv_padded_h = mi_rows * 4;

    let y_plane = pad_plane(
        frame.y,
        frame.width as usize,
        frame.height as usize,
        y_stride,
        y_padded_h,
    );
    let u_plane = pad_plane(frame.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let v_plane = pad_plane(frame.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);

    let mut te = TileEncoder::new(
        mi_cols,
        mi_rows,
        y_stride,
        uv_stride,
        &y_plane,
        &u_plane,
        &v_plane,
        None,
        sb_cols * sb_rows * 64 + 64,
    );
    for sb_r in 0..sb_rows {
        for sb_c in 0..sb_cols {
            te.encode_superblock(sb_r, sb_c);
        }
    }
    let tile_bytes = te.finish();
    let mut out = write_uncompressed_header(&hdr)?;
    out.extend_from_slice(&comp_bytes);
    out.extend_from_slice(&tile_bytes);
    Ok(out)
}

/// Encodes one or more YUV420P frames into a single VP9 IVF container buffer.
pub fn encode_ivf_keyframes(
    frames: &[Yuv420Frame<'_>],
    timebase_den: u32,
    timebase_num: u32,
) -> Result<Vec<u8>> {
    if frames.is_empty() {
        return Err(Vp9Error::Unsupported("at least one frame is required"));
    }
    let width = frames[0].width;
    let height = frames[0].height;
    for f in frames {
        if f.width != width || f.height != height {
            return Err(Vp9Error::InvalidDimensions {
                width: f.width,
                height: f.height,
            });
        }
    }
    let mut encoded: Vec<Vec<u8>> = Vec::with_capacity(frames.len());
    #[cfg(not(target_arch = "wasm32"))]
    if frames.len() > 1 {
        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(frames.len());
        let chunk_size = frames.len().div_ceil(workers);
        let mut results: Vec<Result<Vec<u8>>> = (0..frames.len()).map(|_| Ok(Vec::new())).collect();
        std::thread::scope(|s| {
            for (res_chunk, frm_chunk) in results
                .chunks_mut(chunk_size)
                .zip(frames.chunks(chunk_size))
            {
                s.spawn(move || {
                    for (slot, f) in res_chunk.iter_mut().zip(frm_chunk.iter()) {
                        *slot = encode_intra_keyframe(f);
                    }
                });
            }
        });
        for item in results {
            encoded.push(item?);
        }
    } else {
        encoded.push(encode_intra_keyframe(&frames[0])?);
    }
    #[cfg(target_arch = "wasm32")]
    for f in frames {
        encoded.push(encode_intra_keyframe(f)?);
    }
    let refs: Vec<(u64, &[u8])> = encoded
        .iter()
        .enumerate()
        .map(|(i, b)| (i as u64, b.as_slice()))
        .collect();
    mux_ivf(
        width as u16,
        height as u16,
        timebase_den,
        timebase_num,
        &refs,
    )
}

/// Reference CPU analysis pass returning a pixel-free [`crate::backend::FrameAnalysis`]
/// plus the reconstructed reference frame (matching `encode_*_lossy_cfg`).
pub(crate) fn analyze_frame_cpu(
    frame: &Yuv420Frame<'_>,
    prev_rec: Option<&Yuv420Frame<'_>>,
    cfg: LossyConfig,
) -> Result<(crate::backend::FrameAnalysis, Yuv420Buf)> {
    validate_encode_frame(frame)?;
    validate_lossy_cfg(cfg)?;
    if let Some(prev) = prev_rec {
        validate_encode_frame(prev)?;
    }
    let q_idx = cfg.q_idx;
    if q_idx == 0 {
        return Err(Vp9Error::InvalidParameter(
            "analyze_frame_cpu requires lossy q_idx in 1..=255",
        ));
    }
    let is_inter = prev_rec.is_some();
    if let Some(prev) = prev_rec {
        if frame.width != prev.width || frame.height != prev.height {
            return Err(Vp9Error::InvalidDimensions {
                width: frame.width,
                height: frame.height,
            });
        }
    }
    let mi_cols = frame.width.div_ceil(8) as usize;
    let mi_rows = frame.height.div_ceil(8) as usize;
    let sb_cols = mi_cols.div_ceil(8);
    let sb_rows = mi_rows.div_ceil(8);
    let y_stride = mi_cols * 8;
    let y_padded_h = mi_rows * 8;
    let uv_src_w = frame.width.div_ceil(2) as usize;
    let uv_src_h = frame.height.div_ceil(2) as usize;
    let uv_stride = mi_cols * 4;
    let uv_padded_h = mi_rows * 4;
    let y_plane = pad_plane(
        frame.y,
        frame.width as usize,
        frame.height as usize,
        y_stride,
        y_padded_h,
    );
    let u_plane = pad_plane(frame.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let v_plane = pad_plane(frame.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let (prev_y, prev_u, prev_v) = match prev_rec {
        Some(prev) => (
            Some(pad_plane(
                prev.y,
                prev.width as usize,
                prev.height as usize,
                y_stride,
                y_padded_h,
            )),
            Some(pad_plane(
                prev.u,
                uv_src_w,
                uv_src_h,
                uv_stride,
                uv_padded_h,
            )),
            Some(pad_plane(
                prev.v,
                uv_src_w,
                uv_src_h,
                uv_stride,
                uv_padded_h,
            )),
        ),
        None => (None, None, None),
    };
    let mut rec_y = vec![128u8; y_stride * y_padded_h];
    let mut rec_u = vec![128u8; uv_stride * uv_padded_h];
    let mut rec_v = vec![128u8; uv_stride * uv_padded_h];
    let prev_tuple = match (prev_y.as_deref(), prev_u.as_deref(), prev_v.as_deref()) {
        (Some(py), Some(pu), Some(pv)) => Some((py, pu, pv)),
        _ => None,
    };

    let mut te = TileEncoder::new_lossy_cfg(
        mi_cols,
        mi_rows,
        y_stride,
        uv_stride,
        &y_plane,
        &u_plane,
        &v_plane,
        &mut rec_y,
        &mut rec_u,
        &mut rec_v,
        prev_tuple,
        q_idx,
        cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select,
        sb_cols * sb_rows * 48 + 64,
    );
    te.tx_16x16 = cfg.tx_16x16 && !cfg.tx_select;
    te.tx_32x32 = cfg.tx_32x32;
    te.tx_select = cfg.tx_select;
    te.intra_modes = cfg.intra_modes;
    te.adaptive_split = cfg.adaptive_split;
    te.allow_8x8_split =
        cfg.adaptive_split && cfg.split_8x8 && cfg.inter_me && q_idx > 0 && te.is_inter_frame;
    if cfg.intra_modes {
        te.y_mode_mi = vec![crate::intra::INTRA_DC; mi_cols * mi_rows];
    }
    if cfg.tx_32x32 {
        te.y_coeffs_32 = Vec::with_capacity(4);
        te.u_coeffs_32 = Vec::with_capacity(1);
        te.v_coeffs_32 = Vec::with_capacity(1);
    }
    if cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select {
        te.y_coeffs_16 = Vec::with_capacity(16);
        te.u_coeffs_16 = Vec::with_capacity(4);
        te.v_coeffs_16 = Vec::with_capacity(4);
        te.tx_size_mi = vec![0u8; mi_cols * mi_rows];
        te.skip_mi = vec![false; mi_cols * mi_rows];
    }
    if is_inter {
        te.inter_me = cfg.inter_me;
        te.subpel_me = cfg.subpel_me;
        te.fast_me = cfg.fast_me;
        te.allow_intra_fallback = cfg.inter_me && q_idx > 0;
        if te.allow_intra_fallback && te.ref_mi.is_empty() {
            te.ref_mi = vec![0u8; mi_cols * mi_rows];
        }
    }
    te.record_cache = Some(Pass1Cache::default());
    te.skip_tile_coding = true;
    for sb_r in 0..sb_rows {
        for sb_c in 0..sb_cols {
            te.encode_superblock(sb_r, sb_c);
        }
    }
    let (_, te_bs, te_skip, te_tx_size, _, _, _, te_cache, _, _) = te.finish_with_meta_and_cache();
    if cfg.loop_filter_level > 0 {
        crate::loopfilter::apply_loop_filter_tx(
            &mut rec_y,
            y_stride,
            &mut rec_u,
            &mut rec_v,
            uv_stride,
            mi_cols,
            mi_rows,
            &te_bs,
            is_inter.then_some(te_skip.as_slice()),
            if te_tx_size.is_empty() {
                None
            } else {
                Some(&te_tx_size)
            },
            cfg.loop_filter_level.min(63),
            0,
            cfg.tx_8x8,
        );
    }
    let rec = unpad_yuv420(
        frame.width,
        frame.height,
        &rec_y,
        y_stride,
        &rec_u,
        &rec_v,
        uv_stride,
    );
    let cache = te_cache.expect("pass1 cache recorded");
    let mut blocks = Vec::with_capacity(cache.blocks.len());
    for (i, &(my, mx, ny, nu, nv, tx_code)) in cache.blocks.iter().enumerate() {
        let (ym, uvm) = cache.modes.get(i).copied().unwrap_or((0, 0));
        blocks.push(crate::backend::BlockDecision {
            mv_y_q8: my as i32,
            mv_x_q8: mx as i32,
            nz_y: ny,
            nz_u: nu,
            nz_v: nv,
            has_inter_ref: tx_code == 2,
            tx_32: tx_code == 3,
            is_intra: is_inter && cache.ref_ids.get(i).copied() == Some(0),
            y_mode: ym,
            uv_mode: uvm,
        });
    }
    let analysis = crate::backend::FrameAnalysis {
        width: frame.width,
        height: frame.height,
        is_keyframe: !is_inter,
        cfg,
        mi_cols,
        mi_rows,
        splits: cache.splits,
        blocks,
        y_coeffs_32: cache.y_32,
        u_coeffs_32: cache.u_32,
        v_coeffs_32: cache.v_32,
        y_coeffs_16: cache.y_16,
        u_coeffs_16: cache.u_16,
        v_coeffs_16: cache.v_16,
        y_coeffs_8: cache.y_8,
        u_coeffs_8: cache.u_8,
        v_coeffs_8: cache.v_8,
        y_coeffs_4: cache.y_4,
        u_coeffs_4: cache.u_4,
        v_coeffs_4: cache.v_4,
    };
    Ok((analysis, rec))
}

/// Encodes a pixel-free [`crate::backend::FrameAnalysis`] into a VP9 Profile 0 packet
/// using `vp9rs-core`'s adaptive entropy coder (no pixel plane reads).
pub(crate) fn encode_frame_from_cache(analysis: &crate::backend::FrameAnalysis) -> Result<Vec<u8>> {
    let blocks = analysis
        .blocks
        .iter()
        .map(|b| {
            let tx_code: u8 = if b.tx_32 {
                3
            } else if b.has_inter_ref {
                2
            } else {
                0
            };
            (
                b.mv_y_q8 as isize,
                b.mv_x_q8 as isize,
                b.nz_y,
                b.nz_u,
                b.nz_v,
                tx_code,
            )
        })
        .collect();
    let mut modes = Vec::new();
    if analysis.cfg.intra_modes {
        modes.reserve(analysis.blocks.len());
        for b in &analysis.blocks {
            modes.push((b.y_mode, b.uv_mode));
        }
    }
    let ref_ids: Vec<u8> = if analysis.is_keyframe {
        Vec::new()
    } else {
        analysis
            .blocks
            .iter()
            .map(|b| u8::from(!b.is_intra))
            .collect()
    };
    let cache = Pass1Cache {
        blocks,
        ref_ids,
        splits: analysis.splits.clone(),
        modes,
        y_32: analysis.y_coeffs_32.clone(),
        u_32: analysis.u_coeffs_32.clone(),
        v_32: analysis.v_coeffs_32.clone(),
        y_16: analysis.y_coeffs_16.clone(),
        u_16: analysis.u_coeffs_16.clone(),
        v_16: analysis.v_coeffs_16.clone(),
        y_8: analysis.y_coeffs_8.clone(),
        u_8: analysis.u_coeffs_8.clone(),
        v_8: analysis.v_coeffs_8.clone(),
        y_4: analysis.y_coeffs_4.clone(),
        u_4: analysis.u_coeffs_4.clone(),
        v_4: analysis.v_coeffs_4.clone(),
        ..Pass1Cache::default()
    };
    encode_frame_from_cache_inner(
        analysis.width,
        analysis.height,
        analysis.is_keyframe,
        analysis.cfg,
        analysis.mi_cols,
        analysis.mi_rows,
        cache,
    )
}

/// Zero-copy owned variant: moves all coefficient vectors directly into Pass1Cache without cloning.
pub(crate) fn encode_frame_from_cache_owned(
    analysis: crate::backend::FrameAnalysis,
) -> Result<Vec<u8>> {
    let blocks = analysis
        .blocks
        .iter()
        .map(|b| {
            let tx_code: u8 = if b.tx_32 {
                3
            } else if b.has_inter_ref {
                2
            } else {
                0
            };
            (
                b.mv_y_q8 as isize,
                b.mv_x_q8 as isize,
                b.nz_y,
                b.nz_u,
                b.nz_v,
                tx_code,
            )
        })
        .collect();
    let mut modes = Vec::new();
    if analysis.cfg.intra_modes {
        modes.reserve(analysis.blocks.len());
        for b in &analysis.blocks {
            modes.push((b.y_mode, b.uv_mode));
        }
    }
    let ref_ids: Vec<u8> = if analysis.is_keyframe {
        Vec::new()
    } else {
        analysis
            .blocks
            .iter()
            .map(|b| u8::from(!b.is_intra))
            .collect()
    };
    let cache = Pass1Cache {
        blocks,
        ref_ids,
        splits: analysis.splits,
        modes,
        y_32: analysis.y_coeffs_32,
        u_32: analysis.u_coeffs_32,
        v_32: analysis.v_coeffs_32,
        y_16: analysis.y_coeffs_16,
        u_16: analysis.u_coeffs_16,
        v_16: analysis.v_coeffs_16,
        y_8: analysis.y_coeffs_8,
        u_8: analysis.u_coeffs_8,
        v_8: analysis.v_coeffs_8,
        y_4: analysis.y_coeffs_4,
        u_4: analysis.u_coeffs_4,
        v_4: analysis.v_coeffs_4,
        ..Pass1Cache::default()
    };
    encode_frame_from_cache_inner(
        analysis.width,
        analysis.height,
        analysis.is_keyframe,
        analysis.cfg,
        analysis.mi_cols,
        analysis.mi_rows,
        cache,
    )
}

fn encode_frame_from_cache_inner(
    width: u32,
    height: u32,
    is_keyframe: bool,
    cfg: LossyConfig,
    mi_cols: usize,
    mi_rows: usize,
    cache: Pass1Cache,
) -> Result<Vec<u8>> {
    let q_idx = cfg.q_idx;
    let sb_cols = mi_cols.div_ceil(8);
    let sb_rows = mi_rows.div_ceil(8);
    let y_stride = mi_cols * 8;
    let uv_stride = mi_cols * 4;
    let tx_any = cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select;
    let has_4x4 = !cache.y_4.is_empty() || !cache.u_4.is_empty() || !cache.v_4.is_empty();

    let build_hdr = |comp_len: usize| -> UncompressedFrameHeader {
        if is_keyframe {
            UncompressedFrameHeader {
                profile: 0,
                show_existing_frame: false,
                frame_to_show_map_idx: 0,
                frame_type: FrameType::KeyFrame,
                show_frame: true,
                error_resilient_mode: true,
                intra_only: false,
                reset_frame_context: 0,
                color_config: ColorConfig {
                    bit_depth: 8,
                    color_space: ColorSpace::Bt601,
                    color_range: ColorRange::Limited,
                    subsampling_x: 1,
                    subsampling_y: 1,
                },
                refresh_frame_flags: 0xFF,
                ref_frame_idx: [0; 3],
                ref_frame_sign_bias: [false; 3],
                frame_size_from_ref: None,
                width,
                height,
                render_and_frame_size_different: false,
                render_width: width,
                render_height: height,
                allow_high_precision_mv: false,
                interpolation_filter: InterpolationFilter::EightTap,
                refresh_frame_context: false,
                frame_parallel_decoding_mode: true,
                frame_context_idx: 0,
                loop_filter: LoopFilterParams {
                    level: cfg.loop_filter_level.min(63),
                    sharpness: 0,
                    delta_enabled: false,
                    delta_update: false,
                    ref_deltas: [None; 4],
                    mode_deltas: [None; 2],
                },
                quantizer: QuantizationParams {
                    base_q_idx: q_idx,
                    delta_q_y_dc: 0,
                    delta_q_uv_dc: 0,
                    delta_q_uv_ac: 0,
                },
                segmentation: SegmentationParams::default(),
                tile_cols_log2: 0,
                tile_rows_log2: 0,
                header_size_in_bytes: comp_len as u16,
                uncompressed_header_bytes: 0,
            }
        } else {
            UncompressedFrameHeader {
                profile: 0,
                show_existing_frame: false,
                frame_to_show_map_idx: 0,
                frame_type: FrameType::InterFrame,
                show_frame: true,
                error_resilient_mode: true,
                intra_only: false,
                reset_frame_context: 0,
                color_config: ColorConfig {
                    bit_depth: 8,
                    color_space: ColorSpace::Bt601,
                    color_range: ColorRange::Limited,
                    subsampling_x: 1,
                    subsampling_y: 1,
                },
                refresh_frame_flags: 0xFF,
                ref_frame_idx: [0, 0, 0],
                ref_frame_sign_bias: [false; 3],
                frame_size_from_ref: Some(0),
                width,
                height,
                render_and_frame_size_different: false,
                render_width: width,
                render_height: height,
                allow_high_precision_mv: false,
                interpolation_filter: InterpolationFilter::EightTap,
                refresh_frame_context: false,
                frame_parallel_decoding_mode: true,
                frame_context_idx: 0,
                loop_filter: LoopFilterParams {
                    level: cfg.loop_filter_level.min(63),
                    sharpness: 0,
                    delta_enabled: false,
                    delta_update: false,
                    ref_deltas: [None; 4],
                    mode_deltas: [None; 2],
                },
                quantizer: QuantizationParams {
                    base_q_idx: q_idx,
                    delta_q_y_dc: 0,
                    delta_q_uv_dc: 0,
                    delta_q_uv_ac: 0,
                },
                segmentation: SegmentationParams::default(),
                tile_cols_log2: 0,
                tile_rows_log2: 0,
                header_size_in_bytes: comp_len as u16,
                uncompressed_header_bytes: 0,
            }
        }
    };

    let make_replay = |c: Pass1Cache,
                       skip: [u8; 3],
                       c8: Option<crate::coef_probs::CoefProbs2D>,
                       c16: Option<crate::coef_probs::CoefProbs2D>,
                       c32: Option<crate::coef_probs::CoefProbs2D>,
                       c4: Option<crate::coef_probs::CoefProbs2D>,
                       im: [[u8; 3]; 7],
                       mv: crate::me::NmvContext| {
        let mut te = TileEncoder::new_replay(
            mi_cols,
            mi_rows,
            y_stride,
            uv_stride,
            &[],
            &[],
            &[],
            !is_keyframe,
            q_idx,
            tx_any,
            cfg.inter_me && !is_keyframe,
            skip,
            c8,
            im,
            mv,
            c,
            sb_cols * sb_rows * 48 + 64,
        );
        te.coef_probs_16 = c16;
        te.coef_probs_32 = c32;
        te.coef_probs_4 = c4;
        te.tx_16x16 = cfg.tx_16x16 && !cfg.tx_select;
        te.tx_32x32 = cfg.tx_32x32;
        te.tx_select = cfg.tx_select;
        te.intra_modes = cfg.intra_modes;
        te.adaptive_split = cfg.adaptive_split;
        te.allow_8x8_split =
            cfg.adaptive_split && cfg.split_8x8 && cfg.inter_me && q_idx > 0 && te.is_inter_frame;
        te.allow_intra_fallback = te.is_inter_frame && cfg.inter_me && q_idx > 0;
        if te.allow_intra_fallback && te.ref_mi.is_empty() {
            te.ref_mi = vec![0u8; mi_cols * mi_rows];
        }
        if cfg.intra_modes {
            te.y_mode_mi = vec![crate::intra::INTRA_DC; mi_cols * mi_rows];
        }
        if cfg.tx_32x32 {
            te.y_coeffs_32 = Vec::with_capacity(4);
            te.u_coeffs_32 = Vec::with_capacity(1);
            te.v_coeffs_32 = Vec::with_capacity(1);
        }
        if cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select {
            te.y_coeffs_16 = Vec::with_capacity(16);
            te.u_coeffs_16 = Vec::with_capacity(4);
            te.v_coeffs_16 = Vec::with_capacity(4);
        }
        if cfg.tx_select || cfg.tx_16x16 || cfg.tx_32x32 {
            te.tx_size_mi = vec![0u8; mi_cols * mi_rows];
        }
        te.bs_mi_map = vec![0u8; mi_cols * mi_rows];
        te.skip_mi = vec![false; mi_cols * mi_rows];
        te
    };

    // Counting replay pass (pixel-free) with default probabilities.
    let mut te1 = make_replay(
        cache,
        DEFAULT_SKIP_PROBS,
        None,
        None,
        None,
        None,
        crate::tables::DEFAULT_INTER_MODE_PROBS,
        crate::me::NmvContext::default(),
    );
    if cfg.adaptive_probs {
        te1.skip_tile_coding = true;
        te1.mv_counts = Some(crate::me::MvCounts::default());
        if cfg.tx_8x8 || cfg.tx_select {
            te1.coef_counts_8 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
        }
        if cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select {
            te1.coef_counts_16 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
        }
        if cfg.tx_32x32 {
            te1.coef_counts_32 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
        }
        if has_4x4 {
            te1.coef_counts_4 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
        }
    }
    for sb_r in 0..sb_rows {
        for sb_c in 0..sb_cols {
            te1.encode_superblock(sb_r, sb_c);
        }
    }
    let replay_cache = te1.replay_cache.take().expect("replay cache preserved");
    let te_counts_32 = te1.coef_counts_32.take();
    let (
        tile_default,
        te_bs,
        te_skip,
        _te_tx_size,
        te_counts_8,
        te_counts_16,
        te_counts_4,
        _rec,
        im_counts,
        mv_counts,
    ) = te1.finish_with_meta_and_cache();

    let (tile_bytes, comp_bytes) = if !cfg.adaptive_probs {
        let comp = if is_keyframe {
            build_keyframe_compressed_header_full_tx_cp_sel_32(
                true,
                tx_any,
                cfg.tx_16x16,
                cfg.tx_32x32,
                cfg.tx_select,
                DEFAULT_SKIP_PROBS,
                None,
                None,
                None,
                None,
            )
        } else {
            build_inter_compressed_header_full_tx_cp_sel_32(
                true,
                tx_any,
                cfg.tx_16x16,
                cfg.tx_32x32,
                cfg.tx_select,
                DEFAULT_SKIP_PROBS,
                None,
                None,
                None,
                None,
                crate::tables::DEFAULT_INTER_MODE_PROBS,
                None,
            )
        };
        (tile_default, comp)
    } else if is_keyframe {
        let c8 = te_counts_8
            .as_deref()
            .and_then(|c| crate::coef_probs::optimize_coef_probs_8x8(c, 0));
        let c16 = te_counts_16
            .as_deref()
            .and_then(|c| crate::coef_probs::optimize_coef_probs_16x16(c, 0));
        let c32 = te_counts_32
            .as_deref()
            .and_then(|c| crate::coef_probs::optimize_coef_probs_32x32(c, 0));
        let c4 = te_counts_4
            .as_deref()
            .and_then(|c| crate::coef_probs::optimize_coef_probs_4x4(c, 0));
        let comp = build_keyframe_compressed_header_full_tx_cp_sel_32(
            true,
            tx_any,
            cfg.tx_16x16,
            cfg.tx_32x32,
            cfg.tx_select,
            DEFAULT_SKIP_PROBS,
            c8.as_ref(),
            c16.as_ref(),
            c32.as_ref(),
            c4.as_ref(),
        );
        if c8.is_some() || c16.is_some() || c32.is_some() || c4.is_some() {
            let mut te2 = make_replay(
                replay_cache,
                DEFAULT_SKIP_PROBS,
                c8,
                c16,
                c32,
                c4,
                crate::tables::DEFAULT_INTER_MODE_PROBS,
                crate::me::NmvContext::default(),
            );
            for sb_r in 0..sb_rows {
                for sb_c in 0..sb_cols {
                    te2.encode_superblock(sb_r, sb_c);
                }
            }
            (te2.finish(), comp)
        } else {
            let mut te2 = make_replay(
                replay_cache,
                DEFAULT_SKIP_PROBS,
                None,
                None,
                None,
                None,
                crate::tables::DEFAULT_INTER_MODE_PROBS,
                crate::me::NmvContext::default(),
            );
            for sb_r in 0..sb_rows {
                for sb_c in 0..sb_cols {
                    te2.encode_superblock(sb_r, sb_c);
                }
            }
            (te2.finish(), comp)
        }
    } else {
        let mut counts = [[0u32; 2]; 3];
        let mut above_s = vec![0u8; mi_cols];
        for sb_r in 0..sb_rows {
            let mut left_s = [0u8; 8];
            for sb_c in 0..sb_cols {
                let mut visit = [(sb_r * 8, sb_c * 8, 8usize); 64];
                let mut sp = 1usize;
                while sp > 0 {
                    sp -= 1;
                    let (mr, mc, bs) = visit[sp];
                    if mr >= mi_rows || mc >= mi_cols {
                        continue;
                    }
                    let split = bs > 1
                        && (mr + bs > mi_rows
                            || mc + bs > mi_cols
                            || (te_bs[mr * mi_cols + mc] as usize) < bs);
                    if split {
                        let h = bs / 2;
                        visit[sp] = (mr + h, mc + h, h);
                        visit[sp + 1] = (mr + h, mc, h);
                        visit[sp + 2] = (mr, mc + h, h);
                        visit[sp + 3] = (mr, mc, h);
                        sp += 4;
                    } else {
                        let s = te_skip[mr * mi_cols + mc];
                        let a = if mr > 0 { above_s[mc] } else { 0 };
                        let l = if mc > 0 { left_s[mr % 8] } else { 0 };
                        counts[usize::from(a + l)][usize::from(s)] += 1;
                        let sb_v = u8::from(s);
                        let ec = (mc + bs).min(mi_cols);
                        let er = (mr + bs).min(mi_rows);
                        above_s[mc..ec].fill(sb_v);
                        left_s[mr % 8..(er - sb_r * 8).min(8)].fill(sb_v);
                    }
                }
            }
        }
        let mut new_skip = DEFAULT_SKIP_PROBS;
        let mut changed = false;
        for i in 0..3 {
            if let Some(p) = crate::prob_update::choose_updated_prob(
                counts[i][0],
                counts[i][1],
                DEFAULT_SKIP_PROBS[i],
                2.0,
            ) {
                new_skip[i] = p;
                changed = true;
            }
        }
        let c8 = te_counts_8
            .as_deref()
            .and_then(|c| crate::coef_probs::optimize_coef_probs_8x8(c, 1));
        let c16 = te_counts_16
            .as_deref()
            .and_then(|c| crate::coef_probs::optimize_coef_probs_16x16(c, 1));
        let c32 = te_counts_32
            .as_deref()
            .and_then(|c| crate::coef_probs::optimize_coef_probs_32x32(c, 1));
        let c4 = te_counts_4
            .as_deref()
            .and_then(|c| crate::coef_probs::optimize_coef_probs_4x4(c, 1));
        let new_im = optimize_inter_mode_probs(&im_counts);
        let mut new_mv = crate::me::NmvContext::default();
        if let Some(mc) = mv_counts.as_ref() {
            for i in 0..3 {
                if let Some(p) = crate::prob_update::choose_updated_odd(
                    mc.joints[i][0],
                    mc.joints[i][1],
                    crate::tables::DEFAULT_MV_JOINT_PROBS[i],
                ) {
                    new_mv.joints[i] = p;
                }
            }
            for c in 0..2 {
                if let Some(p) = crate::prob_update::choose_updated_odd(
                    mc.sign[c][0],
                    mc.sign[c][1],
                    crate::tables::DEFAULT_MV_SIGN_PROB[c],
                ) {
                    new_mv.sign[c] = p;
                }
                for i in 0..10 {
                    if let Some(p) = crate::prob_update::choose_updated_odd(
                        mc.classes[c][i][0],
                        mc.classes[c][i][1],
                        crate::tables::DEFAULT_MV_CLASS_PROBS[c][i],
                    ) {
                        new_mv.classes[c][i] = p;
                    }
                }
                if let Some(p) = crate::prob_update::choose_updated_odd(
                    mc.class0[c][0],
                    mc.class0[c][1],
                    crate::tables::DEFAULT_MV_CLASS0_PROBS[c],
                ) {
                    new_mv.class0[c] = p;
                }
                for i in 0..10 {
                    if let Some(p) = crate::prob_update::choose_updated_odd(
                        mc.bits[c][i][0],
                        mc.bits[c][i][1],
                        crate::tables::DEFAULT_MV_BITS_PROBS[c][i],
                    ) {
                        new_mv.bits[c][i] = p;
                    }
                }
                for j in 0..2 {
                    for k in 0..3 {
                        if let Some(p) = crate::prob_update::choose_updated_odd(
                            mc.class0_fp[c][j][k][0],
                            mc.class0_fp[c][j][k][1],
                            crate::tables::DEFAULT_MV_CLASS0_FP_PROBS[c][j][k],
                        ) {
                            new_mv.class0_fp[c][j][k] = p;
                        }
                    }
                }
                for k in 0..3 {
                    if let Some(p) = crate::prob_update::choose_updated_odd(
                        mc.fp[c][k][0],
                        mc.fp[c][k][1],
                        crate::tables::DEFAULT_MV_FP_PROBS[c][k],
                    ) {
                        new_mv.fp[c][k] = p;
                    }
                }
            }
        }
        let im_changed = new_im != crate::tables::DEFAULT_INTER_MODE_PROBS;
        let d_mv = crate::me::NmvContext::default();
        let mv_changed = new_mv.joints != d_mv.joints
            || new_mv.sign != d_mv.sign
            || new_mv.classes != d_mv.classes
            || new_mv.class0 != d_mv.class0
            || new_mv.bits != d_mv.bits
            || new_mv.class0_fp != d_mv.class0_fp
            || new_mv.fp != d_mv.fp;
        if changed
            || c8.is_some()
            || c16.is_some()
            || c32.is_some()
            || c4.is_some()
            || im_changed
            || mv_changed
        {
            let comp = build_inter_compressed_header_full_tx_cp_sel_32(
                true,
                tx_any,
                cfg.tx_16x16,
                cfg.tx_32x32,
                cfg.tx_select,
                new_skip,
                c8.as_ref(),
                c16.as_ref(),
                c32.as_ref(),
                c4.as_ref(),
                new_im,
                Some(&new_mv),
            );
            let mut te2 = make_replay(replay_cache, new_skip, c8, c16, c32, c4, new_im, new_mv);
            for sb_r in 0..sb_rows {
                for sb_c in 0..sb_cols {
                    te2.encode_superblock(sb_r, sb_c);
                }
            }
            (te2.finish(), comp)
        } else {
            let comp = build_inter_compressed_header_full_tx_cp_sel_32(
                true,
                tx_any,
                cfg.tx_16x16,
                cfg.tx_32x32,
                cfg.tx_select,
                DEFAULT_SKIP_PROBS,
                None,
                None,
                None,
                None,
                crate::tables::DEFAULT_INTER_MODE_PROBS,
                None,
            );
            let mut te2 = make_replay(
                replay_cache,
                DEFAULT_SKIP_PROBS,
                None,
                None,
                None,
                None,
                crate::tables::DEFAULT_INTER_MODE_PROBS,
                crate::me::NmvContext::default(),
            );
            for sb_r in 0..sb_rows {
                for sb_c in 0..sb_cols {
                    te2.encode_superblock(sb_r, sb_c);
                }
            }
            (te2.finish(), comp)
        }
    };

    let hdr = build_hdr(comp_bytes.len());
    let mut out = write_uncompressed_header(&hdr)?;
    out.extend_from_slice(&comp_bytes);
    out.extend_from_slice(&tile_bytes);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_and_verify(path_ivf: &str, path_yuv: &str, decoder: Option<&str>, w: u32, h: u32) {
        let mut cmd = std::process::Command::new("ffmpeg");
        cmd.args(["-y", "-v", "error"]);
        if let Some(d) = decoder {
            cmd.args(["-c:v", d]);
        }
        cmd.args([
            "-i", path_ivf, "-f", "rawvideo", "-pix_fmt", "yuv420p", path_yuv,
        ]);
        let out = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stderr.is_empty(),
            "ffmpeg ({decoder:?}) failed for {w}x{h}: status={:?}, stderr={stderr}",
            out.status
        );
    }

    fn verify_lossless_frame(name: &str, frame: &Yuv420Frame<'_>) {
        let w = frame.width;
        let h = frame.height;
        let ivf = encode_ivf_keyframes(&[*frame], 30, 1).unwrap();
        let ivf_path = format!("/tmp/vp9rs_{name}_{w}x{h}.ivf");
        let yuv_ff = format!("/tmp/vp9rs_{name}_{w}x{h}_ff.yuv");
        let yuv_vpx = format!("/tmp/vp9rs_{name}_{w}x{h}_vpx.yuv");
        std::fs::write(&ivf_path, &ivf).unwrap();

        decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
        decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);

        let mut expected = Vec::with_capacity(frame.y.len() + frame.u.len() + frame.v.len());
        expected.extend_from_slice(frame.y);
        expected.extend_from_slice(frame.u);
        expected.extend_from_slice(frame.v);

        let ff = std::fs::read(&yuv_ff).unwrap();
        let vpx = std::fs::read(&yuv_vpx).unwrap();
        assert_eq!(ff.len(), expected.len(), "{name} ff len mismatch");
        assert_eq!(vpx.len(), expected.len(), "{name} vpx len mismatch");

        let ff_max = ff
            .iter()
            .zip(&expected)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let vpx_max = vpx
            .iter()
            .zip(&expected)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);

        let _ = std::fs::remove_file(&ivf_path);
        let _ = std::fs::remove_file(&yuv_ff);
        let _ = std::fs::remove_file(&yuv_vpx);

        let ff_mse: f64 = ff
            .iter()
            .zip(&expected)
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum::<f64>()
            / (expected.len() as f64);
        let vpx_mse: f64 = vpx
            .iter()
            .zip(&expected)
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum::<f64>()
            / (expected.len() as f64);
        let fmt_psnr = |mse: f64| {
            if mse == 0.0 {
                "inf".to_string()
            } else {
                format!("{:.2}", 10.0 * (255.0_f64 * 255.0_f64 / mse).log10())
            }
        };
        eprintln!(
            "VERIFY {name} {w}x{h}: ivf={}B (frame={}B) | ffmpeg max_diff={ff_max} PSNR={} dB | libvpx max_diff={vpx_max} PSNR={} dB",
            ivf.len(),
            ivf.len() - 44,
            fmt_psnr(ff_mse),
            fmt_psnr(vpx_mse),
        );

        assert_eq!(ff_max, 0, "{name} ({w}x{h}) ffmpeg max_diff={ff_max}");
        assert_eq!(vpx_max, 0, "{name} ({w}x{h}) libvpx max_diff={vpx_max}");
    }

    fn make_solid(w: u32, h: u32, yv: u8, uv: u8, vv: u8) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let uv_len = (w.div_ceil(2) * h.div_ceil(2)) as usize;
        (
            vec![yv; (w * h) as usize],
            vec![uv; uv_len],
            vec![vv; uv_len],
        )
    }

    fn make_color_bars(w: u32, h: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        const BARS: [(u8, u8, u8); 8] = [
            (235, 128, 128), // White
            (210, 16, 146),  // Yellow
            (170, 166, 16),  // Cyan
            (145, 54, 34),   // Green
            (106, 202, 222), // Magenta
            (81, 90, 240),   // Red
            (41, 240, 110),  // Blue
            (16, 128, 128),  // Black
        ];
        let mut y = vec![0u8; (w * h) as usize];
        for row in 0..h as usize {
            for col in 0..w as usize {
                let bar = (col * 8) / (w as usize);
                y[row * w as usize + col] = BARS[bar].0;
            }
        }
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let mut u = vec![0u8; cw * ch];
        let mut v = vec![0u8; cw * ch];
        for row in 0..ch {
            for col in 0..cw {
                let bar = (col * 8) / cw;
                u[row * cw + col] = BARS[bar].1;
                v[row * cw + col] = BARS[bar].2;
            }
        }
        (y, u, v)
    }

    fn make_gradient(w: u32, h: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut y = vec![0u8; (w * h) as usize];
        for row in 0..h as usize {
            for col in 0..w as usize {
                y[row * w as usize + col] = (((row + col) * 255) / (w + h - 2) as usize) as u8;
            }
        }
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let mut u = vec![0u8; cw * ch];
        let mut v = vec![0u8; cw * ch];
        for row in 0..ch {
            for col in 0..cw {
                u[row * cw + col] = ((col * 255) / (cw - 1).max(1)) as u8;
                v[row * cw + col] = ((row * 255) / (ch - 1).max(1)) as u8;
            }
        }
        (y, u, v)
    }

    #[test]
    fn fwht4x4_roundtrip_10k() {
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..10_000 {
            let mut blk = [0i16; 16];
            for v in &mut blk {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *v = ((state % 511) as i16) - 255;
            }
            let c = fwht4x4(&blk);
            let r = iwht4x4(&c);
            assert_eq!(r, blk);
        }
    }

    #[test]
    fn lossless_neutral_gray_keyframes_decode_in_ffmpeg_and_libvpx() {
        for (w, h) in [(64u32, 64u32), (128, 128), (256, 256), (320, 240)] {
            let (y, u, v) = make_solid(w, h, 128, 128, 128);
            let frame = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
            verify_lossless_frame("neutral", &frame);
        }
    }

    #[test]
    fn lossless_solid_color_decodes_in_ffmpeg_and_libvpx() {
        let (y, u, v) = make_solid(128, 128, 200, 80, 190);
        let frame = Yuv420Frame::new(128, 128, &y, &u, &v).unwrap();
        verify_lossless_frame("solid", &frame);
    }

    #[test]
    fn lossless_color_bars_decodes_in_ffmpeg_and_libvpx() {
        for (w, h) in [(128u32, 128u32), (256, 256)] {
            let (y, u, v) = make_color_bars(w, h);
            let frame = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
            verify_lossless_frame("bars", &frame);
        }
    }

    #[test]
    fn lossless_gradient_decodes_in_ffmpeg_and_libvpx() {
        for (w, h) in [(128u32, 128u32), (320, 240)] {
            let (y, u, v) = make_gradient(w, h);
            let frame = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
            verify_lossless_frame("grad", &frame);
        }
    }

    #[test]
    fn multi_frame_ivf_distinct_frames_decode_losslessly() {
        let (w, h) = (128u32, 128u32);
        let (y1, u1, v1) = make_solid(w, h, 128, 128, 128);
        let (y2, u2, v2) = make_solid(w, h, 200, 80, 190);
        let (y3, u3, v3) = make_gradient(w, h);
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
        let f3 = Yuv420Frame::new(w, h, &y3, &u3, &v3).unwrap();
        let ivf = encode_ivf_keyframes(&[f1, f2, f3], 30, 1).unwrap();

        let ivf_path = "/tmp/vp9rs_multi_3f.ivf";
        let yuv_ff = "/tmp/vp9rs_multi_3f_ff.yuv";
        let yuv_vpx = "/tmp/vp9rs_multi_3f_vpx.yuv";
        std::fs::write(ivf_path, &ivf).unwrap();
        decode_and_verify(ivf_path, yuv_ff, None, w, h);
        decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);

        let mut expected = Vec::new();
        for f in [f1, f2, f3] {
            expected.extend_from_slice(f.y);
            expected.extend_from_slice(f.u);
            expected.extend_from_slice(f.v);
        }
        let ff = std::fs::read(yuv_ff).unwrap();
        let vpx = std::fs::read(yuv_vpx).unwrap();
        let _ = std::fs::remove_file(ivf_path);
        let _ = std::fs::remove_file(yuv_ff);
        let _ = std::fs::remove_file(yuv_vpx);

        assert_eq!(ff.len(), expected.len());
        assert_eq!(vpx.len(), expected.len());
        let ff_max = ff
            .iter()
            .zip(&expected)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let vpx_max = vpx
            .iter()
            .zip(&expected)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        eprintln!(
            "VERIFY multi_3f {w}x{h}: ivf={}B ({:.1} B/frame) | ffmpeg max_diff={ff_max} PSNR={} dB | libvpx max_diff={vpx_max} PSNR={} dB",
            ivf.len(),
            ivf.len() as f64 / 3.0,
            if ff_max == 0 { "inf" } else { "finite" },
            if vpx_max == 0 { "inf" } else { "finite" },
        );
        assert_eq!(ff_max, 0);
        assert_eq!(vpx_max, 0);
    }

    #[test]
    fn inter_frames_64x64_skip_only() {
        let (w, h) = (64u32, 64u32);
        let (y, u, v) = make_gradient(w, h);
        let f1 = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
        let p1 = encode_intra_keyframe(&f1).unwrap();
        let p2 = encode_inter_frame(&f2, &f1).unwrap();
        let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = "/tmp/vp9rs_inter_64.ivf";
        let yuv_ff = "/tmp/vp9rs_inter_64_ff.yuv";
        let yuv_vpx = "/tmp/vp9rs_inter_64_vpx.yuv";
        std::fs::write(ivf_path, &ivf).unwrap();
        decode_and_verify(ivf_path, yuv_ff, None, w, h);
        let ff = std::fs::read(yuv_ff).unwrap();
        let mut expected = Vec::new();
        for f in [f1, f2] {
            expected.extend_from_slice(f.y);
            expected.extend_from_slice(f.u);
            expected.extend_from_slice(f.v);
        }
        decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
        let vpx = std::fs::read(yuv_vpx).unwrap();
        let _ = std::fs::remove_file(ivf_path);
        let _ = std::fs::remove_file(yuv_ff);
        let _ = std::fs::remove_file(yuv_vpx);
        assert_eq!(ff, expected);
        assert_eq!(vpx, expected);
    }

    #[test]
    fn inter_frames_64x64_one_pixel_residual() {
        let (w, h) = (64u32, 64u32);
        let (y, u, v) = make_gradient(w, h);
        let mut y2 = y.clone();
        y2[0] = y2[0].wrapping_add(1);
        let f1 = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u, &v).unwrap();
        let p1 = encode_intra_keyframe(&f1).unwrap();
        let p2 = encode_inter_frame(&f2, &f1).unwrap();
        let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = "/tmp/vp9rs_inter_64_1px.ivf";
        let yuv_ff = "/tmp/vp9rs_inter_64_1px_ff.yuv";
        let yuv_vpx = "/tmp/vp9rs_inter_64_1px_vpx.yuv";
        std::fs::write(ivf_path, &ivf).unwrap();
        decode_and_verify(ivf_path, yuv_ff, None, w, h);
        let ff = std::fs::read(yuv_ff).unwrap();
        let mut expected = Vec::new();
        for f in [f1, f2] {
            expected.extend_from_slice(f.y);
            expected.extend_from_slice(f.u);
            expected.extend_from_slice(f.v);
        }
        decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
        let vpx = std::fs::read(yuv_vpx).unwrap();
        let _ = std::fs::remove_file(ivf_path);
        let _ = std::fs::remove_file(yuv_ff);
        let _ = std::fs::remove_file(yuv_vpx);
        assert_eq!(ff, expected);
        assert_eq!(vpx, expected);
    }

    #[test]
    fn inter_frames_384x320_multi_sb_lossless() {
        let (w, h) = (384u32, 320u32);
        let (y1, u1, v1) = make_gradient(w, h);
        let y2 = y1.clone();
        let u2 = u1.clone();
        let v2 = v1.clone();
        let mut y3 = y1.clone();
        let mut u3 = u1.clone();
        let mut v3 = v1.clone();
        for r in 64..160usize {
            for c in 128..240usize {
                y3[r * w as usize + c] = y3[r * w as usize + c].wrapping_add(17);
            }
        }
        for r in 32..80usize {
            for c in 64..120usize {
                u3[r * (w as usize / 2) + c] = u3[r * (w as usize / 2) + c].wrapping_add(5);
                v3[r * (w as usize / 2) + c] = v3[r * (w as usize / 2) + c].wrapping_sub(3);
            }
        }
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
        let f3 = Yuv420Frame::new(w, h, &y3, &u3, &v3).unwrap();
        let p1 = encode_intra_keyframe(&f1).unwrap();
        let p2 = encode_inter_frame(&f2, &f1).unwrap();
        let p3 = encode_inter_frame(&f3, &f2).unwrap();
        let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = "/tmp/vp9rs_inter_384x320.ivf";
        let yuv_ff = "/tmp/vp9rs_inter_384x320_ff.yuv";
        let yuv_vpx = "/tmp/vp9rs_inter_384x320_vpx.yuv";
        std::fs::write(ivf_path, &ivf).unwrap();
        decode_and_verify(ivf_path, yuv_ff, None, w, h);
        decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
        let mut expected = Vec::new();
        for f in [f1, f2, f3] {
            expected.extend_from_slice(f.y);
            expected.extend_from_slice(f.u);
            expected.extend_from_slice(f.v);
        }
        let ff = std::fs::read(yuv_ff).unwrap();
        let vpx = std::fs::read(yuv_vpx).unwrap();
        let _ = std::fs::remove_file(ivf_path);
        let _ = std::fs::remove_file(yuv_ff);
        let _ = std::fs::remove_file(yuv_vpx);
        assert_eq!(ff, expected);
        assert_eq!(vpx, expected);
    }

    #[test]
    fn inter_frames_lossless_ffmpeg_and_libvpx() {
        let w = 128u32;
        let h = 128u32;
        let ylen = (w * h) as usize;
        let uvlen = ((w / 2) * (h / 2)) as usize;

        let mut y1 = vec![0u8; ylen];
        let mut u1 = vec![0u8; uvlen];
        let mut v1 = vec![0u8; uvlen];
        for r in 0..h as usize {
            for c in 0..w as usize {
                y1[r * w as usize + c] = ((c * 2 + r * 3) & 0xFF) as u8;
            }
        }
        for i in 0..uvlen {
            u1[i] = ((i * 5 + 31) & 0xFF) as u8;
            v1[i] = ((i * 7 + 97) & 0xFF) as u8;
        }
        // Frame 2: identical (tests full skip = 1 inter superblocks)
        let y2 = y1.clone();
        let u2 = u1.clone();
        let v2 = v1.clone();
        // Frame 3: top-left 64x64 modified, rest identical (tests mixed skip=0 / skip=1)
        let mut y3 = y1.clone();
        let mut u3 = u1.clone();
        let mut v3 = v1.clone();
        for r in 0..64usize {
            for c in 0..64usize {
                y3[r * w as usize + c] = y3[r * w as usize + c].wrapping_add(13);
            }
        }
        for r in 0..32usize {
            for c in 0..32usize {
                u3[r * 64 + c] = u3[r * 64 + c].wrapping_add(7);
                v3[r * 64 + c] = v3[r * 64 + c].wrapping_sub(9);
            }
        }

        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
        let f3 = Yuv420Frame::new(w, h, &y3, &u3, &v3).unwrap();

        let p1 = encode_intra_keyframe(&f1).unwrap();
        let p2 = encode_inter_frame(&f2, &f1).unwrap();
        let p3 = encode_inter_frame(&f3, &f2).unwrap();
        eprintln!(
            "INTER SIZES: key={}B skip_p={}B mixed_p={}B",
            p1.len(),
            p2.len(),
            p3.len()
        );
        let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();

        let ivf_path = "/tmp/vp9rs_inter_test.ivf";
        let yuv_ff = "/tmp/vp9rs_inter_ff.yuv";
        let yuv_vpx = "/tmp/vp9rs_inter_vpx.yuv";
        std::fs::write(ivf_path, &ivf).unwrap();
        decode_and_verify(ivf_path, yuv_ff, None, w, h);
        decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);

        let mut expected = Vec::new();
        for f in [f1, f2, f3] {
            expected.extend_from_slice(f.y);
            expected.extend_from_slice(f.u);
            expected.extend_from_slice(f.v);
        }
        let ff = std::fs::read(yuv_ff).unwrap();
        let vpx = std::fs::read(yuv_vpx).unwrap();
        let _ = std::fs::remove_file(ivf_path);
        let _ = std::fs::remove_file(yuv_ff);
        let _ = std::fs::remove_file(yuv_vpx);
        assert_eq!(ff, expected, "FFmpeg native vp9 inter decode mismatch");
        assert_eq!(vpx, expected, "libvpx-vp9 inter decode mismatch");
    }

    #[test]
    fn inter_and_key_edge_dimensions_lossless() {
        let mut all_ok = true;
        for &(w, h) in &[(352u32, 288u32), (1280u32, 720u32), (100u32, 70u32)] {
            let (y1, u1, v1) = make_gradient(w, h);
            let y2 = y1.clone();
            let u2 = u1.clone();
            let v2 = v1.clone();
            let mut y3 = y1.clone();
            let mut u3 = u1.clone();
            let mut v3 = v1.clone();
            // Modify a patch inside frame 3 (including the bottom-right corner edge!)
            let x0 = (w as usize).saturating_sub(24);
            let y0 = (h as usize).saturating_sub(24);
            for r in y0..h as usize {
                for c in x0..w as usize {
                    y3[r * w as usize + c] = y3[r * w as usize + c].wrapping_add(11);
                }
            }
            let uv_w = w.div_ceil(2) as usize;
            let uv_h = h.div_ceil(2) as usize;
            for r in uv_h.saturating_sub(12)..uv_h {
                for c in uv_w.saturating_sub(12)..uv_w {
                    u3[r * uv_w + c] = u3[r * uv_w + c].wrapping_add(3);
                    v3[r * uv_w + c] = v3[r * uv_w + c].wrapping_sub(5);
                }
            }
            let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
            let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
            let f3 = Yuv420Frame::new(w, h, &y3, &u3, &v3).unwrap();
            let p1 = encode_intra_keyframe(&f1).unwrap();
            let p2 = encode_inter_frame(&f2, &f1).unwrap();
            let p3 = encode_inter_frame(&f3, &f2).unwrap();
            let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
            let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
            let ivf_path = format!("/tmp/vp9rs_edge_{w}x{h}.ivf");
            let yuv_ff = format!("/tmp/vp9rs_edge_{w}x{h}_ff.yuv");
            let yuv_vpx = format!("/tmp/vp9rs_edge_{w}x{h}_vpx.yuv");
            std::fs::write(&ivf_path, &ivf).unwrap();
            eprintln!(
                "EDGE {w}x{h}: f0={}B f1={}B f2={}B",
                p1.len(),
                p2.len(),
                p3.len()
            );
            decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
            let mut expected = Vec::new();
            for f in [f1, f2, f3] {
                expected.extend_from_slice(f.y);
                expected.extend_from_slice(f.u);
                expected.extend_from_slice(f.v);
            }
            let ff = std::fs::read(&yuv_ff).unwrap();
            let ff_diffs: Vec<_> = ff
                .iter()
                .zip(&expected)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .take(8)
                .map(|(i, (a, b))| (i, *a, *b))
                .collect();
            eprintln!(
                "  {w}x{h} ffmpeg native: {} (first={ff_diffs:?})",
                if ff_diffs.is_empty() {
                    "BIT-EXACT"
                } else {
                    "MISMATCH"
                }
            );
            let vpx_res = std::process::Command::new("ffmpeg")
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-c:v",
                    "libvpx-vp9",
                    "-i",
                    &ivf_path,
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "yuv420p",
                    &yuv_vpx,
                ])
                .output()
                .unwrap();
            let vpx = std::fs::read(&yuv_vpx).unwrap_or_default();
            let vpx_diffs: Vec<_> = vpx
                .iter()
                .zip(&expected)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .take(8)
                .map(|(i, (a, b))| (i, *a, *b))
                .collect();
            eprintln!(
                "  {w}x{h} libvpx-vp9: len={}/{} err={} diffs={vpx_diffs:?}",
                vpx.len(),
                expected.len(),
                String::from_utf8_lossy(&vpx_res.stderr)
                    .lines()
                    .next()
                    .unwrap_or("")
            );
            let _ = std::fs::remove_file(&ivf_path);
            let _ = std::fs::remove_file(&yuv_ff);
            let _ = std::fs::remove_file(&yuv_vpx);
            if !ff_diffs.is_empty() || vpx.len() != expected.len() || !vpx_diffs.is_empty() {
                all_ok = false;
            }
        }
        assert!(all_ok, "one or more edge dimensions failed");
    }

    #[test]
    fn lossy_key_and_inter_zero_drift_ffmpeg_and_libvpx() {
        for &(w, h, q_idx) in &[(128u32, 128u32, 64u8), (352u32, 288u32, 96u8)] {
            let (y1, u1, v1) = make_gradient(w, h);
            let mut y2 = y1.clone();
            let mut u2 = u1.clone();
            let mut v2 = v1.clone();
            for r in 16..80usize {
                for c in 16..80usize {
                    y2[r * w as usize + c] = y2[r * w as usize + c].wrapping_add(23);
                }
            }
            let uv_w = w.div_ceil(2) as usize;
            for r in 8..40usize {
                for c in 8..40usize {
                    u2[r * uv_w + c] = u2[r * uv_w + c].wrapping_add(9);
                    v2[r * uv_w + c] = v2[r * uv_w + c].wrapping_sub(7);
                }
            }
            let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
            let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
            let f3 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();

            let (p1, r1) = encode_intra_keyframe_lossy(&f1, q_idx).unwrap();
            let (p2, r2) = encode_inter_frame_lossy(&f2, &r1.as_frame(), q_idx).unwrap();
            let (p3, r3) = encode_inter_frame_lossy(&f3, &r2.as_frame(), q_idx).unwrap();
            eprintln!(
                "LOSSY {w}x{h} q={q_idx}: p1={}B p2={}B p3={}B",
                p1.len(),
                p2.len(),
                p3.len()
            );

            let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
            let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
            let ivf_path = format!("/tmp/vp9rs_lossy_{w}x{h}_q{q_idx}.ivf");
            let yuv_ff = format!("/tmp/vp9rs_lossy_{w}x{h}_q{q_idx}_ff.yuv");
            let yuv_vpx = format!("/tmp/vp9rs_lossy_{w}x{h}_q{q_idx}_vpx.yuv");
            std::fs::write(&ivf_path, &ivf).unwrap();
            decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
            decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);

            let mut expected_rec = Vec::new();
            for r in [&r1, &r2, &r3] {
                expected_rec.extend_from_slice(&r.y);
                expected_rec.extend_from_slice(&r.u);
                expected_rec.extend_from_slice(&r.v);
            }
            let ff = std::fs::read(&yuv_ff).unwrap();
            let vpx = std::fs::read(&yuv_vpx).unwrap();
            let _ = std::fs::remove_file(&ivf_path);
            let _ = std::fs::remove_file(&yuv_ff);
            let _ = std::fs::remove_file(&yuv_vpx);
            assert_eq!(
                ff, expected_rec,
                "lossy rec drift vs ffmpeg native for {w}x{h} q={q_idx}"
            );
            assert_eq!(
                vpx, expected_rec,
                "lossy rec drift vs libvpx-vp9 for {w}x{h} q={q_idx}"
            );
        }
    }

    #[test]
    fn lossy_tx8x8_key_and_inter_zero_drift_ffmpeg_and_libvpx() {
        // Verify unit DC gain of fdct8x8 / idct8x8_add
        let ones = [1i16; 64];
        let coeffs = fdct8x8(&ones);
        assert!(
            (coeffs[0] - 64).abs() <= 1,
            "unexpected fdct8x8 DC={}",
            coeffs[0]
        );
        let mut dc_only = [0i32; 64];
        dc_only[0] = coeffs[0];
        let out = idct8x8_add(&dc_only, &[0u8; 64]);
        assert!(
            out.iter().all(|&p| p == 1),
            "expected unit gain idct8x8_add, got {:?}",
            &out[..8]
        );

        for &(w, h, q_idx) in &[(128u32, 128u32, 64u8), (352u32, 288u32, 96u8)] {
            let cfg = LossyConfig {
                q_idx,
                tx_8x8: true,
                tx_16x16: false,
                tx_32x32: false,
                tx_select: false,
                intra_modes: false,
                adaptive_split: false,
                split_8x8: false,
                loop_filter_level: 0,
                adaptive_probs: false,
                inter_me: false,
                subpel_me: false,
                fast_me: false,
            };
            let (y1, u1, v1) = make_gradient(w, h);
            let mut y2 = y1.clone();
            let mut u2 = u1.clone();
            let mut v2 = v1.clone();
            for r in 16..80usize {
                for c in 16..80usize {
                    y2[r * w as usize + c] = y2[r * w as usize + c].wrapping_add(23);
                }
            }
            let uv_w = w.div_ceil(2) as usize;
            for r in 8..40usize {
                for c in 8..40usize {
                    u2[r * uv_w + c] = u2[r * uv_w + c].wrapping_add(9);
                    v2[r * uv_w + c] = v2[r * uv_w + c].wrapping_sub(7);
                }
            }
            let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
            let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
            let f3 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();

            let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg).unwrap();
            let (p2, r2) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg).unwrap();
            let (p3, r3) = encode_inter_frame_lossy_cfg(&f3, &r2.as_frame(), cfg).unwrap();
            eprintln!(
                "LOSSY_TX8X8 {w}x{h} q={q_idx}: p1={}B p2={}B p3={}B",
                p1.len(),
                p2.len(),
                p3.len()
            );

            let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
            let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
            let ivf_path = format!("/tmp/vp9rs_tx8x8_{w}x{h}_q{q_idx}.ivf");
            let yuv_ff = format!("/tmp/vp9rs_tx8x8_{w}x{h}_q{q_idx}_ff.yuv");
            let yuv_vpx = format!("/tmp/vp9rs_tx8x8_{w}x{h}_q{q_idx}_vpx.yuv");
            std::fs::write(&ivf_path, &ivf).unwrap();
            decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
            decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);

            let mut expected_rec = Vec::new();
            for r in [&r1, &r2, &r3] {
                expected_rec.extend_from_slice(&r.y);
                expected_rec.extend_from_slice(&r.u);
                expected_rec.extend_from_slice(&r.v);
            }
            let ff = std::fs::read(&yuv_ff).unwrap();
            let vpx = std::fs::read(&yuv_vpx).unwrap();
            let _ = std::fs::remove_file(&ivf_path);
            let _ = std::fs::remove_file(&yuv_ff);
            let _ = std::fs::remove_file(&yuv_vpx);
            assert_eq!(
                ff.len(),
                expected_rec.len(),
                "len mismatch ffmpeg {w}x{h} q={q_idx}"
            );
            let ff_diffs: Vec<_> = ff
                .iter()
                .zip(&expected_rec)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .take(8)
                .map(|(i, (a, b))| (i, *a, *b))
                .collect();
            assert!(
                ff_diffs.is_empty(),
                "tx8x8 rec drift vs ffmpeg native {w}x{h} q={q_idx}: {ff_diffs:?}"
            );
            assert_eq!(
                vpx, expected_rec,
                "tx8x8 rec drift vs libvpx-vp9 for {w}x{h} q={q_idx}"
            );
        }
    }

    #[test]
    fn lossy_loopfilter_zero_drift_ffmpeg_and_libvpx() {
        for &(w, h, q_idx, lf_lvl) in &[(128u32, 128u32, 96u8, 24u8), (352u32, 288u32, 128u8, 32u8)]
        {
            let cfg = LossyConfig {
                q_idx,
                tx_8x8: true,
                tx_16x16: false,
                tx_32x32: false,
                tx_select: false,
                intra_modes: false,
                adaptive_split: false,
                split_8x8: false,
                loop_filter_level: lf_lvl,
                adaptive_probs: false,
                inter_me: false,
                subpel_me: false,
                fast_me: false,
            };
            let (y1, u1, v1) = make_gradient(w, h);
            let mut y2 = y1.clone();
            let mut u2 = u1.clone();
            let mut v2 = v1.clone();
            for r in 16..80usize {
                for c in 16..80usize {
                    y2[r * w as usize + c] = y2[r * w as usize + c].wrapping_add(23);
                }
            }
            let uv_w = w.div_ceil(2) as usize;
            for r in 8..40usize {
                for c in 8..40usize {
                    u2[r * uv_w + c] = u2[r * uv_w + c].wrapping_add(9);
                    v2[r * uv_w + c] = v2[r * uv_w + c].wrapping_sub(7);
                }
            }
            let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
            let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
            let f3 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();

            let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg).unwrap();
            let (p2, r2) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg).unwrap();
            let (p3, r3) = encode_inter_frame_lossy_cfg(&f3, &r2.as_frame(), cfg).unwrap();
            eprintln!(
                "LOSSY_LF {w}x{h} q={q_idx} lf={lf_lvl}: p1={}B p2={}B p3={}B",
                p1.len(),
                p2.len(),
                p3.len()
            );

            let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
            let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
            let ivf_path = format!("/tmp/vp9rs_lf_{w}x{h}_q{q_idx}.ivf");
            let yuv_ff = format!("/tmp/vp9rs_lf_{w}x{h}_q{q_idx}_ff.yuv");
            let yuv_vpx = format!("/tmp/vp9rs_lf_{w}x{h}_q{q_idx}_vpx.yuv");
            std::fs::write(&ivf_path, &ivf).unwrap();
            decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
            decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);

            let mut expected_rec = Vec::new();
            for r in [&r1, &r2, &r3] {
                expected_rec.extend_from_slice(&r.y);
                expected_rec.extend_from_slice(&r.u);
                expected_rec.extend_from_slice(&r.v);
            }
            let ff = std::fs::read(&yuv_ff).unwrap();
            let vpx = std::fs::read(&yuv_vpx).unwrap();
            let _ = std::fs::remove_file(&ivf_path);
            let _ = std::fs::remove_file(&yuv_ff);
            let _ = std::fs::remove_file(&yuv_vpx);
            assert_eq!(ff, vpx, "ff vs libvpx mismatch for lf {w}x{h}");
            let diffs: Vec<_> = ff
                .iter()
                .zip(&expected_rec)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .take(12)
                .map(|(i, (a, b))| (i, *a, *b))
                .collect();
            assert!(
                diffs.is_empty(),
                "lf rec drift vs decoders {w}x{h} q={q_idx} lf={lf_lvl}: total={} first={diffs:?}",
                ff.iter().zip(&expected_rec).filter(|(a, b)| a != b).count()
            );
        }
    }

    #[test]
    fn adaptive_skip_probs_zero_drift_ffmpeg_and_libvpx() {
        let (w, h, q_idx) = (352u32, 288u32, 96u8);
        let cfg = LossyConfig {
            q_idx,
            tx_8x8: true,
            tx_16x16: false,
            tx_32x32: false,
            tx_select: false,
            intra_modes: false,
            adaptive_split: false,
            split_8x8: false,
            loop_filter_level: 0,
            adaptive_probs: true,
            inter_me: false,
            subpel_me: false,
            fast_me: false,
        };
        let (y1, u1, v1) = make_gradient(w, h);
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg).unwrap();
        let (p2, r2) = encode_inter_frame_lossy_cfg(&f1, &r1.as_frame(), cfg).unwrap();
        // Force a known skip_prob update check via build_inter_compressed_header_full
        let mut custom_hdr = build_inter_compressed_header_full(true, true, [20, 10, 5]);
        assert!(custom_hdr.len() >= 4);
        // Verify our test packet header builds cleanly
        custom_hdr.clear();

        let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = "/tmp/vp9rs_adap_skip.ivf";
        let yuv_ff = "/tmp/vp9rs_adap_skip_ff.yuv";
        let yuv_vpx = "/tmp/vp9rs_adap_skip_vpx.yuv";
        std::fs::write(ivf_path, &ivf).unwrap();
        decode_and_verify(ivf_path, yuv_ff, None, w, h);
        decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
        let mut expected = Vec::new();
        for r in [&r1, &r2] {
            expected.extend_from_slice(&r.y);
            expected.extend_from_slice(&r.u);
            expected.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(yuv_ff).unwrap();
        let vpx = std::fs::read(yuv_vpx).unwrap();
        let _ = std::fs::remove_file(ivf_path);
        let _ = std::fs::remove_file(yuv_ff);
        let _ = std::fs::remove_file(yuv_vpx);
        assert_eq!(ff, expected, "adaptive skip_probs drift vs ffmpeg");
        assert_eq!(vpx, expected, "adaptive skip_probs drift vs libvpx");
    }

    #[test]
    fn lossy_subpel_me_zero_drift_ffmpeg_and_libvpx() {
        // Moving content with sub-pixel displacement: sub-pel ME should beat
        // integer ME and ZEROMV, and both FFmpeg native and libvpx-vp9 must
        // reconstruct the encoder's exact frames (zero drift).
        for &(w, h, q_idx, dy8, dx8) in &[
            (256u32, 256u32, 64u8, 2isize, 4isize), // quarter-pel shift
            (256, 256, 40, -6, 2),                  // negative/positive mix
            (128, 96, 96, 4, -2),                   // small frame, half-pel
        ] {
            // Continuous band-limited texture evaluated at sub-pixel offsets:
            // frame 2 is frame 1 shifted by (dy8/8, dx8/8) pixels exactly, so a
            // sub-pel MV is the true motion and 8-tap interpolation wins.
            let f = |x: f64, y: f64| -> u8 {
                let v = 100.0
                    + 55.0
                        * (x * std::f64::consts::PI / 24.0 + 0.7).sin()
                        * (y * std::f64::consts::PI / 32.0 + 0.3).cos()
                    + 20.0
                        * (x * std::f64::consts::PI / 9.0).cos()
                        * (y * std::f64::consts::PI / 11.0).sin();
                v.clamp(0.0, 255.0).round() as u8
            };
            let fc = |x: f64, y: f64| -> u8 {
                let v = 128.0
                    + 40.0
                        * (x * std::f64::consts::PI / 20.0 + 0.4).sin()
                        * (y * std::f64::consts::PI / 26.0 + 0.9).cos();
                v.clamp(0.0, 255.0).round() as u8
            };
            let (dyf, dxf) = (dy8 as f64 / 8.0, dx8 as f64 / 8.0);
            let mut y1 = vec![0u8; (w * h) as usize];
            let mut u1 = vec![0u8; (w * h / 4) as usize];
            let mut v1 = vec![0u8; (w * h / 4) as usize];
            for r in 0..h as usize {
                for c in 0..w as usize {
                    y1[r * w as usize + c] = f(c as f64, r as f64);
                }
            }
            for r in 0..(h / 2) as usize {
                for c in 0..(w / 2) as usize {
                    u1[r * (w / 2) as usize + c] = fc(c as f64, r as f64);
                    v1[r * (w / 2) as usize + c] = 255 - fc(c as f64 + 3.0, r as f64 + 1.5);
                }
            }
            let mut y2 = vec![0u8; (w * h) as usize];
            let mut u2 = vec![0u8; (w * h / 4) as usize];
            let mut v2 = vec![0u8; (w * h / 4) as usize];
            for r in 0..h as usize {
                for c in 0..w as usize {
                    y2[r * w as usize + c] = f(c as f64 + dxf, r as f64 + dyf);
                }
            }
            for r in 0..(h / 2) as usize {
                for c in 0..(w / 2) as usize {
                    // Chroma displacement is half of luma's.
                    u2[r * (w / 2) as usize + c] = fc(c as f64 + dxf / 2.0, r as f64 + dyf / 2.0);
                    v2[r * (w / 2) as usize + c] =
                        255 - fc(c as f64 + 3.0 + dxf / 2.0, r as f64 + 1.5 + dyf / 2.0);
                }
            }
            let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
            let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();

            let cfg_base = LossyConfig {
                q_idx,
                tx_8x8: true,
                tx_16x16: false,
                tx_32x32: false,
                tx_select: false,
                intra_modes: false,
                adaptive_split: false,
                split_8x8: false,
                loop_filter_level: 0,
                adaptive_probs: false,
                inter_me: false,
                subpel_me: false,
                fast_me: false,
            };
            let cfg_int = LossyConfig {
                inter_me: true,
                ..cfg_base
            };
            let cfg_sub = LossyConfig {
                inter_me: true,
                subpel_me: true,
                fast_me: false,
                ..cfg_base
            };
            let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg_sub).unwrap();
            let t0 = std::time::Instant::now();
            let (p2_zero, r2_zero) =
                encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_base).unwrap();
            let t_zero = t0.elapsed();
            let t0 = std::time::Instant::now();
            let (p2_int, r2_int) =
                encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_int).unwrap();
            let t_int = t0.elapsed();
            let t0 = std::time::Instant::now();
            let (p2_sub, r2_sub) =
                encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_sub).unwrap();
            let t_sub = t0.elapsed();
            // PSNR of each encoder reconstruction against the source frame 2.
            let psnr = |rec: &Yuv420Buf, src: &[u8], src_u: &[u8], src_v: &[u8]| -> f64 {
                let mse = |a: &[u8], b: &[u8]| -> f64 {
                    a.iter()
                        .zip(b)
                        .map(|(x, y)| {
                            let d = i32::from(*x) - i32::from(*y);
                            (d * d) as f64
                        })
                        .sum::<f64>()
                        / a.len() as f64
                };
                let mse_all = (mse(&rec.y, src) + mse(&rec.u, src_u) + mse(&rec.v, src_v)) / 3.0;
                if mse_all <= 0.0 {
                    f64::INFINITY
                } else {
                    10.0 * (255.0f64 * 255.0 / mse_all).log10()
                }
            };
            eprintln!(
                "SUBPEL_ME {w}x{h} q={q_idx} shift=({dy8},{dx8})/8: p2_zero={}B  p2_int={}B  p2_sub={}B  psnr_zero={:.2}dB  psnr_int={:.2}dB  psnr_sub={:.2}dB  t_zero={t_zero:?}  t_int={t_int:?}  t_sub={t_sub:?}",
                p2_zero.len(),
                p2_int.len(),
                p2_sub.len(),
                psnr(&r2_zero, &y2, &u2, &v2),
                psnr(&r2_int, &y2, &u2, &v2),
                psnr(&r2_sub, &y2, &u2, &v2),
            );
            let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2_sub)];
            let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
            let ivf_path = format!("/tmp/vp9rs_subpel_{w}x{h}_q{q_idx}.ivf");
            let yuv_ff = format!("/tmp/vp9rs_subpel_{w}x{h}_q{q_idx}_ff.yuv");
            let yuv_vpx = format!("/tmp/vp9rs_subpel_{w}x{h}_q{q_idx}_vpx.yuv");
            std::fs::write(&ivf_path, &ivf).unwrap();
            decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
            decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);

            let mut expected = Vec::new();
            for r in [&r1, &r2_sub] {
                expected.extend_from_slice(&r.y);
                expected.extend_from_slice(&r.u);
                expected.extend_from_slice(&r.v);
            }
            let ff = std::fs::read(&yuv_ff).unwrap();
            let vpx = std::fs::read(&yuv_vpx).unwrap();
            let _ = std::fs::remove_file(&ivf_path);
            let _ = std::fs::remove_file(&yuv_ff);
            let _ = std::fs::remove_file(&yuv_vpx);
            assert_eq!(ff, vpx, "ff vs libvpx mismatch for subpel {w}x{h}");
            let diffs: Vec<_> = ff
                .iter()
                .zip(&expected)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .take(8)
                .map(|(i, (a, b))| (i, *a, *b))
                .collect();
            assert!(
                diffs.is_empty(),
                "subpel rec drift {w}x{h} q={q_idx}: total={} first={diffs:?}",
                ff.iter().zip(&expected).filter(|(a, b)| a != b).count()
            );
        }
    }

    #[test]
    fn lossy_inter_me_newmv_zero_drift_ffmpeg_and_libvpx() {
        let (w, h, q_idx) = (256u32, 256u32, 64u8);
        let mut y1 = vec![0u8; (w * h) as usize];
        let u1 = vec![128u8; (w * h / 4) as usize];
        let v1 = vec![128u8; (w * h / 4) as usize];
        for r in 0..h as usize {
            for c in 0..w as usize {
                // High-contrast moving texture so ME beats ZEROMV decisively
                let checker = (((r / 16) ^ (c / 16)) & 1) as u8 * 80;
                y1[r * w as usize + c] = 40 + checker + ((r ^ c) & 31) as u8;
            }
        }
        let mut y2 = vec![0u8; (w * h) as usize];
        let mut u2 = vec![128u8; (w * h / 4) as usize];
        let mut v2 = vec![128u8; (w * h / 4) as usize];
        let (dx, dy) = (8usize, 4usize);
        for r in 0..h as usize {
            let sr = r.saturating_sub(dy);
            for c in 0..w as usize {
                let sc = c.saturating_sub(dx);
                y2[r * w as usize + c] = y1[sr * w as usize + sc];
            }
        }
        for r in 0..(h / 2) as usize {
            let sr = r.saturating_sub(dy / 2);
            for c in 0..(w / 2) as usize {
                let sc = c.saturating_sub(dx / 2);
                u2[r * (w / 2) as usize + c] = u1[sr * (w / 2) as usize + sc];
                v2[r * (w / 2) as usize + c] = v1[sr * (w / 2) as usize + sc];
            }
        }
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();

        let cfg_zero = LossyConfig {
            q_idx,
            tx_8x8: true,
            tx_16x16: false,
            tx_32x32: false,
            tx_select: false,
            intra_modes: false,
            adaptive_split: false,
            split_8x8: false,
            loop_filter_level: 0,
            adaptive_probs: false,
            inter_me: false,
            subpel_me: false,
            fast_me: false,
        };
        let cfg_me = LossyConfig {
            q_idx,
            tx_8x8: true,
            tx_16x16: false,
            tx_32x32: false,
            tx_select: false,
            intra_modes: false,
            adaptive_split: false,
            split_8x8: false,
            loop_filter_level: 0,
            adaptive_probs: false,
            inter_me: true,
            subpel_me: false,
            fast_me: false,
        };
        let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg_me).unwrap();
        let (p2_zero, _) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_zero).unwrap();
        let (p2_me, r2_me) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_me).unwrap();
        eprintln!(
            "INTER_ME 256x256 q={q_idx}: p1={}B  p2_zero={}B  p2_me={}B",
            p1.len(),
            p2_zero.len(),
            p2_me.len()
        );
        assert!(
            p2_me.len() < p2_zero.len(),
            "expected ME ({}) smaller than ZEROMV ({})",
            p2_me.len(),
            p2_zero.len()
        );

        let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2_me)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = "/tmp/vp9rs_inter_me.ivf";
        let yuv_ff = "/tmp/vp9rs_inter_me_ff.yuv";
        let yuv_vpx = "/tmp/vp9rs_inter_me_vpx.yuv";
        std::fs::write(ivf_path, &ivf).unwrap();
        decode_and_verify(ivf_path, yuv_ff, None, w, h);
        decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
        let mut expected = Vec::new();
        for r in [&r1, &r2_me] {
            expected.extend_from_slice(&r.y);
            expected.extend_from_slice(&r.u);
            expected.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(yuv_ff).unwrap();
        let vpx = std::fs::read(yuv_vpx).unwrap();
        let _ = std::fs::remove_file(ivf_path);
        let _ = std::fs::remove_file(yuv_ff);
        let _ = std::fs::remove_file(yuv_vpx);
        assert_eq!(ff, vpx, "ff vs libvpx mismatch for inter ME");
        let diffs: Vec<_> = ff
            .iter()
            .zip(&expected)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .take(8)
            .map(|(i, (a, b))| (i, *a, *b))
            .collect();
        assert!(diffs.is_empty(), "inter ME rec drift: {diffs:?}");
    }

    #[test]
    fn lossy_tx16x16_key_and_inter_zero_drift_ffmpeg_and_libvpx() {
        for &(w, h, q_idx) in &[(128u32, 128u32, 64u8), (352u32, 288u32, 96u8)] {
            let cfg8 = LossyConfig {
                q_idx,
                tx_8x8: true,
                tx_16x16: false,
                tx_32x32: false,
                tx_select: false,
                intra_modes: false,
                adaptive_split: false,
                split_8x8: false,
                loop_filter_level: 0,
                adaptive_probs: false,
                inter_me: false,
                subpel_me: false,
                fast_me: false,
            };
            let cfg16 = LossyConfig {
                q_idx,
                tx_8x8: true,
                tx_16x16: true,
                tx_32x32: false,
                tx_select: false,
                intra_modes: false,
                adaptive_split: false,
                split_8x8: false,
                loop_filter_level: 0,
                adaptive_probs: false,
                inter_me: false,
                subpel_me: false,
                fast_me: false,
            };
            let (y1, u1, v1) = make_gradient(w, h);
            let mut y2 = y1.clone();
            let mut u2 = u1.clone();
            let mut v2 = v1.clone();
            for r in 16..80usize {
                for c in 16..80usize {
                    y2[r * w as usize + c] = y2[r * w as usize + c].wrapping_add(23);
                }
            }
            let uv_w = w.div_ceil(2) as usize;
            for r in 8..40usize {
                for c in 8..40usize {
                    u2[r * uv_w + c] = u2[r * uv_w + c].wrapping_add(9);
                    v2[r * uv_w + c] = v2[r * uv_w + c].wrapping_sub(7);
                }
            }
            let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
            let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
            let f3 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();

            let (k8, r8) = encode_intra_keyframe_lossy_cfg(&f1, cfg8).unwrap();
            let (p8, _) = encode_inter_frame_lossy_cfg(&f2, &r8.as_frame(), cfg8).unwrap();
            let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg16).unwrap();
            let (p2, r2) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg16).unwrap();
            let (p3, r3) = encode_inter_frame_lossy_cfg(&f3, &r2.as_frame(), cfg16).unwrap();
            eprintln!(
                "TX16X16 {w}x{h} q={q_idx}: key {}B->{}B  p2 {}B->{}B  p3={}B",
                k8.len(),
                p1.len(),
                p8.len(),
                p2.len(),
                p3.len()
            );

            let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
            let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
            let ivf_path = format!("/tmp/vp9rs_tx16_{w}x{h}_q{q_idx}.ivf");
            let yuv_ff = format!("/tmp/vp9rs_tx16_{w}x{h}_q{q_idx}_ff.yuv");
            let yuv_vpx = format!("/tmp/vp9rs_tx16_{w}x{h}_q{q_idx}_vpx.yuv");
            std::fs::write(&ivf_path, &ivf).unwrap();
            decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
            decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);

            let mut expected_rec = Vec::new();
            for r in [&r1, &r2, &r3] {
                expected_rec.extend_from_slice(&r.y);
                expected_rec.extend_from_slice(&r.u);
                expected_rec.extend_from_slice(&r.v);
            }
            let ff = std::fs::read(&yuv_ff).unwrap();
            let vpx = std::fs::read(&yuv_vpx).unwrap();
            let _ = std::fs::remove_file(&ivf_path);
            let _ = std::fs::remove_file(&yuv_ff);
            let _ = std::fs::remove_file(&yuv_vpx);
            assert_eq!(ff, vpx, "ff vs libvpx mismatch tx16 {w}x{h}");
            assert_eq!(
                ff, expected_rec,
                "tx16 rec drift vs ffmpeg {w}x{h} q={q_idx}"
            );
        }
    }

    #[test]
    fn adaptive_coef_probs_8x8_zero_drift_ffmpeg_and_libvpx() {
        let (w, h, q_idx) = (352u32, 288u32, 64u8);
        let mut y1 = vec![0u8; (w * h) as usize];
        let mut u1 = vec![128u8; (w * h / 4) as usize];
        let mut v1 = vec![128u8; (w * h / 4) as usize];
        for r in 0..h as usize {
            for c in 0..w as usize {
                let p = (((r * 7) ^ (c * 5)) & 63) as u8;
                y1[r * w as usize + c] = 32 + p.wrapping_add(((r / 16 + c / 16) * 23) as u8 % 128);
            }
        }
        for r in 0..(h / 2) as usize {
            for c in 0..(w / 2) as usize {
                u1[r * (w / 2) as usize + c] = 110 + ((r + c) & 31) as u8;
                v1[r * (w / 2) as usize + c] = 140 - ((r ^ c) & 31) as u8;
            }
        }
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let cfg_off = LossyConfig {
            q_idx,
            tx_8x8: true,
            tx_16x16: false,
            tx_32x32: false,
            tx_select: false,
            intra_modes: false,
            adaptive_split: false,
            split_8x8: false,
            loop_filter_level: 0,
            adaptive_probs: false,
            inter_me: false,
            subpel_me: false,
            fast_me: false,
        };
        let cfg_on = LossyConfig {
            q_idx,
            tx_8x8: true,
            tx_16x16: false,
            tx_32x32: false,
            tx_select: false,
            intra_modes: false,
            adaptive_split: false,
            split_8x8: false,
            loop_filter_level: 0,
            adaptive_probs: true,
            inter_me: false,
            subpel_me: false,
            fast_me: false,
        };
        let (p_off, _) = encode_intra_keyframe_lossy_cfg(&f1, cfg_off).unwrap();
        let (p_on, r_on) = encode_intra_keyframe_lossy_cfg(&f1, cfg_on).unwrap();
        eprintln!(
            "ADAP_COEF_8X8 key {w}x{h} q={q_idx}: off={}B  on={}B  saved={}B",
            p_off.len(),
            p_on.len(),
            p_off.len() as i64 - p_on.len() as i64
        );
        let refs: Vec<(u64, &[u8])> = vec![(0, &p_on)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = "/tmp/vp9rs_adap_coef8.ivf";
        let yuv_ff = "/tmp/vp9rs_adap_coef8_ff.yuv";
        let yuv_vpx = "/tmp/vp9rs_adap_coef8_vpx.yuv";
        std::fs::write(ivf_path, &ivf).unwrap();
        decode_and_verify(ivf_path, yuv_ff, None, w, h);
        decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
        let mut expected = Vec::new();
        expected.extend_from_slice(&r_on.y);
        expected.extend_from_slice(&r_on.u);
        expected.extend_from_slice(&r_on.v);
        let ff = std::fs::read(yuv_ff).unwrap();
        let vpx = std::fs::read(yuv_vpx).unwrap();
        let _ = std::fs::remove_file(ivf_path);
        let _ = std::fs::remove_file(yuv_ff);
        let _ = std::fs::remove_file(yuv_vpx);
        assert_eq!(ff, vpx, "ff vs libvpx mismatch adaptive coef8");
        assert_eq!(ff, expected, "adaptive coef8 rec drift vs ffmpeg");
    }

    #[test]
    fn adaptive_coef_probs_16x16_zero_drift_ffmpeg_and_libvpx() {
        let (w, h, q_idx) = (352u32, 288u32, 64u8);
        let mut y1 = vec![0u8; (w * h) as usize];
        let uv_w = w.div_ceil(2) as usize;
        let uv_h = h.div_ceil(2) as usize;
        let mut u1 = vec![128u8; uv_w * uv_h];
        let mut v1 = vec![128u8; uv_w * uv_h];
        for r in 0..h as usize {
            for c in 0..w as usize {
                y1[r * w as usize + c] = (((r * 3 + c * 5) ^ ((r >> 2) * (c >> 1))) & 0xFF) as u8;
            }
        }
        for r in 0..uv_h {
            for c in 0..uv_w {
                u1[r * uv_w + c] = (100 + ((r + c) % 40)) as u8;
                v1[r * uv_w + c] = (150 - ((r * 2 + c) % 40)) as u8;
            }
        }
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let cfg_off = LossyConfig {
            q_idx,
            tx_8x8: true,
            tx_16x16: true,
            tx_32x32: false,
            tx_select: false,
            intra_modes: false,
            adaptive_split: false,
            split_8x8: false,
            loop_filter_level: 0,
            adaptive_probs: false,
            inter_me: false,
            subpel_me: false,
            fast_me: false,
        };
        let cfg_on = LossyConfig {
            adaptive_probs: true,
            ..cfg_off
        };
        let (p_off, _) = encode_intra_keyframe_lossy_cfg(&f1, cfg_off).unwrap();
        let (p_on, r_on) = encode_intra_keyframe_lossy_cfg(&f1, cfg_on).unwrap();
        eprintln!(
            "ADAP_COEF_16X16 key {w}x{h} q={q_idx}: off={}B  on={}B  saved={}B",
            p_off.len(),
            p_on.len(),
            p_off.len() as i64 - p_on.len() as i64
        );
        let refs: Vec<(u64, &[u8])> = vec![(0, &p_on)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = "/tmp/vp9rs_adap_coef16.ivf";
        let yuv_ff = "/tmp/vp9rs_adap_coef16_ff.yuv";
        let yuv_vpx = "/tmp/vp9rs_adap_coef16_vpx.yuv";
        std::fs::write(ivf_path, &ivf).unwrap();
        decode_and_verify(ivf_path, yuv_ff, None, w, h);
        decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
        let mut expected = Vec::new();
        expected.extend_from_slice(&r_on.y);
        expected.extend_from_slice(&r_on.u);
        expected.extend_from_slice(&r_on.v);
        let ff = std::fs::read(yuv_ff).unwrap();
        let vpx = std::fs::read(yuv_vpx).unwrap();
        let _ = std::fs::remove_file(ivf_path);
        let _ = std::fs::remove_file(yuv_ff);
        let _ = std::fs::remove_file(yuv_vpx);
        assert_eq!(ff, vpx, "ff vs libvpx mismatch adaptive coef16");
        assert_eq!(ff, expected, "adaptive coef16 rec drift vs ffmpeg");
    }

    #[test]
    fn adaptive_coef_probs_4x4_zero_drift_ffmpeg_and_libvpx() {
        let (w, h, q_idx) = (352u32, 288u32, 64u8);
        let mut y1 = vec![0u8; (w * h) as usize];
        let uv_w = w.div_ceil(2) as usize;
        let uv_h = h.div_ceil(2) as usize;
        let mut u1 = vec![128u8; uv_w * uv_h];
        let mut v1 = vec![128u8; uv_w * uv_h];
        for r in 0..h as usize {
            for c in 0..w as usize {
                y1[r * w as usize + c] = (((r * 5 + c * 3) ^ ((r >> 3) * (c >> 2))) & 0xFF) as u8;
            }
        }
        for r in 0..uv_h {
            for c in 0..uv_w {
                u1[r * uv_w + c] = (90 + ((r * 2 + c) % 60)) as u8;
                v1[r * uv_w + c] = (160 - ((r + c * 2) % 60)) as u8;
            }
        }
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let mut y2 = y1.clone();
        let mut u2 = u1.clone();
        let mut v2 = v1.clone();
        for r in 20..100usize {
            for c in 20..120usize {
                y2[r * w as usize + c] = y2[r * w as usize + c].wrapping_add(31);
            }
        }
        for r in 10..50usize {
            for c in 10..60usize {
                u2[r * uv_w + c] = u2[r * uv_w + c].wrapping_add(11);
                v2[r * uv_w + c] = v2[r * uv_w + c].wrapping_sub(9);
            }
        }
        let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
        let cfg_off = LossyConfig {
            q_idx,
            tx_8x8: false,
            tx_16x16: false,
            tx_32x32: false,
            tx_select: false,
            intra_modes: false,
            adaptive_split: false,
            split_8x8: false,
            loop_filter_level: 0,
            adaptive_probs: false,
            inter_me: false,
            subpel_me: false,
            fast_me: false,
        };
        let cfg_on = LossyConfig {
            adaptive_probs: true,
            ..cfg_off
        };
        // Keyframe
        let (p1_off, _) = encode_intra_keyframe_lossy_cfg(&f1, cfg_off).unwrap();
        let (p1_on, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg_on).unwrap();
        eprintln!(
            "ADAP_COEF_4X4 key {w}x{h} q={q_idx}: off={}B  on={}B  saved={}B",
            p1_off.len(),
            p1_on.len(),
            p1_off.len() as i64 - p1_on.len() as i64
        );
        // Inter P-frame
        let (p2_off, _) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_off).unwrap();
        let (p2_on, r2) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_on).unwrap();
        eprintln!(
            "ADAP_COEF_4X4 inter {w}x{h} q={q_idx}: off={}B  on={}B  saved={}B",
            p2_off.len(),
            p2_on.len(),
            p2_off.len() as i64 - p2_on.len() as i64
        );
        let refs: Vec<(u64, &[u8])> = vec![(0, &p1_on), (1, &p2_on)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = "/tmp/vp9rs_adap_coef4.ivf";
        let yuv_ff = "/tmp/vp9rs_adap_coef4_ff.yuv";
        let yuv_vpx = "/tmp/vp9rs_adap_coef4_vpx.yuv";
        std::fs::write(ivf_path, &ivf).unwrap();
        decode_and_verify(ivf_path, yuv_ff, None, w, h);
        decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
        let mut expected = Vec::new();
        for r in [&r1, &r2] {
            expected.extend_from_slice(&r.y);
            expected.extend_from_slice(&r.u);
            expected.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(yuv_ff).unwrap();
        let vpx = std::fs::read(yuv_vpx).unwrap();
        let _ = std::fs::remove_file(ivf_path);
        let _ = std::fs::remove_file(yuv_ff);
        let _ = std::fs::remove_file(yuv_vpx);
        assert_eq!(ff, vpx, "ff vs libvpx mismatch adaptive coef4");
        assert_eq!(ff, expected, "adaptive coef4 rec drift vs ffmpeg");
    }

    #[test]
    fn lossy_tx_select_key_and_inter_zero_drift_ffmpeg_and_libvpx() {
        for &(w, h, q_idx) in &[(128u32, 128u32, 64u8), (352u32, 288u32, 96u8)] {
            let mut cfg = LossyConfig::new(q_idx);
            cfg.tx_select = true;
            let (mut y1, u1, v1) = make_gradient(w, h);
            // Put sharp high-contrast stripes on the right half to trigger TX_8X8 alongside smooth TX_16X16.
            for r in 0..h as usize {
                for c in (w as usize / 2)..w as usize {
                    y1[r * w as usize + c] = if ((r / 2) + (c / 2)) & 1 == 0 {
                        220
                    } else {
                        30
                    };
                }
            }
            let mut y2 = y1.clone();
            let mut u2 = u1.clone();
            let mut v2 = v1.clone();
            for r in 16..80usize {
                for c in 16..80usize {
                    y2[r * w as usize + c] = y2[r * w as usize + c].wrapping_add(23);
                }
            }
            let uv_w = w.div_ceil(2) as usize;
            for r in 8..40usize {
                for c in 8..40usize {
                    u2[r * uv_w + c] = u2[r * uv_w + c].wrapping_add(9);
                    v2[r * uv_w + c] = v2[r * uv_w + c].wrapping_sub(7);
                }
            }
            let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
            let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
            let f3 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
            let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg).unwrap();
            let (p2, r2) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg).unwrap();
            let (p3, r3) = encode_inter_frame_lossy_cfg(&f3, &r2.as_frame(), cfg).unwrap();
            let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
            let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
            let ivf_path = format!("/tmp/vp9rs_txsel_{w}x{h}_q{q_idx}.ivf");
            let yuv_ff = format!("/tmp/vp9rs_txsel_{w}x{h}_q{q_idx}_ff.yuv");
            let yuv_vpx = format!("/tmp/vp9rs_txsel_{w}x{h}_q{q_idx}_vpx.yuv");
            std::fs::write(&ivf_path, &ivf).unwrap();
            decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
            decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);
            let mut expected = Vec::new();
            for r in [r1, r2, r3] {
                expected.extend_from_slice(&r.y);
                expected.extend_from_slice(&r.u);
                expected.extend_from_slice(&r.v);
            }
            let ff = std::fs::read(&yuv_ff).unwrap();
            let vpx = std::fs::read(&yuv_vpx).unwrap();
            let _ = std::fs::remove_file(&ivf_path);
            let _ = std::fs::remove_file(&yuv_ff);
            let _ = std::fs::remove_file(&yuv_vpx);
            assert_eq!(ff, vpx, "ff vs libvpx mismatch tx_select {w}x{h} q={q_idx}");
            assert_eq!(ff, expected, "tx_select rec drift {w}x{h} q={q_idx}");
        }
    }

    #[test]
    fn lossy_intra_modes_zero_drift_ffmpeg_and_libvpx() {
        // Test each mode cleanly on 256x256 and 352x288.
        let (w, h, q_idx) = (352u32, 288u32, 96u8);
        let mut y1 = vec![0u8; (w * h) as usize];
        let uv_w = w.div_ceil(2) as usize;
        let uv_h = h.div_ceil(2) as usize;
        let mut u1 = vec![128u8; uv_w * uv_h];
        let mut v1 = vec![128u8; uv_w * uv_h];
        for r in 0..h as usize {
            for c in 0..w as usize {
                y1[r * w as usize + c] = if r < h as usize / 2 && c < w as usize / 2 {
                    ((r * 2 + c * 2) & 0xFF) as u8
                } else if r < h as usize / 2 {
                    if (c / 4) & 1 == 0 {
                        210
                    } else {
                        40
                    }
                } else if c < w as usize / 2 {
                    if (r / 4) & 1 == 0 {
                        210
                    } else {
                        40
                    }
                } else {
                    128
                };
            }
        }
        for r in 0..uv_h {
            for c in 0..uv_w {
                u1[r * uv_w + c] = if (c / 4) & 1 == 0 { 110 } else { 150 };
                v1[r * uv_w + c] = if (r / 4) & 1 == 0 { 145 } else { 105 };
            }
        }
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let mut cfg_dc = LossyConfig::new(q_idx);
        cfg_dc.loop_filter_level = 0;
        let mut cfg_im = cfg_dc;
        cfg_im.intra_modes = true;
        let (p_dc, _) = encode_intra_keyframe_lossy_cfg(&f1, cfg_dc).unwrap();
        let (p_im, r_im) = encode_intra_keyframe_lossy_cfg(&f1, cfg_im).unwrap();
        eprintln!(
            "INTRA_MODES {w}x{h} q={q_idx}: dc={}B  modes={}B  saved={}B",
            p_dc.len(),
            p_im.len(),
            p_dc.len() as i64 - p_im.len() as i64
        );
        let refs: Vec<(u64, &[u8])> = vec![(0, &p_im)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ip = "/tmp/vp9rs_intra_352x288.ivf";
        let fp = "/tmp/vp9rs_intra_352x288_ff.yuv";
        let vp = "/tmp/vp9rs_intra_352x288_vpx.yuv";
        std::fs::write(ip, &ivf).unwrap();
        decode_and_verify(ip, fp, None, w, h);
        decode_and_verify(ip, vp, Some("libvpx-vp9"), w, h);
        let mut exp = Vec::new();
        exp.extend_from_slice(&r_im.y);
        exp.extend_from_slice(&r_im.u);
        exp.extend_from_slice(&r_im.v);
        let ff = std::fs::read(fp).unwrap();
        let vpx = std::fs::read(vp).unwrap();
        let _ = std::fs::remove_file(ip);
        let _ = std::fs::remove_file(fp);
        let _ = std::fs::remove_file(vp);
        assert_eq!(ff, vpx, "ff vs libvpx mismatch intra_modes 352x288");
        assert_eq!(ff, exp, "intra_modes rec drift 352x288");
        assert!(
            p_im.len() < p_dc.len(),
            "expected intra_modes to save bytes"
        );
        // Verify all 4 modes (DC, V, H, TM) individually on 128x128 with non-zero AC residuals.
        for &(name, mode) in &[
            ("DC", crate::intra::INTRA_DC),
            ("V", crate::intra::INTRA_V),
            ("H", crate::intra::INTRA_H),
            ("TM", crate::intra::INTRA_TM),
        ] {
            let mut y = vec![128u8; 128 * 128];
            let mut u = vec![128u8; 64 * 64];
            let mut v = vec![128u8; 64 * 64];
            for r in 0..128usize {
                for c in 0..128usize {
                    y[r * 128 + c] = if r < 64 {
                        if mode == crate::intra::INTRA_V {
                            if (c / 4) & 1 == 0 {
                                210
                            } else {
                                40
                            }
                        } else if mode == crate::intra::INTRA_H {
                            if (r / 4) & 1 == 0 {
                                210
                            } else {
                                40
                            }
                        } else if mode == crate::intra::INTRA_TM {
                            ((r * 2 + c * 2) & 0xFF) as u8
                        } else {
                            ((r ^ c) & 0xFF) as u8
                        }
                    } else {
                        match mode {
                            crate::intra::INTRA_V => (if (c / 4) & 1 == 0 { 190u8 } else { 40u8 })
                                .wrapping_add(((r - 64) / 2) as u8),
                            crate::intra::INTRA_H => (if (r / 4) & 1 == 0 { 190u8 } else { 40u8 })
                                .wrapping_add((c / 2) as u8),
                            crate::intra::INTRA_TM => ((r * 2 + c * 2 + 13) & 0xFF) as u8,
                            _ => ((r ^ c) & 0xFF) as u8,
                        }
                    };
                }
            }
            for r in 0..64usize {
                for c in 0..64usize {
                    u[r * 64 + c] = if (c / 4) & 1 == 0 { 110 } else { 150 };
                    v[r * 64 + c] = if (r / 4) & 1 == 0 { 145 } else { 105 };
                }
            }
            let f = Yuv420Frame::new(128, 128, &y, &u, &v).unwrap();
            let mut c_im = LossyConfig::new(64);
            c_im.loop_filter_level = 0;
            c_im.adaptive_probs = false;
            c_im.intra_modes = true;
            let (pk, rk) = encode_intra_keyframe_lossy_cfg(&f, c_im).unwrap();
            let ip = format!("/tmp/vp9rs_im_{name}.ivf");
            let fp = format!("/tmp/vp9rs_im_{name}_ff.yuv");
            let vp = format!("/tmp/vp9rs_im_{name}_vpx.yuv");
            std::fs::write(&ip, mux_ivf(128, 128, 30, 1, &[(0, &pk)]).unwrap()).unwrap();
            decode_and_verify(&ip, &fp, None, 128, 128);
            decode_and_verify(&ip, &vp, Some("libvpx-vp9"), 128, 128);
            let ff = std::fs::read(&fp).unwrap();
            let vpx = std::fs::read(&vp).unwrap();
            let mut exp = Vec::new();
            exp.extend_from_slice(&rk.y);
            exp.extend_from_slice(&rk.u);
            exp.extend_from_slice(&rk.v);
            let _ = std::fs::remove_file(&ip);
            let _ = std::fs::remove_file(&fp);
            let _ = std::fs::remove_file(&vp);
            assert_eq!(ff, vpx, "MODE {name} ff vs libvpx mismatch");
            assert_eq!(ff, exp, "MODE {name} rec drift");
        }
    }

    #[test]
    fn lossy_adaptive_split_zero_drift_ffmpeg_and_libvpx() {
        for &(w, h, q_idx) in &[(256u32, 256u32, 64u8), (352u32, 288u32, 96u8)] {
            let (mut y1, u1, v1) = make_gradient(w, h);
            // Bright UI rectangle in one quadrant to trigger keyframe split.
            for r in 0..32usize {
                for c in 0..32usize {
                    y1[r * w as usize + c] = 220;
                }
            }
            let mut y2 = y1.clone();
            let mut u2 = u1.clone();
            let mut v2 = v1.clone();
            // Localized motion in one 16x16 corner inside a 64x64 superblock.
            for r in 64..80usize {
                for c in 64..80usize {
                    y2[r * w as usize + c] = 235;
                }
            }
            let uv_w = w.div_ceil(2) as usize;
            for r in 32..40usize {
                for c in 32..40usize {
                    u2[r * uv_w + c] = 180;
                    v2[r * uv_w + c] = 90;
                }
            }
            let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
            let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
            let mut cfg_off = LossyConfig::new(q_idx);
            cfg_off.adaptive_split = false;
            let mut cfg_on = LossyConfig::new(q_idx);
            cfg_on.adaptive_split = true;
            cfg_on.tx_select = true;
            cfg_on.intra_modes = true;

            let (k_off, r_off) = encode_intra_keyframe_lossy_cfg(&f1, cfg_off).unwrap();
            let (p_off, _) = encode_inter_frame_lossy_cfg(&f2, &r_off.as_frame(), cfg_off).unwrap();
            let (k_on, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg_on).unwrap();
            let (p_on, r2) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_on).unwrap();
            eprintln!(
                "ADAP_SPLIT {w}x{h} q={q_idx}: key {}B->{}B  p {}B->{}B",
                k_off.len(),
                k_on.len(),
                p_off.len(),
                p_on.len()
            );
            let refs: Vec<(u64, &[u8])> = vec![(0, &k_on), (1, &p_on)];
            let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
            let ip = format!("/tmp/vp9rs_split_{w}x{h}_q{q_idx}.ivf");
            let fp = format!("/tmp/vp9rs_split_{w}x{h}_q{q_idx}_ff.yuv");
            let vp = format!("/tmp/vp9rs_split_{w}x{h}_q{q_idx}_vpx.yuv");
            std::fs::write(&ip, &ivf).unwrap();
            decode_and_verify(&ip, &fp, None, w, h);
            decode_and_verify(&ip, &vp, Some("libvpx-vp9"), w, h);
            let mut exp = Vec::new();
            for r in [r1, r2] {
                exp.extend_from_slice(&r.y);
                exp.extend_from_slice(&r.u);
                exp.extend_from_slice(&r.v);
            }
            let ff = std::fs::read(&fp).unwrap();
            let vpx = std::fs::read(&vp).unwrap();
            let _ = std::fs::remove_file(&ip);
            let _ = std::fs::remove_file(&fp);
            let _ = std::fs::remove_file(&vp);
            assert_eq!(ff, vpx, "ff vs libvpx mismatch adaptive_split {w}x{h}");
            assert_eq!(ff, exp, "adaptive_split rec drift {w}x{h}");
        }
    }

    #[test]
    fn frame_validation_rejects_short_buffers() {
        let y = vec![128u8; 64];
        let uv = vec![128u8; 16];
        assert!(Yuv420Frame::new(64, 64, &y, &uv, &uv).is_err());
        assert!(Yuv420Frame::from_packed(64, 64, &y).is_err());
        assert!(encode_ivf_keyframes(&[], 30, 1).is_err());
    }

    #[test]
    fn adaptive_inter_mode_and_mv_probs_zero_drift_ffmpeg_and_libvpx() {
        // Moving multi-frame sequence: a textured pattern that shifts right and down each
        // frame, so most blocks pick non-zero even-pel NEWMV vectors of varying magnitude
        // and sign, while the border padding region sticks with ZEROMV.
        let (w, h, q_idx) = (256u32, 256u32, 96u8);
        let n_frames = 6usize;
        let mut bufs = Vec::new();
        for f in 0..n_frames {
            let off = f * 12;
            let mut y = vec![0u8; (w * h) as usize];
            let mut u = vec![128u8; (w * h / 4) as usize];
            let mut v = vec![128u8; (w * h / 4) as usize];
            for r in 0..h as usize {
                for c in 0..w as usize {
                    let checker = (((r / 16) ^ (c / 16)) & 1) as u8 * 70;
                    y[r * w as usize + c] = 30
                        + checker
                        + (((r * 7 + c * 3 + off * 5) & 63) as u8)
                        + ((c / 8 + off) & 31) as u8;
                }
            }
            for r in 0..(h / 2) as usize {
                for c in 0..(w / 2) as usize {
                    u[r * (w / 2) as usize + c] = (100 + ((r * 3 + c + off * 3) % 50)) as u8;
                    v[r * (w / 2) as usize + c] = (150 - ((r + c * 2 + off * 2) % 50)) as u8;
                }
            }
            bufs.push((y, u, v));
        }
        let frames: Vec<Yuv420Frame<'_>> = bufs
            .iter()
            .map(|(y, u, v)| Yuv420Frame::new(w, h, y, u, v).unwrap())
            .collect();
        let cfg_off = LossyConfig {
            q_idx,
            tx_8x8: true,
            tx_16x16: false,
            tx_32x32: false,
            tx_select: false,
            intra_modes: false,
            adaptive_split: true,
            split_8x8: false,
            loop_filter_level: 0,
            adaptive_probs: false,
            inter_me: true,
            subpel_me: false,
            fast_me: false,
        };
        let cfg_on = LossyConfig {
            adaptive_probs: true,
            ..cfg_off
        };
        let (k_off, mut r_off) = encode_intra_keyframe_lossy_cfg(&frames[0], cfg_off).unwrap();
        let (k_on, r_on) = encode_intra_keyframe_lossy_cfg(&frames[0], cfg_on).unwrap();
        let mut pkts_off = vec![k_off];
        let mut pkts_on = vec![k_on];
        let mut recs_on = vec![r_on];
        for (_, frame) in frames.iter().enumerate().skip(1) {
            let (p_off, r) =
                encode_inter_frame_lossy_cfg(frame, &r_off.as_frame(), cfg_off).unwrap();
            let (p_on, r2) =
                encode_inter_frame_lossy_cfg(frame, &recs_on.last().unwrap().as_frame(), cfg_on)
                    .unwrap();
            pkts_off.push(p_off);
            pkts_on.push(p_on);
            recs_on.push(r2);
            r_off = r;
        }
        let total_off: usize = pkts_off.iter().map(|p| p.len()).sum();
        let total_on: usize = pkts_on.iter().map(|p| p.len()).sum();
        eprintln!(
            "ADAP_INTER_MODE_MV {w}x{h} q={q_idx} {n_frames} frames: adaptive off={}B  on={}B  saved={}B",
            total_off,
            total_on,
            total_off as i64 - total_on as i64
        );
        let refs: Vec<(u64, &[u8])> = pkts_on
            .iter()
            .enumerate()
            .map(|(i, p)| (i as u64, p.as_slice()))
            .collect();
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = "/tmp/vp9rs_adap_im_mv.ivf";
        let yuv_ff = "/tmp/vp9rs_adap_im_mv_ff.yuv";
        let yuv_vpx = "/tmp/vp9rs_adap_im_mv_vpx.yuv";
        std::fs::write(ivf_path, &ivf).unwrap();
        decode_and_verify(ivf_path, yuv_ff, None, w, h);
        decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
        let mut expected = Vec::new();
        for r in &recs_on {
            expected.extend_from_slice(&r.y);
            expected.extend_from_slice(&r.u);
            expected.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(yuv_ff).unwrap();
        let vpx = std::fs::read(yuv_vpx).unwrap();
        let _ = std::fs::remove_file(ivf_path);
        let _ = std::fs::remove_file(yuv_ff);
        let _ = std::fs::remove_file(yuv_vpx);
        assert_eq!(
            ff, vpx,
            "ff vs libvpx mismatch adaptive inter_mode/mv_probs"
        );
        assert_eq!(
            ff, expected,
            "adaptive inter_mode/mv_probs rec drift vs ffmpeg"
        );
    }

    /// Deterministic 256x256 moving-gradient sequence with plausible motion.
    fn rc_moving_seq(n: usize) -> Vec<Yuv420Buf> {
        let (w, h) = (256u32, 256u32);
        let mut frames = Vec::with_capacity(n);
        for t in 0..n {
            let mut y = vec![0u8; (w * h) as usize];
            for r in 0..h as usize {
                for c in 0..w as usize {
                    y[r * w as usize + c] = ((c * 2 + r + t * 7) % 256) as u8;
                }
            }
            let u = vec![((t * 11) % 256) as u8; ((w / 2) * (h / 2)) as usize];
            let v = vec![((t * 3 + 40) % 256) as u8; ((w / 2) * (h / 2)) as usize];
            frames.push(Yuv420Buf {
                width: w,
                height: h,
                y,
                u,
                v,
            });
        }
        frames
    }

    /// Encodes a sequence with the `RateController`, decodes with both
    /// FFmpeg native `vp9` and `libvpx-vp9`, and verifies bit-exact zero
    /// reconstruction drift. Returns (total payload bytes, avg luma PSNR dB).
    fn rc_encode_and_check_drift(
        name: &str,
        mode: crate::rc::BitrateMode,
        kbps: u32,
        frames: &[Yuv420Buf],
    ) -> (usize, f64) {
        use crate::rc::{RateControlMode, RateController};
        let rc_mode = RateControlMode::TargetBitrate {
            bitrate_kbps: kbps,
            fps_num: 30,
            fps_den: 1,
            mode,
        };
        let mut rc = RateController::new(rc_mode);
        let (w, h) = (frames[0].width, frames[0].height);
        let mut payloads = Vec::with_capacity(frames.len());
        let mut recs: Vec<Yuv420Buf> = Vec::with_capacity(frames.len());
        for (i, f) in frames.iter().enumerate() {
            let is_key = i == 0 || i % 4 == 0;
            let q = rc.next_q(is_key, w, h);
            let cfg = LossyConfig::new(q);
            let (data, rec) = if is_key {
                encode_intra_keyframe_lossy_cfg(&f.as_frame(), cfg).unwrap()
            } else {
                encode_inter_frame_lossy_cfg(&f.as_frame(), &recs[i - 1].as_frame(), cfg).unwrap()
            };
            rc.update(is_key, data.len());
            payloads.push(data);
            recs.push(rec);
        }
        let st = rc.stats();
        let total_bytes: usize = payloads.iter().map(|p| p.len()).sum();
        let refs: Vec<(u64, &[u8])> = payloads
            .iter()
            .enumerate()
            .map(|(i, p)| (i as u64, p.as_slice()))
            .collect();
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = format!("/tmp/vp9rs_rc_{name}.ivf");
        let yuv_ff = format!("/tmp/vp9rs_rc_{name}_ff.yuv");
        let yuv_vpx = format!("/tmp/vp9rs_rc_{name}_vpx.yuv");
        std::fs::write(&ivf_path, &ivf).unwrap();
        decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
        decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);
        let mut expected = Vec::new();
        for r in &recs {
            expected.extend_from_slice(&r.y);
            expected.extend_from_slice(&r.u);
            expected.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(&yuv_ff).unwrap();
        let vpx = std::fs::read(&yuv_vpx).unwrap();
        let _ = std::fs::remove_file(&ivf_path);
        let _ = std::fs::remove_file(&yuv_ff);
        let _ = std::fs::remove_file(&yuv_vpx);
        assert_eq!(ff, vpx, "{name}: ff vs libvpx decode mismatch");
        assert_eq!(ff, expected, "{name}: zero-drift violation");
        // Luma PSNR across all frames vs the source.
        let mut sse = 0u64;
        for (f, r) in frames.iter().zip(&recs) {
            for (a, b) in f.y.iter().zip(&r.y) {
                let d = i32::from(*a) - i32::from(*b);
                sse += (d * d) as u64;
            }
        }
        let psnr = if sse == 0 {
            f64::INFINITY
        } else {
            let n = frames.len() as f64 * f64::from(w) * f64::from(h);
            10.0 * (255.0 * 255.0 * n / sse as f64).log10()
        };
        println!(
            "RC {name}: target {kbps} kbps, achieved {} kbps ({} frames, {total_bytes} B), PSNR {psnr:.2} dB",
            st.achieved_kbps, st.frames,
        );
        (total_bytes, psnr)
    }

    #[test]
    fn rate_controller_bitrate_convergence_zero_drift() {
        use crate::rc::BitrateMode;
        let frames = rc_moving_seq(12);
        for mode in [BitrateMode::Cbr, BitrateMode::Vbr] {
            let label = match mode {
                BitrateMode::Cbr => "cbr",
                BitrateMode::Vbr => "vbr",
            };
            let (lo_bytes, lo_psnr) =
                rc_encode_and_check_drift(&format!("{label}_300"), mode, 300, &frames);
            let (hi_bytes, hi_psnr) =
                rc_encode_and_check_drift(&format!("{label}_1500"), mode, 1500, &frames);
            assert!(
                hi_bytes > lo_bytes,
                "{label}: higher target must yield more bytes"
            );
            assert!(
                hi_psnr >= lo_psnr,
                "{label}: higher target must not lower PSNR"
            );
        }
    }

    #[test]
    fn lossy_tx32x32_and_select_zero_drift_ffmpeg_and_libvpx() {
        use crate::backend::{encode_from_analysis, AnalysisBackend, CpuAnalysisBackend};

        for &(label, w, h, q_idx, tx_select) in &[
            ("allow32_256", 256u32, 256u32, 64u8, false),
            ("allow32_352x288", 352u32, 288u32, 96u8, false),
            ("select32_256", 256u32, 256u32, 64u8, true),
            // mi_rows = 15 (15 % 8 == 7): reproduces the 1920x1080 bottom-SB overhang.
            ("edge_128x120", 128u32, 120u32, 64u8, false),
        ] {
            let mut cfg_base = LossyConfig::new(q_idx);
            cfg_base.tx_select = tx_select;
            let mut cfg32 = cfg_base;
            cfg32.tx_32x32 = true;

            let (mut y1, u1, v1) = make_gradient(w, h);
            if tx_select {
                // Inject sharp texture on right half so TX_MODE_SELECT mixes 8x8/16x16/32x32.
                for r in 0..h as usize {
                    for c in (w as usize / 2)..w as usize {
                        let checker = ((r / 4 + c / 4) & 1) as u8;
                        y1[r * w as usize + c] = if checker == 0 { 32 } else { 224 };
                    }
                }
            }
            let mut y2 = y1.clone();
            let mut u2 = u1.clone();
            let mut v2 = v1.clone();
            for r in 16..112usize {
                for c in 16..112usize {
                    y2[r * w as usize + c] = y2[r * w as usize + c].wrapping_add(19);
                }
            }
            let uv_w = w.div_ceil(2) as usize;
            for r in 8..56usize {
                for c in 8..56usize {
                    u2[r * uv_w + c] = u2[r * uv_w + c].wrapping_add(7);
                    v2[r * uv_w + c] = v2[r * uv_w + c].wrapping_sub(5);
                }
            }
            let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
            let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
            let f3 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();

            let (kb, rb) = encode_intra_keyframe_lossy_cfg(&f1, cfg_base).unwrap();
            let (pb, _) = encode_inter_frame_lossy_cfg(&f2, &rb.as_frame(), cfg_base).unwrap();

            let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg32).unwrap();
            let (p2, r2) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg32).unwrap();
            let (p3, r3) = encode_inter_frame_lossy_cfg(&f3, &r2.as_frame(), cfg32).unwrap();
            eprintln!(
                "TX32X32 {label} {w}x{h} q={q_idx}: key {}B->{}B  p2 {}B->{}B  p3={}B",
                kb.len(),
                p1.len(),
                pb.len(),
                p2.len(),
                p3.len()
            );

            // Verify backend round-trip matches direct encoding byte-exact.
            let mut backend = CpuAnalysisBackend;
            let (ak, br1) = backend.analyze_frame(&f1, None, cfg32).unwrap();
            assert_eq!(br1.y, r1.y, "{label} backend key rec mismatch");
            assert_eq!(
                encode_from_analysis(&ak).unwrap(),
                p1,
                "{label} backend key pkt mismatch"
            );
            let (ap, br2) = backend
                .analyze_frame(&f2, Some(&br1.as_frame()), cfg32)
                .unwrap();
            assert_eq!(br2.y, r2.y, "{label} backend inter rec mismatch");
            assert_eq!(
                encode_from_analysis(&ap).unwrap(),
                p2,
                "{label} backend inter pkt mismatch"
            );

            let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
            let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
            let ivf_path = format!("/tmp/vp9rs_tx32_{label}.ivf");
            let yuv_ff = format!("/tmp/vp9rs_tx32_{label}_ff.yuv");
            let yuv_vpx = format!("/tmp/vp9rs_tx32_{label}_vpx.yuv");
            std::fs::write(&ivf_path, &ivf).unwrap();
            decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
            decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);

            let mut expected_rec = Vec::new();
            for r in [&r1, &r2, &r3] {
                expected_rec.extend_from_slice(&r.y);
                expected_rec.extend_from_slice(&r.u);
                expected_rec.extend_from_slice(&r.v);
            }
            let ff = std::fs::read(&yuv_ff).unwrap();
            let vpx = std::fs::read(&yuv_vpx).unwrap();
            let _ = std::fs::remove_file(&ivf_path);
            let _ = std::fs::remove_file(&yuv_ff);
            let _ = std::fs::remove_file(&yuv_vpx);
            assert_eq!(ff, vpx, "ff vs libvpx mismatch {label}");
            if ff != expected_rec {
                let frame_len = (w * h) as usize + 2 * uv_w * h.div_ceil(2) as usize;
                let mut diffs = 0usize;
                let mut first = None;
                for i in 0..ff.len() {
                    if ff[i] != expected_rec[i] {
                        diffs += 1;
                        if first.is_none() {
                            let f = i / frame_len;
                            let off = i % frame_len;
                            let y_len = (w * h) as usize;
                            let uv_len = uv_w * h.div_ceil(2) as usize;
                            let (pl, r, c) = if off < y_len {
                                ("Y", off / w as usize, off % w as usize)
                            } else if off < y_len + uv_len {
                                let o = off - y_len;
                                ("U", o / uv_w, o % uv_w)
                            } else {
                                let o = off - y_len - uv_len;
                                ("V", o / uv_w, o % uv_w)
                            };
                            first = Some((f, pl, r, c, ff[i], expected_rec[i]));
                        }
                    }
                }
                panic!("tx32 rec drift vs ffmpeg {label}: {diffs} diffs, first={first:?}");
            }
        }
    }

    #[test]
    fn lossy_multiref_golden_altref_zero_drift_ffmpeg_and_libvpx() {
        let (w, h) = (256u32, 192u32);
        let uv_w = w.div_ceil(2) as usize;
        let uv_h = h.div_ceil(2) as usize;
        let (y0, u0, v0) = make_gradient(w, h);
        // Build a rich textured background so blocks match their exact source frame.
        let mut bg_y = y0;
        let bg_u = u0;
        let bg_v = v0;
        for r in 0..h as usize {
            for c in 0..w as usize {
                let tex = (((r * 13 + c * 7) ^ (r / 8 * 29 + c / 8 * 17)) & 63) as u8;
                bg_y[r * w as usize + c] = bg_y[r * w as usize + c].wrapping_add(tex);
            }
        }
        // Frame 1: bright foreground box covers left region (32..128, 32..128).
        let (mut y1, mut u1, mut v1) = (bg_y.clone(), bg_u.clone(), bg_v.clone());
        for r in 32..128usize {
            for c in 32..128usize {
                y1[r * w as usize + c] = 230u8.saturating_sub(((r + c) & 31) as u8);
            }
        }
        for r in 16..64usize {
            for c in 16..64usize {
                u1[r * uv_w + c] = 60;
                v1[r * uv_w + c] = 200;
            }
        }
        // Frame 2: foreground box moves right (112..208, 32..128), revealing KF background on left.
        let (mut y2, mut u2, mut v2) = (bg_y.clone(), bg_u.clone(), bg_v.clone());
        for r in 32..128usize {
            for c in 112..208usize {
                y2[r * w as usize + c] = 230u8.saturating_sub(((r + c) & 31) as u8);
            }
        }
        for r in 16..64usize {
            for c in 56..104usize {
                u2[r * uv_w + c] = 60;
                v2[r * uv_w + c] = 200;
            }
        }
        // Frame 3: left matches KF (GOLDEN), middle matches Frame 1 (ALTREF), bottom strip moves.
        let (mut y3, mut u3, mut v3) = (bg_y.clone(), bg_u.clone(), bg_v.clone());
        for r in 32..128usize {
            for c in 32..128usize {
                y3[r * w as usize + c] = y1[r * w as usize + c];
            }
        }
        for r in 16..64usize {
            for c in 16..64usize {
                u3[r * uv_w + c] = u1[r * uv_w + c];
                v3[r * uv_w + c] = v1[r * uv_w + c];
            }
        }
        for r in 128..176usize {
            for c in 96..192usize {
                y3[r * w as usize + c] = 40u8.wrapping_add(((r * 3 + c * 5) & 63) as u8);
            }
        }
        let f0 = Yuv420Frame::new(w, h, &bg_y, &bg_u, &bg_v).unwrap();
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
        let f3 = Yuv420Frame::new(w, h, &y3, &u3, &v3).unwrap();

        let cfg = LossyConfig::new(64);
        let (k0, r0) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();

        // Single-ref baseline (LAST only).
        let (s1, sr1) = encode_inter_frame_lossy_cfg(&f1, &r0.as_frame(), cfg).unwrap();
        let (s2, sr2) = encode_inter_frame_lossy_cfg(&f2, &sr1.as_frame(), cfg).unwrap();
        let (s3, _) = encode_inter_frame_lossy_cfg(&f3, &sr2.as_frame(), cfg).unwrap();

        // Multi-ref: slot 0=LAST, slot 1=GOLDEN (KF), slot 2=ALTREF (F1).
        // KF refreshes all slots (0xFF).
        // P1 reads [0, 1, 2], refreshes slot 0 (LAST) and slot 2 (ALTREF=F1): 0b0000_0101 = 0x05.
        let (p1, r1) = encode_inter_frame_lossy_refs(
            &f1,
            &r0.as_frame(),
            Some(&r0.as_frame()),
            None,
            [0, 1, 2],
            0x05,
            cfg,
        )
        .unwrap();
        // P2 reads [0=P1, 1=KF, 2=P1], refreshes slot 0 (LAST=P2): 0x01.
        let (p2, r2) = encode_inter_frame_lossy_refs(
            &f2,
            &r1.as_frame(),
            Some(&r0.as_frame()),
            Some(&r1.as_frame()),
            [0, 1, 2],
            0x01,
            cfg,
        )
        .unwrap();
        // P3 reads [0=P2, 1=KF, 2=P1], refreshes slot 0: 0x01.
        let (p3, r3) = encode_inter_frame_lossy_refs(
            &f3,
            &r2.as_frame(),
            Some(&r0.as_frame()),
            Some(&r1.as_frame()),
            [0, 1, 2],
            0x01,
            cfg,
        )
        .unwrap();

        let single_total = s1.len() + s2.len() + s3.len();
        let multi_total = p1.len() + p2.len() + p3.len();
        eprintln!(
            "MULTIREF 256x192 q=64: p1 {}B->{}B  p2 {}B->{}B  p3 {}B->{}B  total {}B->{}B ({:.1}%)",
            s1.len(),
            p1.len(),
            s2.len(),
            p2.len(),
            s3.len(),
            p3.len(),
            single_total,
            multi_total,
            (multi_total as f64 - single_total as f64) * 100.0 / single_total as f64
        );
        assert!(
            multi_total < single_total,
            "expected multi-ref ({multi_total} B) to beat single-ref ({single_total} B) on occluded background"
        );

        let refs: Vec<(u64, &[u8])> = vec![(0, &k0), (1, &p1), (2, &p2), (3, &p3)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = "/tmp/vp9rs_multiref.ivf";
        let yuv_ff = "/tmp/vp9rs_multiref_ff.yuv";
        let yuv_vpx = "/tmp/vp9rs_multiref_vpx.yuv";
        std::fs::write(ivf_path, &ivf).unwrap();
        decode_and_verify(ivf_path, yuv_ff, None, w, h);
        decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);

        let mut expected_rec = Vec::new();
        for r in [&r0, &r1, &r2, &r3] {
            expected_rec.extend_from_slice(&r.y);
            expected_rec.extend_from_slice(&r.u);
            expected_rec.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(yuv_ff).unwrap();
        let vpx = std::fs::read(yuv_vpx).unwrap();
        let _ = std::fs::remove_file(ivf_path);
        let _ = std::fs::remove_file(yuv_ff);
        let _ = std::fs::remove_file(yuv_vpx);
        assert_eq!(ff, vpx, "ff vs libvpx mismatch multiref");
        if ff != expected_rec {
            let frame_len = (w * h) as usize + 2 * uv_w * uv_h;
            let mut diffs = 0usize;
            let mut first = None;
            for i in 0..ff.len() {
                if ff[i] != expected_rec[i] {
                    diffs += 1;
                    if first.is_none() {
                        let f = i / frame_len;
                        let off = i % frame_len;
                        let y_len = (w * h) as usize;
                        let uv_len = uv_w * uv_h;
                        let (pl, r, c) = if off < y_len {
                            ("Y", off / w as usize, off % w as usize)
                        } else if off < y_len + uv_len {
                            let o = off - y_len;
                            ("U", o / uv_w, o % uv_w)
                        } else {
                            let o = off - y_len - uv_len;
                            ("V", o / uv_w, o % uv_w)
                        };
                        first = Some((f, pl, r, c, ff[i], expected_rec[i]));
                    }
                }
            }
            panic!("multiref rec drift vs ffmpeg: {diffs} diffs, first={first:?}");
        }
    }

    #[test]
    fn lossy_hidden_altref_show_existing_zero_drift_ffmpeg_and_libvpx() {
        let (w, h) = (192u32, 128u32);
        let (y0, u0, v0) = make_gradient(w, h);
        // Frame 3 (future ALTREF) introduces a textured patch that Frames 1 & 2 partially reveal.
        let mut y3 = y0.clone();
        for r in 16..112usize {
            for c in 64..160usize {
                y3[r * w as usize + c] =
                    y3[r * w as usize + c].wrapping_add((((r * 5 + c * 9) & 63) as u8) + 20);
            }
        }
        let mut y1 = y0.clone();
        let mut y2 = y0.clone();
        for r in 16..112usize {
            for c in 64..112usize {
                y1[r * w as usize + c] = y3[r * w as usize + c];
                y2[r * w as usize + c] = y3[r * w as usize + c];
            }
        }
        for r in 16..112usize {
            for c in 112..144usize {
                y2[r * w as usize + c] = y3[r * w as usize + c];
            }
        }
        let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
        let f1 = Yuv420Frame::new(w, h, &y1, &u0, &v0).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u0, &v0).unwrap();
        let f3 = Yuv420Frame::new(w, h, &y3, &u0, &v0).unwrap();

        let cfg = LossyConfig::new(64);
        let (k0, r0) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();

        // Hidden future ALTREF (show_frame = false) stored in slot 2 (refresh = 0x04).
        let (alt_hidden, r3) = encode_inter_frame_lossy_refs_show(
            &f3,
            &r0.as_frame(),
            None,
            None,
            [0, 1, 2],
            0x04,
            false,
            cfg,
        )
        .unwrap();
        // Visible f1 predicts from LAST=r0 (slot 0), GOLDEN=r0 (slot 1), ALTREF=r3 (slot 2).
        let (p1, r1) = encode_inter_frame_lossy_refs(
            &f1,
            &r0.as_frame(),
            Some(&r0.as_frame()),
            Some(&r3.as_frame()),
            [0, 1, 2],
            0x01,
            cfg,
        )
        .unwrap();
        // Visible f2 predicts from LAST=r1 (slot 0), GOLDEN=r0 (slot 1), ALTREF=r3 (slot 2).
        let (p2, r2) = encode_inter_frame_lossy_refs(
            &f2,
            &r1.as_frame(),
            Some(&r0.as_frame()),
            Some(&r3.as_frame()),
            [0, 1, 2],
            0x01,
            cfg,
        )
        .unwrap();
        // Display future frame f3 with a 1-byte show_existing_frame(slot=2) packet.
        let show3 = build_show_existing_frame_packet(2).unwrap();
        assert_eq!(show3, vec![0x8A]);

        // Pack [hidden_altref, visible_p1] into a VP9 superframe (WebM-safe).
        let sf1 = crate::superframe::build_superframe(&[&alt_hidden, &p1]).unwrap();
        let frames: Vec<(u64, &[u8])> = vec![(0, &k0), (1, &sf1), (2, &p2), (3, &show3)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &frames).unwrap();

        let ivf_path = "/tmp/vp9rs_hidden_altref.ivf";
        let yuv_ff = "/tmp/vp9rs_hidden_altref_ff.yuv";
        let yuv_vpx = "/tmp/vp9rs_hidden_altref_vpx.yuv";
        std::fs::write(ivf_path, &ivf).unwrap();
        decode_and_verify(ivf_path, yuv_ff, None, w, h);
        decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);

        let mut expected_rec = Vec::new();
        for r in [&r0, &r1, &r2, &r3] {
            expected_rec.extend_from_slice(&r.y);
            expected_rec.extend_from_slice(&r.u);
            expected_rec.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(yuv_ff).unwrap();
        let vpx = std::fs::read(yuv_vpx).unwrap();
        let _ = std::fs::remove_file(ivf_path);
        let _ = std::fs::remove_file(yuv_ff);
        let _ = std::fs::remove_file(yuv_vpx);
        assert_eq!(ff, vpx, "ff vs libvpx mismatch hidden altref");
        assert_eq!(ff, expected_rec, "hidden altref rec drift vs ffmpeg");
        assert!(build_show_existing_frame_packet(8).is_err());

        eprintln!(
            "HIDDEN_ALTREF 192x128 q=64: kf={}B alt_hidden={}B p1={}B p2={}B show3={}B (superframe={}B)",
            k0.len(),
            alt_hidden.len(),
            p1.len(),
            p2.len(),
            show3.len(),
            sf1.len()
        );
    }

    #[test]
    fn lossy_loopfilter_sharpness_and_deltas_zero_drift_ffmpeg_and_libvpx() {
        let (w, h) = (192u32, 128u32);
        let (y0, u0, v0) = make_gradient(w, h);
        let mut y1 = y0.clone();
        for r in 24..96usize {
            for c in 24..128usize {
                y1[r * w as usize + c] = y1[r * w as usize + c].wrapping_add(23);
            }
        }
        let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
        let f1 = Yuv420Frame::new(w, h, &y1, &u0, &v0).unwrap();
        let cfg = LossyConfig::new(96);

        let lf_kf = crate::loopfilter::LoopFilterTuning {
            sharpness: 4,
            delta_enabled: true,
            ref_deltas: [Some(4), None, None, None],
            mode_deltas: [None; 2],
        };
        let lf_p = crate::loopfilter::LoopFilterTuning {
            sharpness: 3,
            delta_enabled: true,
            ref_deltas: [None, Some(-2), Some(4), None],
            mode_deltas: [Some(-4), Some(6)],
        };
        let (k0, r0) = encode_intra_keyframe_lossy_lf(&f0, cfg, lf_kf).unwrap();
        let (p1, r1) = encode_inter_frame_lossy_refs_lf(
            &f1,
            &r0.as_frame(),
            Some(&r0.as_frame()),
            None,
            [0, 1, 2],
            0x01,
            true,
            cfg,
            lf_p,
        )
        .unwrap();

        let frames: Vec<(u64, &[u8])> = vec![(0, &k0), (1, &p1)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &frames).unwrap();
        let ivf_path = "/tmp/vp9rs_lf_tuning.ivf";
        let yuv_ff = "/tmp/vp9rs_lf_tuning_ff.yuv";
        let yuv_vpx = "/tmp/vp9rs_lf_tuning_vpx.yuv";
        std::fs::write(ivf_path, &ivf).unwrap();
        decode_and_verify(ivf_path, yuv_ff, None, w, h);
        decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);

        let mut expected_rec = Vec::new();
        for r in [&r0, &r1] {
            expected_rec.extend_from_slice(&r.y);
            expected_rec.extend_from_slice(&r.u);
            expected_rec.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(yuv_ff).unwrap();
        let vpx = std::fs::read(yuv_vpx).unwrap();
        let _ = std::fs::remove_file(ivf_path);
        let _ = std::fs::remove_file(yuv_ff);
        let _ = std::fs::remove_file(yuv_vpx);
        assert_eq!(ff, vpx, "ff vs libvpx mismatch lf tuning");
        assert_eq!(ff, expected_rec, "lf tuning rec drift vs ffmpeg");
    }

    #[test]
    fn lossy_compound_prediction_zero_drift_ffmpeg_and_libvpx() {
        let (w, h) = (192u32, 128u32);
        let (y0, u0, v0) = make_gradient(w, h);
        // Frame 2 has a distinct textured pattern so 50/50 dissolve is strongly distinct from f0.
        let mut y2 = y0.clone();
        for r in 0..h as usize {
            for c in 0..w as usize {
                y2[r * w as usize + c] =
                    (((r * 7 + c * 11) ^ (r / 8 * 19 + c / 8 * 23)) & 0xFF) as u8;
            }
        }
        // Frame 1 is an exact 50/50 dissolve between f0 and f2.
        let y1: Vec<u8> = y0
            .iter()
            .zip(y2.iter())
            .map(|(&a, &b)| ((u16::from(a) + u16::from(b) + 1) >> 1) as u8)
            .collect();
        let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
        let f1 = Yuv420Frame::new(w, h, &y1, &u0, &v0).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u0, &v0).unwrap();

        let cfg = LossyConfig::new(64);
        let (k0, r0) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();
        // Hidden future ALTREF (f2) stored in slot 2.
        let (alt2, r2) = encode_inter_frame_lossy_refs_show(
            &f2,
            &r0.as_frame(),
            None,
            None,
            [0, 1, 2],
            0x04,
            false,
            cfg,
        )
        .unwrap();
        // Use exact avg of reconstructed r0 and r2 so prediction matches decoded refs bit-exact.
        let y1_exact = average_planes(&r0.y, &r2.y);
        let u1_exact = average_planes(&r0.u, &r2.u);
        let v1_exact = average_planes(&r0.v, &r2.v);
        let f1_exact = Yuv420Frame::new(w, h, &y1_exact, &u1_exact, &v1_exact).unwrap();
        // Single-ref baseline for f1.
        let (p1_single, _) = encode_inter_frame_lossy_cfg(&f1_exact, &r0.as_frame(), cfg).unwrap();
        // Compound prediction for f1 blending LAST/GOLDEN (f0) with ALTREF (f2).
        let (p1_comp_exact, r1_exact) = encode_inter_frame_lossy_compound(
            &f1_exact,
            &r0.as_frame(),
            &r0.as_frame(),
            &r2.as_frame(),
            [0, 1, 2],
            0x01,
            cfg,
        )
        .unwrap();
        assert!(
            p1_comp_exact.len() < p1_single.len(),
            "compound exact ({}) should beat single-ref ({}) on 50/50 dissolve",
            p1_comp_exact.len(),
            p1_single.len()
        );
        let (p1_single_dissolve, _) =
            encode_inter_frame_lossy_cfg(&f1, &r0.as_frame(), cfg).unwrap();
        let (p1_comp_dissolve, r1_dissolve) = encode_inter_frame_lossy_compound(
            &f1,
            &r0.as_frame(),
            &r0.as_frame(),
            &r2.as_frame(),
            [0, 1, 2],
            0x01,
            cfg,
        )
        .unwrap();
        assert!(
            p1_comp_dissolve.len() < p1_single_dissolve.len(),
            "compound dissolve ({}) should beat single-ref ({}) on 50/50 dissolve",
            p1_comp_dissolve.len(),
            p1_single_dissolve.len()
        );
        eprintln!(
            "COMPOUND 192x128 q=64: exact single={}B comp={}B ({:.1}%) | dissolve single={}B comp={}B ({:.1}%)",
            p1_single.len(),
            p1_comp_exact.len(),
            (p1_comp_exact.len() as f64 - p1_single.len() as f64) * 100.0 / p1_single.len() as f64,
            p1_single_dissolve.len(),
            p1_comp_dissolve.len(),
            (p1_comp_dissolve.len() as f64 - p1_single_dissolve.len() as f64) * 100.0
                / p1_single_dissolve.len() as f64,
        );
        let show2 = build_show_existing_frame_packet(2).unwrap();
        for (tag, p1, r1) in [
            ("exact", &p1_comp_exact, &r1_exact),
            ("dissolve", &p1_comp_dissolve, &r1_dissolve),
        ] {
            let sf1 = crate::superframe::build_superframe(&[&alt2, p1]).unwrap();
            let frames: Vec<(u64, &[u8])> = vec![(0, &k0), (1, &sf1), (2, &show2)];
            let ivf = mux_ivf(w as u16, h as u16, 30, 1, &frames).unwrap();
            let ivf_path = format!("/tmp/vp9rs_compound_{tag}.ivf");
            let yuv_ff = format!("/tmp/vp9rs_compound_{tag}_ff.yuv");
            let yuv_vpx = format!("/tmp/vp9rs_compound_{tag}_vpx.yuv");
            std::fs::write(&ivf_path, &ivf).unwrap();
            decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
            decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);
            let ff = std::fs::read(&yuv_ff).unwrap();
            let vpx = std::fs::read(&yuv_vpx).unwrap();
            let _ = std::fs::remove_file(&ivf_path);
            let _ = std::fs::remove_file(&yuv_ff);
            let _ = std::fs::remove_file(&yuv_vpx);
            let mut expected_rec = Vec::new();
            for r in [&r0, r1, &r2] {
                expected_rec.extend_from_slice(&r.y);
                expected_rec.extend_from_slice(&r.u);
                expected_rec.extend_from_slice(&r.v);
            }
            assert_eq!(ff, vpx, "ff vs libvpx mismatch compound ({tag})");
            assert_eq!(ff, expected_rec, "compound rec drift vs ffmpeg ({tag})");
        }
    }
}
