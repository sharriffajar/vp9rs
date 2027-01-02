//! DC prediction, 4x4/8x8 coefficient entropy coding, and superblock residual builders.

use super::transform::{
    fdct4x4, idct4x4_add, quantize_4x4_dct_ex, quantize_8x8_dct_ex, vp9_fwht4x4_lossless,
};
use crate::bool_coder::BoolEncoder;
use crate::tables::{
    CAT_PROBS, COEF_BAND_4X4, COEF_BAND_8X8, DEFAULT_COEF_PROBS_8X8, PARETO8_FULL, PT_ENERGY_CLASS,
    SCAN_4X4,
};

/// Encodes a single 8x8 transform block's coefficients using VP9 §9.3 token coding.
#[inline]
pub(super) fn encode_block_coeffs_8x8(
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
pub(super) fn encode_block_coeffs_8x8_probs(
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

pub(super) fn encode_block_coeffs_8x8_probs_tx(
    enc: &mut BoolEncoder,
    coeffs_row_major: &[i32; 64],
    tx_type: crate::adst::TxType,
    probs: &[[[u8; 3]; 6]; 6],
    init_ctx: usize,
) -> u8 {
    let mut any_nz = 0i32;
    for &v in coeffs_row_major {
        any_nz |= v;
    }
    if any_nz == 0 {
        enc.write_bool(probs[COEF_BAND_8X8[0]][init_ctx][0], false);
        return 0;
    }

    let scan_order = crate::adst::scan_8x8_for_tx_type(tx_type);
    let mut eob = 0usize;
    for (i, &scan_pos) in scan_order.iter().enumerate().rev() {
        if coeffs_row_major[scan_pos] != 0 {
            eob = i + 1;
            break;
        }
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
pub(super) fn dc_pred_8x8_tile(
    plane: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    tile_x_start: usize,
) -> u8 {
    let has_above = y0 > 0;
    let has_left = x0 > tile_x_start;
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

/// Computes quantized `fdct4x4` coefficients for a block plane AND updates `rec_plane`
/// in-place with the exact decoder-matched reconstruction (zero drift).
/// `mv_y_q4`/`mv_x_q4` are the plane MV in 1/16-pel (Q4) units; integer-only MVs
/// (multiples of 16) remain exact integer copies.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_sb_lossy_coeffs_mode(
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
    out_coeffs: &mut Vec<[i32; 16]>,
) -> bool {
    compute_sb_lossy_coeffs_mode_q(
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
pub(super) fn compute_sb_lossy_coeffs_mode_q(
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
                let dc = dc_pred_4x4_tile(rec_plane, stride, x0, y0, tile_x_start);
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
                            pred_blk[r * 4 + c] = p as u8;
                            res[r * 4 + c] = i16::from(orig[row_off + c]) - p;
                        }
                    }
                }
            }

            let dct = fdct4x4(&res);
            let mut dq = [0i32; 16];
            let (qc, all_zero) = quantize_4x4_dct_ex(&dct, q_dc_idx, q_ac_idx, &mut dq);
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

/// Computes quantized `fdct8x8` coefficients for a block plane AND updates `rec_plane`
/// in-place with the exact decoder-matched reconstruction (zero drift).
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_sb_lossy_coeffs_8x8_mode(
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
    tile_x_start: usize,
    out_coeffs: &mut Vec<[i32; 64]>,
) -> bool {
    compute_sb_lossy_coeffs_8x8_mode_q(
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
        is_luma,
        tile_x_start,
        out_coeffs,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_sb_lossy_coeffs_8x8_mode_q(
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
    is_luma: bool,
    tile_x_start: usize,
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
                let dc = dc_pred_8x8_tile(rec_plane, stride, x0, y0, tile_x_start);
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
            let (qc, all_zero) = quantize_8x8_dct_ex(&dct, q_dc_idx, q_ac_idx, &mut dq);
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

/// Computes quantized `fdct8x8` coefficients and updates `rec_plane` in-place for a
/// compound (`LAST` + `ALTREF`) inter block with independent Q4 MVs `(mv0, mv1)`.
/// Blends with exact VP9 rounding `((p0 + p1 + 1) >> 1)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_sb_lossy_coeffs_8x8_compound(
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
    out_coeffs: &mut Vec<[i32; 64]>,
) -> bool {
    let mut any_nz = false;
    out_coeffs.clear();
    out_coeffs.reserve(blocks_w * blocks_h);

    for by in 0..blocks_h {
        let y0 = y_start + by * 8;
        for bx in 0..blocks_w {
            let x0 = x_start + bx * 8;
            let mut p0 = [0u8; 64];
            let mut p1 = [0u8; 64];
            crate::me::inter_predict_block(
                ref0, stride, stride, ref_h, x0, y0, 8, 8, mv0_y_q4, mv0_x_q4, &mut p0, 8,
            );
            crate::me::inter_predict_block(
                ref1, stride, stride, ref_h, x0, y0, 8, 8, mv1_y_q4, mv1_x_q4, &mut p1, 8,
            );
            let mut pred_blk = [0u8; 64];
            let mut res = [0i16; 64];
            let mut res_or = 0i16;
            for r in 0..8 {
                let o_off = (y0 + r) * stride + x0;
                for c in 0..8 {
                    let i = r * 8 + c;
                    let pv = ((u16::from(p0[i]) + u16::from(p1[i]) + 1) >> 1) as u8;
                    pred_blk[i] = pv;
                    let diff = i16::from(orig[o_off + c]) - i16::from(pv);
                    res[i] = diff;
                    res_or |= diff;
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
            let dct = crate::adst::fht8x8(&res, crate::adst::TxType::DctDct);
            let mut dq = [0i32; 64];
            let (qc, all_zero) = quantize_8x8_dct_ex(&dct, q_dc_idx, q_ac_idx, &mut dq);
            if all_zero {
                for r in 0..8 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 8].copy_from_slice(&pred_blk[r * 8..r * 8 + 8]);
                }
                out_coeffs.push([0i32; 64]);
            } else {
                any_nz = true;
                let recon = crate::adst::iht8x8_add(&dq, &pred_blk, crate::adst::TxType::DctDct);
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

/// Computes `fwht4x4` coefficients for `orig - ref` across all in-bounds 4x4 blocks of a
/// superblock plane (zero-motion inter residual). Returns `true` if any coefficient is non-zero.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_sb_inter_coeffs(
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

/// Computes `DC_PRED` for a 4x4 block at `(x0, y0)` from already-reconstructed neighbors
/// inside a padded plane buffer of stride `stride`.
#[inline]
pub(super) fn dc_pred_4x4(plane: &[u8], stride: usize, x0: usize, y0: usize) -> u8 {
    dc_pred_4x4_tile(plane, stride, x0, y0, 0)
}

#[inline]
pub(super) fn dc_pred_4x4_tile(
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

/// Encodes category extra bits MSB-first using VP9 spec probabilities.
#[inline]
pub(super) fn write_extra_bits(enc: &mut BoolEncoder, cat: usize, offset: u32) {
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
pub(super) fn encode_block_coeffs_4x4(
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
pub(super) fn compute_sb_plane_coeffs(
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
