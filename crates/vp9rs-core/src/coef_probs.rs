//! Adaptive VP9 `coef_probs` counting, optimization, and compressed-header writing
//! (VP9 Bitstream Spec §6.3.7).
//!
//! Pure entropy optimization: zero pixel drift against both FFmpeg native `vp9`
//! and `libvpx-vp9`.

use crate::bool_coder::BoolEncoder;
use crate::prob_update::{choose_updated_prob, prob_bit_cost, write_diff_update_prob};
use crate::tables::{
    COEF_BAND_16X16, COEF_BAND_32X32, COEF_BAND_4X4, COEF_BAND_8X8, DEFAULT_COEF_PROBS_16X16,
    DEFAULT_COEF_PROBS_32X32, DEFAULT_COEF_PROBS_4X4, DEFAULT_COEF_PROBS_8X8, PT_ENERGY_CLASS,
    SCAN_16X16, SCAN_32X32, SCAN_4X4,
};

/// `[plane 0..2][band 0..6][ctx 0..6][node 0..3][bit 0..2]`
pub type CoefCounts = [[[[[u32; 2]; 3]; 6]; 6]; 2];
/// `[plane 0..2][band 0..6][ctx 0..6][node 0..3]`
pub type CoefProbs2D = [[[[u8; 3]; 6]; 6]; 2];

/// Accumulates branch counts for nodes `0 (EOB)`, `1 (ZERO)`, `2 (ONE)` of one 8x8 block.
#[inline]
pub fn count_block_coeffs_8x8(
    counts: &mut CoefCounts,
    coeffs_row_major: &[i32; 64],
    plane_type: usize,
    init_ctx: usize,
) -> u8 {
    count_block_coeffs_8x8_tx(
        counts,
        coeffs_row_major,
        crate::adst::TxType::DctDct,
        plane_type,
        init_ctx,
    )
}

/// Accumulates branch counts for one 8x8 block using the exact scan & neighbor rule for `tx_type`.
#[inline]
pub fn count_block_coeffs_8x8_tx(
    counts: &mut CoefCounts,
    coeffs_row_major: &[i32; 64],
    tx_type: crate::adst::TxType,
    plane_type: usize,
    init_ctx: usize,
) -> u8 {
    let plane_counts = &mut counts[plane_type];
    let mut any_nz = 0i32;
    for &v in coeffs_row_major {
        any_nz |= v;
    }
    if any_nz == 0 {
        plane_counts[COEF_BAND_8X8[0]][init_ctx][0][0] += 1;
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
        let node_counts = &mut plane_counts[band][ctx];

        if !skip_eob {
            if c == eob {
                node_counts[0][0] += 1;
                break;
            }
            node_counts[0][1] += 1;
        }

        if v == 0 {
            node_counts[1][0] += 1;
            token_cache[scan_pos] = PT_ENERGY_CLASS[0] as u8;
            skip_eob = true;
            continue;
        }

        node_counts[1][1] += 1;
        skip_eob = false;

        let abs_v = v.unsigned_abs();
        let energy_class = if abs_v == 1 {
            node_counts[2][0] += 1;
            PT_ENERGY_CLASS[1]
        } else {
            node_counts[2][1] += 1;
            if abs_v == 2 {
                PT_ENERGY_CLASS[2]
            } else if abs_v <= 4 {
                PT_ENERGY_CLASS[3]
            } else if abs_v <= 6 {
                PT_ENERGY_CLASS[5]
            } else if abs_v <= 10 {
                PT_ENERGY_CLASS[6]
            } else if abs_v <= 18 {
                PT_ENERGY_CLASS[7]
            } else if abs_v <= 34 {
                PT_ENERGY_CLASS[8]
            } else if abs_v <= 66 {
                PT_ENERGY_CLASS[9]
            } else {
                PT_ENERGY_CLASS[10]
            }
        };
        token_cache[scan_pos] = energy_class as u8;
    }

    u8::from(eob > 0)
}

/// Computes optimal updated `TX_8X8` coef probs for `is_inter` (`0` = intra, `1` = inter).
/// Returns `Some(new_probs)` only if total estimated savings exceed the header overhead.
pub fn optimize_coef_probs_8x8(counts: &CoefCounts, is_inter: usize) -> Option<CoefProbs2D> {
    optimize_coef_probs_table(&DEFAULT_COEF_PROBS_8X8, counts, is_inter)
}

/// Accumulates branch counts for nodes `0 (EOB)`, `1 (ZERO)`, `2 (ONE)` of one 4x4 block.
#[inline]
pub fn count_block_coeffs_4x4(
    counts: &mut CoefCounts,
    coeffs_row_major: &[i32; 16],
    plane_type: usize,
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

    let mut token_cache = [0usize; 16];
    let mut skip_eob = false;
    let plane_counts = &mut counts[plane_type];

    for (c, &v) in scanned.iter().enumerate() {
        let scan_pos = SCAN_4X4[c];
        let band = COEF_BAND_4X4[c];
        let ctx = if c == 0 {
            init_ctx
        } else {
            crate::encoder::coef_ctx_4x4(&token_cache, scan_pos)
        };
        let node_counts = &mut plane_counts[band][ctx];

        if !skip_eob {
            if c == eob {
                node_counts[0][0] += 1;
                break;
            }
            node_counts[0][1] += 1;
        }

        if v == 0 {
            node_counts[1][0] += 1;
            token_cache[scan_pos] = PT_ENERGY_CLASS[0];
            skip_eob = true;
            continue;
        }

        node_counts[1][1] += 1;
        skip_eob = false;

        let abs_v = v.unsigned_abs();
        let energy_class = if abs_v == 1 {
            node_counts[2][0] += 1;
            PT_ENERGY_CLASS[1]
        } else {
            node_counts[2][1] += 1;
            if abs_v == 2 {
                PT_ENERGY_CLASS[2]
            } else if abs_v <= 4 {
                PT_ENERGY_CLASS[3]
            } else if abs_v <= 6 {
                PT_ENERGY_CLASS[5]
            } else if abs_v <= 10 {
                PT_ENERGY_CLASS[6]
            } else if abs_v <= 18 {
                PT_ENERGY_CLASS[7]
            } else if abs_v <= 34 {
                PT_ENERGY_CLASS[8]
            } else if abs_v <= 66 {
                PT_ENERGY_CLASS[9]
            } else {
                PT_ENERGY_CLASS[10]
            }
        };
        token_cache[scan_pos] = energy_class;
    }

    u8::from(eob > 0)
}

/// Computes optimal updated `TX_4X4` coef probs for `is_inter` (`0` = intra, `1` = inter).
/// Returns `Some(new_probs)` only if total estimated savings exceed the header overhead.
pub fn optimize_coef_probs_4x4(counts: &CoefCounts, is_inter: usize) -> Option<CoefProbs2D> {
    optimize_coef_probs_table(&DEFAULT_COEF_PROBS_4X4, counts, is_inter)
}
/// Computes optimal updated `TX_16X16` coef probs for `is_inter` (`0` = intra, `1` = inter).
/// Returns `Some(new_probs)` only if total estimated savings exceed the header overhead.
pub fn optimize_coef_probs_16x16(counts: &CoefCounts, is_inter: usize) -> Option<CoefProbs2D> {
    optimize_coef_probs_table(&DEFAULT_COEF_PROBS_16X16, counts, is_inter)
}

/// Computes optimal updated `TX_32X32` coef probs for `is_inter` (`0` = intra, `1` = inter).
/// Returns `Some(new_probs)` only if total estimated savings exceed the header overhead.
pub fn optimize_coef_probs_32x32(counts: &CoefCounts, is_inter: usize) -> Option<CoefProbs2D> {
    optimize_coef_probs_table(&DEFAULT_COEF_PROBS_32X32, counts, is_inter)
}

fn optimize_coef_probs_table(
    defaults: &[[[[[u8; 3]; 6]; 6]; 2]; 2],
    counts: &CoefCounts,
    is_inter: usize,
) -> Option<CoefProbs2D> {
    let mut out = [[[[0u8; 3]; 6]; 6]; 2];
    let mut total_saving = 0.0f64;
    let mut any_changed = false;

    for plane in 0..2 {
        let def_p = &defaults[plane][is_inter];
        out[plane] = *def_p;
        for band in 0..6 {
            let num_ctx = if band == 0 { 3 } else { 6 };
            for ctx in 0..num_ctx {
                for node in 0..3 {
                    let old_p = def_p[band][ctx][node];
                    let c0 = counts[plane][band][ctx][node][0];
                    let c1 = counts[plane][band][ctx][node][1];
                    if let Some(new_p) = choose_updated_prob(c0, c1, old_p, 1.0) {
                        let s = prob_bit_cost(c0, c1, old_p) - prob_bit_cost(c0, c1, new_p);
                        // Account for the ~10-bit diff_update_prob payload
                        if s > 10.0 {
                            out[plane][band][ctx][node] = new_p;
                            total_saving += s - 10.0;
                            any_changed = true;
                        }
                    }
                }
            }
        }
    }

    // Setting update_probs = true costs ~396 flag bits (~50 B) for the whole TX table.
    // Only emit updates when net savings comfortably beat that fixed overhead.
    if any_changed && total_saving > 420.0 {
        Some(out)
    } else {
        None
    }
}

/// Writes the VP9 §6.3.7 `coef_probs` update block for `TX_4X4` (`is_inter` plane updated).
pub fn write_coef_probs_update_4x4(
    enc: &mut BoolEncoder,
    is_inter_target: usize,
    new_probs: &CoefProbs2D,
) {
    write_coef_probs_update_table(enc, &DEFAULT_COEF_PROBS_4X4, is_inter_target, new_probs);
}

/// Writes the VP9 §6.3.7 `coef_probs` update block for `TX_8X8` (`is_inter` plane updated).
pub fn write_coef_probs_update_8x8(
    enc: &mut BoolEncoder,
    is_inter_target: usize,
    new_probs: &CoefProbs2D,
) {
    write_coef_probs_update_table(enc, &DEFAULT_COEF_PROBS_8X8, is_inter_target, new_probs);
}

/// Writes the VP9 §6.3.7 `coef_probs` update block for `TX_16X16` (`is_inter` plane updated).
pub fn write_coef_probs_update_16x16(
    enc: &mut BoolEncoder,
    is_inter_target: usize,
    new_probs: &CoefProbs2D,
) {
    write_coef_probs_update_table(enc, &DEFAULT_COEF_PROBS_16X16, is_inter_target, new_probs);
}

/// Writes the VP9 §6.3.7 `coef_probs` update block for `TX_32X32` (`is_inter` plane updated).
pub fn write_coef_probs_update_32x32(
    enc: &mut BoolEncoder,
    is_inter_target: usize,
    new_probs: &CoefProbs2D,
) {
    write_coef_probs_update_table(enc, &DEFAULT_COEF_PROBS_32X32, is_inter_target, new_probs);
}

fn write_coef_probs_update_table(
    enc: &mut BoolEncoder,
    defaults: &[[[[[u8; 3]; 6]; 6]; 2]; 2],
    is_inter_target: usize,
    new_probs: &CoefProbs2D,
) {
    enc.write_bit(true); // update_probs = 1
    for plane in 0..2 {
        for (is_inter, def_p) in defaults[plane].iter().enumerate() {
            for band in 0..6 {
                let num_ctx = if band == 0 { 3 } else { 6 };
                for ctx in 0..num_ctx {
                    for node in 0..3 {
                        let old_p = def_p[band][ctx][node];
                        let np = if is_inter == is_inter_target {
                            new_probs[plane][band][ctx][node]
                        } else {
                            old_p
                        };
                        if np != old_p {
                            write_diff_update_prob(enc, old_p, np);
                        } else {
                            enc.write_bool(252, false);
                        }
                    }
                }
            }
        }
    }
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

/// Accumulates branch counts for nodes `0 (EOB)`, `1 (ZERO)`, `2 (ONE)` of one 16x16 block.
#[inline]
pub fn count_block_coeffs_16x16(
    counts: &mut CoefCounts,
    coeffs_row_major: &[i32; 256],
    plane_type: usize,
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
    let plane_counts = &mut counts[plane_type];

    for (c, &v) in scanned.iter().enumerate() {
        let scan_pos = SCAN_16X16[c];
        let band = COEF_BAND_16X16[c];
        let ctx = if c == 0 {
            init_ctx
        } else {
            coef_ctx_16x16(&token_cache, scan_pos)
        };
        let node_counts = &mut plane_counts[band][ctx];

        if !skip_eob {
            if c == eob {
                node_counts[0][0] += 1;
                break;
            }
            node_counts[0][1] += 1;
        }

        if v == 0 {
            node_counts[1][0] += 1;
            token_cache[scan_pos] = PT_ENERGY_CLASS[0];
            skip_eob = true;
            continue;
        }

        node_counts[1][1] += 1;
        skip_eob = false;

        let abs_v = v.unsigned_abs();
        let energy_class = if abs_v == 1 {
            node_counts[2][0] += 1;
            PT_ENERGY_CLASS[1]
        } else {
            node_counts[2][1] += 1;
            if abs_v == 2 {
                PT_ENERGY_CLASS[2]
            } else if abs_v <= 4 {
                PT_ENERGY_CLASS[3]
            } else if abs_v <= 6 {
                PT_ENERGY_CLASS[5]
            } else if abs_v <= 10 {
                PT_ENERGY_CLASS[6]
            } else if abs_v <= 18 {
                PT_ENERGY_CLASS[7]
            } else if abs_v <= 34 {
                PT_ENERGY_CLASS[8]
            } else if abs_v <= 66 {
                PT_ENERGY_CLASS[9]
            } else {
                PT_ENERGY_CLASS[10]
            }
        };
        token_cache[scan_pos] = energy_class;
    }

    u8::from(eob > 0)
}

/// Accumulates branch counts for nodes `0 (EOB)`, `1 (ZERO)`, `2 (ONE)` of one 32x32 block.
#[inline]
pub fn count_block_coeffs_32x32(
    counts: &mut CoefCounts,
    coeffs_row_major: &[i32; 1024],
    plane_type: usize,
    init_ctx: usize,
) -> u8 {
    let mut scanned = [0i32; 1024];
    let mut eob = 0usize;
    for (i, &scan_pos) in SCAN_32X32.iter().enumerate() {
        let v = coeffs_row_major[scan_pos];
        scanned[i] = v;
        if v != 0 {
            eob = i + 1;
        }
    }

    let mut token_cache = [0usize; 1024];
    let mut skip_eob = false;
    let plane_counts = &mut counts[plane_type];

    for (c, &v) in scanned.iter().enumerate() {
        let scan_pos = SCAN_32X32[c];
        let band = COEF_BAND_32X32[c];
        let ctx = if c == 0 {
            init_ctx
        } else {
            crate::tx32::coef_ctx_32x32(&token_cache, scan_pos)
        };
        let node_counts = &mut plane_counts[band][ctx];

        if !skip_eob {
            if c == eob {
                node_counts[0][0] += 1;
                break;
            }
            node_counts[0][1] += 1;
        }

        if v == 0 {
            node_counts[1][0] += 1;
            token_cache[scan_pos] = PT_ENERGY_CLASS[0];
            skip_eob = true;
            continue;
        }

        node_counts[1][1] += 1;
        skip_eob = false;

        let abs_v = v.unsigned_abs();
        let energy_class = if abs_v == 1 {
            node_counts[2][0] += 1;
            PT_ENERGY_CLASS[1]
        } else {
            node_counts[2][1] += 1;
            if abs_v == 2 {
                PT_ENERGY_CLASS[2]
            } else if abs_v <= 4 {
                PT_ENERGY_CLASS[3]
            } else if abs_v <= 6 {
                PT_ENERGY_CLASS[5]
            } else if abs_v <= 10 {
                PT_ENERGY_CLASS[6]
            } else if abs_v <= 18 {
                PT_ENERGY_CLASS[7]
            } else if abs_v <= 34 {
                PT_ENERGY_CLASS[8]
            } else if abs_v <= 66 {
                PT_ENERGY_CLASS[9]
            } else {
                PT_ENERGY_CLASS[10]
            }
        };
        token_cache[scan_pos] = energy_class;
    }

    u8::from(eob > 0)
}
