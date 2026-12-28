//! VP9 integer-pel motion estimation and exact MV entropy coding (VP9 Spec §6.5.2).
//!
//! Uses even-pel integer motion vectors (`dy_px, dx_px` multiples of 2) clamped strictly
//! inside the frame bounds so both luma (`dy, dx`) and 4:2:0 chroma (`dy/2, dx/2`) predictions
//! are exact integer copies with zero interpolation drift.

use crate::bool_coder::BoolEncoder;
use crate::tables::{
    DEFAULT_MV_BITS_PROBS, DEFAULT_MV_CLASS0_FP_PROBS, DEFAULT_MV_CLASS0_PROBS,
    DEFAULT_MV_CLASS_PROBS, DEFAULT_MV_FP_PROBS, DEFAULT_MV_JOINT_PROBS, DEFAULT_MV_SIGN_PROB,
};

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sad_block(
    orig: &[u8],
    prev: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    dy: isize,
    dx: isize,
    blk_w: usize,
    blk_h: usize,
) -> u32 {
    let mut sad = 0u32;
    let ry0 = (y0 as isize + dy) as usize;
    let rx0 = (x0 as isize + dx) as usize;
    for r in 0..blk_h {
        let o_row = &orig[(y0 + r) * stride + x0..(y0 + r) * stride + x0 + blk_w];
        let p_row = &prev[(ry0 + r) * stride + rx0..(ry0 + r) * stride + rx0 + blk_w];
        for (&a, &b) in o_row.iter().zip(p_row.iter()) {
            sad += u32::from(a.abs_diff(b));
        }
    }
    sad
}

/// Even-pel diamond search returning `(dy_px, dx_px)` clamped strictly inside frame bounds.
#[allow(clippy::too_many_arguments)]
pub fn diamond_search_even_pel(
    orig: &[u8],
    prev: &[u8],
    stride: usize,
    frame_w: usize,
    frame_h: usize,
    x0: usize,
    y0: usize,
    blk_w: usize,
    blk_h: usize,
    max_range: isize,
) -> ((isize, isize), u32, u32) {
    let zero_sad = sad_block(orig, prev, stride, x0, y0, 0, 0, blk_w, blk_h);
    if zero_sad == 0 {
        return ((0, 0), 0, 0);
    }
    let min_dx = (-(x0 as isize)).max(-max_range);
    let max_dx = ((frame_w.saturating_sub(x0 + blk_w)) as isize).min(max_range);
    let min_dy = (-(y0 as isize)).max(-max_range);
    let max_dy = ((frame_h.saturating_sub(y0 + blk_h)) as isize).min(max_range);
    // Align bounds to even integers inside range
    let min_dx = if min_dx & 1 != 0 { min_dx + 1 } else { min_dx };
    let max_dx = if max_dx & 1 != 0 { max_dx - 1 } else { max_dx };
    let min_dy = if min_dy & 1 != 0 { min_dy + 1 } else { min_dy };
    let max_dy = if max_dy & 1 != 0 { max_dy - 1 } else { max_dy };

    let mut best_dy = 0isize;
    let mut best_dx = 0isize;
    let mut best_sad = zero_sad;

    for &step in &[16isize, 8, 4, 2] {
        let offsets = [(-step, 0), (step, 0), (0, -step), (0, step)];
        for _ in 0..4 {
            let cy = best_dy;
            let cx = best_dx;
            let mut improved = false;
            for &(ody, odx) in &offsets {
                let ny = cy + ody;
                let nx = cx + odx;
                if ny < min_dy || ny > max_dy || nx < min_dx || nx > max_dx {
                    continue;
                }
                let s = sad_block(orig, prev, stride, x0, y0, ny, nx, blk_w, blk_h);
                if s < best_sad {
                    best_sad = s;
                    best_dy = ny;
                    best_dx = nx;
                    improved = true;
                    if s == 0 {
                        return ((best_dy, best_dx), 0, zero_sad);
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }

    ((best_dy, best_dx), best_sad, zero_sad)
}

#[inline]
fn mv_class_and_offset(z: u32) -> (usize, u32) {
    if z <= 1 {
        (0, z)
    } else if z <= 3 {
        (1, z - 2)
    } else if z <= 7 {
        (2, z - 4)
    } else if z <= 15 {
        (3, z - 8)
    } else if z <= 31 {
        (4, z - 16)
    } else if z <= 63 {
        (5, z - 32)
    } else if z <= 127 {
        (6, z - 64)
    } else if z <= 255 {
        (7, z - 128)
    } else if z <= 511 {
        (8, z - 256)
    } else if z <= 1023 {
        (9, z - 512)
    } else {
        (10, z - 1024)
    }
}

/// Encodes one non-zero MV component in 1/8-pel units (`allow_high_precision_mv = false`).
/// `comp`: `0` = vertical (row), `1` = horizontal (col).
#[inline]
pub fn write_mv_component(enc: &mut BoolEncoder, val_eighth: i32, comp: usize) {
    debug_assert!(val_eighth != 0);
    let sign = val_eighth < 0;
    enc.write_bool(DEFAULT_MV_SIGN_PROB[comp], sign);
    let mag = val_eighth.unsigned_abs();
    let d = mag - 1;
    let z = d >> 3;
    let fr = ((d >> 1) & 3) as usize;
    let (class, offset) = mv_class_and_offset(z);

    // vp9_mv_class_tree (balanced binary tree from libvpx vp9_entropymv.c):
    let class_probs = &DEFAULT_MV_CLASS_PROBS[comp];
    let path: &[(usize, bool)] = match class {
        0 => &[(0, false)],
        1 => &[(0, true), (1, false)],
        2 => &[(0, true), (1, true), (2, false), (3, false)],
        3 => &[(0, true), (1, true), (2, false), (3, true)],
        4 => &[(0, true), (1, true), (2, true), (4, false), (5, false)],
        5 => &[(0, true), (1, true), (2, true), (4, false), (5, true)],
        6 => &[(0, true), (1, true), (2, true), (4, true), (6, false)],
        7 => &[
            (0, true),
            (1, true),
            (2, true),
            (4, true),
            (6, true),
            (7, false),
            (8, false),
        ],
        8 => &[
            (0, true),
            (1, true),
            (2, true),
            (4, true),
            (6, true),
            (7, false),
            (8, true),
        ],
        9 => &[
            (0, true),
            (1, true),
            (2, true),
            (4, true),
            (6, true),
            (7, true),
            (9, false),
        ],
        _ => &[
            (0, true),
            (1, true),
            (2, true),
            (4, true),
            (6, true),
            (7, true),
            (9, true),
        ],
    };
    for &(node, bit) in path {
        enc.write_bool(class_probs[node], bit);
    }

    if class == 0 {
        let class0 = (offset & 1) != 0;
        enc.write_bool(DEFAULT_MV_CLASS0_PROBS[comp], class0);
        let fp_probs = &DEFAULT_MV_CLASS0_FP_PROBS[comp][usize::from(class0)];
        for &p in &fp_probs[..fr] {
            enc.write_bool(p, true);
        }
        if fr < 3 {
            enc.write_bool(fp_probs[fr], false);
        }
    } else {
        // class bits LSB-first (VP9 spec §6.5.2)
        let bits_probs = &DEFAULT_MV_BITS_PROBS[comp];
        for (i, &p) in bits_probs.iter().enumerate().take(class) {
            enc.write_bool(p, ((offset >> i) & 1) != 0);
        }
        let fp_probs = &DEFAULT_MV_FP_PROBS[comp];
        for &p in &fp_probs[..fr] {
            enc.write_bool(p, true);
        }
        if fr < 3 {
            enc.write_bool(fp_probs[fr], false);
        }
    }
}

/// Encodes a VP9 MV diff `(dv_row, dv_col)` in 1/8-pel units (`allow_high_precision_mv = false`).
#[inline]
pub fn write_mv(enc: &mut BoolEncoder, dv_row_eighth: i32, dv_col_eighth: i32) {
    // vp9_mv_joint_tree: ZERO -> 0, HNZVZ (row==0,col!=0) -> 1, HZVNZ (row!=0,col==0) -> 2, HNZVNZ -> 3
    let joint = match (dv_row_eighth != 0, dv_col_eighth != 0) {
        (false, false) => 0usize,
        (false, true) => 1usize,
        (true, false) => 2usize,
        (true, true) => 3usize,
    };
    for &p in &DEFAULT_MV_JOINT_PROBS[..joint] {
        enc.write_bool(p, true);
    }
    if joint < 3 {
        enc.write_bool(DEFAULT_MV_JOINT_PROBS[joint], false);
    }
    if dv_row_eighth != 0 {
        write_mv_component(enc, dv_row_eighth, 0);
    }
    if dv_col_eighth != 0 {
        write_mv_component(enc, dv_col_eighth, 1);
    }
}
