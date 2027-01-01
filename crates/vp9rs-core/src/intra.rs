//! VP9 intra prediction modes (`DC_PRED`, `V_PRED`, `H_PRED`, `TM_PRED`) and
//! keyframe entropy helpers (BSD-3-Clause `webmproject/libvpx` probability tables).

use crate::bool_coder::BoolEncoder;

pub const INTRA_DC: u8 = 0;
pub const INTRA_V: u8 = 1;
pub const INTRA_H: u8 = 2;
pub const INTRA_TM: u8 = 9;

#[inline]
pub fn mode_to_compact(mode: u8) -> usize {
    match mode {
        INTRA_V => 1,
        INTRA_H => 2,
        INTRA_TM => 3,
        _ => 0,
    }
}

/// Subset of `vp9_kf_y_mode_prob[above][left][0..9]` for `{DC, V, H, TM}`
/// (indexed by `mode_to_compact`).
pub const KF_Y_MODE_PROBS_4: [[[u8; 9]; 4]; 4] = [
    // above = DC
    [
        [137, 30, 42, 148, 151, 207, 70, 52, 91],  // left = DC
        [92, 45, 102, 136, 116, 180, 74, 90, 100], // left = V
        [73, 32, 19, 187, 222, 215, 46, 34, 100],  // left = H
        [59, 67, 44, 140, 161, 202, 78, 67, 119],  // left = TM
    ],
    // above = V
    [
        [63, 36, 126, 146, 123, 158, 60, 90, 96],  // left = DC
        [43, 46, 168, 134, 107, 128, 69, 142, 92], // left = V
        [44, 29, 68, 159, 201, 177, 50, 57, 77],   // left = H
        [36, 61, 116, 114, 128, 162, 80, 125, 82], // left = TM
    ],
    // above = H
    [
        [82, 26, 26, 171, 208, 204, 44, 32, 105], // left = DC
        [55, 44, 68, 166, 179, 192, 57, 57, 108], // left = V
        [42, 26, 11, 199, 241, 228, 23, 15, 85],  // left = H
        [38, 72, 19, 168, 203, 212, 50, 50, 107], // left = TM
    ],
    // above = TM
    [
        [65, 70, 60, 155, 159, 199, 61, 60, 81],   // left = DC
        [44, 78, 115, 132, 119, 173, 71, 112, 93], // left = V
        [39, 38, 21, 184, 227, 206, 42, 32, 64],   // left = H
        [43, 81, 53, 140, 169, 204, 68, 84, 72],   // left = TM
    ],
];

/// Subset of `vp9_kf_uv_mode_prob[y_mode][0..9]` for `{DC, V, H, TM}`
/// (indexed by `mode_to_compact`).
pub const KF_UV_MODE_PROBS_4: [[u8; 9]; 4] = [
    [144, 11, 54, 157, 195, 130, 46, 58, 108],  // y = DC
    [118, 15, 123, 148, 131, 101, 44, 93, 131], // y = V
    [113, 12, 23, 188, 226, 142, 26, 32, 125],  // y = H
    [102, 19, 66, 162, 182, 122, 35, 59, 128],  // y = TM
];

/// First branch (`DC_PRED` = `false`) of `vp9_default_if_y_probs[size_group][0]`
/// for inter-frame intra blocks (`0 = <8x8`, `1 = 8x8`, `2 = 16x16`, `3 = >=32x32`).
pub const DEFAULT_IF_Y_MODE_DC_PROB: [u8; 4] = [65, 132, 173, 221];

/// First branch (`DC_PRED` = `false`) of `vp9_default_if_uv_probs[DC_PRED][0]`
/// for inter-frame intra blocks when `y_mode == DC_PRED`.
pub const DEFAULT_IF_UV_MODE_DC_PROB: u8 = 120;

/// Encodes an intra prediction mode using `vp9_intra_mode_tree`.
#[inline]
pub fn write_intra_mode(enc: &mut BoolEncoder, probs: &[u8; 9], mode: u8) {
    match mode {
        INTRA_DC => {
            enc.write_bool(probs[0], false);
        }
        INTRA_TM => {
            enc.write_bool(probs[0], true);
            enc.write_bool(probs[1], false);
        }
        INTRA_V => {
            enc.write_bool(probs[0], true);
            enc.write_bool(probs[1], true);
            enc.write_bool(probs[2], false);
        }
        INTRA_H => {
            enc.write_bool(probs[0], true);
            enc.write_bool(probs[1], true);
            enc.write_bool(probs[2], true);
            enc.write_bool(probs[3], false);
            enc.write_bool(probs[4], false);
        }
        _ => {
            enc.write_bool(probs[0], false);
        }
    }
}

/// Computes the exact VP9 `DC_PRED` value for an `N x N` block (`N` in `{4, 8, 16}`).
#[inline]
pub fn dc_pred_n(plane: &[u8], stride: usize, x0: usize, y0: usize, n: usize) -> u8 {
    dc_pred_n_tile(plane, stride, x0, y0, n, 0)
}

#[inline]
pub fn dc_pred_n_tile(
    plane: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    n: usize,
    tile_x_start: usize,
) -> u8 {
    let has_above = y0 > 0;
    let has_left = x0 > tile_x_start;
    if !has_above && !has_left {
        return 128;
    }
    let mut sum = 0u32;
    let mut count = 0u32;
    if has_above {
        let row = (y0 - 1) * stride + x0;
        for c in 0..n {
            sum += u32::from(plane[row + c]);
        }
        count += n as u32;
    }
    if has_left {
        for r in 0..n {
            sum += u32::from(plane[(y0 + r) * stride + x0 - 1]);
        }
        count += n as u32;
    }
    ((sum + (count >> 1)) / count) as u8
}

/// Evaluates `pred(r, c)` for `mode` in `{INTRA_DC, INTRA_V, INTRA_H, INTRA_TM}`
/// on a single `n x n` transform block using exact VP9 border defaults (`127`/`129`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn pred_pixel_n(
    rec: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    dc: u8,
    mode: u8,
    r: usize,
    c: usize,
) -> i16 {
    pred_pixel_n_tile(rec, stride, x0, y0, dc, mode, r, c, 0)
}

/// Evaluates `pred(r, c)` with an explicit `tile_x_start` column boundary so left
/// pixels do not cross VP9 tile columns.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn pred_pixel_n_tile(
    rec: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    dc: u8,
    mode: u8,
    r: usize,
    c: usize,
    tile_x_start: usize,
) -> i16 {
    match mode {
        INTRA_V => {
            if y0 > 0 {
                i16::from(rec[(y0 - 1) * stride + x0 + c])
            } else {
                127
            }
        }
        INTRA_H => {
            if x0 > tile_x_start {
                i16::from(rec[(y0 + r) * stride + x0 - 1])
            } else {
                129
            }
        }
        INTRA_TM => {
            let above = if y0 > 0 {
                i16::from(rec[(y0 - 1) * stride + x0 + c])
            } else {
                127
            };
            let left = if x0 > tile_x_start {
                i16::from(rec[(y0 + r) * stride + x0 - 1])
            } else {
                129
            };
            let top_left = if y0 > 0 {
                if x0 > tile_x_start {
                    i16::from(rec[(y0 - 1) * stride + x0 - 1])
                } else {
                    129
                }
            } else {
                127
            };
            (above + left - top_left).clamp(0, 255)
        }
        _ => i16::from(dc),
    }
}

/// Picks the lowest-SAD intra mode among `{DC, V, H, TM}` for a block of size `w x h`.
/// Uses the outer reconstructed boundary of the block so mode choice requires zero DCTs.
pub fn pick_best_intra_mode(
    src: &[u8],
    rec: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
) -> u8 {
    let has_above = y0 > 0;
    let has_left = x0 > 0;
    if !has_above && !has_left {
        return INTRA_DC;
    }

    let dc = {
        let mut sum = 0u32;
        let mut cnt = 0u32;
        if has_above {
            let row = (y0 - 1) * stride + x0;
            for c in 0..w {
                sum += u32::from(rec[row + c]);
            }
            cnt += w as u32;
        }
        if has_left {
            for r in 0..h {
                sum += u32::from(rec[(y0 + r) * stride + x0 - 1]);
            }
            cnt += h as u32;
        }
        ((sum + (cnt >> 1)) / cnt) as i32
    };

    let top_left = if has_above {
        if has_left {
            i32::from(rec[(y0 - 1) * stride + x0 - 1])
        } else {
            129
        }
    } else {
        127
    };

    let mut sad_dc = 0u64;
    let mut sad_v = 0u64;
    let mut sad_h = 0u64;
    let mut sad_tm = 0u64;

    // Step by 2 on large blocks to keep mode selection fast with minimal accuracy loss.
    let step = if w >= 32 && h >= 32 { 2 } else { 1 };
    let mut r = 0usize;
    while r < h {
        let left = if has_left {
            i32::from(rec[(y0 + r) * stride + x0 - 1])
        } else {
            129
        };
        let row_src = (y0 + r) * stride + x0;
        let mut c = 0usize;
        while c < w {
            let above = if has_above {
                i32::from(rec[(y0 - 1) * stride + x0 + c])
            } else {
                127
            };
            let p = i32::from(src[row_src + c]);
            sad_dc += (p - dc).unsigned_abs() as u64;
            if has_above {
                sad_v += (p - above).unsigned_abs() as u64;
            }
            if has_left {
                sad_h += (p - left).unsigned_abs() as u64;
            }
            if has_above && has_left {
                let tm = (above + left - top_left).clamp(0, 255);
                sad_tm += (p - tm).unsigned_abs() as u64;
            }
            c += step;
        }
        r += step;
    }

    // Small bias toward DC so directional modes only win when clearly better.
    let mut best_mode = INTRA_DC;
    let mut best_sad = sad_dc;
    let bias = best_sad / 32;
    if has_above && sad_v + bias < best_sad {
        best_sad = sad_v;
        best_mode = INTRA_V;
    }
    if has_left && sad_h + bias < best_sad {
        best_sad = sad_h;
        best_mode = INTRA_H;
    }
    if has_above && has_left && sad_tm + bias < best_sad {
        best_mode = INTRA_TM;
    }
    best_mode
}
