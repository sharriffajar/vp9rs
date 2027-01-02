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

/// Exact VP9 `EIGHTTAP_REGULAR` interpolation filter (libvpx `sub_pel_filters_8`),
/// 16 phases of 8 taps. Phase 0 is the identity `{0,0,0,128,0,0,0,0}`.
pub const EIGHTTAP_REGULAR: [[i32; 8]; 16] = [
    [0, 0, 0, 128, 0, 0, 0, 0],
    [0, 1, -5, 126, 8, -3, 1, 0],
    [-1, 3, -10, 122, 18, -6, 2, 0],
    [-1, 4, -13, 118, 27, -9, 3, -1],
    [-1, 4, -16, 112, 37, -11, 4, -1],
    [-1, 5, -18, 105, 48, -14, 4, -1],
    [-1, 5, -19, 97, 58, -16, 5, -1],
    [-1, 6, -19, 88, 68, -18, 5, -1],
    [-1, 6, -19, 78, 78, -19, 6, -1],
    [-1, 5, -18, 68, 88, -19, 6, -1],
    [-1, 5, -16, 58, 97, -19, 5, -1],
    [-1, 4, -14, 48, 105, -18, 5, -1],
    [-1, 4, -11, 37, 112, -16, 4, -1],
    [-1, 3, -9, 27, 118, -13, 4, -1],
    [0, 2, -6, 18, 122, -10, 3, -1],
    [0, 1, -3, 8, 126, -5, 1, 0],
];

#[inline]
fn clip_pixel(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[cfg(feature = "simd")]
#[inline]
fn simd_abs_diff_u16x16(a: std::simd::u16x16, b: std::simd::u16x16) -> std::simd::u16x16 {
    use std::simd::cmp::SimdOrd;
    a.simd_max(b) - a.simd_min(b)
}

#[cfg(feature = "simd")]
#[inline]
fn bilinear_sad_row_half_simd(o_row: &[u8], r0: &[u8], r1: &[u8]) -> u32 {
    use std::simd::num::SimdUint;
    use std::simd::{u16x16, u8x16};
    let one = u16x16::splat(1);
    let mut sum = 0u32;
    let mut c = 0usize;
    let w = o_row.len();
    while c + 16 <= w {
        let ov = u8x16::from_slice(&o_row[c..c + 16]).cast::<u16>();
        let a0 = u8x16::from_slice(&r0[c..c + 16]).cast::<u16>();
        let a1 = u8x16::from_slice(&r1[c..c + 16]).cast::<u16>();
        let pred = (a0 + a1 + one) >> one;
        sum += u32::from(simd_abs_diff_u16x16(ov, pred).reduce_sum());
        c += 16;
    }
    while c < w {
        let p = ((u16::from(r0[c]) + u16::from(r1[c]) + 1) >> 1) as u8;
        sum += u32::from(o_row[c].abs_diff(p));
        c += 1;
    }
    sum
}

#[cfg(feature = "simd")]
#[inline]
fn bilinear_sad_row_diag_half_simd(
    o_row: &[u8],
    r0a: &[u8],
    r0b: &[u8],
    r1a: &[u8],
    r1b: &[u8],
) -> u32 {
    use std::simd::num::SimdUint;
    use std::simd::{u16x16, u8x16};
    let one = u16x16::splat(1);
    let mut sum = 0u32;
    let mut c = 0usize;
    let w = o_row.len();
    while c + 16 <= w {
        let ov = u8x16::from_slice(&o_row[c..c + 16]).cast::<u16>();
        let a0 = u8x16::from_slice(&r0a[c..c + 16]).cast::<u16>();
        let b0 = u8x16::from_slice(&r0b[c..c + 16]).cast::<u16>();
        let a1 = u8x16::from_slice(&r1a[c..c + 16]).cast::<u16>();
        let b1 = u8x16::from_slice(&r1b[c..c + 16]).cast::<u16>();
        let t = (a0 + b0 + one) >> one;
        let u = (a1 + b1 + one) >> one;
        let pred = (t + u + one) >> one;
        sum += u32::from(simd_abs_diff_u16x16(ov, pred).reduce_sum());
        c += 16;
    }
    while c < w {
        let t = (u16::from(r0a[c]) + u16::from(r0b[c]) + 1) >> 1;
        let u = (u16::from(r1a[c]) + u16::from(r1b[c]) + 1) >> 1;
        let p = ((t + u + 1) >> 1) as u8;
        sum += u32::from(o_row[c].abs_diff(p));
        c += 1;
    }
    sum
}

#[cfg(feature = "simd")]
#[inline]
fn bilinear_sad_row_w1_simd(o_row: &[u8], r0: &[u8], r1: &[u8], w0: u16, w1: u16) -> u32 {
    use std::simd::num::SimdUint;
    use std::simd::{u16x16, u8x16};
    let vw0 = u16x16::splat(w0);
    let vw1 = u16x16::splat(w1);
    let four = u16x16::splat(4);
    let three = u16x16::splat(3);
    let mut sum = 0u32;
    let mut c = 0usize;
    let w = o_row.len();
    while c + 16 <= w {
        let ov = u8x16::from_slice(&o_row[c..c + 16]).cast::<u16>();
        let a0 = u8x16::from_slice(&r0[c..c + 16]).cast::<u16>();
        let a1 = u8x16::from_slice(&r1[c..c + 16]).cast::<u16>();
        let pred = (a0 * vw0 + a1 * vw1 + four) >> three;
        sum += u32::from(simd_abs_diff_u16x16(ov, pred).reduce_sum());
        c += 16;
    }
    while c < w {
        let p = (u16::from(r0[c]) * w0 + u16::from(r1[c]) * w1 + 4) >> 3;
        sum += u32::from(u16::from(o_row[c]).abs_diff(p));
        c += 1;
    }
    sum
}

#[cfg(feature = "simd")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn bilinear_sad_row_w2_simd(
    o_row: &[u8],
    r0a: &[u8],
    r0b: &[u8],
    r1a: &[u8],
    r1b: &[u8],
    wx0: u16,
    wx1: u16,
    wy0: u16,
    wy1: u16,
) -> u32 {
    use std::simd::num::SimdUint;
    use std::simd::{u16x16, u8x16};
    let vwx0 = u16x16::splat(wx0);
    let vwx1 = u16x16::splat(wx1);
    let vwy0 = u16x16::splat(wy0);
    let vwy1 = u16x16::splat(wy1);
    let four = u16x16::splat(4);
    let three = u16x16::splat(3);
    let mut sum = 0u32;
    let mut c = 0usize;
    let w = o_row.len();
    while c + 16 <= w {
        let ov = u8x16::from_slice(&o_row[c..c + 16]).cast::<u16>();
        let a0 = u8x16::from_slice(&r0a[c..c + 16]).cast::<u16>();
        let b0 = u8x16::from_slice(&r0b[c..c + 16]).cast::<u16>();
        let a1 = u8x16::from_slice(&r1a[c..c + 16]).cast::<u16>();
        let b1 = u8x16::from_slice(&r1b[c..c + 16]).cast::<u16>();
        let t = (a0 * vwx0 + b0 * vwx1 + four) >> three;
        let u = (a1 * vwx0 + b1 * vwx1 + four) >> three;
        let pred = (t * vwy0 + u * vwy1 + four) >> three;
        sum += u32::from(simd_abs_diff_u16x16(ov, pred).reduce_sum());
        c += 16;
    }
    while c < w {
        let t = (u16::from(r0a[c]) * wx0 + u16::from(r0b[c]) * wx1 + 4) >> 3;
        let u = (u16::from(r1a[c]) * wx0 + u16::from(r1b[c]) * wx1 + 4) >> 3;
        let p = (t * wy0 + u * wy1 + 4) >> 3;
        sum += u32::from(u16::from(o_row[c]).abs_diff(p));
        c += 1;
    }
    sum
}

#[cfg(feature = "simd")]
#[allow(clippy::too_many_arguments)]
#[inline]
fn convolve8_row_simd(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    r4: &[u8],
    r5: &[u8],
    r6: &[u8],
    r7: &[u8],
    t: [i32; 8],
    dst: &mut [u8],
) {
    use std::simd::cmp::SimdOrd;
    use std::simd::num::{SimdInt, SimdUint};
    use std::simd::{i32x8, u8x8};
    let w = dst.len();
    let vt0 = i32x8::splat(t[0]);
    let vt1 = i32x8::splat(t[1]);
    let vt2 = i32x8::splat(t[2]);
    let vt3 = i32x8::splat(t[3]);
    let vt4 = i32x8::splat(t[4]);
    let vt5 = i32x8::splat(t[5]);
    let vt6 = i32x8::splat(t[6]);
    let vt7 = i32x8::splat(t[7]);
    let bias = i32x8::splat(64);
    let zero = i32x8::splat(0);
    let max_v = i32x8::splat(255);
    let shift = i32x8::splat(7);
    let mut c = 0usize;
    while c + 8 <= w {
        let s0 = u8x8::from_slice(&r0[c..c + 8]).cast::<i32>();
        let s1 = u8x8::from_slice(&r1[c..c + 8]).cast::<i32>();
        let s2 = u8x8::from_slice(&r2[c..c + 8]).cast::<i32>();
        let s3 = u8x8::from_slice(&r3[c..c + 8]).cast::<i32>();
        let s4 = u8x8::from_slice(&r4[c..c + 8]).cast::<i32>();
        let s5 = u8x8::from_slice(&r5[c..c + 8]).cast::<i32>();
        let s6 = u8x8::from_slice(&r6[c..c + 8]).cast::<i32>();
        let s7 = u8x8::from_slice(&r7[c..c + 8]).cast::<i32>();
        let sum =
            s0 * vt0 + s1 * vt1 + s2 * vt2 + s3 * vt3 + s4 * vt4 + s5 * vt5 + s6 * vt6 + s7 * vt7;
        let out = ((sum + bias) >> shift).simd_clamp(zero, max_v);
        dst[c..c + 8].copy_from_slice(&out.cast::<u8>().to_array());
        c += 8;
    }
    let [t0, t1, t2, t3, t4, t5, t6, t7] = t;
    while c < w {
        let sum = i32::from(r0[c]) * t0
            + i32::from(r1[c]) * t1
            + i32::from(r2[c]) * t2
            + i32::from(r3[c]) * t3
            + i32::from(r4[c]) * t4
            + i32::from(r5[c]) * t5
            + i32::from(r6[c]) * t6
            + i32::from(r7[c]) * t7;
        dst[c] = clip_pixel((sum + 64) >> 7);
        c += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn convolve8_2d_interior_i32(
    src: &[u8],
    stride: usize,
    base_x: usize,
    base_y: usize,
    w: usize,
    h: usize,
    fh: [i32; 8],
    fv: [i32; 8],
    temp: &mut [u8],
    dst: &mut [u8],
    dst_stride: usize,
) {
    let temp_h = h + 7;
    let mut s_off = (base_y - 3) * stride + base_x - 3;
    let mut t_off = 0usize;
    for _ in 0..temp_h {
        let s = &src[s_off..s_off + w + 7];
        let r0 = &s[..w];
        let r1 = &s[1..w + 1];
        let r2 = &s[2..w + 2];
        let r3 = &s[3..w + 3];
        let r4 = &s[4..w + 4];
        let r5 = &s[5..w + 5];
        let r6 = &s[6..w + 6];
        let r7 = &s[7..w + 7];
        let t_row = &mut temp[t_off..t_off + w];
        #[cfg(feature = "simd")]
        convolve8_row_simd(r0, r1, r2, r3, r4, r5, r6, r7, fh, t_row);
        #[cfg(not(feature = "simd"))]
        {
            let [h0, h1, h2, h3, h4, h5, h6, h7] = fh;
            for c in 0..w {
                let sum = i32::from(r0[c]) * h0
                    + i32::from(r1[c]) * h1
                    + i32::from(r2[c]) * h2
                    + i32::from(r3[c]) * h3
                    + i32::from(r4[c]) * h4
                    + i32::from(r5[c]) * h5
                    + i32::from(r6[c]) * h6
                    + i32::from(r7[c]) * h7;
                t_row[c] = clip_pixel((sum + 64) >> 7);
            }
        }
        s_off += stride;
        t_off += w;
    }
    let mut t_off = 0usize;
    let mut d_off = 0usize;
    for _ in 0..h {
        let r0 = &temp[t_off..t_off + w];
        let r1 = &temp[t_off + w..t_off + w * 2];
        let r2 = &temp[t_off + w * 2..t_off + w * 3];
        let r3 = &temp[t_off + w * 3..t_off + w * 4];
        let r4 = &temp[t_off + w * 4..t_off + w * 5];
        let r5 = &temp[t_off + w * 5..t_off + w * 6];
        let r6 = &temp[t_off + w * 6..t_off + w * 7];
        let r7 = &temp[t_off + w * 7..t_off + w * 8];
        let d_row = &mut dst[d_off..d_off + w];
        #[cfg(feature = "simd")]
        convolve8_row_simd(r0, r1, r2, r3, r4, r5, r6, r7, fv, d_row);
        #[cfg(not(feature = "simd"))]
        {
            let [v0, v1, v2, v3, v4, v5, v6, v7] = fv;
            for c in 0..w {
                let sum = i32::from(r0[c]) * v0
                    + i32::from(r1[c]) * v1
                    + i32::from(r2[c]) * v2
                    + i32::from(r3[c]) * v3
                    + i32::from(r4[c]) * v4
                    + i32::from(r5[c]) * v5
                    + i32::from(r6[c]) * v6
                    + i32::from(r7[c]) * v7;
                d_row[c] = clip_pixel((sum + 64) >> 7);
            }
        }
        t_off += w;
        d_off += dst_stride;
    }
}

/// Bit-exact SAD between two equal-length byte slices using chunked `u16` accumulation
/// so LLVM emits packed `vpsadbw` / SIMD instructions.
#[inline]
pub(crate) fn sad_row_chunked(a: &[u8], b: &[u8]) -> u32 {
    let mut row_sad = 0u32;
    let (a16, a_rem) = a.as_chunks::<16>();
    let (b16, b_rem) = b.as_chunks::<16>();
    for (ac, bc) in a16.iter().zip(b16.iter()) {
        let mut c_sad = 0u16;
        for i in 0..16 {
            c_sad += u16::from(ac[i].abs_diff(bc[i]));
        }
        row_sad += u32::from(c_sad);
    }
    let (a8, a_tail) = a_rem.as_chunks::<8>();
    let (b8, b_tail) = b_rem.as_chunks::<8>();
    for (ac, bc) in a8.iter().zip(b8.iter()) {
        let mut c_sad = 0u16;
        for i in 0..8 {
            c_sad += u16::from(ac[i].abs_diff(bc[i]));
        }
        row_sad += u32::from(c_sad);
    }
    for (&x, &y) in a_tail.iter().zip(b_tail.iter()) {
        row_sad += u32::from(x.abs_diff(y));
    }
    row_sad
}

/// Bit-exact VP9 inter prediction for one block (`vpx_convolve8_c` +
/// `build_inter_predictors`, separable horizontal-then-vertical 8-tap
/// `EIGHTTAP_REGULAR`, `(sum + 64) >> 7`, clip to `0..=255`).
///
/// `mv_y_q4`/`mv_x_q4` are the motion vector in 1/16-pel (Q4) units of the target
/// plane, relative to the block origin `(x0, y0)`. Samples outside the reference
/// plane are edge-replicated, matching libvpx frame-border extension for the
/// in-frame-clamped integer MVs this encoder produces.
/// Fast 8x8 prediction for RD decision gates: exact slice copy for integer-pel,
/// 2-tap bilinear for in-bounds sub-pel, and `inter_predict_block` only at borders.
/// Never used for reconstruction (zero-drift invariant preserved).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn inter_predict_fast_8x8(
    src: &[u8],
    stride: usize,
    ref_w: usize,
    ref_h: usize,
    x0: usize,
    y0: usize,
    mv_y_q4: isize,
    mv_x_q4: isize,
    dst: &mut [u8; 64],
) {
    let fy = mv_y_q4.div_euclid(16);
    let fx = mv_x_q4.div_euclid(16);
    let sy = mv_y_q4.rem_euclid(16) as u16;
    let sx = mv_x_q4.rem_euclid(16) as u16;
    let ry = y0 as isize + fy;
    let rx = x0 as isize + fx;
    if sy == 0 && sx == 0 {
        if ry >= 0 && rx >= 0 && (ry as usize) + 8 <= ref_h && (rx as usize) + 8 <= ref_w {
            let mut s_off = (ry as usize) * stride + rx as usize;
            for r in 0..8 {
                dst[r * 8..r * 8 + 8].copy_from_slice(&src[s_off..s_off + 8]);
                s_off += stride;
            }
            return;
        }
    } else if ry >= 0 && rx >= 0 && (ry as usize) + 9 <= ref_h && (rx as usize) + 9 <= ref_w {
        let base = (ry as usize) * stride + rx as usize;
        if sy == 0 {
            let wx0 = 16 - sx;
            for r in 0..8 {
                let s = base + r * stride;
                let d = r * 8;
                for c in 0..8 {
                    let v = u16::from(src[s + c]) * wx0 + u16::from(src[s + c + 1]) * sx;
                    dst[d + c] = ((v + 8) >> 4) as u8;
                }
            }
            return;
        } else if sx == 0 {
            let wy0 = 16 - sy;
            for r in 0..8 {
                let s0 = base + r * stride;
                let s1 = s0 + stride;
                let d = r * 8;
                for c in 0..8 {
                    let v = u16::from(src[s0 + c]) * wy0 + u16::from(src[s1 + c]) * sy;
                    dst[d + c] = ((v + 8) >> 4) as u8;
                }
            }
            return;
        } else {
            let wx0 = 16 - sx;
            let wy0 = 16 - sy;
            for r in 0..8 {
                let s0 = base + r * stride;
                let s1 = s0 + stride;
                let d = r * 8;
                for c in 0..8 {
                    let top = u16::from(src[s0 + c]) * wx0 + u16::from(src[s0 + c + 1]) * sx;
                    let bot = u16::from(src[s1 + c]) * wx0 + u16::from(src[s1 + c + 1]) * sx;
                    dst[d + c] = ((top * wy0 + bot * sy + 128) >> 8) as u8;
                }
            }
            return;
        }
    }
    inter_predict_block(
        src, stride, ref_w, ref_h, x0, y0, 8, 8, mv_y_q4, mv_x_q4, dst, 8,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn inter_predict_block(
    src: &[u8],
    stride: usize,
    ref_w: usize,
    ref_h: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    mv_y_q4: isize,
    mv_x_q4: isize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    if ref_w == 0 || ref_h == 0 || w == 0 || h == 0 {
        return;
    }
    let fy = mv_y_q4.div_euclid(16);
    let fx = mv_x_q4.div_euclid(16);
    let sy = mv_y_q4.rem_euclid(16);
    let sx = mv_x_q4.rem_euclid(16);
    let ref_y = y0 as isize + fy;
    let ref_x = x0 as isize + fx;
    if sy == 0 && sx == 0 {
        if ref_y >= 0
            && ref_x >= 0
            && (ref_y as usize) + h <= ref_h
            && (ref_x as usize) + w <= ref_w
        {
            let mut s_off = (ref_y as usize) * stride + ref_x as usize;
            let mut d_off = 0usize;
            for _ in 0..h {
                dst[d_off..d_off + w].copy_from_slice(&src[s_off..s_off + w]);
                s_off += stride;
                d_off += dst_stride;
            }
            return;
        }
        // Integer-pel border fallback: exact copy with clamped coordinates.
        for r in 0..h {
            let yy = (ref_y + r as isize).clamp(0, ref_h as isize - 1) as usize;
            let s_row = yy * stride;
            let d_row = r * dst_stride;
            for c in 0..w {
                let xx = (ref_x + c as isize).clamp(0, ref_w as isize - 1) as usize;
                dst[d_row + c] = src[s_row + xx];
            }
        }
        return;
    }

    let fh = &EIGHTTAP_REGULAR[sx as usize];
    let fv = &EIGHTTAP_REGULAR[sy as usize];
    let x_pad_l = if sx == 0 { 0isize } else { 3 };
    let x_pad_r = if sx == 0 { 0usize } else { 4 };
    let y_pad_t = if sy == 0 { 0isize } else { 3 };
    let y_pad_b = if sy == 0 { 0usize } else { 4 };
    let interior = ref_x >= x_pad_l
        && ref_y >= y_pad_t
        && (ref_x as usize) + w + x_pad_r <= ref_w
        && (ref_y as usize) + h + y_pad_b <= ref_h;

    if interior {
        let base_y = ref_y as usize;
        let base_x = ref_x as usize;
        if sy == 0 {
            // Pure horizontal 8-tap fast path: src -> dst directly.
            let mut s_off = base_y * stride + base_x - 3;
            let mut d_off = 0usize;
            #[cfg(feature = "simd")]
            for _ in 0..h {
                let s = &src[s_off..s_off + w + 7];
                convolve8_row_simd(
                    &s[..w],
                    &s[1..w + 1],
                    &s[2..w + 2],
                    &s[3..w + 3],
                    &s[4..w + 4],
                    &s[5..w + 5],
                    &s[6..w + 6],
                    &s[7..w + 7],
                    *fh,
                    &mut dst[d_off..d_off + w],
                );
                s_off += stride;
                d_off += dst_stride;
            }
            #[cfg(not(feature = "simd"))]
            {
                let [t0, t1, t2, t3, t4, t5, t6, t7] = *fh;
                for _ in 0..h {
                    let r0 = &src[s_off..s_off + w];
                    let r1 = &src[s_off + 1..s_off + 1 + w];
                    let r2 = &src[s_off + 2..s_off + 2 + w];
                    let r3 = &src[s_off + 3..s_off + 3 + w];
                    let r4 = &src[s_off + 4..s_off + 4 + w];
                    let r5 = &src[s_off + 5..s_off + 5 + w];
                    let r6 = &src[s_off + 6..s_off + 6 + w];
                    let r7 = &src[s_off + 7..s_off + 7 + w];
                    let d_row = &mut dst[d_off..d_off + w];
                    for c in 0..w {
                        let sum = i32::from(r0[c]) * t0
                            + i32::from(r1[c]) * t1
                            + i32::from(r2[c]) * t2
                            + i32::from(r3[c]) * t3
                            + i32::from(r4[c]) * t4
                            + i32::from(r5[c]) * t5
                            + i32::from(r6[c]) * t6
                            + i32::from(r7[c]) * t7;
                        d_row[c] = clip_pixel((sum + 64) >> 7);
                    }
                    s_off += stride;
                    d_off += dst_stride;
                }
            }
            return;
        }
        if sx == 0 {
            // Pure vertical 8-tap fast path: src -> dst directly.
            let mut s_off = (base_y - 3) * stride + base_x;
            let mut d_off = 0usize;
            #[cfg(feature = "simd")]
            for _ in 0..h {
                convolve8_row_simd(
                    &src[s_off..s_off + w],
                    &src[s_off + stride..s_off + stride + w],
                    &src[s_off + stride * 2..s_off + stride * 2 + w],
                    &src[s_off + stride * 3..s_off + stride * 3 + w],
                    &src[s_off + stride * 4..s_off + stride * 4 + w],
                    &src[s_off + stride * 5..s_off + stride * 5 + w],
                    &src[s_off + stride * 6..s_off + stride * 6 + w],
                    &src[s_off + stride * 7..s_off + stride * 7 + w],
                    *fv,
                    &mut dst[d_off..d_off + w],
                );
                s_off += stride;
                d_off += dst_stride;
            }
            #[cfg(not(feature = "simd"))]
            {
                let [t0, t1, t2, t3, t4, t5, t6, t7] = *fv;
                for _ in 0..h {
                    let r0 = &src[s_off..s_off + w];
                    let r1 = &src[s_off + stride..s_off + stride + w];
                    let r2 = &src[s_off + stride * 2..s_off + stride * 2 + w];
                    let r3 = &src[s_off + stride * 3..s_off + stride * 3 + w];
                    let r4 = &src[s_off + stride * 4..s_off + stride * 4 + w];
                    let r5 = &src[s_off + stride * 5..s_off + stride * 5 + w];
                    let r6 = &src[s_off + stride * 6..s_off + stride * 6 + w];
                    let r7 = &src[s_off + stride * 7..s_off + stride * 7 + w];
                    let d_row = &mut dst[d_off..d_off + w];
                    for c in 0..w {
                        let sum = i32::from(r0[c]) * t0
                            + i32::from(r1[c]) * t1
                            + i32::from(r2[c]) * t2
                            + i32::from(r3[c]) * t3
                            + i32::from(r4[c]) * t4
                            + i32::from(r5[c]) * t5
                            + i32::from(r6[c]) * t6
                            + i32::from(r7[c]) * t7;
                        d_row[c] = clip_pixel((sum + 64) >> 7);
                    }
                    s_off += stride;
                    d_off += dst_stride;
                }
            }
            return;
        }
        if w <= 16 && h <= 16 {
            let mut temp = [0u8; 23 * 16];
            convolve8_2d_interior_i32(
                src, stride, base_x, base_y, w, h, *fh, *fv, &mut temp, dst, dst_stride,
            );
            return;
        }
        if w <= 32 && h <= 32 {
            let mut temp = [0u8; 39 * 32];
            convolve8_2d_interior_i32(
                src, stride, base_x, base_y, w, h, *fh, *fv, &mut temp, dst, dst_stride,
            );
            return;
        }
        if w <= 64 && h <= 64 {
            let mut temp = [0u8; 71 * 64];
            convolve8_2d_interior_i32(
                src, stride, base_x, base_y, w, h, *fh, *fv, &mut temp, dst, dst_stride,
            );
            return;
        }
    }

    // Replicate-clamped source window: rows/cols base-3 .. base+h+4 / base+w+4.
    let win_w = w + 8;
    let win_h = h + 8;
    // Horizontal pass into an intermediate of h+7 rows (libvpx `intermediate_height`).
    // libvpx (`vpx_convolve8_c` in `vpx_dsp/vpx_convolve.c`) stores this intermediate
    // in a `uint8_t temp[]` buffer, clipping each sample to 0..=255 before the vertical pass.
    let temp_h = h + 7;
    if w <= 64 && h <= 64 {
        let mut win = [0u8; 72 * 72];
        for r in 0..win_h {
            let yy = (y0 as isize + fy + r as isize - 3).clamp(0, ref_h as isize - 1) as usize;
            let src_row = yy * stride;
            let win_row = r * win_w;
            for c in 0..win_w {
                let xx = (x0 as isize + fx + c as isize - 3).clamp(0, ref_w as isize - 1) as usize;
                win[win_row + c] = src[src_row + xx];
            }
        }
        let mut temp = [0u8; 71 * 64];
        for r in 0..temp_h {
            let win_row = r * win_w;
            let t_row = r * w;
            for c in 0..w {
                let mut sum = 0i32;
                for (k, &t) in fh.iter().enumerate() {
                    sum += i32::from(win[win_row + c + k]) * t;
                }
                temp[t_row + c] = clip_pixel((sum + 64) >> 7);
            }
        }
        for r in 0..h {
            let d_row = r * dst_stride;
            for c in 0..w {
                let mut sum = 0i32;
                for (k, &t) in fv.iter().enumerate() {
                    sum += i32::from(temp[(r + k) * w + c]) * t;
                }
                dst[d_row + c] = clip_pixel((sum + 64) >> 7);
            }
        }
        return;
    }
    let mut win = vec![0u8; win_w * win_h];
    for r in 0..win_h {
        for c in 0..win_w {
            let yy = (y0 as isize + fy + r as isize - 3).clamp(0, ref_h as isize - 1) as usize;
            let xx = (x0 as isize + fx + c as isize - 3).clamp(0, ref_w as isize - 1) as usize;
            win[r * win_w + c] = src[yy * stride + xx];
        }
    }
    let mut temp = vec![0u8; temp_h * w];
    for r in 0..temp_h {
        for c in 0..w {
            let mut sum = 0i32;
            for (k, &t) in fh.iter().enumerate() {
                sum += i32::from(win[r * win_w + c + k]) * t;
            }
            temp[r * w + c] = clip_pixel((sum + 64) >> 7);
        }
    }
    // Vertical pass over the intermediate.
    for r in 0..h {
        for c in 0..w {
            let mut sum = 0i32;
            for (k, &t) in fv.iter().enumerate() {
                sum += i32::from(temp[(r + k) * w + c]) * t;
            }
            dst[r * dst_stride + c] = clip_pixel((sum + 64) >> 7);
        }
    }
}

/// Estimates MV diff coding cost in bits for `allow_high_precision_mv = false`.
#[inline]
pub fn est_mv_diff_bits(dv_r8: i32, dv_c8: i32) -> u32 {
    let comp_bits = |dv: i32| -> u32 {
        let d = dv.unsigned_abs();
        if d == 0 {
            return 0;
        }
        let z = (d - 1) >> 3;
        if z == 0 {
            5 // sign + class0 + fp
        } else {
            let class = 32 - z.leading_zeros();
            // sign(1) + class_tree(~class+1) + offset(class) + fp(2)
            2 * class + 4
        }
    };
    let joint_bits = match (dv_r8 != 0, dv_c8 != 0) {
        (false, false) => 1,
        _ => 2,
    };
    joint_bits + comp_bits(dv_r8) + comp_bits(dv_c8)
}

/// Sub-pixel refinement of an integer-pel ME winner using the exact VP9 8-tap
/// interpolation. Evaluates the 8 one-pel neighbors (recovering odd-pel MVs
/// skipped by even-pel diamond search), then the 8 half-pel neighbors, then the
/// 8 quarter-pel neighbors, minimizing `SAD` (same metric as `lambda_sad = 0`).
#[allow(clippy::too_many_arguments)]
pub fn refine_subpel_8tap(
    orig: &[u8],
    prev: &[u8],
    stride: usize,
    ref_w: usize,
    ref_h: usize,
    x0: usize,
    y0: usize,
    blk_w: usize,
    blk_h: usize,
    best_dy_px: isize,
    best_dx_px: isize,
) -> ((isize, isize), u32) {
    refine_subpel_8tap_rd(
        orig,
        prev,
        stride,
        ref_w,
        ref_h,
        x0,
        y0,
        blk_w,
        blk_h,
        best_dy_px,
        best_dx_px,
        (0, 0),
        0,
    )
}

/// Rate-distortion variant of [`refine_subpel_8tap`] minimizing
/// `SAD + lambda_sad * est_mv_diff_bits(mv - nearest_mv_e8)`.
///
/// Input `best_dy_px`/`best_dx_px` are integer (even-pel) pixel offsets;
/// the returned MV is in 1/8-pel units (`(mv_y_e8, mv_x_e8)`) with its raw `SAD`.
#[allow(clippy::too_many_arguments)]
pub fn refine_subpel_8tap_rd(
    orig: &[u8],
    prev: &[u8],
    stride: usize,
    ref_w: usize,
    ref_h: usize,
    x0: usize,
    y0: usize,
    blk_w: usize,
    blk_h: usize,
    best_dy_px: isize,
    best_dx_px: isize,
    nearest_mv_e8: (i32, i32),
    lambda_sad: u32,
) -> ((isize, isize), u32) {
    let mv_penalty = |my8: isize, mx8: isize| -> u32 {
        if lambda_sad == 0 {
            0
        } else {
            let bits = est_mv_diff_bits(my8 as i32 - nearest_mv_e8.0, mx8 as i32 - nearest_mv_e8.1);
            lambda_sad.saturating_mul(bits)
        }
    };
    let pred_sad_bilinear = |my8: isize, mx8: isize, limit: u32| -> u32 {
        let mut sad = 0u32;
        let fy = my8.div_euclid(8);
        let fx = mx8.div_euclid(8);
        let fy8 = (my8 & 7) as u32;
        let fx8 = (mx8 & 7) as u32;
        let y_start = y0 as isize + fy;
        let x_start = x0 as isize + fx;
        let need_y1 = usize::from(fy8 != 0);
        let need_x1 = usize::from(fx8 != 0);
        let in_bounds = y_start >= 0
            && x_start >= 0
            && (y_start as usize) + blk_h + need_y1 <= ref_h
            && (x_start as usize) + blk_w + need_x1 <= ref_w;

        if fy8 == 0 && fx8 == 0 {
            if in_bounds {
                let mut o_off = y0 * stride + x0;
                let mut r_off = (y_start as usize) * stride + x_start as usize;
                for _ in 0..blk_h {
                    let o_row = &orig[o_off..o_off + blk_w];
                    let r_row = &prev[r_off..r_off + blk_w];
                    let mut row_sad = 0u32;
                    let (o16, o_rem) = o_row.as_chunks::<16>();
                    let (r16, r_rem) = r_row.as_chunks::<16>();
                    for (oc, rc) in o16.iter().zip(r16.iter()) {
                        let mut c_sad = 0u16;
                        for i in 0..16 {
                            c_sad += u16::from(oc[i].abs_diff(rc[i]));
                        }
                        row_sad += u32::from(c_sad);
                    }
                    let (o8, o_tail) = o_rem.as_chunks::<8>();
                    let (r8, r_tail) = r_rem.as_chunks::<8>();
                    for (oc, rc) in o8.iter().zip(r8.iter()) {
                        let mut c_sad = 0u16;
                        for i in 0..8 {
                            c_sad += u16::from(oc[i].abs_diff(rc[i]));
                        }
                        row_sad += u32::from(c_sad);
                    }
                    for (&a, &b) in o_tail.iter().zip(r_tail.iter()) {
                        row_sad += u32::from(a.abs_diff(b));
                    }
                    sad += row_sad;
                    if sad >= limit {
                        return sad;
                    }
                    o_off += stride;
                    r_off += stride;
                }
            } else {
                for r in 0..blk_h {
                    let yy = (y_start + r as isize).clamp(0, ref_h as isize - 1) as usize;
                    let o_row = &orig[(y0 + r) * stride + x0..][..blk_w];
                    let r_base = yy * stride;
                    for (c, &a) in o_row.iter().enumerate() {
                        let xx = (x_start + c as isize).clamp(0, ref_w as isize - 1) as usize;
                        sad += u32::from(a.abs_diff(prev[r_base + xx]));
                    }
                    if sad >= limit {
                        return sad;
                    }
                }
            }
            return sad;
        }

        if in_bounds {
            let mut o_off = y0 * stride + x0;
            let mut r_off = (y_start as usize) * stride + x_start as usize;
            let wx0 = (8 - fx8) as u16;
            let wx1 = fx8 as u16;
            let wy0 = (8 - fy8) as u16;
            let wy1 = fy8 as u16;
            #[cfg(not(feature = "simd"))]
            let avg_u8 = |a: u8, b: u8| -> u8 { ((u16::from(a) + u16::from(b) + 1) >> 1) as u8 };
            if fy8 == 0 && fx8 == 4 {
                // Half-pel horizontal fast path: exact bit-identical vpavgb + vpsadbw.
                for _ in 0..blk_h {
                    let o_row = &orig[o_off..o_off + blk_w];
                    let r0 = &prev[r_off..r_off + blk_w];
                    let r1 = &prev[r_off + 1..r_off + 1 + blk_w];
                    #[cfg(feature = "simd")]
                    let row_sad = bilinear_sad_row_half_simd(o_row, r0, r1);
                    #[cfg(not(feature = "simd"))]
                    let row_sad = {
                        let mut rs = 0u32;
                        let (o16, o_rem) = o_row.as_chunks::<16>();
                        let (r0_16, r0_rem) = r0.as_chunks::<16>();
                        let (r1_16, r1_rem) = r1.as_chunks::<16>();
                        for ((oc, a0), a1) in o16.iter().zip(r0_16.iter()).zip(r1_16.iter()) {
                            let mut c_sad = 0u16;
                            for i in 0..16 {
                                c_sad += u16::from(oc[i].abs_diff(avg_u8(a0[i], a1[i])));
                            }
                            rs += u32::from(c_sad);
                        }
                        let (o8, o_tail) = o_rem.as_chunks::<8>();
                        let (r0_8, r0_tail) = r0_rem.as_chunks::<8>();
                        let (r1_8, r1_tail) = r1_rem.as_chunks::<8>();
                        for ((oc, a0), a1) in o8.iter().zip(r0_8.iter()).zip(r1_8.iter()) {
                            let mut c_sad = 0u16;
                            for i in 0..8 {
                                c_sad += u16::from(oc[i].abs_diff(avg_u8(a0[i], a1[i])));
                            }
                            rs += u32::from(c_sad);
                        }
                        for i in 0..o_tail.len() {
                            rs += u32::from(o_tail[i].abs_diff(avg_u8(r0_tail[i], r1_tail[i])));
                        }
                        rs
                    };
                    sad += row_sad;
                    if sad >= limit {
                        return sad;
                    }
                    o_off += stride;
                    r_off += stride;
                }
            } else if fx8 == 0 && fy8 == 4 {
                // Half-pel vertical fast path: exact bit-identical vpavgb + vpsadbw.
                for _ in 0..blk_h {
                    let o_row = &orig[o_off..o_off + blk_w];
                    let r0 = &prev[r_off..r_off + blk_w];
                    let r1 = &prev[r_off + stride..r_off + stride + blk_w];
                    #[cfg(feature = "simd")]
                    let row_sad = bilinear_sad_row_half_simd(o_row, r0, r1);
                    #[cfg(not(feature = "simd"))]
                    let row_sad = {
                        let mut rs = 0u32;
                        let (o16, o_rem) = o_row.as_chunks::<16>();
                        let (r0_16, r0_rem) = r0.as_chunks::<16>();
                        let (r1_16, r1_rem) = r1.as_chunks::<16>();
                        for ((oc, a0), a1) in o16.iter().zip(r0_16.iter()).zip(r1_16.iter()) {
                            let mut c_sad = 0u16;
                            for i in 0..16 {
                                c_sad += u16::from(oc[i].abs_diff(avg_u8(a0[i], a1[i])));
                            }
                            rs += u32::from(c_sad);
                        }
                        let (o8, o_tail) = o_rem.as_chunks::<8>();
                        let (r0_8, r0_tail) = r0_rem.as_chunks::<8>();
                        let (r1_8, r1_tail) = r1_rem.as_chunks::<8>();
                        for ((oc, a0), a1) in o8.iter().zip(r0_8.iter()).zip(r1_8.iter()) {
                            let mut c_sad = 0u16;
                            for i in 0..8 {
                                c_sad += u16::from(oc[i].abs_diff(avg_u8(a0[i], a1[i])));
                            }
                            rs += u32::from(c_sad);
                        }
                        for i in 0..o_tail.len() {
                            rs += u32::from(o_tail[i].abs_diff(avg_u8(r0_tail[i], r1_tail[i])));
                        }
                        rs
                    };
                    sad += row_sad;
                    if sad >= limit {
                        return sad;
                    }
                    o_off += stride;
                    r_off += stride;
                }
            } else if fx8 == 4 && fy8 == 4 {
                // Half-pel 2D diagonal fast path: exact bit-identical 3x vpavgb + vpsadbw.
                for _ in 0..blk_h {
                    let o_row = &orig[o_off..o_off + blk_w];
                    let r0a = &prev[r_off..r_off + blk_w];
                    let r0b = &prev[r_off + 1..r_off + 1 + blk_w];
                    let r1a = &prev[r_off + stride..r_off + stride + blk_w];
                    let r1b = &prev[r_off + stride + 1..r_off + stride + 1 + blk_w];
                    #[cfg(feature = "simd")]
                    let row_sad = bilinear_sad_row_diag_half_simd(o_row, r0a, r0b, r1a, r1b);
                    #[cfg(not(feature = "simd"))]
                    let row_sad = {
                        let mut rs = 0u32;
                        let (o16, o_rem) = o_row.as_chunks::<16>();
                        let (r0a_16, r0a_rem) = r0a.as_chunks::<16>();
                        let (r0b_16, r0b_rem) = r0b.as_chunks::<16>();
                        let (r1a_16, r1a_rem) = r1a.as_chunks::<16>();
                        let (r1b_16, r1b_rem) = r1b.as_chunks::<16>();
                        for ((((oc, a0), b0), a1), b1) in o16
                            .iter()
                            .zip(r0a_16.iter())
                            .zip(r0b_16.iter())
                            .zip(r1a_16.iter())
                            .zip(r1b_16.iter())
                        {
                            let mut c_sad = 0u16;
                            for i in 0..16 {
                                let t = avg_u8(a0[i], b0[i]);
                                let u = avg_u8(a1[i], b1[i]);
                                c_sad += u16::from(oc[i].abs_diff(avg_u8(t, u)));
                            }
                            rs += u32::from(c_sad);
                        }
                        let (o8, o_tail) = o_rem.as_chunks::<8>();
                        let (r0a_8, r0a_tail) = r0a_rem.as_chunks::<8>();
                        let (r0b_8, r0b_tail) = r0b_rem.as_chunks::<8>();
                        let (r1a_8, r1a_tail) = r1a_rem.as_chunks::<8>();
                        let (r1b_8, r1b_tail) = r1b_rem.as_chunks::<8>();
                        for ((((oc, a0), b0), a1), b1) in o8
                            .iter()
                            .zip(r0a_8.iter())
                            .zip(r0b_8.iter())
                            .zip(r1a_8.iter())
                            .zip(r1b_8.iter())
                        {
                            let mut c_sad = 0u16;
                            for i in 0..8 {
                                let t = avg_u8(a0[i], b0[i]);
                                let u = avg_u8(a1[i], b1[i]);
                                c_sad += u16::from(oc[i].abs_diff(avg_u8(t, u)));
                            }
                            rs += u32::from(c_sad);
                        }
                        for i in 0..o_tail.len() {
                            let t = avg_u8(r0a_tail[i], r0b_tail[i]);
                            let u = avg_u8(r1a_tail[i], r1b_tail[i]);
                            rs += u32::from(o_tail[i].abs_diff(avg_u8(t, u)));
                        }
                        rs
                    };
                    sad += row_sad;
                    if sad >= limit {
                        return sad;
                    }
                    o_off += stride;
                    r_off += stride;
                }
            } else if fy8 == 0 {
                for _ in 0..blk_h {
                    let o_row = &orig[o_off..o_off + blk_w];
                    let r0 = &prev[r_off..r_off + blk_w];
                    let r1 = &prev[r_off + 1..r_off + 1 + blk_w];
                    #[cfg(feature = "simd")]
                    let row_sad = bilinear_sad_row_w1_simd(o_row, r0, r1, wx0, wx1);
                    #[cfg(not(feature = "simd"))]
                    let row_sad = {
                        let mut rs = 0u32;
                        let (o16, o_rem) = o_row.as_chunks::<16>();
                        let (r0_16, r0_rem) = r0.as_chunks::<16>();
                        let (r1_16, r1_rem) = r1.as_chunks::<16>();
                        for ((oc, a0), a1) in o16.iter().zip(r0_16.iter()).zip(r1_16.iter()) {
                            let mut c_sad = 0u16;
                            for i in 0..16 {
                                let p = (u16::from(a0[i]) * wx0 + u16::from(a1[i]) * wx1 + 4) >> 3;
                                c_sad += u16::from(oc[i]).abs_diff(p);
                            }
                            rs += u32::from(c_sad);
                        }
                        let (o8, o_tail) = o_rem.as_chunks::<8>();
                        let (r0_8, r0_tail) = r0_rem.as_chunks::<8>();
                        let (r1_8, r1_tail) = r1_rem.as_chunks::<8>();
                        for ((oc, a0), a1) in o8.iter().zip(r0_8.iter()).zip(r1_8.iter()) {
                            let mut c_sad = 0u16;
                            for i in 0..8 {
                                let p = (u16::from(a0[i]) * wx0 + u16::from(a1[i]) * wx1 + 4) >> 3;
                                c_sad += u16::from(oc[i]).abs_diff(p);
                            }
                            rs += u32::from(c_sad);
                        }
                        for i in 0..o_tail.len() {
                            let p = (u16::from(r0_tail[i]) * wx0 + u16::from(r1_tail[i]) * wx1 + 4)
                                >> 3;
                            rs += u32::from(u16::from(o_tail[i]).abs_diff(p));
                        }
                        rs
                    };
                    sad += row_sad;
                    if sad >= limit {
                        return sad;
                    }
                    o_off += stride;
                    r_off += stride;
                }
            } else if fx8 == 0 {
                for _ in 0..blk_h {
                    let o_row = &orig[o_off..o_off + blk_w];
                    let r0 = &prev[r_off..r_off + blk_w];
                    let r1 = &prev[r_off + stride..r_off + stride + blk_w];
                    #[cfg(feature = "simd")]
                    let row_sad = bilinear_sad_row_w1_simd(o_row, r0, r1, wy0, wy1);
                    #[cfg(not(feature = "simd"))]
                    let row_sad = {
                        let mut rs = 0u32;
                        let (o16, o_rem) = o_row.as_chunks::<16>();
                        let (r0_16, r0_rem) = r0.as_chunks::<16>();
                        let (r1_16, r1_rem) = r1.as_chunks::<16>();
                        for ((oc, a0), a1) in o16.iter().zip(r0_16.iter()).zip(r1_16.iter()) {
                            let mut c_sad = 0u16;
                            for i in 0..16 {
                                let p = (u16::from(a0[i]) * wy0 + u16::from(a1[i]) * wy1 + 4) >> 3;
                                c_sad += u16::from(oc[i]).abs_diff(p);
                            }
                            rs += u32::from(c_sad);
                        }
                        let (o8, o_tail) = o_rem.as_chunks::<8>();
                        let (r0_8, r0_tail) = r0_rem.as_chunks::<8>();
                        let (r1_8, r1_tail) = r1_rem.as_chunks::<8>();
                        for ((oc, a0), a1) in o8.iter().zip(r0_8.iter()).zip(r1_8.iter()) {
                            let mut c_sad = 0u16;
                            for i in 0..8 {
                                let p = (u16::from(a0[i]) * wy0 + u16::from(a1[i]) * wy1 + 4) >> 3;
                                c_sad += u16::from(oc[i]).abs_diff(p);
                            }
                            rs += u32::from(c_sad);
                        }
                        for i in 0..o_tail.len() {
                            let p = (u16::from(r0_tail[i]) * wy0 + u16::from(r1_tail[i]) * wy1 + 4)
                                >> 3;
                            rs += u32::from(u16::from(o_tail[i]).abs_diff(p));
                        }
                        rs
                    };
                    sad += row_sad;
                    if sad >= limit {
                        return sad;
                    }
                    o_off += stride;
                    r_off += stride;
                }
            } else {
                for _ in 0..blk_h {
                    let o_row = &orig[o_off..o_off + blk_w];
                    let r0a = &prev[r_off..r_off + blk_w];
                    let r0b = &prev[r_off + 1..r_off + 1 + blk_w];
                    let r1a = &prev[r_off + stride..r_off + stride + blk_w];
                    let r1b = &prev[r_off + stride + 1..r_off + stride + 1 + blk_w];
                    #[cfg(feature = "simd")]
                    let row_sad =
                        bilinear_sad_row_w2_simd(o_row, r0a, r0b, r1a, r1b, wx0, wx1, wy0, wy1);
                    #[cfg(not(feature = "simd"))]
                    let row_sad = {
                        let mut rs = 0u32;
                        let (o16, o_rem) = o_row.as_chunks::<16>();
                        let (r0a_16, r0a_rem) = r0a.as_chunks::<16>();
                        let (r0b_16, r0b_rem) = r0b.as_chunks::<16>();
                        let (r1a_16, r1a_rem) = r1a.as_chunks::<16>();
                        let (r1b_16, r1b_rem) = r1b.as_chunks::<16>();
                        for ((((oc, a0), b0), a1), b1) in o16
                            .iter()
                            .zip(r0a_16.iter())
                            .zip(r0b_16.iter())
                            .zip(r1a_16.iter())
                            .zip(r1b_16.iter())
                        {
                            let mut c_sad = 0u16;
                            for i in 0..16 {
                                let t = (u16::from(a0[i]) * wx0 + u16::from(b0[i]) * wx1 + 4) >> 3;
                                let u = (u16::from(a1[i]) * wx0 + u16::from(b1[i]) * wx1 + 4) >> 3;
                                let p = (t * wy0 + u * wy1 + 4) >> 3;
                                c_sad += u16::from(oc[i]).abs_diff(p);
                            }
                            rs += u32::from(c_sad);
                        }
                        let (o8, o_tail) = o_rem.as_chunks::<8>();
                        let (r0a_8, r0a_tail) = r0a_rem.as_chunks::<8>();
                        let (r0b_8, r0b_tail) = r0b_rem.as_chunks::<8>();
                        let (r1a_8, r1a_tail) = r1a_rem.as_chunks::<8>();
                        let (r1b_8, r1b_tail) = r1b_rem.as_chunks::<8>();
                        for ((((oc, a0), b0), a1), b1) in o8
                            .iter()
                            .zip(r0a_8.iter())
                            .zip(r0b_8.iter())
                            .zip(r1a_8.iter())
                            .zip(r1b_8.iter())
                        {
                            let mut c_sad = 0u16;
                            for i in 0..8 {
                                let t = (u16::from(a0[i]) * wx0 + u16::from(b0[i]) * wx1 + 4) >> 3;
                                let u = (u16::from(a1[i]) * wx0 + u16::from(b1[i]) * wx1 + 4) >> 3;
                                let p = (t * wy0 + u * wy1 + 4) >> 3;
                                c_sad += u16::from(oc[i]).abs_diff(p);
                            }
                            rs += u32::from(c_sad);
                        }
                        for i in 0..o_tail.len() {
                            let t =
                                (u16::from(r0a_tail[i]) * wx0 + u16::from(r0b_tail[i]) * wx1 + 4)
                                    >> 3;
                            let u =
                                (u16::from(r1a_tail[i]) * wx0 + u16::from(r1b_tail[i]) * wx1 + 4)
                                    >> 3;
                            let p = (t * wy0 + u * wy1 + 4) >> 3;
                            rs += u32::from(u16::from(o_tail[i]).abs_diff(p));
                        }
                        rs
                    };
                    sad += row_sad;
                    if sad >= limit {
                        return sad;
                    }
                    o_off += stride;
                    r_off += stride;
                }
            }
            return sad;
        }

        // Border fallback: clamped bilinear 2-tap.
        let wx0 = 8 - fx8;
        let wx1 = fx8;
        let wy0 = 8 - fy8;
        let wy1 = fy8;
        let max_y = ref_h as isize - 1;
        let max_x = ref_w as isize - 1;
        for r in 0..blk_h {
            let yy0 = (y_start + r as isize).clamp(0, max_y) as usize * stride;
            let yy1 = (y_start + r as isize + need_y1 as isize).clamp(0, max_y) as usize * stride;
            let o_row = &orig[(y0 + r) * stride + x0..][..blk_w];
            for (c, &a) in o_row.iter().enumerate() {
                let xx0 = (x_start + c as isize).clamp(0, max_x) as usize;
                let xx1 = (x_start + c as isize + need_x1 as isize).clamp(0, max_x) as usize;
                let t =
                    (u32::from(prev[yy0 + xx0]) * wx0 + u32::from(prev[yy0 + xx1]) * wx1 + 4) >> 3;
                let u =
                    (u32::from(prev[yy1 + xx0]) * wx0 + u32::from(prev[yy1 + xx1]) * wx1 + 4) >> 3;
                let p = (t * wy0 + u * wy1 + 4) >> 3;
                sad += u32::from(a).abs_diff(p);
            }
            if sad >= limit {
                return sad;
            }
        }
        sad
    };
    let exact_sad = |my8: isize, mx8: isize| -> u32 {
        if my8 & 7 == 0 && mx8 & 7 == 0 {
            return pred_sad_bilinear(my8, mx8, u32::MAX);
        }
        let run = |pred: &mut [u8]| -> u32 {
            inter_predict_block(
                prev,
                stride,
                ref_w,
                ref_h,
                x0,
                y0,
                blk_w,
                blk_h,
                my8 * 2,
                mx8 * 2,
                pred,
                blk_w,
            );
            let mut sad = 0u32;
            for r in 0..blk_h {
                let o_row = &orig[(y0 + r) * stride + x0..][..blk_w];
                let p_row = &pred[r * blk_w..][..blk_w];
                sad += sad_row_chunked(o_row, p_row);
            }
            sad
        };
        let n = blk_w * blk_h;
        if n <= 16 * 16 {
            let mut buf = [0u8; 16 * 16];
            run(&mut buf[..n])
        } else if n <= 32 * 32 {
            let mut buf = [0u8; 32 * 32];
            run(&mut buf[..n])
        } else if n <= 64 * 64 {
            let mut buf = [0u8; 64 * 64];
            run(&mut buf[..n])
        } else {
            let mut buf = vec![0u8; n];
            run(&mut buf)
        }
    };
    let mut best = (best_dy_px * 8, best_dx_px * 8);
    let mut best_sad = pred_sad_bilinear(best.0, best.1, u32::MAX);
    let mut best_cost = best_sad.saturating_add(mv_penalty(best.0, best.1));
    if best_sad == 0 {
        return (best, 0);
    }
    // 4-cardinal + flanking-diagonal diamond search (libvpx style):
    // Evaluates 5–6 candidates per ring instead of all 8.
    let eval_cand = |cy: isize,
                     cx: isize,
                     best: &mut (isize, isize),
                     best_sad: &mut u32,
                     best_cost: &mut u32|
     -> u32 {
        let pen = mv_penalty(cy, cx);
        if pen >= *best_cost {
            return u32::MAX;
        }
        let s = pred_sad_bilinear(cy, cx, *best_cost - pen);
        let cost = s.saturating_add(pen);
        if cost < *best_cost {
            *best_cost = cost;
            *best_sad = s;
            *best = (cy, cx);
        }
        cost
    };
    let search_ring =
        |step: isize, best: &mut (isize, isize), best_sad: &mut u32, best_cost: &mut u32| {
            let (base_y, base_x) = *best;
            let c_up = eval_cand(base_y - step, base_x, best, best_sad, best_cost);
            let c_dn = eval_cand(base_y + step, base_x, best, best_sad, best_cost);
            let c_lt = eval_cand(base_y, base_x - step, best, best_sad, best_cost);
            let c_rt = eval_cand(base_y, base_x + step, best, best_sad, best_cost);
            let diag_y = if c_up <= c_dn { -step } else { step };
            let diag_x = if c_lt <= c_rt { -step } else { step };
            if best.0 != base_y {
                let _ = eval_cand(base_y + diag_y, base_x - step, best, best_sad, best_cost);
                let _ = eval_cand(base_y + diag_y, base_x + step, best, best_sad, best_cost);
            } else if best.1 != base_x {
                let _ = eval_cand(base_y - step, base_x + diag_x, best, best_sad, best_cost);
                let _ = eval_cand(base_y + step, base_x + diag_x, best, best_sad, best_cost);
            } else {
                let _ = eval_cand(base_y + diag_y, base_x + diag_x, best, best_sad, best_cost);
            }
        };
    // 1-pel ring (step of 8 in 1/8-pel units) to recover odd-pel motion skipped by even-pel search.
    search_ring(8, &mut best, &mut best_sad, &mut best_cost);
    if best_sad == 0 {
        return (best, 0);
    }
    // Half-pel ring (step of 4 in 1/8-pel units).
    search_ring(4, &mut best, &mut best_sad, &mut best_cost);
    if best_sad == 0 {
        return (best, exact_sad(best.0, best.1));
    }
    // Quarter-pel ring around the half-pel winner (step of 2 in 1/8-pel units).
    search_ring(2, &mut best, &mut best_sad, &mut best_cost);
    // Compute 1 exact EIGHTTAP_REGULAR SAD for the winning MV so outer R-D gates match the bitstream.
    let final_sad = exact_sad(best.0, best.1);
    (best, final_sad)
}

/// Per-frame `nmv_context` (VP9 spec §6.3.12 / §6.5.2), initialized to the defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NmvContext {
    pub joints: [u8; 3],
    pub sign: [u8; 2],
    pub classes: [[u8; 10]; 2],
    pub class0: [u8; 2],
    pub bits: [[u8; 10]; 2],
    pub class0_fp: [[[u8; 3]; 2]; 2],
    pub fp: [[u8; 3]; 2],
}

impl Default for NmvContext {
    fn default() -> Self {
        Self {
            joints: DEFAULT_MV_JOINT_PROBS,
            sign: DEFAULT_MV_SIGN_PROB,
            classes: DEFAULT_MV_CLASS_PROBS,
            class0: DEFAULT_MV_CLASS0_PROBS,
            bits: DEFAULT_MV_BITS_PROBS,
            class0_fp: DEFAULT_MV_CLASS0_FP_PROBS,
            fp: DEFAULT_MV_FP_PROBS,
        }
    }
}

/// Counts of every MV symbol emitted for one frame (pass 1), per component.
#[derive(Clone, Default, Debug)]
pub struct MvCounts {
    pub joints: [[u32; 2]; 3],
    pub sign: [[u32; 2]; 2],
    pub classes: [[[u32; 2]; 10]; 2],
    pub class0: [[u32; 2]; 2],
    pub bits: [[[u32; 2]; 10]; 2],
    pub class0_fp: [[[[u32; 2]; 3]; 2]; 2],
    pub fp: [[[u32; 2]; 3]; 2],
}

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

#[allow(clippy::too_many_arguments)]
#[inline]
fn sad_block_limit(
    orig: &[u8],
    prev: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    dy: isize,
    dx: isize,
    blk_w: usize,
    blk_h: usize,
    limit: u32,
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
        if sad >= limit {
            return sad;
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
    diamond_search_even_pel_inner(
        orig,
        prev,
        stride,
        frame_w,
        frame_h,
        x0,
        y0,
        blk_w,
        blk_h,
        max_range,
        false,
        (0, 0),
        (0, 0),
        0,
    )
}

/// Speed-tuned even-pel diamond search (early-skip on low `zero_sad`, `max_range <= 16`, steps `[8, 4, 2]`).
#[allow(clippy::too_many_arguments)]
pub fn diamond_search_even_pel_fast(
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
    diamond_search_even_pel_inner(
        orig,
        prev,
        stride,
        frame_w,
        frame_h,
        x0,
        y0,
        blk_w,
        blk_h,
        max_range,
        true,
        (0, 0),
        (0, 0),
        0,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn diamond_search_even_pel_seeded(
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
    fast: bool,
    seed_px: (isize, isize),
    nearest_mv_e8: (i32, i32),
    lambda_sad: u32,
) -> ((isize, isize), u32, u32) {
    diamond_search_even_pel_inner(
        orig,
        prev,
        stride,
        frame_w,
        frame_h,
        x0,
        y0,
        blk_w,
        blk_h,
        max_range,
        fast,
        seed_px,
        nearest_mv_e8,
        lambda_sad,
    )
}

#[allow(clippy::too_many_arguments)]
fn diamond_search_even_pel_inner(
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
    fast: bool,
    seed_px: (isize, isize),
    nearest_mv_e8: (i32, i32),
    lambda_sad: u32,
) -> ((isize, isize), u32, u32) {
    let mv_pen = |dy: isize, dx: isize| -> u32 {
        if lambda_sad == 0 {
            0
        } else if dy == 0 && dx == 0 {
            lambda_sad
        } else {
            let bits = 3 + est_mv_diff_bits(
                (dy * 8) as i32 - nearest_mv_e8.0,
                (dx * 8) as i32 - nearest_mv_e8.1,
            );
            lambda_sad.saturating_mul(bits)
        }
    };
    let zero_sad = sad_block(orig, prev, stride, x0, y0, 0, 0, blk_w, blk_h);
    if zero_sad == 0 || (fast && zero_sad < (blk_w * blk_h * 2) as u32) {
        return ((0, 0), zero_sad, zero_sad);
    }
    let max_range = if fast { max_range.min(16) } else { max_range };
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
    let mut best_cost = zero_sad.saturating_add(mv_pen(0, 0));
    // Try spatial MV predictor (rounded to even pixel, clamped to search bounds) as starting seed.
    let sdy = (seed_px.0 & !1).clamp(min_dy, max_dy);
    let sdx = (seed_px.1 & !1).clamp(min_dx, max_dx);
    if sdy != 0 || sdx != 0 {
        let pen = mv_pen(sdy, sdx);
        if pen < best_cost {
            let limit = best_cost - pen;
            let s = sad_block_limit(orig, prev, stride, x0, y0, sdy, sdx, blk_w, blk_h, limit);
            if s < limit {
                best_cost = s + pen;
                best_sad = s;
                best_dy = sdy;
                best_dx = sdx;
                if s == 0 && pen == 0 {
                    return ((best_dy, best_dx), 0, zero_sad);
                }
            }
        }
    }
    let steps: &[isize] = if fast { &[8, 4, 2] } else { &[16, 8, 4, 2] };

    for &step in steps {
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
                let pen = mv_pen(ny, nx);
                if pen >= best_cost {
                    continue;
                }
                let limit = best_cost - pen;
                let s = sad_block_limit(orig, prev, stride, x0, y0, ny, nx, blk_w, blk_h, limit);
                if s < limit {
                    best_cost = s + pen;
                    best_sad = s;
                    best_dy = ny;
                    best_dx = nx;
                    improved = true;
                    if s == 0 && pen == 0 {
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
/// `ctx`/`counts` allow adapted per-frame probabilities and pass-1 counting.
#[inline]
pub fn write_mv_component_ctx(
    enc: &mut BoolEncoder,
    val_eighth: i32,
    comp: usize,
    ctx: &NmvContext,
    mut counts: Option<&mut MvCounts>,
) {
    debug_assert!(val_eighth != 0);
    let sign = val_eighth < 0;
    enc.write_bool(ctx.sign[comp], sign);
    let mag = val_eighth.unsigned_abs();
    let d = mag - 1;
    let z = d >> 3;
    let fr = ((d >> 1) & 3) as usize;
    let (class, offset) = mv_class_and_offset(z);

    // vp9_mv_class_tree (balanced binary tree from libvpx vp9_entropymv.c):
    let class_probs = &ctx.classes[comp];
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

    if let Some(c) = counts.as_deref_mut() {
        let bit = usize::from(sign);
        c.sign[comp][bit] += 1;
        for &(node, b) in path {
            c.classes[comp][node][usize::from(b)] += 1;
        }
    }

    if class == 0 {
        // libvpx: the class0 bit indicates z == 1 (magnitude in 9..16 eighths),
        // not offset >= 8 (offset is z itself for class 0).
        let class0 = (offset != 0) as usize;
        enc.write_bool(ctx.class0[comp], class0 != 0);
        // Fractional part via vp9_mv_fp_tree {-0, 2, -1, 4, -2, -3}, read by
        // libvpx as: i = tree[i + bit]; paths: fr=0 -> (0); fr=1 -> (1,0);
        // fr=2 -> (1,1,0); fr=3 -> (1,1,1), with probs[0], probs[1], probs[2].
        let fp_probs = &ctx.class0_fp[comp][class0];
        enc.write_bool(fp_probs[0], fr != 0);
        if fr != 0 {
            enc.write_bool(fp_probs[1], fr >= 2);
            if fr >= 2 {
                enc.write_bool(fp_probs[2], fr == 3);
            }
        }
        // allow_high_precision_mv = false: the hp bit is NOT coded (decoder
        // defaults hp = 1, i.e. only even 1/8-pel values are representable).
        debug_assert!(
            val_eighth & 1 == 0,
            "quarter-pel MV must be even in 1/8-pel units"
        );
        if let Some(c) = counts {
            c.class0[comp][class0] += 1;
            let limit = fr.min(2);
            for (k, slot) in c.class0_fp[comp][class0]
                .iter_mut()
                .enumerate()
                .take(limit + 1)
            {
                let b = usize::from(k < fr);
                slot[b] += 1;
            }
        }
    } else {
        // class bits LSB-first (VP9 spec §6.5.2)
        let bits_probs = &ctx.bits[comp];
        for (i, &p) in bits_probs.iter().enumerate().take(class) {
            enc.write_bool(p, ((offset >> i) & 1) != 0);
        }
        let fp_probs = &ctx.fp[comp];
        enc.write_bool(fp_probs[0], fr != 0);
        if fr != 0 {
            enc.write_bool(fp_probs[1], fr >= 2);
            if fr >= 2 {
                enc.write_bool(fp_probs[2], fr == 3);
            }
        }
        debug_assert!(val_eighth & 1 == 0);
        if let Some(c) = counts {
            for i in 0..class {
                c.bits[comp][i][usize::from((offset >> i) & 1 != 0)] += 1;
            }
            let limit = fr.min(2);
            for (k, slot) in c.fp[comp].iter_mut().enumerate().take(limit + 1) {
                let b = usize::from(k < fr);
                slot[b] += 1;
            }
        }
    }
}

/// Encodes a VP9 MV diff `(dv_row, dv_col)` in 1/8-pel units
/// (`allow_high_precision_mv = false`), with the frame's `nmv_context` and optional counts.
#[inline]
pub fn write_mv_ctx(
    enc: &mut BoolEncoder,
    dv_row_eighth: i32,
    dv_col_eighth: i32,
    ctx: &NmvContext,
    mut counts: Option<&mut MvCounts>,
) {
    // vp9_mv_joint_tree: ZERO -> 0, HNZVZ (row==0,col!=0) -> 1, HZVNZ (row!=0,col==0) -> 2, HNZVNZ -> 3
    let joint = match (dv_row_eighth != 0, dv_col_eighth != 0) {
        (false, false) => 0usize,
        (false, true) => 1usize,
        (true, false) => 2usize,
        (true, true) => 3usize,
    };
    for &p in &ctx.joints[..joint] {
        enc.write_bool(p, true);
    }
    if joint < 3 {
        enc.write_bool(ctx.joints[joint], false);
    }
    if let Some(c) = counts.as_deref_mut() {
        let limit = joint.min(2);
        for (k, slot) in c.joints.iter_mut().enumerate().take(limit + 1) {
            let b = usize::from(k < joint);
            slot[b] += 1;
        }
    }
    if dv_row_eighth != 0 {
        write_mv_component_ctx(enc, dv_row_eighth, 0, ctx, counts.as_deref_mut());
    }
    if dv_col_eighth != 0 {
        write_mv_component_ctx(enc, dv_col_eighth, 1, ctx, counts);
    }
}

/// Encodes a VP9 MV diff with default probabilities and no counting.
#[inline]
pub fn write_mv(enc: &mut BoolEncoder, dv_row_eighth: i32, dv_col_eighth: i32) {
    write_mv_ctx(
        enc,
        dv_row_eighth,
        dv_col_eighth,
        &NmvContext::default(),
        None,
    );
}
