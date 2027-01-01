//! VP9 in-loop deblocking filter (VP9 Bitstream Spec §8.8.1).
//!
//! Pure safe Rust implementation of `filter_mask`, `hev_mask`, `flat_mask4`,
//! `filter4`, `filter8`, and `filter16`, matching `libvpx` / FFmpeg native `vp9`
//! bit-for-bit with zero drift.

/// Default VP9 reference-frame loop filter deltas (`[INTRA, LAST, GOLDEN, ALTREF]`).
pub const DEFAULT_REF_DELTAS: [i8; 4] = [1, 0, -1, -1];

/// Default VP9 mode loop filter deltas (`[ZEROMV, non-ZEROMV]`).
pub const DEFAULT_MODE_DELTAS: [i8; 2] = [0, 0];

/// Per-frame loop filter sharpness and optional `ref_deltas`/`mode_deltas` tuning.
///
/// Matches VP9 §6.2.8 / `libvpx` `vp9_loop_filter_frame_init`.
/// `ref_deltas` indexes `[INTRA_FRAME, LAST_FRAME, GOLDEN_FRAME, ALTREF_FRAME]`;
/// `mode_deltas` indexes `[ZEROMV, NEARESTMV/NEARMV/NEWMV]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LoopFilterTuning {
    pub sharpness: u8,
    pub delta_enabled: bool,
    pub ref_deltas: [Option<i8>; 4],
    pub mode_deltas: [Option<i8>; 2],
}

impl LoopFilterTuning {
    /// Returns `true` if any ref or mode delta update needs to be written to the header.
    #[inline]
    #[must_use]
    pub fn has_delta_update(self) -> bool {
        self.delta_enabled
            && (self.ref_deltas.iter().any(Option::is_some)
                || self.mode_deltas.iter().any(Option::is_some))
    }

    /// Computes the effective clamped `0..=63` loop filter level for a block.
    ///
    /// `ref_idx`: `0 = INTRA`, `1 = LAST`, `2 = GOLDEN`, `3 = ALTREF`.
    /// `is_zero_mv`: `true` for `ZEROMV` (mode delta slot 0), `false` otherwise (slot 1).
    #[inline]
    #[must_use]
    pub fn effective_level(self, base_level: u8, ref_idx: usize, is_zero_mv: bool) -> u8 {
        let base = i16::from(base_level.min(63));
        if !self.delta_enabled {
            return base as u8;
        }
        let r = ref_idx.min(3);
        let r_delta = i16::from(self.ref_deltas[r].unwrap_or(DEFAULT_REF_DELTAS[r]));
        let m_delta = if r == 0 {
            0
        } else {
            let m = usize::from(!is_zero_mv);
            i16::from(self.mode_deltas[m].unwrap_or(DEFAULT_MODE_DELTAS[m]))
        };
        let scale = 1i16 << (base >> 5);
        (base + (r_delta + m_delta) * scale).clamp(0, 63) as u8
    }
}

/// Per-frame loop filter thresholds derived from `(level, sharpness)`.
#[derive(Debug, Clone, Copy)]
pub struct LoopFilterThresh {
    pub mblim: i16,
    pub lim: i16,
    pub hev_thr: i16,
}

impl LoopFilterThresh {
    /// Computes thresholds for `level` in `1..=63` and `sharpness` in `0..=7`.
    #[inline]
    pub fn new(level: u8, sharpness: u8) -> Self {
        let lvl = i16::from(level.min(63));
        let sharp = i16::from(sharpness.min(7));
        let shift = i16::from(sharp > 4) + i16::from(sharp > 0);
        let mut block_inside_limit = lvl >> shift;
        if sharp > 0 && block_inside_limit > 9 - sharp {
            block_inside_limit = 9 - sharp;
        }
        if block_inside_limit < 1 {
            block_inside_limit = 1;
        }
        let lim = block_inside_limit;
        let mblim = 2 * (lvl + 2) + block_inside_limit;
        // libvpx: hev_thr = level >> 4 for every level 0..=63.
        let hev_thr = i16::from(level.min(63) >> 4);
        Self {
            mblim,
            lim,
            hev_thr,
        }
    }
}

#[inline]
fn signed_char(v: i16) -> i16 {
    v.clamp(-128, 127)
}

#[inline]
fn clamp_u8(v: i16) -> u8 {
    v.clamp(0, 255) as u8
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn filter_mask(
    lim: i16,
    mblim: i16,
    p3: i16,
    p2: i16,
    p1: i16,
    p0: i16,
    q0: i16,
    q1: i16,
    q2: i16,
    q3: i16,
) -> bool {
    (p3 - p2).abs() <= lim
        && (p2 - p1).abs() <= lim
        && (p1 - p0).abs() <= lim
        && (q3 - q2).abs() <= lim
        && (q2 - q1).abs() <= lim
        && (q1 - q0).abs() <= lim
        && (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) <= mblim
}

#[inline]
fn hev_mask(hev_thr: i16, p1: i16, p0: i16, q0: i16, q1: i16) -> bool {
    (p1 - p0).abs() > hev_thr || (q1 - q0).abs() > hev_thr
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn flat_mask4(
    thresh: i16,
    p3: i16,
    p2: i16,
    p1: i16,
    p0: i16,
    q0: i16,
    q1: i16,
    q2: i16,
    q3: i16,
) -> bool {
    (p1 - p0).abs() <= thresh
        && (q1 - q0).abs() <= thresh
        && (p2 - p0).abs() <= thresh
        && (q2 - q0).abs() <= thresh
        && (p3 - p0).abs() <= thresh
        && (q3 - q0).abs() <= thresh
}

#[inline]
fn filter4_line(hev: bool, p1: &mut u8, p0: &mut u8, q0: &mut u8, q1: &mut u8) {
    let ps1 = i16::from(*p1) - 128;
    let ps0 = i16::from(*p0) - 128;
    let qs0 = i16::from(*q0) - 128;
    let qs1 = i16::from(*q1) - 128;

    let mut filter = if hev { signed_char(ps1 - qs1) } else { 0 };
    filter = signed_char(filter + 3 * (qs0 - ps0));

    let filter1 = signed_char(filter + 4) >> 3;
    let filter2 = signed_char(filter + 3) >> 3;

    *q0 = clamp_u8(qs0 - filter1 + 128);
    *p0 = clamp_u8(ps0 + filter2 + 128);

    if !hev {
        let outer = (filter1 + 1) >> 1;
        *q1 = clamp_u8(qs1 - outer + 128);
        *p1 = clamp_u8(ps1 + outer + 128);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn filter8_line_checked(
    hev_thr: i16,
    p3: u8,
    p2: &mut u8,
    p1: &mut u8,
    p0: &mut u8,
    q0: &mut u8,
    q1: &mut u8,
    q2: &mut u8,
    q3: u8,
) {
    let ip3 = i16::from(p3);
    let ip2 = i16::from(*p2);
    let ip1 = i16::from(*p1);
    let ip0 = i16::from(*p0);
    let iq0 = i16::from(*q0);
    let iq1 = i16::from(*q1);
    let iq2 = i16::from(*q2);
    let iq3 = i16::from(q3);

    let hev = hev_mask(hev_thr, ip1, ip0, iq0, iq1);
    let flat = flat_mask4(1, ip3, ip2, ip1, ip0, iq0, iq1, iq2, iq3);
    // libvpx filter8: the 7-tap path depends only on flat (and mask); hev
    // matters only inside filter4.
    if !flat {
        filter4_line(hev, p1, p0, q0, q1);
    } else {
        let op2 = (ip3 + ip3 + ip3 + 2 * ip2 + ip1 + ip0 + iq0 + 4) >> 3;
        let op1 = (ip3 + ip3 + ip2 + 2 * ip1 + ip0 + iq0 + iq1 + 4) >> 3;
        let op0 = (ip3 + ip2 + ip1 + 2 * ip0 + iq0 + iq1 + iq2 + 4) >> 3;
        let oq0 = (ip2 + ip1 + ip0 + 2 * iq0 + iq1 + iq2 + iq3 + 4) >> 3;
        let oq1 = (ip1 + ip0 + iq0 + 2 * iq1 + iq2 + iq3 + iq3 + 4) >> 3;
        let oq2 = (ip0 + iq0 + iq1 + 2 * iq2 + iq3 + iq3 + iq3 + 4) >> 3;
        *p2 = op2 as u8;
        *p1 = op1 as u8;
        *p0 = op0 as u8;
        *q0 = oq0 as u8;
        *q1 = oq1 as u8;
        *q2 = oq2 as u8;
    }
}

#[allow(dead_code, clippy::too_many_arguments)]
#[inline]
fn filter16_line(
    th: LoopFilterThresh,
    p: &mut [u8; 8], // p[0]=p7 .. p[7]=p0
    q: &mut [u8; 8], // q[0]=q0 .. q[7]=q7
) {
    let ip3 = i16::from(p[4]);
    let ip2 = i16::from(p[5]);
    let ip1 = i16::from(p[6]);
    let ip0 = i16::from(p[7]);
    let iq0 = i16::from(q[0]);
    let iq1 = i16::from(q[1]);
    let iq2 = i16::from(q[2]);
    let iq3 = i16::from(q[3]);

    if !filter_mask(th.lim, th.mblim, ip3, ip2, ip1, ip0, iq0, iq1, iq2, iq3) {
        return;
    }

    let hev = hev_mask(th.hev_thr, ip1, ip0, iq0, iq1);
    let flat = flat_mask4(1, ip3, ip2, ip1, ip0, iq0, iq1, iq2, iq3);
    if !flat {
        let mut bp1 = p[6];
        let mut bp0 = p[7];
        let mut bq0 = q[0];
        let mut bq1 = q[1];
        filter4_line(hev, &mut bp1, &mut bp0, &mut bq0, &mut bq1);
        p[6] = bp1;
        p[7] = bp0;
        q[0] = bq0;
        q[1] = bq1;
        return;
    }

    // libvpx filter16: the 15-tap path depends only on flat2 and flat; hev
    // matters only inside the narrower filters.
    let flat2 = (i16::from(p[0]) - ip0).abs() <= 1
        && (i16::from(p[1]) - ip0).abs() <= 1
        && (i16::from(p[2]) - ip0).abs() <= 1
        && (i16::from(p[3]) - ip0).abs() <= 1
        && (i16::from(q[4]) - iq0).abs() <= 1
        && (i16::from(q[5]) - iq0).abs() <= 1
        && (i16::from(q[6]) - iq0).abs() <= 1
        && (i16::from(q[7]) - iq0).abs() <= 1;

    if !flat2 {
        let op2 = (ip3 + ip3 + ip3 + 2 * ip2 + ip1 + ip0 + iq0 + 4) >> 3;
        let op1 = (ip3 + ip3 + ip2 + 2 * ip1 + ip0 + iq0 + iq1 + 4) >> 3;
        let op0 = (ip3 + ip2 + ip1 + 2 * ip0 + iq0 + iq1 + iq2 + 4) >> 3;
        let oq0 = (ip2 + ip1 + ip0 + 2 * iq0 + iq1 + iq2 + iq3 + 4) >> 3;
        let oq1 = (ip1 + ip0 + iq0 + 2 * iq1 + iq2 + iq3 + iq3 + 4) >> 3;
        let oq2 = (ip0 + iq0 + iq1 + 2 * iq2 + iq3 + iq3 + iq3 + 4) >> 3;
        p[5] = op2 as u8;
        p[6] = op1 as u8;
        p[7] = op0 as u8;
        q[0] = oq0 as u8;
        q[1] = oq1 as u8;
        q[2] = oq2 as u8;
        return;
    }

    let mut op = [0u8; 7];
    let mut oq = [0u8; 7];
    let ip: [i16; 8] = core::array::from_fn(|i| i16::from(p[i]));
    let iq: [i16; 8] = core::array::from_fn(|i| i16::from(q[i]));
    // 15-tap symmetric low-pass filter (VP9 §8.8.1 / libvpx high_bitdepth_filter16_tap)
    let p7 = ip[0];
    let q7 = iq[7];
    op[0] = ((p7 * 7 + ip[1] * 2 + ip[2] + ip[3] + ip[4] + ip[5] + ip[6] + ip[7] + iq[0] + 8) >> 4)
        as u8;
    op[1] =
        ((p7 * 6 + ip[1] + ip[2] * 2 + ip[3] + ip[4] + ip[5] + ip[6] + ip[7] + iq[0] + iq[1] + 8)
            >> 4) as u8;
    op[2] = ((p7 * 5
        + ip[1]
        + ip[2]
        + ip[3] * 2
        + ip[4]
        + ip[5]
        + ip[6]
        + ip[7]
        + iq[0]
        + iq[1]
        + iq[2]
        + 8)
        >> 4) as u8;
    op[3] = ((p7 * 4
        + ip[1]
        + ip[2]
        + ip[3]
        + ip[4] * 2
        + ip[5]
        + ip[6]
        + ip[7]
        + iq[0]
        + iq[1]
        + iq[2]
        + iq[3]
        + 8)
        >> 4) as u8;
    op[4] = ((p7 * 3
        + ip[1]
        + ip[2]
        + ip[3]
        + ip[4]
        + ip[5] * 2
        + ip[6]
        + ip[7]
        + iq[0]
        + iq[1]
        + iq[2]
        + iq[3]
        + iq[4]
        + 8)
        >> 4) as u8;
    op[5] = ((p7 * 2
        + ip[1]
        + ip[2]
        + ip[3]
        + ip[4]
        + ip[5]
        + ip[6] * 2
        + ip[7]
        + iq[0]
        + iq[1]
        + iq[2]
        + iq[3]
        + iq[4]
        + iq[5]
        + 8)
        >> 4) as u8;
    op[6] = ((p7
        + ip[1]
        + ip[2]
        + ip[3]
        + ip[4]
        + ip[5]
        + ip[6]
        + ip[7] * 2
        + iq[0]
        + iq[1]
        + iq[2]
        + iq[3]
        + iq[4]
        + iq[5]
        + iq[6]
        + 8)
        >> 4) as u8;
    oq[0] = ((ip[1]
        + ip[2]
        + ip[3]
        + ip[4]
        + ip[5]
        + ip[6]
        + ip[7]
        + iq[0] * 2
        + iq[1]
        + iq[2]
        + iq[3]
        + iq[4]
        + iq[5]
        + iq[6]
        + q7
        + 8)
        >> 4) as u8;
    oq[1] = ((ip[2]
        + ip[3]
        + ip[4]
        + ip[5]
        + ip[6]
        + ip[7]
        + iq[0]
        + iq[1] * 2
        + iq[2]
        + iq[3]
        + iq[4]
        + iq[5]
        + iq[6]
        + q7 * 2
        + 8)
        >> 4) as u8;
    oq[2] = ((ip[3]
        + ip[4]
        + ip[5]
        + ip[6]
        + ip[7]
        + iq[0]
        + iq[1]
        + iq[2] * 2
        + iq[3]
        + iq[4]
        + iq[5]
        + iq[6]
        + q7 * 3
        + 8)
        >> 4) as u8;
    oq[3] = ((ip[4]
        + ip[5]
        + ip[6]
        + ip[7]
        + iq[0]
        + iq[1]
        + iq[2]
        + iq[3] * 2
        + iq[4]
        + iq[5]
        + iq[6]
        + q7 * 4
        + 8)
        >> 4) as u8;
    oq[4] = ((ip[5]
        + ip[6]
        + ip[7]
        + iq[0]
        + iq[1]
        + iq[2]
        + iq[3]
        + iq[4] * 2
        + iq[5]
        + iq[6]
        + q7 * 5
        + 8)
        >> 4) as u8;
    oq[5] =
        ((ip[6] + ip[7] + iq[0] + iq[1] + iq[2] + iq[3] + iq[4] + iq[5] * 2 + iq[6] + q7 * 6 + 8)
            >> 4) as u8;
    oq[6] = ((ip[7] + iq[0] + iq[1] + iq[2] + iq[3] + iq[4] + iq[5] + iq[6] * 2 + q7 * 7 + 8) >> 4)
        as u8;
    p[1..8].copy_from_slice(&op);
    q[0..7].copy_from_slice(&oq);
}

#[inline]
fn filter_vert_4(plane: &mut [u8], stride: usize, x: usize, y: usize, th: LoopFilterThresh) {
    let off = y * stride + x;

    let p3 = i16::from(plane[off - 4]);
    let p2 = i16::from(plane[off - 3]);
    let p1 = i16::from(plane[off - 2]);
    let p0 = i16::from(plane[off - 1]);
    let q0 = i16::from(plane[off]);
    let q1 = i16::from(plane[off + 1]);
    let q2 = i16::from(plane[off + 2]);
    let q3 = i16::from(plane[off + 3]);
    if !filter_mask(th.lim, th.mblim, p3, p2, p1, p0, q0, q1, q2, q3) {
        return;
    }
    let hev = hev_mask(th.hev_thr, p1, p0, q0, q1);
    let mut bp1 = plane[off - 2];
    let mut bp0 = plane[off - 1];
    let mut bq0 = plane[off];
    let mut bq1 = plane[off + 1];
    filter4_line(hev, &mut bp1, &mut bp0, &mut bq0, &mut bq1);
    plane[off - 2] = bp1;
    plane[off - 1] = bp0;
    plane[off] = bq0;
    plane[off + 1] = bq1;
}

#[inline]
fn filter_horiz_4(plane: &mut [u8], stride: usize, x: usize, y: usize, th: LoopFilterThresh) {
    let off = y * stride + x;
    let p3 = i16::from(plane[off - 4 * stride]);
    let p2 = i16::from(plane[off - 3 * stride]);
    let p1 = i16::from(plane[off - 2 * stride]);
    let p0 = i16::from(plane[off - stride]);
    let q0 = i16::from(plane[off]);
    let q1 = i16::from(plane[off + stride]);
    let q2 = i16::from(plane[off + 2 * stride]);
    let q3 = i16::from(plane[off + 3 * stride]);
    if !filter_mask(th.lim, th.mblim, p3, p2, p1, p0, q0, q1, q2, q3) {
        return;
    }
    let hev = hev_mask(th.hev_thr, p1, p0, q0, q1);
    let mut bp1 = plane[off - 2 * stride];
    let mut bp0 = plane[off - stride];
    let mut bq0 = plane[off];
    let mut bq1 = plane[off + stride];
    filter4_line(hev, &mut bp1, &mut bp0, &mut bq0, &mut bq1);
    plane[off - 2 * stride] = bp1;
    plane[off - stride] = bp0;
    plane[off] = bq0;
    plane[off + stride] = bq1;
}

#[inline]
fn filter_vert_8(plane: &mut [u8], stride: usize, x: usize, y: usize, th: LoopFilterThresh) {
    let lim = th.lim as u8;
    let mblim = th.mblim as u16;
    let off = y * stride + x;
    let s = &mut plane[off - 4..off + 4];
    let p3 = s[0];
    let p2 = s[1];
    let p1 = s[2];
    let p0 = s[3];
    let q0 = s[4];
    let q1 = s[5];
    let q2 = s[6];
    let q3 = s[7];
    let ok = p3.abs_diff(p2) <= lim
        && p2.abs_diff(p1) <= lim
        && p1.abs_diff(p0) <= lim
        && q3.abs_diff(q2) <= lim
        && q2.abs_diff(q1) <= lim
        && q1.abs_diff(q0) <= lim
        && u16::from(p0.abs_diff(q0)) * 2 + u16::from(p1.abs_diff(q1) >> 1) <= mblim;
    if ok {
        let mut mp2 = p2;
        let mut mp1 = p1;
        let mut mp0 = p0;
        let mut mq0 = q0;
        let mut mq1 = q1;
        let mut mq2 = q2;
        filter8_line_checked(
            th.hev_thr, p3, &mut mp2, &mut mp1, &mut mp0, &mut mq0, &mut mq1, &mut mq2, q3,
        );
        s[1] = mp2;
        s[2] = mp1;
        s[3] = mp0;
        s[4] = mq0;
        s[5] = mq1;
        s[6] = mq2;
    }
}

#[inline]
fn filter_horiz_8(plane: &mut [u8], stride: usize, x: usize, y: usize, th: LoopFilterThresh) {
    let lim = th.lim as u8;
    let mblim = th.mblim as u16;
    let off = y * stride + x;
    let s2 = stride * 2;
    let s3 = stride * 3;
    let s4 = stride * 4;
    let p3 = plane[off - s4];
    let p2 = plane[off - s3];
    let p1 = plane[off - s2];
    let p0 = plane[off - stride];
    let q0 = plane[off];
    let q1 = plane[off + stride];
    let q2 = plane[off + s2];
    let q3 = plane[off + s3];
    let ok = p3.abs_diff(p2) <= lim
        && p2.abs_diff(p1) <= lim
        && p1.abs_diff(p0) <= lim
        && q3.abs_diff(q2) <= lim
        && q2.abs_diff(q1) <= lim
        && q1.abs_diff(q0) <= lim
        && u16::from(p0.abs_diff(q0)) * 2 + u16::from(p1.abs_diff(q1) >> 1) <= mblim;
    if ok {
        let mut mp2 = p2;
        let mut mp1 = p1;
        let mut mp0 = p0;
        let mut mq0 = q0;
        let mut mq1 = q1;
        let mut mq2 = q2;
        filter8_line_checked(
            th.hev_thr, p3, &mut mp2, &mut mp1, &mut mp0, &mut mq0, &mut mq1, &mut mq2, q3,
        );
        plane[off - s3] = mp2;
        plane[off - s2] = mp1;
        plane[off - stride] = mp0;
        plane[off] = mq0;
        plane[off + stride] = mq1;
        plane[off + s2] = mq2;
    }
}

#[cfg(feature = "simd")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn filter8_simd_block(
    p3: std::simd::i16x8,
    p2: std::simd::i16x8,
    p1: std::simd::i16x8,
    p0: std::simd::i16x8,
    q0: std::simd::i16x8,
    q1: std::simd::i16x8,
    q2: std::simd::i16x8,
    q3: std::simd::i16x8,
    th: LoopFilterThresh,
) -> Option<[std::simd::u8x8; 6]> {
    use std::simd::cmp::{SimdOrd, SimdPartialOrd};
    use std::simd::num::SimdInt;
    use std::simd::{i16x8, Select};
    let lim = i16x8::splat(th.lim);
    let mblim = i16x8::splat(th.mblim);
    let hev_thr = i16x8::splat(th.hev_thr);
    let one = i16x8::splat(1);
    let two = i16x8::splat(2);
    let three = i16x8::splat(3);
    let four = i16x8::splat(4);
    let zero = i16x8::splat(0);
    let neg128 = i16x8::splat(-128);
    let pos127 = i16x8::splat(127);
    let max255 = i16x8::splat(255);

    let max_d = (p3 - p2)
        .abs()
        .simd_max((p2 - p1).abs())
        .simd_max((p1 - p0).abs())
        .simd_max((q3 - q2).abs())
        .simd_max((q2 - q1).abs())
        .simd_max((q1 - q0).abs());
    let mb = ((p0 - q0).abs() << one) + ((p1 - q1).abs() >> one);
    let mask = max_d.simd_le(lim) & mb.simd_le(mblim);
    if !mask.any() {
        return None;
    }

    let hev = (p1 - p0).abs().simd_gt(hev_thr) | (q1 - q0).abs().simd_gt(hev_thr);
    let flat = (p1 - p0)
        .abs()
        .simd_max((q1 - q0).abs())
        .simd_max((p2 - p0).abs())
        .simd_max((q2 - q0).abs())
        .simd_max((p3 - p0).abs())
        .simd_max((q3 - q0).abs())
        .simd_le(one);

    // 4-tap filter4 (for !flat lanes)
    let f_hev = (p1 - q1).simd_clamp(neg128, pos127);
    let f_base = hev.select(f_hev, zero);
    let f = (f_base + three * (q0 - p0)).simd_clamp(neg128, pos127);
    let f1 = (f + four).simd_clamp(neg128, pos127) >> three;
    let f2 = (f + three).simd_clamp(neg128, pos127) >> three;
    let f4_q0 = (q0 - f1).simd_clamp(zero, max255);
    let f4_p0 = (p0 + f2).simd_clamp(zero, max255);
    let outer = (f1 + one) >> one;
    let f4_q1 = hev.select(q1, (q1 - outer).simd_clamp(zero, max255));
    let f4_p1 = hev.select(p1, (p1 + outer).simd_clamp(zero, max255));

    // 7-tap filter8 (for flat lanes)
    let f8_p2 = (p3 * three + p2 * two + p1 + p0 + q0 + four) >> three;
    let f8_p1 = (p3 * two + p2 + p1 * two + p0 + q0 + q1 + four) >> three;
    let f8_p0 = (p3 + p2 + p1 + p0 * two + q0 + q1 + q2 + four) >> three;
    let f8_q0 = (p2 + p1 + p0 + q0 * two + q1 + q2 + q3 + four) >> three;
    let f8_q1 = (p1 + p0 + q0 + q1 * two + q2 + q3 * two + four) >> three;
    let f8_q2 = (p0 + q0 + q1 + q2 * two + q3 * three + four) >> three;

    let op2 = (mask & flat).select(f8_p2, p2).cast::<u8>();
    let op1 = mask.select(flat.select(f8_p1, f4_p1), p1).cast::<u8>();
    let op0 = mask.select(flat.select(f8_p0, f4_p0), p0).cast::<u8>();
    let oq0 = mask.select(flat.select(f8_q0, f4_q0), q0).cast::<u8>();
    let oq1 = mask.select(flat.select(f8_q1, f4_q1), q1).cast::<u8>();
    let oq2 = (mask & flat).select(f8_q2, q2).cast::<u8>();
    Some([op2, op1, op0, oq0, oq1, oq2])
}

#[inline]
fn filter_vert_8_x8(plane: &mut [u8], stride: usize, x: usize, y: usize, th: LoopFilterThresh) {
    let lim = th.lim as u8;
    let mblim = th.mblim as u16;
    let mut off = y * stride + x;
    for _ in 0..8 {
        let s = &mut plane[off - 4..off + 4];
        let p3 = s[0];
        let p2 = s[1];
        let p1 = s[2];
        let p0 = s[3];
        let q0 = s[4];
        let q1 = s[5];
        let q2 = s[6];
        let q3 = s[7];
        let ok = p3.abs_diff(p2) <= lim
            && p2.abs_diff(p1) <= lim
            && p1.abs_diff(p0) <= lim
            && q3.abs_diff(q2) <= lim
            && q2.abs_diff(q1) <= lim
            && q1.abs_diff(q0) <= lim
            && u16::from(p0.abs_diff(q0)) * 2 + u16::from(p1.abs_diff(q1) >> 1) <= mblim;
        if ok {
            let mut mp2 = p2;
            let mut mp1 = p1;
            let mut mp0 = p0;
            let mut mq0 = q0;
            let mut mq1 = q1;
            let mut mq2 = q2;
            filter8_line_checked(
                th.hev_thr, p3, &mut mp2, &mut mp1, &mut mp0, &mut mq0, &mut mq1, &mut mq2, q3,
            );
            s[1] = mp2;
            s[2] = mp1;
            s[3] = mp0;
            s[4] = mq0;
            s[5] = mq1;
            s[6] = mq2;
        }
        off += stride;
    }
}

#[cfg(feature = "simd")]
#[inline]
fn filter_horiz_8_x8(plane: &mut [u8], stride: usize, x: usize, y: usize, th: LoopFilterThresh) {
    use std::simd::num::SimdUint;
    use std::simd::u8x8;
    let base = (y - 4) * stride + x;
    let p3 = u8x8::from_slice(&plane[base..base + 8]).cast::<i16>();
    let p2 = u8x8::from_slice(&plane[base + stride..base + stride + 8]).cast::<i16>();
    let p1 = u8x8::from_slice(&plane[base + stride * 2..base + stride * 2 + 8]).cast::<i16>();
    let p0 = u8x8::from_slice(&plane[base + stride * 3..base + stride * 3 + 8]).cast::<i16>();
    let q0 = u8x8::from_slice(&plane[base + stride * 4..base + stride * 4 + 8]).cast::<i16>();
    let q1 = u8x8::from_slice(&plane[base + stride * 5..base + stride * 5 + 8]).cast::<i16>();
    let q2 = u8x8::from_slice(&plane[base + stride * 6..base + stride * 6 + 8]).cast::<i16>();
    let q3 = u8x8::from_slice(&plane[base + stride * 7..base + stride * 7 + 8]).cast::<i16>();
    let Some([op2, op1, op0, oq0, oq1, oq2]) =
        filter8_simd_block(p3, p2, p1, p0, q0, q1, q2, q3, th)
    else {
        return;
    };
    plane[base + stride..base + stride + 8].copy_from_slice(&op2.to_array());
    plane[base + stride * 2..base + stride * 2 + 8].copy_from_slice(&op1.to_array());
    plane[base + stride * 3..base + stride * 3 + 8].copy_from_slice(&op0.to_array());
    plane[base + stride * 4..base + stride * 4 + 8].copy_from_slice(&oq0.to_array());
    plane[base + stride * 5..base + stride * 5 + 8].copy_from_slice(&oq1.to_array());
    plane[base + stride * 6..base + stride * 6 + 8].copy_from_slice(&oq2.to_array());
}

#[cfg(not(feature = "simd"))]
#[inline]
fn filter_horiz_8_x8(plane: &mut [u8], stride: usize, x: usize, y: usize, th: LoopFilterThresh) {
    let lim = th.lim as u8;
    let mblim = th.mblim as u16;
    let base = (y - 4) * stride + x;
    let mut p3 = [0u8; 8];
    let mut p2 = [0u8; 8];
    let mut p1 = [0u8; 8];
    let mut p0 = [0u8; 8];
    let mut q0 = [0u8; 8];
    let mut q1 = [0u8; 8];
    let mut q2 = [0u8; 8];
    let mut q3 = [0u8; 8];
    p3.copy_from_slice(&plane[base..base + 8]);
    p2.copy_from_slice(&plane[base + stride..base + stride + 8]);
    p1.copy_from_slice(&plane[base + stride * 2..base + stride * 2 + 8]);
    p0.copy_from_slice(&plane[base + stride * 3..base + stride * 3 + 8]);
    q0.copy_from_slice(&plane[base + stride * 4..base + stride * 4 + 8]);
    q1.copy_from_slice(&plane[base + stride * 5..base + stride * 5 + 8]);
    q2.copy_from_slice(&plane[base + stride * 6..base + stride * 6 + 8]);
    q3.copy_from_slice(&plane[base + stride * 7..base + stride * 7 + 8]);

    let mut mask = 0u8;
    for i in 0..8 {
        let d_p32 = p3[i].abs_diff(p2[i]);
        let d_p21 = p2[i].abs_diff(p1[i]);
        let d_p10 = p1[i].abs_diff(p0[i]);
        let d_q32 = q3[i].abs_diff(q2[i]);
        let d_q21 = q2[i].abs_diff(q1[i]);
        let d_q10 = q1[i].abs_diff(q0[i]);
        let max_d = d_p32.max(d_p21).max(d_p10).max(d_q32).max(d_q21).max(d_q10);
        let mb = u16::from(p0[i].abs_diff(q0[i])) * 2 + u16::from(p1[i].abs_diff(q1[i]) >> 1);
        let pass = (max_d <= lim) & (mb <= mblim);
        mask |= u8::from(pass) << i;
    }
    if mask == 0 {
        return;
    }
    for i in 0..8 {
        if (mask & (1 << i)) == 0 {
            continue;
        }
        let mut mp2 = p2[i];
        let mut mp1 = p1[i];
        let mut mp0 = p0[i];
        let mut mq0 = q0[i];
        let mut mq1 = q1[i];
        let mut mq2 = q2[i];
        filter8_line_checked(
            th.hev_thr, p3[i], &mut mp2, &mut mp1, &mut mp0, &mut mq0, &mut mq1, &mut mq2, q3[i],
        );
        p2[i] = mp2;
        p1[i] = mp1;
        p0[i] = mp0;
        q0[i] = mq0;
        q1[i] = mq1;
        q2[i] = mq2;
    }
    plane[base + stride..base + stride + 8].copy_from_slice(&p2);
    plane[base + stride * 2..base + stride * 2 + 8].copy_from_slice(&p1);
    plane[base + stride * 3..base + stride * 3 + 8].copy_from_slice(&p0);
    plane[base + stride * 4..base + stride * 4 + 8].copy_from_slice(&q0);
    plane[base + stride * 5..base + stride * 5 + 8].copy_from_slice(&q1);
    plane[base + stride * 6..base + stride * 6 + 8].copy_from_slice(&q2);
}

#[allow(dead_code)]
#[inline]
fn filter_vert_16(plane: &mut [u8], stride: usize, x: usize, y: usize, th: LoopFilterThresh) {
    let off = y * stride + x;

    let mut p = [0u8; 8];
    let mut q = [0u8; 8];
    p.copy_from_slice(&plane[off - 8..off]);
    q.copy_from_slice(&plane[off..off + 8]);
    filter16_line(th, &mut p, &mut q);
    plane[off - 8..off].copy_from_slice(&p);
    plane[off..off + 8].copy_from_slice(&q);
}

#[allow(dead_code)]
#[inline]
fn filter_horiz_16(plane: &mut [u8], stride: usize, x: usize, y: usize, th: LoopFilterThresh) {
    let off = y * stride + x;
    let mut p = [0u8; 8];
    let mut q = [0u8; 8];
    for i in 0..8 {
        p[i] = plane[off - (8 - i) * stride];
        q[i] = plane[off + i * stride];
    }
    filter16_line(th, &mut p, &mut q);
    for i in 0..8 {
        plane[off - (8 - i) * stride] = p[i];
        plane[off + i * stride] = q[i];
    }
}

/// Applies the VP9 in-loop deblocking filter to a reconstructed frame matching
/// `vp9rs`'s recursive superblock partition layout (`64x64` interior, recursive
/// edge splits `32->16->8`).
///
/// `skip_mi` is `Some(&skip_map)` (length `mi_cols * mi_rows`) for inter frames
/// where every block is inter-coded, or `None` for keyframes where every block
/// is intra-coded.
#[allow(clippy::too_many_arguments)]
pub fn apply_loop_filter(
    y_plane: &mut [u8],
    y_stride: usize,
    u_plane: &mut [u8],
    v_plane: &mut [u8],
    uv_stride: usize,
    mi_cols: usize,
    mi_rows: usize,
    bs_mi_map: &[u8],
    skip_mi: Option<&[bool]>,
    level: u8,
    sharpness: u8,
    tx_8x8: bool,
) {
    apply_loop_filter_tx(
        y_plane, y_stride, u_plane, v_plane, uv_stride, mi_cols, mi_rows, bs_mi_map, skip_mi, None,
        level, sharpness, tx_8x8,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn apply_loop_filter_tx(
    y_plane: &mut [u8],
    y_stride: usize,
    u_plane: &mut [u8],
    v_plane: &mut [u8],
    uv_stride: usize,
    mi_cols: usize,
    mi_rows: usize,
    bs_mi_map: &[u8],
    skip_mi: Option<&[bool]>,
    tx_size_mi: Option<&[u8]>,
    level: u8,
    sharpness: u8,
    tx_8x8: bool,
) {
    apply_loop_filter_tx_ex(
        y_plane, y_stride, u_plane, v_plane, uv_stride, mi_cols, mi_rows, bs_mi_map, skip_mi,
        tx_size_mi, None, level, sharpness, tx_8x8,
    );
}

/// Pack block `(w_mi, h_mi)` (each in `1..=8`) into a single byte for `bs_mi_map`.
/// Square blocks (`w_mi == h_mi`) store just `w_mi` (`high nibble == 0`), staying
/// 100% backwards-compatible with existing callers that write `1, 2, 4, 8`.
#[inline]
pub const fn pack_wh(w_mi: usize, h_mi: usize) -> u8 {
    debug_assert!(w_mi >= 1 && w_mi <= 8 && h_mi >= 1 && h_mi <= 8);
    if w_mi == h_mi {
        w_mi as u8
    } else {
        ((h_mi as u8) << 4) | (w_mi as u8)
    }
}

/// Unpack `(w_mi, h_mi)` from a `bs_mi_map` byte written by [`pack_wh`] or a square literal.
#[inline]
pub const fn unpack_wh(b: u8) -> (usize, usize) {
    let h = b >> 4;
    if h == 0 {
        let s = b as usize;
        (s, s)
    } else {
        ((b & 0x0F) as usize, h as usize)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn apply_loop_filter_tx_ex(
    y_plane: &mut [u8],
    y_stride: usize,
    u_plane: &mut [u8],
    v_plane: &mut [u8],
    uv_stride: usize,
    mi_cols: usize,
    mi_rows: usize,
    bs_mi_map: &[u8],
    skip_mi: Option<&[bool]>,
    tx_size_mi: Option<&[u8]>,
    level_mi: Option<&[u8]>,
    level: u8,
    sharpness: u8,
    tx_8x8: bool,
) {
    if level == 0 && level_mi.is_none() {
        return;
    }
    let default_th = LoopFilterThresh::new(level, sharpness);
    let th_lut: Option<[Option<LoopFilterThresh>; 64]> = level_mi.map(|_| {
        let mut lut = [None; 64];
        for (l, slot) in lut.iter_mut().enumerate().skip(1) {
            *slot = Some(LoopFilterThresh::new(l as u8, sharpness));
        }
        lut
    });
    let th_at = |mi_r: usize, mi_c: usize| -> Option<LoopFilterThresh> {
        match (level_mi, th_lut.as_ref()) {
            (Some(m), Some(lut)) => lut[usize::from(m[mi_r * mi_cols + mi_c].min(63))],
            _ => Some(default_th),
        }
    };
    let th_uv_at = |mi_r: usize, mi_c: usize| -> Option<LoopFilterThresh> {
        match (level_mi, th_lut.as_ref()) {
            (Some(m), Some(lut)) => {
                // Match libvpx vp9_filter_block_plane_ss11: top-left MI of 2x2 UV block.
                lut[usize::from(m[(mi_r & !1) * mi_cols + (mi_c & !1)].min(63))]
            }
            _ => Some(default_th),
        }
    };
    let is_skip =
        |mi_r: usize, mi_c: usize| -> bool { skip_mi.is_some_and(|m| m[mi_r * mi_cols + mi_c]) };
    let wh_at = |mi_r: usize, mi_c: usize| -> (usize, usize) {
        unpack_wh(bs_mi_map[mi_r * mi_cols + mi_c])
    };
    let tx_at = |mi_r: usize, mi_c: usize| -> u8 {
        match tx_size_mi {
            Some(m) => m[mi_r * mi_cols + mi_c],
            None => u8::from(tx_8x8),
        }
    };
    let uv_tx_of = |y_tx: u8, bs: u8| -> u8 {
        let max_uv = if bs >= 8 {
            3
        } else if bs >= 4 {
            2
        } else if bs >= 2 {
            1
        } else {
            0
        };
        y_tx.min(max_uv)
    };

    // Match libvpx/FFmpeg: process one 64x64 superblock (8x8 MI block) at a time,
    // doing the vertical pass then the horizontal pass for that superblock. The
    // pixel result depends on this order at superblock boundaries, because the
    // horizontal filter on the left superblock can read pixels that the next
    // superblock's vertical pass would modify.
    let sb_rows = mi_rows.div_ceil(8);
    let sb_cols = mi_cols.div_ceil(8);
    for sb_r in 0..sb_rows {
        let mi_r0 = sb_r * 8;
        let mi_r1 = (mi_r0 + 8).min(mi_rows);
        for sb_c in 0..sb_cols {
            let mi_c0 = sb_c * 8;
            let mi_c1 = (mi_c0 + 8).min(mi_cols);

            // Luma vertical pass for this superblock.
            for mi_r in mi_r0..mi_r1 {
                let y0 = mi_r * 8;
                for mi_c in mi_c0..mi_c1 {
                    let Some(th) = th_at(mi_r, mi_c) else {
                        continue;
                    };
                    let x0 = mi_c * 8;
                    let (w_mi, _) = wh_at(mi_r, mi_c);
                    let cur_skip = is_skip(mi_r, mi_c);
                    let cur_tx = tx_at(mi_r, mi_c);
                    // Only the frame's leftmost edge (x == 0) is unfiltered;
                    // internal TX_4X4 edge at x0 + 4 is still filtered.
                    if mi_c > 0 {
                        let left_tx = tx_at(mi_r, mi_c - 1);
                        let is_block_edge = (mi_c % w_mi) == 0;
                        let filter_this = if is_block_edge {
                            true
                        } else {
                            !cur_skip
                                && match cur_tx {
                                    0 | 1 => true,
                                    2 => mi_c.is_multiple_of(2),
                                    _ => mi_c.is_multiple_of(4),
                                }
                        };
                        if filter_this {
                            if mi_c.is_multiple_of(2) && cur_tx >= 2 && left_tx >= 2 {
                                for dy in 0..8 {
                                    filter_vert_16(y_plane, y_stride, x0, y0 + dy, th);
                                }
                            } else if cur_tx >= 1 || left_tx >= 1 || mi_c.is_multiple_of(4) {
                                // libvpx vp9_adjust_mask: upgrade TX_4X4 on 32-luma borders to TX_8X8.
                                filter_vert_8_x8(y_plane, y_stride, x0, y0, th);
                            } else {
                                for dy in 0..8 {
                                    filter_vert_4(y_plane, y_stride, x0, y0 + dy, th);
                                }
                            }
                        }
                    }
                    if cur_tx == 0 && !cur_skip {
                        for dy in 0..8 {
                            filter_vert_4(y_plane, y_stride, x0 + 4, y0 + dy, th);
                        }
                    }
                }
            }

            // Luma horizontal pass for this superblock.
            for mi_r in mi_r0..mi_r1 {
                let y0 = mi_r * 8;
                for mi_c in mi_c0..mi_c1 {
                    let Some(th) = th_at(mi_r, mi_c) else {
                        continue;
                    };
                    let x0 = mi_c * 8;
                    let (_, h_mi) = wh_at(mi_r, mi_c);
                    let cur_skip = is_skip(mi_r, mi_c);
                    let cur_tx = tx_at(mi_r, mi_c);
                    // Only the frame's topmost edge (y == 0) is unfiltered;
                    // internal TX_4X4 edge at y0 + 4 is still filtered.
                    if mi_r > 0 {
                        let top_tx = tx_at(mi_r - 1, mi_c);
                        let is_block_edge = (mi_r % h_mi) == 0;
                        let filter_this = if is_block_edge {
                            true
                        } else {
                            !cur_skip
                                && match cur_tx {
                                    0 | 1 => true,
                                    2 => mi_r.is_multiple_of(2),
                                    _ => mi_r.is_multiple_of(4),
                                }
                        };
                        if filter_this {
                            if mi_r.is_multiple_of(2) && cur_tx >= 2 && top_tx >= 2 {
                                for dx in 0..8 {
                                    filter_horiz_16(y_plane, y_stride, x0 + dx, y0, th);
                                }
                            } else if cur_tx >= 1 || top_tx >= 1 || mi_r.is_multiple_of(4) {
                                // libvpx vp9_adjust_mask: upgrade TX_4X4 on 32-luma borders to TX_8X8.
                                filter_horiz_8_x8(y_plane, y_stride, x0, y0, th);
                            } else {
                                for dx in 0..8 {
                                    filter_horiz_4(y_plane, y_stride, x0 + dx, y0, th);
                                }
                            }
                        }
                    }
                    if cur_tx == 0 && !cur_skip {
                        for dx in 0..8 {
                            filter_horiz_4(y_plane, y_stride, x0 + dx, y0 + 4, th);
                        }
                    }
                }
            }

            // Chroma vertical pass (4x4 pixels per MI unit) for this superblock.
            for mi_r in mi_r0..mi_r1 {
                let y0 = mi_r * 4;
                for mi_c in mi_c0..mi_c1 {
                    if sb_c == 0 && mi_c == 0 {
                        continue;
                    }
                    let Some(th) = th_uv_at(mi_r, mi_c) else {
                        continue;
                    };
                    let x0 = mi_c * 4;
                    let (w_mi, h_mi) = wh_at(mi_r, mi_c);
                    let cur_skip = is_skip(mi_r, mi_c);
                    let is_block_edge = (mi_c % w_mi) == 0;
                    let cur_uv_tx = uv_tx_of(tx_at(mi_r, mi_c), w_mi.min(h_mi) as u8);
                    let left_skip = is_skip(mi_r, mi_c - 1);
                    let filter_this = if is_block_edge {
                        !(w_mi == 1 && cur_skip && left_skip && !mi_c.is_multiple_of(2))
                    } else {
                        !cur_skip
                            && match cur_uv_tx {
                                0 => true,
                                1 => mi_c.is_multiple_of(2),
                                2 => mi_c.is_multiple_of(4),
                                _ => mi_c.is_multiple_of(8),
                            }
                    };
                    if filter_this {
                        if mi_c.is_multiple_of(4) && cur_uv_tx >= 2 {
                            for dy in 0..4 {
                                filter_vert_16(u_plane, uv_stride, x0, y0 + dy, th);
                                filter_vert_16(v_plane, uv_stride, x0, y0 + dy, th);
                            }
                        } else if (mi_c.is_multiple_of(2) && cur_uv_tx >= 1)
                            || mi_c.is_multiple_of(8)
                        {
                            // libvpx vp9_adjust_mask: left_uv[TX_8X8] |= left_uv[TX_4X4] & 0x1111.
                            for dy in 0..4 {
                                filter_vert_8(u_plane, uv_stride, x0, y0 + dy, th);
                                filter_vert_8(v_plane, uv_stride, x0, y0 + dy, th);
                            }
                        } else {
                            for dy in 0..4 {
                                filter_vert_4(u_plane, uv_stride, x0, y0 + dy, th);
                                filter_vert_4(v_plane, uv_stride, x0, y0 + dy, th);
                            }
                        }
                    }
                }
            }

            // Chroma horizontal pass for this superblock.
            for mi_r in mi_r0..mi_r1 {
                let y0 = mi_r * 4;
                if sb_r == 0 && mi_r == 0 {
                    continue;
                }
                for mi_c in mi_c0..mi_c1 {
                    let Some(th) = th_uv_at(mi_r, mi_c) else {
                        continue;
                    };
                    let x0 = mi_c * 4;
                    let (w_mi, h_mi) = wh_at(mi_r, mi_c);
                    let cur_skip = is_skip(mi_r, mi_c);
                    let is_block_edge = (mi_r % h_mi) == 0;
                    let cur_uv_tx = uv_tx_of(tx_at(mi_r, mi_c), w_mi.min(h_mi) as u8);
                    let filter_this = if is_block_edge {
                        true
                    } else {
                        !cur_skip
                            && match cur_uv_tx {
                                0 => true,
                                1 => mi_r.is_multiple_of(2),
                                2 => mi_r.is_multiple_of(4),
                                _ => mi_r.is_multiple_of(8),
                            }
                    };
                    if filter_this {
                        if mi_r.is_multiple_of(4) && cur_uv_tx >= 2 {
                            for dx in 0..4 {
                                filter_horiz_16(u_plane, uv_stride, x0 + dx, y0, th);
                                filter_horiz_16(v_plane, uv_stride, x0 + dx, y0, th);
                            }
                        } else if (mi_r.is_multiple_of(2) && cur_uv_tx >= 1)
                            || mi_r.is_multiple_of(8)
                        {
                            // libvpx vp9_adjust_mask: above_uv[TX_8X8] |= above_uv[TX_4X4] & 0x000f.
                            for dx in 0..4 {
                                filter_horiz_8(u_plane, uv_stride, x0 + dx, y0, th);
                                filter_horiz_8(v_plane, uv_stride, x0 + dx, y0, th);
                            }
                        } else {
                            for dx in 0..4 {
                                filter_horiz_4(u_plane, uv_stride, x0 + dx, y0, th);
                                filter_horiz_4(v_plane, uv_stride, x0 + dx, y0, th);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod blood_oracle_tests {
    use super::*;

    #[test]
    fn pack_unpack_wh_roundtrip_all_vp9_block_sizes() {
        let vp9_sizes: &[(usize, usize)] = &[
            (8, 8),
            (8, 4),
            (4, 8),
            (4, 4),
            (4, 2),
            (2, 4),
            (2, 2),
            (2, 1),
            (1, 2),
            (1, 1),
        ];
        for &(w, h) in vp9_sizes {
            let packed = pack_wh(w, h);
            if w == h {
                assert_eq!(packed, w as u8, "square block must stay backwards-compat");
            } else {
                assert_ne!(packed >> 4, 0, "rect block must set high nibble");
            }
            assert_eq!(unpack_wh(packed), (w, h));
        }
    }

    #[test]
    fn filter_horiz_8_x8_matches_scalar_oracle_all_branches() {
        let mut saw_skip = false;
        let mut saw_flat = false;
        let mut saw_f4_hev = false;
        let mut saw_f4_smooth = false;
        let stride = 16usize;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let next_u8 = |s: &mut u64| -> u8 {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            (*s & 0xFF) as u8
        };

        let cases: &[(&[u8; 8], u8, u8)] = &[
            // Flat edge (all within 1 of p0/q0)
            (&[100, 100, 101, 101, 101, 101, 100, 100], 32, 0),
            // Smooth non-flat (passes mask, !flat because |p3-p0|=2, !hev because |p1-p0|=|q1-q0|=0 <= hev_thr=2)
            (&[98, 99, 100, 100, 104, 104, 105, 106], 32, 0),
            // High edge variance (passes mask, !flat, hev)
            (&[96, 98, 100, 104, 108, 112, 114, 116], 48, 0),
            // Masked out (large jump)
            (&[10, 10, 10, 10, 240, 240, 240, 240], 16, 0),
        ];

        for &(row_vals, level, sharp) in cases {
            let th = LoopFilterThresh::new(level, sharp);
            let mut plane_simd = vec![128u8; stride * 12];
            let mut plane_scalar = vec![128u8; stride * 12];
            for r in 0..8 {
                for c in 0..8 {
                    let v = row_vals[r];
                    plane_simd[(r + 2) * stride + 4 + c] = v;
                    plane_scalar[(r + 2) * stride + 4 + c] = v;
                }
            }
            // Track branch coverage via scalar oracle
            let ip = |r: usize| i16::from(row_vals[r]);
            if !filter_mask(
                th.lim,
                th.mblim,
                ip(0),
                ip(1),
                ip(2),
                ip(3),
                ip(4),
                ip(5),
                ip(6),
                ip(7),
            ) {
                saw_skip = true;
            } else if flat_mask4(1, ip(0), ip(1), ip(2), ip(3), ip(4), ip(5), ip(6), ip(7)) {
                saw_flat = true;
            } else if hev_mask(th.hev_thr, ip(2), ip(3), ip(4), ip(5)) {
                saw_f4_hev = true;
            } else {
                saw_f4_smooth = true;
            }

            filter_horiz_8_x8(&mut plane_simd, stride, 4, 6, th);
            for dx in 0..8 {
                filter_horiz_8(&mut plane_scalar, stride, 4 + dx, 6, th);
            }
            assert_eq!(
                plane_simd, plane_scalar,
                "mismatch on case {row_vals:?} level={level}"
            );
        }

        // Anti-vacuity: verify all 4 branches were exercised
        assert!(
            saw_skip && saw_flat && saw_f4_hev && saw_f4_smooth,
            "branches: skip={saw_skip} flat={saw_flat} hev={saw_f4_hev} smooth={saw_f4_smooth}"
        );

        // Fuzz 500 random 8x8 blocks across varied (level, sharpness)
        for iter in 0..500u32 {
            let level = ((iter % 63) + 1) as u8;
            let sharp = (iter % 8) as u8;
            let th = LoopFilterThresh::new(level, sharp);
            let mut plane_simd = vec![0u8; stride * 12];
            let mut plane_scalar = vec![0u8; stride * 12];
            for r in 0..8 {
                for c in 0..8 {
                    let v = next_u8(&mut seed);
                    plane_simd[(r + 2) * stride + 4 + c] = v;
                    plane_scalar[(r + 2) * stride + 4 + c] = v;
                }
            }
            filter_horiz_8_x8(&mut plane_simd, stride, 4, 6, th);
            for dx in 0..8 {
                filter_horiz_8(&mut plane_scalar, stride, 4 + dx, 6, th);
            }
            assert_eq!(plane_simd, plane_scalar, "fuzz mismatch iter={iter}");
        }
    }

    #[test]
    fn filter_vert_8_x8_matches_scalar_oracle_all_branches() {
        let mut saw_skip = false;
        let mut saw_flat = false;
        let mut saw_f4_hev = false;
        let mut saw_f4_smooth = false;
        let stride = 16usize;
        let mut seed = 0xfedc_ba98_7654_3210u64;
        let next_u8 = |s: &mut u64| -> u8 {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            (*s & 0xFF) as u8
        };

        let cases: &[(&[u8; 8], u8, u8)] = &[
            (&[100, 100, 101, 101, 101, 101, 100, 100], 32, 0),
            (&[98, 99, 100, 100, 104, 104, 105, 106], 32, 0),
            (&[96, 98, 100, 104, 108, 112, 114, 116], 48, 0),
            (&[10, 10, 10, 10, 240, 240, 240, 240], 16, 0),
        ];

        for &(col_vals, level, sharp) in cases {
            let th = LoopFilterThresh::new(level, sharp);
            let mut plane_simd = vec![128u8; stride * 12];
            let mut plane_scalar = vec![128u8; stride * 12];
            for r in 0..8 {
                for c in 0..8 {
                    let v = col_vals[c];
                    plane_simd[(r + 2) * stride + 4 + c] = v;
                    plane_scalar[(r + 2) * stride + 4 + c] = v;
                }
            }
            let ip = |c: usize| i16::from(col_vals[c]);
            if !filter_mask(
                th.lim,
                th.mblim,
                ip(0),
                ip(1),
                ip(2),
                ip(3),
                ip(4),
                ip(5),
                ip(6),
                ip(7),
            ) {
                saw_skip = true;
            } else if flat_mask4(1, ip(0), ip(1), ip(2), ip(3), ip(4), ip(5), ip(6), ip(7)) {
                saw_flat = true;
            } else if hev_mask(th.hev_thr, ip(2), ip(3), ip(4), ip(5)) {
                saw_f4_hev = true;
            } else {
                saw_f4_smooth = true;
            }

            filter_vert_8_x8(&mut plane_simd, stride, 8, 2, th);
            for dy in 0..8 {
                filter_vert_8(&mut plane_scalar, stride, 8, 2 + dy, th);
            }
            assert_eq!(
                plane_simd, plane_scalar,
                "vert mismatch on case {col_vals:?} level={level}"
            );
        }

        assert!(
            saw_skip && saw_flat && saw_f4_hev && saw_f4_smooth,
            "branches: skip={saw_skip} flat={saw_flat} hev={saw_f4_hev} smooth={saw_f4_smooth}"
        );

        for iter in 0..500u32 {
            let level = ((iter % 63) + 1) as u8;
            let sharp = (iter % 8) as u8;
            let th = LoopFilterThresh::new(level, sharp);
            let mut plane_simd = vec![0u8; stride * 12];
            let mut plane_scalar = vec![0u8; stride * 12];
            for r in 0..8 {
                for c in 0..8 {
                    let v = next_u8(&mut seed);
                    plane_simd[(r + 2) * stride + 4 + c] = v;
                    plane_scalar[(r + 2) * stride + 4 + c] = v;
                }
            }
            filter_vert_8_x8(&mut plane_simd, stride, 8, 2, th);
            for dy in 0..8 {
                filter_vert_8(&mut plane_scalar, stride, 8, 2 + dy, th);
            }
            assert_eq!(plane_simd, plane_scalar, "vert fuzz mismatch iter={iter}");
        }
    }
}
