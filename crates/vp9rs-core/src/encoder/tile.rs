//! Single-tile superblock encoder (`TileEncoder`) and pass-1 decision cache (`Pass1Cache`).

use super::coef_enc::*;
use super::coeff_has_nz;
use super::comp_header::*;
use crate::bool_coder::BoolEncoder;
use crate::tables::{DEFAULT_COEF_PROBS_4X4, DEFAULT_COEF_PROBS_8X8};

/// SAD-domain RD Lagrange multipliers in percent of `AC_QLOOKUP[q_idx]`.
/// Empirically tuned on `park_joy_1080p50` 100f (`-3.73%` PSNR / `-4.81%` SSIM BD-Rate
/// on `quality` vs `35/35`, beating `10/10` on both speed and quality).
const SPLIT_LAMBDA_SAD_PCT: u32 = 14;
const ME_LAMBDA_SAD_PCT: u32 = 6;
/// Maximum greedy 1-pel diamond steps for joint compound `mv1` refinement.
const COMPOUND_MV1_REFINE_STEPS: usize = 2;
/// Safe Q4 MV magnitude cap (`±128` full pixels = `±2048` Q4) during joint `mv1` refinement.
const COMPOUND_MV1_MAX_Q4: isize = 16 * 128;

static RECT_TEST_HOOK_USERS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    static FORCE_RECT_PATTERN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FORCE_INTRA_AT: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    static FORCE_SPLIT_SB: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    static FORCE_RECT_AT: std::cell::Cell<Option<(usize, usize, usize, PartitionChoice)>> = const { std::cell::Cell::new(None) };
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartitionChoice {
    None,
    Horz,
    Vert,
    Split,
}

#[doc(hidden)]
pub struct RectHookGuard {
    _priv: (),
}

impl RectHookGuard {
    pub fn new() -> Self {
        RECT_TEST_HOOK_USERS.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Self { _priv: () }
    }

    pub fn set_rect_pattern(&self, enabled: bool) {
        FORCE_RECT_PATTERN.with(|c| c.set(enabled));
    }

    pub fn set_rect_at(&self, v: Option<(usize, usize, usize, PartitionChoice)>) {
        FORCE_RECT_AT.with(|c| c.set(v));
    }

    pub fn set_split_sb(&self, v: Option<(usize, usize)>) {
        FORCE_SPLIT_SB.with(|c| c.set(v));
    }

    pub fn set_intra_at(&self, v: Option<(usize, usize)>) {
        FORCE_INTRA_AT.with(|c| c.set(v));
    }
}

impl Default for RectHookGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for RectHookGuard {
    fn drop(&mut self) {
        FORCE_RECT_PATTERN.with(|c| c.set(false));
        FORCE_RECT_AT.with(|c| c.set(None));
        FORCE_SPLIT_SB.with(|c| c.set(None));
        FORCE_INTRA_AT.with(|c| c.set(None));
        RECT_TEST_HOOK_USERS.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

#[derive(Default)]
pub(super) struct Pass1Cache {
    // Last field: tx_code (0 = <=8x8, 2 = 16x16, 3 = 32x32)
    pub(super) blocks: Vec<(isize, isize, bool, bool, bool, u8)>,
    pub(super) ref_ids: Vec<u8>,
    /// Per-block hybrid compound flag (empty unless hybrid_ref_mode).
    pub(super) hybrid_compound: Vec<bool>,
    /// Per-block hybrid compound secondary MV (`ALTREF`) in Q4 units.
    pub(super) hybrid_mv1: Vec<(isize, isize)>,
    pub(super) hybrid_compound_idx: usize,
    pub(super) splits: Vec<bool>,
    pub(super) modes: Vec<(u8, u8)>,
    pub(super) y_32: Vec<[i32; 1024]>,
    pub(super) u_32: Vec<[i32; 1024]>,
    pub(super) v_32: Vec<[i32; 1024]>,
    pub(super) y_16: Vec<[i32; 256]>,
    pub(super) u_16: Vec<[i32; 256]>,
    pub(super) v_16: Vec<[i32; 256]>,
    pub(super) y_8: Vec<[i32; 64]>,
    pub(super) u_8: Vec<[i32; 64]>,
    pub(super) v_8: Vec<[i32; 64]>,
    pub(super) y_4: Vec<[i32; 16]>,
    pub(super) u_4: Vec<[i32; 16]>,
    pub(super) v_4: Vec<[i32; 16]>,
    pub(super) blk_idx: usize,
    pub(super) split_idx: usize,
    pub(super) y32_idx: usize,
    pub(super) u32_idx: usize,
    pub(super) v32_idx: usize,
    pub(super) y16_idx: usize,
    pub(super) u16_idx: usize,
    pub(super) v16_idx: usize,
    pub(super) y8_idx: usize,
    pub(super) u8_idx: usize,
    pub(super) v8_idx: usize,
    pub(super) y4_idx: usize,
    pub(super) u4_idx: usize,
    pub(super) v4_idx: usize,
}

impl Pass1Cache {
    pub(super) fn reset_cursors(&mut self) {
        self.blk_idx = 0;
        self.split_idx = 0;
        self.hybrid_compound_idx = 0;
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
pub(super) struct CachedMv {
    pub(super) nearest: (i32, i32),
    pub(super) result: (isize, isize, u32),
}

#[derive(Clone, Copy)]
pub(super) struct CachedIntMv {
    pub(super) nearest: (i32, i32),
    pub(super) mv_px: (isize, isize),
    pub(super) best_sad: u32,
    pub(super) zero_sad: u32,
}

/// Number of slots in the per-superblock MV cache (`64x64: 1, 32x32: 4, 16x16: 16, 8x8: 64`).
pub(super) const MV_SB_CACHE_SLOTS: usize = 1 + 4 + 16 + 64;

#[inline]
pub(super) fn mv_sb_slot(mi_row: usize, mi_col: usize, bs_mi: usize) -> usize {
    let lr = mi_row & 7;
    let lc = mi_col & 7;
    match bs_mi {
        8 => 0,
        4 => 1 + (lr >> 2) * 2 + (lc >> 2),
        2 => 5 + (lr >> 1) * 4 + (lc >> 1),
        _ => 21 + lr * 8 + lc,
    }
}

/// Per-MI MV/reference state of a coded frame, kept by the caller between
/// consecutive inter frames so that the next frame's MV candidate search can
/// model the decoder's `prev_frame_mvs` merging (`use_prev_frame_mvs`).
#[derive(Clone, Default)]
pub struct PrevFrameMiState {
    /// `ref_frame[0]` per MI in encoder numbering (`0` = intra).
    pub ref_mi: Vec<u8>,
    /// Stored inter mode code per MI (0 = ZEROMV, 1 = NEARESTMV, 2 = NEARMV,
    /// 3 = NEWMV; same numbering as `mode_mi`).
    pub mode_mi: Vec<u8>,
    /// Stored MV per MI in Q3 (1/8-pel) units, row then column.
    pub mv_row_mi: Vec<i16>,
    pub mv_col_mi: Vec<i16>,
    /// True where the frame coded the MI as a (LAST, ALTREF) compound block;
    /// such MIs expose `mv[1]` from `mv1_{row,col}_mi` (or `-mv[0]` if empty).
    pub compound_mi: Vec<bool>,
    /// Optional stored secondary MV (`mv[1]`) per MI in Q3 (1/8-pel) units.
    pub mv1_row_mi: Vec<i16>,
    pub mv1_col_mi: Vec<i16>,
}

pub(super) struct TileEncoder<'a> {
    pub(super) tile: BoolEncoder,
    pub(super) mi_cols: usize,
    pub(super) mi_rows: usize,
    pub(super) y_stride: usize,
    pub(super) uv_stride: usize,
    pub(super) y_plane: &'a [u8],
    pub(super) u_plane: &'a [u8],
    pub(super) v_plane: &'a [u8],
    pub(super) rec_y: Option<&'a mut [u8]>,
    pub(super) rec_u: Option<&'a mut [u8]>,
    pub(super) rec_v: Option<&'a mut [u8]>,
    pub(super) q_idx: u8,
    pub(super) tx_8x8: bool,
    pub(super) tx_16x16: bool,
    pub(super) tx_32x32: bool,
    pub(super) tx_select: bool,
    pub(super) tx_size_mi: Vec<u8>,
    pub(super) intra_modes: bool,
    pub(super) adaptive_split: bool,
    pub(super) allow_8x8_split: bool,
    pub(super) allow_intra_fallback: bool,
    pub(super) mv_sb_cache: [Option<CachedMv>; MV_SB_CACHE_SLOTS],
    pub(super) int_mv_sb_cache: [Option<CachedIntMv>; MV_SB_CACHE_SLOTS],
    pub(super) y_mode_mi: Vec<u8>,
    pub(super) inter_me: bool,
    pub(super) subpel_me: bool,
    pub(super) fast_me: bool,
    pub(super) skip_probs: [u8; 3],
    pub(super) coef_probs_8: Option<crate::coef_probs::CoefProbs2D>,
    pub(super) coef_counts_8: Option<Box<crate::coef_probs::CoefCounts>>,
    pub(super) coef_probs_16: Option<crate::coef_probs::CoefProbs2D>,
    pub(super) coef_counts_16: Option<Box<crate::coef_probs::CoefCounts>>,
    pub(super) coef_probs_32: Option<crate::coef_probs::CoefProbs2D>,
    pub(super) coef_counts_32: Option<Box<crate::coef_probs::CoefCounts>>,
    pub(super) coef_probs_4: Option<crate::coef_probs::CoefProbs2D>,
    pub(super) coef_counts_4: Option<Box<crate::coef_probs::CoefCounts>>,
    pub(super) record_cache: Option<Pass1Cache>,
    pub(super) replay_cache: Option<Pass1Cache>,
    pub(super) inter_mode_probs: [[u8; 3]; 7],
    pub(super) mv_ctx: crate::me::NmvContext,
    pub(super) inter_mode_counts: [[[u32; 2]; 3]; 7],
    pub(super) mv_counts: Option<crate::me::MvCounts>,
    pub(super) mv_row_mi: Vec<i16>,
    pub(super) mv_col_mi: Vec<i16>,
    pub(super) mode_mi: Vec<u8>,
    pub(super) ref_mi: Vec<u8>,
    pub(super) lf_tuning: Option<crate::loopfilter::LoopFilterTuning>,
    pub(super) lf_base_level: u8,
    pub(super) lf_level_mi: Vec<u8>,
    pub(super) multi_ref_active: bool,
    /// Per-reference `ref_frame_sign_bias` of the frame being encoded. The
    /// decoder negates MV candidates whose reference sign bias differs from
    /// the searched reference (`IF_DIFF_REF_FRAME_ADD_MV`); the encoder must
    /// mirror that to keep NEARESTMV/NEARMV predictions in sync.
    pub(super) ref_sign_bias: [bool; 3],
    pub(super) comp_ref_mode: bool,
    /// `REFERENCE_MODE_SELECT`: per-block single/compound choice (bitstream syntax
    /// mirrors `read_block_reference_mode` / `read_ref_frames` in libvpx).
    pub(super) hybrid_ref_mode: bool,
    pub(super) comp_inter_counts: [[u32; 2]; 5],
    pub(super) comp_ref_counts: [[u32; 2]; 5],
    pub(super) comp_inter_probs: [u8; 5],
    pub(super) comp_ref_probs: [u8; 5],
    /// 1 = use (LAST,ALTREF) compound for the current block, 0 = single-ref.
    pub(super) block_is_compound: bool,
    pub(super) block_mv1: (isize, isize),
    pub(super) mv1_row_mi: Vec<i16>,
    pub(super) mv1_col_mi: Vec<i16>,
    /// Pointwise average plane `(LAST_rec + ALTREF_rec + 1) >> 1` for hybrid
    /// compound blocks (bit-exact to the decoder's compound prediction at any
    /// shared integer-pel MV).
    pub(super) hybrid_avg_y: Option<&'a [u8]>,
    pub(super) hybrid_avg_u: Option<&'a [u8]>,
    pub(super) hybrid_avg_v: Option<&'a [u8]>,
    /// Per-MI compound decisions + MVs for pass-2 replay.
    pub(super) hybrid_compound_mi: Vec<bool>,
    /// MV/ref state of the previous shown frame (`prev_frame_mvs` in libvpx).
    /// The decoder merges the previous shown frame's per-MI MVs into the MV
    /// candidate list whenever `use_prev_frame_mvs` is active (non-error-
    /// resilient inter frames whose predecessor was a shown inter frame).
    pub(super) prev_frame_state: Option<PrevFrameMiState>,
    pub(super) skip_tile_coding: bool,
    pub(super) single_ref_probs: [[u8; 2]; 5],
    pub(super) single_ref_counts: [[[u32; 2]; 2]; 5],
    pub(super) prev_y: Option<&'a [u8]>,
    pub(super) prev_u: Option<&'a [u8]>,
    pub(super) prev_v: Option<&'a [u8]>,
    pub(super) golden_y: Option<&'a [u8]>,
    pub(super) golden_u: Option<&'a [u8]>,
    pub(super) golden_v: Option<&'a [u8]>,
    pub(super) altref_y: Option<&'a [u8]>,
    pub(super) altref_u: Option<&'a [u8]>,
    pub(super) altref_v: Option<&'a [u8]>,
    pub(super) is_inter_frame: bool,
    pub(super) above_part: Vec<u8>,
    pub(super) left_part: [u8; 8],
    pub(super) above_skip: Vec<u8>,
    pub(super) left_skip: [u8; 8],
    pub(super) above_nz_y: Vec<u8>,
    pub(super) left_nz_y: [u8; 16],
    pub(super) above_nz_u: Vec<u8>,
    pub(super) left_nz_u: [u8; 8],
    pub(super) above_nz_v: Vec<u8>,
    pub(super) left_nz_v: [u8; 8],
    pub(super) y_coeffs: Vec<[i32; 16]>,
    pub(super) u_coeffs: Vec<[i32; 16]>,
    pub(super) v_coeffs: Vec<[i32; 16]>,
    pub(super) y_coeffs_8: Vec<[i32; 64]>,
    pub(super) u_coeffs_8: Vec<[i32; 64]>,
    pub(super) v_coeffs_8: Vec<[i32; 64]>,
    pub(super) y_coeffs_16: Vec<[i32; 256]>,
    pub(super) u_coeffs_16: Vec<[i32; 256]>,
    pub(super) v_coeffs_16: Vec<[i32; 256]>,
    pub(super) y_coeffs_32: Vec<[i32; 1024]>,
    pub(super) u_coeffs_32: Vec<[i32; 1024]>,
    pub(super) v_coeffs_32: Vec<[i32; 1024]>,
    pub(super) bs_mi_map: Vec<u8>,
    pub(super) skip_mi: Vec<bool>,
    pub(super) tile_sb_col_start: usize,
    pub(super) tile_mi_col_start: usize,
    pub(super) tile_mi_col_end: usize,
    pub(super) seg_id_mi: Vec<u8>,
    pub(super) seg_delta_q: [i16; 4],
    pub(super) seg_tree_probs: [u8; 7],
    pub(super) delta_q_uv_dc: i8,
    pub(super) delta_q_uv_ac: i8,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn should_use_tx_thresh(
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
pub(super) fn should_use_tx16(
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
pub(super) fn should_use_tx32(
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
    pub(super) fn new(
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
            mv_sb_cache: [None; MV_SB_CACHE_SLOTS],
            int_mv_sb_cache: [None; MV_SB_CACHE_SLOTS],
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
            ref_sign_bias: [false; 3],
            comp_ref_mode: false,
            hybrid_ref_mode: false,
            comp_inter_counts: [[0u32; 2]; 5],
            comp_ref_counts: [[0u32; 2]; 5],
            comp_inter_probs: DEFAULT_COMP_INTER_PROBS,
            comp_ref_probs: DEFAULT_COMP_REF_PROBS,
            block_is_compound: false,
            block_mv1: (0, 0),
            mv1_row_mi: Vec::new(),
            mv1_col_mi: Vec::new(),
            hybrid_avg_y: None,
            hybrid_avg_u: None,
            hybrid_avg_v: None,
            hybrid_compound_mi: Vec::new(),
            prev_frame_state: None,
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
            tile_sb_col_start: 0,
            tile_mi_col_start: 0,
            tile_mi_col_end: mi_cols,
            seg_id_mi: Vec::new(),
            seg_delta_q: [0i16; 4],
            seg_tree_probs: [255u8; 7],
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        }
    }

    #[inline]
    pub(super) fn seg_id_at(&self, mi_row: usize, mi_col: usize) -> u8 {
        if self.seg_id_mi.is_empty() {
            0
        } else {
            self.seg_id_mi[mi_row * self.mi_cols + mi_col]
        }
    }

    #[inline]
    pub(super) fn block_q_idx(&self, mi_row: usize, mi_col: usize) -> u8 {
        if self.seg_id_mi.is_empty() || self.q_idx == 0 {
            self.q_idx
        } else {
            let sid = usize::from(self.seg_id_at(mi_row, mi_col) & 3);
            (i32::from(self.q_idx) + i32::from(self.seg_delta_q[sid])).clamp(1, 255) as u8
        }
    }

    #[inline]
    pub(super) fn write_segment_id(&mut self, seg_id: u8) {
        let p = &self.seg_tree_probs;
        let hi = (seg_id & 4) != 0;
        self.tile.write_bool(p[0], hi);
        if !hi {
            let mid = (seg_id & 2) != 0;
            self.tile.write_bool(p[1], mid);
            let lo = (seg_id & 1) != 0;
            self.tile.write_bool(if mid { p[4] } else { p[3] }, lo);
        } else {
            let mid = (seg_id & 2) != 0;
            self.tile.write_bool(p[2], mid);
            let lo = (seg_id & 1) != 0;
            self.tile.write_bool(if mid { p[6] } else { p[5] }, lo);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_lossy(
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
    pub(super) fn new_lossy_cfg(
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
    pub(super) fn new_replay(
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

    pub(super) fn write_selected_tx_size(
        &mut self,
        mi_row: usize,
        mi_col: usize,
        w_mi: usize,
        h_mi: usize,
        tx_size: u8,
    ) {
        // Match libvpx max_txsize_lookup[sb_type]: 8x8 -> 1, 16x16 -> 2, 32x32/64x64 -> 3.
        let max_tx_size: i32 = match w_mi.min(h_mi) {
            1 => 1,
            2 => 2,
            _ => 3,
        };
        let has_above = mi_row > 0;
        let has_left = mi_col > self.tile_mi_col_start;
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

    pub(super) fn encode_superblock(&mut self, sb_r: usize, sb_c: usize) {
        if sb_c == self.tile_sb_col_start {
            self.left_part = [3u8; 8];
            self.left_skip = [0u8; 8];
            self.left_nz_y = [0u8; 16];
            self.left_nz_u = [0u8; 8];
            self.left_nz_v = [0u8; 8];
        }
        if self.inter_me && self.q_idx > 0 && self.is_inter_frame && self.adaptive_split {
            self.mv_sb_cache = [None; MV_SB_CACHE_SLOTS];
            self.int_mv_sb_cache = [None; MV_SB_CACHE_SLOTS];
        }
        self.encode_partition(sb_r * 8, sb_c * 8, 8);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pick_mv_last_cached(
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
        if self.adaptive_split && blk_w_px == bs_mi * 8 && blk_h_px == bs_mi * 8 {
            let slot = mv_sb_slot(mi_row, mi_col, bs_mi);
            if let Some(c) = self.mv_sb_cache[slot] {
                if c.nearest == nearest_mv {
                    return c.result;
                }
            }
            let cached_int = self.int_mv_sb_cache[slot].filter(|c| c.nearest == nearest_mv);
            let res = self.pick_mv_for_ref_with_int(
                prev, mi_row, mi_col, blk_w_px, blk_h_px, nearest_mv, lambda_sad, cached_int,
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
    pub(super) fn should_split_block(
        &mut self,
        mi_row: usize,
        mi_col: usize,
        bs_mi: usize,
    ) -> bool {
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
                let lambda_sad = ((ac_q * SPLIT_LAMBDA_SAD_PCT) / 100).max(1);
                let (_, nearest_p, _) = self.find_ref_mvs(mi_row, mi_col, bs_mi, bs_mi, 1);
                let (p_my, p_mx, p_sad) = self.pick_mv_int_for_split(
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
                    let (_, nearest_c, _) = self.find_ref_mvs(cr, cc, half, half, 1);
                    let (c_my, c_mx, c_sad) = self.pick_mv_int_for_split(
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

    pub(super) fn encode_partition(&mut self, mi_row: usize, mi_col: usize, bs_mi: usize) {
        if mi_row >= self.mi_rows || mi_col >= self.mi_cols {
            return;
        }
        let bsl = bs_mi.trailing_zeros() as usize;
        let r_in_sb = mi_row % 8;
        let a_split = usize::from(mi_row > 0 && (self.above_part[mi_col] as usize) < bsl);
        let l_split = usize::from(
            mi_col > self.tile_mi_col_start && (self.left_part[r_in_sb] as usize) < bsl,
        );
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
            let choice = {
                let forced = if RECT_TEST_HOOK_USERS.load(std::sync::atomic::Ordering::Relaxed) != 0
                {
                    if let Some((fr, fc, fbs, fch)) = FORCE_RECT_AT.with(|c| c.get()) {
                        if has_rows && has_cols && bs_mi >= 2 && !overhangs {
                            if mi_row == fr && mi_col == fc && bs_mi == fbs {
                                Some(fch)
                            } else if mi_row <= fr
                                && fr < mi_row + bs_mi
                                && mi_col <= fc
                                && fc < mi_col + bs_mi
                                && bs_mi > fbs
                            {
                                Some(PartitionChoice::Split)
                            } else if let Some((sr, sc)) = FORCE_SPLIT_SB.with(|c| c.get()) {
                                if mi_row >= sr
                                    && mi_row < sr + 8
                                    && mi_col >= sc
                                    && mi_col < sc + 8
                                    && bs_mi >= 2
                                {
                                    Some(PartitionChoice::Split)
                                } else {
                                    Some(PartitionChoice::None)
                                }
                            } else {
                                Some(PartitionChoice::None)
                            }
                        } else {
                            None
                        }
                    } else if FORCE_RECT_PATTERN.with(|c| c.get())
                        && has_rows
                        && has_cols
                        && bs_mi >= 2
                        && !overhangs
                    {
                        let sb_r = mi_row / 8;
                        let sb_c = mi_col / 8;
                        match (bs_mi, (sb_r + sb_c) % 4) {
                            (8, 0) => Some(PartitionChoice::Horz),
                            (8, 1) => Some(PartitionChoice::Vert),
                            (8, _) => Some(PartitionChoice::Split),
                            (4, 0) => Some(PartitionChoice::Horz),
                            (4, 1) => Some(PartitionChoice::Vert),
                            (4, _) => Some(PartitionChoice::Split),
                            (2, 0) => Some(PartitionChoice::Horz),
                            (2, 1) => Some(PartitionChoice::Vert),
                            (2, 2) => Some(PartitionChoice::Split),
                            _ => Some(PartitionChoice::None),
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(f) = forced {
                    f
                } else if has_rows
                    && has_cols
                    && can_adaptive_split
                    && self.adaptive_split
                    && self.q_idx > 0
                {
                    if let Some(cache) = self.replay_cache.as_mut() {
                        let s = cache.splits[cache.split_idx];
                        cache.split_idx += 1;
                        if s {
                            PartitionChoice::Split
                        } else {
                            PartitionChoice::None
                        }
                    } else {
                        let s = self.should_split_block(mi_row, mi_col, bs_mi);
                        if let Some(cache) = self.record_cache.as_mut() {
                            cache.splits.push(s);
                        }
                        if s {
                            PartitionChoice::Split
                        } else {
                            PartitionChoice::None
                        }
                    }
                } else if has_rows && has_cols && bs_mi >= 2 && overhangs && self.q_idx > 0 {
                    PartitionChoice::Split
                } else {
                    PartitionChoice::None
                }
            };
            match choice {
                PartitionChoice::None => {
                    self.tile.write_bool(probs[0], false);
                    self.encode_block_wh(mi_row, mi_col, bs_mi, bs_mi);
                }
                PartitionChoice::Horz => {
                    // PARTITION_HORZ = (1, 0)
                    debug_assert!(bs_mi >= 2 && !overhangs);
                    self.tile.write_bool(probs[0], true);
                    self.tile.write_bool(probs[1], false);
                    self.encode_block_wh(mi_row, mi_col, bs_mi, half);
                    self.encode_block_wh(mi_row + half, mi_col, bs_mi, half);
                }
                PartitionChoice::Vert => {
                    // PARTITION_VERT = (1, 1, 0)
                    debug_assert!(bs_mi >= 2 && !overhangs);
                    self.tile.write_bool(probs[0], true);
                    self.tile.write_bool(probs[1], true);
                    self.tile.write_bool(probs[2], false);
                    self.encode_block_wh(mi_row, mi_col, half, bs_mi);
                    self.encode_block_wh(mi_row, mi_col + half, half, bs_mi);
                }
                PartitionChoice::Split => {
                    // PARTITION_SPLIT = (1, 1, 1)
                    self.tile.write_bool(probs[0], true);
                    self.tile.write_bool(probs[1], true);
                    self.tile.write_bool(probs[2], true);
                    self.encode_partition(mi_row, mi_col, half);
                    self.encode_partition(mi_row, mi_col + half, half);
                    self.encode_partition(mi_row + half, mi_col, half);
                    self.encode_partition(mi_row + half, mi_col + half, half);
                }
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
    pub(super) fn find_ref_mvs(
        &self,
        mi_row: usize,
        mi_col: usize,
        w_mi: usize,
        h_mi: usize,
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
        const MV_REF_64X32: [(isize, isize); 8] = [
            (-1, 0),
            (0, -1),
            (-1, 4),
            (2, -1),
            (-1, -1),
            (-3, 0),
            (0, -3),
            (-1, 2),
        ];
        const MV_REF_32X64: [(isize, isize); 8] = [
            (0, -1),
            (-1, 0),
            (4, -1),
            (-1, 2),
            (-1, -1),
            (0, -3),
            (-3, 0),
            (2, -1),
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
        const MV_REF_32X16: [(isize, isize); 8] = [
            (-1, 0),
            (0, -1),
            (-1, 2),
            (-1, -1),
            (1, -1),
            (-3, 0),
            (0, -3),
            (-3, -3),
        ];
        const MV_REF_16X32: [(isize, isize); 8] = [
            (0, -1),
            (-1, 0),
            (2, -1),
            (-1, -1),
            (-1, 1),
            (0, -3),
            (-3, 0),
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
        const MV_REF_16X8: [(isize, isize); 8] = [
            (-1, 0),
            (0, -1),
            (-1, 1),
            (-1, -1),
            (-2, 0),
            (0, -2),
            (-1, -2),
            (-2, -1),
        ];
        const MV_REF_8X16: [(isize, isize); 8] = [
            (0, -1),
            (-1, 0),
            (1, -1),
            (-1, -1),
            (0, -2),
            (-2, 0),
            (-2, -1),
            (-1, -2),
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
        let mv_ref_search = match (w_mi, h_mi) {
            (8, 8) => &MV_REF_64X64,
            (8, 4) => &MV_REF_64X32,
            (4, 8) => &MV_REF_32X64,
            (4, 4) => &MV_REF_32X32,
            (4, 2) => &MV_REF_32X16,
            (2, 4) => &MV_REF_16X32,
            (2, 2) => &MV_REF_16X16,
            (2, 1) => &MV_REF_16X8,
            (1, 2) => &MV_REF_8X16,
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
            if nr >= 0
                && nc >= self.tile_mi_col_start as isize
                && (nr as usize) < self.mi_rows
                && (nc as usize) < self.tile_mi_col_end
            {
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
                // Compound neighbors store ref_frame[1] = ALTREF; the decoder
                // checks ref_frame[1] as an else-if branch (vp9_mvref_common.c
                // find_mv_refs_idx) and contributes mv[1] for an ALTREF search.
                let cand_ref1 = if self.hybrid_ref_mode && !self.hybrid_compound_mi.is_empty() {
                    self.hybrid_compound_mi[idx]
                } else {
                    false
                };
                if cand_ref != 0 {
                    different_ref_found = true;
                }
                if !done
                    && ((cand_ref == chosen_ref && cand_ref != 0)
                        || (self.hybrid_ref_mode && cand_ref1 && chosen_ref == 3))
                {
                    let c = if self.hybrid_ref_mode && cand_ref1 && chosen_ref == 3 {
                        if !self.mv1_row_mi.is_empty() {
                            (
                                i32::from(self.mv1_row_mi[idx]),
                                i32::from(self.mv1_col_mi[idx]),
                            )
                        } else {
                            (0, 0)
                        }
                    } else {
                        cand
                    };
                    if refmv_count == 0 {
                        mv_list[0] = c;
                        refmv_count = 1;
                    } else if c != mv_list[0] {
                        mv_list[1] = c;
                        done = true;
                    }
                }
            }
        }
        // The decoder checks the previous shown frame's MV for this MI after
        // the spatial neighbor passes and before the different-ref fallback
        // (find_mv_refs_idx / dec_find_mv_refs "Check the last frame's mode
        // and mv info"). The decoder only reaches this point when the spatial
        // scan has not already produced two distinct candidates (`goto Done`).
        let pfs = self.prev_frame_state.as_ref();
        let pf_idx = mi_row * self.mi_cols + mi_col;
        if !done && !self.comp_ref_mode {
            if let Some(pf) = pfs {
                if !pf.ref_mi.is_empty() && pf_idx < pf.ref_mi.len() {
                    let pref0 = pf.ref_mi[pf_idx];
                    if pref0 == chosen_ref && pref0 != 0 {
                        let cand = (
                            i32::from(pf.mv_row_mi[pf_idx]),
                            i32::from(pf.mv_col_mi[pf_idx]),
                        );
                        if refmv_count == 0 {
                            mv_list[0] = cand;
                            refmv_count = 1;
                        } else if cand != mv_list[0] {
                            mv_list[1] = cand;
                            done = true;
                        }
                    } else if pf.compound_mi.get(pf_idx) == Some(&true) && chosen_ref == 3 {
                        // Compound blocks store ref_frame[1] = ALTREF with
                        // mv[1]; read stored mv1 if present, else fall back to
                        // -mv[0] for backwards compatibility.
                        let cand = if !pf.mv1_row_mi.is_empty() {
                            (
                                i32::from(pf.mv1_row_mi[pf_idx]),
                                i32::from(pf.mv1_col_mi[pf_idx]),
                            )
                        } else {
                            (
                                -i32::from(pf.mv_row_mi[pf_idx]),
                                -i32::from(pf.mv_col_mi[pf_idx]),
                            )
                        };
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
        }
        if !done && different_ref_found && self.multi_ref_active {
            for &(dr, dc) in mv_ref_search.iter() {
                let nr = mi_row as isize + dr;
                let nc = mi_col as isize + dc;
                if nr >= 0
                    && nc >= self.tile_mi_col_start as isize
                    && (nr as usize) < self.mi_rows
                    && (nc as usize) < self.tile_mi_col_end
                {
                    let idx = (nr as usize) * self.mi_cols + (nc as usize);
                    let cand_ref = if !self.ref_mi.is_empty() {
                        self.ref_mi[idx]
                    } else {
                        1
                    };
                    if cand_ref != chosen_ref && cand_ref != 0 {
                        let mut cand = (
                            i32::from(self.mv_row_mi[idx]),
                            i32::from(self.mv_col_mi[idx]),
                        );
                        let cr = cand_ref.saturating_sub(1).min(2) as usize;
                        let rf = chosen_ref.saturating_sub(1).min(2) as usize;
                        if self.ref_sign_bias[cr] != self.ref_sign_bias[rf] {
                            cand = (-cand.0, -cand.1);
                        }
                        if refmv_count == 0 {
                            mv_list[0] = cand;
                            refmv_count = 1;
                        } else if cand != mv_list[0] {
                            mv_list[1] = cand;
                            refmv_count = 2;
                            done = true;
                            break;
                        }
                    }
                    // Compound neighbors also expose ref_frame[1] = ALTREF (mv[1])
                    // to libvpx's IF_DIFF_REF_FRAME_ADD_MV loop.
                    if self.hybrid_ref_mode
                        && !self.hybrid_compound_mi.is_empty()
                        && self.hybrid_compound_mi[idx]
                        && chosen_ref != 3
                    {
                        let mut cand = if !self.mv1_row_mi.is_empty() {
                            (
                                i32::from(self.mv1_row_mi[idx]),
                                i32::from(self.mv1_col_mi[idx]),
                            )
                        } else {
                            (0, 0)
                        };
                        let rf = chosen_ref.saturating_sub(1).min(2) as usize;
                        if self.ref_sign_bias[2] != self.ref_sign_bias[rf] {
                            cand = (-cand.0, -cand.1);
                        }
                        if refmv_count == 0 {
                            mv_list[0] = cand;
                            refmv_count = 1;
                        } else if cand != mv_list[0] {
                            mv_list[1] = cand;
                            refmv_count = 2;
                            done = true;
                            break;
                        }
                    }
                }
            }
        }
        // Decoder tail: "Since we still don't have a candidate we'll try the
        // last frame" — negated-by-bias prev-frame MVs when the spatial search
        // produced nothing. Only reached when `different_ref_found` produced
        // fewer than two candidates (the decoder's tail is unconditional in
        // code but ADD_MV_REF_LIST_EB skips duplicates).
        if !done && !self.comp_ref_mode {
            if let Some(pf) = pfs {
                if !pf.ref_mi.is_empty() && pf_idx < pf.ref_mi.len() {
                    let pref0 = pf.ref_mi[pf_idx];
                    let rf = chosen_ref.saturating_sub(1).min(2) as usize;
                    if pref0 != chosen_ref && pref0 > 0 {
                        let mut cand = (
                            i32::from(pf.mv_row_mi[pf_idx]),
                            i32::from(pf.mv_col_mi[pf_idx]),
                        );
                        let cr = pref0.saturating_sub(1).min(2) as usize;
                        if self.ref_sign_bias[cr] != self.ref_sign_bias[rf] {
                            cand = (-cand.0, -cand.1);
                        }
                        if refmv_count == 0 {
                            mv_list[0] = cand;
                            refmv_count = 1;
                        } else if refmv_count == 1 && cand != mv_list[0] {
                            mv_list[1] = cand;
                            refmv_count = 2;
                        }
                    }
                    if self.hybrid_ref_mode
                        && pf.compound_mi.get(pf_idx) == Some(&true)
                        && chosen_ref != 3
                    {
                        let mut cand = if !pf.mv1_row_mi.is_empty() {
                            (
                                i32::from(pf.mv1_row_mi[pf_idx]),
                                i32::from(pf.mv1_col_mi[pf_idx]),
                            )
                        } else {
                            (
                                -i32::from(pf.mv_row_mi[pf_idx]),
                                -i32::from(pf.mv_col_mi[pf_idx]),
                            )
                        };
                        if self.ref_sign_bias[2] != self.ref_sign_bias[rf] {
                            cand = (-cand.0, -cand.1);
                        }
                        if refmv_count == 0 {
                            mv_list[0] = cand;
                        } else if refmv_count == 1 && cand != mv_list[0] {
                            mv_list[1] = cand;
                        }
                    }
                }
            }
        }
        let mode_ctx = COUNTER_TO_CTX[context_counter];
        let mv_border = 16 << 3;
        let min_r = -(mi_row as i32 * 64) - mv_border;
        let max_r = (self.mi_rows as i32 - (mi_row + h_mi) as i32) * 64 + mv_border;
        let min_c = -(mi_col as i32 * 64) - mv_border;
        let max_c = (self.mi_cols as i32 - (mi_col + w_mi) as i32) * 64 + mv_border;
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
    pub(super) fn eval_mv_sad_e8(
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
            let y_start = y0 as isize + fy;
            let x_start = x0 as isize + fx;
            if y_start >= 0
                && x_start >= 0
                && (y_start as usize) + blk_h_px <= ref_h
                && (x_start as usize) + blk_w_px <= ref_w
            {
                let mut o_off = y0 * self.y_stride + x0;
                let mut r_off = (y_start as usize) * self.y_stride + x_start as usize;
                let mut sad = 0u32;
                for _ in 0..blk_h_px {
                    sad += crate::me::sad_row_chunked(
                        &self.y_plane[o_off..o_off + blk_w_px],
                        &ref_y[r_off..r_off + blk_w_px],
                    );
                    o_off += self.y_stride;
                    r_off += self.y_stride;
                }
                return sad;
            }
            let mut sad = 0u32;
            for r in 0..blk_h_px {
                let yy = (y_start + r as isize).clamp(0, ref_h as isize - 1) as usize;
                let o_row = &self.y_plane[(y0 + r) * self.y_stride + x0..][..blk_w_px];
                let r_base = yy * self.y_stride;
                for (c, &a) in o_row.iter().enumerate() {
                    let xx = (x_start + c as isize).clamp(0, ref_w as isize - 1) as usize;
                    sad += u32::from(a.abs_diff(ref_y[r_base + xx]));
                }
            }
            return sad;
        }
        let run = |p_slice: &mut [u8]| -> u32 {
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
                sad += crate::me::sad_row_chunked(o_row, p_row);
            }
            sad
        };
        let n = blk_w_px * blk_h_px;
        if n <= 16 * 16 {
            let mut buf = [0u8; 16 * 16];
            run(&mut buf[..n])
        } else if n <= 32 * 32 {
            let mut buf = [0u8; 32 * 32];
            run(&mut buf[..n])
        } else {
            let mut buf = [0u8; 64 * 64];
            run(&mut buf[..n])
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pick_mv_int_for_split(
        &mut self,
        ref_y: &[u8],
        mi_row: usize,
        mi_col: usize,
        bs_mi: usize,
        blk_w_px: usize,
        blk_h_px: usize,
        nearest_mv_e8: (i32, i32),
        lambda_sad: u32,
    ) -> (isize, isize, u32) {
        let slot = mv_sb_slot(mi_row, mi_col, bs_mi);
        let ((dy, dx), best_sad, zero_sad) = match self.int_mv_sb_cache[slot] {
            Some(c) if c.nearest == nearest_mv_e8 => (c.mv_px, c.best_sad, c.zero_sad),
            _ => {
                let seed_px = (
                    (nearest_mv_e8.0 / 8) as isize,
                    (nearest_mv_e8.1 / 8) as isize,
                );
                let res = crate::me::diamond_search_even_pel_seeded(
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
                    nearest_mv_e8,
                    lambda_sad,
                );
                self.int_mv_sb_cache[slot] = Some(CachedIntMv {
                    nearest: nearest_mv_e8,
                    mv_px: res.0,
                    best_sad: res.1,
                    zero_sad: res.2,
                });
                res
            }
        };
        if zero_sad == 0 {
            return (0, 0, 0);
        }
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
        if (dy != 0 || dx != 0) && int_cost < zero_cost {
            (dy * 16, dx * 16, best_sad)
        } else {
            (0, 0, zero_sad)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pick_mv_for_ref_with_int(
        &self,
        ref_y: &[u8],
        mi_row: usize,
        mi_col: usize,
        blk_w_px: usize,
        blk_h_px: usize,
        nearest_mv_e8: (i32, i32),
        lambda_sad: u32,
        cached_int: Option<CachedIntMv>,
    ) -> (isize, isize, u32) {
        let ((dy, dx), best_sad, zero_sad) = if let Some(c) = cached_int {
            (c.mv_px, c.best_sad, c.zero_sad)
        } else {
            let seed_px = (
                (nearest_mv_e8.0 / 8) as isize,
                (nearest_mv_e8.1 / 8) as isize,
            );
            crate::me::diamond_search_even_pel_seeded(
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
                nearest_mv_e8,
                lambda_sad,
            )
        };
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn pick_mv_for_ref(
        &self,
        ref_y: &[u8],
        mi_row: usize,
        mi_col: usize,
        blk_w_px: usize,
        blk_h_px: usize,
        nearest_mv_e8: (i32, i32),
        lambda_sad: u32,
    ) -> (isize, isize, u32) {
        self.pick_mv_for_ref_with_int(
            ref_y,
            mi_row,
            mi_col,
            blk_w_px,
            blk_h_px,
            nearest_mv_e8,
            lambda_sad,
            None,
        )
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn ref_planes(
        &self,
        ref_id: u8,
    ) -> (Option<&'a [u8]>, Option<&'a [u8]>, Option<&'a [u8]>) {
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

    #[allow(dead_code)]
    pub(super) fn encode_block(&mut self, mi_row: usize, mi_col: usize, bs_mi: usize, _bsl: u8) {
        self.encode_block_wh(mi_row, mi_col, bs_mi, bs_mi);
    }

    pub(super) fn encode_block_wh(
        &mut self,
        mi_row: usize,
        mi_col: usize,
        w_mi: usize,
        h_mi: usize,
    ) {
        let min_mi = w_mi.min(h_mi);
        let w_bsl = w_mi.trailing_zeros() as u8;
        let h_bsl = h_mi.trailing_zeros() as u8;
        let r_in_sb = mi_row % 8;
        let end_col = (mi_col + w_mi).min(self.mi_cols);
        let end_r_in_sb = (r_in_sb + h_mi).min(8);
        self.above_part[mi_col..end_col].fill(w_bsl);
        self.left_part[r_in_sb..end_r_in_sb].fill(h_bsl);

        let y_blocks_w = (w_mi * 2).min((self.mi_cols - mi_col) * 2);
        let y_blocks_h = (h_mi * 2).min((self.mi_rows - mi_row) * 2);
        let uv_blocks_w = w_mi.min(self.mi_cols - mi_col);
        let uv_blocks_h = h_mi.min(self.mi_rows - mi_row);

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
            self.block_is_compound = cache.hybrid_compound.get(blk_i).copied().unwrap_or(false);
            self.block_mv1 = cache.hybrid_mv1.get(blk_i).copied().unwrap_or((0, 0));
            let (ym, uvm) = if blk_i < cache.modes.len() {
                cache.modes[blk_i]
            } else {
                (crate::intra::INTRA_DC, crate::intra::INTRA_DC)
            };
            cache.blk_idx += 1;
            let use_y_32 = tx_code == 3 && self.q_idx > 0 && min_mi >= 4;
            let use_uv_32 = use_y_32 && min_mi >= 8;
            let use_y_16 = !use_y_32 && tx_code == 2 && self.q_idx > 0 && min_mi >= 2;
            let use_uv_16 = !use_uv_32 && (use_y_32 || use_y_16) && min_mi >= 4;
            let use_y_8 = !use_y_32
                && !use_y_16
                && (self.tx_8x8 || self.tx_16x16 || self.tx_32x32 || self.tx_select)
                && self.q_idx > 0;
            let use_uv_8 = !use_uv_32
                && !use_uv_16
                && (self.tx_8x8 || self.tx_16x16 || self.tx_32x32 || self.tx_select)
                && self.q_idx > 0
                && min_mi >= 2;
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
                let lambda_sad = ((ac_q * ME_LAMBDA_SAD_PCT) / 100).max(1);
                let (mut best_my, mut best_mx, mut best_sad) = if do_me {
                    let (_, nearest_last, _) = self.find_ref_mvs(mi_row, mi_col, w_mi, h_mi, 1);
                    self.pick_mv_last_cached(
                        py,
                        mi_row,
                        mi_col,
                        min_mi,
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
                let (last_my, last_mx) = (best_my, best_mx);
                let mut alt_mv: Option<(isize, isize)> = None;
                let mut best_ref = 1u8;
                let mut best_ref_cost = best_sad.saturating_add(lambda_sad);
                if self.multi_ref_active {
                    // Single-reference VP9 coding tree: LAST = 1 bit (p1=0),
                    // GOLDEN = 2 bits (p1=1, p2=0), ALTREF = 2 bits (p1=1, p2=1).
                    let cand_ref_pen = lambda_sad.saturating_mul(2);
                    for (cand_ref, ref_opt) in [(2u8, self.golden_y), (3u8, self.altref_y)] {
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
                            let z_cost = z_sad.saturating_add(cand_ref_pen);
                            if cand_ref == 3 && alt_mv.is_none() {
                                alt_mv = Some((0, 0));
                            }
                            if z_cost < best_ref_cost {
                                best_ref_cost = z_cost;
                                best_sad = z_sad;
                                best_my = 0;
                                best_mx = 0;
                                best_ref = cand_ref;
                            }
                            if do_me && z_sad <= last_sad.saturating_mul(3) / 2 + 512 {
                                let (_, nearest_cand, _) =
                                    self.find_ref_mvs(mi_row, mi_col, w_mi, h_mi, cand_ref);
                                let (cy, cx, csad) = self.pick_mv_for_ref(
                                    ry_ref,
                                    mi_row,
                                    mi_col,
                                    blk_w_px,
                                    blk_h_px,
                                    nearest_cand,
                                    lambda_sad,
                                );
                                if cand_ref == 3 {
                                    alt_mv = Some((cy, cx));
                                }
                                let c_cost = csad.saturating_add(cand_ref_pen);
                                if c_cost < best_ref_cost {
                                    best_ref_cost = c_cost;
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
                            self.find_ref_mvs(mi_row, mi_col, w_mi, h_mi, best_ref);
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
                if RECT_TEST_HOOK_USERS.load(std::sync::atomic::Ordering::Relaxed) != 0 {
                    if let Some((ir, ic)) = FORCE_INTRA_AT.with(|c| c.get()) {
                        if mi_row == ir && mi_col == ic && w_mi == 1 && h_mi == 1 {
                            chosen_r = 0;
                            best_my = 0;
                            best_mx = 0;
                        }
                    }
                }
                if self.allow_intra_fallback && do_me && !self.comp_ref_mode {
                    if let Some(ry) = self.rec_y.as_deref() {
                        let x0 = mi_col * 8;
                        let y0 = mi_row * 8;
                        let dc = crate::intra::dc_pred_n_tile(
                            ry,
                            self.y_stride,
                            x0,
                            y0,
                            blk_w_px.min(blk_h_px),
                            self.tile_mi_col_start * 8,
                        );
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
                                self.find_ref_mvs(mi_row, mi_col, w_mi, h_mi, best_ref);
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
                // Hybrid REFERENCE_MODE_SELECT: try per-block compound (LAST+ALTREF).
                // The decoder blends LAST@mv0 with ALTREF@-mv0 (opposite sign
                // bias), where mv0 is the decoded MV (ZEROMV = NEARESTMV
                // candidate). We predict from a precomputed pointwise average
                // plane (LAST+ALTREF+1)>>1, which equals that blend only when
                // mv0 = (0,0): both the block MV and the NEARESTMV candidate
                // must be zero (any nonzero NEARESTMV would make the decoder
                // predict LAST@mv0 / ALT@-mv0 at points the avg plane cannot
                // represent). This also sidesteps prev_frame_mvs divergence
                // for compound blocks.
                self.block_is_compound = false;
                self.block_mv1 = (0, 0);
                let nearest_zero = {
                    let (_, nl, _) = self.find_ref_mvs(mi_row, mi_col, w_mi, h_mi, 1);
                    nl == (0, 0)
                };
                if let (true, Some(avg_y)) = (
                    self.hybrid_ref_mode
                        && chosen_r != 0
                        && best_my == 0
                        && best_mx == 0
                        && nearest_zero
                        && !self.comp_ref_mode,
                    self.hybrid_avg_y,
                ) {
                    let last_sad =
                        self.eval_mv_sad_e8(py, mi_row, mi_col, blk_w_px, blk_h_px, 0, 0);
                    let comp_sad =
                        self.eval_mv_sad_e8(avg_y, mi_row, mi_col, blk_w_px, blk_h_px, 0, 0);
                    // single ZEROMV: comp bit(1) + ref bits(2) + ZEROMV(1)
                    let single_cost = last_sad.saturating_add(lambda_sad.saturating_mul(4));
                    // compound ZEROMV: comp bit(1) + comp_ref bit(1) + ZEROMV(1)
                    let comp_cost = comp_sad.saturating_add(lambda_sad.saturating_mul(3));
                    self.block_is_compound = comp_cost < single_cost;
                    if self.block_is_compound {
                        chosen_r = 1;
                    }
                }
                // Non-ZEROMV hybrid compound (LAST@mv0 + ALTREF@mv1) for >=16x16 blocks
                // (where chroma is >=8x8 so TX_8X8/16X16/32X32 compound paths cover Y/U/V).
                // Evaluates (last_mv, alt_mv) as well as 0-MV-bit (nearest_0, nearest_1)
                // and (near_0, near_1) candidates.
                if let (true, Some(alt_y)) = (
                    !self.block_is_compound
                        && self.hybrid_ref_mode
                        && !self.comp_ref_mode
                        && (self.tx_8x8 || self.tx_select)
                        && self.q_idx > 0
                        && do_me
                        && chosen_r != 0
                        && min_mi >= 2,
                    self.altref_y,
                ) {
                    let (_, near0_lst, near0_alt_unused) =
                        self.find_ref_mvs(mi_row, mi_col, w_mi, h_mi, 1);
                    let (_, near1_lst, near1_alt) =
                        self.find_ref_mvs(mi_row, mi_col, w_mi, h_mi, 3);
                    let mut cands: [((isize, isize), (isize, isize)); 3] = [
                        ((0, 0), (0, 0)),
                        (
                            (near0_lst.0 as isize * 2, near0_lst.1 as isize * 2),
                            (near1_lst.0 as isize * 2, near1_lst.1 as isize * 2),
                        ),
                        (
                            (
                                near0_alt_unused.0 as isize * 2,
                                near0_alt_unused.1 as isize * 2,
                            ),
                            (near1_alt.0 as isize * 2, near1_alt.1 as isize * 2),
                        ),
                    ];
                    let mut n_cands = 3usize;
                    if let Some((alt_my, alt_mx)) = alt_mv {
                        cands[0] = ((last_my, last_mx), (alt_my, alt_mx));
                    } else {
                        cands[0] = cands[1];
                        cands[1] = cands[2];
                        n_cands = 2;
                    }
                    // Estimate single-ref cost for the winning single ref once.
                    let (_, sn0, sn1) = self.find_ref_mvs(mi_row, mi_col, w_mi, h_mi, chosen_r);
                    let s_r8 = (best_my / 2) as i32;
                    let s_c8 = (best_mx / 2) as i32;
                    let s_ref_bits = if chosen_r == 1 { 2u32 } else { 3u32 };
                    let s_mode_bits = if s_r8 == 0 && s_c8 == 0 {
                        1u32
                    } else if (s_r8, s_c8) == sn0 {
                        2u32
                    } else if (s_r8, s_c8) == sn1 {
                        3u32
                    } else {
                        3 + crate::me::est_mv_diff_bits(s_r8 - sn0.0, s_c8 - sn0.1)
                    };
                    let s_sad = self.ref_planes(chosen_r).0.map_or(u32::MAX, |rp| {
                        self.eval_mv_sad_e8(rp, mi_row, mi_col, blk_w_px, blk_h_px, s_r8, s_c8)
                    });
                    let single_cost =
                        s_sad.saturating_add(lambda_sad.saturating_mul(s_ref_bits + s_mode_bits));
                    let mut best_comp_cost = single_cost;
                    let mut best_comp: Option<((isize, isize), (isize, isize))> = None;
                    let x0 = mi_col * 8;
                    let y0 = mi_row * 8;
                    let bw8 = blk_w_px / 8;
                    let bh8 = blk_h_px / 8;
                    let mut p0 = [0u8; 64];
                    let mut p1 = [0u8; 64];
                    for ci in 0..n_cands {
                        let (mv0, mv1) = cands[ci];
                        if mv0 == (0, 0) && mv1 == (0, 0) {
                            continue;
                        }
                        if cands[..ci].contains(&(mv0, mv1)) {
                            continue;
                        }
                        let mv0_r8 = (mv0.0 / 2) as i32;
                        let mv0_c8 = (mv0.1 / 2) as i32;
                        let mv1_r8 = (mv1.0 / 2) as i32;
                        let mv1_c8 = (mv1.1 / 2) as i32;
                        let c_bits =
                            if (mv0_r8, mv0_c8) == near0_lst && (mv1_r8, mv1_c8) == near1_lst {
                                2u32
                            } else if (mv0_r8, mv0_c8) == near0_alt_unused
                                && (mv1_r8, mv1_c8) == near1_alt
                            {
                                3u32
                            } else {
                                3 + crate::me::est_mv_diff_bits(
                                    mv0_r8 - near0_lst.0,
                                    mv0_c8 - near0_lst.1,
                                ) + crate::me::est_mv_diff_bits(
                                    mv1_r8 - near1_lst.0,
                                    mv1_c8 - near1_lst.1,
                                )
                            };
                        let pen = lambda_sad.saturating_mul(2 + c_bits);
                        if pen >= best_comp_cost {
                            continue;
                        }
                        let mut comp_sad = 0u32;
                        let limit = best_comp_cost - pen;
                        'blk: for by in 0..bh8 {
                            let py0 = y0 + by * 8;
                            for bx in 0..bw8 {
                                let px0 = x0 + bx * 8;
                                crate::me::inter_predict_fast_8x8(
                                    py,
                                    self.y_stride,
                                    self.y_stride,
                                    self.mi_rows * 8,
                                    px0,
                                    py0,
                                    mv0.0,
                                    mv0.1,
                                    &mut p0,
                                );
                                crate::me::inter_predict_fast_8x8(
                                    alt_y,
                                    self.y_stride,
                                    self.y_stride,
                                    self.mi_rows * 8,
                                    px0,
                                    py0,
                                    mv1.0,
                                    mv1.1,
                                    &mut p1,
                                );
                                for r in 0..8 {
                                    let o_off = (py0 + r) * self.y_stride + px0;
                                    let o_row = &self.y_plane[o_off..o_off + 8];
                                    let d = r * 8;
                                    for (c, &ov) in o_row.iter().enumerate() {
                                        let i = d + c;
                                        let pv =
                                            ((u16::from(p0[i]) + u16::from(p1[i]) + 1) >> 1) as i32;
                                        comp_sad += (i32::from(ov) - pv).unsigned_abs();
                                    }
                                    if comp_sad >= limit {
                                        break 'blk;
                                    }
                                }
                            }
                        }
                        let comp_cost = comp_sad.saturating_add(pen);
                        if comp_cost < best_comp_cost {
                            best_comp_cost = comp_cost;
                            best_comp = Some((mv0, mv1));
                        }
                    }
                    if let Some((mv0, mut mv1)) = best_comp {
                        // Joint residual-driven refinement: test a 1-pel (±16 Q4) 4-neighbor
                        // diamond for mv1 with mv0 fixed (and only on winning compound blocks).
                        const DIRS: [(isize, isize); 4] = [(-16, 0), (16, 0), (0, -16), (0, 16)];
                        let mv0_r8 = (mv0.0 / 2) as i32;
                        let mv0_c8 = (mv0.1 / 2) as i32;
                        let mut cur_mv1 = mv1;
                        let mut cur_cost = best_comp_cost;
                        // Up to COMPOUND_MV1_REFINE_STEPS greedy steps; stops immediately when no neighbor improves.
                        for _ in 0..COMPOUND_MV1_REFINE_STEPS {
                            let mut improved = false;
                            for &(dy, dx) in &DIRS {
                                let ny = cur_mv1.0 + dy;
                                let nx = cur_mv1.1 + dx;
                                // Keep within safe VP9 1/8-pel MV range.
                                if ny.abs() > COMPOUND_MV1_MAX_Q4 || nx.abs() > COMPOUND_MV1_MAX_Q4
                                {
                                    continue;
                                }
                                let mv1_r8 = (ny / 2) as i32;
                                let mv1_c8 = (nx / 2) as i32;
                                let c_bits = if (mv0_r8, mv0_c8) == near0_lst
                                    && (mv1_r8, mv1_c8) == near1_lst
                                {
                                    2u32
                                } else if (mv0_r8, mv0_c8) == near0_alt_unused
                                    && (mv1_r8, mv1_c8) == near1_alt
                                {
                                    3u32
                                } else {
                                    3 + crate::me::est_mv_diff_bits(
                                        mv0_r8 - near0_lst.0,
                                        mv0_c8 - near0_lst.1,
                                    ) + crate::me::est_mv_diff_bits(
                                        mv1_r8 - near1_lst.0,
                                        mv1_c8 - near1_lst.1,
                                    )
                                };
                                let pen = lambda_sad.saturating_mul(2 + c_bits);
                                if pen >= cur_cost {
                                    continue;
                                }
                                let limit = cur_cost - pen;
                                let mut sad = 0u32;
                                'rf: for by in 0..bh8 {
                                    let py0 = y0 + by * 8;
                                    for bx in 0..bw8 {
                                        let px0 = x0 + bx * 8;
                                        crate::me::inter_predict_fast_8x8(
                                            py,
                                            self.y_stride,
                                            self.y_stride,
                                            self.mi_rows * 8,
                                            px0,
                                            py0,
                                            mv0.0,
                                            mv0.1,
                                            &mut p0,
                                        );
                                        crate::me::inter_predict_fast_8x8(
                                            alt_y,
                                            self.y_stride,
                                            self.y_stride,
                                            self.mi_rows * 8,
                                            px0,
                                            py0,
                                            ny,
                                            nx,
                                            &mut p1,
                                        );
                                        for r in 0..8 {
                                            let o_off = (py0 + r) * self.y_stride + px0;
                                            let o_row = &self.y_plane[o_off..o_off + 8];
                                            let d = r * 8;
                                            for (c, &ov) in o_row.iter().enumerate() {
                                                let i = d + c;
                                                let pv = ((u16::from(p0[i]) + u16::from(p1[i]) + 1)
                                                    >> 1)
                                                    as i32;
                                                sad += (i32::from(ov) - pv).unsigned_abs();
                                            }
                                            if sad >= limit {
                                                break 'rf;
                                            }
                                        }
                                    }
                                }
                                let cost = sad.saturating_add(pen);
                                if cost < cur_cost {
                                    cur_cost = cost;
                                    mv1 = (ny, nx);
                                    improved = true;
                                }
                            }
                            if !improved {
                                break;
                            }
                            cur_mv1 = mv1;
                        }
                        self.block_is_compound = true;
                        self.block_mv1 = mv1;
                        best_my = mv0.0;
                        best_mx = mv0.1;
                        chosen_r = 1;
                    }
                }
                (best_my, best_mx, chosen_r)
            } else {
                (0, 0, 1u8)
            };
            let (sel_py, sel_pu, sel_pv) = if chosen_ref == 0 {
                (None, None, None)
            } else if self.block_is_compound {
                (self.hybrid_avg_y, self.hybrid_avg_u, self.hybrid_avg_v)
            } else {
                self.ref_planes(chosen_ref)
            };
            let use_y_32 = if self.tx_select && self.q_idx > 0 && min_mi >= 4 {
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
                self.tx_32x32 && self.q_idx > 0 && min_mi >= 4
            };
            let use_uv_32 = use_y_32 && min_mi >= 8;
            let use_y_16 = if use_y_32 {
                false
            } else if self.tx_select && self.q_idx > 0 && min_mi >= 2 {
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
                (self.tx_16x16 || self.tx_32x32) && self.q_idx > 0 && min_mi >= 2
            };
            let use_uv_16 = !use_uv_32 && (use_y_32 || use_y_16) && min_mi >= 4;
            let use_y_8 = !use_y_32
                && !use_y_16
                && (self.tx_8x8 || self.tx_16x16 || self.tx_32x32 || self.tx_select)
                && self.q_idx > 0;
            let use_uv_8 = !use_uv_32
                && !use_uv_16
                && (self.tx_8x8 || self.tx_16x16 || self.tx_32x32 || self.tx_select)
                && self.q_idx > 0
                && min_mi >= 2;
            let block_q = self.block_q_idx(mi_row, mi_col);
            let (ny, nu, nv, flag, ym, uvm) = if let (true, Some(ry), Some(ru), Some(rv)) = (
                self.q_idx > 0,
                self.rec_y.as_deref_mut(),
                self.rec_u.as_deref_mut(),
                self.rec_v.as_deref_mut(),
            ) {
                let (py, pu, pv, flag) =
                    if let (Some(py), Some(pu), Some(pv)) = (sel_py, sel_pu, sel_pv) {
                        (Some(py), Some(pu), Some(pv), 1usize)
                    } else {
                        (None, None, None, 0usize)
                    };
                let (ym, uvm) = if flag == 0 && !self.is_inter_frame && self.intra_modes {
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
                let is_nz_comp = self.block_is_compound
                    && (mv_y_q4 != 0 || mv_x_q4 != 0 || self.block_mv1 != (0, 0));
                let comp_y_refs = if is_nz_comp {
                    self.prev_y.zip(self.altref_y)
                } else {
                    None
                };
                let ny = if let (true, Some((ref0_y, ref1_y))) = (use_y_32, comp_y_refs) {
                    crate::tx32::compute_sb_lossy_coeffs_32x32_compound(
                        self.y_plane,
                        ry,
                        ref0_y,
                        ref1_y,
                        self.y_stride,
                        self.mi_rows * 8,
                        mi_col * 8,
                        mi_row * 8,
                        y_blocks_w / 8,
                        y_blocks_h / 8,
                        block_q,
                        block_q,
                        mv_y_q4,
                        mv_x_q4,
                        self.block_mv1.0,
                        self.block_mv1.1,
                        &mut self.y_coeffs_32,
                    )
                } else if use_y_32 {
                    crate::tx32::compute_sb_lossy_coeffs_32x32_mode_tile(
                        self.y_plane,
                        ry,
                        py,
                        self.y_stride,
                        self.mi_rows * 8,
                        mi_col * 8,
                        mi_row * 8,
                        y_blocks_w / 8,
                        y_blocks_h / 8,
                        block_q,
                        mv_y_q4,
                        mv_x_q4,
                        ym,
                        self.tile_mi_col_start * 8,
                        &mut self.y_coeffs_32,
                    )
                } else if let (true, Some((ref0_y, ref1_y))) = (use_y_16, comp_y_refs) {
                    crate::tx16::compute_sb_lossy_coeffs_16x16_compound(
                        self.y_plane,
                        ry,
                        ref0_y,
                        ref1_y,
                        self.y_stride,
                        self.mi_rows * 8,
                        mi_col * 8,
                        mi_row * 8,
                        y_blocks_w / 4,
                        y_blocks_h / 4,
                        block_q,
                        block_q,
                        mv_y_q4,
                        mv_x_q4,
                        self.block_mv1.0,
                        self.block_mv1.1,
                        &mut self.y_coeffs_16,
                    )
                } else if use_y_16 {
                    crate::tx16::compute_sb_lossy_coeffs_16x16_mode_tile(
                        self.y_plane,
                        ry,
                        py,
                        self.y_stride,
                        self.mi_rows * 8,
                        mi_col * 8,
                        mi_row * 8,
                        y_blocks_w / 4,
                        y_blocks_h / 4,
                        block_q,
                        mv_y_q4,
                        mv_x_q4,
                        ym,
                        self.tile_mi_col_start * 8,
                        &mut self.y_coeffs_16,
                    )
                } else if let (true, Some((ref0_y, ref1_y))) = (use_y_8, comp_y_refs) {
                    compute_sb_lossy_coeffs_8x8_compound(
                        self.y_plane,
                        ry,
                        ref0_y,
                        ref1_y,
                        self.y_stride,
                        self.mi_rows * 8,
                        mi_col * 8,
                        mi_row * 8,
                        y_blocks_w / 2,
                        y_blocks_h / 2,
                        block_q,
                        block_q,
                        mv_y_q4,
                        mv_x_q4,
                        self.block_mv1.0,
                        self.block_mv1.1,
                        &mut self.y_coeffs_8,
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
                        block_q,
                        mv_y_q4,
                        mv_x_q4,
                        ym,
                        true,
                        self.tile_mi_col_start * 8,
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
                        block_q,
                        mv_y_q4,
                        mv_x_q4,
                        ym,
                        self.tile_mi_col_start * 8,
                        &mut self.y_coeffs,
                    )
                };
                // 4:2:0 chroma Q4 MV = luma 1/8-pel MV numerically = luma Q4 / 2
                // (libvpx: chroma mv_q4 = luma_mv_1_8pel * 2; chroma pixels are
                // half-size so displacement is automatically halved).
                let (mv_cy_q4, mv_cx_q4) = (mv_y_q4.div_euclid(2), mv_x_q4.div_euclid(2));
                let uv_q_dc =
                    (i32::from(block_q) + i32::from(self.delta_q_uv_dc)).clamp(1, 255) as u8;
                let uv_q_ac =
                    (i32::from(block_q) + i32::from(self.delta_q_uv_ac)).clamp(1, 255) as u8;
                let comp_uv_refs = if is_nz_comp {
                    match (self.prev_u, self.prev_v, self.altref_u, self.altref_v) {
                        (Some(u0), Some(v0), Some(u1), Some(v1)) => Some((u0, v0, u1, v1)),
                        _ => None,
                    }
                } else {
                    None
                };
                let (nu, nv) = if let (true, Some((u0, v0, u1, v1))) = (use_uv_32, comp_uv_refs) {
                    let (mv1_cy_q4, mv1_cx_q4) = (
                        self.block_mv1.0.div_euclid(2),
                        self.block_mv1.1.div_euclid(2),
                    );
                    (
                        crate::tx32::compute_sb_lossy_coeffs_32x32_compound(
                            self.u_plane,
                            ru,
                            u0,
                            u1,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 8,
                            uv_blocks_h / 8,
                            uv_q_dc,
                            uv_q_ac,
                            mv_cy_q4,
                            mv_cx_q4,
                            mv1_cy_q4,
                            mv1_cx_q4,
                            &mut self.u_coeffs_32,
                        ),
                        crate::tx32::compute_sb_lossy_coeffs_32x32_compound(
                            self.v_plane,
                            rv,
                            v0,
                            v1,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 8,
                            uv_blocks_h / 8,
                            uv_q_dc,
                            uv_q_ac,
                            mv_cy_q4,
                            mv_cx_q4,
                            mv1_cy_q4,
                            mv1_cx_q4,
                            &mut self.v_coeffs_32,
                        ),
                    )
                } else if use_uv_32 {
                    (
                        crate::tx32::compute_sb_lossy_coeffs_32x32_mode_tile_q(
                            self.u_plane,
                            ru,
                            pu,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 8,
                            uv_blocks_h / 8,
                            uv_q_dc,
                            uv_q_ac,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            self.tile_mi_col_start * 4,
                            &mut self.u_coeffs_32,
                        ),
                        crate::tx32::compute_sb_lossy_coeffs_32x32_mode_tile_q(
                            self.v_plane,
                            rv,
                            pv,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 8,
                            uv_blocks_h / 8,
                            uv_q_dc,
                            uv_q_ac,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            self.tile_mi_col_start * 4,
                            &mut self.v_coeffs_32,
                        ),
                    )
                } else if let (true, Some((u0, v0, u1, v1))) = (use_uv_16, comp_uv_refs) {
                    let (mv1_cy_q4, mv1_cx_q4) = (
                        self.block_mv1.0.div_euclid(2),
                        self.block_mv1.1.div_euclid(2),
                    );
                    (
                        crate::tx16::compute_sb_lossy_coeffs_16x16_compound(
                            self.u_plane,
                            ru,
                            u0,
                            u1,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 4,
                            uv_blocks_h / 4,
                            uv_q_dc,
                            uv_q_ac,
                            mv_cy_q4,
                            mv_cx_q4,
                            mv1_cy_q4,
                            mv1_cx_q4,
                            &mut self.u_coeffs_16,
                        ),
                        crate::tx16::compute_sb_lossy_coeffs_16x16_compound(
                            self.v_plane,
                            rv,
                            v0,
                            v1,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 4,
                            uv_blocks_h / 4,
                            uv_q_dc,
                            uv_q_ac,
                            mv_cy_q4,
                            mv_cx_q4,
                            mv1_cy_q4,
                            mv1_cx_q4,
                            &mut self.v_coeffs_16,
                        ),
                    )
                } else if use_uv_16 {
                    (
                        crate::tx16::compute_sb_lossy_coeffs_16x16_mode_tile_q(
                            self.u_plane,
                            ru,
                            pu,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 4,
                            uv_blocks_h / 4,
                            uv_q_dc,
                            uv_q_ac,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            self.tile_mi_col_start * 4,
                            &mut self.u_coeffs_16,
                        ),
                        crate::tx16::compute_sb_lossy_coeffs_16x16_mode_tile_q(
                            self.v_plane,
                            rv,
                            pv,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 4,
                            uv_blocks_h / 4,
                            uv_q_dc,
                            uv_q_ac,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            self.tile_mi_col_start * 4,
                            &mut self.v_coeffs_16,
                        ),
                    )
                } else if let (true, Some((u0, v0, u1, v1))) = (use_uv_8, comp_uv_refs) {
                    let (mv1_cy_q4, mv1_cx_q4) = (
                        self.block_mv1.0.div_euclid(2),
                        self.block_mv1.1.div_euclid(2),
                    );
                    (
                        compute_sb_lossy_coeffs_8x8_compound(
                            self.u_plane,
                            ru,
                            u0,
                            u1,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 2,
                            uv_blocks_h / 2,
                            uv_q_dc,
                            uv_q_ac,
                            mv_cy_q4,
                            mv_cx_q4,
                            mv1_cy_q4,
                            mv1_cx_q4,
                            &mut self.u_coeffs_8,
                        ),
                        compute_sb_lossy_coeffs_8x8_compound(
                            self.v_plane,
                            rv,
                            v0,
                            v1,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 2,
                            uv_blocks_h / 2,
                            uv_q_dc,
                            uv_q_ac,
                            mv_cy_q4,
                            mv_cx_q4,
                            mv1_cy_q4,
                            mv1_cx_q4,
                            &mut self.v_coeffs_8,
                        ),
                    )
                } else if use_uv_8 {
                    (
                        compute_sb_lossy_coeffs_8x8_mode_q(
                            self.u_plane,
                            ru,
                            pu,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 2,
                            uv_blocks_h / 2,
                            uv_q_dc,
                            uv_q_ac,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            false,
                            self.tile_mi_col_start * 4,
                            &mut self.u_coeffs_8,
                        ),
                        compute_sb_lossy_coeffs_8x8_mode_q(
                            self.v_plane,
                            rv,
                            pv,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w / 2,
                            uv_blocks_h / 2,
                            uv_q_dc,
                            uv_q_ac,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            false,
                            self.tile_mi_col_start * 4,
                            &mut self.v_coeffs_8,
                        ),
                    )
                } else {
                    (
                        compute_sb_lossy_coeffs_mode_q(
                            self.u_plane,
                            ru,
                            pu,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w,
                            uv_blocks_h,
                            uv_q_dc,
                            uv_q_ac,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            self.tile_mi_col_start * 4,
                            &mut self.u_coeffs,
                        ),
                        compute_sb_lossy_coeffs_mode_q(
                            self.v_plane,
                            rv,
                            pv,
                            self.uv_stride,
                            self.mi_rows * 4,
                            mi_col * 4,
                            mi_row * 4,
                            uv_blocks_w,
                            uv_blocks_h,
                            uv_q_dc,
                            uv_q_ac,
                            mv_cy_q4,
                            mv_cx_q4,
                            uvm,
                            self.tile_mi_col_start * 4,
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
                if self.hybrid_ref_mode {
                    cache.hybrid_compound.push(self.block_is_compound);
                    cache.hybrid_mv1.push(self.block_mv1);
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
        if !self.seg_id_mi.is_empty() {
            let sid = self.seg_id_at(mi_row, mi_col);
            self.write_segment_id(sid);
        }
        let skip = !(nz_y || nz_u || nz_v);
        let a_skip = if mi_row > 0 {
            self.above_skip[mi_col]
        } else {
            0
        };
        let l_skip = if mi_col > self.tile_mi_col_start {
            self.left_skip[r_in_sb]
        } else {
            0
        };
        let skip_ctx = usize::from(a_skip + l_skip);
        self.tile.write_bool(self.skip_probs[skip_ctx], skip);
        if !self.bs_mi_map.is_empty() {
            let max_r = (mi_row + h_mi).min(self.mi_rows);
            let max_c = (mi_col + w_mi).min(self.mi_cols);
            let packed = crate::loopfilter::pack_wh(w_mi, h_mi);
            for r in mi_row..max_r {
                let row_off = r * self.mi_cols;
                self.bs_mi_map[row_off + mi_col..row_off + max_c].fill(packed);
            }
        }
        if !self.skip_mi.is_empty() {
            let max_r = (mi_row + h_mi).min(self.mi_rows);
            let max_c = (mi_col + w_mi).min(self.mi_cols);
            for r in mi_row..max_r {
                let row_off = r * self.mi_cols;
                self.skip_mi[row_off + mi_col..row_off + max_c].fill(skip);
            }
        }
        if is_inter_flag == 0 && !self.is_inter_frame && self.tx_select {
            self.write_selected_tx_size(mi_row, mi_col, w_mi, h_mi, tx_size_val);
        }
        if !self.tx_size_mi.is_empty() {
            let max_r = (mi_row + h_mi).min(self.mi_rows);
            let max_c = (mi_col + w_mi).min(self.mi_cols);
            for r in mi_row..max_r {
                let row_off = r * self.mi_cols;
                self.tx_size_mi[row_off + mi_col..row_off + max_c].fill(tx_size_val);
            }
        }

        let is_inter_ctx = if self.is_inter_frame {
            let has_a = mi_row > 0;
            let has_l = mi_col > self.tile_mi_col_start;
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
                self.write_selected_tx_size(mi_row, mi_col, w_mi, h_mi, tx_size_val);
            }
            if self.comp_ref_mode {
                let above_ref = (mi_row > 0 && !self.ref_mi.is_empty())
                    .then(|| self.ref_mi[(mi_row - 1) * self.mi_cols + mi_col]);
                let left_ref = (mi_col > self.tile_mi_col_start && !self.ref_mi.is_empty())
                    .then(|| self.ref_mi[mi_row * self.mi_cols + mi_col - 1]);
                let ctx = comp_ref_ctx(above_ref, left_ref);
                self.tile
                    .write_bool(DEFAULT_COMP_REF_PROBS[ctx], chosen_ref == 2);
            } else if self.hybrid_ref_mode {
                // REFERENCE_MODE_SELECT (VP9 §6.4.11 read_block_reference_mode +
                // §6.4.12 read_ref_frames). Compound always pairs ALTREF (fixed)
                // with LAST (var bit 0) in our design.
                let view = |mi_r: usize, mi_c: usize| -> RefNeighborView {
                    let r = self.ref_mi[mi_r * self.mi_cols + mi_c];
                    if r == 0 {
                        INTRA_VIEW
                    } else if self.hybrid_compound_mi.is_empty() {
                        (true, false, r, r)
                    } else {
                        let c = self.hybrid_compound_mi[mi_r * self.mi_cols + mi_c];
                        (true, c, r, if c { 3 } else { r })
                    }
                };
                let above_view = (mi_row > 0).then(|| view(mi_row - 1, mi_col));
                let left_view = (mi_col > self.tile_mi_col_start).then(|| view(mi_row, mi_col - 1));
                let cctx = comp_inter_ctx(above_view, left_view);
                self.tile
                    .write_bool(self.comp_inter_probs[cctx], self.block_is_compound);
                self.comp_inter_counts[cctx][usize::from(self.block_is_compound)] += 1;
                if self.block_is_compound {
                    let rctx = comp_ref_ctx_full(above_view, left_view);
                    self.tile.write_bool(self.comp_ref_probs[rctx], false);
                    self.comp_ref_counts[rctx][0] += 1;
                } else {
                    let sctx1 = single_ref_ctx_p1_full(above_view, left_view);
                    let bit0 = chosen_ref != 1;
                    self.tile.write_bool(self.single_ref_probs[sctx1][0], bit0);
                    self.single_ref_counts[sctx1][0][usize::from(bit0)] += 1;
                    if bit0 {
                        let sctx2 = single_ref_ctx_p2_full(above_view, left_view);
                        let bit1 = chosen_ref == 3;
                        self.tile.write_bool(self.single_ref_probs[sctx2][1], bit1);
                        self.single_ref_counts[sctx2][1][usize::from(bit1)] += 1;
                    }
                }
            } else if self.multi_ref_active {
                let above_ref = (mi_row > 0 && !self.ref_mi.is_empty())
                    .then(|| self.ref_mi[(mi_row - 1) * self.mi_cols + mi_col]);
                let left_ref = (mi_col > self.tile_mi_col_start && !self.ref_mi.is_empty())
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
                let left_ref = (mi_col > self.tile_mi_col_start && !self.ref_mi.is_empty())
                    .then(|| self.ref_mi[mi_row * self.mi_cols + mi_col - 1]);
                let ref_ctx = if self.ref_mi.is_empty() {
                    match (mi_row > 0, mi_col > self.tile_mi_col_start) {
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
                self.find_ref_mvs(mi_row, mi_col, w_mi, h_mi, chosen_ref);
            let (_, nearest_mv1, near_mv1) = if self.block_is_compound {
                self.find_ref_mvs(mi_row, mi_col, w_mi, h_mi, 3)
            } else {
                (0, (0, 0), (0, 0))
            };
            // Cached MVs are already in Q4 (1/16-pel) units; 1/8-pel units for
            // entropy coding are Q4 / 2.
            let mv_r8 = (mv_y_q4 / 2) as i32;
            let mv_c8 = (mv_x_q4 / 2) as i32;
            let mv_cur = (mv_r8, mv_c8);
            let mv1_r8 = if self.block_is_compound {
                (self.block_mv1.0 / 2) as i32
            } else {
                0
            };
            let mv1_c8 = if self.block_is_compound {
                (self.block_mv1.1 / 2) as i32
            } else {
                0
            };
            let mv1_cur = (mv1_r8, mv1_c8);
            let mp = self.inter_mode_probs[mode_ctx];
            let chosen_mode = if self.block_is_compound {
                if mv_r8 == 0 && mv_c8 == 0 && mv1_r8 == 0 && mv1_c8 == 0 {
                    self.tile.write_bool(mp[0], false);
                    self.inter_mode_counts[mode_ctx][0][0] += 1;
                    0u8
                } else if mv_cur == nearest_mv && mv1_cur == nearest_mv1 {
                    self.tile.write_bool(mp[0], true);
                    self.tile.write_bool(mp[1], false);
                    self.inter_mode_counts[mode_ctx][0][1] += 1;
                    self.inter_mode_counts[mode_ctx][1][0] += 1;
                    1u8
                } else if mv_cur == near_mv && mv1_cur == near_mv1 {
                    self.tile.write_bool(mp[0], true);
                    self.tile.write_bool(mp[1], true);
                    self.tile.write_bool(mp[2], false);
                    self.inter_mode_counts[mode_ctx][0][1] += 1;
                    self.inter_mode_counts[mode_ctx][1][1] += 1;
                    self.inter_mode_counts[mode_ctx][2][0] += 1;
                    2u8
                } else {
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
                        crate::me::write_mv_ctx(
                            &mut self.tile,
                            mv1_r8 - nearest_mv1.0,
                            mv1_c8 - nearest_mv1.1,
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
                        crate::me::write_mv_ctx(
                            &mut self.tile,
                            mv1_r8 - nearest_mv1.0,
                            mv1_c8 - nearest_mv1.1,
                            &self.mv_ctx,
                            None,
                        );
                    }
                    3u8
                }
            } else if mv_r8 == 0 && mv_c8 == 0 {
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
                let max_r_mi = (mi_row + h_mi).min(self.mi_rows);
                let max_c_mi = (mi_col + w_mi).min(self.mi_cols);
                for r in mi_row..max_r_mi {
                    let row_off = r * self.mi_cols;
                    self.mv_row_mi[row_off + mi_col..row_off + max_c_mi].fill(mv_r8 as i16);
                    self.mv_col_mi[row_off + mi_col..row_off + max_c_mi].fill(mv_c8 as i16);
                    if !self.mv1_row_mi.is_empty() {
                        self.mv1_row_mi[row_off + mi_col..row_off + max_c_mi].fill(mv1_r8 as i16);
                        self.mv1_col_mi[row_off + mi_col..row_off + max_c_mi].fill(mv1_c8 as i16);
                    }
                    if !self.mode_mi.is_empty() {
                        self.mode_mi[row_off + mi_col..row_off + max_c_mi].fill(chosen_mode);
                    }
                    if !self.ref_mi.is_empty() {
                        self.ref_mi[row_off + mi_col..row_off + max_c_mi].fill(chosen_ref);
                        if !self.hybrid_compound_mi.is_empty() {
                            let c = self.block_is_compound;
                            for item in
                                &mut self.hybrid_compound_mi[row_off + mi_col..row_off + max_c_mi]
                            {
                                *item = c;
                            }
                        }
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
                self.write_selected_tx_size(mi_row, mi_col, w_mi, h_mi, tx_size_val);
            }
            // Match libvpx size_group_lookup: 8x8/8x16/16x8 -> 1, 16x16/16x32/32x16 -> 2, >=32x32 -> 3.
            let size_group = ((min_mi.trailing_zeros() as usize) + 1).min(3);
            let y_dc_prob = crate::intra::DEFAULT_IF_Y_MODE_DC_PROB[size_group];
            self.tile.write_bool(y_dc_prob, false);
            self.tile
                .write_bool(crate::intra::DEFAULT_IF_UV_MODE_DC_PROB, false);
            let max_r_mi = (mi_row + h_mi).min(self.mi_rows);
            let max_c_mi = (mi_col + w_mi).min(self.mi_cols);
            for r in mi_row..max_r_mi {
                let row_off = r * self.mi_cols;
                if !self.ref_mi.is_empty() {
                    self.ref_mi[row_off + mi_col..row_off + max_c_mi].fill(0);
                }
                if !self.hybrid_compound_mi.is_empty() {
                    for item in &mut self.hybrid_compound_mi[row_off + mi_col..row_off + max_c_mi] {
                        *item = false;
                    }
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
            let left_mode = if mi_col > self.tile_mi_col_start && !self.y_mode_mi.is_empty() {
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
                let max_r = (mi_row + h_mi).min(self.mi_rows);
                let max_c = (mi_col + w_mi).min(self.mi_cols);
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
                        } else if let (false, Some(cp)) =
                            (intra_in_inter, self.coef_probs_32.as_ref())
                        {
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
                        } else if let (false, Some(cp)) =
                            (intra_in_inter, self.coef_probs_16.as_ref())
                        {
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
                let tx_type = if is_inter_flag == 0 && !self.is_inter_frame && self.intra_modes {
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
                        } else if let (false, Some(cp)) =
                            (intra_in_inter, self.coef_probs_8.as_ref())
                        {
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
                        } else if let (false, Some(cp)) =
                            (intra_in_inter, self.coef_probs_32.as_ref())
                        {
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
                        } else if let (false, Some(cp)) =
                            (intra_in_inter, self.coef_probs_32.as_ref())
                        {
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
                        } else if let (false, Some(cp)) =
                            (intra_in_inter, self.coef_probs_16.as_ref())
                        {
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
                        } else if let (false, Some(cp)) =
                            (intra_in_inter, self.coef_probs_16.as_ref())
                        {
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
                        } else if let (false, Some(cp)) =
                            (intra_in_inter, self.coef_probs_8.as_ref())
                        {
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
                        } else if let (false, Some(cp)) =
                            (intra_in_inter, self.coef_probs_8.as_ref())
                        {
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
    pub(super) fn finish_with_meta_and_cache(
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

    pub(super) fn finish(self) -> Vec<u8> {
        let mut out = self.tile.finish();
        // Prevent trailing byte from matching the VP9 Annex B superframe marker (0b110_xxxxx),
        // which causes libvpx-vp9 to treat a standalone frame as a corrupt superframe.
        if out.last().is_some_and(|&b| (b & 0xE0) == 0xC0) {
            out.push(0);
        }
        out
    }
}
