//! Clean-room VP9 Profile 0 8-bit 4:2:0 intra-only lossless keyframe encoder.
//!
//! Produces FFmpeg- and libvpx-decodable VP9 keyframes (`base_q_idx = 0`, lossless mode,
//! single tile, `tx_mode = ONLY_4X4`, `DC_PRED` intra prediction) for arbitrary YUV420P frames.

mod coef_enc;
mod comp_header;
mod tile;
mod transform;

pub(crate) use self::coef_enc::coef_ctx_4x4;
use self::comp_header::*;
pub use self::comp_header::{
    build_lossless_inter_compressed_header, build_lossless_keyframe_compressed_header,
    build_lossy_inter_compressed_header, build_lossy_keyframe_compressed_header,
    DEFAULT_PARTITION_PROBS,
};
pub use self::tile::PrevFrameMiState;
use self::tile::*;
pub use self::transform::{fdct4x4, fdct8x8, fwht4x4, idct4x4_add, idct8x8_add, iwht4x4};
pub(crate) use self::transform::{fdct8, idct8};

use crate::error::{Result, Vp9Error, MAX_FRAME_DIMENSION, MAX_SINGLE_TILE_WIDTH};
use crate::header::{
    write_uncompressed_header, ColorConfig, ColorRange, ColorSpace, FrameType, InterpolationFilter,
    LoopFilterParams, QuantizationParams, SegmentationParams, UncompressedFrameHeader,
};
use crate::ivf::mux_ivf;

/// Replay exact block skip contexts over a partition grid that may contain
/// square and rectangular (`PARTITION_HORZ` / `PARTITION_VERT`) leaves encoded
/// via [`crate::loopfilter::pack_wh`].
fn replay_skip_counts(
    te_bs: &[u8],
    te_skip: &[bool],
    mi_cols: usize,
    mi_rows: usize,
) -> [[u32; 2]; 3] {
    let sb_rows = mi_rows.div_ceil(8);
    let sb_cols = mi_cols.div_ceil(8);
    let mut counts = [[0u32; 2]; 3];
    let mut above_s = vec![0u8; mi_cols];
    for sb_r in 0..sb_rows {
        let mut left_s = [0u8; 8];
        for sb_c in 0..sb_cols {
            let mut visit = [(sb_r * 8, sb_c * 8, 8usize, 8usize); 64];
            let mut sp = 1usize;
            while sp > 0 {
                sp -= 1;
                let (mr, mc, bw, bh) = visit[sp];
                if mr >= mi_rows || mc >= mi_cols {
                    continue;
                }
                let (blk_w, blk_h) = crate::loopfilter::unpack_wh(te_bs[mr * mi_cols + mc]);
                if bw == bh && bw > 1 && blk_w == bw && blk_h < bh {
                    // PARTITION_HORZ: top then bottom leaf (push bottom first).
                    let h = bh / 2;
                    visit[sp] = (mr + h, mc, bw, h);
                    visit[sp + 1] = (mr, mc, bw, h);
                    sp += 2;
                } else if bw == bh && bw > 1 && blk_w < bw && blk_h == bh {
                    // PARTITION_VERT: left then right leaf (push right first).
                    let w = bw / 2;
                    visit[sp] = (mr, mc + w, w, bh);
                    visit[sp + 1] = (mr, mc, w, bh);
                    sp += 2;
                } else if bw == bh
                    && bw > 1
                    && (mr + bh > mi_rows || mc + bw > mi_cols || (blk_w < bw && blk_h < bh))
                {
                    let h = bw / 2;
                    visit[sp] = (mr + h, mc + h, h, h);
                    visit[sp + 1] = (mr + h, mc, h, h);
                    visit[sp + 2] = (mr, mc + h, h, h);
                    visit[sp + 3] = (mr, mc, h, h);
                    sp += 4;
                } else {
                    let s = te_skip[mr * mi_cols + mc];
                    let a = if mr > 0 { above_s[mc] } else { 0 };
                    let l = if mc > 0 { left_s[mr % 8] } else { 0 };
                    counts[usize::from(a + l)][usize::from(s)] += 1;
                    let sb_v = u8::from(s);
                    let er = (mr + bh).min(mi_rows);
                    let ec = (mc + bw).min(mi_cols);
                    above_s[mc..ec].fill(sb_v);
                    left_s[mr % 8..(er - sb_r * 8).min(8)].fill(sb_v);
                }
            }
        }
    }
    counts
}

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
    let mut hdr = UncompressedFrameHeader {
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

    let aq_plan = if cfg.subpel_me && cfg.adaptive_probs && q_idx > 0 {
        let plan = build_variance_aq_plan(
            &y_plane,
            y_stride,
            mi_cols,
            mi_rows,
            q_idx,
            DEFAULT_AQ_STRENGTH,
        );
        hdr.segmentation = plan.segmentation.clone();
        Some(plan)
    } else {
        None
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
        None,
        q_idx,
        cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select,
        sb_cols * sb_rows * 48 + 64,
    );
    if let Some(aq) = aq_plan.as_ref() {
        te.seg_id_mi.clone_from(&aq.seg_id_mi);
        te.seg_delta_q = aq.seg_delta_q;
        te.seg_tree_probs = aq.seg_tree_probs;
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
            te_cache.ok_or(Vp9Error::Unsupported("missing pass1 cache"))?,
            sb_cols * sb_rows * 48 + 64,
        );
        te2.coef_probs_16 = new_coef_16;
        te2.coef_probs_32 = new_coef_32;
        te2.coef_probs_4 = new_coef_4;
        if let Some(aq) = aq_plan.as_ref() {
            te2.seg_id_mi.clone_from(&aq.seg_id_mi);
            te2.seg_delta_q = aq.seg_delta_q;
            te2.seg_tree_probs = aq.seg_tree_probs;
        }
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
    encode_inter_frame_lossy_refs_state(
        frame,
        prev_rec,
        golden_rec,
        altref_rec,
        ref_frame_idx,
        refresh_frame_flags,
        cfg,
        None,
    )
    .map(|(pkt, rec, _)| (pkt, rec))
}

/// [`encode_inter_frame_lossy_refs`] with previous-frame MI state chaining
/// (see [`encode_inter_frame_lossy_refs_hybrid_state`]).
#[allow(clippy::too_many_arguments)]
pub fn encode_inter_frame_lossy_refs_state(
    frame: &Yuv420Frame<'_>,
    prev_rec: &Yuv420Frame<'_>,
    golden_rec: Option<&Yuv420Frame<'_>>,
    altref_rec: Option<&Yuv420Frame<'_>>,
    ref_frame_idx: [u8; 3],
    refresh_frame_flags: u8,
    cfg: LossyConfig,
    prev_state: Option<&PrevFrameMiState>,
) -> Result<(Vec<u8>, Yuv420Buf, PrevFrameMiState)> {
    encode_inter_frame_lossy_refs_show_state(
        frame,
        prev_rec,
        golden_rec,
        altref_rec,
        ref_frame_idx,
        refresh_frame_flags,
        true,
        cfg,
        prev_state,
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

/// [`encode_inter_frame_lossy_refs_show`] with previous-frame MI state
/// chaining (see [`encode_inter_frame_lossy_refs_hybrid_state`]).
#[allow(clippy::too_many_arguments)]
pub fn encode_inter_frame_lossy_refs_show_state(
    frame: &Yuv420Frame<'_>,
    prev_rec: &Yuv420Frame<'_>,
    golden_rec: Option<&Yuv420Frame<'_>>,
    altref_rec: Option<&Yuv420Frame<'_>>,
    ref_frame_idx: [u8; 3],
    refresh_frame_flags: u8,
    show_frame: bool,
    cfg: LossyConfig,
    prev_state: Option<&PrevFrameMiState>,
) -> Result<(Vec<u8>, Yuv420Buf, PrevFrameMiState)> {
    encode_inter_frame_lossy_refs_lf_state(
        frame,
        prev_rec,
        golden_rec,
        altref_rec,
        ref_frame_idx,
        refresh_frame_flags,
        show_frame,
        cfg,
        crate::loopfilter::LoopFilterTuning::default(),
        prev_state,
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
    encode_inter_frame_lossy_refs_lf_state(
        frame,
        prev_rec,
        golden_rec,
        altref_rec,
        ref_frame_idx,
        refresh_frame_flags,
        show_frame,
        cfg,
        lf,
        None,
    )
    .map(|(pkt, rec, _)| (pkt, rec))
}

/// [`encode_inter_frame_lossy_refs_lf`] with previous-frame MI state chaining
/// (see [`encode_inter_frame_lossy_refs_hybrid_state`]). Returns the packet,
/// reconstruction, and this frame's MI state.
#[allow(clippy::too_many_arguments)]
pub fn encode_inter_frame_lossy_refs_lf_state(
    frame: &Yuv420Frame<'_>,
    prev_rec: &Yuv420Frame<'_>,
    golden_rec: Option<&Yuv420Frame<'_>>,
    altref_rec: Option<&Yuv420Frame<'_>>,
    ref_frame_idx: [u8; 3],
    refresh_frame_flags: u8,
    show_frame: bool,
    cfg: LossyConfig,
    lf: crate::loopfilter::LoopFilterTuning,
    // Unused: this path emits error_resilient_mode = 1, under which the VP9
    // decoder forces `use_prev_frame_mvs = 0`, so temporal MV candidates from
    // the previous frame must never be consulted (see `find_ref_mvs`).
    _prev_state: Option<&PrevFrameMiState>,
) -> Result<(Vec<u8>, Yuv420Buf, PrevFrameMiState)> {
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
        let n = frame.width.div_ceil(8) as usize * frame.height.div_ceil(8) as usize;
        return Ok((
            pkt,
            rec,
            PrevFrameMiState {
                ref_mi: vec![1; n],
                mode_mi: vec![0; n],
                mv_row_mi: vec![0; n],
                mv_col_mi: vec![0; n],
                compound_mi: Vec::new(),
                mv1_row_mi: Vec::new(),
                mv1_col_mi: Vec::new(),
            },
        ));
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
    let mut hdr = UncompressedFrameHeader {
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
    let aq_plan = if cfg.subpel_me && cfg.adaptive_probs && q_idx > 0 {
        let plan = build_variance_aq_plan(
            &y_plane,
            y_stride,
            mi_cols,
            mi_rows,
            q_idx,
            DEFAULT_AQ_STRENGTH,
        );
        hdr.segmentation = plan.segmentation.clone();
        Some(plan)
    } else {
        None
    };
    if let Some(aq) = aq_plan.as_ref() {
        te.seg_id_mi.clone_from(&aq.seg_id_mi);
        te.seg_delta_q = aq.seg_delta_q;
        te.seg_tree_probs = aq.seg_tree_probs;
    }
    te.multi_ref_active = multi_ref_active;
    te.ref_sign_bias = [false, false, true];
    te.allow_intra_fallback = cfg.inter_me && q_idx > 0;
    // This path emits error_resilient_mode = 1, under which the VP9 decoder
    // forces `use_prev_frame_mvs = 0` (vp9_decodeframe.c): temporal MV
    // candidates from the previous frame are NEVER consulted. Feeding
    // `prev_state` to `find_ref_mvs` would make the encoder's nearest/near
    // candidates diverge from the decoder's, so temporal state must stay
    // disabled here.
    te.prev_frame_state = None;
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
    let te_mode = std::mem::take(&mut te.mode_mi);
    let te_mv_row = std::mem::take(&mut te.mv_row_mi);
    let te_mv_col = std::mem::take(&mut te.mv_col_mi);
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
        // Replay exact block skip contexts over the partition grid.
        let counts = replay_skip_counts(&te_bs, &te_skip, mi_cols, mi_rows);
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
                // error_resilient_mode = 1 in this path: the decoder never uses
                // previous-frame MVs (use_prev_frame_mvs = 0), so temporal
                // state must stay disabled in the replay pass too.
                te2.prev_frame_state = None;
                if multi_ref_active || te2.allow_intra_fallback {
                    te2.ref_mi = vec![0u8; mi_cols * mi_rows];
                }
                if multi_ref_active {
                    te2.single_ref_probs = new_single_ref;
                }
                te2.coef_probs_16 = new_coef_16;
                te2.coef_probs_32 = new_coef_32;
                te2.coef_probs_4 = new_coef_4;
                if let Some(aq) = aq_plan.as_ref() {
                    te2.seg_id_mi.clone_from(&aq.seg_id_mi);
                    te2.seg_delta_q = aq.seg_delta_q;
                    te2.seg_tree_probs = aq.seg_tree_probs;
                }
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
                if let Some(aq) = aq_plan.as_ref() {
                    te2.seg_id_mi.clone_from(&aq.seg_id_mi);
                    te2.seg_delta_q = aq.seg_delta_q;
                    te2.seg_tree_probs = aq.seg_tree_probs;
                }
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
                // error_resilient_mode = 1 in this path: no temporal MV state.
                te2.prev_frame_state = None;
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
    let cur_state = PrevFrameMiState {
        ref_mi: te_ref,
        mode_mi: te_mode,
        mv_row_mi: te_mv_row,
        mv_col_mi: te_mv_col,
        compound_mi: Vec::new(),
        mv1_row_mi: Vec::new(),
        mv1_col_mi: Vec::new(),
    };
    Ok((out, rec, cur_state))
}

/// Averages two padded reference planes pixel-by-pixel with VP9 rounding `(a + b + 1) >> 1`.
fn average_planes(a: &[u8], b: &[u8]) -> Vec<u8> {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| ((u16::from(x) + u16::from(y) + 1) >> 1) as u8)
        .collect()
}

/// Encodes a VP9 Profile 0 8-bit 4:2:0 lossy inter P-frame using
/// `REFERENCE_MODE_SELECT`: every inter block independently chooses single-ref
/// (LAST/GOLDEN/ALTREF, existing RD/ME pipeline unchanged) or compound
/// `(LAST@mv + ALTREF@-mv + 1) >> 1` bi-prediction. Compound blocks predict from
/// a precomputed pointwise average of the LAST and ALTREF recon planes at the
/// shared integer-pel MV, which is bit-exact to the decoder's compound path.
///
/// Requires `altref_rec` (the hidden lookahead ALTREF reconstruction). Zero
/// encoder/decoder drift by construction: the compound prediction is reproduced
/// exactly from the single emitted MV, and all reference-mode/`comp_ref` syntax
/// mirrors `libvpx` `read_block_reference_mode`/`read_ref_frames`.
#[allow(clippy::too_many_arguments)]
pub fn encode_inter_frame_lossy_refs_hybrid(
    frame: &Yuv420Frame<'_>,
    prev_rec: &Yuv420Frame<'_>,
    golden_rec: Option<&Yuv420Frame<'_>>,
    altref_rec: &Yuv420Frame<'_>,
    ref_frame_idx: [u8; 3],
    refresh_frame_flags: u8,
    show_frame: bool,
    cfg: LossyConfig,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    encode_inter_frame_lossy_refs_hybrid_state(
        frame,
        prev_rec,
        golden_rec,
        altref_rec,
        ref_frame_idx,
        refresh_frame_flags,
        show_frame,
        cfg,
        None,
    )
    .map(|(pkt, rec, _state)| (pkt, rec))
}

/// `encode_inter_frame_lossy_refs_hybrid` with explicit previous-frame MI
/// state. `prev_state` must be the state of the previous *shown* frame when
/// that frame was a shown inter frame (the decoder's `use_prev_frame_mvs`
/// condition); pass `None` when the previous shown frame is a keyframe.
/// Returns the coded frame packet, the reconstruction, and this frame's MI
/// state for chaining into the next encode.
#[allow(clippy::too_many_arguments)]
pub fn encode_inter_frame_lossy_refs_hybrid_state(
    frame: &Yuv420Frame<'_>,
    prev_rec: &Yuv420Frame<'_>,
    golden_rec: Option<&Yuv420Frame<'_>>,
    altref_rec: &Yuv420Frame<'_>,
    ref_frame_idx: [u8; 3],
    refresh_frame_flags: u8,
    show_frame: bool,
    cfg: LossyConfig,
    prev_state: Option<&PrevFrameMiState>,
) -> Result<(Vec<u8>, Yuv420Buf, PrevFrameMiState)> {
    validate_encode_frame(frame)?;
    validate_encode_frame(prev_rec)?;
    validate_encode_frame(altref_rec)?;
    validate_lossy_cfg(cfg)?;
    let q_idx = cfg.q_idx;
    if q_idx == 0 {
        return Err(Vp9Error::InvalidParameter(
            "hybrid compound encoding requires lossy q_idx in 1..=255",
        ));
    }
    if frame.width != prev_rec.width || frame.height != prev_rec.height {
        return Err(Vp9Error::InvalidDimensions {
            width: prev_rec.width,
            height: prev_rec.height,
        });
    }
    if frame.width != altref_rec.width || frame.height != altref_rec.height {
        return Err(Vp9Error::InvalidDimensions {
            width: altref_rec.width,
            height: altref_rec.height,
        });
    }
    for &slot in &ref_frame_idx {
        if slot > 7 {
            return Err(Vp9Error::InvalidParameter(
                "ref_frame_idx slot must be in 0..=7",
            ));
        }
    }
    let multi_ref_active = golden_rec.is_some() || true;
    let tx_any = cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select;
    let comp_bytes = build_compound_compressed_header_sel(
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
        true,
        DEFAULT_COMP_INTER_PROBS,
        DEFAULT_SINGLE_REF_PROBS,
        DEFAULT_COMP_REF_PROBS,
        None,
    );
    let hdr = UncompressedFrameHeader {
        profile: 0,
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        frame_type: FrameType::InterFrame,
        show_frame,
        // ref_frame_sign_bias must be honored (ALTREF points forward in time).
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
        prev_rec.y,
        prev_rec.width as usize,
        prev_rec.height as usize,
        y_stride,
        y_padded_h,
    );
    let lu = pad_plane(prev_rec.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let lv = pad_plane(prev_rec.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let ay = pad_plane(
        altref_rec.y,
        altref_rec.width as usize,
        altref_rec.height as usize,
        y_stride,
        y_padded_h,
    );
    let au = pad_plane(altref_rec.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h);
    let av = pad_plane(altref_rec.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h);

    let avg_y = average_planes(&ly, &ay);
    let avg_u = average_planes(&lu, &au);
    let avg_v = average_planes(&lv, &av);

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
        Some((&ly, &lu, &lv)),
        q_idx,
        tx_any,
        sb_cols * sb_rows * 24 + 64,
    );
    te.altref_y = Some(&ay);
    te.altref_u = Some(&au);
    te.altref_v = Some(&av);
    let golden_pads: Option<(Vec<u8>, Vec<u8>, Vec<u8>)> = golden_rec.map(|g| {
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
    let (ga_y, ga_u, ga_v);
    if let Some((gy, gu, gv)) = &golden_pads {
        ga_y = gy;
        ga_u = gu;
        ga_v = gv;
        te.golden_y = Some(ga_y.as_slice());
        te.golden_u = Some(ga_u.as_slice());
        te.golden_v = Some(ga_v.as_slice());
    }
    te.multi_ref_active = multi_ref_active;
    te.allow_intra_fallback = cfg.inter_me && q_idx > 0;
    te.ref_mi = vec![0u8; mi_cols * mi_rows];
    te.mode_mi = vec![0u8; mi_cols * mi_rows];
    te.mv_row_mi = vec![0i16; mi_cols * mi_rows];
    te.mv_col_mi = vec![0i16; mi_cols * mi_rows];
    te.mv1_row_mi = vec![0i16; mi_cols * mi_rows];
    te.mv1_col_mi = vec![0i16; mi_cols * mi_rows];
    te.hybrid_ref_mode = true;
    te.ref_sign_bias = [false, false, true];
    te.hybrid_avg_y = Some(&avg_y);
    te.hybrid_avg_u = Some(&avg_u);
    te.hybrid_avg_v = Some(&avg_v);
    te.hybrid_compound_mi = vec![false; mi_cols * mi_rows];
    te.prev_frame_state = prev_state.cloned();
    te.tx_16x16 = cfg.tx_16x16 && !cfg.tx_select;
    te.tx_32x32 = cfg.tx_32x32;
    te.tx_select = cfg.tx_select;
    te.intra_modes = cfg.intra_modes;
    te.adaptive_split = cfg.adaptive_split;
    te.allow_8x8_split =
        cfg.adaptive_split && cfg.split_8x8 && cfg.inter_me && q_idx > 0 && te.is_inter_frame;
    te.inter_me = cfg.inter_me;
    te.subpel_me = cfg.subpel_me;
    te.fast_me = cfg.fast_me;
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
    if cfg.adaptive_probs {
        te.mv_counts = Some(crate::me::MvCounts::default());
        te.coef_counts_8 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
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
    let te_ref = std::mem::take(&mut te.ref_mi);
    let te_mode = std::mem::take(&mut te.mode_mi);
    let te_mv_row = std::mem::take(&mut te.mv_row_mi);
    let te_mv_col = std::mem::take(&mut te.mv_col_mi);
    let te_compound = std::mem::take(&mut te.hybrid_compound_mi);
    let te_mv1_row = std::mem::take(&mut te.mv1_row_mi);
    let te_mv1_col = std::mem::take(&mut te.mv1_col_mi);
    let sr_counts = te.single_ref_counts;
    let ci_counts = te.comp_inter_counts;
    let cr_counts = te.comp_ref_counts;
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
        let counts = replay_skip_counts(&te_bs, &te_skip, mi_cols, mi_rows);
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
        let new_inter_mode = optimize_inter_mode_probs(&im_counts);
        let mut new_mv_ctx = crate::me::NmvContext::default();
        if let Some(mc) = mv_counts.as_ref() {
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
        let new_single_ref = optimize_single_ref_probs(&sr_counts);
        let new_comp_inter = optimize_comp_inter_probs(&ci_counts);
        let new_comp_ref = optimize_comp_ref_probs(&cr_counts);
        let single_ref_changed = new_single_ref != DEFAULT_SINGLE_REF_PROBS;
        let comp_inter_changed = new_comp_inter != DEFAULT_COMP_INTER_PROBS;
        let comp_ref_changed = new_comp_ref != DEFAULT_COMP_REF_PROBS;
        if changed
            || new_coef_8.is_some()
            || new_coef_16.is_some()
            || new_coef_32.is_some()
            || new_coef_4.is_some()
            || inter_mode_changed
            || mv_changed
            || single_ref_changed
            || comp_inter_changed
            || comp_ref_changed
            || te_cache.is_some()
        {
            let new_comp = build_compound_compressed_header_sel(
                tx_any,
                cfg.tx_16x16,
                cfg.tx_32x32,
                cfg.tx_select,
                new_skip,
                new_coef_8.as_ref(),
                new_coef_16.as_ref(),
                new_coef_32.as_ref(),
                new_coef_4.as_ref(),
                new_inter_mode,
                true,
                new_comp_inter,
                new_single_ref,
                new_comp_ref,
                Some(&new_mv_ctx),
            );
            let mut new_hdr = hdr.clone();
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
                    tx_any,
                    cfg.inter_me,
                    new_skip,
                    new_coef_8,
                    new_inter_mode,
                    new_mv_ctx,
                    cache,
                    sb_cols * sb_rows * 24 + 64,
                );
                te2.multi_ref_active = true;
                te2.ref_sign_bias = [false, false, true];
                if let Some((gy, gu, gv)) = &golden_pads {
                    te2.golden_y = Some(gy);
                    te2.golden_u = Some(gu);
                    te2.golden_v = Some(gv);
                }
                te2.allow_intra_fallback = cfg.inter_me && q_idx > 0;
                te2.ref_mi = vec![0u8; mi_cols * mi_rows];
                te2.mode_mi = vec![0u8; mi_cols * mi_rows];
                te2.mv1_row_mi = vec![0i16; mi_cols * mi_rows];
                te2.mv1_col_mi = vec![0i16; mi_cols * mi_rows];
                te2.hybrid_ref_mode = true;
                te2.hybrid_avg_y = Some(&avg_y);
                te2.hybrid_avg_u = Some(&avg_u);
                te2.hybrid_avg_v = Some(&avg_v);
                te2.hybrid_compound_mi = vec![false; mi_cols * mi_rows];
                te2.prev_frame_state = prev_state.cloned();
                te2.single_ref_probs = new_single_ref;
                te2.comp_inter_probs = new_comp_inter;
                te2.comp_ref_probs = new_comp_ref;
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
                (tile_bytes, comp_bytes, hdr)
            }
        } else {
            (tile_bytes, comp_bytes, hdr)
        }
    } else {
        (tile_bytes, comp_bytes, hdr)
    };
    if cfg.loop_filter_level > 0 || !te_ref.is_empty() {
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
            None,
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
    // Export this frame's MI state so the caller can chain it into the next
    // inter frame (decoder `prev_frame_mvs` modeling).
    let cur_state = PrevFrameMiState {
        ref_mi: te_ref,
        mode_mi: te_mode,
        mv_row_mi: te_mv_row,
        mv_col_mi: te_mv_col,
        compound_mi: te_compound,
        mv1_row_mi: te_mv1_row,
        mv1_col_mi: te_mv1_col,
    };
    Ok((out, rec, cur_state))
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
///
/// Fields are non-public outside the crate so illegal buffer lengths and zero/oversized
/// dimensions cannot be constructed without going through [`Self::new`] or [`Self::from_packed`].
#[derive(Debug, Clone, Copy)]
pub struct Yuv420Frame<'a> {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) y: &'a [u8],
    pub(crate) u: &'a [u8],
    pub(crate) v: &'a [u8],
}

impl<'a> Yuv420Frame<'a> {
    /// Returns the frame width in pixels.
    #[inline]
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Returns the frame height in pixels.
    #[inline]
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Returns the luma (Y) plane slice.
    #[inline]
    #[must_use]
    pub fn y(&self) -> &'a [u8] {
        self.y
    }

    /// Returns the chroma U (Cb) plane slice.
    #[inline]
    #[must_use]
    pub fn u(&self) -> &'a [u8] {
        self.u
    }

    /// Returns the chroma V (Cr) plane slice.
    #[inline]
    #[must_use]
    pub fn v(&self) -> &'a [u8] {
        self.v
    }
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
    let cache = te_cache.ok_or(Vp9Error::Unsupported("missing pass1 cache"))?;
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
    let replay_cache = te1
        .replay_cache
        .take()
        .ok_or(Vp9Error::Unsupported("missing replay cache"))?;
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
        let counts = replay_skip_counts(&te_bs, &te_skip, mi_cols, mi_rows);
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

struct TileColumnOut {
    tile_bytes: Vec<u8>,
    rec_y: Vec<u8>,
    rec_u: Vec<u8>,
    rec_v: Vec<u8>,
    bs_map: Vec<u8>,
    skip_map: Vec<bool>,
    ref_map: Vec<u8>,
    tx_size_map: Vec<u8>,
    coef_counts_8: Option<Box<crate::coef_probs::CoefCounts>>,
    coef_counts_16: Option<Box<crate::coef_probs::CoefCounts>>,
    coef_counts_4: Option<Box<crate::coef_probs::CoefCounts>>,
    im_counts: [[[u32; 2]; 3]; 7],
    mv_counts: Option<crate::me::MvCounts>,
    cache: Option<Pass1Cache>,
}

fn merge_coef_counts(
    dst: &mut Option<Box<crate::coef_probs::CoefCounts>>,
    src: Option<Box<crate::coef_probs::CoefCounts>>,
) {
    match (dst.as_deref_mut(), src.as_deref()) {
        (Some(d), Some(s)) => {
            for p in 0..2 {
                for r in 0..6 {
                    for c in 0..6 {
                        for b in 0..3 {
                            d[p][r][c][b][0] += s[p][r][c][b][0];
                            d[p][r][c][b][1] += s[p][r][c][b][1];
                        }
                    }
                }
            }
        }
        (None, Some(_)) => {
            *dst = src;
        }
        _ => {}
    }
}

fn merge_mv_counts(dst: &mut Option<crate::me::MvCounts>, src: Option<crate::me::MvCounts>) {
    match (dst.as_mut(), src.as_ref()) {
        (Some(d), Some(s)) => {
            for i in 0..3 {
                d.joints[i][0] += s.joints[i][0];
                d.joints[i][1] += s.joints[i][1];
            }
            for c in 0..2 {
                d.sign[c][0] += s.sign[c][0];
                d.sign[c][1] += s.sign[c][1];
                d.class0[c][0] += s.class0[c][0];
                d.class0[c][1] += s.class0[c][1];
                for i in 0..10 {
                    d.classes[c][i][0] += s.classes[c][i][0];
                    d.classes[c][i][1] += s.classes[c][i][1];
                    d.bits[c][i][0] += s.bits[c][i][0];
                    d.bits[c][i][1] += s.bits[c][i][1];
                }
                for j in 0..2 {
                    for k in 0..3 {
                        d.class0_fp[c][j][k][0] += s.class0_fp[c][j][k][0];
                        d.class0_fp[c][j][k][1] += s.class0_fp[c][j][k][1];
                    }
                }
                for k in 0..3 {
                    d.fp[c][k][0] += s.fp[c][k][0];
                    d.fp[c][k][1] += s.fp[c][k][1];
                }
            }
        }
        (None, Some(_)) => {
            *dst = src;
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_tile_column(
    is_inter: bool,
    mi_cols: usize,
    mi_rows: usize,
    sb_rows: usize,
    sb_c0: usize,
    sb_c1: usize,
    y_stride: usize,
    y_padded_h: usize,
    uv_stride: usize,
    uv_padded_h: usize,
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    prev: Option<(&[u8], &[u8], &[u8])>,
    cfg: LossyConfig,
    aq_plan: Option<&VarianceAqPlan>,
    use_2pass: bool,
    delta_q_uv_dc: i8,
    delta_q_uv_ac: i8,
) -> TileColumnOut {
    let q_idx = cfg.q_idx;
    let use_8 = cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select;
    let mut rec_y = vec![128u8; y_stride * y_padded_h];
    let mut rec_u = vec![128u8; uv_stride * uv_padded_h];
    let mut rec_v = vec![128u8; uv_stride * uv_padded_h];

    let mut te = TileEncoder::new_lossy_cfg(
        mi_cols,
        mi_rows,
        y_stride,
        uv_stride,
        y_plane,
        u_plane,
        v_plane,
        &mut rec_y,
        &mut rec_u,
        &mut rec_v,
        prev,
        q_idx,
        use_8,
        (sb_c1 - sb_c0) * sb_rows * 48 + 64,
    );
    te.tile_sb_col_start = sb_c0;
    te.tile_mi_col_start = sb_c0 * 8;
    te.tile_mi_col_end = (sb_c1 * 8).min(mi_cols);
    if let Some(aq) = aq_plan {
        te.seg_id_mi.clone_from(&aq.seg_id_mi);
        te.seg_delta_q = aq.seg_delta_q;
        te.seg_tree_probs = aq.seg_tree_probs;
    }
    te.delta_q_uv_dc = delta_q_uv_dc.clamp(-15, 15);
    te.delta_q_uv_ac = delta_q_uv_ac.clamp(-15, 15);
    te.tx_16x16 = cfg.tx_16x16 && !cfg.tx_select;
    te.tx_32x32 = cfg.tx_32x32;
    te.tx_select = cfg.tx_select;
    te.intra_modes = cfg.intra_modes;
    te.adaptive_split = cfg.adaptive_split;
    te.allow_8x8_split = cfg.split_8x8;
    if cfg.intra_modes {
        te.y_mode_mi = vec![crate::intra::INTRA_DC; mi_cols * mi_rows];
    }
    if cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select {
        te.y_coeffs_16 = Vec::with_capacity(16);
        te.u_coeffs_16 = Vec::with_capacity(4);
        te.v_coeffs_16 = Vec::with_capacity(4);
        te.tx_size_mi = vec![0u8; mi_cols * mi_rows];
        te.skip_mi = vec![false; mi_cols * mi_rows];
    }
    if cfg.tx_32x32 {
        te.y_coeffs_32 = Vec::with_capacity(4);
        te.u_coeffs_32 = Vec::with_capacity(1);
        te.v_coeffs_32 = Vec::with_capacity(1);
    }
    if is_inter {
        te.inter_me = cfg.inter_me;
        te.subpel_me = cfg.subpel_me;
        te.fast_me = cfg.fast_me;
        te.allow_intra_fallback = cfg.inter_me && cfg.q_idx > 0;
        if te.allow_intra_fallback {
            te.ref_mi = vec![0u8; mi_cols * mi_rows];
        }
        if cfg.inter_me {
            te.mv_row_mi = vec![0i16; mi_cols * mi_rows];
            te.mv_col_mi = vec![0i16; mi_cols * mi_rows];
            te.mode_mi = vec![0u8; mi_cols * mi_rows];
        }
        if use_2pass {
            te.mv_counts = Some(crate::me::MvCounts::default());
        }
    }
    if use_2pass {
        if cfg.tx_8x8 || cfg.tx_select {
            te.coef_counts_8 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
        }
        if cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select {
            te.coef_counts_16 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
        }
        te.coef_counts_4 = Some(Box::new([[[[[0u32; 2]; 3]; 6]; 6]; 2]));
        te.record_cache = Some(Pass1Cache::default());
        te.skip_tile_coding = true;
    }
    if cfg.loop_filter_level > 0 || use_2pass {
        te.bs_mi_map = vec![8u8; mi_cols * mi_rows];
        te.skip_mi = vec![false; mi_cols * mi_rows];
    }
    for sb_r in 0..sb_rows {
        for sb_c in sb_c0..sb_c1 {
            te.encode_superblock(sb_r, sb_c);
        }
    }
    let ref_map = std::mem::take(&mut te.ref_mi);
    let (
        tile_bytes,
        bs_map,
        skip_map,
        tx_size_map,
        coef_counts_8,
        coef_counts_16,
        coef_counts_4,
        cache,
        im_counts,
        mv_counts,
    ) = te.finish_with_meta_and_cache();
    TileColumnOut {
        tile_bytes,
        rec_y,
        rec_u,
        rec_v,
        bs_map,
        skip_map,
        ref_map,
        tx_size_map,
        coef_counts_8,
        coef_counts_16,
        coef_counts_4,
        im_counts,
        mv_counts,
        cache,
    }
}

#[allow(clippy::too_many_arguments)]
fn replay_tile_column(
    is_inter: bool,
    mi_cols: usize,
    mi_rows: usize,
    sb_rows: usize,
    sb_c0: usize,
    sb_c1: usize,
    y_stride: usize,
    uv_stride: usize,
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    cfg: LossyConfig,
    aq_plan: Option<&VarianceAqPlan>,
    skip_probs: [u8; 3],
    coef_probs_8: Option<crate::coef_probs::CoefProbs2D>,
    coef_probs_16: Option<crate::coef_probs::CoefProbs2D>,
    coef_probs_4: Option<crate::coef_probs::CoefProbs2D>,
    inter_mode_probs: [[u8; 3]; 7],
    mv_ctx: crate::me::NmvContext,
    cache: Pass1Cache,
    delta_q_uv_dc: i8,
    delta_q_uv_ac: i8,
) -> Vec<u8> {
    let use_8 = cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select;
    let mut te2 = TileEncoder::new_replay(
        mi_cols,
        mi_rows,
        y_stride,
        uv_stride,
        y_plane,
        u_plane,
        v_plane,
        is_inter,
        cfg.q_idx,
        use_8,
        is_inter && cfg.inter_me,
        skip_probs,
        coef_probs_8,
        inter_mode_probs,
        mv_ctx,
        cache,
        (sb_c1 - sb_c0) * sb_rows * 24 + 64,
    );
    te2.tile_sb_col_start = sb_c0;
    te2.tile_mi_col_start = sb_c0 * 8;
    te2.tile_mi_col_end = (sb_c1 * 8).min(mi_cols);
    if let Some(aq) = aq_plan {
        te2.seg_id_mi.clone_from(&aq.seg_id_mi);
        te2.seg_delta_q = aq.seg_delta_q;
        te2.seg_tree_probs = aq.seg_tree_probs;
    }
    te2.delta_q_uv_dc = delta_q_uv_dc.clamp(-15, 15);
    te2.delta_q_uv_ac = delta_q_uv_ac.clamp(-15, 15);
    te2.coef_probs_16 = coef_probs_16;
    te2.coef_probs_4 = coef_probs_4;
    te2.tx_16x16 = cfg.tx_16x16 && !cfg.tx_select;
    te2.tx_32x32 = cfg.tx_32x32;
    te2.tx_select = cfg.tx_select;
    if cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select {
        te2.y_coeffs_16 = Vec::with_capacity(16);
        te2.u_coeffs_16 = Vec::with_capacity(4);
        te2.v_coeffs_16 = Vec::with_capacity(4);
    }
    if cfg.tx_32x32 {
        te2.y_coeffs_32 = Vec::with_capacity(4);
        te2.u_coeffs_32 = Vec::with_capacity(1);
        te2.v_coeffs_32 = Vec::with_capacity(1);
    }
    te2.intra_modes = cfg.intra_modes;
    if cfg.intra_modes {
        te2.y_mode_mi = vec![crate::intra::INTRA_DC; mi_cols * mi_rows];
    }
    te2.adaptive_split = cfg.adaptive_split;
    te2.allow_8x8_split = cfg.split_8x8;
    if is_inter {
        te2.allow_intra_fallback = cfg.inter_me && cfg.q_idx > 0;
        if te2.allow_intra_fallback {
            te2.ref_mi = vec![0u8; mi_cols * mi_rows];
        }
    }
    if cfg.tx_select {
        te2.tx_size_mi = vec![0u8; mi_cols * mi_rows];
        te2.skip_mi = vec![false; mi_cols * mi_rows];
    }
    for sb_r in 0..sb_rows {
        for sb_c in sb_c0..sb_c1 {
            te2.encode_superblock(sb_r, sb_c);
        }
    }
    te2.finish()
}

#[allow(clippy::too_many_arguments)]
fn encode_lossy_tiled_2col(
    frame: &Yuv420Frame<'_>,
    prev_rec: Option<&Yuv420Frame<'_>>,
    cfg: LossyConfig,
    delta_q_uv_dc: i8,
    delta_q_uv_ac: i8,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    validate_encode_frame(frame)?;
    validate_lossy_cfg(cfg)?;
    if cfg.q_idx == 0 {
        return Err(Vp9Error::InvalidParameter(
            "tiled lossy encoder requires q_idx > 0",
        ));
    }
    if let Some(prev) = prev_rec {
        validate_encode_frame(prev)?;
        if prev.width != frame.width || prev.height != frame.height {
            return Err(Vp9Error::InvalidDimensions {
                width: prev.width,
                height: prev.height,
            });
        }
    }
    let (min_log2, max_log2) = crate::header::tile_cols_log2_bounds(frame.width);
    if min_log2 > 1 || max_log2 < 1 {
        return Err(Vp9Error::InvalidParameter(
            "tile_cols_log2 = 1 requires width in 512..=8192",
        ));
    }
    let is_inter = prev_rec.is_some();
    let use_8 = cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select;
    let comp_bytes = if is_inter {
        build_inter_compressed_header_full_tx_cp_sel_32(
            true,
            use_8,
            cfg.tx_16x16 && !cfg.tx_select,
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
    } else {
        build_keyframe_compressed_header_full_tx_cp_sel_32(
            true,
            use_8,
            cfg.tx_16x16 && !cfg.tx_select,
            cfg.tx_32x32,
            cfg.tx_select,
            DEFAULT_SKIP_PROBS,
            None,
            None,
            None,
            None,
        )
    };

    let mi_cols = frame.width.div_ceil(8) as usize;
    let mi_rows = frame.height.div_ceil(8) as usize;
    let sb_cols = mi_cols.div_ceil(8);
    let sb_rows = mi_rows.div_ceil(8);
    let split_sb = sb_cols >> 1;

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

    let prev_padded = prev_rec.map(|p| {
        (
            pad_plane(
                p.y,
                p.width as usize,
                p.height as usize,
                y_stride,
                y_padded_h,
            ),
            pad_plane(p.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h),
            pad_plane(p.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h),
        )
    });
    let prev_refs = prev_padded
        .as_ref()
        .map(|(py, pu, pv)| (py.as_slice(), pu.as_slice(), pv.as_slice()));

    let aq_plan = if cfg.subpel_me && cfg.adaptive_probs && cfg.q_idx > 0 {
        Some(build_variance_aq_plan(
            &y_plane,
            y_stride,
            mi_cols,
            mi_rows,
            cfg.q_idx,
            DEFAULT_AQ_STRENGTH,
        ))
    } else {
        None
    };
    let use_2pass = cfg.adaptive_probs;

    #[cfg(not(target_arch = "wasm32"))]
    let (res0, res1) = {
        let (r0, r1) = std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                encode_tile_column(
                    is_inter,
                    mi_cols,
                    mi_rows,
                    sb_rows,
                    0,
                    split_sb,
                    y_stride,
                    y_padded_h,
                    uv_stride,
                    uv_padded_h,
                    &y_plane,
                    &u_plane,
                    &v_plane,
                    prev_refs,
                    cfg,
                    aq_plan.as_ref(),
                    use_2pass,
                    delta_q_uv_dc,
                    delta_q_uv_ac,
                )
            });
            let r1 = encode_tile_column(
                is_inter,
                mi_cols,
                mi_rows,
                sb_rows,
                split_sb,
                sb_cols,
                y_stride,
                y_padded_h,
                uv_stride,
                uv_padded_h,
                &y_plane,
                &u_plane,
                &v_plane,
                prev_refs,
                cfg,
                aq_plan.as_ref(),
                use_2pass,
                delta_q_uv_dc,
                delta_q_uv_ac,
            );
            (h0.join(), r1)
        });
        (
            r0.map_err(|_| Vp9Error::Unsupported("tile 0 worker panicked"))?,
            r1,
        )
    };
    #[cfg(target_arch = "wasm32")]
    let (res0, res1) = (
        encode_tile_column(
            is_inter,
            mi_cols,
            mi_rows,
            sb_rows,
            0,
            split_sb,
            y_stride,
            y_padded_h,
            uv_stride,
            uv_padded_h,
            &y_plane,
            &u_plane,
            &v_plane,
            prev_refs,
            cfg,
            aq_plan.as_ref(),
            use_2pass,
            delta_q_uv_dc,
            delta_q_uv_ac,
        ),
        encode_tile_column(
            is_inter,
            mi_cols,
            mi_rows,
            sb_rows,
            split_sb,
            sb_cols,
            y_stride,
            y_padded_h,
            uv_stride,
            uv_padded_h,
            &y_plane,
            &u_plane,
            &v_plane,
            prev_refs,
            cfg,
            aq_plan.as_ref(),
            use_2pass,
            delta_q_uv_dc,
            delta_q_uv_ac,
        ),
    );

    let TileColumnOut {
        tile_bytes: tile0_p1,
        mut rec_y,
        mut rec_u,
        mut rec_v,
        mut bs_map,
        mut skip_map,
        mut ref_map,
        mut tx_size_map,
        mut coef_counts_8,
        mut coef_counts_16,
        mut coef_counts_4,
        mut im_counts,
        mut mv_counts,
        cache: cache0,
    } = res0;
    let TileColumnOut {
        tile_bytes: tile1_p1,
        rec_y: rec1_y,
        rec_u: rec1_u,
        rec_v: rec1_v,
        bs_map: bs1,
        skip_map: skip1,
        ref_map: ref1,
        tx_size_map: tx1,
        coef_counts_8: c8_1,
        coef_counts_16: c16_1,
        coef_counts_4: c4_1,
        im_counts: im1,
        mv_counts: mv1,
        cache: cache1,
    } = res1;

    // Merge right tile column strip into the left tile's full-frame buffers.
    let split_mi = split_sb * 8;
    let split_y_x = split_mi * 8;
    let split_uv_x = split_mi * 4;
    for r in 0..y_padded_h {
        let off = r * y_stride;
        rec_y[off + split_y_x..off + y_stride]
            .copy_from_slice(&rec1_y[off + split_y_x..off + y_stride]);
    }
    for r in 0..uv_padded_h {
        let off = r * uv_stride;
        rec_u[off + split_uv_x..off + uv_stride]
            .copy_from_slice(&rec1_u[off + split_uv_x..off + uv_stride]);
        rec_v[off + split_uv_x..off + uv_stride]
            .copy_from_slice(&rec1_v[off + split_uv_x..off + uv_stride]);
    }
    if cfg.loop_filter_level > 0 || use_2pass {
        for r in 0..mi_rows {
            let off = r * mi_cols;
            bs_map[off + split_mi..off + mi_cols]
                .copy_from_slice(&bs1[off + split_mi..off + mi_cols]);
            skip_map[off + split_mi..off + mi_cols]
                .copy_from_slice(&skip1[off + split_mi..off + mi_cols]);
            if !ref_map.is_empty() && !ref1.is_empty() {
                ref_map[off + split_mi..off + mi_cols]
                    .copy_from_slice(&ref1[off + split_mi..off + mi_cols]);
            }
            if !tx_size_map.is_empty() && !tx1.is_empty() {
                tx_size_map[off + split_mi..off + mi_cols]
                    .copy_from_slice(&tx1[off + split_mi..off + mi_cols]);
            }
        }
    }

    let (comp_bytes, tile0, tile1) = if use_2pass {
        // Compute merged skip counts respecting the tile column boundary.
        let mut s_counts = [[0u32; 2]; 3];
        let mut above_s = vec![0u8; mi_cols];
        for sb_r in 0..sb_rows {
            let mut left_s = [0u8; 8];
            for sb_c in 0..sb_cols {
                if sb_c == split_sb {
                    left_s = [0u8; 8];
                }
                let tile_mi_c0 = if sb_c < split_sb { 0 } else { split_mi };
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
                            || (bs_map[mr * mi_cols + mc] as usize) < bs);
                    if split {
                        let h = bs / 2;
                        visit[sp] = (mr + h, mc + h, h);
                        visit[sp + 1] = (mr + h, mc, h);
                        visit[sp + 2] = (mr, mc + h, h);
                        visit[sp + 3] = (mr, mc, h);
                        sp += 4;
                    } else {
                        let s = skip_map[mr * mi_cols + mc];
                        let a = if mr > 0 { above_s[mc] } else { 0 };
                        let l = if mc > tile_mi_c0 { left_s[mr % 8] } else { 0 };
                        let ctx = usize::from(a + l);
                        s_counts[ctx][usize::from(s)] += 1;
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
        for i in 0..3 {
            if let Some(p) = crate::prob_update::choose_updated_prob(
                s_counts[i][0],
                s_counts[i][1],
                DEFAULT_SKIP_PROBS[i],
                2.0,
            ) {
                new_skip[i] = p;
            }
        }
        merge_coef_counts(&mut coef_counts_8, c8_1);
        merge_coef_counts(&mut coef_counts_16, c16_1);
        merge_coef_counts(&mut coef_counts_4, c4_1);
        let new_coef_8 = coef_counts_8
            .as_deref()
            .and_then(|c| crate::coef_probs::optimize_coef_probs_8x8(c, 1));
        let new_coef_16 = coef_counts_16
            .as_deref()
            .and_then(|c| crate::coef_probs::optimize_coef_probs_16x16(c, 1));
        let new_coef_4 = coef_counts_4
            .as_deref()
            .and_then(|c| crate::coef_probs::optimize_coef_probs_4x4(c, 1));

        for m in 0..7 {
            for b in 0..3 {
                im_counts[m][b][0] += im1[m][b][0];
                im_counts[m][b][1] += im1[m][b][1];
            }
        }
        let new_inter_mode = if is_inter {
            optimize_inter_mode_probs(&im_counts)
        } else {
            crate::tables::DEFAULT_INTER_MODE_PROBS
        };
        let mut new_mv_ctx = crate::me::NmvContext::default();
        if is_inter {
            merge_mv_counts(&mut mv_counts, mv1);
            if let Some(mc) = mv_counts.as_ref() {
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
        }
        let mv_changed = new_mv_ctx != crate::me::NmvContext::default();
        let im_changed = new_inter_mode != crate::tables::DEFAULT_INTER_MODE_PROBS;
        let new_comp = if is_inter {
            build_inter_compressed_header_full_tx_cp_sel_32(
                true,
                use_8,
                cfg.tx_16x16 && !cfg.tx_select,
                cfg.tx_32x32,
                cfg.tx_select,
                new_skip,
                new_coef_8.as_ref(),
                new_coef_16.as_ref(),
                None,
                new_coef_4.as_ref(),
                new_inter_mode,
                if mv_changed { Some(&new_mv_ctx) } else { None },
            )
        } else {
            let _ = im_changed;
            build_keyframe_compressed_header_full_tx_cp_sel_32(
                true,
                use_8,
                cfg.tx_16x16 && !cfg.tx_select,
                cfg.tx_32x32,
                cfg.tx_select,
                new_skip,
                new_coef_8.as_ref(),
                new_coef_16.as_ref(),
                None,
                new_coef_4.as_ref(),
            )
        };
        let c0 = cache0.ok_or(Vp9Error::Unsupported("missing tile 0 pass1 cache"))?;
        let c1 = cache1.ok_or(Vp9Error::Unsupported("missing tile 1 pass1 cache"))?;
        #[cfg(not(target_arch = "wasm32"))]
        let (t0, t1) = {
            let (r0, r1) = std::thread::scope(|s| {
                let h0 = s.spawn(|| {
                    replay_tile_column(
                        is_inter,
                        mi_cols,
                        mi_rows,
                        sb_rows,
                        0,
                        split_sb,
                        y_stride,
                        uv_stride,
                        &y_plane,
                        &u_plane,
                        &v_plane,
                        cfg,
                        aq_plan.as_ref(),
                        new_skip,
                        new_coef_8,
                        new_coef_16,
                        new_coef_4,
                        new_inter_mode,
                        new_mv_ctx,
                        c0,
                        delta_q_uv_dc,
                        delta_q_uv_ac,
                    )
                });
                let r1 = replay_tile_column(
                    is_inter,
                    mi_cols,
                    mi_rows,
                    sb_rows,
                    split_sb,
                    sb_cols,
                    y_stride,
                    uv_stride,
                    &y_plane,
                    &u_plane,
                    &v_plane,
                    cfg,
                    aq_plan.as_ref(),
                    new_skip,
                    new_coef_8,
                    new_coef_16,
                    new_coef_4,
                    new_inter_mode,
                    new_mv_ctx,
                    c1,
                    delta_q_uv_dc,
                    delta_q_uv_ac,
                );
                (h0.join(), r1)
            });
            (
                r0.map_err(|_| Vp9Error::Unsupported("tile 0 replay worker panicked"))?,
                r1,
            )
        };
        #[cfg(target_arch = "wasm32")]
        let (t0, t1) = (
            replay_tile_column(
                is_inter,
                mi_cols,
                mi_rows,
                sb_rows,
                0,
                split_sb,
                y_stride,
                uv_stride,
                &y_plane,
                &u_plane,
                &v_plane,
                cfg,
                aq_plan.as_ref(),
                new_skip,
                new_coef_8,
                new_coef_16,
                new_coef_4,
                new_inter_mode,
                new_mv_ctx,
                c0,
                delta_q_uv_dc,
                delta_q_uv_ac,
            ),
            replay_tile_column(
                is_inter,
                mi_cols,
                mi_rows,
                sb_rows,
                split_sb,
                sb_cols,
                y_stride,
                uv_stride,
                &y_plane,
                &u_plane,
                &v_plane,
                cfg,
                aq_plan.as_ref(),
                new_skip,
                new_coef_8,
                new_coef_16,
                new_coef_4,
                new_inter_mode,
                new_mv_ctx,
                c1,
                delta_q_uv_dc,
                delta_q_uv_ac,
            ),
        );
        (new_comp, t0, t1)
    } else {
        (comp_bytes, tile0_p1, tile1_p1)
    };

    if cfg.loop_filter_level > 0 {
        // Intra blocks in inter frames are always loop-filtered even when skip = true.
        if !ref_map.is_empty() {
            for (s, &r) in skip_map.iter_mut().zip(ref_map.iter()) {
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
            &bs_map,
            Some(&skip_map),
            if tx_size_map.is_empty() {
                None
            } else {
                Some(&tx_size_map)
            },
            None,
            cfg.loop_filter_level.min(63),
            0,
            use_8,
        );
    }

    let hdr = UncompressedFrameHeader {
        profile: 0,
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        frame_type: if is_inter {
            FrameType::InterFrame
        } else {
            FrameType::KeyFrame
        },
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
            sharpness: 0,
            delta_enabled: false,
            delta_update: false,
            ref_deltas: [None; 4],
            mode_deltas: [None; 2],
        },
        quantizer: QuantizationParams {
            base_q_idx: cfg.q_idx,
            delta_q_y_dc: 0,
            delta_q_uv_dc: delta_q_uv_dc.clamp(-15, 15),
            delta_q_uv_ac: delta_q_uv_ac.clamp(-15, 15),
        },
        segmentation: aq_plan.map(|a| a.segmentation).unwrap_or_default(),
        tile_cols_log2: 1,
        tile_rows_log2: 0,
        header_size_in_bytes: u16::try_from(comp_bytes.len())
            .map_err(|_| Vp9Error::Unsupported("compressed header exceeds u16::MAX"))?,
        uncompressed_header_bytes: 0,
    };

    let tile0_len = u32::try_from(tile0.len()).map_err(|_| Vp9Error::PayloadTooLarge {
        size: tile0.len(),
        max: u32::MAX as usize,
    })?;
    let mut out = write_uncompressed_header(&hdr)?;
    out.extend_from_slice(&comp_bytes);
    out.extend_from_slice(&tile0_len.to_be_bytes());
    out.extend_from_slice(&tile0);
    out.extend_from_slice(&tile1);

    let rec = unpad_yuv420(
        frame.width,
        frame.height,
        &rec_y,
        y_stride,
        &rec_u,
        &rec_v,
        uv_stride,
    );
    Ok((out, rec))
}

/// Encodes a lossy Profile 0 keyframe with `tile_cols_log2` (`0` = single tile, `1` = 2 parallel tile columns).
pub fn encode_intra_keyframe_lossy_tiled(
    frame: &Yuv420Frame<'_>,
    cfg: LossyConfig,
    tile_cols_log2: u8,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    match tile_cols_log2 {
        0 => encode_intra_keyframe_lossy_cfg(frame, cfg),
        1 => encode_lossy_tiled_2col(frame, None, cfg, 0, 0),
        _ => Err(Vp9Error::Unsupported(
            "only tile_cols_log2 0 or 1 is supported",
        )),
    }
}

/// Encodes a lossy Profile 0 inter frame with `tile_cols_log2` (`0` = single tile, `1` = 2 parallel tile columns).
pub fn encode_inter_frame_lossy_tiled(
    frame: &Yuv420Frame<'_>,
    prev_rec: &Yuv420Frame<'_>,
    cfg: LossyConfig,
    tile_cols_log2: u8,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    match tile_cols_log2 {
        0 => encode_inter_frame_lossy_cfg(frame, prev_rec, cfg),
        1 => encode_lossy_tiled_2col(frame, Some(prev_rec), cfg, 0, 0),
        _ => Err(Vp9Error::Unsupported(
            "only tile_cols_log2 0 or 1 is supported",
        )),
    }
}

/// Encodes a lossy Profile 0 keyframe with `tile_cols_log2` (`0` | `1`), AQ, and chroma deltas (`-15..=15`).
pub fn encode_intra_keyframe_lossy_tiled_chroma(
    frame: &Yuv420Frame<'_>,
    cfg: LossyConfig,
    tile_cols_log2: u8,
    delta_q_uv_dc: i8,
    delta_q_uv_ac: i8,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    match tile_cols_log2 {
        0 => encode_lossy_aq_chroma(
            frame,
            None,
            cfg,
            DEFAULT_AQ_STRENGTH,
            delta_q_uv_dc,
            delta_q_uv_ac,
        ),
        1 => encode_lossy_tiled_2col(frame, None, cfg, delta_q_uv_dc, delta_q_uv_ac),
        _ => Err(Vp9Error::Unsupported(
            "only tile_cols_log2 0 or 1 is supported",
        )),
    }
}

/// Encodes a lossy Profile 0 inter frame with `tile_cols_log2` (`0` | `1`), AQ, and chroma deltas (`-15..=15`).
pub fn encode_inter_frame_lossy_tiled_chroma(
    frame: &Yuv420Frame<'_>,
    prev_rec: &Yuv420Frame<'_>,
    cfg: LossyConfig,
    tile_cols_log2: u8,
    delta_q_uv_dc: i8,
    delta_q_uv_ac: i8,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    match tile_cols_log2 {
        0 => encode_lossy_aq_chroma(
            frame,
            Some(prev_rec),
            cfg,
            DEFAULT_AQ_STRENGTH,
            delta_q_uv_dc,
            delta_q_uv_ac,
        ),
        1 => encode_lossy_tiled_2col(frame, Some(prev_rec), cfg, delta_q_uv_dc, delta_q_uv_ac),
        _ => Err(Vp9Error::Unsupported(
            "only tile_cols_log2 0 or 1 is supported",
        )),
    }
}

const DEFAULT_AQ_STRENGTH: u8 = 16;

struct VarianceAqPlan {
    seg_id_mi: Vec<u8>,
    seg_delta_q: [i16; 4],
    seg_tree_probs: [u8; 7],
    segmentation: SegmentationParams,
}

#[inline]
fn aq_prob(count0: u32, count1: u32) -> u8 {
    let total = count0 + count1;
    count0
        .saturating_mul(256)
        .saturating_add(total >> 1)
        .checked_div(total)
        .map_or(128, |p| p.clamp(1, 255) as u8)
}

/// Builds a 4-segment variance-based adaptive quantization (AQ) plan over 64x64 superblocks.
/// Flat/smooth regions receive negative `delta_q` (more bits to curb banding and lift SSIM);
/// busy high-variance regions receive positive `delta_q`.
fn build_variance_aq_plan(
    y_plane: &[u8],
    y_stride: usize,
    mi_cols: usize,
    mi_rows: usize,
    base_q_idx: u8,
    strength: u8,
) -> VarianceAqPlan {
    let sb_cols = mi_cols.div_ceil(8);
    let sb_rows = mi_rows.div_ceil(8);
    let mut sb_log_var = Vec::with_capacity(sb_rows * sb_cols);
    let mut sum_lv = 0u64;

    let y_padded_h = mi_rows * 8;
    for sb_r in 0..sb_rows {
        let y0 = sb_r * 64;
        let max_r = (y_padded_h - y0).min(64);
        for sb_c in 0..sb_cols {
            let x0 = sb_c * 64;
            let max_c = (y_stride - x0).min(64);
            let mut sum = 0u64;
            let mut sum_sq = 0u64;
            let mut n = 0u64;
            // Subsample every 2x2 pixel for fast, cache-friendly integer variance.
            let mut r = 0usize;
            while r < max_r {
                let off = (y0 + r) * y_stride + x0;
                let mut c = 0usize;
                while c < max_c {
                    let p = u64::from(y_plane[off + c]);
                    sum += p;
                    sum_sq += p * p;
                    n += 1;
                    c += 2;
                }
                r += 2;
            }
            let mean = sum / n.max(1);
            let var = (sum_sq / n.max(1)).saturating_sub(mean * mean);
            // Fixed-point log2(var + 1) * 16 in pure integer math.
            let lv = (64 - (var + 1).leading_zeros()) as u64;
            sb_log_var.push(lv as u8);
            sum_lv += lv;
        }
    }

    let avg_lv = if sb_log_var.is_empty() {
        0
    } else {
        (sum_lv + (sb_log_var.len() as u64 >> 1)) / sb_log_var.len() as u64
    } as i32;

    let mut seg_id_mi = vec![1u8; mi_cols * mi_rows];
    let mut hist = [0u32; 4];
    for sb_r in 0..sb_rows {
        for sb_c in 0..sb_cols {
            let lv = i32::from(sb_log_var[sb_r * sb_cols + sb_c]);
            let d = lv - avg_lv;
            let sid: u8 = if d <= -2 {
                0
            } else if d <= 0 {
                1
            } else if d <= 2 {
                2
            } else {
                3
            };
            hist[usize::from(sid)] += 1;
            let r0 = sb_r * 8;
            let r1 = (r0 + 8).min(mi_rows);
            let c0 = sb_c * 8;
            let c1 = (c0 + 8).min(mi_cols);
            for r in r0..r1 {
                let row_off = r * mi_cols;
                seg_id_mi[row_off + c0..row_off + c1].fill(sid);
            }
        }
    }

    // Scale deltas gently with q_idx and clamp so q_seg stays in 1..=255.
    let s = i32::from(strength.max(1));
    let q = i32::from(base_q_idx);
    let unit = ((q * s + 128) / 256).max(2);
    let raw_deltas = [-unit * 2, 0, unit, unit * 2];
    let mut seg_delta_q = [0i16; 4];
    for (dst, &d) in seg_delta_q.iter_mut().zip(raw_deltas.iter()) {
        let clamped_q = (q + d).clamp(1, 255);
        *dst = (clamped_q - q) as i16;
    }

    let p1 = aq_prob(hist[0] + hist[1], hist[2] + hist[3]);
    let p3 = aq_prob(hist[0], hist[1]);
    let p4 = aq_prob(hist[2], hist[3]);
    let seg_tree_probs = [255, p1, 255, p3, p4, 255, 255];

    let mut segmentation = SegmentationParams {
        enabled: true,
        update_map: true,
        tree_probs: [Some(255), Some(p1), None, Some(p3), Some(p4), None, None],
        temporal_update: false,
        pred_probs: [None; 3],
        update_data: true,
        abs_or_delta_update: false,
        features: [[crate::header::SegFeature::default(); 4]; 8],
    };
    for (seg_idx, &dq) in seg_delta_q.iter().enumerate() {
        segmentation.features[seg_idx][0] = crate::header::SegFeature {
            enabled: dq != 0,
            data: dq,
        };
    }

    VarianceAqPlan {
        seg_id_mi,
        seg_delta_q,
        seg_tree_probs,
        segmentation,
    }
}

fn encode_lossy_aq(
    frame: &Yuv420Frame<'_>,
    prev_rec: Option<&Yuv420Frame<'_>>,
    cfg: LossyConfig,
    strength: u8,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    encode_lossy_aq_chroma(frame, prev_rec, cfg, strength, 0, 0)
}

fn encode_lossy_aq_chroma(
    frame: &Yuv420Frame<'_>,
    prev_rec: Option<&Yuv420Frame<'_>>,
    cfg: LossyConfig,
    strength: u8,
    delta_q_uv_dc: i8,
    delta_q_uv_ac: i8,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    validate_encode_frame(frame)?;
    validate_lossy_cfg(cfg)?;
    if cfg.q_idx == 0 {
        return Err(Vp9Error::InvalidParameter(
            "AQ lossy encoder requires q_idx > 0",
        ));
    }
    if let Some(prev) = prev_rec {
        validate_encode_frame(prev)?;
        if prev.width != frame.width || prev.height != frame.height {
            return Err(Vp9Error::InvalidDimensions {
                width: prev.width,
                height: prev.height,
            });
        }
    }
    let is_inter = prev_rec.is_some();
    let use_8 = cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select;
    let comp_bytes = if is_inter {
        build_inter_compressed_header_full_tx_cp_sel_32(
            true,
            use_8,
            cfg.tx_16x16 && !cfg.tx_select,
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
    } else {
        build_keyframe_compressed_header_full_tx_cp_sel_32(
            true,
            use_8,
            cfg.tx_16x16 && !cfg.tx_select,
            cfg.tx_32x32,
            cfg.tx_select,
            DEFAULT_SKIP_PROBS,
            None,
            None,
            None,
            None,
        )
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
    let prev_padded = prev_rec.map(|p| {
        (
            pad_plane(
                p.y,
                p.width as usize,
                p.height as usize,
                y_stride,
                y_padded_h,
            ),
            pad_plane(p.u, uv_src_w, uv_src_h, uv_stride, uv_padded_h),
            pad_plane(p.v, uv_src_w, uv_src_h, uv_stride, uv_padded_h),
        )
    });
    let prev_refs = prev_padded
        .as_ref()
        .map(|(py, pu, pv)| (py.as_slice(), pu.as_slice(), pv.as_slice()));

    let aq = build_variance_aq_plan(&y_plane, y_stride, mi_cols, mi_rows, cfg.q_idx, strength);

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
        prev_refs,
        cfg.q_idx,
        use_8,
        sb_cols * sb_rows * 48 + 64,
    );
    te.seg_id_mi = aq.seg_id_mi;
    te.seg_delta_q = aq.seg_delta_q;
    te.seg_tree_probs = aq.seg_tree_probs;
    te.delta_q_uv_dc = delta_q_uv_dc.clamp(-15, 15);
    te.delta_q_uv_ac = delta_q_uv_ac.clamp(-15, 15);
    te.tx_16x16 = cfg.tx_16x16 && !cfg.tx_select;
    te.tx_32x32 = cfg.tx_32x32;
    te.tx_select = cfg.tx_select;
    te.intra_modes = cfg.intra_modes;
    te.adaptive_split = cfg.adaptive_split;
    te.allow_8x8_split = cfg.split_8x8;
    if cfg.intra_modes {
        te.y_mode_mi = vec![crate::intra::INTRA_DC; mi_cols * mi_rows];
    }
    if cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select {
        te.y_coeffs_16 = Vec::with_capacity(16);
        te.u_coeffs_16 = Vec::with_capacity(4);
        te.v_coeffs_16 = Vec::with_capacity(4);
        te.tx_size_mi = vec![0u8; mi_cols * mi_rows];
        te.skip_mi = vec![false; mi_cols * mi_rows];
    }
    if cfg.tx_32x32 {
        te.y_coeffs_32 = Vec::with_capacity(4);
        te.u_coeffs_32 = Vec::with_capacity(1);
        te.v_coeffs_32 = Vec::with_capacity(1);
    }
    if is_inter {
        te.inter_me = cfg.inter_me;
        te.subpel_me = cfg.subpel_me;
        te.fast_me = cfg.fast_me;
        te.allow_intra_fallback = cfg.inter_me && cfg.q_idx > 0;
        if te.allow_intra_fallback {
            te.ref_mi = vec![0u8; mi_cols * mi_rows];
        }
        if cfg.inter_me {
            te.mv_row_mi = vec![0i16; mi_cols * mi_rows];
            te.mv_col_mi = vec![0i16; mi_cols * mi_rows];
            te.mode_mi = vec![0u8; mi_cols * mi_rows];
        }
    }
    if cfg.loop_filter_level > 0 {
        te.bs_mi_map = vec![8u8; mi_cols * mi_rows];
        te.skip_mi = vec![false; mi_cols * mi_rows];
    }

    for sb_r in 0..sb_rows {
        for sb_c in 0..sb_cols {
            te.encode_superblock(sb_r, sb_c);
        }
    }
    let ref_map = std::mem::take(&mut te.ref_mi);
    let (tile_bytes, bs_map, mut skip_map, tx_size_map, _, _, _, _, _, _) =
        te.finish_with_meta_and_cache();

    if cfg.loop_filter_level > 0 {
        if !ref_map.is_empty() {
            for (s, &r) in skip_map.iter_mut().zip(ref_map.iter()) {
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
            &bs_map,
            Some(&skip_map),
            if tx_size_map.is_empty() {
                None
            } else {
                Some(&tx_size_map)
            },
            None,
            cfg.loop_filter_level.min(63),
            0,
            use_8,
        );
    }

    let hdr = UncompressedFrameHeader {
        profile: 0,
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        frame_type: if is_inter {
            FrameType::InterFrame
        } else {
            FrameType::KeyFrame
        },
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
            sharpness: 0,
            delta_enabled: false,
            delta_update: false,
            ref_deltas: [None; 4],
            mode_deltas: [None; 2],
        },
        quantizer: QuantizationParams {
            base_q_idx: cfg.q_idx,
            delta_q_y_dc: 0,
            delta_q_uv_dc: delta_q_uv_dc.clamp(-15, 15),
            delta_q_uv_ac: delta_q_uv_ac.clamp(-15, 15),
        },
        segmentation: aq.segmentation,
        tile_cols_log2: 0,
        tile_rows_log2: 0,
        header_size_in_bytes: u16::try_from(comp_bytes.len())
            .map_err(|_| Vp9Error::Unsupported("compressed header exceeds u16::MAX"))?,
        uncompressed_header_bytes: 0,
    };

    let mut out = write_uncompressed_header(&hdr)?;
    out.extend_from_slice(&comp_bytes);
    out.extend_from_slice(&tile_bytes);

    let rec = unpad_yuv420(
        frame.width,
        frame.height,
        &rec_y,
        y_stride,
        &rec_u,
        &rec_v,
        uv_stride,
    );
    Ok((out, rec))
}

/// Encodes a lossy Profile 0 keyframe with 4-segment variance-based adaptive quantization (AQ).
/// `strength` scales the per-segment delta `q_idx` (e.g. `16` = gentle, `32` = balanced).
pub fn encode_intra_keyframe_lossy_aq(
    frame: &Yuv420Frame<'_>,
    cfg: LossyConfig,
    strength: u8,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    encode_lossy_aq(frame, None, cfg, strength)
}

/// Encodes a lossy Profile 0 inter frame with 4-segment variance-based adaptive quantization (AQ).
/// `strength` scales the per-segment delta `q_idx` (e.g. `16` = gentle, `32` = balanced).
pub fn encode_inter_frame_lossy_aq(
    frame: &Yuv420Frame<'_>,
    prev_rec: &Yuv420Frame<'_>,
    cfg: LossyConfig,
    strength: u8,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    encode_lossy_aq(frame, Some(prev_rec), cfg, strength)
}

/// Encodes a lossy Profile 0 keyframe with AQ and explicit chroma quantizer deltas (`-15..=15`).
pub fn encode_intra_keyframe_lossy_chroma(
    frame: &Yuv420Frame<'_>,
    cfg: LossyConfig,
    aq_strength: u8,
    delta_q_uv_dc: i8,
    delta_q_uv_ac: i8,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    encode_lossy_aq_chroma(frame, None, cfg, aq_strength, delta_q_uv_dc, delta_q_uv_ac)
}

/// Encodes a lossy Profile 0 inter frame with AQ and explicit chroma quantizer deltas (`-15..=15`).
pub fn encode_inter_frame_lossy_chroma(
    frame: &Yuv420Frame<'_>,
    prev_rec: &Yuv420Frame<'_>,
    cfg: LossyConfig,
    aq_strength: u8,
    delta_q_uv_dc: i8,
    delta_q_uv_ac: i8,
) -> Result<(Vec<u8>, Yuv420Buf)> {
    encode_lossy_aq_chroma(
        frame,
        Some(prev_rec),
        cfg,
        aq_strength,
        delta_q_uv_dc,
        delta_q_uv_ac,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn frame_validation_rejects_short_buffers() {
        let y = vec![128u8; 64];
        let uv = vec![128u8; 16];
        assert!(Yuv420Frame::new(64, 64, &y, &uv, &uv).is_err());
        assert!(Yuv420Frame::from_packed(64, 64, &y).is_err());
        assert!(encode_ivf_keyframes(&[], 30, 1).is_err());
    }

    #[test]
    fn inter_compressed_header_full_builds_cleanly() {
        let hdr = build_inter_compressed_header_full(true, true, [20, 10, 5]);
        assert!(hdr.len() >= 4);
    }

    #[test]
    fn rect_mv_ref_intra_neighbors_match_libvpx_all_6_sizes() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        struct ResetGuard;
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                FORCE_RECT_AT.with(|c| c.set(None));
                FORCE_SPLIT_SB.with(|c| c.set(None));
                FORCE_INTRA_AT.with(|c| c.set(None));
            }
        }
        let _guard = ResetGuard;

        let w = 128u32;
        let h = 128u32;
        let wu = w as usize;
        let hu = h as usize;
        let mut y0 = vec![128u8; wu * hu];
        for r in 0..hu {
            for c in 0..wu {
                y0[r * wu + c] = (((c * 5 + r * 3) ^ ((c >> 2) * 13)) & 0xFF) as u8;
            }
        }
        let u0 = vec![128u8; wu * hu / 4];
        let v0 = vec![128u8; wu * hu / 4];
        let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
        let cfg = LossyConfig {
            q_idx: 80,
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
            fast_me: true,
        };
        let (pk, rk) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();

        let check_vpx = |pp: &[u8]| -> bool {
            let ivf = mux_ivf(w as u16, h as u16, 30, 1, &[(0, &pk), (1, pp)]).unwrap();
            let mut child = Command::new("ffmpeg")
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-c:v",
                    "libvpx-vp9",
                    "-f",
                    "ivf",
                    "-i",
                    "pipe:0",
                    "-f",
                    "null",
                    "-",
                ])
                .stdin(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            child.stdin.as_mut().unwrap().write_all(&ivf).unwrap();
            drop(child.stdin.take());
            let out = child.wait_with_output().unwrap();
            out.status.success() && out.stderr.is_empty()
        };

        let cases: &[(&str, usize, usize, PartitionChoice, usize)] = &[
            ("64X32", 8, 4, PartitionChoice::Horz, 8),
            ("32X64", 4, 8, PartitionChoice::Vert, 8),
            ("32X16", 4, 2, PartitionChoice::Horz, 4),
            ("16X32", 2, 4, PartitionChoice::Vert, 4),
            ("16X8", 2, 1, PartitionChoice::Horz, 2),
            ("8X16", 1, 2, PartitionChoice::Vert, 2),
        ];
        for &(name, bw, bh, ch, fbs) in cases {
            FORCE_RECT_AT.with(|c| c.set(Some((8, 8, fbs, ch))));
            for dc in 0..bw {
                FORCE_SPLIT_SB.with(|c| c.set(Some((0, 8))));
                FORCE_INTRA_AT.with(|c| c.set(Some((7, 8 + dc))));
                let (pp, _) = encode_inter_frame_lossy_cfg(&f0, &rk.as_frame(), cfg).unwrap();
                assert!(
                    check_vpx(&pp),
                    "libvpx rejected {name} with INTRA neighbor above at dc={dc}"
                );
            }
            for dr in 0..bh {
                FORCE_SPLIT_SB.with(|c| c.set(Some((8, 0))));
                FORCE_INTRA_AT.with(|c| c.set(Some((8 + dr, 7))));
                let (pp, _) = encode_inter_frame_lossy_cfg(&f0, &rk.as_frame(), cfg).unwrap();
                assert!(
                    check_vpx(&pp),
                    "libvpx rejected {name} with INTRA neighbor left at dr={dr}"
                );
            }
        }
    }

    #[test]
    fn replay_skip_counts_rect_matches_manual_grid() {
        use crate::loopfilter::pack_wh;
        let mi_cols = 16usize;
        let mi_rows = 8usize;
        let mut bs = vec![pack_wh(8, 8); mi_cols * mi_rows];
        let mut skip = vec![false; mi_cols * mi_rows];
        // SB (0,0): HORZ 64x32 -> top skipped, bottom coded
        for r in 0..4 {
            for c in 0..8 {
                bs[r * mi_cols + c] = pack_wh(8, 4);
                skip[r * mi_cols + c] = true;
            }
        }
        for r in 4..8 {
            for c in 0..8 {
                bs[r * mi_cols + c] = pack_wh(8, 4);
                skip[r * mi_cols + c] = false;
            }
        }
        // SB (0,1): VERT 32x64 -> left coded, right skipped
        for r in 0..8 {
            for c in 8..12 {
                bs[r * mi_cols + c] = pack_wh(4, 8);
                skip[r * mi_cols + c] = false;
            }
            for c in 12..16 {
                bs[r * mi_cols + c] = pack_wh(4, 8);
                skip[r * mi_cols + c] = true;
            }
        }
        let counts = replay_skip_counts(&bs, &skip, mi_cols, mi_rows);
        // Leaf 1 (0,0 8x4): a=0,l=0 => ctx=0, skip=true
        // Leaf 2 (4,0 8x4): a=1,l=0 => ctx=1, skip=false
        // Leaf 3 (0,8 4x8): a=0,l=1 => ctx=1, skip=false
        // Leaf 4 (0,12 4x8): a=0,l=0 => ctx=0, skip=true
        assert_eq!(counts, [[0, 2], [2, 0], [0, 0]]);
    }

    #[test]
    fn rect_partitions_all_6_sizes_zero_drift_ffmpeg_and_libvpx() {
        struct ResetGuard;
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                FORCE_RECT_PATTERN.with(|c| c.set(false));
            }
        }
        FORCE_RECT_PATTERN.with(|c| c.set(true));
        let _guard = ResetGuard;

        let cfg = LossyConfig {
            q_idx: 80,
            tx_8x8: true,
            tx_16x16: true,
            tx_32x32: true,
            tx_select: true,
            intra_modes: true,
            adaptive_split: true,
            split_8x8: false,
            loop_filter_level: 24,
            adaptive_probs: true,
            inter_me: true,
            subpel_me: true,
            fast_me: false,
        };

        for &(w, h, tiles) in &[
            (256u32, 256u32, 0u8),
            (256u32, 120u32, 0u8),
            (256u32, 120u32, 1u8),
        ] {
            let wu = w as usize;
            let hu = h as usize;
            let uv_w = w.div_ceil(2) as usize;
            let uv_h = h.div_ceil(2) as usize;

            let make_frame = |shift: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
                let mut y = vec![0u8; wu * hu];
                let mut u = vec![128u8; uv_w * uv_h];
                let mut v = vec![128u8; uv_w * uv_h];
                for r in 0..hu {
                    for c in 0..wu {
                        let x = c + shift * 5;
                        let yy = r + shift * 3;
                        y[r * wu + c] =
                            (((x * 5 + yy * 3) ^ ((x >> 2) * 17) ^ ((yy >> 3) * 31)) & 0xFF) as u8;
                    }
                }
                for r in 0..uv_h {
                    for c in 0..uv_w {
                        u[r * uv_w + c] = (((c * 7 + r * 5 + shift * 11) % 200) + 28) as u8;
                        v[r * uv_w + c] = (((c * 3 + r * 11 + shift * 13) % 200) + 28) as u8;
                    }
                }
                (y, u, v)
            };

            let (y0, u0, v0) = make_frame(0);
            let (y1, u1, v1) = make_frame(1);
            let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
            let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();

            let (pkt_k, rec_k) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();
            let (pkt_p, rec_p) = if tiles == 1 {
                encode_inter_frame_lossy_tiled_chroma(&f1, &rec_k.as_frame(), cfg, 0, 0, 0).unwrap()
            } else {
                encode_inter_frame_lossy_cfg(&f1, &rec_k.as_frame(), cfg).unwrap()
            };

            let ivf = mux_ivf(w as u16, h as u16, 30, 1, &[(0, &pkt_k), (1, &pkt_p)]).unwrap();
            let decode = |dec: Option<&str>| -> Vec<u8> {
                use std::io::Write;
                use std::process::{Command, Stdio};
                let mut cmd = Command::new("ffmpeg");
                cmd.args(["-hide_banner", "-loglevel", "error"]);
                if let Some(d) = dec {
                    cmd.args(["-c:v", d]);
                }
                cmd.args([
                    "-f", "ivf", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1",
                ]);
                let mut child = cmd
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .expect("ffmpeg must be installed");
                child
                    .stdin
                    .as_mut()
                    .unwrap()
                    .write_all(&ivf)
                    .expect("write ivf to ffmpeg stdin");
                drop(child.stdin.take());
                let out = child.wait_with_output().expect("wait on ffmpeg");
                assert!(
                    out.status.success(),
                    "ffmpeg decode failed for {dec:?}: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
                out.stdout
            };
            let ff = decode(None);
            let vpx = decode(Some("libvpx-vp9"));

            let mut expected = Vec::new();
            for rec in [&rec_k, &rec_p] {
                expected.extend_from_slice(&rec.y);
                expected.extend_from_slice(&rec.u);
                expected.extend_from_slice(&rec.v);
            }
            assert_eq!(ff, vpx, "rect {w}x{h} t={tiles}: ffmpeg vs libvpx mismatch");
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
                "rect {w}x{h} t={tiles}: rec drift: {diffs:?}"
            );
        }
    }
}
