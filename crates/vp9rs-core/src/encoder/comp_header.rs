//! Compressed-header probability tables and writers for keyframes, inter, and compound frames.

use crate::bool_coder::BoolEncoder;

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
pub(super) const PARTITION_64X64_NONE_PROB: u8 = 174;

/// Default `comp_ref_prob[5]` (`webmproject/libvpx` `vp9/common/vp9_entropymode.c`).
pub(super) const DEFAULT_COMP_REF_PROBS: [u8; 5] = [50, 126, 123, 221, 226];

/// Exact `vp9_get_pred_context_comp_ref_p` for all-compound frames where
/// `comp_fixed_ref = ALTREF_FRAME` and `comp_var_ref = [LAST_FRAME, GOLDEN_FRAME]`.
#[inline]
pub(super) fn comp_ref_ctx(above: Option<u8>, left: Option<u8>) -> usize {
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

#[allow(clippy::too_many_arguments)]
pub(super) fn build_compound_compressed_header(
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

/// Default keyframe partition probabilities (`vp9_kf_partition_probs[16][3]`, BSD-3-Clause
/// `webmproject/libvpx` `vp9/common/vp9_entropymode.c`, VP9 spec §10.5).
pub(super) const KF_PARTITION_PROBS: [[u8; 3]; 16] = [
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

/// Default keyframe `y_mode` probability for `DC_PRED` when above=`DC_PRED`, left=`DC_PRED`.
/// First node of `default_kf_y_mode_probs[0][0]` (VP9 spec §10.5).
pub(super) const KF_Y_MODE_DC_DC_PROB: u8 = 137;

/// Default keyframe `uv_mode` probability for `DC_PRED` when `y_mode`=`DC_PRED`.
/// First node of `default_kf_uv_mode_probs[0]` (VP9 spec §10.5).
pub(super) const KF_UV_MODE_DC_PROB: u8 = 144;

/// Default skip flag probabilities (`default_skip_probs[3]`, VP9 spec §10.5).
pub(super) const DEFAULT_SKIP_PROBS: [u8; 3] = [192, 128, 64];

/// Default `is_inter` probabilities (`default_is_inter_probs[4]`, VP9 spec §10.5).
pub(super) const DEFAULT_IS_INTER_PROBS: [u8; 4] = [9, 102, 187, 225];

pub(super) fn optimize_inter_mode_probs(im_counts: &[[[u32; 2]; 3]; 7]) -> [[u8; 3]; 7] {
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
pub(super) const DEFAULT_SINGLE_REF_PROB_0: [u8; 5] = [33, 77, 142, 172, 238];
pub(super) const DEFAULT_SINGLE_REF_PROBS: [[u8; 2]; 5] =
    [[33, 16], [77, 74], [142, 142], [172, 170], [238, 247]];

/// Exact `vp9_get_pred_context_single_ref_p1` for all-inter single-reference frames.
/// Exact `vp9_get_pred_context_single_ref_p1` (supports `0 = INTRA_FRAME`, `1 = LAST`, `2 = GOLDEN`, `3 = ALTREF`).
pub(super) fn single_ref_ctx_p1(above: Option<u8>, left: Option<u8>) -> usize {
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
pub(super) fn single_ref_ctx_p2(above: Option<u8>, left: Option<u8>) -> usize {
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

pub(super) fn optimize_single_ref_probs(counts: &[[[u32; 2]; 2]; 5]) -> [[u8; 2]; 5] {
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

pub(super) fn build_inter_compressed_header(lossy: bool) -> Vec<u8> {
    build_inter_compressed_header_opts(lossy, false)
}

pub(super) fn build_inter_compressed_header_opts(lossy: bool, tx_8x8: bool) -> Vec<u8> {
    build_inter_compressed_header_full(lossy, tx_8x8, DEFAULT_SKIP_PROBS)
}

pub(super) fn build_inter_compressed_header_full(
    lossy: bool,
    tx_8x8: bool,
    skip_probs: [u8; 3],
) -> Vec<u8> {
    build_inter_compressed_header_full_tx(lossy, tx_8x8, false, skip_probs)
}

pub(super) fn build_inter_compressed_header_full_tx(
    lossy: bool,
    tx_8x8: bool,
    tx_16x16: bool,
    skip_probs: [u8; 3],
) -> Vec<u8> {
    build_inter_compressed_header_full_tx_cp(lossy, tx_8x8, tx_16x16, skip_probs, None)
}

pub(super) fn build_inter_compressed_header_full_tx_cp(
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

pub(super) fn build_inter_compressed_header_full_tx_cp_sel(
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
pub(super) fn build_inter_compressed_header_full_tx_cp_sel_16(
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
pub(super) fn build_inter_compressed_header_full_tx_cp_sel_32(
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

pub(super) fn build_keyframe_compressed_header(lossy: bool) -> Vec<u8> {
    build_keyframe_compressed_header_opts(lossy, false)
}

pub(super) fn build_keyframe_compressed_header_opts(lossy: bool, tx_8x8: bool) -> Vec<u8> {
    build_keyframe_compressed_header_full(lossy, tx_8x8, DEFAULT_SKIP_PROBS)
}

pub(super) fn build_keyframe_compressed_header_full(
    lossy: bool,
    tx_8x8: bool,
    skip_probs: [u8; 3],
) -> Vec<u8> {
    build_keyframe_compressed_header_full_tx(lossy, tx_8x8, false, skip_probs)
}

pub(super) fn build_keyframe_compressed_header_full_tx(
    lossy: bool,
    tx_8x8: bool,
    tx_16x16: bool,
    skip_probs: [u8; 3],
) -> Vec<u8> {
    build_keyframe_compressed_header_full_tx_cp(lossy, tx_8x8, tx_16x16, skip_probs, None)
}

pub(super) fn build_keyframe_compressed_header_full_tx_cp(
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

pub(super) fn build_keyframe_compressed_header_full_tx_cp_sel(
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
pub(super) fn build_keyframe_compressed_header_full_tx_cp_sel_16(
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
pub(super) fn build_keyframe_compressed_header_full_tx_cp_sel_32(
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
pub(super) fn write_frame_coef_probs_section(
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
