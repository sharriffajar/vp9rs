use crate::bool_coder::BoolEncoder;
use crate::error::{Result, Vp9Error};
use crate::header::{
    write_uncompressed_header, ColorConfig, ColorRange, ColorSpace, FrameType, LoopFilterParams,
    QuantizationParams, SegmentationParams, UncompressedFrameHeader,
};

/// Builds a VP9 uncompressed + minimal compressed header frame packet for inspection
/// and round-trip testing.
///
/// NOTE: This produces a header-valid VP9 container/bitstream skeleton with a bool-coded
/// compressed header (`tx_mode` + probability update flags = 0). It is NOT a full
/// pixel-reconstructing VP9 video encoder with transform/quant/partition/mode coding;
/// use `libvpx-vp9` (or a future full VP9 encoder module) for full macroblock/superblock
/// pixel encoding.
pub fn build_header_skeleton_keyframe(
    width: u32,
    height: u32,
    profile: u8,
    base_q_idx: u8,
    color_config: ColorConfig,
    payload: &[u8],
) -> Result<Vec<u8>> {
    // Minimal bool-coded compressed header for a keyframe:
    // tx_mode = ONLY_4X4 (00) if not lossless, then 0 bits for prob updates.
    let mut comp_enc = BoolEncoder::new();
    if base_q_idx != 0 {
        comp_enc.write_lit(2, 0); // ONLY_4X4
    }
    // coef_probs update flags (all false for 4 tx sizes)
    comp_enc.write_bool(252, false);
    // skip probs, etc. not present for keyframe beyond coef probs
    let comp_bytes = comp_enc.finish();

    let hdr = UncompressedFrameHeader {
        profile,
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        frame_type: FrameType::KeyFrame,
        show_frame: true,
        error_resilient_mode: true,
        intra_only: false,
        reset_frame_context: 0,
        color_config,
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
        interpolation_filter: crate::header::InterpolationFilter::EightTap,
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
            base_q_idx,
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

    let mut uncomp = write_uncompressed_header(&hdr)?;
    uncomp.extend_from_slice(&comp_bytes);
    uncomp.extend_from_slice(payload);
    Ok(uncomp)
}

/// Default Profile 0 8-bit 4:2:0 BT.601 color config helper.
pub fn default_profile0_color() -> ColorConfig {
    ColorConfig {
        bit_depth: 8,
        color_space: ColorSpace::Bt601,
        color_range: ColorRange::Limited,
        subsampling_x: 1,
        subsampling_y: 1,
    }
}
