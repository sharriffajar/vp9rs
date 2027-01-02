#![forbid(unsafe_code)]
#![cfg_attr(feature = "simd", feature(portable_simd))]

//! Pure-Rust, zero-dependency VP9 bitstream, entropy coder,
//! superframe index, IVF container, and WebM alpha side-stream core engine.
//! See `NOTICE` and `LICENSE-BSD` for normative VP9 table attributions.

pub mod adst;
pub mod alpha;
pub mod backend;
pub mod bitio;
pub mod bool_coder;
pub mod coef_probs;
pub mod encoder;
pub mod error;
pub mod header;
pub mod intra;
pub mod ivf;
pub mod keyframe;
pub mod loopfilter;
pub mod me;
pub mod prob_update;
pub mod rc;
pub mod superframe;
pub mod tables;
pub mod tx16;
pub mod tx32;
pub mod webm;

pub use alpha::{
    pack_webm_alpha_header, pair_alpha_packet, unpack_webm_alpha_header, AlphaPairedPacket,
    WEBM_ALPHA_BLOCK_ADD_ID,
};
pub use backend::{
    align_row_pitch, encode_from_analysis, encode_from_packed_analysis,
    read_aligned_rgba_to_yuva420, AnalysisBackend, BlockDecision, CpuAnalysisBackend,
    EntropyStateSnapshot, FrameAnalysis, GpuPixelFormat, PackedCoeffBuffer, PackedFrameAnalysis,
    PlaneLayout, ZeroCopyFrameDesc, ZeroCopyFrameSource, BLOCK_DECISION_SIZE,
    ENTROPY_STATE_BYTE_SIZE, ENTROPY_STATE_HEADER_SIZE, ENTROPY_STATE_MAGIC,
    ENTROPY_STATE_PAYLOAD_SIZE, ENTROPY_STATE_VERSION, PACKED_BLOCK_FLAG_EXT_I32,
    PACKED_COEFF_HEADER_SIZE, PACKED_COEFF_MAGIC, PACKED_COEFF_VERSION,
    WGPU_COPY_BYTES_PER_ROW_ALIGNMENT,
};
pub use bitio::{BitReader, BitWriter};
pub use bool_coder::{BoolDecoder, BoolEncoder};
pub use encoder::{
    build_lossless_inter_compressed_header, build_lossless_keyframe_compressed_header,
    build_show_existing_frame_packet, encode_inter_frame, encode_inter_frame_lossy,
    encode_inter_frame_lossy_aq, encode_inter_frame_lossy_cfg, encode_inter_frame_lossy_chroma,
    encode_inter_frame_lossy_compound, encode_inter_frame_lossy_refs,
    encode_inter_frame_lossy_refs_hybrid, encode_inter_frame_lossy_refs_hybrid_state,
    encode_inter_frame_lossy_refs_lf, encode_inter_frame_lossy_refs_lf_state,
    encode_inter_frame_lossy_refs_show, encode_inter_frame_lossy_refs_show_state,
    encode_inter_frame_lossy_refs_state, encode_inter_frame_lossy_tiled,
    encode_inter_frame_lossy_tiled_chroma, encode_intra_keyframe, encode_intra_keyframe_lossy,
    encode_intra_keyframe_lossy_aq, encode_intra_keyframe_lossy_cfg,
    encode_intra_keyframe_lossy_chroma, encode_intra_keyframe_lossy_lf,
    encode_intra_keyframe_lossy_tiled, encode_intra_keyframe_lossy_tiled_chroma,
    encode_ivf_keyframes, fdct4x4, fdct8x8, fwht4x4, idct4x4_add, idct8x8_add, iwht4x4,
    LossyConfig, PrevFrameMiState, Yuv420Buf, Yuv420Frame, DEFAULT_PARTITION_PROBS,
};
pub use error::{Result, Vp9Error, MAX_FRAME_DIMENSION, MAX_IVF_FRAME_SIZE, MAX_SUPERFRAME_SIZE};
pub use header::{
    parse_compressed_header_info, parse_uncompressed_header, parse_uncompressed_header_with_ctx,
    tile_cols_log2_bounds, write_uncompressed_header, ColorConfig, ColorRange, ColorSpace,
    CompressedHeaderInfo, FrameSizeContext, FrameType, InterpolationFilter, LoopFilterParams,
    QuantizationParams, SegFeature, SegmentationParams, TxMode, UncompressedFrameHeader,
    VP9_SYNC_CODE,
};
pub use ivf::{
    demux_ivf, mux_ivf, parse_ivf_header, write_ivf_header, IvfHeader, IvfPacket, IvfPacketSlice,
    IVF_FOURCC_VP9, IVF_FRAME_HEADER_SIZE, IVF_HEADER_SIZE, IVF_SIGNATURE,
};
pub use keyframe::{build_header_skeleton_keyframe, default_profile0_color};
pub use loopfilter::{LoopFilterTuning, DEFAULT_MODE_DELTAS, DEFAULT_REF_DELTAS};
pub use rc::{crf_to_q, BitrateMode, RateControlMode, RateControlStats, RateController};
pub use superframe::{build_superframe, parse_superframe_index, split_superframe, SuperframeIndex};
pub use webm::{
    inspect_webm_summary, mux_webm_vp9, rgba_to_yuva420, WebmAlphaEncoder, WebmFrame, WebmSummary,
};
