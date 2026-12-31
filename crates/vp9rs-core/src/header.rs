use crate::bitio::{BitReader, BitWriter};
use crate::bool_coder::BoolDecoder;
use crate::error::{Result, Vp9Error, MAX_FRAME_DIMENSION};

/// VP9 sync code bytes for keyframes and intra-only frames.
pub const VP9_SYNC_CODE: [u8; 3] = [0x49, 0x83, 0x42];

/// Segmentation feature bit widths (VP9 spec §6.2.14).
pub const SEG_FEATURE_BITS: [u8; 4] = [8, 6, 2, 0];

/// Segmentation feature signedness (VP9 spec §6.2.14).
pub const SEG_FEATURE_SIGNED: [bool; 4] = [true, true, false, false];

/// VP9 Frame Type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameType {
    KeyFrame = 0,
    InterFrame = 1,
}

/// VP9 Color Space (VP9 spec §6.2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorSpace {
    Unknown = 0,
    Bt601 = 1,
    Bt709 = 2,
    Smpte170 = 3,
    Smpte240 = 4,
    Bt2020 = 5,
    Reserved = 6,
    Rgb = 7,
}

impl ColorSpace {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Unknown),
            1 => Ok(Self::Bt601),
            2 => Ok(Self::Bt709),
            3 => Ok(Self::Smpte170),
            4 => Ok(Self::Smpte240),
            5 => Ok(Self::Bt2020),
            6 => Ok(Self::Reserved),
            7 => Ok(Self::Rgb),
            _ => Err(Vp9Error::InvalidColorConfig),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::Bt601 => "BT.601",
            Self::Bt709 => "BT.709",
            Self::Smpte170 => "SMPTE-170",
            Self::Smpte240 => "SMPTE-240",
            Self::Bt2020 => "BT.2020",
            Self::Reserved => "Reserved",
            Self::Rgb => "sRGB/RGB",
        }
    }
}

/// VP9 Color Range (VP9 spec §6.2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorRange {
    Limited = 0,
    Full = 1,
}

/// VP9 Interpolation Filter (VP9 spec §6.2.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterpolationFilter {
    /// Note: bitstream values follow FFmpeg/libvpx decoder behavior (verified empirically):
    /// raw 0 = Smooth, raw 1 = Regular, raw 2 = Sharp, raw 3 = Bilinear.
    EightTapSmooth = 0,
    EightTap = 1,
    EightTapSharp = 2,
    Bilinear = 3,
    Switchable = 4,
}

/// VP9 Transform Mode from compressed header (VP9 spec §6.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxMode {
    Only4x4 = 0,
    Allow8x8 = 1,
    Allow16x16 = 2,
    Allow32x32 = 3,
    Select = 4,
}

/// VP9 Color Configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorConfig {
    pub bit_depth: u8,
    pub color_space: ColorSpace,
    pub color_range: ColorRange,
    pub subsampling_x: u8,
    pub subsampling_y: u8,
}

impl Default for ColorConfig {
    fn default() -> Self {
        Self {
            bit_depth: 8,
            color_space: ColorSpace::Bt601,
            color_range: ColorRange::Limited,
            subsampling_x: 1,
            subsampling_y: 1,
        }
    }
}

/// VP9 Loop Filter Parameters (VP9 spec §6.2.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopFilterParams {
    pub level: u8,
    pub sharpness: u8,
    pub delta_enabled: bool,
    pub delta_update: bool,
    pub ref_deltas: [Option<i8>; 4],
    pub mode_deltas: [Option<i8>; 2],
}

impl Default for LoopFilterParams {
    fn default() -> Self {
        Self {
            level: 0,
            sharpness: 0,
            delta_enabled: true,
            delta_update: false,
            ref_deltas: [None; 4],
            mode_deltas: [None; 2],
        }
    }
}

/// VP9 Quantization Parameters (VP9 spec §6.2.9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QuantizationParams {
    pub base_q_idx: u8,
    pub delta_q_y_dc: i8,
    pub delta_q_uv_dc: i8,
    pub delta_q_uv_ac: i8,
}

impl QuantizationParams {
    /// Returns true if all quantizer indices are zero (VP9 lossless mode).
    pub fn is_lossless(&self) -> bool {
        self.base_q_idx == 0
            && self.delta_q_y_dc == 0
            && self.delta_q_uv_dc == 0
            && self.delta_q_uv_ac == 0
    }
}

/// VP9 Segmentation Feature entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SegFeature {
    pub enabled: bool,
    pub data: i16,
}

/// VP9 Segmentation Parameters (VP9 spec §6.2.14).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SegmentationParams {
    pub enabled: bool,
    pub update_map: bool,
    pub tree_probs: [Option<u8>; 7],
    pub temporal_update: bool,
    pub pred_probs: [Option<u8>; 3],
    pub update_data: bool,
    pub abs_or_delta_update: bool,
    pub features: [[SegFeature; 4]; 8],
}

/// VP9 Uncompressed Frame Header (VP9 spec §6.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UncompressedFrameHeader {
    pub profile: u8,
    pub show_existing_frame: bool,
    pub frame_to_show_map_idx: u8,
    pub frame_type: FrameType,
    pub show_frame: bool,
    pub error_resilient_mode: bool,
    pub intra_only: bool,
    pub reset_frame_context: u8,
    pub color_config: ColorConfig,
    pub refresh_frame_flags: u8,
    pub ref_frame_idx: [u8; 3],
    pub ref_frame_sign_bias: [bool; 3],
    pub frame_size_from_ref: Option<u8>,
    pub width: u32,
    pub height: u32,
    pub render_and_frame_size_different: bool,
    pub render_width: u32,
    pub render_height: u32,
    pub allow_high_precision_mv: bool,
    pub interpolation_filter: InterpolationFilter,
    pub refresh_frame_context: bool,
    pub frame_parallel_decoding_mode: bool,
    pub frame_context_idx: u8,
    pub loop_filter: LoopFilterParams,
    pub quantizer: QuantizationParams,
    pub segmentation: SegmentationParams,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    pub header_size_in_bytes: u16,
    /// Size of the byte-aligned uncompressed header in bytes.
    pub uncompressed_header_bytes: usize,
}

/// Partial parsed metadata from the VP9 bool-coded compressed header (§6.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressedHeaderInfo {
    pub tx_mode: TxMode,
    pub is_lossless: bool,
    pub bits_consumed: usize,
}

/// Reference state tracker for accurate inter-frame width/tile calculation across a stream.
#[derive(Debug, Clone, Default)]
pub struct FrameSizeContext {
    pub ref_sizes: [(u32, u32); 8],
    pub last_width: u32,
    pub last_height: u32,
}

impl FrameSizeContext {
    pub fn update(&mut self, hdr: &UncompressedFrameHeader) {
        if hdr.show_existing_frame {
            return;
        }
        if hdr.width > 0 && hdr.height > 0 {
            self.last_width = hdr.width;
            self.last_height = hdr.height;
            for slot in 0..8u8 {
                if (hdr.refresh_frame_flags & (1 << slot)) != 0 {
                    self.ref_sizes[usize::from(slot)] = (hdr.width, hdr.height);
                }
            }
        }
    }
}

/// Computes `(min_log2_tile_cols, max_log2_tile_cols)` per VP9 spec §6.2.15.
pub fn tile_cols_log2_bounds(frame_width: u32) -> (u8, u8) {
    let mi_cols = (frame_width.saturating_add(7)) >> 3;
    let sb64_cols = (mi_cols.saturating_add(7)) >> 3;

    let mut min_log2 = 0u8;
    while (64u32 << min_log2) < sb64_cols && min_log2 < 6 {
        min_log2 += 1;
    }

    let mut max_log2 = 1u8;
    while (sb64_cols >> max_log2) >= 4 && max_log2 < 7 {
        max_log2 += 1;
    }
    max_log2 -= 1;
    if max_log2 < min_log2 {
        max_log2 = min_log2;
    }
    (min_log2, max_log2)
}

fn validate_dims(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 || width > MAX_FRAME_DIMENSION || height > MAX_FRAME_DIMENSION {
        return Err(Vp9Error::InvalidDimensions { width, height });
    }
    Ok(())
}

#[inline]
fn read_sync_code(br: &mut BitReader<'_>) -> Result<()> {
    let raw = br.read_bits(24)?;
    if raw != 0x49_83_42 {
        return Err(Vp9Error::InvalidSyncCode([
            (raw >> 16) as u8,
            (raw >> 8) as u8,
            raw as u8,
        ]));
    }
    Ok(())
}

fn read_color_config(br: &mut BitReader<'_>, profile: u8) -> Result<ColorConfig> {
    let bit_depth = if profile >= 2 {
        let ten_or_twelve = br.read_bit()?;
        if ten_or_twelve {
            12
        } else {
            10
        }
    } else {
        8
    };
    let cs = ColorSpace::from_u8(br.read_bits(3)? as u8)?;
    if cs != ColorSpace::Rgb {
        let color_range = if br.read_bit()? {
            ColorRange::Full
        } else {
            ColorRange::Limited
        };
        let (subsampling_x, subsampling_y) = if profile == 1 || profile == 3 {
            let sx = u8::from(br.read_bit()?);
            let sy = u8::from(br.read_bit()?);
            if sx == 1 && sy == 1 {
                return Err(Vp9Error::InvalidColorConfig);
            }
            if br.read_bit()? {
                return Err(Vp9Error::NonZeroReservedBit);
            }
            (sx, sy)
        } else {
            (1, 1)
        };
        Ok(ColorConfig {
            bit_depth,
            color_space: cs,
            color_range,
            subsampling_x,
            subsampling_y,
        })
    } else {
        if profile != 1 && profile != 3 {
            return Err(Vp9Error::InvalidColorConfig);
        }
        if br.read_bit()? {
            return Err(Vp9Error::NonZeroReservedBit);
        }
        Ok(ColorConfig {
            bit_depth,
            color_space: ColorSpace::Rgb,
            color_range: ColorRange::Full,
            subsampling_x: 0,
            subsampling_y: 0,
        })
    }
}

fn write_color_config(bw: &mut BitWriter, profile: u8, cfg: &ColorConfig) -> Result<()> {
    if profile >= 2 {
        match cfg.bit_depth {
            10 => bw.write_bit(false),
            12 => bw.write_bit(true),
            _ => return Err(Vp9Error::InvalidColorConfig),
        }
    } else if cfg.bit_depth != 8 {
        return Err(Vp9Error::InvalidColorConfig);
    }
    bw.write_bits(3, cfg.color_space as u32);
    if cfg.color_space != ColorSpace::Rgb {
        bw.write_bit(cfg.color_range == ColorRange::Full);
        if profile == 1 || profile == 3 {
            if cfg.subsampling_x != 0 && cfg.subsampling_y != 0 {
                return Err(Vp9Error::InvalidColorConfig);
            }
            bw.write_bit(cfg.subsampling_x != 0);
            bw.write_bit(cfg.subsampling_y != 0);
            bw.write_bit(false);
        } else if cfg.subsampling_x != 1 || cfg.subsampling_y != 1 {
            return Err(Vp9Error::InvalidColorConfig);
        }
    } else {
        if profile != 1 && profile != 3 {
            return Err(Vp9Error::InvalidColorConfig);
        }
        bw.write_bit(false);
    }
    Ok(())
}

fn read_frame_size(br: &mut BitReader<'_>) -> Result<(u32, u32)> {
    let w = br.read_bits(16)? + 1;
    let h = br.read_bits(16)? + 1;
    validate_dims(w, h)?;
    Ok((w, h))
}

fn read_render_size(br: &mut BitReader<'_>, width: u32, height: u32) -> Result<(bool, u32, u32)> {
    let diff = br.read_bit()?;
    if diff {
        let rw = br.read_bits(16)? + 1;
        let rh = br.read_bits(16)? + 1;
        validate_dims(rw, rh)?;
        Ok((true, rw, rh))
    } else {
        Ok((false, width, height))
    }
}

fn read_delta_q(br: &mut BitReader<'_>) -> Result<i8> {
    if br.read_bit()? {
        Ok(br.read_signed_mag(4)? as i8)
    } else {
        Ok(0)
    }
}

fn write_delta_q(bw: &mut BitWriter, delta: i8) {
    if delta != 0 {
        bw.write_bit(true);
        bw.write_signed_mag(4, i32::from(delta.clamp(-15, 15)));
    } else {
        bw.write_bit(false);
    }
}

/// Parses a VP9 uncompressed frame header from a single VP9 frame payload (not a superframe).
pub fn parse_uncompressed_header(data: &[u8]) -> Result<UncompressedFrameHeader> {
    parse_uncompressed_header_with_ctx(data, None)
}

/// Parses a VP9 uncompressed frame header using an optional [`FrameSizeContext`] for inter frames.
pub fn parse_uncompressed_header_with_ctx(
    data: &[u8],
    ctx: Option<&FrameSizeContext>,
) -> Result<UncompressedFrameHeader> {
    let mut br = BitReader::new(data);

    let frame_marker = br.read_bits(2)? as u8;
    if frame_marker != 2 {
        return Err(Vp9Error::InvalidFrameMarker(frame_marker));
    }

    let profile_low = br.read_bit()? as u8;
    let profile_high = br.read_bit()? as u8;
    let profile = (profile_high << 1) | profile_low;
    if profile == 3 && br.read_bit()? {
        return Err(Vp9Error::NonZeroReservedBit);
    }

    let show_existing_frame = br.read_bit()?;
    if show_existing_frame {
        let frame_to_show_map_idx = br.read_bits(3)? as u8;
        let bytes = br.bytes_consumed_aligned();
        return Ok(UncompressedFrameHeader {
            profile,
            show_existing_frame: true,
            frame_to_show_map_idx,
            frame_type: FrameType::InterFrame,
            show_frame: true,
            error_resilient_mode: false,
            intra_only: false,
            reset_frame_context: 0,
            color_config: ColorConfig::default(),
            refresh_frame_flags: 0,
            ref_frame_idx: [0; 3],
            ref_frame_sign_bias: [false; 3],
            frame_size_from_ref: Some(frame_to_show_map_idx),
            width: ctx
                .map(|c| c.ref_sizes[usize::from(frame_to_show_map_idx)].0)
                .unwrap_or(0),
            height: ctx
                .map(|c| c.ref_sizes[usize::from(frame_to_show_map_idx)].1)
                .unwrap_or(0),
            render_and_frame_size_different: false,
            render_width: 0,
            render_height: 0,
            allow_high_precision_mv: false,
            interpolation_filter: InterpolationFilter::EightTap,
            refresh_frame_context: false,
            frame_parallel_decoding_mode: false,
            frame_context_idx: 0,
            loop_filter: LoopFilterParams::default(),
            quantizer: QuantizationParams::default(),
            segmentation: SegmentationParams::default(),
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            header_size_in_bytes: 0,
            uncompressed_header_bytes: bytes,
        });
    }

    let frame_type = if br.read_bit()? {
        FrameType::InterFrame
    } else {
        FrameType::KeyFrame
    };
    let show_frame = br.read_bit()?;
    let error_resilient_mode = br.read_bit()?;

    let mut intra_only = false;
    let mut reset_frame_context = 0u8;
    let mut color_config = ColorConfig {
        bit_depth: if profile >= 2 { 10 } else { 8 },
        ..ColorConfig::default()
    };
    let mut refresh_frame_flags = 0xFFu8;
    let mut ref_frame_idx = [0u8; 3];
    let mut ref_frame_sign_bias = [false; 3];
    let mut frame_size_from_ref = None;
    let (mut width, mut height) = (0u32, 0u32);
    let (render_diff, render_width, render_height);
    let mut allow_high_precision_mv = false;
    let mut interpolation_filter = InterpolationFilter::EightTap;

    if frame_type == FrameType::KeyFrame {
        read_sync_code(&mut br)?;
        color_config = read_color_config(&mut br, profile)?;
        let dims = read_frame_size(&mut br)?;
        width = dims.0;
        height = dims.1;
        let r = read_render_size(&mut br, width, height)?;
        render_diff = r.0;
        render_width = r.1;
        render_height = r.2;
    } else {
        if !show_frame {
            intra_only = br.read_bit()?;
        }
        if !error_resilient_mode {
            reset_frame_context = br.read_bits(2)? as u8;
        }
        if intra_only {
            read_sync_code(&mut br)?;
            if profile > 0 {
                color_config = read_color_config(&mut br, profile)?;
            } else {
                color_config = ColorConfig::default();
            }
            refresh_frame_flags = br.read_bits(8)? as u8;
            let dims = read_frame_size(&mut br)?;
            width = dims.0;
            height = dims.1;
            let r = read_render_size(&mut br, width, height)?;
            render_diff = r.0;
            render_width = r.1;
            render_height = r.2;
        } else {
            refresh_frame_flags = br.read_bits(8)? as u8;
            for i in 0..3 {
                ref_frame_idx[i] = br.read_bits(3)? as u8;
                ref_frame_sign_bias[i] = br.read_bit()?;
            }
            let mut found = false;
            for (i, &slot) in ref_frame_idx.iter().enumerate() {
                if br.read_bit()? {
                    found = true;
                    frame_size_from_ref = Some(slot);
                    if let Some(c) = ctx {
                        let (rw, rh) = c.ref_sizes[usize::from(slot)];
                        if rw > 0 && rh > 0 {
                            width = rw;
                            height = rh;
                        } else if c.last_width > 0 && c.last_height > 0 {
                            width = c.last_width;
                            height = c.last_height;
                        }
                    }
                    let _ = i;
                    break;
                }
            }
            if !found {
                let dims = read_frame_size(&mut br)?;
                width = dims.0;
                height = dims.1;
            }
            let r = read_render_size(&mut br, width, height)?;
            render_diff = r.0;
            render_width = r.1;
            render_height = r.2;
            allow_high_precision_mv = br.read_bit()?;
            let is_switchable = br.read_bit()?;
            interpolation_filter = if is_switchable {
                InterpolationFilter::Switchable
            } else {
                match br.read_bits(2)? {
                    0 => InterpolationFilter::EightTapSmooth,
                    1 => InterpolationFilter::EightTap,
                    2 => InterpolationFilter::EightTapSharp,
                    _ => InterpolationFilter::Bilinear,
                }
            };
        }
    }

    let (refresh_frame_context, frame_parallel_decoding_mode) = if !error_resilient_mode {
        (br.read_bit()?, br.read_bit()?)
    } else {
        (false, true)
    };
    let frame_context_idx = br.read_bits(2)? as u8;

    // Loop filter params (§6.2.8)
    let lf_level = br.read_bits(6)? as u8;
    let lf_sharpness = br.read_bits(3)? as u8;
    let lf_delta_enabled = br.read_bit()?;
    let mut lf_delta_update = false;
    let mut ref_deltas = [None; 4];
    let mut mode_deltas = [None; 2];
    if lf_delta_enabled {
        lf_delta_update = br.read_bit()?;
        if lf_delta_update {
            for slot in &mut ref_deltas {
                if br.read_bit()? {
                    *slot = Some(br.read_signed_mag(6)? as i8);
                }
            }
            for slot in &mut mode_deltas {
                if br.read_bit()? {
                    *slot = Some(br.read_signed_mag(6)? as i8);
                }
            }
        }
    }

    // Quantization params (§6.2.9)
    let base_q_idx = br.read_bits(8)? as u8;
    let delta_q_y_dc = read_delta_q(&mut br)?;
    let delta_q_uv_dc = read_delta_q(&mut br)?;
    let delta_q_uv_ac = read_delta_q(&mut br)?;

    // Segmentation params (§6.2.14)
    let mut segmentation = SegmentationParams {
        enabled: br.read_bit()?,
        ..SegmentationParams::default()
    };
    if segmentation.enabled {
        segmentation.update_map = br.read_bit()?;
        if segmentation.update_map {
            for p in &mut segmentation.tree_probs {
                if br.read_bit()? {
                    *p = Some(br.read_bits(8)? as u8);
                }
            }
            segmentation.temporal_update = br.read_bit()?;
            if segmentation.temporal_update {
                for p in &mut segmentation.pred_probs {
                    if br.read_bit()? {
                        *p = Some(br.read_bits(8)? as u8);
                    }
                }
            }
        }
        segmentation.update_data = br.read_bit()?;
        if segmentation.update_data {
            segmentation.abs_or_delta_update = br.read_bit()?;
            for seg in &mut segmentation.features {
                for (j, feat) in seg.iter_mut().enumerate() {
                    if br.read_bit()? {
                        feat.enabled = true;
                        let bits = SEG_FEATURE_BITS[j];
                        let mut val = if bits > 0 {
                            br.read_bits(bits)? as i16
                        } else {
                            0
                        };
                        if SEG_FEATURE_SIGNED[j] && br.read_bit()? {
                            val = -val;
                        }
                        feat.data = val;
                    }
                }
            }
        }
    }

    // Tile info (§6.2.15)
    let effective_width = if width > 0 {
        width
    } else {
        ctx.map(|c| c.last_width).unwrap_or(0)
    };
    let (tile_cols_log2, tile_rows_log2) = if effective_width > 0 {
        let (min_log2, max_log2) = tile_cols_log2_bounds(effective_width);
        let mut cols = min_log2;
        while cols < max_log2 {
            if br.read_bit()? {
                cols += 1;
            } else {
                break;
            }
        }
        let mut rows = u8::from(br.read_bit()?);
        if rows == 1 {
            rows += u8::from(br.read_bit()?);
        }
        (cols, rows)
    } else {
        return Err(Vp9Error::Unsupported(
            "frame_size_with_refs requires FrameSizeContext",
        ));
    };

    let header_size_in_bytes = br.read_bits(16)? as u16;
    br.byte_align()?;
    let uncompressed_header_bytes = br.bytes_consumed_aligned();

    Ok(UncompressedFrameHeader {
        profile,
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        frame_type,
        show_frame,
        error_resilient_mode,
        intra_only,
        reset_frame_context,
        color_config,
        refresh_frame_flags,
        ref_frame_idx,
        ref_frame_sign_bias,
        frame_size_from_ref,
        width,
        height,
        render_and_frame_size_different: render_diff,
        render_width,
        render_height,
        allow_high_precision_mv,
        interpolation_filter,
        refresh_frame_context,
        frame_parallel_decoding_mode,
        frame_context_idx,
        loop_filter: LoopFilterParams {
            level: lf_level,
            sharpness: lf_sharpness,
            delta_enabled: lf_delta_enabled,
            delta_update: lf_delta_update,
            ref_deltas,
            mode_deltas,
        },
        quantizer: QuantizationParams {
            base_q_idx,
            delta_q_y_dc,
            delta_q_uv_dc,
            delta_q_uv_ac,
        },
        segmentation,
        tile_cols_log2,
        tile_rows_log2,
        header_size_in_bytes,
        uncompressed_header_bytes,
    })
}

/// Serializes a VP9 uncompressed frame header into bytes (VP9 spec §6.2).
pub fn write_uncompressed_header(hdr: &UncompressedFrameHeader) -> Result<Vec<u8>> {
    if hdr.profile > 3 {
        return Err(Vp9Error::InvalidProfile(hdr.profile));
    }

    let mut bw = BitWriter::with_capacity(64);
    bw.write_bits(2, 2); // frame_marker = 0b10
    bw.write_bit((hdr.profile & 1) != 0);
    bw.write_bit(((hdr.profile >> 1) & 1) != 0);
    if hdr.profile == 3 {
        bw.write_bit(false);
    }

    bw.write_bit(hdr.show_existing_frame);
    if hdr.show_existing_frame {
        bw.write_bits(3, u32::from(hdr.frame_to_show_map_idx & 7));
        return Ok(bw.finish());
    }

    bw.write_bit(hdr.frame_type == FrameType::InterFrame);
    bw.write_bit(hdr.show_frame);
    bw.write_bit(hdr.error_resilient_mode);

    if hdr.frame_type == FrameType::KeyFrame {
        validate_dims(hdr.width, hdr.height)?;
        for &b in &VP9_SYNC_CODE {
            bw.write_bits(8, u32::from(b));
        }
        write_color_config(&mut bw, hdr.profile, &hdr.color_config)?;
        bw.write_bits(16, hdr.width - 1);
        bw.write_bits(16, hdr.height - 1);
        bw.write_bit(hdr.render_and_frame_size_different);
        if hdr.render_and_frame_size_different {
            validate_dims(hdr.render_width, hdr.render_height)?;
            bw.write_bits(16, hdr.render_width - 1);
            bw.write_bits(16, hdr.render_height - 1);
        }
    } else {
        if !hdr.show_frame {
            bw.write_bit(hdr.intra_only);
        }
        if !hdr.error_resilient_mode {
            bw.write_bits(2, u32::from(hdr.reset_frame_context & 3));
        }
        if hdr.intra_only {
            validate_dims(hdr.width, hdr.height)?;
            for &b in &VP9_SYNC_CODE {
                bw.write_bits(8, u32::from(b));
            }
            if hdr.profile > 0 {
                write_color_config(&mut bw, hdr.profile, &hdr.color_config)?;
            }
            bw.write_bits(8, u32::from(hdr.refresh_frame_flags));
            bw.write_bits(16, hdr.width - 1);
            bw.write_bits(16, hdr.height - 1);
            bw.write_bit(hdr.render_and_frame_size_different);
            if hdr.render_and_frame_size_different {
                validate_dims(hdr.render_width, hdr.render_height)?;
                bw.write_bits(16, hdr.render_width - 1);
                bw.write_bits(16, hdr.render_height - 1);
            }
        } else {
            bw.write_bits(8, u32::from(hdr.refresh_frame_flags));
            for i in 0..3 {
                bw.write_bits(3, u32::from(hdr.ref_frame_idx[i] & 7));
                bw.write_bit(hdr.ref_frame_sign_bias[i]);
            }
            let mut wrote_ref = false;
            for i in 0..3 {
                if !wrote_ref && hdr.frame_size_from_ref == Some(hdr.ref_frame_idx[i]) {
                    bw.write_bit(true);
                    wrote_ref = true;
                    break;
                }
                bw.write_bit(false);
            }
            if !wrote_ref {
                validate_dims(hdr.width, hdr.height)?;
                bw.write_bits(16, hdr.width - 1);
                bw.write_bits(16, hdr.height - 1);
            }
            bw.write_bit(hdr.render_and_frame_size_different);
            if hdr.render_and_frame_size_different {
                validate_dims(hdr.render_width, hdr.render_height)?;
                bw.write_bits(16, hdr.render_width - 1);
                bw.write_bits(16, hdr.render_height - 1);
            }
            bw.write_bit(hdr.allow_high_precision_mv);
            if hdr.interpolation_filter == InterpolationFilter::Switchable {
                bw.write_bit(true);
            } else {
                bw.write_bit(false);
                bw.write_bits(2, hdr.interpolation_filter as u32);
            }
        }
    }

    if !hdr.error_resilient_mode {
        bw.write_bit(hdr.refresh_frame_context);
        bw.write_bit(hdr.frame_parallel_decoding_mode);
    }
    bw.write_bits(2, u32::from(hdr.frame_context_idx & 3));

    // Loop filter params
    bw.write_bits(6, u32::from(hdr.loop_filter.level & 0x3F));
    bw.write_bits(3, u32::from(hdr.loop_filter.sharpness & 0x07));
    bw.write_bit(hdr.loop_filter.delta_enabled);
    if hdr.loop_filter.delta_enabled {
        bw.write_bit(hdr.loop_filter.delta_update);
        if hdr.loop_filter.delta_update {
            for &d in &hdr.loop_filter.ref_deltas {
                if let Some(v) = d {
                    bw.write_bit(true);
                    bw.write_signed_mag(6, i32::from(v.clamp(-63, 63)));
                } else {
                    bw.write_bit(false);
                }
            }
            for &d in &hdr.loop_filter.mode_deltas {
                if let Some(v) = d {
                    bw.write_bit(true);
                    bw.write_signed_mag(6, i32::from(v.clamp(-63, 63)));
                } else {
                    bw.write_bit(false);
                }
            }
        }
    }

    // Quantizer params
    bw.write_bits(8, u32::from(hdr.quantizer.base_q_idx));
    write_delta_q(&mut bw, hdr.quantizer.delta_q_y_dc);
    write_delta_q(&mut bw, hdr.quantizer.delta_q_uv_dc);
    write_delta_q(&mut bw, hdr.quantizer.delta_q_uv_ac);

    // Segmentation params
    bw.write_bit(hdr.segmentation.enabled);
    if hdr.segmentation.enabled {
        bw.write_bit(hdr.segmentation.update_map);
        if hdr.segmentation.update_map {
            for &p in &hdr.segmentation.tree_probs {
                if let Some(val) = p {
                    bw.write_bit(true);
                    bw.write_bits(8, u32::from(val));
                } else {
                    bw.write_bit(false);
                }
            }
            bw.write_bit(hdr.segmentation.temporal_update);
            if hdr.segmentation.temporal_update {
                for &p in &hdr.segmentation.pred_probs {
                    if let Some(val) = p {
                        bw.write_bit(true);
                        bw.write_bits(8, u32::from(val));
                    } else {
                        bw.write_bit(false);
                    }
                }
            }
        }
        bw.write_bit(hdr.segmentation.update_data);
        if hdr.segmentation.update_data {
            bw.write_bit(hdr.segmentation.abs_or_delta_update);
            for seg in &hdr.segmentation.features {
                for (j, feat) in seg.iter().enumerate() {
                    bw.write_bit(feat.enabled);
                    if feat.enabled {
                        let bits = SEG_FEATURE_BITS[j];
                        let mag = feat.data.unsigned_abs() as u32;
                        if bits > 0 {
                            bw.write_bits(bits, mag);
                        }
                        if SEG_FEATURE_SIGNED[j] {
                            bw.write_bit(feat.data < 0);
                        }
                    }
                }
            }
        }
    }

    // Tile info
    let (min_log2, max_log2) = tile_cols_log2_bounds(hdr.width.max(64));
    let target_cols = hdr.tile_cols_log2.clamp(min_log2, max_log2);
    let mut cur = min_log2;
    while cur < target_cols {
        bw.write_bit(true);
        cur += 1;
    }
    if cur < max_log2 {
        bw.write_bit(false);
    }

    match hdr.tile_rows_log2 {
        0 => bw.write_bit(false),
        1 => {
            bw.write_bit(true);
            bw.write_bit(false);
        }
        _ => {
            bw.write_bit(true);
            bw.write_bit(true);
        }
    }

    bw.write_bits(16, u32::from(hdr.header_size_in_bytes));
    Ok(bw.finish())
}

/// Parses the beginning of the VP9 bool-coded compressed header (tx_mode, lossless status).
pub fn parse_compressed_header_info(
    frame_data: &[u8],
    hdr: &UncompressedFrameHeader,
) -> Result<CompressedHeaderInfo> {
    if hdr.show_existing_frame {
        return Err(Vp9Error::Unsupported(
            "show_existing_frame has no compressed header",
        ));
    }
    let offset = hdr.uncompressed_header_bytes;
    let len = usize::from(hdr.header_size_in_bytes);
    let end = offset
        .checked_add(len)
        .ok_or(Vp9Error::CompressedHeaderOutOfBounds {
            offset,
            len,
            total: frame_data.len(),
        })?;
    if end > frame_data.len() || len == 0 {
        return Err(Vp9Error::CompressedHeaderOutOfBounds {
            offset,
            len,
            total: frame_data.len(),
        });
    }

    let is_lossless = hdr.quantizer.is_lossless();
    let mut bd = BoolDecoder::new(&frame_data[offset..end])?;
    let tx_mode = if is_lossless {
        TxMode::Only4x4
    } else {
        let mut mode = bd.read_lit(2) as u8;
        if mode == 3 {
            mode += u8::from(bd.read_bit());
        }
        match mode {
            0 => TxMode::Only4x4,
            1 => TxMode::Allow8x8,
            2 => TxMode::Allow16x16,
            3 => TxMode::Allow32x32,
            _ => TxMode::Select,
        }
    };

    Ok(CompressedHeaderInfo {
        tx_mode,
        is_lossless,
        bits_consumed: bd.bits_consumed(),
    })
}
