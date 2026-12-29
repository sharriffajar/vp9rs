//! Stable analysis-to-entropy boundary and zero-copy `wgpu` input contracts.
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`), zero external dependencies.
//! Defines the contract that decouples hardware/GPU compute analysis passes
//! (such as `vp9rs-gpu` using `wgpu` shaders) from `vp9rs-core`'s serial CPU
//! boolean arithmetic entropy coder and container muxer:
//!
//! - **Gate #3 (Analysis -> Entropy):** [`FrameAnalysis`], [`BlockDecision`]
//!   (with fixed 24-byte WGSL-aligned little-endian serialization),
//!   [`AnalysisBackend`], [`CpuAnalysisBackend`], and [`encode_from_analysis`].
//! - **Gate #4 (Zero-Copy Input):** [`GpuPixelFormat`], [`PlaneLayout`],
//!   [`ZeroCopyFrameDesc`] (enforcing `wgpu`'s 256-byte row-pitch alignment),
//!   [`ZeroCopyFrameSource`], and [`read_aligned_rgba_to_yuva420`].

use crate::encoder::{
    analyze_frame_cpu, encode_frame_from_cache, LossyConfig, Yuv420Buf, Yuv420Frame,
};
use crate::error::{Result, Vp9Error};

/// WebGPU `COPY_BYTES_PER_ROW_ALIGNMENT` requirement in bytes.
pub const WGPU_COPY_BYTES_PER_ROW_ALIGNMENT: u32 = 256;

/// Fixed serialized byte size of [`BlockDecision`] for WGSL storage-buffer handoff.
pub const BLOCK_DECISION_SIZE: usize = 24;

/// Rounds `row_bytes` up to a multiple of [`WGPU_COPY_BYTES_PER_ROW_ALIGNMENT`].
#[inline]
#[must_use]
pub const fn align_row_pitch(row_bytes: u32) -> u32 {
    let align = WGPU_COPY_BYTES_PER_ROW_ALIGNMENT - 1;
    (row_bytes.saturating_add(align)) & !align
}

/// Supported GPU texture / staging buffer pixel layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuPixelFormat {
    /// Packed 8-bit RGBA (4 bytes/pixel, matches canvas / `wgpu::TextureFormat::Rgba8Unorm`).
    Rgba8Unorm,
    /// Packed 8-bit BGRA (4 bytes/pixel, matches typical swapchains).
    Bgra8Unorm,
    /// Semi-planar 8-bit 4:2:0 (`Y` plane + interleaved `UV` plane).
    Nv12,
    /// Planar 8-bit 4:2:0 (`Y`, `U`, `V` separate planes).
    I420Planar,
}

/// Memory layout of a single plane inside a GPU staging or shared buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneLayout {
    pub offset: u64,
    pub row_pitch: u32,
    pub width: u32,
    pub height: u32,
    pub bytes_per_pixel: u32,
}

impl PlaneLayout {
    /// Minimum buffer bytes covered from `offset` through the last pixel of the last row.
    #[must_use]
    pub fn min_byte_len(&self) -> Option<u64> {
        if self.width == 0 || self.height == 0 || self.bytes_per_pixel == 0 {
            return Some(0);
        }
        let row_used = u64::from(self.width).checked_mul(u64::from(self.bytes_per_pixel))?;
        if u64::from(self.row_pitch) < row_used {
            return None;
        }
        let preceding = u64::from(self.height - 1).checked_mul(u64::from(self.row_pitch))?;
        preceding.checked_add(row_used)
    }

    /// Inclusive-exclusive `[start, end)` byte range of this plane in the backing buffer.
    #[must_use]
    pub fn byte_range(&self) -> Option<(u64, u64)> {
        let len = self.min_byte_len()?;
        let end = self.offset.checked_add(len)?;
        Some((self.offset, end))
    }
}

/// Descriptor for a zero-copy GPU texture or `wgpu` buffer-copy handoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeroCopyFrameDesc {
    pub width: u32,
    pub height: u32,
    pub format: GpuPixelFormat,
    pub planes: [Option<PlaneLayout>; 3],
    pub plane_count: u8,
    pub aligned_256: bool,
}

impl ZeroCopyFrameDesc {
    /// Builds a 256-byte-row-aligned descriptor for packed `Rgba8Unorm` buffers.
    pub fn for_wgpu_rgba8(width: u32, height: u32) -> Result<Self> {
        Self::for_wgpu_packed(width, height, GpuPixelFormat::Rgba8Unorm)
    }

    /// Builds a 256-byte-row-aligned descriptor for packed `Bgra8Unorm` buffers.
    pub fn for_wgpu_bgra8(width: u32, height: u32) -> Result<Self> {
        Self::for_wgpu_packed(width, height, GpuPixelFormat::Bgra8Unorm)
    }

    fn for_wgpu_packed(width: u32, height: u32, format: GpuPixelFormat) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Vp9Error::InvalidDimensions { width, height });
        }
        let row_bytes = width
            .checked_mul(4)
            .ok_or(Vp9Error::InvalidDimensions { width, height })?;
        let row_pitch = align_row_pitch(row_bytes);
        let desc = Self {
            width,
            height,
            format,
            planes: [
                Some(PlaneLayout {
                    offset: 0,
                    row_pitch,
                    width,
                    height,
                    bytes_per_pixel: 4,
                }),
                None,
                None,
            ],
            plane_count: 1,
            aligned_256: true,
        };
        desc.validate()?;
        Ok(desc)
    }

    /// Builds a 256-byte-row-aligned descriptor for semi-planar `Nv12` buffers.
    pub fn for_wgpu_nv12(width: u32, height: u32) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Vp9Error::InvalidDimensions { width, height });
        }
        let uv_w = width.div_ceil(2);
        let uv_h = height.div_ceil(2);
        let y_pitch = align_row_pitch(width);
        let y_size = u64::from(y_pitch) * u64::from(height);
        let uv_pitch = align_row_pitch(uv_w * 2);
        let desc = Self {
            width,
            height,
            format: GpuPixelFormat::Nv12,
            planes: [
                Some(PlaneLayout {
                    offset: 0,
                    row_pitch: y_pitch,
                    width,
                    height,
                    bytes_per_pixel: 1,
                }),
                Some(PlaneLayout {
                    offset: y_size,
                    row_pitch: uv_pitch,
                    width: uv_w,
                    height: uv_h,
                    bytes_per_pixel: 2,
                }),
                None,
            ],
            plane_count: 2,
            aligned_256: true,
        };
        desc.validate()?;
        Ok(desc)
    }

    /// Builds a 256-byte-row-aligned descriptor for planar `I420Planar` buffers.
    pub fn for_wgpu_i420(width: u32, height: u32) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Vp9Error::InvalidDimensions { width, height });
        }
        let uv_w = width.div_ceil(2);
        let uv_h = height.div_ceil(2);
        let y_pitch = align_row_pitch(width);
        let y_size = u64::from(y_pitch) * u64::from(height);
        let uv_pitch = align_row_pitch(uv_w);
        let uv_size = u64::from(uv_pitch) * u64::from(uv_h);
        let desc = Self {
            width,
            height,
            format: GpuPixelFormat::I420Planar,
            planes: [
                Some(PlaneLayout {
                    offset: 0,
                    row_pitch: y_pitch,
                    width,
                    height,
                    bytes_per_pixel: 1,
                }),
                Some(PlaneLayout {
                    offset: y_size,
                    row_pitch: uv_pitch,
                    width: uv_w,
                    height: uv_h,
                    bytes_per_pixel: 1,
                }),
                Some(PlaneLayout {
                    offset: y_size + uv_size,
                    row_pitch: uv_pitch,
                    width: uv_w,
                    height: uv_h,
                    bytes_per_pixel: 1,
                }),
            ],
            plane_count: 3,
            aligned_256: true,
        };
        desc.validate()?;
        Ok(desc)
    }

    /// Minimum total backing buffer size in bytes required to hold all planes.
    #[must_use]
    pub fn total_buffer_bytes(&self) -> u64 {
        let mut max_end = 0u64;
        for plane in self.planes.iter().take(self.plane_count as usize).flatten() {
            if let Some((_, end)) = plane.byte_range() {
                if end > max_end {
                    max_end = end;
                }
            }
        }
        max_end
    }

    /// Validates dimensions, plane counts, row pitches, optional 256-byte alignment,
    /// and non-overlapping plane byte ranges.
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            return Err(Vp9Error::InvalidDimensions {
                width: self.width,
                height: self.height,
            });
        }
        let expected_planes = match self.format {
            GpuPixelFormat::Rgba8Unorm | GpuPixelFormat::Bgra8Unorm => 1,
            GpuPixelFormat::Nv12 => 2,
            GpuPixelFormat::I420Planar => 3,
        };
        if self.plane_count != expected_planes {
            return Err(Vp9Error::InvalidParameter(
                "plane_count does not match GpuPixelFormat",
            ));
        }

        let mut ranges: [(u64, u64); 3] = [(0, 0); 3];
        for (i, slot) in self
            .planes
            .iter()
            .take(expected_planes as usize)
            .enumerate()
        {
            let plane = slot.ok_or(Vp9Error::InvalidParameter("missing plane layout entry"))?;
            if self.aligned_256
                && !plane
                    .row_pitch
                    .is_multiple_of(WGPU_COPY_BYTES_PER_ROW_ALIGNMENT)
            {
                return Err(Vp9Error::InvalidParameter(
                    "row_pitch is not 256-byte aligned for wgpu copy",
                ));
            }
            let range = plane.byte_range().ok_or(Vp9Error::InvalidParameter(
                "plane row_pitch or dimensions overflow/underflow",
            ))?;
            if range.1 == range.0 {
                return Err(Vp9Error::InvalidParameter("plane has zero byte extent"));
            }
            for prev in &ranges[..i] {
                let overlaps = range.0 < prev.1 && prev.0 < range.1;
                if overlaps {
                    return Err(Vp9Error::InvalidParameter("plane byte ranges overlap"));
                }
            }
            ranges[i] = range;
        }
        Ok(())
    }
}

/// Source abstraction implemented by `wgpu` renderers (zero-copy VRAM handoff)
/// or CPU fallback staging buffers.
pub trait ZeroCopyFrameSource {
    /// Layout descriptor of the underlying frame texture or staging buffer.
    fn desc(&self) -> &ZeroCopyFrameDesc;

    /// Fallback readback/conversion path producing CPU-accessible `Yuv420Buf`.
    fn map_cpu_fallback(&self) -> Result<Yuv420Buf>;
}

/// Converts a 256-byte-row-padded `Rgba8Unorm` or `Bgra8Unorm` staging buffer
/// directly into color and grayscale-alpha `Yuv420Buf` planes without copying
/// away padding rows first.
pub fn read_aligned_rgba_to_yuva420(
    buf: &[u8],
    desc: &ZeroCopyFrameDesc,
) -> Result<(Yuv420Buf, Yuv420Buf)> {
    desc.validate()?;
    let swap_rb = match desc.format {
        GpuPixelFormat::Rgba8Unorm => false,
        GpuPixelFormat::Bgra8Unorm => true,
        _ => {
            return Err(Vp9Error::InvalidParameter(
                "expected Rgba8Unorm or Bgra8Unorm format",
            ));
        }
    };
    let plane = desc.planes[0].ok_or(Vp9Error::InvalidParameter("missing plane 0"))?;
    let (start, end) = plane
        .byte_range()
        .ok_or(Vp9Error::InvalidParameter("invalid plane 0 range"))?;
    let start = usize::try_from(start)
        .map_err(|_| Vp9Error::InvalidParameter("plane offset overflows usize"))?;
    let end = usize::try_from(end)
        .map_err(|_| Vp9Error::InvalidParameter("plane end overflows usize"))?;
    if buf.len() < end {
        return Err(Vp9Error::Truncated {
            needed: end,
            available: buf.len(),
        });
    }

    let w = desc.width as usize;
    let h = desc.height as usize;
    let pitch = plane.row_pitch as usize;
    let uv_w = w.div_ceil(2);
    let uv_h = h.div_ceil(2);

    let mut y = vec![0u8; w * h];
    let mut u = vec![128u8; uv_w * uv_h];
    let mut v = vec![128u8; uv_w * uv_h];
    let mut a = vec![255u8; w * h];

    let read_rgb = |row_off: usize, col: usize| -> (i32, i32, i32, u8) {
        let p = start + row_off + col * 4;
        if swap_rb {
            (
                i32::from(buf[p + 2]),
                i32::from(buf[p + 1]),
                i32::from(buf[p]),
                buf[p + 3],
            )
        } else {
            (
                i32::from(buf[p]),
                i32::from(buf[p + 1]),
                i32::from(buf[p + 2]),
                buf[p + 3],
            )
        }
    };

    for row in 0..h {
        let src_row = row * pitch;
        let dst_row = row * w;
        for col in 0..w {
            let (r, g, b, alpha) = read_rgb(src_row, col);
            y[dst_row + col] = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16).clamp(0, 255) as u8;
            a[dst_row + col] = alpha;
        }
    }

    for ur in 0..uv_h {
        let r0 = ur * 2;
        let r1 = (r0 + 1).min(h - 1);
        for uc in 0..uv_w {
            let c0 = uc * 2;
            let c1 = (c0 + 1).min(w - 1);
            let mut sr = 0i32;
            let mut sg = 0i32;
            let mut sb = 0i32;
            for rr in [r0, r1] {
                for cc in [c0, c1] {
                    let (r, g, b, _) = read_rgb(rr * pitch, cc);
                    sr += r;
                    sg += g;
                    sb += b;
                }
            }
            let r = (sr + 2) >> 2;
            let g = (sg + 2) >> 2;
            let b = (sb + 2) >> 2;
            let idx = ur * uv_w + uc;
            u[idx] = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
            v[idx] = (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
        }
    }

    let color = Yuv420Buf {
        width: desc.width,
        height: desc.height,
        y,
        u,
        v,
    };
    let alpha = Yuv420Buf {
        width: desc.width,
        height: desc.height,
        y: a,
        u: vec![128u8; uv_w * uv_h],
        v: vec![128u8; uv_w * uv_h],
    };
    Ok((color, alpha))
}

/// Per-block prediction/skip decision exchanged across the analysis-to-entropy boundary.
///
/// Binary little-endian layout (24 bytes, matches a WGSL storage struct of `i32` / `u32` fields):
/// - bytes `0..4`: `mv_y_q8` (`i32`, 1/8-pel units)
/// - bytes `4..8`: `mv_x_q8` (`i32`, 1/8-pel units)
/// - bytes `8..12`: `flags` (`u32`: bit0=`nz_y`, bit1=`nz_u`, bit2=`nz_v`, bit3=`has_inter_ref`, bit4=`tx_32`)
/// - bytes `12..16`: `y_mode` (`u32`, intra Y mode when `intra_modes` enabled)
/// - bytes `16..20`: `uv_mode` (`u32`, intra UV mode when `intra_modes` enabled)
/// - bytes `20..24`: `reserved` (`u32`, zero)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BlockDecision {
    pub mv_y_q8: i32,
    pub mv_x_q8: i32,
    pub nz_y: bool,
    pub nz_u: bool,
    pub nz_v: bool,
    pub has_inter_ref: bool,
    pub tx_32: bool,
    pub y_mode: u8,
    pub uv_mode: u8,
}

impl BlockDecision {
    /// Serializes this decision into the fixed 24-byte WGSL-compatible little-endian layout.
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; BLOCK_DECISION_SIZE] {
        let mut out = [0u8; BLOCK_DECISION_SIZE];
        let flags = u32::from(self.nz_y)
            | (u32::from(self.nz_u) << 1)
            | (u32::from(self.nz_v) << 2)
            | (u32::from(self.has_inter_ref) << 3)
            | (u32::from(self.tx_32) << 4);
        out[0..4].copy_from_slice(&self.mv_y_q8.to_le_bytes());
        out[4..8].copy_from_slice(&self.mv_x_q8.to_le_bytes());
        out[8..12].copy_from_slice(&flags.to_le_bytes());
        out[12..16].copy_from_slice(&u32::from(self.y_mode).to_le_bytes());
        out[16..20].copy_from_slice(&u32::from(self.uv_mode).to_le_bytes());
        out
    }

    /// Deserializes a decision from the fixed 24-byte WGSL-compatible little-endian layout.
    #[must_use]
    pub fn from_le_bytes(bytes: [u8; BLOCK_DECISION_SIZE]) -> Self {
        let mv_y_q8 = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let mv_x_q8 = i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let flags = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let y_mode = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as u8;
        let uv_mode = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as u8;
        Self {
            mv_y_q8,
            mv_x_q8,
            nz_y: (flags & 1) != 0,
            nz_u: (flags & 2) != 0,
            nz_v: (flags & 4) != 0,
            has_inter_ref: (flags & 8) != 0,
            tx_32: (flags & 16) != 0,
            y_mode,
            uv_mode,
        }
    }
}

/// Complete pixel-free handoff payload from an analysis backend (CPU or GPU compute)
/// to `vp9rs-core`'s serial CPU entropy coder.
///
/// Current scope limits (documented before WGSL compute shader implementation):
/// - `q_idx == 0` (lossless) is excluded; only lossy `1..=255` is supported.
/// - Entropy probability state handoff for GPU-side RDO is still open (pass-2
///   adaptation runs on CPU inside `encode_frame_from_cache`).
/// - Fixed-size `[i32; 1024]` / `[i32; 256]` / `[i32; 64]` / `[i32; 16]` vectors
///   are simple for CPU replay; a packed coefficient buffer layout is planned
///   before GPU shaders.
#[derive(Debug, Clone)]
pub struct FrameAnalysis {
    pub width: u32,
    pub height: u32,
    pub is_keyframe: bool,
    pub cfg: LossyConfig,
    pub mi_cols: usize,
    pub mi_rows: usize,
    pub splits: Vec<bool>,
    pub blocks: Vec<BlockDecision>,
    pub y_coeffs_32: Vec<[i32; 1024]>,
    pub u_coeffs_32: Vec<[i32; 1024]>,
    pub v_coeffs_32: Vec<[i32; 1024]>,
    pub y_coeffs_16: Vec<[i32; 256]>,
    pub u_coeffs_16: Vec<[i32; 256]>,
    pub v_coeffs_16: Vec<[i32; 256]>,
    pub y_coeffs_8: Vec<[i32; 64]>,
    pub u_coeffs_8: Vec<[i32; 64]>,
    pub v_coeffs_8: Vec<[i32; 64]>,
    pub y_coeffs_4: Vec<[i32; 16]>,
    pub u_coeffs_4: Vec<[i32; 16]>,
    pub v_coeffs_4: Vec<[i32; 16]>,
}

impl FrameAnalysis {
    /// Validates structural invariants before handing the payload to the range coder.
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            return Err(Vp9Error::InvalidDimensions {
                width: self.width,
                height: self.height,
            });
        }
        if self.cfg.q_idx == 0 {
            return Err(Vp9Error::InvalidParameter(
                "FrameAnalysis requires lossy q_idx in 1..=255",
            ));
        }
        let expected_mi_cols = self.width.div_ceil(8) as usize;
        let expected_mi_rows = self.height.div_ceil(8) as usize;
        if self.mi_cols != expected_mi_cols || self.mi_rows != expected_mi_rows {
            return Err(Vp9Error::InvalidParameter(
                "mi_cols/mi_rows do not match frame dimensions",
            ));
        }
        if self.blocks.is_empty() {
            return Err(Vp9Error::InvalidParameter(
                "FrameAnalysis contains zero block decisions",
            ));
        }
        let max_blocks = self
            .mi_cols
            .checked_mul(self.mi_rows)
            .ok_or(Vp9Error::InvalidParameter("MI grid dimensions overflow"))?;
        if self.blocks.len() > max_blocks {
            return Err(Vp9Error::InvalidParameter(
                "FrameAnalysis block count exceeds MI grid capacity",
            ));
        }
        if self.splits.len() > max_blocks {
            return Err(Vp9Error::InvalidParameter(
                "FrameAnalysis split count exceeds MI grid capacity",
            ));
        }
        Ok(())
    }
}

/// Trait implemented by CPU or GPU compute analysis backends (`vp9rs-gpu`).
pub trait AnalysisBackend {
    /// Runs prediction, transform, quantization, and loop filtering, returning
    /// the pixel-free [`FrameAnalysis`] handoff and the reconstructed reference frame.
    fn analyze_frame(
        &mut self,
        frame: &Yuv420Frame<'_>,
        prev_rec: Option<&Yuv420Frame<'_>>,
        cfg: LossyConfig,
    ) -> Result<(FrameAnalysis, Yuv420Buf)>;
}

/// Reference CPU implementation of [`AnalysisBackend`] backed by `vp9rs-core`'s encoder pass 1.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuAnalysisBackend;

impl AnalysisBackend for CpuAnalysisBackend {
    fn analyze_frame(
        &mut self,
        frame: &Yuv420Frame<'_>,
        prev_rec: Option<&Yuv420Frame<'_>>,
        cfg: LossyConfig,
    ) -> Result<(FrameAnalysis, Yuv420Buf)> {
        analyze_frame_cpu(frame, prev_rec, cfg)
    }
}

/// Encodes a validated pixel-free [`FrameAnalysis`] into a complete VP9 Profile 0 packet
/// using `vp9rs-core`'s adaptive entropy coder (zero pixel reads).
pub fn encode_from_analysis(analysis: &FrameAnalysis) -> Result<Vec<u8>> {
    analysis.validate()?;
    encode_frame_from_cache(analysis)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::{encode_inter_frame_lossy_cfg, encode_intra_keyframe_lossy_cfg};
    use crate::webm::rgba_to_yuva420;

    #[test]
    fn block_decision_wgsl_roundtrip() {
        let orig = BlockDecision {
            mv_y_q8: -18,
            mv_x_q8: 44,
            nz_y: true,
            nz_u: false,
            nz_v: true,
            has_inter_ref: true,
            tx_32: true,
            y_mode: 2,
            uv_mode: 1,
        };
        let bytes = orig.to_le_bytes();
        assert_eq!(bytes.len(), BLOCK_DECISION_SIZE);
        assert_eq!(BlockDecision::from_le_bytes(bytes), orig);
    }

    #[test]
    fn zero_copy_frame_desc_wgpu_alignment_and_padded_rgba() {
        let rgba_desc = ZeroCopyFrameDesc::for_wgpu_rgba8(100, 70).unwrap();
        assert_eq!(rgba_desc.planes[0].unwrap().row_pitch, 512);
        assert_eq!(rgba_desc.planes[0].unwrap().row_pitch % 256, 0);
        assert!(rgba_desc.validate().is_ok());

        let nv12_desc = ZeroCopyFrameDesc::for_wgpu_nv12(100, 70).unwrap();
        assert_eq!(nv12_desc.plane_count, 2);
        assert!(nv12_desc.validate().is_ok());

        let i420_desc = ZeroCopyFrameDesc::for_wgpu_i420(100, 70).unwrap();
        assert_eq!(i420_desc.plane_count, 3);
        assert!(i420_desc.validate().is_ok());

        // Reject unaligned row pitch when aligned_256 is required.
        let mut bad = rgba_desc;
        bad.planes[0].as_mut().unwrap().row_pitch = 400;
        assert!(bad.validate().is_err());

        // Reject overlapping planes.
        let mut overlap = i420_desc;
        overlap.planes[1].as_mut().unwrap().offset = 0;
        assert!(overlap.validate().is_err());

        // Verify padded RGBA staging buffer matches unpadded rgba_to_yuva420 bit-exact.
        let (w, h) = (37u32, 21u32);
        let packed_desc = ZeroCopyFrameDesc::for_wgpu_rgba8(w, h).unwrap();
        let pitch = packed_desc.planes[0].unwrap().row_pitch as usize;
        let mut packed = vec![0u8; (w * h * 4) as usize];
        let mut padded = vec![0xCDu8; packed_desc.total_buffer_bytes() as usize];
        for r in 0..h as usize {
            for c in 0..w as usize {
                let px = [
                    ((r * 7 + c * 3) & 0xFF) as u8,
                    ((r * 5 + c * 11) & 0xFF) as u8,
                    ((r * 13 + c * 2) & 0xFF) as u8,
                    ((r * 9 + c * 4) & 0xFF) as u8,
                ];
                let pi = (r * w as usize + c) * 4;
                packed[pi..pi + 4].copy_from_slice(&px);
                let gi = r * pitch + c * 4;
                padded[gi..gi + 4].copy_from_slice(&px);
            }
        }
        let (c_ref, a_ref) = rgba_to_yuva420(&packed, w, h).unwrap();
        let (c_gpu, a_gpu) = read_aligned_rgba_to_yuva420(&padded, &packed_desc).unwrap();
        assert_eq!(c_gpu.y, c_ref.y);
        assert_eq!(c_gpu.u, c_ref.u);
        assert_eq!(c_gpu.v, c_ref.v);
        assert_eq!(a_gpu.y, a_ref.y);
    }

    #[test]
    fn analysis_backend_roundtrip_byte_identical_key_and_inter() {
        let (w, h) = (128u32, 96u32);
        let uv_w = w.div_ceil(2) as usize;
        let uv_h = h.div_ceil(2) as usize;
        let mut y1 = vec![0u8; (w * h) as usize];
        let mut u1 = vec![128u8; uv_w * uv_h];
        let mut v1 = vec![128u8; uv_w * uv_h];
        for r in 0..h as usize {
            for c in 0..w as usize {
                y1[r * w as usize + c] = ((r * 3 + c * 5) & 0xFF) as u8;
            }
        }
        for r in 0..uv_h {
            for c in 0..uv_w {
                u1[r * uv_w + c] = (96 + r) as u8;
                v1[r * uv_w + c] = (160 - c) as u8;
            }
        }
        let mut y2 = y1.clone();
        for r in 16..64usize {
            for c in 16..64usize {
                y2[r * w as usize + c] = y2[r * w as usize + c].wrapping_add(19);
            }
        }

        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u1, &v1).unwrap();
        let cfg = LossyConfig::new(96);

        let (direct_k, direct_r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg).unwrap();
        let (direct_p, direct_r2) =
            encode_inter_frame_lossy_cfg(&f2, &direct_r1.as_frame(), cfg).unwrap();

        let mut backend = CpuAnalysisBackend;
        let (ak, r1) = backend.analyze_frame(&f1, None, cfg).unwrap();
        let pkt_k = encode_from_analysis(&ak).unwrap();
        assert_eq!(r1.y, direct_r1.y);
        assert_eq!(pkt_k, direct_k, "keyframe backend packet mismatch");

        let (ap, r2) = backend
            .analyze_frame(&f2, Some(&r1.as_frame()), cfg)
            .unwrap();
        let pkt_p = encode_from_analysis(&ap).unwrap();
        assert_eq!(r2.y, direct_r2.y);
        assert_eq!(pkt_p, direct_p, "inter backend packet mismatch");
    }
}
