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
    analyze_frame_cpu, encode_frame_from_cache, encode_frame_from_cache_owned, LossyConfig,
    Yuv420Buf, Yuv420Frame,
};
use crate::error::{Result, Vp9Error, MAX_FRAME_DIMENSION, MAX_SINGLE_TILE_WIDTH};

/// WebGPU `COPY_BYTES_PER_ROW_ALIGNMENT` requirement in bytes.
pub const WGPU_COPY_BYTES_PER_ROW_ALIGNMENT: u32 = 256;

/// Fixed serialized byte size of [`BlockDecision`] for WGSL storage-buffer handoff.
pub const BLOCK_DECISION_SIZE: usize = 24;

/// Magic header for [`PackedCoeffBuffer`] binary serialization (`"V9CB"`).
pub const PACKED_COEFF_MAGIC: [u8; 4] = *b"V9CB";

/// Binary format version for [`PackedCoeffBuffer`].
pub const PACKED_COEFF_VERSION: u32 = 1;

/// Magic header for [`EntropyStateSnapshot`] binary serialization (`"V9ES"`).
pub const ENTROPY_STATE_MAGIC: [u8; 4] = *b"V9ES";

/// Binary format version for [`EntropyStateSnapshot`].
pub const ENTROPY_STATE_VERSION: u32 = 1;

/// Header byte size for [`EntropyStateSnapshot::to_le_bytes`]
/// (`magic` + `version` + `flags` + `payload_len`).
pub const ENTROPY_STATE_HEADER_SIZE: usize = 16;

/// Payload byte size for [`EntropyStateSnapshot::to_le_bytes`] (4-byte aligned).
/// Layout: `skip(3) + is_inter(4) + inter_mode(21) + single_ref(10) + mv(65) + coef_4/8/16/32(864) + pad(1) = 968`.
pub const ENTROPY_STATE_PAYLOAD_SIZE: usize = 968;

/// Total serialized byte size of [`EntropyStateSnapshot`].
pub const ENTROPY_STATE_BYTE_SIZE: usize = ENTROPY_STATE_HEADER_SIZE + ENTROPY_STATE_PAYLOAD_SIZE;

/// Read-only probability state snapshot handed from `vp9rs-core` to GPU compute
/// shaders (`vp9rs-gpu`) for RD bit-cost estimation during analysis.
///
/// Mirrors VP9 Profile 0's per-frame probability tables (`skip_probs`,
/// `is_inter_probs`, `inter_mode_probs`, `single_ref_probs`, `mv_ctx`, and
/// `coef_probs` for `TX_4X4`, `TX_8X8`, `TX_16X16`, and `TX_32X32`).
/// Serializes deterministically into [`ENTROPY_STATE_BYTE_SIZE`] bytes (984 B,
/// 4-byte aligned for direct WGSL uniform/storage buffer upload).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntropyStateSnapshot {
    pub is_inter_frame: bool,
    pub skip_probs: [u8; 3],
    pub is_inter_probs: [u8; 4],
    pub inter_mode_probs: [[u8; 3]; 7],
    pub single_ref_probs: [[u8; 2]; 5],
    pub mv_ctx: crate::me::NmvContext,
    pub coef_probs_4: crate::coef_probs::CoefProbs2D,
    pub coef_probs_8: crate::coef_probs::CoefProbs2D,
    pub coef_probs_16: crate::coef_probs::CoefProbs2D,
    pub coef_probs_32: crate::coef_probs::CoefProbs2D,
}

impl EntropyStateSnapshot {
    /// Returns the default VP9 Profile 0 probability snapshot for a keyframe or inter frame.
    #[must_use]
    pub fn default_for_frame(is_inter_frame: bool) -> Self {
        let ref_idx = usize::from(is_inter_frame);
        let extract_plane = |t: &[[[[[u8; 3]; 6]; 6]; 2]; 2]| -> crate::coef_probs::CoefProbs2D {
            [t[0][ref_idx], t[1][ref_idx]]
        };
        Self {
            is_inter_frame,
            skip_probs: [192, 128, 64],
            is_inter_probs: [9, 102, 187, 225],
            inter_mode_probs: crate::tables::DEFAULT_INTER_MODE_PROBS,
            single_ref_probs: [[33, 16], [77, 74], [142, 142], [172, 170], [238, 247]],
            mv_ctx: crate::me::NmvContext::default(),
            coef_probs_4: extract_plane(&crate::tables::DEFAULT_COEF_PROBS_4X4),
            coef_probs_8: extract_plane(&crate::tables::DEFAULT_COEF_PROBS_8X8),
            coef_probs_16: extract_plane(&crate::tables::DEFAULT_COEF_PROBS_16X16),
            coef_probs_32: extract_plane(&crate::tables::DEFAULT_COEF_PROBS_32X32),
        }
    }

    fn push_coef_2d(out: &mut Vec<u8>, cp: &crate::coef_probs::CoefProbs2D) {
        for plane in cp {
            for band in plane {
                for ctx in band {
                    out.extend_from_slice(ctx);
                }
            }
        }
    }

    fn read_coef_2d(bytes: &[u8], pos: &mut usize) -> crate::coef_probs::CoefProbs2D {
        let mut out = [[[[0u8; 3]; 6]; 6]; 2];
        for plane in &mut out {
            for band in plane {
                for ctx in band {
                    ctx.copy_from_slice(&bytes[*pos..*pos + 3]);
                    *pos += 3;
                }
            }
        }
        out
    }

    /// Serializes this snapshot into [`ENTROPY_STATE_BYTE_SIZE`] little-endian bytes.
    #[must_use]
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(ENTROPY_STATE_BYTE_SIZE);
        let flags = u32::from(self.is_inter_frame);
        out.extend_from_slice(&ENTROPY_STATE_MAGIC);
        out.extend_from_slice(&ENTROPY_STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&(ENTROPY_STATE_PAYLOAD_SIZE as u32).to_le_bytes());

        out.extend_from_slice(&self.skip_probs);
        out.extend_from_slice(&self.is_inter_probs);
        for row in &self.inter_mode_probs {
            out.extend_from_slice(row);
        }
        for row in &self.single_ref_probs {
            out.extend_from_slice(row);
        }
        out.extend_from_slice(&self.mv_ctx.joints);
        out.extend_from_slice(&self.mv_ctx.sign);
        for row in &self.mv_ctx.classes {
            out.extend_from_slice(row);
        }
        out.extend_from_slice(&self.mv_ctx.class0);
        for row in &self.mv_ctx.bits {
            out.extend_from_slice(row);
        }
        for comp in &self.mv_ctx.class0_fp {
            for row in comp {
                out.extend_from_slice(row);
            }
        }
        for row in &self.mv_ctx.fp {
            out.extend_from_slice(row);
        }
        Self::push_coef_2d(&mut out, &self.coef_probs_4);
        Self::push_coef_2d(&mut out, &self.coef_probs_8);
        Self::push_coef_2d(&mut out, &self.coef_probs_16);
        Self::push_coef_2d(&mut out, &self.coef_probs_32);
        // Pad to 4-byte boundary for WGSL buffer alignment.
        out.resize(ENTROPY_STATE_BYTE_SIZE, 0);
        debug_assert_eq!(out.len(), ENTROPY_STATE_BYTE_SIZE);
        out
    }

    /// Deserializes and strictly validates an [`EntropyStateSnapshot`] from bytes.
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < ENTROPY_STATE_BYTE_SIZE {
            return Err(Vp9Error::Truncated {
                needed: ENTROPY_STATE_BYTE_SIZE,
                available: bytes.len(),
            });
        }
        if bytes.len() != ENTROPY_STATE_BYTE_SIZE {
            return Err(Vp9Error::InvalidParameter(
                "trailing bytes after EntropyStateSnapshot payload",
            ));
        }
        if bytes[0..4] != ENTROPY_STATE_MAGIC {
            return Err(Vp9Error::InvalidParameter("bad EntropyStateSnapshot magic"));
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != ENTROPY_STATE_VERSION {
            return Err(Vp9Error::InvalidParameter(
                "unsupported EntropyStateSnapshot version",
            ));
        }
        let flags = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if (flags & !1) != 0 {
            return Err(Vp9Error::InvalidParameter(
                "EntropyStateSnapshot has unknown flags",
            ));
        }
        let payload_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        if payload_len != ENTROPY_STATE_PAYLOAD_SIZE {
            return Err(Vp9Error::InvalidParameter(
                "EntropyStateSnapshot payload_len mismatch",
            ));
        }
        let mut pos = ENTROPY_STATE_HEADER_SIZE;
        // Validate non-zero probs for skip(3) + is_inter(4) + inter_mode(21) + single_ref(10) + mv(65) = 103 bytes.
        // Coef band 0 contexts 3..=5 are legitimately [0, 0, 0] (unused) in VP9 spec tables.
        if bytes[pos..pos + 103].contains(&0) {
            return Err(Vp9Error::InvalidParameter(
                "EntropyStateSnapshot probability must be in 1..=255",
            ));
        }
        let mut skip_probs = [0u8; 3];
        skip_probs.copy_from_slice(&bytes[pos..pos + 3]);
        pos += 3;
        let mut is_inter_probs = [0u8; 4];
        is_inter_probs.copy_from_slice(&bytes[pos..pos + 4]);
        pos += 4;
        let mut inter_mode_probs = [[0u8; 3]; 7];
        for row in &mut inter_mode_probs {
            row.copy_from_slice(&bytes[pos..pos + 3]);
            pos += 3;
        }
        let mut single_ref_probs = [[0u8; 2]; 5];
        for row in &mut single_ref_probs {
            row.copy_from_slice(&bytes[pos..pos + 2]);
            pos += 2;
        }
        let mut mv_ctx = crate::me::NmvContext::default();
        mv_ctx.joints.copy_from_slice(&bytes[pos..pos + 3]);
        pos += 3;
        mv_ctx.sign.copy_from_slice(&bytes[pos..pos + 2]);
        pos += 2;
        for row in &mut mv_ctx.classes {
            row.copy_from_slice(&bytes[pos..pos + 10]);
            pos += 10;
        }
        mv_ctx.class0.copy_from_slice(&bytes[pos..pos + 2]);
        pos += 2;
        for row in &mut mv_ctx.bits {
            row.copy_from_slice(&bytes[pos..pos + 10]);
            pos += 10;
        }
        for comp in &mut mv_ctx.class0_fp {
            for row in comp {
                row.copy_from_slice(&bytes[pos..pos + 3]);
                pos += 3;
            }
        }
        for row in &mut mv_ctx.fp {
            row.copy_from_slice(&bytes[pos..pos + 3]);
            pos += 3;
        }
        let coef_probs_4 = Self::read_coef_2d(bytes, &mut pos);
        let coef_probs_8 = Self::read_coef_2d(bytes, &mut pos);
        let coef_probs_16 = Self::read_coef_2d(bytes, &mut pos);
        let coef_probs_32 = Self::read_coef_2d(bytes, &mut pos);
        debug_assert_eq!(pos + 1, ENTROPY_STATE_BYTE_SIZE);

        for cp in [&coef_probs_4, &coef_probs_8, &coef_probs_16, &coef_probs_32] {
            for plane in cp {
                for (band_idx, band) in plane.iter().enumerate() {
                    for (ctx_idx, ctx) in band.iter().enumerate() {
                        if (band_idx > 0 || ctx_idx < 3) && ctx.contains(&0) {
                            return Err(Vp9Error::InvalidParameter(
                                "EntropyStateSnapshot active coef_prob must be in 1..=255",
                            ));
                        }
                    }
                }
            }
        }

        Ok(Self {
            is_inter_frame: (flags & 1) != 0,
            skip_probs,
            is_inter_probs,
            inter_mode_probs,
            single_ref_probs,
            mv_ctx,
            coef_probs_4,
            coef_probs_8,
            coef_probs_16,
            coef_probs_32,
        })
    }
}

/// Header byte size for [`PackedCoeffBuffer::to_le_bytes`] (`magic` + `version` + `block_count` + `word_count`).
pub const PACKED_COEFF_HEADER_SIZE: usize = 16;

/// Flag bit in a [`PackedCoeffBuffer`] block header indicating extended `(idx: u32, val: i32)` pairs
/// when at least one coefficient exceeds signed 16-bit range.
pub const PACKED_BLOCK_FLAG_EXT_I32: u32 = 1;

/// Packed sparse coefficient buffer using WGSL-native `u32` words.
///
/// Each transform block is stored sequentially as:
/// - 1 header word (`u32`):
///   - bits `0..16`: `nz_count` (`0..=block_len`, number of non-zero coefficients)
///   - bits `16..20`: `plane` (`0 = Y`, `1 = U`, `2 = V`)
///   - bits `20..24`: `tx_size` (`0 = 4x4`, `1 = 8x8`, `2 = 16x16`, `3 = 32x32`)
///   - bits `24..32`: `flags` (bit 0 = [`PACKED_BLOCK_FLAG_EXT_I32`])
/// - When `flags == 0`: `nz_count` words, each `(idx as u32) | ((val as i16 as u16 as u32) << 16)`.
/// - When `flags == 1`: `nz_count` pairs of words `(idx as u32, val as u32)` for lossless `i32` fidelity.
///
/// Stream order matches [`FrameAnalysis`]:
/// `Y32, U32, V32, Y16, U16, V16, Y8, U8, V8, Y4, U4, V4`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PackedCoeffBuffer {
    pub block_count: u32,
    pub words: Vec<u32>,
}

impl PackedCoeffBuffer {
    /// Total encoded byte size of the `u32` payload (excluding binary header).
    #[inline]
    #[must_use]
    pub fn payload_bytes(&self) -> usize {
        self.words.len() * 4
    }

    /// Packs a single block's dense coefficients into `self.words`.
    fn push_block<const N: usize>(&mut self, plane: u8, tx_size: u8, coeffs: &[i32; N]) {
        let mut nz_count = 0u32;
        let mut ext = false;
        for &v in coeffs {
            if v != 0 {
                nz_count += 1;
                if i16::try_from(v).is_err() {
                    ext = true;
                }
            }
        }
        let flags = if ext { PACKED_BLOCK_FLAG_EXT_I32 } else { 0 };
        let header = (nz_count & 0xFFFF)
            | (u32::from(plane & 0x0F) << 16)
            | (u32::from(tx_size & 0x0F) << 20)
            | (flags << 24);
        self.words.push(header);
        if ext {
            for (idx, &v) in coeffs.iter().enumerate() {
                if v != 0 {
                    self.words.push(idx as u32);
                    self.words.push(v as u32);
                }
            }
        } else {
            for (idx, &v) in coeffs.iter().enumerate() {
                if v != 0 {
                    let packed = (idx as u32) | ((v as i16 as u16 as u32) << 16);
                    self.words.push(packed);
                }
            }
        }
        self.block_count = self.block_count.saturating_add(1);
    }

    /// Serializes this buffer into a little-endian byte vector with a 16-byte header.
    pub fn to_le_bytes(&self) -> Result<Vec<u8>> {
        let word_count =
            u32::try_from(self.words.len()).map_err(|_| Vp9Error::PayloadTooLarge {
                size: self.words.len(),
                max: u32::MAX as usize,
            })?;
        let mut out = Vec::with_capacity(PACKED_COEFF_HEADER_SIZE + self.words.len() * 4);
        out.extend_from_slice(&PACKED_COEFF_MAGIC);
        out.extend_from_slice(&PACKED_COEFF_VERSION.to_le_bytes());
        out.extend_from_slice(&self.block_count.to_le_bytes());
        out.extend_from_slice(&word_count.to_le_bytes());
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        Ok(out)
    }

    /// Deserializes and validates a [`PackedCoeffBuffer`] from little-endian bytes.
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < PACKED_COEFF_HEADER_SIZE {
            return Err(Vp9Error::Truncated {
                needed: PACKED_COEFF_HEADER_SIZE,
                available: bytes.len(),
            });
        }
        if bytes[0..4] != PACKED_COEFF_MAGIC {
            return Err(Vp9Error::InvalidParameter("bad PackedCoeffBuffer magic"));
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != PACKED_COEFF_VERSION {
            return Err(Vp9Error::InvalidParameter(
                "unsupported PackedCoeffBuffer version",
            ));
        }
        let block_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let word_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let payload_bytes = word_count.checked_mul(4).ok_or(Vp9Error::InvalidParameter(
            "PackedCoeffBuffer size overflow",
        ))?;
        let needed = PACKED_COEFF_HEADER_SIZE.checked_add(payload_bytes).ok_or(
            Vp9Error::InvalidParameter("PackedCoeffBuffer size overflow"),
        )?;
        if bytes.len() < needed {
            return Err(Vp9Error::Truncated {
                needed,
                available: bytes.len(),
            });
        }
        if bytes.len() != needed {
            return Err(Vp9Error::InvalidParameter(
                "trailing bytes after PackedCoeffBuffer payload",
            ));
        }
        let mut words = Vec::with_capacity(word_count);
        for chunk in bytes[PACKED_COEFF_HEADER_SIZE..needed].as_chunks::<4>().0 {
            words.push(u32::from_le_bytes(*chunk));
        }
        Ok(Self { block_count, words })
    }
}

/// Compact pixel-free analysis payload using a WGSL-native [`PackedCoeffBuffer`]
/// instead of dense `[i32; 1024]` / `[i32; 256]` / `[i32; 64]` / `[i32; 16]` vectors.
#[derive(Debug, Clone)]
pub struct PackedFrameAnalysis {
    pub width: u32,
    pub height: u32,
    pub is_keyframe: bool,
    pub cfg: LossyConfig,
    pub mi_cols: usize,
    pub mi_rows: usize,
    pub splits: Vec<bool>,
    pub blocks: Vec<BlockDecision>,
    pub coeffs: PackedCoeffBuffer,
}

impl PackedFrameAnalysis {
    /// Packs a dense [`FrameAnalysis`] into a compact [`PackedFrameAnalysis`].
    #[must_use]
    pub fn from_analysis(a: &FrameAnalysis) -> Self {
        let coeffs = a.pack_coeffs();
        Self {
            width: a.width,
            height: a.height,
            is_keyframe: a.is_keyframe,
            cfg: a.cfg,
            mi_cols: a.mi_cols,
            mi_rows: a.mi_rows,
            splits: a.splits.clone(),
            blocks: a.blocks.clone(),
            coeffs,
        }
    }

    /// Unpacks and validates this payload back into a [`FrameAnalysis`].
    pub fn to_analysis(&self) -> Result<FrameAnalysis> {
        if self.width == 0 || self.height == 0 || self.height > MAX_FRAME_DIMENSION {
            return Err(Vp9Error::InvalidDimensions {
                width: self.width,
                height: self.height,
            });
        }
        if self.width > MAX_SINGLE_TILE_WIDTH {
            return Err(Vp9Error::Unsupported(
                "width > 4096 requires multiple tile columns",
            ));
        }
        let expected_mi_cols = self.width.div_ceil(8) as usize;
        let expected_mi_rows = self.height.div_ceil(8) as usize;
        let max_blocks = expected_mi_cols
            .checked_mul(expected_mi_rows)
            .and_then(|m| m.checked_mul(8))
            .ok_or(Vp9Error::InvalidParameter("MI grid dimensions overflow"))?;
        if (self.coeffs.block_count as usize) > max_blocks {
            return Err(Vp9Error::InvalidParameter(
                "PackedCoeffBuffer block_count exceeds MI grid capacity",
            ));
        }
        let mut y_coeffs_32 = Vec::new();
        let mut u_coeffs_32 = Vec::new();
        let mut v_coeffs_32 = Vec::new();
        let mut y_coeffs_16 = Vec::new();
        let mut u_coeffs_16 = Vec::new();
        let mut v_coeffs_16 = Vec::new();
        let mut y_coeffs_8 = Vec::new();
        let mut u_coeffs_8 = Vec::new();
        let mut v_coeffs_8 = Vec::new();
        let mut y_coeffs_4 = Vec::new();
        let mut u_coeffs_4 = Vec::new();
        let mut v_coeffs_4 = Vec::new();

        let words = &self.coeffs.words;
        let mut pos = 0usize;
        let mut seen_blocks = 0u32;

        fn decode_block<const N: usize>(
            words: &[u32],
            pos: &mut usize,
            nz_count: usize,
            ext: bool,
        ) -> Result<[i32; N]> {
            if nz_count > N {
                return Err(Vp9Error::InvalidParameter(
                    "PackedCoeffBuffer nz_count exceeds block size",
                ));
            }
            let mut out = [0i32; N];
            if ext {
                let need = nz_count.checked_mul(2).ok_or(Vp9Error::InvalidParameter(
                    "PackedCoeffBuffer index overflow",
                ))?;
                if *pos + need > words.len() {
                    return Err(Vp9Error::Truncated {
                        needed: (*pos + need) * 4,
                        available: words.len() * 4,
                    });
                }
                for _ in 0..nz_count {
                    let idx = words[*pos] as usize;
                    let val = words[*pos + 1] as i32;
                    *pos += 2;
                    if idx >= N {
                        return Err(Vp9Error::InvalidParameter(
                            "PackedCoeffBuffer coefficient index out of bounds",
                        ));
                    }
                    out[idx] = val;
                }
            } else {
                if *pos + nz_count > words.len() {
                    return Err(Vp9Error::Truncated {
                        needed: (*pos + nz_count) * 4,
                        available: words.len() * 4,
                    });
                }
                for _ in 0..nz_count {
                    let w = words[*pos];
                    *pos += 1;
                    let idx = (w & 0xFFFF) as usize;
                    let val = ((w >> 16) as u16 as i16) as i32;
                    if idx >= N {
                        return Err(Vp9Error::InvalidParameter(
                            "PackedCoeffBuffer coefficient index out of bounds",
                        ));
                    }
                    out[idx] = val;
                }
            }
            Ok(out)
        }

        while pos < words.len() {
            if seen_blocks >= self.coeffs.block_count {
                return Err(Vp9Error::InvalidParameter(
                    "PackedCoeffBuffer contains more blocks than declared block_count",
                ));
            }
            let header = words[pos];
            pos += 1;
            let nz_count = (header & 0xFFFF) as usize;
            let plane = ((header >> 16) & 0x0F) as u8;
            let tx_size = ((header >> 20) & 0x0F) as u8;
            let flags = header >> 24;
            if (flags & !PACKED_BLOCK_FLAG_EXT_I32) != 0 {
                return Err(Vp9Error::InvalidParameter(
                    "PackedCoeffBuffer has unknown block flags",
                ));
            }
            let ext = (flags & PACKED_BLOCK_FLAG_EXT_I32) != 0;
            match (plane, tx_size) {
                (0, 3) => y_coeffs_32.push(decode_block::<1024>(words, &mut pos, nz_count, ext)?),
                (1, 3) => u_coeffs_32.push(decode_block::<1024>(words, &mut pos, nz_count, ext)?),
                (2, 3) => v_coeffs_32.push(decode_block::<1024>(words, &mut pos, nz_count, ext)?),
                (0, 2) => y_coeffs_16.push(decode_block::<256>(words, &mut pos, nz_count, ext)?),
                (1, 2) => u_coeffs_16.push(decode_block::<256>(words, &mut pos, nz_count, ext)?),
                (2, 2) => v_coeffs_16.push(decode_block::<256>(words, &mut pos, nz_count, ext)?),
                (0, 1) => y_coeffs_8.push(decode_block::<64>(words, &mut pos, nz_count, ext)?),
                (1, 1) => u_coeffs_8.push(decode_block::<64>(words, &mut pos, nz_count, ext)?),
                (2, 1) => v_coeffs_8.push(decode_block::<64>(words, &mut pos, nz_count, ext)?),
                (0, 0) => y_coeffs_4.push(decode_block::<16>(words, &mut pos, nz_count, ext)?),
                (1, 0) => u_coeffs_4.push(decode_block::<16>(words, &mut pos, nz_count, ext)?),
                (2, 0) => v_coeffs_4.push(decode_block::<16>(words, &mut pos, nz_count, ext)?),
                _ => {
                    return Err(Vp9Error::InvalidParameter(
                        "PackedCoeffBuffer has invalid plane or tx_size",
                    ));
                }
            }
            seen_blocks = seen_blocks.saturating_add(1);
        }

        if seen_blocks != self.coeffs.block_count {
            return Err(Vp9Error::InvalidParameter(
                "PackedCoeffBuffer block_count mismatch",
            ));
        }

        let analysis = FrameAnalysis {
            width: self.width,
            height: self.height,
            is_keyframe: self.is_keyframe,
            cfg: self.cfg,
            mi_cols: self.mi_cols,
            mi_rows: self.mi_rows,
            splits: self.splits.clone(),
            blocks: self.blocks.clone(),
            y_coeffs_32,
            u_coeffs_32,
            v_coeffs_32,
            y_coeffs_16,
            u_coeffs_16,
            v_coeffs_16,
            y_coeffs_8,
            u_coeffs_8,
            v_coeffs_8,
            y_coeffs_4,
            u_coeffs_4,
            v_coeffs_4,
        };
        analysis.validate()?;
        Ok(analysis)
    }
}

/// Rounds `row_bytes` up to a multiple of [`WGPU_COPY_BYTES_PER_ROW_ALIGNMENT`].
/// Returns `None` if rounding up would overflow `u32`.
#[inline]
#[must_use]
pub const fn checked_align_row_pitch(row_bytes: u32) -> Option<u32> {
    let align = WGPU_COPY_BYTES_PER_ROW_ALIGNMENT - 1;
    match row_bytes.checked_add(align) {
        Some(v) => Some(v & !align),
        None => None,
    }
}

/// Rounds `row_bytes` up to a multiple of [`WGPU_COPY_BYTES_PER_ROW_ALIGNMENT`].
#[inline]
#[must_use]
pub const fn align_row_pitch(row_bytes: u32) -> u32 {
    match checked_align_row_pitch(row_bytes) {
        Some(v) => v,
        None => u32::MAX,
    }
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
        let row_pitch = checked_align_row_pitch(row_bytes)
            .ok_or(Vp9Error::InvalidDimensions { width, height })?;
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
        let y_pitch =
            checked_align_row_pitch(width).ok_or(Vp9Error::InvalidDimensions { width, height })?;
        let y_size = u64::from(y_pitch) * u64::from(height);
        let uv_pitch = uv_w
            .checked_mul(2)
            .and_then(checked_align_row_pitch)
            .ok_or(Vp9Error::InvalidDimensions { width, height })?;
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
        let y_pitch =
            checked_align_row_pitch(width).ok_or(Vp9Error::InvalidDimensions { width, height })?;
        let y_size = u64::from(y_pitch) * u64::from(height);
        let uv_pitch =
            checked_align_row_pitch(uv_w).ok_or(Vp9Error::InvalidDimensions { width, height })?;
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
            let (expected_w, expected_h) = if i == 0 {
                (self.width, self.height)
            } else {
                (self.width.div_ceil(2), self.height.div_ceil(2))
            };
            if plane.width != expected_w || plane.height != expected_h {
                return Err(Vp9Error::InvalidParameter(
                    "plane dimensions do not match ZeroCopyFrameDesc",
                ));
            }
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
/// - bytes `0..4`: `mv_y_q8` (`i32`, currently stores Q4 `1/16`-pel units from `TileEncoder`; field name retained for ABI stability)
/// - bytes `4..8`: `mv_x_q8` (`i32`, currently stores Q4 `1/16`-pel units from `TileEncoder`; field name retained for ABI stability)
/// - bytes `8..12`: `flags` (`u32`: bit0=`nz_y`, bit1=`nz_u`, bit2=`nz_v`, bit3=`has_inter_ref` (currently reused to signal `tx_16x16` block selection), bit4=`tx_32`, bit5=`is_intra`)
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
    pub is_intra: bool,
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
            | (u32::from(self.tx_32) << 4)
            | (u32::from(self.is_intra) << 5);
        out[0..4].copy_from_slice(&self.mv_y_q8.to_le_bytes());
        out[4..8].copy_from_slice(&self.mv_x_q8.to_le_bytes());
        out[8..12].copy_from_slice(&flags.to_le_bytes());
        out[12..16].copy_from_slice(&u32::from(self.y_mode).to_le_bytes());
        out[16..20].copy_from_slice(&u32::from(self.uv_mode).to_le_bytes());
        out
    }

    /// Deserializes a decision from the fixed 24-byte WGSL-compatible little-endian layout.
    ///
    /// Use [`Self::try_from_le_bytes`] for untrusted buffers to reject unknown flag bits.
    #[must_use]
    pub fn from_le_bytes(bytes: [u8; BLOCK_DECISION_SIZE]) -> Self {
        let flags = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        debug_assert_eq!(flags & !0x3F, 0, "unknown BlockDecision flag bits");
        Self::decode_le_unchecked(bytes)
    }

    /// Validating variant of [`Self::from_le_bytes`] that rejects unknown flag bits (`6..31`),
    /// out-of-range intra modes (`> 9`), and non-zero reserved bytes (`20..24`).
    pub fn try_from_le_bytes(bytes: [u8; BLOCK_DECISION_SIZE]) -> Result<Self> {
        let flags = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if (flags & !0x3F) != 0 {
            return Err(Vp9Error::InvalidParameter(
                "BlockDecision contains unknown flag bits",
            ));
        }
        let y_mode = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let uv_mode = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        if y_mode > 9 || uv_mode > 9 {
            return Err(Vp9Error::InvalidParameter(
                "BlockDecision intra mode out of range 0..=9",
            ));
        }
        if bytes[20..24] != [0, 0, 0, 0] {
            return Err(Vp9Error::InvalidParameter(
                "BlockDecision reserved bytes must be zero",
            ));
        }
        Ok(Self::decode_le_unchecked(bytes))
    }

    fn decode_le_unchecked(bytes: [u8; BLOCK_DECISION_SIZE]) -> Self {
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
            is_intra: (flags & 32) != 0,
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
///   are used for CPU replay; [`PackedCoeffBuffer`] / [`PackedFrameAnalysis`]
///   provide the compact WGSL-native sparse `u32` layout for GPU shaders.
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
    /// Total dense coefficient payload size in bytes across all transform-size vectors.
    #[must_use]
    pub fn dense_coeff_bytes(&self) -> usize {
        (self.y_coeffs_32.len() + self.u_coeffs_32.len() + self.v_coeffs_32.len()) * 1024 * 4
            + (self.y_coeffs_16.len() + self.u_coeffs_16.len() + self.v_coeffs_16.len()) * 256 * 4
            + (self.y_coeffs_8.len() + self.u_coeffs_8.len() + self.v_coeffs_8.len()) * 64 * 4
            + (self.y_coeffs_4.len() + self.u_coeffs_4.len() + self.v_coeffs_4.len()) * 16 * 4
    }

    /// Packs all dense coefficient arrays into a WGSL-native sparse [`PackedCoeffBuffer`].
    #[must_use]
    pub fn pack_coeffs(&self) -> PackedCoeffBuffer {
        let mut out = PackedCoeffBuffer::default();
        for b in &self.y_coeffs_32 {
            out.push_block(0, 3, b);
        }
        for b in &self.u_coeffs_32 {
            out.push_block(1, 3, b);
        }
        for b in &self.v_coeffs_32 {
            out.push_block(2, 3, b);
        }
        for b in &self.y_coeffs_16 {
            out.push_block(0, 2, b);
        }
        for b in &self.u_coeffs_16 {
            out.push_block(1, 2, b);
        }
        for b in &self.v_coeffs_16 {
            out.push_block(2, 2, b);
        }
        for b in &self.y_coeffs_8 {
            out.push_block(0, 1, b);
        }
        for b in &self.u_coeffs_8 {
            out.push_block(1, 1, b);
        }
        for b in &self.v_coeffs_8 {
            out.push_block(2, 1, b);
        }
        for b in &self.y_coeffs_4 {
            out.push_block(0, 0, b);
        }
        for b in &self.u_coeffs_4 {
            out.push_block(1, 0, b);
        }
        for b in &self.v_coeffs_4 {
            out.push_block(2, 0, b);
        }
        out
    }

    /// Validates structural invariants before handing the payload to the range coder.
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 || self.height > MAX_FRAME_DIMENSION {
            return Err(Vp9Error::InvalidDimensions {
                width: self.width,
                height: self.height,
            });
        }
        if self.width > MAX_SINGLE_TILE_WIDTH {
            return Err(Vp9Error::Unsupported(
                "width > 4096 requires multiple tile columns",
            ));
        }
        if self.cfg.intra_modes
            && !self.cfg.tx_8x8
            && !self.cfg.tx_16x16
            && !self.cfg.tx_32x32
            && !self.cfg.tx_select
        {
            return Err(Vp9Error::InvalidParameter(
                "intra_modes requires TX_8X8 or larger transform",
            ));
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
        for b in &self.blocks {
            if b.y_mode > 9 || b.uv_mode > 9 {
                return Err(Vp9Error::InvalidParameter(
                    "FrameAnalysis BlockDecision intra mode out of range 0..=9",
                ));
            }
        }
        if self.splits.is_empty()
            && self.cfg.adaptive_split
            && self.mi_cols >= 4
            && self.mi_rows >= 4
        {
            return Err(Vp9Error::InvalidParameter(
                "FrameAnalysis missing required partition split decisions",
            ));
        }
        // Pre-flight partition tree traversal: verify `splits`, `blocks`, and exact
        // per-tx_size coefficient counts without allocating or mutating state,
        // preventing OOB slice panics during replay.
        let mut split_idx = 0usize;
        let mut block_idx = 0usize;
        let mut coeffs_need = CoeffCounts::default();
        let sb_cols = self.mi_cols.div_ceil(8);
        let sb_rows = self.mi_rows.div_ceil(8);
        for sb_row in 0..sb_rows {
            for sb_col in 0..sb_cols {
                validate_partition_tree(
                    sb_row * 8,
                    sb_col * 8,
                    8,
                    self.mi_cols,
                    self.mi_rows,
                    self.is_keyframe,
                    &self.cfg,
                    &self.splits,
                    &self.blocks,
                    &mut split_idx,
                    &mut block_idx,
                    &mut coeffs_need,
                )?;
            }
        }
        if block_idx > self.blocks.len() {
            return Err(Vp9Error::InvalidParameter(
                "FrameAnalysis missing required block decisions for partition tree",
            ));
        }
        if self.y_coeffs_4.len() < coeffs_need.y4
            || self.y_coeffs_8.len() < coeffs_need.y8
            || self.y_coeffs_16.len() < coeffs_need.y16
            || self.y_coeffs_32.len() < coeffs_need.y32
            || self.u_coeffs_4.len() < coeffs_need.u4
            || self.u_coeffs_8.len() < coeffs_need.u8
            || self.u_coeffs_16.len() < coeffs_need.u16
            || self.u_coeffs_32.len() < coeffs_need.u32
            || self.v_coeffs_4.len() < coeffs_need.v4
            || self.v_coeffs_8.len() < coeffs_need.v8
            || self.v_coeffs_16.len() < coeffs_need.v16
            || self.v_coeffs_32.len() < coeffs_need.v32
        {
            return Err(Vp9Error::InvalidParameter(
                "FrameAnalysis coefficient buffers shorter than required by partition tree",
            ));
        }
        Ok(())
    }
}

#[derive(Default)]
struct CoeffCounts {
    y4: usize,
    y8: usize,
    y16: usize,
    y32: usize,
    u4: usize,
    u8: usize,
    u16: usize,
    u32: usize,
    v4: usize,
    v8: usize,
    v16: usize,
    v32: usize,
}

#[allow(clippy::too_many_arguments)]
fn validate_partition_tree(
    mi_row: usize,
    mi_col: usize,
    bs_mi: usize,
    mi_cols: usize,
    mi_rows: usize,
    is_keyframe: bool,
    cfg: &LossyConfig,
    splits: &[bool],
    blocks: &[BlockDecision],
    split_idx: &mut usize,
    block_idx: &mut usize,
    counts: &mut CoeffCounts,
) -> Result<()> {
    if mi_row >= mi_rows || mi_col >= mi_cols {
        return Ok(());
    }
    let half = bs_mi >> 1;
    let has_rows = mi_row + half < mi_rows;
    let has_cols = mi_col + half < mi_cols;
    let overhangs = mi_row + bs_mi > mi_rows || mi_col + bs_mi > mi_cols;
    let do_split = if bs_mi == 1 {
        false
    } else if !(has_rows && has_cols) {
        true
    } else if cfg.adaptive_split
        && (bs_mi >= 4 || (bs_mi == 2 && cfg.split_8x8 && cfg.inter_me && !is_keyframe))
    {
        let Some(&s) = splits.get(*split_idx) else {
            return Err(Vp9Error::InvalidParameter(
                "FrameAnalysis splits truncated during partition traversal",
            ));
        };
        *split_idx += 1;
        s
    } else {
        overhangs
    };
    if do_split {
        for (dr, dc) in [(0, 0), (0, half), (half, 0), (half, half)] {
            validate_partition_tree(
                mi_row + dr,
                mi_col + dc,
                half,
                mi_cols,
                mi_rows,
                is_keyframe,
                cfg,
                splits,
                blocks,
                split_idx,
                block_idx,
                counts,
            )?;
        }
        Ok(())
    } else {
        let Some(blk) = blocks.get(*block_idx) else {
            return Err(Vp9Error::InvalidParameter(
                "FrameAnalysis blocks truncated during partition traversal",
            ));
        };
        *block_idx += 1;
        if blk.nz_y || blk.nz_u || blk.nz_v {
            // Match encoder.rs TileEncoder::encode_block replay transform selection.
            let y_blocks_w = bs_mi * 2;
            let y_blocks_h = bs_mi * 2;
            let uv_blocks_w = bs_mi;
            let uv_blocks_h = bs_mi;
            let tx_code = if blk.tx_32 {
                3u8
            } else if blk.has_inter_ref {
                2u8
            } else {
                1u8
            };
            let use_y_32 = tx_code == 3 && cfg.q_idx > 0 && bs_mi >= 4;
            let use_uv_32 = use_y_32 && bs_mi >= 8;
            let use_y_16 = !use_y_32 && tx_code == 2 && cfg.q_idx > 0 && bs_mi >= 2;
            let use_uv_16 = !use_uv_32 && (use_y_32 || use_y_16) && bs_mi >= 4;
            let any_large_tx = cfg.tx_8x8 || cfg.tx_16x16 || cfg.tx_32x32 || cfg.tx_select;
            let use_y_8 = !use_y_32 && !use_y_16 && any_large_tx && cfg.q_idx > 0;
            let use_uv_8 = !use_uv_32 && !use_uv_16 && any_large_tx && cfg.q_idx > 0 && bs_mi >= 2;
            if use_y_32 {
                counts.y32 += (y_blocks_w / 8) * (y_blocks_h / 8);
            } else if use_y_16 {
                counts.y16 += (y_blocks_w / 4) * (y_blocks_h / 4);
            } else if use_y_8 {
                counts.y8 += (y_blocks_w / 2) * (y_blocks_h / 2);
            } else {
                counts.y4 += y_blocks_w * y_blocks_h;
            }
            if use_uv_32 {
                let n = (uv_blocks_w / 8) * (uv_blocks_h / 8);
                counts.u32 += n;
                counts.v32 += n;
            } else if use_uv_16 {
                let n = (uv_blocks_w / 4) * (uv_blocks_h / 4);
                counts.u16 += n;
                counts.v16 += n;
            } else if use_uv_8 {
                let n = (uv_blocks_w / 2) * (uv_blocks_h / 2);
                counts.u8 += n;
                counts.v8 += n;
            } else {
                let n = uv_blocks_w * uv_blocks_h;
                counts.u4 += n;
                counts.v4 += n;
            }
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

/// Zero-copy owned variant of [`encode_from_analysis`]: moves coefficient vectors directly
/// into the entropy coder without cloning (~12 MiB saved per 1080p frame).
pub fn encode_from_analysis_owned(analysis: FrameAnalysis) -> Result<Vec<u8>> {
    analysis.validate()?;
    encode_frame_from_cache_owned(analysis)
}

/// Unpacks and encodes a [`PackedFrameAnalysis`] into a complete VP9 Profile 0 packet.
pub fn encode_from_packed_analysis(packed: &PackedFrameAnalysis) -> Result<Vec<u8>> {
    let analysis = packed.to_analysis()?;
    encode_from_analysis(&analysis)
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
            is_intra: true,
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

    #[test]
    fn packed_coeff_buffer_roundtrip_all_tx_sizes_and_byte_exact_encode() {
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

        let mut cfg = LossyConfig::new(64);
        cfg.tx_select = true;
        cfg.tx_32x32 = true;

        let mut backend = CpuAnalysisBackend;
        let (ak, r1) = backend.analyze_frame(&f1, None, cfg).unwrap();
        let pkt_k_dense = encode_from_analysis(&ak).unwrap();
        let pk = PackedFrameAnalysis::from_analysis(&ak);
        let raw_k = pk.coeffs.to_le_bytes().unwrap();
        let decoded_k = PackedCoeffBuffer::from_le_bytes(&raw_k).unwrap();
        let pk_rt = PackedFrameAnalysis {
            coeffs: decoded_k,
            ..pk.clone()
        };
        let pkt_k_packed = encode_from_packed_analysis(&pk_rt).unwrap();
        assert_eq!(pkt_k_packed, pkt_k_dense, "packed keyframe mismatch");
        assert!(
            pk.coeffs.payload_bytes() < ak.dense_coeff_bytes(),
            "packed coeffs should shrink sparse buffers"
        );

        let (ap, _r2) = backend
            .analyze_frame(&f2, Some(&r1.as_frame()), cfg)
            .unwrap();
        let pkt_p_dense = encode_from_analysis(&ap).unwrap();
        let pp = PackedFrameAnalysis::from_analysis(&ap);
        let pkt_p_packed = encode_from_packed_analysis(&pp).unwrap();
        assert_eq!(pkt_p_packed, pkt_p_dense, "packed inter mismatch");
        eprintln!(
            "PACKED_COEFF 128x96 q=64 tx_select+32: key {}B->{}B ({:.1}x)  inter {}B->{}B ({:.1}x)",
            ak.dense_coeff_bytes(),
            pk.coeffs.payload_bytes(),
            ak.dense_coeff_bytes() as f64 / pk.coeffs.payload_bytes().max(1) as f64,
            ap.dense_coeff_bytes(),
            pp.coeffs.payload_bytes(),
            ap.dense_coeff_bytes() as f64 / pp.coeffs.payload_bytes().max(1) as f64,
        );

        // Verify extended i32 fallback preserves values outside i16 range.
        let mut ext_a = ak.clone();
        let mut big = [0i32; 64];
        big[0] = 100_000;
        big[17] = -75_000;
        ext_a.y_coeffs_8.push(big);
        let ext_p = PackedFrameAnalysis::from_analysis(&ext_a);
        let ext_rt = ext_p.to_analysis().unwrap();
        assert_eq!(ext_rt.y_coeffs_8.last().unwrap(), &big);

        // Reject bad magic, truncated payload, trailing bytes, and unknown BlockDecision flags.
        let mut bad_magic = raw_k.clone();
        bad_magic[0] = b'X';
        assert!(PackedCoeffBuffer::from_le_bytes(&bad_magic).is_err());
        assert!(PackedCoeffBuffer::from_le_bytes(&raw_k[..raw_k.len() - 1]).is_err());
        let mut trailing = raw_k.clone();
        trailing.push(0);
        assert!(PackedCoeffBuffer::from_le_bytes(&trailing).is_err());
        let mut bad_dec = BlockDecision::default().to_le_bytes();
        bad_dec[8..12].copy_from_slice(&(1u32 << 6).to_le_bytes());
        assert!(BlockDecision::try_from_le_bytes(bad_dec).is_err());
    }

    #[test]
    fn entropy_state_snapshot_roundtrip_and_validation() {
        for is_inter in [false, true] {
            let snap = EntropyStateSnapshot::default_for_frame(is_inter);
            let bytes = snap.to_le_bytes();
            assert_eq!(bytes.len(), ENTROPY_STATE_BYTE_SIZE);
            assert_eq!(bytes.len() % 4, 0);
            let rt = EntropyStateSnapshot::from_le_bytes(&bytes).unwrap();
            assert_eq!(rt, snap);

            let mut bad_magic = bytes.clone();
            bad_magic[0] = b'Z';
            assert!(EntropyStateSnapshot::from_le_bytes(&bad_magic).is_err());

            let mut bad_flags = bytes.clone();
            bad_flags[8..12].copy_from_slice(&(1u32 << 1).to_le_bytes());
            assert!(EntropyStateSnapshot::from_le_bytes(&bad_flags).is_err());

            let mut trailing = bytes.clone();
            trailing.push(0);
            assert!(EntropyStateSnapshot::from_le_bytes(&trailing).is_err());

            assert!(EntropyStateSnapshot::from_le_bytes(&bytes[..bytes.len() - 1]).is_err());
        }
    }

    #[test]
    fn rejects_packed_block_count_dos_and_bad_height() {
        let mut p = PackedFrameAnalysis {
            width: 8,
            height: 8,
            is_keyframe: true,
            cfg: LossyConfig::new(96),
            mi_cols: 1,
            mi_rows: 1,
            splits: Vec::new(),
            blocks: vec![BlockDecision::default()],
            coeffs: PackedCoeffBuffer {
                block_count: 0,
                words: vec![(3u32 << 20)], // TX_32X32 header while block_count == 0
            },
        };
        assert!(p.to_analysis().is_err());

        p.height = MAX_FRAME_DIMENSION + 1;
        p.coeffs.words.clear();
        assert!(p.to_analysis().is_err());
    }

    #[test]
    fn rejects_truncated_splits_and_empty_nz_coeffs() {
        let a = FrameAnalysis {
            width: 64,
            height: 64,
            is_keyframe: true,
            cfg: LossyConfig::new(96),
            mi_cols: 8,
            mi_rows: 8,
            splits: vec![true], // split root 64x64 into 4x 32x32, missing child split decisions
            blocks: vec![BlockDecision::default()],
            y_coeffs_32: Vec::new(),
            u_coeffs_32: Vec::new(),
            v_coeffs_32: Vec::new(),
            y_coeffs_16: Vec::new(),
            u_coeffs_16: Vec::new(),
            v_coeffs_16: Vec::new(),
            y_coeffs_8: Vec::new(),
            u_coeffs_8: Vec::new(),
            v_coeffs_8: Vec::new(),
            y_coeffs_4: Vec::new(),
            u_coeffs_4: Vec::new(),
            v_coeffs_4: Vec::new(),
        };
        assert!(a.validate().is_err());

        let mut b = a;
        b.splits = vec![false];
        b.blocks = vec![BlockDecision {
            nz_y: true,
            ..BlockDecision::default()
        }];
        assert!(b.validate().is_err());

        // Non-empty but truncated per-tx_size buffer must also be rejected.
        b.cfg.tx_8x8 = true;
        b.y_coeffs_8 = vec![[0i32; 64]]; // 64x64 needs 64 blocks of 8x8, not 1
        assert!(b.validate().is_err());
    }
}
