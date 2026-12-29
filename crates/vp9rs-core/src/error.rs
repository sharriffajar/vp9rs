use core::fmt;

/// Maximum sane frame dimension allowed by vp9rs parser hardening.
pub const MAX_FRAME_DIMENSION: u32 = 16384;

/// Maximum frame width supported by the single-tile encoder (`tile_cols_log2 = 0`).
/// VP9 requires `tile_cols_log2 >= 1` for widths above 4096 px.
pub const MAX_SINGLE_TILE_WIDTH: u32 = 4096;

/// Maximum sane superframe index payload length (anti-OOM).
pub const MAX_SUPERFRAME_SIZE: usize = 64 * 1024 * 1024;

/// Maximum sane IVF frame payload length (anti-OOM).
pub const MAX_IVF_FRAME_SIZE: usize = 64 * 1024 * 1024;

/// Errors returned by VP9 bitstream, entropy, superframe, IVF, and alpha parsers/writers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Vp9Error {
    /// Input buffer ended before the required bits or bytes were available.
    Truncated { needed: usize, available: usize },
    /// Frame marker was not `0b10` (2).
    InvalidFrameMarker(u8),
    /// Reserved zero bit was non-zero.
    NonZeroReservedBit,
    /// Invalid VP9 profile value (must be 0..=3).
    InvalidProfile(u8),
    /// Keyframe or intra-only sync code did not match `0x49 0x83 0x42`.
    InvalidSyncCode([u8; 3]),
    /// Invalid color config for profile (e.g., RGB on profile 0 or 2).
    InvalidColorConfig,
    /// Frame or render dimension exceeds safety limits or is zero.
    InvalidDimensions { width: u32, height: u32 },
    /// Superframe marker or index structure is invalid or overflows buffer bounds.
    InvalidSuperframe(&'static str),
    /// IVF header signature, version, header length, or FourCC is invalid.
    InvalidIvf(&'static str),
    /// Payload size exceeds anti-OOM limit.
    PayloadTooLarge { size: usize, max: usize },
    /// Header field value is out of range for encoding.
    InvalidParameter(&'static str),
    /// Compressed header exceeds packet bounds.
    CompressedHeaderOutOfBounds {
        offset: usize,
        len: usize,
        total: usize,
    },
    /// Alpha side-stream metadata is invalid.
    InvalidAlphaMetadata(&'static str),
    /// Unsupported feature for this operation.
    Unsupported(&'static str),
}

impl fmt::Display for Vp9Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { needed, available } => {
                write!(f, "truncated input: needed {needed}, available {available}")
            }
            Self::InvalidFrameMarker(m) => write!(f, "invalid VP9 frame marker: {m} (expected 2)"),
            Self::NonZeroReservedBit => write!(f, "non-zero reserved bit in VP9 header"),
            Self::InvalidProfile(p) => write!(f, "invalid VP9 profile: {p} (expected 0..=3)"),
            Self::InvalidSyncCode(c) => {
                write!(
                    f,
                    "invalid VP9 sync code: {:02x} {:02x} {:02x}",
                    c[0], c[1], c[2]
                )
            }
            Self::InvalidColorConfig => write!(f, "invalid VP9 color configuration for profile"),
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid VP9 dimensions: {width}x{height}")
            }
            Self::InvalidSuperframe(msg) => write!(f, "invalid VP9 superframe: {msg}"),
            Self::InvalidIvf(msg) => write!(f, "invalid IVF container: {msg}"),
            Self::PayloadTooLarge { size, max } => {
                write!(f, "payload too large: {size} bytes (max {max})")
            }
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::CompressedHeaderOutOfBounds { offset, len, total } => write!(
                f,
                "compressed header out of bounds: offset={offset} len={len} total={total}"
            ),
            Self::InvalidAlphaMetadata(msg) => write!(f, "invalid alpha metadata: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported: {msg}"),
        }
    }
}

impl std::error::Error for Vp9Error {}

pub type Result<T> = core::result::Result<T, Vp9Error>;
