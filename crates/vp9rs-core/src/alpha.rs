use crate::error::{Result, Vp9Error};
use crate::header::{parse_uncompressed_header, FrameType};
use crate::superframe::split_superframe;

/// WebM `BlockAdditional` ID for VP8/VP9 alpha plane side-stream (Matroska spec).
pub const WEBM_ALPHA_BLOCK_ADD_ID: u64 = 1;

/// Paired color + alpha VP9 packet metadata for transparent WebM (`cef-rs` interop).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlphaPairedPacket<'a> {
    pub block_add_id: u64,
    pub timestamp: u64,
    pub color_packet: &'a [u8],
    pub alpha_packet: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub is_keyframe: bool,
}

/// Validates and pairs a VP9 color packet with its WebM `BlockAdditional` alpha packet.
///
/// Checks that both packets contain valid VP9 frame headers (supporting superframes)
/// and matching keyframe/dimension metadata when keyframe headers are present.
pub fn pair_alpha_packet<'a>(
    timestamp: u64,
    color_packet: &'a [u8],
    alpha_packet: &'a [u8],
) -> Result<AlphaPairedPacket<'a>> {
    if color_packet.is_empty() || alpha_packet.is_empty() {
        return Err(Vp9Error::InvalidAlphaMetadata(
            "color or alpha packet is empty",
        ));
    }

    let color_frames = split_superframe(color_packet)?;
    let alpha_frames = split_superframe(alpha_packet)?;
    if color_frames.is_empty() || alpha_frames.is_empty() {
        return Err(Vp9Error::InvalidAlphaMetadata(
            "missing sub-frame in color or alpha packet",
        ));
    }

    let ch = parse_uncompressed_header(color_frames[0])?;
    let ah = parse_uncompressed_header(alpha_frames[0])?;

    let is_key = ch.frame_type == FrameType::KeyFrame;
    if is_key && ah.frame_type != FrameType::KeyFrame {
        return Err(Vp9Error::InvalidAlphaMetadata(
            "color is keyframe but alpha is not keyframe",
        ));
    }
    if ch.width > 0 && ah.width > 0 && (ch.width != ah.width || ch.height != ah.height) {
        return Err(Vp9Error::InvalidAlphaMetadata(
            "color and alpha frame dimensions mismatch",
        ));
    }

    Ok(AlphaPairedPacket {
        block_add_id: WEBM_ALPHA_BLOCK_ADD_ID,
        timestamp,
        color_packet,
        alpha_packet,
        width: ch.width,
        height: ch.height,
        is_keyframe: is_key,
    })
}

/// Convenience helper that serializes an 8-byte big-endian `BlockAddID` prefix
/// followed by `alpha_payload` for internal tests/transport.
///
/// Note: this is not the Matroska/WebM EBML wire format. Actual WebM muxing in
/// `webm::mux_webm_vp9` encodes alpha via `BlockGroup` -> `BlockAdditions` ->
/// `BlockMore` -> `BlockAddID` (`0xEE`) and `BlockAdditional` (`0xA5`).
pub fn pack_webm_alpha_header(block_add_id: u64, alpha_payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + alpha_payload.len());
    out.extend_from_slice(&block_add_id.to_be_bytes());
    out.extend_from_slice(alpha_payload);
    out
}

/// Unpacks the 8-byte big-endian `BlockAddID` prefix produced by
/// [`pack_webm_alpha_header`]. Not an EBML wire-format parser.
pub fn unpack_webm_alpha_header(buf: &[u8]) -> Result<(u64, &[u8])> {
    if buf.len() < 8 {
        return Err(Vp9Error::Truncated {
            needed: 8,
            available: buf.len(),
        });
    }
    let id = u64::from_be_bytes([
        buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
    ]);
    Ok((id, &buf[8..]))
}
