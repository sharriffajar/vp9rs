use crate::error::{Result, Vp9Error, MAX_SUPERFRAME_SIZE};

/// Parsed VP9 Annex B superframe index metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuperframeIndex {
    pub marker: u8,
    pub bytes_per_framesize: usize,
    pub frames_in_superframe: usize,
    pub frame_sizes: Vec<usize>,
    pub index_size: usize,
}

/// Checks if a packet ends with a valid VP9 Annex B superframe marker (`0xC0..=0xDF`).
///
/// If present and valid, returns `Ok(Some(index))`. If the packet is a normal single
/// frame (no matching trailing+leading marker pair), returns `Ok(None)`.
/// Returns `Err` only if the packet appears to carry a superframe marker whose index
/// is corrupted or overflows bounds.
pub fn parse_superframe_index(packet: &[u8]) -> Result<Option<SuperframeIndex>> {
    if packet.is_empty() {
        return Ok(None);
    }
    if packet.len() > MAX_SUPERFRAME_SIZE {
        return Err(Vp9Error::PayloadTooLarge {
            size: packet.len(),
            max: MAX_SUPERFRAME_SIZE,
        });
    }

    let marker = packet[packet.len() - 1];
    if (marker & 0xE0) != 0xC0 {
        return Ok(None);
    }

    let bytes_per_framesize = usize::from((marker >> 3) & 0x03) + 1;
    let frames_in_superframe = usize::from(marker & 0x07) + 1;
    let index_size = 2 + frames_in_superframe * bytes_per_framesize;

    if packet.len() < index_size {
        return Ok(None);
    }
    let start = packet.len() - index_size;
    if packet[start] != marker {
        return Ok(None);
    }

    let mut frame_sizes = Vec::with_capacity(frames_in_superframe);
    let mut cursor = start + 1;
    let mut sum = 0usize;
    for _ in 0..frames_in_superframe {
        let mut sz = 0usize;
        for b in 0..bytes_per_framesize {
            sz |= usize::from(packet[cursor + b]) << (b * 8);
        }
        cursor += bytes_per_framesize;
        sum = sum
            .checked_add(sz)
            .ok_or(Vp9Error::InvalidSuperframe("frame size sum overflow"))?;
        frame_sizes.push(sz);
    }

    let expected_total = sum
        .checked_add(index_size)
        .ok_or(Vp9Error::InvalidSuperframe("total size overflow"))?;
    if expected_total != packet.len() {
        return Err(Vp9Error::InvalidSuperframe(
            "sum of frame sizes plus index does not equal packet length",
        ));
    }

    Ok(Some(SuperframeIndex {
        marker,
        bytes_per_framesize,
        frames_in_superframe,
        frame_sizes,
        index_size,
    }))
}

/// Splits a VP9 packet into its constituent sub-frame slices.
///
/// For a normal single frame, returns a 1-element `Vec` containing the entire packet.
/// For a valid superframe, returns `1..=8` sub-frame slices in bitstream order.
pub fn split_superframe(packet: &[u8]) -> Result<Vec<&[u8]>> {
    let Some(idx) = parse_superframe_index(packet)? else {
        return if packet.is_empty() {
            Ok(Vec::new())
        } else {
            Ok(vec![packet])
        };
    };

    let mut out = Vec::with_capacity(idx.frames_in_superframe);
    let mut offset = 0usize;
    for sz in idx.frame_sizes {
        let end = offset
            .checked_add(sz)
            .ok_or(Vp9Error::InvalidSuperframe("frame slice overflow"))?;
        if end > packet.len() - idx.index_size {
            return Err(Vp9Error::InvalidSuperframe("frame slice exceeds payload"));
        }
        out.push(&packet[offset..end]);
        offset = end;
    }
    Ok(out)
}

/// Builds a VP9 Annex B superframe packet from 1..=8 raw VP9 frame payloads.
pub fn build_superframe(frames: &[&[u8]]) -> Result<Vec<u8>> {
    if frames.is_empty() || frames.len() > 8 {
        return Err(Vp9Error::InvalidSuperframe(
            "superframe must contain between 1 and 8 frames",
        ));
    }
    let mut max_size = 0usize;
    let mut payload_sum = 0usize;
    for f in frames {
        if f.len() > u32::MAX as usize {
            return Err(Vp9Error::PayloadTooLarge {
                size: f.len(),
                max: u32::MAX as usize,
            });
        }
        max_size = max_size.max(f.len());
        payload_sum = payload_sum
            .checked_add(f.len())
            .ok_or(Vp9Error::InvalidSuperframe("payload size overflow"))?;
    }
    let bytes_per_framesize = if max_size <= 0xFF {
        1
    } else if max_size <= 0xFFFF {
        2
    } else if max_size <= 0xFF_FFFF {
        3
    } else {
        4
    };
    let index_size = frames.len() * bytes_per_framesize + 2;
    let total_size = payload_sum
        .checked_add(index_size)
        .ok_or(Vp9Error::InvalidSuperframe("superframe size overflow"))?;
    if total_size > MAX_SUPERFRAME_SIZE {
        return Err(Vp9Error::PayloadTooLarge {
            size: total_size,
            max: MAX_SUPERFRAME_SIZE,
        });
    }

    let marker = 0xC0u8 | (((bytes_per_framesize - 1) as u8) << 3) | ((frames.len() - 1) as u8);
    let index_size = 2 + frames.len() * bytes_per_framesize;
    let mut out = Vec::with_capacity(payload_sum + index_size);

    for f in frames {
        out.extend_from_slice(f);
    }
    out.push(marker);
    for f in frames {
        let len = f.len() as u32;
        for b in 0..bytes_per_framesize {
            out.push(((len >> (b * 8)) & 0xFF) as u8);
        }
    }
    out.push(marker);
    Ok(out)
}
