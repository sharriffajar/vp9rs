use crate::error::{Result, Vp9Error, MAX_FRAME_DIMENSION, MAX_IVF_FRAME_SIZE};

pub const IVF_HEADER_SIZE: usize = 32;
pub const IVF_FRAME_HEADER_SIZE: usize = 12;
pub const IVF_SIGNATURE: &[u8; 4] = b"DKIF";
pub const IVF_FOURCC_VP9: &[u8; 4] = b"VP90";

/// Parsed 32-byte IVF container header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IvfHeader {
    pub version: u16,
    pub header_len: u16,
    pub fourcc: [u8; 4],
    pub width: u16,
    pub height: u16,
    pub timebase_den: u32,
    pub timebase_num: u32,
    pub num_frames: u32,
}

/// A single IVF packet (raw frame or VP9 superframe).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IvfPacket {
    pub timestamp: u64,
    pub data: Vec<u8>,
}

/// Parses a 32-byte IVF header.
pub fn parse_ivf_header(data: &[u8]) -> Result<IvfHeader> {
    if data.len() < IVF_HEADER_SIZE {
        return Err(Vp9Error::Truncated {
            needed: IVF_HEADER_SIZE,
            available: data.len(),
        });
    }
    if &data[0..4] != IVF_SIGNATURE {
        return Err(Vp9Error::InvalidIvf("missing DKIF signature"));
    }
    let version = u16::from_le_bytes([data[4], data[5]]);
    if version != 0 {
        return Err(Vp9Error::InvalidIvf("unsupported IVF version"));
    }
    let header_len = u16::from_le_bytes([data[6], data[7]]);
    if header_len < 32 {
        return Err(Vp9Error::InvalidIvf("header length < 32"));
    }
    let fourcc = [data[8], data[9], data[10], data[11]];
    if &fourcc != IVF_FOURCC_VP9 {
        return Err(Vp9Error::InvalidIvf("FourCC is not VP90"));
    }
    let width = u16::from_le_bytes([data[12], data[13]]);
    let height = u16::from_le_bytes([data[14], data[15]]);
    if width == 0
        || height == 0
        || u32::from(width) > MAX_FRAME_DIMENSION
        || u32::from(height) > MAX_FRAME_DIMENSION
    {
        return Err(Vp9Error::InvalidDimensions {
            width: u32::from(width),
            height: u32::from(height),
        });
    }
    let timebase_den = u32::from_le_bytes([data[16], data[17], data[18], data[19]]);
    let timebase_num = u32::from_le_bytes([data[20], data[21], data[22], data[23]]);
    let num_frames = u32::from_le_bytes([data[24], data[25], data[26], data[27]]);

    Ok(IvfHeader {
        version,
        header_len,
        fourcc,
        width,
        height,
        timebase_den,
        timebase_num,
        num_frames,
    })
}

/// Encodes a 32-byte IVF header.
pub fn write_ivf_header(hdr: &IvfHeader) -> [u8; IVF_HEADER_SIZE] {
    let mut out = [0u8; IVF_HEADER_SIZE];
    out[0..4].copy_from_slice(IVF_SIGNATURE);
    out[4..6].copy_from_slice(&hdr.version.to_le_bytes());
    out[6..8].copy_from_slice(&32u16.to_le_bytes());
    out[8..12].copy_from_slice(&hdr.fourcc);
    out[12..14].copy_from_slice(&hdr.width.to_le_bytes());
    out[14..16].copy_from_slice(&hdr.height.to_le_bytes());
    out[16..20].copy_from_slice(&hdr.timebase_den.to_le_bytes());
    out[20..24].copy_from_slice(&hdr.timebase_num.to_le_bytes());
    out[24..28].copy_from_slice(&hdr.num_frames.to_le_bytes());
    out
}

/// Borrowed IVF packet slice `(timestamp, payload)`.
pub type IvfPacketSlice<'a> = (u64, &'a [u8]);

/// Demuxes an entire IVF buffer into its header and borrowed packet slices.
pub fn demux_ivf(data: &[u8]) -> Result<(IvfHeader, Vec<IvfPacketSlice<'_>>)> {
    let hdr = parse_ivf_header(data)?;
    let mut offset = usize::from(hdr.header_len);
    if offset > data.len() {
        return Err(Vp9Error::Truncated {
            needed: offset,
            available: data.len(),
        });
    }

    let mut packets = Vec::new();
    while offset < data.len() {
        if data.len() - offset < IVF_FRAME_HEADER_SIZE {
            return Err(Vp9Error::Truncated {
                needed: IVF_FRAME_HEADER_SIZE,
                available: data.len() - offset,
            });
        }
        let size = u32::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]) as usize;
        if size > MAX_IVF_FRAME_SIZE {
            return Err(Vp9Error::PayloadTooLarge {
                size,
                max: MAX_IVF_FRAME_SIZE,
            });
        }
        let ts = u64::from_le_bytes([
            data[offset + 4],
            data[offset + 5],
            data[offset + 6],
            data[offset + 7],
            data[offset + 8],
            data[offset + 9],
            data[offset + 10],
            data[offset + 11],
        ]);
        offset += IVF_FRAME_HEADER_SIZE;
        let end = offset
            .checked_add(size)
            .ok_or(Vp9Error::InvalidIvf("frame size overflow"))?;
        if end > data.len() {
            return Err(Vp9Error::Truncated {
                needed: size,
                available: data.len() - offset,
            });
        }
        packets.push((ts, &data[offset..end]));
        offset = end;
    }

    Ok((hdr, packets))
}

/// Muxes VP9 packets into an IVF byte buffer.
pub fn mux_ivf(
    width: u16,
    height: u16,
    timebase_den: u32,
    timebase_num: u32,
    packets: &[(u64, &[u8])],
) -> Result<Vec<u8>> {
    if width == 0
        || height == 0
        || u32::from(width) > MAX_FRAME_DIMENSION
        || u32::from(height) > MAX_FRAME_DIMENSION
    {
        return Err(Vp9Error::InvalidDimensions {
            width: u32::from(width),
            height: u32::from(height),
        });
    }
    let total_payload: usize = packets
        .iter()
        .try_fold(0usize, |acc, (_, p)| acc.checked_add(p.len()))
        .ok_or(Vp9Error::InvalidIvf("total payload overflow"))?;
    let header_bytes = packets
        .len()
        .checked_mul(IVF_FRAME_HEADER_SIZE)
        .and_then(|n| n.checked_add(IVF_HEADER_SIZE))
        .and_then(|n| n.checked_add(total_payload))
        .ok_or(Vp9Error::InvalidIvf("total IVF size overflow"))?;
    let num_frames =
        u32::try_from(packets.len()).map_err(|_| Vp9Error::InvalidIvf("too many IVF packets"))?;
    let mut out = Vec::with_capacity(header_bytes);
    let hdr = IvfHeader {
        version: 0,
        header_len: 32,
        fourcc: *IVF_FOURCC_VP9,
        width,
        height,
        timebase_den,
        timebase_num,
        num_frames,
    };
    out.extend_from_slice(&write_ivf_header(&hdr));
    for &(ts, payload) in packets {
        if payload.len() > MAX_IVF_FRAME_SIZE {
            return Err(Vp9Error::PayloadTooLarge {
                size: payload.len(),
                max: MAX_IVF_FRAME_SIZE,
            });
        }
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&ts.to_le_bytes());
        out.extend_from_slice(payload);
    }
    Ok(out)
}
