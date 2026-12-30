//! Minimal zero-dependency WebM (VP9 + optional Alpha) muxer and RGBA encoder.
//!
//! Encodes 8-bit RGBA frames into a standards-compliant WebM container holding
//! a Profile 0 VP9 video track (`V_VP9`). When `has_alpha` is enabled, sets
//! Matroska `AlphaMode = 1` and attaches each frame's alpha plane as a VP9
//! side-stream inside `BlockAdditions` (`BlockAddID = 1`).

use crate::alpha::WEBM_ALPHA_BLOCK_ADD_ID;
use crate::encoder::{
    encode_inter_frame, encode_inter_frame_lossy_cfg, encode_intra_keyframe,
    encode_intra_keyframe_lossy_cfg, LossyConfig, Yuv420Buf,
};
use crate::error::{Result, Vp9Error, MAX_FRAME_DIMENSION, MAX_SINGLE_TILE_WIDTH};
use crate::rc::{RateControlMode, RateControlStats, RateController};

/// Single muxed WebM VP9 packet (color plus optional alpha side-stream).
#[derive(Debug, Clone)]
pub struct WebmFrame {
    pub timestamp_ms: u64,
    pub is_keyframe: bool,
    pub color: Vec<u8>,
    pub alpha: Option<Vec<u8>>,
}

/// Converts packed 8-bit RGBA pixels (`width * height * 4` bytes) into a
/// color `Yuv420Buf` (BT.601 studio range) and a grayscale alpha `Yuv420Buf`
/// (`Y = A`, `U = 128`, `V = 128`).
pub fn rgba_to_yuva420(rgba: &[u8], width: u32, height: u32) -> Result<(Yuv420Buf, Yuv420Buf)> {
    if width == 0 || height == 0 || width > MAX_FRAME_DIMENSION || height > MAX_FRAME_DIMENSION {
        return Err(Vp9Error::InvalidDimensions { width, height });
    }
    let w = width as usize;
    let h = height as usize;
    let expected = w
        .checked_mul(h)
        .and_then(|p| p.checked_mul(4))
        .ok_or(Vp9Error::InvalidDimensions { width, height })?;
    if rgba.len() < expected {
        return Err(Vp9Error::Truncated {
            needed: expected,
            available: rgba.len(),
        });
    }

    let uv_w = w.div_ceil(2);
    let uv_h = h.div_ceil(2);
    let luma_len = w * h;
    let chroma_len = uv_w * uv_h;

    let mut y = vec![0u8; luma_len];
    let mut u = vec![128u8; chroma_len];
    let mut v = vec![128u8; chroma_len];
    let mut a = vec![255u8; luma_len];

    for row in 0..h {
        let row_off = row * w;
        for col in 0..w {
            let p = (row_off + col) * 4;
            let r = i32::from(rgba[p]);
            let g = i32::from(rgba[p + 1]);
            let b = i32::from(rgba[p + 2]);
            let alpha = rgba[p + 3];
            y[row_off + col] = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16).clamp(0, 255) as u8;
            a[row_off + col] = alpha;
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
                    let p = (rr * w + cc) * 4;
                    sr += i32::from(rgba[p]);
                    sg += i32::from(rgba[p + 1]);
                    sb += i32::from(rgba[p + 2]);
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
        width,
        height,
        y,
        u,
        v,
    };
    let alpha = Yuv420Buf {
        width,
        height,
        y: a,
        u: vec![128u8; chroma_len],
        v: vec![128u8; chroma_len],
    };
    Ok((color, alpha))
}

const MAX_EBML_VINT_SIZE: u64 = (1u64 << 56) - 1;

fn ebml_vint_size(n: u64, out: &mut Vec<u8>) -> Result<()> {
    // Choose the smallest EBML size encoding (1..=8 bytes) that fits `n`
    // without colliding with the all-ones unknown-size sentinel.
    if n >= MAX_EBML_VINT_SIZE {
        return Err(Vp9Error::InvalidParameter(
            "EBML element size exceeds 56-bit VINT limit",
        ));
    }
    if n < 0x7f {
        out.push(0x80 | n as u8);
    } else if n < 0x3fff {
        out.push(0x40 | ((n >> 8) as u8));
        out.push(n as u8);
    } else if n < 0x1f_ffff {
        out.push(0x20 | ((n >> 16) as u8));
        out.push((n >> 8) as u8);
        out.push(n as u8);
    } else if n < 0x0fff_ffff {
        out.push(0x10 | ((n >> 24) as u8));
        out.push((n >> 16) as u8);
        out.push((n >> 8) as u8);
        out.push(n as u8);
    } else {
        // 8-byte EBML VINT size (validated < MAX_EBML_VINT_SIZE above).
        out.push(0x01);
        for shift in (0..=48).rev().step_by(8) {
            out.push((n >> shift) as u8);
        }
    }
    Ok(())
}

fn ebml_elem(id: &[u8], payload: &[u8], out: &mut Vec<u8>) -> Result<()> {
    out.extend_from_slice(id);
    ebml_vint_size(payload.len() as u64, out)?;
    out.extend_from_slice(payload);
    Ok(())
}

fn ebml_uint(id: &[u8], val: u64, out: &mut Vec<u8>) -> Result<()> {
    let bytes = val.to_be_bytes();
    let start = bytes.iter().position(|&b| b != 0).unwrap_or(7);
    ebml_elem(id, &bytes[start..], out)
}

fn ebml_uint_fixed(id: &[u8], val: u64, out: &mut Vec<u8>) -> Result<()> {
    ebml_elem(id, &val.to_be_bytes(), out)
}

fn ebml_sint(id: &[u8], val: i64, out: &mut Vec<u8>) -> Result<()> {
    let bytes = val.to_be_bytes();
    let mut start = 0usize;
    while start < 7 {
        let cur = bytes[start];
        let next = bytes[start + 1];
        if (cur == 0x00 && (next & 0x80) == 0) || (cur == 0xFF && (next & 0x80) != 0) {
            start += 1;
        } else {
            break;
        }
    }
    ebml_elem(id, &bytes[start..], out)
}

fn ebml_elem_len(id_len: usize, payload_len: usize) -> Result<usize> {
    let mut sz = Vec::with_capacity(8);
    ebml_vint_size(payload_len as u64, &mut sz)?;
    id_len
        .checked_add(sz.len())
        .and_then(|v| v.checked_add(payload_len))
        .ok_or(Vp9Error::InvalidParameter("EBML element length overflow"))
}

fn build_seek_head(info_pos: u64, tracks_pos: u64, cues_pos: Option<u64>) -> Result<Vec<u8>> {
    let mut body = Vec::with_capacity(72);
    let push_entry = |id: &[u8; 4], pos: u64, out: &mut Vec<u8>| -> Result<()> {
        let mut seek = Vec::with_capacity(20);
        ebml_elem(&[0x53, 0xAB], id, &mut seek)?; // SeekID
        ebml_uint_fixed(&[0x53, 0xAC], pos, &mut seek)?; // SeekPosition (fixed 8 bytes)
        ebml_elem(&[0x4D, 0xBB], &seek, out) // Seek
    };
    push_entry(&[0x15, 0x49, 0xA9, 0x66], info_pos, &mut body)?;
    push_entry(&[0x16, 0x54, 0xAE, 0x6B], tracks_pos, &mut body)?;
    if let Some(cp) = cues_pos {
        push_entry(&[0x1C, 0x53, 0xBB, 0x6B], cp, &mut body)?;
    }
    let mut elem = Vec::with_capacity(body.len() + 8);
    ebml_elem(&[0x11, 0x4D, 0x9B, 0x74], &body, &mut elem)?;
    Ok(elem)
}

fn ebml_float64(id: &[u8], val: f64, out: &mut Vec<u8>) -> Result<()> {
    ebml_elem(id, &val.to_be_bytes(), out)
}

fn ebml_str(id: &[u8], val: &str, out: &mut Vec<u8>) -> Result<()> {
    ebml_elem(id, val.as_bytes(), out)
}

fn write_block_header(track_num: u8, rel_ts: i16, flags: u8, out: &mut Vec<u8>) {
    out.push(0x80 | track_num);
    out.extend_from_slice(&rel_ts.to_be_bytes());
    out.push(flags);
}

/// Muxes encoded VP9 packets into a single-track WebM container, returning the bytes.
///
/// For large or long-running encodes, prefer [`mux_webm_vp9_into`] to stream one
/// cluster at a time without holding multiple copies of the entire container in RAM.
pub fn mux_webm_vp9(
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    has_alpha: bool,
    frames: &[WebmFrame],
) -> Result<Vec<u8>> {
    let mut cursor = std::io::Cursor::new(Vec::new());
    mux_webm_vp9_into(
        width,
        height,
        fps_num,
        fps_den,
        has_alpha,
        frames,
        &mut cursor,
    )?;
    Ok(cursor.into_inner())
}

/// Encodes a fixed 8-byte EBML VINT size (`0..=(2^56 - 2)`) suitable for in-place patching.
#[inline]
fn encode_fixed_vint8(val: u64) -> Result<[u8; 8]> {
    if val >= (1u64 << 56) - 1 {
        return Err(Vp9Error::PayloadTooLarge {
            size: usize::MAX,
            max: usize::MAX,
        });
    }
    let v = val | (1u64 << 56);
    Ok(v.to_be_bytes())
}

/// Streams a single-track WebM container directly into `writer` one cluster at a time,
/// then seeks back to patch the exact Segment size and `SeekHead` offsets.
///
/// Avoids duplicating `clusters_buf`, `seg_body`, and the final container `Vec<u8>` in RAM.
pub fn mux_webm_vp9_into<W: std::io::Write + std::io::Seek>(
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    has_alpha: bool,
    frames: &[WebmFrame],
    writer: &mut W,
) -> Result<()> {
    use std::io::SeekFrom;
    let map_io = |_| Vp9Error::InvalidParameter("webm writer I/O error");

    if width == 0 || height == 0 || width > MAX_FRAME_DIMENSION || height > MAX_FRAME_DIMENSION {
        return Err(Vp9Error::InvalidDimensions { width, height });
    }
    if fps_num == 0 || fps_den == 0 {
        return Err(Vp9Error::InvalidParameter("fps_num/fps_den must be > 0"));
    }
    if frames.is_empty() {
        return Err(Vp9Error::InvalidParameter(
            "mux_webm_vp9 requires at least one frame",
        ));
    }

    // EBML Header (0x1A45DFA3)
    let mut ebml_body = Vec::with_capacity(32);
    ebml_uint(&[0x42, 0x86], 1, &mut ebml_body)?; // EBMLVersion
    ebml_uint(&[0x42, 0xF7], 1, &mut ebml_body)?; // EBMLReadVersion
    ebml_uint(&[0x42, 0xF2], 4, &mut ebml_body)?; // EBMLMaxIDLength
    ebml_uint(&[0x42, 0xF3], 8, &mut ebml_body)?; // EBMLMaxSizeLength
    ebml_str(&[0x42, 0x82], "webm", &mut ebml_body)?; // DocType
    ebml_uint(&[0x42, 0x87], 4, &mut ebml_body)?; // DocTypeVersion
    ebml_uint(&[0x42, 0x85], 2, &mut ebml_body)?; // DocTypeReadVersion

    let mut ebml_elem_buf = Vec::with_capacity(ebml_body.len() + 8);
    ebml_elem(&[0x1A, 0x45, 0xDF, 0xA3], &ebml_body, &mut ebml_elem_buf)?;
    writer.write_all(&ebml_elem_buf).map_err(map_io)?;

    // Segment (0x18538067) with fixed 8-byte VINT size placeholder patched at the end.
    writer
        .write_all(&[0x18, 0x53, 0x80, 0x67])
        .map_err(map_io)?;
    let seg_size_file_pos = writer.stream_position().map_err(map_io)?;
    writer.write_all(&encode_fixed_vint8(0)?).map_err(map_io)?;
    let seg_data_start = writer.stream_position().map_err(map_io)?;

    // Duration in milliseconds (TimecodeScale = 1_000_000 ns = 1 ms).
    let frame_dur_ms = (fps_den as f64 * 1000.0) / fps_num as f64;
    let duration_ms = match frames.last() {
        Some(last) => {
            let tail_dur = if frames.len() >= 2 {
                let prev = &frames[frames.len() - 2];
                if last.timestamp_ms > prev.timestamp_ms {
                    (last.timestamp_ms - prev.timestamp_ms) as f64
                } else {
                    frame_dur_ms
                }
            } else {
                frame_dur_ms
            };
            last.timestamp_ms as f64 + tail_dur
        }
        None => 0.0,
    };

    // Info (0x1549A966)
    let mut info_body = Vec::with_capacity(48);
    ebml_uint(&[0x2A, 0xD7, 0xB1], 1_000_000, &mut info_body)?; // TimecodeScale
    ebml_str(&[0x4D, 0x80], "vp9rs", &mut info_body)?; // MuxingApp
    ebml_str(&[0x57, 0x41], "vp9rs", &mut info_body)?; // WritingApp
    ebml_float64(&[0x44, 0x89], duration_ms, &mut info_body)?; // Duration

    // Colour (0x55B0): matches rgba_to_yuva420 BT.601 studio range conversion.
    let mut colour_body = Vec::with_capacity(24);
    ebml_uint(&[0x55, 0xB1], 6, &mut colour_body)?; // MatrixCoefficients = SMPTE 170M / BT.601
    ebml_uint(&[0x55, 0xB9], 1, &mut colour_body)?; // Range = Broadcast/limited (16..235)
    ebml_uint(&[0x55, 0xBA], 6, &mut colour_body)?; // TransferCharacteristics = SMPTE 170M
    ebml_uint(&[0x55, 0xBB], 6, &mut colour_body)?; // Primaries = SMPTE 170M

    // Video (0xE0)
    let mut video_body = Vec::with_capacity(64);
    ebml_uint(&[0xB0], u64::from(width), &mut video_body)?; // PixelWidth
    ebml_uint(&[0xBA], u64::from(height), &mut video_body)?; // PixelHeight
    if has_alpha {
        ebml_uint(&[0x53, 0xC0], 1, &mut video_body)?; // AlphaMode = 1
    }
    ebml_elem(&[0x55, 0xB0], &colour_body, &mut video_body)?; // Colour

    // TrackEntry (0xAE)
    let mut track_body = Vec::with_capacity(96);
    ebml_uint(&[0xD7], 1, &mut track_body)?; // TrackNumber
    ebml_uint(&[0x73, 0xC5], 1, &mut track_body)?; // TrackUID
    ebml_uint(&[0x9C], 0, &mut track_body)?; // FlagLacing = 0
    ebml_uint(&[0x83], 1, &mut track_body)?; // TrackType = video
    ebml_str(&[0x86], "V_VP9", &mut track_body)?; // CodecID
    ebml_elem(&[0xE0], &video_body, &mut track_body)?;

    let mut tracks_body = Vec::with_capacity(track_body.len() + 8);
    ebml_elem(&[0xAE], &track_body, &mut tracks_body)?;

    let seek_head_placeholder = build_seek_head(0, 0, Some(0))?;
    let seek_head_len = seek_head_placeholder.len();
    let info_elem_len = ebml_elem_len(4, info_body.len())?;
    let tracks_elem_len = ebml_elem_len(4, tracks_body.len())?;
    let info_pos = seek_head_len as u64;
    let tracks_pos = info_pos + info_elem_len as u64;

    // Write fixed-size SeekHead placeholder, Info, and Tracks.
    writer.write_all(&seek_head_placeholder).map_err(map_io)?;
    let mut hdr_buf = Vec::with_capacity(info_elem_len + tracks_elem_len);
    ebml_elem(&[0x15, 0x49, 0xA9, 0x66], &info_body, &mut hdr_buf)?;
    ebml_elem(&[0x16, 0x54, 0xAE, 0x6B], &tracks_body, &mut hdr_buf)?;
    writer.write_all(&hdr_buf).map_err(map_io)?;

    // Stream one Cluster at a time directly to `writer`.
    let mut cues_points: Vec<(u64, u64)> = Vec::new();
    let mut cluster_ts: u64 = 0;
    let mut cluster_body: Vec<u8> = Vec::new();
    let mut cluster_elem: Vec<u8> = Vec::new();
    let mut prev_ts: Option<u64> = None;

    let flush_cluster = |w: &mut W, body: &mut Vec<u8>, elem: &mut Vec<u8>| -> Result<()> {
        if !body.is_empty() {
            elem.clear();
            ebml_elem(&[0x1F, 0x43, 0xB6, 0x75], body, elem)?;
            w.write_all(elem).map_err(map_io)?;
            body.clear();
        }
        Ok(())
    };

    for (i, frame) in frames.iter().enumerate() {
        let start_new = i == 0
            || frame.is_keyframe
            || frame.timestamp_ms < cluster_ts
            || frame.timestamp_ms.saturating_sub(cluster_ts) > 30_000;
        if start_new {
            flush_cluster(writer, &mut cluster_body, &mut cluster_elem)?;
            cluster_ts = frame.timestamp_ms;
            if i == 0 || frame.is_keyframe {
                let cluster_pos = writer.stream_position().map_err(map_io)? - seg_data_start;
                cues_points.push((cluster_ts, cluster_pos));
            }
            ebml_uint(&[0xE7], cluster_ts, &mut cluster_body)?; // Timestamp
        }

        let rel_ts = (i128::from(frame.timestamp_ms) - i128::from(cluster_ts))
            .clamp(i128::from(i16::MIN), i128::from(i16::MAX)) as i16;

        if let Some(alpha_pkt) = &frame.alpha {
            let mut block_payload = Vec::with_capacity(4 + frame.color.len());
            write_block_header(1, rel_ts, 0x00, &mut block_payload);
            block_payload.extend_from_slice(&frame.color);

            let mut block_more = Vec::with_capacity(16 + alpha_pkt.len());
            ebml_uint(&[0xEE], WEBM_ALPHA_BLOCK_ADD_ID, &mut block_more)?; // BlockAddID = 1
            ebml_elem(&[0xA5], alpha_pkt, &mut block_more)?; // BlockAdditional

            let mut block_additions = Vec::with_capacity(block_more.len() + 8);
            ebml_elem(&[0xA6], &block_more, &mut block_additions)?; // BlockMore

            let mut bg = Vec::with_capacity(block_payload.len() + block_additions.len() + 24);
            ebml_elem(&[0xA1], &block_payload, &mut bg)?; // Block
            if !frame.is_keyframe {
                let delta = match prev_ts {
                    Some(pt) => pt as i64 - frame.timestamp_ms as i64,
                    None => -(frame_dur_ms.round() as i64).max(1),
                };
                ebml_sint(&[0xFB], delta, &mut bg)?; // ReferenceBlock
            }
            ebml_elem(&[0x75, 0xA1], &block_additions, &mut bg)?; // BlockAdditions
            ebml_elem(&[0xA0], &bg, &mut cluster_body)?; // BlockGroup
        } else {
            let flags = if frame.is_keyframe { 0x80 } else { 0x00 };
            let mut sb = Vec::with_capacity(4 + frame.color.len());
            write_block_header(1, rel_ts, flags, &mut sb);
            sb.extend_from_slice(&frame.color);
            ebml_elem(&[0xA3], &sb, &mut cluster_body)?;
        }
        prev_ts = Some(frame.timestamp_ms);
    }
    flush_cluster(writer, &mut cluster_body, &mut cluster_elem)?;

    // Cues (0x1C53BB6B) seek index
    let cues_pos = if !cues_points.is_empty() {
        let pos = writer.stream_position().map_err(map_io)? - seg_data_start;
        let mut cues_body = Vec::with_capacity(cues_points.len() * 24);
        for (cue_ts, cluster_pos) in &cues_points {
            let mut cue_track_pos = Vec::with_capacity(16);
            ebml_uint(&[0xF7], 1, &mut cue_track_pos)?; // CueTrack = 1
            ebml_uint(&[0xF1], *cluster_pos, &mut cue_track_pos)?; // CueClusterPosition

            let mut cue_point = Vec::with_capacity(24);
            ebml_uint(&[0xB3], *cue_ts, &mut cue_point)?; // CueTime
            ebml_elem(&[0xB7], &cue_track_pos, &mut cue_point)?; // CueTrackPositions
            ebml_elem(&[0xBB], &cue_point, &mut cues_body)?; // CuePoint
        }
        let mut cues_elem = Vec::with_capacity(cues_body.len() + 12);
        ebml_elem(&[0x1C, 0x53, 0xBB, 0x6B], &cues_body, &mut cues_elem)?;
        writer.write_all(&cues_elem).map_err(map_io)?;
        Some(pos)
    } else {
        None
    };

    let seg_end = writer.stream_position().map_err(map_io)?;
    let seg_payload_len = seg_end - seg_data_start;
    let seek_head = build_seek_head(info_pos, tracks_pos, cues_pos)?;
    debug_assert_eq!(seek_head.len(), seek_head_len);

    // Patch Segment size (fixed 8-byte VINT) and SeekHead in place, then seek back to end.
    writer
        .seek(SeekFrom::Start(seg_size_file_pos))
        .map_err(map_io)?;
    writer
        .write_all(&encode_fixed_vint8(seg_payload_len)?)
        .map_err(map_io)?;
    writer
        .seek(SeekFrom::Start(seg_data_start))
        .map_err(map_io)?;
    writer.write_all(&seek_head).map_err(map_io)?;
    writer.seek(SeekFrom::Start(seg_end)).map_err(map_io)?;
    Ok(())
}

/// Summary extracted by [`inspect_webm_summary`].
#[derive(Debug, Clone, PartialEq)]
pub struct WebmSummary {
    pub width: u32,
    pub height: u32,
    pub codec_id: String,
    pub alpha_mode: bool,
    pub has_colour: bool,
    pub matrix_coefficients: Option<u64>,
    pub color_range: Option<u64>,
    pub has_seek_head: bool,
    pub has_cues: bool,
    pub duration_ms: f64,
    pub clusters: usize,
    pub blocks: usize,
    pub simple_blocks: usize,
    pub block_groups: usize,
    pub alpha_blocks: usize,
    pub keyframes: usize,
    pub reference_blocks: usize,
}

const MAX_WEBM_INSPECT_DEPTH: u32 = 32;

fn read_ebml_id_bounded(data: &[u8], pos: usize, end: usize) -> Result<(u32, usize)> {
    let first = *data
        .get(pos)
        .filter(|_| pos < end)
        .ok_or(Vp9Error::Truncated {
            needed: pos + 1,
            available: end,
        })?;
    let len = first.leading_zeros() as usize + 1;
    if len == 0 || len > 4 {
        return Err(Vp9Error::InvalidParameter("invalid EBML element ID"));
    }
    let next = pos
        .checked_add(len)
        .filter(|&n| n <= end)
        .ok_or(Vp9Error::Truncated {
            needed: pos.saturating_add(len),
            available: end,
        })?;
    let mut id = 0u32;
    for b in &data[pos..next] {
        id = (id << 8) | u32::from(*b);
    }
    Ok((id, next))
}

fn read_ebml_size_bounded(data: &[u8], pos: usize, end: usize) -> Result<(Option<usize>, usize)> {
    let first = *data
        .get(pos)
        .filter(|_| pos < end)
        .ok_or(Vp9Error::Truncated {
            needed: pos + 1,
            available: end,
        })?;
    let len = first.leading_zeros() as usize + 1;
    if len == 0 || len > 8 {
        return Err(Vp9Error::InvalidParameter("invalid EBML size VINT"));
    }
    let next = pos
        .checked_add(len)
        .filter(|&n| n <= end)
        .ok_or(Vp9Error::Truncated {
            needed: pos.saturating_add(len),
            available: end,
        })?;
    let mask = if len == 8 {
        0u8
    } else {
        (1u8 << (8 - len)) - 1
    };
    let mut val = u64::from(first & mask);
    let mut all_ones = (first & mask) == mask;
    for &b in &data[pos + 1..next] {
        val = (val << 8) | u64::from(b);
        if b != 0xFF {
            all_ones = false;
        }
    }
    if all_ones {
        return Ok((None, next));
    }
    let size = usize::try_from(val)
        .map_err(|_| Vp9Error::InvalidParameter("EBML element size overflow"))?;
    Ok((Some(size), next))
}

fn read_ebml_uint(payload: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in payload.iter().take(8) {
        v = (v << 8) | u64::from(b);
    }
    v
}

fn read_ebml_float(payload: &[u8]) -> f64 {
    match payload.len() {
        4 => f64::from(f32::from_be_bytes([
            payload[0], payload[1], payload[2], payload[3],
        ])),
        8 => f64::from_be_bytes([
            payload[0], payload[1], payload[2], payload[3], payload[4], payload[5], payload[6],
            payload[7],
        ]),
        _ => 0.0,
    }
}

fn walk_webm_element(
    data: &[u8],
    start: usize,
    end: usize,
    depth: u32,
    out: &mut WebmSummary,
) -> Result<()> {
    if depth > MAX_WEBM_INSPECT_DEPTH {
        return Err(Vp9Error::Unsupported("WebM nesting depth exceeds limit"));
    }
    let mut pos = start;
    while pos < end {
        let (id, after_id) = read_ebml_id_bounded(data, pos, end)?;
        let (size_opt, payload_start) = read_ebml_size_bounded(data, after_id, end)?;
        let payload_end =
            match size_opt {
                Some(sz) => payload_start.checked_add(sz).filter(|&e| e <= end).ok_or(
                    Vp9Error::Truncated {
                        needed: payload_start.saturating_add(sz),
                        available: end,
                    },
                )?,
                None => end,
            };
        let payload = &data[payload_start..payload_end];
        match id {
            0x1853_8067 | 0x1549_A966 | 0x1654_AE6B | 0xAE | 0xE0 => {
                walk_webm_element(data, payload_start, payload_end, depth + 1, out)?;
            }
            0x55B0 => {
                out.has_colour = true;
                walk_webm_element(data, payload_start, payload_end, depth + 1, out)?;
            }
            0x114D_9B74 => out.has_seek_head = true,
            0x1C53_BB6B => out.has_cues = true,
            0xB0 => out.width = read_ebml_uint(payload) as u32,
            0xBA => out.height = read_ebml_uint(payload) as u32,
            0x86 => out.codec_id = String::from_utf8_lossy(payload).into_owned(),
            0x53C0 => out.alpha_mode = read_ebml_uint(payload) != 0,
            0x55B1 => out.matrix_coefficients = Some(read_ebml_uint(payload)),
            0x55B9 => out.color_range = Some(read_ebml_uint(payload)),
            0x4489 => out.duration_ms = read_ebml_float(payload),
            0x1F43_B675 => {
                out.clusters += 1;
                walk_webm_element(data, payload_start, payload_end, depth + 1, out)?;
            }
            0xA3 => {
                out.blocks += 1;
                out.simple_blocks += 1;
                if let Ok((_, after_track)) = read_ebml_size_bounded(payload, 0, payload.len()) {
                    if let Some(&flags) = payload.get(after_track + 2) {
                        if (flags & 0x80) != 0 {
                            out.keyframes += 1;
                        }
                    }
                }
            }
            0xA0 => {
                out.blocks += 1;
                out.block_groups += 1;
                let mut has_ref = false;
                let mut has_alpha_add = false;
                let mut bpos = payload_start;
                while bpos < payload_end {
                    let (bid, ba) = read_ebml_id_bounded(data, bpos, payload_end)?;
                    let (bsz, bps) = read_ebml_size_bounded(data, ba, payload_end)?;
                    let bpe = match bsz {
                        Some(sz) => bps.checked_add(sz).filter(|&e| e <= payload_end).ok_or(
                            Vp9Error::Truncated {
                                needed: bps.saturating_add(sz),
                                available: payload_end,
                            },
                        )?,
                        None => payload_end,
                    };
                    if bid == 0xFB {
                        has_ref = true;
                        out.reference_blocks += 1;
                    } else if bid == 0x75A1 {
                        let mut apos = bps;
                        while apos < bpe {
                            let (aid, aa) = read_ebml_id_bounded(data, apos, bpe)?;
                            let (asz, aps) = read_ebml_size_bounded(data, aa, bpe)?;
                            let ape = asz.map_or(bpe, |sz| aps.saturating_add(sz).min(bpe));
                            if aid == 0xA6 {
                                let mut mpos = aps;
                                let mut add_id = 1u64;
                                let mut has_data = false;
                                while mpos < ape {
                                    let (mid, ma) = read_ebml_id_bounded(data, mpos, ape)?;
                                    let (msz, mps) = read_ebml_size_bounded(data, ma, ape)?;
                                    let mpe = msz.map_or(ape, |sz| mps.saturating_add(sz).min(ape));
                                    if mid == 0xEE {
                                        add_id = read_ebml_uint(&data[mps..mpe]);
                                    } else if mid == 0xA5 {
                                        has_data = true;
                                    }
                                    mpos = mpe;
                                }
                                if add_id == WEBM_ALPHA_BLOCK_ADD_ID && has_data {
                                    has_alpha_add = true;
                                }
                            }
                            apos = ape;
                        }
                    }
                    bpos = bpe;
                }
                if !has_ref {
                    out.keyframes += 1;
                }
                if has_alpha_add {
                    out.alpha_blocks += 1;
                }
            }
            _ => {}
        }
        pos = payload_end;
    }
    Ok(())
}

/// Parses lightweight track, colour, seek-table, and block metadata from a WebM buffer.
pub fn inspect_webm_summary(data: &[u8]) -> Result<WebmSummary> {
    if data.len() < 4 || data[0..4] != [0x1A, 0x45, 0xDF, 0xA3] {
        return Err(Vp9Error::InvalidParameter("missing EBML header signature"));
    }
    let mut summary = WebmSummary {
        width: 0,
        height: 0,
        codec_id: String::new(),
        alpha_mode: false,
        has_colour: false,
        matrix_coefficients: None,
        color_range: None,
        has_seek_head: false,
        has_cues: false,
        duration_ms: 0.0,
        clusters: 0,
        blocks: 0,
        simple_blocks: 0,
        block_groups: 0,
        alpha_blocks: 0,
        keyframes: 0,
        reference_blocks: 0,
    };
    walk_webm_element(data, 0, data.len(), 0, &mut summary)?;
    Ok(summary)
}

/// Stateful RGBA -> WebM (VP9 Profile 0 + optional Alpha) encoder.
///
/// Designed to work identically in native Rust and `wasm32-unknown-unknown`
/// with zero external dependencies.
pub struct WebmAlphaEncoder {
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    q_idx: u8,
    has_alpha: bool,
    gop_size: u32,
    rc: Option<RateController>,
    frame_index: u32,
    prev_color: Option<Yuv420Buf>,
    prev_alpha: Option<Yuv420Buf>,
    frames: Vec<WebmFrame>,
}

impl WebmAlphaEncoder {
    /// Creates a new encoder. `q_idx == 0` encodes lossless VP9; `1..=255` encodes lossy.
    pub fn new(
        width: u32,
        height: u32,
        fps_num: u32,
        fps_den: u32,
        q_idx: u8,
        has_alpha: bool,
    ) -> Result<Self> {
        if width == 0 || height == 0 || width > MAX_FRAME_DIMENSION || height > MAX_FRAME_DIMENSION
        {
            return Err(Vp9Error::InvalidDimensions { width, height });
        }
        if width > MAX_SINGLE_TILE_WIDTH {
            return Err(Vp9Error::Unsupported(
                "width > 4096 requires multiple tile columns",
            ));
        }
        if fps_num == 0 || fps_den == 0 {
            return Err(Vp9Error::InvalidParameter("fps_num/fps_den must be > 0"));
        }
        Ok(Self {
            width,
            height,
            fps_num,
            fps_den,
            q_idx,
            has_alpha,
            gop_size: 60,
            rc: None,
            frame_index: 0,
            prev_color: None,
            prev_alpha: None,
            frames: Vec::new(),
        })
    }

    /// Sets the keyframe interval in frames (minimum 1).
    pub fn set_gop_size(&mut self, gop_size: u32) {
        self.gop_size = gop_size.max(1);
    }

    /// Enables a rate control mode (`FixedQ`, `Crf`, or `TargetBitrate` CBR/VBR),
    /// overriding the static `q_idx` passed to [`Self::new`].
    pub fn set_rate_control(&mut self, mode: RateControlMode) {
        self.rc = Some(RateController::new(mode));
    }

    /// Returns cumulative rate-control statistics when rate control is enabled.
    pub fn rc_stats(&self) -> Option<RateControlStats> {
        self.rc.as_ref().map(RateController::stats)
    }

    /// Encodes a single packed RGBA frame (`width * height * 4` bytes).
    pub fn push_rgba(&mut self, rgba: &[u8], force_key: bool) -> Result<()> {
        let (color_buf, alpha_buf) = rgba_to_yuva420(rgba, self.width, self.height)?;
        let is_key = force_key
            || self.prev_color.is_none()
            || self.frame_index.is_multiple_of(self.gop_size);

        let q_for_frame = match self.rc.as_ref() {
            Some(rc) => rc.next_q(is_key, self.width, self.height),
            None => self.q_idx,
        };

        let (color_pkt, color_rec) = if q_for_frame == 0 {
            let pkt = if is_key {
                encode_intra_keyframe(&color_buf.as_frame())?
            } else {
                let prev = self.prev_color.as_ref().expect("prev_color checked");
                encode_inter_frame(&color_buf.as_frame(), &prev.as_frame())?
            };
            (pkt, color_buf)
        } else {
            let cfg = LossyConfig::new(q_for_frame);
            if is_key {
                encode_intra_keyframe_lossy_cfg(&color_buf.as_frame(), cfg)?
            } else {
                let prev = self.prev_color.as_ref().expect("prev_color checked");
                encode_inter_frame_lossy_cfg(&color_buf.as_frame(), &prev.as_frame(), cfg)?
            }
        };
        self.prev_color = Some(color_rec);

        let alpha_pkt = if self.has_alpha {
            let (pkt, rec) = if q_for_frame == 0 {
                let pkt = if is_key {
                    encode_intra_keyframe(&alpha_buf.as_frame())?
                } else {
                    let prev = self.prev_alpha.as_ref().expect("prev_alpha checked");
                    encode_inter_frame(&alpha_buf.as_frame(), &prev.as_frame())?
                };
                (pkt, alpha_buf)
            } else {
                let cfg = LossyConfig::new(q_for_frame);
                if is_key {
                    encode_intra_keyframe_lossy_cfg(&alpha_buf.as_frame(), cfg)?
                } else {
                    let prev = self.prev_alpha.as_ref().expect("prev_alpha checked");
                    encode_inter_frame_lossy_cfg(&alpha_buf.as_frame(), &prev.as_frame(), cfg)?
                }
            };
            self.prev_alpha = Some(rec);
            Some(pkt)
        } else {
            None
        };

        if let Some(rc) = self.rc.as_mut() {
            let total_bytes = color_pkt.len() + alpha_pkt.as_ref().map_or(0, Vec::len);
            rc.update(is_key, total_bytes);
        }

        let timestamp_ms = ((u128::from(self.frame_index) * u128::from(self.fps_den) * 1000)
            / u128::from(self.fps_num)) as u64;
        self.frames.push(WebmFrame {
            timestamp_ms,
            is_keyframe: is_key,
            color: color_pkt,
            alpha: alpha_pkt,
        });
        self.frame_index += 1;
        Ok(())
    }

    /// Returns the number of encoded frames buffered so far.
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Finalizes and returns the complete WebM container bytes.
    pub fn finish(self) -> Result<Vec<u8>> {
        mux_webm_vp9(
            self.width,
            self.height,
            self.fps_num,
            self.fps_den,
            self.has_alpha,
            &self.frames,
        )
    }

    /// Streams the finalized WebM container directly into `writer` one cluster at a time.
    pub fn finish_into<W: std::io::Write + std::io::Seek>(self, writer: &mut W) -> Result<()> {
        mux_webm_vp9_into(
            self.width,
            self.height,
            self.fps_num,
            self.fps_den,
            self.has_alpha,
            &self.frames,
            writer,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn make_rgba_frame(w: u32, h: u32, shift: u32) -> Vec<u8> {
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for r in 0..h {
            for c in 0..w {
                let i = ((r * w + c) * 4) as usize;
                let in_rect = c >= 16 + shift && c < 48 + shift && (16..48).contains(&r);
                if in_rect {
                    rgba[i] = 240;
                    rgba[i + 1] = 80;
                    rgba[i + 2] = 40;
                    rgba[i + 3] = 255;
                } else if r >= h / 2 && c >= w / 2 {
                    rgba[i] = 30;
                    rgba[i + 1] = 180;
                    rgba[i + 2] = 220;
                    rgba[i + 3] = 128;
                } else {
                    rgba[i] = 0;
                    rgba[i + 1] = 0;
                    rgba[i + 2] = 0;
                    rgba[i + 3] = 0;
                }
            }
        }
        rgba
    }

    #[test]
    fn encode_webm_vp9_alpha_decodes_in_libvpx_and_ffmpeg() {
        let (w, h) = (64u32, 64u32);
        for q_idx in [0u8, 64u8] {
            let mut enc = WebmAlphaEncoder::new(w, h, 30, 1, q_idx, true).unwrap();
            enc.set_gop_size(3);
            for f in 0..6u32 {
                let rgba = make_rgba_frame(w, h, f * 2);
                enc.push_rgba(&rgba, false).unwrap();
            }
            let webm = enc.finish().unwrap();
            let summary = inspect_webm_summary(&webm).unwrap();
            assert_eq!(summary.width, w);
            assert_eq!(summary.height, h);
            assert_eq!(summary.codec_id, "V_VP9");
            assert!(summary.alpha_mode);
            assert!(summary.has_colour);
            assert_eq!(summary.matrix_coefficients, Some(6));
            assert_eq!(summary.color_range, Some(1));
            assert!(summary.has_seek_head);
            assert!(summary.has_cues);
            assert_eq!(summary.clusters, 2);
            assert_eq!(summary.blocks, 6);
            assert_eq!(summary.alpha_blocks, 6);
            assert_eq!(summary.keyframes, 2);
            assert_eq!(summary.reference_blocks, 4);

            let webm_path = format!("/tmp/vp9rs_alpha_q{q_idx}.webm");
            let yuv_path = format!("/tmp/vp9rs_alpha_q{q_idx}.yuv");
            std::fs::write(&webm_path, &webm).unwrap();

            let probe = Command::new("ffprobe")
                .args([
                    "-v",
                    "warning",
                    "-show_entries",
                    "stream=codec_name,width,height,color_range,color_space,color_transfer,color_primaries:stream_tags=alpha_mode",
                    "-of",
                    "default=nw=1",
                    &webm_path,
                ])
                .output()
                .expect("ffprobe");
            assert!(probe.status.success(), "ffprobe failed q={q_idx}");
            let probe_out = String::from_utf8_lossy(&probe.stdout);
            let probe_err = String::from_utf8_lossy(&probe.stderr);
            assert!(
                probe_err.trim().is_empty(),
                "ffprobe warnings q={q_idx}: {probe_err}"
            );
            assert!(
                probe_out.contains("codec_name=vp9"),
                "missing vp9 codec q={q_idx}: {probe_out}"
            );
            assert!(
                probe_out.contains("alpha_mode=1"),
                "missing alpha_mode=1 q={q_idx}: {probe_out}"
            );
            assert!(
                probe_out.contains("color_range=tv"),
                "missing color_range=tv q={q_idx}: {probe_out}"
            );
            assert!(
                probe_out.contains("color_space=smpte170m")
                    || probe_out.contains("color_space=bt470bg"),
                "missing BT.601 color_space q={q_idx}: {probe_out}"
            );
            assert!(
                probe_out.contains("color_transfer=smpte170m"),
                "missing color_transfer=smpte170m q={q_idx}: {probe_out}"
            );
            assert!(
                probe_out.contains("color_primaries=smpte170m"),
                "missing color_primaries=smpte170m q={q_idx}: {probe_out}"
            );

            // Confirm packet keyframe flags match GOP=3 (1,0,0,1,0,0).
            let pkt_probe = Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-show_entries",
                    "packet=flags",
                    "-of",
                    "csv=p=0",
                    &webm_path,
                ])
                .output()
                .expect("ffprobe packets");
            let flags: Vec<bool> = String::from_utf8_lossy(&pkt_probe.stdout)
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| l.trim().starts_with('K'))
                .collect();
            assert_eq!(
                flags,
                vec![true, false, false, true, false, false],
                "unexpected packet keyframe flags q={q_idx}"
            );

            // Confirm seeking to second keyframe cluster via Cues/SeekHead works.
            let seek_dec = Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-ss",
                    "0.1",
                    "-c:v",
                    "libvpx-vp9",
                    "-i",
                    &webm_path,
                    "-f",
                    "null",
                    "-",
                ])
                .output()
                .expect("ffmpeg seek");
            assert!(
                seek_dec.status.success(),
                "ffmpeg seek failed q={q_idx}: {}",
                String::from_utf8_lossy(&seek_dec.stderr)
            );

            let dec = Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-y",
                    "-c:v",
                    "libvpx-vp9",
                    "-i",
                    &webm_path,
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "yuva420p",
                    &yuv_path,
                ])
                .output()
                .expect("ffmpeg libvpx-vp9");
            assert!(
                dec.status.success(),
                "ffmpeg libvpx-vp9 decode failed q={q_idx}: {}",
                String::from_utf8_lossy(&dec.stderr)
            );
            let raw = std::fs::read(&yuv_path).unwrap();
            let _ = std::fs::remove_file(&webm_path);
            let _ = std::fs::remove_file(&yuv_path);

            let y_len = (w * h) as usize;
            let uv_len = y_len / 4;
            let frame_len = y_len + uv_len * 2 + y_len;
            assert_eq!(raw.len(), frame_len * 6, "frame count mismatch q={q_idx}");

            // Verify alpha plane of frame 0 (opaque=255, semi=128, transparent=0).
            let alpha0 = &raw[y_len + uv_len * 2..frame_len];
            let a_transparent = alpha0[0];
            let a_opaque = alpha0[20 * w as usize + 20];
            let a_semi = alpha0[50 * w as usize + 50];
            if q_idx == 0 {
                assert_eq!(a_transparent, 0, "lossless alpha transparent");
                assert_eq!(a_opaque, 255, "lossless alpha opaque");
                assert_eq!(a_semi, 128, "lossless alpha semi");
            } else {
                assert!(
                    a_transparent <= 6,
                    "lossy alpha transparent={a_transparent}"
                );
                assert!(a_opaque >= 249, "lossy alpha opaque={a_opaque}");
                assert!(
                    (i16::from(a_semi) - 128).abs() <= 6,
                    "lossy alpha semi={a_semi}"
                );
            }
        }
    }

    #[test]
    fn mux_webm_splits_cluster_on_backward_ts_uses_last_delta_and_rejects_vint_overflow() {
        let frames = vec![
            WebmFrame {
                timestamp_ms: 50,
                is_keyframe: true,
                color: vec![0x82, 0x49, 0x83, 0x42],
                alpha: None,
            },
            WebmFrame {
                timestamp_ms: 10, // backward jump relative to cluster_ts=50
                is_keyframe: false,
                color: vec![0x80, 0x00, 0x00, 0x00],
                alpha: None,
            },
            WebmFrame {
                timestamp_ms: 80,
                is_keyframe: false,
                color: vec![0x80, 0x00, 0x00, 0x00],
                alpha: None,
            },
        ];
        let webm = mux_webm_vp9(64, 64, 30, 1, false, &frames).unwrap();
        let summary = inspect_webm_summary(&webm).unwrap();
        assert_eq!(
            summary.clusters, 2,
            "backward timestamp must start a new cluster"
        );
        assert_eq!(summary.keyframes, 1);
        // Last delta is 80 - 10 = 70 ms -> duration = 80 + 70 = 150 ms.
        assert!(
            (summary.duration_ms - 150.0).abs() < 1e-6,
            "expected duration 150.0 ms, got {}",
            summary.duration_ms
        );

        let mut tmp = Vec::new();
        assert!(ebml_vint_size(MAX_EBML_VINT_SIZE, &mut tmp).is_err());
        assert!(ebml_vint_size(MAX_EBML_VINT_SIZE - 1, &mut tmp).is_ok());
        assert_eq!(tmp.len(), 8);
    }

    #[test]
    fn webm_encoder_and_rgba_enforce_dimension_limits() {
        assert!(WebmAlphaEncoder::new(4096, 64, 30, 1, 96, false).is_ok());
        assert!(matches!(
            WebmAlphaEncoder::new(4097, 64, 30, 1, 96, false),
            Err(Vp9Error::Unsupported(_))
        ));
        assert!(matches!(
            rgba_to_yuva420(&[], MAX_FRAME_DIMENSION + 1, 8),
            Err(Vp9Error::InvalidDimensions { .. })
        ));
    }

    #[test]
    fn finish_into_matches_finish_and_multibyte_simpleblock_track_vint() {
        let mut enc1 = WebmAlphaEncoder::new(64, 64, 30, 1, 96, false).unwrap();
        let mut enc2 = WebmAlphaEncoder::new(64, 64, 30, 1, 96, false).unwrap();
        let rgba = make_rgba_frame(64, 64, 0);
        enc1.push_rgba(&rgba, true).unwrap();
        enc2.push_rgba(&rgba, true).unwrap();
        let vec_out = enc1.finish().unwrap();
        let mut cursor = std::io::Cursor::new(Vec::new());
        enc2.finish_into(&mut cursor).unwrap();
        assert_eq!(vec_out, cursor.into_inner());

        // Multi-byte VINT track number (0x41 0x00 = track 256) with keyframe flag 0x80.
        let mut sb = Vec::new();
        sb.extend_from_slice(&[0x41, 0x00, 0x00, 0x00, 0x80, 0xAA]);
        let mut cluster = Vec::new();
        ebml_elem(&[0xA3], &sb, &mut cluster).unwrap();
        let mut seg = Vec::new();
        ebml_elem(&[0x1F, 0x43, 0xB6, 0x75], &cluster, &mut seg).unwrap();
        let mut doc = Vec::new();
        ebml_elem(&[0x1A, 0x45, 0xDF, 0xA3], &[], &mut doc).unwrap();
        ebml_elem(&[0x18, 0x53, 0x80, 0x67], &seg, &mut doc).unwrap();
        let summary = inspect_webm_summary(&doc).unwrap();
        assert_eq!(summary.simple_blocks, 1);
        assert_eq!(summary.keyframes, 1);
    }

    #[test]
    fn finish_into_file_multicluster_alpha_decodes_and_seeks() {
        let mut enc = WebmAlphaEncoder::new(64, 64, 30, 1, 96, true).unwrap();
        enc.set_gop_size(3);
        for i in 0..6u32 {
            let rgba = make_rgba_frame(64, 64, i * 2);
            enc.push_rgba(&rgba, false).unwrap();
        }
        let path =
            std::env::temp_dir().join(format!("vp9rs_stream_file_{}.webm", std::process::id()));
        {
            let mut f = std::fs::File::create(&path).expect("create temp webm");
            enc.finish_into(&mut f).expect("finish_into file");
        }
        let bytes = std::fs::read(&path).expect("read back webm");
        let summary = inspect_webm_summary(&bytes).expect("inspect streamed webm");
        assert_eq!(summary.clusters, 2);
        assert_eq!(summary.keyframes, 2);
        assert_eq!(summary.blocks, 6);
        assert!(summary.alpha_mode);

        let path_str = path.to_str().unwrap();
        let ff = Command::new("ffmpeg")
            .args(["-v", "error", "-i", path_str, "-f", "null", "-"])
            .output()
            .expect("ffmpeg");
        assert!(
            ff.status.success(),
            "ffmpeg failed: {}",
            String::from_utf8_lossy(&ff.stderr)
        );
        let vpx = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-c:v",
                "libvpx-vp9",
                "-i",
                path_str,
                "-f",
                "null",
                "-",
            ])
            .output()
            .expect("libvpx-vp9");
        assert!(
            vpx.status.success(),
            "libvpx-vp9 failed: {}",
            String::from_utf8_lossy(&vpx.stderr)
        );
        let seek = Command::new("ffmpeg")
            .args([
                "-v", "error", "-ss", "0.1", "-i", path_str, "-f", "null", "-",
            ])
            .output()
            .expect("ffmpeg seek");
        assert!(
            seek.status.success(),
            "ffmpeg seek failed: {}",
            String::from_utf8_lossy(&seek.stderr)
        );
        let _ = std::fs::remove_file(&path);
    }
}
