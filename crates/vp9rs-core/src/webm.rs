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
use crate::error::{Result, Vp9Error};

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
    if width == 0 || height == 0 {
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

fn ebml_vint_size(mut n: u64, out: &mut Vec<u8>) {
    // Choose the smallest EBML size encoding (1..=8 bytes) that fits `n`
    // without colliding with the all-ones unknown-size sentinel.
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
        // 8-byte EBML VINT size.
        n &= (1u64 << 56) - 1;
        out.push(0x01);
        for shift in (0..=48).rev().step_by(8) {
            out.push((n >> shift) as u8);
        }
    }
}

fn ebml_elem(id: &[u8], payload: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(id);
    ebml_vint_size(payload.len() as u64, out);
    out.extend_from_slice(payload);
}

fn ebml_uint(id: &[u8], val: u64, out: &mut Vec<u8>) {
    let bytes = val.to_be_bytes();
    let start = bytes.iter().position(|&b| b != 0).unwrap_or(7);
    ebml_elem(id, &bytes[start..], out);
}

fn ebml_float64(id: &[u8], val: f64, out: &mut Vec<u8>) {
    ebml_elem(id, &val.to_be_bytes(), out);
}

fn ebml_str(id: &[u8], val: &str, out: &mut Vec<u8>) {
    ebml_elem(id, val.as_bytes(), out);
}

fn write_block_header(track_num: u8, rel_ts: i16, flags: u8, out: &mut Vec<u8>) {
    out.push(0x80 | track_num);
    out.extend_from_slice(&rel_ts.to_be_bytes());
    out.push(flags);
}

/// Muxes encoded VP9 packets into a single-track WebM container.
///
/// When `has_alpha` is true, `AlphaMode = 1` is written in the video track entry
/// and any frame with `alpha: Some(bytes)` is muxed as a `BlockGroup` with
/// `BlockAdditions` (`BlockAddID = 1`).
pub fn mux_webm_vp9(
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    has_alpha: bool,
    frames: &[WebmFrame],
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err(Vp9Error::InvalidDimensions { width, height });
    }
    if fps_num == 0 || fps_den == 0 {
        return Err(Vp9Error::InvalidParameter("fps_num/fps_den must be > 0"));
    }

    // EBML Header (0x1A45DFA3)
    let mut ebml_body = Vec::with_capacity(32);
    ebml_uint(&[0x42, 0x86], 1, &mut ebml_body); // EBMLVersion
    ebml_uint(&[0x42, 0xF7], 1, &mut ebml_body); // EBMLReadVersion
    ebml_uint(&[0x42, 0xF2], 4, &mut ebml_body); // EBMLMaxIDLength
    ebml_uint(&[0x42, 0xF3], 8, &mut ebml_body); // EBMLMaxSizeLength
    ebml_str(&[0x42, 0x82], "webm", &mut ebml_body); // DocType
    ebml_uint(&[0x42, 0x87], 4, &mut ebml_body); // DocTypeVersion
    ebml_uint(&[0x42, 0x85], 2, &mut ebml_body); // DocTypeReadVersion

    // Duration in milliseconds (TimecodeScale = 1_000_000 ns = 1 ms)
    let frame_dur_ms = (fps_den as f64 * 1000.0) / fps_num as f64;
    let duration_ms = match frames.last() {
        Some(last) => last.timestamp_ms as f64 + frame_dur_ms,
        None => 0.0,
    };

    // Info (0x1549A966)
    let mut info_body = Vec::with_capacity(48);
    ebml_uint(&[0x2A, 0xD7, 0xB1], 1_000_000, &mut info_body); // TimecodeScale
    ebml_str(&[0x4D, 0x80], "vp9rs", &mut info_body); // MuxingApp
    ebml_str(&[0x57, 0x41], "vp9rs", &mut info_body); // WritingApp
    ebml_float64(&[0x44, 0x89], duration_ms, &mut info_body); // Duration

    // Video (0xE0)
    let mut video_body = Vec::with_capacity(32);
    ebml_uint(&[0xB0], u64::from(width), &mut video_body); // PixelWidth
    ebml_uint(&[0xBA], u64::from(height), &mut video_body); // PixelHeight
    if has_alpha {
        ebml_uint(&[0x53, 0xC0], 1, &mut video_body); // AlphaMode = 1
    }

    // TrackEntry (0xAE)
    let mut track_body = Vec::with_capacity(64);
    ebml_uint(&[0xD7], 1, &mut track_body); // TrackNumber
    ebml_uint(&[0x73, 0xC5], 1, &mut track_body); // TrackUID
    ebml_uint(&[0x9C], 0, &mut track_body); // FlagLacing = 0
    ebml_uint(&[0x83], 1, &mut track_body); // TrackType = video
    ebml_str(&[0x86], "V_VP9", &mut track_body); // CodecID
    ebml_elem(&[0xE0], &video_body, &mut track_body);

    let mut tracks_body = Vec::with_capacity(track_body.len() + 8);
    ebml_elem(&[0xAE], &track_body, &mut tracks_body);

    // Build Segment body: Info + Tracks + Clusters
    let mut seg_body =
        Vec::with_capacity(256 + frames.iter().map(|f| f.color.len()).sum::<usize>());
    ebml_elem(&[0x15, 0x49, 0xA9, 0x66], &info_body, &mut seg_body);
    ebml_elem(&[0x16, 0x54, 0xAE, 0x6B], &tracks_body, &mut seg_body);

    if !frames.is_empty() {
        let mut cluster_ts: u64 = 0;
        let mut cluster_body: Vec<u8> = Vec::new();

        let flush_cluster = |seg: &mut Vec<u8>, body: &mut Vec<u8>| {
            if !body.is_empty() {
                ebml_elem(&[0x1F, 0x43, 0xB6, 0x75], body, seg);
                body.clear();
            }
        };

        for (i, frame) in frames.iter().enumerate() {
            let start_new = i == 0
                || frame.is_keyframe
                || frame.timestamp_ms.saturating_sub(cluster_ts) > 30_000;
            if start_new {
                flush_cluster(&mut seg_body, &mut cluster_body);
                cluster_ts = frame.timestamp_ms;
                ebml_uint(&[0xE7], cluster_ts, &mut cluster_body); // Timestamp
            }

            let rel_ts = (frame.timestamp_ms as i64 - cluster_ts as i64)
                .clamp(i16::MIN as i64, i16::MAX as i64) as i16;

            if let Some(alpha_pkt) = &frame.alpha {
                // BlockGroup (0xA0) with Block (0xA1) + BlockAdditions (0x75A1).
                let mut block_payload = Vec::with_capacity(4 + frame.color.len());
                write_block_header(1, rel_ts, 0x00, &mut block_payload);
                block_payload.extend_from_slice(&frame.color);

                let mut block_more = Vec::with_capacity(16 + alpha_pkt.len());
                ebml_uint(&[0xEE], WEBM_ALPHA_BLOCK_ADD_ID, &mut block_more); // BlockAddID = 1
                ebml_elem(&[0xA5], alpha_pkt, &mut block_more); // BlockAdditional

                let mut block_additions = Vec::with_capacity(block_more.len() + 8);
                ebml_elem(&[0xA6], &block_more, &mut block_additions); // BlockMore

                let mut bg = Vec::with_capacity(block_payload.len() + block_additions.len() + 16);
                ebml_elem(&[0xA1], &block_payload, &mut bg); // Block
                ebml_elem(&[0x75, 0xA1], &block_additions, &mut bg); // BlockAdditions
                ebml_elem(&[0xA0], &bg, &mut cluster_body); // BlockGroup
            } else {
                // SimpleBlock (0xA3)
                let flags = if frame.is_keyframe { 0x80 } else { 0x00 };
                let mut sb = Vec::with_capacity(4 + frame.color.len());
                write_block_header(1, rel_ts, flags, &mut sb);
                sb.extend_from_slice(&frame.color);
                ebml_elem(&[0xA3], &sb, &mut cluster_body);
            }
        }
        flush_cluster(&mut seg_body, &mut cluster_body);
    }

    let mut out = Vec::with_capacity(ebml_body.len() + seg_body.len() + 32);
    ebml_elem(&[0x1A, 0x45, 0xDF, 0xA3], &ebml_body, &mut out);
    ebml_elem(&[0x18, 0x53, 0x80, 0x67], &seg_body, &mut out);
    Ok(out)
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
        if width == 0 || height == 0 {
            return Err(Vp9Error::InvalidDimensions { width, height });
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

    /// Encodes a single packed RGBA frame (`width * height * 4` bytes).
    pub fn push_rgba(&mut self, rgba: &[u8], force_key: bool) -> Result<()> {
        let (color_buf, alpha_buf) = rgba_to_yuva420(rgba, self.width, self.height)?;
        let is_key = force_key
            || self.prev_color.is_none()
            || self.frame_index.is_multiple_of(self.gop_size);

        let (color_pkt, color_rec) = if self.q_idx == 0 {
            let pkt = if is_key {
                encode_intra_keyframe(&color_buf.as_frame())?
            } else {
                let prev = self.prev_color.as_ref().expect("prev_color checked");
                encode_inter_frame(&color_buf.as_frame(), &prev.as_frame())?
            };
            (pkt, color_buf)
        } else {
            let cfg = LossyConfig::new(self.q_idx);
            if is_key {
                encode_intra_keyframe_lossy_cfg(&color_buf.as_frame(), cfg)?
            } else {
                let prev = self.prev_color.as_ref().expect("prev_color checked");
                encode_inter_frame_lossy_cfg(&color_buf.as_frame(), &prev.as_frame(), cfg)?
            }
        };
        self.prev_color = Some(color_rec);

        let alpha_pkt = if self.has_alpha {
            let (pkt, rec) = if self.q_idx == 0 {
                let pkt = if is_key {
                    encode_intra_keyframe(&alpha_buf.as_frame())?
                } else {
                    let prev = self.prev_alpha.as_ref().expect("prev_alpha checked");
                    encode_inter_frame(&alpha_buf.as_frame(), &prev.as_frame())?
                };
                (pkt, alpha_buf)
            } else {
                let cfg = LossyConfig::new(self.q_idx);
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

        let timestamp_ms = (u64::from(self.frame_index) * u64::from(self.fps_den) * 1000)
            / u64::from(self.fps_num);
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
            for f in 0..4u32 {
                let rgba = make_rgba_frame(w, h, f * 2);
                enc.push_rgba(&rgba, f == 0).unwrap();
            }
            let webm = enc.finish().unwrap();
            let webm_path = format!("/tmp/vp9rs_alpha_q{q_idx}.webm");
            let yuv_path = format!("/tmp/vp9rs_alpha_q{q_idx}.yuv");
            std::fs::write(&webm_path, &webm).unwrap();

            let probe = Command::new("ffprobe")
                .args([
                    "-v",
                    "warning",
                    "-show_entries",
                    "stream=codec_name,width,height:stream_tags=alpha_mode",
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
            assert_eq!(raw.len(), frame_len * 4, "frame count mismatch q={q_idx}");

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
}
