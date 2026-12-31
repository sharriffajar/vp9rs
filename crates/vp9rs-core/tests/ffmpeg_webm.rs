//! Integration tests verifying `vp9rs-core` WebM output with `ffmpeg` and `ffprobe`.

use std::process::Command;
use vp9rs_core::*;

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
fn finish_into_file_multicluster_alpha_decodes_and_seeks() {
    let mut enc = WebmAlphaEncoder::new(64, 64, 30, 1, 96, true).unwrap();
    enc.set_gop_size(3);
    for i in 0..6u32 {
        let rgba = make_rgba_frame(64, 64, i * 2);
        enc.push_rgba(&rgba, false).unwrap();
    }
    let path = std::env::temp_dir().join(format!("vp9rs_stream_file_{}.webm", std::process::id()));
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
