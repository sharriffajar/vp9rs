//! Integration tests verifying `vp9rs-core` encoder output against `ffmpeg` and `libvpx-vp9`.

use vp9rs_core::*;

fn decode_and_verify(path_ivf: &str, path_yuv: &str, decoder: Option<&str>, w: u32, h: u32) {
    let mut cmd = std::process::Command::new("ffmpeg");
    cmd.args(["-y", "-v", "error"]);
    if let Some(d) = decoder {
        cmd.args(["-c:v", d]);
    }
    cmd.args([
        "-i", path_ivf, "-f", "rawvideo", "-pix_fmt", "yuv420p", path_yuv,
    ]);
    let out = cmd.output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stderr.is_empty(),
        "ffmpeg ({decoder:?}) failed for {w}x{h}: status={:?}, stderr={stderr}",
        out.status
    );
}

fn verify_lossless_frame(name: &str, frame: &Yuv420Frame<'_>) {
    let w = frame.width();
    let h = frame.height();
    let ivf = encode_ivf_keyframes(&[*frame], 30, 1).unwrap();
    let ivf_path = format!("/tmp/vp9rs_{name}_{w}x{h}.ivf");
    let yuv_ff = format!("/tmp/vp9rs_{name}_{w}x{h}_ff.yuv");
    let yuv_vpx = format!("/tmp/vp9rs_{name}_{w}x{h}_vpx.yuv");
    std::fs::write(&ivf_path, &ivf).unwrap();

    decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
    decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);

    let mut expected = Vec::with_capacity(frame.y().len() + frame.u().len() + frame.v().len());
    expected.extend_from_slice(frame.y());
    expected.extend_from_slice(frame.u());
    expected.extend_from_slice(frame.v());

    let ff = std::fs::read(&yuv_ff).unwrap();
    let vpx = std::fs::read(&yuv_vpx).unwrap();
    assert_eq!(ff.len(), expected.len(), "{name} ff len mismatch");
    assert_eq!(vpx.len(), expected.len(), "{name} vpx len mismatch");

    let ff_max = ff
        .iter()
        .zip(&expected)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    let vpx_max = vpx
        .iter()
        .zip(&expected)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);

    let _ = std::fs::remove_file(&ivf_path);
    let _ = std::fs::remove_file(&yuv_ff);
    let _ = std::fs::remove_file(&yuv_vpx);

    let ff_mse: f64 = ff
        .iter()
        .zip(&expected)
        .map(|(&a, &b)| {
            let d = f64::from(a) - f64::from(b);
            d * d
        })
        .sum::<f64>()
        / (expected.len() as f64);
    let vpx_mse: f64 = vpx
        .iter()
        .zip(&expected)
        .map(|(&a, &b)| {
            let d = f64::from(a) - f64::from(b);
            d * d
        })
        .sum::<f64>()
        / (expected.len() as f64);
    let fmt_psnr = |mse: f64| {
        if mse == 0.0 {
            "inf".to_string()
        } else {
            format!("{:.2}", 10.0 * (255.0_f64 * 255.0_f64 / mse).log10())
        }
    };
    eprintln!(
        "VERIFY {name} {w}x{h}: ivf={}B (frame={}B) | ffmpeg max_diff={ff_max} PSNR={} dB | libvpx max_diff={vpx_max} PSNR={} dB",
        ivf.len(),
        ivf.len() - 44,
        fmt_psnr(ff_mse),
        fmt_psnr(vpx_mse),
    );

    assert_eq!(ff_max, 0, "{name} ({w}x{h}) ffmpeg max_diff={ff_max}");
    assert_eq!(vpx_max, 0, "{name} ({w}x{h}) libvpx max_diff={vpx_max}");
}

fn make_solid(w: u32, h: u32, yv: u8, uv: u8, vv: u8) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let uv_len = (w.div_ceil(2) * h.div_ceil(2)) as usize;
    (
        vec![yv; (w * h) as usize],
        vec![uv; uv_len],
        vec![vv; uv_len],
    )
}

fn make_color_bars(w: u32, h: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    const BARS: [(u8, u8, u8); 8] = [
        (235, 128, 128), // White
        (210, 16, 146),  // Yellow
        (170, 166, 16),  // Cyan
        (145, 54, 34),   // Green
        (106, 202, 222), // Magenta
        (81, 90, 240),   // Red
        (41, 240, 110),  // Blue
        (16, 128, 128),  // Black
    ];
    let mut y = vec![0u8; (w * h) as usize];
    for row in 0..h as usize {
        for col in 0..w as usize {
            let bar = (col * 8) / (w as usize);
            y[row * w as usize + col] = BARS[bar].0;
        }
    }
    let cw = w.div_ceil(2) as usize;
    let ch = h.div_ceil(2) as usize;
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    for row in 0..ch {
        for col in 0..cw {
            let bar = (col * 8) / cw;
            u[row * cw + col] = BARS[bar].1;
            v[row * cw + col] = BARS[bar].2;
        }
    }
    (y, u, v)
}

fn make_gradient(w: u32, h: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y = vec![0u8; (w * h) as usize];
    for row in 0..h as usize {
        for col in 0..w as usize {
            y[row * w as usize + col] = (((row + col) * 255) / (w + h - 2) as usize) as u8;
        }
    }
    let cw = w.div_ceil(2) as usize;
    let ch = h.div_ceil(2) as usize;
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    for row in 0..ch {
        for col in 0..cw {
            u[row * cw + col] = ((col * 255) / (cw - 1).max(1)) as u8;
            v[row * cw + col] = ((row * 255) / (ch - 1).max(1)) as u8;
        }
    }
    (y, u, v)
}

#[test]
fn lossless_neutral_gray_keyframes_decode_in_ffmpeg_and_libvpx() {
    for (w, h) in [(64u32, 64u32), (128, 128), (256, 256), (320, 240)] {
        let (y, u, v) = make_solid(w, h, 128, 128, 128);
        let frame = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
        verify_lossless_frame("neutral", &frame);
    }
}

#[test]
fn lossless_solid_color_decodes_in_ffmpeg_and_libvpx() {
    let (y, u, v) = make_solid(128, 128, 200, 80, 190);
    let frame = Yuv420Frame::new(128, 128, &y, &u, &v).unwrap();
    verify_lossless_frame("solid", &frame);
}

#[test]
fn lossless_color_bars_decodes_in_ffmpeg_and_libvpx() {
    for (w, h) in [(128u32, 128u32), (256, 256)] {
        let (y, u, v) = make_color_bars(w, h);
        let frame = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
        verify_lossless_frame("bars", &frame);
    }
}

#[test]
fn lossless_gradient_decodes_in_ffmpeg_and_libvpx() {
    for (w, h) in [(128u32, 128u32), (320, 240)] {
        let (y, u, v) = make_gradient(w, h);
        let frame = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
        verify_lossless_frame("grad", &frame);
    }
}

#[test]
fn multi_frame_ivf_distinct_frames_decode_losslessly() {
    let (w, h) = (128u32, 128u32);
    let (y1, u1, v1) = make_solid(w, h, 128, 128, 128);
    let (y2, u2, v2) = make_solid(w, h, 200, 80, 190);
    let (y3, u3, v3) = make_gradient(w, h);
    let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
    let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
    let f3 = Yuv420Frame::new(w, h, &y3, &u3, &v3).unwrap();
    let ivf = encode_ivf_keyframes(&[f1, f2, f3], 30, 1).unwrap();

    let ivf_path = "/tmp/vp9rs_multi_3f.ivf";
    let yuv_ff = "/tmp/vp9rs_multi_3f_ff.yuv";
    let yuv_vpx = "/tmp/vp9rs_multi_3f_vpx.yuv";
    std::fs::write(ivf_path, &ivf).unwrap();
    decode_and_verify(ivf_path, yuv_ff, None, w, h);
    decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);

    let mut expected = Vec::new();
    for f in [f1, f2, f3] {
        expected.extend_from_slice(f.y());
        expected.extend_from_slice(f.u());
        expected.extend_from_slice(f.v());
    }
    let ff = std::fs::read(yuv_ff).unwrap();
    let vpx = std::fs::read(yuv_vpx).unwrap();
    let _ = std::fs::remove_file(ivf_path);
    let _ = std::fs::remove_file(yuv_ff);
    let _ = std::fs::remove_file(yuv_vpx);

    assert_eq!(ff.len(), expected.len());
    assert_eq!(vpx.len(), expected.len());
    let ff_max = ff
        .iter()
        .zip(&expected)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    let vpx_max = vpx
        .iter()
        .zip(&expected)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    eprintln!(
        "VERIFY multi_3f {w}x{h}: ivf={}B ({:.1} B/frame) | ffmpeg max_diff={ff_max} PSNR={} dB | libvpx max_diff={vpx_max} PSNR={} dB",
        ivf.len(),
        ivf.len() as f64 / 3.0,
        if ff_max == 0 { "inf" } else { "finite" },
        if vpx_max == 0 { "inf" } else { "finite" },
    );
    assert_eq!(ff_max, 0);
    assert_eq!(vpx_max, 0);
}

#[test]
fn inter_frames_64x64_skip_only() {
    let (w, h) = (64u32, 64u32);
    let (y, u, v) = make_gradient(w, h);
    let f1 = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
    let f2 = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
    let p1 = encode_intra_keyframe(&f1).unwrap();
    let p2 = encode_inter_frame(&f2, &f1).unwrap();
    let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2)];
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
    let ivf_path = "/tmp/vp9rs_inter_64.ivf";
    let yuv_ff = "/tmp/vp9rs_inter_64_ff.yuv";
    let yuv_vpx = "/tmp/vp9rs_inter_64_vpx.yuv";
    std::fs::write(ivf_path, &ivf).unwrap();
    decode_and_verify(ivf_path, yuv_ff, None, w, h);
    let ff = std::fs::read(yuv_ff).unwrap();
    let mut expected = Vec::new();
    for f in [f1, f2] {
        expected.extend_from_slice(f.y());
        expected.extend_from_slice(f.u());
        expected.extend_from_slice(f.v());
    }
    decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
    let vpx = std::fs::read(yuv_vpx).unwrap();
    let _ = std::fs::remove_file(ivf_path);
    let _ = std::fs::remove_file(yuv_ff);
    let _ = std::fs::remove_file(yuv_vpx);
    assert_eq!(ff, expected);
    assert_eq!(vpx, expected);
}

#[test]
fn inter_frames_64x64_one_pixel_residual() {
    let (w, h) = (64u32, 64u32);
    let (y, u, v) = make_gradient(w, h);
    let mut y2 = y.clone();
    y2[0] = y2[0].wrapping_add(1);
    let f1 = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
    let f2 = Yuv420Frame::new(w, h, &y2, &u, &v).unwrap();
    let p1 = encode_intra_keyframe(&f1).unwrap();
    let p2 = encode_inter_frame(&f2, &f1).unwrap();
    let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2)];
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
    let ivf_path = "/tmp/vp9rs_inter_64_1px.ivf";
    let yuv_ff = "/tmp/vp9rs_inter_64_1px_ff.yuv";
    let yuv_vpx = "/tmp/vp9rs_inter_64_1px_vpx.yuv";
    std::fs::write(ivf_path, &ivf).unwrap();
    decode_and_verify(ivf_path, yuv_ff, None, w, h);
    let ff = std::fs::read(yuv_ff).unwrap();
    let mut expected = Vec::new();
    for f in [f1, f2] {
        expected.extend_from_slice(f.y());
        expected.extend_from_slice(f.u());
        expected.extend_from_slice(f.v());
    }
    decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
    let vpx = std::fs::read(yuv_vpx).unwrap();
    let _ = std::fs::remove_file(ivf_path);
    let _ = std::fs::remove_file(yuv_ff);
    let _ = std::fs::remove_file(yuv_vpx);
    assert_eq!(ff, expected);
    assert_eq!(vpx, expected);
}

#[test]
fn inter_frames_384x320_multi_sb_lossless() {
    let (w, h) = (384u32, 320u32);
    let (y1, u1, v1) = make_gradient(w, h);
    let y2 = y1.clone();
    let u2 = u1.clone();
    let v2 = v1.clone();
    let mut y3 = y1.clone();
    let mut u3 = u1.clone();
    let mut v3 = v1.clone();
    for r in 64..160usize {
        for c in 128..240usize {
            y3[r * w as usize + c] = y3[r * w as usize + c].wrapping_add(17);
        }
    }
    for r in 32..80usize {
        for c in 64..120usize {
            u3[r * (w as usize / 2) + c] = u3[r * (w as usize / 2) + c].wrapping_add(5);
            v3[r * (w as usize / 2) + c] = v3[r * (w as usize / 2) + c].wrapping_sub(3);
        }
    }
    let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
    let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
    let f3 = Yuv420Frame::new(w, h, &y3, &u3, &v3).unwrap();
    let p1 = encode_intra_keyframe(&f1).unwrap();
    let p2 = encode_inter_frame(&f2, &f1).unwrap();
    let p3 = encode_inter_frame(&f3, &f2).unwrap();
    let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
    let ivf_path = "/tmp/vp9rs_inter_384x320.ivf";
    let yuv_ff = "/tmp/vp9rs_inter_384x320_ff.yuv";
    let yuv_vpx = "/tmp/vp9rs_inter_384x320_vpx.yuv";
    std::fs::write(ivf_path, &ivf).unwrap();
    decode_and_verify(ivf_path, yuv_ff, None, w, h);
    decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
    let mut expected = Vec::new();
    for f in [f1, f2, f3] {
        expected.extend_from_slice(f.y());
        expected.extend_from_slice(f.u());
        expected.extend_from_slice(f.v());
    }
    let ff = std::fs::read(yuv_ff).unwrap();
    let vpx = std::fs::read(yuv_vpx).unwrap();
    let _ = std::fs::remove_file(ivf_path);
    let _ = std::fs::remove_file(yuv_ff);
    let _ = std::fs::remove_file(yuv_vpx);
    assert_eq!(ff, expected);
    assert_eq!(vpx, expected);
}

#[test]
fn inter_frames_lossless_ffmpeg_and_libvpx() {
    let w = 128u32;
    let h = 128u32;
    let ylen = (w * h) as usize;
    let uvlen = ((w / 2) * (h / 2)) as usize;

    let mut y1 = vec![0u8; ylen];
    let mut u1 = vec![0u8; uvlen];
    let mut v1 = vec![0u8; uvlen];
    for r in 0..h as usize {
        for c in 0..w as usize {
            y1[r * w as usize + c] = ((c * 2 + r * 3) & 0xFF) as u8;
        }
    }
    for i in 0..uvlen {
        u1[i] = ((i * 5 + 31) & 0xFF) as u8;
        v1[i] = ((i * 7 + 97) & 0xFF) as u8;
    }
    // Frame 2: identical (tests full skip = 1 inter superblocks)
    let y2 = y1.clone();
    let u2 = u1.clone();
    let v2 = v1.clone();
    // Frame 3: top-left 64x64 modified, rest identical (tests mixed skip=0 / skip=1)
    let mut y3 = y1.clone();
    let mut u3 = u1.clone();
    let mut v3 = v1.clone();
    for r in 0..64usize {
        for c in 0..64usize {
            y3[r * w as usize + c] = y3[r * w as usize + c].wrapping_add(13);
        }
    }
    for r in 0..32usize {
        for c in 0..32usize {
            u3[r * 64 + c] = u3[r * 64 + c].wrapping_add(7);
            v3[r * 64 + c] = v3[r * 64 + c].wrapping_sub(9);
        }
    }

    let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
    let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
    let f3 = Yuv420Frame::new(w, h, &y3, &u3, &v3).unwrap();

    let p1 = encode_intra_keyframe(&f1).unwrap();
    let p2 = encode_inter_frame(&f2, &f1).unwrap();
    let p3 = encode_inter_frame(&f3, &f2).unwrap();
    eprintln!(
        "INTER SIZES: key={}B skip_p={}B mixed_p={}B",
        p1.len(),
        p2.len(),
        p3.len()
    );
    let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();

    let ivf_path = "/tmp/vp9rs_inter_test.ivf";
    let yuv_ff = "/tmp/vp9rs_inter_ff.yuv";
    let yuv_vpx = "/tmp/vp9rs_inter_vpx.yuv";
    std::fs::write(ivf_path, &ivf).unwrap();
    decode_and_verify(ivf_path, yuv_ff, None, w, h);
    decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);

    let mut expected = Vec::new();
    for f in [f1, f2, f3] {
        expected.extend_from_slice(f.y());
        expected.extend_from_slice(f.u());
        expected.extend_from_slice(f.v());
    }
    let ff = std::fs::read(yuv_ff).unwrap();
    let vpx = std::fs::read(yuv_vpx).unwrap();
    let _ = std::fs::remove_file(ivf_path);
    let _ = std::fs::remove_file(yuv_ff);
    let _ = std::fs::remove_file(yuv_vpx);
    assert_eq!(ff, expected, "FFmpeg native vp9 inter decode mismatch");
    assert_eq!(vpx, expected, "libvpx-vp9 inter decode mismatch");
}

#[test]
fn inter_and_key_edge_dimensions_lossless() {
    let mut all_ok = true;
    for &(w, h) in &[(352u32, 288u32), (1280u32, 720u32), (100u32, 70u32)] {
        let (y1, u1, v1) = make_gradient(w, h);
        let y2 = y1.clone();
        let u2 = u1.clone();
        let v2 = v1.clone();
        let mut y3 = y1.clone();
        let mut u3 = u1.clone();
        let mut v3 = v1.clone();
        // Modify a patch inside frame 3 (including the bottom-right corner edge!)
        let x0 = (w as usize).saturating_sub(24);
        let y0 = (h as usize).saturating_sub(24);
        for r in y0..h as usize {
            for c in x0..w as usize {
                y3[r * w as usize + c] = y3[r * w as usize + c].wrapping_add(11);
            }
        }
        let uv_w = w.div_ceil(2) as usize;
        let uv_h = h.div_ceil(2) as usize;
        for r in uv_h.saturating_sub(12)..uv_h {
            for c in uv_w.saturating_sub(12)..uv_w {
                u3[r * uv_w + c] = u3[r * uv_w + c].wrapping_add(3);
                v3[r * uv_w + c] = v3[r * uv_w + c].wrapping_sub(5);
            }
        }
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
        let f3 = Yuv420Frame::new(w, h, &y3, &u3, &v3).unwrap();
        let p1 = encode_intra_keyframe(&f1).unwrap();
        let p2 = encode_inter_frame(&f2, &f1).unwrap();
        let p3 = encode_inter_frame(&f3, &f2).unwrap();
        let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = format!("/tmp/vp9rs_edge_{w}x{h}.ivf");
        let yuv_ff = format!("/tmp/vp9rs_edge_{w}x{h}_ff.yuv");
        let yuv_vpx = format!("/tmp/vp9rs_edge_{w}x{h}_vpx.yuv");
        std::fs::write(&ivf_path, &ivf).unwrap();
        eprintln!(
            "EDGE {w}x{h}: f0={}B f1={}B f2={}B",
            p1.len(),
            p2.len(),
            p3.len()
        );
        decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
        let mut expected = Vec::new();
        for f in [f1, f2, f3] {
            expected.extend_from_slice(f.y());
            expected.extend_from_slice(f.u());
            expected.extend_from_slice(f.v());
        }
        let ff = std::fs::read(&yuv_ff).unwrap();
        let ff_diffs: Vec<_> = ff
            .iter()
            .zip(&expected)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .take(8)
            .map(|(i, (a, b))| (i, *a, *b))
            .collect();
        eprintln!(
            "  {w}x{h} ffmpeg native: {} (first={ff_diffs:?})",
            if ff_diffs.is_empty() {
                "BIT-EXACT"
            } else {
                "MISMATCH"
            }
        );
        let vpx_res = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-c:v",
                "libvpx-vp9",
                "-i",
                &ivf_path,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                &yuv_vpx,
            ])
            .output()
            .unwrap();
        let vpx = std::fs::read(&yuv_vpx).unwrap_or_default();
        let vpx_diffs: Vec<_> = vpx
            .iter()
            .zip(&expected)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .take(8)
            .map(|(i, (a, b))| (i, *a, *b))
            .collect();
        eprintln!(
            "  {w}x{h} libvpx-vp9: len={}/{} err={} diffs={vpx_diffs:?}",
            vpx.len(),
            expected.len(),
            String::from_utf8_lossy(&vpx_res.stderr)
                .lines()
                .next()
                .unwrap_or("")
        );
        let _ = std::fs::remove_file(&ivf_path);
        let _ = std::fs::remove_file(&yuv_ff);
        let _ = std::fs::remove_file(&yuv_vpx);
        if !ff_diffs.is_empty() || vpx.len() != expected.len() || !vpx_diffs.is_empty() {
            all_ok = false;
        }
    }
    assert!(all_ok, "one or more edge dimensions failed");
}

#[test]
fn lossy_key_and_inter_zero_drift_ffmpeg_and_libvpx() {
    for &(w, h, q_idx) in &[(128u32, 128u32, 64u8), (352u32, 288u32, 96u8)] {
        let (y1, u1, v1) = make_gradient(w, h);
        let mut y2 = y1.clone();
        let mut u2 = u1.clone();
        let mut v2 = v1.clone();
        for r in 16..80usize {
            for c in 16..80usize {
                y2[r * w as usize + c] = y2[r * w as usize + c].wrapping_add(23);
            }
        }
        let uv_w = w.div_ceil(2) as usize;
        for r in 8..40usize {
            for c in 8..40usize {
                u2[r * uv_w + c] = u2[r * uv_w + c].wrapping_add(9);
                v2[r * uv_w + c] = v2[r * uv_w + c].wrapping_sub(7);
            }
        }
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
        let f3 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();

        let (p1, r1) = encode_intra_keyframe_lossy(&f1, q_idx).unwrap();
        let (p2, r2) = encode_inter_frame_lossy(&f2, &r1.as_frame(), q_idx).unwrap();
        let (p3, r3) = encode_inter_frame_lossy(&f3, &r2.as_frame(), q_idx).unwrap();
        eprintln!(
            "LOSSY {w}x{h} q={q_idx}: p1={}B p2={}B p3={}B",
            p1.len(),
            p2.len(),
            p3.len()
        );

        let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = format!("/tmp/vp9rs_lossy_{w}x{h}_q{q_idx}.ivf");
        let yuv_ff = format!("/tmp/vp9rs_lossy_{w}x{h}_q{q_idx}_ff.yuv");
        let yuv_vpx = format!("/tmp/vp9rs_lossy_{w}x{h}_q{q_idx}_vpx.yuv");
        std::fs::write(&ivf_path, &ivf).unwrap();
        decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
        decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);

        let mut expected_rec = Vec::new();
        for r in [&r1, &r2, &r3] {
            expected_rec.extend_from_slice(&r.y);
            expected_rec.extend_from_slice(&r.u);
            expected_rec.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(&yuv_ff).unwrap();
        let vpx = std::fs::read(&yuv_vpx).unwrap();
        let _ = std::fs::remove_file(&ivf_path);
        let _ = std::fs::remove_file(&yuv_ff);
        let _ = std::fs::remove_file(&yuv_vpx);
        assert_eq!(
            ff, expected_rec,
            "lossy rec drift vs ffmpeg native for {w}x{h} q={q_idx}"
        );
        assert_eq!(
            vpx, expected_rec,
            "lossy rec drift vs libvpx-vp9 for {w}x{h} q={q_idx}"
        );
    }
}

#[test]
fn lossy_tx8x8_key_and_inter_zero_drift_ffmpeg_and_libvpx() {
    // Verify unit DC gain of fdct8x8 / idct8x8_add
    let ones = [1i16; 64];
    let coeffs = fdct8x8(&ones);
    assert!(
        (coeffs[0] - 64).abs() <= 1,
        "unexpected fdct8x8 DC={}",
        coeffs[0]
    );
    let mut dc_only = [0i32; 64];
    dc_only[0] = coeffs[0];
    let out = idct8x8_add(&dc_only, &[0u8; 64]);
    assert!(
        out.iter().all(|&p| p == 1),
        "expected unit gain idct8x8_add, got {:?}",
        &out[..8]
    );

    for &(w, h, q_idx) in &[(128u32, 128u32, 64u8), (352u32, 288u32, 96u8)] {
        let cfg = LossyConfig {
            q_idx,
            tx_8x8: true,
            tx_16x16: false,
            tx_32x32: false,
            tx_select: false,
            intra_modes: false,
            adaptive_split: false,
            split_8x8: false,
            loop_filter_level: 0,
            adaptive_probs: false,
            inter_me: false,
            subpel_me: false,
            fast_me: false,
        };
        let (y1, u1, v1) = make_gradient(w, h);
        let mut y2 = y1.clone();
        let mut u2 = u1.clone();
        let mut v2 = v1.clone();
        for r in 16..80usize {
            for c in 16..80usize {
                y2[r * w as usize + c] = y2[r * w as usize + c].wrapping_add(23);
            }
        }
        let uv_w = w.div_ceil(2) as usize;
        for r in 8..40usize {
            for c in 8..40usize {
                u2[r * uv_w + c] = u2[r * uv_w + c].wrapping_add(9);
                v2[r * uv_w + c] = v2[r * uv_w + c].wrapping_sub(7);
            }
        }
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
        let f3 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();

        let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg).unwrap();
        let (p2, r2) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg).unwrap();
        let (p3, r3) = encode_inter_frame_lossy_cfg(&f3, &r2.as_frame(), cfg).unwrap();
        eprintln!(
            "LOSSY_TX8X8 {w}x{h} q={q_idx}: p1={}B p2={}B p3={}B",
            p1.len(),
            p2.len(),
            p3.len()
        );

        let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = format!("/tmp/vp9rs_tx8x8_{w}x{h}_q{q_idx}.ivf");
        let yuv_ff = format!("/tmp/vp9rs_tx8x8_{w}x{h}_q{q_idx}_ff.yuv");
        let yuv_vpx = format!("/tmp/vp9rs_tx8x8_{w}x{h}_q{q_idx}_vpx.yuv");
        std::fs::write(&ivf_path, &ivf).unwrap();
        decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
        decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);

        let mut expected_rec = Vec::new();
        for r in [&r1, &r2, &r3] {
            expected_rec.extend_from_slice(&r.y);
            expected_rec.extend_from_slice(&r.u);
            expected_rec.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(&yuv_ff).unwrap();
        let vpx = std::fs::read(&yuv_vpx).unwrap();
        let _ = std::fs::remove_file(&ivf_path);
        let _ = std::fs::remove_file(&yuv_ff);
        let _ = std::fs::remove_file(&yuv_vpx);
        assert_eq!(
            ff.len(),
            expected_rec.len(),
            "len mismatch ffmpeg {w}x{h} q={q_idx}"
        );
        let ff_diffs: Vec<_> = ff
            .iter()
            .zip(&expected_rec)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .take(8)
            .map(|(i, (a, b))| (i, *a, *b))
            .collect();
        assert!(
            ff_diffs.is_empty(),
            "tx8x8 rec drift vs ffmpeg native {w}x{h} q={q_idx}: {ff_diffs:?}"
        );
        assert_eq!(
            vpx, expected_rec,
            "tx8x8 rec drift vs libvpx-vp9 for {w}x{h} q={q_idx}"
        );
    }
}

#[test]
fn lossy_loopfilter_zero_drift_ffmpeg_and_libvpx() {
    for &(w, h, q_idx, lf_lvl) in &[(128u32, 128u32, 96u8, 24u8), (352u32, 288u32, 128u8, 32u8)] {
        let cfg = LossyConfig {
            q_idx,
            tx_8x8: true,
            tx_16x16: false,
            tx_32x32: false,
            tx_select: false,
            intra_modes: false,
            adaptive_split: false,
            split_8x8: false,
            loop_filter_level: lf_lvl,
            adaptive_probs: false,
            inter_me: false,
            subpel_me: false,
            fast_me: false,
        };
        let (y1, u1, v1) = make_gradient(w, h);
        let mut y2 = y1.clone();
        let mut u2 = u1.clone();
        let mut v2 = v1.clone();
        for r in 16..80usize {
            for c in 16..80usize {
                y2[r * w as usize + c] = y2[r * w as usize + c].wrapping_add(23);
            }
        }
        let uv_w = w.div_ceil(2) as usize;
        for r in 8..40usize {
            for c in 8..40usize {
                u2[r * uv_w + c] = u2[r * uv_w + c].wrapping_add(9);
                v2[r * uv_w + c] = v2[r * uv_w + c].wrapping_sub(7);
            }
        }
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
        let f3 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();

        let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg).unwrap();
        let (p2, r2) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg).unwrap();
        let (p3, r3) = encode_inter_frame_lossy_cfg(&f3, &r2.as_frame(), cfg).unwrap();
        eprintln!(
            "LOSSY_LF {w}x{h} q={q_idx} lf={lf_lvl}: p1={}B p2={}B p3={}B",
            p1.len(),
            p2.len(),
            p3.len()
        );

        let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = format!("/tmp/vp9rs_lf_{w}x{h}_q{q_idx}.ivf");
        let yuv_ff = format!("/tmp/vp9rs_lf_{w}x{h}_q{q_idx}_ff.yuv");
        let yuv_vpx = format!("/tmp/vp9rs_lf_{w}x{h}_q{q_idx}_vpx.yuv");
        std::fs::write(&ivf_path, &ivf).unwrap();
        decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
        decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);

        let mut expected_rec = Vec::new();
        for r in [&r1, &r2, &r3] {
            expected_rec.extend_from_slice(&r.y);
            expected_rec.extend_from_slice(&r.u);
            expected_rec.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(&yuv_ff).unwrap();
        let vpx = std::fs::read(&yuv_vpx).unwrap();
        let _ = std::fs::remove_file(&ivf_path);
        let _ = std::fs::remove_file(&yuv_ff);
        let _ = std::fs::remove_file(&yuv_vpx);
        assert_eq!(ff, vpx, "ff vs libvpx mismatch for lf {w}x{h}");
        let diffs: Vec<_> = ff
            .iter()
            .zip(&expected_rec)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .take(12)
            .map(|(i, (a, b))| (i, *a, *b))
            .collect();
        assert!(
            diffs.is_empty(),
            "lf rec drift vs decoders {w}x{h} q={q_idx} lf={lf_lvl}: total={} first={diffs:?}",
            ff.iter().zip(&expected_rec).filter(|(a, b)| a != b).count()
        );
    }
}

#[test]
fn adaptive_skip_probs_zero_drift_ffmpeg_and_libvpx() {
    let (w, h, q_idx) = (352u32, 288u32, 96u8);
    let cfg = LossyConfig {
        q_idx,
        tx_8x8: true,
        tx_16x16: false,
        tx_32x32: false,
        tx_select: false,
        intra_modes: false,
        adaptive_split: false,
        split_8x8: false,
        loop_filter_level: 0,
        adaptive_probs: true,
        inter_me: false,
        subpel_me: false,
        fast_me: false,
    };
    let (y1, u1, v1) = make_gradient(w, h);
    let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
    let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg).unwrap();
    let (p2, r2) = encode_inter_frame_lossy_cfg(&f1, &r1.as_frame(), cfg).unwrap();

    let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2)];
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
    let ivf_path = "/tmp/vp9rs_adap_skip.ivf";
    let yuv_ff = "/tmp/vp9rs_adap_skip_ff.yuv";
    let yuv_vpx = "/tmp/vp9rs_adap_skip_vpx.yuv";
    std::fs::write(ivf_path, &ivf).unwrap();
    decode_and_verify(ivf_path, yuv_ff, None, w, h);
    decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
    let mut expected = Vec::new();
    for r in [&r1, &r2] {
        expected.extend_from_slice(&r.y);
        expected.extend_from_slice(&r.u);
        expected.extend_from_slice(&r.v);
    }
    let ff = std::fs::read(yuv_ff).unwrap();
    let vpx = std::fs::read(yuv_vpx).unwrap();
    let _ = std::fs::remove_file(ivf_path);
    let _ = std::fs::remove_file(yuv_ff);
    let _ = std::fs::remove_file(yuv_vpx);
    assert_eq!(ff, expected, "adaptive skip_probs drift vs ffmpeg");
    assert_eq!(vpx, expected, "adaptive skip_probs drift vs libvpx");
}

#[test]
fn lossy_subpel_me_zero_drift_ffmpeg_and_libvpx() {
    // Moving content with sub-pixel displacement: sub-pel ME should beat
    // integer ME and ZEROMV, and both FFmpeg native and libvpx-vp9 must
    // reconstruct the encoder's exact frames (zero drift).
    for &(w, h, q_idx, dy8, dx8) in &[
        (256u32, 256u32, 64u8, 2isize, 4isize), // quarter-pel shift
        (256, 256, 40, -6, 2),                  // negative/positive mix
        (128, 96, 96, 4, -2),                   // small frame, half-pel
    ] {
        // Continuous band-limited texture evaluated at sub-pixel offsets:
        // frame 2 is frame 1 shifted by (dy8/8, dx8/8) pixels exactly, so a
        // sub-pel MV is the true motion and 8-tap interpolation wins.
        let f = |x: f64, y: f64| -> u8 {
            let v = 100.0
                + 55.0
                    * (x * std::f64::consts::PI / 24.0 + 0.7).sin()
                    * (y * std::f64::consts::PI / 32.0 + 0.3).cos()
                + 20.0
                    * (x * std::f64::consts::PI / 9.0).cos()
                    * (y * std::f64::consts::PI / 11.0).sin();
            v.clamp(0.0, 255.0).round() as u8
        };
        let fc = |x: f64, y: f64| -> u8 {
            let v = 128.0
                + 40.0
                    * (x * std::f64::consts::PI / 20.0 + 0.4).sin()
                    * (y * std::f64::consts::PI / 26.0 + 0.9).cos();
            v.clamp(0.0, 255.0).round() as u8
        };
        let (dyf, dxf) = (dy8 as f64 / 8.0, dx8 as f64 / 8.0);
        let mut y1 = vec![0u8; (w * h) as usize];
        let mut u1 = vec![0u8; (w * h / 4) as usize];
        let mut v1 = vec![0u8; (w * h / 4) as usize];
        for r in 0..h as usize {
            for c in 0..w as usize {
                y1[r * w as usize + c] = f(c as f64, r as f64);
            }
        }
        for r in 0..(h / 2) as usize {
            for c in 0..(w / 2) as usize {
                u1[r * (w / 2) as usize + c] = fc(c as f64, r as f64);
                v1[r * (w / 2) as usize + c] = 255 - fc(c as f64 + 3.0, r as f64 + 1.5);
            }
        }
        let mut y2 = vec![0u8; (w * h) as usize];
        let mut u2 = vec![0u8; (w * h / 4) as usize];
        let mut v2 = vec![0u8; (w * h / 4) as usize];
        for r in 0..h as usize {
            for c in 0..w as usize {
                y2[r * w as usize + c] = f(c as f64 + dxf, r as f64 + dyf);
            }
        }
        for r in 0..(h / 2) as usize {
            for c in 0..(w / 2) as usize {
                // Chroma displacement is half of luma's.
                u2[r * (w / 2) as usize + c] = fc(c as f64 + dxf / 2.0, r as f64 + dyf / 2.0);
                v2[r * (w / 2) as usize + c] =
                    255 - fc(c as f64 + 3.0 + dxf / 2.0, r as f64 + 1.5 + dyf / 2.0);
            }
        }
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();

        let cfg_base = LossyConfig {
            q_idx,
            tx_8x8: true,
            tx_16x16: false,
            tx_32x32: false,
            tx_select: false,
            intra_modes: false,
            adaptive_split: false,
            split_8x8: false,
            loop_filter_level: 0,
            adaptive_probs: false,
            inter_me: false,
            subpel_me: false,
            fast_me: false,
        };
        let cfg_int = LossyConfig {
            inter_me: true,
            ..cfg_base
        };
        let cfg_sub = LossyConfig {
            inter_me: true,
            subpel_me: true,
            fast_me: false,
            ..cfg_base
        };
        let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg_sub).unwrap();
        let t0 = std::time::Instant::now();
        let (p2_zero, r2_zero) =
            encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_base).unwrap();
        let t_zero = t0.elapsed();
        let t0 = std::time::Instant::now();
        let (p2_int, r2_int) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_int).unwrap();
        let t_int = t0.elapsed();
        let t0 = std::time::Instant::now();
        let (p2_sub, r2_sub) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_sub).unwrap();
        let t_sub = t0.elapsed();
        // PSNR of each encoder reconstruction against the source frame 2.
        let psnr = |rec: &Yuv420Buf, src: &[u8], src_u: &[u8], src_v: &[u8]| -> f64 {
            let mse = |a: &[u8], b: &[u8]| -> f64 {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| {
                        let d = i32::from(*x) - i32::from(*y);
                        (d * d) as f64
                    })
                    .sum::<f64>()
                    / a.len() as f64
            };
            let mse_all = (mse(&rec.y, src) + mse(&rec.u, src_u) + mse(&rec.v, src_v)) / 3.0;
            if mse_all <= 0.0 {
                f64::INFINITY
            } else {
                10.0 * (255.0f64 * 255.0 / mse_all).log10()
            }
        };
        eprintln!(
            "SUBPEL_ME {w}x{h} q={q_idx} shift=({dy8},{dx8})/8: p2_zero={}B  p2_int={}B  p2_sub={}B  psnr_zero={:.2}dB  psnr_int={:.2}dB  psnr_sub={:.2}dB  t_zero={t_zero:?}  t_int={t_int:?}  t_sub={t_sub:?}",
            p2_zero.len(),
            p2_int.len(),
            p2_sub.len(),
            psnr(&r2_zero, &y2, &u2, &v2),
            psnr(&r2_int, &y2, &u2, &v2),
            psnr(&r2_sub, &y2, &u2, &v2),
        );
        let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2_sub)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = format!("/tmp/vp9rs_subpel_{w}x{h}_q{q_idx}.ivf");
        let yuv_ff = format!("/tmp/vp9rs_subpel_{w}x{h}_q{q_idx}_ff.yuv");
        let yuv_vpx = format!("/tmp/vp9rs_subpel_{w}x{h}_q{q_idx}_vpx.yuv");
        std::fs::write(&ivf_path, &ivf).unwrap();
        decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
        decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);

        let mut expected = Vec::new();
        for r in [&r1, &r2_sub] {
            expected.extend_from_slice(&r.y);
            expected.extend_from_slice(&r.u);
            expected.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(&yuv_ff).unwrap();
        let vpx = std::fs::read(&yuv_vpx).unwrap();
        let _ = std::fs::remove_file(&ivf_path);
        let _ = std::fs::remove_file(&yuv_ff);
        let _ = std::fs::remove_file(&yuv_vpx);
        assert_eq!(ff, vpx, "ff vs libvpx mismatch for subpel {w}x{h}");
        let diffs: Vec<_> = ff
            .iter()
            .zip(&expected)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .take(8)
            .map(|(i, (a, b))| (i, *a, *b))
            .collect();
        assert!(
            diffs.is_empty(),
            "subpel rec drift {w}x{h} q={q_idx}: total={} first={diffs:?}",
            ff.iter().zip(&expected).filter(|(a, b)| a != b).count()
        );
    }
}

#[test]
fn lossy_inter_me_newmv_zero_drift_ffmpeg_and_libvpx() {
    let (w, h, q_idx) = (256u32, 256u32, 64u8);
    let mut y1 = vec![0u8; (w * h) as usize];
    let u1 = vec![128u8; (w * h / 4) as usize];
    let v1 = vec![128u8; (w * h / 4) as usize];
    for r in 0..h as usize {
        for c in 0..w as usize {
            // High-contrast moving texture so ME beats ZEROMV decisively
            let checker = (((r / 16) ^ (c / 16)) & 1) as u8 * 80;
            y1[r * w as usize + c] = 40 + checker + ((r ^ c) & 31) as u8;
        }
    }
    let mut y2 = vec![0u8; (w * h) as usize];
    let mut u2 = vec![128u8; (w * h / 4) as usize];
    let mut v2 = vec![128u8; (w * h / 4) as usize];
    let (dx, dy) = (8usize, 4usize);
    for r in 0..h as usize {
        let sr = r.saturating_sub(dy);
        for c in 0..w as usize {
            let sc = c.saturating_sub(dx);
            y2[r * w as usize + c] = y1[sr * w as usize + sc];
        }
    }
    for r in 0..(h / 2) as usize {
        let sr = r.saturating_sub(dy / 2);
        for c in 0..(w / 2) as usize {
            let sc = c.saturating_sub(dx / 2);
            u2[r * (w / 2) as usize + c] = u1[sr * (w / 2) as usize + sc];
            v2[r * (w / 2) as usize + c] = v1[sr * (w / 2) as usize + sc];
        }
    }
    let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
    let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();

    let cfg_zero = LossyConfig {
        q_idx,
        tx_8x8: true,
        tx_16x16: false,
        tx_32x32: false,
        tx_select: false,
        intra_modes: false,
        adaptive_split: false,
        split_8x8: false,
        loop_filter_level: 0,
        adaptive_probs: false,
        inter_me: false,
        subpel_me: false,
        fast_me: false,
    };
    let cfg_me = LossyConfig {
        q_idx,
        tx_8x8: true,
        tx_16x16: false,
        tx_32x32: false,
        tx_select: false,
        intra_modes: false,
        adaptive_split: false,
        split_8x8: false,
        loop_filter_level: 0,
        adaptive_probs: false,
        inter_me: true,
        subpel_me: false,
        fast_me: false,
    };
    let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg_me).unwrap();
    let (p2_zero, _) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_zero).unwrap();
    let (p2_me, r2_me) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_me).unwrap();
    eprintln!(
        "INTER_ME 256x256 q={q_idx}: p1={}B  p2_zero={}B  p2_me={}B",
        p1.len(),
        p2_zero.len(),
        p2_me.len()
    );
    assert!(
        p2_me.len() < p2_zero.len(),
        "expected ME ({}) smaller than ZEROMV ({})",
        p2_me.len(),
        p2_zero.len()
    );

    let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2_me)];
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
    let ivf_path = "/tmp/vp9rs_inter_me.ivf";
    let yuv_ff = "/tmp/vp9rs_inter_me_ff.yuv";
    let yuv_vpx = "/tmp/vp9rs_inter_me_vpx.yuv";
    std::fs::write(ivf_path, &ivf).unwrap();
    decode_and_verify(ivf_path, yuv_ff, None, w, h);
    decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
    let mut expected = Vec::new();
    for r in [&r1, &r2_me] {
        expected.extend_from_slice(&r.y);
        expected.extend_from_slice(&r.u);
        expected.extend_from_slice(&r.v);
    }
    let ff = std::fs::read(yuv_ff).unwrap();
    let vpx = std::fs::read(yuv_vpx).unwrap();
    let _ = std::fs::remove_file(ivf_path);
    let _ = std::fs::remove_file(yuv_ff);
    let _ = std::fs::remove_file(yuv_vpx);
    assert_eq!(ff, vpx, "ff vs libvpx mismatch for inter ME");
    let diffs: Vec<_> = ff
        .iter()
        .zip(&expected)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .take(8)
        .map(|(i, (a, b))| (i, *a, *b))
        .collect();
    assert!(diffs.is_empty(), "inter ME rec drift: {diffs:?}");
}

#[test]
fn lossy_tx16x16_key_and_inter_zero_drift_ffmpeg_and_libvpx() {
    for &(w, h, q_idx) in &[(128u32, 128u32, 64u8), (352u32, 288u32, 96u8)] {
        let cfg8 = LossyConfig {
            q_idx,
            tx_8x8: true,
            tx_16x16: false,
            tx_32x32: false,
            tx_select: false,
            intra_modes: false,
            adaptive_split: false,
            split_8x8: false,
            loop_filter_level: 0,
            adaptive_probs: false,
            inter_me: false,
            subpel_me: false,
            fast_me: false,
        };
        let cfg16 = LossyConfig {
            q_idx,
            tx_8x8: true,
            tx_16x16: true,
            tx_32x32: false,
            tx_select: false,
            intra_modes: false,
            adaptive_split: false,
            split_8x8: false,
            loop_filter_level: 0,
            adaptive_probs: false,
            inter_me: false,
            subpel_me: false,
            fast_me: false,
        };
        let (y1, u1, v1) = make_gradient(w, h);
        let mut y2 = y1.clone();
        let mut u2 = u1.clone();
        let mut v2 = v1.clone();
        for r in 16..80usize {
            for c in 16..80usize {
                y2[r * w as usize + c] = y2[r * w as usize + c].wrapping_add(23);
            }
        }
        let uv_w = w.div_ceil(2) as usize;
        for r in 8..40usize {
            for c in 8..40usize {
                u2[r * uv_w + c] = u2[r * uv_w + c].wrapping_add(9);
                v2[r * uv_w + c] = v2[r * uv_w + c].wrapping_sub(7);
            }
        }
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
        let f3 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();

        let (k8, r8) = encode_intra_keyframe_lossy_cfg(&f1, cfg8).unwrap();
        let (p8, _) = encode_inter_frame_lossy_cfg(&f2, &r8.as_frame(), cfg8).unwrap();
        let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg16).unwrap();
        let (p2, r2) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg16).unwrap();
        let (p3, r3) = encode_inter_frame_lossy_cfg(&f3, &r2.as_frame(), cfg16).unwrap();
        eprintln!(
            "TX16X16 {w}x{h} q={q_idx}: key {}B->{}B  p2 {}B->{}B  p3={}B",
            k8.len(),
            p1.len(),
            p8.len(),
            p2.len(),
            p3.len()
        );

        let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = format!("/tmp/vp9rs_tx16_{w}x{h}_q{q_idx}.ivf");
        let yuv_ff = format!("/tmp/vp9rs_tx16_{w}x{h}_q{q_idx}_ff.yuv");
        let yuv_vpx = format!("/tmp/vp9rs_tx16_{w}x{h}_q{q_idx}_vpx.yuv");
        std::fs::write(&ivf_path, &ivf).unwrap();
        decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
        decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);

        let mut expected_rec = Vec::new();
        for r in [&r1, &r2, &r3] {
            expected_rec.extend_from_slice(&r.y);
            expected_rec.extend_from_slice(&r.u);
            expected_rec.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(&yuv_ff).unwrap();
        let vpx = std::fs::read(&yuv_vpx).unwrap();
        let _ = std::fs::remove_file(&ivf_path);
        let _ = std::fs::remove_file(&yuv_ff);
        let _ = std::fs::remove_file(&yuv_vpx);
        assert_eq!(ff, vpx, "ff vs libvpx mismatch tx16 {w}x{h}");
        assert_eq!(
            ff, expected_rec,
            "tx16 rec drift vs ffmpeg {w}x{h} q={q_idx}"
        );
    }
}

#[test]
fn adaptive_coef_probs_8x8_zero_drift_ffmpeg_and_libvpx() {
    let (w, h, q_idx) = (352u32, 288u32, 64u8);
    let mut y1 = vec![0u8; (w * h) as usize];
    let mut u1 = vec![128u8; (w * h / 4) as usize];
    let mut v1 = vec![128u8; (w * h / 4) as usize];
    for r in 0..h as usize {
        for c in 0..w as usize {
            let p = (((r * 7) ^ (c * 5)) & 63) as u8;
            y1[r * w as usize + c] = 32 + p.wrapping_add(((r / 16 + c / 16) * 23) as u8 % 128);
        }
    }
    for r in 0..(h / 2) as usize {
        for c in 0..(w / 2) as usize {
            u1[r * (w / 2) as usize + c] = 110 + ((r + c) & 31) as u8;
            v1[r * (w / 2) as usize + c] = 140 - ((r ^ c) & 31) as u8;
        }
    }
    let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
    let cfg_off = LossyConfig {
        q_idx,
        tx_8x8: true,
        tx_16x16: false,
        tx_32x32: false,
        tx_select: false,
        intra_modes: false,
        adaptive_split: false,
        split_8x8: false,
        loop_filter_level: 0,
        adaptive_probs: false,
        inter_me: false,
        subpel_me: false,
        fast_me: false,
    };
    let cfg_on = LossyConfig {
        q_idx,
        tx_8x8: true,
        tx_16x16: false,
        tx_32x32: false,
        tx_select: false,
        intra_modes: false,
        adaptive_split: false,
        split_8x8: false,
        loop_filter_level: 0,
        adaptive_probs: true,
        inter_me: false,
        subpel_me: false,
        fast_me: false,
    };
    let (p_off, _) = encode_intra_keyframe_lossy_cfg(&f1, cfg_off).unwrap();
    let (p_on, r_on) = encode_intra_keyframe_lossy_cfg(&f1, cfg_on).unwrap();
    eprintln!(
        "ADAP_COEF_8X8 key {w}x{h} q={q_idx}: off={}B  on={}B  saved={}B",
        p_off.len(),
        p_on.len(),
        p_off.len() as i64 - p_on.len() as i64
    );
    let refs: Vec<(u64, &[u8])> = vec![(0, &p_on)];
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
    let ivf_path = "/tmp/vp9rs_adap_coef8.ivf";
    let yuv_ff = "/tmp/vp9rs_adap_coef8_ff.yuv";
    let yuv_vpx = "/tmp/vp9rs_adap_coef8_vpx.yuv";
    std::fs::write(ivf_path, &ivf).unwrap();
    decode_and_verify(ivf_path, yuv_ff, None, w, h);
    decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
    let mut expected = Vec::new();
    expected.extend_from_slice(&r_on.y);
    expected.extend_from_slice(&r_on.u);
    expected.extend_from_slice(&r_on.v);
    let ff = std::fs::read(yuv_ff).unwrap();
    let vpx = std::fs::read(yuv_vpx).unwrap();
    let _ = std::fs::remove_file(ivf_path);
    let _ = std::fs::remove_file(yuv_ff);
    let _ = std::fs::remove_file(yuv_vpx);
    assert_eq!(ff, vpx, "ff vs libvpx mismatch adaptive coef8");
    assert_eq!(ff, expected, "adaptive coef8 rec drift vs ffmpeg");
}

#[test]
fn adaptive_coef_probs_16x16_zero_drift_ffmpeg_and_libvpx() {
    let (w, h, q_idx) = (352u32, 288u32, 64u8);
    let mut y1 = vec![0u8; (w * h) as usize];
    let uv_w = w.div_ceil(2) as usize;
    let uv_h = h.div_ceil(2) as usize;
    let mut u1 = vec![128u8; uv_w * uv_h];
    let mut v1 = vec![128u8; uv_w * uv_h];
    for r in 0..h as usize {
        for c in 0..w as usize {
            y1[r * w as usize + c] = (((r * 3 + c * 5) ^ ((r >> 2) * (c >> 1))) & 0xFF) as u8;
        }
    }
    for r in 0..uv_h {
        for c in 0..uv_w {
            u1[r * uv_w + c] = (100 + ((r + c) % 40)) as u8;
            v1[r * uv_w + c] = (150 - ((r * 2 + c) % 40)) as u8;
        }
    }
    let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
    let cfg_off = LossyConfig {
        q_idx,
        tx_8x8: true,
        tx_16x16: true,
        tx_32x32: false,
        tx_select: false,
        intra_modes: false,
        adaptive_split: false,
        split_8x8: false,
        loop_filter_level: 0,
        adaptive_probs: false,
        inter_me: false,
        subpel_me: false,
        fast_me: false,
    };
    let cfg_on = LossyConfig {
        adaptive_probs: true,
        ..cfg_off
    };
    let (p_off, _) = encode_intra_keyframe_lossy_cfg(&f1, cfg_off).unwrap();
    let (p_on, r_on) = encode_intra_keyframe_lossy_cfg(&f1, cfg_on).unwrap();
    eprintln!(
        "ADAP_COEF_16X16 key {w}x{h} q={q_idx}: off={}B  on={}B  saved={}B",
        p_off.len(),
        p_on.len(),
        p_off.len() as i64 - p_on.len() as i64
    );
    let refs: Vec<(u64, &[u8])> = vec![(0, &p_on)];
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
    let ivf_path = "/tmp/vp9rs_adap_coef16.ivf";
    let yuv_ff = "/tmp/vp9rs_adap_coef16_ff.yuv";
    let yuv_vpx = "/tmp/vp9rs_adap_coef16_vpx.yuv";
    std::fs::write(ivf_path, &ivf).unwrap();
    decode_and_verify(ivf_path, yuv_ff, None, w, h);
    decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
    let mut expected = Vec::new();
    expected.extend_from_slice(&r_on.y);
    expected.extend_from_slice(&r_on.u);
    expected.extend_from_slice(&r_on.v);
    let ff = std::fs::read(yuv_ff).unwrap();
    let vpx = std::fs::read(yuv_vpx).unwrap();
    let _ = std::fs::remove_file(ivf_path);
    let _ = std::fs::remove_file(yuv_ff);
    let _ = std::fs::remove_file(yuv_vpx);
    assert_eq!(ff, vpx, "ff vs libvpx mismatch adaptive coef16");
    assert_eq!(ff, expected, "adaptive coef16 rec drift vs ffmpeg");
}

#[test]
fn adaptive_coef_probs_4x4_zero_drift_ffmpeg_and_libvpx() {
    let (w, h, q_idx) = (352u32, 288u32, 64u8);
    let mut y1 = vec![0u8; (w * h) as usize];
    let uv_w = w.div_ceil(2) as usize;
    let uv_h = h.div_ceil(2) as usize;
    let mut u1 = vec![128u8; uv_w * uv_h];
    let mut v1 = vec![128u8; uv_w * uv_h];
    for r in 0..h as usize {
        for c in 0..w as usize {
            y1[r * w as usize + c] = (((r * 5 + c * 3) ^ ((r >> 3) * (c >> 2))) & 0xFF) as u8;
        }
    }
    for r in 0..uv_h {
        for c in 0..uv_w {
            u1[r * uv_w + c] = (90 + ((r * 2 + c) % 60)) as u8;
            v1[r * uv_w + c] = (160 - ((r + c * 2) % 60)) as u8;
        }
    }
    let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
    let mut y2 = y1.clone();
    let mut u2 = u1.clone();
    let mut v2 = v1.clone();
    for r in 20..100usize {
        for c in 20..120usize {
            y2[r * w as usize + c] = y2[r * w as usize + c].wrapping_add(31);
        }
    }
    for r in 10..50usize {
        for c in 10..60usize {
            u2[r * uv_w + c] = u2[r * uv_w + c].wrapping_add(11);
            v2[r * uv_w + c] = v2[r * uv_w + c].wrapping_sub(9);
        }
    }
    let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
    let cfg_off = LossyConfig {
        q_idx,
        tx_8x8: false,
        tx_16x16: false,
        tx_32x32: false,
        tx_select: false,
        intra_modes: false,
        adaptive_split: false,
        split_8x8: false,
        loop_filter_level: 0,
        adaptive_probs: false,
        inter_me: false,
        subpel_me: false,
        fast_me: false,
    };
    let cfg_on = LossyConfig {
        adaptive_probs: true,
        ..cfg_off
    };
    // Keyframe
    let (p1_off, _) = encode_intra_keyframe_lossy_cfg(&f1, cfg_off).unwrap();
    let (p1_on, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg_on).unwrap();
    eprintln!(
        "ADAP_COEF_4X4 key {w}x{h} q={q_idx}: off={}B  on={}B  saved={}B",
        p1_off.len(),
        p1_on.len(),
        p1_off.len() as i64 - p1_on.len() as i64
    );
    // Inter P-frame
    let (p2_off, _) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_off).unwrap();
    let (p2_on, r2) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_on).unwrap();
    eprintln!(
        "ADAP_COEF_4X4 inter {w}x{h} q={q_idx}: off={}B  on={}B  saved={}B",
        p2_off.len(),
        p2_on.len(),
        p2_off.len() as i64 - p2_on.len() as i64
    );
    let refs: Vec<(u64, &[u8])> = vec![(0, &p1_on), (1, &p2_on)];
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
    let ivf_path = "/tmp/vp9rs_adap_coef4.ivf";
    let yuv_ff = "/tmp/vp9rs_adap_coef4_ff.yuv";
    let yuv_vpx = "/tmp/vp9rs_adap_coef4_vpx.yuv";
    std::fs::write(ivf_path, &ivf).unwrap();
    decode_and_verify(ivf_path, yuv_ff, None, w, h);
    decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
    let mut expected = Vec::new();
    for r in [&r1, &r2] {
        expected.extend_from_slice(&r.y);
        expected.extend_from_slice(&r.u);
        expected.extend_from_slice(&r.v);
    }
    let ff = std::fs::read(yuv_ff).unwrap();
    let vpx = std::fs::read(yuv_vpx).unwrap();
    let _ = std::fs::remove_file(ivf_path);
    let _ = std::fs::remove_file(yuv_ff);
    let _ = std::fs::remove_file(yuv_vpx);
    assert_eq!(ff, vpx, "ff vs libvpx mismatch adaptive coef4");
    assert_eq!(ff, expected, "adaptive coef4 rec drift vs ffmpeg");
}

#[test]
fn lossy_tx_select_key_and_inter_zero_drift_ffmpeg_and_libvpx() {
    for &(w, h, q_idx) in &[(128u32, 128u32, 64u8), (352u32, 288u32, 96u8)] {
        let mut cfg = LossyConfig::new(q_idx);
        cfg.tx_select = true;
        let (mut y1, u1, v1) = make_gradient(w, h);
        // Put sharp high-contrast stripes on the right half to trigger TX_8X8 alongside smooth TX_16X16.
        for r in 0..h as usize {
            for c in (w as usize / 2)..w as usize {
                y1[r * w as usize + c] = if ((r / 2) + (c / 2)) & 1 == 0 {
                    220
                } else {
                    30
                };
            }
        }
        let mut y2 = y1.clone();
        let mut u2 = u1.clone();
        let mut v2 = v1.clone();
        for r in 16..80usize {
            for c in 16..80usize {
                y2[r * w as usize + c] = y2[r * w as usize + c].wrapping_add(23);
            }
        }
        let uv_w = w.div_ceil(2) as usize;
        for r in 8..40usize {
            for c in 8..40usize {
                u2[r * uv_w + c] = u2[r * uv_w + c].wrapping_add(9);
                v2[r * uv_w + c] = v2[r * uv_w + c].wrapping_sub(7);
            }
        }
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
        let f3 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
        let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg).unwrap();
        let (p2, r2) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg).unwrap();
        let (p3, r3) = encode_inter_frame_lossy_cfg(&f3, &r2.as_frame(), cfg).unwrap();
        let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = format!("/tmp/vp9rs_txsel_{w}x{h}_q{q_idx}.ivf");
        let yuv_ff = format!("/tmp/vp9rs_txsel_{w}x{h}_q{q_idx}_ff.yuv");
        let yuv_vpx = format!("/tmp/vp9rs_txsel_{w}x{h}_q{q_idx}_vpx.yuv");
        std::fs::write(&ivf_path, &ivf).unwrap();
        decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
        decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);
        let mut expected = Vec::new();
        for r in [r1, r2, r3] {
            expected.extend_from_slice(&r.y);
            expected.extend_from_slice(&r.u);
            expected.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(&yuv_ff).unwrap();
        let vpx = std::fs::read(&yuv_vpx).unwrap();
        let _ = std::fs::remove_file(&ivf_path);
        let _ = std::fs::remove_file(&yuv_ff);
        let _ = std::fs::remove_file(&yuv_vpx);
        assert_eq!(ff, vpx, "ff vs libvpx mismatch tx_select {w}x{h} q={q_idx}");
        assert_eq!(ff, expected, "tx_select rec drift {w}x{h} q={q_idx}");
    }
}

#[test]
fn lossy_intra_modes_zero_drift_ffmpeg_and_libvpx() {
    // Test each mode cleanly on 256x256 and 352x288.
    let (w, h, q_idx) = (352u32, 288u32, 96u8);
    let mut y1 = vec![0u8; (w * h) as usize];
    let uv_w = w.div_ceil(2) as usize;
    let uv_h = h.div_ceil(2) as usize;
    let mut u1 = vec![128u8; uv_w * uv_h];
    let mut v1 = vec![128u8; uv_w * uv_h];
    for r in 0..h as usize {
        for c in 0..w as usize {
            y1[r * w as usize + c] = if r < h as usize / 2 && c < w as usize / 2 {
                ((r * 2 + c * 2) & 0xFF) as u8
            } else if r < h as usize / 2 {
                if (c / 4) & 1 == 0 {
                    210
                } else {
                    40
                }
            } else if c < w as usize / 2 {
                if (r / 4) & 1 == 0 {
                    210
                } else {
                    40
                }
            } else {
                128
            };
        }
    }
    for r in 0..uv_h {
        for c in 0..uv_w {
            u1[r * uv_w + c] = if (c / 4) & 1 == 0 { 110 } else { 150 };
            v1[r * uv_w + c] = if (r / 4) & 1 == 0 { 145 } else { 105 };
        }
    }
    let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
    let mut cfg_dc = LossyConfig::new(q_idx);
    cfg_dc.loop_filter_level = 0;
    let mut cfg_im = cfg_dc;
    cfg_im.intra_modes = true;
    let (p_dc, _) = encode_intra_keyframe_lossy_cfg(&f1, cfg_dc).unwrap();
    let (p_im, r_im) = encode_intra_keyframe_lossy_cfg(&f1, cfg_im).unwrap();
    eprintln!(
        "INTRA_MODES {w}x{h} q={q_idx}: dc={}B  modes={}B  saved={}B",
        p_dc.len(),
        p_im.len(),
        p_dc.len() as i64 - p_im.len() as i64
    );
    let refs: Vec<(u64, &[u8])> = vec![(0, &p_im)];
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
    let ip = "/tmp/vp9rs_intra_352x288.ivf";
    let fp = "/tmp/vp9rs_intra_352x288_ff.yuv";
    let vp = "/tmp/vp9rs_intra_352x288_vpx.yuv";
    std::fs::write(ip, &ivf).unwrap();
    decode_and_verify(ip, fp, None, w, h);
    decode_and_verify(ip, vp, Some("libvpx-vp9"), w, h);
    let mut exp = Vec::new();
    exp.extend_from_slice(&r_im.y);
    exp.extend_from_slice(&r_im.u);
    exp.extend_from_slice(&r_im.v);
    let ff = std::fs::read(fp).unwrap();
    let vpx = std::fs::read(vp).unwrap();
    let _ = std::fs::remove_file(ip);
    let _ = std::fs::remove_file(fp);
    let _ = std::fs::remove_file(vp);
    assert_eq!(ff, vpx, "ff vs libvpx mismatch intra_modes 352x288");
    assert_eq!(ff, exp, "intra_modes rec drift 352x288");
    assert!(
        p_im.len() < p_dc.len(),
        "expected intra_modes to save bytes"
    );
    // Verify all 4 modes (DC, V, H, TM) individually on 128x128 with non-zero AC residuals.
    for &(name, mode) in &[
        ("DC", vp9rs_core::intra::INTRA_DC),
        ("V", vp9rs_core::intra::INTRA_V),
        ("H", vp9rs_core::intra::INTRA_H),
        ("TM", vp9rs_core::intra::INTRA_TM),
    ] {
        let mut y = vec![128u8; 128 * 128];
        let mut u = vec![128u8; 64 * 64];
        let mut v = vec![128u8; 64 * 64];
        for r in 0..128usize {
            for c in 0..128usize {
                y[r * 128 + c] = if r < 64 {
                    if mode == vp9rs_core::intra::INTRA_V {
                        if (c / 4) & 1 == 0 {
                            210
                        } else {
                            40
                        }
                    } else if mode == vp9rs_core::intra::INTRA_H {
                        if (r / 4) & 1 == 0 {
                            210
                        } else {
                            40
                        }
                    } else if mode == vp9rs_core::intra::INTRA_TM {
                        ((r * 2 + c * 2) & 0xFF) as u8
                    } else {
                        ((r ^ c) & 0xFF) as u8
                    }
                } else {
                    match mode {
                        vp9rs_core::intra::INTRA_V => (if (c / 4) & 1 == 0 { 190u8 } else { 40u8 })
                            .wrapping_add(((r - 64) / 2) as u8),
                        vp9rs_core::intra::INTRA_H => (if (r / 4) & 1 == 0 { 190u8 } else { 40u8 })
                            .wrapping_add((c / 2) as u8),
                        vp9rs_core::intra::INTRA_TM => ((r * 2 + c * 2 + 13) & 0xFF) as u8,
                        _ => ((r ^ c) & 0xFF) as u8,
                    }
                };
            }
        }
        for r in 0..64usize {
            for c in 0..64usize {
                u[r * 64 + c] = if (c / 4) & 1 == 0 { 110 } else { 150 };
                v[r * 64 + c] = if (r / 4) & 1 == 0 { 145 } else { 105 };
            }
        }
        let f = Yuv420Frame::new(128, 128, &y, &u, &v).unwrap();
        let mut c_im = LossyConfig::new(64);
        c_im.loop_filter_level = 0;
        c_im.adaptive_probs = false;
        c_im.intra_modes = true;
        let (pk, rk) = encode_intra_keyframe_lossy_cfg(&f, c_im).unwrap();
        let ip = format!("/tmp/vp9rs_im_{name}.ivf");
        let fp = format!("/tmp/vp9rs_im_{name}_ff.yuv");
        let vp = format!("/tmp/vp9rs_im_{name}_vpx.yuv");
        std::fs::write(&ip, mux_ivf(128, 128, 30, 1, &[(0, &pk)]).unwrap()).unwrap();
        decode_and_verify(&ip, &fp, None, 128, 128);
        decode_and_verify(&ip, &vp, Some("libvpx-vp9"), 128, 128);
        let ff = std::fs::read(&fp).unwrap();
        let vpx = std::fs::read(&vp).unwrap();
        let mut exp = Vec::new();
        exp.extend_from_slice(&rk.y);
        exp.extend_from_slice(&rk.u);
        exp.extend_from_slice(&rk.v);
        let _ = std::fs::remove_file(&ip);
        let _ = std::fs::remove_file(&fp);
        let _ = std::fs::remove_file(&vp);
        assert_eq!(ff, vpx, "MODE {name} ff vs libvpx mismatch");
        assert_eq!(ff, exp, "MODE {name} rec drift");
    }
}

#[test]
fn lossy_adaptive_split_zero_drift_ffmpeg_and_libvpx() {
    for &(w, h, q_idx) in &[(256u32, 256u32, 64u8), (352u32, 288u32, 96u8)] {
        let (mut y1, u1, v1) = make_gradient(w, h);
        // Bright UI rectangle in one quadrant to trigger keyframe split.
        for r in 0..32usize {
            for c in 0..32usize {
                y1[r * w as usize + c] = 220;
            }
        }
        let mut y2 = y1.clone();
        let mut u2 = u1.clone();
        let mut v2 = v1.clone();
        // Localized motion in one 16x16 corner inside a 64x64 superblock.
        for r in 64..80usize {
            for c in 64..80usize {
                y2[r * w as usize + c] = 235;
            }
        }
        let uv_w = w.div_ceil(2) as usize;
        for r in 32..40usize {
            for c in 32..40usize {
                u2[r * uv_w + c] = 180;
                v2[r * uv_w + c] = 90;
            }
        }
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
        let mut cfg_off = LossyConfig::new(q_idx);
        cfg_off.adaptive_split = false;
        let mut cfg_on = LossyConfig::new(q_idx);
        cfg_on.adaptive_split = true;
        cfg_on.tx_select = true;
        cfg_on.intra_modes = true;

        let (k_off, r_off) = encode_intra_keyframe_lossy_cfg(&f1, cfg_off).unwrap();
        let (p_off, _) = encode_inter_frame_lossy_cfg(&f2, &r_off.as_frame(), cfg_off).unwrap();
        let (k_on, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg_on).unwrap();
        let (p_on, r2) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg_on).unwrap();
        eprintln!(
            "ADAP_SPLIT {w}x{h} q={q_idx}: key {}B->{}B  p {}B->{}B",
            k_off.len(),
            k_on.len(),
            p_off.len(),
            p_on.len()
        );
        let refs: Vec<(u64, &[u8])> = vec![(0, &k_on), (1, &p_on)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ip = format!("/tmp/vp9rs_split_{w}x{h}_q{q_idx}.ivf");
        let fp = format!("/tmp/vp9rs_split_{w}x{h}_q{q_idx}_ff.yuv");
        let vp = format!("/tmp/vp9rs_split_{w}x{h}_q{q_idx}_vpx.yuv");
        std::fs::write(&ip, &ivf).unwrap();
        decode_and_verify(&ip, &fp, None, w, h);
        decode_and_verify(&ip, &vp, Some("libvpx-vp9"), w, h);
        let mut exp = Vec::new();
        for r in [r1, r2] {
            exp.extend_from_slice(&r.y);
            exp.extend_from_slice(&r.u);
            exp.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(&fp).unwrap();
        let vpx = std::fs::read(&vp).unwrap();
        let _ = std::fs::remove_file(&ip);
        let _ = std::fs::remove_file(&fp);
        let _ = std::fs::remove_file(&vp);
        assert_eq!(ff, vpx, "ff vs libvpx mismatch adaptive_split {w}x{h}");
        assert_eq!(ff, exp, "adaptive_split rec drift {w}x{h}");
    }
}

#[test]
fn adaptive_inter_mode_and_mv_probs_zero_drift_ffmpeg_and_libvpx() {
    // Moving multi-frame sequence: a textured pattern that shifts right and down each
    // frame, so most blocks pick non-zero even-pel NEWMV vectors of varying magnitude
    // and sign, while the border padding region sticks with ZEROMV.
    let (w, h, q_idx) = (256u32, 256u32, 96u8);
    let n_frames = 6usize;
    let mut bufs = Vec::new();
    for f in 0..n_frames {
        let off = f * 12;
        let mut y = vec![0u8; (w * h) as usize];
        let mut u = vec![128u8; (w * h / 4) as usize];
        let mut v = vec![128u8; (w * h / 4) as usize];
        for r in 0..h as usize {
            for c in 0..w as usize {
                let checker = (((r / 16) ^ (c / 16)) & 1) as u8 * 70;
                y[r * w as usize + c] = 30
                    + checker
                    + (((r * 7 + c * 3 + off * 5) & 63) as u8)
                    + ((c / 8 + off) & 31) as u8;
            }
        }
        for r in 0..(h / 2) as usize {
            for c in 0..(w / 2) as usize {
                u[r * (w / 2) as usize + c] = (100 + ((r * 3 + c + off * 3) % 50)) as u8;
                v[r * (w / 2) as usize + c] = (150 - ((r + c * 2 + off * 2) % 50)) as u8;
            }
        }
        bufs.push((y, u, v));
    }
    let frames: Vec<Yuv420Frame<'_>> = bufs
        .iter()
        .map(|(y, u, v)| Yuv420Frame::new(w, h, y, u, v).unwrap())
        .collect();
    let cfg_off = LossyConfig {
        q_idx,
        tx_8x8: true,
        tx_16x16: false,
        tx_32x32: false,
        tx_select: false,
        intra_modes: false,
        adaptive_split: true,
        split_8x8: false,
        loop_filter_level: 0,
        adaptive_probs: false,
        inter_me: true,
        subpel_me: false,
        fast_me: false,
    };
    let cfg_on = LossyConfig {
        adaptive_probs: true,
        ..cfg_off
    };
    let (k_off, mut r_off) = encode_intra_keyframe_lossy_cfg(&frames[0], cfg_off).unwrap();
    let (k_on, r_on) = encode_intra_keyframe_lossy_cfg(&frames[0], cfg_on).unwrap();
    let mut pkts_off = vec![k_off];
    let mut pkts_on = vec![k_on];
    let mut recs_on = vec![r_on];
    for (_, frame) in frames.iter().enumerate().skip(1) {
        let (p_off, r) = encode_inter_frame_lossy_cfg(frame, &r_off.as_frame(), cfg_off).unwrap();
        let (p_on, r2) =
            encode_inter_frame_lossy_cfg(frame, &recs_on.last().unwrap().as_frame(), cfg_on)
                .unwrap();
        pkts_off.push(p_off);
        pkts_on.push(p_on);
        recs_on.push(r2);
        r_off = r;
    }
    let total_off: usize = pkts_off.iter().map(|p| p.len()).sum();
    let total_on: usize = pkts_on.iter().map(|p| p.len()).sum();
    eprintln!(
        "ADAP_INTER_MODE_MV {w}x{h} q={q_idx} {n_frames} frames: adaptive off={}B  on={}B  saved={}B",
        total_off,
        total_on,
        total_off as i64 - total_on as i64
    );
    let refs: Vec<(u64, &[u8])> = pkts_on
        .iter()
        .enumerate()
        .map(|(i, p)| (i as u64, p.as_slice()))
        .collect();
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
    let ivf_path = "/tmp/vp9rs_adap_im_mv.ivf";
    let yuv_ff = "/tmp/vp9rs_adap_im_mv_ff.yuv";
    let yuv_vpx = "/tmp/vp9rs_adap_im_mv_vpx.yuv";
    std::fs::write(ivf_path, &ivf).unwrap();
    decode_and_verify(ivf_path, yuv_ff, None, w, h);
    decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);
    let mut expected = Vec::new();
    for r in &recs_on {
        expected.extend_from_slice(&r.y);
        expected.extend_from_slice(&r.u);
        expected.extend_from_slice(&r.v);
    }
    let ff = std::fs::read(yuv_ff).unwrap();
    let vpx = std::fs::read(yuv_vpx).unwrap();
    let _ = std::fs::remove_file(ivf_path);
    let _ = std::fs::remove_file(yuv_ff);
    let _ = std::fs::remove_file(yuv_vpx);
    assert_eq!(
        ff, vpx,
        "ff vs libvpx mismatch adaptive inter_mode/mv_probs"
    );
    assert_eq!(
        ff, expected,
        "adaptive inter_mode/mv_probs rec drift vs ffmpeg"
    );
}

/// Deterministic 256x256 moving-gradient sequence with plausible motion.
fn rc_moving_seq(n: usize) -> Vec<Yuv420Buf> {
    let (w, h) = (256u32, 256u32);
    let mut frames = Vec::with_capacity(n);
    for t in 0..n {
        let mut y = vec![0u8; (w * h) as usize];
        for r in 0..h as usize {
            for c in 0..w as usize {
                y[r * w as usize + c] = ((c * 2 + r + t * 7) % 256) as u8;
            }
        }
        let u = vec![((t * 11) % 256) as u8; ((w / 2) * (h / 2)) as usize];
        let v = vec![((t * 3 + 40) % 256) as u8; ((w / 2) * (h / 2)) as usize];
        frames.push(Yuv420Buf {
            width: w,
            height: h,
            y,
            u,
            v,
        });
    }
    frames
}

/// Encodes a sequence with the `RateController`, decodes with both
/// FFmpeg native `vp9` and `libvpx-vp9`, and verifies bit-exact zero
/// reconstruction drift. Returns (total payload bytes, avg luma PSNR dB).
fn rc_encode_and_check_drift(
    name: &str,
    mode: vp9rs_core::rc::BitrateMode,
    kbps: u32,
    frames: &[Yuv420Buf],
) -> (usize, f64) {
    use vp9rs_core::rc::{RateControlMode, RateController};
    let rc_mode = RateControlMode::TargetBitrate {
        bitrate_kbps: kbps,
        fps_num: core::num::NonZeroU32::new(30).unwrap(),
        fps_den: core::num::NonZeroU32::new(1).unwrap(),
        mode,
    };
    let mut rc = RateController::new(rc_mode);
    let (w, h) = (frames[0].width, frames[0].height);
    let mut payloads = Vec::with_capacity(frames.len());
    let mut recs: Vec<Yuv420Buf> = Vec::with_capacity(frames.len());
    for (i, f) in frames.iter().enumerate() {
        let is_key = i == 0 || i % 4 == 0;
        let q = rc.next_q(is_key, w, h);
        let cfg = LossyConfig::new(q);
        let (data, rec) = if is_key {
            encode_intra_keyframe_lossy_cfg(&f.as_frame(), cfg).unwrap()
        } else {
            encode_inter_frame_lossy_cfg(&f.as_frame(), &recs[i - 1].as_frame(), cfg).unwrap()
        };
        rc.update(is_key, data.len());
        payloads.push(data);
        recs.push(rec);
    }
    let st = rc.stats();
    let total_bytes: usize = payloads.iter().map(|p| p.len()).sum();
    let refs: Vec<(u64, &[u8])> = payloads
        .iter()
        .enumerate()
        .map(|(i, p)| (i as u64, p.as_slice()))
        .collect();
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
    let ivf_path = format!("/tmp/vp9rs_rc_{name}.ivf");
    let yuv_ff = format!("/tmp/vp9rs_rc_{name}_ff.yuv");
    let yuv_vpx = format!("/tmp/vp9rs_rc_{name}_vpx.yuv");
    std::fs::write(&ivf_path, &ivf).unwrap();
    decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
    decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);
    let mut expected = Vec::new();
    for r in &recs {
        expected.extend_from_slice(&r.y);
        expected.extend_from_slice(&r.u);
        expected.extend_from_slice(&r.v);
    }
    let ff = std::fs::read(&yuv_ff).unwrap();
    let vpx = std::fs::read(&yuv_vpx).unwrap();
    let _ = std::fs::remove_file(&ivf_path);
    let _ = std::fs::remove_file(&yuv_ff);
    let _ = std::fs::remove_file(&yuv_vpx);
    assert_eq!(ff, vpx, "{name}: ff vs libvpx decode mismatch");
    assert_eq!(ff, expected, "{name}: zero-drift violation");
    // Luma PSNR across all frames vs the source.
    let mut sse = 0u64;
    for (f, r) in frames.iter().zip(&recs) {
        for (a, b) in f.y.iter().zip(&r.y) {
            let d = i32::from(*a) - i32::from(*b);
            sse += (d * d) as u64;
        }
    }
    let psnr = if sse == 0 {
        f64::INFINITY
    } else {
        let n = frames.len() as f64 * f64::from(w) * f64::from(h);
        10.0 * (255.0 * 255.0 * n / sse as f64).log10()
    };
    println!(
        "RC {name}: target {kbps} kbps, achieved {} kbps ({} frames, {total_bytes} B), PSNR {psnr:.2} dB",
        st.achieved_kbps, st.frames,
    );
    (total_bytes, psnr)
}

#[test]
fn rate_controller_bitrate_convergence_zero_drift() {
    use vp9rs_core::rc::BitrateMode;
    let frames = rc_moving_seq(12);
    for mode in [BitrateMode::Cbr, BitrateMode::Vbr] {
        let label = match mode {
            BitrateMode::Cbr => "cbr",
            BitrateMode::Vbr => "vbr",
        };
        let (lo_bytes, lo_psnr) =
            rc_encode_and_check_drift(&format!("{label}_300"), mode, 300, &frames);
        let (hi_bytes, hi_psnr) =
            rc_encode_and_check_drift(&format!("{label}_1500"), mode, 1500, &frames);
        assert!(
            hi_bytes > lo_bytes,
            "{label}: higher target must yield more bytes"
        );
        assert!(
            hi_psnr >= lo_psnr,
            "{label}: higher target must not lower PSNR"
        );
    }
}

#[test]
fn lossy_tx32x32_and_select_zero_drift_ffmpeg_and_libvpx() {
    use vp9rs_core::backend::{encode_from_analysis, AnalysisBackend, CpuAnalysisBackend};

    for &(label, w, h, q_idx, tx_select) in &[
        ("allow32_256", 256u32, 256u32, 64u8, false),
        ("allow32_352x288", 352u32, 288u32, 96u8, false),
        ("select32_256", 256u32, 256u32, 64u8, true),
        // mi_rows = 15 (15 % 8 == 7): reproduces the 1920x1080 bottom-SB overhang.
        ("edge_128x120", 128u32, 120u32, 64u8, false),
    ] {
        let mut cfg_base = LossyConfig::new(q_idx);
        cfg_base.tx_select = tx_select;
        let mut cfg32 = cfg_base;
        cfg32.tx_32x32 = true;

        let (mut y1, u1, v1) = make_gradient(w, h);
        if tx_select {
            // Inject sharp texture on right half so TX_MODE_SELECT mixes 8x8/16x16/32x32.
            for r in 0..h as usize {
                for c in (w as usize / 2)..w as usize {
                    let checker = ((r / 4 + c / 4) & 1) as u8;
                    y1[r * w as usize + c] = if checker == 0 { 32 } else { 224 };
                }
            }
        }
        let mut y2 = y1.clone();
        let mut u2 = u1.clone();
        let mut v2 = v1.clone();
        for r in 16..112usize {
            for c in 16..112usize {
                y2[r * w as usize + c] = y2[r * w as usize + c].wrapping_add(19);
            }
        }
        let uv_w = w.div_ceil(2) as usize;
        for r in 8..56usize {
            for c in 8..56usize {
                u2[r * uv_w + c] = u2[r * uv_w + c].wrapping_add(7);
                v2[r * uv_w + c] = v2[r * uv_w + c].wrapping_sub(5);
            }
        }
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
        let f3 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();

        let (kb, rb) = encode_intra_keyframe_lossy_cfg(&f1, cfg_base).unwrap();
        let (pb, _) = encode_inter_frame_lossy_cfg(&f2, &rb.as_frame(), cfg_base).unwrap();

        let (p1, r1) = encode_intra_keyframe_lossy_cfg(&f1, cfg32).unwrap();
        let (p2, r2) = encode_inter_frame_lossy_cfg(&f2, &r1.as_frame(), cfg32).unwrap();
        let (p3, r3) = encode_inter_frame_lossy_cfg(&f3, &r2.as_frame(), cfg32).unwrap();
        eprintln!(
            "TX32X32 {label} {w}x{h} q={q_idx}: key {}B->{}B  p2 {}B->{}B  p3={}B",
            kb.len(),
            p1.len(),
            pb.len(),
            p2.len(),
            p3.len()
        );

        // Verify backend round-trip matches direct encoding byte-exact.
        let mut backend = CpuAnalysisBackend;
        let (ak, br1) = backend.analyze_frame(&f1, None, cfg32).unwrap();
        assert_eq!(br1.y, r1.y, "{label} backend key rec mismatch");
        assert_eq!(
            encode_from_analysis(&ak).unwrap(),
            p1,
            "{label} backend key pkt mismatch"
        );
        let (ap, br2) = backend
            .analyze_frame(&f2, Some(&br1.as_frame()), cfg32)
            .unwrap();
        assert_eq!(br2.y, r2.y, "{label} backend inter rec mismatch");
        assert_eq!(
            encode_from_analysis(&ap).unwrap(),
            p2,
            "{label} backend inter pkt mismatch"
        );

        let refs: Vec<(u64, &[u8])> = vec![(0, &p1), (1, &p2), (2, &p3)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
        let ivf_path = format!("/tmp/vp9rs_tx32_{label}.ivf");
        let yuv_ff = format!("/tmp/vp9rs_tx32_{label}_ff.yuv");
        let yuv_vpx = format!("/tmp/vp9rs_tx32_{label}_vpx.yuv");
        std::fs::write(&ivf_path, &ivf).unwrap();
        decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
        decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);

        let mut expected_rec = Vec::new();
        for r in [&r1, &r2, &r3] {
            expected_rec.extend_from_slice(&r.y);
            expected_rec.extend_from_slice(&r.u);
            expected_rec.extend_from_slice(&r.v);
        }
        let ff = std::fs::read(&yuv_ff).unwrap();
        let vpx = std::fs::read(&yuv_vpx).unwrap();
        let _ = std::fs::remove_file(&ivf_path);
        let _ = std::fs::remove_file(&yuv_ff);
        let _ = std::fs::remove_file(&yuv_vpx);
        assert_eq!(ff, vpx, "ff vs libvpx mismatch {label}");
        if ff != expected_rec {
            let frame_len = (w * h) as usize + 2 * uv_w * h.div_ceil(2) as usize;
            let mut diffs = 0usize;
            let mut first = None;
            for i in 0..ff.len() {
                if ff[i] != expected_rec[i] {
                    diffs += 1;
                    if first.is_none() {
                        let f = i / frame_len;
                        let off = i % frame_len;
                        let y_len = (w * h) as usize;
                        let uv_len = uv_w * h.div_ceil(2) as usize;
                        let (pl, r, c) = if off < y_len {
                            ("Y", off / w as usize, off % w as usize)
                        } else if off < y_len + uv_len {
                            let o = off - y_len;
                            ("U", o / uv_w, o % uv_w)
                        } else {
                            let o = off - y_len - uv_len;
                            ("V", o / uv_w, o % uv_w)
                        };
                        first = Some((f, pl, r, c, ff[i], expected_rec[i]));
                    }
                }
            }
            panic!("tx32 rec drift vs ffmpeg {label}: {diffs} diffs, first={first:?}");
        }
    }
}

#[test]
fn lossy_multiref_golden_altref_zero_drift_ffmpeg_and_libvpx() {
    let (w, h) = (256u32, 192u32);
    let uv_w = w.div_ceil(2) as usize;
    let uv_h = h.div_ceil(2) as usize;
    let (y0, u0, v0) = make_gradient(w, h);
    // Build a rich textured background so blocks match their exact source frame.
    let mut bg_y = y0;
    let bg_u = u0;
    let bg_v = v0;
    for r in 0..h as usize {
        for c in 0..w as usize {
            let tex = (((r * 13 + c * 7) ^ (r / 8 * 29 + c / 8 * 17)) & 63) as u8;
            bg_y[r * w as usize + c] = bg_y[r * w as usize + c].wrapping_add(tex);
        }
    }
    // Frame 1: bright foreground box covers left region (32..128, 32..128).
    let (mut y1, mut u1, mut v1) = (bg_y.clone(), bg_u.clone(), bg_v.clone());
    for r in 32..128usize {
        for c in 32..128usize {
            y1[r * w as usize + c] = 230u8.saturating_sub(((r + c) & 31) as u8);
        }
    }
    for r in 16..64usize {
        for c in 16..64usize {
            u1[r * uv_w + c] = 60;
            v1[r * uv_w + c] = 200;
        }
    }
    // Frame 2: foreground box moves right (112..208, 32..128), revealing KF background on left.
    let (mut y2, mut u2, mut v2) = (bg_y.clone(), bg_u.clone(), bg_v.clone());
    for r in 32..128usize {
        for c in 112..208usize {
            y2[r * w as usize + c] = 230u8.saturating_sub(((r + c) & 31) as u8);
        }
    }
    for r in 16..64usize {
        for c in 56..104usize {
            u2[r * uv_w + c] = 60;
            v2[r * uv_w + c] = 200;
        }
    }
    // Frame 3: left matches KF (GOLDEN), middle matches Frame 1 (ALTREF), bottom strip moves.
    let (mut y3, mut u3, mut v3) = (bg_y.clone(), bg_u.clone(), bg_v.clone());
    for r in 32..128usize {
        for c in 32..128usize {
            y3[r * w as usize + c] = y1[r * w as usize + c];
        }
    }
    for r in 16..64usize {
        for c in 16..64usize {
            u3[r * uv_w + c] = u1[r * uv_w + c];
            v3[r * uv_w + c] = v1[r * uv_w + c];
        }
    }
    for r in 128..176usize {
        for c in 96..192usize {
            y3[r * w as usize + c] = 40u8.wrapping_add(((r * 3 + c * 5) & 63) as u8);
        }
    }
    let f0 = Yuv420Frame::new(w, h, &bg_y, &bg_u, &bg_v).unwrap();
    let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
    let f2 = Yuv420Frame::new(w, h, &y2, &u2, &v2).unwrap();
    let f3 = Yuv420Frame::new(w, h, &y3, &u3, &v3).unwrap();

    let cfg = LossyConfig::new(64);
    let (k0, r0) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();

    // Single-ref baseline (LAST only).
    let (s1, sr1) = encode_inter_frame_lossy_cfg(&f1, &r0.as_frame(), cfg).unwrap();
    let (s2, sr2) = encode_inter_frame_lossy_cfg(&f2, &sr1.as_frame(), cfg).unwrap();
    let (s3, _) = encode_inter_frame_lossy_cfg(&f3, &sr2.as_frame(), cfg).unwrap();

    // Multi-ref: slot 0=LAST, slot 1=GOLDEN (KF), slot 2=ALTREF (F1).
    // KF refreshes all slots (0xFF).
    // P1 reads [0, 1, 2], refreshes slot 0 (LAST) and slot 2 (ALTREF=F1): 0b0000_0101 = 0x05.
    let (p1, r1) = encode_inter_frame_lossy_refs(
        &f1,
        &r0.as_frame(),
        Some(&r0.as_frame()),
        None,
        [0, 1, 2],
        0x05,
        cfg,
    )
    .unwrap();
    // P2 reads [0=P1, 1=KF, 2=P1], refreshes slot 0 (LAST=P2): 0x01.
    let (p2, r2) = encode_inter_frame_lossy_refs(
        &f2,
        &r1.as_frame(),
        Some(&r0.as_frame()),
        Some(&r1.as_frame()),
        [0, 1, 2],
        0x01,
        cfg,
    )
    .unwrap();
    // P3 reads [0=P2, 1=KF, 2=P1], refreshes slot 0: 0x01.
    let (p3, r3) = encode_inter_frame_lossy_refs(
        &f3,
        &r2.as_frame(),
        Some(&r0.as_frame()),
        Some(&r1.as_frame()),
        [0, 1, 2],
        0x01,
        cfg,
    )
    .unwrap();

    let single_total = s1.len() + s2.len() + s3.len();
    let multi_total = p1.len() + p2.len() + p3.len();
    eprintln!(
        "MULTIREF 256x192 q=64: p1 {}B->{}B  p2 {}B->{}B  p3 {}B->{}B  total {}B->{}B ({:.1}%)",
        s1.len(),
        p1.len(),
        s2.len(),
        p2.len(),
        s3.len(),
        p3.len(),
        single_total,
        multi_total,
        (multi_total as f64 - single_total as f64) * 100.0 / single_total as f64
    );
    assert!(
        multi_total < single_total,
        "expected multi-ref ({multi_total} B) to beat single-ref ({single_total} B) on occluded background"
    );

    let refs: Vec<(u64, &[u8])> = vec![(0, &k0), (1, &p1), (2, &p2), (3, &p3)];
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &refs).unwrap();
    let ivf_path = "/tmp/vp9rs_multiref.ivf";
    let yuv_ff = "/tmp/vp9rs_multiref_ff.yuv";
    let yuv_vpx = "/tmp/vp9rs_multiref_vpx.yuv";
    std::fs::write(ivf_path, &ivf).unwrap();
    decode_and_verify(ivf_path, yuv_ff, None, w, h);
    decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);

    let mut expected_rec = Vec::new();
    for r in [&r0, &r1, &r2, &r3] {
        expected_rec.extend_from_slice(&r.y);
        expected_rec.extend_from_slice(&r.u);
        expected_rec.extend_from_slice(&r.v);
    }
    let ff = std::fs::read(yuv_ff).unwrap();
    let vpx = std::fs::read(yuv_vpx).unwrap();
    let _ = std::fs::remove_file(ivf_path);
    let _ = std::fs::remove_file(yuv_ff);
    let _ = std::fs::remove_file(yuv_vpx);
    assert_eq!(ff, vpx, "ff vs libvpx mismatch multiref");
    if ff != expected_rec {
        let frame_len = (w * h) as usize + 2 * uv_w * uv_h;
        let mut diffs = 0usize;
        let mut first = None;
        for i in 0..ff.len() {
            if ff[i] != expected_rec[i] {
                diffs += 1;
                if first.is_none() {
                    let f = i / frame_len;
                    let off = i % frame_len;
                    let y_len = (w * h) as usize;
                    let uv_len = uv_w * uv_h;
                    let (pl, r, c) = if off < y_len {
                        ("Y", off / w as usize, off % w as usize)
                    } else if off < y_len + uv_len {
                        let o = off - y_len;
                        ("U", o / uv_w, o % uv_w)
                    } else {
                        let o = off - y_len - uv_len;
                        ("V", o / uv_w, o % uv_w)
                    };
                    first = Some((f, pl, r, c, ff[i], expected_rec[i]));
                }
            }
        }
        panic!("multiref rec drift vs ffmpeg: {diffs} diffs, first={first:?}");
    }
}

#[test]
fn lossy_hidden_altref_show_existing_zero_drift_ffmpeg_and_libvpx() {
    let (w, h) = (192u32, 128u32);
    let (y0, u0, v0) = make_gradient(w, h);
    // Frame 3 (future ALTREF) introduces a textured patch that Frames 1 & 2 partially reveal.
    let mut y3 = y0.clone();
    for r in 16..112usize {
        for c in 64..160usize {
            y3[r * w as usize + c] =
                y3[r * w as usize + c].wrapping_add((((r * 5 + c * 9) & 63) as u8) + 20);
        }
    }
    let mut y1 = y0.clone();
    let mut y2 = y0.clone();
    for r in 16..112usize {
        for c in 64..112usize {
            y1[r * w as usize + c] = y3[r * w as usize + c];
            y2[r * w as usize + c] = y3[r * w as usize + c];
        }
    }
    for r in 16..112usize {
        for c in 112..144usize {
            y2[r * w as usize + c] = y3[r * w as usize + c];
        }
    }
    let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
    let f1 = Yuv420Frame::new(w, h, &y1, &u0, &v0).unwrap();
    let f2 = Yuv420Frame::new(w, h, &y2, &u0, &v0).unwrap();
    let f3 = Yuv420Frame::new(w, h, &y3, &u0, &v0).unwrap();

    let cfg = LossyConfig::new(64);
    let (k0, r0) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();

    // Hidden future ALTREF (show_frame = false) stored in slot 2 (refresh = 0x04).
    let (alt_hidden, r3) = encode_inter_frame_lossy_refs_show(
        &f3,
        &r0.as_frame(),
        None,
        None,
        [0, 1, 2],
        0x04,
        false,
        cfg,
    )
    .unwrap();
    // Visible f1 predicts from LAST=r0 (slot 0), GOLDEN=r0 (slot 1), ALTREF=r3 (slot 2).
    let (p1, r1) = encode_inter_frame_lossy_refs(
        &f1,
        &r0.as_frame(),
        Some(&r0.as_frame()),
        Some(&r3.as_frame()),
        [0, 1, 2],
        0x01,
        cfg,
    )
    .unwrap();
    // Visible f2 predicts from LAST=r1 (slot 0), GOLDEN=r0 (slot 1), ALTREF=r3 (slot 2).
    let (p2, r2) = encode_inter_frame_lossy_refs(
        &f2,
        &r1.as_frame(),
        Some(&r0.as_frame()),
        Some(&r3.as_frame()),
        [0, 1, 2],
        0x01,
        cfg,
    )
    .unwrap();
    // Display future frame f3 with a 1-byte show_existing_frame(slot=2) packet.
    let show3 = build_show_existing_frame_packet(2).unwrap();
    assert_eq!(show3, vec![0x8A]);

    // Pack [hidden_altref, visible_p1] into a VP9 superframe (WebM-safe).
    let sf1 = vp9rs_core::superframe::build_superframe(&[&alt_hidden, &p1]).unwrap();
    let frames: Vec<(u64, &[u8])> = vec![(0, &k0), (1, &sf1), (2, &p2), (3, &show3)];
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &frames).unwrap();

    let ivf_path = "/tmp/vp9rs_hidden_altref.ivf";
    let yuv_ff = "/tmp/vp9rs_hidden_altref_ff.yuv";
    let yuv_vpx = "/tmp/vp9rs_hidden_altref_vpx.yuv";
    std::fs::write(ivf_path, &ivf).unwrap();
    decode_and_verify(ivf_path, yuv_ff, None, w, h);
    decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);

    let mut expected_rec = Vec::new();
    for r in [&r0, &r1, &r2, &r3] {
        expected_rec.extend_from_slice(&r.y);
        expected_rec.extend_from_slice(&r.u);
        expected_rec.extend_from_slice(&r.v);
    }
    let ff = std::fs::read(yuv_ff).unwrap();
    let vpx = std::fs::read(yuv_vpx).unwrap();
    let _ = std::fs::remove_file(ivf_path);
    let _ = std::fs::remove_file(yuv_ff);
    let _ = std::fs::remove_file(yuv_vpx);
    assert_eq!(ff, vpx, "ff vs libvpx mismatch hidden altref");
    assert_eq!(ff, expected_rec, "hidden altref rec drift vs ffmpeg");
    assert!(build_show_existing_frame_packet(8).is_err());

    eprintln!(
        "HIDDEN_ALTREF 192x128 q=64: kf={}B alt_hidden={}B p1={}B p2={}B show3={}B (superframe={}B)",
        k0.len(),
        alt_hidden.len(),
        p1.len(),
        p2.len(),
        show3.len(),
        sf1.len()
    );
}

#[test]
fn lossy_loopfilter_sharpness_and_deltas_zero_drift_ffmpeg_and_libvpx() {
    let (w, h) = (192u32, 128u32);
    let (y0, u0, v0) = make_gradient(w, h);
    let mut y1 = y0.clone();
    for r in 24..96usize {
        for c in 24..128usize {
            y1[r * w as usize + c] = y1[r * w as usize + c].wrapping_add(23);
        }
    }
    let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
    let f1 = Yuv420Frame::new(w, h, &y1, &u0, &v0).unwrap();
    let cfg = LossyConfig::new(96);

    let lf_kf = vp9rs_core::loopfilter::LoopFilterTuning {
        sharpness: 4,
        delta_enabled: true,
        ref_deltas: [Some(4), None, None, None],
        mode_deltas: [None; 2],
    };
    let lf_p = vp9rs_core::loopfilter::LoopFilterTuning {
        sharpness: 3,
        delta_enabled: true,
        ref_deltas: [None, Some(-2), Some(4), None],
        mode_deltas: [Some(-4), Some(6)],
    };
    let (k0, r0) = encode_intra_keyframe_lossy_lf(&f0, cfg, lf_kf).unwrap();
    let (p1, r1) = encode_inter_frame_lossy_refs_lf(
        &f1,
        &r0.as_frame(),
        Some(&r0.as_frame()),
        None,
        [0, 1, 2],
        0x01,
        true,
        cfg,
        lf_p,
    )
    .unwrap();

    let frames: Vec<(u64, &[u8])> = vec![(0, &k0), (1, &p1)];
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &frames).unwrap();
    let ivf_path = "/tmp/vp9rs_lf_tuning.ivf";
    let yuv_ff = "/tmp/vp9rs_lf_tuning_ff.yuv";
    let yuv_vpx = "/tmp/vp9rs_lf_tuning_vpx.yuv";
    std::fs::write(ivf_path, &ivf).unwrap();
    decode_and_verify(ivf_path, yuv_ff, None, w, h);
    decode_and_verify(ivf_path, yuv_vpx, Some("libvpx-vp9"), w, h);

    let mut expected_rec = Vec::new();
    for r in [&r0, &r1] {
        expected_rec.extend_from_slice(&r.y);
        expected_rec.extend_from_slice(&r.u);
        expected_rec.extend_from_slice(&r.v);
    }
    let ff = std::fs::read(yuv_ff).unwrap();
    let vpx = std::fs::read(yuv_vpx).unwrap();
    let _ = std::fs::remove_file(ivf_path);
    let _ = std::fs::remove_file(yuv_ff);
    let _ = std::fs::remove_file(yuv_vpx);
    assert_eq!(ff, vpx, "ff vs libvpx mismatch lf tuning");
    assert_eq!(ff, expected_rec, "lf tuning rec drift vs ffmpeg");
}

fn average_planes(a: &[u8], b: &[u8]) -> Vec<u8> {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| ((u16::from(x) + u16::from(y) + 1) >> 1) as u8)
        .collect()
}

#[test]
fn lossy_hybrid_ref_mode_select_zero_drift_ffmpeg_and_libvpx() {
    let (w, h) = (192u32, 128u32);
    let (y0, u0, v0) = make_gradient(w, h);
    // Frame 2: distinct textured pattern so the 50/50 dissolve prediction is
    // strongly distinct from both single refs.
    let mut y2 = y0.clone();
    for r in 0..h as usize {
        for c in 0..w as usize {
            y2[r * w as usize + c] = (((r * 7 + c * 11) ^ (r / 8 * 19 + c / 8 * 23)) & 0xFF) as u8;
        }
    }
    // Frame 1 is an exact 50/50 dissolve between f0 and f2.
    let y1: Vec<u8> = y0
        .iter()
        .zip(y2.iter())
        .map(|(&a, &b)| ((u16::from(a) + u16::from(b) + 1) >> 1) as u8)
        .collect();
    let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
    let f1 = Yuv420Frame::new(w, h, &y1, &u0, &v0).unwrap();
    let f2 = Yuv420Frame::new(w, h, &y2, &u0, &v0).unwrap();

    let cfg = LossyConfig::new(64);
    let (k0, r0) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();
    // Hidden future ALTREF (f2) stored in slot 2.
    let (alt2, r2) = encode_inter_frame_lossy_refs_show(
        &f2,
        &r0.as_frame(),
        None,
        None,
        [0, 1, 2],
        0x04,
        false,
        cfg,
    )
    .unwrap();
    // Exact avg of the reconstructed refs so prediction matches decoded refs bit-exact.
    let y1e = average_planes(&r0.y, &r2.y);
    let u1e = average_planes(&r0.u, &r2.u);
    let v1e = average_planes(&r0.v, &r2.v);
    let f1_exact = Yuv420Frame::new(w, h, &y1e, &u1e, &v1e).unwrap();
    // Single-ref baseline for f1.
    let (p1_single, _) = encode_inter_frame_lossy_cfg(&f1_exact, &r0.as_frame(), cfg).unwrap();
    // Hybrid: per-block REFERENCE_MODE_SELECT, compound = (LAST + ALTREF + 1) >> 1.
    let (p1_hyb_exact, r1_exact) = encode_inter_frame_lossy_refs_hybrid(
        &f1_exact,
        &r0.as_frame(),
        None,
        &r2.as_frame(),
        [0, 1, 2],
        0x01,
        true,
        cfg,
    )
    .unwrap();
    eprintln!(
        "HYBRID 192x128 q=64: single={}B hybrid={}B ({:+.1}%)",
        p1_single.len(),
        p1_hyb_exact.len(),
        (p1_hyb_exact.len() as f64 - p1_single.len() as f64) * 100.0 / p1_single.len() as f64,
    );
    // Also encode a non-dissolve frame to exercise the single-ref branch selection.
    let (p1_hyb_dissolve, r1_dissolve) = encode_inter_frame_lossy_refs_hybrid(
        &f1,
        &r0.as_frame(),
        None,
        &r2.as_frame(),
        [0, 1, 2],
        0x01,
        true,
        cfg,
    )
    .unwrap();
    let show2 = build_show_existing_frame_packet(2).unwrap();
    for (tag, p1, r1) in [
        ("exact", &p1_hyb_exact, &r1_exact),
        ("dissolve", &p1_hyb_dissolve, &r1_dissolve),
    ] {
        let sf1 = vp9rs_core::superframe::build_superframe(&[&alt2, p1]).unwrap();
        let frames: Vec<(u64, &[u8])> = vec![(0, &k0), (1, &sf1), (2, &show2)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &frames).unwrap();
        let ivf_path = format!("/tmp/vp9rs_hybrid_{tag}.ivf");
        let yuv_ff = format!("/tmp/vp9rs_hybrid_{tag}_ff.yuv");
        let yuv_vpx = format!("/tmp/vp9rs_hybrid_{tag}_vpx.yuv");
        std::fs::write(&ivf_path, &ivf).unwrap();
        decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
        decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);
        let ff = std::fs::read(&yuv_ff).unwrap();
        let vpx = std::fs::read(&yuv_vpx).unwrap();
        let _ = std::fs::remove_file(&ivf_path);
        let _ = std::fs::remove_file(&yuv_ff);
        let _ = std::fs::remove_file(&yuv_vpx);
        let mut expected_rec = Vec::new();
        for r in [&r0, r1, &r2] {
            expected_rec.extend_from_slice(&r.y);
            expected_rec.extend_from_slice(&r.u);
            expected_rec.extend_from_slice(&r.v);
        }
        assert_eq!(ff, vpx, "ff vs libvpx mismatch hybrid ({tag})");
        assert_eq!(ff, expected_rec, "hybrid rec drift vs ffmpeg ({tag})");
    }
}

#[test]
fn lossy_compound_prediction_zero_drift_ffmpeg_and_libvpx() {
    let (w, h) = (192u32, 128u32);
    let (y0, u0, v0) = make_gradient(w, h);
    // Frame 2 has a distinct textured pattern so 50/50 dissolve is strongly distinct from f0.
    let mut y2 = y0.clone();
    for r in 0..h as usize {
        for c in 0..w as usize {
            y2[r * w as usize + c] = (((r * 7 + c * 11) ^ (r / 8 * 19 + c / 8 * 23)) & 0xFF) as u8;
        }
    }
    // Frame 1 is an exact 50/50 dissolve between f0 and f2.
    let y1: Vec<u8> = y0
        .iter()
        .zip(y2.iter())
        .map(|(&a, &b)| ((u16::from(a) + u16::from(b) + 1) >> 1) as u8)
        .collect();
    let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
    let f1 = Yuv420Frame::new(w, h, &y1, &u0, &v0).unwrap();
    let f2 = Yuv420Frame::new(w, h, &y2, &u0, &v0).unwrap();

    let cfg = LossyConfig::new(64);
    let (k0, r0) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();
    // Hidden future ALTREF (f2) stored in slot 2.
    let (alt2, r2) = encode_inter_frame_lossy_refs_show(
        &f2,
        &r0.as_frame(),
        None,
        None,
        [0, 1, 2],
        0x04,
        false,
        cfg,
    )
    .unwrap();
    // Use exact avg of reconstructed r0 and r2 so prediction matches decoded refs bit-exact.
    let y1_exact = average_planes(&r0.y, &r2.y);
    let u1_exact = average_planes(&r0.u, &r2.u);
    let v1_exact = average_planes(&r0.v, &r2.v);
    let f1_exact = Yuv420Frame::new(w, h, &y1_exact, &u1_exact, &v1_exact).unwrap();
    // Single-ref baseline for f1.
    let (p1_single, _) = encode_inter_frame_lossy_cfg(&f1_exact, &r0.as_frame(), cfg).unwrap();
    // Compound prediction for f1 blending LAST/GOLDEN (f0) with ALTREF (f2).
    let (p1_comp_exact, r1_exact) = encode_inter_frame_lossy_compound(
        &f1_exact,
        &r0.as_frame(),
        &r0.as_frame(),
        &r2.as_frame(),
        [0, 1, 2],
        0x01,
        cfg,
    )
    .unwrap();
    assert!(
        p1_comp_exact.len() < p1_single.len(),
        "compound exact ({}) should beat single-ref ({}) on 50/50 dissolve",
        p1_comp_exact.len(),
        p1_single.len()
    );
    let (p1_single_dissolve, _) = encode_inter_frame_lossy_cfg(&f1, &r0.as_frame(), cfg).unwrap();
    let (p1_comp_dissolve, r1_dissolve) = encode_inter_frame_lossy_compound(
        &f1,
        &r0.as_frame(),
        &r0.as_frame(),
        &r2.as_frame(),
        [0, 1, 2],
        0x01,
        cfg,
    )
    .unwrap();
    assert!(
        p1_comp_dissolve.len() < p1_single_dissolve.len(),
        "compound dissolve ({}) should beat single-ref ({}) on 50/50 dissolve",
        p1_comp_dissolve.len(),
        p1_single_dissolve.len()
    );
    eprintln!(
        "COMPOUND 192x128 q=64: exact single={}B comp={}B ({:.1}%) | dissolve single={}B comp={}B ({:.1}%)",
        p1_single.len(),
        p1_comp_exact.len(),
        (p1_comp_exact.len() as f64 - p1_single.len() as f64) * 100.0 / p1_single.len() as f64,
        p1_single_dissolve.len(),
        p1_comp_dissolve.len(),
        (p1_comp_dissolve.len() as f64 - p1_single_dissolve.len() as f64) * 100.0
            / p1_single_dissolve.len() as f64,
    );
    let show2 = build_show_existing_frame_packet(2).unwrap();
    for (tag, p1, r1) in [
        ("exact", &p1_comp_exact, &r1_exact),
        ("dissolve", &p1_comp_dissolve, &r1_dissolve),
    ] {
        let sf1 = vp9rs_core::superframe::build_superframe(&[&alt2, p1]).unwrap();
        let frames: Vec<(u64, &[u8])> = vec![(0, &k0), (1, &sf1), (2, &show2)];
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &frames).unwrap();
        let ivf_path = format!("/tmp/vp9rs_compound_{tag}.ivf");
        let yuv_ff = format!("/tmp/vp9rs_compound_{tag}_ff.yuv");
        let yuv_vpx = format!("/tmp/vp9rs_compound_{tag}_vpx.yuv");
        std::fs::write(&ivf_path, &ivf).unwrap();
        decode_and_verify(&ivf_path, &yuv_ff, None, w, h);
        decode_and_verify(&ivf_path, &yuv_vpx, Some("libvpx-vp9"), w, h);
        let ff = std::fs::read(&yuv_ff).unwrap();
        let vpx = std::fs::read(&yuv_vpx).unwrap();
        let _ = std::fs::remove_file(&ivf_path);
        let _ = std::fs::remove_file(&yuv_ff);
        let _ = std::fs::remove_file(&yuv_vpx);
        let mut expected_rec = Vec::new();
        for r in [&r0, r1, &r2] {
            expected_rec.extend_from_slice(&r.y);
            expected_rec.extend_from_slice(&r.u);
            expected_rec.extend_from_slice(&r.v);
        }
        assert_eq!(ff, vpx, "ff vs libvpx mismatch compound ({tag})");
        assert_eq!(ff, expected_rec, "compound rec drift vs ffmpeg ({tag})");
    }
}

#[test]
fn lossy_two_tile_columns_zero_drift_ffmpeg_and_libvpx() {
    for (w, h) in [(512u32, 256u32), (1280u32, 720u32)] {
        let (y0, u0, v0) = make_gradient(w, h);
        let (y1, u1, v1) = make_color_bars(w, h);
        let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let mut cfg = LossyConfig::new(96);
        cfg.fast_me = true;
        cfg.subpel_me = true;
        cfg.adaptive_split = true;
        let (k, krec) = encode_intra_keyframe_lossy_tiled(&f0, cfg, 1).unwrap();
        let (p, prec) = encode_inter_frame_lossy_tiled(&f1, &krec.as_frame(), cfg, 1).unwrap();
        let ivf = mux_ivf(
            w as u16,
            h as u16,
            30,
            1,
            &[(0, k.as_slice()), (1, p.as_slice())],
        )
        .unwrap();
        let ip = format!("/tmp/vp9rs_2tile_{w}x{h}.ivf");
        let fp = format!("/tmp/vp9rs_2tile_{w}x{h}_ff.yuv");
        let vp = format!("/tmp/vp9rs_2tile_{w}x{h}_vpx.yuv");
        std::fs::write(&ip, &ivf).unwrap();
        decode_and_verify(&ip, &fp, None, w, h);
        decode_and_verify(&ip, &vp, Some("libvpx-vp9"), w, h);
        let ff = std::fs::read(&fp).unwrap();
        let vpx = std::fs::read(&vp).unwrap();
        let _ = std::fs::remove_file(&ip);
        let _ = std::fs::remove_file(&fp);
        let _ = std::fs::remove_file(&vp);
        let mut expected = Vec::new();
        for r in [&krec, &prec] {
            expected.extend_from_slice(&r.y);
            expected.extend_from_slice(&r.u);
            expected.extend_from_slice(&r.v);
        }
        assert_eq!(ff, vpx, "ff vs libvpx mismatch 2-tile {w}x{h}");
        assert_eq!(ff, expected, "2-tile rec drift {w}x{h}");
    }
}

#[test]
fn lossy_variance_aq_zero_drift_ffmpeg_and_libvpx() {
    for (w, h) in [(512u32, 256u32), (1280u32, 720u32)] {
        let (mut y0, u0, v0) = make_gradient(w, h);
        // Add a high-variance checkerboard patch on the right half so all 4 segments trigger.
        for r in 0..h as usize {
            for c in (w as usize / 2)..(w as usize) {
                if ((r / 2) + (c / 2)) % 2 == 0 {
                    y0[r * w as usize + c] = 235;
                } else {
                    y0[r * w as usize + c] = 16;
                }
            }
        }
        let (y1, u1, v1) = make_color_bars(w, h);
        let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let mut cfg = LossyConfig::new(96);
        cfg.fast_me = true;
        cfg.subpel_me = true;
        cfg.adaptive_split = true;
        let (k, krec) = encode_intra_keyframe_lossy_aq(&f0, cfg, 32).unwrap();
        let (p, prec) = encode_inter_frame_lossy_aq(&f1, &krec.as_frame(), cfg, 32).unwrap();
        let ivf = mux_ivf(
            w as u16,
            h as u16,
            30,
            1,
            &[(0, k.as_slice()), (1, p.as_slice())],
        )
        .unwrap();
        let ip = format!("/tmp/vp9rs_aq_{w}x{h}.ivf");
        let fp = format!("/tmp/vp9rs_aq_{w}x{h}_ff.yuv");
        let vp = format!("/tmp/vp9rs_aq_{w}x{h}_vpx.yuv");
        std::fs::write(&ip, &ivf).unwrap();
        decode_and_verify(&ip, &fp, None, w, h);
        decode_and_verify(&ip, &vp, Some("libvpx-vp9"), w, h);
        let ff = std::fs::read(&fp).unwrap();
        let vpx = std::fs::read(&vp).unwrap();
        let _ = std::fs::remove_file(&ip);
        let _ = std::fs::remove_file(&fp);
        let _ = std::fs::remove_file(&vp);
        let mut expected = Vec::new();
        for r in [&krec, &prec] {
            expected.extend_from_slice(&r.y);
            expected.extend_from_slice(&r.u);
            expected.extend_from_slice(&r.v);
        }
        assert_eq!(ff, vpx, "ff vs libvpx mismatch AQ {w}x{h}");
        assert_eq!(ff, expected, "AQ rec drift {w}x{h}");
    }
}

#[test]
fn lossy_intra_modes_with_subpel_and_aq_zero_drift() {
    for (w, h) in [(512u32, 256u32), (1280u32, 720u32)] {
        let (mut y0, u0, v0) = make_gradient(w, h);
        for r in 0..h as usize {
            for c in (w as usize / 2)..(w as usize) {
                y0[r * w as usize + c] = if ((r / 2) + (c / 2)) % 2 == 0 {
                    235
                } else {
                    16
                };
            }
        }
        let (y1, u1, v1) = make_color_bars(w, h);
        let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let mut cfg = LossyConfig::new(108);
        cfg.intra_modes = true;
        cfg.fast_me = true;
        cfg.subpel_me = true;
        cfg.adaptive_split = true;
        cfg.adaptive_probs = true;
        let (k, krec) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();
        let (p, prec) = encode_inter_frame_lossy_cfg(&f1, &krec.as_frame(), cfg).unwrap();
        let ivf = mux_ivf(
            w as u16,
            h as u16,
            30,
            1,
            &[(0, k.as_slice()), (1, p.as_slice())],
        )
        .unwrap();
        let ip = format!("/tmp/vp9rs_intra_aq_{w}x{h}.ivf");
        let fp = format!("/tmp/vp9rs_intra_aq_{w}x{h}_ff.yuv");
        let vp = format!("/tmp/vp9rs_intra_aq_{w}x{h}_vpx.yuv");
        std::fs::write(&ip, &ivf).unwrap();
        decode_and_verify(&ip, &fp, None, w, h);
        decode_and_verify(&ip, &vp, Some("libvpx-vp9"), w, h);
        let ff = std::fs::read(&fp).unwrap();
        let vpx = std::fs::read(&vp).unwrap();
        let _ = std::fs::remove_file(&ip);
        let _ = std::fs::remove_file(&fp);
        let _ = std::fs::remove_file(&vp);
        let mut expected = Vec::new();
        for r in [&krec, &prec] {
            expected.extend_from_slice(&r.y);
            expected.extend_from_slice(&r.u);
            expected.extend_from_slice(&r.v);
        }
        assert_eq!(ff, vpx, "ff vs libvpx mismatch intra+AQ {w}x{h}");
        assert_eq!(ff, expected, "intra+AQ rec drift {w}x{h}");
    }
}

#[test]
fn lossy_delta_q_uv_zero_drift_ffmpeg_and_libvpx() {
    for (w, h) in [(512u32, 256u32), (1280u32, 720u32)] {
        let (y0, u0, v0) = make_gradient(w, h);
        let (y1, u1, v1) = make_color_bars(w, h);
        let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let mut cfg = LossyConfig::new(108);
        cfg.fast_me = true;
        cfg.subpel_me = true;
        cfg.adaptive_split = true;
        let (k, krec) = encode_intra_keyframe_lossy_chroma(&f0, cfg, 16, -8, -12).unwrap();
        let (p, prec) =
            encode_inter_frame_lossy_chroma(&f1, &krec.as_frame(), cfg, 16, -8, -12).unwrap();
        let ivf = mux_ivf(
            w as u16,
            h as u16,
            30,
            1,
            &[(0, k.as_slice()), (1, p.as_slice())],
        )
        .unwrap();
        let ip = format!("/tmp/vp9rs_dquv_{w}x{h}.ivf");
        let fp = format!("/tmp/vp9rs_dquv_{w}x{h}_ff.yuv");
        let vp = format!("/tmp/vp9rs_dquv_{w}x{h}_vpx.yuv");
        std::fs::write(&ip, &ivf).unwrap();
        decode_and_verify(&ip, &fp, None, w, h);
        decode_and_verify(&ip, &vp, Some("libvpx-vp9"), w, h);
        let ff = std::fs::read(&fp).unwrap();
        let vpx = std::fs::read(&vp).unwrap();
        let _ = std::fs::remove_file(&ip);
        let _ = std::fs::remove_file(&fp);
        let _ = std::fs::remove_file(&vp);
        let mut expected = Vec::new();
        for r in [&krec, &prec] {
            expected.extend_from_slice(&r.y);
            expected.extend_from_slice(&r.u);
            expected.extend_from_slice(&r.v);
        }
        assert_eq!(ff, vpx, "ff vs libvpx mismatch delta_q_uv {w}x{h}");
        assert_eq!(ff, expected, "delta_q_uv rec drift {w}x{h}");
    }
}

#[test]
fn lossy_two_tile_chroma_2pass_zero_drift_ffmpeg_and_libvpx() {
    for (w, h) in [(512u32, 256u32), (1280u32, 720u32)] {
        let (y0, u0, v0) = make_gradient(w, h);
        let (y1, u1, v1) = make_color_bars(w, h);
        let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let mut cfg = LossyConfig::new(108);
        cfg.fast_me = true;
        cfg.subpel_me = true;
        cfg.adaptive_split = true;
        let (k, krec) = encode_intra_keyframe_lossy_tiled_chroma(&f0, cfg, 1, -12, -12).unwrap();
        let (p, prec) =
            encode_inter_frame_lossy_tiled_chroma(&f1, &krec.as_frame(), cfg, 1, -12, -12).unwrap();
        let ivf = mux_ivf(
            w as u16,
            h as u16,
            30,
            1,
            &[(0, k.as_slice()), (1, p.as_slice())],
        )
        .unwrap();
        let ip = format!("/tmp/vp9rs_2t_uv_{w}x{h}.ivf");
        let fp = format!("/tmp/vp9rs_2t_uv_{w}x{h}_ff.yuv");
        let vp = format!("/tmp/vp9rs_2t_uv_{w}x{h}_vpx.yuv");
        std::fs::write(&ip, &ivf).unwrap();
        decode_and_verify(&ip, &fp, None, w, h);
        decode_and_verify(&ip, &vp, Some("libvpx-vp9"), w, h);
        let ff = std::fs::read(&fp).unwrap();
        let vpx = std::fs::read(&vp).unwrap();
        let _ = std::fs::remove_file(&ip);
        let _ = std::fs::remove_file(&fp);
        let _ = std::fs::remove_file(&vp);
        let mut expected = Vec::new();
        for r in [&krec, &prec] {
            expected.extend_from_slice(&r.y);
            expected.extend_from_slice(&r.u);
            expected.extend_from_slice(&r.v);
        }
        assert_eq!(ff, vpx, "ff vs libvpx mismatch 2-tile chroma {w}x{h}");
        assert_eq!(ff, expected, "2-tile chroma rec drift {w}x{h}");
    }
}

#[test]
fn lossy_two_tile_tx_select_zero_drift_ffmpeg_and_libvpx() {
    for (w, h) in [(512u32, 256u32), (1280u32, 720u32)] {
        let (y0, u0, v0) = make_gradient(w, h);
        let (y1, u1, v1) = make_color_bars(w, h);
        let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let mut cfg = LossyConfig::new(116);
        cfg.fast_me = true;
        cfg.subpel_me = true;
        cfg.adaptive_split = true;
        cfg.tx_select = true;
        let (k, krec) = encode_intra_keyframe_lossy_tiled_chroma(&f0, cfg, 1, -12, -12).unwrap();
        let (p, prec) =
            encode_inter_frame_lossy_tiled_chroma(&f1, &krec.as_frame(), cfg, 1, -12, -12).unwrap();
        let ivf = mux_ivf(
            w as u16,
            h as u16,
            30,
            1,
            &[(0, k.as_slice()), (1, p.as_slice())],
        )
        .unwrap();
        let ip = format!("/tmp/vp9rs_2t_txsel_{w}x{h}.ivf");
        let fp = format!("/tmp/vp9rs_2t_txsel_{w}x{h}_ff.yuv");
        let vp = format!("/tmp/vp9rs_2t_txsel_{w}x{h}_vpx.yuv");
        std::fs::write(&ip, &ivf).unwrap();
        decode_and_verify(&ip, &fp, None, w, h);
        decode_and_verify(&ip, &vp, Some("libvpx-vp9"), w, h);
        let ff = std::fs::read(&fp).unwrap();
        let vpx = std::fs::read(&vp).unwrap();
        let _ = std::fs::remove_file(&ip);
        let _ = std::fs::remove_file(&fp);
        let _ = std::fs::remove_file(&vp);
        let mut expected = Vec::new();
        for r in [&krec, &prec] {
            expected.extend_from_slice(&r.y);
            expected.extend_from_slice(&r.u);
            expected.extend_from_slice(&r.v);
        }
        assert_eq!(ff, vpx, "ff vs libvpx mismatch 2-tile tx_select {w}x{h}");
        assert_eq!(ff, expected, "2-tile tx_select rec drift {w}x{h}");
    }
}

#[test]
fn rect_mv_ref_intra_neighbors_match_libvpx_all_6_sizes() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    use vp9rs_core::encoder::__rect_test_hooks::{PartitionChoice, RectHookGuard};

    let guard = RectHookGuard::new();
    let w = 128u32;
    let h = 128u32;
    let wu = w as usize;
    let hu = h as usize;
    let mut y0 = vec![128u8; wu * hu];
    for r in 0..hu {
        for c in 0..wu {
            y0[r * wu + c] = (((c * 5 + r * 3) ^ ((c >> 2) * 13)) & 0xFF) as u8;
        }
    }
    let u0 = vec![128u8; wu * hu / 4];
    let v0 = vec![128u8; wu * hu / 4];
    let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
    let cfg = LossyConfig {
        q_idx: 80,
        tx_8x8: true,
        tx_16x16: false,
        tx_32x32: false,
        tx_select: false,
        intra_modes: false,
        adaptive_split: false,
        split_8x8: false,
        loop_filter_level: 0,
        adaptive_probs: false,
        inter_me: true,
        subpel_me: false,
        fast_me: true,
    };
    let (pk, rk) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();

    let check_vpx = |pp: &[u8]| -> bool {
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &[(0, &pk), (1, pp)]).unwrap();
        let mut child = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-c:v",
                "libvpx-vp9",
                "-f",
                "ivf",
                "-i",
                "pipe:0",
                "-f",
                "null",
                "-",
            ])
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.as_mut().unwrap().write_all(&ivf).unwrap();
        drop(child.stdin.take());
        let out = child.wait_with_output().unwrap();
        out.status.success() && out.stderr.is_empty()
    };

    let cases: &[(&str, usize, usize, PartitionChoice, usize)] = &[
        ("64X32", 8, 4, PartitionChoice::Horz, 8),
        ("32X64", 4, 8, PartitionChoice::Vert, 8),
        ("32X16", 4, 2, PartitionChoice::Horz, 4),
        ("16X32", 2, 4, PartitionChoice::Vert, 4),
        ("16X8", 2, 1, PartitionChoice::Horz, 2),
        ("8X16", 1, 2, PartitionChoice::Vert, 2),
    ];
    for &(name, bw, bh, ch, fbs) in cases {
        guard.set_rect_at(Some((8, 8, fbs, ch)));
        for dc in 0..bw {
            guard.set_split_sb(Some((0, 8)));
            guard.set_intra_at(Some((7, 8 + dc)));
            let (pp, _) = encode_inter_frame_lossy_cfg(&f0, &rk.as_frame(), cfg).unwrap();
            assert!(
                check_vpx(&pp),
                "libvpx rejected {name} with INTRA neighbor above at dc={dc}"
            );
        }
        for dr in 0..bh {
            guard.set_split_sb(Some((8, 0)));
            guard.set_intra_at(Some((8 + dr, 7)));
            let (pp, _) = encode_inter_frame_lossy_cfg(&f0, &rk.as_frame(), cfg).unwrap();
            assert!(
                check_vpx(&pp),
                "libvpx rejected {name} with INTRA neighbor left at dr={dr}"
            );
        }
    }
}

#[test]
fn rect_partitions_all_6_sizes_zero_drift_ffmpeg_and_libvpx() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    use vp9rs_core::encoder::__rect_test_hooks::RectHookGuard;

    let guard = RectHookGuard::new();
    guard.set_rect_pattern(true);

    let cfg = LossyConfig {
        q_idx: 80,
        tx_8x8: true,
        tx_16x16: true,
        tx_32x32: true,
        tx_select: true,
        intra_modes: true,
        adaptive_split: true,
        split_8x8: false,
        loop_filter_level: 24,
        adaptive_probs: true,
        inter_me: true,
        subpel_me: true,
        fast_me: false,
    };

    for &(w, h, tiles) in &[
        (256u32, 256u32, 0u8),
        (256u32, 120u32, 0u8),
        (256u32, 120u32, 1u8),
    ] {
        let wu = w as usize;
        let hu = h as usize;
        let uv_w = w.div_ceil(2) as usize;
        let uv_h = h.div_ceil(2) as usize;

        let make_frame = |shift: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let mut y = vec![0u8; wu * hu];
            let mut u = vec![128u8; uv_w * uv_h];
            let mut v = vec![128u8; uv_w * uv_h];
            for r in 0..hu {
                for c in 0..wu {
                    let x = c + shift * 5;
                    let yy = r + shift * 3;
                    y[r * wu + c] =
                        (((x * 5 + yy * 3) ^ ((x >> 2) * 17) ^ ((yy >> 3) * 31)) & 0xFF) as u8;
                }
            }
            for r in 0..uv_h {
                for c in 0..uv_w {
                    u[r * uv_w + c] = (((c * 7 + r * 5 + shift * 11) % 200) + 28) as u8;
                    v[r * uv_w + c] = (((c * 3 + r * 11 + shift * 13) % 200) + 28) as u8;
                }
            }
            (y, u, v)
        };

        let (y0, u0, v0) = make_frame(0);
        let (y1, u1, v1) = make_frame(1);
        let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();

        let (pkt_k, rec_k) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();
        let (pkt_p, rec_p) = if tiles == 1 {
            encode_inter_frame_lossy_tiled_chroma(&f1, &rec_k.as_frame(), cfg, 0, 0, 0).unwrap()
        } else {
            encode_inter_frame_lossy_cfg(&f1, &rec_k.as_frame(), cfg).unwrap()
        };

        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &[(0, &pkt_k), (1, &pkt_p)]).unwrap();
        let decode = |dec: Option<&str>| -> Vec<u8> {
            let mut cmd = Command::new("ffmpeg");
            cmd.args(["-hide_banner", "-loglevel", "error"]);
            if let Some(d) = dec {
                cmd.args(["-c:v", d]);
            }
            cmd.args([
                "-f", "ivf", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1",
            ]);
            let mut child = cmd
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("ffmpeg must be installed");
            child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(&ivf)
                .expect("write ivf to ffmpeg stdin");
            drop(child.stdin.take());
            let out = child.wait_with_output().expect("wait on ffmpeg");
            assert!(
                out.status.success(),
                "ffmpeg decode failed for {dec:?}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            out.stdout
        };
        let ff = decode(None);
        let vpx = decode(Some("libvpx-vp9"));

        let mut expected = Vec::new();
        for rec in [&rec_k, &rec_p] {
            expected.extend_from_slice(&rec.y);
            expected.extend_from_slice(&rec.u);
            expected.extend_from_slice(&rec.v);
        }
        assert_eq!(ff, vpx, "rect {w}x{h} t={tiles}: ffmpeg vs libvpx mismatch");
        let diffs: Vec<_> = ff
            .iter()
            .zip(&expected)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .take(8)
            .map(|(i, (a, b))| (i, *a, *b))
            .collect();
        assert!(
            diffs.is_empty(),
            "rect {w}x{h} t={tiles}: rec drift: {diffs:?}"
        );
    }
}

#[test]
fn lossy_hybrid_nonzeromv_compound_tx16_32_zero_drift_ffmpeg_and_libvpx() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let (w, h) = (320u32, 192u32);
    let (wu, hu) = (w as usize, h as usize);
    let (uvw, uvh) = (wu / 2, hu / 2);
    let make_scene = |t: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut y = vec![0u8; wu * hu];
        let mut u = vec![128u8; uvw * uvh];
        let mut v = vec![128u8; uvw * uvh];
        for r in 0..hu {
            for c in 0..wu {
                // Moving foreground + moving background + crossfade region to trigger
                // ZEROMV, NEARESTMV, NEARMV, NEWMV, and joint mv1 compound across TX sizes.
                let bg = (((c + t * 2) * 3 + (r + t) * 5) & 0xFF) as u16;
                let fg = ((((c + 64 - t * 3) * 7) ^ ((r + t * 2) * 11)) & 0xFF) as u16;
                y[r * wu + c] = if r < 64 {
                    bg as u8
                } else if r < 128 {
                    ((bg + fg + 1) >> 1) as u8
                } else {
                    fg as u8
                };
            }
        }
        for r in 0..uvh {
            for c in 0..uvw {
                u[r * uvw + c] = (80 + ((c * 3 + r * 2 + t * 4) % 96)) as u8;
                v[r * uvw + c] = (96 + ((c * 5 + r * 3 + t * 5) % 96)) as u8;
            }
        }
        (y, u, v)
    };

    let mut cfg = LossyConfig::new(96);
    cfg.tx_select = true;
    cfg.tx_32x32 = true;
    cfg.subpel_me = true;
    cfg.fast_me = true;
    cfg.adaptive_split = true;

    let frames_raw: Vec<_> = (0..6).map(make_scene).collect();
    let f0 = Yuv420Frame::new(w, h, &frames_raw[0].0, &frames_raw[0].1, &frames_raw[0].2).unwrap();
    let f5 = Yuv420Frame::new(w, h, &frames_raw[5].0, &frames_raw[5].1, &frames_raw[5].2).unwrap();
    let (k_pkt, k_rec) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();

    // Hidden lookahead ALTREF for frame 5 into slot 2, bundled with frame 1 into a superframe.
    let (alt_pkt, alt_rec, _) = encode_inter_frame_lossy_refs_show_state(
        &f5,
        &k_rec.as_frame(),
        None,
        None,
        [0, 1, 2],
        0x04,
        false,
        cfg,
        None,
    )
    .unwrap();

    let mut pkts: Vec<Vec<u8>> = vec![k_pkt];
    let mut expected = Vec::new();
    expected.extend_from_slice(&k_rec.y);
    expected.extend_from_slice(&k_rec.u);
    expected.extend_from_slice(&k_rec.v);

    let mut prev_rec = k_rec.clone();
    let mut prev_state: Option<PrevFrameMiState> = None;
    for (idx, raw) in frames_raw.iter().enumerate().take(5).skip(1) {
        let cur = Yuv420Frame::new(w, h, &raw.0, &raw.1, &raw.2).unwrap();
        let (p_pkt, p_rec, st) = encode_inter_frame_lossy_refs_hybrid_state(
            &cur,
            &prev_rec.as_frame(),
            Some(&k_rec.as_frame()),
            &alt_rec.as_frame(),
            [0, 1, 2],
            0x01,
            true,
            cfg,
            if idx == 1 { None } else { prev_state.as_ref() },
        )
        .unwrap();
        let out_pkt = if idx == 1 {
            build_superframe(&[&alt_pkt, &p_pkt]).unwrap()
        } else {
            p_pkt
        };
        pkts.push(out_pkt);
        expected.extend_from_slice(&p_rec.y);
        expected.extend_from_slice(&p_rec.u);
        expected.extend_from_slice(&p_rec.v);
        prev_rec = p_rec;
        prev_state = Some(st);
    }
    pkts.push(build_show_existing_frame_packet(2).unwrap());
    expected.extend_from_slice(&alt_rec.y);
    expected.extend_from_slice(&alt_rec.u);
    expected.extend_from_slice(&alt_rec.v);

    let ivf_refs: Vec<(u64, &[u8])> = pkts
        .iter()
        .enumerate()
        .map(|(i, p)| (i as u64, p.as_slice()))
        .collect();
    let ivf = mux_ivf(w as u16, h as u16, 30, 1, &ivf_refs).unwrap();

    for dec in [None, Some("libvpx-vp9")] {
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-hide_banner", "-loglevel", "error"]);
        if let Some(d) = dec {
            cmd.args(["-c:v", d]);
        }
        cmd.args([
            "-f", "ivf", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1",
        ]);
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("ffmpeg must be installed");
        child.stdin.as_mut().unwrap().write_all(&ivf).unwrap();
        drop(child.stdin.take());
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success() && out.stderr.is_empty(),
            "decode {dec:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            out.stdout, expected,
            "hybrid non-ZEROMV compound drift on {dec:?}"
        );
    }
}
