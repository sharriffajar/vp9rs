//! Regression tests covering findings from the 2026-12-29 independent audit of `vp9rs-core`.

use vp9rs_core::backend::{
    read_aligned_rgba_to_yuva420, CpuAnalysisBackend, PackedCoeffBuffer, PackedFrameAnalysis,
    PACKED_COEFF_MAGIC,
};
use vp9rs_core::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn fill(&mut self, buf: &mut [u8]) {
        for b in buf {
            *b = self.next() as u8;
        }
    }
}

fn noise_planes(w: u32, h: u32, seed: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut rng = Rng(seed | 1);
    let (yl, uvl) = (
        w as usize * h as usize,
        (w.div_ceil(2) * h.div_ceil(2)) as usize,
    );
    let mut y = vec![0u8; yl];
    let mut u = vec![0u8; uvl];
    let mut v = vec![0u8; uvl];
    rng.fill(&mut y);
    rng.fill(&mut u);
    rng.fill(&mut v);
    (y, u, v)
}

fn planes(buf: &Yuv420Buf) -> Vec<u8> {
    let mut v = buf.y.clone();
    v.extend_from_slice(&buf.u);
    v.extend_from_slice(&buf.v);
    v
}

fn decode_and_compare(ivf: &[u8], decoder: &str, expect: &[u8]) -> std::result::Result<(), String> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "vp9rs_audit_{}_{}_{n}.ivf",
        decoder.replace('-', "_"),
        std::process::id()
    ));
    std::fs::write(&path, ivf).unwrap();
    let out = std::process::Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-c:v", decoder, "-i"])
        .arg(&path)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
        .output()
        .expect("ffmpeg must be installed");
    let _ = std::fs::remove_file(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() || !stderr.is_empty() {
        return Err(format!(
            "{decoder}: status={:?} stderr={stderr}",
            out.status.code()
        ));
    }
    if out.stdout.len() != expect.len() {
        return Err(format!(
            "{decoder}: decoded {} bytes, want {}",
            out.stdout.len(),
            expect.len()
        ));
    }
    let diff = out
        .stdout
        .iter()
        .zip(expect.iter())
        .filter(|(a, b)| a != b)
        .count();
    if diff != 0 {
        return Err(format!(
            "{decoder}: {diff} differing bytes out of {}",
            expect.len()
        ));
    }
    Ok(())
}

// H1: WebM inspector bounds and recursion depth limit
#[test]
fn h1_webm_inspector_rejects_inverted_slices_and_deep_nesting() {
    let b12: [u8; 12] = [
        0x1A, 0x45, 0xDF, 0xA3, 0x80, 0x18, 0x53, 0x80, 0x67, 0x81, 0xAE, 0xFF,
    ];
    assert!(inspect_webm_summary(&b12).is_err());

    let b19: [u8; 19] = [
        0x1A, 0x45, 0xDF, 0xA3, 0x80, 0x1F, 0x43, 0xB6, 0x75, 0x89, 0xA0, 0x86, 0x75, 0xA1, 0x83,
        0xA6, 0x81, 0xEE, 0x81,
    ];
    assert!(inspect_webm_summary(&b19).is_err());

    let depth = 50_000usize;
    let mut v: Vec<u8> = vec![0x1A, 0x45, 0xDF, 0xA3, 0x80];
    for k in 0..depth {
        let size = (depth - 1 - k) * 9 + 2;
        v.extend_from_slice(&[0xAE, 0x01]);
        for i in 0..7 {
            v.push(((size >> (8 * (6 - i))) & 0xFF) as u8);
        }
    }
    v.extend_from_slice(&[0, 0]);
    assert!(inspect_webm_summary(&v).is_err());
}

// H2: tx_select + subpel_me must never overflow or index out of bounds
#[test]
fn h2_tx_select_subpel_inter_clamps_mv_safely() {
    for (w, h) in [(17u32, 9u32), (1919u32, 1079u32)] {
        let seed = ((w as u64) << 32) ^ (h as u64);
        let (y0, u0, v0) = noise_planes(w, h, seed);
        let (y1, u1, v1) = noise_planes(w, h, seed ^ 0xA5A5);
        let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
        let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
        let mut cfg = LossyConfig::new(64);
        cfg.tx_select = true;
        cfg.subpel_me = true;
        let (_, rec) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();
        let (pkt, _) = encode_inter_frame_lossy_cfg(&f1, &rec.as_frame(), cfg).unwrap();
        assert!(!pkt.is_empty());
    }
}

// H3: width > 4096 rejected cleanly until multi-tile encoding exists
#[test]
fn h3_width_over_4096_rejected() {
    let (w, h) = (4097u32, 8u32);
    let (y, u, v) = noise_planes(w, h, 1);
    let f = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
    assert!(encode_intra_keyframe(&f).is_err());
    assert!(encode_intra_keyframe_lossy_cfg(&f, LossyConfig::new(64)).is_err());
    assert!(encode_inter_frame(&f, &f).is_err());
}

// H4: adaptive_split=false on non-SB-aligned edge frames stays bit-exact
#[test]
fn h4_adaptive_split_false_edge_frame_zero_drift() {
    let (w, h) = (100u32, 70u32);
    let (y0, u0, v0) = noise_planes(w, h, 2);
    let (y1, u1, v1) = noise_planes(w, h, 3);
    let f0 = Yuv420Frame::new(w, h, &y0, &u0, &v0).unwrap();
    let f1 = Yuv420Frame::new(w, h, &y1, &u1, &v1).unwrap();
    let mut cfg = LossyConfig::new(64);
    cfg.adaptive_split = false;
    let (k, krec) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();
    let (i, irec) = encode_inter_frame_lossy_cfg(&f1, &krec.as_frame(), cfg).unwrap();
    let ivf = mux_ivf(
        w as u16,
        h as u16,
        30,
        1,
        &[(0, k.as_slice()), (1, i.as_slice())],
    )
    .unwrap();
    let mut expect = planes(&krec);
    expect.extend_from_slice(&planes(&irec));
    for d in ["vp9", "libvpx-vp9"] {
        decode_and_compare(&ivf, d, &expect).unwrap_or_else(|e| panic!("{e}"));
    }
}

// H5: tx_8x8=false + intra_modes=true rejected cleanly
#[test]
fn h5_tx4x4_intra_modes_rejected() {
    let (w, h) = (64u32, 64u32);
    let (y, u, v) = noise_planes(w, h, 11);
    let f = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
    let mut cfg = LossyConfig::new(64);
    cfg.tx_8x8 = false;
    cfg.intra_modes = true;
    assert!(encode_intra_keyframe_lossy_cfg(&f, cfg).is_err());
}

// H6: subpel_me intermediate clipping matches libvpx uint8_t temp[] on noisy half-pel motion
#[test]
fn h6_subpel_me_noise_halfpel_zero_drift() {
    for (w, h) in [(64u32, 64u32), (130u32, 130u32)] {
        let (y0, u, v) = noise_planes(w, h, 7);
        let mut y1 = y0.clone();
        for r in 1..h as usize {
            for c in 0..w as usize {
                y1[r * w as usize + c] = ((u16::from(y0[(r - 1) * w as usize + c])
                    + u16::from(y0[r * w as usize + c])
                    + 1)
                    >> 1) as u8;
            }
        }
        let f0 = Yuv420Frame::new(w, h, &y0, &u, &v).unwrap();
        let f1 = Yuv420Frame::new(w, h, &y1, &u, &v).unwrap();
        let mut cfg = LossyConfig::new(64);
        cfg.subpel_me = true;
        let (k, krec) = encode_intra_keyframe_lossy_cfg(&f0, cfg).unwrap();
        let (i, irec) = encode_inter_frame_lossy_cfg(&f1, &krec.as_frame(), cfg).unwrap();
        let ivf = mux_ivf(
            w as u16,
            h as u16,
            30,
            1,
            &[(0, k.as_slice()), (1, i.as_slice())],
        )
        .unwrap();
        let mut expect = planes(&krec);
        expect.extend_from_slice(&planes(&irec));
        for d in ["vp9", "libvpx-vp9"] {
            decode_and_compare(&ivf, d, &expect).unwrap_or_else(|e| panic!("{e}"));
        }
    }
}

// M1: parse_uncompressed_header without ctx rejects frame_size_with_refs
#[test]
fn m1_parse_inter_without_ctx_returns_err() {
    let (w, h) = (64u32, 64u32);
    let (y, u, v) = noise_planes(w, h, 99);
    let f = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
    let (kf, rec) = encode_intra_keyframe_lossy_cfg(&f, LossyConfig::new(64)).unwrap();
    let (inter, _) =
        encode_inter_frame_lossy_cfg(&f, &rec.as_frame(), LossyConfig::new(64)).unwrap();
    assert!(parse_uncompressed_header(&inter).is_err());
    let mut ctx = FrameSizeContext::default();
    let kf_hdr = parse_uncompressed_header(&kf).unwrap();
    ctx.update(&kf_hdr);
    let hdr = parse_uncompressed_header_with_ctx(&inter, Some(&ctx)).unwrap();
    assert_eq!((hdr.width, hdr.height), (w, h));
}

// M3: public-field validation gaps & to_analysis pre-allocation check
#[test]
fn m3_validation_gaps_return_err_without_panic() {
    let bad = Yuv420Frame {
        width: 64,
        height: 64,
        y: &[0u8; 3],
        u: &[0u8; 2],
        v: &[0u8; 2],
    };
    assert!(encode_intra_keyframe(&bad).is_err());

    let (w, h) = (64u32, 64u32);
    let (y, u, v) = noise_planes(w, h, 77);
    let f = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
    let mut backend = CpuAnalysisBackend;
    let (mut an, _) = backend
        .analyze_frame(&f, None, LossyConfig::new(64))
        .unwrap();
    an.splits.clear();
    assert!(an.validate().is_err());

    let mut desc = ZeroCopyFrameDesc::for_wgpu_rgba8(64, 64).unwrap();
    desc.planes[0].as_mut().unwrap().width = 1;
    desc.planes[0].as_mut().unwrap().height = 1;
    assert!(read_aligned_rgba_to_yuva420(&[128u8; 4], &desc).is_err());

    let n = 256usize * 1024;
    let mut bytes = Vec::with_capacity(16 + n * 4);
    bytes.extend_from_slice(&PACKED_COEFF_MAGIC);
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&(n as u32).to_le_bytes());
    bytes.extend_from_slice(&(n as u32).to_le_bytes());
    for _ in 0..n {
        bytes.extend_from_slice(&(3u32 << 20).to_le_bytes());
    }
    let coeffs = PackedCoeffBuffer::from_le_bytes(&bytes).unwrap();
    let pfa = PackedFrameAnalysis {
        width: 8,
        height: 8,
        is_keyframe: false,
        cfg: LossyConfig::new(64),
        mi_cols: 1,
        mi_rows: 1,
        splits: vec![],
        blocks: vec![],
        coeffs,
    };
    assert!(pfa.to_analysis().is_err());
}

// M4: zero frames and oversized dims rejected cleanly
#[test]
fn m4_webm_rejects_zero_frames_and_oversized_dims() {
    assert!(mux_webm_vp9(2, 2, 30, 1, false, &[]).is_err());
    for (w, h) in [(16385u32, 1u32), (u32::MAX, 2)] {
        assert!(WebmAlphaEncoder::new(w, h, 30, 1, 64, true).is_err());
        assert!(mux_webm_vp9(w, h, 30, 1, false, &[]).is_err());
    }
}

// M7: loop filter delta scaling (1 << (base >> 5)) at level >= 32
#[test]
fn m7_loop_filter_delta_scaled_at_level_ge_32() {
    let (w, h) = (64u32, 64u32);
    let (y, u, v) = noise_planes(w, h, 0x1234);
    let f = Yuv420Frame::new(w, h, &y, &u, &v).unwrap();
    for lvl in [40u8, 63u8] {
        let mut cfg = LossyConfig::new(64);
        cfg.loop_filter_level = lvl;
        let lf = LoopFilterTuning {
            sharpness: 0,
            delta_enabled: true,
            ref_deltas: [Some(if lvl == 63 { -20 } else { 10 }), None, None, None],
            mode_deltas: [None, None],
        };
        let (k, rec) = encode_intra_keyframe_lossy_lf(&f, cfg, lf).unwrap();
        let ivf = mux_ivf(w as u16, h as u16, 30, 1, &[(0, k.as_slice())]).unwrap();
        for d in ["vp9", "libvpx-vp9"] {
            decode_and_compare(&ivf, d, &planes(&rec)).unwrap_or_else(|e| panic!("{e}"));
        }
    }
}
