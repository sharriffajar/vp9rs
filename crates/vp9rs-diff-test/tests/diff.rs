use std::fs;
use std::path::PathBuf;
use std::process::Command;
use vp9rs::inspect_ivf_stream;
use vp9rs_core::{
    build_header_skeleton_keyframe, build_superframe, default_profile0_color, demux_ivf, mux_ivf,
    pack_webm_alpha_header, pair_alpha_packet, parse_compressed_header_info, parse_ivf_header,
    parse_superframe_index, parse_uncompressed_header, split_superframe, unpack_webm_alpha_header,
    write_uncompressed_header, BoolDecoder, BoolEncoder, ColorConfig, ColorRange, ColorSpace,
    FrameType, LoopFilterParams, QuantizationParams, SegmentationParams, UncompressedFrameHeader,
};

struct Xorshift64(u64);
impl Xorshift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("vp9rs_test_{}_{}", std::process::id(), name))
}

#[test]
fn bool_coder_roundtrip_exhaustive() {
    let mut rng = Xorshift64(0x9E37_79B9_7F4A_7C15);
    for trial in 0..200 {
        let n = (trial % 64) * 16 + 1;
        let mut syms = Vec::with_capacity(n);
        let mut enc = BoolEncoder::new();
        for i in 0..n {
            let prob = match trial % 5 {
                0 => 128,
                1 => 1,
                2 => 255,
                3 => ((i * 13) % 255 + 1) as u8,
                _ => ((rng.next() % 255) + 1) as u8,
            };
            let bit = match trial % 4 {
                0 => true,
                1 => false,
                2 => (i & 1) == 0,
                _ => (rng.next() & 1) != 0,
            };
            syms.push((prob, bit));
            enc.write_bool(prob, bit);
        }
        let lit_u16 = (rng.next() & 0xFFFF) as u32;
        let lit_s7 = ((rng.next() % 255) as i32) - 127;
        enc.write_lit(16, lit_u16);
        enc.write_signed_lit(7, lit_s7);

        let bytes = enc.finish();
        let mut bd = BoolDecoder::new(&bytes).unwrap();
        for (idx, &(prob, expected)) in syms.iter().enumerate() {
            let got = bd.read_bool(prob);
            assert_eq!(got, expected, "trial={trial} idx={idx} prob={prob}");
        }
        assert_eq!(bd.read_lit(16), lit_u16, "trial={trial} lit_u16");
        assert_eq!(bd.read_signed_lit(7), lit_s7, "trial={trial} lit_s7");
        assert!(!bd.is_overrun(), "trial={trial} overrun");
    }
}

#[test]
fn header_roundtrip_profiles_and_features() {
    let profiles = [
        (0, 8, ColorSpace::Bt601, 1, 1),
        (1, 8, ColorSpace::Rgb, 0, 0),
        (1, 8, ColorSpace::Bt709, 0, 0),
        (2, 10, ColorSpace::Bt2020, 1, 1),
        (3, 12, ColorSpace::Bt2020, 0, 0),
    ];

    for (profile, bit_depth, cs, sx, sy) in profiles {
        let mut seg = SegmentationParams {
            enabled: true,
            update_map: true,
            update_data: true,
            ..SegmentationParams::default()
        };
        seg.tree_probs[0] = Some(140);
        seg.features[0][0].enabled = true;
        seg.features[0][0].data = -12;

        let hdr = UncompressedFrameHeader {
            profile,
            show_existing_frame: false,
            frame_to_show_map_idx: 0,
            frame_type: FrameType::KeyFrame,
            show_frame: true,
            error_resilient_mode: false,
            intra_only: false,
            reset_frame_context: 0,
            color_config: ColorConfig {
                bit_depth,
                color_space: cs,
                color_range: if cs == ColorSpace::Rgb {
                    ColorRange::Full
                } else {
                    ColorRange::Limited
                },
                subsampling_x: sx,
                subsampling_y: sy,
            },
            refresh_frame_flags: 0xFF,
            ref_frame_idx: [0; 3],
            ref_frame_sign_bias: [false; 3],
            frame_size_from_ref: None,
            width: 640,
            height: 360,
            render_and_frame_size_different: true,
            render_width: 1280,
            render_height: 720,
            allow_high_precision_mv: false,
            interpolation_filter: vp9rs_core::InterpolationFilter::EightTap,
            refresh_frame_context: true,
            frame_parallel_decoding_mode: false,
            frame_context_idx: 2,
            loop_filter: LoopFilterParams {
                level: 20,
                sharpness: 3,
                delta_enabled: true,
                delta_update: true,
                ref_deltas: [Some(1), Some(0), Some(-1), Some(-1)],
                mode_deltas: [Some(0), Some(-2)],
            },
            quantizer: QuantizationParams {
                base_q_idx: 42,
                delta_q_y_dc: -3,
                delta_q_uv_dc: 2,
                delta_q_uv_ac: -1,
            },
            segmentation: seg,
            tile_cols_log2: 1,
            tile_rows_log2: 1,
            header_size_in_bytes: 19,
            uncompressed_header_bytes: 0,
        };

        let raw = write_uncompressed_header(&hdr).unwrap();
        let parsed = parse_uncompressed_header(&raw).unwrap();
        assert_eq!(parsed.profile, hdr.profile);
        assert_eq!(parsed.color_config, hdr.color_config);
        assert_eq!(parsed.width, 640);
        assert_eq!(parsed.height, 360);
        assert_eq!(parsed.render_width, 1280);
        assert_eq!(parsed.render_height, 720);
        assert_eq!(parsed.loop_filter, hdr.loop_filter);
        assert_eq!(parsed.quantizer, hdr.quantizer);
        assert_eq!(parsed.segmentation, hdr.segmentation);
        assert_eq!(parsed.tile_cols_log2, 1);
        assert_eq!(parsed.tile_rows_log2, 1);
        assert_eq!(parsed.header_size_in_bytes, 19);
    }
}

#[test]
fn superframe_roundtrip_all_sizes() {
    for count in 1..=8usize {
        let owned: Vec<Vec<u8>> = (0..count)
            .map(|i| vec![0x10 + i as u8; 10 + i * 37])
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(|v| v.as_slice()).collect();
        let sf = build_superframe(&refs).unwrap();
        let idx = parse_superframe_index(&sf)
            .unwrap()
            .expect("expected superframe");
        assert_eq!(idx.frames_in_superframe, count);
        let split = split_superframe(&sf).unwrap();
        assert_eq!(split.len(), count);
        for i in 0..count {
            assert_eq!(split[i], refs[i]);
        }
    }

    // 2-byte framesize test
    let big = vec![0x55u8; 400];
    let small = vec![0x66u8; 12];
    let sf2 = build_superframe(&[&big, &small]).unwrap();
    let idx2 = parse_superframe_index(&sf2).unwrap().unwrap();
    assert_eq!(idx2.bytes_per_framesize, 2);
    assert_eq!(idx2.frame_sizes, vec![400, 12]);
}

#[test]
fn alpha_side_stream_pairing() {
    let color =
        build_header_skeleton_keyframe(320, 240, 0, 24, default_profile0_color(), &[0; 8]).unwrap();
    let alpha =
        build_header_skeleton_keyframe(320, 240, 0, 24, default_profile0_color(), &[0; 8]).unwrap();
    let paired = pair_alpha_packet(1000, &color, &alpha).unwrap();
    assert_eq!(paired.width, 320);
    assert_eq!(paired.height, 240);
    assert!(paired.is_keyframe);

    let packed = pack_webm_alpha_header(paired.block_add_id, paired.alpha_packet);
    let (id, payload) = unpack_webm_alpha_header(&packed).unwrap();
    assert_eq!(id, vp9rs_core::WEBM_ALPHA_BLOCK_ADD_ID);
    assert_eq!(payload, alpha.as_slice());

    // Mismatched dimensions must fail
    let bad_alpha =
        build_header_skeleton_keyframe(160, 120, 0, 24, default_profile0_color(), &[0; 8]).unwrap();
    assert!(pair_alpha_packet(1000, &color, &bad_alpha).is_err());
}

#[test]
fn hardening_and_30k_fuzz_iterations() {
    // Empty & truncated
    assert!(parse_uncompressed_header(&[]).is_err());
    assert!(parse_uncompressed_header(&[0x82, 0x49, 0x83]).is_err());
    assert!(parse_ivf_header(&[]).is_err());
    assert!(BoolDecoder::new(&[]).is_err());

    // Bad frame marker
    assert!(parse_uncompressed_header(&[0x00; 16]).is_err());
    // Invalid superframe (bytes_per_framesize=1, frames=1 => index_size=3, sum != len)
    let mut bad_sf = [0u8; 10];
    bad_sf[7] = 0xC0;
    bad_sf[8] = 200;
    bad_sf[9] = 0xC0;
    assert!(parse_superframe_index(&bad_sf).is_err());

    // 30,000 malformed fuzz iterations across all entrypoints (0 panics, 0 hangs)
    let mut rng = Xorshift64(0xDEAD_BEEF_CAFE_BABE);
    let mut buf = Vec::with_capacity(128);
    for i in 0..30_000usize {
        let len = (rng.next() % 128) as usize;
        buf.clear();
        for _ in 0..len {
            buf.push((rng.next() & 0xFF) as u8);
        }
        // Occasionally force VP9 frame marker bits or superframe markers
        if i % 4 == 0 && !buf.is_empty() {
            buf[0] = (buf[0] & 0x3F) | 0x80;
        }
        if i % 5 == 0 && buf.len() >= 4 {
            let m = 0xC0 | ((rng.next() as u8) & 0x1F);
            let idx = buf.len() - 1;
            buf[idx] = m;
        }
        let _ = parse_uncompressed_header(&buf);
        let _ = parse_superframe_index(&buf);
        let _ = split_superframe(&buf);
        let _ = parse_ivf_header(&buf);
        let _ = demux_ivf(&buf);
        if let Ok(mut bd) = BoolDecoder::new(&buf) {
            let _ = bd.read_bool(((rng.next() % 255) + 1) as u8);
            let _ = bd.read_lit(8);
        }
    }
}

#[test]
fn real_ffmpeg_libvpx_vp9_parity_and_remux() {
    let ivf_path = temp_path("real_superframe.ivf");
    let remux_path = temp_path("remuxed.ivf");

    // Generate a real VP9 IVF with alt-ref superframes using local ffmpeg 6.1.1 libvpx-vp9
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.6:size=320x240:rate=25",
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "200k",
            "-g",
            "8",
            "-auto-alt-ref",
            "1",
            "-lag-in-frames",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "ivf",
        ])
        .arg(&ivf_path)
        .status()
        .expect("ffmpeg must be installed");
    assert!(status.success(), "ffmpeg libvpx-vp9 encode failed");

    // Query ffprobe for ground truth
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,profile,nb_read_frames",
            "-count_frames",
            "-of",
            "csv=p=0",
        ])
        .arg(&ivf_path)
        .output()
        .expect("ffprobe must be installed");
    assert!(probe.status.success(), "ffprobe failed");
    let probe_str = String::from_utf8_lossy(&probe.stdout).trim().to_string();
    let cols: Vec<&str> = probe_str.split(',').collect();
    assert!(cols.len() >= 4, "unexpected ffprobe output: {probe_str}");
    let ff_profile = cols[0];
    let ff_width: u32 = cols[1].parse().unwrap();
    let ff_height: u32 = cols[2].parse().unwrap();
    let ff_frames: usize = cols[3].parse().unwrap();

    // Parse with vp9rs
    let data = fs::read(&ivf_path).unwrap();
    let summary = inspect_ivf_stream(&data).unwrap();

    assert_eq!(u32::from(summary.header.width), ff_width);
    assert_eq!(u32::from(summary.header.height), ff_height);
    assert_eq!(summary.profile, 0);
    assert!(
        ff_profile.contains("Profile 0"),
        "ffprobe profile: {ff_profile}"
    );
    assert_eq!(summary.visible_frame_count, ff_frames);
    assert!(summary.keyframe_count >= 1);
    assert!(summary.inter_frame_count >= 1);

    // Check first keyframe compressed header parses cleanly
    let (hdr, packets) = demux_ivf(&data).unwrap();
    let first_sub = split_superframe(packets[0].1).unwrap()[0];
    let fh = parse_uncompressed_header(first_sub).unwrap();
    assert_eq!(fh.width, ff_width);
    assert_eq!(fh.height, ff_height);
    assert_eq!(fh.frame_type, FrameType::KeyFrame);
    let comp = parse_compressed_header_info(first_sub, &fh).unwrap();
    assert!(comp.bits_consumed <= usize::from(fh.header_size_in_bytes) * 8);

    // Remux IVF and verify ffprobe -v warning produces 0 warnings
    let remux_bytes = mux_ivf(
        hdr.width,
        hdr.height,
        hdr.timebase_den,
        hdr.timebase_num,
        &packets,
    )
    .unwrap();
    fs::write(&remux_path, &remux_bytes).unwrap();

    let warn_probe = Command::new("ffprobe")
        .args(["-v", "warning", "-show_format"])
        .arg(&remux_path)
        .output()
        .expect("ffprobe remux check failed");
    assert!(warn_probe.status.success());
    let stderr = String::from_utf8_lossy(&warn_probe.stderr);
    assert!(
        stderr.trim().is_empty(),
        "expected 0 ffprobe warnings on remuxed IVF, got: {stderr}"
    );

    let _ = fs::remove_file(&ivf_path);
    let _ = fs::remove_file(&remux_path);
}
