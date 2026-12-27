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
fn hardening_and_40k_fuzz_iterations() {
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

    // 40,000 malformed fuzz iterations across core entrypoints (0 panics, 0 hangs)
    let mut rng = Xorshift64(0xDEAD_BEEF_CAFE_BABE);
    let mut buf = Vec::with_capacity(128);

    for i in 0..40_000usize {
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
            let n = (rng.next() % 33) as u8;
            let _ = bd.read_lit(n);
        }
    }
}

#[test]
fn bool_coder_edge_cases() {
    // 1. Extreme probabilities (1, 128, 255) with long runs of 0s and 1s
    for &prob in &[1u8, 128u8, 255u8] {
        for &val in &[false, true] {
            let mut enc = BoolEncoder::new();
            let count = 4096usize;
            for _ in 0..count {
                enc.write_bool(prob, val);
            }
            let bytes = enc.finish();
            let mut bd = BoolDecoder::new(&bytes).unwrap();
            for i in 0..count {
                assert_eq!(bd.read_bool(prob), val, "prob={prob} val={val} i={i}");
            }
            assert!(!bd.is_overrun(), "prob={prob} val={val} overrun");
        }
    }

    // 2. Alternating patterns at extreme probabilities
    for &prob in &[1u8, 128u8, 255u8] {
        for start in 0..2usize {
            let mut enc = BoolEncoder::new();
            let count = 1024usize;
            for i in 0..count {
                enc.write_bool(prob, (i + start) & 1 != 0);
            }
            let bytes = enc.finish();
            let mut bd = BoolDecoder::new(&bytes).unwrap();
            for i in 0..count {
                assert_eq!(
                    bd.read_bool(prob),
                    (i + start) & 1 != 0,
                    "alt prob={prob} start={start} i={i}"
                );
            }
            assert!(!bd.is_overrun());
        }
    }

    // 3. read_lit(0) and read_lit(32)
    let values = [0u32, 1u32, 0x8000_0001, 0xDEAD_BEEF, u32::MAX];
    let mut enc = BoolEncoder::new();
    enc.write_lit(0, 0x1234);
    for &v in &values {
        enc.write_lit(32, v);
    }
    let bytes = enc.finish();
    let mut bd = BoolDecoder::new(&bytes).unwrap();
    assert_eq!(bd.read_lit(0), 0);
    assert_eq!(bd.bits_consumed(), 0);
    for &v in &values {
        assert_eq!(bd.read_lit(32), v);
    }
    assert!(!bd.is_overrun());

    // 4. Truncated input buffers (read far past EOF without panicking)
    let mut short_bd = BoolDecoder::new(&[0xA5]).unwrap();
    for _ in 0..128 {
        let _ = short_bd.read_bool(128);
    }
    assert!(short_bd.is_overrun());

    let mut two_byte_bd = BoolDecoder::new(&[0xFF, 0x00]).unwrap();
    let _ = two_byte_bd.read_lit(32);
    let _ = two_byte_bd.read_lit(32);
    assert!(two_byte_bd.is_overrun());
}

#[test]
fn uncompressed_header_edge_cases() {
    use vp9rs_core::{BitWriter, Vp9Error};

    // 1. Invalid frame sync marker on keyframe (profile 0)
    let mut bw = BitWriter::new();
    bw.write_bits(2, 2); // frame_marker
    bw.write_bit(false); // profile_low
    bw.write_bit(false); // profile_high
    bw.write_bit(false); // show_existing_frame
    bw.write_bit(false); // keyframe
    bw.write_bit(true); // show_frame
    bw.write_bit(false); // error_resilient
    bw.write_bits(24, 0x49_83_43); // bad sync code
    let bad_sync = bw.finish();
    assert_eq!(
        parse_uncompressed_header(&bad_sync),
        Err(Vp9Error::InvalidSyncCode([0x49, 0x83, 0x43]))
    );

    // 2. Profile 3 non-zero reserved bit
    let mut bw = BitWriter::new();
    bw.write_bits(2, 2);
    bw.write_bit(true); // profile_low = 1
    bw.write_bit(true); // profile_high = 1 => profile 3
    bw.write_bit(true); // reserved bit MUST be 0
    assert_eq!(
        parse_uncompressed_header(&bw.finish()),
        Err(Vp9Error::NonZeroReservedBit)
    );

    // 3. Profile 0 and Profile 2 with RGB colorspace -> InvalidColorConfig
    for profile in [0u8, 2u8] {
        let mut bw = BitWriter::new();
        bw.write_bits(2, 2);
        bw.write_bit((profile & 1) != 0);
        bw.write_bit(((profile >> 1) & 1) != 0);
        bw.write_bit(false); // show_existing_frame
        bw.write_bit(false); // keyframe
        bw.write_bit(true); // show_frame
        bw.write_bit(false); // error_resilient
        bw.write_bits(24, 0x49_83_42);
        if profile >= 2 {
            bw.write_bit(false); // 10-bit
        }
        bw.write_bits(3, ColorSpace::Rgb as u32);
        bw.write_bit(false); // reserved
        assert_eq!(
            parse_uncompressed_header(&bw.finish()),
            Err(Vp9Error::InvalidColorConfig)
        );
    }

    // 4. Profile 0 with Reserved colorspace (6) parses syntactically as ColorSpace::Reserved
    let mut bw = BitWriter::new();
    bw.write_bits(2, 2);
    bw.write_bits(2, 0); // profile 0
    bw.write_bit(false); // show_existing_frame
    bw.write_bit(false); // keyframe
    bw.write_bit(true); // show_frame
    bw.write_bit(true); // error_resilient
    bw.write_bits(24, 0x49_83_42);
    bw.write_bits(3, ColorSpace::Reserved as u32);
    bw.write_bit(false); // limited range
    bw.write_bits(16, 63); // width = 64
    bw.write_bits(16, 63); // height = 64
    bw.write_bit(false); // render_diff = 0
    bw.write_bits(2, 0); // frame_context_idx
    bw.write_bits(6, 0); // lf_level
    bw.write_bits(3, 0); // lf_sharpness
    bw.write_bit(false); // lf_delta_enabled
    bw.write_bits(8, 32); // base_q_idx
    bw.write_bits(3, 0); // delta_q flags
    bw.write_bit(false); // seg enabled
    bw.write_bit(false); // tile_rows_log2 = 0
    bw.write_bits(16, 4); // header_size_in_bytes
    let cs_reserved_buf = bw.finish();
    let parsed = parse_uncompressed_header(&cs_reserved_buf).unwrap();
    assert_eq!(parsed.color_config.color_space, ColorSpace::Reserved);

    // 5. Absurd width/height (> 16384) rejected with InvalidDimensions
    for (w_raw, h_raw) in [(16384u32, 63u32), (63u32, 16384u32), (65535u32, 65535u32)] {
        let mut bw = BitWriter::new();
        bw.write_bits(2, 2);
        bw.write_bits(2, 0);
        bw.write_bit(false);
        bw.write_bit(false);
        bw.write_bit(true);
        bw.write_bit(false);
        bw.write_bits(24, 0x49_83_42);
        bw.write_bits(3, ColorSpace::Bt601 as u32);
        bw.write_bit(false);
        bw.write_bits(16, w_raw);
        bw.write_bits(16, h_raw);
        assert_eq!(
            parse_uncompressed_header(&bw.finish()),
            Err(Vp9Error::InvalidDimensions {
                width: w_raw + 1,
                height: h_raw + 1,
            })
        );
    }

    // 6. Truncation at EVERY byte prefix (mid-sync, mid-loop-filter, mid-quant, mid-seg, mid-tiles)
    let mut seg = SegmentationParams {
        enabled: true,
        update_map: true,
        temporal_update: true,
        update_data: true,
        abs_or_delta_update: true,
        ..SegmentationParams::default()
    };
    seg.tree_probs[0] = Some(100);
    seg.tree_probs[6] = Some(200);
    seg.pred_probs[0] = Some(50);
    seg.features[0][0].enabled = true;
    seg.features[0][0].data = -15;
    seg.features[7][3].enabled = true;
    seg.features[7][3].data = 0;

    let full_hdr = UncompressedFrameHeader {
        profile: 0,
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        frame_type: FrameType::KeyFrame,
        show_frame: true,
        error_resilient_mode: false,
        intra_only: false,
        reset_frame_context: 0,
        color_config: default_profile0_color(),
        refresh_frame_flags: 0xFF,
        ref_frame_idx: [0; 3],
        ref_frame_sign_bias: [false; 3],
        frame_size_from_ref: None,
        width: 1280,
        height: 720,
        render_and_frame_size_different: false,
        render_width: 1280,
        render_height: 720,
        allow_high_precision_mv: false,
        interpolation_filter: vp9rs_core::InterpolationFilter::EightTap,
        refresh_frame_context: true,
        frame_parallel_decoding_mode: false,
        frame_context_idx: 1,
        loop_filter: LoopFilterParams {
            level: 25,
            sharpness: 2,
            delta_enabled: true,
            delta_update: true,
            ref_deltas: [Some(1), Some(-1), Some(2), Some(-2)],
            mode_deltas: [Some(3), Some(-3)],
        },
        quantizer: QuantizationParams {
            base_q_idx: 80,
            delta_q_y_dc: 5,
            delta_q_uv_dc: -4,
            delta_q_uv_ac: 2,
        },
        segmentation: seg,
        tile_cols_log2: 2,
        tile_rows_log2: 2,
        header_size_in_bytes: 16,
        uncompressed_header_bytes: 0,
    };
    let full_bytes = write_uncompressed_header(&full_hdr).unwrap();
    assert!(parse_uncompressed_header(&full_bytes).is_ok());
    for prefix_len in 0..full_bytes.len() {
        assert!(
            parse_uncompressed_header(&full_bytes[..prefix_len]).is_err(),
            "prefix_len={prefix_len} of {} should fail",
            full_bytes.len()
        );
    }
}

#[test]
fn superframe_edge_cases() {
    // 1. bytes_per_framesize 1..4 crafted valid & mismatched index checks
    for bpf in 1..=4usize {
        for count in 1..=8usize {
            let marker = 0xC0u8 | (((bpf - 1) as u8) << 3) | ((count - 1) as u8);
            let mut pkt = Vec::new();
            let frame_len = 5usize;
            for i in 0..count {
                pkt.extend(std::iter::repeat_n(0x20 + i as u8, frame_len));
            }
            pkt.push(marker);
            for _ in 0..count {
                let sz = frame_len as u32;
                for b in 0..bpf {
                    pkt.push(((sz >> (b * 8)) & 0xFF) as u8);
                }
            }
            pkt.push(marker);

            let idx = parse_superframe_index(&pkt).unwrap().unwrap();
            assert_eq!(idx.bytes_per_framesize, bpf);
            assert_eq!(idx.frames_in_superframe, count);
            let subs = split_superframe(&pkt).unwrap();
            assert_eq!(subs.len(), count);
            for s in subs {
                assert_eq!(s.len(), frame_len);
            }

            // Trailing garbage breaks the tail marker alignment
            let mut with_garbage = pkt.clone();
            with_garbage.push(0x99);
            assert!(parse_superframe_index(&with_garbage).unwrap().is_none());
        }
    }

    // 2. Overflowing frame size sum (8 frames each claiming u32::MAX)
    let marker = 0xC0u8 | (3 << 3) | 7; // bpf=4, frames=8
    let mut overflow_pkt = vec![0xAAu8; 16];
    overflow_pkt.push(marker);
    for _ in 0..8 {
        overflow_pkt.extend_from_slice(&u32::MAX.to_le_bytes());
    }
    overflow_pkt.push(marker);
    assert!(parse_superframe_index(&overflow_pkt).is_err());

    // 3. Mismatched total size (single frame claiming 1 byte less than payload)
    let marker1 = 0xC0u8; // bpf=1, frames=1
    let mismatch_pkt = vec![0x11, 0x22, 0x33, marker1, 2, marker1];
    assert!(parse_superframe_index(&mismatch_pkt).is_err());

    // 4. Invalid build_superframe frame counts (0 and 9)
    assert!(build_superframe(&[]).is_err());
    let nine: [&[u8]; 9] = [&[1]; 9];
    assert!(build_superframe(&nine).is_err());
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
            "testsrc=duration=1.2:size=320x240:rate=25",
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "200k",
            "-g",
            "30",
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

    // Verify alt-ref superframe + show_existing_frame parsing with real libvpx-vp9 payloads
    let mut show_existing_hdr = fh.clone();
    show_existing_hdr.show_existing_frame = true;
    show_existing_hdr.frame_to_show_map_idx = 2;
    let show_existing_pkt = write_uncompressed_header(&show_existing_hdr).unwrap();
    let parsed_se = parse_uncompressed_header(&show_existing_pkt).unwrap();
    assert!(parsed_se.show_existing_frame);
    assert_eq!(parsed_se.frame_to_show_map_idx, 2);

    let real_sf = build_superframe(&[first_sub, &show_existing_pkt]).unwrap();
    let sf_ivf = mux_ivf(
        hdr.width,
        hdr.height,
        hdr.timebase_den,
        hdr.timebase_num,
        &[(0, &real_sf)],
    )
    .unwrap();
    let sf_summary = inspect_ivf_stream(&sf_ivf).unwrap();
    assert_eq!(sf_summary.superframe_count, 1);
    assert_eq!(sf_summary.total_subframes, 2);
    assert_eq!(sf_summary.show_existing_count, 1);
    assert_eq!(sf_summary.keyframe_count, 1);
    assert_eq!(sf_summary.visible_frame_count, 2);
    let sf_subs = split_superframe(&real_sf).unwrap();
    assert_eq!(sf_subs, vec![first_sub, show_existing_pkt.as_slice()]);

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

#[test]
fn real_ffmpeg_libvpx_vp9_profile2_10bit_and_alpha_webm() {
    // 1. Profile 2 (10-bit 4:2:0) IVF parity + remux
    let p2_path = temp_path("profile2_10bit.ivf");
    let p2_remux = temp_path("profile2_10bit_remux.ivf");
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.4:size=320x240:rate=25",
            "-c:v",
            "libvpx-vp9",
            "-profile:v",
            "2",
            "-b:v",
            "250k",
            "-g",
            "5",
            "-auto-alt-ref",
            "1",
            "-lag-in-frames",
            "10",
            "-pix_fmt",
            "yuv420p10le",
            "-f",
            "ivf",
        ])
        .arg(&p2_path)
        .status()
        .expect("ffmpeg must be installed");
    assert!(status.success(), "ffmpeg profile 2 encode failed");

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=profile,width,height,nb_read_frames",
            "-count_frames",
            "-of",
            "csv=p=0",
        ])
        .arg(&p2_path)
        .output()
        .expect("ffprobe must be installed");
    assert!(probe.status.success());
    let probe_str = String::from_utf8_lossy(&probe.stdout).trim().to_string();
    let cols: Vec<&str> = probe_str.split(',').collect();
    assert!(cols.len() >= 4, "unexpected ffprobe output: {probe_str}");
    assert!(
        cols[0].contains("Profile 2"),
        "expected Profile 2, got: {}",
        cols[0]
    );
    let ff_w: u32 = cols[1].parse().unwrap();
    let ff_h: u32 = cols[2].parse().unwrap();
    let ff_frames: usize = cols[3].parse().unwrap();

    let p2_data = fs::read(&p2_path).unwrap();
    let p2_summary = inspect_ivf_stream(&p2_data).unwrap();
    assert_eq!(p2_summary.profile, 2);
    assert_eq!(p2_summary.bit_depth, 10);
    assert_eq!(u32::from(p2_summary.header.width), ff_w);
    assert_eq!(u32::from(p2_summary.header.height), ff_h);
    assert_eq!(p2_summary.visible_frame_count, ff_frames);

    let (p2_hdr, p2_packets) = demux_ivf(&p2_data).unwrap();
    let p2_first = split_superframe(p2_packets[0].1).unwrap()[0];
    let p2_fh = parse_uncompressed_header(p2_first).unwrap();
    assert_eq!(p2_fh.profile, 2);
    assert_eq!(p2_fh.color_config.bit_depth, 10);
    assert_eq!(p2_fh.color_config.subsampling_x, 1);
    assert_eq!(p2_fh.color_config.subsampling_y, 1);
    let p2_comp = parse_compressed_header_info(p2_first, &p2_fh).unwrap();
    assert!(p2_comp.bits_consumed <= usize::from(p2_fh.header_size_in_bytes) * 8);

    let p2_remux_bytes = mux_ivf(
        p2_hdr.width,
        p2_hdr.height,
        p2_hdr.timebase_den,
        p2_hdr.timebase_num,
        &p2_packets,
    )
    .unwrap();
    fs::write(&p2_remux, &p2_remux_bytes).unwrap();
    let warn_probe = Command::new("ffprobe")
        .args(["-v", "warning", "-show_format"])
        .arg(&p2_remux)
        .output()
        .expect("ffprobe remux check failed");
    assert!(warn_probe.status.success());
    let stderr = String::from_utf8_lossy(&warn_probe.stderr);
    assert!(
        stderr.trim().is_empty(),
        "expected 0 ffprobe warnings on Profile 2 remuxed IVF, got: {stderr}"
    );

    // 2. Alpha-channel WebM (yuva420p) encode + ffprobe validation + alpha pairing check
    let webm_path = temp_path("alpha_test.webm");
    let alpha_status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red@0.5:size=160x120:d=0.2,format=yuva420p",
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "100k",
            "-pix_fmt",
            "yuva420p",
            "-auto-alt-ref",
            "0",
            "-f",
            "webm",
        ])
        .arg(&webm_path)
        .status()
        .expect("ffmpeg must be installed");
    assert!(alpha_status.success(), "ffmpeg yuva420p WebM encode failed");

    let alpha_probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt",
            "-show_entries",
            "stream_tags=alpha_mode",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(&webm_path)
        .output()
        .expect("ffprobe alpha WebM check failed");
    assert!(alpha_probe.status.success());
    let alpha_out = String::from_utf8_lossy(&alpha_probe.stdout);
    assert!(
        alpha_out.contains("codec_name=vp9"),
        "expected vp9 codec in alpha WebM, got: {alpha_out}"
    );
    assert!(
        alpha_out.contains("alpha_mode=1"),
        "expected alpha_mode=1 tag in alpha WebM, got: {alpha_out}"
    );

    // Pair real VP9 keyframe packets with WebM alpha side-stream metadata
    let color_ivf = temp_path("alpha_color_pair.ivf");
    let pair_status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:size=160x120:d=0.1",
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "50k",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "ivf",
        ])
        .arg(&color_ivf)
        .status()
        .expect("ffmpeg must be installed");
    assert!(pair_status.success());
    let color_bytes = fs::read(&color_ivf).unwrap();
    let (_, color_pkts) = demux_ivf(&color_bytes).unwrap();
    let kf_pkt = color_pkts[0].1;
    let paired = pair_alpha_packet(0, kf_pkt, kf_pkt).unwrap();
    assert_eq!(paired.width, 160);
    assert_eq!(paired.height, 120);
    assert!(paired.is_keyframe);
    let packed = pack_webm_alpha_header(paired.block_add_id, paired.alpha_packet);
    let (id, payload) = unpack_webm_alpha_header(&packed).unwrap();
    assert_eq!(id, vp9rs_core::WEBM_ALPHA_BLOCK_ADD_ID);
    assert_eq!(payload, kf_pkt);

    let _ = fs::remove_file(&p2_path);
    let _ = fs::remove_file(&p2_remux);
    let _ = fs::remove_file(&webm_path);
    let _ = fs::remove_file(&color_ivf);
}
