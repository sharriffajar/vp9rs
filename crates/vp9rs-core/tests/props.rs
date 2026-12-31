//! Offline property-based tests locking core `vp9rs-core` invariants and round-trips.

use proptest::prelude::*;
use vp9rs_core::backend::{EntropyStateSnapshot, PackedCoeffBuffer, ENTROPY_STATE_BYTE_SIZE};
use vp9rs_core::bitio::{BitReader, BitWriter};
use vp9rs_core::bool_coder::{BoolDecoder, BoolEncoder};
use vp9rs_core::encoder::{fwht4x4, iwht4x4};
use vp9rs_core::ivf::{demux_ivf, mux_ivf, parse_ivf_header};
use vp9rs_core::rc::{crf_to_q, BitrateMode, RateControlMode, RateController};
use vp9rs_core::superframe::{build_superframe, parse_superframe_index, split_superframe};
use vp9rs_core::{
    inspect_webm_summary, pack_webm_alpha_header, parse_uncompressed_header,
    unpack_webm_alpha_header,
};

const RC_MIN_Q: u8 = 8;
const RC_MAX_Q: u8 = 220;

proptest! {
    #[test]
    fn prop_bool_coder_roundtrip(syms in proptest::collection::vec((1u8..=255u8, any::<bool>()), 1..256)) {
        let mut enc = BoolEncoder::new();
        for &(prob, bit) in &syms {
            enc.write_bool(prob, bit);
        }
        let encoded = enc.finish();
        prop_assert!(!encoded.is_empty());

        let mut dec = BoolDecoder::new(&encoded).unwrap();
        for (idx, &(prob, expected)) in syms.iter().enumerate() {
            let got = dec.read_bool(prob);
            prop_assert_eq!(got, expected, "mismatch at symbol {}", idx);
        }
    }

    #[test]
    fn prop_bool_coder_literals_roundtrip(
        items in proptest::collection::vec((1u8..=32u8, any::<u32>()), 1..64)
    ) {
        let mut enc = BoolEncoder::new();
        let masked: Vec<(u8, u32)> = items
            .into_iter()
            .map(|(n, v)| {
                let mask = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
                (n, v & mask)
            })
            .collect();
        for &(n, val) in &masked {
            enc.write_lit(n, val);
        }
        let bytes = enc.finish();
        let mut dec = BoolDecoder::new(&bytes).unwrap();
        for &(n, expected) in &masked {
            prop_assert_eq!(dec.read_lit(n), expected);
        }
    }

    #[test]
    fn prop_bool_coder_signed_literals_roundtrip(
        items in proptest::collection::vec((1u8..=31u8, any::<i32>()), 1..64)
    ) {
        let mut enc = BoolEncoder::new();
        let clamped: Vec<(u8, i32)> = items
            .into_iter()
            .map(|(n, v)| {
                let max_mag = (1i64 << n) - 1;
                let cv = i64::from(v).clamp(-max_mag, max_mag) as i32;
                (n, cv)
            })
            .collect();
        for &(n, val) in &clamped {
            enc.write_signed_lit(n, val);
        }
        let bytes = enc.finish();
        let mut dec = BoolDecoder::new(&bytes).unwrap();
        for &(n, expected) in &clamped {
            prop_assert_eq!(dec.read_signed_lit(n), expected);
        }
    }

    #[test]
    fn prop_bitio_roundtrip(
        items in proptest::collection::vec((1u8..=32u8, any::<u32>()), 1..128)
    ) {
        let mut writer = BitWriter::new();
        let masked: Vec<(u8, u32)> = items
            .into_iter()
            .map(|(n, v)| {
                let mask = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
                (n, v & mask)
            })
            .collect();
        for &(n, val) in &masked {
            writer.write_bits(n, val);
        }
        let bytes = writer.finish();
        let mut reader = BitReader::new(&bytes);
        for &(n, expected) in &masked {
            prop_assert_eq!(reader.read_bits(n).unwrap(), expected);
        }
    }

    #[test]
    fn prop_bitio_signed_mag_roundtrip(
        items in proptest::collection::vec((1u8..=31u8, any::<i32>()), 1..64)
    ) {
        let mut writer = BitWriter::new();
        let clamped: Vec<(u8, i32)> = items
            .into_iter()
            .map(|(n, v)| {
                let max_mag = (1i64 << n) - 1;
                let cv = i64::from(v).clamp(-max_mag, max_mag) as i32;
                (n, cv)
            })
            .collect();
        for &(n, val) in &clamped {
            writer.write_signed_mag(n, val);
        }
        let bytes = writer.finish();
        let mut reader = BitReader::new(&bytes);
        for &(n, expected) in &clamped {
            prop_assert_eq!(reader.read_signed_mag(n).unwrap(), expected);
        }
    }

    #[test]
    fn prop_superframe_roundtrip(
        frames in proptest::collection::vec(proptest::collection::vec(any::<u8>(), 0..512), 1..=8)
    ) {
        let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        let packet = build_superframe(&refs).unwrap();

        let idx = parse_superframe_index(&packet).unwrap().expect("must have superframe index");
        prop_assert_eq!(idx.frames_in_superframe, frames.len());
        let expected_sizes: Vec<usize> = frames.iter().map(Vec::len).collect();
        prop_assert_eq!(idx.frame_sizes, expected_sizes);

        let split = split_superframe(&packet).unwrap();
        prop_assert_eq!(split, refs);
    }

    #[test]
    fn prop_ivf_mux_demux_roundtrip(
        w in 1u16..=4096u16,
        h in 1u16..=4096u16,
        den in 1u32..=120u32,
        num in 1u32..=10u32,
        packets in proptest::collection::vec((any::<u64>(), proptest::collection::vec(any::<u8>(), 0..256)), 0..16),
    ) {
        let refs: Vec<(u64, &[u8])> = packets.iter().map(|(ts, b)| (*ts, b.as_slice())).collect();
        let muxed = mux_ivf(w, h, den, num, &refs).unwrap();

        let hdr = parse_ivf_header(&muxed).unwrap();
        prop_assert_eq!(hdr.width, w);
        prop_assert_eq!(hdr.height, h);
        prop_assert_eq!(hdr.timebase_den, den);
        prop_assert_eq!(hdr.timebase_num, num);
        prop_assert_eq!(hdr.num_frames, packets.len() as u32);

        let (hdr2, out_pkts) = demux_ivf(&muxed).unwrap();
        prop_assert_eq!(hdr2, hdr);
        prop_assert_eq!(out_pkts.len(), refs.len());
        for ((ts_got, data_got), (ts_exp, data_exp)) in out_pkts.into_iter().zip(refs) {
            prop_assert_eq!(ts_got, ts_exp);
            prop_assert_eq!(data_got, data_exp);
        }
    }

    #[test]
    fn prop_fwht4x4_bijection(
        block in proptest::array::uniform16(-255i16..=255i16)
    ) {
        let coeffs = fwht4x4(&block);
        let recovered = iwht4x4(&coeffs);
        prop_assert_eq!(recovered, block);
    }

    #[test]
    fn prop_entropy_state_snapshot_roundtrip(is_inter in any::<bool>()) {
        let snap = EntropyStateSnapshot::default_for_frame(is_inter);
        let bytes = snap.to_le_bytes();
        prop_assert_eq!(bytes.len(), ENTROPY_STATE_BYTE_SIZE);
        let decoded = EntropyStateSnapshot::from_le_bytes(&bytes).unwrap();
        prop_assert_eq!(decoded, snap);
    }

    #[test]
    fn prop_packed_coeff_buffer_roundtrip(
        blocks in proptest::collection::vec(
            proptest::collection::vec(-50_000i32..=50_000i32, 16..=16),
            0..16
        )
    ) {
        let mut words = Vec::new();
        for blk in &blocks {
            let nz: Vec<(u32, i32)> = blk
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| (v != 0).then_some((i as u32, v)))
                .collect();
            let ext = nz.iter().any(|&(_, v)| i16::try_from(v).is_err());
            let flags = u32::from(ext);
            let header = ((nz.len() as u32) & 0xFFFF) | (flags << 24);
            words.push(header);
            if ext {
                for &(idx, val) in &nz {
                    words.push(idx);
                    words.push(val as u32);
                }
            } else {
                for &(idx, val) in &nz {
                    words.push(idx | ((val as i16 as u16 as u32) << 16));
                }
            }
        }
        let buf = PackedCoeffBuffer {
            block_count: blocks.len() as u32,
            words,
        };
        let bytes = buf.to_le_bytes().unwrap();
        let decoded = PackedCoeffBuffer::from_le_bytes(&bytes).unwrap();
        prop_assert_eq!(decoded, buf);
    }

    #[test]
    fn prop_webm_alpha_header_roundtrip(
        id in any::<u64>(),
        payload in proptest::collection::vec(any::<u8>(), 0..512),
    ) {
        let packed = pack_webm_alpha_header(id, &payload);
        let (got_id, got_payload) = unpack_webm_alpha_header(&packed).unwrap();
        prop_assert_eq!(got_id, id);
        prop_assert_eq!(got_payload, payload.as_slice());
    }

    #[test]
    fn prop_rate_controller_bounds_and_key_offset(
        crf in 0u8..=63u8,
        bitrate_kbps in 1u32..=50_000u32,
        fps_num in 1u32..=120u32,
        fps_den in 1u32..=10u32,
        is_cbr in any::<bool>(),
        w in 16u32..=4096u32,
        h in 16u32..=4096u32,
        frame_sizes in proptest::collection::vec(0usize..=500_000usize, 1..20),
    ) {
        // CRF helper bounds & monotonicity
        let q = crf_to_q(crf);
        prop_assert!((1..=255).contains(&q));
        if crf < 63 {
            prop_assert!(crf_to_q(crf + 1) >= q);
        }

        // RateController CRF invariants
        let crf_rc = RateController::new(RateControlMode::Crf(crf));
        let kq = crf_rc.next_q(true, w, h);
        let iq = crf_rc.next_q(false, w, h);
        prop_assert!((RC_MIN_Q..=RC_MAX_Q).contains(&kq));
        prop_assert!((RC_MIN_Q..=RC_MAX_Q).contains(&iq));
        prop_assert!(kq <= iq);

        // RateController TargetBitrate invariants across updates
        let mode = RateControlMode::TargetBitrate {
            bitrate_kbps,
            fps_num: core::num::NonZeroU32::new(fps_num).unwrap(),
            fps_den: core::num::NonZeroU32::new(fps_den).unwrap(),
            mode: if is_cbr { BitrateMode::Cbr } else { BitrateMode::Vbr },
        };
        let mut rc = RateController::new(mode);
        let mut expected_bytes = 0u64;
        for (i, sz) in frame_sizes.into_iter().enumerate() {
            let is_key = i == 0;
            let kq_i = rc.next_q(true, w, h);
            let iq_i = rc.next_q(false, w, h);
            prop_assert!((RC_MIN_Q..=RC_MAX_Q).contains(&kq_i));
            prop_assert!((RC_MIN_Q..=RC_MAX_Q).contains(&iq_i));
            prop_assert!(kq_i <= iq_i);

            let _ = rc.next_q(is_key, w, h);
            rc.update(is_key, sz);
            expected_bytes = expected_bytes.saturating_add(sz as u64);
        }
        let st = rc.stats();
        prop_assert_eq!(st.total_bytes, expected_bytes);
    }

    #[test]
    fn prop_parsers_never_panic_on_arbitrary_bytes(
        data in proptest::collection::vec(any::<u8>(), 0..512)
    ) {
        let _ = parse_uncompressed_header(&data);
        let _ = parse_superframe_index(&data);
        let _ = split_superframe(&data);
        let _ = demux_ivf(&data);
        let _ = inspect_webm_summary(&data);
        let _ = EntropyStateSnapshot::from_le_bytes(&data);
        let _ = PackedCoeffBuffer::from_le_bytes(&data);
    }
}
