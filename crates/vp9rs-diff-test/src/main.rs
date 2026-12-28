use std::time::Instant;
use vp9rs_core::{
    build_header_skeleton_keyframe, build_superframe, default_profile0_color,
    encode_intra_keyframe, parse_uncompressed_header, split_superframe, BoolDecoder, BoolEncoder,
    Yuv420Frame,
};

fn main() {
    // 1. Bool coder encode/decode throughput
    let n_symbols = 100_000usize;
    let t0 = Instant::now();
    let mut enc = BoolEncoder::with_capacity(n_symbols / 4);
    for i in 0..n_symbols {
        let prob = 64u8.wrapping_add((i & 0x7F) as u8).max(1);
        enc.write_bool(prob, (i * 37) % 5 == 0);
    }
    let encoded = enc.finish();
    let enc_dt = t0.elapsed();

    let t1 = Instant::now();
    let mut bd = BoolDecoder::new(&encoded).unwrap();
    let mut ones = 0usize;
    for i in 0..n_symbols {
        let prob = 64u8.wrapping_add((i & 0x7F) as u8).max(1);
        if bd.read_bool(prob) {
            ones += 1;
        }
    }
    let dec_dt = t1.elapsed();
    println!(
        "bool_coder: {n_symbols} syms -> {} bytes (ones={ones}) | encode {:.2} Msym/s | decode {:.2} Msym/s",
        encoded.len(),
        (n_symbols as f64) / enc_dt.as_secs_f64() / 1e6,
        (n_symbols as f64) / dec_dt.as_secs_f64() / 1e6,
    );

    // 2. Header parse throughput
    let kf = build_header_skeleton_keyframe(1280, 720, 0, 32, default_profile0_color(), &[0; 64])
        .unwrap();
    let iters = 200_000usize;
    let t2 = Instant::now();
    let mut width_acc = 0u64;
    for _ in 0..iters {
        let h = parse_uncompressed_header(&kf).unwrap();
        width_acc += u64::from(h.width);
    }
    let hdr_dt = t2.elapsed();
    println!(
        "header_parse: {iters} frames (acc={width_acc}) | {:.2} Mframes/s | {:.2} MB/s",
        (iters as f64) / hdr_dt.as_secs_f64() / 1e6,
        ((iters * kf.len()) as f64) / hdr_dt.as_secs_f64() / (1024.0 * 1024.0),
    );

    // 3. Superframe build + split throughput
    let f1 = vec![0xAAu8; 512];
    let f2 = vec![0xBBu8; 1024];
    let sf = build_superframe(&[&f1, &f2]).unwrap();
    let sf_iters = 200_000usize;
    let t3 = Instant::now();
    let mut count_acc = 0usize;
    for _ in 0..sf_iters {
        let subs = split_superframe(&sf).unwrap();
        count_acc += subs.len();
    }
    let sf_dt = t3.elapsed();
    println!(
        "superframe_split: {sf_iters} packets (subframes={count_acc}) | {:.2} Mpkts/s | {:.2} MB/s",
        (sf_iters as f64) / sf_dt.as_secs_f64() / 1e6,
        ((sf_iters * sf.len()) as f64) / sf_dt.as_secs_f64() / (1024.0 * 1024.0),
    );

    // 4. Lossless intra-only keyframe encode throughput (128x128 YUV420P)
    let w = 128u32;
    let h = 128u32;
    let y = vec![128u8; (w * h) as usize];
    let uv = vec![128u8; (w * h / 4) as usize];
    let frame = Yuv420Frame::new(w, h, &y, &uv, &uv).unwrap();
    let enc_iters = 50_000usize;
    let t4 = Instant::now();
    let mut byte_acc = 0usize;
    for _ in 0..enc_iters {
        let kf_bytes = encode_intra_keyframe(&frame).unwrap();
        byte_acc += kf_bytes.len();
    }
    let kf_dt = t4.elapsed();
    let avg_bytes = byte_acc / enc_iters;
    println!(
        "keyframe_encode: {enc_iters} frames (128x128, {avg_bytes} B/frame) | {:.2} kframes/s | {:.2} MP/s",
        (enc_iters as f64) / kf_dt.as_secs_f64() / 1e3,
        ((enc_iters as f64) * f64::from(w * h)) / kf_dt.as_secs_f64() / 1e6,
    );
}
