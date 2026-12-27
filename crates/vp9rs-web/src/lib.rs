//! Minimal `wasm32-unknown-unknown` VP9 header, superframe, IVF, and entropy inspector.

use core::slice;
use vp9rs_core::{
    demux_ivf, parse_superframe_index, parse_uncompressed_header, split_superframe, BoolDecoder,
    FrameType,
};

static mut INPUT_BUF: [u8; 256 * 1024] = [0u8; 256 * 1024];
static mut OUTPUT_BUF: [u8; 16 * 1024] = [0u8; 16 * 1024];
static mut OUTPUT_LEN: usize = 0;

#[no_mangle]
pub extern "C" fn vp9rs_web_input_ptr() -> *mut u8 {
    core::ptr::addr_of_mut!(INPUT_BUF) as *mut u8
}

#[no_mangle]
pub extern "C" fn vp9rs_web_input_cap() -> usize {
    256 * 1024
}

#[no_mangle]
pub extern "C" fn vp9rs_web_output_ptr() -> *const u8 {
    core::ptr::addr_of!(OUTPUT_BUF) as *const u8
}

#[no_mangle]
pub extern "C" fn vp9rs_web_output_len() -> usize {
    unsafe { OUTPUT_LEN }
}

fn write_output(s: &str) -> i32 {
    let bytes = s.as_bytes();
    let cap = 16 * 1024;
    let n = bytes.len().min(cap);
    unsafe {
        let out = core::ptr::addr_of_mut!(OUTPUT_BUF) as *mut u8;
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), out, n);
        OUTPUT_LEN = n;
    }
    n as i32
}

/// Inspects an IVF stream or raw VP9 packet stored in `INPUT_BUF[..len]`,
/// writing a JSON summary to `OUTPUT_BUF`.
#[no_mangle]
pub extern "C" fn vp9rs_web_inspect(len: usize) -> i32 {
    let cap = 256 * 1024;
    if len == 0 || len > cap {
        return write_output("{\"error\":\"invalid input length\"}");
    }
    let data = unsafe { slice::from_raw_parts(core::ptr::addr_of!(INPUT_BUF) as *const u8, len) };

    if data.len() >= 4 && &data[0..4] == b"DKIF" {
        return match demux_ivf(data) {
            Ok((hdr, packets)) => {
                let mut superframes = 0usize;
                let mut subframes = 0usize;
                let mut first_profile = 0u8;
                let mut first_q = 0u8;
                let mut first_cs = "Unknown";
                if let Some((_, pkt)) = packets.first() {
                    if let Ok(subs) = split_superframe(pkt) {
                        if let Some(sub) = subs.first() {
                            if let Ok(fh) = parse_uncompressed_header(sub) {
                                first_profile = fh.profile;
                                first_q = fh.quantizer.base_q_idx;
                                first_cs = fh.color_config.color_space.name();
                            }
                        }
                    }
                }
                for (_, pkt) in &packets {
                    if let Ok(Some(_)) = parse_superframe_index(pkt) {
                        superframes += 1;
                    }
                    if let Ok(subs) = split_superframe(pkt) {
                        subframes += subs.len();
                    }
                }
                let json = format!(
                    "{{\"kind\":\"ivf\",\"width\":{},\"height\":{},\"packets\":{},\"superframes\":{},\"subframes\":{},\"profile\":{},\"base_q_idx\":{},\"color_space\":\"{}\"}}",
                    hdr.width,
                    hdr.height,
                    packets.len(),
                    superframes,
                    subframes,
                    first_profile,
                    first_q,
                    first_cs
                );
                write_output(&json)
            }
            Err(e) => write_output(&format!("{{\"error\":\"{e}\"}}")),
        };
    }

    // Otherwise treat input as a raw VP9 packet (single frame or superframe).
    let sf = match parse_superframe_index(data) {
        Ok(s) => s,
        Err(e) => return write_output(&format!("{{\"error\":\"{e}\"}}")),
    };
    let subs = match split_superframe(data) {
        Ok(v) => v,
        Err(e) => return write_output(&format!("{{\"error\":\"{e}\"}}")),
    };
    let Some(first) = subs.first() else {
        return write_output("{\"error\":\"empty packet\"}");
    };
    match parse_uncompressed_header(first) {
        Ok(fh) => {
            let ftype = match fh.frame_type {
                FrameType::KeyFrame => "key",
                FrameType::InterFrame if fh.intra_only => "intra_only",
                FrameType::InterFrame => "inter",
            };
            let bool_first_byte = if fh.uncompressed_header_bytes < first.len() {
                BoolDecoder::new(&first[fh.uncompressed_header_bytes..])
                    .map(|mut bd| bd.read_lit(8))
                    .unwrap_or(0)
            } else {
                0
            };
            let json = format!(
                "{{\"kind\":\"packet\",\"is_superframe\":{},\"subframes\":{},\"profile\":{},\"bit_depth\":{},\"frame_type\":\"{}\",\"width\":{},\"height\":{},\"base_q_idx\":{},\"color_space\":\"{}\",\"tile_cols_log2\":{},\"tile_rows_log2\":{},\"header_size\":{},\"entropy_lit8\":{}}}",
                sf.is_some(),
                subs.len(),
                fh.profile,
                fh.color_config.bit_depth,
                ftype,
                fh.width,
                fh.height,
                fh.quantizer.base_q_idx,
                fh.color_config.color_space.name(),
                fh.tile_cols_log2,
                fh.tile_rows_log2,
                fh.header_size_in_bytes,
                bool_first_byte
            );
            write_output(&json)
        }
        Err(e) => write_output(&format!("{{\"error\":\"{e}\"}}")),
    }
}
