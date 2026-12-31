//! Minimal `wasm32-unknown-unknown` VP9 inspector and WebM (VP9 + Alpha) encoder.
//!
//! # Threading invariant
//! This crate stores scratch buffers and encoder session state in `static mut`
//! globals assuming single-threaded `wasm32-unknown-unknown` execution (no
//! WebAssembly threads / shared memory). Do not invoke these exports concurrently
//! from multiple threads.

use core::slice;
use vp9rs_core::{
    demux_ivf, inspect_webm_summary, parse_superframe_index, parse_uncompressed_header,
    split_superframe, BitrateMode, BoolDecoder, FrameType, RateControlMode, WebmAlphaEncoder,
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
    const TRUNCATED_JSON: &[u8] = b"{\"error\":\"output truncated\"}";
    let cap = 16 * 1024;
    let raw = s.as_bytes();
    let bytes = if raw.len() > cap { TRUNCATED_JSON } else { raw };
    let n = bytes.len();
    unsafe {
        let out = core::ptr::addr_of_mut!(OUTPUT_BUF) as *mut u8;
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), out, n);
        OUTPUT_LEN = n;
    }
    n as i32
}

fn escape_json_str(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn inspect_bytes(data: &[u8]) -> i32 {
    if data.is_empty() {
        return write_output("{\"error\":\"invalid input length\"}");
    }

    if data.len() >= 4 && data[0..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        return match inspect_webm_summary(data) {
            Ok(s) => {
                let mc = s
                    .matrix_coefficients
                    .map_or_else(|| "null".to_owned(), |v| v.to_string());
                let cr = s
                    .color_range
                    .map_or_else(|| "null".to_owned(), |v| v.to_string());
                let dur = if s.duration_ms.is_finite() {
                    s.duration_ms
                } else {
                    0.0
                };
                let json = format!(
                    "{{\"kind\":\"webm\",\"codec_id\":\"{}\",\"width\":{},\"height\":{},\"alpha_mode\":{},\"has_colour\":{},\"matrix_coefficients\":{},\"color_range\":{},\"has_seek_head\":{},\"has_cues\":{},\"duration_ms\":{:.2},\"clusters\":{},\"blocks\":{},\"simple_blocks\":{},\"block_groups\":{},\"alpha_blocks\":{},\"keyframes\":{},\"reference_blocks\":{}}}",
                    escape_json_str(&s.codec_id),
                    s.width,
                    s.height,
                    s.alpha_mode,
                    s.has_colour,
                    mc,
                    cr,
                    s.has_seek_head,
                    s.has_cues,
                    dur,
                    s.clusters,
                    s.blocks,
                    s.simple_blocks,
                    s.block_groups,
                    s.alpha_blocks,
                    s.keyframes,
                    s.reference_blocks
                );
                write_output(&json)
            }
            Err(e) => write_output(&format!(
                "{{\"error\":\"{}\"}}",
                escape_json_str(&e.to_string())
            )),
        };
    }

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
            Err(e) => write_output(&format!(
                "{{\"error\":\"{}\"}}",
                escape_json_str(&e.to_string())
            )),
        };
    }

    // Otherwise treat input as a raw VP9 packet (single frame or superframe).
    let sf = match parse_superframe_index(data) {
        Ok(s) => s,
        Err(e) => {
            return write_output(&format!(
                "{{\"error\":\"{}\"}}",
                escape_json_str(&e.to_string())
            ))
        }
    };
    let subs = match split_superframe(data) {
        Ok(v) => v,
        Err(e) => {
            return write_output(&format!(
                "{{\"error\":\"{}\"}}",
                escape_json_str(&e.to_string())
            ))
        }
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
        Err(e) => write_output(&format!(
            "{{\"error\":\"{}\"}}",
            escape_json_str(&e.to_string())
        )),
    }
}

/// Inspects a WebM, IVF stream, or raw VP9 packet stored in `INPUT_BUF[..len]`,
/// writing a JSON summary to `OUTPUT_BUF`.
#[no_mangle]
pub extern "C" fn vp9rs_web_inspect(len: usize) -> i32 {
    let cap = 256 * 1024;
    if len == 0 || len > cap {
        return write_output("{\"error\":\"invalid input length\"}");
    }
    let data = unsafe { slice::from_raw_parts(core::ptr::addr_of!(INPUT_BUF) as *const u8, len) };
    inspect_bytes(data)
}

/// Returns `true` if `[ptr, ptr + len)` overlaps the static `OUTPUT_BUF`.
fn overlaps_output_buf(ptr: *const u8, len: usize) -> bool {
    let p_start = ptr as usize;
    let Some(p_end) = p_start.checked_add(len) else {
        return true;
    };
    let o_start = core::ptr::addr_of!(OUTPUT_BUF) as usize;
    let o_end = o_start + 16 * 1024;
    p_start < o_end && o_start < p_end
}

/// Inspects a WebM, IVF stream, or raw VP9 packet from any linear-memory buffer
/// (no 256 KB static buffer limit), writing a JSON summary to `OUTPUT_BUF`.
///
/// # Safety
/// `ptr` must be valid for reads of `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn vp9rs_web_inspect_ptr(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len == 0 || overlaps_output_buf(ptr, len) {
        return write_output("{\"error\":\"invalid input pointer or length\"}");
    }
    let data = slice::from_raw_parts(ptr, len);
    inspect_bytes(data)
}

// ---------------------------------------------------------------------------
// End-to-end RGBA -> WebM (VP9 Profile 0 + optional Alpha) WASM encoder API
// ---------------------------------------------------------------------------

static mut ENC_STATE: Option<WebmAlphaEncoder> = None;
static mut ENC_OUTPUT: Vec<u8> = Vec::new();
static mut ENC_FPS_NUM: u32 = 30;
static mut ENC_FPS_DEN: u32 = 1;
static mut ALLOC_TABLE: Vec<(usize, usize)> = Vec::new();

/// Allocates `size` bytes in WASM linear memory for JS callers to write RGBA frames.
/// Returns null when `size == 0`, exceeds 256 MiB, or allocation fails.
#[no_mangle]
pub extern "C" fn vp9rs_web_alloc(size: usize) -> *mut u8 {
    const MAX_ALLOC: usize = 256 * 1024 * 1024;
    if size == 0 || size > MAX_ALLOC {
        return core::ptr::null_mut();
    }
    let mut buf = Vec::<u8>::new();
    if buf.try_reserve_exact(size).is_err() {
        return core::ptr::null_mut();
    }
    let ptr = buf.as_mut_ptr();
    let cap = buf.capacity();
    unsafe {
        (*core::ptr::addr_of_mut!(ALLOC_TABLE)).push((ptr as usize, cap));
    }
    core::mem::forget(buf);
    ptr
}

/// Frees a buffer previously allocated with `vp9rs_web_alloc`.
/// Verifies `ptr` against the live allocation table and ignores unknown pointers
/// or mismatched caller-supplied sizes to prevent UB on host JS bugs.
///
/// # Safety
/// `ptr` must be null or a live allocation returned by `vp9rs_web_alloc`.
#[no_mangle]
pub unsafe extern "C" fn vp9rs_web_free(ptr: *mut u8, _size: usize) {
    if ptr.is_null() {
        return;
    }
    let addr = ptr as usize;
    let table = &mut *core::ptr::addr_of_mut!(ALLOC_TABLE);
    if let Some(pos) = table.iter().position(|&(p, _)| p == addr) {
        let (_, cap) = table.swap_remove(pos);
        let _ = Vec::from_raw_parts(ptr, 0, cap);
    }
}

/// Initializes a new WebM (VP9 Profile 0 + optional Alpha) encoder session.
/// Returns `0` on success, or negative on error (details in `vp9rs_web_output_ptr`).
#[no_mangle]
pub extern "C" fn vp9rs_web_enc_new(
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    q_idx: u8,
    has_alpha: u32,
) -> i32 {
    unsafe {
        (*core::ptr::addr_of_mut!(ENC_OUTPUT)).clear();
        match WebmAlphaEncoder::new(width, height, fps_num, fps_den, q_idx, has_alpha != 0) {
            Ok(enc) => {
                ENC_STATE = Some(enc);
                ENC_FPS_NUM = fps_num;
                ENC_FPS_DEN = fps_den;
                0
            }
            Err(e) => {
                ENC_STATE = None;
                write_output(&format!(
                    "{{\"error\":\"{}\"}}",
                    escape_json_str(&e.to_string())
                ));
                -1
            }
        }
    }
}

/// Configures the GOP (keyframe interval) for the active encoder.
#[no_mangle]
pub extern "C" fn vp9rs_web_enc_set_gop(gop: u32) -> i32 {
    unsafe {
        let Some(enc) = (*core::ptr::addr_of_mut!(ENC_STATE)).as_mut() else {
            write_output("{\"error\":\"encoder not initialized\"}");
            return -1;
        };
        enc.set_gop_size(gop.max(1));
        0
    }
}

/// Enables target-bitrate rate control (`CBR` if `is_cbr != 0`, else `VBR`)
/// on the active encoder, overriding the static `q_idx`.
#[no_mangle]
pub extern "C" fn vp9rs_web_enc_set_bitrate(bitrate_kbps: u32, is_cbr: u32) -> i32 {
    if bitrate_kbps == 0 {
        write_output("{\"error\":\"bitrate_kbps must be > 0\"}");
        return -1;
    }
    unsafe {
        let Some(enc) = (*core::ptr::addr_of_mut!(ENC_STATE)).as_mut() else {
            write_output("{\"error\":\"encoder not initialized\"}");
            return -2;
        };
        let mode = if is_cbr != 0 {
            BitrateMode::Cbr
        } else {
            BitrateMode::Vbr
        };
        let (Some(fps_num), Some(fps_den)) = (
            core::num::NonZeroU32::new(ENC_FPS_NUM),
            core::num::NonZeroU32::new(ENC_FPS_DEN),
        ) else {
            write_output("{\"error\":\"fps_num and fps_den must be > 0\"}");
            return -1;
        };
        enc.set_rate_control(RateControlMode::TargetBitrate {
            bitrate_kbps,
            fps_num,
            fps_den,
            mode,
        });
        0
    }
}

/// Pushes one packed RGBA frame (`width * height * 4` bytes) into the active encoder.
/// Returns frame count (>= 1) on success, or negative on error.
///
/// # Safety
/// `rgba_ptr` must be valid for reads of `rgba_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn vp9rs_web_enc_push_rgba(
    rgba_ptr: *const u8,
    rgba_len: usize,
    force_key: u32,
) -> i32 {
    if rgba_ptr.is_null() || overlaps_output_buf(rgba_ptr, rgba_len) {
        write_output("{\"error\":\"null or invalid rgba pointer\"}");
        return -1;
    }
    let rgba = slice::from_raw_parts(rgba_ptr, rgba_len);
    let Some(enc) = (*core::ptr::addr_of_mut!(ENC_STATE)).as_mut() else {
        write_output("{\"error\":\"encoder not initialized\"}");
        return -2;
    };
    match enc.push_rgba(rgba, force_key != 0) {
        Ok(()) => enc.frame_count() as i32,
        Err(e) => {
            write_output(&format!(
                "{{\"error\":\"{}\"}}",
                escape_json_str(&e.to_string())
            ));
            -3
        }
    }
}

/// Finalizes the active encoder into WebM bytes stored in `vp9rs_web_enc_data_ptr`.
/// Returns byte length (>= 0) on success, or negative on error.
#[no_mangle]
pub extern "C" fn vp9rs_web_enc_finish() -> i32 {
    unsafe {
        let Some(enc) = (*core::ptr::addr_of_mut!(ENC_STATE)).take() else {
            write_output("{\"error\":\"encoder not initialized\"}");
            return -1;
        };
        match enc.finish() {
            Ok(bytes) => match i32::try_from(bytes.len()) {
                Ok(len) => {
                    ENC_OUTPUT = bytes;
                    len
                }
                Err(_) => {
                    (*core::ptr::addr_of_mut!(ENC_OUTPUT)).clear();
                    write_output("{\"error\":\"encoded WebM exceeds i32 length limit\"}");
                    -3
                }
            },
            Err(e) => {
                (*core::ptr::addr_of_mut!(ENC_OUTPUT)).clear();
                write_output(&format!(
                    "{{\"error\":\"{}\"}}",
                    escape_json_str(&e.to_string())
                ));
                -2
            }
        }
    }
}

/// Pointer to the finalized WebM bytes produced by `vp9rs_web_enc_finish`.
#[no_mangle]
pub extern "C" fn vp9rs_web_enc_data_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(ENC_OUTPUT)).as_ptr() }
}

/// Byte length of the finalized WebM buffer.
#[no_mangle]
pub extern "C" fn vp9rs_web_enc_data_len() -> usize {
    unsafe { (*core::ptr::addr_of!(ENC_OUTPUT)).len() }
}

/// Releases active encoder state and output buffer memory.
#[no_mangle]
pub extern "C" fn vp9rs_web_enc_reset() {
    unsafe {
        ENC_STATE = None;
        ENC_OUTPUT = Vec::new();
    }
}
