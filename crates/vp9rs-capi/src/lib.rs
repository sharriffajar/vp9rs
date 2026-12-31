//! Locked C ABI for `vp9rs` (`libvp9rs.so.0`).
//!
//! All exported symbols are prefixed with `vp9rs_`, perform strict null-pointer
//! guards, and wrap execution in `std::panic::catch_unwind` so panics never cross
//! the FFI boundary.

use core::slice;
use std::panic::{catch_unwind, AssertUnwindSafe};
use vp9rs_core::{
    crf_to_q, encode_intra_keyframe, encode_intra_keyframe_lossy_cfg, parse_ivf_header,
    parse_superframe_index, parse_uncompressed_header, split_superframe, BitrateMode, BoolDecoder,
    FrameType, LossyConfig, RateControlMode, Vp9Error, WebmAlphaEncoder, Yuv420Frame,
};

pub const VP9RS_OK: i32 = 0;
pub const VP9RS_ERR_NULL: i32 = -1;
pub const VP9RS_ERR_INVALID: i32 = -2;
pub const VP9RS_ERR_PANIC: i32 = -3;
pub const VP9RS_ERR_DIMENSIONS: i32 = -4;
pub const VP9RS_ERR_UNSUPPORTED: i32 = -5;
pub const VP9RS_ERR_PAYLOAD_TOO_LARGE: i32 = -6;

fn map_vp9_err(err: Vp9Error) -> i32 {
    match err {
        Vp9Error::InvalidDimensions { .. } => VP9RS_ERR_DIMENSIONS,
        Vp9Error::Unsupported(_) => VP9RS_ERR_UNSUPPORTED,
        Vp9Error::PayloadTooLarge { .. } => VP9RS_ERR_PAYLOAD_TOO_LARGE,
        Vp9Error::Truncated { .. }
        | Vp9Error::InvalidFrameMarker(_)
        | Vp9Error::NonZeroReservedBit
        | Vp9Error::InvalidProfile(_)
        | Vp9Error::InvalidSyncCode(_)
        | Vp9Error::InvalidColorConfig
        | Vp9Error::InvalidSuperframe(_)
        | Vp9Error::InvalidIvf(_)
        | Vp9Error::InvalidParameter(_)
        | Vp9Error::CompressedHeaderOutOfBounds { .. }
        | Vp9Error::InvalidAlphaMetadata(_) => VP9RS_ERR_INVALID,
    }
}

/// C-compatible VP9 uncompressed frame header summary.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct Vp9rsFrameInfo {
    pub profile: u8,
    pub bit_depth: u8,
    pub frame_type: u8,
    pub show_frame: u8,
    pub show_existing_frame: u8,
    pub intra_only: u8,
    pub error_resilient: u8,
    pub base_q_idx: u8,
    pub width: u32,
    pub height: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub color_space: u8,
    pub color_range: u8,
    pub subsampling_x: u8,
    pub subsampling_y: u8,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    pub header_size_in_bytes: u16,
    pub uncompressed_header_bytes: u32,
}

/// C-compatible VP9 superframe index summary.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct Vp9rsSuperframeInfo {
    pub is_superframe: u8,
    pub marker: u8,
    pub bytes_per_framesize: u8,
    pub frames_in_superframe: u8,
    pub frame_sizes: [u32; 8],
}

/// C-compatible IVF header summary.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct Vp9rsIvfInfo {
    pub version: u16,
    pub header_len: u16,
    pub width: u16,
    pub height: u16,
    pub timebase_den: u32,
    pub timebase_num: u32,
    pub num_frames: u32,
}

/// Returns the ABI version number (1).
#[no_mangle]
pub extern "C" fn vp9rs_abi_version() -> u32 {
    1
}

/// Parses a VP9 uncompressed frame header from `data[..len]`.
///
/// # Safety
/// `data` must be valid for reads of `len` bytes, and `out` must be valid for writes.
#[no_mangle]
pub unsafe extern "C" fn vp9rs_parse_frame_header(
    data: *const u8,
    len: usize,
    out: *mut Vp9rsFrameInfo,
) -> i32 {
    if data.is_null() || out.is_null() {
        return VP9RS_ERR_NULL;
    }
    let res = catch_unwind(|| {
        let buf = unsafe { slice::from_raw_parts(data, len) };
        let hdr = parse_uncompressed_header(buf).map_err(map_vp9_err)?;
        let info = Vp9rsFrameInfo {
            profile: hdr.profile,
            bit_depth: hdr.color_config.bit_depth,
            frame_type: match hdr.frame_type {
                FrameType::KeyFrame => 0,
                FrameType::InterFrame => 1,
            },
            show_frame: u8::from(hdr.show_frame),
            show_existing_frame: u8::from(hdr.show_existing_frame),
            intra_only: u8::from(hdr.intra_only),
            error_resilient: u8::from(hdr.error_resilient_mode),
            base_q_idx: hdr.quantizer.base_q_idx,
            width: hdr.width,
            height: hdr.height,
            render_width: hdr.render_width,
            render_height: hdr.render_height,
            color_space: hdr.color_config.color_space as u8,
            color_range: hdr.color_config.color_range as u8,
            subsampling_x: hdr.color_config.subsampling_x,
            subsampling_y: hdr.color_config.subsampling_y,
            tile_cols_log2: hdr.tile_cols_log2,
            tile_rows_log2: hdr.tile_rows_log2,
            header_size_in_bytes: hdr.header_size_in_bytes,
            uncompressed_header_bytes: hdr.uncompressed_header_bytes as u32,
        };
        unsafe { *out = info };
        Ok::<i32, i32>(VP9RS_OK)
    });
    match res {
        Ok(Ok(code)) => code,
        Ok(Err(code)) => code,
        Err(_) => VP9RS_ERR_PANIC,
    }
}

/// Checks and parses a VP9 Annex B superframe index at the tail of `data[..len]`.
///
/// # Safety
/// `data` must be valid for reads of `len` bytes, and `out` must be valid for writes.
#[no_mangle]
pub unsafe extern "C" fn vp9rs_parse_superframe(
    data: *const u8,
    len: usize,
    out: *mut Vp9rsSuperframeInfo,
) -> i32 {
    if data.is_null() || out.is_null() {
        return VP9RS_ERR_NULL;
    }
    let res = catch_unwind(|| {
        let buf = unsafe { slice::from_raw_parts(data, len) };
        let parsed = parse_superframe_index(buf).map_err(map_vp9_err)?;
        let mut info = Vp9rsSuperframeInfo::default();
        if let Some(sf) = parsed {
            info.is_superframe = 1;
            info.marker = sf.marker;
            info.bytes_per_framesize = sf.bytes_per_framesize as u8;
            info.frames_in_superframe = sf.frames_in_superframe as u8;
            for (i, &sz) in sf.frame_sizes.iter().take(8).enumerate() {
                info.frame_sizes[i] = u32::try_from(sz).map_err(|_| VP9RS_ERR_INVALID)?;
            }
        }
        unsafe { *out = info };
        Ok::<i32, i32>(VP9RS_OK)
    });
    match res {
        Ok(Ok(code)) => code,
        Ok(Err(code)) => code,
        Err(_) => VP9RS_ERR_PANIC,
    }
}

/// Returns the number of sub-frames inside a VP9 packet (1 for normal frame, 1..=8 for superframe).
///
/// # Safety
/// `data` must be valid for reads of `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn vp9rs_count_subframes(data: *const u8, len: usize) -> i32 {
    if data.is_null() {
        return VP9RS_ERR_NULL;
    }
    let res = catch_unwind(|| {
        let buf = unsafe { slice::from_raw_parts(data, len) };
        split_superframe(buf)
            .map(|v| v.len() as i32)
            .map_err(|_| VP9RS_ERR_INVALID)
    });
    match res {
        Ok(Ok(n)) => n,
        Ok(Err(code)) => code,
        Err(_) => VP9RS_ERR_PANIC,
    }
}

/// Parses a 32-byte IVF header from `data[..len]`.
///
/// # Safety
/// `data` must be valid for reads of `len` bytes, and `out` must be valid for writes.
#[no_mangle]
pub unsafe extern "C" fn vp9rs_parse_ivf_header(
    data: *const u8,
    len: usize,
    out: *mut Vp9rsIvfInfo,
) -> i32 {
    if data.is_null() || out.is_null() {
        return VP9RS_ERR_NULL;
    }
    let res = catch_unwind(|| {
        let buf = unsafe { slice::from_raw_parts(data, len) };
        let hdr = parse_ivf_header(buf).map_err(map_vp9_err)?;
        let info = Vp9rsIvfInfo {
            version: hdr.version,
            header_len: hdr.header_len,
            width: hdr.width,
            height: hdr.height,
            timebase_den: hdr.timebase_den,
            timebase_num: hdr.timebase_num,
            num_frames: hdr.num_frames,
        };
        unsafe { *out = info };
        Ok::<i32, i32>(VP9RS_OK)
    });
    match res {
        Ok(Ok(code)) => code,
        Ok(Err(code)) => code,
        Err(_) => VP9RS_ERR_PANIC,
    }
}

/// Decodes `n_bits` equiprobable literal bits using VP9 boolean decoding over `data[..len]`.
///
/// # Safety
/// `data` must be valid for reads of `len` bytes, and `out` must be valid for writes.
#[no_mangle]
pub unsafe extern "C" fn vp9rs_bool_read_lit(
    data: *const u8,
    len: usize,
    n_bits: u8,
    out: *mut u32,
) -> i32 {
    if data.is_null() || out.is_null() {
        return VP9RS_ERR_NULL;
    }
    if n_bits > 32 {
        return VP9RS_ERR_INVALID;
    }
    let res = catch_unwind(|| {
        let buf = unsafe { slice::from_raw_parts(data, len) };
        let mut bd = BoolDecoder::new(buf).map_err(|_| VP9RS_ERR_INVALID)?;
        let val = bd.read_lit(n_bits);
        unsafe { *out = val };
        Ok::<i32, i32>(VP9RS_OK)
    });
    match res {
        Ok(Ok(code)) => code,
        Ok(Err(code)) => code,
        Err(_) => VP9RS_ERR_PANIC,
    }
}

/// Returns `true` if `[a, a + a_len)` and `[b, b + b_len)` do not overlap in memory.
#[inline]
fn ranges_disjoint(a: *const u8, a_len: usize, b: *const u8, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return true;
    }
    let a_start = a as usize;
    let b_start = b as usize;
    let a_end = a_start.saturating_add(a_len);
    let b_end = b_start.saturating_add(b_len);
    a_end <= b_start || b_end <= a_start
}

/// Encodes a packed YUV420P 8-bit frame into a VP9 Profile 0 lossless intra-only keyframe.
///
/// Writes the encoded bytes into `out_buf[..out_cap]` and stores the written length in
/// `*out_len`. Returns `VP9RS_OK` on success, `VP9RS_ERR_NULL` on null pointers, or
/// `VP9RS_ERR_INVALID` on invalid dimensions, short input, or insufficient output capacity.
///
/// # Safety
/// `yuv` must be valid for reads of `yuv_len` bytes, `out_buf` must be valid for writes
/// of `out_cap` bytes, and `out_len` must be valid for writes.
#[no_mangle]
pub unsafe extern "C" fn vp9rs_encode_keyframe(
    width: u32,
    height: u32,
    yuv: *const u8,
    yuv_len: usize,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    if yuv.is_null() || out_buf.is_null() || out_len.is_null() {
        return VP9RS_ERR_NULL;
    }
    if !ranges_disjoint(yuv, yuv_len, out_buf, out_cap)
        || !ranges_disjoint(yuv, yuv_len, out_len.cast::<u8>(), size_of::<usize>())
        || !ranges_disjoint(out_buf, out_cap, out_len.cast::<u8>(), size_of::<usize>())
    {
        return VP9RS_ERR_INVALID;
    }
    let res = catch_unwind(|| {
        let input = unsafe { slice::from_raw_parts(yuv, yuv_len) };
        let frame = Yuv420Frame::from_packed(width, height, input).map_err(map_vp9_err)?;
        let encoded = encode_intra_keyframe(&frame).map_err(map_vp9_err)?;
        if encoded.len() > out_cap {
            return Err(VP9RS_ERR_INVALID);
        }
        let dst = unsafe { slice::from_raw_parts_mut(out_buf, out_cap) };
        dst[..encoded.len()].copy_from_slice(&encoded);
        unsafe { *out_len = encoded.len() };
        Ok::<i32, i32>(VP9RS_OK)
    });
    match res {
        Ok(Ok(code)) => code,
        Ok(Err(code)) => code,
        Err(_) => VP9RS_ERR_PANIC,
    }
}

/// Opaque handle for stateful RGBA -> WebM (VP9 Profile 0 + optional Alpha) encoding.
pub struct Vp9rsWebmEncoder {
    inner: Option<WebmAlphaEncoder>,
    finished: Vec<u8>,
    fps_num: u32,
    fps_den: u32,
}

/// Maps VP9 CRF (`0..=63`) to base quantizer index (`1..=255`).
#[no_mangle]
pub extern "C" fn vp9rs_crf_to_q(crf: u8) -> u8 {
    crf_to_q(crf)
}

/// Encodes a packed YUV420P 8-bit frame into a VP9 Profile 0 lossy intra keyframe.
///
/// `q_idx == 0` encodes lossless; `1..=255` encodes lossy with `LossyConfig::new(q_idx)`.
///
/// # Safety
/// `yuv` must be valid for reads of `yuv_len` bytes, `out_buf` must be valid for writes
/// of `out_cap` bytes, and `out_len` must be valid for writes.
#[no_mangle]
pub unsafe extern "C" fn vp9rs_encode_keyframe_lossy(
    width: u32,
    height: u32,
    yuv: *const u8,
    yuv_len: usize,
    q_idx: u8,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    if yuv.is_null() || out_buf.is_null() || out_len.is_null() {
        return VP9RS_ERR_NULL;
    }
    if !ranges_disjoint(yuv, yuv_len, out_buf, out_cap)
        || !ranges_disjoint(yuv, yuv_len, out_len.cast::<u8>(), size_of::<usize>())
        || !ranges_disjoint(out_buf, out_cap, out_len.cast::<u8>(), size_of::<usize>())
    {
        return VP9RS_ERR_INVALID;
    }
    if q_idx == 0 {
        return vp9rs_encode_keyframe(width, height, yuv, yuv_len, out_buf, out_cap, out_len);
    }
    let res = catch_unwind(|| {
        let input = unsafe { slice::from_raw_parts(yuv, yuv_len) };
        let frame = Yuv420Frame::from_packed(width, height, input).map_err(map_vp9_err)?;
        let (encoded, _) = encode_intra_keyframe_lossy_cfg(&frame, LossyConfig::new(q_idx))
            .map_err(map_vp9_err)?;
        if encoded.len() > out_cap {
            return Err(VP9RS_ERR_INVALID);
        }
        let dst = unsafe { slice::from_raw_parts_mut(out_buf, out_cap) };
        dst[..encoded.len()].copy_from_slice(&encoded);
        unsafe { *out_len = encoded.len() };
        Ok::<i32, i32>(VP9RS_OK)
    });
    match res {
        Ok(Ok(code)) => code,
        Ok(Err(code)) => code,
        Err(_) => VP9RS_ERR_PANIC,
    }
}

/// Allocates a new WebM (VP9 Profile 0 + optional Alpha) encoder handle and writes
/// a typed `VP9RS_*` status code into `out_err` when `out_err` is non-null.
///
/// Returns null on error. Free non-null handles with [`vp9rs_webm_enc_free`].
///
/// # Safety
/// If `out_err` is non-null, it must be valid for writing a single `i32`.
#[no_mangle]
pub unsafe extern "C" fn vp9rs_webm_enc_new_ex(
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    q_idx: u8,
    has_alpha: u8,
    out_err: *mut i32,
) -> *mut Vp9rsWebmEncoder {
    let write_err = |code: i32| {
        if !out_err.is_null() {
            unsafe { *out_err = code };
        }
    };
    let res = catch_unwind(|| {
        let enc = WebmAlphaEncoder::new(width, height, fps_num, fps_den, q_idx, has_alpha != 0)
            .map_err(map_vp9_err)?;
        Ok::<*mut Vp9rsWebmEncoder, i32>(Box::into_raw(Box::new(Vp9rsWebmEncoder {
            inner: Some(enc),
            finished: Vec::new(),
            fps_num,
            fps_den,
        })))
    });
    match res {
        Ok(Ok(ptr)) => {
            write_err(VP9RS_OK);
            ptr
        }
        Ok(Err(code)) => {
            write_err(code);
            core::ptr::null_mut()
        }
        Err(_) => {
            write_err(VP9RS_ERR_PANIC);
            core::ptr::null_mut()
        }
    }
}

/// Allocates a new WebM (VP9 Profile 0 + optional Alpha) encoder handle.
/// Returns null on invalid parameters or panic. Free with [`vp9rs_webm_enc_free`].
/// Prefer [`vp9rs_webm_enc_new_ex`] to retrieve the exact error code.
#[no_mangle]
pub extern "C" fn vp9rs_webm_enc_new(
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    q_idx: u8,
    has_alpha: u8,
) -> *mut Vp9rsWebmEncoder {
    unsafe {
        vp9rs_webm_enc_new_ex(
            width,
            height,
            fps_num,
            fps_den,
            q_idx,
            has_alpha,
            core::ptr::null_mut(),
        )
    }
}

/// Sets the keyframe interval (GOP size, minimum 1) on an active WebM encoder handle.
///
/// # Safety
/// `enc` must be a valid pointer returned by [`vp9rs_webm_enc_new`] (or null).
#[no_mangle]
pub unsafe extern "C" fn vp9rs_webm_enc_set_gop(enc: *mut Vp9rsWebmEncoder, gop: u32) -> i32 {
    if enc.is_null() {
        return VP9RS_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let handle = unsafe { &mut *enc };
        let inner = handle.inner.as_mut().ok_or(VP9RS_ERR_INVALID)?;
        inner.set_gop_size(gop.max(1));
        Ok::<i32, i32>(VP9RS_OK)
    }));
    match res {
        Ok(Ok(code)) => code,
        Ok(Err(code)) => code,
        Err(_) => VP9RS_ERR_PANIC,
    }
}

/// Enables target-bitrate rate control (`CBR` if `is_cbr != 0`, else `VBR`).
///
/// # Safety
/// `enc` must be a valid pointer returned by [`vp9rs_webm_enc_new`] (or null).
#[no_mangle]
pub unsafe extern "C" fn vp9rs_webm_enc_set_bitrate(
    enc: *mut Vp9rsWebmEncoder,
    bitrate_kbps: u32,
    is_cbr: u8,
) -> i32 {
    if enc.is_null() {
        return VP9RS_ERR_NULL;
    }
    if bitrate_kbps == 0 {
        return VP9RS_ERR_INVALID;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let handle = unsafe { &mut *enc };
        let fps_num = core::num::NonZeroU32::new(handle.fps_num).ok_or(VP9RS_ERR_INVALID)?;
        let fps_den = core::num::NonZeroU32::new(handle.fps_den).ok_or(VP9RS_ERR_INVALID)?;
        let inner = handle.inner.as_mut().ok_or(VP9RS_ERR_INVALID)?;
        let mode = if is_cbr != 0 {
            BitrateMode::Cbr
        } else {
            BitrateMode::Vbr
        };
        inner.set_rate_control(RateControlMode::TargetBitrate {
            bitrate_kbps,
            fps_num,
            fps_den,
            mode,
        });
        Ok::<i32, i32>(VP9RS_OK)
    }));
    match res {
        Ok(Ok(code)) => code,
        Ok(Err(code)) => code,
        Err(_) => VP9RS_ERR_PANIC,
    }
}

/// Pushes one packed 8-bit RGBA frame (`width * height * 4` bytes) into `enc`.
/// Returns `VP9RS_OK` on success.
///
/// # Safety
/// `enc` must be valid (or null); `rgba` must be valid for reads of `rgba_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn vp9rs_webm_enc_push_rgba(
    enc: *mut Vp9rsWebmEncoder,
    rgba: *const u8,
    rgba_len: usize,
    force_key: u8,
) -> i32 {
    if enc.is_null() || rgba.is_null() {
        return VP9RS_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let handle = unsafe { &mut *enc };
        let inner = handle.inner.as_mut().ok_or(VP9RS_ERR_INVALID)?;
        let buf = unsafe { slice::from_raw_parts(rgba, rgba_len) };
        inner.push_rgba(buf, force_key != 0).map_err(map_vp9_err)?;
        Ok::<i32, i32>(VP9RS_OK)
    }));
    match res {
        Ok(Ok(code)) => code,
        Ok(Err(code)) => code,
        Err(_) => VP9RS_ERR_PANIC,
    }
}

/// Finalizes the WebM container bytes inside `enc`. Retrieve size via
/// [`vp9rs_webm_enc_data_len`] and copy bytes via [`vp9rs_webm_enc_copy_data`].
///
/// # Safety
/// `enc` must be a valid pointer returned by [`vp9rs_webm_enc_new`] (or null).
#[no_mangle]
pub unsafe extern "C" fn vp9rs_webm_enc_finalize(enc: *mut Vp9rsWebmEncoder) -> i32 {
    if enc.is_null() {
        return VP9RS_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let handle = unsafe { &mut *enc };
        let inner = handle.inner.take().ok_or(VP9RS_ERR_INVALID)?;
        let bytes = inner.finish().map_err(map_vp9_err)?;
        handle.finished = bytes;
        Ok::<i32, i32>(VP9RS_OK)
    }));
    match res {
        Ok(Ok(code)) => code,
        Ok(Err(code)) => code,
        Err(_) => VP9RS_ERR_PANIC,
    }
}

/// Returns the finalized WebM byte length, or `0` if `enc` is null or not finalized.
///
/// # Safety
/// `enc` must be a valid pointer returned by [`vp9rs_webm_enc_new`] (or null).
#[no_mangle]
pub unsafe extern "C" fn vp9rs_webm_enc_data_len(enc: *const Vp9rsWebmEncoder) -> usize {
    if enc.is_null() {
        return 0;
    }
    unsafe { (*enc).finished.len() }
}

/// Copies finalized WebM bytes from `enc` into `out_buf[..out_cap]`.
///
/// # Safety
/// `enc` must be valid (or null); `out_buf` must be valid for writes of `out_cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn vp9rs_webm_enc_copy_data(
    enc: *const Vp9rsWebmEncoder,
    out_buf: *mut u8,
    out_cap: usize,
) -> i32 {
    if enc.is_null() || out_buf.is_null() {
        return VP9RS_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let handle = unsafe { &*enc };
        if handle.finished.is_empty() || handle.finished.len() > out_cap {
            return Err(VP9RS_ERR_INVALID);
        }
        if !ranges_disjoint(
            handle.finished.as_ptr(),
            handle.finished.len(),
            out_buf,
            out_cap,
        ) {
            return Err(VP9RS_ERR_INVALID);
        }
        let dst = unsafe { slice::from_raw_parts_mut(out_buf, out_cap) };
        dst[..handle.finished.len()].copy_from_slice(&handle.finished);
        Ok::<i32, i32>(VP9RS_OK)
    }));
    match res {
        Ok(Ok(code)) => code,
        Ok(Err(code)) => code,
        Err(_) => VP9RS_ERR_PANIC,
    }
}

/// Frees a handle allocated by [`vp9rs_webm_enc_new`]. Safe to call with null.
///
/// # Safety
/// `enc` must be null or a unique, live pointer returned by [`vp9rs_webm_enc_new`].
/// Calling this function twice on the same non-null pointer (double-free) is
/// undefined behavior; callers should set their pointer to null immediately after
/// freeing.
#[no_mangle]
pub unsafe extern "C" fn vp9rs_webm_enc_free(enc: *mut Vp9rsWebmEncoder) {
    if !enc.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(enc));
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn capi_null_guards_and_40k_fuzz() {
        assert_eq!(vp9rs_abi_version(), 1);
        unsafe {
            assert_eq!(
                vp9rs_parse_frame_header(core::ptr::null(), 0, core::ptr::null_mut()),
                VP9RS_ERR_NULL
            );
            assert_eq!(
                vp9rs_parse_superframe(core::ptr::null(), 0, core::ptr::null_mut()),
                VP9RS_ERR_NULL
            );
            assert_eq!(vp9rs_count_subframes(core::ptr::null(), 0), VP9RS_ERR_NULL);
            assert_eq!(
                vp9rs_parse_ivf_header(core::ptr::null(), 0, core::ptr::null_mut()),
                VP9RS_ERR_NULL
            );
            assert_eq!(
                vp9rs_bool_read_lit(core::ptr::null(), 0, 8, core::ptr::null_mut()),
                VP9RS_ERR_NULL
            );
            let mut out = 0u32;
            let sample = [0xAAu8; 8];
            assert_eq!(
                vp9rs_bool_read_lit(sample.as_ptr(), sample.len(), 33, &mut out),
                VP9RS_ERR_INVALID
            );
            assert_eq!(
                vp9rs_encode_keyframe(
                    64,
                    64,
                    core::ptr::null(),
                    0,
                    core::ptr::null_mut(),
                    0,
                    core::ptr::null_mut()
                ),
                VP9RS_ERR_NULL
            );
            let yuv = vec![128u8; 128 * 128 * 3 / 2];
            let mut enc_buf = [0u8; 256];
            let mut enc_len = 0usize;
            assert_eq!(
                vp9rs_encode_keyframe(
                    128,
                    128,
                    yuv.as_ptr(),
                    yuv.len(),
                    enc_buf.as_mut_ptr(),
                    4,
                    &mut enc_len
                ),
                VP9RS_ERR_INVALID
            );
            assert_eq!(
                vp9rs_encode_keyframe(
                    128,
                    128,
                    yuv.as_ptr(),
                    yuv.len(),
                    enc_buf.as_mut_ptr(),
                    enc_buf.len(),
                    &mut enc_len
                ),
                VP9RS_OK
            );
            assert!(enc_len > 0 && enc_len < 64);
        }

        let mut rng = Xorshift64(0xCAFE_BABE_DEAD_BEEF);
        let mut buf = Vec::with_capacity(128);
        let mut fi = Vp9rsFrameInfo::default();
        let mut sfi = Vp9rsSuperframeInfo::default();
        let mut ivfi = Vp9rsIvfInfo::default();
        let mut lit_out = 0u32;

        for i in 0..40_000usize {
            let len = (rng.next() % 128) as usize;
            buf.clear();
            for _ in 0..len {
                buf.push((rng.next() & 0xFF) as u8);
            }
            if i % 4 == 0 && !buf.is_empty() {
                buf[0] = (buf[0] & 0x3F) | 0x80;
            }
            if i % 5 == 0 && buf.len() >= 4 {
                let m = 0xC0 | ((rng.next() as u8) & 0x1F);
                let idx = buf.len() - 1;
                buf[idx] = m;
            }
            unsafe {
                let _ = vp9rs_parse_frame_header(buf.as_ptr(), buf.len(), &mut fi);
                let _ = vp9rs_parse_superframe(buf.as_ptr(), buf.len(), &mut sfi);
                let _ = vp9rs_count_subframes(buf.as_ptr(), buf.len());
                let _ = vp9rs_parse_ivf_header(buf.as_ptr(), buf.len(), &mut ivfi);
                let n = (rng.next() % 34) as u8;
                let _ = vp9rs_bool_read_lit(buf.as_ptr(), buf.len(), n, &mut lit_out);
            }
        }
    }

    #[test]
    fn capi_lossy_and_webm_alpha_roundtrip() {
        assert_eq!(vp9rs_crf_to_q(32), 128);
        assert_eq!(vp9rs_crf_to_q(16), 64);
        unsafe {
            assert_eq!(
                vp9rs_encode_keyframe_lossy(
                    64,
                    64,
                    core::ptr::null(),
                    0,
                    64,
                    core::ptr::null_mut(),
                    0,
                    core::ptr::null_mut()
                ),
                VP9RS_ERR_NULL
            );
            let yuv = vec![128u8; 64 * 64 * 3 / 2];
            let mut out = [0u8; 4096];
            let mut out_len = 0usize;
            assert_eq!(
                vp9rs_encode_keyframe_lossy(
                    64,
                    64,
                    yuv.as_ptr(),
                    yuv.len(),
                    96,
                    out.as_mut_ptr(),
                    out.len(),
                    &mut out_len
                ),
                VP9RS_OK
            );
            assert!(out_len > 0);

            assert!(vp9rs_webm_enc_new(0, 64, 30, 1, 64, 1).is_null());
            let mut err_code = VP9RS_OK;
            assert!(vp9rs_webm_enc_new_ex(0, 64, 30, 1, 64, 1, &mut err_code).is_null());
            assert_eq!(err_code, VP9RS_ERR_DIMENSIONS);
            assert!(vp9rs_webm_enc_new_ex(4097, 64, 30, 1, 64, 1, &mut err_code).is_null());
            assert_eq!(err_code, VP9RS_ERR_UNSUPPORTED);
            assert!(vp9rs_webm_enc_new_ex(64, 64, 0, 1, 64, 1, &mut err_code).is_null());
            assert_eq!(err_code, VP9RS_ERR_INVALID);
            assert_eq!(
                vp9rs_webm_enc_finalize(core::ptr::null_mut()),
                VP9RS_ERR_NULL
            );
            let enc = vp9rs_webm_enc_new_ex(32, 32, 30, 1, 64, 1, &mut err_code);
            assert_eq!(err_code, VP9RS_OK);
            assert!(!enc.is_null());
            assert_eq!(vp9rs_webm_enc_set_gop(enc, 2), VP9RS_OK);
            assert_eq!(vp9rs_webm_enc_set_bitrate(enc, 400, 1), VP9RS_OK);
            let rgba = vec![180u8; 32 * 32 * 4];
            assert_eq!(
                vp9rs_webm_enc_push_rgba(enc, rgba.as_ptr(), rgba.len(), 0),
                VP9RS_OK
            );
            assert_eq!(
                vp9rs_webm_enc_push_rgba(enc, rgba.as_ptr(), rgba.len(), 0),
                VP9RS_OK
            );
            assert_eq!(vp9rs_webm_enc_finalize(enc), VP9RS_OK);
            let webm_len = vp9rs_webm_enc_data_len(enc);
            assert!(webm_len > 64);
            let mut webm_buf = vec![0u8; webm_len];
            assert_eq!(
                vp9rs_webm_enc_copy_data(enc, webm_buf.as_mut_ptr(), webm_buf.len()),
                VP9RS_OK
            );
            assert_eq!(&webm_buf[0..4], &[0x1A, 0x45, 0xDF, 0xA3]);
            vp9rs_webm_enc_free(enc);
            vp9rs_webm_enc_free(core::ptr::null_mut());
        }
    }

    #[test]
    fn capi_rejects_overlapping_input_and_output_buffers() {
        let mut shared = vec![128u8; 64 * 64 * 3];
        let yuv_len = 64 * 64 * 3 / 2;
        let mut out_len = 0usize;
        unsafe {
            assert_eq!(
                vp9rs_encode_keyframe(
                    64,
                    64,
                    shared.as_ptr(),
                    yuv_len,
                    shared.as_mut_ptr().add(16),
                    4096,
                    &mut out_len
                ),
                VP9RS_ERR_INVALID
            );
            assert_eq!(
                vp9rs_encode_keyframe_lossy(
                    64,
                    64,
                    shared.as_ptr(),
                    yuv_len,
                    96,
                    shared.as_mut_ptr().add(16),
                    4096,
                    &mut out_len
                ),
                VP9RS_ERR_INVALID
            );
            assert_eq!(
                vp9rs_encode_keyframe_lossy(
                    64,
                    64,
                    shared.as_ptr(),
                    yuv_len,
                    96,
                    shared.as_mut_ptr().add(yuv_len),
                    4096,
                    &mut out_len
                ),
                VP9RS_OK
            );
            assert!(out_len > 0);
        }
    }
}
