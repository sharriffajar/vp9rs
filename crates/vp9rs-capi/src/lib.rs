//! Locked C ABI for `vp9rs` (`libvp9rs.so.0`).
//!
//! All exported symbols are prefixed with `vp9rs_`, perform strict null-pointer
//! guards, and wrap execution in `std::panic::catch_unwind` so panics never cross
//! the FFI boundary.

use core::slice;
use std::panic::catch_unwind;
use vp9rs_core::{
    encode_intra_keyframe, parse_ivf_header, parse_superframe_index, parse_uncompressed_header,
    split_superframe, BoolDecoder, FrameType, Yuv420Frame,
};

pub const VP9RS_OK: i32 = 0;
pub const VP9RS_ERR_NULL: i32 = -1;
pub const VP9RS_ERR_INVALID: i32 = -2;
pub const VP9RS_ERR_PANIC: i32 = -3;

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
        let hdr = parse_uncompressed_header(buf).map_err(|_| VP9RS_ERR_INVALID)?;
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
        let parsed = parse_superframe_index(buf).map_err(|_| VP9RS_ERR_INVALID)?;
        let mut info = Vp9rsSuperframeInfo::default();
        if let Some(sf) = parsed {
            info.is_superframe = 1;
            info.marker = sf.marker;
            info.bytes_per_framesize = sf.bytes_per_framesize as u8;
            info.frames_in_superframe = sf.frames_in_superframe as u8;
            for (i, &sz) in sf.frame_sizes.iter().take(8).enumerate() {
                info.frame_sizes[i] = sz as u32;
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
        let hdr = parse_ivf_header(buf).map_err(|_| VP9RS_ERR_INVALID)?;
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
    let res = catch_unwind(|| {
        let input = unsafe { slice::from_raw_parts(yuv, yuv_len) };
        let frame =
            Yuv420Frame::from_packed(width, height, input).map_err(|_| VP9RS_ERR_INVALID)?;
        let encoded = encode_intra_keyframe(&frame).map_err(|_| VP9RS_ERR_INVALID)?;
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
}
