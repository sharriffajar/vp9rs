/*
 * vp9rs.h - Locked C ABI header for libvp9rs.so.0 (vp9rs-capi)
 *
 * Original code is dual-licensed under MIT OR Apache-2.0.
 * Normative VP9 tables from webmproject/libvpx remain BSD-3-Clause
 * (see LICENSE-BSD and NOTICE).
 *
 * Notes:
 * - All pointers passed to vp9rs_* functions must be non-null (unless stated
 *   otherwise) and buffers passed to copy/encode calls must not overlap.
 * - Vp9rsWebmEncoder handles are NOT thread-safe; serialize calls per handle.
 * - Each handle must be freed at most once with vp9rs_webm_enc_free.
 */

#ifndef VP9RS_H
#define VP9RS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VP9RS_OK                    0
#define VP9RS_ERR_NULL            (-1)
#define VP9RS_ERR_INVALID         (-2)
#define VP9RS_ERR_PANIC           (-3)
#define VP9RS_ERR_DIMENSIONS      (-4)
#define VP9RS_ERR_UNSUPPORTED     (-5)
#define VP9RS_ERR_PAYLOAD_TOO_LARGE (-6)

typedef struct Vp9rsFrameInfo {
    uint8_t profile;
    uint8_t bit_depth;
    uint8_t frame_type;          /* 0 = keyframe, 1 = inter frame */
    uint8_t show_frame;
    uint8_t show_existing_frame;
    uint8_t intra_only;
    uint8_t error_resilient;
    uint8_t base_q_idx;
    uint32_t width;
    uint32_t height;
    uint32_t render_width;
    uint32_t render_height;
    uint8_t color_space;
    uint8_t color_range;
    uint8_t subsampling_x;
    uint8_t subsampling_y;
    uint8_t tile_cols_log2;
    uint8_t tile_rows_log2;
    uint16_t header_size_in_bytes;
    uint32_t uncompressed_header_bytes;
} Vp9rsFrameInfo;

typedef struct Vp9rsSuperframeInfo {
    uint8_t is_superframe;
    uint8_t marker;
    uint8_t bytes_per_framesize;
    uint8_t frames_in_superframe;
    uint32_t frame_sizes[8];
} Vp9rsSuperframeInfo;

typedef struct Vp9rsIvfInfo {
    uint16_t version;
    uint16_t header_len;
    uint16_t width;
    uint16_t height;
    uint32_t timebase_den;
    uint32_t timebase_num;
    uint32_t num_frames;
} Vp9rsIvfInfo;

typedef struct Vp9rsWebmEncoder Vp9rsWebmEncoder;

uint32_t vp9rs_abi_version(void);
uint8_t vp9rs_crf_to_q(uint8_t crf);

int32_t vp9rs_parse_frame_header(const uint8_t *data, size_t len, Vp9rsFrameInfo *out);
int32_t vp9rs_parse_superframe(const uint8_t *data, size_t len, Vp9rsSuperframeInfo *out);
int32_t vp9rs_count_subframes(const uint8_t *data, size_t len);
int32_t vp9rs_parse_ivf_header(const uint8_t *data, size_t len, Vp9rsIvfInfo *out);
int32_t vp9rs_bool_read_lit(const uint8_t *data, size_t len, uint8_t n_bits, uint32_t *out);

int32_t vp9rs_encode_keyframe(
    uint32_t width,
    uint32_t height,
    const uint8_t *yuv,
    size_t yuv_len,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len
);

int32_t vp9rs_encode_keyframe_lossy(
    uint32_t width,
    uint32_t height,
    const uint8_t *yuv,
    size_t yuv_len,
    uint8_t q_idx,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len
);

Vp9rsWebmEncoder *vp9rs_webm_enc_new_ex(
    uint32_t width,
    uint32_t height,
    uint32_t fps_num,
    uint32_t fps_den,
    uint8_t q_idx,
    uint8_t has_alpha,
    int32_t *out_err
);
Vp9rsWebmEncoder *vp9rs_webm_enc_new(
    uint32_t width,
    uint32_t height,
    uint32_t fps_num,
    uint32_t fps_den,
    uint8_t q_idx,
    uint8_t has_alpha
);
int32_t vp9rs_webm_enc_set_gop(Vp9rsWebmEncoder *enc, uint32_t gop);
int32_t vp9rs_webm_enc_set_bitrate(Vp9rsWebmEncoder *enc, uint32_t bitrate_kbps, uint8_t is_cbr);
int32_t vp9rs_webm_enc_push_rgba(
    Vp9rsWebmEncoder *enc,
    const uint8_t *rgba,
    size_t rgba_len,
    uint8_t force_key
);
int32_t vp9rs_webm_enc_finalize(Vp9rsWebmEncoder *enc);
size_t vp9rs_webm_enc_data_len(const Vp9rsWebmEncoder *enc);
int32_t vp9rs_webm_enc_copy_data(const Vp9rsWebmEncoder *enc, uint8_t *out_buf, size_t out_cap);
void vp9rs_webm_enc_free(Vp9rsWebmEncoder *enc);

#ifdef __cplusplus
}
#endif

#endif /* VP9RS_H */
