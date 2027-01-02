# vp9rs

Zero-dependency, 100% royalty-free pure-Rust **VP9 Profile 0 Encoder, Bitstream, Entropy & Container** toolkit (`#![forbid(unsafe_code)]` in core and high-level crates).

Live browser studio: **https://nvm.web.id/vp9rs/studio/** (overview: https://nvm.web.id/vp9rs/).

> **GPU Backend:** For `wgpu` compute-shader acceleration (Vulkan, Metal, DX12, WebGPU) built on `vp9rs-core 0.2`, see [`sharriffajar/vp9rs-gpu`](https://github.com/sharriffajar/vp9rs-gpu) (`AGPL-3.0-only OR LicenseRef-Commercial`, 10/10 bit-exact verified across NVIDIA Turing & AMD RDNA 2 Vulkan).

Original code is dual-licensed under `MIT OR Apache-2.0`. Normative VP9 probability, quantization, and scan-order tables derived from `webmproject/libvpx` remain under the BSD-3-Clause license (see [`LICENSE-BSD`](LICENSE-BSD) and [`NOTICE`](NOTICE)).

## Current Focus & Scope

`vp9rs` targets lightweight, safe, zero-dependency **VP9 Profile 0 + transparent WebM (VP9 + Alpha)** encoding and container/bitstream tooling in native Rust, C ABI, and WASM.

Rather than duplicating mature full-featured VP9 decoders or 10/12-bit codecs (or chasing the final few percent against `libvpx`), active scope is intentionally focused on:
- **Zero-drift Profile 0 encoding** (lossless and lossy, verified bit-exact against both FFmpeg native `vp9` and `libvpx-vp9`)
- **Transparent WebM (VP9 + Alpha)** side-stream tooling and end-to-end packaging
- **Lightweight Rust + WASM footprint** (no 30 MB `ffmpeg.wasm` download)
- **Focused compression/usability additions**: basic rate control (`CRF` / target bitrate), `NEARESTMV`/`NEARMV`, and WebM/Alpha WASM encoding

## Feature & Parity Status

| Component | Status | Notes |
| --- | --- | --- |
| VP9 Boolean Arithmetic Coder (§9.2.1-9.2.2) | **Full parity** | `BoolDecoder` / `BoolEncoder` (`read_bool`, `write_bool`, `read_lit`, `write_lit`, signed literals); exhaustive round-trip verified |
| Uncompressed Frame Header Parser & Writer (§6.2) | **Full parity** | Profiles 0/1/2/3, 8/10/12-bit, key/inter/intra-only/`show_existing_frame`, color config, frame & render sizes, loop filter, quantizer, segmentation, tile info, `header_size_in_bytes`; `interp_filter` mapping verified against FFmpeg & `libvpx-vp9` |
| Annex B Superframe Index Parser & Builder | **Full parity** | Marker `0xC0..=0xDF`, 1..=4 bytes per frame size, 1..=8 frames per superframe, checked arithmetic anti-OOM |
| IVF Container Muxer / Demuxer (`DKIF` / `VP90`) | **Full parity** | Verified remux against `ffprobe -v warning` (0 warnings) |
| WebM Alpha Side-Stream & Muxer (`alpha.rs`, `webm.rs`) | **End-to-end** | `rgba_to_yuva420`, `mux_webm_vp9`, `mux_webm_vp9_into`, `WebmAlphaEncoder` (`finish` / streaming `finish_into<W: Write + Seek>`, `V_VP9`, `AlphaMode = 1`, `BlockAdditions` `BlockAddID = 1`, `ReferenceBlock`, BT.601 studio `Colour`, `SeekHead` + `Cues`), `inspect_webm_summary`, and `RateControlMode` support; verified `ffprobe` (0 warnings, `TAG:alpha_mode=1`, `color_range=tv`) and `libvpx-vp9` `yuva420p` decode + seek |
| Lossless Profile 0 Encoder | **Bit-exact** | Intra keyframes and inter P-frames (`LAST_FRAME`, `ZEROMV`), recursive edge `PARTITION_SPLIT` (`64 -> 32 -> 16 -> 8`); verified bit-exact (`PSNR = inf dB`) against FFmpeg & `libvpx-vp9` |
| Lossy Profile 0 Encoder | **Zero-drift** | `TX_4X4`, `TX_8X8` (default), `TX_16X16` / `TX_32X32` (opt-in), per-block `TX_MODE_SELECT`, intra modes (`DC`/`V`/`H`/`TM`) + `TX_8X8` ADST/DCT hybrid transforms (`intra.rs`, `adst.rs`), `ZEROMV`/`NEARESTMV`/`NEARMV`/`NEWMV` RD-aware diamond search, 8-tap sub-pixel ME (`LossyConfig.subpel_me`, opt-in safe `portable_simd`), `GOLDEN_FRAME`/`ALTREF_FRAME` multi-ref, hidden lookahead `ALTREF` + `show_existing_frame`, `REFERENCE_MODE_SELECT` hybrid compound prediction (`LAST` + `ALTREF` across `ZEROMV`/`NEARESTMV`/`NEARMV`/`NEWMV` + joint `mv1` refinement), 4-segment Variance AQ + chroma `delta_q_uv`, 2-column parallel tiles (`tile_cols_log2 = 0 \| 1`), adaptive `skip`/`coef`/`inter_mode`/`mv`/`single_ref`/`comp_inter`/`comp_ref` probs with `Pass1Cache`, in-loop deblocking filter (`loopfilter.rs`, per-64x64 SB order + sharpness/ref/mode deltas), and adaptive partitioning (`64 -> 32 -> 16 -> 8`) |
| Full Pixel Decoder / Profile 1-3 Pixel Coding | **Out of current scope** | Header/metadata parsing covers Profiles 0-3; full pixel reconstruction and 10/12-bit coding are deferred in favor of the lightweight VP9 + Alpha / WASM scope |

See [docs/ROADMAP.md](docs/ROADMAP.md) for detailed history and measured numbers.

## Public Reproducible Benchmark (`park_joy_1080p50`, 500 frames, `1920x1080`, 50 fps, `--crf 32`, GOP 60)

Fixture: [Xiph.org Derf's Test Media `park_joy_1080p50.y4m`](https://media.xiph.org/video/derf/y4m/park_joy_1080p50.y4m) (public, royalty-free, uncompressed `yuv420p`, `sha256: fff79a02056bf94ef032394895ffb6354df961e6609693bf98ed77ef00a14886`).

Measured with `vp9rs-core` (`v0.4.1+` `main`) via `ffths-run` work-stealing GOP queue (`RUSTFLAGS="-C target-cpu=native"`, `Intel Xeon E5-2630 v4`, 12 cores, pure safe Rust `#![forbid(unsafe_code)]`) against `libvpx-vp9 -crf 32 -b:v 0 -cpu-used 8 -deadline realtime -row-mt 1`. Every output verified with zero decode errors in both FFmpeg native `vp9` (`ff_err`) and `libvpx-vp9` (`vpx_err`). All sizes are decimal MB (`10^6` bytes). On `park_joy_96f` (measured on `v0.3.2`), `quality` achieves **`+1.66%` PSNR BD-Rate** (`+15.77%` SSIM BD-Rate) vs `libvpx-vp9 -cpu-used 8`.

```bash
curl -fL "https://media.xiph.org/video/derf/y4m/park_joy_1080p50.y4m" -o park_joy_1080p50.y4m
ffmpeg -i park_joy_1080p50.y4m -pix_fmt yuv420p -f rawvideo park_joy_1080p50.yuv
ffths-run encode-webm park_joy_1080p50.yuv out.webm --width 1920 --height 1080 --fps 50 --crf 32 --preset balanced
```

### 12 CPU (full host)

| Preset / Config | Time | FPS | Size | SSIM | PSNR avg | `ff_err` | `vpx_err` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vp9rs` `--preset draft` | **`9,298 ms`** | **`53.8 fps`** | `112.77 MB` | `0.9011` | `32.99 dB` | `0` | `0` |
| `vp9rs` `--preset fast` | **`13,977 ms`** | **`35.8 fps`** | `71.08 MB` | `0.9087` | `33.51 dB` | `0` | `0` |
| `vp9rs` `--preset balanced` *(default, `--crf 32`)* | `18,012 ms` | `27.8 fps` | `65.79 MB` | `0.9109` | `33.58 dB` | `0` | `0` |
| `vp9rs` `--preset balanced --crf 32 --tiles 1` | **`17,011 ms`** | **`29.4 fps`** | **`63.38 MB`** | `0.9109` | `33.58 dB` | `0` | `0` |
| `vp9rs` `--preset quality --qindex 108` | `19,399 ms` | `25.8 fps` | `99.88 MB` | **`0.9360`** | `35.61 dB` | `0` | `0` |
| `vp9rs` `--preset quality --qindex 108 --tiles 1` | **`19,165 ms`** | **`26.1 fps`** | **`96.30 MB`** | **`0.9360`** | `35.61 dB` | `0` | `0` |
| `vp9rs` `--preset quality --qindex 108 --tiles 1 --altref-lag 15 --compound-hybrid` | `27,505 ms` | `18.2 fps` | `101.37 MB` | `0.9320` | **`35.82 dB`** | `0` | `0` |
| `libvpx-vp9 -crf 32 -cpu-used 8 -threads 12` | `15,239 ms` | `32.8 fps` | `96.13 MB` | `0.9377` | `35.70 dB` | `0` | `0` |

### 4 CPU (`taskset -c 0-3`)

| Preset / Config | Time | FPS | Size | SSIM | PSNR avg | `ff_err` | `vpx_err` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vp9rs` `--preset draft` | **`15,052 ms`** | **`33.2 fps`** | `112.77 MB` | `0.9011` | `32.99 dB` | `0` | `0` |
| `vp9rs` `--preset fast` | **`23,742 ms`** | **`21.1 fps`** | `71.08 MB` | `0.9087` | `33.51 dB` | `0` | `0` |
| `vp9rs` `--preset balanced` *(default, `--crf 32`)* | `31,140 ms` | `16.1 fps` | `65.79 MB` | `0.9109` | `33.58 dB` | `0` | `0` |
| `vp9rs` `--preset quality --qindex 108` | `33,760 ms` | `14.8 fps` | `99.88 MB` | **`0.9360`** | `35.61 dB` | `0` | `0` |
| `vp9rs` `--preset quality --qindex 108 --altref-lag 15 --compound-hybrid` | `45,535 ms` | `11.0 fps` | `101.42 MB` | `0.9320` | **`35.82 dB`** | `0` | `0` |
| `libvpx-vp9 -crf 32 -cpu-used 8 -threads 4` | `22,360 ms` | `22.4 fps` | `96.13 MB` | `0.9377` | `35.70 dB` | `0` | `0` |

> Note: Measured on `main` (post-`v0.4.1`) with full LTO (`RUSTFLAGS="-C target-cpu=native"`). All four presets stay tightly clustered in perceptual quality (`0.9011–0.9360` SSIM, `32.99–35.82 dB` PSNR), trading primarily speed and file size: `draft` runs at **`53.8 fps`** (12 CPU) / **`33.2 fps`** (4 CPU), `fast` drops file size **`-37%`** vs `draft` (`112.77 → 71.08 MB`) while keeping `35.8 fps` (12 CPU), and size-matched **`quality --qindex 108 --tiles 1` (`96.30 MB`)** nearly matches `libvpx-vp9 -cpu-used 8` (`96.13 MB`) on both **SSIM (`0.9360` vs `0.9377`)** and **PSNR (`35.61` vs `35.70 dB`)**. Opt-in `--altref-lag 15 --compound-hybrid` pushes PSNR past `libvpx-vp9` (**`35.82 dB`** vs `35.70 dB`) and achieves **`-4.61%` BD-Rate** vs `baseline_altref` on the 100f 4-point sweep (`ff_err=0 vpx_err=0`).

## Sub-Pixel ME (Opt-In, `LossyConfig.subpel_me`)

Verified bit-exact zero reconstruction drift against both FFmpeg native `vp9` and `libvpx-vp9` (`lossy_subpel_me_zero_drift_ffmpeg_and_libvpx`):
- `256x256 q=64, shift=(2,4)/8`: `2,320 -> 2,128 B` (`-8.3%`, `+0.03 dB`)
- `128x96 q=96, shift=(4,-2)/8`: `314 -> 246 B` (`-21.7%`, `+0.09 dB`)
- `256x256 q=40` mixed-sign: falls back to `ZEROMV` via the SAD gate where refinement loses `0.26 dB`

## Workspace Layout

- `crates/vp9rs-core`: `#![forbid(unsafe_code)]`, zero external crates
- `crates/vp9rs`: `#![forbid(unsafe_code)]`, safe high-level Rust API (`inspect_ivf_stream`)
- `crates/vp9rs-capi`: `cdylib`-only shared library (`SONAME libvp9rs.so.0`), 18 locked `vp9rs_*` C ABI symbols (header/superframe/IVF/bool parsers, lossless & lossy keyframe encoders, `crf_to_q`, and stateful WebM+Alpha encoder including `vp9rs_webm_enc_new_ex`) with `catch_unwind` and null guards
- `crates/vp9rs-diff-test`: Differential tests against local FFmpeg 6.1.1 `libvpx-vp9`, 40,000-iteration fuzz harness, and throughput benchmark
- `crates/vp9rs-web`: Minimal `wasm32-unknown-unknown` WASM inspector (WebM/IVF/raw) + WebM/Alpha encoder (`web/vp9rs_web.wasm`, `~549 KiB` with `tx32` & compound linked; live Studio currently serves the 392 KB pre-`tx32` build) + obsidian `#070709` Studio UI (`web/index.html`, live at https://nvm.web.id/vp9rs/studio/)

## CLI Usage (External: `ffths-run`)

`ffths-run` is a separate companion CLI repository (`sharriffajar/ffths`) that drives `vp9rs-core` with GOP-parallel encoding:

```bash
ffths-run encode-webm input.yuv output.webm --width 1280 --height 720 --fps 24 --crf 32
ffths-run encode-webm-alpha input.rgba output.webm --width 256 --height 256 --fps 30 --bitrate 600 --rc-mode cbr --gop 30
```

## Verification

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
cargo build --workspace --release
cargo build -p vp9rs-web --target wasm32-unknown-unknown --release
cp target/wasm32-unknown-unknown/release/vp9rs_web.wasm web/vp9rs_web.wasm
```

Current test suite (`v0.4.1+`, MSRV `1.88`): `104/104` passing (`vp9rs-core` `24/24` offline unit + `15/15` `proptest` + `10/10` audit regressions + `40/40` `ffmpeg_encoder` + `2/2` `ffmpeg_webm`, `vp9rs-capi` `3/3`, `vp9rs-diff-test` `10/10`), CI purity gate clean, `clippy -D warnings` clean, `cargo doc --no-deps --workspace` clean, `web/vp9rs_web.wasm` `562,386 B` (`~549 KiB`), and C11 header [`crates/vp9rs-capi/include/vp9rs.h`](crates/vp9rs-capi/include/vp9rs.h). See [`CHANGELOG.md`](CHANGELOG.md) for release notes.
End-to-end WASM test (Node.js `web/vp9rs_web.wasm`, `64x64`, 6 frames, `gop=3`, `CBR 400 kbps`, `has_alpha=1`): `ffprobe -v warning` 0 warnings (`TAG:alpha_mode=1`, `color_range=tv`, `color_space=bt470bg`), `vp9rs_web_inspect_ptr` confirms `has_colour`, `has_seek_head`, `has_cues`, `keyframes=2`, `reference_blocks=4`.

## C ABI (`libvp9rs.so.0`, 18 symbols)

```c
uint32_t vp9rs_abi_version(void);
int32_t vp9rs_parse_frame_header(const uint8_t *data, size_t len, Vp9rsFrameInfo *out);
int32_t vp9rs_parse_superframe(const uint8_t *data, size_t len, Vp9rsSuperframeInfo *out);
int32_t vp9rs_count_subframes(const uint8_t *data, size_t len);
int32_t vp9rs_parse_ivf_header(const uint8_t *data, size_t len, Vp9rsIvfInfo *out);
int32_t vp9rs_bool_read_lit(const uint8_t *data, size_t len, uint8_t n_bits, uint32_t *out);
uint8_t vp9rs_crf_to_q(uint8_t crf);
int32_t vp9rs_encode_keyframe(uint32_t w, uint32_t h, const uint8_t *yuv, size_t yuv_len, uint8_t *out, size_t cap, size_t *out_len);
int32_t vp9rs_encode_keyframe_lossy(uint32_t w, uint32_t h, const uint8_t *yuv, size_t yuv_len, uint8_t q_idx, uint8_t *out, size_t cap, size_t *out_len);
Vp9rsWebmEncoder *vp9rs_webm_enc_new_ex(uint32_t w, uint32_t h, uint32_t fps_num, uint32_t fps_den, uint8_t q_idx, uint8_t has_alpha, int32_t *out_err);
Vp9rsWebmEncoder *vp9rs_webm_enc_new(uint32_t w, uint32_t h, uint32_t fps_num, uint32_t fps_den, uint8_t q_idx, uint8_t has_alpha);
int32_t vp9rs_webm_enc_set_gop(Vp9rsWebmEncoder *enc, uint32_t gop);
int32_t vp9rs_webm_enc_set_bitrate(Vp9rsWebmEncoder *enc, uint32_t bitrate_kbps, uint8_t is_cbr);
int32_t vp9rs_webm_enc_push_rgba(Vp9rsWebmEncoder *enc, const uint8_t *rgba, size_t rgba_len, uint8_t force_key);
int32_t vp9rs_webm_enc_finalize(Vp9rsWebmEncoder *enc);
size_t vp9rs_webm_enc_data_len(const Vp9rsWebmEncoder *enc);
int32_t vp9rs_webm_enc_copy_data(const Vp9rsWebmEncoder *enc, uint8_t *out, size_t cap);
void vp9rs_webm_enc_free(Vp9rsWebmEncoder *enc);
```
