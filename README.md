# vp9rs

Clean-room, zero-dependency, 100% royalty-free pure-Rust **VP9 Profile 0 Encoder, Bitstream, Entropy & Container** toolkit (`#![forbid(unsafe_code)]` in core and high-level crates).

Dual-licensed under `MIT OR Apache-2.0`.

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
| WebM Alpha Side-Stream & Muxer (`alpha.rs`, `webm.rs`) | **End-to-end** | `rgba_to_yuva420`, `mux_webm_vp9`, `WebmAlphaEncoder` (`V_VP9`, `AlphaMode = 1`, `BlockAdditions` `BlockAddID = 1`); verified `ffprobe` (0 warnings, `TAG:alpha_mode=1`) and `libvpx-vp9` `yuva420p` decode |
| Lossless Profile 0 Encoder | **Bit-exact** | Intra keyframes and inter P-frames (`LAST_FRAME`, `ZEROMV`), recursive edge `PARTITION_SPLIT` (`64 -> 32 -> 16 -> 8`); 764/764 bit-exact (`PSNR = inf dB`) on `1280x720` showreel |
| Lossy Profile 0 Encoder | **Zero-drift** | `TX_4X4`, `TX_8X8` (default), `TX_16X16` (opt-in), per-block `TX_MODE_SELECT`, intra modes (`DC`/`V`/`H`/`TM`) + `TX_8X8` ADST/DCT hybrid transforms (`intra.rs`, `adst.rs`), `NEWMV` diamond search + `ZEROMV`, optional 8-tap sub-pixel ME (`LossyConfig.subpel_me`), adaptive `skip_probs`, adaptive `coef_probs` (`TX_4X4`/`TX_8X8`/`TX_16X16`), adaptive `inter_mode_probs` & `mv_probs`, `Pass1Cache`, in-loop deblocking filter (`loopfilter.rs`, per-64x64 SB order matching `libvpx`), adaptive block partitioning (`64 -> 32 -> 16`, default on) |
| Full Pixel Decoder / Profile 1-3 Pixel Coding | **Out of current scope** | Header/metadata parsing covers Profiles 0-3; full pixel reconstruction and 10/12-bit coding are deferred in favor of the lightweight VP9 + Alpha / WASM scope |

See [docs/ROADMAP.md](docs/ROADMAP.md) for detailed history and measured numbers.

## Real Showreel Benchmark (`1280x720`, 764 frames, 24 fps, GOP 60)

Measured via `ffths-run` GOP-parallel pipeline against FFmpeg native `vp9` and `libvpx-vp9`:

| Config | Time | FPS | Size | PSNR avg | `ff_err` | `vpx_err` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vp9rs` `TX_4X4` baseline `q=64` | `6,165 ms` | `123.9 fps` | `26.47 MB` | `48.65 dB` | `0` | `0` |
| `vp9rs` P0 (`+ loopfilter + find_mv_refs_idx`) `q=64` | `9,396 ms` | `81.3 fps` | `11.52 MB` | `48.66 dB` | `0` | `0` |
| **`vp9rs` P1 (`+ adaptive_split` default) `q=64`** | **`8,681 ms`** | **`88.0 fps`** | **`11.18 MB`** | **`48.79 dB`** | **`0`** | **`0`** |
| **`vp9rs` P1 (`+ adaptive_split` default) `q=96`** | **`7,020 ms`** | **`108.8 fps`** | **`8.41 MB`** | **`46.31 dB`** | **`0`** | **`0`** |
| **`vp9rs` P1 (`+ adaptive_split` default) `q=128`** | **`6,730 ms`** | **`113.5 fps`** | **`5.66 MB`** | **`42.49 dB`** | **`0`** | **`0`** |
| `vp9rs` P1 (`split + tx_select + intra_modes`) `q=64` | `10,522 ms` | `72.6 fps` | `10.97 MB` | `48.44 dB` | `0` | `0` |
| `vp9rs` P1 (`split + tx_select + intra_modes`) `q=128` | `8,506 ms` | `89.8 fps` | `5.61 MB` | `42.68 dB` | `0` | `0` |
| `libvpx-vp9 -crf 32 -cpu-used 8` | `5,967 ms` | `128.0 fps` | `4.26 MB` | `47.11 dB` | `0` | `0` |

## Sub-Pixel ME (Opt-In, `LossyConfig.subpel_me`)

Verified bit-exact zero reconstruction drift against both FFmpeg native `vp9` and `libvpx-vp9` (`lossy_subpel_me_zero_drift_ffmpeg_and_libvpx`):
- `256x256 q=64, shift=(2,4)/8`: `2,320 -> 2,128 B` (`-8.3%`, `+0.03 dB`)
- `128x96 q=96, shift=(4,-2)/8`: `314 -> 246 B` (`-21.7%`, `+0.09 dB`)
- `256x256 q=40` mixed-sign: falls back to `ZEROMV` via the SAD gate where refinement loses `0.26 dB`

## Workspace Layout

- `crates/vp9rs-core`: `#![forbid(unsafe_code)]`, zero external crates
- `crates/vp9rs`: `#![forbid(unsafe_code)]`, safe high-level Rust API (`inspect_ivf_stream`)
- `crates/vp9rs-capi`: `cdylib`-only shared library (`SONAME libvp9rs.so.0`), locked `vp9rs_*` C ABI with `catch_unwind` and null guards
- `crates/vp9rs-diff-test`: Differential tests against local FFmpeg 6.1.1 `libvpx-vp9`, 40,000-iteration fuzz harness, and throughput benchmark
- `crates/vp9rs-web`: Minimal `wasm32-unknown-unknown` WASM inspector + WebM/Alpha encoder (`web/vp9rs_web.wasm`, 345 KB) + obsidian `#070709` UI (`web/index.html`)

## Verification

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
cargo build --workspace --release
cargo build -p vp9rs-web --target wasm32-unknown-unknown --release
cp target/wasm32-unknown-unknown/release/vp9rs_web.wasm web/vp9rs_web.wasm
```

Current release test suite: `43/43` passing (`vp9rs-core` `32/32`, `vp9rs-capi` `1/1`, `vp9rs-diff-test` `10/10`), `clippy -D warnings` clean.
End-to-end WASM test (Node.js `web/vp9rs_web.wasm`, `64x64`, 4 frames, `q=64`, `has_alpha=1`): `1,512 B` WebM, `ffprobe -v warning` 0 warnings (`TAG:alpha_mode=1`), `libvpx-vp9` decodes 4 `yuva420p` frames with exact `(0, 255, 128)` alpha regions.

## C ABI

```c
uint32_t vp9rs_abi_version(void);
int32_t vp9rs_parse_frame_header(const uint8_t *data, size_t len, Vp9rsFrameInfo *out);
int32_t vp9rs_parse_superframe(const uint8_t *data, size_t len, Vp9rsSuperframeInfo *out);
int32_t vp9rs_count_subframes(const uint8_t *data, size_t len);
int32_t vp9rs_parse_ivf_header(const uint8_t *data, size_t len, Vp9rsIvfInfo *out);
int32_t vp9rs_bool_read_lit(const uint8_t *data, size_t len, uint8_t n_bits, uint32_t *out);
```
