# vp9rs

Clean-room, zero-dependency, 100% royalty-free pure-Rust **VP9 Video Bitstream, Entropy & Container** engine (`vdec-vp9` & `venc-vp9` targets on the FFmpeg Rust rewrite map).

Dual-licensed under `MIT OR Apache-2.0`.

## Honest Scope & Parity Status

| Component | Status | Notes |
| --- | --- | --- |
| VP9 Boolean Arithmetic Coder (§9.2.1-9.2.2) | **Full parity** | `BoolDecoder` / `BoolEncoder` (`read_bool`, `write_bool`, `read_lit`, `write_lit`, signed literals); exhaustive round-trip verified |
| Uncompressed Frame Header Parser & Writer (§6.2) | **Full parity** | Profiles 0/1/2/3, 8/10/12-bit, key/inter/intra-only/`show_existing_frame`, color config, frame & render sizes, loop filter, quantizer, segmentation, tile info, `header_size_in_bytes`; tested against real FFmpeg 6.1.1 `libvpx-vp9` output |
| Compressed Header Info Parser (§6.3) | **Subset** | Extracts `tx_mode` and lossless status using `BoolDecoder`; full probability table updates (`coef_probs`, `mv_probs`, mode probs) are not yet decoded |
| Annex B Superframe Index Parser & Builder | **Full parity** | Marker `0xC0..=0xDF`, 1..=4 bytes per frame size, 1..=8 frames per superframe, checked arithmetic anti-OOM |
| IVF Container Muxer / Demuxer (`DKIF` / `VP90`) | **Full parity** | Verified remux against `ffprobe -v warning` (0 warnings) |
| WebM Alpha Side-Stream Helper | **Full helper** | `BlockAdditional` (`BlockAddID = 1`) color+alpha pairing and 8-byte BE header pack/unpack for transparent WebM (`cef-rs`) |
| Keyframe Skeleton Builder | **Header skeleton only** | `build_header_skeleton_keyframe` emits valid VP9 uncompressed headers + minimal bool-coded compressed header skeleton; **NOT** a full pixel-reconstructing VP9 transform/quant/partition/mode encoder or decoder |
| Full VP9 Pixel Decode / Encode | **Not implemented** | No DCT/ADST/WHT transforms, intra/inter prediction, loop filter execution, or macroblock/superblock coding yet |

## Workspace Layout

- `crates/vp9rs-core`: `#![forbid(unsafe_code)]`, zero external crates
- `crates/vp9rs`: `#![forbid(unsafe_code)]`, safe high-level Rust API (`inspect_ivf_stream`)
- `crates/vp9rs-capi`: `cdylib`-only shared library (`SONAME libvp9rs.so.0`), locked `vp9rs_*` C ABI with `catch_unwind` and null guards
- `crates/vp9rs-diff-test`: Differential tests against local FFmpeg 6.1.1 `libvpx-vp9`, 30,000-iteration fuzz harness, and throughput benchmark
- `crates/vp9rs-web`: Minimal `wasm32-unknown-unknown` WASM inspector (`web/vp9rs_web.wasm`, 56 KB) + obsidian `#070709` UI (`web/index.html`)

## Release Benchmarks

Measured with `cargo run --release -p vp9rs-diff-test` on this machine:

| Benchmark | Throughput |
| --- | --- |
| `bool_coder` encode | 113.01 Msym/s |
| `bool_coder` decode | 107.81 Msym/s |
| `header_parse` | 2.04 Mframes/s (155.44 MB/s) |
| `superframe_split` | 11.22 Mpkts/s (16505.21 MB/s) |

## Verification

- `cargo fmt --all -- --check`: pass
- `cargo clippy --workspace --all-targets -- -D warnings`: 0 warnings
- `cargo test --workspace`: 6/6 integration/diff tests pass (including FFmpeg 6.1.1 `libvpx-vp9` alt-ref superframe parity and 30,000 malformed fuzz iterations with 0 panics)
- `cargo build --workspace --release`: 0 warnings
- `libvp9rs.so` SONAME: `libvp9rs.so.0`
- Exported C ABI symbols (6): `vp9rs_abi_version`, `vp9rs_bool_read_lit`, `vp9rs_count_subframes`, `vp9rs_parse_frame_header`, `vp9rs_parse_ivf_header`, `vp9rs_parse_superframe`
- `DT_NEEDED`: `libgcc_s.so.1`, `libc.so.6`, `ld-linux-x86-64.so.2`
- `web/vp9rs_web.wasm`: 56 KB (`wasm32-unknown-unknown --release`)

## C ABI

```c
uint32_t vp9rs_abi_version(void);
int32_t vp9rs_parse_frame_header(const uint8_t *data, size_t len, Vp9rsFrameInfo *out);
int32_t vp9rs_parse_superframe(const uint8_t *data, size_t len, Vp9rsSuperframeInfo *out);
int32_t vp9rs_count_subframes(const uint8_t *data, size_t len);
int32_t vp9rs_parse_ivf_header(const uint8_t *data, size_t len, Vp9rsIvfInfo *out);
int32_t vp9rs_bool_read_lit(const uint8_t *data, size_t len, uint8_t n_bits, uint32_t *out);
```

## Build & Test

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --workspace --release
cargo build -p vp9rs-web --target wasm32-unknown-unknown --release
cp target/wasm32-unknown-unknown/release/vp9rs_web.wasm web/vp9rs_web.wasm
```
