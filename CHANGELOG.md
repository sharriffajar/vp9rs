# Changelog

All notable changes to `vp9rs` are documented in this file.

## [0.2.0] - 2026-12-29

### Added
- **Lossy VP9 Profile 0 encoder** (pure safe Rust, `#![forbid(unsafe_code)]`, zero external dependencies):
  - `TX_4X4`, `TX_8X8` (`ALLOW_8X8`, default), `TX_16X16` (opt-in), `TX_32X32` (opt-in), and per-block `TX_MODE_SELECT`.
  - Adaptive `skip_probs`, `coef_probs` (4x4, 8x8, 16x16, 32x32), `inter_mode_probs`, `single_ref_probs`, and `mv_probs` with `Pass1Cache` replay.
  - Adaptive block partitioning (`64 -> 32 -> 16`, enabled by default).
  - Intra prediction modes (`DC`, `V`, `H`, `TM`) with hybrid ADST/DCT `TX_8X8` transforms (`intra.rs`, `adst.rs`).
  - Motion estimation (`NEWMV`, `NEARESTMV`, `NEARMV`, `ZEROMV`) with opt-in half/quarter-pel `EIGHTTAP_REGULAR` refinement (`subpel_me`).
  - Multi-reference frames (`GOLDEN_FRAME` / `ALTREF_FRAME`), hidden lookahead `ALTREF` primitives (`show_frame = false`, 1-byte `build_show_existing_frame_packet`), and `COMPOUND_REFERENCE` prediction (`encode_inter_frame_lossy_compound`).
  - In-loop deblocking filter (`loopfilter.rs`) with `LoopFilterTuning` (`sharpness`, `ref_deltas`, `mode_deltas`).
  - Per-GOP rate control (`rc.rs`): `FixedQ`, `Crf`, and `TargetBitrate` (`Cbr` / `Vbr`).
- **WebM + Alpha & WASM Studio**:
  - End-to-end RGBA -> WebM (VP9 Profile 0 + Alpha side-stream, `AlphaMode = 1`, `SeekHead`, `Cues`, BT.601 `Colour`) in `vp9rs-core` and `vp9rs-web` (`461,558 B` release WASM).
- **Analysis-to-entropy & zero-copy GPU handoff contracts** (`vp9rs_core::backend`):
  - `FrameAnalysis`, `BlockDecision` (24-byte WGSL-aligned LE layout), `PackedCoeffBuffer` (`V9CB`), `PackedFrameAnalysis`, `EntropyStateSnapshot` (`V9ES`, 984-byte 4-byte-aligned probability snapshot), `ZeroCopyFrameDesc`, and `read_aligned_rgba_to_yuva420`.
- **C ABI & Tooling**:
  - C11/C++ header [`crates/vp9rs-capi/include/vp9rs.h`](crates/vp9rs-capi/include/vp9rs.h) for all 17 exported `vp9rs_*` symbols (`cc -std=c11 -Wall -Wextra -Werror` clean).
  - `LICENSE-BSD` and `NOTICE` documenting BSD-3-Clause normative VP9 specification tables from `webmproject/libvpx`.
  - Regression test suite `crates/vp9rs-core/tests/audit_regressions.rs` (`10` tests).
  - `rust-version = "1.88"` across the workspace.

### Fixed
- Resolved all 2026-12-29 independent audit High (`H1`-`H6`), Medium (`M1`-`M5`, `M7`), and selected Low/Nit findings (`L1`-`L3`, `L5`, `L14`-`L16`, `L26`, `L28`, `L29`, `L32`-`L35`):
  - Bounded EBML ID/size reading and `MAX_WEBM_INSPECT_DEPTH = 32` in `inspect_webm_summary` (prevents inverted-slice panics and stack overflow).
  - Clamped `should_use_tx_thresh` reference coordinates for `tx_select + subpel_me`.
  - Rejected `width > 4096` cleanly (`MAX_SINGLE_TILE_WIDTH`) until multi-tile encoding is implemented.
  - Forced split on overhanging blocks when `adaptive_split = false` on non-SB-aligned edge frames.
  - Rejected `intra_modes` combined with `ONLY_4X4`.
  - Clipped `inter_predict_block` horizontal intermediate to `u8` (matching `libvpx` `uint8_t temp[]`) and fixed `refine_subpel_8tap` Q4 unit scaling.
  - Scaled `LoopFilterTuning` deltas by `1 << (base >> 5)` when `level >= 32`.
  - Fixed `ENTROPY_STATE_PAYLOAD_SIZE` (`1832 -> 968`, total `984 B`).
  - Bounded `encode_ivf_keyframes` worker threads to `available_parallelism()`.
  - Added strict validation for `Yuv420Frame`, `FrameAnalysis`, `PackedFrameAnalysis::to_analysis` (pre-allocation), `EntropyStateSnapshot`, `ZeroCopyFrameDesc`, `mux_webm_vp9`, and `WebmAlphaEncoder::new`.
  - Added `doc = false` on `vp9rs-capi` lib so `cargo doc --no-deps --workspace` succeeds.
  - Added JSON escaping and finite `duration_ms` guard in `vp9rs-web`, and `try/catch` in Studio `web/index.html`.
  - Hardened GitHub Actions CI with `--locked`, `cargo doc`, debug + release test runs, `timeout-minutes`, and `concurrency` cancellation.

### Benchmark (`1920x1080@30fps`, 600 frames, `rustren-showreel.mp4`)
- `vp9rs` base (`--crf 32`): `17,963 ms | 33.4 fps | 5.25 MB (5,249,971 B) | SSIM 0.9795 | PSNR 35.22 dB | ff_err=0 vpx_err=0`
- `vp9rs --tx-select` (`--crf 32`): `23,500 ms | 25.5 fps | 5.14 MB (5,137,901 B) | SSIM 0.9800 | PSNR 35.26 dB | ff_err=0 vpx_err=0`
- `libvpx-vp9` (`-crf 32 -cpu-used 8 -deadline realtime -threads 0 -row-mt 1`): `6,749 ms | 88.9 fps | 3.73 MB (3,729,760 B) | SSIM 0.9891 | PSNR 38.48 dB | ff_err=0 vpx_err=0`

## [0.1.0] - 2026-12-27
- Initial pure-Rust VP9 Profile 0 lossless keyframe/inter encoder, bitstream/header/IVF/superframe parsers, C ABI, and WASM inspector prototype.
