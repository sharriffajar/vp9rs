# vp9rs Roadmap & Coverage Status

Last updated: 2026-12-29 (`main` at `84192f3`).

`vp9rs` is a pure safe Rust (`#![forbid(unsafe_code)]`), zero-dependency, royalty-free VP9 Profile 0 encoder and bitstream/container toolkit.

## Completed (Zero-Drift vs FFmpeg native `vp9` and `libvpx-vp9`)

- **Container & Bitstream**: IVF mux/demux, WebM/MKV mux integration (`mkvrs`), Annex B superframe marker collision guard, uncompressed & compressed headers, boolean arithmetic coder.
- **Lossless Profile 0**: Intra keyframes and inter P-frames (`LAST_FRAME`, `ZEROMV`), recursive edge `PARTITION_SPLIT` (`64 -> 32 -> 16 -> 8`). Verified **764/764 bit-exact (`PSNR = inf dB`)** on the `1280x720` `rustren` showreel.
- **Lossy Profile 0**:
  - Bit-exact `TX_4X4`, **`TX_8X8` (`ALLOW_8X8`, default)**, and **`TX_16X16` (`ALLOW_16X16`, opt-in)**.
  - Inter P-frame **`NEWMV`** (even-pel diamond search) + **`ZEROMV`**.
  - Adaptive **`skip_probs`** (VP9 §6.3.8) and adaptive **`TX_8X8 coef_probs`** (VP9 §6.3.7) using exact `INV_MAP_TABLE`/`MAP_TABLE` differential updates (§6.3.13).
  - **`Pass1Cache`** to reuse quantized coefficients and MVs during pass-2 entropy coding without re-running DCT/IDCT/ME.
  - **In-loop deblocking filter** (`loopfilter.rs`, per-64x64 superblock vertical then horizontal order matching `libvpx`/FFmpeg, enabled by default in `LossyConfig::new`).
  - GOP-level parallel encoding in `ffths-run` (~60-125 fps at `1280x720` depending on `q` and transform/mode flags).

### Current Real Benchmark (`rustren` Showreel, `1280x720`, 764 frames, 24 fps, GOP 60)

| Config | Time | FPS | Size | PSNR avg | `ff_err` | `vpx_err` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vp9rs` `TX_4X4` baseline `q=64` | `6,165 ms` | `123.9 fps` | `26.47 MB` | `48.65 dB` | `0` | `0` |
| `vp9rs` `TX_8X8 + NEWMV` `q=64` | `6,107 ms` | `125.1 fps` | `12.91 MB` | `48.05 dB` | `0` | `0` |
| `vp9rs` `TX_8X8 + NEWMV + adaptive + Pass1Cache` `q=64` | `6,391 ms` | `119.5 fps` | `11.86 MB` | `48.05 dB` | `0` | `0` |
| `vp9rs` P0 (`+ loopfilter + find_mv_refs_idx`) `q=64` | `9,396 ms` | `81.3 fps` | `11.52 MB` | `48.66 dB` | `0` | `0` |
| **`vp9rs` P1 (`+ adaptive_split` default) `q=64`** | **`8,681 ms`** | **`88.0 fps`** | **`11.18 MB`** | **`48.79 dB`** | **`0`** | **`0`** |
| **`vp9rs` P1 (`+ adaptive_split` default) `q=96`** | **`7,020 ms`** | **`108.8 fps`** | **`8.41 MB`** | **`46.31 dB`** | **`0`** | **`0`** |
| **`vp9rs` P1 (`+ adaptive_split` default) `q=128`** | **`6,730 ms`** | **`113.5 fps`** | **`5.66 MB`** | **`42.49 dB`** | **`0`** | **`0`** |
| `vp9rs` P1 (`split + tx_select + intra_modes`) `q=64` | `10,522 ms` | `72.6 fps` | `10.97 MB` | `48.44 dB` | `0` | `0` |
| `vp9rs` P1 (`split + tx_select + intra_modes`) `q=128` | `8,506 ms` | `89.8 fps` | `5.61 MB` | `42.68 dB` | `0` | `0` |
| `vp9rs` `TX_16X16` (opt-in) `q=64` | `12,682 ms` | `60.2 fps` | `15.96 MB` | `46.74 dB` | `0` | `0` |
| `libvpx-vp9 -crf 32 -cpu-used 8` | `5,967 ms` | `128.0 fps` | `4.26 MB` | `47.11 dB` | `0` | `0` |

> Note on `TX_16X16`: forced `TX_16X16` is 2.8x-9.5x smaller than `TX_4X4` on smooth synthetic gradients, but regresses against `TX_8X8` on sharp UI/text showreel content. It stays opt-in; use `--tx-select` to choose `TX_8X8` vs `TX_16X16` per block.

## Roadmap (Remaining VP9 Scope)

### P0: Correctness & Stability (Completed)
- [x] **Fix `q=96` frame `102` `NEWMV` edge case**: aligned `mode_ctx`/`ref_mv` strictly with `vp9_mvref_common.c` `find_mv_refs_idx` (including `mv_ref_blocks` per block size, `counter_to_context`, and `clamp_mv_ref`); verified `0` errors across all 764 frames at `q=64, 96, 128` in both FFmpeg native `vp9` and `libvpx-vp9`.
- [x] **Fix `loopfilter.rs` `64x64` superblock edge drift**: switched filtering order to per-superblock vertical then horizontal (matching `libvpx`/FFmpeg), unignored `lossy_loopfilter_zero_drift_ffmpeg_and_libvpx` (`0` drift on `128x128 q=96 lf=24` and `352x288 q=128 lf=32`), and enabled `loop_filter_level` scaling by default in `LossyConfig::new`.

### P1: Highest Compression Impact (Closing the 10.97 MB -> 4.26 MB Gap)
- [x] **Per-block `TX_MODE_SELECT` (`tx_select: bool`)**: choose `TX_8X8` on sharp edges/text and `TX_16X16` on flat regions per block, with `tx_size_mi` support in `loopfilter.rs` (`filter_vert_16`/`filter_horiz_16`) and `Pass1Cache` replay. Verified bit-exact zero-drift (`25/25` tests) and `0/0` errors across all 764 showreel frames at `q=64, 96, 128`.
- [x] **Adaptive `coef_probs` for `TX_16X16`**: reuses `CoefCounts`/`CoefProbs2D` in `coef_probs.rs` with zero drift (`ADAP_COEF_16X16` saves `6,136 B` / `-9.1%` on a single `352x288` keyframe). On the 764-frame showreel with `--tx-select`: drops `q=64` from `12.46 -> 11.28 MB` (`-9.5%`, beats `TX_8X8`'s `11.52 MB`), `q=96` from `9.69 -> 8.70 MB` (`-10.2%`), and `q=128` from `6.07 -> 5.72 MB` (`-5.8%`, beats `TX_8X8`'s `5.77 MB` with `+0.24 dB`).
- [x] **Adaptive `coef_probs` for `TX_4X4`**: reuses `CoefCounts`/`CoefProbs2D` in `coef_probs.rs` with zero drift (`ADAP_COEF_4X4` saves `4,217 B` (`-8.5%`, `49,833 -> 45,616 B`) on a single `352x288 q=64` keyframe and `1,254 B` (`-22.6%`, `5,538 -> 4,284 B`) on a single `352x288 q=64` inter P-frame). Verified bit-exact (zero drift) against both FFmpeg native `vp9` and `libvpx-vp9` on keyframe + inter P-frame.
- [x] **Adaptive `inter_mode_probs` and `mv_probs`** (VP9 §6.3.10 / §6.3.12): pass-1 counting of the 7-context `inter_mode` nodes (`ZEROMV` at node 0 and `NEWMV` true branches at nodes 1/2, since `NEARESTMV`/`NEARMV` are never emitted) and all emitted `mv_joint`/`mv_sign`/`mv_class`/`mv_class0`/`mv_bits`/`mv_class0_fp`/`mv_fp` symbols, with strict bit-saving cost checks (`choose_updated_prob` subexp updates for `inter_mode_probs`, new `choose_updated_odd` 7-bit literal updates for `mv_probs`, odd probs only, `allow_high_precision_mv = false` so no hp updates). Pass 2 replays exact modes/MVs from `Pass1Cache` with the adapted tables via `me::NmvContext`/`write_mv_ctx`. On a 6-frame `256x256 q=96` moving sequence the full adaptive path (skip + coef + inter_mode + mv) saves `13,991 B` (`160,607 -> 146,616 B`); the isolated `inter_mode_probs` contribution is `69 B` (`146,616 -> 146,685 B` with only `inter_mode_probs` disabled), the `mv_probs` contribution is `0 B` on this content (default MV probs already optimal after the 8-bit cost gate), and the remaining `13,922 B` is the pre-existing skip/coef adaptation. Verified bit-exact zero reconstruction drift against both FFmpeg native `vp9` and `libvpx-vp9` (`adaptive_inter_mode_and_mv_probs_zero_drift_ffmpeg_and_libvpx`).
- [x] **Intra prediction modes (`DC`, `V`, `H`, `TM`) + exact VP9 `TX_8X8` ADST/DCT hybrid transforms** (`intra.rs`, `adst.rs`): exact `vp9_kf_y_mode_prob`/`vp9_kf_uv_mode_prob`, `fadst4/8`, `iadst4/8`, `fht8x8`, `iht8x8_add`, `ROW_SCAN_8X8`, `COL_SCAN_8X8`, and exact `*_scan_8x8_neighbors` contexts. Verified **bit-exact zero-drift** on all 4 modes (`352x288` keyframe saves `4,337 B` / `-31.7%`) and `0/0` errors across all 764 showreel frames at `q=64, 96, 128`. Kept opt-in (`intra_modes: false` default).
- [x] **Adaptive block partitioning (`64 -> 32 -> 16`, enabled by default)**: splits interior `64x64`/`32x32` blocks when quadrant residual energy (inter) or luminance/texture (keyframe) varies sharply, with `Pass1Cache.splits` replay and exact `skip_probs` context tracking via `te_bs`. On `256x256 q=64` saves `-52.6%` key / `-63.4%` P-frame. On the 764-frame showreel strictly beats baseline at every `q`: smaller (`-2.0%` to `-3.0%`), higher PSNR (`+0.13` to `+0.15 dB`), and faster (`-1.4%` to `-7.6%`). Combined with `--tx-select --intra-modes`: `10.97 MB` at `q=64` and `5.61 MB` / `42.68 dB` at `q=128` (`0/0` errors).

### P2: Motion, Quality & Rate Control
- [x] **Sub-pixel motion estimation**: half/quarter-pel ME (`LossyConfig.subpel_me`, default off) with the exact VP9 `EIGHTTAP_REGULAR` 8-tap 16-phase interpolation filter (`me::inter_predict_block`, separable horizontal-then-vertical passes, unclamped `i16` intermediate, `(sum + 64) >> 7` rounding, edge-replicated borders matching libvpx). ME refines the integer diamond-search winner with a half-pel then quarter-pel ring in 1/8-pel units, and MVs are rounded to even 1/8-pel units (`lower_mv_precision` equivalent) since `allow_high_precision_mv = false`. Also fixed two pre-existing bitstream bugs the new test exposed: the `interp_filter` header value mapping (raw `0 = EIGHTTAP_SMOOTH`, `1 = EIGHTTAP_REGULAR`, `2 = EIGHTTAP_SHARP`, `3 = BILINEAR`, confirmed empirically against both FFmpeg and libvpx decoders) and the `mv_class0` bit in `write_mv_component_ctx` (must flag `z != 0`, i.e. magnitudes 9..16 eighths; previously always wrote 0, corrupting every MV in 9..16 eighths). Verified bit-exact zero reconstruction drift against both FFmpeg native `vp9` and `libvpx-vp9` on three sub-pel-shifted 4:2:0 sequences (`lossy_subpel_me_zero_drift_ffmpeg_and_libvpx`). Measured on `256x256 q=64, shift=(2,4)/8`: `2,320 B` integer (identical to ZEROMV baseline; motion too small for the integer search) vs `2,128 B` with sub-pel (`-8.3%`, `+0.03 dB` PSNR, `26 ms` vs `3 ms` per frame). On `128x96 q=96, shift=(4,-2)/8`: `314 -> 246 B` (`-21.7%`, `+0.09 dB`, `5.1 ms` vs `0.7 ms`). On `256x256 q=40` with mixed-sign motion sub-pel ME currently loses `0.26 dB` vs the integer winner (the half/quarter ring explores fewer candidates than the integer search on this content), so the gate `sad8 + 256 < zero_sad * 7 / 4` still falls back to ZEROMV when refinement does not pay off.
- [ ] **Multi-reference frames & compound prediction**: add `GOLDEN_FRAME` / `ALTREF_FRAME` and `NEARESTMV` / `NEARMV` selection.
- [ ] **`TX_32X32` transform** for large flat areas under `TX_MODE_SELECT`.
- [x] **Rate control (CRF / CBR / VBR, per-GOP)**: new `rc.rs` module with `RateControlMode` (`FixedQ` clamped to `1..=255` with no keyframe offset, `Crf`, `TargetBitrate`), `BitrateMode` (`Cbr` gain `0.6`/bias cap `64`, `Vbr` gain `0.35`/cap `40`), and `RateController` (safe interior mutability via `Cell<u8>` for `last_q`). CRF maps linearly onto VP9's quantizer range via `q_idx = (crf.min(63) * 4).clamp(1, 255)` (`crf=0 -> q=1`, `crf=32 -> q=128`, `crf=63 -> q=252`); controller output clamped to `8..=220` with keyframes biased `-4`; bitrate mode seeds from a piecewise-linear log-bpp heuristic then closes the loop with an EWMA of log-rate error (blend `0.6`/`0.4`) plus a proportional kick, bias bleeding by `0.93` per frame. Each GOP runs its own controller instance (GOP-parallel encoding), so convergence is per GOP. Convergence measured on the `256x256` 12-frame test (`keyframe every 4`, `30 fps`): CBR `300 kbps -> 843 kbps` (`PSNR 42.15 dB`), CBR `1500 kbps -> 1703 kbps` (`PSNR 54.86 dB`), VBR `300 kbps -> 994 kbps` (`PSNR 44.95 dB`), VBR `1500 kbps -> 1792 kbps` (`PSNR 55.66 dB`), all bit-exact zero drift against FFmpeg native `vp9` and `libvpx-vp9`. Not implemented yet: 2-pass, per-frame adaptive deltas, and global (cross-GOP) convergence. While building the convergence test a pre-existing loop filter bug surfaced and was fixed: `filter8_line`/`filter16_line` took the wide 7-tap/15-tap path only when `flat && !hev`, but libvpx uses `flat && mask` alone (hev matters only inside `filter4`), which mis-filtered smooth areas at low filter levels from the 3rd frame of an inter chain onward.
- [ ] **Loop filter sharpness & delta tuning** (`ref_deltas`, `mode_deltas`).

### P3: Broad Spec Coverage (Deferred)
> Deferred in favor of the focused VP9 Profile 0 + Alpha WebM / lightweight WASM scope (see `README.md`).
- [ ] **Full pixel decoder**: extend beyond bitstream/header/container parsing to full VP9 Profile 0 reconstruction.
- [ ] **Profile 1/2/3 pixel encode/decode**: 10-bit/12-bit, 4:2:2, and 4:4:4 pipelines (currently header/metadata only).
