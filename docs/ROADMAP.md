# vp9rs Roadmap & Coverage Status

Last updated: 2026-12-28 (`main` at `3353323`).

`vp9rs` is a pure safe Rust (`#![forbid(unsafe_code)]`), zero-dependency, royalty-free VP9 Profile 0 encoder and bitstream/container toolkit.

## Completed (Zero-Drift vs FFmpeg native `vp9` and `libvpx-vp9`)

- **Container & Bitstream**: IVF mux/demux, WebM/MKV mux integration (`mkvrs`), Annex B superframe marker collision guard, uncompressed & compressed headers, boolean arithmetic coder.
- **Lossless Profile 0**: Intra keyframes and inter P-frames (`LAST_FRAME`, `ZEROMV`), recursive edge `PARTITION_SPLIT` (`64 -> 32 -> 16 -> 8`). Verified **764/764 bit-exact (`PSNR = inf dB`)** on the `1280x720` `rustren` showreel.
- **Lossy Profile 0**:
  - Bit-exact `TX_4X4`, **`TX_8X8` (`ALLOW_8X8`, default)**, and **`TX_16X16` (`ALLOW_16X16`, opt-in)**.
  - Inter P-frame **`NEWMV`** (even-pel diamond search) + **`ZEROMV`**.
  - Adaptive **`skip_probs`** (VP9 §6.3.8) and adaptive **`TX_8X8 coef_probs`** (VP9 §6.3.7) using exact `INV_MAP_TABLE`/`MAP_TABLE` differential updates (§6.3.13).
  - **`Pass1Cache`** to reuse quantized coefficients and MVs during pass-2 entropy coding without re-running DCT/IDCT/ME.
  - GOP-level parallel encoding in `ffths-run` (~120-132 fps at `1280x720`).

### Current Real Benchmark (`rustren` Showreel, `1280x720`, 764 frames, 24 fps, GOP 60)

| Config | Time | FPS | Size | PSNR avg | `ff_err` | `vpx_err` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vp9rs` `TX_4X4` baseline `q=64` | `6,165 ms` | `123.9 fps` | `26.47 MB` | `48.65 dB` | `0` | `0` |
| `vp9rs` `TX_8X8 + NEWMV` `q=64` | `6,107 ms` | `125.1 fps` | `12.91 MB` | `48.05 dB` | `0` | `0` |
| **`vp9rs` `TX_8X8 + NEWMV + adaptive + Pass1Cache` `q=64`** | **`6,391 ms`** | **`119.5 fps`** | **`11.86 MB`** | **`48.05 dB`** | **`0`** | **`0`** |
| `vp9rs` `TX_8X8 + NEWMV + adaptive + Pass1Cache` `q=96` | `5,792 ms` | `131.9 fps` | `8.86 MB` | `n/a*` | `0` | `54` |
| **`vp9rs` `TX_8X8 + NEWMV + adaptive + Pass1Cache` `q=128`** | **`6,110 ms`** | **`125.0 fps`** | **`5.98 MB`** | **`41.62 dB`** | **`0`** | **`0`** |
| `vp9rs` `TX_16X16` (opt-in) `q=64` | `12,682 ms` | `60.2 fps` | `15.96 MB` | `46.74 dB` | `0` | `0` |
| `libvpx-vp9 -crf 32 -cpu-used 8` | `5,967 ms` | `128.0 fps` | `4.26 MB` | `47.11 dB` | `0` | `0` |

\* `q=96` currently hits a single `NEWMV` neighbor-context edge case on frame `102` in `libvpx-vp9` (tracked in P0 below).

> Note on `TX_16X16`: forced `TX_16X16` is 2.8x-9.5x smaller than `TX_4X4` on smooth synthetic gradients, but regresses against `TX_8X8` on sharp UI/text showreel content. It stays opt-in until per-block `TX_MODE_SELECT` is implemented.

## Roadmap (Remaining VP9 Scope)

### P0: Correctness & Stability
- [ ] **Fix `q=96` frame `102` `NEWMV` edge case**: align `mode_ctx`/`ref_mv` strictly with `vp9_mvref_common.c` `find_mv_refs_idx` (including `mode_2_counter` / `counter_to_context` and spatial search order) so all `qindex` values decode with `0` errors in both FFmpeg native `vp9` and `libvpx-vp9`.
- [ ] **Fix `loopfilter.rs` `64x64` superblock edge drift**: resolve the `+-1` delta on `30/16384` Y samples at `x=63,64 y=8k,8k+1` (unignore `lossy_loopfilter_zero_drift_ffmpeg_and_libvpx`) and enable `loop_filter_level > 0` by default.

### P1: Highest Compression Impact (Closing the 11.86 MB -> 4.26 MB Gap)
- [ ] **Per-block `TX_MODE_SELECT`**: choose `TX_8X8` on sharp edges/text and `TX_16X16` on flat regions per block.
- [ ] **Intra prediction modes**: expand beyond `DC_PRED` to `V_PRED`, `H_PRED`, `TM_PRED`, and directional modes (`D45..D153`).
- [ ] **Adaptive `coef_probs` for `TX_4X4` and `TX_16X16`** (and optional `inter_mode_probs` / `mv_probs` updates).
- [ ] **Adaptive block partitioning (RDO split)**: allow interior superblocks to split `64 -> 32 -> 16 -> 8` on high-variance regions.

### P2: Motion, Quality & Rate Control
- [ ] **Sub-pixel motion estimation**: half/quarter/eighth-pel ME with VP9 8-tap interpolation filters.
- [ ] **Multi-reference frames & compound prediction**: add `GOLDEN_FRAME` / `ALTREF_FRAME` and `NEARESTMV` / `NEARMV` selection.
- [ ] **`TX_32X32` transform** for large flat areas under `TX_MODE_SELECT`.
- [ ] **Rate control**: add `CRF`, `CBR`, `VBR`, and 2-pass modes on top of fixed `base_q_idx`.
- [ ] **Loop filter sharpness & delta tuning** (`ref_deltas`, `mode_deltas`).

### P3: Broad Spec Coverage
- [ ] **Full pixel decoder**: extend beyond bitstream/header/container parsing to full VP9 Profile 0 reconstruction.
- [ ] **Profile 1/2/3 pixel encode/decode**: 10-bit/12-bit, 4:2:2, and 4:4:4 pipelines (currently header/metadata only).
