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
  - **In-loop deblocking filter** (`loopfilter.rs`, per-64x64 superblock vertical then horizontal order matching `libvpx`/FFmpeg, enabled by default in `LossyConfig::new`).
  - GOP-level parallel encoding in `ffths-run` (~73-111 fps at `1280x720` with loop filter enabled).

### Current Real Benchmark (`rustren` Showreel, `1280x720`, 764 frames, 24 fps, GOP 60)

| Config | Time | FPS | Size | PSNR avg | `ff_err` | `vpx_err` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vp9rs` `TX_4X4` baseline `q=64` | `6,165 ms` | `123.9 fps` | `26.47 MB` | `48.65 dB` | `0` | `0` |
| `vp9rs` `TX_8X8 + NEWMV` `q=64` | `6,107 ms` | `125.1 fps` | `12.91 MB` | `48.05 dB` | `0` | `0` |
| `vp9rs` `TX_8X8 + NEWMV + adaptive + Pass1Cache` `q=64` | `6,391 ms` | `119.5 fps` | `11.86 MB` | `48.05 dB` | `0` | `0` |
| **`vp9rs` P0 (`+ loopfilter + exact find_mv_refs_idx`) `q=64`** | **`10,435 ms`** | **`73.2 fps`** | **`11.52 MB`** | **`48.66 dB`** | **`0`** | **`0`** |
| **`vp9rs` P0 (`+ loopfilter + exact find_mv_refs_idx`) `q=96`** | **`7,239 ms`** | **`105.5 fps`** | **`8.67 MB`** | **`46.17 dB`** | **`0`** | **`0`** |
| **`vp9rs` P0 (`+ loopfilter + exact find_mv_refs_idx`) `q=128`** | **`6,902 ms`** | **`110.7 fps`** | **`5.77 MB`** | **`42.34 dB`** | **`0`** | **`0`** |
| `vp9rs` `TX_16X16` (opt-in) `q=64` | `12,682 ms` | `60.2 fps` | `15.96 MB` | `46.74 dB` | `0` | `0` |
| `libvpx-vp9 -crf 32 -cpu-used 8` | `5,967 ms` | `128.0 fps` | `4.26 MB` | `47.11 dB` | `0` | `0` |

> Note on `TX_16X16`: forced `TX_16X16` is 2.8x-9.5x smaller than `TX_4X4` on smooth synthetic gradients, but regresses against `TX_8X8` on sharp UI/text showreel content. It stays opt-in until per-block `TX_MODE_SELECT` is implemented.

## Roadmap (Remaining VP9 Scope)

### P0: Correctness & Stability (Completed)
- [x] **Fix `q=96` frame `102` `NEWMV` edge case**: aligned `mode_ctx`/`ref_mv` strictly with `vp9_mvref_common.c` `find_mv_refs_idx` (including `mv_ref_blocks` per block size, `counter_to_context`, and `clamp_mv_ref`); verified `0` errors across all 764 frames at `q=64, 96, 128` in both FFmpeg native `vp9` and `libvpx-vp9`.
- [x] **Fix `loopfilter.rs` `64x64` superblock edge drift**: switched filtering order to per-superblock vertical then horizontal (matching `libvpx`/FFmpeg), unignored `lossy_loopfilter_zero_drift_ffmpeg_and_libvpx` (`0` drift on `128x128 q=96 lf=24` and `352x288 q=128 lf=32`), and enabled `loop_filter_level` scaling by default in `LossyConfig::new`.

### P1: Highest Compression Impact (Closing the 11.52 MB -> 4.26 MB Gap)
- [x] **Per-block `TX_MODE_SELECT` (`tx_select: bool`)**: choose `TX_8X8` on sharp edges/text and `TX_16X16` on flat regions per block, with `tx_size_mi` support in `loopfilter.rs` (`filter_vert_16`/`filter_horiz_16`) and `Pass1Cache` replay. Verified bit-exact zero-drift (`23/23` tests) and `0/0` errors across all 764 showreel frames at `q=64, 96, 128`.
- [x] **Adaptive `coef_probs` for `TX_16X16`**: reuses `CoefCounts`/`CoefProbs2D` in `coef_probs.rs` with zero drift (`ADAP_COEF_16X16` saves `6,136 B` / `-9.1%` on a single `352x288` keyframe). On the 764-frame showreel with `--tx-select`: drops `q=64` from `12.46 -> 11.28 MB` (`-9.5%`, **beats `TX_8X8`'s `11.52 MB`**), `q=96` from `9.69 -> 8.70 MB` (`-10.2%`), and `q=128` from `6.07 -> 5.72 MB` (`-5.8%`, **beats `TX_8X8`'s `5.77 MB` with `+0.24 dB`**).
- [ ] **Adaptive `coef_probs` for `TX_4X4`** (and optional `inter_mode_probs` / `mv_probs` updates).
- [x] **Intra prediction modes (`DC`, `V`, `H`, `TM`) + exact VP9 `TX_8X8` ADST/DCT hybrid transforms** (`intra.rs`, `adst.rs`): exact `vp9_kf_y_mode_prob`/`vp9_kf_uv_mode_prob`, `fadst4/8`, `iadst4/8`, `fht8x8`, `iht8x8_add`, `ROW_SCAN_8X8`, `COL_SCAN_8X8`, and exact `*_scan_8x8_neighbors` contexts. Verified **bit-exact zero-drift** on all 4 modes (`24/24` tests, `352x288` keyframe saves **`4,337 B` / `-31.7%`**) and `0/0` errors across all 764 showreel frames at `q=64, 96, 128`. Kept opt-in (`intra_modes: false` default) until paired with adaptive block partitioning (currently only 13/764 GOP-60 frames are forced-`64x64` keyframes).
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
