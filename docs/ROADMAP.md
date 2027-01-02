# vp9rs Roadmap & Coverage Status

Last updated: 2027-01-02 (`v0.4.1+` `main`, locked public fixture `park_joy_1080p50.y4m`).

### Latest Release & Hardening Snapshot (`v0.4.1` + unreleased `main`)
- **Unreleased Hybrid Compound + Full-LTO 500f Benchmark (`2027-01-02`, via `ffths-run` on `park_joy_1080p50`):**
  - 100f 4-point BD-Rate (`--tiles 1 --altref-lag 15 --compound-hybrid`, `q=80/108/136/164`): **`-4.61%` BD-Rate** vs `baseline_altref` (`ZEROMV` + non-`ZEROMV` `TX_8X8`/`TX_16X16`/`TX_32X32` + 0-MV-bit `NEAREST`/`NEAR` + fast bilinear+int gate + joint 1-pel `mv1` refinement, `0/30` drift on `ffths_repro`, **`104/104` tests passing**).
  - 500f 12 CPU: `draft --crf 32` **`53.8 fps`** (`9,298 ms`, `112.77 MB`, `0.9011` SSIM), `fast --crf 32` **`35.8 fps`** (`13,977 ms`, `71.08 MB`, `0.9087` SSIM), `balanced --crf 32 --tiles 1` **`29.4 fps`** (`17,011 ms`, `63.38 MB`, `0.9109` SSIM), `quality --qindex 108 --tiles 1` **`26.1 fps`** (`19,165 ms`, `96.30 MB`, **`0.9360` SSIM**, `35.61 dB`), `quality --qindex 108 --tiles 1 --altref-lag 15 --compound-hybrid` `18.2 fps` (`27,505 ms`, `101.37 MB`, `0.9320` SSIM, **`35.82 dB` PSNR — beats `libvpx-vp9 -cpu-used 8`'s `35.70 dB`!**), `ff_err=0 vpx_err=0`.
  - 500f 4 CPU (`taskset -c 0-3`): `draft --crf 32` **`33.2 fps`** (`15,052 ms`), `fast --crf 32` **`21.1 fps`** (`23,742 ms`), `balanced --crf 32` `16.1 fps` (`31,140 ms`), `quality --qindex 108` `14.8 fps` (`33,760 ms`), `quality --qindex 108 --altref-lag 15 --compound-hybrid` `11.0 fps` (`45,535 ms`).
- **Earlier Variance AQ + 2-Tile (`7905aa4`, via `ffths-run` on `park_joy_1080p50` 500f):**
  - 12 CPU: `balanced --crf 32` **`38.8 fps`** (`12,900 ms`, `68.78 MB`) / `--tiles 1` **`44.2 fps`** (`11,320 ms`, `68.82 MB`), `quality --qindex 108` size-matched **`27.2 fps`** (`18,400 ms`, `95.47 MB`) / `--tiles 1` **`30.4 fps`** (`16,440 ms`, `95.49 MB`, **`35.70 dB` PSNR — ties `libvpx-vp9 -cpu-used 8`!**, **`0.9323` SSIM** vs `0.9377`, `ff_err=0 vpx_err=0`).
  - 4 CPU (`taskset -c 0-3`): `balanced --crf 32` **`20.3 fps`** (`24,660 ms`, `--tiles 0` > `--tiles 1` `19.9 fps`), `quality --qindex 108` **`14.8 fps`** (`33,670 ms`, `--tiles 0` > `--tiles 1` `14.2 fps`).
- **96f BD-Rate vs `libvpx-vp9 -cpu-used 8` (measured on `v0.3.2`):** **`+1.66%` PSNR BD-Rate**, **`+15.77%` SSIM BD-Rate** (down from `+118.23%` at baseline).
- **500f 12 CPU (`park_joy_1080p50`, `--crf 32`, `v0.4.1` via `ffths-run`):** `draft` **`52.1 fps`** (`9,597 ms`, `134.07 MB`), `fast` **`47.1 fps`** (`10,613 ms`, `123.00 MB`), `balanced` **`36.7 fps`** (`13,621 ms`, `80.11 MB`, `34.24 dB`, `0.9111` SSIM — **beats `libvpx-vp9 -cpu-used 8`'s `32.8 fps` / `96.13 MB`!**), `quality --crf 32` **`26.2 fps`** (`19,094 ms`, `74.81 MB`, `34.21 dB`, `0.9102` SSIM), `quality --qindex 116` size-matched **`25.3 fps`** (`19,787 ms`, `94.36 MB`, `35.41 dB`, `0.9261` SSIM), `ff_err=0 vpx_err=0`.
- **24f 1-Thread `v0.4.0` + P1–P5 (`park_joy_96f.yuv`, `1920x1080`, `q=128`, bit-identical vs `v0.4.0`):**
  - `draft`: `3,052.3 → 2,569.6–2,705.7 ms` (**`8.87–9.34 fps`**, `3.62 MB`, `35.66 dB` PSNR, `0.9160` SSIM) vs `libvpx-vp9 -cpu-used 8 -threads 1`: `3,351 ms` (`7.16 fps`, `3.24 MB`, `37.52 dB`, `0.9413` SSIM).
  - `fast`: `4,829.5 → 3,761.0–4,278.3 ms` (**`5.61–6.38 fps`**, `3.32 MB`, `36.12 dB`, `0.9245` SSIM).
  - `balanced`: `6,540.2 → 5,478.7–6,048.7 ms` (**`3.97–4.38 fps`**, `2.70 MB`, `36.24 dB`, `0.9237` SSIM).
  - `quality`: `9,395.9 → 7,443.3–7,719.5 ms` (**`3.11–3.22 fps`**, `2.48 MB`, `36.30 dB`, `0.9257` SSIM).
- **Hardening & Quality (`v0.4.0`):** `vp9rs-core` zero-dependency (`#![forbid(unsafe_code)]`), modular `encoder/` (`transform`, `coef_enc`, `comp_header`, `tile`, `mod`), zero production `.expect()`/`.unwrap()` in `encoder/` & `webm.rs`, private `Yuv420Frame` fields with getters, `NonZeroU32` fps in `RateControlMode::TargetBitrate`, fallible `PackedCoeffBuffer::to_le_bytes`, `ColorSpace::from_u8 -> Result`, typed C ABI error codes + `vp9rs_webm_enc_new_ex`, 13 offline `proptest` invariants, CI purity gate, **`88/88` tests passing**.
- **Ecosystem:** `vp9rs-core v0.3.2` & `vp9rs v0.3.2` published to crates.io; `vp9rs-gpu v0.2.0` verified `11/11` parity `OK` on real Colab Tesla T4; `ffths-run` synced.

### Public Reproducible Benchmark (`park_joy_1080p50.y4m`, 500 frames, `1920x1080`, 50 fps, `--crf 32`, GOP 60)

Fixture: [Xiph.org Derf's Test Media `park_joy_1080p50.y4m`](https://media.xiph.org/video/derf/y4m/park_joy_1080p50.y4m) (`sha256: fff79a02056bf94ef032394895ffb6354df961e6609693bf98ed77ef00a14886`).
Measured via `ffths-run` work-stealing GOP queue (`RUSTFLAGS="-C target-cpu=native"`, `Intel Xeon E5-2630 v4`, 12 cores). All outputs decode with `0` errors in both FFmpeg native `vp9` and `libvpx-vp9`.

| Preset / Config (12 CPU) | Time | FPS | Size | SSIM | PSNR avg | `ff_err` | `vpx_err` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vp9rs` `--preset draft` | **`9,298 ms`** | **`53.8 fps`** | `112.77 MB` | `0.9011` | `32.99 dB` | `0` | `0` |
| `vp9rs` `--preset fast` | **`13,977 ms`** | **`35.8 fps`** | `71.08 MB` | `0.9087` | `33.51 dB` | `0` | `0` |
| `vp9rs` `--preset balanced` *(default, `--crf 32`)* | `18,012 ms` | `27.8 fps` | `65.79 MB` | `0.9109` | `33.58 dB` | `0` | `0` |
| `vp9rs` `--preset balanced --crf 32 --tiles 1` | **`17,011 ms`** | **`29.4 fps`** | **`63.38 MB`** | `0.9109` | `33.58 dB` | `0` | `0` |
| `vp9rs` `--preset quality --qindex 108` | `19,399 ms` | `25.8 fps` | `99.88 MB` | **`0.9360`** | `35.61 dB` | `0` | `0` |
| `vp9rs` `--preset quality --qindex 108 --tiles 1` | **`19,165 ms`** | **`26.1 fps`** | **`96.30 MB`** | **`0.9360`** | `35.61 dB` | `0` | `0` |
| `vp9rs` `--preset quality --qindex 108 --tiles 1 --altref-lag 15 --compound-hybrid` | `27,505 ms` | `18.2 fps` | `101.37 MB` | `0.9320` | **`35.82 dB`** | `0` | `0` |
| `libvpx-vp9 -crf 32 -cpu-used 8 -threads 12` | `15,239 ms` | `32.8 fps` | `96.13 MB` | `0.9377` | `35.70 dB` | `0` | `0` |

| Preset / Config (4 CPU, `taskset -c 0-3`) | Time | FPS | Size | SSIM | PSNR avg | `ff_err` | `vpx_err` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vp9rs` `--preset draft` | **`15,052 ms`** | **`33.2 fps`** | `112.77 MB` | `0.9011` | `32.99 dB` | `0` | `0` |
| `vp9rs` `--preset fast` | **`23,742 ms`** | **`21.1 fps`** | `71.08 MB` | `0.9087` | `33.51 dB` | `0` | `0` |
| `vp9rs` `--preset balanced` *(default, `--crf 32`)* | `31,140 ms` | `16.1 fps` | `65.79 MB` | `0.9109` | `33.58 dB` | `0` | `0` |
| `vp9rs` `--preset quality --qindex 108` | `33,760 ms` | `14.8 fps` | `99.88 MB` | **`0.9360`** | `35.61 dB` | `0` | `0` |
| `vp9rs` `--preset quality --qindex 108 --altref-lag 15 --compound-hybrid` | `45,535 ms` | `11.0 fps` | `101.42 MB` | `0.9320` | **`35.82 dB`** | `0` | `0` |
| `libvpx-vp9 -crf 32 -cpu-used 8 -threads 4` | `22,360 ms` | `22.4 fps` | `96.13 MB` | `0.9377` | `35.70 dB` | `0` | `0` |

`vp9rs` is a pure safe Rust (`#![forbid(unsafe_code)]`), zero-dependency, royalty-free VP9 Profile 0 encoder and bitstream/container toolkit.

## Completed (Zero-Drift vs FFmpeg native `vp9` and `libvpx-vp9`)

- **Container & Bitstream**: IVF mux/demux, WebM/MKV mux integration (`mkvrs`), Annex B superframe marker collision guard, uncompressed & compressed headers, boolean arithmetic coder.
- **Lossless Profile 0**: Intra keyframes and inter P-frames (`LAST_FRAME`, `ZEROMV`), recursive edge `PARTITION_SPLIT` (`64 -> 32 -> 16 -> 8`). Verified **bit-exact (`PSNR = inf dB`)** against FFmpeg native `vp9` and `libvpx-vp9`.
- **Lossy Profile 0**:
  - Bit-exact `TX_4X4`, **`TX_8X8` (`ALLOW_8X8`, default)**, **`TX_16X16` (`ALLOW_16X16`, opt-in)**, and **`TX_32X32` (`ALLOW_32X32`, opt-in)** with adaptive `coef_probs` for all four transform sizes.
  - Inter P-frame **`NEWMV`** (even-pel diamond search) + **`ZEROMV`**.
  - Adaptive **`skip_probs`** (VP9 §6.3.8) and adaptive **`TX_8X8 coef_probs`** (VP9 §6.3.7) using exact `INV_MAP_TABLE`/`MAP_TABLE` differential updates (§6.3.13).
  - **`Pass1Cache`** to reuse quantized coefficients and MVs during pass-2 entropy coding without re-running DCT/IDCT/ME.
  - **In-loop deblocking filter** (`loopfilter.rs`, per-64x64 superblock vertical then horizontal order matching `libvpx`/FFmpeg, enabled by default in `LossyConfig::new`).
  - GOP-level parallel encoding in `ffths-run` (see `park_joy_1080p50.y4m` table above).

> Note on `TX_16X16`: forced `TX_16X16` is 2.8x-9.5x smaller than `TX_4X4` on smooth synthetic gradients, but regresses against `TX_8X8` on sharp UI/text showreel content. It stays opt-in; use `--tx-select` to choose `TX_8X8` vs `TX_16X16` per block.

## Roadmap (4-Lock + 2-Anchor Strategy)

> Each gate locks before advancing to the next. Never trade Lock #1 for anything.
> Never bump versions or publish releases until the active optimization/quality batch is measured and accepted.

### Lock #1: Correctness (`ff_err = 0`, `vpx_err = 0`) — Locked
- [x] Bit-exact zero drift against both FFmpeg native `vp9` and `libvpx-vp9` across all presets and lossless/lossy modes.
- [x] Cross-repo audit hardening complete (`vp9rs v0.2.5` published to crates.io & GitHub Releases, `vp9rs-gpu` synced & 10/10 bit-exact on Tesla T4 + AMD Radeon 610M, `ffths` synced).
- [x] `draft` speed floor already established (`47.1 fps` on `park_joy_1080p50`, 12 CPU).

### Lock #2: R-D Efficiency (BD-Rate First, Ignore FPS) — **Closed (`+26.26%` vs `libvpx_c8`)**
Goal: Push the **`quality` ceiling** as far left/up on the Size–PSNR curve as possible.
- **Anchor fixture:** `park_joy_1080p50.y4m` (90–100 frames at GOP 60 — avoid 60f so keyframe/inter-frame ratio stays balanced in BD-Rate) + `testsrc2` sanity check.
- **Metric:** 4-point **BD-Rate** (`q_idx = 64, 96, 128, 160`) reporting `bytes`, `PSNR`, `SSIM`, `ff_err`, `vpx_err`, and `BD-Rate %` vs baseline `quality` and vs `libvpx-vp9`.
- **Discipline:** 1 feature = 1 commit = 1 ablation (ON vs OFF). If BD-Rate does not improve, discard or fix before stacking the next feature.
- [x] **Step 2.1:** Build 4-point BD-Rate benchmark harness (`scripts/bdrate_bench.py`, `q_idx = 64, 96, 128, 160`, exact cubic polyfit, frame-aligned SSIM/PSNR, hard `ff_err=0`/`vpx_err=0` gate).
- [x] **Step 2.2:** Record immutable baseline for current `vp9rs --preset quality`, `draft`, and `libvpx-vp9 -cpu-used 8` (`docs/bdrate_baselines/park_joy_96f_*.json`):
  - `quality_baseline` vs `libvpx_c8`: **`+118.23%`** BD-Rate (`6.1–9.8 fps` vs `1.6–2.6 fps`).
  - `draft_floor` vs `quality_baseline`: **`+25.11%`** BD-Rate (`+170.07%` vs `libvpx_c8`, `8.7–16.5 fps`).
- [x] **Step 2.3:** Iterate R-D features on `quality` (1 feature = 1 commit = 1 ablation ON/OFF).
  - **First ablation round (`park_joy_96f`, `ff_err=0 vpx_err=0` all points):**
    - `quality --subpel`: **`-31.36%`** vs `quality_baseline` (`+49.46%` vs `libvpx_c8` — cuts gap by >50%!, `2.0–2.4 fps` vs `libvpx_c8` `1.6–2.6 fps`).
    - `balanced_base`: **`-1.54%`** vs `quality_baseline` (`+114.84%` vs `libvpx_c8`, `7.7–12.9 fps`) — current `quality` bundle (`tx_select + tx_32x32 + intra_modes`) regresses vs `TX_8X8` on `park_joy`.
    - `quality --multi-ref`: **`-1.44%`** vs `quality_baseline` (`+114.99%` vs `libvpx_c8`, `6.0–9.2 fps`).
    - `quality --altref-lag 12`: **`-0.27%`** vs `quality_baseline` (`+117.58%` vs `libvpx_c8`, `6.1–9.2 fps`).
    - `quality --no-adaptive-split`: **`+0.76%`** vs `quality_baseline` (confirms `adaptive_split` saves `-0.76%`).
  - **Second isolation round (`park_joy_96f`, over `balanced --subpel`, `ff_err=0 vpx_err=0` all points):**
    - `balanced --subpel --multi-ref`: **`-33.31%`** vs `quality_baseline` (**`+45.03%`** vs `libvpx_c8`, `1.9–2.1 fps`) — **current best ceiling!**
    - `balanced --subpel`: **`-32.77%`** vs `quality_baseline` (`+46.27%` vs `libvpx_c8`, `2.1–2.4 fps`).
    - `balanced --subpel --intra-modes`: `-32.67%` (`+46.48%` vs `libvpx_c8`, `+0.10%` vs `bal_subpel`).
    - `balanced --subpel --tx-select`: `-31.61%` (`+48.94%` vs `libvpx_c8`, **`+1.16%` regression** vs `bal_subpel` — heuristic picks oversized TX).
    - `balanced --subpel --tx-select --tx-32x32`: `-31.19%` (`+50.12%` vs `libvpx_c8`, **`+1.58%` regression** vs `bal_subpel`).
  - **Third isolated commit (`me.rs`: 1-pel ring in `refine_subpel_8tap` before HALF/QUARTER, stack pred + row early exit):**
    - `balanced --subpel`: **`-2.55%`** vs previous `bal_subpel` (`-34.48%` vs `quality_baseline`, **`+42.45%`** vs `libvpx_c8`).
    - `balanced --subpel --multi-ref`: **`-2.53%`** vs previous `bal_subpel_mref` (**`-35.00%`** vs `quality_baseline`, **`+41.28%`** vs `libvpx_c8`, `1.8–1.9 fps`).
  - **Fourth isolated commit (`encoder.rs`: MV bit penalty `SAD + λ * mv_bits`, `λ = 0.35 * ac_q`, across `ZEROMV`/`NEARESTMV`/`NEARMV`/`NEWMV`):**
    - `balanced --subpel`: **`-9.42%`** vs original `bal_subpel` (**`-39.15%`** vs `quality_baseline`, **`+32.16%`** vs `libvpx_c8`, `1.9–2.2 fps`).
    - `balanced --subpel --multi-ref`: **`-7.35%`** vs original `bal_subpel_mref` (`-38.26%` vs `quality_baseline`, `+34.08%` vs `libvpx_c8`, `1.7–1.9 fps` — note `multi_ref` ref-selection still uses fixed `16`/`32` SAD bias instead of `λ * ref_bits`).
  - **Fifth isolated commit (`me.rs` + `encoder.rs`: `refine_subpel_8tap_rd` + unified RD gate replacing hardcoded `7/4`):**
    - `balanced --subpel`: **`-0.02%`** vs `bal_subpel_1pel_mvrd` (**`-39.16%`** vs `quality_baseline`, **`+32.12%`** vs `libvpx_c8`, `1.9–2.1 fps`, unified cost function inside and outside subpel).
    - `balanced --subpel --multi-ref`: `+0.31%` vs `bal_subpel_mref_1pel_mvrd` (`+34.54%` vs `libvpx_c8`).
  - **Sixth isolated commit (Commit 1A — `encoder.rs`: RD-based inter partition split `64 -> 32 -> 16`):**
    - `balanced --subpel`: **`-2.06%`** vs `bal_subpel_subpelrd` (**`-40.41%`** vs `quality_baseline`, **`+29.36%`** vs `libvpx_c8`, `0.8–1.0 fps` before MV caching in Lock #3).
    - Every point smaller, higher PSNR, higher SSIM (`ff_err=0 vpx_err=0`).
  - **Seventh isolated commit (Commit 1B — `encoder.rs` + `backend.rs`: opt-in `LossyConfig::split_8x8` for inter `16 -> 8` / `BLOCK_8X8`):**
    - `balanced --subpel` (`split_8x8=true`): **`-0.44%`** vs `bal_subpel_rdsplit1a` (**`-40.67%`** vs `quality_baseline`, **`+28.78%`** vs `libvpx_c8`, `0.7–0.9 fps`).
    - First-try `ff_err=0 vpx_err=0` on all 4 points of `park_joy_96f`, every point strictly smaller + higher PSNR + higher SSIM. Default `false` preserves `64 -> 32 -> 16` compatibility with `vp9rs-gpu` and fast presets.
  - **Eighth isolated commit (#2 — `intra.rs` + `encoder.rs`: inter-frame `DC_PRED` intra fallback + exact `single_ref_ctx_p1`/`p2` for `INTRA_FRAME`):**
    - `balanced --subpel`: **`-2.47%`** vs `bal_subpel_rdsplit1a` (**`-41.82%`** vs `quality_baseline`, **`+26.30%`** vs `libvpx_c8`, `0.8–1.0 fps`).
    - Verified `ff_err=0 vpx_err=0` on all 4 points of `park_joy_96f` (`q=64`: `38.69 MB | 40.362 dB | 0.96502`; `q=96`: `26.35 MB | 38.053 dB | 0.94968`; `q=128`: `14.99 MB | 35.079 dB | 0.92040`; `q=160`: `7.88 MB | 32.132 dB | 0.87538`), `audit_regressions` `10/10 ok`, `backend::tests` `7/7 ok`, `clippy -D warnings` clean.
  - **Combined (a) `--split-8x8` + intra fallback (`ffths` `ee5fc8b`):**
    - `balanced --subpel --split-8x8`: **`-0.03%`** vs `bal_subpel_intrafb` (**`-41.84%`** vs `quality_baseline`, **`+26.26%`** vs `libvpx_c8`, `0.7–0.9 fps`, `ff_err=0 vpx_err=0` all 4 points).
  - **Experiment (b) `--tx-select` R-D isolation (`park_joy_96f`):**
    - Fixed 2 real correctness bugs uncovered by `--tx-select` + intra fallback: (1) write `tx_size` on `intra_in_inter` blocks even when `skip == true` (`allow_update = !skip || !inter_block`), (2) keep true `skip` in `skip_mi` (for `get_tx_size_context` & `skip_probs`) and mask `r == 0 -> false` in `lf_skip` for loop filtering.
    - Signaling overhead alone (`always TX_8X8`): only `+0.06%` (`q=64`) / `+0.13%` (`q=128`).
    - Transform-domain `TX_16X16` vs `4xTX_8X8` (`should_use_tx16_rd` reverted per Lock #2 rule): `ac_q^2/16` regressed **`+4.70%`**, strict Pareto (`rate16 < rate8 && ssd16 <= ssd8`) regressed **`+1.31%`** (`+27.72%` vs `libvpx_c8`, `-0.08` to `-0.16 dB` across 96f). Kept `--tx-select` opt-in for smooth/UI content (e.g. `showreel` win); `TX_8X8` remains the `park_joy` Lock #2 winner.
  - **Lock #2 ceiling summary:** **`+26.26%`** vs `libvpx_c8` (down **`-91.97` percentage points** from `+118.23%` baseline, `ff_err=0 vpx_err=0`). Ready for **Lock #3** (MV caching in `should_split_block`, ROI preset ladder).

### Lock #3: Speed Ladder & ROI Allocation (Protect Lock #2) — **Phase 1 Closed**
Once `quality` ceiling is solid, fill `balanced` and `fast` between the locked `draft` floor and `quality` ceiling using **ROI (`dB gain per ms`)**:
- **High ROI** (cheap CPU, big BD-Rate win) → enable in `fast` and `balanced`.
- **Medium ROI** (heavier CPU, positive BD-Rate win) → keep in `quality` only.
- **Negative ROI** (expensive, zero/negative BD-Rate) → drop or keep opt-in.
- **Rule:** Each speed shortcut has a hard PSNR/BD-Rate regression budget (max `-0.2` to `-0.5 dB` per tier).
- [x] **Step 3.0 (Free Speed):** Per-superblock `mv_sb_cache` (`[Option<CachedMv>; 85]`, exact `nearest_mv` key) reusing `pick_mv_for_ref` results across `should_split_block` → `encode_block`:
  - `park_joy_96f` (`balanced --subpel`, `ff_err=0 vpx_err=0` all 4 points, **`+0.00%` BD-Rate**):
    - `q=64`: `121.8s -> 92.1s` (**`1.32×`**, `-24.4%`, `1.0 fps`)
    - `q=96`: `116.0s -> 86.8s` (**`1.34×`**, `-25.2%`, `1.1 fps`)
    - `q=128`: `106.1s -> 78.4s` (**`1.35×`**, `-26.1%`, `1.2 fps`)
    - `q=160`: `99.7s -> 75.2s` (**`1.33×`**, `-24.6%`, `1.3 fps`)
- [x] **Step 3.1:** Measure per-feature ROI ablation (`ΔdB`, `ΔBD-Rate %`, `Δms/frame`) on `park_joy_96f.yuv` (`88b1af4`, `ff_err=0 vpx_err=0` all points):
  - `draft` (`--fast --no-lf --no-adaptive-split`): **`+132.81%`** vs `libvpx_c8` | **`7.6–13.2 fps`** (`94 ms/f` at `q=128`).
  - `fast` (`--fast`, LF + MV-RD, no subpel): **`+100.25%`** vs `libvpx_c8` | **`7.0–10.7 fps`** (`106 ms/f` at `q=128`) — **`-32.56 pts` for `+12 ms/f`!**
  - `balanced` candidate (`--fast --subpel --no-adaptive-split`): **`+32.96%`** vs `libvpx_c8` | **`2.3–2.6 fps`** (`384 ms/f` at `q=128`) — **`-67.29 pts`**, **`2.3×` faster than `quality`.**
  - `quality` candidate (`--fast --subpel`, RD split `64->32->16`): **`+25.74%`** vs `libvpx_c8` (**new best ceiling, `-0.51%` better than `--subpel` without `--fast`!**) | **`1.0–1.3 fps`** (`865 ms/f` at `q=128`).
  - Note: `refine_subpel_8tap_rd` accounts for **~88%** of `quality` runtime (`73 s` of `83 s` at `q=128`).
- [x] **Step 3.1b (Bilinear subpel search):** Replaced 16× separable 8-tap evaluations inside `refine_subpel_8tap_rd` with inline row-early-exit 2-tap bilinear (in-bounds zero-clamp fast path) + **1× exact `EIGHTTAP_REGULAR` SAD** for the winning MV (`park_joy_96f`, `ff_err=0 vpx_err=0` all 8 points):
  - `balanced` (`--fast --subpel --no-adaptive-split`): `2.3–2.6 fps` → **`3.4–3.8 fps`** (**`1.41×–1.46×`**), **`+0.03%`** BD-Rate delta (`+33.01%` vs `libvpx_c8`).
  - `quality` (`--fast --subpel`, RD split `64→32→16`): `1.0–1.3 fps` → **`2.1–2.5 fps`** (**`2.01×–2.10×`**), **`+0.04%`** BD-Rate delta (`+25.80%` vs `libvpx_c8`, now matching/beating `libvpx -cpu-used 8` at `1.6–2.6 fps`!).
- [x] **Step 3.2:** Re-assign presets `draft` → `fast` → `balanced` → `quality` in `ffths-run` strictly from measured ROI (`tx_select`, `tx_32x32`, `intra_modes`, and `split_8x8` stay opt-in).
- [x] **Hybrid compound prediction zero-drift & BD-Rate (`0fcdddb` → `816e7e3`, `ffths d68c344`):** fixed `find_ref_mvs` `mv_list[1]` overwrite, reset `prev_mi_state` after hidden `ALTREF` in `ffths-run`, extended hybrid compound beyond `ZEROMV` (`TX_8X8`/`TX_16X16`/`TX_32X32`) with 0-MV-bit `NEAREST`/`NEAR` candidates, fixed Pass-1 `ref_sign_bias` and Pass-4 `chosen_ref != 3`, added fast bilinear+int gate (`inter_predict_fast_8x8`), and added joint 1-pel diamond `mv1` refinement. On `park_joy_1080p50` 100f (`--tiles 1 --altref-lag 15 --compound-hybrid`, `q=80/108/136/164`, `ff_err=0 vpx_err=0`): **`-4.61%` BD-Rate** vs `baseline_altref` (`Q80: 38.65 dB / 0.9540`, `Q108: 36.28 dB / 0.9326`, `Q136: 33.70 dB / 0.8994`, `Q164: 31.09 dB / 0.8510`, `3.8–4.6 fps`, `0/30` drift on `ffths_repro`).

### Lock #4: Perceptual Quality & Rate Control Calibration (`rc.rs`) — **Phase 1 Closed**
Only after Locks #2 and #3 are stable:
- [x] Verify `crf_to_q` mapping against `libvpx-vp9` on `park_joy_96f`: at `crf=24` (`q=96`), `vp9rs quality` matches `libvpx_c8` file size to **`-0.27%`** (`26.27 MB` vs `26.34 MB`).
- [x] Tune `kf_boost` on `park_joy_96f` (`quality`, `ff_err=0 vpx_err=0`): `kf_boost=0` (`+25.50%`) beats `28` (`+25.80%`) and `48` (`+26.47%`) — updated `quality` preset in `ffths-run` to `kf_boost=0`.
- [x] Tune `loop_filter_level` curve (`LossyConfig::new`): replaced linear `q*63/255` with quadratic `((q^2 * 105 + 32_512) / 65_025).clamp(1, 63)` (`q=64 -> 7, 96 -> 15, 128 -> 26, 160 -> 41`):
  - **`-1.07%` BD-Rate** vs linear `lf_full` (**`+24.28%` vs `libvpx_c8`**, down **`-93.95` pts** from `+118.23%`, `2.1–2.5 fps`, `ff_err=0 vpx_err=0` all 4 points!).
  - Strict win at every single point: `q=64` `+0.150 dB / +0.00138 SSIM`, `q=96` `+0.119 dB / +0.00109 SSIM`, `q=128` `+0.030 dB / +0.00060 SSIM`, `q=160` `+0.001 dB / +0.00003 SSIM`.

---

## Next-Gen Roadmap (Wave 2): Surpassing `libvpx-vp9 -cpu-used 8` on Speed & Quality — **ACTIVE**

Current Wave 1 anchor (`park_joy_1080p50`, 500f, full LTO, `ff_err=0 vpx_err=0`):
- `quality --qindex 108 --tiles 1`: **`96.30 MB` | `0.9360` SSIM | `35.61 dB` PSNR | `26.1 fps` (12 CPU) / `14.8 fps` (4 CPU)**
- `quality --qindex 108 --tiles 1 --altref-lag 15 --compound-hybrid`: **`101.37 MB` | `0.9320` SSIM | `35.82 dB` PSNR | `18.2 fps` (12 CPU)** (`-4.61%` BD-Rate vs `baseline_altref`)
- Target to beat simultaneously: `libvpx-vp9 -crf 32 -cpu-used 8` (**`96.13 MB` | `0.9377` SSIM | `35.70 dB` PSNR | `32.8 fps` (12 CPU) / `22.4 fps` (4 CPU)**), while keeping `#![forbid(unsafe_code)]`, zero production dependencies, and `ff_err = 0, vpx_err = 0`.

> Discipline remains unchanged: **1 feature = 1 commit = 1 measured ablation** (zero drift verified before every commit; revert if BD-Rate or ROI regresses).

### Stage 1: Correctness Edge-Case Gate (Lock #1 Invariant First)
- [ ] **S1.1 — Non-multiple-of-32 frame height (`h % 32 != 0`) `tx_select + tx_32x32` audit:** diagnose and fix the `960×540` (`mi_rows = 68`) `li 0` keyframe reconstruction drift (`1,268 px`) observed in `examples/ffths_repro.rs` under `REPRO_TXSEL=1 REPRO_TX32=1`, and lock in a permanent non-32-aligned (`960×540` / `256×140`) `tx_select + tx_32x32` zero-drift regression test in `tests/ffmpeg_encoder.rs`.

### Stage 2: Speed Surplus (`> 33 fps` 12-CPU / `> 23 fps` 4-CPU at `quality`, Zero `unsafe`)
- [ ] **S2.1 — Safe `portable_simd` transform, quantize & compound kernels:** extend opt-in `simd` (`std::simd`, `#![forbid(unsafe_code)]`) beyond `me.rs`/`loopfilter.rs` to 1D/2D `fdct8x8`/`idct8x8_add`, `fdct16x16`/`idct16x16_add`, `quantize_{8x8,16x16}_dct_ex`, and `inter_predict_fast_8x8` compound blend (bit-identical against scalar oracle `proptest`), and benchmark `--features vp9-simd` across 4-CPU and 12-CPU `park_joy` 500f.
- [ ] **S2.2 — 1-pass persistent backward-adaptive `frame_context` (`refresh_frame_context = true`):** carry adapted probability contexts (`coef`, `skip`, `inter_mode`, `mv`, `single_ref`, `comp_inter`, `comp_ref`) across frames within a GOP (`frame_context_idx` `0..3`, `error_resilient_mode = false`), eliminating per-frame Pass-2 bitstream replay CPU cost while starting each frame from already-trained probabilities instead of static `DEFAULT_*_PROBS`.
- [ ] **S2.3 — Intra-frame 4-tile (`tile_cols_log2 = 2` at `>= 1024 px`) / superblock wavefront parallelism:** eliminate 9-GOP tail latency on 12+ vCPU hosts (where trailing GOPs finish single-threaded/2-threaded at the end of a clip) while keeping exact tile-boundary contexts and `< 0.05%` size overhead.

### Stage 3: R-D & Perceptual Quality Surplus (Beating `0.9377` SSIM / `35.70 dB` at `< 96 MB`)
- [ ] **S3.1 — Frequency-domain SATD (Hadamard `8×8`/`16×16`) & calibrated `TX_MODE_SELECT` RDO:** replace pixel-domain SAD/variance heuristics in partition split, mode/compound selection, and `should_use_tx16`/`should_use_tx32` with fast Walsh-Hadamard SATD + token-rate cost proxy so smooth DC residuals properly favor larger transforms without blurring sharp detail.
- [ ] **S3.2 — Rectangular partitions Tahap 2 (`PARTITION_HORZ` / `PARTITION_VERT` RD search):** wire `64×32`, `32×64`, `32×16`, `16×32`, `16×8`, and `8×16` RD evaluation into `should_split_block` on top of the completed Tahap 1 bitstream/loopfilter/MV-neighbor plumbing, gated by measured ROI (`dB/ms`) across `quality` and `balanced`.
- [ ] **S3.3 — Expanded intra prediction (`V`/`H`/`TM` intra-in-inter + 6 directional modes `D45`..`D63`):** lift the `DC_PRED`-only restriction on intra-fallback blocks inside inter frames (signaling `default_if_y_probs` / `default_if_uv_probs` for `V`/`H`/`TM`) and implement the remaining 6 VP9 directional intra predictors (`D45`, `D135`, `D117`, `D153`, `D207`, `D63`) for diagonal edges/foliage and occluded regions.
- [ ] **S3.4 — Rolling `GOLDEN` anchor refresh + temporal `ALTREF` filtering (`ARNR`):** refresh `GOLDEN_FRAME` periodically (`~12–15` frames) during `--altref-lag` / multi-ref encoding instead of pinning `GOLDEN` to `li = 0` for an entire 60-frame GOP, and evaluate motion-compensated temporal denoising (`ARNR`, 3–5 frame window) for hidden `ALTREF` anchors to cut hidden-frame bit overhead while boosting compound prediction.

### Stage 4: Rate Control, Perceptual Tuning & Ecosystem Release
- [ ] **S4.1 — `LoopFilterTuning` preset calibration & cross-GOP / 2-pass rate control:** calibrate default `sharpness` / `ref_deltas` / `mode_deltas` on `park_joy` + UI showreel, evaluate decoupling Variance AQ from `subpel_me` for `draft`/`fast`, and add optional cross-GOP / 2-pass bitrate convergence in `rc.rs`.
- [ ] **S4.2 — Ecosystem sync (`vp9rs-gpu` + WASM Studio) & next release:** upgrade `vp9rs-gpu` from `vp9rs-core 0.3` to `0.4.1+` (`encode_from_analysis` / `PackedCoeffBuffer` parity + GPU end-to-end benchmark), refresh live `web/vp9rs_web.wasm` Studio bundle, and cut the next semver release (`v0.4.2` / `v0.5.0`).

---

## Detailed Feature History & Remaining VP9 Scope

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
- [x] **Multi-reference frames (`GOLDEN_FRAME` / `ALTREF_FRAME`), hidden lookahead `ALTREF` primitives, & `NEARESTMV` / `NEARMV` selection**: `encoder.rs` now tracks `mode_mi` with exact `libvpx` `mode_2_counter` (`ZEROMV=3`, `NEARESTMV/NEARMV=0`, `NEWMV=1`), `clamp_mv_ref`, and `lower_mv_precision`, emitting `NEARESTMV` `(1, 0)` and `NEARMV` `(1, 1, 0)` with full `inter_mode_probs` adaptation (`optimize_inter_mode_probs`). Added `encode_inter_frame_lossy_refs` (and opt-in `ffths-run --multi-ref`, rotating 3-slot `LAST`/`GOLDEN`/`ALTREF` refreshed every 12 frames) with exact `vp9_get_pred_context_single_ref_p1`/`p2`, adaptive `single_ref_probs`, and two-pass `find_mv_refs_idx` across reference frames (`ref_frame_sign_bias = [false; 3]`, implicit `SINGLE_REFERENCE`). Verified bit-exact zero drift against both FFmpeg native `vp9` and `libvpx-vp9` (`lossy_multiref_golden_altref_zero_drift_ffmpeg_and_libvpx`): on `256x192 q=64` occluded-background sequence saves `-43.2%` (`18,832 -> 10,689 B` across 3 P-frames: `p2 5,935 -> 2,742 B`, `p3 7,788 -> 2,838 B`). Also added `encode_inter_frame_lossy_refs_show` (`show_frame = false`) and 1-byte `build_show_existing_frame_packet` for WebM-safe superframe-packed invisible lookahead `ALTREF` frames (`lossy_hidden_altref_show_existing_zero_drift_ffmpeg_and_libvpx`: `192x128 q=64`, `alt_hidden=4,309 B`, `p1=192 B`, `p2=202 B`, `show3=1 B`, `superframe=4,507 B`, zero drift on both decoders). Real `1920x1080@30fps` 600-frame `rustren-showreel.mp4` (`--crf 32`, `ff_err=0 vpx_err=0` on all 4 runs): `base` (`TX_8X8 + NEARESTMV/NEARMV`) `17,476 ms | 34.3 fps | 5.25 MB (5,249,971 B) | SSIM 0.9795 | PSNR 35.22 dB`; `--multi-ref` `20,493 ms | 29.3 fps | 5.27 MB (5,267,815 B) | SSIM 0.9798 | PSNR 35.22 dB`; `--tx-select` `20,202 ms | 29.7 fps | 5.14 MB (5,137,901 B) | SSIM 0.9800 | PSNR 35.26 dB`; `--tx-select --multi-ref` `25,487 ms | 23.5 fps | 5.16 MB (5,155,161 B) | SSIM 0.9803 | PSNR 35.26 dB`. Kept opt-in since past-anchor multi-ref adds `+0.34%` bytes on continuous showreel motion. Lookahead hidden `ALTREF` CLI scheduling is wired in `ffths-run --altref-lag N` (`show_frame = false` packed via `build_superframe`, displayed via 1-byte `show_existing_frame(2)`, `q - 4` anchor). On `1920x1080@30fps` 600-frame `rustren-showreel.mp4` (`--crf 32`, `ff_err=0 vpx_err=0` on all 5 runs): `base` `19,802 ms | 30.3 fps | 5.25 MB (5,249,971 B) | SSIM 0.9795 | PSNR 35.22 dB`; `--altref-lag 6` `20,257 ms | 29.6 fps | 5.78 MB | SSIM 0.9803 | PSNR 35.24 dB`; `--altref-lag 12` `21,957 ms | 27.3 fps | 5.62 MB | SSIM 0.9804 | PSNR 35.24 dB`; `--tx-select --altref-lag 6` `24,511 ms | 24.5 fps | 5.60 MB | SSIM 0.9810 | PSNR 35.27 dB`; `--tx-select --altref-lag 12` `23,692 ms | 25.3 fps | 5.45 MB | SSIM 0.9810 | PSNR 35.28 dB`. Kept opt-in since un-filtered `q - 4` hidden anchors trade `+3.7%` to `+10.1%` bytes for `+0.0008` to `+0.0015` SSIM.
- [x] **`TX_32X32` transform** (`tx32.rs`, `LossyConfig.tx_32x32`, default `false`): bit-exact `vpx_fdct32x32_c` / `vpx_idct32x32_1024_add_c` (BSD-3-Clause `webmproject/libvpx` tables: `SCAN_32X32`, `COEF_BAND_32X32`, `DEFAULT_COEF_PROBS_32X32`), VP9 §8.6.2 truncating `/ 2` dequantization, `coef_probs.rs` adaptive `TX_32X32` updates, `loopfilter.rs` `TX_32X32` edge/chroma masks (`bs >= 8` -> `max_uv = 3`, `mi % 8 == 0` chroma, `mi % 4 == 0` luma), `ALLOW_32X32` (`mode = 3` + trailing `0` bit) and `TX_MODE_SELECT` (`8/16/32`) support, and `backend.rs` `y_coeffs_32`/`u_coeffs_32`/`v_coeffs_32` + `BlockDecision.tx_32` (flag bit 4, preserving 24-byte WGSL layout). Verified bit-exact zero drift against FFmpeg native `vp9` and `libvpx-vp9` plus byte-identical backend round-trip (`lossy_tx32x32_and_select_zero_drift_ffmpeg_and_libvpx`): on synthetic gradients saves `-50.7%` keyframe (`2,759 -> 1,361 B` at `256x256 q=64`) and `-71.2%` (`3,862 -> 1,111 B` at `352x288 q=96`). Also caught and fixed a pre-existing `1920x1080` (`mi_rows = 135`) `should_split_block` out-of-bounds panic by forcing splits when a block overhangs frame bounds, and a `loopfilter.rs` border-upgrade bug (`vp9_adjust_mask`: upgrade `TX_4X4` to `TX_8X8` on `mi % 4 == 0` luma / `mi % 8 == 0` chroma borders, verified by the `edge_128x120` `mi_rows = 15` case). Real `1920x1080@30fps` 600-frame `rustren-showreel.mp4` (`--crf 32`, `ff_err=0 vpx_err=0` on all 4 runs): base `TX_8X8` `19,834 ms | 30.3 fps | 5.25 MB | SSIM 0.9795 | PSNR 35.22 dB`; `--tx-select` `22,178 ms | 27.1 fps | 5.14 MB | SSIM 0.9800 | PSNR 35.26 dB`; `--tx-32x32` `18,080 ms | 33.2 fps | 6.89 MB | SSIM 0.9714 | PSNR 35.05 dB`; `--tx-select --tx-32x32` `20,157 ms | 29.8 fps | 5.21 MB | SSIM 0.9796 | PSNR 35.25 dB`. Kept opt-in since forced `TX_32X32` regresses on sharp 1080p UI/text.
- [x] **Rate control (CRF / CBR / VBR, per-GOP)**: new `rc.rs` module with `RateControlMode` (`FixedQ` clamped to `1..=255` with no keyframe offset, `Crf`, `TargetBitrate` with `NonZeroU32` fps), `BitrateMode` (`Cbr` gain `0.55` / `Vbr` gain `0.35`, both with `q_bias` integral clamped to `±RC_MAX_Q` without bleed), and `RateController` (safe interior mutability via `Cell<u8>` for `last_q`). CRF maps linearly onto VP9's quantizer range via `q_idx = (crf.min(63) * 4).clamp(1, 255)` (`crf=0 -> q=1`, `crf=32 -> q=128`, `crf=63 -> q=252`); controller output clamped to `8..=220` with keyframes biased `-4`; bitrate mode seeds from calibrated piecewise-linear log-bpp anchors (`0.05..=1.80 bpp`) then closes the loop with an EWMA of log-rate error (blend `0.6`/`0.4`) plus an integral `q_bias` kick. Each GOP runs its own controller instance (GOP-parallel encoding), so convergence is per GOP. Convergence measured on `park_joy_96f.yuv` (`1920x1080`, 48f, 50 fps): `CBR 15/25/40 Mbps` hit `15,347 / 25,307 / 40,435 kbps` (`+1.1%..+2.3%`), `VBR 15/25/40 Mbps` hit `15,289 / 25,324 / 40,508 kbps` (`+1.3%..+1.9%`); on the `256x256` 12f test (`keyframe every 4`, `30 fps`): `cbr_300 -> 378 kbps`, `vbr_300 -> 378 kbps`, `cbr_1500 -> 1,282 kbps`, `vbr_1500 -> 1,204 kbps`; on low-motion static UI `720p30` (`500/1000/2500 kbps`) smoothly drops from `q=216/189` down to `q=17/8` with zero stuck saturation. Not implemented yet: 2-pass, per-frame adaptive deltas, and global (cross-GOP) convergence. While building the convergence test a pre-existing loop filter bug surfaced and was fixed: `filter8_line`/`filter16_line` took the wide 7-tap/15-tap path only when `flat && !hev`, but libvpx uses `flat && mask` alone (hev matters only inside `filter4`), which mis-filtered smooth areas at low filter levels from the 3rd frame of an inter chain onward.
- [x] **Loop filter sharpness & delta tuning** (`LoopFilterTuning`: `sharpness`, `ref_deltas`, `mode_deltas`): added `DEFAULT_REF_DELTAS` (`[1, 0, -1, -1]`), `DEFAULT_MODE_DELTAS` (`[0, 0]`), `LoopFilterTuning::effective_level`, `apply_loop_filter_tx_ex` with per-MI filter level map (matching `libvpx` `vp9_filter_block_plane_ss11` chroma top-left `2x2` indexing), `encode_intra_keyframe_lossy_lf`, and `encode_inter_frame_lossy_refs_lf`. Verified bit-exact zero drift against both FFmpeg native `vp9` and `libvpx-vp9` (`lossy_loopfilter_sharpness_and_deltas_zero_drift_ffmpeg_and_libvpx`: keyframe `sharpness=4, ref_deltas=[Some(4), ..]`; inter P-frame `sharpness=3, ref_deltas=[None, Some(-2), Some(4), None], mode_deltas=[Some(-4), Some(6)]`).
- [x] **Compound prediction (`COMPOUND_REFERENCE`)** (`encode_inter_frame_lossy_compound`): blends `LAST_FRAME`/`GOLDEN_FRAME` with `ALTREF_FRAME` via `(a + b + 1) >> 1` (`ref_frame_sign_bias = [false, false, true]`, `DEFAULT_COMP_REF_PROBS = [50, 126, 123, 221, 226]`, `comp_ref_ctx`, `build_compound_compressed_header`, `error_resilient_mode = false` so decoders honor `ref_frame_sign_bias`, `frame_parallel_decoding_mode = true`, `refresh_frame_context = false`). Uses `ZEROMV` on both references (all-compound dissolve MVP). Verified bit-exact zero drift against both FFmpeg native `vp9` and `libvpx-vp9` (`lossy_compound_prediction_zero_drift_ffmpeg_and_libvpx`, `192x128 q=64`): exact avg `8,680 -> 25 B` (`-99.7%`), real lossy 50/50 dissolve `9,155 -> 71 B` (`-99.2%`).

### P3: Broad Spec Coverage (Deferred)
> Deferred in favor of the focused VP9 Profile 0 + Alpha WebM / lightweight WASM scope (see `README.md`).
- [ ] **Full pixel decoder**: extend beyond bitstream/header/container parsing to full VP9 Profile 0 reconstruction.
- [ ] **Profile 1/2/3 pixel encode/decode**: 10-bit/12-bit, 4:2:2, and 4:4:4 pipelines (currently header/metadata only).
