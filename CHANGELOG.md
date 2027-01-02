# Changelog

All notable changes to `vp9rs` are documented in this file.

## [Unreleased]

### Added
- `vp9rs-core` (`encoder/coef_enc.rs`, `tx16.rs`, `tx32.rs`, `me.rs`, `encoder/mod.rs`, `encoder/tile.rs`): **non-`ZEROMV` hybrid compound prediction (`TX_8X8`/`TX_16X16`/`TX_32X32`) + `NEAREST`/`NEAR` candidates + joint `mv1` refinement**: extended `REFERENCE_MODE_SELECT` hybrid compound (`LAST` + `ALTREF`) beyond `ZEROMV` with independent `(mv0, mv1)` prediction (`compute_sb_lossy_coeffs_{8x8,16x16,32x32}_compound`), stored `mv1` in `TileEncoder`/`Pass1Cache`/`PrevFrameMiState`, exposed `mv[1]` from compound neighbors in `find_ref_mvs` Pass-3/Pass-4, added 0-MV-bit `(nearest_0, nearest_1)` and `(near_0, near_1)` candidates, added fast `inter_predict_fast_8x8` bilinear+int RD gate with row early exit (keeping exact 8-tap reconstruction), and added greedy 2-step 1-pel joint diamond refinement for `mv1` (`COMPOUND_MV1_REFINE_STEPS`, `COMPOUND_MV1_MAX_Q4`) on winning compound blocks. Also fixed missing `te.ref_sign_bias = [false, false, true]` on Pass 1 of `encode_inter_frame_lossy_refs_hybrid_state` and the `chosen_ref == 3` typo (`!= 3`) in Pass-4 `prev_frame` tail. Added regression test `lossy_hybrid_nonzeromv_compound_tx16_32_zero_drift_ffmpeg_and_libvpx`. Measured on `park_joy_1080p50` 100f (`quality`, `--tiles 1 --altref-lag 15 --compound-hybrid`, `q=80/108/136/164`, `ff_err=0 vpx_err=0`): **`-4.61%` BD-Rate** vs `baseline_altref` (progressed `-2.06% → -2.24% → -2.35% → -4.54% → -4.32% → -4.61%`, `3.8–4.6 fps`, `0/30` drift on `ffths_repro`).
- `vp9rs-core` (`encoder/comp_header.rs`, `encoder/mod.rs`, `encoder/tile.rs`): **true hybrid compound prediction** (`REFERENCE_MODE_SELECT`): per-block choice between single-ref and compound (`LAST` + `ALTREF`, fixed pair with `ref_frame_sign_bias = [false, false, true]`) with `comp_inter_prob[5]`, `single_ref_probs[5][2]`, and `comp_ref_probs[5]` header sections in the exact `read_frame_reference_mode_probs` order, and neighbor contexts ported exactly from `libvpx` `vp9_pred_common.c` (`RefNeighborView = (is_inter, has_second_ref, ref0, ref1)`). Compound prediction uses the precomputed pointwise average plane `(LAST_rec + ALTREF_rec + 1) >> 1` (bit-exact to the decoder blend at `ZEROMV` for luma and chroma). Key invariant: the decoder stores a compound block as `ref_frame[0] = LAST_FRAME`, so the encoder must record `LAST` in `ref_mi` for compound blocks regardless of the triggering single ref — otherwise every neighbor mode/ref/MV context desyncs and corrupts all subsequent blocks in the tile. New API `encode_inter_frame_lossy_refs_hybrid` (and `_state`) plus zero-drift oracle test `lossy_hybrid_ref_mode_select_zero_drift_ffmpeg_and_libvpx`.
- `vp9rs-core` (`loopfilter.rs`, `encoder/tile.rs`, `encoder/mod.rs`): **Tahap 1 rectangular partitions plumbing** (`PARTITION_HORZ` / `PARTITION_VERT`: `64×32`, `32×64`, `32×16`, `16×32`, `16×8`, `8×16`). Added backwards-compatible `pack_wh`/`unpack_wh` in `bs_mi_map` (square blocks keep high nibble `0`), separate vertical (`w_mi`) / horizontal (`h_mi`) loop-filter edge checks and `min(w_mi, h_mi)` chroma tx caps, `PartitionChoice` enum with exhaustive `match` and `debug_assert!(bs_mi >= 2 && !overhangs)` guard, `encode_block_wh`, rectangular `find_ref_mvs` offset tables, `min_mi`-based `size_group`/`max_tx_size`, and shared `replay_skip_counts` helper for skip-context replay. Verified bit-exact zero drift (`ff == libvpx-vp9 == expected_rec`) across `256×256` (`tiles=0`) and edge `256×120` (`tiles=0, 1`) with `adaptive_probs`, `loop_filter_level=24`, `tx_select`, `tx_32x32`, `inter_me`, and `subpel_me` via `rect_partitions_all_6_sizes_zero_drift_ffmpeg_and_libvpx`. Fixed `dc_pred_n_tile` OOB on bottom-edge `64×32` blocks (`blk_w_px.min(blk_h_px)`).
- `vp9rs-core`: added opt-in nightly `simd` feature (`#![cfg_attr(feature = "simd", feature(portable_simd))]`, still `#![forbid(unsafe_code)]`, zero external production deps; default stable build unchanged) with safe bit-exact `std::simd` kernels in `me.rs` (`convolve8_row_simd` for 2D/horizontal/vertical 8-tap passes) and `loopfilter.rs` (`filter_horiz_8_x8`). Verified `36/36` `ffmpeg_encoder` (`10.79s → 6.69s`) and `20/20` lib tests. On 4-CPU 100f `park_joy_1080p50` (`taskset -c 0-3`): **`draft` `--tiles 0` `5.22s → 4.80s` (`20.8 fps`, bit-identical)**, **`--tiles 1`: `draft` `4.52s` (`22.1 fps`), `fast` `7.16s` (`14.0 fps`), `balanced` `8.44s` (`11.8 fps`), `quality` `8.47s` (`11.8 fps`)**.
- `vp9rs-core`: added additive 2-pass/2-tile chroma APIs `encode_intra_keyframe_lossy_tiled_chroma` and `encode_inter_frame_lossy_tiled_chroma` (`tile_cols_log2 = 0 | 1`, `delta_q_uv_dc`/`ac` in `-15..=15`) wiring chroma quantizer deltas into `encode_lossy_tiled_2col` (Pass 1, Pass 2 replay, and header). Verified zero drift (`lossy_two_tile_chroma_2pass_zero_drift_ffmpeg_and_libvpx`, `512x256` & `1280x720`).
- `vp9rs-core`: added additive chroma quantizer delta APIs `encode_intra_keyframe_lossy_chroma` and `encode_inter_frame_lossy_chroma` (`delta_q_uv_dc` / `delta_q_uv_ac` in `-15..=15`) backed by `quantize_{4x4,8x8}_dct_ex` and `compute_sb_lossy_coeffs_*_mode_q`. Verified bit-exact zero drift (`lossy_delta_q_uv_zero_drift_ffmpeg_and_libvpx`, `512x256` & `1280x720`). On `park_joy_1080p50` 100f `q=108` with zero CPU overhead: `uv=-8/-8` lifts `U/V` PSNR `+0.67/+0.43 dB` and SSIM All `0.9323 → 0.9357` (`+0.75 MiB`); `uv=-12/-12` hits `36.32 dB / 0.9374` (`+1.07 MiB`, matches `libvpx good -cpu-used 4` SSIM); `uv=-15/-15` hits `36.37 dB / 0.9386` (`+1.33 MiB`, **matches `libvpx good -cpu-used 2` on both PSNR and SSIM**).
- `vp9rs-core`: upgraded `encode_lossy_tiled_2col` (`tile_cols_log2 = 1`) to run **2-pass adaptive probs** (merged skip/coef 8x8 & 4x4/inter-mode/MV counts across both columns, parallel lock-free Pass 1 + Pass 2 replay via `std::thread::scope`) and **Variance AQ** (`DEFAULT_AQ_STRENGTH = 16`). On `park_joy_96f.yuv` (`1920x1080`, 24f, `q=128`, `RUSTFLAGS="-C target-cpu=native"`): **`1.56×` speedup** (`227.05 → 145.46 ms/f`, `4.40 → 6.87 fps`) with **identical quality** (`34.515 dB` Y-PSNR, `0.92253` Y-SSIM) and only **`+202 B` (`+0.01%`)** size delta vs 1-tile (`1,988,987 → 1,989,189 B`), replacing the earlier `+11.78%` / `-0.419 dB` static-prob gap.
- `vp9rs-core`: added additive 4-segment variance-based adaptive quantization (AQ) APIs `encode_intra_keyframe_lossy_aq` and `encode_inter_frame_lossy_aq` (zero external production deps, `#![forbid(unsafe_code)]`), using VP9 `SegmentationParams` (`SEG_LVL_ALT_Q`, `update_map = true`, `temporal_update = false`) with frame-relative `log2(var + 1)` buckets and per-frame `tree_probs`.
  - Verified bit-exact zero drift (`ff == vpx == expected`) in `lossy_variance_aq_zero_drift_ffmpeg_and_libvpx` (`512x256` and `1280x720`, keyframe + inter frame).
  - Measured on `park_joy_96f.yuv` (`1920x1080`, 24f, `RUSTFLAGS="-C target-cpu=native"`, `strength=16`, same non-adaptive-probs baseline): segmentation overhead at `delta_q=0` is only `+0.27%..+0.62%`; with `strength=16` at `q=128` (`2.03 MB`), **`+0.0073` Y-SSIM** (`0.92252` vs `~0.9152` size-matched baseline) and **`+0.10 dB` Y-PSNR** (`34.515` vs `~34.42 dB`); at `q=96` (`3.77 MB`), **`+0.0037` Y-SSIM** and **`+0.12 dB` Y-PSNR**.
- `vp9rs-core`: enabled Variance AQ (`DEFAULT_AQ_STRENGTH = 16`) in the main 2-pass adaptive-probs pipeline (`encode_intra_keyframe_lossy_lf` and `encode_inter_frame_lossy_refs_lf`) when `cfg.subpel_me && cfg.adaptive_probs && q_idx > 0` (covers `balanced`/`quality` presets while leaving `draft`/`fast` untouched). On `park_joy_96f.yuv` 24f (`RUSTFLAGS="-C target-cpu=native"`): `q=96` `3,731,936 B / 37.831 dB / 0.94789 SSIM`, `q=128` `1,988,987 B / 34.515 dB / 0.92253 SSIM`, `q=160` `961,559 B / 31.042 dB / 0.87593 SSIM` (`-1.1%..-4.6%` smaller than single-pass AQ at identical PSNR/SSIM).
- `vp9rs-core`: fixed missing `te.allow_intra_fallback = cfg.inter_me && cfg.q_idx > 0` (and `ref_mi = vec![0u8; ...]`) in `encode_tile_column` (matches `encode_inter_frame_lossy_cfg`).
- `vp9rs-core`: added additive 2-column parallel tile encoding APIs `encode_intra_keyframe_lossy_tiled` and `encode_inter_frame_lossy_tiled` (`tile_cols_log2 = 0 | 1`) using lock-free `std::thread::scope` on non-`wasm32` targets (`#![forbid(unsafe_code)]`, zero external production dependencies).
  - Enforced VP9 tile column boundaries for partition/skip/mode/MV-neighbor contexts and intra prediction (`dc_pred_n_tile`, `pred_pixel_n_tile`, `dc_pred_8x8_tile`, `dc_pred_4x4_tile`), while keeping `clamp_mv_ref` at frame bounds and clearing `lf_skip` for intra blocks in inter frames.
  - Verified bit-exact zero drift (`ff == vpx == expected`) in `lossy_two_tile_columns_zero_drift_ffmpeg_and_libvpx` (`512x256` and `1280x720`, keyframe + inter frame with `subpel_me`, `fast_me`, `adaptive_split`, and loop filter).
  - Measured on `park_joy_96f.yuv` (`1920x1080`, 24f, `q=128`, `RUSTFLAGS="-C target-cpu=native"`): **`1.57×` speedup** (`233.47 → 148.33 ms/f`, `4.28 → 6.74 fps`), with `2,475,210 → 2,766,748 B` (`+11.78%`) and `35.720 → 35.301 dB` (`-0.419 dB` Y-PSNR) using static default probs.

### Performance / R-D (zero CPU overhead, zero drift)
- `vp9rs-core` (`encoder/tile.rs`): retuned over-penalized SAD-domain RD Lagrange multipliers from `35/100` to named constants `SPLIT_LAMBDA_SAD_PCT = 14` (`should_split_block`) and `ME_LAMBDA_SAD_PCT = 6` (`encode_block_wh` ME/mode selection). Measured on `park_joy_1080p50` 100f (`quality`, `--tiles 1`, `q=80/108/136/164`, non-PGO): **`-3.73%` PSNR BD-Rate**, **`-4.81%` SSIM BD-Rate** (`44.54s → 48.27s`, beating `10/10` at `-3.58% / -4.72% / 55.91s` on all 3 axes; zero drift, `36/36` `ffmpeg_encoder`).
- `vp9rs-core` (`me.rs`, `loopfilter.rs`): added safe `portable_simd` `u8x16`/`u16x16` bilinear SAD row helpers (`bilinear_sad_row_{half,diag_half,w1,w2}_simd`) across all 6 interior paths of `refine_subpel_8tap_rd` (bit-identical), refactored shared `filter8_simd_block` helper for `filter_horiz_8_x8`, and added `filter_vert_8_x8_matches_scalar_oracle_all_branches` anti-vacuity oracle test (kept `filter_vert_8_x8` scalar after measuring 8×8 transpose overhead `+0.39s` on `draft`). Measured non-PGO on 4-CPU 100f `park_joy_1080p50` (`taskset -c 0-3`): **`fast` `--tiles 0` `9.87s → 8.96s` (`1.10×`) / `--tiles 1` `7.16s → 6.53s` (`1.10×`)**, **`balanced` `12.25s → 11.70s` / `8.44s → 8.27s`**, **`quality` `11.97s → 11.60s` / `8.47s → 8.42s`**.
- `vp9rs-core` (`encoder/tile.rs`, `tx16.rs`): gated `mv_sb_cache` clearing/lookup on `adaptive_split` (eliminating redundant 2.7 KB clears per superblock in `draft`/`fast`) and added `res_or == 0` early-skip in `compute_sb_lossy_coeffs_16x16_mode_tile_q`. **100% bit-identical.** Measured on 4-CPU 100f `park_joy_1080p50` (`taskset -c 0-3`, `--tiles 0`): **`draft` `5.12s → 4.96s` (`20.2 fps`, `1.05×` vs `5.22s`)**, **`quality` `11.99s → 11.90s` (`8.4 fps`, `1.24×` vs `14.71s`)**, **`balanced` `11.97s` (`8.4 fps`, `1.21×` vs `14.51s`)**.
- `vp9rs-core` (`encoder/transform.rs`, `tx16.rs`): branchless abs/sign + `u32` numerator reciprocal multiply in `quantize_8x8_dct_ex` and `quantize_16x16_dct_ex`. **100% bit-identical.** Measured on 4-CPU 100f `park_joy_1080p50` (`taskset -c 0-3`, `--tiles 0`): **`balanced` `12.06s → 11.83s` (`8.4 fps`, `1.23×` cumulative vs `14.51s`)**, **`quality` `12.13s → 11.99s` (`8.3 fps`, `1.23×` cumulative vs `14.71s`)**, `draft` `5.12s` (`19.5 fps`, `1.02×`), `fast` `9.42s` (`10.6 fps`, `1.01×`).
- `vp9rs-core` (`encoder/tile.rs`): added `adaptive_split`-gated `int_mv_sb_cache` so `pick_mv_for_ref` reuses the integer diamond MV already computed by `should_split_block` (zero clearing overhead on `draft`/`fast`). **100% bit-identical.** Measured on 4-CPU 100f `park_joy_1080p50` (`taskset -c 0-3`, `--tiles 0`): **`balanced` `12.43s → 12.06s` (`8.3 fps`, `1.20×` cumulative vs `14.51s`)**, **`quality` `12.66s → 12.13s` (`8.2 fps`, `1.21×` cumulative vs `14.71s`)**, `fast` `9.42s` (`10.6 fps`, `1.01×`), `draft` `5.13s` (`19.5 fps`, `1.02×`).
- `vp9rs-core` (`tx16.rs`, `tx32.rs`, `encoder/transform.rs`): replaced per-coefficient hardware `idiv` with exact magic reciprocal multiplication in `quantize_16x16_dct_ex`, `quantize_32x32_dct_ex`, and `quantize_4x4_dct_ex` (plus branchless truncating `/ 2` in `tx32.rs`), matching `quantize_8x8_dct_ex`. **100% bit-identical.** Measured on 4-CPU 100f `park_joy_1080p50` (`taskset -c 0-3`, `--tiles 0`): **`balanced` `13.19s → 12.43s` (`8.0 fps`, `1.17×` cumulative vs `14.51s`)**, **`quality` `13.30s → 12.66s` (`7.9 fps`, `1.16×` cumulative vs `14.71s`)**, `fast` `9.37s` (`10.7 fps`), `draft` `5.21s` (`19.2 fps`).
- `vp9rs-core` (`encoder/tile.rs`): switched `should_split_block` from full 8-tap subpel ME (`pick_mv_last_cached`) to integer-only diamond ME (`pick_mv_int_for_split`), keeping full 8-tap subpel refinement for winning leaf blocks. Measured on 4-CPU 100f `park_joy_1080p50` (`taskset -c 0-3`, `--tiles 0`): **`balanced` `14.51s → 13.19s` (`1.10×`, `6.9 → 7.6 fps`, `35.201 dB / 0.92575 SSIM`)**, **`quality` `14.71s → 13.30s` (`1.11×`, `6.8 → 7.5 fps`, `35.201 dB / 0.92632 SSIM`)** (`+0.14 MiB` / `+0.9%` size, `draft`/`fast` untouched).
- `vp9rs-core` (`me.rs`, `encoder/tile.rs`, `loopfilter.rs`): made integer-pel `diamond_search_even_pel_seeded` RD-aware (`SAD + lambda_sad * mv_bits`, tighter `sad_block_limit` early exit using `best_cost - pen`). Fixed chroma vertical loop-filter masking on skipped odd `bs=1` (`8x8` luma / `4x4` chroma) edges when `cur_skip && left_skip` (`edge_128x120` zero drift, `36/36` `ffmpeg_encoder`). Measured on `park_joy_1080p50` 100f (`quality`, `--tiles 1`, `q=80/108/136/164`): **`-0.12%` PSNR BD-Rate**, **`-0.06%` SSIM BD-Rate**, and **`2.4%` faster** (`42.83s → 41.82s`); combined with `--tx-32x32`: **`-0.50%` PSNR / `-0.47%` SSIM BD-Rate** and **`7.0%` faster** (`39.84s`).
- `vp9rs-core` (`tx16.rs`, `tx32.rs`): added RD-aware EOB tail trimming (`EOB_TRIM_NUM = 1`, matching `quantize_8x8_dct_ex`) to `quantize_16x16_dct_ex` and `quantize_32x32_dct_ex`, and aligned `tx32.rs` AC deadzone rounding from `3/8` to `5/16`. Measured on `park_joy_1080p50` 100f (`quality`, `--tiles 1`, `q=80/108/136/164`): **`-3.49%` PSNR BD-Rate** and **`-0.62%` SSIM BD-Rate** (`+1.3%` total encode time, zero drift, `36/36` `ffmpeg_encoder`).
- `vp9rs-core` (`encoder/transform.rs`, `tx16.rs`): tuned AC deadzone rounding from `3/8` (`0.375`) to `5/16` (`0.3125`). Measured on `park_joy_1080p50` 100f (`q=104/116/128`): **`-0.28%` PSNR BD-Rate** and **`-0.39%` SSIM BD-Rate** (while `1/2` regressed `+8.13%/+6.30%` and `1/4` regressed `+0.90%/+0.29%`).

### Fixed
- `vp9rs-core` (`encoder/tile.rs`): **prevent `prev_frame` tail from overwriting `mv_list[1]` in `find_ref_mvs`** — when the different-ref spatial pass filled `mv_list[1]`, it executed `break` without setting `done = true; refmv_count = 2;`, allowing the trailing `prev_frame` block to overwrite `mv_list[1]` (e.g. `li2 mi=64,28`: `(96, 128)` from neighbor `(0, -3)` overwritten by `(-128, -256)`). Combined with resetting `prev_mi_state` after hidden `ALTREF` frames in `ffths-run`, 30-frame `park_joy` altref drift drops to **0/30** (with and without LF) and `park_joy_1080p50` 100f hybrid compound (`--tiles 1 --altref-lag 15 --compound-hybrid`, `q=80/108/136/164`) jumps from `15.4–15.8 dB` to **`31.05–38.63 dB` / `0.8509–0.9539` SSIM** (**`-2.06%` BD-Rate** vs `baseline_altref` for `ZEROMV`-only, **`-4.61%`** with non-`ZEROMV` + `NEAREST`/`NEAR` + joint `mv1`, `ff_err=0 vpx_err=0`).
- `vp9rs-core` (`encoder/mod.rs`, `encoder/tile.rs`): **temporal MV candidates under `error_resilient_mode`** — the `lf_state`/`show_state` inter paths emit `error_resilient_mode = 1`, under which the VP9 decoder forces `use_prev_frame_mvs = 0` (`vp9_decodeframe.c`); the encoder nevertheless fed `prev_frame_state` into `find_ref_mvs`, so its `NEARESTMV`/`NEARMV` candidates diverged from the decoder's whenever a block merged the previous frame's MVs (verified against libvpx decode: `best0 = (0,0)` while the encoder merged `prev_frame_mvs`). Temporal state is now disabled on that path (main pass + both replay passes). Driftcheck (30-frame `park_joy` altref chain, LF on): frames 18/22/26 drift `14497/129886/226461 px → 0`. Also aligned `find_ref_mvs` neighbour scan order for `8X8`/`8X16`/`16X8` with libvpx `mv_ref_blocks` (`vp9_mvref_common.h`) and added the missing `ref_frame[1]` ALTREF-side candidate merge for compound neighbours (`find_mv_refs_idx` else-if branch) — exposed as a `rect_partitions` regression before commit.
- `vp9rs-core` (`encoder/tile.rs`): fixed `find_ref_mvs` `i=0`/`i=1` neighbor offsets for `MV_REF_64X32`, `MV_REF_32X64`, `MV_REF_32X16`, and `MV_REF_16X32` to `(-1, 0), (0, -1)` matching `libvpx-vp9` (verified directly against `libvpx-vp9` on every above column and left row across all 6 rectangular sizes with `INTRA` neighbors; added permanent regression test `rect_mv_ref_intra_neighbors_match_libvpx_all_6_sizes`).
- `vp9rs-core` (`encoder/mod.rs`, `tx16.rs`, `tx32.rs`, `encoder/tile.rs`): fixed `tx_select` + 2-tile encoding (`--tiles 1`) and chroma `delta_q_uv` on `TX_16X16`/`TX_32X32` (added `dc_pred_{16x16,32x32}_tile`, `quantize_{16x16,32x32}_dct_ex`, `compute_sb_lossy_coeffs_{16x16,32x32}_mode_tile_q`, merged `tx_size_map` and `coef_counts_16` across both tile columns, and passed `tx_size_map` to `apply_loop_filter_tx_ex`). Added regression test `lossy_two_tile_tx_select_zero_drift_ffmpeg_and_libvpx` (`36/36` `ffmpeg_encoder` passing).
- `vp9rs-core` (`encoder/tile.rs`): gated `pick_best_intra_mode` and intra ADST tx selection on `!self.is_inter_frame` so intra-fallback blocks inside inter frames consistently use `DC_PRED` (matching the bitstream encoder, which always signals `DC_PRED` for inter-frame intra blocks). Previously, combining `intra_modes = true` with `allow_intra_fallback = true` caused decode corruption (`ff_err=2..4, vpx_err=294`, `~12.8 dB`). Added regression test `lossy_intra_modes_with_subpel_and_aq_zero_drift`.
- `vp9rs-core` (`encoder/mod.rs`): initialized `te2.y_mode_mi` in `replay_tile_column` when `cfg.intra_modes` is enabled so 2-tile replay tracks intra mode contexts accurately.

### Hardening (`blood-rs`)
- `vp9rs-core` (`encoder/tile.rs`, `encoder/mod.rs`, `tests/ffmpeg_encoder.rs`): moved `ffmpeg`/`libvpx-vp9` process-spawning rectangular partition tests out of `src/encoder/mod.rs` into `tests/ffmpeg_encoder.rs` via thread-safe RAII `RectHookGuard` (restoring 100% offline `--lib` unit tests and full CI purity gate compliance), eliminated all `.unwrap()` calls in `encoder/tile.rs` via pattern-matched `comp_y_refs`/`comp_uv_refs`, extracted named constants `COMPOUND_MV1_REFINE_STEPS` and `COMPOUND_MV1_MAX_Q4`, and fixed rustdoc intra-doc link warning under `RUSTDOCFLAGS="-D warnings"`.
- `vp9rs-core` (`encoder/tile.rs`): replaced 6 magic `85` cache slot literals with named constant `MV_SB_CACHE_SLOTS = 1 + 4 + 16 + 64`.
- `vp9rs-core` (`loopfilter.rs`, `tests/props.rs`): added anti-vacuity oracle test `filter_horiz_8_x8_matches_scalar_oracle_all_branches` (covering `skip`, `flat`, `f4_hev`, `f4_smooth` + 500 random 8×8 blocks; verified fail-first against planted `+1` bug) and 2 `proptest` oracle tests (`prop_magic_reciprocal_and_branchless_quant_oracle`, `prop_inter_predict_block_8tap_exact_oracle`). Purity gate clean (zero ambient IO/time/env/rand/process in `crates/vp9rs-core/src`).

## [0.4.1] - 2027-01-01

### Fixed
- `rc.rs` (`8bd7e14`): removed persistent `q_bias *= 0.93` bleed and expanded `q_bias` clamp to `±RC_MAX_Q` (`220`) so `TargetBitrate` CBR/VBR converges across the full working `q` range. On `park_joy_96f.yuv` (`1920x1080`, 48f, 50 fps), CBR overshoot dropped from `+175.5%..+209.6%` to `+35.4%..+50.7%` and VBR from `+266.6%..+311.3%` to `+41.9%..+58.9%`; on the `256x256` 12f test, `cbr_300` dropped `843 → 626 kbps` and `vbr_300` `994 → 737 kbps` (zero CPU overhead, zero drift).
- `rc.rs`: recalibrated `bpp_to_q` cold-start log-bpp anchors to match the measured `vp9rs` curve (`0.05..=1.80 bpp`). Combined with `8bd7e14`, `park_joy_96f.yuv` 48f CBR/VBR error dropped to **`+1.1%..+2.3%`** (`CBR 15/25/40 Mbps`: `15,347` / `25,307` / `40,435 kbps`; `VBR 15/25/40 Mbps`: `15,289` / `25,324` / `40,508 kbps`), and `256x256` 12f `cbr_300`/`vbr_300` hit `378 kbps` (zero CPU overhead, zero drift).

### Performance (bit-identical vs `v0.4.0`, zero unsafe)
Five isolated commits targeting the measured `perf` hotspots on `park_joy_96f.yuv` (`1920x1080`, 24 frames, `q=128`, 1 thread): `draft` `3,052.3 → 2,705.7 ms` (`1.13×`), `fast` `4,829.5 → 4,278.3 ms` (`1.13×`), `balanced` `6,540.2 → 6,048.7 ms` (`1.08×`), and `quality` `9,395.9 → 7,443.3 ms` (`1.26×`), all **byte-for-byte identical** to `v0.4.0` (`88/88` tests passing).
- `me.rs` (`458d387`): size-tiered 2D `convolve8` stack buffer (`23×16` / `39×32` / `71×64`) and single-slice row window in `inter_predict_block`.
- `me.rs` (`374a590`): added `sad_row_chunked` (`as_chunks::<16>()` / `<8>()`) and lazy size-tiered buffer in `refine_subpel_8tap_rd::exact_sad`.
- `encoder/tile.rs` (`c85f753`): added in-bounds integer-pel fast path (eliminating per-pixel `.clamp`), `sad_row_chunked`, and size-tiered `pred` buffer in `eval_mv_sad_e8` (largest single win: `-11.4%` vs `374a590`).
- `encoder/coef_enc.rs` & `coef_probs.rs` (`3091fdc`): sequential `any_nz` fast path and reverse EOB scan in `encode_block_coeffs_8x8_probs_tx` and `count_block_coeffs_8x8_tx`.
- `loopfilter.rs` (`cadcccd`): 64-entry `LoopFilterThresh` stack LUT for `level_mi` in `apply_loop_filter_tx_ex` and removed dead `lvl_at` closure.
- `encoder/tile.rs` (`373d90a`): replaced hardcoded `multi_ref` SAD bias `16`/`32` with `lambda_sad * ref_bits` (`LAST=1`, `GOLDEN/ALTREF=2`); **`-0.0209%` PSNR BD-Rate** on `park_joy_96f.yuv` 36f with zero speed penalty (`multi_ref` path only).

## [0.4.0] - 2026-12-31

Hardening and maintainability release distilled from the `blood-rs` audit. Zero production dependencies remain in `vp9rs-core` (`#![forbid(unsafe_code)]`), with zero runtime performance regression (`keyframe_encode` median `17.16` vs `16.97 kframes/s` baseline).

### Breaking Changes
- `encoder::Yuv420Frame`: fields `width`, `height`, `y`, `u`, `v` are now `pub(crate)` so invalid frames cannot bypass `Yuv420Frame::new` / `from_packed`. Use the new getters `width()`, `height()`, `y()`, `u()`, and `v()`.
- `rc::RateControlMode::TargetBitrate`: `fps_num` and `fps_den` changed from `u32` to `core::num::NonZeroU32`, eliminating the silent fallback to `30.0` fps.
- `backend::PackedCoeffBuffer::to_le_bytes`: now returns `Result<Vec<u8>>` instead of `Vec<u8>`, returning `Vp9Error::PayloadTooLarge` instead of panicking when `words.len() > u32::MAX`.
- `header::ColorSpace::from_u8`: now returns `Result<Self>` (`Err(Vp9Error::InvalidColorConfig)` for values outside `0..=7`) instead of silently mapping unknown values to `ColorSpace::Rgb`.

### Added
- `vp9rs-capi`: added `vp9rs_webm_enc_new_ex(..., out_err: *mut i32)` and typed C error codes `VP9RS_ERR_DIMENSIONS (-4)`, `VP9RS_ERR_UNSUPPORTED (-5)`, and `VP9RS_ERR_PAYLOAD_TOO_LARGE (-6)` mapped exhaustively from `Vp9Error` (keeping `vp9rs_webm_enc_new` as a compatible wrapper).
- `webm::MAX_WEBM_BUFFERED_FRAMES` (`100_000`) guarding `WebmAlphaEncoder::push_rgba` against unbounded frame buffering.
- `vp9rs-core/tests/props.rs`: 13 offline `proptest` invariants (`proptest = "1"` in `[dev-dependencies]` only) covering `bool_coder`, `bitio`, `superframe`, `ivf`, `EntropyStateSnapshot`, `PackedCoeffBuffer`, `webm_alpha_header`, `fwht4x4`/`iwht4x4`, `RateController`, and arbitrary-byte parser safety.
- `.github/workflows/ci.yml`: added purity gate rejecting ambient IO/time/env/rng/net calls in `vp9rs-core/src`, `vp9rs/src`, and `vp9rs-web/src`.

### Changed
- Split monolithic `crates/vp9rs-core/src/encoder.rs` into cohesive submodules under `crates/vp9rs-core/src/encoder/`: `transform.rs`, `coef_enc.rs`, `comp_header.rs`, `tile.rs`, and `mod.rs` (public API preserved via re-exports).
- Moved `ffmpeg`/`ffprobe`/FS integration tests out of `encoder.rs` and `webm.rs` into `tests/ffmpeg_encoder.rs` and `tests/ffmpeg_webm.rs` so `cargo test -p vp9rs-core --lib` runs 100% offline (`20/20` in `~0.05s`).
- Removed all `.expect()` / `.unwrap()` calls from production code in `encoder/` and `webm.rs`.
- Replaced wildcard `_ =>` arms on `RateControlMode` in `rc.rs` with exhaustive `match`.

## [0.3.2] - 2026-12-31

### R-D Efficiency & Performance
Pure safe Rust (`#![forbid(unsafe_code)]`) improvements bringing `park_joy_96f` to **`+1.66%` PSNR BD-Rate** (`+15.77%` SSIM BD-Rate) vs `libvpx-vp9 -cpu-used 8`, and 12-CPU `park_joy_1080p50` 500f throughput to **`29.7 fps` (`balanced --crf 32`, `79.90 MB`)** and **`22.0 fps` (`quality --qindex 116`, `94.36 MB`, `35.41 dB`, `0.9261` SSIM)** with `ff_err=0 vpx_err=0`.
- `me.rs` (`1a74a61`): widened `pred_sad_bilinear` interior fast paths to `as_chunks::<16>()` with exact half-pel `avg_u8` (`vpavgb` + `vpsadbw`) fast paths (`1.13×` total, **bit-identical**).
- `encoder.rs` (`1a00dd6`): static-block early-exit (`zero_sad == 0`) before `refine_subpel_8tap_rd`.
- `me.rs` / `encoder.rs` (`e07bfe0`): added `diamond_search_even_pel_seeded` (SemVer-safe) to seed ME with `nearest_mv_e8` (**`-0.8459%` BD-Rate**, smaller files + higher PSNR at all 4 QPs).
- `encoder.rs` (`07aaa68` + `5703d96`): RD-aware EOB tail trimming in `quantize_8x8_dct` tuned to `EOB_TRIM_NUM = 1` (balances **`+1.66%` PSNR BD-Rate** with **`-4.27%` better SSIM BD-Rate** vs `NUM = 2`).
- `rc.rs`: kept `crf_to_q = crf * 4` unchanged to preserve SemVer and C ABI (`vp9rs_crf_to_q`); added size-matched `--qindex 116` row to `README.md`.

## [0.3.1] - 2026-12-31

### Performance
Pure safe Rust (`#![forbid(unsafe_code)]`) motion estimation and interpolation speedups raising 12-CPU `park_joy_1080p50` 500-frame throughput to **`25.5 fps` (`balanced`, `1.91×`)** and **`20.0 fps` (`quality`, `2.12×`)** with `ff_err=0 vpx_err=0`.
- `me.rs` (`ab77906`): interior fast paths in `pred_sad_bilinear` using overflow-free `u16` arithmetic, `as_chunks::<8>()`, and running row offsets (`1.37×` total single-thread speedup, **bit-identical**).
- `me.rs` (`bc4cbb5`): zero-`win` interior fast paths in `inter_predict_block` across integer `copy_from_slice`, 1D-H, 1D-V, and 2D separable (`u8` temp clip matching `libvpx`) (`1.66×` cumulative single-thread speedup, **bit-identical**).
- `me.rs` (`1357afd`): 4-cardinal + flanking-diagonal diamond search in `refine_subpel_8tap_rd` (`5–6` candidates per ring instead of `8`, **`+0.0021%` BD-Rate**, `-6.0%` to `-10.3%` encode time).

## [0.3.0] - 2026-12-31

Supersedes yanked `0.2.6` (which failed CI on `cargo fmt` and 3 tests) with a minor SemVer bump due to the new public `BlockDecision::is_intra` field.

### Breaking Changes
- `backend.rs`: added `pub is_intra: bool` to `BlockDecision` (carried in packed `flags` bit 5 `0x20`, preserving the 24-byte WGSL layout) to support intra-in-inter decisions across `analyze_frame_cpu` → `encode_frame_from_cache(_owned)`. Downstream crates constructing `BlockDecision { ... }` explicitly (such as `vp9rs-gpu`) must set `is_intra: false`.

### Added
- `encoder.rs`: `LossyConfig::validate(&self) -> Result<()>` validating lossy configuration fields up front.
- `scripts/release_check.sh` & `.github/workflows/release.yml`: 7-step local pre-release gate and hard CI tag gate (`needs: check`) for GitHub Releases and crates.io publishing.

### Fixed
- `backend.rs`: `checked_align_row_pitch` returns `InvalidDimensions` on overflow; `validate_partition_tree` now takes `is_keyframe` and guards `bs_mi == 2` with `!is_keyframe`.
- `encoder.rs`: copied `tx_select`, `intra_modes`, `adaptive_split`, `allow_8x8_split`, and `tx_size_mi`/`skip_mi` into the `te2` fallback path in `encode_inter_frame_lossy_refs_lf`; fixed `single_ref_ctx_p1/p2` to match VP9 spec and enabled `allow_intra_fallback` in `analyze_frame_cpu` / `encode_frame_from_cache_inner`.
- `keyframe.rs` & `encoder.rs`: check `u16::try_from(comp_bytes.len())` before writing `header_size_in_bytes` across all 8 header sites.
- `ci.yml`: added `RUSTDOCFLAGS="-D warnings"` and removed duplicate `tags: ["v*"]` trigger.

## [0.2.6] - 2026-12-30 (yanked)

### R-D Efficiency (Lock #2 & Lock #4)
On Xiph `park_joy_1080p50` (96f anchor, 4-point BD-Rate vs `libvpx-vp9 -cpu-used 8`), cut the BD-Rate gap from `+118.23%` to **`+24.28%`** (`-93.95` percentage points) while matching `libvpx-vp9 -cpu-used 8` speed (`2.1–2.5 fps` vs `1.6–2.6 fps`, `ff_err=0 vpx_err=0` all points). On the full 500-frame `park_joy_1080p50` benchmark (`--crf 32`, GOP 60), `balanced` (`88.63 MB`, `-35.3%` vs `v0.2.3`) and `quality` (`83.75 MB`, `-39.1%` vs `v0.2.3`) now produce smaller files than `libvpx-vp9 -cpu-used 8` (`96.13 MB`) with `+0.55 dB` / `+0.59 dB` higher PSNR vs `v0.2.3`.
- `me.rs`: 1-pel ring in `refine_subpel_8tap_rd` with unified `SAD + λ * mv_bits` cost (replaces hardcoded `7/4` gate).
- `encoder.rs`: `SAD + λ * mv_bits` (`λ = 0.35 * ac_q`) across `ZEROMV`/`NEARESTMV`/`NEARMV`/`NEWMV` + extracted `find_ref_mvs`.
- `encoder.rs`: RD-based inter partition split `64 -> 32 -> 16` + opt-in `LossyConfig::split_8x8` for inter `16 -> 8` (`BLOCK_8X8`).
- `intra.rs` / `encoder.rs`: inter-frame `DC_PRED` intra fallback (`DEFAULT_IF_Y_MODE_DC_PROB = [65, 132, 173, 221]`, exact `single_ref_ctx_p1`/`p2` for `INTRA_FRAME`).
- `encoder.rs`: quadratic `loop_filter_level` curve in `LossyConfig::new` (`((q² * 105 + 32_512) / 65_025).clamp(1, 63)`), `-1.07%` BD-Rate with `+0.15 dB / +0.0014 SSIM` at `q=64`.

### Performance (Lock #3)
- `encoder.rs`: per-superblock `mv_sb_cache` (`[Option<CachedMv>; 85]`, exact `nearest_mv` key) reusing ME results across `should_split_block` → `encode_block` (`1.32×–1.35×` faster, `+0.00%` BD-Rate).
- `me.rs`: inline row-early-exit 2-tap bilinear search inside `refine_subpel_8tap_rd` + 1× exact `EIGHTTAP_REGULAR` SAD for the winning MV (`2.01×–2.10×` faster on `quality`, `1.41×–1.46×` faster on `balanced`, `+0.03%` / `+0.04%` BD-Rate).

### Fixed
- `encoder.rs`: preserve true `skip` in `skip_mi` (for `get_tx_size_context` & `skip_probs`) while masking `r == 0 -> false` in `lf_skip` for loop filtering, and always write `tx_size` on intra-in-inter blocks (`allow_update = !skip || !inter_block`) when `tx_select` is enabled.

## [0.2.5] - 2026-12-30

### Fixed
- `backend.rs`: pre-allocation `block_count` DoS guard in `PackedFrameAnalysis::to_analysis`, `MAX_FRAME_DIMENSION` height check, exact per-`tx_size` coefficient buffer length validation in `FrameAnalysis::validate`, plus regression tests.
- `me.rs`: freeze ring center (`base_y`, `base_x`) in `refine_subpel_8tap` half-pel and quarter-pel loops to prevent greedy random-walk drift (paired with `vp9rs-gpu` `subpel_me.wgsl`).
- `header.rs`: reject 4:2:0 subsampling (`subsampling_x == 1 && subsampling_y == 1`) on profiles 1 and 3.
- `tx16.rs` / `tx32.rs`: add `debug_assert!` checking `CAT_PROBS[6]` coefficient magnitude bound (`<= 16_450`).
- `webm.rs` / `ivf.rs`: `i128` timestamp delta in `mux_webm_vp9_into` and checked sizing/`u32::try_from` in `mux_ivf`.
- Licensing: ship full Apache-2.0 text in root and sub-crates (`vp9rs-core`, `vp9rs`, `vp9rs-capi`, `vp9rs-web`) plus `LICENSE-MIT` in `vp9rs-capi` and `vp9rs-web`.

## [0.2.1] - 2026-12-29

### Added
- Opt-in `LossyConfig::fast_me` (`diamond_search_even_pel_fast`): early-skip diamond search on low `zero_sad`, `max_range <= 16`, steps `[8, 4, 2]`. Defaults to `false` to preserve exact `v0.2.0` output unless opted in.

### Performance
- **Pure safe Rust CPU peak milestone** (`#![forbid(unsafe_code)]`, zero external dependencies, byte-identical output to `v0.2.0` on default config):
  - `encoder.rs`: skip pass-1 coeff coding (`skip_tile_coding` / `coeff_has_nz`, L21) and stack-allocate `inter_predict_block` scratch buffers (L22).
  - `encoder.rs`: integer-MV fast path and zero-residual early exit in `compute_sb_lossy_coeffs_8x8_mode`.
  - `encoder.rs`: vectorize `quantize_8x8_dct` AC loop using exact magic reciprocal (`(1u64 << 32).div_ceil(ac_q_u64)`), removing scalar `idiv` (`-28.0%` total CPU cycles).
  - `me.rs`: add per-row early exit `sad_block_limit` in diamond search.
  - `loopfilter.rs`: batch 8-edge luma masks with `u8::abs_diff` and extract `filter8_line_checked` for luma and chroma edges (eliminating redundant `filter_mask` checks and unnecessary `p3`/`q3` write-backs).
- Verified 1080p preset benchmarks (`ffths-run` work-stealing GOP queue, `RUSTFLAGS="-C target-cpu=native"`, `1920x1080@30fps`, 600 frames, `--crf 32`, `ff_err = 0`, `vpx_err = 0`):
  - `draft` (`--fast --no-lf`, `kf_boost=28`): `3,575 ms` (`167.8 fps`), `5.57 MB`, SSIM `0.9797`, PSNR `35.30 dB`.
  - `fast` (`--fast`, `kf_boost=28`): `4,735 ms` (`126.7 fps`), `5.46 MB`, SSIM `0.9803`, PSNR `35.35 dB`.
  - `balanced` *(default, `kf_boost=28`)*: `5,263 ms` (`114.0 fps`), `5.38 MB`, SSIM `0.9818`, PSNR `35.38 dB`.
  - `quality` (`tx_select + tx_32x32 + intra_modes + kf_boost=48`): `9,812 ms` (`61.1 fps`), `5.29 MB`, SSIM `0.9817`, PSNR `35.40 dB`.
  - `libvpx-vp9 -crf 32 -cpu-used 8 -threads 12`: `7,813 ms` (`76.8 fps`), `3.73 MB`, SSIM `0.9891`, PSNR `38.48 dB`.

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

### Benchmark
See `README.md` for the current public reproducible benchmark using Xiph.org [`park_joy_1080p50.y4m`](https://media.xiph.org/video/derf/y4m/park_joy_1080p50.y4m) (`sha256: fff79a02056bf94ef032394895ffb6354df961e6609693bf98ed77ef00a14886`).

## [0.1.0] - 2026-12-27
- Initial pure-Rust VP9 Profile 0 lossless keyframe/inter encoder, bitstream/header/IVF/superframe parsers, C ABI, and WASM inspector prototype.
