//! Rate control: constant-quality (`CRF`) mapping and target-bitrate
//! (`CBR` / `VBR`) feedback controllers on top of the lossy `q_idx` range.
//!
//! Pure safe Rust, zero external dependencies. The emitted `q_idx` is always
//! clamped to a bounded working range (`8..=220`) so the controller never
//! selects the extremal quantizers, whose rate behavior is least predictable,
//! and never `0` (lossless).
//!
//! # CRF mapping
//!
//! libvpx exposes `--crf 0..=63` and maps it linearly onto VP9's `0..=255`
//! base quantizer index (`q_idx = crf * 4`, clamped to `1..=255` for lossy).
//! Raw mapping yields `q_idx = 1` at `crf = 0`, `64` at `crf = 16`, `128` at
//! `crf = 32`, and `252` at `crf = 63` with zero floating-point math;
//! [`RateController`] further clamps emitted values to `8..=220`.
//!
//! Keyframes use a fixed `-4` q offset (higher quality intra), matching
//! common practice.
//!
//! # Target bitrate mode
//!
//! `RateControlMode::TargetBitrate` drives a proportional-integral style
//! feedback loop over bits-per-pixel (bpp):
//!
//! 1. The first frame's `q_idx` is derived from a bits-per-pixel heuristic
//!    table anchored on the encoder's measured q/bpp curve.
//! 2. After each frame, [`RateController::update`] compares achieved bytes
//!    against the per-frame target bits and adjusts an internal bias with an
//!    EWMA of the per-frame log-rate error. `Cbr` uses a larger gain (it must
//!    hit the average), `Vbr` uses a smaller gain and tolerates per-frame
//!    drift with content complexity.

#![forbid(unsafe_code)]

/// Rate control mode for the lossy encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateControlMode {
    /// Explicit constant quantizer index (`1..=255`). Clamps `0` to `1` and
    /// applies no keyframe offset.
    FixedQ(u8),
    /// Constant-quality mode, CRF in `0..=63` (lower is higher quality).
    Crf(u8),
    /// Target-bitrate mode with a chosen delivery profile.
    TargetBitrate {
        /// Average target bitrate in kilobits per second.
        bitrate_kbps: u32,
        /// Frame rate numerator (e.g. 30).
        fps_num: core::num::NonZeroU32,
        /// Frame rate denominator (e.g. 1).
        fps_den: core::num::NonZeroU32,
        /// Delivery profile: stricter constant bitrate or smoother VBR.
        mode: BitrateMode,
    },
}

/// Delivery profile for [`RateControlMode::TargetBitrate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitrateMode {
    /// Constant bitrate: tighter feedback gain, q reacts faster to overshoot.
    Cbr,
    /// Variable bitrate: gentler gain, tolerates per-frame drift for better
    /// quality on complex content.
    Vbr,
}

/// Snapshot of controller state after some frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RateControlStats {
    /// Number of frames encoded so far (including keyframes).
    pub frames: u64,
    /// Total payload bytes produced so far.
    pub total_bytes: u64,
    /// Target bits the controller budgeted for those frames (0 in
    /// [`RateControlMode::FixedQ`] / [`RateControlMode::Crf`] modes).
    pub target_bits: u64,
    /// Estimated achieved bitrate in kbps over the frames so far (0 before
    /// any frame or when no frame rate is known).
    pub achieved_kbps: u32,
    /// Last `q_idx` returned by [`RateController::next_q`].
    pub last_q: u8,
}

/// Working bounds for controller-produced `q_idx` in `Crf` and
/// `TargetBitrate` modes. `FixedQ` passes the user value through unchanged.
pub(crate) const RC_MIN_Q: u8 = 8;
pub(crate) const RC_MAX_Q: u8 = 220;
/// Keyframes use a slightly lower (higher quality) `q_idx`.
const KEY_Q_OFFSET: i32 = 4;
#[inline]
fn clamp_q(q: i32) -> u8 {
    q.clamp(i32::from(RC_MIN_Q), i32::from(RC_MAX_Q)) as u8
}

/// Maps CRF `0..=63` to a base `q_idx` in `1..=255` (`crf * 4`, monotonic).
#[must_use]
pub fn crf_to_q(crf: u8) -> u8 {
    (u16::from(crf.min(63)) * 4).clamp(1, 255) as u8
}

#[inline]
fn target_fps(mode: &RateControlMode) -> f64 {
    match *mode {
        RateControlMode::TargetBitrate {
            fps_num, fps_den, ..
        } => f64::from(fps_num.get()) / f64::from(fps_den.get()),
        RateControlMode::FixedQ(_) | RateControlMode::Crf(_) => 30.0,
    }
}

#[inline]
fn bitrate_kbps(mode: &RateControlMode) -> u32 {
    match *mode {
        RateControlMode::TargetBitrate { bitrate_kbps, .. } => bitrate_kbps.max(1),
        RateControlMode::FixedQ(_) | RateControlMode::Crf(_) => 0,
    }
}

/// Rough bpp -> q_idx heuristic anchored on the encoder's measured q/bpp curve
/// (`park_joy` 1080p50: 0.145 bpp ~ q 180, 0.24 bpp ~ q 162, 0.39 bpp ~ q 140;
/// see also `rate_controller_bitrate_convergence_zero_drift` in `tests/ffmpeg_encoder.rs`).
fn bpp_to_q(bpp: f64) -> i32 {
    // Monotonic piecewise-linear anchors in log(bpp).
    let anchors: [(f64, f64); 6] = [
        (0.05_f64.ln(), 210.0),
        (0.145_f64.ln(), 180.0),
        (0.24_f64.ln(), 162.0),
        (0.39_f64.ln(), 140.0),
        (0.80_f64.ln(), 96.0),
        (1.80_f64.ln(), 48.0),
    ];
    let l = bpp.max(1e-6).ln();
    if l <= anchors[0].0 {
        return 255;
    }
    if l >= anchors[anchors.len() - 1].0 {
        return 1;
    }
    for w in anchors.windows(2) {
        let (x0, y0) = w[0];
        let (x1, y1) = w[1];
        if l <= x1 {
            let t = (l - x0) / (x1 - x0);
            return (y0 + t * (y1 - y0)).round() as i32;
        }
    }
    128
}

/// Stateless per-frame base q (no keyframe offset, no feedback bias).
fn base_q(mode: &RateControlMode, width: u32, height: u32) -> i32 {
    match *mode {
        RateControlMode::FixedQ(q) => i32::from(q.clamp(1, 255)),
        RateControlMode::Crf(crf) => i32::from(crf_to_q(crf)),
        RateControlMode::TargetBitrate {
            bitrate_kbps,
            fps_num,
            fps_den,
            ..
        } => {
            let pixels = f64::from(width.max(1)) * f64::from(height.max(1));
            let fps = target_fps(&RateControlMode::TargetBitrate {
                bitrate_kbps,
                fps_num,
                fps_den,
                mode: BitrateMode::Vbr,
            });
            let bpp = (f64::from(bitrate_kbps.max(1)) * 1000.0) / (pixels * fps.max(1e-6));
            bpp_to_q(bpp)
        }
    }
}

/// Stateful rate controller producing per-frame `q_idx` values and adapting
/// to achieved bitrate in [`RateControlMode::TargetBitrate`] mode.
#[derive(Debug, Clone)]
pub struct RateController {
    mode: RateControlMode,
    /// Additive bias on top of the bpp-derived q, in q units. Positive means
    /// coarser (fewer bits).
    q_bias: f64,
    /// EWMA of the per-frame log-rate ratio (ln(achieved/target)).
    rate_ewma: f64,
    frames: u64,
    total_bytes: u64,
    target_bits: u64,
    /// Interior-mutable so `next_q(&self)` can record the last selection.
    last_q: core::cell::Cell<u8>,
}

impl RateController {
    /// Creates a controller for `mode`.
    #[must_use]
    pub fn new(mode: RateControlMode) -> Self {
        Self {
            mode,
            q_bias: 0.0,
            rate_ewma: 0.0,
            frames: 0,
            total_bytes: 0,
            target_bits: 0,
            last_q: core::cell::Cell::new(0),
        }
    }

    /// Per-frame target bits in bitrate mode (0 otherwise).
    fn per_frame_target_bits(&self) -> u64 {
        match self.mode {
            RateControlMode::TargetBitrate { .. } => {
                let fps = target_fps(&self.mode);
                ((f64::from(bitrate_kbps(&self.mode)) * 1000.0) / fps.max(1e-6)).max(1.0) as u64
            }
            RateControlMode::FixedQ(_) | RateControlMode::Crf(_) => 0,
        }
    }

    /// Returns the `q_idx` to use for the next frame, bounded to
    /// `RC_MIN_Q..=RC_MAX_Q` (keyframes biased slightly lower). In
    /// `TargetBitrate` mode the first frame uses the bpp heuristic; later
    /// frames fold in the feedback EWMA and bias.
    #[must_use]
    pub fn next_q(&self, is_key: bool, width: u32, height: u32) -> u8 {
        let raw = match self.mode {
            // Explicit value passes through without keyframe offset, clamped to 1..=255.
            RateControlMode::FixedQ(q) => q.clamp(1, 255),
            _ => {
                let mut q = base_q(&self.mode, width, height);
                if matches!(self.mode, RateControlMode::TargetBitrate { .. }) && self.frames > 0 {
                    // Positive rate error (too many bits) means coarser q.
                    q = (q as f64 + self.q_bias + 12.0 * self.rate_ewma).round() as i32;
                }
                let q = clamp_q(q);
                if is_key {
                    clamp_q(i32::from(q) - KEY_Q_OFFSET)
                } else {
                    q
                }
            }
        };
        self.last_q.set(raw);
        raw
    }

    /// Feeds back the size of an encoded frame and advances the loop.
    /// Keyframes are accounted for in cumulative stats/target bits, but their
    /// byte spikes do not perturb the inter-frame EWMA or `q_bias`.
    pub fn update(&mut self, is_key: bool, frame_bytes: usize) {
        self.frames += 1;
        self.total_bytes = self.total_bytes.saturating_add(frame_bytes as u64);
        let target_bits = self.per_frame_target_bits();
        if target_bits > 0 {
            self.target_bits = self.target_bits.saturating_add(target_bits);
            if is_key {
                return;
            }
            let (gain, cap): (f64, f64) = match self.mode {
                RateControlMode::TargetBitrate {
                    mode: BitrateMode::Cbr,
                    ..
                } => (0.55, f64::from(RC_MAX_Q)),
                RateControlMode::TargetBitrate {
                    mode: BitrateMode::Vbr,
                    ..
                }
                | RateControlMode::FixedQ(_)
                | RateControlMode::Crf(_) => (0.35, f64::from(RC_MAX_Q)),
            };
            let err = (frame_bytes as f64 * 8.0 / target_bits as f64)
                .ln()
                .clamp(-1.5, 1.5);
            // True PI-style feedback: EWMA tracks recent log-rate error (proportional),
            // while `q_bias` integrates sustained error across the full RC_MIN_Q..=RC_MAX_Q
            // range without bleeding away during persistent overshoot/undershoot.
            self.rate_ewma = 0.6 * self.rate_ewma + 0.4 * err;
            let kick = gain * err * 60.0;
            self.q_bias = (self.q_bias + kick).clamp(-cap, cap);
        }
    }

    /// Current cumulative statistics.
    #[must_use]
    pub fn stats(&self) -> RateControlStats {
        let achieved_kbps = if self.frames > 0 && self.target_bits > 0 {
            let fps = target_fps(&self.mode);
            let bits = self.total_bytes as f64 * 8.0;
            let secs = self.frames as f64 / fps.max(1e-6);
            (bits / secs.max(1e-9) / 1000.0).round() as u32
        } else {
            0
        };
        RateControlStats {
            frames: self.frames,
            total_bytes: self.total_bytes,
            target_bits: self.target_bits,
            achieved_kbps,
            last_q: self.last_q.get(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crf_mapping_monotonic_and_bounded() {
        let mut prev = 0u8;
        for crf in 0..=63u8 {
            let q = crf_to_q(crf);
            assert!((1..=255).contains(&q), "crf {crf} -> q {q} out of bounds");
            assert!(
                q >= prev,
                "crf mapping not monotonic at {crf}: {q} < {prev}"
            );
            prev = q;
        }
        // Keyframe q must never exceed inter q, in every mode.
        for mode in [
            RateControlMode::Crf(0),
            RateControlMode::Crf(40),
            RateControlMode::Crf(63),
            RateControlMode::TargetBitrate {
                bitrate_kbps: 800,
                fps_num: core::num::NonZeroU32::new(30).unwrap(),
                fps_den: core::num::NonZeroU32::new(1).unwrap(),
                mode: BitrateMode::Cbr,
            },
            RateControlMode::TargetBitrate {
                bitrate_kbps: 800,
                fps_num: core::num::NonZeroU32::new(30).unwrap(),
                fps_den: core::num::NonZeroU32::new(1).unwrap(),
                mode: BitrateMode::Vbr,
            },
        ] {
            let rc = RateController::new(mode);
            let kq = rc.next_q(true, 256, 256);
            let iq = rc.next_q(false, 256, 256);
            assert!(kq <= iq, "key q {kq} > inter q {iq} for {mode:?}");
            assert!((RC_MIN_Q..=RC_MAX_Q).contains(&iq));
        }
        // FixedQ passthrough preserves the historic behavior exactly.
        let rc = RateController::new(RateControlMode::FixedQ(255));
        assert_eq!(rc.next_q(false, 64, 64), 255);
        let rc = RateController::new(RateControlMode::FixedQ(1));
        assert_eq!(rc.next_q(false, 64, 64), 1);
        let rc = RateController::new(RateControlMode::FixedQ(96));
        assert_eq!(rc.next_q(false, 64, 64), 96);
        // Monotone: higher CRF never lowers q for the controller either
        // (use CRFs below the ~47 saturation point of the mapping).
        let q10 = RateController::new(RateControlMode::Crf(10)).next_q(false, 256, 256);
        let q20 = RateController::new(RateControlMode::Crf(20)).next_q(false, 256, 256);
        assert!(q20 > q10);
        // Saturation point: crf 55+ clamps to RC_MAX_Q (220).
        assert_eq!(crf_to_q(16), 64);
        assert_eq!(crf_to_q(32), 128);
        assert_eq!(crf_to_q(63), 252);
        assert_eq!(
            RateController::new(RateControlMode::Crf(63)).next_q(false, 256, 256),
            RC_MAX_Q
        );
    }

    #[test]
    fn stats_track_frames_and_bytes() {
        let mut rc = RateController::new(RateControlMode::Crf(30));
        let q1 = rc.next_q(true, 256, 256);
        rc.update(true, 1000);
        let q2 = rc.next_q(false, 256, 256);
        rc.update(false, 500);
        let st = rc.stats();
        assert_eq!(st.frames, 2);
        assert_eq!(st.total_bytes, 1500);
        assert_eq!(st.target_bits, 0);
        assert_eq!(st.achieved_kbps, 0);
        assert_eq!(st.last_q, q2);
        // Keyframe is 4 q lower; inter frames are all identical (stateless).
        assert_eq!(i32::from(q2) - i32::from(q1), KEY_Q_OFFSET);
    }

    #[test]
    fn sub_1fps_and_keyframe_spike_do_not_skew_rc() {
        let mode = RateControlMode::TargetBitrate {
            bitrate_kbps: 100,
            fps_num: core::num::NonZeroU32::new(1).unwrap(),
            fps_den: core::num::NonZeroU32::new(2).unwrap(), // 0.5 fps -> 200,000 target bits/frame
            mode: BitrateMode::Cbr,
        };
        let mut rc = RateController::new(mode);
        let _ = rc.next_q(true, 320, 240);
        rc.update(true, 200_000); // huge keyframe spike
        let st = rc.stats();
        assert_eq!(st.target_bits, 200_000);
        assert_eq!(rc.rate_ewma, 0.0);
        assert_eq!(rc.q_bias, 0.0);
    }
}
