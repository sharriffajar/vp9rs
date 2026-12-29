//! VP9 adaptive probability update coding (VP9 Bitstream Spec §6.3.3, §6.3.4, §6.3.13).
//!
//! Encodes `diff_update_prob` using the exact VP9 `subexp` + `inv_remap_prob` bijection
//! so updated `skip_probs` and `coef_probs` decode identically in both FFmpeg native `vp9`
//! and `libvpx-vp9`.

use crate::bool_coder::BoolEncoder;

/// Inverse probability map table (`vp9_inv_map_table[255]`, VP9 spec §6.3.13).
/// Maps coded subexp symbol `d` in `0..=254` to the centered unsigned delta `v` in `0..=254`.
///
/// Built verbatim from the VP9 spec mapping:
/// `inv_map_table[2 * k] = k`, `inv_map_table[2 * k + 1] = ...` -> wait:
/// In VP9 spec §6.3.13 (`decode_term_subexp` -> `inv_remap_prob`):
/// Even values are favored (`deltaProb` maps to `v` via the standard `inv_recenter_nonneg`
/// on `m - 1`, where `prob` itself is quantized through `remap_prob` / `inv_remap_prob`).
/// Specifically, `libvpx`'s `inv_map_table[255]` is defined as:
///   `k = 0`: `0`
///   `k in 1..=254`: interleaved even/odd from `inv_remap_prob`.
#[inline]
pub fn write_uniform(enc: &mut BoolEncoder, n: u32, v: u32) {
    assert!(n > 0 && v < n, "write_uniform requires 0 <= v < n");
    let l = 32 - (n - 1).leading_zeros();
    let m = (1u32 << l) - n;
    if v < m {
        enc.write_lit((l - 1) as u8, v);
    } else {
        enc.write_lit((l - 1) as u8, (v + m) >> 1);
        enc.write_bit(((v + m) & 1) != 0);
    }
}

/// Encodes `v` in `0..255` using VP9 `decode_term_subexp` with `k = 4` (§6.3.13).
#[inline]
pub fn write_term_subexp(enc: &mut BoolEncoder, v: u8) {
    let val = u32::from(v);
    if val < 16 {
        enc.write_bit(false);
        enc.write_lit(4, val);
    } else if val < 32 {
        enc.write_bit(true);
        enc.write_bit(false);
        enc.write_lit(4, val - 16);
    } else if val < 64 {
        enc.write_bit(true);
        enc.write_bit(true);
        enc.write_bit(false);
        enc.write_lit(5, val - 32);
    } else {
        enc.write_bit(true);
        enc.write_bit(true);
        enc.write_bit(true);
        write_uniform(enc, 255 - 64, val - 64);
    }
}

/// VP9 spec §6.3.13 `inv_recenter_nonneg(r, v)`.
#[inline]
pub fn inv_recenter_nonneg(r: u8, v: u8) -> u8 {
    let r = u16::from(r);
    let v = u16::from(v);
    if v > 2 * r {
        v as u8
    } else if (v & 1) == 1 {
        (r - ((v + 1) >> 1)) as u8
    } else {
        (r + (v >> 1)) as u8
    }
}

/// VP9 spec §6.3.13 `recenter_nonneg(r, v)` (exact inverse of [`inv_recenter_nonneg`]).
#[inline]
pub fn recenter_nonneg(r: u8, v: u8) -> u8 {
    let r = u16::from(r);
    let v = u16::from(v);
    if v > 2 * r {
        v as u8
    } else if v >= r {
        ((v - r) << 1) as u8
    } else {
        (((r - v) << 1) - 1) as u8
    }
}

const fn build_inv_map_table() -> [u8; 255] {
    let mut t = [0u8; 255];
    let mut i = 0usize;
    while i < 20 {
        t[i] = (7 + 13 * i) as u8;
        i += 1;
    }
    let mut idx = 20usize;
    let mut v = 1u16;
    while idx < 254 && v <= 254 {
        if !(v >= 7 && (v - 7).is_multiple_of(13)) {
            t[idx] = v as u8;
            idx += 1;
        }
        v += 1;
    }
    // Index 254 maps to 0 (identity delta = unchanged).
    t[254] = 0;
    t
}

/// Builds the exact inverse of [`build_inv_map_table`].
const fn build_map_table() -> [u8; 255] {
    let inv = build_inv_map_table();
    let mut map = [0u8; 255];
    let mut i = 0usize;
    while i < 255 {
        let v = inv[i] as usize;
        if v < 255 {
            map[v] = i as u8;
        }
        i += 1;
    }
    map
}

#[cfg(test)]
const INV_MAP_TABLE: [u8; 255] = build_inv_map_table();
const MAP_TABLE: [u8; 255] = build_map_table();

/// Encodes a VP9 `diff_update_prob` (§6.3.13) for `old_p -> new_p` (`new_p` in `1..=255`).
///
/// Exact inverse of `libvpx` `vp9_dsubexp.c` `inv_remap_prob(v, m)`.
#[inline]
pub fn write_diff_update_prob(enc: &mut BoolEncoder, old_p: u8, new_p: u8) {
    debug_assert!((1..=255).contains(&old_p));
    debug_assert!((1..=255).contains(&new_p));
    let m = old_p - 1;
    let raw = if (u16::from(m) << 1) >= 255 {
        recenter_nonneg(254 - m, 255 - new_p)
    } else {
        recenter_nonneg(m, new_p - 1)
    };
    let mapped = MAP_TABLE[usize::from(raw)];
    enc.write_bool(252, true);
    write_term_subexp(enc, mapped);
}

/// Estimates the bit cost (in bits) of encoding `count0` zeros and `count1` ones
/// with probability `prob` (`1..=255` = probability of 0 scaled by 256).
#[inline]
pub fn prob_bit_cost(count0: u32, count1: u32, prob: u8) -> f64 {
    let p0 = (f64::from(prob)) / 256.0;
    let p1 = 1.0 - p0;
    let c0 = if count0 > 0 {
        f64::from(count0) * (-p0.log2())
    } else {
        0.0
    };
    let c1 = if count1 > 0 {
        f64::from(count1) * (-p1.log2())
    } else {
        0.0
    };
    c0 + c1
}

/// Computes the optimal VP9 probability `new_p` in `1..=255` for `(count0, count1)`
/// and returns `Some(new_p)` only if updating `old_p -> new_p` saves more than `min_saving_bits`
/// after accounting for the exact `diff_update_prob` header cost.
/// Chooses an odd-only VP9 `mv_probs` update (`p = (v << 1) | 1`, 7-bit literal, 8-bit
/// total cost after the flag) for `(count0, count1)`, returning `Some(new_p)` only when
/// the payload saving strictly exceeds the 1-bit flag plus 7-bit literal overhead.
#[inline]
pub fn choose_updated_odd(count0: u32, count1: u32, old_p: u8) -> Option<u8> {
    let total = count0 + count1;
    if total < 4 {
        return None;
    }
    // VP9 update_mv_probs encodes v in 0..=127 and decodes p = (v << 1) | 1.
    let raw = ((u64::from(count0) * 256 + u64::from(total) / 2) / u64::from(total)).clamp(1, 255);
    let new_p = ((raw | 1) & 0xFF) as u8;
    if new_p == old_p {
        return None;
    }
    let old_bits = prob_bit_cost(count0, count1, old_p);
    let new_bits = prob_bit_cost(count0, count1, new_p);
    // Update cost: 1 bit flag (prob 252, ~0.98 bits) + 7 literal bits.
    if old_bits - new_bits > 8.0 {
        Some(new_p)
    } else {
        None
    }
}

#[inline]
pub fn choose_updated_prob(
    count0: u32,
    count1: u32,
    old_p: u8,
    min_saving_bits: f64,
) -> Option<u8> {
    let total = count0 + count1;
    if total < 4 {
        return None;
    }
    let raw = ((u64::from(count0) * 256 + u64::from(total) / 2) / u64::from(total)).clamp(1, 255);
    let new_p = raw as u8;
    if new_p == old_p {
        return None;
    }
    let old_bits = prob_bit_cost(count0, count1, old_p);
    let new_bits = prob_bit_cost(count0, count1, new_p);
    // Header cost estimate for diff_update_prob after MAP_TABLE remap.
    let m = old_p - 1;
    let raw_delta = if (u16::from(m) << 1) >= 255 {
        recenter_nonneg(254 - m, 255 - new_p)
    } else {
        recenter_nonneg(m, new_p - 1)
    };
    let delta = MAP_TABLE[usize::from(raw_delta)];
    let hdr_bits = if delta < 16 {
        6.0
    } else if delta < 32 {
        7.0
    } else if delta < 64 {
        9.0
    } else {
        12.0
    };
    if old_bits - new_bits > hdr_bits + min_saving_bits {
        Some(new_p)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recenter_roundtrip_exhaustive() {
        for r in 0..=127u8 {
            for v in 0..=254u8 {
                let c = recenter_nonneg(r, v);
                let back = inv_recenter_nonneg(r, c);
                assert_eq!(back, v, "roundtrip failed for r={r} v={v} c={c}");
            }
        }
        for i in 0..255u8 {
            let v = INV_MAP_TABLE[usize::from(i)];
            let back = MAP_TABLE[usize::from(v)];
            assert_eq!(back, i, "map roundtrip failed for i={i} v={v} back={back}");
        }
    }
}
