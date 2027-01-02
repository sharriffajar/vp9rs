//! Bit-exact VP9 32x32 forward and inverse integer DCT (VP9 Bitstream Spec §8.7.2).
//!
//! Pure safe Rust implementation matching `webmproject/libvpx` (BSD-3-Clause)
//! `vpx_fdct32x32_c` and `vpx_idct32x32_1024_add_c` bit-for-bit with zero drift.

use crate::bool_coder::BoolEncoder;
use crate::tables::{
    AC_QLOOKUP, CAT_PROBS, COEF_BAND_32X32, DC_QLOOKUP, DEFAULT_COEF_PROBS_32X32, PARETO8_FULL,
    PT_ENERGY_CLASS, SCAN_32X32,
};

const COSPI_1_64: i32 = 16364;
const COSPI_2_64: i32 = 16305;
const COSPI_3_64: i32 = 16207;
const COSPI_4_64: i32 = 16069;
const COSPI_5_64: i32 = 15893;
const COSPI_6_64: i32 = 15679;
const COSPI_7_64: i32 = 15426;
const COSPI_8_64: i32 = 15137;
const COSPI_9_64: i32 = 14811;
const COSPI_10_64: i32 = 14449;
const COSPI_11_64: i32 = 14053;
const COSPI_12_64: i32 = 13623;
const COSPI_13_64: i32 = 13160;
const COSPI_14_64: i32 = 12665;
const COSPI_15_64: i32 = 12140;
const COSPI_16_64: i32 = 11585;
const COSPI_17_64: i32 = 11003;
const COSPI_18_64: i32 = 10394;
const COSPI_19_64: i32 = 9760;
const COSPI_20_64: i32 = 9102;
const COSPI_21_64: i32 = 8423;
const COSPI_22_64: i32 = 7723;
const COSPI_23_64: i32 = 7005;
const COSPI_24_64: i32 = 6270;
const COSPI_25_64: i32 = 5520;
const COSPI_26_64: i32 = 4756;
const COSPI_27_64: i32 = 3981;
const COSPI_28_64: i32 = 3196;
const COSPI_29_64: i32 = 2404;
const COSPI_30_64: i32 = 1606;
const COSPI_31_64: i32 = 804;

#[inline]
fn dct_round_shift(x: i32) -> i32 {
    (x + (1 << 13)) >> 14
}

#[inline]
fn dct_round_shift_64(x: i64) -> i32 {
    ((x + (1i64 << 13)) >> 14) as i32
}

#[inline]
fn wraplow(x: i32) -> i32 {
    i32::from(x as i16)
}

/// Exact `vpx_fdct32(..., round = 0)` 1D butterfly (stages 1..=8, bit-reversed output).
#[inline]
fn fdct32_1d(input: [i32; 32]) -> [i32; 32] {
    let mut step = [0i32; 32];
    let mut output = [0i32; 32];

    // Stage 1
    for i in 0..16 {
        step[i] = input[i] + input[31 - i];
        step[16 + i] = -input[16 + i] + input[15 - i];
    }

    // Stage 2
    for i in 0..8 {
        output[i] = step[i] + step[15 - i];
        output[8 + i] = -step[8 + i] + step[7 - i];
    }
    output[16] = step[16];
    output[17] = step[17];
    output[18] = step[18];
    output[19] = step[19];
    output[20] = dct_round_shift_64(i64::from(-step[20] + step[27]) * i64::from(COSPI_16_64));
    output[21] = dct_round_shift_64(i64::from(-step[21] + step[26]) * i64::from(COSPI_16_64));
    output[22] = dct_round_shift_64(i64::from(-step[22] + step[25]) * i64::from(COSPI_16_64));
    output[23] = dct_round_shift_64(i64::from(-step[23] + step[24]) * i64::from(COSPI_16_64));
    output[24] = dct_round_shift_64(i64::from(step[24] + step[23]) * i64::from(COSPI_16_64));
    output[25] = dct_round_shift_64(i64::from(step[25] + step[22]) * i64::from(COSPI_16_64));
    output[26] = dct_round_shift_64(i64::from(step[26] + step[21]) * i64::from(COSPI_16_64));
    output[27] = dct_round_shift_64(i64::from(step[27] + step[20]) * i64::from(COSPI_16_64));
    output[28] = step[28];
    output[29] = step[29];
    output[30] = step[30];
    output[31] = step[31];

    // Stage 3
    step[0] = output[0] + output[7];
    step[1] = output[1] + output[6];
    step[2] = output[2] + output[5];
    step[3] = output[3] + output[4];
    step[4] = -output[4] + output[3];
    step[5] = -output[5] + output[2];
    step[6] = -output[6] + output[1];
    step[7] = -output[7] + output[0];
    step[8] = output[8];
    step[9] = output[9];
    step[10] = dct_round_shift_64(i64::from(-output[10] + output[13]) * i64::from(COSPI_16_64));
    step[11] = dct_round_shift_64(i64::from(-output[11] + output[12]) * i64::from(COSPI_16_64));
    step[12] = dct_round_shift_64(i64::from(output[12] + output[11]) * i64::from(COSPI_16_64));
    step[13] = dct_round_shift_64(i64::from(output[13] + output[10]) * i64::from(COSPI_16_64));
    step[14] = output[14];
    step[15] = output[15];

    step[16] = output[16] + output[23];
    step[17] = output[17] + output[22];
    step[18] = output[18] + output[21];
    step[19] = output[19] + output[20];
    step[20] = -output[20] + output[19];
    step[21] = -output[21] + output[18];
    step[22] = -output[22] + output[17];
    step[23] = -output[23] + output[16];
    step[24] = -output[24] + output[31];
    step[25] = -output[25] + output[30];
    step[26] = -output[26] + output[29];
    step[27] = -output[27] + output[28];
    step[28] = output[28] + output[27];
    step[29] = output[29] + output[26];
    step[30] = output[30] + output[25];
    step[31] = output[31] + output[24];

    // Stage 4
    output[0] = step[0] + step[3];
    output[1] = step[1] + step[2];
    output[2] = -step[2] + step[1];
    output[3] = -step[3] + step[0];
    output[4] = step[4];
    output[5] = dct_round_shift_64(i64::from(-step[5] + step[6]) * i64::from(COSPI_16_64));
    output[6] = dct_round_shift_64(i64::from(step[6] + step[5]) * i64::from(COSPI_16_64));
    output[7] = step[7];
    output[8] = step[8] + step[11];
    output[9] = step[9] + step[10];
    output[10] = -step[10] + step[9];
    output[11] = -step[11] + step[8];
    output[12] = -step[12] + step[15];
    output[13] = -step[13] + step[14];
    output[14] = step[14] + step[13];
    output[15] = step[15] + step[12];

    output[16] = step[16];
    output[17] = step[17];
    output[18] = dct_round_shift_64(
        i64::from(step[18]) * i64::from(-COSPI_8_64) + i64::from(step[29]) * i64::from(COSPI_24_64),
    );
    output[19] = dct_round_shift_64(
        i64::from(step[19]) * i64::from(-COSPI_8_64) + i64::from(step[28]) * i64::from(COSPI_24_64),
    );
    output[20] = dct_round_shift_64(
        i64::from(step[20]) * i64::from(-COSPI_24_64)
            + i64::from(step[27]) * i64::from(-COSPI_8_64),
    );
    output[21] = dct_round_shift_64(
        i64::from(step[21]) * i64::from(-COSPI_24_64)
            + i64::from(step[26]) * i64::from(-COSPI_8_64),
    );
    output[22] = step[22];
    output[23] = step[23];
    output[24] = step[24];
    output[25] = step[25];
    output[26] = dct_round_shift_64(
        i64::from(step[26]) * i64::from(COSPI_24_64) + i64::from(step[21]) * i64::from(-COSPI_8_64),
    );
    output[27] = dct_round_shift_64(
        i64::from(step[27]) * i64::from(COSPI_24_64) + i64::from(step[20]) * i64::from(-COSPI_8_64),
    );
    output[28] = dct_round_shift_64(
        i64::from(step[28]) * i64::from(COSPI_8_64) + i64::from(step[19]) * i64::from(COSPI_24_64),
    );
    output[29] = dct_round_shift_64(
        i64::from(step[29]) * i64::from(COSPI_8_64) + i64::from(step[18]) * i64::from(COSPI_24_64),
    );
    output[30] = step[30];
    output[31] = step[31];

    // Stage 5
    step[0] = dct_round_shift_64(i64::from(output[0] + output[1]) * i64::from(COSPI_16_64));
    step[1] = dct_round_shift_64(i64::from(-output[1] + output[0]) * i64::from(COSPI_16_64));
    step[2] = dct_round_shift_64(
        i64::from(output[2]) * i64::from(COSPI_24_64)
            + i64::from(output[3]) * i64::from(COSPI_8_64),
    );
    step[3] = dct_round_shift_64(
        i64::from(output[3]) * i64::from(COSPI_24_64)
            - i64::from(output[2]) * i64::from(COSPI_8_64),
    );
    step[4] = output[4] + output[5];
    step[5] = -output[5] + output[4];
    step[6] = -output[6] + output[7];
    step[7] = output[7] + output[6];
    step[8] = output[8];
    step[9] = dct_round_shift_64(
        i64::from(output[9]) * i64::from(-COSPI_8_64)
            + i64::from(output[14]) * i64::from(COSPI_24_64),
    );
    step[10] = dct_round_shift_64(
        i64::from(output[10]) * i64::from(-COSPI_24_64)
            + i64::from(output[13]) * i64::from(-COSPI_8_64),
    );
    step[11] = output[11];
    step[12] = output[12];
    step[13] = dct_round_shift_64(
        i64::from(output[13]) * i64::from(COSPI_24_64)
            + i64::from(output[10]) * i64::from(-COSPI_8_64),
    );
    step[14] = dct_round_shift_64(
        i64::from(output[14]) * i64::from(COSPI_8_64)
            + i64::from(output[9]) * i64::from(COSPI_24_64),
    );
    step[15] = output[15];

    step[16] = output[16] + output[19];
    step[17] = output[17] + output[18];
    step[18] = -output[18] + output[17];
    step[19] = -output[19] + output[16];
    step[20] = -output[20] + output[23];
    step[21] = -output[21] + output[22];
    step[22] = output[22] + output[21];
    step[23] = output[23] + output[20];
    step[24] = output[24] + output[27];
    step[25] = output[25] + output[26];
    step[26] = -output[26] + output[25];
    step[27] = -output[27] + output[24];
    step[28] = -output[28] + output[31];
    step[29] = -output[29] + output[30];
    step[30] = output[30] + output[29];
    step[31] = output[31] + output[28];

    // Stage 6
    output[0] = step[0];
    output[1] = step[1];
    output[2] = step[2];
    output[3] = step[3];
    output[4] = dct_round_shift_64(
        i64::from(step[4]) * i64::from(COSPI_28_64) + i64::from(step[7]) * i64::from(COSPI_4_64),
    );
    output[5] = dct_round_shift_64(
        i64::from(step[5]) * i64::from(COSPI_12_64) + i64::from(step[6]) * i64::from(COSPI_20_64),
    );
    output[6] = dct_round_shift_64(
        i64::from(step[6]) * i64::from(COSPI_12_64) + i64::from(step[5]) * i64::from(-COSPI_20_64),
    );
    output[7] = dct_round_shift_64(
        i64::from(step[7]) * i64::from(COSPI_28_64) + i64::from(step[4]) * i64::from(-COSPI_4_64),
    );
    output[8] = step[8] + step[9];
    output[9] = -step[9] + step[8];
    output[10] = -step[10] + step[11];
    output[11] = step[11] + step[10];
    output[12] = step[12] + step[13];
    output[13] = -step[13] + step[12];
    output[14] = -step[14] + step[15];
    output[15] = step[15] + step[14];

    output[16] = step[16];
    output[17] = dct_round_shift_64(
        i64::from(step[17]) * i64::from(-COSPI_4_64) + i64::from(step[30]) * i64::from(COSPI_28_64),
    );
    output[18] = dct_round_shift_64(
        i64::from(step[18]) * i64::from(-COSPI_28_64)
            + i64::from(step[29]) * i64::from(-COSPI_4_64),
    );
    output[19] = step[19];
    output[20] = step[20];
    output[21] = dct_round_shift_64(
        i64::from(step[21]) * i64::from(-COSPI_20_64)
            + i64::from(step[26]) * i64::from(COSPI_12_64),
    );
    output[22] = dct_round_shift_64(
        i64::from(step[22]) * i64::from(-COSPI_12_64)
            + i64::from(step[25]) * i64::from(-COSPI_20_64),
    );
    output[23] = step[23];
    output[24] = step[24];
    output[25] = dct_round_shift_64(
        i64::from(step[25]) * i64::from(COSPI_12_64)
            + i64::from(step[22]) * i64::from(-COSPI_20_64),
    );
    output[26] = dct_round_shift_64(
        i64::from(step[26]) * i64::from(COSPI_20_64) + i64::from(step[21]) * i64::from(COSPI_12_64),
    );
    output[27] = step[27];
    output[28] = step[28];
    output[29] = dct_round_shift_64(
        i64::from(step[29]) * i64::from(COSPI_28_64) + i64::from(step[18]) * i64::from(-COSPI_4_64),
    );
    output[30] = dct_round_shift_64(
        i64::from(step[30]) * i64::from(COSPI_4_64) + i64::from(step[17]) * i64::from(COSPI_28_64),
    );
    output[31] = step[31];

    // Stage 7
    step[0] = output[0];
    step[1] = output[1];
    step[2] = output[2];
    step[3] = output[3];
    step[4] = output[4];
    step[5] = output[5];
    step[6] = output[6];
    step[7] = output[7];
    step[8] = dct_round_shift_64(
        i64::from(output[8]) * i64::from(COSPI_30_64)
            + i64::from(output[15]) * i64::from(COSPI_2_64),
    );
    step[9] = dct_round_shift_64(
        i64::from(output[9]) * i64::from(COSPI_14_64)
            + i64::from(output[14]) * i64::from(COSPI_18_64),
    );
    step[10] = dct_round_shift_64(
        i64::from(output[10]) * i64::from(COSPI_22_64)
            + i64::from(output[13]) * i64::from(COSPI_10_64),
    );
    step[11] = dct_round_shift_64(
        i64::from(output[11]) * i64::from(COSPI_6_64)
            + i64::from(output[12]) * i64::from(COSPI_26_64),
    );
    step[12] = dct_round_shift_64(
        i64::from(output[12]) * i64::from(COSPI_6_64)
            + i64::from(output[11]) * i64::from(-COSPI_26_64),
    );
    step[13] = dct_round_shift_64(
        i64::from(output[13]) * i64::from(COSPI_22_64)
            + i64::from(output[10]) * i64::from(-COSPI_10_64),
    );
    step[14] = dct_round_shift_64(
        i64::from(output[14]) * i64::from(COSPI_14_64)
            + i64::from(output[9]) * i64::from(-COSPI_18_64),
    );
    step[15] = dct_round_shift_64(
        i64::from(output[15]) * i64::from(COSPI_30_64)
            + i64::from(output[8]) * i64::from(-COSPI_2_64),
    );

    step[16] = output[16] + output[17];
    step[17] = -output[17] + output[16];
    step[18] = -output[18] + output[19];
    step[19] = output[19] + output[18];
    step[20] = output[20] + output[21];
    step[21] = -output[21] + output[20];
    step[22] = -output[22] + output[23];
    step[23] = output[23] + output[22];
    step[24] = output[24] + output[25];
    step[25] = -output[25] + output[24];
    step[26] = -output[26] + output[27];
    step[27] = output[27] + output[26];
    step[28] = output[28] + output[29];
    step[29] = -output[29] + output[28];
    step[30] = -output[30] + output[31];
    step[31] = output[31] + output[30];

    // Final stage (bit-reversed output indices)
    output[0] = step[0];
    output[16] = step[1];
    output[8] = step[2];
    output[24] = step[3];
    output[4] = step[4];
    output[20] = step[5];
    output[12] = step[6];
    output[28] = step[7];
    output[2] = step[8];
    output[18] = step[9];
    output[10] = step[10];
    output[26] = step[11];
    output[6] = step[12];
    output[22] = step[13];
    output[14] = step[14];
    output[30] = step[15];

    output[1] = dct_round_shift_64(
        i64::from(step[16]) * i64::from(COSPI_31_64) + i64::from(step[31]) * i64::from(COSPI_1_64),
    );
    output[17] = dct_round_shift_64(
        i64::from(step[17]) * i64::from(COSPI_15_64) + i64::from(step[30]) * i64::from(COSPI_17_64),
    );
    output[9] = dct_round_shift_64(
        i64::from(step[18]) * i64::from(COSPI_23_64) + i64::from(step[29]) * i64::from(COSPI_9_64),
    );
    output[25] = dct_round_shift_64(
        i64::from(step[19]) * i64::from(COSPI_7_64) + i64::from(step[28]) * i64::from(COSPI_25_64),
    );
    output[5] = dct_round_shift_64(
        i64::from(step[20]) * i64::from(COSPI_27_64) + i64::from(step[27]) * i64::from(COSPI_5_64),
    );
    output[21] = dct_round_shift_64(
        i64::from(step[21]) * i64::from(COSPI_11_64) + i64::from(step[26]) * i64::from(COSPI_21_64),
    );
    output[13] = dct_round_shift_64(
        i64::from(step[22]) * i64::from(COSPI_19_64) + i64::from(step[25]) * i64::from(COSPI_13_64),
    );
    output[29] = dct_round_shift_64(
        i64::from(step[23]) * i64::from(COSPI_3_64) + i64::from(step[24]) * i64::from(COSPI_29_64),
    );
    output[3] = dct_round_shift_64(
        i64::from(step[24]) * i64::from(COSPI_3_64) + i64::from(step[23]) * i64::from(-COSPI_29_64),
    );
    output[19] = dct_round_shift_64(
        i64::from(step[25]) * i64::from(COSPI_19_64)
            + i64::from(step[22]) * i64::from(-COSPI_13_64),
    );
    output[11] = dct_round_shift_64(
        i64::from(step[26]) * i64::from(COSPI_11_64)
            + i64::from(step[21]) * i64::from(-COSPI_21_64),
    );
    output[27] = dct_round_shift_64(
        i64::from(step[27]) * i64::from(COSPI_27_64) + i64::from(step[20]) * i64::from(-COSPI_5_64),
    );
    output[7] = dct_round_shift_64(
        i64::from(step[28]) * i64::from(COSPI_7_64) + i64::from(step[19]) * i64::from(-COSPI_25_64),
    );
    output[23] = dct_round_shift_64(
        i64::from(step[29]) * i64::from(COSPI_23_64) + i64::from(step[18]) * i64::from(-COSPI_9_64),
    );
    output[15] = dct_round_shift_64(
        i64::from(step[30]) * i64::from(COSPI_15_64)
            + i64::from(step[17]) * i64::from(-COSPI_17_64),
    );
    output[31] = dct_round_shift_64(
        i64::from(step[31]) * i64::from(COSPI_31_64) + i64::from(step[16]) * i64::from(-COSPI_1_64),
    );

    output
}

/// Bit-exact VP9 32x32 forward integer DCT (`vpx_fdct32x32_c`).
pub fn fdct32x32(input: &[i16; 1024]) -> [i32; 1024] {
    let mut inter = [0i32; 1024];
    let mut out = [0i32; 1024];

    // Columns
    for c in 0..32 {
        let col: [i32; 32] = core::array::from_fn(|r| i32::from(input[r * 32 + c]) * 4);
        let t = fdct32_1d(col);
        for r in 0..32 {
            let v = t[r];
            inter[r * 32 + c] = (v + 1 + i32::from(v > 0)) >> 2;
        }
    }

    // Rows
    for r in 0..32 {
        let base = r * 32;
        let row: [i32; 32] = core::array::from_fn(|c| inter[base + c]);
        let t = fdct32_1d(row);
        for c in 0..32 {
            let v = t[c];
            out[base + c] = (v + 1 + i32::from(v < 0)) >> 2;
        }
    }

    out
}

/// Bit-exact VP9 1D 32-point inverse DCT (`idct32_c`, VP9 spec §8.7.2).
#[inline]
fn idct32(input: [i32; 32]) -> [i32; 32] {
    let inp: [i32; 32] = core::array::from_fn(|i| wraplow(input[i]));
    let mut step1 = [0i32; 32];
    let mut step2 = [0i32; 32];
    let mut output = [0i32; 32];

    // Stage 1
    step1[0] = inp[0];
    step1[1] = inp[16];
    step1[2] = inp[8];
    step1[3] = inp[24];
    step1[4] = inp[4];
    step1[5] = inp[20];
    step1[6] = inp[12];
    step1[7] = inp[28];
    step1[8] = inp[2];
    step1[9] = inp[18];
    step1[10] = inp[10];
    step1[11] = inp[26];
    step1[12] = inp[6];
    step1[13] = inp[22];
    step1[14] = inp[14];
    step1[15] = inp[30];

    step1[16] = wraplow(dct_round_shift(inp[1] * COSPI_31_64 - inp[31] * COSPI_1_64));
    step1[31] = wraplow(dct_round_shift(inp[1] * COSPI_1_64 + inp[31] * COSPI_31_64));
    step1[17] = wraplow(dct_round_shift(
        inp[17] * COSPI_15_64 - inp[15] * COSPI_17_64,
    ));
    step1[30] = wraplow(dct_round_shift(
        inp[17] * COSPI_17_64 + inp[15] * COSPI_15_64,
    ));
    step1[18] = wraplow(dct_round_shift(inp[9] * COSPI_23_64 - inp[23] * COSPI_9_64));
    step1[29] = wraplow(dct_round_shift(inp[9] * COSPI_9_64 + inp[23] * COSPI_23_64));
    step1[19] = wraplow(dct_round_shift(inp[25] * COSPI_7_64 - inp[7] * COSPI_25_64));
    step1[28] = wraplow(dct_round_shift(inp[25] * COSPI_25_64 + inp[7] * COSPI_7_64));
    step1[20] = wraplow(dct_round_shift(inp[5] * COSPI_27_64 - inp[27] * COSPI_5_64));
    step1[27] = wraplow(dct_round_shift(inp[5] * COSPI_5_64 + inp[27] * COSPI_27_64));
    step1[21] = wraplow(dct_round_shift(
        inp[21] * COSPI_11_64 - inp[11] * COSPI_21_64,
    ));
    step1[26] = wraplow(dct_round_shift(
        inp[21] * COSPI_21_64 + inp[11] * COSPI_11_64,
    ));
    step1[22] = wraplow(dct_round_shift(
        inp[13] * COSPI_19_64 - inp[19] * COSPI_13_64,
    ));
    step1[25] = wraplow(dct_round_shift(
        inp[13] * COSPI_13_64 + inp[19] * COSPI_19_64,
    ));
    step1[23] = wraplow(dct_round_shift(inp[29] * COSPI_3_64 - inp[3] * COSPI_29_64));
    step1[24] = wraplow(dct_round_shift(inp[29] * COSPI_29_64 + inp[3] * COSPI_3_64));

    // Stage 2
    step2[..8].copy_from_slice(&step1[..8]);
    step2[8] = wraplow(dct_round_shift(
        step1[8] * COSPI_30_64 - step1[15] * COSPI_2_64,
    ));
    step2[15] = wraplow(dct_round_shift(
        step1[8] * COSPI_2_64 + step1[15] * COSPI_30_64,
    ));
    step2[9] = wraplow(dct_round_shift(
        step1[9] * COSPI_14_64 - step1[14] * COSPI_18_64,
    ));
    step2[14] = wraplow(dct_round_shift(
        step1[9] * COSPI_18_64 + step1[14] * COSPI_14_64,
    ));
    step2[10] = wraplow(dct_round_shift(
        step1[10] * COSPI_22_64 - step1[13] * COSPI_10_64,
    ));
    step2[13] = wraplow(dct_round_shift(
        step1[10] * COSPI_10_64 + step1[13] * COSPI_22_64,
    ));
    step2[11] = wraplow(dct_round_shift(
        step1[11] * COSPI_6_64 - step1[12] * COSPI_26_64,
    ));
    step2[12] = wraplow(dct_round_shift(
        step1[11] * COSPI_26_64 + step1[12] * COSPI_6_64,
    ));

    step2[16] = wraplow(step1[16] + step1[17]);
    step2[17] = wraplow(step1[16] - step1[17]);
    step2[18] = wraplow(-step1[18] + step1[19]);
    step2[19] = wraplow(step1[18] + step1[19]);
    step2[20] = wraplow(step1[20] + step1[21]);
    step2[21] = wraplow(step1[20] - step1[21]);
    step2[22] = wraplow(-step1[22] + step1[23]);
    step2[23] = wraplow(step1[22] + step1[23]);
    step2[24] = wraplow(step1[24] + step1[25]);
    step2[25] = wraplow(step1[24] - step1[25]);
    step2[26] = wraplow(-step1[26] + step1[27]);
    step2[27] = wraplow(step1[26] + step1[27]);
    step2[28] = wraplow(step1[28] + step1[29]);
    step2[29] = wraplow(step1[28] - step1[29]);
    step2[30] = wraplow(-step1[30] + step1[31]);
    step2[31] = wraplow(step1[30] + step1[31]);

    // Stage 3
    step1[..4].copy_from_slice(&step2[..4]);
    step1[4] = wraplow(dct_round_shift(
        step2[4] * COSPI_28_64 - step2[7] * COSPI_4_64,
    ));
    step1[7] = wraplow(dct_round_shift(
        step2[4] * COSPI_4_64 + step2[7] * COSPI_28_64,
    ));
    step1[5] = wraplow(dct_round_shift(
        step2[5] * COSPI_12_64 - step2[6] * COSPI_20_64,
    ));
    step1[6] = wraplow(dct_round_shift(
        step2[5] * COSPI_20_64 + step2[6] * COSPI_12_64,
    ));

    step1[8] = wraplow(step2[8] + step2[9]);
    step1[9] = wraplow(step2[8] - step2[9]);
    step1[10] = wraplow(-step2[10] + step2[11]);
    step1[11] = wraplow(step2[10] + step2[11]);
    step1[12] = wraplow(step2[12] + step2[13]);
    step1[13] = wraplow(step2[12] - step2[13]);
    step1[14] = wraplow(-step2[14] + step2[15]);
    step1[15] = wraplow(step2[14] + step2[15]);

    step1[16] = step2[16];
    step1[31] = step2[31];
    step1[17] = wraplow(dct_round_shift(
        -step2[17] * COSPI_4_64 + step2[30] * COSPI_28_64,
    ));
    step1[30] = wraplow(dct_round_shift(
        step2[17] * COSPI_28_64 + step2[30] * COSPI_4_64,
    ));
    step1[18] = wraplow(dct_round_shift(
        -step2[18] * COSPI_28_64 - step2[29] * COSPI_4_64,
    ));
    step1[29] = wraplow(dct_round_shift(
        -step2[18] * COSPI_4_64 + step2[29] * COSPI_28_64,
    ));
    step1[19] = step2[19];
    step1[20] = step2[20];
    step1[21] = wraplow(dct_round_shift(
        -step2[21] * COSPI_20_64 + step2[26] * COSPI_12_64,
    ));
    step1[26] = wraplow(dct_round_shift(
        step2[21] * COSPI_12_64 + step2[26] * COSPI_20_64,
    ));
    step1[22] = wraplow(dct_round_shift(
        -step2[22] * COSPI_12_64 - step2[25] * COSPI_20_64,
    ));
    step1[25] = wraplow(dct_round_shift(
        -step2[22] * COSPI_20_64 + step2[25] * COSPI_12_64,
    ));
    step1[23] = step2[23];
    step1[24] = step2[24];
    step1[27] = step2[27];
    step1[28] = step2[28];

    // Stage 4
    step2[0] = wraplow(dct_round_shift((step1[0] + step1[1]) * COSPI_16_64));
    step2[1] = wraplow(dct_round_shift((step1[0] - step1[1]) * COSPI_16_64));
    step2[2] = wraplow(dct_round_shift(
        step1[2] * COSPI_24_64 - step1[3] * COSPI_8_64,
    ));
    step2[3] = wraplow(dct_round_shift(
        step1[2] * COSPI_8_64 + step1[3] * COSPI_24_64,
    ));
    step2[4] = wraplow(step1[4] + step1[5]);
    step2[5] = wraplow(step1[4] - step1[5]);
    step2[6] = wraplow(-step1[6] + step1[7]);
    step2[7] = wraplow(step1[6] + step1[7]);

    step2[8] = step1[8];
    step2[15] = step1[15];
    step2[9] = wraplow(dct_round_shift(
        -step1[9] * COSPI_8_64 + step1[14] * COSPI_24_64,
    ));
    step2[14] = wraplow(dct_round_shift(
        step1[9] * COSPI_24_64 + step1[14] * COSPI_8_64,
    ));
    step2[10] = wraplow(dct_round_shift(
        -step1[10] * COSPI_24_64 - step1[13] * COSPI_8_64,
    ));
    step2[13] = wraplow(dct_round_shift(
        -step1[10] * COSPI_8_64 + step1[13] * COSPI_24_64,
    ));
    step2[11] = step1[11];
    step2[12] = step1[12];

    step2[16] = wraplow(step1[16] + step1[19]);
    step2[17] = wraplow(step1[17] + step1[18]);
    step2[18] = wraplow(step1[17] - step1[18]);
    step2[19] = wraplow(step1[16] - step1[19]);
    step2[20] = wraplow(-step1[20] + step1[23]);
    step2[21] = wraplow(-step1[21] + step1[22]);
    step2[22] = wraplow(step1[21] + step1[22]);
    step2[23] = wraplow(step1[20] + step1[23]);

    step2[24] = wraplow(step1[24] + step1[27]);
    step2[25] = wraplow(step1[25] + step1[26]);
    step2[26] = wraplow(step1[25] - step1[26]);
    step2[27] = wraplow(step1[24] - step1[27]);
    step2[28] = wraplow(-step1[28] + step1[31]);
    step2[29] = wraplow(-step1[29] + step1[30]);
    step2[30] = wraplow(step1[29] + step1[30]);
    step2[31] = wraplow(step1[28] + step1[31]);

    // Stage 5
    step1[0] = wraplow(step2[0] + step2[3]);
    step1[1] = wraplow(step2[1] + step2[2]);
    step1[2] = wraplow(step2[1] - step2[2]);
    step1[3] = wraplow(step2[0] - step2[3]);
    step1[4] = step2[4];
    step1[5] = wraplow(dct_round_shift((step2[6] - step2[5]) * COSPI_16_64));
    step1[6] = wraplow(dct_round_shift((step2[5] + step2[6]) * COSPI_16_64));
    step1[7] = step2[7];

    step1[8] = wraplow(step2[8] + step2[11]);
    step1[9] = wraplow(step2[9] + step2[10]);
    step1[10] = wraplow(step2[9] - step2[10]);
    step1[11] = wraplow(step2[8] - step2[11]);
    step1[12] = wraplow(-step2[12] + step2[15]);
    step1[13] = wraplow(-step2[13] + step2[14]);
    step1[14] = wraplow(step2[13] + step2[14]);
    step1[15] = wraplow(step2[12] + step2[15]);

    step1[16] = step2[16];
    step1[17] = step2[17];
    step1[18] = wraplow(dct_round_shift(
        -step2[18] * COSPI_8_64 + step2[29] * COSPI_24_64,
    ));
    step1[29] = wraplow(dct_round_shift(
        step2[18] * COSPI_24_64 + step2[29] * COSPI_8_64,
    ));
    step1[19] = wraplow(dct_round_shift(
        -step2[19] * COSPI_8_64 + step2[28] * COSPI_24_64,
    ));
    step1[28] = wraplow(dct_round_shift(
        step2[19] * COSPI_24_64 + step2[28] * COSPI_8_64,
    ));
    step1[20] = wraplow(dct_round_shift(
        -step2[20] * COSPI_24_64 - step2[27] * COSPI_8_64,
    ));
    step1[27] = wraplow(dct_round_shift(
        -step2[20] * COSPI_8_64 + step2[27] * COSPI_24_64,
    ));
    step1[21] = wraplow(dct_round_shift(
        -step2[21] * COSPI_24_64 - step2[26] * COSPI_8_64,
    ));
    step1[26] = wraplow(dct_round_shift(
        -step2[21] * COSPI_8_64 + step2[26] * COSPI_24_64,
    ));
    step1[22] = step2[22];
    step1[23] = step2[23];
    step1[24] = step2[24];
    step1[25] = step2[25];
    step1[30] = step2[30];
    step1[31] = step2[31];

    // Stage 6
    step2[0] = wraplow(step1[0] + step1[7]);
    step2[1] = wraplow(step1[1] + step1[6]);
    step2[2] = wraplow(step1[2] + step1[5]);
    step2[3] = wraplow(step1[3] + step1[4]);
    step2[4] = wraplow(step1[3] - step1[4]);
    step2[5] = wraplow(step1[2] - step1[5]);
    step2[6] = wraplow(step1[1] - step1[6]);
    step2[7] = wraplow(step1[0] - step1[7]);
    step2[8] = step1[8];
    step2[9] = step1[9];
    step2[10] = wraplow(dct_round_shift((-step1[10] + step1[13]) * COSPI_16_64));
    step2[13] = wraplow(dct_round_shift((step1[10] + step1[13]) * COSPI_16_64));
    step2[11] = wraplow(dct_round_shift((-step1[11] + step1[12]) * COSPI_16_64));
    step2[12] = wraplow(dct_round_shift((step1[11] + step1[12]) * COSPI_16_64));
    step2[14] = step1[14];
    step2[15] = step1[15];

    step2[16] = wraplow(step1[16] + step1[23]);
    step2[17] = wraplow(step1[17] + step1[22]);
    step2[18] = wraplow(step1[18] + step1[21]);
    step2[19] = wraplow(step1[19] + step1[20]);
    step2[20] = wraplow(step1[19] - step1[20]);
    step2[21] = wraplow(step1[18] - step1[21]);
    step2[22] = wraplow(step1[17] - step1[22]);
    step2[23] = wraplow(step1[16] - step1[23]);

    step2[24] = wraplow(-step1[24] + step1[31]);
    step2[25] = wraplow(-step1[25] + step1[30]);
    step2[26] = wraplow(-step1[26] + step1[29]);
    step2[27] = wraplow(-step1[27] + step1[28]);
    step2[28] = wraplow(step1[27] + step1[28]);
    step2[29] = wraplow(step1[26] + step1[29]);
    step2[30] = wraplow(step1[25] + step1[30]);
    step2[31] = wraplow(step1[24] + step1[31]);

    // Stage 7
    step1[0] = wraplow(step2[0] + step2[15]);
    step1[1] = wraplow(step2[1] + step2[14]);
    step1[2] = wraplow(step2[2] + step2[13]);
    step1[3] = wraplow(step2[3] + step2[12]);
    step1[4] = wraplow(step2[4] + step2[11]);
    step1[5] = wraplow(step2[5] + step2[10]);
    step1[6] = wraplow(step2[6] + step2[9]);
    step1[7] = wraplow(step2[7] + step2[8]);
    step1[8] = wraplow(step2[7] - step2[8]);
    step1[9] = wraplow(step2[6] - step2[9]);
    step1[10] = wraplow(step2[5] - step2[10]);
    step1[11] = wraplow(step2[4] - step2[11]);
    step1[12] = wraplow(step2[3] - step2[12]);
    step1[13] = wraplow(step2[2] - step2[13]);
    step1[14] = wraplow(step2[1] - step2[14]);
    step1[15] = wraplow(step2[0] - step2[15]);

    step1[16] = step2[16];
    step1[17] = step2[17];
    step1[18] = step2[18];
    step1[19] = step2[19];
    step1[20] = wraplow(dct_round_shift((-step2[20] + step2[27]) * COSPI_16_64));
    step1[27] = wraplow(dct_round_shift((step2[20] + step2[27]) * COSPI_16_64));
    step1[21] = wraplow(dct_round_shift((-step2[21] + step2[26]) * COSPI_16_64));
    step1[26] = wraplow(dct_round_shift((step2[21] + step2[26]) * COSPI_16_64));
    step1[22] = wraplow(dct_round_shift((-step2[22] + step2[25]) * COSPI_16_64));
    step1[25] = wraplow(dct_round_shift((step2[22] + step2[25]) * COSPI_16_64));
    step1[23] = wraplow(dct_round_shift((-step2[23] + step2[24]) * COSPI_16_64));
    step1[24] = wraplow(dct_round_shift((step2[23] + step2[24]) * COSPI_16_64));
    step1[28] = step2[28];
    step1[29] = step2[29];
    step1[30] = step2[30];
    step1[31] = step2[31];

    // Final stage
    for i in 0..16 {
        output[i] = wraplow(step1[i] + step1[31 - i]);
        output[31 - i] = wraplow(step1[i] - step1[31 - i]);
    }

    output
}

/// Bit-exact VP9 32x32 inverse integer DCT + clip add (`vpx_idct32x32_1024_add_c`, §8.7.2).
pub fn idct32x32_add(dequant: &[i32; 1024], pred: &[u8; 1024]) -> [u8; 1024] {
    let mut row_out = [0i32; 1024];
    for r in 0..32 {
        let base = r * 32;
        if dequant[base..base + 32].iter().any(|&v| v != 0) {
            let inp: [i32; 32] = core::array::from_fn(|c| dequant[base + c]);
            let o = idct32(inp);
            row_out[base..base + 32].copy_from_slice(&o);
        }
    }
    let mut dst = [0u8; 1024];
    for c in 0..32 {
        let inp: [i32; 32] = core::array::from_fn(|r| row_out[r * 32 + c]);
        let o = idct32(inp);
        for r in 0..32 {
            let p = i32::from(pred[r * 32 + c]);
            let v = p + ((o[r] + 32) >> 6);
            dst[r * 32 + c] = v.clamp(0, 255) as u8;
        }
    }
    dst
}

#[inline]
fn write_extra_bits(enc: &mut BoolEncoder, cat: usize, val: u32) {
    let probs = CAT_PROBS[cat];
    let n = probs.len();
    for (i, &p) in probs.iter().enumerate() {
        let bit = ((val >> (n - 1 - i)) & 1) != 0;
        enc.write_bool(p, bit);
    }
}

/// Computes `DC_PRED` for a 32x32 block at `(x0, y0)` from reconstructed neighbors.
#[inline]
pub fn dc_pred_32x32(plane: &[u8], stride: usize, x0: usize, y0: usize) -> u8 {
    dc_pred_32x32_tile(plane, stride, x0, y0, 0)
}

#[inline]
pub fn dc_pred_32x32_tile(
    plane: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    tile_x_start: usize,
) -> u8 {
    let has_above = y0 > 0;
    let has_left = x0 > tile_x_start;
    if has_above && has_left {
        let above_row = (y0 - 1) * stride + x0;
        let mut sum = 0u32;
        for i in 0..32 {
            sum += u32::from(plane[above_row + i]);
            sum += u32::from(plane[(y0 + i) * stride + (x0 - 1)]);
        }
        ((sum + 32) >> 6) as u8
    } else if has_above {
        let above_row = (y0 - 1) * stride + x0;
        let mut sum = 0u32;
        for i in 0..32 {
            sum += u32::from(plane[above_row + i]);
        }
        ((sum + 16) >> 5) as u8
    } else if has_left {
        let mut sum = 0u32;
        for i in 0..32 {
            sum += u32::from(plane[(y0 + i) * stride + (x0 - 1)]);
        }
        ((sum + 16) >> 5) as u8
    } else {
        128
    }
}

/// Quantizes a 32x32 DCT block for `q_idx` in `1..=255`.
///
/// Uses VP9 spec §8.6.2 truncating `/ 2` dequantization (`(qcoeff * q) / 2`
/// toward zero) matching `libvpx` `vp9_quantize_b_32x32_c`. Unlike `libvpx`'s
/// `i16` path, coefficients are kept in `i32` without an `INT16_MAX` input
/// clamp (real 8-bit 32x32 DCT magnitudes stay well below 32767).
#[inline]
pub fn quantize_32x32_dct(
    coeff: &[i32; 1024],
    q_idx: u8,
    dequant: &mut [i32; 1024],
) -> ([i32; 1024], bool) {
    quantize_32x32_dct_ex(coeff, q_idx, q_idx, dequant)
}

#[inline]
pub fn quantize_32x32_dct_ex(
    coeff: &[i32; 1024],
    q_dc_idx: u8,
    q_ac_idx: u8,
    dequant: &mut [i32; 1024],
) -> ([i32; 1024], bool) {
    let dc_q = i32::from(DC_QLOOKUP[usize::from(q_dc_idx)]);
    let ac_q = i32::from(AC_QLOOKUP[usize::from(q_ac_idx)]);
    let ac_q_u64 = ac_q as u64;
    let ac_bias = (ac_q * 5) >> 4;
    let ac_thr = ac_q >> 2;
    let ac_inv = (1u64 << 32).div_ceil(ac_q_u64);
    let mut qcoeff = [0i32; 1024];
    let mut nz_or = 0i32;

    // DC coefficient (index 0).
    {
        let c = coeff[0];
        let abs_c = c.abs();
        let qc = if abs_c < (dc_q >> 2) {
            0
        } else {
            let mag = (abs_c * 2 + (dc_q >> 1)) / dc_q;
            if c < 0 {
                -mag
            } else {
                mag
            }
        };
        nz_or |= qc;
        qcoeff[0] = qc;
        dequant[0] = (qc * dc_q) / 2;
    }

    // AC coefficients (indices 1..1024): uniform reciprocal mul avoids 1023 idivs/block.
    for i in 1..1024 {
        let c = coeff[i];
        let abs_c = c.abs();
        let qc = if abs_c < ac_thr {
            0
        } else {
            let n = (abs_c * 2 + ac_bias) as u64;
            let mag = ((n * ac_inv) >> 32) as i32;
            debug_assert_eq!(mag, (abs_c * 2 + ac_bias) / ac_q);
            if c < 0 {
                -mag
            } else {
                mag
            }
        };
        nz_or |= qc;
        qcoeff[i] = qc;
        // Exact truncating division by 2 matching C `qcoeff * dequant / 2`.
        let prod = qc * ac_q;
        dequant[i] = (prod + ((prod >> 31) & 1)) >> 1;
    }
    let mut all_zero = nz_or == 0;
    if !all_zero {
        let mut eob = 1024usize;
        while eob > 0 && qcoeff[SCAN_32X32[eob - 1]] == 0 {
            eob -= 1;
        }
        const EOB_TRIM_NUM: i32 = 1;
        while eob > 0 {
            let idx = eob - 1;
            let pos = SCAN_32X32[idx];
            if qcoeff[pos].abs() != 1 {
                break;
            }
            let dq = if pos == 0 { dc_q } else { ac_q };
            let abs_c2 = coeff[pos].abs() * 2;
            let mut prev = idx;
            while prev > 0 && qcoeff[SCAN_32X32[prev - 1]] == 0 {
                prev -= 1;
            }
            let zero_run = (idx - prev).min(8) as i32;
            let est_bits = 3 + zero_run;
            if (2 * abs_c2 - dq) * 16 < dq * (EOB_TRIM_NUM * est_bits) {
                qcoeff[pos] = 0;
                dequant[pos] = 0;
                eob = prev;
            } else {
                break;
            }
        }
        all_zero = eob == 0;
    }
    (qcoeff, all_zero)
}

#[inline]
pub(crate) fn coef_ctx_32x32(token_cache: &[usize; 1024], scan_pos: usize) -> usize {
    if scan_pos < 32 {
        token_cache[scan_pos - 1]
    } else if scan_pos.is_multiple_of(32) {
        token_cache[scan_pos - 32]
    } else {
        (1 + token_cache[scan_pos - 1] + token_cache[scan_pos - 32]) >> 1
    }
}

/// Encodes a single 32x32 transform block's coefficients using VP9 §9.3 default probs.
pub fn encode_block_coeffs_32x32(
    enc: &mut BoolEncoder,
    coeffs_row_major: &[i32; 1024],
    plane_type: usize,
    is_inter: usize,
    init_ctx: usize,
) -> u8 {
    encode_block_coeffs_32x32_probs(
        enc,
        coeffs_row_major,
        &DEFAULT_COEF_PROBS_32X32[plane_type][is_inter],
        init_ctx,
    )
}

/// Encodes a single 32x32 transform block's coefficients using custom VP9 §9.3 coef probs.
pub fn encode_block_coeffs_32x32_probs(
    enc: &mut BoolEncoder,
    coeffs_row_major: &[i32; 1024],
    probs: &[[[u8; 3]; 6]; 6],
    init_ctx: usize,
) -> u8 {
    let mut scanned = [0i32; 1024];
    let mut eob = 0usize;
    for (i, &scan_pos) in SCAN_32X32.iter().enumerate() {
        let v = coeffs_row_major[scan_pos];
        scanned[i] = v;
        if v != 0 {
            eob = i + 1;
        }
    }

    let mut token_cache = [0usize; 1024];
    let mut skip_eob = false;

    for (c, &v) in scanned.iter().enumerate() {
        let scan_pos = SCAN_32X32[c];
        let band = COEF_BAND_32X32[c];
        let ctx = if c == 0 {
            init_ctx
        } else {
            coef_ctx_32x32(&token_cache, scan_pos)
        };
        let model = &probs[band][ctx];

        if !skip_eob {
            if c == eob {
                enc.write_bool(model[0], false);
                break;
            }
            enc.write_bool(model[0], true);
        }

        if v == 0 {
            enc.write_bool(model[1], false);
            token_cache[scan_pos] = PT_ENERGY_CLASS[0];
            skip_eob = true;
            continue;
        }

        enc.write_bool(model[1], true);
        skip_eob = false;

        let abs_v = v.unsigned_abs();
        let energy_class;
        if abs_v == 1 {
            enc.write_bool(model[2], false);
            energy_class = PT_ENERGY_CLASS[1];
        } else {
            enc.write_bool(model[2], true);
            let p = &PARETO8_FULL[(model[2] as usize) - 1];
            if abs_v <= 4 {
                enc.write_bool(p[0], false);
                if abs_v == 2 {
                    enc.write_bool(p[1], false);
                    energy_class = PT_ENERGY_CLASS[2];
                } else {
                    enc.write_bool(p[1], true);
                    enc.write_bool(p[2], abs_v == 4);
                    energy_class = PT_ENERGY_CLASS[3];
                }
            } else {
                enc.write_bool(p[0], true);
                if abs_v <= 10 {
                    enc.write_bool(p[3], false);
                    if abs_v <= 6 {
                        enc.write_bool(p[4], false);
                        write_extra_bits(enc, 1, abs_v - 5);
                        energy_class = PT_ENERGY_CLASS[5];
                    } else {
                        enc.write_bool(p[4], true);
                        write_extra_bits(enc, 2, abs_v - 7);
                        energy_class = PT_ENERGY_CLASS[6];
                    }
                } else {
                    enc.write_bool(p[3], true);
                    if abs_v <= 34 {
                        enc.write_bool(p[5], false);
                        if abs_v <= 18 {
                            enc.write_bool(p[6], false);
                            write_extra_bits(enc, 3, abs_v - 11);
                            energy_class = PT_ENERGY_CLASS[7];
                        } else {
                            enc.write_bool(p[6], true);
                            write_extra_bits(enc, 4, abs_v - 19);
                            energy_class = PT_ENERGY_CLASS[8];
                        }
                    } else {
                        enc.write_bool(p[5], true);
                        if abs_v <= 66 {
                            enc.write_bool(p[7], false);
                            write_extra_bits(enc, 5, abs_v - 35);
                            energy_class = PT_ENERGY_CLASS[9];
                        } else {
                            debug_assert!(
                                abs_v <= 16_450,
                                "TX_32X32 coefficient magnitude {abs_v} exceeds CAT_PROBS[6] range"
                            );
                            enc.write_bool(p[7], true);
                            write_extra_bits(enc, 6, abs_v - 67);
                            energy_class = PT_ENERGY_CLASS[10];
                        }
                    }
                }
            }
        }
        enc.write_bit(v < 0);
        token_cache[scan_pos] = energy_class;
    }

    u8::from(eob > 0)
}

/// Computes quantized `fdct32x32` coefficients and updates `rec_plane` with exact reconstruction.
#[allow(clippy::too_many_arguments)]
pub fn compute_sb_lossy_coeffs_32x32_mode(
    orig: &[u8],
    rec_plane: &mut [u8],
    prev_rec: Option<&[u8]>,
    stride: usize,
    ref_h: usize,
    x_start: usize,
    y_start: usize,
    blocks_w: usize,
    blocks_h: usize,
    q_idx: u8,
    mv_y_q4: isize,
    mv_x_q4: isize,
    intra_mode: u8,
    out_coeffs: &mut Vec<[i32; 1024]>,
) -> bool {
    compute_sb_lossy_coeffs_32x32_mode_tile(
        orig, rec_plane, prev_rec, stride, ref_h, x_start, y_start, blocks_w, blocks_h, q_idx,
        mv_y_q4, mv_x_q4, intra_mode, 0, out_coeffs,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn compute_sb_lossy_coeffs_32x32_mode_tile(
    orig: &[u8],
    rec_plane: &mut [u8],
    prev_rec: Option<&[u8]>,
    stride: usize,
    ref_h: usize,
    x_start: usize,
    y_start: usize,
    blocks_w: usize,
    blocks_h: usize,
    q_idx: u8,
    mv_y_q4: isize,
    mv_x_q4: isize,
    intra_mode: u8,
    tile_x_start: usize,
    out_coeffs: &mut Vec<[i32; 1024]>,
) -> bool {
    compute_sb_lossy_coeffs_32x32_mode_tile_q(
        orig,
        rec_plane,
        prev_rec,
        stride,
        ref_h,
        x_start,
        y_start,
        blocks_w,
        blocks_h,
        q_idx,
        q_idx,
        mv_y_q4,
        mv_x_q4,
        intra_mode,
        tile_x_start,
        out_coeffs,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn compute_sb_lossy_coeffs_32x32_mode_tile_q(
    orig: &[u8],
    rec_plane: &mut [u8],
    prev_rec: Option<&[u8]>,
    stride: usize,
    ref_h: usize,
    x_start: usize,
    y_start: usize,
    blocks_w: usize,
    blocks_h: usize,
    q_dc_idx: u8,
    q_ac_idx: u8,
    mv_y_q4: isize,
    mv_x_q4: isize,
    intra_mode: u8,
    tile_x_start: usize,
    out_coeffs: &mut Vec<[i32; 1024]>,
) -> bool {
    let mut any_nz = false;
    out_coeffs.clear();
    out_coeffs.reserve(blocks_w * blocks_h);

    for by in 0..blocks_h {
        let y0 = y_start + by * 32;
        for bx in 0..blocks_w {
            let x0 = x_start + bx * 32;
            let mut pred_blk = [0u8; 1024];
            let mut res = [0i16; 1024];
            if let Some(prev) = prev_rec {
                crate::me::inter_predict_block(
                    prev,
                    stride,
                    stride,
                    ref_h,
                    x0,
                    y0,
                    32,
                    32,
                    mv_y_q4,
                    mv_x_q4,
                    &mut pred_blk,
                    32,
                );
                for r in 0..32 {
                    let o_off = (y0 + r) * stride + x0;
                    for c in 0..32 {
                        res[r * 32 + c] =
                            i16::from(orig[o_off + c]) - i16::from(pred_blk[r * 32 + c]);
                    }
                }
            } else {
                let dc = dc_pred_32x32_tile(rec_plane, stride, x0, y0, tile_x_start);
                if intra_mode == crate::intra::INTRA_DC {
                    pred_blk.fill(dc);
                    let pred = i16::from(dc);
                    for r in 0..32 {
                        let row_off = (y0 + r) * stride + x0;
                        for c in 0..32 {
                            res[r * 32 + c] = i16::from(orig[row_off + c]) - pred;
                        }
                    }
                } else {
                    for r in 0..32 {
                        let row_off = (y0 + r) * stride + x0;
                        for c in 0..32 {
                            let p = crate::intra::pred_pixel_n_tile(
                                rec_plane,
                                stride,
                                x0,
                                y0,
                                dc,
                                intra_mode,
                                r,
                                c,
                                tile_x_start,
                            );
                            pred_blk[r * 32 + c] = p as u8;
                            res[r * 32 + c] = i16::from(orig[row_off + c]) - p;
                        }
                    }
                }
            }

            let dct = fdct32x32(&res);
            let mut dq = [0i32; 1024];
            let (qc, all_zero) = quantize_32x32_dct_ex(&dct, q_dc_idx, q_ac_idx, &mut dq);
            if all_zero {
                for r in 0..32 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 32]
                        .copy_from_slice(&pred_blk[r * 32..r * 32 + 32]);
                }
                out_coeffs.push([0i32; 1024]);
            } else {
                any_nz = true;
                let recon = idct32x32_add(&dq, &pred_blk);
                for r in 0..32 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 32].copy_from_slice(&recon[r * 32..r * 32 + 32]);
                }
                out_coeffs.push(qc);
            }
        }
    }
    any_nz
}

/// Computes quantized `fdct32x32` coefficients and updates `rec_plane` in-place for a
/// compound (`LAST` + `ALTREF`) inter block with independent Q4 MVs `(mv0, mv1)`.
/// Blends with exact VP9 rounding `((p0 + p1 + 1) >> 1)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_sb_lossy_coeffs_32x32_compound(
    orig: &[u8],
    rec_plane: &mut [u8],
    ref0: &[u8],
    ref1: &[u8],
    stride: usize,
    ref_h: usize,
    x_start: usize,
    y_start: usize,
    blocks_w: usize,
    blocks_h: usize,
    q_dc_idx: u8,
    q_ac_idx: u8,
    mv0_y_q4: isize,
    mv0_x_q4: isize,
    mv1_y_q4: isize,
    mv1_x_q4: isize,
    out_coeffs: &mut Vec<[i32; 1024]>,
) -> bool {
    let mut any_nz = false;
    out_coeffs.clear();
    out_coeffs.reserve(blocks_w * blocks_h);

    for by in 0..blocks_h {
        let y0 = y_start + by * 32;
        for bx in 0..blocks_w {
            let x0 = x_start + bx * 32;
            let mut p0 = [0u8; 1024];
            let mut p1 = [0u8; 1024];
            crate::me::inter_predict_block(
                ref0, stride, stride, ref_h, x0, y0, 32, 32, mv0_y_q4, mv0_x_q4, &mut p0, 32,
            );
            crate::me::inter_predict_block(
                ref1, stride, stride, ref_h, x0, y0, 32, 32, mv1_y_q4, mv1_x_q4, &mut p1, 32,
            );
            let mut pred_blk = [0u8; 1024];
            let mut res = [0i16; 1024];
            let mut res_or = 0i16;
            for r in 0..32 {
                let o_off = (y0 + r) * stride + x0;
                for c in 0..32 {
                    let i = r * 32 + c;
                    let pv = ((u16::from(p0[i]) + u16::from(p1[i]) + 1) >> 1) as u8;
                    pred_blk[i] = pv;
                    let diff = i16::from(orig[o_off + c]) - i16::from(pv);
                    res[i] = diff;
                    res_or |= diff;
                }
            }
            if res_or == 0 {
                for r in 0..32 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 32]
                        .copy_from_slice(&pred_blk[r * 32..r * 32 + 32]);
                }
                out_coeffs.push([0i32; 1024]);
                continue;
            }
            let dct = fdct32x32(&res);
            let mut dq = [0i32; 1024];
            let (qc, all_zero) = quantize_32x32_dct_ex(&dct, q_dc_idx, q_ac_idx, &mut dq);
            if all_zero {
                for r in 0..32 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 32]
                        .copy_from_slice(&pred_blk[r * 32..r * 32 + 32]);
                }
                out_coeffs.push([0i32; 1024]);
            } else {
                any_nz = true;
                let recon = idct32x32_add(&dq, &pred_blk);
                for r in 0..32 {
                    let row_off = (y0 + r) * stride + x0;
                    rec_plane[row_off..row_off + 32].copy_from_slice(&recon[r * 32..r * 32 + 32]);
                }
                out_coeffs.push(qc);
            }
        }
    }
    any_nz
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fdct32x32_idct32x32_unit_gain_and_ac_roundtrip() {
        let ones = [1i16; 1024];
        let coeffs = fdct32x32(&ones);
        // Expected DC for 32x32 of 1s with VP9 scaling: idct32x32_add shifts >> 6 -> 1
        let mut dc_only = [0i32; 1024];
        dc_only[0] = coeffs[0];
        let out = idct32x32_add(&dc_only, &[0u8; 1024]);
        assert!(
            out.iter().all(|&p| (i16::from(p) - 1).abs() <= 0),
            "DC={} gave {:?}",
            coeffs[0],
            &out[..8]
        );

        let mut ramp = [0i16; 1024];
        for r in 0..32 {
            for c in 0..32 {
                ramp[r * 32 + c] = (r * 3 + c * 4) as i16;
            }
        }
        let c = fdct32x32(&ramp);
        let rec = idct32x32_add(&c, &[0u8; 1024]);
        let max_err = ramp
            .iter()
            .zip(&rec)
            .map(|(&a, &b)| (a - i16::from(b)).abs())
            .max()
            .unwrap();
        assert!(max_err <= 3, "32x32 AC roundtrip max_err={max_err}");
    }
}
