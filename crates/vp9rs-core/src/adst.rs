//! Exact VP9 1D/2D ADST & hybrid DCT/ADST transforms (`TX_4X4` and `TX_8X8`)
//! matching `libvpx` bit-for-bit (BSD-3-Clause `webmproject/libvpx`).

const COSPI_2_64: i64 = 16305;
const COSPI_6_64: i64 = 15679;
const COSPI_8_64: i64 = 15137;
const COSPI_10_64: i64 = 14449;
const COSPI_14_64: i64 = 12665;
const COSPI_16_64: i64 = 11585;
const COSPI_18_64: i64 = 10394;
const COSPI_22_64: i64 = 7723;
const COSPI_24_64: i64 = 6270;
const COSPI_26_64: i64 = 4756;
const COSPI_30_64: i64 = 1606;

const SINPI_1_9: i64 = 5283;
const SINPI_2_9: i64 = 9929;
const SINPI_3_9: i64 = 13377;
const SINPI_4_9: i64 = 15212;

/// VP9 hybrid transform type (`TX_TYPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxType {
    DctDct = 0,
    AdstDct = 1,
    DctAdst = 2,
    AdstAdst = 3,
}

/// Exact `col_scan_8x8` from `libvpx` (`DCT_ADST` / `H_PRED`, BSD-3-Clause).
pub const COL_SCAN_8X8: [usize; 64] = [
    0, 8, 16, 1, 24, 9, 32, 17, 2, 40, 25, 10, 33, 18, 48, 3, 26, 41, 11, 56, 19, 34, 4, 49, 27,
    42, 12, 35, 20, 57, 50, 28, 5, 43, 13, 36, 58, 51, 21, 44, 6, 29, 59, 37, 14, 52, 22, 7, 45,
    60, 30, 15, 38, 53, 23, 46, 31, 61, 39, 54, 47, 62, 55, 63,
];

/// Exact `row_scan_8x8` from `libvpx` (`ADST_DCT` / `V_PRED`, BSD-3-Clause).
pub const ROW_SCAN_8X8: [usize; 64] = [
    0, 1, 2, 8, 9, 3, 16, 10, 4, 17, 11, 24, 5, 18, 25, 12, 19, 26, 32, 6, 13, 20, 33, 27, 7, 34,
    40, 21, 28, 41, 14, 35, 48, 42, 29, 36, 49, 22, 43, 15, 56, 37, 50, 44, 30, 57, 23, 51, 58, 45,
    38, 52, 31, 59, 53, 46, 60, 39, 61, 47, 54, 55, 62, 63,
];

/// Returns the mandatory VP9 coefficient scan order for an 8x8 `TX_TYPE`.
#[inline]
pub fn scan_8x8_for_tx_type(tx_type: TxType) -> &'static [usize; 64] {
    match tx_type {
        TxType::AdstDct => &ROW_SCAN_8X8,
        TxType::DctAdst => &COL_SCAN_8X8,
        TxType::DctDct | TxType::AdstAdst => &crate::tables::SCAN_8X8,
    }
}

/// Exact VP9 coefficient context lookup matching `libvpx` `*_scan_8x8_neighbors`.
#[inline]
pub fn coef_ctx_8x8_tx(token_cache: &[u8; 64], scan_pos: usize, tx_type: TxType) -> usize {
    if scan_pos < 8 {
        usize::from(token_cache[scan_pos - 1])
    } else if scan_pos.is_multiple_of(8) {
        usize::from(token_cache[scan_pos - 8])
    } else {
        match tx_type {
            TxType::AdstDct => usize::from(token_cache[scan_pos - 1]), // row_scan_8x8_neighbors: left only
            TxType::DctAdst => usize::from(token_cache[scan_pos - 8]), // col_scan_8x8_neighbors: top only
            TxType::DctDct | TxType::AdstAdst => {
                (1 + usize::from(token_cache[scan_pos - 1])
                    + usize::from(token_cache[scan_pos - 8]))
                    >> 1
            }
        }
    }
}

/// Maps a luma intra prediction mode to its mandatory VP9 `TX_TYPE`.
#[inline]
pub fn intra_mode_to_tx_type(mode: u8) -> TxType {
    match mode {
        crate::intra::INTRA_V => TxType::AdstDct,
        crate::intra::INTRA_H => TxType::DctAdst,
        crate::intra::INTRA_TM => TxType::AdstAdst,
        _ => TxType::DctDct,
    }
}

#[inline]
fn round_shift_14(v: i64) -> i32 {
    ((v + (1 << 13)) >> 14) as i32
}

#[inline]
fn fdct_round_shift(v: i64) -> i32 {
    ((v + (1 << 13)) >> 14) as i32
}

#[inline]
fn wraplow(v: i32) -> i32 {
    (v as i16) as i32
}

/// Exact `vpx_fadst4_c`.
#[inline]
pub fn fadst4(input: [i32; 4]) -> [i32; 4] {
    let (x0, x1, x2, x3) = (
        i64::from(input[0]),
        i64::from(input[1]),
        i64::from(input[2]),
        i64::from(input[3]),
    );
    if (x0 | x1 | x2 | x3) == 0 {
        return [0; 4];
    }
    let s0 = SINPI_1_9 * x0;
    let s1 = SINPI_4_9 * x0;
    let s2 = SINPI_2_9 * x1;
    let s3 = SINPI_1_9 * x1;
    let s4 = SINPI_3_9 * x2;
    let s5 = SINPI_4_9 * x3;
    let s6 = SINPI_2_9 * x3;
    let s7 = x0 + x1 - x3;

    let y0 = s0 + s2 + s5;
    let y1 = SINPI_3_9 * s7;
    let y2 = s1 - s3 + s6;
    let y3 = s4;

    [
        fdct_round_shift(y0 + y3),
        fdct_round_shift(y1),
        fdct_round_shift(y2 - y3),
        fdct_round_shift(y2 - y0 + y3),
    ]
}

/// Exact `vpx_iadst4_c`.
#[inline]
pub fn iadst4(input: [i32; 4]) -> [i32; 4] {
    let (x0, x1, x2, x3) = (
        i64::from(input[0]),
        i64::from(input[1]),
        i64::from(input[2]),
        i64::from(input[3]),
    );
    if (x0 | x1 | x2 | x3) == 0 {
        return [0; 4];
    }
    let s0 = SINPI_1_9 * x0 + SINPI_4_9 * x2 + SINPI_2_9 * x3;
    let s1 = SINPI_2_9 * x0 - SINPI_1_9 * x2 - SINPI_4_9 * x3;
    let s3 = SINPI_3_9 * x1;
    let s7 = i64::from(wraplow((x0 - x2 + x3) as i32));
    let s2 = SINPI_3_9 * s7;

    [
        wraplow(round_shift_14(s0 + s3)),
        wraplow(round_shift_14(s1 + s3)),
        wraplow(round_shift_14(s2)),
        wraplow(round_shift_14(s0 + s1 - s3)),
    ]
}

/// Exact `vp9_fadst8`.
#[inline]
pub fn fadst8(input: [i32; 8]) -> [i32; 8] {
    let mut x0 = i64::from(input[7]);
    let mut x1 = i64::from(input[0]);
    let mut x2 = i64::from(input[5]);
    let mut x3 = i64::from(input[2]);
    let mut x4 = i64::from(input[3]);
    let mut x5 = i64::from(input[4]);
    let mut x6 = i64::from(input[1]);
    let mut x7 = i64::from(input[6]);

    // stage 1
    let s0 = COSPI_2_64 * x0 + COSPI_30_64 * x1;
    let s1 = COSPI_30_64 * x0 - COSPI_2_64 * x1;
    let s2 = COSPI_10_64 * x2 + COSPI_22_64 * x3;
    let s3 = COSPI_22_64 * x2 - COSPI_10_64 * x3;
    let s4 = COSPI_18_64 * x4 + COSPI_14_64 * x5;
    let s5 = COSPI_14_64 * x4 - COSPI_18_64 * x5;
    let s6 = COSPI_26_64 * x6 + COSPI_6_64 * x7;
    let s7 = COSPI_6_64 * x6 - COSPI_26_64 * x7;

    x0 = i64::from(fdct_round_shift(s0 + s4));
    x1 = i64::from(fdct_round_shift(s1 + s5));
    x2 = i64::from(fdct_round_shift(s2 + s6));
    x3 = i64::from(fdct_round_shift(s3 + s7));
    x4 = i64::from(fdct_round_shift(s0 - s4));
    x5 = i64::from(fdct_round_shift(s1 - s5));
    x6 = i64::from(fdct_round_shift(s2 - s6));
    x7 = i64::from(fdct_round_shift(s3 - s7));

    // stage 2
    let s0 = x0;
    let s1 = x1;
    let s2 = x2;
    let s3 = x3;
    let s4 = COSPI_8_64 * x4 + COSPI_24_64 * x5;
    let s5 = COSPI_24_64 * x4 - COSPI_8_64 * x5;
    let s6 = -COSPI_24_64 * x6 + COSPI_8_64 * x7;
    let s7 = COSPI_8_64 * x6 + COSPI_24_64 * x7;

    x0 = s0 + s2;
    x1 = s1 + s3;
    x2 = s0 - s2;
    x3 = s1 - s3;
    x4 = i64::from(fdct_round_shift(s4 + s6));
    x5 = i64::from(fdct_round_shift(s5 + s7));
    x6 = i64::from(fdct_round_shift(s4 - s6));
    x7 = i64::from(fdct_round_shift(s5 - s7));

    // stage 3
    let x2 = fdct_round_shift(COSPI_16_64 * (x2 + x3));
    let x3 = fdct_round_shift(COSPI_16_64 * (x2_orig(s0 - s2, s1 - s3)));
    let x6 = fdct_round_shift(COSPI_16_64 * (x6 + x7));
    let x7 = fdct_round_shift(COSPI_16_64 * (x6_orig(s4, s5, s6, s7)));

    [
        x0 as i32,
        (-x4) as i32,
        x6,
        -x2,
        x3,
        -x7,
        x5 as i32,
        (-x1) as i32,
    ]
}

#[inline]
fn x2_orig(a: i64, b: i64) -> i64 {
    a - b
}

#[inline]
fn x6_orig(s4: i64, s5: i64, s6: i64, s7: i64) -> i64 {
    i64::from(fdct_round_shift(s4 - s6)) - i64::from(fdct_round_shift(s5 - s7))
}

/// Exact `vpx_iadst8_c`.
#[inline]
pub fn iadst8(input: [i32; 8]) -> [i32; 8] {
    let mut x0 = i64::from(input[7]);
    let mut x1 = i64::from(input[0]);
    let mut x2 = i64::from(input[5]);
    let mut x3 = i64::from(input[2]);
    let mut x4 = i64::from(input[3]);
    let mut x5 = i64::from(input[4]);
    let mut x6 = i64::from(input[1]);
    let mut x7 = i64::from(input[6]);

    if (x0 | x1 | x2 | x3 | x4 | x5 | x6 | x7) == 0 {
        return [0; 8];
    }

    // stage 1
    let s0 = COSPI_2_64 * x0 + COSPI_30_64 * x1;
    let s1 = COSPI_30_64 * x0 - COSPI_2_64 * x1;
    let s2 = COSPI_10_64 * x2 + COSPI_22_64 * x3;
    let s3 = COSPI_22_64 * x2 - COSPI_10_64 * x3;
    let s4 = COSPI_18_64 * x4 + COSPI_14_64 * x5;
    let s5 = COSPI_14_64 * x4 - COSPI_18_64 * x5;
    let s6 = COSPI_26_64 * x6 + COSPI_6_64 * x7;
    let s7 = COSPI_6_64 * x6 - COSPI_26_64 * x7;

    x0 = i64::from(wraplow(round_shift_14(s0 + s4)));
    x1 = i64::from(wraplow(round_shift_14(s1 + s5)));
    x2 = i64::from(wraplow(round_shift_14(s2 + s6)));
    x3 = i64::from(wraplow(round_shift_14(s3 + s7)));
    x4 = i64::from(wraplow(round_shift_14(s0 - s4)));
    x5 = i64::from(wraplow(round_shift_14(s1 - s5)));
    x6 = i64::from(wraplow(round_shift_14(s2 - s6)));
    x7 = i64::from(wraplow(round_shift_14(s3 - s7)));

    // stage 2
    let s0 = x0;
    let s1 = x1;
    let s2 = x2;
    let s3 = x3;
    let s4 = COSPI_8_64 * x4 + COSPI_24_64 * x5;
    let s5 = COSPI_24_64 * x4 - COSPI_8_64 * x5;
    let s6 = -COSPI_24_64 * x6 + COSPI_8_64 * x7;
    let s7 = COSPI_8_64 * x6 + COSPI_24_64 * x7;

    x0 = i64::from(wraplow((s0 + s2) as i32));
    x1 = i64::from(wraplow((s1 + s3) as i32));
    let ox2 = i64::from(wraplow((s0 - s2) as i32));
    let ox3 = i64::from(wraplow((s1 - s3) as i32));
    x4 = i64::from(wraplow(round_shift_14(s4 + s6)));
    x5 = i64::from(wraplow(round_shift_14(s5 + s7)));
    let ox6 = i64::from(wraplow(round_shift_14(s4 - s6)));
    let ox7 = i64::from(wraplow(round_shift_14(s5 - s7)));

    // stage 3
    let fx2 = wraplow(round_shift_14(COSPI_16_64 * (ox2 + ox3)));
    let fx3 = wraplow(round_shift_14(COSPI_16_64 * (ox2 - ox3)));
    let fx6 = wraplow(round_shift_14(COSPI_16_64 * (ox6 + ox7)));
    let fx7 = wraplow(round_shift_14(COSPI_16_64 * (ox6 - ox7)));

    [
        wraplow(x0 as i32),
        wraplow(-x4 as i32),
        wraplow(fx6),
        wraplow(-fx2),
        wraplow(fx3),
        wraplow(-fx7),
        wraplow(x5 as i32),
        wraplow(-x1 as i32),
    ]
}

/// Exact `vp9_fht8x8_c` for hybrid intra modes (`DCT_DCT`, `ADST_DCT`, `DCT_ADST`, `ADST_ADST`).
pub fn fht8x8(input: &[i16; 64], tx_type: TxType) -> [i32; 64] {
    if tx_type == TxType::DctDct {
        return crate::encoder::fdct8x8(input);
    }
    let col_adst = matches!(tx_type, TxType::AdstDct | TxType::AdstAdst);
    let row_adst = matches!(tx_type, TxType::DctAdst | TxType::AdstAdst);

    let mut inter = [0i32; 64];
    for c in 0..8 {
        let mut t = [0i32; 8];
        for r in 0..8 {
            t[r] = i32::from(input[r * 8 + c]) * 4;
        }
        let o = if col_adst {
            fadst8(t)
        } else {
            crate::encoder::fdct8(t)
        };
        for r in 0..8 {
            inter[r * 8 + c] = o[r];
        }
    }

    let mut out = [0i32; 64];
    for r in 0..8 {
        let b = r * 8;
        let t = [
            inter[b],
            inter[b + 1],
            inter[b + 2],
            inter[b + 3],
            inter[b + 4],
            inter[b + 5],
            inter[b + 6],
            inter[b + 7],
        ];
        let o = if row_adst {
            fadst8(t)
        } else {
            crate::encoder::fdct8(t)
        };
        for c in 0..8 {
            let v = o[c];
            out[b + c] = (v + i32::from(v < 0)) >> 1;
        }
    }
    out
}

/// Exact `vp9_iht8x8_64_add_c`.
pub fn iht8x8_add(dequant: &[i32; 64], pred: &[u8; 64], tx_type: TxType) -> [u8; 64] {
    if tx_type == TxType::DctDct {
        return crate::encoder::idct8x8_add(dequant, pred);
    }
    let col_adst = matches!(tx_type, TxType::AdstDct | TxType::AdstAdst);
    let row_adst = matches!(tx_type, TxType::DctAdst | TxType::AdstAdst);

    let mut row_out = [0i32; 64];
    for r in 0..8 {
        let b = r * 8;
        let t = [
            dequant[b],
            dequant[b + 1],
            dequant[b + 2],
            dequant[b + 3],
            dequant[b + 4],
            dequant[b + 5],
            dequant[b + 6],
            dequant[b + 7],
        ];
        let o = if row_adst {
            iadst8(t)
        } else {
            crate::encoder::idct8(t)
        };
        row_out[b..b + 8].copy_from_slice(&o);
    }

    let mut out = [0u8; 64];
    for c in 0..8 {
        let mut t = [0i32; 8];
        for r in 0..8 {
            t[r] = row_out[r * 8 + c];
        }
        let o = if col_adst {
            iadst8(t)
        } else {
            crate::encoder::idct8(t)
        };
        for r in 0..8 {
            let v = (o[r] + 16) >> 5;
            out[r * 8 + c] = (i32::from(pred[r * 8 + c]) + v).clamp(0, 255) as u8;
        }
    }
    out
}
