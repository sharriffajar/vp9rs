use crate::error::{Result, Vp9Error};

/// VP9 Boolean Arithmetic Decoder (VP9 Bitstream Spec §9.2.1-9.2.2).
///
/// Decodes binary symbols with 8-bit probability `prob` in `[1, 255]` (where `prob`
/// is the probability of decoding `0`, scaled by 256) and raw literal bits (`prob = 128`).
///
/// Uses a 64-bit MSB-aligned code register with byte-granularity refill and zero unsafe code.
#[derive(Debug, Clone)]
pub struct BoolDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    /// Number of valid prefetched bits below the top 8-bit code value.
    /// Can become negative once reading zero-padded bits past EOF.
    avail: i32,
    range: u32,
    /// Active 8-bit code value in bits `56..64`, prefetched input bits in bits `0..56`.
    value: u64,
    bits_read: usize,
    total_bits: usize,
}

impl<'a> BoolDecoder<'a> {
    /// Initializes a VP9 boolean decoder over `data`.
    ///
    /// Matches VP9 spec §9.2.1 `init_bool(sz)`:
    /// `BoolValue = read_literal(8)`, `BoolRange = 255`.
    pub fn new(data: &'a [u8]) -> Result<Self> {
        if data.is_empty() {
            return Err(Vp9Error::Truncated {
                needed: 1,
                available: 0,
            });
        }
        let mut dec = Self {
            data,
            pos: 1,
            avail: 0,
            range: 255,
            value: u64::from(data[0]) << 56,
            bits_read: 0,
            total_bits: data.len().saturating_mul(8),
        };
        dec.fill();
        Ok(dec)
    }

    #[inline]
    fn fill(&mut self) {
        let len = self.data.len();
        let mut pos = self.pos;
        if pos >= len {
            return;
        }
        let mut avail = self.avail;
        let mut value = self.value;

        if avail <= 24 && pos + 4 <= len {
            let chunk = u32::from_be_bytes([
                self.data[pos],
                self.data[pos + 1],
                self.data[pos + 2],
                self.data[pos + 3],
            ]);
            value |= u64::from(chunk) << (24 - avail);
            pos += 4;
            avail += 32;
        }
        while avail <= 48 && pos < len {
            value |= u64::from(self.data[pos]) << (48 - avail);
            pos += 1;
            avail += 8;
        }

        self.pos = pos;
        self.avail = avail;
        self.value = value;
    }

    /// Reads one boolean symbol with probability `prob` of being `0` (VP9 spec §9.2.2).
    #[inline]
    pub fn read_bool(&mut self, prob: u8) -> bool {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        let big_split = u64::from(split) << 56;
        let bit = self.value >= big_split;
        if bit {
            self.range -= split;
            self.value -= big_split;
        } else {
            self.range = split;
        }

        let shift = (self.range as u8).leading_zeros();
        self.range <<= shift;
        self.value <<= shift;
        self.avail -= shift as i32;
        self.bits_read += shift as usize;
        if self.avail < 8 {
            self.fill();
        }
        bit
    }

    /// Reads a single equiprobable bit (`prob = 128`).
    #[inline]
    pub fn read_bit(&mut self) -> bool {
        self.read_bool(128)
    }

    /// Reads an `n`-bit unsigned literal MSB-first using equiprobable `read_bool(128)`.
    #[inline]
    pub fn read_lit(&mut self, n: u8) -> u32 {
        assert!(n <= 32, "read_lit width {n} exceeds 32 bits");
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.read_bool(128));
        }
        v
    }

    /// Reads a signed `n`-bit magnitude + 1-bit sign literal.
    #[inline]
    pub fn read_signed_lit(&mut self, n: u8) -> i32 {
        let mag = self.read_lit(n) as i32;
        if self.read_bool(128) {
            -mag
        } else {
            mag
        }
    }

    /// Returns the number of bits consumed after the initial byte.
    #[inline]
    pub fn bits_consumed(&self) -> usize {
        self.bits_read
    }

    /// Returns the underlying buffer length in bits.
    #[inline]
    pub fn total_bits(&self) -> usize {
        self.total_bits
    }

    /// Returns true if the decoder has consumed past the end of the underlying buffer.
    #[inline]
    pub fn is_overrun(&self) -> bool {
        self.bits_read >= self.total_bits && self.avail < 0
    }

    /// Current internal range value (diagnostic/inspector helper).
    #[inline]
    pub fn range(&self) -> u32 {
        self.range
    }

    /// Current internal code value (diagnostic/inspector helper).
    #[inline]
    pub fn value(&self) -> u32 {
        (self.value >> 56) as u32
    }
}

/// VP9 Boolean Arithmetic Encoder (VP9 spec §9.2 compatible, matching libvpx `vpx_writer`).
#[derive(Debug, Clone)]
pub struct BoolEncoder {
    lowvalue: u32,
    range: u32,
    count: i32,
    output: Vec<u8>,
}

impl Default for BoolEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl BoolEncoder {
    /// Creates a new VP9 boolean arithmetic encoder.
    pub fn new() -> Self {
        Self {
            lowvalue: 0,
            range: 255,
            count: -24,
            output: Vec::new(),
        }
    }

    /// Creates a new encoder with pre-allocated output capacity.
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            lowvalue: 0,
            range: 255,
            count: -24,
            output: Vec::with_capacity(bytes),
        }
    }

    /// Encodes one boolean symbol `bit` with probability `prob` of being `0`.
    #[inline]
    pub fn write_bool(&mut self, prob: u8, bit: bool) {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        if bit {
            self.lowvalue = self.lowvalue.wrapping_add(split);
            self.range -= split;
        } else {
            self.range = split;
        }

        let mut shift = (self.range as u8).leading_zeros() as i32;
        self.range <<= shift;
        self.count += shift;

        if self.count >= 0 {
            let offset = shift - self.count;
            if ((self.lowvalue << (offset - 1)) & 0x8000_0000) != 0 {
                let mut x = self.output.len();
                while x > 0 {
                    x -= 1;
                    if self.output[x] == 0xFF {
                        self.output[x] = 0;
                    } else {
                        self.output[x] += 1;
                        break;
                    }
                }
            }
            self.output
                .push(((self.lowvalue >> (24 - offset)) & 0xFF) as u8);
            self.lowvalue <<= offset;
            shift = self.count;
            self.lowvalue &= 0x00FF_FFFF;
            self.count -= 8;
        }

        self.lowvalue <<= shift;
    }

    /// Encodes a single equiprobable bit (`prob = 128`).
    #[inline]
    pub fn write_bit(&mut self, bit: bool) {
        self.write_bool(128, bit);
    }

    /// Encodes an `n`-bit unsigned literal MSB-first using `write_bool(128, ...)`.
    #[inline]
    pub fn write_lit(&mut self, n: u8, val: u32) {
        assert!(n <= 32, "write_lit width {n} exceeds 32 bits");
        for i in (0..n).rev() {
            self.write_bool(128, ((val >> i) & 1) != 0);
        }
    }

    /// Encodes a signed `n`-bit magnitude + 1-bit sign literal.
    #[inline]
    pub fn write_signed_lit(&mut self, n: u8, val: i32) {
        let sign = val < 0;
        self.write_lit(n, val.unsigned_abs());
        self.write_bool(128, sign);
    }

    /// Flushes the coder state with 32 trailing zero bits and returns the encoded bytes.
    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..32 {
            self.write_bool(128, false);
        }
        self.output
    }

    /// Current output byte length before flushing.
    #[inline]
    pub fn len(&self) -> usize {
        self.output.len()
    }

    /// Returns true if no bytes have been emitted yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.output.is_empty()
    }
}
