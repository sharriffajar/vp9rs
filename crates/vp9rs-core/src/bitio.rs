use crate::error::{Result, Vp9Error};

/// MSB-first bit reader for VP9 uncompressed frame headers.
///
/// Uses a 64-bit MSB-aligned refill buffer with zero unsafe code to avoid
/// per-bit bounds checks and byte indexing in hot header parsing paths.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Next unread byte index in `data`.
    byte_pos: usize,
    /// MSB-aligned bit buffer holding `bits_in_buf` valid bits.
    buf: u64,
    /// Number of valid bits currently stored in `buf` (`0..=64`).
    bits_in_buf: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        let mut reader = Self {
            data,
            byte_pos: 0,
            buf: 0,
            bits_in_buf: 0,
        };
        reader.refill();
        reader
    }

    #[inline]
    fn refill(&mut self) {
        let len = self.data.len();
        let mut byte_pos = self.byte_pos;
        let mut bits_in_buf = self.bits_in_buf;
        let mut buf = self.buf;

        if bits_in_buf <= 32 && byte_pos + 4 <= len {
            let chunk = u32::from_be_bytes([
                self.data[byte_pos],
                self.data[byte_pos + 1],
                self.data[byte_pos + 2],
                self.data[byte_pos + 3],
            ]);
            buf |= u64::from(chunk) << (32 - bits_in_buf);
            byte_pos += 4;
            bits_in_buf += 32;
        }
        while bits_in_buf <= 56 && byte_pos < len {
            buf |= u64::from(self.data[byte_pos]) << (56 - bits_in_buf);
            byte_pos += 1;
            bits_in_buf += 8;
        }

        self.byte_pos = byte_pos;
        self.bits_in_buf = bits_in_buf;
        self.buf = buf;
    }

    #[inline]
    pub fn bit_pos(&self) -> usize {
        self.byte_pos * 8 - self.bits_in_buf as usize
    }

    #[inline]
    pub fn total_bits(&self) -> usize {
        self.data.len().saturating_mul(8)
    }

    #[inline]
    pub fn bytes_consumed_aligned(&self) -> usize {
        self.bit_pos().div_ceil(8)
    }

    #[inline]
    pub fn bits_remaining(&self) -> usize {
        (self.data.len() - self.byte_pos).saturating_mul(8) + self.bits_in_buf as usize
    }

    #[inline]
    pub fn read_bit(&mut self) -> Result<bool> {
        if self.bits_in_buf == 0 {
            self.refill();
            if self.bits_in_buf == 0 {
                return Err(Vp9Error::Truncated {
                    needed: 1,
                    available: 0,
                });
            }
        }
        let bit = (self.buf >> 63) != 0;
        self.buf <<= 1;
        self.bits_in_buf -= 1;
        Ok(bit)
    }

    #[inline]
    pub fn read_bits(&mut self, n: u8) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 {
            return Err(Vp9Error::InvalidParameter("read_bits n must be <= 32"));
        }
        let need = u32::from(n);
        if self.bits_in_buf < need {
            self.refill();
            if self.bits_in_buf < need {
                return Err(Vp9Error::Truncated {
                    needed: usize::from(n),
                    available: self.bits_remaining(),
                });
            }
        }
        let val = (self.buf >> (64 - need)) as u32;
        self.buf <<= need;
        self.bits_in_buf -= need;
        Ok(val)
    }

    /// Reads a signed magnitude integer `su(mag_bits)` per VP9 spec §4.10:
    /// `mag = f(mag_bits)`, `sign = f(1)`, returns `sign ? -mag : mag`.
    #[inline]
    pub fn read_signed_mag(&mut self, mag_bits: u8) -> Result<i32> {
        if mag_bits < 32 {
            let total = u32::from(mag_bits) + 1;
            if self.bits_in_buf < total {
                self.refill();
            }
            if self.bits_in_buf >= total {
                let raw = (self.buf >> (64 - total)) as u32;
                self.buf <<= total;
                self.bits_in_buf -= total;
                let mag = (raw >> 1) as i32;
                return Ok(if (raw & 1) != 0 { -mag } else { mag });
            }
        }
        let mag = self.read_bits(mag_bits)? as i32;
        let sign = self.read_bit()?;
        Ok(if sign { -mag } else { mag })
    }

    /// Byte-aligns the reader position forward.
    #[inline]
    pub fn byte_align(&mut self) -> Result<()> {
        let rem = self.bit_pos() & 7;
        if rem != 0 {
            let pad = (8 - rem) as u32;
            if self.bits_in_buf < pad {
                self.refill();
                if self.bits_in_buf < pad {
                    return Err(Vp9Error::Truncated {
                        needed: pad as usize,
                        available: self.bits_remaining(),
                    });
                }
            }
            self.buf <<= pad;
            self.bits_in_buf -= pad;
        }
        Ok(())
    }
}

/// MSB-first bit writer for VP9 uncompressed frame headers.
#[derive(Debug, Clone, Default)]
pub struct BitWriter {
    buf: Vec<u8>,
    cur_byte: u8,
    cur_bits: u8,
}

impl BitWriter {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(bytes),
            cur_byte: 0,
            cur_bits: 0,
        }
    }

    #[inline]
    pub fn write_bit(&mut self, bit: bool) {
        self.cur_byte = (self.cur_byte << 1) | u8::from(bit);
        self.cur_bits += 1;
        if self.cur_bits == 8 {
            self.buf.push(self.cur_byte);
            self.cur_byte = 0;
            self.cur_bits = 0;
        }
    }

    #[inline]
    pub fn write_bits(&mut self, n: u8, val: u32) {
        assert!(n <= 32, "write_bits width {n} exceeds 32 bits");
        for i in (0..n).rev() {
            self.write_bit(((val >> i) & 1) != 0);
        }
    }

    /// Writes a signed magnitude integer `su(mag_bits)`:
    /// `mag = val.unsigned_abs()` in `mag_bits` bits, followed by sign bit.
    #[inline]
    pub fn write_signed_mag(&mut self, mag_bits: u8, val: i32) {
        let sign = val < 0;
        let mag = val.unsigned_abs();
        self.write_bits(mag_bits, mag);
        self.write_bit(sign);
    }

    /// Zero-pads the current byte if not already byte-aligned.
    #[inline]
    pub fn byte_align(&mut self) {
        if self.cur_bits != 0 {
            let pad = 8 - self.cur_bits;
            self.buf.push(self.cur_byte << pad);
            self.cur_byte = 0;
            self.cur_bits = 0;
        }
    }

    /// Finishes writing, byte-aligning with trailing zero bits, and returns the buffer.
    #[inline]
    pub fn finish(mut self) -> Vec<u8> {
        self.byte_align();
        self.buf
    }

    #[inline]
    pub fn bit_len(&self) -> usize {
        self.buf.len() * 8 + usize::from(self.cur_bits)
    }
}
