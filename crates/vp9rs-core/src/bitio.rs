use crate::error::{Result, Vp9Error};

/// MSB-first bit reader for VP9 uncompressed frame headers.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    #[inline]
    pub fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    #[inline]
    pub fn total_bits(&self) -> usize {
        self.data.len().saturating_mul(8)
    }

    #[inline]
    pub fn bytes_consumed_aligned(&self) -> usize {
        self.bit_pos.div_ceil(8)
    }

    #[inline]
    pub fn bits_remaining(&self) -> usize {
        self.total_bits().saturating_sub(self.bit_pos)
    }

    #[inline]
    pub fn read_bit(&mut self) -> Result<bool> {
        let byte_idx = self.bit_pos >> 3;
        if byte_idx >= self.data.len() {
            return Err(Vp9Error::Truncated {
                needed: 1,
                available: 0,
            });
        }
        let bit_shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok(((self.data[byte_idx] >> bit_shift) & 1) != 0)
    }

    #[inline]
    pub fn read_bits(&mut self, n: u8) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 {
            return Err(Vp9Error::InvalidParameter("read_bits n must be <= 32"));
        }
        let need = usize::from(n);
        if self.bits_remaining() < need {
            return Err(Vp9Error::Truncated {
                needed: need,
                available: self.bits_remaining(),
            });
        }
        let mut val = 0u32;
        for _ in 0..n {
            val = (val << 1) | u32::from(self.read_bit()?);
        }
        Ok(val)
    }

    /// Reads a signed magnitude integer `su(mag_bits)` per VP9 spec §4.10:
    /// `mag = f(mag_bits)`, `sign = f(1)`, returns `sign ? -mag : mag`.
    #[inline]
    pub fn read_signed_mag(&mut self, mag_bits: u8) -> Result<i32> {
        let mag = self.read_bits(mag_bits)? as i32;
        let sign = self.read_bit()?;
        Ok(if sign { -mag } else { mag })
    }

    /// Byte-aligns the reader position forward.
    #[inline]
    pub fn byte_align(&mut self) -> Result<()> {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            let pad = 8 - rem;
            if self.bits_remaining() < pad {
                return Err(Vp9Error::Truncated {
                    needed: pad,
                    available: self.bits_remaining(),
                });
            }
            self.bit_pos += pad;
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
