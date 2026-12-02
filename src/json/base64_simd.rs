//! The vector part of the base64 decoder.

/// Decode whole blocks from the front of `s` into `out` as little-endian
/// `f32` bytes. Returns how many characters were decoded, a multiple of 16,
/// or `None` if one of them is outside the alphabet. `out` has room for all
/// of `s`.
#[inline]
pub(super) fn decode(s: &[u8], out: &mut [f32]) -> Option<usize> {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    return neon(s, out);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2
        return unsafe { avx2(s, out) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        let _ = (s, out);
        Some(0)
    }
}

/// The 6-bit value of each ASCII byte, 0xFF outside the alphabet.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
static VALUES: [u8; 128] = {
    let mut t = [0xFF; 128];
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut i = 0;
    while i < 64 {
        t[alphabet[i] as usize] = i as u8;
        i += 1;
    }
    t
};

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn neon(s: &[u8], out: &mut [f32]) -> Option<usize> {
    use std::arch::aarch64::*;
    // 64 characters are 48 bytes, 12 values
    let (blocks, _) = s.as_chunks::<64>();
    let (groups, _) = out.as_chunks_mut::<12>();
    let n = blocks.len().min(groups.len());
    // SAFETY: the loads read the 128-byte table and 64-byte blocks, the
    // stores write 48-byte groups
    unsafe {
        let low = vld1q_u8_x4(VALUES.as_ptr());
        let high = vld1q_u8_x4(VALUES.as_ptr().add(64));
        let mut seen = vdupq_n_u8(0);
        for (c, g) in blocks[..n].iter().zip(groups) {
            let c = vld4q_u8(c.as_ptr());
            let value = |c| {
                // a byte past 127 is in neither table; its own top bit tells
                let v = vqtbx4q_u8(vqtbl4q_u8(low, c), high, veorq_u8(c, vdupq_n_u8(64)));
                (v, vorrq_u8(v, c))
            };
            let ((a, ea), (b, eb), (c, ec), (d, ed)) =
                (value(c.0), value(c.1), value(c.2), value(c.3));
            seen = vorrq_u8(seen, vorrq_u8(vorrq_u8(ea, eb), vorrq_u8(ec, ed)));
            let bytes = uint8x16x3_t(
                vsliq_n_u8::<2>(vshrq_n_u8::<4>(b), a),
                vsliq_n_u8::<4>(vshrq_n_u8::<2>(c), b),
                vsliq_n_u8::<6>(d, c),
            );
            vst3q_u8(g.as_mut_ptr().cast(), bytes);
        }
        (vmaxvq_u8(seen) < 0x80).then_some(64 * n)
    }
}

/// 32 characters at a time, with the nibble lookups of Wojciech Mula and
/// Daniel Lemire, "Faster Base64 Encoding and Decoding Using AVX2
/// Instructions" (2018).
///
/// # Safety
///
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(s: &[u8], out: &mut [f32]) -> Option<usize> {
    use std::arch::x86_64::*;
    let twice = |t: [i8; 16]| {
        // SAFETY: a 16-byte load from a 16-byte array
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(t.as_ptr().cast()) })
    };
    // a byte is in the alphabet when the classes of its two nibbles share no bit
    let low_class = twice([
        0x15, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x13, 0x1A, 0x1B, 0x1B, 0x1B,
        0x1A,
    ]);
    let high_class = twice([
        0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x08, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
        0x10,
    ]);
    // what to add to a byte to get its value, by high nibble ('/' apart)
    let offset = twice([0, 16, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 0, 0, 0]);
    let pack = twice([2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1]);
    let join = _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 7, 7);
    let slash = _mm256_set1_epi8(0x2F);
    let mut bad = _mm256_setzero_si256();
    // each step writes eight values, the last two of them overwritten later
    let mut i = 0;
    while 32 * (i + 1) <= s.len() && 6 * i + 8 <= out.len() {
        // SAFETY: 32 bytes from 32 * i are inside `s`
        let c = unsafe { _mm256_loadu_si256(s.as_ptr().add(32 * i).cast()) };
        let high = _mm256_and_si256(_mm256_srli_epi32::<4>(c), slash);
        let low = _mm256_and_si256(c, slash);
        let classes = _mm256_and_si256(
            _mm256_shuffle_epi8(low_class, low),
            _mm256_shuffle_epi8(high_class, high),
        );
        bad = _mm256_or_si256(bad, classes);
        let at = _mm256_add_epi8(_mm256_cmpeq_epi8(c, slash), high);
        let v = _mm256_add_epi8(c, _mm256_shuffle_epi8(offset, at));
        let v = _mm256_maddubs_epi16(v, _mm256_set1_epi32(0x0140_0140));
        let v = _mm256_madd_epi16(v, _mm256_set1_epi32(0x0001_1000));
        let v = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v, pack), join);
        // SAFETY: eight values from 6 * i are inside `out`
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(6 * i).cast(), v) };
        i += 1;
    }
    (_mm256_testz_si256(bad, bad) != 0).then_some(32 * i)
}
