//! 8-bit matrices and the one reduction whose order matters.
//!
//! A weight row and an activation vector are both stored as blocks of 32 signed bytes with one f32 scale per block
//! (llama.cpp's Q8_0, its f16 scales widened exactly). Within a block the dot product is an integer sum (exact, at most
//! 32 * 127 * 127 in magnitude, so its conversion to f32 is exact too), computed by whichever SIMD kernel the CPU has:
//! every kernel returns the same integers. Across blocks the sum is in f32 in one fixed sequence:
//!
//! ```text
//! acc = 0;  for b in 0..nb { acc = acc + (isum[b] as f32) * (wd[b] * xd[b]) }
//! ```
//!
//! with every product and sum rounded on its own. That makes a row's result the same bits on every machine.

pub const QK: usize = 32;

/// A matrix of `rows` rows of `cols` columns (cols a multiple of 32), quantised per block of 32 along a row.
pub struct Q8Rows {
    pub rows: usize,
    pub cols: usize,
    pub q: Vec<i8>,
    pub d: Vec<f32>,
}

impl Q8Rows {
    pub fn nb(&self) -> usize {
        self.cols / QK
    }
    /// From GGUF Q8_0 blocks (2-byte f16 scale, 32 bytes).
    pub fn from_q8_0(rows: usize, cols: usize, raw: &[u8]) -> Q8Rows {
        let nb = rows * cols / QK;
        assert_eq!(raw.len(), nb * 34);
        let mut q = Vec::with_capacity(rows * cols);
        let mut d = Vec::with_capacity(nb);
        for blk in raw.chunks_exact(34) {
            d.push(crate::gguf::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
            q.extend(blk[2..].iter().map(|&b| b as i8));
        }
        Q8Rows { rows, cols, q, d }
    }
    /// From f32 values, quantised exactly as activations are.
    pub fn from_f32(rows: usize, cols: usize, x: &[f32]) -> Q8Rows {
        let mut q = vec![0i8; rows * cols];
        let mut d = vec![0f32; rows * cols / QK];
        quantize(x, &mut q, &mut d);
        Q8Rows { rows, cols, q, d }
    }
    pub fn row(&self, r: usize) -> (&[i8], &[f32]) {
        let nb = self.nb();
        (&self.q[r * self.cols..(r + 1) * self.cols], &self.d[r * nb..(r + 1) * nb])
    }
    /// A row as f32 (`q * d`, exact products).
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        let (q, d) = self.row(r);
        for (b, (qc, oc)) in q.chunks_exact(QK).zip(out.chunks_exact_mut(QK)).enumerate() {
            for j in 0..QK {
                oc[j] = qc[j] as f32 * d[b];
            }
        }
    }
}

/// Quantise f32 values to blocks: d = max|x| / 127, q = round(x / d) computed as round(x * (1/d)).
pub fn quantize(x: &[f32], q: &mut [i8], d: &mut [f32]) {
    for (b, (xc, qc)) in x.chunks_exact(QK).zip(q.chunks_exact_mut(QK)).enumerate() {
        let mut amax = 0.0f32;
        for &v in xc {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let db = amax / 127.0;
        let id = if db != 0.0 { 1.0 / db } else { 0.0 };
        for j in 0..QK {
            qc[j] = (xc[j] * id).round() as i8;
        }
        d[b] = db;
    }
}

/// Which integer kernel computes the block sums. They are interchangeable: all give the same integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    AvxVnni,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "aarch64")]
    NeonDot,
}

impl Kernel {
    /// The fastest kernel this CPU has; `GROUNDHOG_KERNEL=scalar|avx2|avxvnni|neon|neondot` forces one (for testing).
    pub fn detect() -> Kernel {
        let all = Kernel::available();
        if let Ok(want) = std::env::var("GROUNDHOG_KERNEL") {
            if let Some(k) = all.iter().find(|k| k.name() == want) {
                return *k;
            }
            eprintln!("groundhog: kernel {want} not available here; using {}", all.last().unwrap().name());
        }
        *all.last().unwrap()
    }

    /// Every kernel this CPU can run, slowest first.
    pub fn available() -> Vec<Kernel> {
        #[allow(unused_mut)]
        let mut v = vec![Kernel::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                v.push(Kernel::Avx2);
                if std::is_x86_feature_detected!("avxvnni") {
                    v.push(Kernel::AvxVnni);
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            v.push(Kernel::Neon);
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                v.push(Kernel::NeonDot);
            }
        }
        v
    }

    pub fn name(self) -> &'static str {
        match self {
            Kernel::Scalar => "scalar",
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => "avx2",
            #[cfg(target_arch = "x86_64")]
            Kernel::AvxVnni => "avxvnni",
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => "neon",
            #[cfg(target_arch = "aarch64")]
            Kernel::NeonDot => "neondot",
        }
    }

    /// The integer block sums of one row: `out[b] = sum_j w[32b + j] * x[32b + j]`.
    #[inline]
    pub fn isums(self, w: &[i8], x: &[i8], out: &mut [i32]) {
        debug_assert!(w.len() == x.len() && w.len() == out.len() * QK);
        match self {
            Kernel::Scalar => isums_scalar(w, x, out),
            // SAFETY: these variants are only constructed by `available()` after the CPU reported the feature.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe { x86::isums_avx2(w, x, out) },
            #[cfg(target_arch = "x86_64")]
            Kernel::AvxVnni => unsafe { x86::isums_vnni(w, x, out) },
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { arm::isums_neon(w, x, out) },
            #[cfg(target_arch = "aarch64")]
            Kernel::NeonDot => unsafe { arm::isums_dot(w, x, out) },
        }
    }

    /// The dot product of a weight row with an activation, in the fixed order described at the top of this file.
    #[inline]
    pub fn dot(self, wq: &[i8], wd: &[f32], xq: &[i8], xd: &[f32], tmp: &mut [i32]) -> f32 {
        let nb = wd.len();
        let tmp = &mut tmp[..nb];
        self.isums(wq, xq, tmp);
        let mut acc = 0.0f32;
        for b in 0..nb {
            acc += tmp[b] as f32 * (wd[b] * xd[b]);
        }
        acc
    }
}

fn isums_scalar(w: &[i8], x: &[i8], out: &mut [i32]) {
    for (b, o) in out.iter_mut().enumerate() {
        let mut s = 0i32;
        for j in 0..QK {
            s += w[b * QK + j] as i32 * x[b * QK + j] as i32;
        }
        *o = s;
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::QK;
    use std::arch::x86_64::*;

    /// |w| as unsigned bytes and x carrying w's sign, so `maddubs` (u8 x i8) gives w * x in pairs. The values are within
    /// +-127 (quantisation never makes -128), so a pair sum is at most 32258 and never saturates.
    #[inline(always)]
    unsafe fn prep(w: *const i8, x: *const i8) -> (__m256i, __m256i) {
        let a = _mm256_loadu_si256(w as *const __m256i);
        let b = _mm256_loadu_si256(x as *const __m256i);
        (_mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a))
    }

    #[inline(always)]
    unsafe fn hsum4(v0: __m256i, v1: __m256i, v2: __m256i, v3: __m256i) -> __m128i {
        let h01 = _mm256_hadd_epi32(v0, v1);
        let h23 = _mm256_hadd_epi32(v2, v3);
        let h = _mm256_hadd_epi32(h01, h23);
        _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1))
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn isums_avx2(w: &[i8], x: &[i8], out: &mut [i32]) {
        let ones = _mm256_set1_epi16(1);
        let nb = out.len();
        let one = |b: usize| {
            let (ax, sy) = prep(w.as_ptr().add(b * QK), x.as_ptr().add(b * QK));
            _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones)
        };
        let mut b = 0;
        while b + 4 <= nb {
            let s = hsum4(one(b), one(b + 1), one(b + 2), one(b + 3));
            _mm_storeu_si128(out.as_mut_ptr().add(b) as *mut __m128i, s);
            b += 4;
        }
        while b < nb {
            let z = _mm256_setzero_si256();
            let s = hsum4(one(b), z, z, z);
            out[b] = _mm_cvtsi128_si32(s);
            b += 1;
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn isums_vnni(w: &[i8], x: &[i8], out: &mut [i32]) {
        let nb = out.len();
        let one = |b: usize| {
            let (ax, sy) = prep(w.as_ptr().add(b * QK), x.as_ptr().add(b * QK));
            _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ax, sy)
        };
        let mut b = 0;
        while b + 4 <= nb {
            let s = hsum4(one(b), one(b + 1), one(b + 2), one(b + 3));
            _mm_storeu_si128(out.as_mut_ptr().add(b) as *mut __m128i, s);
            b += 4;
        }
        while b < nb {
            let z = _mm256_setzero_si256();
            let s = hsum4(one(b), z, z, z);
            out[b] = _mm_cvtsi128_si32(s);
            b += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::QK;
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn isums_neon(w: &[i8], x: &[i8], out: &mut [i32]) {
        for (b, o) in out.iter_mut().enumerate() {
            let pw = w.as_ptr().add(b * QK);
            let px = x.as_ptr().add(b * QK);
            let a0 = vld1q_s8(pw);
            let a1 = vld1q_s8(pw.add(16));
            let b0 = vld1q_s8(px);
            let b1 = vld1q_s8(px.add(16));
            let p0 = vmull_s8(vget_low_s8(a0), vget_low_s8(b0));
            let p1 = vmull_high_s8(a0, b0);
            let p2 = vmull_s8(vget_low_s8(a1), vget_low_s8(b1));
            let p3 = vmull_high_s8(a1, b1);
            let s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)), vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
            *o = vaddvq_s32(s);
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn isums_dot(w: &[i8], x: &[i8], out: &mut [i32]) {
        for (b, o) in out.iter_mut().enumerate() {
            let pw = w.as_ptr().add(b * QK);
            let px = x.as_ptr().add(b * QK);
            let acc = vdotq_s32(vdupq_n_s32(0), vld1q_s8(pw), vld1q_s8(px));
            let acc = vdotq_s32(acc, vld1q_s8(pw.add(16)), vld1q_s8(px.add(16)));
            *o = vaddvq_s32(acc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_gives_the_same_integers() {
        let n = 32 * 37;
        let mut s = 0x1234_5678u32;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s % 255) as i32 - 127) as i8
        };
        let w: Vec<i8> = (0..n).map(|_| rnd()).collect();
        let mut x: Vec<i8> = (0..n).map(|_| rnd()).collect();
        x[0] = 127;
        x[1] = -127;
        let mut want = vec![0i32; n / 32];
        isums_scalar(&w, &x, &mut want);
        for k in Kernel::available() {
            let mut got = vec![0i32; n / 32];
            k.isums(&w, &x, &mut got);
            assert_eq!(got, want, "kernel {}", k.name());
        }
    }

    #[test]
    fn quantize_round_trip() {
        let x: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) * 0.25).collect();
        let m = Q8Rows::from_f32(2, 32, &x);
        let mut y = vec![0.0; 32];
        m.dequant_row(0, &mut y);
        for j in 0..32 {
            assert!((y[j] - x[j]).abs() <= m.d[0] * 0.5 + 1e-6);
        }
    }
}
