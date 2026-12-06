//! Elementary functions specified down to the bit. Everything here is built only from IEEE-754 `+ - * /`, `sqrt`, and
//! exact operations (rounding to an integer, bit manipulation), each written in a fixed order, so the same input gives the
//! same bits on every CPU and with every compiler that keeps to IEEE semantics (Rust does: it never contracts `a * b + c`
//! into a fused multiply-add and never reassociates). The platform's libm (`expf`, `sinf`, ...) is deliberately not used:
//! its results differ between glibc, musl, macOS and between its own FMA and non-FMA variants.
//!
//! Accuracy is a couple of ulps, far below what the model notices; reproducibility is the point.

// Literal constants: their exact bits are the specification.
#![allow(clippy::approx_constant, clippy::excessive_precision)]

/// ln 2 split so that `n * LN2_HI` is exact for every `|n| <= 255`.
const LN2_HI_F32: f32 = f32::from_bits(0x3f31_7200); // 0.693145751953125
const LN2_LO_F32: f32 = f32::from_bits(0x35bf_be8e); // 1.4286068e-6
const LOG2E_F32: f32 = f32::from_bits(0x3fb8_aa3b);

/// 2^k for k in [-126, 127], from the bits.
#[inline(always)]
fn pow2_f32(k: i32) -> f32 {
    f32::from_bits(((k + 127) as u32) << 23)
}

/// e^x in f32 (relative error about 2 ulp).
#[inline]
pub fn exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x > 88.722_83 {
        return f32::INFINITY;
    }
    if x < -103.972_08 {
        return 0.0;
    }
    let n = (x * LOG2E_F32).round();
    let r = (x - n * LN2_HI_F32) - n * LN2_LO_F32;
    // Taylor to r^7 on |r| <= 0.35: truncation below 2e-9.
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0)))))));
    let n = n as i32;
    if n < -126 {
        (p * pow2_f32(n + 126)) * pow2_f32(-126)
    } else if n > 127 {
        (p * pow2_f32(127)) * pow2_f32(n - 127)
    } else {
        p * pow2_f32(n)
    }
}

/// The logistic-gated linear unit x * sigmoid(x), as `x / (1 + e^-x)`.
#[inline]
pub fn silu_f32(x: f32) -> f32 {
    x / (1.0 + exp_f32(-x))
}

const LN2_HI_F64: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000); // 6.93147180369123816490e-01
const LN2_LO_F64: f64 = f64::from_bits(0x3dea_39ef_3579_3c76); // 1.90821492927058770002e-10

#[inline(always)]
fn pow2_f64(k: i64) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// e^x in f64 (for tables computed once: RoPE frequencies).
pub fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 709.0 {
        return f64::INFINITY;
    }
    if x < -708.0 {
        return 0.0;
    }
    let n = (x * std::f64::consts::LOG2_E).round();
    let r = (x - n * LN2_HI_F64) - n * LN2_LO_F64;
    // Taylor to r^14 on |r| <= 0.35.
    let mut p = 1.0 / 87178291200.0; // 1/14!
    let mut k = 13.0f64;
    while k >= 1.0 {
        p = p * r + inv_fact(k as u32);
        k -= 1.0;
    }
    p = p * r + 1.0;
    p * pow2_f64(n as i64)
}

/// 1/k! for small k, as exact-as-possible f64 constants computed by division in a fixed order.
fn inv_fact(k: u32) -> f64 {
    let mut f = 1.0f64;
    let mut i = 2u32;
    while i <= k {
        f *= i as f64;
        i += 1;
    }
    1.0 / f
}

/// Natural logarithm in f64 for x > 0 (normal numbers).
pub fn ln_f64(x: f64) -> f64 {
    if !(x > 0.0) || !x.is_finite() {
        return f64::NAN;
    }
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000); // [1, 2)
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    // ln m = 2 atanh(s), s = (m-1)/(m+1), |s| <= 0.1716.
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut sum = 1.0 / 23.0;
    let mut k = 21.0f64;
    while k >= 1.0 {
        sum = sum * s2 + 1.0 / k;
        k -= 2.0;
    }
    let lnm = 2.0 * s * sum;
    let ef = e as f64;
    (ef * LN2_HI_F64 + lnm) + ef * LN2_LO_F64
}

/// x^y = e^(y ln x) in f64, for x > 0.
pub fn pow_f64(x: f64, y: f64) -> f64 {
    exp_f64(y * ln_f64(x))
}

// pi/2 in three 33-bit pieces (fdlibm's split): k * PIO2_1 and k * PIO2_2 are exact for k < 2^20.
const PIO2_1: f64 = 1.570_796_326_734_125_614_17e+00;
const PIO2_2: f64 = 6.077_100_506_506_192_249_32e-11;
const PIO2_3: f64 = 2.022_266_248_795_950_631_54e-21;
const TWO_OVER_PI: f64 = 6.366_197_723_675_813_824_33e-01;

fn sin_poly(r: f64) -> f64 {
    // r - r^3/3! + ... - r^19/19!, Horner in r^2.
    let r2 = r * r;
    let mut p = 0.0f64;
    let mut k = 19u32;
    let mut sign = if (k / 2) % 2 == 0 { 1.0 } else { -1.0 };
    while k >= 3 {
        p = (p + sign * inv_fact(k)) * r2;
        sign = -sign;
        k -= 2;
    }
    r + r * p
}

fn cos_poly(r: f64) -> f64 {
    let r2 = r * r;
    let mut p = 0.0f64;
    let mut k = 18u32;
    let mut sign = if (k / 2) % 2 == 0 { 1.0 } else { -1.0 };
    while k >= 2 {
        p = (p + sign * inv_fact(k)) * r2;
        sign = -sign;
        k -= 2;
    }
    1.0 + p
}

/// (sin x, cos x) in f64 for |x| < 1e6 (RoPE angles are below a few thousand radians).
pub fn sin_cos_f64(x: f64) -> (f64, f64) {
    let k = (x * TWO_OVER_PI).round();
    let r = ((x - k * PIO2_1) - k * PIO2_2) - k * PIO2_3;
    let (s, c) = (sin_poly(r), cos_poly(r));
    match (k as i64).rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// The f32 dot product in eight fixed lanes (element i goes to lane i % 8), the lanes then summed as
/// ((l0+l4)+(l2+l6))+((l1+l5)+(l3+l7)). Separate multiply and add, never fused. The compiler may put the lanes in SIMD
/// registers of any width; the arithmetic it performs is the same.
#[inline]
pub fn dot8(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut l = [0.0f32; 8];
    let n8 = a.len() / 8 * 8;
    for (ca, cb) in a[..n8].chunks_exact(8).zip(b[..n8].chunks_exact(8)) {
        for j in 0..8 {
            l[j] += ca[j] * cb[j];
        }
    }
    for i in n8..a.len() {
        l[i % 8] += a[i] * b[i];
    }
    ((l[0] + l[4]) + (l[2] + l[6])) + ((l[1] + l[5]) + (l[3] + l[7]))
}

/// Sum of squares, the same lanes as [`dot8`].
#[inline]
pub fn sumsq8(a: &[f32]) -> f32 {
    dot8(a, a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_close_to_the_platform() {
        let mut worst = 0.0f64;
        let mut x = -100.0f32;
        while x < 88.0 {
            let a = exp_f32(x) as f64;
            let b = (x as f64).exp();
            if b > 1e-37 {
                worst = worst.max(((a - b) / b).abs());
            }
            x += 0.0137;
        }
        assert!(worst < 4e-7, "worst relative error {worst}");
    }

    #[test]
    fn f64_functions_are_accurate() {
        for &x in &[0.1, 0.5, 1.0, 2.0, 10.0, 1e4, 1e6, 3.3e-3] {
            assert!((ln_f64(x) - f64::ln(x)).abs() < 1e-14 * (1.0 + f64::ln(x).abs()), "ln {x}");
        }
        for &x in &[-20.0, -1.0, 0.0, 0.3, 5.0, 30.0] {
            assert!(((exp_f64(x) - f64::exp(x)) / f64::exp(x)).abs() < 1e-15, "exp {x}");
        }
        let mut x = 0.0f64;
        while x < 5000.0 {
            let (s, c) = sin_cos_f64(x);
            assert!((s - x.sin()).abs() < 1e-12 && (c - x.cos()).abs() < 1e-12, "sincos {x}");
            x += 0.731;
        }
        assert!((pow_f64(10000.0, -0.5) - 0.01).abs() < 1e-17);
    }

    /// Golden bits: every generated text depends on the exact values these functions return, so a change to any of them
    /// is a change to the crate's output. This test fails until the new values are recorded (and the version bumped).
    #[test]
    fn golden_bits() {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        let mut x = -30.0f32;
        while x < 30.0 {
            mix(exp_f32(x).to_bits() as u64);
            mix(silu_f32(x).to_bits() as u64);
            x += 0.173;
        }
        for i in 0..64 {
            let (s, c) = sin_cos_f64(i as f64 * 37.25);
            mix(s.to_bits());
            mix(c.to_bits());
            mix(pow_f64(1_000_000.0, -(i as f64) / 64.0).to_bits());
        }
        let a: Vec<f32> = (0..77).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.0123).collect();
        let b: Vec<f32> = (0..77).map(|i| ((i * 53 % 89) as f32 - 44.0) * 0.031).collect();
        mix(dot8(&a, &b).to_bits() as u64);
        assert_eq!(h, GOLDEN, "detmath golden hash changed: {h:#x}");
    }
    const GOLDEN: u64 = 0x0df0_e821_c1c3_5327;
}
