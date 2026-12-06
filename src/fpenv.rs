//! The floating-point environment: the per-thread control register that sets the rounding mode and whether subnormal
//! numbers are flushed to zero (MXCSR on x86-64, FPCR on AArch64).
//!
//! Rust code runs with round-to-nearest and subnormals kept, and this crate's bit-reproducibility assumes it. But any
//! native library in the process can change the register: C code built with `-ffast-math` turns flush-to-zero on when
//! it is loaded, audio and machine-learning runtimes do it for speed, and new threads inherit the register of the
//! thread that made them. Another rounding mode changes the result of nearly every operation, and so the generated
//! text; flushed subnormals change the bits of an `exp` of a very negative number (in this crate's softmaxes they are
//! summed with a 1 and rarely matter, but rarely is not never).
//!
//! So every entry point of the crate that computes in floating point runs its work through [`with_default_env`]: on
//! each thread doing the work (the caller's and the pool's), it sets the default environment for the duration of the
//! work and puts the caller's environment back afterwards. Reading the register is a single instruction; it is written only when it is
//! not the default.

/// The bits of the control register this crate depends on, and their default (all zero).
#[cfg(target_arch = "x86_64")]
mod reg {
    /// FTZ (bit 15), DAZ (bit 6), rounding control (bits 13-14).
    pub const MASK: u32 = (1 << 15) | (1 << 6) | (3 << 13);
    pub type Bits = u32;

    pub fn read() -> Bits {
        let mut v: u32 = 0;
        // SAFETY: stores MXCSR into a local. No `nomem`: the asm also orders memory accesses around it.
        unsafe { core::arch::asm!("stmxcsr [{p}]", p = in(reg) &mut v as *mut u32, options(nostack, preserves_flags)) };
        v
    }

    pub fn write(v: Bits) {
        // SAFETY: loads MXCSR from a local; only the rounding and flush bits differ from the value read.
        unsafe { core::arch::asm!("ldmxcsr [{p}]", p = in(reg) &v as *const u32, options(nostack, preserves_flags)) };
    }
}

/// The bits of the control register this crate depends on, and their default (all zero).
#[cfg(target_arch = "aarch64")]
mod reg {
    /// FIZ (bit 0), AH (bit 1), RMode (bits 22-23), FZ (bit 24).
    pub const MASK: u64 = 1 | (1 << 1) | (3 << 22) | (1 << 24);
    pub type Bits = u64;

    pub fn read() -> Bits {
        let v: u64;
        // SAFETY: reads FPCR. No `nomem`: the asm also orders memory accesses around it.
        unsafe { core::arch::asm!("mrs {v}, fpcr", v = out(reg) v, options(nostack, preserves_flags)) };
        v
    }

    pub fn write(v: Bits) {
        // SAFETY: writes FPCR; only the rounding and flush bits differ from the value read (FIZ and AH are RES0 on
        // CPUs without FEAT_AFP, and are written as 0 there).
        unsafe { core::arch::asm!("msr fpcr, {v}", v = in(reg) v, options(nostack, preserves_flags)) };
    }
}

/// Other architectures: nothing to check (Rust's default environment is assumed).
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod reg {
    pub const MASK: u32 = 0;
    pub type Bits = u32;
    pub fn read() -> Bits {
        0
    }
    pub fn write(_: Bits) {}
}

/// Whether the calling thread's floating-point environment is the default this crate computes in (round to nearest,
/// subnormals kept).
pub fn is_default() -> bool {
    reg::read() & reg::MASK == 0
}

/// Sets the default floating-point environment on the calling thread while it lives, and restores the previous one
/// when dropped. Nestable. The crate's own entry points take one; use it yourself only around code of your own that
/// must compute like this crate (for example a custom sampler built on [`detmath`](crate::detmath)).
#[must_use = "the environment is restored when the guard is dropped"]
pub struct FpGuard {
    saved: Option<reg::Bits>,
    // The register is per thread: the guard must be dropped on the thread that made it.
    _not_send: std::marker::PhantomData<*const ()>,
}

impl FpGuard {
    pub fn new() -> FpGuard {
        let cur = reg::read();
        let saved = if cur & reg::MASK != 0 {
            reg::write(cur & !reg::MASK);
            Some(cur)
        } else {
            None
        };
        FpGuard { saved, _not_send: std::marker::PhantomData }
    }
}

impl Default for FpGuard {
    fn default() -> FpGuard {
        FpGuard::new()
    }
}

impl Drop for FpGuard {
    fn drop(&mut self) {
        if let Some(v) = self.saved {
            reg::write(v);
        }
    }
}

/// Runs `f` in the default environment ([`FpGuard`]) and gives its result.
///
/// A guard alone is not enough: the compiler takes floating-point arithmetic to be independent of the control
/// register, so it may compute part of the work before the register is set or after it is restored (with constant
/// inputs it did, in this module's tests). Here the closure (with every input it captures) passes through
/// [`std::hint::black_box`] after the register is set, and the result before it is restored, so the work stays in
/// between. A result that is written to memory rather than returned must be reached from the returned value (return a
/// pointer to it), or be memory the caller already shares.
#[inline]
pub fn with_default_env<T>(f: impl FnOnce() -> T) -> T {
    let _g = FpGuard::new();
    let f = std::hint::black_box(f);
    std::hint::black_box(f())
}

/// For tests: turns a non-default environment on or off on the calling thread, as a misbehaving library might leave
/// it: flush-to-zero (and denormals-are-zero on x86-64), plus rounding toward zero if `round_toward_zero`. Not for use
/// in real code.
#[doc(hidden)]
pub fn set_non_default(on: bool, round_toward_zero: bool) {
    #[cfg(target_arch = "x86_64")]
    let bits: reg::Bits = (1 << 15) | (1 << 6) | if round_toward_zero { 3 << 13 } else { 0 };
    #[cfg(target_arch = "aarch64")]
    let bits: reg::Bits = (1 << 24) | if round_toward_zero { 3 << 22 } else { 0 };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let bits: reg::Bits = { let _ = round_toward_zero; 0 };
    let cur = reg::read();
    reg::write(if on { cur | bits } else { cur & !bits });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detmath::exp_f32;

    /// A value whose computation passes through a subnormal: e^-100 is about 3.7e-44, below f32's smallest normal.
    fn tiny() -> f32 {
        exp_f32(std::hint::black_box(-100.0))
    }

    #[test]
    fn flush_to_zero_changes_results_and_the_guard_undoes_it() {
        let want = tiny();
        assert!(want > 0.0 && !want.is_normal(), "e^-100 is subnormal");
        assert!(is_default());
        set_non_default(true, false);
        let flushed = tiny();
        let guarded = {
            let _g = FpGuard::new();
            assert!(is_default());
            tiny()
        };
        let restored = !is_default();
        set_non_default(false, false);
        if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            // The hazard is real: without the guard the bits differ...
            assert_eq!(flushed, 0.0);
            // ...and the caller's own setting is back after the guard.
            assert!(restored);
        }
        assert_eq!(guarded.to_bits(), want.to_bits());
        assert!(is_default());
    }

    #[test]
    fn sampling_is_the_same_in_a_non_default_environment() {
        // Logits 95 apart: the far one's weight e^-95 is subnormal, so the nucleus sum and the draw see it or not.
        let l = [0.0f32, -95.0, -95.5, -96.0, 1.0];
        let s = crate::Sampling { temperature: 1.0, top_k: 5, top_p: 1.0, seed: 3 };
        let run = || {
            let mut r = 7;
            let draws: Vec<u32> = (0..256).map(|_| crate::decode::sample_token(&l, &s, &mut r)).collect();
            (draws, crate::decode::log_prob(&l, 1).to_bits())
        };
        let want = run();
        set_non_default(true, true);
        let got = run();
        set_non_default(false, true);
        assert_eq!(got, want);
    }
}
