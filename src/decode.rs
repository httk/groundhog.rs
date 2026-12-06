//! The decoding policy: greedy (temperature 0), with near-tie handling as defence in depth. On the engine's own
//! bit-reproducible arithmetic greedy decoding alone is reproducible; the tie handling is for stock, non-reproducible
//! backends behind a [`LogitSource`] (it makes their output more stable) and costs almost nothing when no near tie occurs.
//!
//! Near tie: when the best two logits are closer than `tie_margin`, both continuations are expanded `lookahead` greedy
//! tokens and the one with the higher summed log-probability wins; if those sums are closer than `reject_margin` the
//! generation is rejected (the caller then tries its next prompt variant). Ties between equal logits go to the lower
//! token id.

use crate::detmath::exp_f32;
use crate::Error;

/// Anything that can append tokens and give the logits after the last one, and forget a suffix. [`Session`] is one;
/// wrap a session in your own source to add cancellation, deadlines, pacing or logging around every evaluation.
///
/// [`Session`]: crate::Session
pub trait LogitSource {
    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error>;
    fn len(&self) -> usize;
    fn truncate(&mut self, n: usize);
}

impl LogitSource for crate::model::Session {
    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        crate::model::Session::eval(self, tokens)
    }
    fn len(&self) -> usize {
        crate::model::Session::len(self)
    }
    fn truncate(&mut self, n: usize) {
        crate::model::Session::truncate(self, n)
    }
}

/// Greedy decoding with optional near-tie handling (see the module documentation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    pub max_tokens: usize,
    /// 0 turns near-tie handling off.
    pub tie_margin: f32,
    pub lookahead: usize,
    pub reject_margin: f32,
}

impl Default for Policy {
    fn default() -> Policy {
        Policy { max_tokens: 80, tie_margin: 0.0, lookahead: 4, reject_margin: 0.0 }
    }
}

/// The result of a generation.
#[derive(Clone, Debug, Default)]
pub struct Output {
    /// The generated tokens, the stop token included when there was one.
    pub tokens: Vec<u32>,
    /// Ended on a stop token (not on the length limit or by the caller).
    pub stopped: bool,
    /// FNV-1a over the bits of every logit vector seen on the chosen path (bit-identity check).
    pub logit_hash: u64,
    /// The smallest gap between the best two logits along the path.
    pub min_gap: f32,
    pub near_ties: u32,
}

/// Why a generation failed.
#[derive(Clone, Debug, PartialEq)]
pub enum GenError {
    /// A near tie that the lookahead could not separate (only with [`Policy::reject_margin`] above 0): the caller may
    /// try another prompt.
    Rejected { at: usize },
    /// The logit source failed.
    Engine(Error),
}

impl std::fmt::Display for GenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GenError::Rejected { at } => write!(f, "rejected: unresolved near tie at token {at}"),
            GenError::Engine(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for GenError {}

impl From<Error> for GenError {
    fn from(e: Error) -> GenError {
        GenError::Engine(e)
    }
}

/// FNV-1a over bytes, continuing from `h` (start from [`FNV0`]).
pub fn fnv(h: u64, bytes: &[u8]) -> u64 {
    let mut h = h;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
/// FNV-1a's offset basis.
pub const FNV0: u64 = 0xcbf2_9ce4_8422_2325;

fn hash_logits(h: u64, l: &[f32]) -> u64 {
    let mut h = h;
    for v in l {
        h = fnv(h, &v.to_bits().to_le_bytes());
    }
    h
}

/// (best, second) token ids; equal logits go to the lower id.
pub fn top2(l: &[f32]) -> (u32, u32) {
    let (mut a, mut b) = (0usize, usize::MAX);
    for i in 1..l.len() {
        if l[i] > l[a] {
            b = a;
            a = i;
        } else if b == usize::MAX || l[i] > l[b] {
            b = i;
        }
    }
    (a as u32, if b == usize::MAX { a as u32 } else { b as u32 })
}

/// `log softmax(l)[i]`, with detmath's exp and a sequential sum.
pub fn log_prob(l: &[f32], i: u32) -> f32 {
    crate::fpenv::with_default_env(|| log_prob_in(l, i))
}

fn log_prob_in(l: &[f32], i: u32) -> f32 {
    let mut mx = f32::NEG_INFINITY;
    for &v in l {
        if v > mx {
            mx = v;
        }
    }
    let mut s = 0.0f32;
    for &v in l {
        s += exp_f32(v - mx);
    }
    // ln(s) through ln on f64 in detmath, rounded once.
    (l[i as usize] - mx) - crate::detmath::ln_f64(s as f64) as f32
}

/// Greedy generation after a prompt already evaluated in `src` (`logits` are those after its last token).
pub fn generate(src: &mut impl LogitSource, logits: Vec<f32>, stop: &[u32], pol: &Policy) -> Result<Output, GenError> {
    generate_with(src, logits, stop, pol, |_| true)
}

/// [`generate`], calling `on_token` with every token as it is chosen (a stop token excepted); generation ends early
/// (not `stopped`) when it returns false. The callback does not change which tokens are chosen.
pub fn generate_with(
    src: &mut impl LogitSource,
    logits: Vec<f32>,
    stop: &[u32],
    pol: &Policy,
    on_token: impl FnMut(u32) -> bool,
) -> Result<Output, GenError> {
    crate::fpenv::with_default_env(|| generate_in(src, logits, stop, pol, on_token))
}

fn generate_in(
    src: &mut impl LogitSource,
    mut logits: Vec<f32>,
    stop: &[u32],
    pol: &Policy,
    mut on_token: impl FnMut(u32) -> bool,
) -> Result<Output, GenError> {
    let mut out = Output { min_gap: f32::INFINITY, logit_hash: FNV0, ..Default::default() };
    while out.tokens.len() < pol.max_tokens {
        out.logit_hash = hash_logits(out.logit_hash, &logits);
        let (a, b) = top2(&logits);
        let gap = logits[a as usize] - logits[b as usize];
        out.min_gap = out.min_gap.min(gap);
        let mut pick = a;
        if pol.tie_margin > 0.0 && gap < pol.tie_margin && pol.lookahead > 0 {
            out.near_ties += 1;
            let base = src.len();
            let mut score = [0.0f32; 2];
            for (k, &c) in [a, b].iter().enumerate() {
                let mut s = log_prob(&logits, c);
                let mut tok = c;
                for _ in 0..pol.lookahead {
                    if stop.contains(&tok) {
                        break;
                    }
                    let l = src.eval(&[tok]).map_err(GenError::Engine)?;
                    let (n, _) = top2(&l);
                    s += log_prob(&l, n);
                    tok = n;
                }
                src.truncate(base);
                score[k] = s;
            }
            if (score[0] - score[1]).abs() < pol.reject_margin {
                return Err(GenError::Rejected { at: out.tokens.len() });
            }
            pick = if score[1] > score[0] { b } else { a };
        }
        out.tokens.push(pick);
        if stop.contains(&pick) {
            out.stopped = true;
            break;
        }
        if !on_token(pick) {
            break;
        }
        logits = src.eval(&[pick]).map_err(GenError::Engine)?;
    }
    Ok(out)
}

/// Seeded sampling. On this engine the logits are the same bits on every machine, and everything below is a
/// written order of IEEE operations (`detmath`'s exp, sequential sums, a total order on candidates), so a seed gives the
/// same tokens everywhere, as greedy decoding does; the seed is what makes two requests with the same prompt differ.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// Divides the logits (clamped to at least 0.001).
    pub temperature: f32,
    /// Candidates kept: the `top_k` highest logits (ties to the lower id)...
    pub top_k: usize,
    /// ...cut further to the smallest prefix whose probability reaches `top_p`.
    pub top_p: f32,
    /// The random stream's start: same seed, same draws.
    pub seed: u64,
}

impl Sampling {
    /// Temperature 0.7, top-k 40, top-p 0.95 with `seed`.
    pub fn seeded(seed: u64) -> Sampling {
        Sampling { temperature: 0.7, top_k: 40, top_p: 0.95, seed }
    }
}

/// SplitMix64 step (the sampler's random numbers).
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// One token drawn from `l` under `s` with the random state `rng`.
pub fn sample_token(l: &[f32], s: &Sampling, rng: &mut u64) -> u32 {
    crate::fpenv::with_default_env(|| sample_token_in(l, s, rng))
}

fn sample_token_in(l: &[f32], s: &Sampling, rng: &mut u64) -> u32 {
    let k = s.top_k.clamp(1, l.len());
    // A total order: higher logit first, then lower id; the kept set and its order do not depend on the sort used.
    let order = |a: &u32, b: &u32| l[*b as usize].total_cmp(&l[*a as usize]).then(a.cmp(b));
    let mut ids: Vec<u32> = (0..l.len() as u32).collect();
    if k < ids.len() {
        ids.select_nth_unstable_by(k - 1, order);
        ids.truncate(k);
    }
    ids.sort_unstable_by(order);
    let mx = l[ids[0] as usize];
    let t = s.temperature.max(1e-3);
    let p: Vec<f32> = ids.iter().map(|i| exp_f32((l[*i as usize] - mx) / t)).collect();
    let total: f32 = p.iter().fold(0.0, |a, b| a + b);
    // Nucleus cut, sums in order.
    let mut keep = p.len();
    let mut acc = 0.0f32;
    for (i, v) in p.iter().enumerate() {
        acc += v;
        if acc >= s.top_p * total {
            keep = i + 1;
            break;
        }
    }
    let mass: f32 = p[..keep].iter().fold(0.0, |a, b| a + b);
    // 24 random bits: an exact f32 in [0, 1).
    let u = (splitmix(rng) >> 40) as f32 / (1u32 << 24) as f32 * mass;
    let mut acc = 0.0f32;
    for i in 0..keep {
        acc += p[i];
        if u < acc {
            return ids[i];
        }
    }
    ids[keep - 1]
}

/// Generation by seeded sampling after a prompt (as [`generate`], without the near-tie rule: a draw is not a
/// comparison of two noisy numbers).
pub fn generate_sampled(
    src: &mut impl LogitSource,
    logits: Vec<f32>,
    stop: &[u32],
    max_tokens: usize,
    s: &Sampling,
) -> Result<Output, GenError> {
    generate_sampled_with(src, logits, stop, max_tokens, s, |_| true)
}

/// [`generate_sampled`] with a callback per token, as in [`generate_with`].
pub fn generate_sampled_with(
    src: &mut impl LogitSource,
    logits: Vec<f32>,
    stop: &[u32],
    max_tokens: usize,
    s: &Sampling,
    on_token: impl FnMut(u32) -> bool,
) -> Result<Output, GenError> {
    crate::fpenv::with_default_env(|| generate_sampled_in(src, logits, stop, max_tokens, s, on_token))
}

fn generate_sampled_in(
    src: &mut impl LogitSource,
    mut logits: Vec<f32>,
    stop: &[u32],
    max_tokens: usize,
    s: &Sampling,
    mut on_token: impl FnMut(u32) -> bool,
) -> Result<Output, GenError> {
    let mut out = Output { min_gap: f32::INFINITY, logit_hash: FNV0, ..Default::default() };
    let mut rng = s.seed;
    while out.tokens.len() < max_tokens {
        out.logit_hash = hash_logits(out.logit_hash, &logits);
        let pick = sample_token(&logits, s, &mut rng);
        out.tokens.push(pick);
        if stop.contains(&pick) {
            out.stopped = true;
            break;
        }
        if !on_token(pick) {
            break;
        }
        logits = src.eval(&[pick]).map_err(GenError::Engine)?;
    }
    Ok(out)
}

/// SHA-256 (FIPS 180-4), for model file identities in cache keys (`sha256(&mut File::open(path)?)`).
pub fn sha256(data: &mut impl std::io::Read) -> std::io::Result<[u8; 32]> {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let block = |h: &mut [u32; 8], b: &[u8]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut bb, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & bb) ^ (a & c) ^ (bb & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = bb;
            bb = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, bb, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    };
    let mut buf = vec![0u8; 1 << 20];
    let mut fill = 0usize;
    let mut total = 0u64;
    loop {
        let n = data.read(&mut buf[fill..])?;
        fill += n;
        total += n as u64;
        let whole = fill / 64 * 64;
        for c in buf[..whole].chunks_exact(64) {
            block(&mut h, c);
        }
        buf.copy_within(whole..fill, 0);
        fill -= whole;
        if n == 0 {
            break;
        }
    }
    let mut tail = buf[..fill].to_vec();
    tail.push(0x80);
    while tail.len() % 64 != 56 {
        tail.push(0);
    }
    tail.extend((total * 8).to_be_bytes());
    for c in tail.chunks_exact(64) {
        block(&mut h, c);
    }
    let mut out = [0u8; 32];
    for (i, v) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&v.to_be_bytes());
    }
    Ok(out)
}

/// Lower-case hexadecimal.
pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_vectors() {
        assert_eq!(
            hex(&sha256(&mut &b"abc"[..]).unwrap()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let long = vec![b'a'; 1_000_000];
        assert_eq!(
            hex(&sha256(&mut &long[..]).unwrap()),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn sampling_is_seeded() {
        let l: Vec<f32> = (0..50).map(|i| ((i * 37) % 11) as f32 * 0.3).collect();
        let s = Sampling { temperature: 0.8, top_k: 10, top_p: 0.95, seed: 0 };
        let draw = |seed: u64| {
            let mut r = seed;
            (0..64).map(|_| sample_token(&l, &s, &mut r)).collect::<Vec<u32>>()
        };
        assert_eq!(draw(1), draw(1));
        assert_ne!(draw(1), draw(2));
        // Only the ten best (logit 3.0: ids with i*37 % 11 == 10, then 2.7 ...) can be drawn.
        let mut best: Vec<u32> = (0..50).collect();
        best.sort_by(|a, b| l[*b as usize].total_cmp(&l[*a as usize]).then(a.cmp(b)));
        assert!(draw(3).iter().all(|t| best[..10].contains(t)));
        // Temperature near zero draws only among the best logits.
        let mut r = 9;
        let t = sample_token(&l, &Sampling { temperature: 1e-4, ..s }, &mut r);
        assert_eq!(l[t as usize], l[best[0] as usize]);
    }

    #[test]
    fn ties_go_to_the_lower_id() {
        assert_eq!(top2(&[1.0, 3.0, 3.0, 2.0]), (1, 2));
        assert_eq!(top2(&[5.0, 1.0]), (0, 1));
    }

    /// A toy source: logits depend on the last token and the length.
    struct Toy(Vec<u32>);
    impl LogitSource for Toy {
        fn eval(&mut self, t: &[u32]) -> Result<Vec<f32>, Error> {
            self.0.extend_from_slice(t);
            let last = *self.0.last().unwrap();
            Ok((0..8).map(|i| if i == (last + 1) % 8 { 2.0 } else if i == (last + 2) % 8 { 1.95 } else { 0.0 }).collect())
        }
        fn len(&self) -> usize {
            self.0.len()
        }
        fn truncate(&mut self, n: usize) {
            self.0.truncate(n)
        }
    }

    #[test]
    fn near_ties_look_ahead_or_reject() {
        let mut s = Toy(vec![]);
        let l = s.eval(&[0]).unwrap();
        let plain = generate(&mut s, l.clone(), &[7], &Policy { max_tokens: 10, ..Default::default() }).unwrap();
        assert_eq!(plain.tokens, [1, 2, 3, 4, 5, 6, 7]);
        let mut s = Toy(vec![0]);
        let pol = Policy { max_tokens: 10, tie_margin: 0.1, lookahead: 2, reject_margin: 0.0 };
        let la = generate(&mut s, l.clone(), &[7], &pol).unwrap();
        assert!(la.near_ties > 0);
        assert_eq!(s.len(), 1 + la.tokens.len() - la.stopped as usize);
        let mut s = Toy(vec![0]);
        let pol = Policy { max_tokens: 10, tie_margin: 0.1, lookahead: 2, reject_margin: 1.0 };
        assert!(matches!(generate(&mut s, l, &[7], &pol), Err(GenError::Rejected { at: 0 })));
    }
}
