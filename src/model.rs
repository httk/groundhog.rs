//! The decoder of the Qwen2 / Qwen3 / Llama (SmolLM2) families, written so that its arithmetic is fully specified:
//! every float reduction runs in one fixed order (see `q8.rs` and `detmath::dot8`), elementwise operations are single
//! IEEE operations in a written order, and the transcendental functions come from `detmath`. Threads split work only by
//! independent outputs (matrix rows, attention heads), never inside a sum, so the thread count and the batch size (how
//! many tokens are evaluated at once) do not change any result.

use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use rayon::ThreadPool;

use crate::fpenv::with_default_env;
use crate::detmath::{dot8, exp_f32, pow_f64, silu_f32, sin_cos_f64, sumsq8};
use crate::gguf::{DType, Gguf};
use crate::q8::{quantize, Kernel, Q8Rows, QK};
use crate::tokenizer::Tokenizer;
use crate::Error;

/// The model families this crate runs (GGUF `general.architecture` `qwen2`, `qwen3`, `llama`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Qwen2,
    Qwen3,
    Llama,
}

/// A model's shape, read from its GGUF metadata.
#[derive(Clone, Debug)]
pub struct Config {
    pub arch: Arch,
    pub n_layer: usize,
    pub d_model: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub eps: f32,
    pub rope_base: f64,
    pub rope_neox: bool,
    pub n_vocab: usize,
    pub ctx_max: usize,
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: Q8Rows,
    wk: Q8Rows,
    wv: Q8Rows,
    wo: Q8Rows,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    w_gate: Q8Rows,
    w_up: Q8Rows,
    w_down: Q8Rows,
}

/// A loaded model: weights (as 8-bit blocks), tokenizer and RoPE tables. Immutable; share it with `Arc` between sessions
/// and threads.
pub struct Model {
    pub cfg: Config,
    pub tokenizer: Tokenizer,
    pub name: String,
    tok_embd: Q8Rows,
    output: Option<Q8Rows>,
    out_norm: Vec<f32>,
    layers: Vec<Layer>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

fn matrix(g: &Gguf, name: &str) -> Result<Q8Rows, Error> {
    let (info, dt, raw) = g.raw(name)?;
    if info.dims.len() != 2 {
        return Err(Error::Format(format!("{name}: not a matrix")));
    }
    let (cols, rows) = (info.dims[0] as usize, info.dims[1] as usize);
    if cols % QK != 0 {
        return Err(Error::Unsupported(format!("{name}: {cols} columns, not a multiple of {QK}")));
    }
    Ok(match dt {
        DType::Q8_0 => Q8Rows::from_q8_0(rows, cols, &raw),
        _ => {
            drop(raw);
            Q8Rows::from_f32(rows, cols, &g.f32s(name)?)
        }
    })
}

fn opt_vec(g: &Gguf, name: &str) -> Result<Option<Vec<f32>>, Error> {
    if g.tensors.contains_key(name) {
        Ok(Some(g.f32s(name)?))
    } else {
        Ok(None)
    }
}

impl Model {
    /// Loads a GGUF model. `ctx_max` bounds the positions (prompt plus output) a session can hold (it is also capped at
    /// the model's training context).
    pub fn load(path: impl AsRef<Path>, ctx_max: usize) -> Result<Model, Error> {
        Model::from_gguf(&Gguf::open(path)?, ctx_max)
    }

    /// Builds a model from an opened GGUF file.
    pub fn from_gguf(g: &Gguf, ctx_max: usize) -> Result<Model, Error> {
        with_default_env(|| Model::from_gguf_in(g, ctx_max))
    }

    fn from_gguf_in(g: &Gguf, ctx_max: usize) -> Result<Model, Error> {
        let a = g.s("general.architecture")?.to_string();
        let arch = match a.as_str() {
            "qwen2" => Arch::Qwen2,
            "qwen3" => Arch::Qwen3,
            "llama" => Arch::Llama,
            _ => return Err(Error::Unsupported(format!("architecture {a}"))),
        };
        let k = |s: &str| format!("{a}.{s}");
        let d_model = g.u(&k("embedding_length"))? as usize;
        let n_head = g.u(&k("attention.head_count"))? as usize;
        let n_kv = g.u(&k("attention.head_count_kv")).unwrap_or(n_head as u64) as usize;
        let head_dim = g.u(&k("attention.key_length")).map(|v| v as usize).unwrap_or(d_model / n_head);
        let ctx_train = g.u(&k("context_length")).unwrap_or(2048) as usize;
        let cfg = Config {
            arch,
            n_layer: g.u(&k("block_count"))? as usize,
            d_model,
            n_head,
            n_kv,
            head_dim,
            d_ff: g.u(&k("feed_forward_length"))? as usize,
            eps: g.f(&k("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6) as f32,
            rope_base: g.f(&k("rope.freq_base")).unwrap_or(10000.0),
            rope_neox: arch != Arch::Llama,
            n_vocab: 0,
            ctx_max: ctx_max.min(ctx_train),
        };
        if n_head % n_kv != 0 || head_dim % 2 != 0 || head_dim % 8 != 0 {
            return Err(Error::Unsupported("head layout".into()));
        }
        let tokenizer = Tokenizer::from_gguf(g)?;
        let tok_embd = matrix(g, "token_embd.weight")?;
        let output = if g.tensors.contains_key("output.weight") { Some(matrix(g, "output.weight")?) } else { None };
        let out_norm = g.f32s("output_norm.weight")?;
        let mut layers = Vec::new();
        for l in 0..cfg.n_layer {
            let n = |s: &str| format!("blk.{l}.{s}");
            layers.push(Layer {
                attn_norm: g.f32s(&n("attn_norm.weight"))?,
                wq: matrix(g, &n("attn_q.weight"))?,
                wk: matrix(g, &n("attn_k.weight"))?,
                wv: matrix(g, &n("attn_v.weight"))?,
                wo: matrix(g, &n("attn_output.weight"))?,
                bq: opt_vec(g, &n("attn_q.bias"))?,
                bk: opt_vec(g, &n("attn_k.bias"))?,
                bv: opt_vec(g, &n("attn_v.bias"))?,
                q_norm: opt_vec(g, &n("attn_q_norm.weight"))?,
                k_norm: opt_vec(g, &n("attn_k_norm.weight"))?,
                ffn_norm: g.f32s(&n("ffn_norm.weight"))?,
                w_gate: matrix(g, &n("ffn_gate.weight"))?,
                w_up: matrix(g, &n("ffn_up.weight"))?,
                w_down: matrix(g, &n("ffn_down.weight"))?,
            });
        }
        let mut cfg = cfg;
        cfg.n_vocab = output.as_ref().unwrap_or(&tok_embd).rows;
        // RoPE: angle(pos, i) = pos * base^(-2i/d), in f64 with detmath, rounded once to f32.
        let half = cfg.head_dim / 2;
        let mut rope_cos = vec![0.0f32; cfg.ctx_max * half];
        let mut rope_sin = vec![0.0f32; cfg.ctx_max * half];
        let inv: Vec<f64> =
            (0..half).map(|i| pow_f64(cfg.rope_base, -((2 * i) as f64) / cfg.head_dim as f64)).collect();
        for p in 0..cfg.ctx_max {
            for i in 0..half {
                let (s, c) = sin_cos_f64(p as f64 * inv[i]);
                rope_cos[p * half + i] = c as f32;
                rope_sin[p * half + i] = s as f32;
            }
        }
        let name = g.s("general.name").unwrap_or("").to_string();
        Ok(Model { cfg, tokenizer, name, tok_embd, output, out_norm, layers, rope_cos, rope_sin })
    }

    fn out_matrix(&self) -> &Q8Rows {
        self.output.as_ref().unwrap_or(&self.tok_embd)
    }
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mean = sumsq8(x) / x.len() as f32;
    let s = 1.0 / (mean + eps).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] * s) * w[i];
    }
}

fn rope(v: &mut [f32], cos: &[f32], sin: &[f32], neox: bool) {
    let half = v.len() / 2;
    for i in 0..half {
        let (a, b) = if neox { (i, i + half) } else { (2 * i, 2 * i + 1) };
        let (x0, x1) = (v[a], v[b]);
        v[a] = x0 * cos[i] - x1 * sin[i];
        v[b] = x0 * sin[i] + x1 * cos[i];
    }
}

/// One evaluation context: the key/value cache of one token sequence. Cloning a session copies its cache, which is
/// how a shared prompt prefix is evaluated once and reused.
pub struct Session {
    pub model: Arc<Model>,
    pool: Arc<ThreadPool>,
    kernel: Kernel,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
    tokens: Vec<u32>,
}

impl Clone for Session {
    fn clone(&self) -> Session {
        let kvd = self.model.cfg.n_kv * self.model.cfg.head_dim;
        let cut = |c: &Vec<Vec<f32>>| {
            c.iter()
                .map(|l| {
                    let mut v = Vec::with_capacity(l.capacity());
                    v.extend_from_slice(&l[..self.len * kvd]);
                    v
                })
                .collect()
        };
        Session {
            model: self.model.clone(),
            pool: self.pool.clone(),
            kernel: self.kernel,
            k: cut(&self.k),
            v: cut(&self.v),
            len: self.len,
            tokens: self.tokens.clone(),
        }
    }
}

impl Session {
    /// An empty session evaluating on `pool` with `kernel`. [`Session::from_model`] picks both for you.
    pub fn new(model: Arc<Model>, pool: Arc<ThreadPool>, kernel: Kernel) -> Session {
        let n = model.cfg.n_layer;
        Session { model, pool, kernel, k: vec![Vec::new(); n], v: vec![Vec::new(); n], len: 0, tokens: Vec::new() }
    }

    /// An empty session on the shared [`default_pool`] with the fastest kernel this CPU has ([`Kernel::detect`]).
    pub fn from_model(model: Arc<Model>) -> Session {
        Session::new(model, default_pool(), Kernel::detect())
    }

    /// The tokens evaluated so far.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The number of positions held.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn capacity(&self) -> usize {
        self.model.cfg.ctx_max
    }
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }
    pub fn pool(&self) -> Arc<ThreadPool> {
        self.pool.clone()
    }
    /// Evaluates on another pool from now on. Threads split only independent outputs, so the bits do not depend
    /// on the pool's size (the golden test checks 1 to 5 threads).
    pub fn set_pool(&mut self, pool: Arc<ThreadPool>) {
        self.pool = pool;
    }

    /// Forgets every position from `n` on.
    pub fn truncate(&mut self, n: usize) {
        let n = n.min(self.len);
        self.tokens.truncate(n);
        let kvd = self.model.cfg.n_kv * self.model.cfg.head_dim;
        for l in 0..self.k.len() {
            self.k[l].truncate(n * kvd);
            self.v[l].truncate(n * kvd);
        }
        self.len = n;
    }

    /// Appends `tokens` and returns the logits after the last one. Evaluating a sequence in one call or in several
    /// gives the same bits.
    pub fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        Ok(eval_batch(&mut [self], &[tokens])?.pop().unwrap())
    }
}

/// Batched decoding. Appends `tokens[i]` to `sessions[i]` (any number of tokens each, at least one) and
/// returns each sequence's logits after its last token. The weights are read once for all the sequences' tokens (every
/// matrix product takes the batch's activations together), which is what makes decoding several sequences in
/// lock-step cheaper than one after another: a decoding step is bound by reading the weights. Each output element is
/// still one `Kernel::dot` of the same weight row and the same activation, attention runs per sequence over its own
/// cache, and every elementwise step is per token, so each sequence's results are the same bits as evaluating it alone
/// (`Session::eval` is this function with one sequence). The sessions
/// must share one model; the first one's pool and kernel do the work.
pub fn eval_batch(sessions: &mut [&mut Session], tokens: &[&[u32]]) -> Result<Vec<Vec<f32>>, Error> {
    // The caller's thread here, each pool task in `eval_batch_in` and `matmul`: see `fpenv`. The sessions' caches are
    // reached from the result's side: they are the caller's memory, written before the environment is restored.
    with_default_env(|| eval_batch_in(sessions, tokens))
}

fn eval_batch_in(sessions: &mut [&mut Session], tokens: &[&[u32]]) -> Result<Vec<Vec<f32>>, Error> {
    let ns = sessions.len();
    if ns == 0 || ns != tokens.len() {
        return Err(Error::InvalidInput("eval: one token list per session".into()));
    }
    let m = sessions[0].model.clone();
    let c = &m.cfg;
    for (s, toks) in sessions.iter().zip(tokens) {
        if !Arc::ptr_eq(&s.model, &m) {
            return Err(Error::InvalidInput("eval: sessions of different models".into()));
        }
        if toks.is_empty() {
            return Err(Error::InvalidInput("eval: no tokens".into()));
        }
        if s.len + toks.len() > c.ctx_max {
            return Err(Error::ContextFull { len: s.len, add: toks.len(), max: c.ctx_max });
        }
    }
    let (d, hd, nh, nkv) = (c.d_model, c.head_dim, c.n_head, c.n_kv);
    let (qd, kvd, half) = (nh * hd, nkv * hd, hd / 2);
    // Row r of the batch is token `owner[r].1` of sequence `owner[r].0`, at position `pos[r]`.
    let mut owner = vec![];
    let mut pos = vec![];
    let mut start = vec![];
    for (si, toks) in tokens.iter().enumerate() {
        start.push(owner.len());
        for ti in 0..toks.len() {
            owner.push((si, ti));
            pos.push(sessions[si].len + ti);
        }
    }
    let t = owner.len();
    let mut x = vec![0.0f32; t * d];
    for (r, &(si, ti)) in owner.iter().enumerate() {
        let tok = tokens[si][ti];
        if tok as usize >= m.tok_embd.rows {
            return Err(Error::InvalidInput(format!("eval: token {tok} out of range")));
        }
        m.tok_embd.dequant_row(tok as usize, &mut x[r * d..(r + 1) * d]);
    }
    let (pool, kernel) = (sessions[0].pool.clone(), sessions[0].kernel);
    let mm = |w: &Q8Rows, xq: &[i8], xd: &[f32], t: usize| matmul(&pool, kernel, w, xq, xd, t);
    let mut h = vec![0.0f32; t * d];
    let scale = 1.0f32 / (hd as f32).sqrt();
    for (li, l) in m.layers.iter().enumerate() {
        for r in 0..t {
            rmsnorm(&x[r * d..(r + 1) * d], &l.attn_norm, c.eps, &mut h[r * d..(r + 1) * d]);
        }
        let (hq, hdq) = quant(&h);
        let mut q = mm(&l.wq, &hq, &hdq, t);
        let mut k = mm(&l.wk, &hq, &hdq, t);
        let mut v = mm(&l.wv, &hq, &hdq, t);
        for (buf, bias, n) in [(&mut q, &l.bq, qd), (&mut k, &l.bk, kvd), (&mut v, &l.bv, kvd)] {
            if let Some(b) = bias {
                for r in 0..t {
                    for j in 0..n {
                        buf[r * n + j] += b[j];
                    }
                }
            }
        }
        let mut tmp = vec![0.0f32; hd];
        for r in 0..t {
            let p = pos[r];
            let (cs, sn) = (&m.rope_cos[p * half..(p + 1) * half], &m.rope_sin[p * half..(p + 1) * half]);
            for hh in 0..nh {
                let s = &mut q[r * qd + hh * hd..r * qd + (hh + 1) * hd];
                if let Some(w) = &l.q_norm {
                    tmp.copy_from_slice(s);
                    rmsnorm(&tmp, w, c.eps, s);
                }
                rope(s, cs, sn, c.rope_neox);
            }
            for hh in 0..nkv {
                let s = &mut k[r * kvd + hh * hd..r * kvd + (hh + 1) * hd];
                if let Some(w) = &l.k_norm {
                    tmp.copy_from_slice(s);
                    rmsnorm(&tmp, w, c.eps, s);
                }
                rope(s, cs, sn, c.rope_neox);
            }
        }
        for (si, s) in sessions.iter_mut().enumerate() {
            let (a, n) = (start[si], tokens[si].len());
            s.k[li].extend_from_slice(&k[a * kvd..(a + n) * kvd]);
            s.v[li].extend_from_slice(&v[a * kvd..(a + n) * kvd]);
        }
        // Attention: one task per (token, head), each with its own scores, softmax and weighted sum over its own
        // sequence's cache.
        let caches: Vec<(&[f32], &[f32])> = sessions.iter().map(|s| (&s.k[li][..], &s.v[li][..])).collect();
        let group = nh / nkv;
        let mut att = vec![0.0f32; t * qd];
        pool.install(|| {
            att.par_chunks_mut(hd).enumerate().for_each(|(idx, out)| {
                let _ = with_default_env(|| {
                let (r, hh) = (idx / nh, idx % nh);
                let (kc, vc) = caches[owner[r].0];
                let g = hh / group;
                let n = pos[r] + 1;
                let qh = &q[r * qd + hh * hd..r * qd + (hh + 1) * hd];
                let mut sc: Vec<f32> =
                    (0..n).map(|s| dot8(qh, &kc[s * kvd + g * hd..s * kvd + (g + 1) * hd]) * scale).collect();
                let mut mx = f32::NEG_INFINITY;
                for &s in &sc {
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum = 0.0f32;
                for s in sc.iter_mut() {
                    *s = exp_f32(*s - mx);
                    sum += *s;
                }
                let inv = 1.0 / sum;
                out.fill(0.0);
                for (s, &p) in sc.iter().enumerate() {
                    let w = p * inv;
                    let vs = &vc[s * kvd + g * hd..s * kvd + (g + 1) * hd];
                    for j in 0..hd {
                        out[j] += w * vs[j];
                    }
                }
                out.as_mut_ptr()
                });
            });
        });
        drop(caches);
        let (aq, ad) = quant(&att);
        let o = mm(&l.wo, &aq, &ad, t);
        for i in 0..t * d {
            x[i] += o[i];
        }
        for r in 0..t {
            rmsnorm(&x[r * d..(r + 1) * d], &l.ffn_norm, c.eps, &mut h[r * d..(r + 1) * d]);
        }
        let (hq, hdq) = quant(&h);
        let gt = mm(&l.w_gate, &hq, &hdq, t);
        let up = mm(&l.w_up, &hq, &hdq, t);
        let act: Vec<f32> = gt.iter().zip(&up).map(|(&g, &u)| silu_f32(g) * u).collect();
        let (aq, ad) = quant(&act);
        let dn = mm(&l.w_down, &aq, &ad, t);
        for i in 0..t * d {
            x[i] += dn[i];
        }
    }
    // The logits after each sequence's last token, the output matrix read once for all of them.
    let mut hn = vec![0.0f32; ns * d];
    for si in 0..ns {
        let r = start[si] + tokens[si].len() - 1;
        rmsnorm(&x[r * d..(r + 1) * d], &m.out_norm, c.eps, &mut hn[si * d..(si + 1) * d]);
    }
    for (si, s) in sessions.iter_mut().enumerate() {
        s.len += tokens[si].len();
        s.tokens.extend_from_slice(tokens[si]);
    }
    let (hq, hdq) = quant(&hn);
    let lg = mm(m.out_matrix(), &hq, &hdq, ns);
    let nv = m.out_matrix().rows;
    Ok((0..ns).map(|si| lg[si * nv..(si + 1) * nv].to_vec()).collect())
}

/// `y[t][r] = W[r] . x[t]` for `t` activations quantised in `xq`/`xd`; each element is one `Kernel::dot`.
fn matmul(pool: &ThreadPool, kern: Kernel, w: &Q8Rows, xq: &[i8], xd: &[f32], t: usize) -> Vec<f32> {
    let (rows, cols, nb) = (w.rows, w.cols, w.nb());
    let threads = pool.current_num_threads().max(1);
    let chunk = (rows / (threads * 8)).clamp(8, 512);
    let mut out_rt = vec![0.0f32; rows * t];
    pool.install(|| {
        out_rt.par_chunks_mut(chunk * t).enumerate().for_each(|(ci, oc)| {
            let _ = with_default_env(|| {
                let mut tmp = vec![0i32; nb];
                for (ri, orow) in oc.chunks_mut(t).enumerate() {
                    let (wq, wd) = w.row(ci * chunk + ri);
                    for (ti, o) in orow.iter_mut().enumerate() {
                        *o = kern.dot(wq, wd, &xq[ti * cols..(ti + 1) * cols], &xd[ti * nb..(ti + 1) * nb], &mut tmp);
                    }
                }
                oc.as_mut_ptr()
            });
        });
    });
    if t == 1 {
        return out_rt;
    }
    let mut out = vec![0.0f32; rows * t];
    for r in 0..rows {
        for ti in 0..t {
            out[ti * rows + r] = out_rt[r * t + ti];
        }
    }
    out
}

fn quant(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; x.len()];
    let mut d = vec![0.0f32; x.len() / QK];
    quantize(x, &mut q, &mut d);
    (q, d)
}

/// A pool shared by every [`Session::from_model`]: one normal-priority thread per available core, made on first use.
pub fn default_pool() -> Arc<ThreadPool> {
    static POOL: std::sync::OnceLock<Arc<ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(1, |n| n.get());
        Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .thread_name(|i| format!("groundhog-{i}"))
                .build()
                .expect("groundhog: thread pool"),
        )
    })
    .clone()
}
