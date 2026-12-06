//! # groundhog
//!
//! A small CPU-only inference engine for GGUF language models whose results are **the same bits on every machine**:
//! the same model and prompt give the same text on x86 with or without AVX2/VNNI, on ARM, with any thread count and
//! any batch size. Greedy decoding and seeded sampling are both reproducible, so generated text can be treated like
//! the output of a seeded random generator: computed again whenever it is needed instead of stored.
//!
//! How: weights and activations are 8-bit blocks whose dot products are exact integer sums, every float reduction runs
//! in one written order, there is no fused multiply-add, the transcendental functions are this crate's own
//! ([`detmath`]), threads split only independent outputs, never a sum, and every thread doing the work computes in the
//! default floating-point environment even if another library in the process changed it ([`fpenv`]).
//!
//! Model families: Qwen2 / Qwen2.5, Qwen3 and Llama-architecture models with a GPT-2 style byte-level BPE vocabulary
//! (SmolLM2). Weight types: F32, F16, BF16 and Q8_0 as they are; Q4_0, Q4_1, Q5_0, Q5_1 and Q2_K to Q6_K dequantised as
//! ggml does and requantised to 8 bits (see [`gguf::DType`]).
//!
//! ```no_run
//! use std::sync::Arc;
//! use groundhog::{Decoding, Message, Model, Session};
//!
//! let model = Arc::new(Model::load("qwen2.5-0.5b-instruct-q8_0.gguf", 2048)?);
//! let mut session = Session::from_model(model.clone());
//! let prompt = model.chat(&[Message::system("Answer in one line."), Message::user("Name a prime number.")]);
//! let reply = session.complete(&prompt, &Decoding::greedy(40))?;
//! println!("{}", reply.text);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod chat;
pub mod decode;
pub mod detmath;
mod error;
pub mod fpenv;
pub mod gguf;
pub mod model;
pub mod q8;
pub mod text;
pub mod tokenizer;

use std::sync::Arc;

pub use chat::{ChatTemplate, Message, Role};
pub use decode::{
    generate, generate_sampled, generate_sampled_with, generate_with, GenError, LogitSource, Output, Policy, Sampling,
};
pub use error::Error;
/// The thread-pool crate in this crate's API ([`Session::new`] takes a `rayon::ThreadPool`), re-exported so callers
/// build pools with the same version.
pub use rayon;
pub use model::{default_pool, eval_batch, Arch, Config, Model, Session};
pub use q8::Kernel;
pub use text::TextStream;
pub use tokenizer::Tokenizer;

/// The chat framing of a model family for one system and one user message, ending where the reply begins
/// (the same string as [`ChatTemplate::render`] gives).
pub fn chat_prompt(arch: Arch, system: &str, user: &str) -> String {
    let mut s = format!("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n");
    if arch == Arch::Qwen3 {
        // Qwen3's template with thinking turned off: an empty thought.
        s.push_str("<think>\n\n</think>\n\n");
    }
    s
}

/// The prefix of [`chat_prompt`] that does not depend on the user message (cacheable once per system prompt).
pub fn chat_prefix(system: &str) -> String {
    format!("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n")
}

/// The tokens that end a reply.
pub fn stop_tokens(m: &Model) -> Vec<u32> {
    ["<|im_end|>", "<|endoftext|>", "<|end_of_text|>"].iter().filter_map(|s| m.tokenizer.id(s)).collect()
}

/// How [`Session::complete`] chooses tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decoding {
    /// The most likely token every time.
    Greedy(Policy),
    /// Seeded random draws: a different seed gives a different (but equally reproducible) text.
    Sampled { sampling: Sampling, max_tokens: usize },
}

impl Decoding {
    /// Greedy decoding of at most `max_tokens` tokens.
    pub fn greedy(max_tokens: usize) -> Decoding {
        Decoding::Greedy(Policy { max_tokens, ..Policy::default() })
    }
    /// Sampling with [`Sampling::seeded`] (temperature 0.7, top-k 40, top-p 0.95) of at most `max_tokens` tokens.
    pub fn sampled(seed: u64, max_tokens: usize) -> Decoding {
        Decoding::Sampled { sampling: Sampling::seeded(seed), max_tokens }
    }
}

/// A generated reply.
#[derive(Clone, Debug, Default)]
pub struct Completion {
    /// The reply's text, without the stop token.
    pub text: String,
    /// Tokens, stop flag and the hash of every logit vector seen (equal hashes: bit-identical computation).
    pub output: Output,
}

impl Model {
    /// Text to tokens (special tokens such as `<|im_start|>` written literally are recognised).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }
    /// Tokens to text.
    pub fn decode(&self, tokens: &[u32]) -> String {
        self.tokenizer.decode(tokens)
    }
    /// The tokens that end a reply.
    pub fn stop_tokens(&self) -> Vec<u32> {
        stop_tokens(self)
    }
    /// The chat template this model's family is trained on.
    pub fn chat_template(&self) -> ChatTemplate {
        ChatTemplate::for_arch(self.cfg.arch)
    }
    /// A conversation as a prompt ending where the assistant's reply begins.
    pub fn chat(&self, messages: &[Message]) -> String {
        self.chat_template().render(messages, true)
    }
}

impl Session {
    /// Makes the session hold exactly `tokens` and returns the logits after the last one. The longest prefix the
    /// session already holds is kept and only the rest is evaluated, so successive prompts that share a beginning (a
    /// system prompt, earlier turns of a chat) cost only their new part. The result is the same bits as evaluating
    /// `tokens` in a fresh session.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        if tokens.is_empty() {
            return Err(Error::InvalidInput("prefill: no tokens".into()));
        }
        let held = self.tokens();
        let mut keep = held.iter().zip(tokens).take_while(|(a, b)| a == b).count();
        // At least one token is evaluated: that is where the logits come from.
        keep = keep.min(tokens.len() - 1);
        self.truncate(keep);
        self.eval(&tokens[keep..])
    }

    /// Generates a reply to `prompt`, the whole text before the reply (for example [`Model::chat`]'s). The session's
    /// cache is reused for the part of `prompt` it already holds ([`Session::prefill`]).
    pub fn complete(&mut self, prompt: &str, decoding: &Decoding) -> Result<Completion, GenError> {
        self.complete_streaming(prompt, decoding, |_| true)
    }

    /// [`Session::complete`], handing `on_text` each piece of text as it is generated; return false to stop early.
    pub fn complete_streaming(
        &mut self,
        prompt: &str,
        decoding: &Decoding,
        mut on_text: impl FnMut(&str) -> bool,
    ) -> Result<Completion, GenError> {
        let model = self.model.clone();
        let logits = self.prefill(&model.encode(prompt))?;
        let stop = model.stop_tokens();
        let mut stream = TextStream::new();
        let mut text = String::new();
        let mut on_token = |t: u32| {
            let piece = stream.push(&model.tokenizer.token_bytes(t));
            text.push_str(&piece);
            piece.is_empty() || on_text(&piece)
        };
        let output = match decoding {
            Decoding::Greedy(p) => generate_with(self, logits, &stop, p, &mut on_token)?,
            Decoding::Sampled { sampling, max_tokens } => {
                generate_sampled_with(self, logits, &stop, *max_tokens, sampling, &mut on_token)?
            }
        };
        let tail = stream.finish();
        if !tail.is_empty() {
            on_text(&tail);
            text.push_str(&tail);
        }
        Ok(Completion { text, output })
    }
}

impl Model {
    /// A new session on this model ([`Session::from_model`]).
    pub fn session(self: &Arc<Self>) -> Session {
        Session::from_model(self.clone())
    }
}
