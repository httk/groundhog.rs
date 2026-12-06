# groundhog

**Bit-reproducible LLM inference for GGUF models, in pure Rust, on the CPU.**

The same model, prompt and seed give the same text, bit for bit, on every machine: x86 with or without AVX2 or
AVX-VNNI, ARM with or without dot-product instructions, any thread count, any batch size. Every day is the same day.

So generated text can work like the output of a seeded random number generator: procedural content (names,
descriptions, dialogue) can be regenerated from its seed on any machine instead of being shipped or saved, a test can
assert an exact model output, and a cache can be keyed on the prompt alone.

Stock inference engines don't give this. Their SIMD paths, thread splits and fused multiply-adds round differently
from machine to machine, and greedy decoding magnifies the smallest difference into a different text.

## How

- **Weights and activations are 8-bit blocks** (llama.cpp's Q8_0 layout). A block's dot product is an exact integer
  sum, so every SIMD kernel returns the same integers.
- **Every float reduction runs in one written order.** Rust never fuses a multiply and an add on its own, and the
  code never asks it to.
- **Transcendental functions are the crate's own** (`detmath`: exp, ln, pow, sin/cos), built from basic IEEE
  operations, not the platform's libm.
- **Threads split only independent outputs** (matrix rows, attention heads), never a sum, so the thread count and the
  batch size cannot change a result.
- **The floating-point environment is pinned.** Another library in the process (C code built with `-ffast-math`, an
  audio or ML runtime) can switch a thread to flush-to-zero or another rounding mode. Every thread doing groundhog's
  work computes in the default environment for the duration of that work and gets its own setting back afterwards
  (`fpenv`). Measured cost: none.
- **Sampling is seeded** (SplitMix64), with a total order on candidates and sums in order, so a seed draws the same
  tokens everywhere.

The cost: it is slower than llama.cpp, and other quantisations are converted to 8 bits on load, so Q4 files take Q8
memory.

## Supported models

| | |
|---|---|
| Architectures (`general.architecture`) | `qwen2` (Qwen2, Qwen2.5), `qwen3` (Qwen3, reasoning off), `llama` with a GPT-2 style BPE vocabulary (SmolLM, SmolLM2) |
| Tokenizer | byte-level BPE (`tokenizer.ggml.model = gpt2`), pre-tokenisers `qwen2`, `smollm`, `gpt-2` |
| Weight types | F32, F16, BF16, Q8_0 (used as they are); Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K (dequantised exactly as ggml's reference code does, then requantised to Q8_0) |
| Chat template | ChatML (Qwen3 with an empty `<think>` block) |

Tested with Qwen2.5-0.5B-Instruct (Q8_0 and Q4_K_M), Qwen3-0.6B and Qwen3-1.7B (Q8_0). Not supported yet: Llama 2/3
and Mistral vocabularies (SentencePiece, `llama-bpe`), Gemma, Phi, MoE models and IQ quantisations. Run the `inspect`
example on a file to see whether it loads.

## Use

```toml
[dependencies]
groundhog = { git = "https://github.com/httk/groundhog.rs" }
```

### A reply

```rust
use std::sync::Arc;
use groundhog::{Decoding, Message, Model, Session};

let model = Arc::new(Model::load("qwen2.5-0.5b-instruct-q8_0.gguf", 2048)?);
let mut session = Session::from_model(model.clone());

let prompt = model.chat(&[
    Message::system("You are a helpful assistant."),
    Message::user("What is a groundhog?"),
]);
let reply = session.complete(&prompt, &Decoding::greedy(200))?;
println!("{}", reply.text);
// The same on every machine, down to the hash of every logit computed along the way:
println!("{:016x}", reply.output.logit_hash);
```

### Streaming, and stopping early

```rust
let reply = session.complete_streaming(&prompt, &Decoding::sampled(42, 400), |piece| {
    print!("{piece}");
    true // return false to stop
})?;
```

### A chat that only pays for what is new

`Session::complete` and `Session::prefill` keep the longest prefix of the new prompt that the session already holds,
and evaluate only the rest. A conversation re-rendered every turn costs only its new messages. Reusing the prefix
gives the same bits as evaluating from scratch.

```rust
let mut history = vec![Message::system("Be concise.")];
for (turn, question) in ["Hi!", "What is 2+2?", "And times three?"].iter().enumerate() {
    history.push(Message::user(*question));
    let reply = session.complete(&model.chat(&history), &Decoding::sampled(turn as u64, 300))?;
    history.push(Message::assistant(reply.text));
}
```

### One answer per seed

Evaluate the shared prompt once and clone the session per seed. A clone copies the cache, not the work.

```rust
use groundhog::{generate_sampled, Sampling};

let prompt = model.chat(&[
    Message::system("You are a helpful assistant. Answer with the list only, one item per line."),
    Message::user("Create a short shopping list for tacos."),
]);
let mut base = Session::from_model(model.clone());
let logits = base.prefill(&model.encode(&prompt))?;
let stop = model.stop_tokens();

for seed in 0..4 {
    let mut s = base.clone();
    let sampling = Sampling { temperature: 0.9, top_k: 40, top_p: 0.95, seed };
    let out = generate_sampled(&mut s, logits.clone(), &stop, 80, &sampling)?;
    println!("seed {seed}:\n{}\n", model.decode(&out.tokens[..out.tokens.len() - out.stopped as usize]));
}
```

### Many sequences at once

A decoding step is bound by reading the weights. `eval_batch` reads them once for several sequences and still gives
each sequence the bits it would get alone.

```rust
use groundhog::eval_batch;

let (ta, tb) = (model.encode("Once upon"), model.encode("The tide"));
let (mut a, mut b) = (model.session(), model.session());
let logits = eval_batch(&mut [&mut a, &mut b], &[&ta, &tb])?; // logits[0] after "upon", logits[1] after "tide"
```

### Cancellation, deadlines, pacing

The generation functions take any `LogitSource`. Wrap a `Session` to check a flag or a clock before every evaluation.
An error raised there ends the generation as `GenError::Engine(Error::Other(..))`.

```rust
use groundhog::{generate, Error, LogitSource, Policy, Session};

struct Deadline<'a> { s: &'a mut Session, until: std::time::Instant }

impl LogitSource for Deadline<'_> {
    fn eval(&mut self, t: &[u32]) -> Result<Vec<f32>, Error> {
        if std::time::Instant::now() > self.until { return Err("deadline".into()); }
        self.s.eval(t)
    }
    fn len(&self) -> usize { self.s.len() }
    fn truncate(&mut self, n: usize) { self.s.truncate(n) }
}
```

### Your own thread pool

`Session::from_model` evaluates on a shared pool with one thread per core. To control the threads (how many, their
names, their OS priority), build a rayon pool (re-exported as `groundhog::rayon`) and pass it in. Results are the same bits on any pool, of any size, and
`Session::set_pool` moves a session to another pool between evaluations.

```rust
use groundhog::{rayon, Kernel};

let pool = Arc::new(
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .thread_name(|i| format!("llm-{i}"))
        // .start_handler(|_| lower_priority_of_this_thread()) // e.g. so generation never competes with a UI
        .build()?,
);
let mut background = Session::new(model.clone(), pool, Kernel::detect());
```

### Greedy decoding near ties

`Policy { tie_margin, lookahead, reject_margin, .. }` handles near ties in greedy decoding. When the best two logits are
closer than `tie_margin`, it expands both continuations `lookahead` tokens ahead and keeps the likelier one. If they
are still closer than `reject_margin`, it rejects the generation. On this engine greedy decoding is reproducible
without it; the margin is for comparing against non-reproducible backends.

## Examples

```sh
cargo run --release --example inspect  -- model.gguf               # metadata, tensor types, does it load
cargo run --release --example complete -- model.gguf "Question?"   # one streamed reply
cargo run --release --example chat     -- model.gguf 7             # multi-turn chat on stdin, seed 7
cargo run --release --example variants -- model.gguf               # four shopping lists from four seeds
```

## Tests

`cargo test --release` runs the unit tests, including golden bits for `detmath` and checks of every quantisation
type against ggml's reference values. Set `GROUNDHOG_TEST_MODEL=path/to/model.gguf` to also check on a real model
that every kernel, thread count, batch size and prefix reuse gives identical bits. `GROUNDHOG_KERNEL=scalar|avx2|
avxvnni|neon|neondot` forces a kernel.

**Stability:** a change to any value `detmath`, the kernels or the decoder compute changes generated text. The
`golden_bits` test guards it. Such a change should come with a new minor version, so users can pin the texts they
depend on.

## Licence

MIT; see `LICENSE`.
