//! One answer per seed, the same on every machine: `cargo run --release --example variants -- model.gguf`
//!
//! The shared prompt is evaluated once and the session cloned per seed (a clone copies the cache, not the work).

use groundhog::{generate_sampled, Message, Model, Sampling, Session};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: variants <model.gguf>")?;
    let model = std::sync::Arc::new(Model::load(&path, 512)?);
    let prompt = model.chat(&[
        Message::system("You are a helpful assistant. Answer with the list only, one item per line."),
        Message::user("Create a short shopping list for tacos."),
    ]);

    let mut base = Session::from_model(model.clone());
    let logits = base.prefill(&model.encode(&prompt))?;
    let stop = model.stop_tokens();

    for seed in 0..4u64 {
        let mut s = base.clone();
        let sampling = Sampling { temperature: 0.9, top_k: 40, top_p: 0.95, seed };
        let out = generate_sampled(&mut s, logits.clone(), &stop, 80, &sampling)?;
        let list = model.decode(&out.tokens[..out.tokens.len() - out.stopped as usize]);
        println!("seed {seed} (logits {:016x}):\n{}\n", out.logit_hash, list.trim());
    }
    Ok(())
}
