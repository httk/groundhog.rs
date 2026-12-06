//! One reply, streamed to the terminal: `cargo run --release --example complete -- model.gguf "Your question"`.

use std::io::Write;
use std::sync::Arc;

use groundhog::{Decoding, Message, Model, Session};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: complete <model.gguf> [question]")?;
    let question = args.next().unwrap_or_else(|| "Describe a lighthouse in two sentences.".into());

    let model = Arc::new(Model::load(&path, 2048)?);
    let mut session = Session::from_model(model.clone());
    let prompt = model.chat(&[Message::system("You are a helpful assistant."), Message::user(question)]);

    let reply = session.complete_streaming(&prompt, &Decoding::greedy(200), |piece| {
        print!("{piece}");
        std::io::stdout().flush().is_ok()
    })?;
    println!("\n\n[{} tokens, logit hash {:016x}]", reply.output.tokens.len(), reply.output.logit_hash);
    Ok(())
}
