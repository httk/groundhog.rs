//! A multi-turn chat on stdin: `cargo run --release --example chat -- model.gguf [seed]`.
//!
//! Each turn re-renders the whole conversation; the session keeps the part it has already evaluated, so only the new
//! messages cost time. With the same seed and the same inputs the conversation comes out the same on every machine.

use std::io::{BufRead, Write};

use groundhog::{Decoding, Message, Model};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: chat <model.gguf> [seed]")?;
    let seed: u64 = args.next().map(|s| s.parse()).transpose()?.unwrap_or(1);

    let model = std::sync::Arc::new(Model::load(&path, 4096)?);
    let mut session = model.session();
    let mut history = vec![Message::system("You are a concise, friendly assistant.")];

    print!("> ");
    std::io::stdout().flush()?;
    for (turn, line) in std::io::stdin().lock().lines().enumerate() {
        history.push(Message::user(line?));
        // A seed per turn: the conversation as a whole stays reproducible.
        let reply = session.complete_streaming(&model.chat(&history), &Decoding::sampled(seed + turn as u64, 400), |p| {
            print!("{p}");
            std::io::stdout().flush().is_ok()
        })?;
        history.push(Message::assistant(reply.text));
        print!("\n> ");
        std::io::stdout().flush()?;
    }
    Ok(())
}
