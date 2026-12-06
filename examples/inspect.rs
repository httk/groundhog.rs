//! What is in a GGUF file, and can this crate run it: `cargo run --release --example inspect -- model.gguf`.

use groundhog::gguf::{Gguf, Value};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: inspect <model.gguf>")?;
    let g = Gguf::open(&path)?;
    let mut keys: Vec<_> = g.meta.iter().collect();
    keys.sort_by_key(|(k, _)| k.as_str());
    for (k, v) in keys {
        let shown = match v {
            Value::Arr(a) => format!("[{} values]", a.len()),
            Value::Str(s) if s.chars().count() > 80 => format!("{:?}...", s.chars().take(80).collect::<String>()),
            v => format!("{v:?}"),
        };
        println!("{k:48} {shown}");
    }
    let mut types = std::collections::BTreeMap::new();
    for name in g.tensors.keys() {
        let t = g.dtype(name).map(|d| format!("{d:?}")).unwrap_or_else(|e| e.to_string());
        *types.entry(t).or_insert(0) += 1;
    }
    println!("\ntensors by type: {types:?}");
    match groundhog::Model::from_gguf(&g, 256) {
        Ok(m) => println!("loads: {:?}, {} layers, d_model {}, vocabulary {}", m.cfg.arch, m.cfg.n_layer, m.cfg.d_model, m.cfg.n_vocab),
        Err(e) => println!("does not load: {e}"),
    }
    Ok(())
}
