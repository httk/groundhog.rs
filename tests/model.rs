//! Reproducibility on a real model. Set `GROUNDHOG_TEST_MODEL` to a GGUF file to run these; without it they pass
//! without doing anything.

use std::sync::Arc;

use groundhog::{eval_batch, generate, Decoding, Kernel, Message, Model, Policy, Session};

fn model() -> Option<Arc<Model>> {
    let path = std::env::var("GROUNDHOG_TEST_MODEL").ok()?;
    Some(Arc::new(Model::load(path, 512).expect("load")))
}

fn pool(n: usize) -> Arc<rayon::ThreadPool> {
    Arc::new(rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap())
}

fn prompt(m: &Model) -> Vec<u32> {
    m.encode(&m.chat(&[Message::system("Answer briefly."), Message::user("Name three colours of the sea.")]))
}

#[test]
fn same_bits_on_every_kernel_thread_count_and_batch() {
    let Some(m) = model() else { return };
    let toks = prompt(&m);
    let stop = m.stop_tokens();
    let pol = Policy { max_tokens: 24, ..Policy::default() };
    let mut seen = None;
    for kernel in Kernel::available() {
        for threads in [1, 3] {
            for one_by_one in [false, true] {
                let mut s = Session::new(m.clone(), pool(threads), kernel);
                let mut logits = Vec::new();
                if one_by_one {
                    for t in &toks {
                        logits = s.eval(&[*t]).unwrap();
                    }
                } else {
                    logits = s.eval(&toks).unwrap();
                }
                let out = generate(&mut s, logits, &stop, &pol).unwrap();
                let got = (out.tokens.clone(), out.logit_hash);
                match &seen {
                    None => seen = Some(got),
                    Some(want) => assert_eq!(&got, want, "{} {threads} threads, one by one {one_by_one}", kernel.name()),
                }
            }
        }
    }
}

#[test]
fn prefix_reuse_and_batches_change_nothing() {
    let Some(m) = model() else { return };
    let text = m.chat(&[Message::system("Answer briefly."), Message::user("Name three colours of the sea.")]);
    let fresh = Session::from_model(m.clone()).complete(&text, &Decoding::sampled(7, 24)).unwrap();
    // A session that held another prompt with the same beginning.
    let mut s = Session::from_model(m.clone());
    s.prefill(&m.encode(&m.chat(&[Message::system("Answer briefly."), Message::user("Name a fish.")]))).unwrap();
    let reused = s.complete(&text, &Decoding::sampled(7, 24)).unwrap();
    assert_eq!((fresh.text.clone(), fresh.output.logit_hash), (reused.text, reused.output.logit_hash));
    assert_ne!(fresh.text, Session::from_model(m.clone()).complete(&text, &Decoding::sampled(8, 24)).unwrap().text);

    // Two sequences evaluated together give the bits each gives alone.
    let (a, b) = (prompt(&m), m.encode("The tide comes in"));
    let alone: Vec<Vec<f32>> = [&a, &b].iter().map(|t| Session::from_model(m.clone()).eval(t).unwrap()).collect();
    let (mut sa, mut sb) = (Session::from_model(m.clone()), Session::from_model(m.clone()));
    let both = eval_batch(&mut [&mut sa, &mut sb], &[&a, &b]).unwrap();
    for (x, y) in alone.iter().zip(&both) {
        assert!(x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()));
    }
}
