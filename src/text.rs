//! Incremental text from tokens.

/// Turns a stream of token bytes into text as it arrives. A token may end inside a multi-byte character; the
/// incomplete tail is held until the next token completes it. Invalid bytes become U+FFFD, as in
/// [`Tokenizer::decode`](crate::tokenizer::Tokenizer::decode), so the pieces always add up to the decoded text.
#[derive(Clone, Debug, Default)]
pub struct TextStream {
    pending: Vec<u8>,
}

impl TextStream {
    pub fn new() -> TextStream {
        TextStream::default()
    }

    /// Adds bytes and returns the text they complete (possibly empty).
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let ok = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..ok]).unwrap());
                    match e.error_len() {
                        // An incomplete character at the end: wait for more bytes.
                        None => {
                            self.pending.drain(..ok);
                            return out;
                        }
                        Some(n) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..ok + n);
                        }
                    }
                }
            }
        }
    }

    /// Ends the stream: whatever is held, as text.
    pub fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_add_up() {
        let text = "Grüße, 東京 🚀!".as_bytes();
        for cut in 1..5 {
            let mut t = TextStream::new();
            let mut s = String::new();
            for c in text.chunks(cut) {
                s += &t.push(c);
            }
            s += &t.finish();
            assert_eq!(s, "Grüße, 東京 🚀!");
        }
        let bad = [b'a', 0xff, b'b', 0xe6, 0x9d];
        let mut t = TextStream::new();
        let s = t.push(&bad) + &t.finish();
        assert_eq!(s, String::from_utf8_lossy(&bad));
    }
}
