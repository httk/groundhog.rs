//! The crate's error type.

use std::fmt;

/// Everything that can go wrong in this crate.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// A file could not be opened or read.
    Io(String),
    /// A GGUF file is malformed (truncated, inconsistent, missing a key or tensor).
    Format(String),
    /// A well-formed model this crate cannot run (architecture, tensor type, tokenizer).
    Unsupported(String),
    /// A session would hold more positions than its model's context allows.
    ContextFull { len: usize, add: usize, max: usize },
    /// A bad argument (an empty token list, a token outside the vocabulary, sessions of different models...).
    InvalidInput(String),
    /// An error raised by a caller's own [`LogitSource`](crate::LogitSource), such as a cancellation or a deadline.
    /// `String` and `&str` convert into it, so `?` and `.into()` work in such sources.
    Other(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(s) => write!(f, "io: {s}"),
            Error::Format(s) => write!(f, "gguf: {s}"),
            Error::Unsupported(s) => write!(f, "unsupported: {s}"),
            Error::ContextFull { len, add, max } => write!(f, "context full ({len} + {add} > {max})"),
            Error::InvalidInput(s) => write!(f, "invalid input: {s}"),
            Error::Other(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for Error {}

impl From<String> for Error {
    fn from(s: String) -> Error {
        Error::Other(s)
    }
}

impl From<&str> for Error {
    fn from(s: &str) -> Error {
        Error::Other(s.to_string())
    }
}

/// For code that keeps errors as strings.
impl From<Error> for String {
    fn from(e: Error) -> String {
        e.to_string()
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e.to_string())
    }
}
