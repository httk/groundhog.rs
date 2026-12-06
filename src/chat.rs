//! Chat prompts: messages rendered in a model family's template.

use crate::model::Arch;

/// Who says a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

/// One message of a conversation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Message {
        Message { role, content: content.into() }
    }
    pub fn system(content: impl Into<String>) -> Message {
        Message::new(Role::System, content)
    }
    pub fn user(content: impl Into<String>) -> Message {
        Message::new(Role::User, content)
    }
    pub fn assistant(content: impl Into<String>) -> Message {
        Message::new(Role::Assistant, content)
    }
}

/// How a conversation is written out as one prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChatTemplate {
    /// `<|im_start|>role\ncontent<|im_end|>\n` per message (Qwen2, SmolLM2).
    ChatMl,
    /// ChatML with Qwen3's reasoning turned off: the reply starts after an empty `<think>` block.
    ChatMlNoThink,
}

impl ChatTemplate {
    /// The template a model family is trained on.
    pub fn for_arch(arch: Arch) -> ChatTemplate {
        match arch {
            Arch::Qwen3 => ChatTemplate::ChatMlNoThink,
            Arch::Qwen2 | Arch::Llama => ChatTemplate::ChatMl,
        }
    }

    /// The prompt for `messages`; with `reply` it ends where the assistant's next message begins (what to generate
    /// after). A conversation that grows by appending messages renders to a growing string, so a [`Session`] reuses the
    /// earlier turns' evaluation (see [`Session::complete`]).
    ///
    /// [`Session`]: crate::Session
    /// [`Session::complete`]: crate::Session::complete
    pub fn render(self, messages: &[Message], reply: bool) -> String {
        let mut s = String::new();
        for m in messages {
            s.push_str("<|im_start|>");
            s.push_str(m.role.as_str());
            s.push('\n');
            s.push_str(&m.content);
            s.push_str("<|im_end|>\n");
        }
        if reply {
            s.push_str("<|im_start|>assistant\n");
            if self == ChatTemplate::ChatMlNoThink {
                s.push_str("<think>\n\n</think>\n\n");
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_matches_chat_prompt() {
        for arch in [Arch::Qwen2, Arch::Qwen3, Arch::Llama] {
            let m = [Message::system("Be brief."), Message::user("Name a moon.")];
            assert_eq!(ChatTemplate::for_arch(arch).render(&m, true), crate::chat_prompt(arch, "Be brief.", "Name a moon."));
            assert!(ChatTemplate::for_arch(arch).render(&m, false).starts_with(&crate::chat_prefix("Be brief.")));
        }
    }
}
