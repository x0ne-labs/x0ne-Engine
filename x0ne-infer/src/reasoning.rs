//! Qwen3's thinking mode, asked per request: `chat_template_kwargs.enable_thinking`
//! (vLLM's and SGLang's field, the one Qwen's model cards show), off by default.
//!
//! Off, the prompt closes an empty `<think>` block, as Qwen3's template does with
//! `enable_thinking=False`, and the generated text is the answer. On, the block is
//! left to the model, and its text is split here: what lies between a leading
//! `<think>` and the first `</think>` is `reasoning_content`, the rest `content`,
//! each without its leading newlines. A text that does not open with `<think>`
//! is all `content`; one cut before `</think>` (`length`) is all reasoning.
//!
//! The split is one state machine, fed whole or piece by piece: a stream and a
//! whole answer of one text split it the same way, whatever its pieces.

use crate::wiped::{self, Text};

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

/// Where the split is in the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    /// Before the text has said whether it opens with `<think>`.
    Start,
    /// Inside the block; `fresh` while only newlines have come.
    Reasoning { fresh: bool },
    /// After `</think>`, or in a text that never opened the block.
    Content { fresh: bool },
}

/// The split of one generated text into reasoning and content, as it comes.
#[derive(Debug)]
pub struct ThinkSplit {
    at: At,
    /// Bytes that may begin `<think>` or `</think>`: never more than either.
    held: Text,
}

impl Default for ThinkSplit {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkSplit {
    pub fn new() -> Self {
        Self {
            at: At::Start,
            held: Text::default(),
        }
    }

    /// Splits `piece`, appending to `reasoning` and `content` what is final.
    pub fn feed(&mut self, piece: &str, reasoning: &mut Text, content: &mut Text) {
        wiped::push_str(&mut self.held, piece);
        loop {
            match self.at {
                At::Start => {
                    if self.held.starts_with(OPEN) {
                        self.held.replace_range(..OPEN.len(), "");
                        self.at = At::Reasoning { fresh: true };
                    } else if OPEN.starts_with(self.held.as_str()) {
                        return;
                    } else {
                        self.at = At::Content { fresh: true };
                    }
                }
                At::Reasoning { fresh } => {
                    let (end, closed) = match self.held.find(CLOSE) {
                        Some(at) => (at, true),
                        None => (self.held.len() - partial_close(&self.held), false),
                    };
                    let fresh = put(&self.held[..end], fresh, reasoning);
                    if closed {
                        self.held.replace_range(..end + CLOSE.len(), "");
                        self.at = At::Content { fresh: true };
                    } else {
                        self.held.replace_range(..end, "");
                        self.at = At::Reasoning { fresh };
                        return;
                    }
                }
                At::Content { fresh } => {
                    let fresh = put(&self.held, fresh, content);
                    self.held.clear();
                    self.at = At::Content { fresh };
                    return;
                }
            }
        }
    }

    /// The end of the text: what was held goes where it stood.
    pub fn finish(&mut self, reasoning: &mut Text, content: &mut Text) {
        match self.at {
            At::Start | At::Content { .. } => {
                let fresh = !matches!(self.at, At::Content { fresh: false });
                put(&self.held, fresh, content);
            }
            At::Reasoning { fresh } => {
                put(&self.held, fresh, reasoning);
            }
        }
        self.held.clear();
    }
}

/// The bytes at the end of `held` that may begin [`CLOSE`].
fn partial_close(held: &str) -> usize {
    (1..CLOSE.len())
        .rev()
        .find(|&n| {
            held.len() >= n
                && held.is_char_boundary(held.len() - n)
                && CLOSE.starts_with(&held[held.len() - n..])
        })
        .unwrap_or(0)
}

/// Appends `text` to `out`, its leading newlines dropped while `fresh`;
/// whether the section is still fresh after it.
fn put(text: &str, fresh: bool, out: &mut Text) -> bool {
    let text = if fresh {
        text.trim_start_matches('\n')
    } else {
        text
    };
    if text.is_empty() {
        return fresh;
    }
    wiped::push_str(out, text);
    false
}

/// `text` split whole: (reasoning, content).
pub fn split(text: &str) -> (Text, Text) {
    let (mut reasoning, mut content) = (Text::default(), Text::default());
    let mut s = ThinkSplit::new();
    s.feed(text, &mut reasoning, &mut content);
    s.finish(&mut reasoning, &mut content);
    (reasoning, content)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rule, written apart from the state machine.
    fn reference(text: &str) -> (String, String) {
        let strip = |s: &str| s.trim_start_matches('\n').to_string();
        match text.strip_prefix(OPEN) {
            None => (String::new(), strip(text)),
            Some(rest) => match rest.find(CLOSE) {
                None => (strip(rest), String::new()),
                Some(at) => (strip(&rest[..at]), strip(&rest[at + CLOSE.len()..])),
            },
        }
    }

    fn pieces(text: &str, cuts: &[usize]) -> (String, String) {
        let (mut r, mut c) = (Text::default(), Text::default());
        let mut s = ThinkSplit::new();
        let mut from = 0;
        for &to in cuts {
            s.feed(&text[from..to], &mut r, &mut c);
            from = to;
        }
        s.feed(&text[from..], &mut r, &mut c);
        s.finish(&mut r, &mut c);
        (r.to_string(), c.to_string())
    }

    #[test]
    fn qwen3s_block_is_reasoning_and_the_rest_the_answer() {
        let (r, c) = split("<think>\nLet me add 2 and 2.\n</think>\n\n4.");
        assert_eq!((r.as_str(), c.as_str()), ("Let me add 2 and 2.\n", "4."));
    }

    #[test]
    fn a_text_without_the_block_is_all_answer() {
        for text in ["4.", "\n\n4.", "<thin", "x<think>y</think>z", ""] {
            let (r, c) = split(text);
            assert_eq!((r.to_string(), c.to_string()), reference(text), "{text:?}");
            assert!(r.is_empty(), "{text:?}");
        }
    }

    #[test]
    fn a_block_cut_by_the_budget_is_all_reasoning() {
        for text in ["<think>", "<think>\nhalf a thou", "<think>\nalmost</thi"] {
            let (r, c) = split(text);
            assert_eq!((r.to_string(), c.to_string()), reference(text), "{text:?}");
            assert!(c.is_empty(), "{text:?}");
        }
    }

    #[test]
    fn a_second_close_is_answer_text() {
        let (r, c) = split("<think>a</think>b</think>c");
        assert_eq!((r.as_str(), c.as_str()), ("a", "b</think>c"));
    }

    /// Every cut of a few texts into two and three pieces gives the whole split.
    #[test]
    fn any_cut_into_pieces_splits_as_the_whole_text() {
        let texts = [
            "<think>\nr1 r2\n</think>\n\nc1 c2",
            "<think></think>",
            "<think>\n\n</think>\n\n",
            "<think>é<thinkñ</thin</think>\n<think>ü",
            "<thi<think>",
            "\n<think>x</think>y",
            "<think>x</think",
            "plain answer, no block",
        ];
        for text in texts {
            let want = reference(text);
            let ends: Vec<usize> = (0..=text.len())
                .filter(|&i| text.is_char_boundary(i))
                .collect();
            for &a in &ends {
                assert_eq!(pieces(text, &[a]), want, "{text:?} at {a}");
                for &b in ends.iter().filter(|&&b| b >= a) {
                    assert_eq!(pieces(text, &[a, b]), want, "{text:?} at {a}, {b}");
                }
            }
        }
    }

    /// Seeded random texts over the markers' own letters, cut at random.
    #[test]
    fn random_texts_cut_at_random_split_as_the_rule_says() {
        const ALPHABET: [&str; 9] = ["<", "/", "t", "h", "i", "n", "k", ">", "\n"];
        let mut x: u64 = 0x1747_5eed;
        let mut next = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        for round in 0..20_000 {
            let mut text = String::new();
            if next(2) == 0 {
                text.push_str(OPEN);
            }
            for _ in 0..next(24) {
                match next(6) {
                    0 => text.push_str(CLOSE),
                    1 => text.push_str(OPEN),
                    _ => text.push_str(ALPHABET[next(ALPHABET.len())]),
                }
            }
            let mut cuts: Vec<usize> = (0..next(5)).map(|_| next(text.len() + 1)).collect();
            cuts.sort_unstable();
            assert_eq!(
                pieces(&text, &cuts),
                reference(&text),
                "round {round}: {text:?} {cuts:?}"
            );
        }
    }
}
