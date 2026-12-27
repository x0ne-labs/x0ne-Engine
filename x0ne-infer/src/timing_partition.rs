//! What the run of each step cannot show of the tests held on the host's clock. Each step that
//! runs them alone and each step that skips them reads its own libtest output through
//! ci/host-clock-ran.py, against one inventory (ci/host-clock-tests.txt): there, at run time, each
//! test of the inventory ran once and passed, or none of them ran. What no run shows is held here,
//! read from the tree:
//!
//! - the inventory is the tests of the modules `host_clock` of the workspace, both ways: every
//!   module `host_clock` of every Rust file under the root, each reached from the targets of the
//!   workspace's members as rustc reaches it (`mod`, `#[path]`, inline modules), its tests (a
//!   `#[test]` or `#[tokio::test]` fn) each named in the inventory, each name of the inventory one
//!   of them; a module no target reaches as an item (another workspace's, a function's, a
//!   macro's), a macro among its items, a file that does not tokenize fail it;
//! - no other fn of the workspace holds a time read on the host's clock under a bound of less than
//!   30 s (`held`): in an assert, or in any comparison of a test's fn, for a list of failures or a
//!   flag may take what it says. A comparison is `<`, `<=`, `>`, `>=` or their method, a range's
//!   `contains`, what a `checked_sub` takes off; and, a bound whatever it says, `==`, `!=` or their
//!   method, `is_zero`, a number or a constant in the pattern of a `match`, a `matches!` or a `let`.
//!   The time may be the fn's own reading, what a closure or another test's fn returns or is given,
//!   alone or in a tuple, or what a struct's field, a list, a channel or a JSON key keeps, whether a
//!   fn of a module `host_clock` gave it or another; tests ignored by default count. The bounds that
//!   stay beside the other tests are listed one by one with their reason (`BESIDE`), both ways. A
//!   clock paused by tokio is not the host's, and a lower bound that an assert holds true fails for
//!   no late host;
//! - ci/inside.sh as bash runs it, in its plan mode (`CI_PLAN`): every step that skips
//!   `::host_clock::` reads its output through the checker (`checked`) and is followed, after the
//!   lanes, by a step of `ALONE` that runs its very argv for those tests (`::host_clock::
//!   --test-threads=1`), through the checker; each step of `ALONE` is in the default list and in
//!   no lane; no other step runs cargo test unchecked, but the doctests;
//! - each workflow with a `cargo test`: every step that skips `::host_clock::` runs under the
//!   checker (its step shell, `absent`) and is followed in its job by a step under the checker
//!   (`ran`) whose script is its own with `::host_clock:: --test-threads=1` for the skip; no other
//!   step runs cargo test outside the checker; every `cargo test` line of the file is a step's
//!   script the guard read;
//! - x0ne-proxy, which no step tests with the others, has inventories of its own
//!   (ci/host-clock-tests-proxy*.txt) and one script, ci/proxy-tests.sh: as bash runs it with
//!   stand-ins for python3 and cargo, each command of `--together` goes through the checker and
//!   skips `::host_clock::`, and `--alone` runs the same ones for those tests, one at a time, through
//!   the checker; without either, one half then the other. make ci runs the first half in a lane and
//!   the second as a step of `ALONE`; the workflow runs both in one step, under no condition.
//!
//! What that reading does not see, for a reviewer to look for. It has names, no types: it says too
//! much, and `BESIDE` answers it. It misses:
//!
//! - an equality, or a pattern, of a time that another fn returns or that a field or a key keeps,
//!   unless a `Duration`, a unit (`as_secs()`) or a clock's call is beside it: read, it named 30 fns
//!   more on 2026-12-23, for a status, a count, a text or a time no clock gave;
//! - an order asked of `cmp`; the sign of a difference (`took.checked_sub(WAIT)` is `None`,
//!   `WAIT.saturating_sub(took)` is over zero); a tuple struct's field (`.0`); a whole number (`u64`)
//!   two fns away from the `as_millis()` that made it; what a macro makes;
//! - a time given under a type that does not say one (an alias, a `T`), or to a fn passed by its
//!   name (`map(check)`), called with its types (`check::<T>(took)`) or by its type's path
//!   (`T::check(&t, took)`); the bound of a fn of a module `host_clock` that a test out of it calls;
//! - a `timeout`, a `recv_timeout`, a socket's timeout or a wait of the code under test, whose
//!   expiry decides the verdict; which of two instants came first; a count that follows from real
//!   delays (how many requests one step held, how many chunks were sent); a time off no `Instant` (a
//!   date, `/proc`, `getrusage`);
//! - a time over zero that an `if` panics on (`if t.elapsed().as_secs() > 0`), read as a lower bound;
//!   a range kept under a name, then its `contains`; seconds made a smaller unit by hand
//!   (`as_secs_f64() * 1000.0 < 250.0`), read as 250 s;
//! - a whole number a fn gives beside a `Duration` (`(u64, Duration)`); a JSON key with no word of
//!   time in it (`"latency"`);
//! - a bound on the host's clock in a fn that also pauses tokio's, before `tokio::time::pause()` or
//!   after `resume()`, or that writes `start_paused = false`: all of it is read as paused.
//!
//! The last three lines are held by a test
//! (`what_the_header_says_is_not_seen_is_not_seen`). On 2026-12-23 no test of the workspace had a
//! bound so written: a search by name, fn by fn, then by hand.
//!
//! On 2026-12-22 sixteen runs of the library's tests, 96 at once on 4 CPUs, showed fourteen of the
//! kinds an `assert!` does not show that a search for upper bounds had not named, the last one in the
//! last two runs.
//!
//! The static reading of a script stops at its text: a command in it that does not run (under
//! `if false`, say) is the checker's to see, as it sees a test ignored or left out of a build.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::rc::Rc;

mod held;

/// libtest's filter of the tests on the host's clock: the steps that run tests at once skip it,
/// the steps that run those tests alone select it.
const FILTER: &str = "::host_clock::";
/// The inventory of the tests on the host's clock, from the root.
const INVENTORY_FILE: &str = "ci/host-clock-tests.txt";
/// The inventories of x0ne-proxy's tests, which run by a script of their own: those of every build,
/// and those only a build with dev-node has.
const PROXY_INVENTORIES: [&str; 2] = [
    "ci/host-clock-tests-proxy.txt",
    "ci/host-clock-tests-proxy-dev.txt",
];
/// The script of x0ne-proxy's tests, and what its last word asks for: the tests at once, or those of
/// the inventories alone.
const PROXY_TESTS: &str = "ci/proxy-tests.sh";
const TOGETHER: &str = "--together";
const ALONE: &str = "--alone";
/// make ci's wrapper of a step that reads its own output through the checker (ci/inside.sh).
const CHECKED: &str = "checked";

/// The workflow's step shell that runs a step under the checker, in `mode` (absent, ran).
fn checker_shell(mode: &str) -> String {
    format!("python3 -I ci/host-clock-ran.py {mode} {INVENTORY_FILE} bash -eo pipefail {{0}}")
}

/// What breaks the partition in the tree at `root`, one line each; none when it holds.
pub(crate) fn errors(root: &Path) -> Vec<String> {
    let root = normal(root);
    let mut errors = Vec::new();
    let mut listed = BTreeMap::new();
    for file in [INVENTORY_FILE].iter().chain(&PROXY_INVENTORIES) {
        match std::fs::read_to_string(root.join(file)) {
            Ok(text) => {
                let names = text.lines().map(str::trim);
                for name in names.filter(|l| !l.is_empty() && !l.starts_with('#')) {
                    if listed.insert(name.to_string(), *file).is_some() {
                        errors.push(format!("{file}: {name}: a test named twice"));
                    }
                }
            }
            Err(e) => errors.push(format!("{file}: {e}")),
        }
    }
    modules(&root, &listed, &mut errors);
    inside(&root, &mut errors);
    proxy_tests(&root, &mut errors);
    workflows(&root, &mut errors);
    errors
}

// ---- Rust sources: every module host_clock, and the tests in it.

/// A token of Rust source, as much of it as the guard reads.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Ident(String),
    /// A string literal as written between its quotes, escapes kept.
    Str(String),
    /// A number as written.
    Num(String),
    /// Any other literal (a char, a byte) or a lifetime.
    Other,
    Punct(u8),
}

#[derive(Debug)]
struct Token {
    tok: Tok,
    line: usize,
}

/// A Rust file read into tokens, with the matching bracket of each bracket.
struct Source {
    tokens: Vec<Token>,
    /// For each bracket: the index of the one it pairs with.
    close: Vec<usize>,
}

impl Source {
    fn read(text: &str) -> Result<Self, String> {
        let tokens = lex(text.as_bytes())?;
        let mut close = vec![usize::MAX; tokens.len()];
        let mut open: Vec<usize> = Vec::new();
        for (at, token) in tokens.iter().enumerate() {
            match token.tok {
                Tok::Punct(b'(' | b'[' | b'{') => open.push(at),
                Tok::Punct(c @ (b')' | b']' | b'}')) => {
                    let line = token.line;
                    let from = open
                        .pop()
                        .ok_or_else(|| format!("line {line}: `{}` closes nothing", c as char))?;
                    let opened = &tokens[from].tok;
                    let want = match opened {
                        Tok::Punct(b'(') => b')',
                        Tok::Punct(b'[') => b']',
                        _ => b'}',
                    };
                    if c != want {
                        return Err(format!(
                            "line {line}: `{}` closes the bracket of line {}",
                            c as char, tokens[from].line
                        ));
                    }
                    close[from] = at;
                    close[at] = from;
                }
                _ => {}
            }
        }
        if let Some(&at) = open.last() {
            return Err(format!("line {}: a bracket never closed", tokens[at].line));
        }
        Ok(Self { tokens, close })
    }
}

fn is_ident(b: u8) -> bool {
    b == b'_' || b.is_ascii_alphanumeric() || b >= 0x80
}

fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// The tokens of a Rust file: comments dropped, literals read whole.
fn lex(s: &[u8]) -> Result<Vec<Token>, String> {
    let mut out = Vec::new();
    let (mut i, mut line) = (0, 1);
    // A shebang, which only the first line can be, and never `#![` (an inner attribute).
    let after = s.get(2..).unwrap_or_default();
    if s.starts_with(b"#!") && after.iter().find(|b| !b.is_ascii_whitespace()) != Some(&b'[') {
        while i < s.len() && s[i] != b'\n' {
            i += 1;
        }
    }
    while i < s.len() {
        let (b, at) = (s[i], line);
        let mut push = |tok| out.push(Token { tok, line: at });
        if b == b'\n' {
            line += 1;
            i += 1;
        } else if b.is_ascii_whitespace() {
            i += 1;
        } else if s[i..].starts_with(b"//") {
            while i < s.len() && s[i] != b'\n' {
                i += 1;
            }
        } else if s[i..].starts_with(b"/*") {
            let mut depth = 0usize;
            loop {
                if s[i..].starts_with(b"/*") {
                    depth += 1;
                    i += 2;
                } else if s[i..].starts_with(b"*/") {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else if i < s.len() {
                    line += usize::from(s[i] == b'\n');
                    i += 1;
                } else {
                    return Err(format!("line {at}: a comment never closed"));
                }
            }
        } else if b == b'"' {
            let (text, next) = quoted(s, i + 1, None, &mut line)
                .ok_or_else(|| format!("line {at}: a string never closed"))?;
            push(Tok::Str(text));
            i = next;
        } else if b == b'\'' {
            i = quote(s, i).ok_or_else(|| format!("line {at}: a char never closed"))?;
            push(Tok::Other);
        } else if b.is_ascii_digit() {
            let from = i;
            while i < s.len() && is_ident(s[i]) {
                i += 1;
            }
            while s.get(i) == Some(&b'.') && s.get(i + 1).is_some_and(u8::is_ascii_digit) {
                i += 1;
                while i < s.len() && is_ident(s[i]) {
                    i += 1;
                }
            }
            push(Tok::Num(lossy(&s[from..i])));
        } else if is_ident(b) {
            let from = i;
            while i < s.len() && is_ident(s[i]) {
                i += 1;
            }
            let word = &s[from..i];
            let hashes = s[i..].iter().take_while(|&&c| c == b'#').count();
            if matches!(word, b"r" | b"br" | b"cr") && s.get(i + hashes) == Some(&b'"') {
                let (text, next) = quoted(s, i + hashes + 1, Some(hashes), &mut line)
                    .ok_or_else(|| format!("line {at}: a raw string never closed"))?;
                push(Tok::Str(text));
                i = next;
            } else if word == b"r" && hashes == 1 && s.get(i + 1).is_some_and(|&c| is_ident(c)) {
                // A raw identifier, r#name: the name.
                let from = i + 1;
                i = from;
                while i < s.len() && is_ident(s[i]) {
                    i += 1;
                }
                push(Tok::Ident(lossy(&s[from..i])));
            } else if matches!(word, b"b" | b"c") && s.get(i) == Some(&b'"') {
                let (text, next) = quoted(s, i + 1, None, &mut line)
                    .ok_or_else(|| format!("line {at}: a string never closed"))?;
                push(Tok::Str(text));
                i = next;
            } else if word == b"b" && s.get(i) == Some(&b'\'') {
                i = quote(s, i).ok_or_else(|| format!("line {at}: a byte never closed"))?;
                push(Tok::Other);
            } else {
                push(Tok::Ident(lossy(word)));
            }
        } else {
            push(Tok::Punct(b));
            i += 1;
        }
    }
    Ok(out)
}

/// A string from `i`, past its opening quote: its text and the index past its closing quote.
/// Escapes skipped, or, raw with `hashes`, up to a quote and as many `#`.
fn quoted(
    s: &[u8],
    mut i: usize,
    hashes: Option<usize>,
    line: &mut usize,
) -> Option<(String, usize)> {
    let from = i;
    loop {
        let c = *s.get(i)?;
        if c == b'\n' {
            *line += 1;
        } else if c == b'\\' && hashes.is_none() {
            i += 1;
            *line += usize::from(*s.get(i)? == b'\n');
        } else if c == b'"' {
            let n = hashes.unwrap_or(0);
            let tail = s.get(i + 1..i + 1 + n)?;
            if tail.iter().all(|&h| h == b'#') {
                return Some((lossy(&s[from..i]), i + 1 + n));
            }
        }
        i += 1;
    }
}

/// Past the char literal or the lifetime that opens at `i` (`'`).
fn quote(s: &[u8], i: usize) -> Option<usize> {
    let next = *s.get(i + 1)?;
    if next == b'\\' {
        // An escape: up to the closing quote, past the escaped character.
        let mut j = i + 3;
        while *s.get(j)? != b'\'' {
            j += 1;
        }
        return Some(j + 1);
    }
    let width = match next {
        0xF0.. => 4,
        0xE0.. => 3,
        0xC0.. => 2,
        _ => 1,
    };
    if s.get(i + 1 + width) == Some(&b'\'') {
        return Some(i + 2 + width);
    }
    // A lifetime or a label.
    let mut j = i + 1;
    while j < s.len() && is_ident(s[j]) {
        j += 1;
    }
    Some(j)
}

/// An attribute, as far as the guard tells them apart.
enum Attr {
    /// `#[test]`, `#[tokio::test(...)]`: a path that ends in `test`.
    Test,
    /// Another attribute whose name holds `test` (`#[test_case]`, `#[rstest]`).
    TestLike(String),
    /// `#[path = "..."]`.
    Path(String),
    /// A `#[path]` under a `cfg_attr`.
    CfgAttrPath,
    Other,
}

/// What the attribute `t` is (the tokens between its brackets).
fn attr(t: &[Token]) -> Attr {
    let (mut k, mut path, mut last) = (0, String::new(), "");
    while let Some(Token {
        tok: Tok::Ident(w), ..
    }) = t.get(k)
    {
        path.push_str(w);
        last = w.as_str();
        k += 1;
        let colons = (t.get(k).map(|t| &t.tok), t.get(k + 1).map(|t| &t.tok));
        if colons != (Some(&Tok::Punct(b':')), Some(&Tok::Punct(b':'))) {
            break;
        }
        path.push_str("::");
        k += 2;
    }
    match last {
        "test" => Attr::Test,
        "path" if path == "path" => match t.get(k + 1).map(|t| &t.tok) {
            Some(Tok::Str(p)) if t[k].tok == Tok::Punct(b'=') => Attr::Path(p.clone()),
            _ => Attr::Other,
        },
        // cfg_attr(predicate, attribute, ...): the attributes after its first comma.
        "cfg_attr" if t.get(k).map(|t| &t.tok) == Some(&Tok::Punct(b'(')) => {
            let inner = &t[k + 1..t.len().saturating_sub(1).max(k + 1)];
            let mut kind = Attr::Other;
            for part in top_level(inner, b',').into_iter().skip(1) {
                match attr(part) {
                    Attr::Test => kind = Attr::Test,
                    Attr::Path(_) | Attr::CfgAttrPath => return Attr::CfgAttrPath,
                    Attr::TestLike(name) => kind = Attr::TestLike(name),
                    Attr::Other => {}
                }
            }
            kind
        }
        w if w.contains("test") => Attr::TestLike(path),
        _ => Attr::Other,
    }
}

/// `t` cut at each `sep` outside brackets.
fn top_level(t: &[Token], sep: u8) -> Vec<&[Token]> {
    let (mut parts, mut depth, mut from) = (Vec::new(), 0usize, 0);
    for (at, token) in t.iter().enumerate() {
        match token.tok {
            Tok::Punct(b'(' | b'[' | b'{') => depth += 1,
            Tok::Punct(b')' | b']' | b'}') => depth = depth.saturating_sub(1),
            Tok::Punct(c) if c == sep && depth == 0 => {
                parts.push(&t[from..at]);
                from = at + 1;
            }
            _ => {}
        }
    }
    parts.push(&t[from..]);
    parts
}

/// The index past the item that starts at `i`: its `;`, or the end of its first block.
fn item_end(src: &Source, mut i: usize, end: usize) -> usize {
    while i < end {
        match src.tokens[i].tok {
            Tok::Punct(b';') => return i + 1,
            Tok::Punct(b'{') => return src.close[i] + 1,
            Tok::Punct(b'(' | b'[') => i = src.close[i] + 1,
            _ => i += 1,
        }
    }
    end
}

/// A module as rustc reaches it (rustc_expand's `module.rs`): where `mod x;` looks for its file,
/// and its path from its crate's root.
#[derive(Clone)]
struct Place {
    /// The root file of its crate, from the workspace's root.
    krate: String,
    /// The directory `mod x;` looks in, and the name of the file module that is not a mod-rs
    /// one it is in (`a/b.rs` looks in `a/b/`).
    dir: PathBuf,
    relative: Option<String>,
    path: Vec<String>,
    /// Whether it is a module `host_clock`, or within one.
    timed: bool,
    /// Whether a test build alone has it.
    test: bool,
    /// The type whose `impl` it is, for its methods' names.
    of: Option<String>,
}

#[derive(Default)]
struct Walk {
    /// Each file read, once; `None`: it could not be read (said once).
    sources: BTreeMap<PathBuf, Option<Rc<Source>>>,
    reached: BTreeSet<PathBuf>,
    /// Each module of a crate walked, by its file and its path: a module twice is walked once.
    seen: BTreeSet<(PathBuf, String, String)>,
    /// The declarations `mod host_clock` read as items: their file and the index of `mod`.
    declared: BTreeSet<(PathBuf, usize)>,
    /// The tests of the modules host_clock: crate, name as libtest prints it, file and line.
    tests: Vec<(String, String, String)>,
    /// The fns, for what they hold of the host's clock (`held`), and those read already.
    fns: Vec<held::Function>,
    read: BTreeSet<(PathBuf, usize)>,
    errors: Vec<String>,
}

impl Walk {
    fn source(&mut self, root: &Path, file: &Path) -> Option<Rc<Source>> {
        if let Some(source) = self.sources.get(file) {
            return source.clone();
        }
        let read = std::fs::read_to_string(file)
            .map_err(|e| e.to_string())
            .and_then(|text| Source::read(&text));
        let source = match read {
            Ok(source) => Some(Rc::new(source)),
            Err(e) => {
                self.errors
                    .push(format!("{}: cannot read: {e}", rel(root, file)));
                None
            }
        };
        self.sources.insert(file.to_path_buf(), source.clone());
        source
    }

    /// The module whose file is `file`, at `place`.
    fn file(&mut self, root: &Path, file: &Path, place: &Place) {
        let key = (
            file.to_path_buf(),
            place.krate.clone(),
            place.path.join("::"),
        );
        if place.path.len() > 64 || !self.seen.insert(key) {
            return;
        }
        self.reached.insert(file.to_path_buf());
        if let Some(src) = self.source(root, file) {
            self.items(root, file, &src, (0, src.tokens.len()), place);
        }
    }

    /// The items of `src` from `range.0` to `range.1`, a module's, at `place`.
    fn items(
        &mut self,
        root: &Path,
        file: &Path,
        src: &Rc<Source>,
        range: (usize, usize),
        place: &Place,
    ) {
        let (mut i, end) = range;
        let t = &src.tokens;
        let tok = |k: usize| t.get(k).map(|t| &t.tok);
        let ident = |k: usize, words: &[&str]| matches!(tok(k), Some(Tok::Ident(w)) if words.contains(&w.as_str()));
        let mut attrs: Vec<(usize, usize)> = Vec::new();
        while i < end {
            let here = &t[i].tok;
            if *here == Tok::Punct(b'#') {
                let inner = tok(i + 1) == Some(&Tok::Punct(b'!'));
                let open = i + 1 + usize::from(inner);
                if tok(open) == Some(&Tok::Punct(b'[')) {
                    if !inner {
                        attrs.push((open + 1, src.close[open]));
                    }
                    i = src.close[open] + 1;
                } else {
                    i += 1;
                }
                continue;
            }
            if ident(i, &["pub"]) {
                i += 1;
                if tok(i) == Some(&Tok::Punct(b'(')) {
                    i = src.close[i] + 1;
                }
                continue;
            }
            let qualifies = ident(i + 1, &["fn", "unsafe", "async", "extern"]);
            if ident(i, &["async", "unsafe", "default", "safe"])
                || (ident(i, &["const"]) && qualifies)
            {
                i += 1;
                continue;
            }
            if ident(i, &["extern"])
                && matches!(tok(i + 1), Some(Tok::Str(_)))
                && ident(i + 2, &["fn"])
            {
                i += 2;
                continue;
            }
            if ident(i, &["extern"]) && ident(i + 1, &["fn"]) {
                i += 1;
                continue;
            }
            match here {
                Tok::Ident(w) if w == "mod" => {
                    i = self.module(root, file, src, (i, end), &attrs, place);
                }
                Tok::Ident(w) if w == "fn" => {
                    if let Some(Tok::Ident(name)) = tok(i + 1) {
                        self.function(root, file, src, i, name, &attrs, place);
                    }
                    i = item_end(src, i, end);
                }
                Tok::Ident(w) if w == "impl" || w == "trait" => {
                    let past = item_end(src, i, end);
                    if src.tokens[past - 1].tok == Tok::Punct(b'}') {
                        let mut methods = place.clone();
                        methods.of = Some(held::implemented(src, i));
                        let open = src.close[past - 1];
                        self.items(root, file, src, (open + 1, past - 1), &methods);
                    }
                    i = past;
                }
                Tok::Ident(w) if w != "macro_rules" && tok(i + 1) == Some(&Tok::Punct(b'!')) => {
                    if place.timed {
                        self.errors.push(format!(
                            "{}:{}: a macro in a module host_clock ({w}!): the tests it adds \
                             cannot be counted",
                            rel(root, file),
                            t[i].line
                        ));
                    }
                    i = item_end(src, i, end);
                }
                _ => i = item_end(src, i, end),
            }
            attrs.clear();
        }
    }

    /// The module declared at `at.0` (`mod`), within items that end at `at.1`: the index past it.
    fn module(
        &mut self,
        root: &Path,
        file: &Path,
        src: &Rc<Source>,
        at: (usize, usize),
        attrs: &[(usize, usize)],
        place: &Place,
    ) -> usize {
        let (i, end) = at;
        let t = &src.tokens;
        let (line, here) = (t[i].line, rel(root, file));
        let Some(Tok::Ident(name)) = t.get(i + 1).map(|t| &t.tok) else {
            self.errors
                .push(format!("{here}:{line}: a `mod` the guard cannot read"));
            return item_end(src, i, end);
        };
        let mut path = None;
        for &(from, to) in attrs {
            match attr(&t[from..to]) {
                Attr::Path(p) => path = Some(p),
                Attr::CfgAttrPath => self.errors.push(format!(
                    "{here}:{line}: mod {name} has a #[path] under cfg_attr: the guard cannot \
                     tell its file"
                )),
                _ => {}
            }
        }
        if name == "host_clock" {
            self.declared.insert((file.to_path_buf(), i));
        }
        let mut child = place.clone();
        child.path.push(name.clone());
        child.timed |= name == "host_clock";
        child.test |= attrs.iter().any(|&(from, to)| test_only(&t[from..to]));
        child.of = None;
        match t.get(i + 2).map(|t| &t.tok) {
            Some(Tok::Punct(b';')) => {
                match resolve(place, name, path.as_deref()) {
                    Ok(Some((of, dir, relative))) => {
                        child.dir = dir;
                        child.relative = relative;
                        self.file(root, &of, &child);
                    }
                    // No file: rustc refuses it unless a cfg leaves it out; nothing to read.
                    Ok(None) => {}
                    Err(e) => self.errors.push(format!("{here}:{line}: mod {name}: {e}")),
                }
                i + 3
            }
            Some(Tok::Punct(b'{')) => {
                child.dir = match &path {
                    Some(p) => normal(&place.dir.join(p)),
                    None => {
                        let mut dir = place.dir.clone();
                        dir.extend(place.relative.iter());
                        dir.join(name)
                    }
                };
                child.relative = None;
                let close = src.close[i + 2];
                self.items(root, file, src, (i + 3, close), &child);
                close + 1
            }
            _ => {
                self.errors.push(format!(
                    "{here}:{line}: a `mod {name}` the guard cannot read"
                ));
                item_end(src, i, end)
            }
        }
    }

    /// The function `name` declared at `i` (`fn`): a test of a module host_clock, or not.
    fn function(
        &mut self,
        root: &Path,
        file: &Path,
        src: &Rc<Source>,
        i: usize,
        name: &str,
        attrs: &[(usize, usize)],
        place: &Place,
    ) {
        if self.read.insert((file.to_path_buf(), i)) {
            let mut test = place.test;
            let mut paused = false;
            for &(from, to) in attrs {
                let of = &src.tokens[from..to];
                test |= matches!(attr(of), Attr::Test | Attr::TestLike(_)) || test_only(of);
                paused |= of
                    .iter()
                    .any(|t| t.tok == Tok::Ident("start_paused".into()));
            }
            let owner = place
                .of
                .as_ref()
                .map_or(String::new(), |of| format!("{of}::"));
            let is = (paused, test, place.timed);
            let found = held::functions(src, i, &rel(root, file), &owner, is);
            self.fns.extend(found);
        }
        if !place.timed {
            return;
        }
        let at = format!("{}:{}", rel(root, file), src.tokens[i].line);
        let mut test = false;
        for &(from, to) in attrs {
            match attr(&src.tokens[from..to]) {
                Attr::Test => test = true,
                Attr::TestLike(what) => self.errors.push(format!(
                    "{at}: {name}: #[{what}] in a module host_clock, a test attribute the guard \
                     does not know"
                )),
                _ => {}
            }
        }
        if test {
            let name = format!("{}::{name}", place.path.join("::"));
            self.tests.push((place.krate.clone(), name, at));
        }
    }
}

/// Whether the attribute `t` leaves its item to a test build: `cfg(test)`, `cfg(all(test, ...))`.
fn test_only(t: &[Token]) -> bool {
    let has = |word: &str| t.iter().any(|t| t.tok == Tok::Ident(word.into()));
    t.first().map(|t| &t.tok) == Some(&Tok::Ident("cfg".into())) && has("test") && !has("not")
}

/// The file of `mod name;` at `place` (`path`: its `#[path]`), and where its own `mod x;` look:
/// `None` when there is none.
fn resolve(
    place: &Place,
    name: &str,
    path: Option<&str>,
) -> Result<Option<(PathBuf, PathBuf, Option<String>)>, String> {
    if let Some(path) = path {
        // A #[path] file is read as a mod-rs one: its children are its siblings.
        let of = normal(&place.dir.join(path));
        let dir = of.parent().map(Path::to_path_buf).unwrap_or_default();
        return Ok(of.is_file().then_some((of, dir, None)));
    }
    let mut base = place.dir.clone();
    base.extend(place.relative.iter());
    let (flat, nested) = (
        base.join(format!("{name}.rs")),
        base.join(name).join("mod.rs"),
    );
    match (flat.is_file(), nested.is_file()) {
        (true, true) => Err(format!("both {} and {}", flat.display(), nested.display())),
        (true, false) => Ok(Some((flat, base, Some(name.to_string())))),
        (false, true) => Ok(Some((nested, base.join(name), None))),
        (false, false) => Ok(None),
    }
}

/// `p` with its `.` and `..` resolved, as written.
fn normal(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            c => out.push(c),
        }
    }
    out
}

/// `file` from `root`, to name it.
fn rel(root: &Path, file: &Path) -> String {
    file.strip_prefix(root).map_or_else(
        |_| file.display().to_string(),
        |p| p.to_string_lossy().into_owned(),
    )
}

/// The files `make ci` and the workflow compile as crates: the targets of the workspace's members,
/// those cargo finds by itself and those their manifests name.
fn crate_roots(root: &Path) -> Result<Vec<PathBuf>, String> {
    let manifest =
        std::fs::read_to_string(root.join("Cargo.toml")).map_err(|e| format!("Cargo.toml: {e}"))?;
    let mut members = toml_strings(&manifest, "[workspace]", "members")
        .ok_or("Cargo.toml: no members of [workspace] the guard can read")?;
    if manifest.lines().any(|l| l.trim() == "[package]") {
        members.push(".".to_string());
    }
    let mut roots = Vec::new();
    for member in members {
        if member.contains(['*', '?', '[']) {
            return Err(format!(
                "Cargo.toml: member {member}: a glob the guard does not expand"
            ));
        }
        let dir = root.join(&member);
        let cargo = std::fs::read_to_string(dir.join("Cargo.toml"))
            .map_err(|e| format!("{member}/Cargo.toml: {e}"))?;
        let mut table = "";
        for line in cargo.lines().map(str::trim) {
            if line.starts_with('[') {
                table = line;
                continue;
            }
            let target = ["[lib]", "[[bin]]", "[[test]]", "[[bench]]", "[[example]]"];
            let value = line
                .strip_prefix("path")
                .and_then(|v| v.trim_start().strip_prefix('='));
            if let (Some(value), true) = (value, target.contains(&table)) {
                let path = value.trim().trim_matches(['"', '\'']);
                roots.push(normal(&dir.join(path)));
            }
        }
        roots.push(dir.join("src/lib.rs"));
        roots.push(dir.join("src/main.rs"));
        for sub in ["src/bin", "tests", "benches", "examples"] {
            let Ok(entries) = std::fs::read_dir(dir.join(sub)) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().is_some_and(|e| e == "rs") {
                    roots.push(path);
                } else if path.join("main.rs").is_file() {
                    roots.push(path.join("main.rs"));
                }
            }
        }
    }
    let mut roots: Vec<PathBuf> = roots
        .into_iter()
        .map(|r| normal(&r))
        .filter(|r| r.is_file())
        .collect();
    roots.sort();
    roots.dedup();
    Ok(roots)
}

/// The strings of the array `key` of the table `table` of a TOML text, over one line or more.
fn toml_strings(text: &str, table: &str, key: &str) -> Option<Vec<String>> {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.iter().position(|l| l.trim() == table)?;
    let body: Vec<&str> = lines[start + 1..]
        .iter()
        .take_while(|l| !l.trim_start().starts_with('['))
        .map(|l| l.split('#').next().unwrap_or_default())
        .collect();
    let body = body.join("\n");
    let at = body.lines().scan(0, |offset, l| {
        let here = *offset;
        *offset += l.len() + 1;
        Some((here, l))
    });
    let (offset, _) = at
        .filter(|(_, l)| {
            l.trim_start()
                .strip_prefix(key)
                .is_some_and(|rest| rest.trim_start().starts_with('='))
        })
        .last()?;
    let array = &body[offset..];
    let (open, close) = (array.find('[')?, array.find(']')?);
    let mut out = Vec::new();
    let mut quote = None;
    let mut word = String::new();
    for c in array[open + 1..close].chars() {
        match quote {
            Some(q) if c == q => {
                out.push(std::mem::take(&mut word));
                quote = None;
            }
            Some(_) => word.push(c),
            None if c == '"' || c == '\'' => quote = Some(c),
            None => {}
        }
    }
    (quote.is_none() && !out.is_empty()).then_some(out)
}

/// Every Rust file under `root`, but in a target directory or a hidden one.
fn rust_files(root: &Path) -> Vec<PathBuf> {
    let (mut out, mut dirs) = (Vec::new(), vec![root.to_path_buf()]);
    while let Some(dir) = dirs.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let (path, name) = (entry.path(), entry.file_name());
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() && name != "target" && !name.to_string_lossy().starts_with('.') {
                dirs.push(path);
            } else if kind.is_file() && path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

/// Every module host_clock under `root`, each reached from a target of the workspace, and the
/// tests in them those of the inventories, `listed` (name: file), x0ne-proxy's in its own.
fn modules(root: &Path, listed: &BTreeMap<String, &str>, errors: &mut Vec<String>) {
    let roots = match crate_roots(root) {
        Ok(roots) => roots,
        Err(e) => return errors.push(e),
    };
    let mut walk = Walk::default();
    for file in &roots {
        let place = Place {
            krate: rel(root, file),
            dir: file.parent().map(Path::to_path_buf).unwrap_or_default(),
            relative: None,
            path: Vec::new(),
            timed: false,
            test: file.components().any(|c| c.as_os_str() == "tests"),
            of: None,
        };
        walk.file(root, file, &place);
    }
    for file in rust_files(root) {
        let named = file
            .strip_prefix(root)
            .unwrap_or(&file)
            .with_extension("")
            .components()
            .any(|c| c.as_os_str() == "host_clock");
        if named && !walk.reached.contains(&file) {
            errors.push(format!(
                "{}: a file of a module host_clock that no target of the workspace reaches",
                rel(root, &file)
            ));
        }
        let text = match std::fs::read_to_string(&file) {
            Ok(text) => text,
            Err(e) => {
                errors.push(format!("{}: cannot read: {e}", rel(root, &file)));
                continue;
            }
        };
        if !text.contains("host_clock") {
            continue;
        }
        let Some(src) = walk.source(root, &file) else {
            continue;
        };
        for (k, pair) in src.tokens.windows(2).enumerate() {
            let declares = pair[0].tok == Tok::Ident("mod".into())
                && pair[1].tok == Tok::Ident("host_clock".into());
            if declares && !walk.declared.contains(&(file.clone(), k)) {
                errors.push(format!(
                    "{}:{}: a module host_clock that no target of the workspace reaches as an \
                     item (another workspace's, a function's, a macro's): no step runs its tests \
                     alone",
                    rel(root, &file),
                    pair[0].line
                ));
            }
        }
    }
    errors.append(&mut walk.errors);
    let sources: Vec<(String, Rc<Source>)> = walk
        .sources
        .iter()
        .filter_map(|(file, src)| Some((rel(root, file), src.clone()?)))
        .collect();
    let reading = held::Reading::new(&walk.fns, &sources);
    let late = reading.late();
    for (f, lines) in &late {
        let (file, name) = (&f.file, &f.name);
        if !BESIDE.iter().any(|(f, n, _)| f == file && n == name) {
            let line = lines.join(", ");
            errors.push(format!(
                "{file}:{line}: {name}: holds a time of the host's clock from above beside other \
                 tests: count events instead, or move it to a module host_clock and list it \
                 ({INVENTORY_FILE})"
            ));
        }
    }
    for (file, name, _) in BESIDE {
        let held = late.iter().any(|(f, _)| f.file == *file && f.name == *name);
        if !held && walk.reached.iter().any(|f| rel(root, f) == *file) {
            errors.push(format!(
                "{file}: {name}: listed as held from above beside other tests (BESIDE), and it \
                 is not"
            ));
        }
    }
    let mut found = BTreeSet::new();
    for (krate, name, at) in &walk.tests {
        if !found.insert(name.as_str()) {
            errors.push(format!("{at}: {name}: two tests of that name"));
        }
        let proxy = krate.starts_with("x0ne-proxy/");
        match listed.get(name.as_str()) {
            None => errors.push(format!(
                "{at}: {name}: a test in a module host_clock that the inventory does not list ({})",
                if proxy {
                    PROXY_INVENTORIES[0]
                } else {
                    INVENTORY_FILE
                }
            )),
            Some(file) if PROXY_INVENTORIES.contains(file) != proxy => errors.push(format!(
                "{at}: {name}: listed in {file}, which the steps that run it do not read"
            )),
            Some(_) => {}
        }
    }
    for name in listed.keys().filter(|n| !found.contains(n.as_str())) {
        errors.push(format!(
            "{name}: in the inventory, but no module host_clock holds it"
        ));
    }
}

// ---- The times of the host's clock held from above.

/// The fns named as holding a time of the host's clock from above that stay beside the other
/// tests: file, name, why. A bound 5 s or more past what is measured, for on 2026-12-22 a request
/// came 2.6 s late (96 tests at once on 4 CPUs), or a shorter one where no step runs host_clock's
/// tests; a helper only host_clock's tests call; a measure no step runs; or no such bound, which
/// the reading of names cannot tell.
const BESIDE: &[(&str, &str, &str)] = &[
    (
        "x0ne-cli/tests/fake_sibling.rs",
        "fake",
        "20 s, the fake's own wait",
    ),
    (
        "x0ne-cli/tests/front.rs",
        "only_the_main_thread_of_x0ne_takes_the_signals_that_end_it",
        "4 s for a thread to reach its read",
    ),
    (
        "x0ne-cli/tests/front.rs",
        "run_within",
        "5 s for a refusal, then killed",
    ),
    (
        "x0ne-cli/tests/front.rs",
        "started",
        "4 s for a program to start",
    ),
    (
        "x0ne-cli/tests/front.rs",
        "still_runs",
        "2 s for a SIGKILL to take effect",
    ),
    (
        "x0ne-cli/tests/front.rs",
        "version_does_not_recurse_into_a_copy_of_x0ne",
        "10 s",
    ),
    (
        "x0ne-cli/tests/front.rs",
        "version_kills_a_probe_that_left_its_group",
        "20 s",
    ),
    (
        "x0ne-cli/tests/front.rs",
        "version_kills_a_sibling_that_does_not_answer_within_5_s",
        "15 s past the wait of 5 s",
    ),
    (
        "x0ne-engine-cloud/tests/chaos.rs",
        "end",
        "40 s, and 20 s for a stop",
    ),
    ("x0ne-engine-cloud/tests/chaos.rs", "reach", "40 s"),
    (
        "x0ne-engine-cloud/tests/common/mod.rs",
        "route",
        "a token's life in the fake cloud: 14 to 32 s in four tests",
    ),
    (
        "x0ne-infer/src/api_contract_tests.rs",
        "Scripted::until_entered",
        "10 s for a request to reach its model",
    ),
    (
        "x0ne-infer/src/bench_load_tests.rs",
        "fifo",
        "an order a measure counts; its tests give the times",
    ),
    (
        "x0ne-infer/src/bench_load_tests.rs",
        "rejected_right_after_an_answer",
        "a count of a measure; its tests give the times",
    ),
    (
        "x0ne-infer/src/bench_load_tests.rs",
        "run_clients",
        "how long a measure asks",
    ),
    (
        "x0ne-infer/src/bench_load_tests.rs",
        "soak_summary",
        "the windows of a measure; its test gives the times",
    ),
    (
        "x0ne-infer/src/bench_tests.rs",
        "b1_soak",
        "a measure, ignored by default: no step runs it",
    ),
    (
        "x0ne-infer/src/bench_tests.rs",
        "stream_section",
        "the order of a row's two times",
    ),
    (
        "x0ne-infer/src/cloud_e2e_tests.rs",
        "a_caller_gone_during_an_attestation_is_not_sent",
        "called by tests of host_clock alone",
    ),
    (
        "x0ne-infer/src/cloud_e2e_tests.rs",
        "a_gate_lets_this_many_wait_and_tells_the_next_busy",
        "called by tests of host_clock alone",
    ),
    (
        "x0ne-infer/src/cloud_e2e_tests.rs",
        "c3_a_burst_past_the_production_bucket_gets_429_whatever_the_connections",
        "a count, whose bound grows with the time it took",
    ),
    (
        "x0ne-infer/src/cloud_e2e_tests.rs",
        "eventually",
        "5 s for what takes milliseconds",
    ),
    (
        "x0ne-infer/src/cloud_e2e_tests.rs",
        "measure_stop_under_load_of_concurrent_and_slow_streams",
        "a measure, ignored by default: no step runs it",
    ),
    (
        "x0ne-infer/src/cloud_e2e_tests.rs",
        "request_while_busy_within",
        "an HTTP status, no time",
    ),
    (
        "x0ne-infer/src/cloud_e2e_tests.rs",
        "the_session_quote_reports_its_time_inside_the_td",
        "a time within the round trip that holds it",
    ),
    (
        "x0ne-infer/src/cloud_probe.rs",
        "Burst::verdict",
        "a count, whose bound grows with the time it took",
    ),
    (
        "x0ne-infer/src/cloud_probe.rs",
        "cost_per_token_is_price_over_rate",
        "a price, no time",
    ),
    (
        "x0ne-infer/src/collateral_abreast_tests.rs",
        "slowed",
        "the stand-in's own pace",
    ),
    (
        "x0ne-infer/src/constrain.rs",
        "mask_cost_on_a_real_vocabulary",
        "the worst of a measure, printed",
    ),
    (
        "x0ne-infer/src/core_backend/step_gauge.rs",
        "timed_records_each_step_by_kind",
        "the order of a run's first and last steps",
    ),
    (
        "x0ne-infer/src/core_backend/step_gauge.rs",
        "unix_ns",
        "an instant's date, no bound",
    ),
    (
        "x0ne-infer/src/core_batch.rs",
        "each_step_takes_its_kinds_window",
        "boundaries drawn from one instant, no time that passes",
    ),
    (
        "x0ne-infer/src/cpu_waits.rs",
        "holds_waits_for_a_cpu_and_no_sleep",
        "how long two threads spin; its other bound grows with the wait",
    ),
    (
        "x0ne-infer/src/e2e_td_tests.rs",
        "a_panic_of_the_nonce_draw_on_a_chunked_request_leaves_padded_at_its_floor",
        "tokio's paused clock, which its helper stops",
    ),
    (
        "x0ne-infer/src/e2e_td_tests.rs",
        "a_panic_of_the_nonce_draw_on_a_whole_request_leaves_padded_at_once",
        "tokio's paused clock, which its helper stops",
    ),
    (
        "x0ne-infer/src/e2e_td_tests.rs",
        "a_question_beside_a_stream_is_told_busy_in_no_time",
        "called by a test of host_clock, and by one it must fail",
    ),
    (
        "x0ne-infer/src/e2e_td_tests.rs",
        "assert_busy",
        "called by tests of host_clock alone",
    ),
    (
        "x0ne-infer/src/e2e_td_tests.rs",
        "one_pair_on_the_wire",
        "called by tests of host_clock alone",
    ),
    (
        "x0ne-infer/src/e2e_td_tests/measure_sealed_rate.rs",
        "chats_on_one_key",
        "an HTTP status, no time",
    ),
    (
        "x0ne-infer/src/e2e_td_tests/measure_sealed_rate.rs",
        "measure_key_documents_of_one_td",
        "how long a measure asks",
    ),
    (
        "x0ne-infer/src/e2e_td_tests/measure_sealed_rate.rs",
        "measure_one_caller_looping_on_key_documents_and_another",
        "how long a measure asks",
    ),
    (
        "x0ne-infer/src/e2e_td_tests/measure_sealed_rate.rs",
        "measure_qwen3_sealed_chats",
        "an HTTP status, no time",
    ),
    (
        "x0ne-infer/src/e2e_td_tests/measure_sealed_rate.rs",
        "worker",
        "how long a measure asks",
    ),
    (
        "x0ne-infer/src/e2e_td_tests/metered.rs",
        "a_busy_referenced_stream_has_no_record_and_may_be_sent_again",
        "tokio's paused clock, which its helper stops",
    ),
    (
        "x0ne-infer/src/e2e_td_tests/metered.rs",
        "the_head_of_a_referenced_stream_leaves_one_tick_after_its_request",
        "tokio's paused clock, which its helper stops",
    ),
    (
        "x0ne-infer/src/harden.rs",
        "unevictable_gain",
        "called by a test of host_clock alone",
    ),
    (
        "x0ne-infer/src/local_api.rs",
        "collateral_asked_behind_a_fetch",
        "tokio's paused clock, on which its tests start",
    ),
    (
        "x0ne-infer/src/local_api.rs",
        "the_relay_gives_the_td_as_many_turns_as_its_lanes",
        "10 s for requests in this process to be asked",
    ),
    (
        "x0ne-infer/src/local_api.rs",
        "told_busy_at_once",
        "called by a test of host_clock alone",
    ),
    (
        "x0ne-infer/src/local_api.rs",
        "until_no_more_is_read",
        "20 s",
    ),
    (
        "x0ne-infer/src/local_chat.rs",
        "Tape::shows",
        "5 s for a line of text",
    ),
    (
        "x0ne-infer/src/metered_relay_tests.rs",
        "a_client_that_leaves_still_cancels_the_td",
        "a count of words, no time",
    ),
    (
        "x0ne-infer/src/remote_verify.rs",
        "the_line_and_the_stop_hold_with_callers_on_several_threads",
        "20 s for connections to be given back",
    ),
    (
        "x0ne-infer/src/run_fixtures.rs",
        "build",
        "an offset in a log, no time",
    ),
    (
        "x0ne-infer/src/served_load_tests.rs",
        "key_of",
        "120 s, as its caller says",
    ),
    (
        "x0ne-infer/src/served_load_tests.rs",
        "records_so_far",
        "30 s, as its callers say",
    ),
    (
        "x0ne-infer/src/server.rs",
        "Steps::generate_streaming",
        "8 s, how long the stand-in generates",
    ),
    (
        "x0ne-infer/src/server.rs",
        "hang_up_mid_stream",
        "10 s for a generation to stop",
    ),
    (
        "x0ne-infer/src/server.rs",
        "post_json_once_admitted",
        "5 s for a place of the queue",
    ),
    (
        "x0ne-infer/src/server.rs",
        "stream_past_the_queue",
        "10 s for a place of the queue",
    ),
    (
        "x0ne-infer/src/session_batch/tests.rs",
        "Fake::step",
        "a token's id, no time",
    ),
    (
        "x0ne-infer/src/session_batch/tests.rs",
        "LeavesAtALook::alive",
        "called by tests of host_clock alone",
    ),
    (
        "x0ne-infer/src/session_batch/tests.rs",
        "a_reader_blocked_past_its_bound_loses_its_delivery",
        "called by tests of host_clock alone",
    ),
    (
        "x0ne-infer/src/session_batch/tests.rs",
        "busy_past_the_lanes",
        "called by a test of host_clock alone",
    ),
    (
        "x0ne-infer/src/session_batch/tests.rs",
        "cpu_waits_of_the_late_looks",
        "called by tests of host_clock alone",
    ),
    (
        "x0ne-infer/src/session_batch/tests.rs",
        "ends_within",
        "beside others, a wait that must not end: 100 ms",
    ),
    (
        "x0ne-infer/src/session_batch/tests.rs",
        "held_to_its_period",
        "called by tests of host_clock alone",
    ),
    (
        "x0ne-infer/src/session_batch/tests.rs",
        "in_time",
        "10 s for a step of a stand-in",
    ),
    (
        "x0ne-infer/src/session_batch/tests.rs",
        "until",
        "10 s for a step of a stand-in",
    ),
    (
        "x0ne-infer/src/session_callers_tests.rs",
        "gained",
        "60 s, as its callers say",
    ),
    (
        "x0ne-infer/src/session_callers_tests.rs",
        "released",
        "60 s, as its caller says",
    ),
    (
        "x0ne-infer/src/session_callers_tests.rs",
        "third_boot",
        "the load's own bound, a GPU's run",
    ),
    (
        "x0ne-infer/src/session_callers_tests.rs",
        "two_at_work",
        "120 s, as its callers say",
    ),
    (
        "x0ne-infer/src/timing_partition/held.rs",
        "half_a_minute",
        "a number of the source it reads, no time",
    ),
    (
        "x0ne-infer/src/transparency.rs",
        "a_check_waits_for_the_state_no_longer_than_its_deadline",
        "9 s past the deadline",
    ),
    (
        "x0ne-infer/tests/cloud_attest_before_pull.rs",
        "off_a_td_cloud_mode_exits_64_before_any_catalog_connection",
        "10 s for a program that ends at its start",
    ),
    (
        "x0ne-infer/tests/gcp_cvm_recipe.rs",
        "every_phase_runs_until_only_a_real_vm_is_missing",
        "5 s for a script that refuses at its start",
    ),
    (
        "x0ne-infer/tests/process_hardening.rs",
        "the_relay_binary_is_not_dumpable_has_no_core_and_refuses_its_peers",
        "20 s for a program to start",
    ),
    (
        "x0ne-infer/tests/process_hardening.rs",
        "the_td_binary_is_not_dumpable_has_no_core_and_refuses_its_peers",
        "20 s for a program to start",
    ),
    (
        "x0ne-infer/tests/tlog_http.rs",
        "a_log_that_hangs_times_out",
        "the client's own timeout, under 4 s",
    ),
    (
        "x0ne-infer/tests/tlog_tool.rs",
        "refused_with_input_left_open",
        "20 s for a refusal",
    ),
    (
        "x0ne-ohttp/tests/relay_gateway.rs",
        "a_byte_flipped_by_the_relay_in_the_request_is_refused_before_the_target",
        "an HTTP status, no time",
    ),
    (
        "x0ne-proxy/tests/live.rs",
        "a_stream_is_waited_for_as_long_as_the_gateway_may_take_and_no_longer",
        "tokio's paused clock, which its helper stops",
    ),
    (
        "x0ne-proxy/tests/live.rs",
        "a_stream_that_does_not_end_is_cut_at_its_whole_wait",
        "tokio's paused clock, which its helper stops",
    ),
    (
        "x0ne-proxy/tests/warm_key.rs",
        "until",
        "10 s for what takes milliseconds, or the 300 ms a double waits",
    ),
    (
        "x0ne-sdk/tests/support/hostile.rs",
        "Campaign::run",
        "20 s for one parse",
    ),
];

// ---- ci/inside.sh, as bash runs it.

/// Whether a step's argv is of ci/proxy-tests.sh, which reads its own output ([`proxy_tests`]).
fn of_the_proxy(argv: &[String]) -> bool {
    argv.iter()
        .any(|w| w.trim_start_matches("/src/") == PROXY_TESTS)
}

/// A step's argv, its pair `--skip ::host_clock::` turned into `::host_clock:: --test-threads=1`
/// (of ci/proxy-tests.sh, its last word `--together` into `--alone`): the argv of the step of ALONE
/// that runs the tests it skips. `None`: it skips nothing.
fn timed_argv(argv: &[String]) -> Option<Vec<String>> {
    if of_the_proxy(argv) {
        let (last, rest) = argv.split_last()?;
        return (last == TOGETHER).then(|| [rest, &[ALONE.to_string()]].concat());
    }
    let at = argv
        .windows(2)
        .position(|w| w[0] == "--skip" && w[1] == FILTER)?;
    let mut timed = argv.to_vec();
    timed.splice(
        at..at + 2,
        [FILTER.to_string(), "--test-threads=1".to_string()],
    );
    Some(timed)
}

/// The plan of ci/inside.sh (`CI_PLAN`) read against the partition.
fn inside(root: &Path, errors: &mut Vec<String>) {
    const AT: &str = "ci/inside.sh";
    let out = Command::new("bash")
        .arg(root.join(AT))
        .env("CI_PLAN", root)
        .env_remove("CI_STEPS")
        .env_remove("CI_LANES")
        .env_remove("CI_ALL_FEATURES")
        .stdin(Stdio::null())
        .output();
    let out = match out {
        Ok(out) => out,
        Err(e) => return errors.push(format!("{AT}: bash did not start: {e}")),
    };
    if !out.status.success() {
        return errors.push(format!(
            "{AT}: its plan ended with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let (mut lists, mut steps, mut waited) = (BTreeMap::new(), Vec::new(), Vec::new());
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let fields: Vec<&str> = line.split('\t').collect();
        match fields.as_slice() {
            ["list", name, value] => {
                let value: Vec<String> = value.split_whitespace().map(String::from).collect();
                lists.insert((*name).to_string(), value);
            }
            ["step", name, args @ ..] => {
                let args: Vec<String> = args.iter().map(|a| (*a).to_string()).collect();
                steps.push(((*name).to_string(), args));
            }
            ["waited"] => waited.push(steps.len()),
            _ => errors.push(format!(
                "{AT}: a line of its plan the guard does not read: {line}"
            )),
        }
    }
    let &[waited] = waited.as_slice() else {
        return errors.push(format!(
            "{AT}: its plan waits for the lanes {} times, not once",
            waited.len()
        ));
    };
    let (Some(default), Some(alone)) = (lists.get("STEPS"), lists.get("ALONE")) else {
        return errors.push(format!("{AT}: its plan prints no list STEPS or ALONE"));
    };
    let lanes: Vec<(&String, &Vec<String>)> = lists
        .iter()
        .filter(|(n, _)| n.starts_with("LANE_"))
        .collect();
    if lanes.is_empty() {
        errors.push(format!("{AT}: its plan prints no lane (LANE_*)"));
    }
    for step in alone {
        if !default.contains(step) {
            errors.push(format!(
                "{AT}: step {step} of ALONE is not in the default list (STEPS)"
            ));
        }
        for (lane, list) in &lanes {
            if list.contains(step) {
                errors.push(format!(
                    "{AT}: step {step} of ALONE is in the lane {lane}, beside the others"
                ));
            }
        }
        let ran = steps.iter().enumerate().filter(|(_, (n, _))| n == step);
        for (at, (_, argv)) in ran {
            if at < waited {
                errors.push(format!(
                    "{AT}: step {step} of ALONE runs before the lanes are waited for"
                ));
            }
            if argv.first().map(String::as_str) != Some(CHECKED) && !of_the_proxy(argv) {
                errors.push(format!(
                    "{AT}: step {step} of ALONE runs not through the checker"
                ));
            }
        }
    }
    let mut skips = 0;
    for (at, (name, argv)) in steps.iter().enumerate() {
        let checked = argv.first().map(String::as_str) == Some(CHECKED) || of_the_proxy(argv);
        if let Some(timed) = timed_argv(argv) {
            skips += 1;
            if !checked {
                errors.push(format!(
                    "{AT}: step {name} skips {FILTER} but not through the checker ({CHECKED})"
                ));
            }
            let follows = steps
                .iter()
                .enumerate()
                .any(|(t, (n, a))| t > at && t >= waited && alone.contains(n) && *a == timed);
            if !follows {
                errors.push(format!(
                    "{AT}: step {name} skips {FILTER} and no step of ALONE runs them after the \
                     lanes, through the checker, with its argv one at a time: {}",
                    timed.join(" ")
                ));
            }
        } else if argv.iter().any(|w| w.contains("host_clock")) && !checked {
            errors.push(format!(
                "{AT}: step {name} runs the tests on the host's clock but not through the checker"
            ));
        }
        let half = argv.last().is_some_and(|w| w == TOGETHER || w == ALONE);
        if of_the_proxy(argv) && !half {
            errors.push(format!(
                "{AT}: step {name} runs {PROXY_TESTS} with neither {TOGETHER} nor {ALONE}: its \
                 tests on the host's clock run beside the lanes"
            ));
        }
        let cargo_test = argv.windows(2).any(|w| w[0] == "cargo" && w[1] == "test")
            || argv.iter().any(|w| w.contains("cargo test"));
        if cargo_test && !checked && !argv.iter().any(|w| w == "--doc") {
            errors.push(format!(
                "{AT}: step {name} runs cargo test with the tests on the host's clock among the \
                 others, its output read by no checker"
            ));
        }
    }
    if skips == 0 {
        errors.push(format!("{AT}: no step of its plan skips {FILTER}"));
    }
    if !steps.iter().any(|(_, argv)| of_the_proxy(argv)) {
        errors.push(format!("{AT}: no step of its plan runs {PROXY_TESTS}"));
    }
}

/// The commands ci/proxy-tests.sh runs with `args`, one argv each, as bash runs it: python3 and
/// cargo are stand-ins that say their arguments.
fn proxy_commands(root: &Path, args: &[&str]) -> Result<Vec<Vec<String>>, String> {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let mut path = dir.path().as_os_str().to_owned();
    path.push(":/usr/bin:/bin");
    for name in ["python3", "cargo"] {
        let at = dir.path().join(name);
        let said = "#!/bin/sh\nprintf '%s' \"${0##*/}\"\nprintf '\\t%s' \"$@\"\necho\n";
        std::fs::write(&at, said).map_err(|e| e.to_string())?;
        std::fs::set_permissions(&at, std::fs::Permissions::from_mode(0o755))
            .map_err(|e| e.to_string())?;
    }
    let out = Command::new("bash")
        .arg(root.join(PROXY_TESTS))
        .args(args)
        .env("PATH", path)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("bash did not start: {e}"))?;
    if !out.status.success() {
        let said = String::from_utf8_lossy(&out.stderr);
        return Err(format!("ended with {}: {}", out.status, said.trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| l.split('\t').map(String::from).collect())
        .collect())
}

/// ci/proxy-tests.sh as bash runs it, read against the partition.
fn proxy_tests(root: &Path, errors: &mut Vec<String>) {
    const AT: &str = PROXY_TESTS;
    let mut halves = Vec::new();
    for args in [&["-q", TOGETHER][..], &["-q", ALONE], &["-q"], &[]] {
        match proxy_commands(root, args) {
            Ok(commands) => halves.push(commands),
            Err(e) => return errors.push(format!("{AT} {}: {e}", args.join(" "))),
        }
    }
    let (together, alone) = (&halves[0], &halves[1]);
    let mut read = BTreeSet::new();
    let mut want = Vec::new();
    for argv in together {
        let words: Vec<&str> = argv.iter().map(String::as_str).collect();
        let said = words.join(" ");
        let ["python3", "-I", "ci/host-clock-ran.py", "absent", listed, "cargo", "test", ..] =
            words.as_slice()
        else {
            errors.push(format!(
                "{AT}: a command of {TOGETHER} not under the checker's absent: {said}"
            ));
            continue;
        };
        read.extend(listed.split(',').map(String::from));
        let Some(mut timed) = timed_argv(argv) else {
            errors.push(format!(
                "{AT}: a command of {TOGETHER} that does not skip {FILTER}: {said}"
            ));
            continue;
        };
        timed[3] = "ran".to_string();
        want.push(timed);
    }
    if want.is_empty() || want != *alone {
        errors.push(format!(
            "{AT}: {ALONE} does not run, through the checker and one at a time, the tests each \
             command of {TOGETHER} skips: {alone:?}, not {want:?}"
        ));
    }
    let listed: BTreeSet<String> = PROXY_INVENTORIES.map(String::from).into();
    if read != listed {
        errors.push(format!("{AT}: reads {read:?}, not {listed:?}"));
    }
    let both = [together.as_slice(), alone].concat();
    let bare = |c: &Vec<Vec<String>>| -> Vec<Vec<String>> {
        c.iter()
            .map(|a| a.iter().filter(|w| *w != "-q").cloned().collect())
            .collect()
    };
    if halves[2] != both || halves[3] != bare(&both) {
        errors.push(format!(
            "{AT}: with neither {TOGETHER} nor {ALONE}, it does not run one half, then the other"
        ));
    }
}

// ---- .github/workflows/ci.yml, as GitHub reads it.

/// A step of a job of the workflow, what the guard reads of it.
#[derive(Debug, Default)]
struct Step {
    job: String,
    name: String,
    /// The line its script begins on, and the script.
    run: Option<(usize, String)>,
    /// The lines of its `run:`, its key's and its script's, first and last.
    run_lines: Option<(usize, usize)>,
    shell: Option<String>,
    env: Vec<String>,
    workdir: Option<String>,
    cond: Option<String>,
    continue_on_error: Option<String>,
}

fn indent(line: &str) -> usize {
    line.len() - line.trim_start_matches(' ').len()
}

/// A YAML line without its comment: from ` #` on (the guard reads no quoted `#`).
fn uncommented(line: &str) -> &str {
    let line = if line.trim_start().starts_with('#') {
        ""
    } else {
        line
    };
    line.find(" #").map_or(line, |at| &line[..at]).trim_end()
}

/// The steps of every job of a workflow, read by their indentation.
fn workflow_steps(text: &str) -> Result<Vec<Step>, String> {
    let lines: Vec<&str> = text.lines().collect();
    let blank = |l: &str| uncommented(l).trim().is_empty();
    let jobs = lines
        .iter()
        .position(|l| uncommented(l) == "jobs:")
        .ok_or("no `jobs:`")?;
    let (mut out, mut job, mut jobs_indent) = (Vec::new(), None::<String>, None);
    let mut i = jobs + 1;
    while i < lines.len() {
        let line = lines[i];
        if blank(line) {
            i += 1;
            continue;
        }
        let at = indent(line);
        if at == 0 {
            break;
        }
        let ji = *jobs_indent.get_or_insert(at);
        if at < ji {
            return Err(format!(
                "line {}: an indent under jobs the guard does not read",
                i + 1
            ));
        }
        if at == ji {
            let key = uncommented(line).trim().strip_suffix(':');
            let key =
                key.ok_or_else(|| format!("line {}: a job the guard does not read", i + 1))?;
            job = Some(key.to_string());
        } else if uncommented(line).trim() == "steps:" {
            let job = job
                .clone()
                .ok_or_else(|| format!("line {}: steps of no job", i + 1))?;
            let (steps_indent, mut item) = (at, None);
            i += 1;
            while i < lines.len() {
                let line = lines[i];
                if blank(line) {
                    i += 1;
                    continue;
                }
                let at = indent(line);
                if at <= steps_indent {
                    break;
                }
                let ii = *item.get_or_insert(at);
                if at != ii || !line.trim_start().starts_with("- ") {
                    return Err(format!(
                        "line {}: a line of the steps of job {job} that is not a step",
                        i + 1
                    ));
                }
                let start = i;
                i += 1;
                while i < lines.len() && (lines[i].trim().is_empty() || indent(lines[i]) > ii) {
                    i += 1;
                }
                out.push(workflow_step(&job, &lines, (start, i), ii)?);
            }
            continue;
        }
        i += 1;
    }
    Ok(out)
}

/// The step of `job` on `lines[range]`, an item of a list indented `ii`.
fn workflow_step(
    job: &str,
    lines: &[&str],
    range: (usize, usize),
    ii: usize,
) -> Result<Step, String> {
    let (start, end) = range;
    let ki = ii + 2;
    let mut step = Step {
        job: job.to_string(),
        ..Step::default()
    };
    let mut k = start;
    while k < end {
        let line = lines[k];
        let body = if k == start {
            &line[ki..]
        } else if uncommented(line).trim().is_empty() {
            k += 1;
            continue;
        } else if indent(line) == ki {
            line.trim_start()
        } else {
            return Err(format!("line {}: an indent the guard does not read", k + 1));
        };
        let (key, rest) = body
            .split_once(':')
            .ok_or_else(|| format!("line {}: a key the guard does not read", k + 1))?;
        let key = key.trim();
        let mut e = k + 1;
        while e < end && (lines[e].trim().is_empty() || indent(lines[e]) > ki) {
            e += 1;
        }
        let (rest, more) = (rest.trim(), &lines[k + 1..e]);
        // In a script, a line folded into the one before is joined to it as the shell joins
        // a line that ends in `\`: one command, its lines kept.
        let fold = if key == "run" { " \\\n" } else { " " };
        let value = if rest.starts_with('|') || rest.starts_with('>') {
            let at = more
                .iter()
                .filter(|l| !l.trim().is_empty())
                .map(|l| indent(l))
                .min()
                .unwrap_or(0);
            let content: Vec<&str> = more.iter().map(|l| l.get(at..).unwrap_or("")).collect();
            let sep = if rest.starts_with('>') { fold } else { "\n" };
            (k + 2, content.join(sep).trim_end().to_string())
        } else if rest.is_empty() {
            let mut nested: Vec<String> = more
                .iter()
                .map(|l| uncommented(l).trim().to_string())
                .filter(|l| !l.is_empty())
                .collect();
            nested.sort();
            (k + 2, nested.join("\n"))
        } else {
            let mut value = scalar(rest)
                .ok_or_else(|| format!("line {}: a value the guard does not read", k + 1))?;
            for line in more {
                let line = uncommented(line).trim();
                if !line.is_empty() {
                    value.push_str(fold);
                    value.push_str(line);
                }
            }
            (k + 1, value)
        };
        match key {
            "name" => step.name = value.1,
            "run" => {
                step.run = Some(value);
                step.run_lines = Some((k + 1, e));
            }
            "shell" => step.shell = Some(value.1),
            "env" => step.env = value.1.lines().map(String::from).collect(),
            "working-directory" => step.workdir = Some(value.1),
            "if" => step.cond = Some(value.1),
            "continue-on-error" => step.continue_on_error = Some(value.1),
            _ => {}
        }
        k = e;
    }
    Ok(step)
}

/// A YAML scalar written on one line: quoted (and closed there) or plain.
fn scalar(rest: &str) -> Option<String> {
    let mut out = String::new();
    if let Some(quoted) = rest.strip_prefix('"') {
        let mut chars = quoted.chars();
        while let Some(c) = chars.next() {
            match c {
                '\\' => out.push(chars.next()?),
                '"' => return chars.as_str().trim().is_empty().then_some(out),
                c => out.push(c),
            }
        }
        None
    } else if let Some(quoted) = rest.strip_prefix('\'') {
        let mut chars = quoted.chars().peekable();
        while let Some(c) = chars.next() {
            if c != '\'' {
                out.push(c);
            } else if chars.peek() == Some(&'\'') {
                chars.next();
                out.push('\'');
            } else {
                return chars.collect::<String>().trim().is_empty().then_some(out);
            }
        }
        None
    } else {
        Some(uncommented(rest).to_string())
    }
}

/// Whether a line of the workflow, read as words, runs a cargo test: the net under the steps the
/// guard reads (every such line must be in a step's script), and what makes a step one that runs
/// tests.
fn says_cargo_test(line: &str) -> bool {
    if line.trim_start().starts_with('#') {
        return false;
    }
    let words: Vec<&str> = line
        .split_whitespace()
        .map(|w| w.trim_matches(['"', '\'', '(', '`', '{']))
        .collect();
    words.iter().enumerate().any(|(at, w)| {
        if *w != "cargo" && !w.ends_with("/cargo") {
            return false;
        }
        let mut k = at + 1;
        while let Some(w) = words.get(k) {
            if matches!(*w, "--config" | "-C" | "-Z" | "--color") {
                k += 2;
            } else if w.starts_with('+') || w.starts_with('-') {
                k += 1;
            } else {
                break;
            }
        }
        matches!(words.get(k), Some(&("test" | "t" | "nextest")))
    })
}

/// The workflows read against the partition: ci.yml, and every other one with a `cargo test`.
fn workflows(root: &Path, errors: &mut Vec<String>) {
    const DIR: &str = ".github/workflows";
    let mut files: Vec<String> = std::fs::read_dir(root.join(DIR))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| {
            Path::new(n)
                .extension()
                .is_some_and(|e| e == "yml" || e == "yaml")
        })
        .collect();
    files.sort();
    if !files.iter().any(|f| f == "ci.yml") {
        errors.push(format!("{DIR}/ci.yml: not there"));
    }
    for file in files {
        let at = format!("{DIR}/{file}");
        match std::fs::read_to_string(root.join(&at)) {
            Ok(text) if file == "ci.yml" || text.lines().any(says_cargo_test) => {
                workflow(&at, &text, errors);
            }
            Ok(_) => {}
            Err(e) => errors.push(format!("{at}: {e}")),
        }
    }
}

/// A script as the guard compares two: its `\` continuations joined, each line's whitespace runs
/// made one space, its blank lines dropped.
fn flat_script(script: &str) -> String {
    let joined = script.replace("\\\n", " ");
    let lines: Vec<String> = joined
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect();
    lines.join("\n")
}

/// The workflow `text`, at `at`, read against the partition.
fn workflow(at: &str, text: &str, errors: &mut Vec<String>) {
    let steps = match workflow_steps(text) {
        Ok(steps) => steps,
        Err(e) => return errors.push(format!("{at}: {e}")),
    };
    for (n, line) in text.lines().enumerate() {
        let read = steps
            .iter()
            .any(|s| s.run_lines.is_some_and(|(a, b)| (a..=b).contains(&(n + 1))));
        if says_cargo_test(line) && !read {
            errors.push(format!(
                "{at}:{}: a cargo test the guard does not read as the script of a step",
                n + 1
            ));
        }
    }
    let (absent, ran) = (checker_shell("absent"), checker_shell("ran"));
    let (skip, alone) = (
        format!("--skip {FILTER}"),
        format!("{FILTER} --test-threads=1"),
    );
    let mut skips = 0;
    let mut proxy = 0;
    for (k, step) in steps.iter().enumerate() {
        let Some((line, script)) = &step.run else {
            continue;
        };
        let run = flat_script(script);
        let what = format!("{at}:{line}: job {}, step '{}'", step.job, step.name);
        let shell = step.shell.as_deref();
        if run.contains(PROXY_TESTS) {
            proxy += 1;
            let ignored = step
                .continue_on_error
                .as_deref()
                .is_some_and(|v| v != "false");
            if run.trim() != format!("bash {PROXY_TESTS}") || step.cond.is_some() || ignored {
                errors.push(format!(
                    "{what} does not run {PROXY_TESTS} whole, alone in its step, under no \
                     condition: the tests it skips may not run, or fail unseen"
                ));
            }
        }
        if run.contains(&skip) {
            skips += 1;
            if shell != Some(absent.as_str()) {
                errors.push(format!(
                    "{what} skips {FILTER} but its output is not read by the checker (shell: \
                     {absent})"
                ));
            }
            let want = run.replace(&skip, &alone);
            let follows = steps[k + 1..].iter().any(|other| {
                other.job == step.job
                    && other.shell.as_deref() == Some(ran.as_str())
                    && other.env == step.env
                    && other.workdir == step.workdir
                    && other
                        .run
                        .as_ref()
                        .is_some_and(|(_, s)| flat_script(s) == want)
            });
            if !follows {
                errors.push(format!(
                    "{what} skips {FILTER} and no step of its job runs them after it, through \
                     the checker, with its command one at a time: {want}"
                ));
            }
        } else if shell == Some(absent.as_str()) {
            errors.push(format!(
                "{what} runs cargo test with the tests on the host's clock among the others: \
                 under the checker's absent, it skips nothing"
            ));
        }
        if shell == Some(ran.as_str()) {
            let threads = run
                .split_whitespace()
                .find_map(|w| w.strip_prefix("--test-threads="));
            match threads {
                Some("1") => {}
                Some(n) => errors.push(format!(
                    "{what} runs the tests on the host's clock with --test-threads={n}, not 1"
                )),
                None => errors.push(format!(
                    "{what} runs the tests on the host's clock without --test-threads=1"
                )),
            }
            let ignored = step
                .continue_on_error
                .as_deref()
                .is_some_and(|v| v != "false");
            if step.cond.is_some() || ignored {
                errors.push(format!(
                    "{what} runs the tests on the host's clock under a condition or with \
                     continue-on-error: they may not run, or fail unseen"
                ));
            }
        } else if shell != Some(absent.as_str())
            && (run.lines().any(says_cargo_test) || run.contains(FILTER))
        {
            errors.push(format!(
                "{what} runs cargo test with the tests on the host's clock among the others, \
                 its output read by no checker"
            ));
        }
    }
    if at.ends_with("/ci.yml") && skips == 0 {
        errors.push(format!("{at}: no step skips {FILTER}"));
    }
    if at.ends_with("/ci.yml") && proxy == 0 {
        errors.push(format!("{at}: no step runs {PROXY_TESTS}"));
    }
}

// ---- The guard's own tests: copies of the tree, each changed as a case of the sixth audit of
// the tests made to hold on a loaded host (2026-12-20) or as a way the guard could be blinded.

/// The workflow, from the root.
const YML: &str = ".github/workflows/ci.yml";
/// The one place a fixture adds a module host_clock to: the root of a file whose tests have one.
const REMOTE_VERIFY: &str = "x0ne-infer/src/remote_verify.rs";

/// A copy of the files of the tree the guard reads, in a temporary directory, to change: the
/// manifests, ci/inside.sh and what it sources, the workflow, and the Rust files of the
/// inventory's tests with those that declare them, and remote_verify.rs.
struct Fixture(tempfile::TempDir);

impl Fixture {
    fn new() -> Self {
        let from = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("the workspace's root");
        let dir = tempfile::tempdir().expect("a temporary directory");
        let mut files: Vec<String> = ["Cargo.toml", "ci/inside.sh", YML, INVENTORY, PROXY_TESTS]
            .into_iter()
            .chain(PROXY_INVENTORIES)
            .map(String::from)
            .collect();
        for entry in std::fs::read_dir(from).expect("the root").flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            for file in ["Cargo.toml", "ci/steps.sh"] {
                if from.join(&name).join(file).is_file() {
                    files.push(format!("{name}/{file}"));
                }
            }
        }
        for file in [
            "lib.rs",
            "session_batch.rs",
            "session_batch/tests.rs",
            "session_batch/tests/keys.rs",
            "session_batch/tests/across.rs",
            "api_contract_tests.rs",
            "attest_v2.rs",
            "bench_load_tests.rs",
            "bench_tests.rs",
            "candle_backend.rs",
            "cloud_e2e_tests.rs",
            "cloud_probe.rs",
            "collateral_abreast_tests.rs",
            "core_batch.rs",
            "cpu_waits.rs",
            "e2e_td_tests.rs",
            "egress.rs",
            "harden.rs",
            "local_api.rs",
            "registry/mod.rs",
            "registry/tests.rs",
            "remote_verify.rs",
            "served_load_tests.rs",
            "server.rs",
        ] {
            files.push(format!("x0ne-infer/src/{file}"));
        }
        files.push("x0ne-infer/tests/relay_body_intake.rs".to_string());
        for file in [
            "src/lib.rs",
            "src/proxy.rs",
            "src/release.rs",
            "tests/fail_closed.rs",
            "tests/keep_warm.rs",
            "tests/key_reuse.rs",
            "tests/warm_key.rs",
        ] {
            files.push(format!("x0ne-proxy/{file}"));
        }
        for file in &files {
            let to = dir.path().join(file);
            std::fs::create_dir_all(to.parent().expect("a parent")).expect("its directory");
            std::fs::copy(from.join(file), &to).unwrap_or_else(|e| panic!("{file}: {e}"));
        }
        Self(dir)
    }

    fn read(&self, file: &str) -> String {
        std::fs::read_to_string(self.0.path().join(file)).unwrap_or_else(|e| panic!("{file}: {e}"))
    }

    fn write(&self, file: &str, text: &str) {
        let to = self.0.path().join(file);
        std::fs::create_dir_all(to.parent().expect("a parent")).expect("its directory");
        std::fs::write(to, text).unwrap_or_else(|e| panic!("{file}: {e}"));
    }

    /// `file` with `from`, which must be there once (or the case is not the one meant), as `to`.
    #[track_caller]
    fn edit(&self, file: &str, from: &str, to: &str) {
        let text = self.read(file);
        assert_eq!(
            text.matches(from).count(),
            1,
            "{file}: `{from}` is not there once: the case is not the one meant"
        );
        self.write(file, &text.replacen(from, to, 1));
    }

    fn append(&self, file: &str, text: &str) {
        self.write(file, &(self.read(file) + text));
    }

    /// The steps of the workflow (an item `- ` and its lines) that `drop` names, dropped: how many.
    fn drop_steps(&self, drop: impl Fn(&str) -> bool) -> usize {
        let indent = |l: &str| l.len() - l.trim_start().len();
        let text = self.read(YML);
        let lines: Vec<&str> = text.lines().collect();
        let (mut kept, mut dropped, mut i) = (Vec::new(), 0, 0);
        while i < lines.len() {
            let at = indent(lines[i]);
            let mut end = i + 1;
            if lines[i].trim_start().starts_with("- ") {
                while end < lines.len() && !lines[end].trim().is_empty() && indent(lines[end]) > at
                {
                    end += 1;
                }
                if drop(&lines[i..end].join("\n")) {
                    dropped += 1;
                    i = end;
                    continue;
                }
            }
            kept.extend_from_slice(&lines[i..end]);
            i = end;
        }
        self.write(YML, &(kept.join("\n") + "\n"));
        dropped
    }

    fn errors(&self) -> Vec<String> {
        errors(self.0.path())
    }

    /// The guard fails the tree, with an error that says `why`.
    #[track_caller]
    fn fails(&self, why: &str) {
        let errors = self.errors();
        assert!(
            errors.iter().any(|e| e.contains(why)),
            "the guard accepted the tree, or failed it but not for `{why}`: {errors:#?}"
        );
    }
}

/// The copy of the tree as it is holds: a failure of a case below is the case's.
#[test]
fn the_tree_as_it_is_holds() {
    let errors = Fixture::new().errors();
    assert!(errors.is_empty(), "{errors:#?}");
}

/// Finding 2 of the sixth audit, its first case: the three steps of ALONE taken out of the default
/// list. The steps of tests at once still skip the tests on the host's clock, and no step runs them.
#[test]
fn the_timing_steps_out_of_the_default_list_fail() {
    let f = Fixture::new();
    f.edit(
        "ci/inside.sh",
        " test-timing test-timing-all test-timing-proxy test-timing-release $EXTRA_STEPS}",
        " $EXTRA_STEPS}",
    );
    f.fails("step test-timing of ALONE is not in the default list (STEPS)");
}

/// Finding 2 of the sixth audit, its second case: test-timing in lane a, beside the other lanes.
#[test]
fn a_timing_step_in_a_lane_fails() {
    let f = Fixture::new();
    f.edit(
        "ci/inside.sh",
        "LANE_A=\"clippy test test-doc\"",
        "LANE_A=\"clippy test test-doc test-timing\"",
    );
    f.fails("step test-timing of ALONE is in the lane LANE_A");
}

/// The same, the lane written another way: the guard reads the lists as bash does, not their text.
#[test]
fn a_timing_step_in_a_lane_written_otherwise_fails() {
    let f = Fixture::new();
    f.edit(
        "ci/inside.sh",
        "LANE_D=\"test-release\"",
        "LANE_D='test-release'\nLANE_D+=' test-timing-release'",
    );
    f.fails("step test-timing-release of ALONE is in the lane LANE_D");
}

/// A step of ALONE run before the lanes are waited for, from no lane: beside every lane.
#[test]
fn a_timing_step_before_the_lanes_are_waited_for_fails() {
    let f = Fixture::new();
    f.edit(
        "ci/inside.sh",
        "  lane $LANE_LIGHT & light=$!",
        "  run_step test-timing\n  lane $LANE_LIGHT & light=$!",
    );
    f.fails("step test-timing of ALONE runs before the lanes are waited for");
}

/// Finding 2 of the sixth audit, its third case: a module host_clock in remote_verify.rs, which
/// the fixed list of files did not read. Its test is no test of the inventory.
#[test]
fn a_module_host_clock_added_to_remote_verify_fails() {
    let f = Fixture::new();
    f.append(
        REMOTE_VERIFY,
        "\n#[cfg(test)]\nmod host_clock {\n    #[test]\n    fn a_test_no_one_listed() {}\n}\n",
    );
    f.fails(
        "remote_verify::host_clock::a_test_no_one_listed: a test in a module host_clock that the \
         inventory does not list",
    );
}

/// Finding 1 of the sixth audit: the workflow's step `test (nvml)` skips the tests on the host's
/// clock and no step runs them with its features. The case is the workflow as the audit read it.
#[test]
fn the_nvml_step_without_a_timing_step_of_its_features_fails() {
    let f = Fixture::new();
    f.drop_steps(|s| s.contains("--features x0ne-infer/nvml") && s.contains(":: --test-threads=1"));
    assert!(
        f.read(YML)
            .contains("--features x0ne-infer/nvml --no-fail-fast -- --skip ::host_clock::"),
        "the workflow's nvml step that skips them is gone: not the audit's case"
    );
    f.fails("step 'test (nvml)' skips ::host_clock:: and no step of its job runs them");
}

/// Every step of the workflow that runs the tests on the host's clock dropped.
#[test]
fn the_timing_steps_of_the_workflow_dropped_fail() {
    let f = Fixture::new();
    assert!(f.drop_steps(|s| s.contains("::host_clock:: --test-threads=1")) > 0);
    f.fails("skips ::host_clock:: and no step of its job runs them");
}

/// A timing step of the workflow without `--test-threads=1`: the tests on the host's clock beside
/// one another.
#[test]
fn a_timing_step_of_the_workflow_not_one_at_a_time_fails() {
    let f = Fixture::new();
    f.edit(
        YML,
        "--all-targets --no-fail-fast -- ::host_clock:: --test-threads=1",
        "--all-targets --no-fail-fast -- ::host_clock::",
    );
    f.fails("runs the tests on the host's clock without --test-threads=1");
}

/// A step of the workflow that no longer skips them: they run beside the others.
#[test]
fn a_workflow_step_that_runs_them_beside_the_others_fails() {
    let f = Fixture::new();
    f.edit(
        YML,
        "--all-targets --no-fail-fast -- --skip ::host_clock::",
        "--all-targets --no-fail-fast",
    );
    f.fails("runs cargo test with the tests on the host's clock among the others");
}

/// A timing step of the workflow written in a form the guard does not read (a double-quoted
/// scalar over two lines, valid YAML): the guard fails, it does not skip the step.
#[test]
fn a_workflow_step_the_guard_cannot_read_fails() {
    let f = Fixture::new();
    f.edit(
        YML,
        "run: |\n          cargo test --locked --workspace --exclude x0ne-proxy --all-targets \
         --no-fail-fast -- ::host_clock:: --test-threads=1",
        "run: \"cargo test --locked --workspace --exclude x0ne-proxy --all-targets\n          \
         --no-fail-fast -- ::host_clock:: --test-threads=1\"",
    );
    f.fails("does not read");
}

/// The same step as a block over three lines: still read, and still held to one thread.
#[test]
fn the_workflow_reformatted_still_holds_and_still_fails() {
    let f = Fixture::new();
    f.edit(
        YML,
        "run: |\n          cargo test --locked --workspace --exclude x0ne-proxy --all-targets \
         --no-fail-fast -- ::host_clock:: --test-threads=1",
        "run: |\n          cargo test --locked --workspace --exclude x0ne-proxy \\\n            --all-targets \
         --no-fail-fast \\\n            -- ::host_clock:: --test-threads=1",
    );
    let errors = f.errors();
    assert!(errors.is_empty(), "{errors:#?}");
    f.edit(
        YML,
        "            -- ::host_clock:: --test-threads=1",
        "            -- ::host_clock:: --test-threads=4",
    );
    f.fails("runs the tests on the host's clock with --test-threads=4, not 1");
}

/// A module host_clock whose file the guard cannot tokenize (a brace never closed): it fails, it
/// does not skip the file.
#[test]
fn a_module_host_clock_the_guard_cannot_read_fails() {
    let f = Fixture::new();
    f.append(
        REMOTE_VERIFY,
        "\n#[cfg(test)]\nmod host_clock {\n    #[test]\n    fn never_closed() {\n}\n",
    );
    f.fails("x0ne-infer/src/remote_verify.rs: cannot read");
}

/// A module host_clock in a function's body: no test libtest runs, and no module the guard can
/// place; it fails rather than pass by it.
#[test]
fn a_module_host_clock_inside_a_function_fails() {
    let f = Fixture::new();
    f.append(
        REMOTE_VERIFY,
        "\n#[cfg(test)]\nfn holds_a_module() {\n    mod host_clock {\n        #[test]\n        fn \
         never_collected() {}\n    }\n}\n",
    );
    f.fails("no target of the workspace reaches as an item");
}

/// A module host_clock in another workspace (x0ne-core's), whose tests make ci runs in lane e.
#[test]
fn a_module_host_clock_of_another_workspace_fails() {
    let f = Fixture::new();
    f.write(
        "x0ne-core/runtime/src/timing.rs",
        "#[cfg(test)]\nmod host_clock {\n    #[test]\n    fn run_by_no_step_alone() {}\n}\n",
    );
    f.fails("no target of the workspace reaches as an item");
}

/// A macro among the items of a module host_clock: the tests it adds cannot be counted.
#[test]
fn a_macro_in_a_module_host_clock_fails() {
    let f = Fixture::new();
    f.edit(
        "x0ne-infer/src/cpu_waits.rs",
        "mod host_clock {\n    use super::*;\n",
        "mod host_clock {\n    use super::*;\n\n    more_tests!();\n",
    );
    f.fails("a macro in a module host_clock");
}

/// A test of the inventory out of its module host_clock: the inventory holds a test no step runs
/// alone (the guard of before caught it too).
#[test]
fn a_listed_test_out_of_its_module_fails() {
    let f = Fixture::new();
    f.edit(
        "x0ne-infer/src/cpu_waits.rs",
        "mod host_clock {",
        "mod host_clockwork {",
    );
    f.fails("a_thread_s_count_holds_its_waits_for_a_cpu_and_no_sleep");
}

// ---- The times held from above beside the other tests.

/// The fns the guard names in a workspace of one library, `text`, for a bound beside other tests.
fn named_in(text: &str) -> Vec<String> {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let write = |at: &str, text: &str| {
        let path = dir.path().join(at);
        std::fs::create_dir_all(path.parent().expect("a directory")).expect("made");
        std::fs::write(path, text).expect("written");
    };
    write("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n");
    write("a/Cargo.toml", "[package]\nname = \"a\"\n");
    write("a/src/lib.rs", text);
    let mut errors = Vec::new();
    modules(dir.path(), &BTreeMap::new(), &mut errors);
    let named = errors.iter().filter_map(|e| {
        let (at, _) = e.split_once(": holds a time of the host's clock from above")?;
        at.starts_with("a/")
            .then(|| at.rsplit(' ').next().unwrap_or(at).to_string())
    });
    named.collect()
}

/// The same of these tests, in a module of their own.
fn beside(tests: &str) -> Vec<String> {
    named_in(&format!("#[cfg(test)]\nmod tests {{\n{tests}\n}}\n"))
}

/// A test that holds an elapsed time under a bound, added beside the others. In each spelling the
/// tree had on 2026-12-22: read in the assert, bound to a name, made of two such names, compared
/// from the other side, within an `assert_eq!`, among other conditions.
#[test]
fn a_time_of_the_host_s_clock_held_from_above_beside_others_fails() {
    for assert in [
        "assert!(t.elapsed() < Duration::from_millis(50));",
        "let took = t.elapsed(); assert!(took >= wait && took < wait + ms(500), \"{took:?}\");",
        "let mut took = end.duration_since(t); assert!(took <= Duration::from_secs(29));",
        "let a = t.elapsed(); let apart = a.abs_diff(b); assert!(apart < ms(120));",
        "let took = t.elapsed(); assert!(floor > took);",
        "let took = t.elapsed(); assert_eq!(took < floor, !stream);",
        "let head = t.elapsed(); assert!(head.abs_diff(tick) < tick / 2, \"{head:?}\");",
        "let took = t.elapsed(); let ok = || { assert!(!(took < floor && ready)); }; ok();",
        "assert!(t.elapsed().as_secs() < 5);",
    ] {
        let named = beside(&format!("#[test]\nfn a_new_one() {{ {assert} }}"));
        assert_eq!(named, ["a_new_one"], "{assert}");
    }
}

/// What fails no host that is late: a lower bound, a guard of 30 s or more, tokio's paused clock,
/// a count, a name that is no time, a type's brackets, a shift.
#[test]
fn a_time_that_no_late_host_fails_holds_beside_others() {
    for (attr, body) in [
        (
            "#[test]",
            "let took = t.elapsed(); assert!(took >= wait && n < 3);",
        ),
        ("#[test]", "assert!(t.elapsed() < Duration::from_secs(30));"),
        (
            "#[test]",
            "assert!(t.elapsed().as_secs() < 40); assert!(t.elapsed() < Duration::from_mins(2));",
        ),
        (
            "#[tokio::test(start_paused = true)]",
            "assert!(t.elapsed() < Duration::from_millis(10));",
        ),
        (
            "#[test]",
            "tokio::time::pause(); assert!(t.elapsed() < Duration::from_millis(10));",
        ),
        (
            "#[test]",
            "let took = t.elapsed(); assert!(steps.took < 4); assert!(1 << 3 > n);",
        ),
        (
            "#[test]",
            "let now = t.elapsed(); assert!(Instant::now() < bound);",
        ),
        (
            "#[test]",
            "let took = t.elapsed(); assert!(f::<Duration>(took)); assert!(wait < took);",
        ),
    ] {
        let named = beside(&format!("{attr}\nfn a_new_one() {{ {body} }}"));
        assert!(named.is_empty(), "{body}: {named:?}");
    }
}

/// A bound on the host's clock that no `assert!` shows beside its `elapsed()`: 21 shapes of
/// 2026-12-22, each by the fn that holds it. The guard read asserts alone and named none.
#[test]
fn a_bound_past_a_helper_a_field_or_an_if_is_seen() {
    names_each(&[
        // What a helper returns: alone, made a number, in a tuple and through a task and a list.
        (
            "one",
            "fn ask() -> Duration { let t = Instant::now(); call(); t.elapsed() }
             #[test] fn one() { let n = ask(); assert!(n < Duration::from_secs(2)); }",
        ),
        (
            "one",
            "fn ask_ms() -> u64 { let t = Instant::now(); call(); t.elapsed().as_millis() as u64 }
             #[test] fn one() { assert!(ask_ms() < 500); }",
        ),
        (
            "one",
            "fn ask(n: u8) -> JoinHandle<(u16, Duration)> {
                 tokio::spawn(async move { let t = Instant::now(); (call(n), t.elapsed()) })
             }
             #[tokio::test] async fn one() {
                 let all: Vec<_> = (0..3).map(|n| ask(n)).collect();
                 for caller in all {
                     let (status, after) = timeout(LONG, caller).await.unwrap().unwrap();
                     assert_eq!(status, 503);
                     assert!(after < Duration::from_secs(6));
                 }
             }",
        ),
        // What a helper is given.
        (
            "check",
            "fn check(what: &str, after: Duration) { assert!(after < FLOOR, \"{what}\"); }
             #[test] fn one() { let t = Instant::now(); call(); check(\"one\", t.elapsed()); }",
        ),
        // What a struct keeps: in its literal, by its field's own name, set later; a JSON key.
        (
            "one",
            "struct Reply { status: u16, took: Duration }
             fn ask() -> Reply { let t = Instant::now(); Reply { status: call(), took: t.elapsed() } }
             #[test] fn one() { let r = ask(); assert!(r.took <= Duration::from_secs(2)); }",
        ),
        (
            "one",
            "struct Reply { took: Duration }
             fn ask() -> Reply { let t = Instant::now(); call(); let took = t.elapsed(); Reply { took } }
             #[test] fn one() { let Reply { took: n } = ask(); assert!(n < Duration::from_secs(2)); }",
        ),
        (
            "one",
            "struct Seen { first: Option<Duration> }
             fn read(seen: &mut Seen, t: Instant) { call(); seen.first = Some(t.elapsed()); }
             #[test] fn one() { let s = seen(); assert!(s.first.unwrap() < Duration::from_secs(2)); }",
        ),
        (
            "one",
            "fn row() -> Value { let t = Instant::now(); json!({\"wait_s\": t.elapsed().as_secs_f64()}) }
             #[test] fn one() { let r = row(); assert!(r[\"wait_s\"].as_f64().unwrap() < 2.0); }",
        ),
        // What decides out of an assert: a list of failures, a flag, a pattern, a filter.
        (
            "one",
            "#[test] fn one() {
                 let mut failures = Vec::new();
                 let t = Instant::now(); let status = call(); let took = t.elapsed();
                 if status != 200 || (took >= floor()) != streamed { failures.push(took); }
                 assert!(failures.is_empty());
             }",
        ),
        (
            "one",
            "#[test] fn one() { let t = Instant::now(); call(); let took = t.elapsed();
                 let late = took > WAIT; assert!(!late); }",
        ),
        (
            "one",
            "#[test] fn one() { let t = Instant::now(); call();
                 assert!(matches!(t.elapsed(), took if took < WAIT)); }",
        ),
        (
            "one",
            "#[test] fn one() { let t = Instant::now(); call(); let took = t.elapsed();
                 assert!((WAIT..WAIT * 2).contains(&took)); }",
        ),
        (
            "one",
            "#[test] fn one() { let mut gaps = Vec::new(); let t = Instant::now();
                 for _ in 0..9 { call(); gaps.push(t.elapsed()); }
                 assert!(gaps.iter().max().unwrap() <= &WAIT); }",
        ),
        (
            "one",
            "#[test] fn one() { let t = Instant::now(); call();
                 assert_eq!(t.elapsed(), Duration::ZERO); }",
        ),
        (
            "one",
            "#[test] fn one() { let t = Instant::now(); call();
                 assert!(LIFE.checked_sub(t.elapsed()).is_some()); }",
        ),
        // A lower bound where a late host makes it hold: turned round in the assert.
        (
            "one",
            "#[test] fn one() { let t = Instant::now(); call(); let took = t.elapsed();
                 assert!(!(took >= WAIT)); }",
        ),
        // The time a loop is given.
        (
            "until",
            "fn until(done: impl Fn() -> bool) { let end = Instant::now() + Duration::from_secs(10);
                 while !done() { assert!(Instant::now() < end); } }",
        ),
        // The host's clock where tokio's is not, or not alone, the paused one.
        (
            "one",
            "#[tokio::test] async fn one() { let t = tokio::time::Instant::now();
                 let words = Words { pause: 3 }; call(words.pause); let pause = 4;
                 let took = t.elapsed(); assert!(took < Duration::from_secs(3)); }",
        ),
        (
            "one",
            "#[tokio::test(start_paused = true)] async fn one() { let t = std::time::Instant::now();
                 call(); assert!(t.elapsed() < Duration::from_secs(3)); }",
        ),
        // A measure, a method.
        (
            "one",
            "#[test] #[ignore = \"a measure\"] fn one() { let t = Instant::now(); call();
                 let took = t.elapsed(); if took > SLOW { panic!(\"{took:?}\"); } }",
        ),
        (
            "Run::ends",
            "struct Run; impl Run { fn ends(&self, t: Instant) { call();
                 assert!(t.elapsed() < Duration::from_secs(4)); } }",
        ),
    ]);
}

/// A time held equal to something, or not, whatever it is: 15 shapes of 2026-12-23. The guard read
/// an equality in an assert alone, beside a word of time (`Duration`, `as_secs()`, `elapsed()`).
#[test]
fn a_time_held_equal_to_something_is_seen() {
    names_one(&[
        // Out of an assert, and past a `let` that no longer says its unit.
        "let on_time = t.elapsed().as_secs() == 0; assert!(on_time);",
        "let secs = t.elapsed().as_secs(); assert_eq!(secs, 0);",
        "let secs = t.elapsed().as_secs(); assert!(secs == 0);",
        "let secs = t.elapsed().as_secs(); assert_ne!(secs, 3);",
        "let secs = t.elapsed().as_secs(); if secs != 0 { panic!(\"late\"); }",
        "let secs = t.elapsed().as_secs(); assert_eq!(secs, u64::from(n > 3));",
        "let took = t.elapsed(); let on_time = took == WAIT; assert!(on_time);",
        // By a method.
        "let secs = t.elapsed().as_secs(); assert!(secs.eq(&0));",
        "assert!((t.elapsed() / 1000).is_zero());",
        // By a pattern.
        "match t.elapsed().as_secs() { 0 => {} n => panic!(\"{n}\"), }",
        "match t.elapsed() { Duration::ZERO => {} took => panic!(\"{took:?}\"), }",
        "let got = (call(), t.elapsed().as_secs()); assert!(matches!(got, (_, 0..=2)));",
        "if let 1.. = t.elapsed().as_secs() { panic!(\"late\"); }",
    ]);
    names_each(&[
        (
            "check",
            "fn check(secs: u64) { assert_eq!(0, secs); }
             #[test] fn one() { let t = Instant::now(); call(); check(t.elapsed().as_secs()); }",
        ),
        (
            "one",
            "fn ask() -> Duration { let t = Instant::now(); call(); t.elapsed() }
             #[test] fn one() { let secs = ask().as_secs(); assert_eq!(secs, 0); }",
        ),
    ]);
}

/// What a fn of a module host_clock gives one beside the others is held there; its own bounds, read
/// alone, are not named. On 2026-12-23 the guard left those fns out before it followed what they
/// give: two bounds of e2e_td_tests.rs were neither in the module nor listed.
#[test]
fn a_time_a_test_of_host_clock_gives_is_seen() {
    names_each(&[
        (
            "at_once",
            "fn at_once(took: Duration) { assert!(took < FLOOR); }
             mod host_clock { use super::*; #[test] fn one() { let t = Instant::now(); call();
                 at_once(t.elapsed()); assert!(t.elapsed() < FLOOR * 2); } }",
        ),
        (
            "at_once",
            "struct Reply { took: Duration }
             fn at_once(r: &Reply) { assert!(r.took < FLOOR); }
             mod host_clock { use super::*; struct Run; impl Run { fn asks(&self) {
                 let t = Instant::now(); call(); at_once(&Reply { took: t.elapsed() }); } } }",
        ),
    ]);
}

/// A time past a closure, what it returns or is given, or past a call with its types.
#[test]
fn a_bound_past_a_closure_or_a_typed_call_is_seen() {
    names_one(&[
        "let ask = || { let t = Instant::now(); call(); t.elapsed() }; assert!(ask() < WAIT);",
        "let at_once = |took: Duration, n: u8| assert!(took < WAIT, \"{n}\"); at_once(t.elapsed(), 3);",
        "let mut all = Vec::new(); all.push(t.elapsed());
         assert!(all.iter().all(|took: &Duration| *took < WAIT));",
        "let mut all = Vec::new(); all.push(t.elapsed());
         assert!(all.iter().sum::<Duration>() < WAIT);",
    ]);
}

/// The guard names a test of each body, past a clock's reading `t`.
#[track_caller]
fn names_one(bodies: &[&str]) {
    let one = |body| format!("#[test] fn one() {{ let t = Instant::now(); call(); {body} }}");
    let cases: Vec<_> = bodies.iter().map(|body| ("one", one(body))).collect();
    names_each(&cases);
}

/// Each text has one bound the guard names, that of the fn beside it.
#[track_caller]
fn names_each(cases: &[(&str, impl AsRef<str>)]) {
    let mut wrong = Vec::new();
    for (held, text) in cases {
        let text = text.as_ref();
        let named = beside(text);
        if named != [*held] {
            wrong.push(format!("{held} is not what is named, {named:?}: {text}"));
        }
    }
    assert!(wrong.is_empty(), "{} shapes: {wrong:#?}", wrong.len());
}

/// What is no such bound: a guard of 30 s by the name of what holds it, tokio's paused clock past a
/// helper, a tuple's other part, a count, another file's or struct's word, a date, served code.
#[test]
fn a_time_no_verdict_holds_from_above_is_not_named() {
    for text in [
        "const LONG: Duration = Duration::from_secs(40);
         #[test] fn one() { let t = Instant::now(); let end = LONG + ms(5); call();
             assert!(t.elapsed() < end); if t.elapsed() > LONG { panic!(); } }",
        "fn ask() -> Duration { let t = tokio::time::Instant::now(); call(); t.elapsed() }
         #[tokio::test(start_paused = true)] async fn one() { assert!(ask() < WAIT); }",
        "fn ask() -> (u16, Duration) { let t = Instant::now(); (call(), t.elapsed()) }
         #[test] fn one() { let (status, took) = ask(); assert!(status < 300, \"{took:?}\"); }",
        "#[test] fn one() { let t = Instant::now(); let mut all = Vec::new();
             all.push(t.elapsed()); assert!(all.len() < 4); assert!(t.elapsed() >= WAIT); }",
        "#[test] fn one() { let t = Instant::now(); let took = t.elapsed();
             let some = took.as_secs_f64() > 0.0; assert!(some && n() < 4); }",
        "fn ask() -> (u16, Duration) { let t = Instant::now(); (call(), t.elapsed()) }
         #[test] fn one() { let (status, took) = ask(); assert_eq!(status, 200, \"{took:?}\");
             let t = Instant::now(); match (call(), t.elapsed()) {
                 (200, took) => println!(\"{took:?}\"), (n, _) => panic!(\"{n}\"), } }",
        "#[test] fn one() { let (tx, rx) = channel(); let t = Instant::now(); call();
             tx.send(t.elapsed()).unwrap();
             match rx.recv() { Ok(took) => println!(\"{took:?}\"), Err(_) => panic!(), } }",
        "#[test] fn one() { let t = Instant::now(); match t.elapsed().as_secs() {
             n if call() == 200 => println!(\"{n}\"), _ => panic!(), } }",
        "#[test] fn one() {
             let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
             assert!(now < expires_at()); }",
    ] {
        let named = beside(text);
        assert!(named.is_empty(), "{named:?}: {text}");
    }
    let served = "pub fn wait(t: Instant) -> bool { let took = t.elapsed(); took < WAIT }";
    assert!(named_in(served).is_empty());
}

/// The shapes the header gives as not seen, each a real bound on the host's clock. One that comes to
/// be named fails here: the header is then to say so no more.
#[test]
fn what_the_header_says_is_not_seen_is_not_seen() {
    for text in [
        "#[test] fn one() { let t = Instant::now(); call();
             if t.elapsed().as_secs() > 0 { panic!(); } }",
        "#[test] fn one() { let t = Instant::now(); call(); let allowed = 0..2;
             assert!(allowed.contains(&t.elapsed().as_secs())); }",
        "#[test] fn one() { let t = Instant::now(); call();
             assert!(t.elapsed().as_secs_f64() * 1000.0 < 250.0); }",
        "fn ask() -> (u64, Duration) { let t = Instant::now(); call();
             (t.elapsed().as_millis() as u64, t.elapsed()) }
         #[test] fn one() { let (n, _) = ask(); assert!(n < 250); }",
        "fn row() -> Value { let t = Instant::now(); call();
             json!({\"latency\": t.elapsed().as_millis() as u64}) }
         #[test] fn one() { let r = row(); assert!(r[\"latency\"].as_u64().unwrap() < 250); }",
        "#[tokio::test] async fn one() { tokio::time::pause(); call(); tokio::time::resume();
             let t = tokio::time::Instant::now(); call(); assert!(t.elapsed() < WAIT); }",
        "#[tokio::test] async fn one() { let t = tokio::time::Instant::now(); call();
             assert!(t.elapsed() < WAIT); tokio::time::pause(); call(); }",
        "#[tokio::test(start_paused = false)] async fn one() {
             let t = tokio::time::Instant::now(); call(); assert!(t.elapsed() < WAIT); }",
    ] {
        let named = beside(text);
        assert!(named.is_empty(), "now seen, {named:?}: {text}");
    }
}

/// The list of the bounds that stay beside the other tests cannot go stale: a fn of it renamed is
/// both a bound no one listed and an entry that names nothing.
#[test]
fn a_bound_listed_beside_others_that_is_no_more_fails() {
    let fixture = Fixture::new();
    let was = "the_session_quote_reports_its_time_inside_the_td";
    let now = "the_session_quote_reports_its_time";
    fixture.edit(
        "x0ne-infer/src/cloud_e2e_tests.rs",
        &format!("fn {was}("),
        &format!("fn {now}("),
    );
    fixture.fails(&format!(
        "{was}: listed as held from above beside other tests"
    ));
    fixture.fails(&format!(
        "{now}: holds a time of the host's clock from above"
    ));
}

// ---- The checker of each step's output (ci/host-clock-ran.py), and the static rules that hold
// each step to it: the seventh audit of the tests made to hold on a loaded host (2026-12-20).

/// The inventory, from the root.
const INVENTORY: &str = "ci/host-clock-tests.txt";

/// The names of the tree's inventory.
fn inventory_names() -> Vec<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the workspace's root");
    std::fs::read_to_string(root.join(INVENTORY))
        .expect("the inventory")
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(String::from)
        .collect()
}

/// The standard output of a step's tests, all the checker reads: the lib's unit tests (`tests`:
/// each a name and what libtest says of it), then an integration test binary that runs none.
/// Cargo's lines (`Running ...`) and the test runner's go to standard error: no part of it.
fn libtest(tests: &[(&str, &str)]) -> String {
    let mut out = format!("\nrunning {} tests\n", tests.len());
    let (mut passed, mut failed, mut ignored) = (0, 0, 0);
    for (name, said) in tests {
        out.push_str(&format!("test {name} ... {said}\n"));
        match said.split([' ', ',']).next() {
            Some("ok") => passed += 1,
            Some("ignored") => ignored += 1,
            _ => failed += 1,
        }
    }
    let verdict = if failed == 0 { "ok" } else { "FAILED" };
    out.push_str(&format!(
        "\ntest result: {verdict}. {passed} passed; {failed} failed; {ignored} ignored; 0 \
         measured; 1934 filtered out; finished in 15.20s\n\n\nrunning 0 tests\n\ntest result: ok. \
         0 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out; finished in 0.00s\n\n"
    ));
    out
}

/// The inventory's tests, each said `ok`, but `name`, said `said` (none: left out).
fn all_ok_but(name: Option<&str>, said: Option<&'static str>) -> Vec<(String, &'static str)> {
    let mut tests = Vec::new();
    for test in inventory_names() {
        if Some(test.as_str()) != name {
            tests.push((test, "ok <0.412s>"));
        } else if let Some(said) = said {
            tests.push((test, said));
        }
    }
    tests
}

fn as_refs<'a>(tests: &'a [(String, &'static str)]) -> Vec<(&'a str, &'static str)> {
    tests.iter().map(|(n, s)| (n.as_str(), *s)).collect()
}

/// ci/host-clock-ran.py in `mode`, against the tree's inventory: `input` on its standard input,
/// or `command` run by it. Its exit code, and all it printed.
fn checker(mode: &str, input: &str, command: &[&str]) -> (i32, String) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the workspace's root");
    let inventory = root.join(INVENTORY).display().to_string();
    checker_on(&inventory, mode, input, command)
}

/// The same, against `inventory`: a path, or several with `,` between two.
fn checker_on(inventory: &str, mode: &str, input: &str, command: &[&str]) -> (i32, String) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the workspace's root");
    let mut child = Command::new("python3")
        .arg("-I")
        .arg(root.join("ci/host-clock-ran.py"))
        .arg(mode)
        .arg(inventory)
        .args(command)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("python3 starts");
    {
        use std::io::Write;
        let mut stdin = child.stdin.take().expect("its standard input");
        stdin
            .write_all(input.as_bytes())
            .expect("the output is written");
    }
    let out = child.wait_with_output().expect("python3 ends");
    let said =
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    (out.status.code().unwrap_or(-1), said)
}

/// The checker fails `input`, in `mode`, exit 1, and says `why`.
#[track_caller]
fn checker_fails(mode: &str, input: &str, why: &str) {
    let (code, said) = checker(mode, input, &[]);
    assert!(
        code == 1 && said.contains(why),
        "the checker did not fail on `{why}`: exit {code}, said:\n{said}"
    );
}

const T1: &str =
    "session_batch::tests::host_clock::a_caller_who_leaves_the_line_is_out_of_it_within_a_look";

/// make ci's step of `ALONE` for x0ne-proxy's tests, run as the step of the lane is: the tests on the
/// host's clock skipped twice.
#[test]
fn the_proxy_s_step_of_alone_that_runs_the_others_fails() {
    let f = Fixture::new();
    f.edit(
        "ci/inside.sh",
        "set -- \"${@:1:$#-1}\" --alone",
        "set -- \"${@:1:$#-1}\" --together",
    );
    f.fails("step test-proxy skips ::host_clock:: and no step of ALONE runs them");
}

/// make ci's step of x0ne-proxy's tests in both halves: those on the host's clock beside the lanes.
#[test]
fn the_proxy_s_two_halves_in_a_lane_fail() {
    let f = Fixture::new();
    f.edit(
        "ci/inside.sh",
        "ci/proxy-tests.sh --offline --together",
        "ci/proxy-tests.sh --offline",
    );
    f.fails("step test-proxy runs ci/proxy-tests.sh with neither --together nor --alone");
}

/// ci/proxy-tests.sh, each way it could leave a test of the inventories unrun or unread.
#[test]
fn a_proxy_script_that_leaves_its_tests_unrun_or_unread_fails() {
    let dev = "    cargo test --locked -p x0ne-proxy --all-targets --features dev-node \"${ARGS[@]}\" -- \"$@\"\n";
    for (from, to, why) in [
        (
            "both ran ::host_clock:: --test-threads=1",
            "true",
            "--alone does not run",
        ),
        (
            "both ran ::host_clock:: --test-threads=1",
            "both ran ::host_clock::",
            "--alone does not run",
        ),
        (
            "both ran ::host_clock:: --test-threads=1",
            "both absent ::host_clock:: --test-threads=1",
            "--alone does not run",
        ),
        (
            "both absent --skip ::host_clock::",
            "both absent",
            "does not skip ::host_clock::",
        ),
        (
            "both absent --skip ::host_clock::",
            "cargo test -p x0ne-proxy",
            "not under the checker's absent",
        ),
        (
            "\"$LISTED,ci/host-clock-tests-proxy-dev.txt\"",
            "\"$LISTED\"",
            "ci/proxy-tests.sh: reads",
        ),
        (
            dev,
            "    \"$([ \"$mode\" = ran ] && echo true || echo cargo)\" test --locked \"${ARGS[@]}\" -- \"$@\"\n",
            "--alone does not run",
        ),
        (
            "[ \"$half\" = --together ] ||",
            "[ -z \"$half\" ] || [ \"$half\" = --together ] ||",
            "it does not run one half, then the other",
        ),
        ("set -euo pipefail", "exit 3", "ended with exit status: 3"),
    ] {
        let f = Fixture::new();
        f.edit(PROXY_TESTS, from, to);
        f.fails(why);
    }
}

/// The workflow's step of x0ne-proxy's tests: one half of them, a condition, a failure let go, none.
#[test]
fn a_workflow_that_does_not_run_the_proxy_s_tests_whole_fails() {
    let run = "        run: bash ci/proxy-tests.sh\n";
    for to in [
        "        run: bash ci/proxy-tests.sh --together\n",
        "        run: bash ci/proxy-tests.sh || true\n",
        "        if: github.event_name == 'push'\n        run: bash ci/proxy-tests.sh\n",
        "        continue-on-error: true\n        run: bash ci/proxy-tests.sh\n",
    ] {
        let f = Fixture::new();
        f.edit(YML, run, to);
        f.fails("does not run ci/proxy-tests.sh whole");
    }
    let f = Fixture::new();
    f.edit(YML, run, "        run: true\n");
    f.fails("no step runs ci/proxy-tests.sh");
}

/// A test of x0ne-proxy in the workspace's inventory, or one of the workspace in x0ne-proxy's: the
/// steps that run it read another list. Out of all of them, it is not listed.
#[test]
fn a_test_in_the_inventory_of_the_other_steps_fails() {
    let name =
        "release::tests::host_clock::a_refused_keep_gives_its_refusal_back_before_its_removal\n";
    let f = Fixture::new();
    f.edit(PROXY_INVENTORIES[0], name, "");
    f.fails("that the inventory does not list (ci/host-clock-tests-proxy.txt)");
    f.append(INVENTORY, name);
    f.fails("listed in ci/host-clock-tests.txt, which the steps that run it do not read");
    let f = Fixture::new();
    f.edit(INVENTORY, &format!("{T1}\n"), "");
    f.append(PROXY_INVENTORIES[1], &format!("{T1}\n"));
    f.fails("listed in ci/host-clock-tests-proxy-dev.txt, which the steps that run it do not read");
    f.append(INVENTORY, &format!("{T1}\n"));
    f.fails("a test named twice");
}

/// The checker given two inventories holds a run to both: a test of either left out, or run in a
/// step that skips them, fails.
#[test]
fn the_checker_reads_two_inventories_as_one() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let (one, two) = (dir.path().join("one"), dir.path().join("two"));
    std::fs::write(&one, "# one\na::host_clock::x\n").expect("written");
    std::fs::write(&two, "# two\nb::host_clock::y\n").expect("written");
    let both = format!("{},{}", one.display(), two.display());
    let (x, y) = (("a::host_clock::x", "ok"), ("b::host_clock::y", "ok"));
    let other = ("a::z", "ok");
    for (mode, tests, want) in [
        ("ran", &[x, y][..], 0),
        ("ran", &[x], 1),
        ("ran", &[y], 1),
        ("absent", &[other], 0),
        ("absent", &[other, y], 1),
    ] {
        let (code, said) = checker_on(&both, mode, &libtest(tests), &[]);
        assert_eq!(code, want, "{mode} {tests:?}: {said}");
    }
    std::fs::write(&two, "a::host_clock::x\n").expect("written");
    assert_eq!(checker_on(&both, "ran", "", &[]).0, 2, "a test in both");
    std::fs::write(&two, "# none\n").expect("written");
    assert_eq!(checker_on(&both, "ran", "", &[]).0, 2, "an empty one");
}

/// A timing step where each test of the inventory ran once and passed, and nothing else: it holds.
#[test]
fn the_checker_holds_a_timing_step_where_each_test_ran_once_and_passed() {
    let tests = all_ok_but(None, None);
    let (code, said) = checker("ran", &libtest(&as_refs(&tests)), &[]);
    assert!(code == 0 && said.contains("holds"), "exit {code}:\n{said}");
}

/// The seventh audit, finding 2: T1 `#[ignore]`d. Its timing step says it ignored, and the checker fails.
#[test]
fn the_checker_fails_a_test_of_the_inventory_ignored() {
    let tests = all_ok_but(Some(T1), Some("ignored"));
    checker_fails(
        "ran",
        &libtest(&as_refs(&tests)),
        &format!("{T1}: ignored (want one ok)"),
    );
}

/// T1 left out (`#[cfg(any())]`, the same finding): the checker fails on the missing test and on the count.
#[test]
fn the_checker_fails_a_test_of_the_inventory_missing() {
    let tests = all_ok_but(Some(T1), None);
    let output = libtest(&as_refs(&tests));
    checker_fails("ran", &output, &format!("{T1}: not run (want one ok)"));
    let held = inventory_names().len();
    let counts = format!("{} tests passed, the inventory holds {held}", held - 1);
    checker_fails("ran", &output, &counts);
}

/// A test that is not in the inventory ran in a timing step.
#[test]
fn the_checker_fails_a_test_not_in_the_inventory() {
    let mut tests = all_ok_but(None, None);
    tests.push((
        "session_batch::tests::host_clock::one_no_one_listed".to_string(),
        "ok",
    ));
    checker_fails(
        "ran",
        &libtest(&as_refs(&tests)),
        "session_batch::tests::host_clock::one_no_one_listed: ran, and is not in the inventory",
    );
}

/// The output cut in the middle of the run: its `test result:` line never came.
#[test]
fn the_checker_fails_a_run_cut_short() {
    let tests = all_ok_but(None, None);
    let output = libtest(&as_refs(&tests));
    let cut = &output[..output.find("\ntest result:").expect("a result")];
    checker_fails("ran", cut, "the output is cut");
}

/// A test of the inventory failed.
#[test]
fn the_checker_fails_a_failed_test() {
    let tests = all_ok_but(Some(T1), Some("FAILED"));
    let output = libtest(&as_refs(&tests));
    checker_fails("ran", &output, &format!("{T1}: FAILED (want one ok)"));
    checker_fails("ran", &output, "a test result is FAILED");
}

/// No output at all, in either mode.
#[test]
fn the_checker_fails_an_empty_output() {
    checker_fails("ran", "", "no libtest result line");
    checker_fails("absent", "", "no libtest result line");
}

/// A step that skips them, where none of them ran: it holds.
#[test]
fn the_checker_holds_a_step_that_skips_them_where_none_ran() {
    let output = libtest(&[(
        "cpu_waits::the_tests_on_the_host_clock_run_alone_in_their_own_step",
        "ok",
    )]);
    let (code, said) = checker("absent", &output, &[]);
    assert!(code == 0 && said.contains("holds"), "exit {code}:\n{said}");
}

/// A step that skips them, where one of them ran all the same.
#[test]
fn the_checker_fails_a_step_that_skips_them_where_one_ran() {
    let output = libtest(&[
        (T1, "ok"),
        (
            "cpu_waits::a_wait_between_two_readings_never_hides_what_a_span_took",
            "ok",
        ),
    ]);
    checker_fails(
        "absent",
        &output,
        &format!("{T1}: ran in a step that skips"),
    );
}

/// The seventh audit, finding 1, run for real: a timing command under `if false`, in a script the
/// checker runs as the workflow's step shell runs it (`bash -eo pipefail {0}`). Nothing ran: the
/// checker sees no output and fails, where the step was green before.
#[test]
fn a_timing_command_under_if_false_fails_its_checker() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let script = dir.path().join("step.sh");
    std::fs::write(
        &script,
        "if false; then\n  cargo test --locked --workspace --all-targets --features \
         x0ne-infer/nvml --no-fail-fast -- ::host_clock:: --test-threads=1\nfi\n",
    )
    .expect("the script");
    let script = script.to_string_lossy().into_owned();
    let (code, said) = checker("ran", "", &["bash", "-eo", "pipefail", &script]);
    assert!(
        code == 1 && said.contains("no libtest result line"),
        "exit {code}:\n{said}"
    );
}

/// A command that prints a whole run and fails: the checker ends with its code, so a failing
/// cargo test fails its step even when its output holds.
#[test]
fn the_checker_keeps_the_exit_code_of_a_failing_command() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let output = dir.path().join("output.txt");
    let tests = all_ok_but(None, None);
    std::fs::write(&output, libtest(&as_refs(&tests))).expect("the output");
    let output = output.to_string_lossy().into_owned();
    let (code, said) = checker("ran", "", &["sh", "-c", "cat \"$0\"; exit 3", &output]);
    assert!(code == 3 && said.contains("holds"), "exit {code}:\n{said}");
}

/// Every step of the workflow that skips them without its output read by the checker (its step
/// shell) fails the guard.
#[test]
fn a_workflow_step_that_skips_them_unchecked_fails() {
    let f = Fixture::new();
    let text = f.read(YML);
    let kept: Vec<&str> = text
        .lines()
        .filter(|l| {
            !l.trim_start()
                .starts_with("shell: python3 -I ci/host-clock-ran.py")
        })
        .collect();
    f.write(YML, &(kept.join("\n") + "\n"));
    assert!(
        f.read(YML).contains("-- --skip ::host_clock::"),
        "no step skips them: not the case"
    );
    f.fails("skips ::host_clock:: but its output is not read by the checker");
}

/// The workflow's timing steps with no checker: no step after a step that skips them proves they ran.
#[test]
fn a_workflow_timing_step_unchecked_fails() {
    let f = Fixture::new();
    let text = f.read(YML);
    let kept: Vec<&str> = text
        .lines()
        .filter(|l| {
            !l.trim_start()
                .starts_with("shell: python3 -I ci/host-clock-ran.py ran ")
        })
        .collect();
    f.write(YML, &(kept.join("\n") + "\n"));
    f.fails("no step of its job runs them after it, through the checker");
}

/// A step of make ci that skips them run without the checker.
#[test]
fn a_step_of_make_ci_that_skips_them_unchecked_fails() {
    let f = Fixture::new();
    let text = f.read("ci/inside.sh");
    f.write(
        "ci/inside.sh",
        &text.replace("step test checked env", "step test env"),
    );
    let line = f.read("ci/inside.sh");
    let line = line
        .lines()
        .find(|l| l.starts_with("    test)"))
        .expect("the step test");
    assert!(
        line.contains("-- --skip ::host_clock::") && !line.contains("checked"),
        "{line}"
    );
    f.fails("step test skips ::host_clock:: but not through the checker");
}

/// T1 out of the inventory file, while its module host_clock holds it.
#[test]
fn a_test_out_of_the_inventory_file_fails() {
    let f = Fixture::new();
    f.edit(INVENTORY, &format!("{T1}\n"), "");
    f.fails(&format!(
        "{T1}: a test in a module host_clock that the inventory does not list"
    ));
}

/// A name in the inventory file that no module host_clock holds.
#[test]
fn a_name_of_the_inventory_file_no_module_holds_fails() {
    let f = Fixture::new();
    f.append(
        INVENTORY,
        "session_batch::tests::host_clock::no_such_test\n",
    );
    f.fails("session_batch::tests::host_clock::no_such_test: in the inventory, but no module host_clock holds it");
}

// ---- The eighth audit: a libtest output cut inside a line the checker must read whole.

/// The eighth audit: a whole run whose output stops right after `0 failed` of its result line.
#[test]
fn the_checker_fails_a_result_line_cut_after_its_failed_count() {
    let tests = all_ok_but(None, None);
    let output = libtest(&as_refs(&tests));
    let end = output.find("0 failed").expect("a result") + "0 failed".len();
    checker_fails(
        "ran",
        &output[..end],
        &format!(
            "`test result: ok. {} passed; 0 failed` starts like a libtest line and does not parse",
            inventory_names().len()
        ),
    );
}

/// The eighth audit: a whole output, then a `running ` cut at its first word.
#[test]
fn the_checker_fails_a_whole_output_then_a_run_cut_at_its_first_word() {
    let tests = all_ok_but(None, None);
    let output = libtest(&as_refs(&tests)) + "running ";
    checker_fails(
        "ran",
        &output,
        "`running ` starts like a libtest line and does not parse",
    );
}

/// A result line without its `finished in`.
#[test]
fn the_checker_fails_a_result_line_without_its_time() {
    let tests = all_ok_but(None, None);
    let output = libtest(&as_refs(&tests)).replacen("; finished in 15.20s", "", 1);
    checker_fails(
        "ran",
        &output,
        &format!(
            "`test result: ok. {} passed; 0 failed; 0 ignored; 0 measured; 1934 filtered out` \
             starts like a libtest line and does not parse",
            inventory_names().len()
        ),
    );
}

/// A run that announces two tests and prints one before its result, which says two passed.
#[test]
fn the_checker_fails_a_run_that_prints_fewer_tests_than_it_announced() {
    let output = "running 2 tests\ntest cpu_waits::a_wait_between_two_readings_never_hides_what_a_span_took \
                  ... ok\n\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 1934 \
                  filtered out; finished in 0.20s\n";
    checker_fails("absent", output, "announced 2 tests and printed 1");
}

// ---- The ninth audit: a word cut short, or any other line, after or within a whole run.

/// A whole run of the inventory's tests, each ok, then `tail`.
fn whole_ran_then(tail: &str) -> String {
    let tests = all_ok_but(None, None);
    libtest(&as_refs(&tests)) + tail
}

/// A whole run of a step that skips them, then `tail`.
fn whole_absent_then(tail: &str) -> String {
    libtest(&[(
        "cpu_waits::the_tests_on_the_host_clock_run_alone_in_their_own_step",
        "ok",
    )]) + tail
}

/// The ninth audit: `runnin`, a word cut short, after a whole run, in either mode.
#[test]
fn the_checker_fails_a_word_cut_short_after_a_whole_run() {
    let why = "`runnin` is no line of a libtest run";
    checker_fails("ran", &whole_ran_then("runnin"), why);
    checker_fails("absent", &whole_absent_then("runnin"), why);
}

/// The ninth audit: a trailing `test`, in either mode.
#[test]
fn the_checker_fails_a_trailing_test_after_a_whole_run() {
    let why = "`test` is no line of a libtest run";
    checker_fails("ran", &whole_ran_then("test"), why);
    checker_fails("absent", &whole_absent_then("test\n"), why);
}

/// A line of no libtest shape in the middle of a run (a child process writing on the standard
/// output its test does not capture).
#[test]
fn the_checker_fails_a_stray_line_within_a_run() {
    let tests = all_ok_but(None, None);
    let output = libtest(&as_refs(&tests)).replacen(
        &format!("test {T1} ..."),
        &format!("a child process writes here\ntest {T1} ..."),
        1,
    );
    checker_fails(
        "ran",
        &output,
        "`a child process writes here` is no line of a libtest run",
    );
}

/// The same `test` cut short, printed by the command the checker runs.
#[test]
fn the_checker_fails_a_trailing_test_printed_by_its_command() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let output = dir.path().join("output.txt");
    std::fs::write(&output, whole_ran_then("test")).expect("the output");
    let output = output.to_string_lossy().into_owned();
    let (code, said) = checker("ran", "", &["sh", "-c", "cat \"$0\"", &output]);
    assert!(
        code == 1 && said.contains("`test` is no line of a libtest run"),
        "exit {code}:\n{said}"
    );
}

/// The checker run on a command that prints `stdout` on its standard output and `stderr` on its
/// standard error: its exit code, and all it printed.
fn checker_on_streams(mode: &str, stdout: &str, stderr: &str) -> (i32, String) {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let (out, err) = (dir.path().join("stdout.txt"), dir.path().join("stderr.txt"));
    std::fs::write(&out, stdout).expect("the standard output");
    std::fs::write(&err, stderr).expect("the standard error");
    let (out, err) = (
        out.to_string_lossy().into_owned(),
        err.to_string_lossy().into_owned(),
    );
    checker(
        mode,
        "",
        &["sh", "-c", "cat \"$1\" >&2; cat \"$0\"", &out, &err],
    )
}

/// Cargo's lines and the test runner's on the standard error are allowed: a whole run on the
/// standard output holds.
#[test]
fn the_checker_allows_cargo_s_and_the_runner_s_lines_on_standard_error() {
    let stderr = "   Compiling x0ne-infer v0.2.0 (/src/x0ne-infer)\n    Blocking waiting for file \
                  lock on package cache\n    Finished `test` profile [unoptimized + debuginfo] \
                  target(s) in 46.42s\n     Running unittests src/lib.rs \
                  (/target/debug/deps/x0ne_infer-713d)\ntest-runner: user 0.001 s, sys 0.000 s, \
                  wall 0.001 s: /target/debug/deps/x0ne_infer-713d\n   Doc-tests x0ne_infer\n";
    let (code, said) = checker_on_streams("ran", &whole_ran_then(""), stderr);
    assert!(code == 0 && said.contains("holds"), "exit {code}:\n{said}");
}

// ---- The tenth audit: a libtest run on the standard error, where the checker read nothing.

/// The tenth audit: a whole run on the standard output, and another run, of a test not in the
/// inventory, on the standard error.
#[test]
fn the_checker_fails_an_extra_run_on_standard_error() {
    let extra = libtest(&[("session_batch::tests::host_clock::one_no_one_listed", "ok")]);
    let (code, said) = checker_on_streams("ran", &whole_ran_then(""), &extra);
    assert!(
        code == 1 && said.contains("is a libtest line on the standard error"),
        "exit {code}:\n{said}"
    );
}

/// The tenth audit: the whole run printed twice, once on each stream.
#[test]
fn the_checker_fails_a_run_doubled_on_standard_error() {
    let (code, said) = checker_on_streams("ran", &whole_ran_then(""), &whole_ran_then(""));
    assert!(
        code == 1 && said.contains("is a libtest line on the standard error"),
        "exit {code}:\n{said}"
    );
}

/// The tenth audit: a step that skips them, and the inventory's tests run on its standard error.
#[test]
fn the_checker_fails_a_step_that_skips_them_running_them_on_standard_error() {
    let (code, said) = checker_on_streams("absent", &whole_absent_then(""), &whole_ran_then(""));
    assert!(
        code == 1 && said.contains("is a libtest line on the standard error"),
        "exit {code}:\n{said}"
    );
}

/// `runnin`, a word cut short, on the standard error.
#[test]
fn the_checker_fails_a_word_cut_short_on_standard_error() {
    let (code, said) = checker_on_streams("ran", &whole_ran_then(""), "runnin\n");
    assert!(
        code == 1 && said.contains("`runnin` is a libtest line on the standard error"),
        "exit {code}:\n{said}"
    );
}
