//! The times read on the host's clock that a fn holds from above, read from its tokens: no types,
//! names alone. A name stands for a time wherever a fn of the workspace gives it one, so what is
//! read is too much rather than too little; an equality alone asks for more ([`Read::own`]). What it
//! does not see: the header of the guard.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use super::{Source, Tok};

/// A fn of the workspace.
pub(super) struct Function {
    pub file: String,
    pub name: String,
    pub src: Rc<Source>,
    /// The index of its `fn`.
    pub at: usize,
    /// Whether its attributes start it on tokio's paused clock.
    pub paused: bool,
    /// Whether only a test build has it: a comparison of its own decides a verdict.
    pub test: bool,
    /// Whether it is written within another, whose reading holds its bounds.
    pub nested: bool,
    /// Whether a module host_clock holds it: read for what it gives the others, not for its bounds.
    pub alone: bool,
}

impl Function {
    /// Its name as a call says it.
    fn called(&self) -> &str {
        self.src.word(self.at + 1).unwrap_or_default()
    }
}

/// What a value read off a clock is. An instant is ordered with others and bounds nothing; an
/// instant and a duration make a deadline; two instants make a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Instant,
    Deadline,
    Time,
}

/// A value read off a clock and, for a tuple, which of its parts are.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Read {
    kind: Kind,
    /// Whether it is made a number: `as_millis()`.
    number: bool,
    /// Whether the fn being read made it one itself: beyond it, a `u64` is taken for a time once.
    made: bool,
    /// Whether it may be off std's clock, which tokio never pauses.
    std: bool,
    /// Whether the fn being read read it off a clock, made it a number or was given it: an equality
    /// of any other name is most often of no time.
    own: bool,
    parts: Vec<bool>,
}

impl Read {
    /// One of `kind`, whole, off std's clock or not.
    fn of(kind: Kind, std: bool) -> Self {
        Self {
            kind,
            number: false,
            made: false,
            std,
            own: true,
            parts: Vec::new(),
        }
    }

    /// The same, whole.
    fn whole(&self) -> Self {
        Self {
            parts: Vec::new(),
            ..*self
        }
    }

    /// This or `other`: the later kind and, unless both say the same parts, all of them. Whether it
    /// is more than it was.
    fn join(&mut self, other: &Self) -> bool {
        let said = |read: &Self| {
            (
                read.kind,
                read.number,
                read.made,
                read.std,
                read.own,
                read.parts.len(),
            )
        };
        let was = said(self);
        self.kind = self.kind.max(other.kind);
        self.number |= other.number;
        self.made |= other.made;
        self.std |= other.std;
        self.own |= other.own;
        if self.parts != other.parts {
            self.parts.clear();
        }
        was != said(self)
    }
}

/// `read`, as another fn finds it.
fn beyond(mut read: Read) -> Read {
    read.made = false;
    read.own = false;
    read
}

/// `reads`, joined; none of none.
fn joined(reads: impl IntoIterator<Item = Read>) -> Option<Read> {
    reads.into_iter().reduce(|mut all, read| {
        all.join(&read);
        all
    })
}

/// The names that stand for a value read off a clock beyond one fn.
#[derive(Clone, Default, PartialEq, Eq)]
struct Clock {
    /// The fns that return one, by file and name.
    returns: BTreeMap<String, BTreeMap<String, Read>>,
    /// The fields that keep one, and the keys of a JSON value, by name and file.
    fields: BTreeMap<String, BTreeMap<String, Read>>,
    /// The parameters given one: the fn's file and name, the position past `self`.
    params: BTreeMap<(String, String, usize), Read>,
}

/// The calls that read a time off a clock.
const CLOCK: [&str; 5] = [
    "elapsed",
    "duration_since",
    "saturating_duration_since",
    "checked_duration_since",
    "signed_duration_since",
];
/// The calls that keep their argument in what they are called on.
const KEEPS: [&str; 12] = [
    "push",
    "push_back",
    "insert",
    "extend",
    "send",
    "try_send",
    "set",
    "store",
    "replace",
    "fetch_max",
    "fetch_add",
    "entry",
];

/// Std's methods whose name another file's fn may have too, with their arguments.
const COMMON: [(&str, usize); 25] = [
    ("all", 1),
    ("any", 1),
    ("clone", 0),
    ("contains", 1),
    ("end", 0),
    ("extend", 1),
    ("filter", 1),
    ("find", 1),
    ("first", 0),
    ("get", 1),
    ("insert", 1),
    ("insert", 2),
    ("into", 0),
    ("last", 0),
    ("len", 0),
    ("load", 1),
    ("lock", 0),
    ("map", 1),
    ("next", 0),
    ("push", 1),
    ("send", 1),
    ("store", 2),
    ("take", 0),
    ("take", 1),
    ("wait", 0),
];

/// The calls that make something else of a time, or of what holds some.
const LEAVES: [&str; 14] = [
    "len",
    "is_empty",
    "count",
    "is_some",
    "is_none",
    "is_ok",
    "is_err",
    "to_string",
    "contains",
    "status",
    "capacity",
    "id",
    "clone_from",
    "abort",
];

/// Whether the type `from..to` can hold `read`: a duration, an instant, or a number made of one.
fn holds(src: &Source, from: usize, to: usize, read: &Read) -> bool {
    (from..to).any(|k| match src.word(k) {
        Some("Duration" | "Instant") => true,
        Some("u128" | "f64" | "f32") => read.number,
        Some("u64" | "u32" | "usize" | "i64" | "i128") => read.made,
        _ => false,
    })
}

/// Tokens, from one to the one past the last.
type Range = (usize, usize);

/// Tokens of a file: its name, the first, the one past the last.
type Value<'a> = (&'a str, &'a Source, usize, usize);

/// The fns of `all`, and the constants of `sources`, read together.
pub(super) struct Reading<'a> {
    all: &'a [Function],
    /// The names and texts of each.
    words: Vec<BTreeSet<&'a str>>,
    /// The files that define a fn of that name, a method (`true`) or not, of so many arguments.
    defined: BTreeMap<(&'a str, bool, usize), BTreeSet<&'a str>>,
    /// The files of the fns of a type, by `Type::name`.
    typed: BTreeMap<String, BTreeSet<&'a str>>,
    /// The constants: name to file and value.
    consts: BTreeMap<&'a str, Vec<Value<'a>>>,
    /// Whether the bare `Instant` of a file is tokio's alone.
    tokio: BTreeMap<&'a str, bool>,
    /// The types of the fields of that name.
    fields: BTreeMap<&'a str, Vec<Value<'a>>>,
}

impl<'a> Reading<'a> {
    pub(super) fn new(all: &'a [Function], sources: &'a [(String, Rc<Source>)]) -> Self {
        let words = |f: &'a Function| {
            let tokens = &f.src.tokens[f.at..f.src.item(f.at)];
            tokens.iter().filter_map(|t| match &t.tok {
                Tok::Ident(w) | Tok::Str(w) => Some(w.as_str()),
                _ => None,
            })
        };
        let mut reading = Self {
            all,
            words: all.iter().map(|f| words(f).collect()).collect(),
            defined: BTreeMap::new(),
            typed: BTreeMap::new(),
            consts: BTreeMap::new(),
            tokio: BTreeMap::new(),
            fields: BTreeMap::new(),
        };
        for f in all {
            let own = method(&f.src, f.at);
            let key = (
                f.called(),
                own,
                params(&f.src, f.at).len() - usize::from(own),
            );
            reading.defined.entry(key).or_default().insert(&f.file);
            reading
                .typed
                .entry(f.name.clone())
                .or_default()
                .insert(&f.file);
        }
        for (file, src) in sources {
            let (mut std, mut tokio) = (false, false);
            for k in 0..src.tokens.len() {
                match src.word(k) {
                    Some("const" | "static") if src.word(k + 1).is_some_and(shouted) => {
                        let end = src.statement(k, src.tokens.len());
                        let Some(from) = (k..end).find(|&k| src.punct(k, b'=')) else {
                            continue;
                        };
                        let name = src.word(k + 1).unwrap_or_default();
                        let value = (file.as_str(), &**src, from + 1, end);
                        reading.consts.entry(name).or_default().push(value);
                    }
                    Some("struct" | "enum") => {
                        let end = src.item(k);
                        for at in k..end {
                            let field = src.word(at).is_some()
                                && src.punct(at + 1, b':')
                                && !src.punct(at + 2, b':')
                                && !src.punct(at - 1, b':');
                            let to = (at..end).find(|&k| src.punct(k, b',') || src.punct(k, b'}'));
                            if let (true, Some(to)) = (field, to) {
                                let name = src.word(at).unwrap_or_default();
                                reading
                                    .fields
                                    .entry(name)
                                    .or_default()
                                    .push((file, src, at, to));
                            }
                        }
                    }
                    Some("use") => {
                        let end = src.statement(k, src.tokens.len());
                        if (k..end).any(|k| src.word(k) == Some("Instant")) {
                            std |= src.word(k + 1) == Some("std");
                            tokio |= src.word(k + 1) == Some("tokio");
                        }
                    }
                    _ => {}
                }
            }
            reading.tokio.insert(file, tokio && !std);
        }
        reading
    }

    /// Each fn that holds a time of the host's clock from above: the lines where it does, and what
    /// each reads there.
    pub(super) fn late(&self) -> Vec<(&'a Function, Vec<String>)> {
        let clock = self.clock();
        let mut names = clock.beyond(&Clock::default());
        names.extend(CLOCK.iter().chain(&["now"]).map(|w| (*w).to_string()));
        let mut late = Vec::new();
        for (f, words) in self.all.iter().zip(&self.words) {
            if f.nested || f.alone || !words.iter().any(|w| names.contains(*w)) {
                continue;
            }
            let stopped = f.paused || self.pauses(f);
            let mut body = Body::new(self, f, &clock, stopped);
            body.bind();
            let lines = body.bounds();
            if !lines.is_empty() {
                late.push((f, lines));
            }
        }
        late
    }

    /// The constants a file calls `name`: of all of that name, those written nearest to it.
    fn constant(&self, name: &str, file: &str) -> Vec<Value<'a>> {
        let near = |at: &str| {
            at.split('/')
                .zip(file.split('/'))
                .take_while(|(a, b)| a == b)
                .count()
        };
        let all = self.consts.get(name).map_or(&[][..], Vec::as_slice);
        let nearest = all.iter().map(|value| near(value.0)).max();
        let of = all.iter().filter(|value| Some(near(value.0)) == nearest);
        of.copied().collect()
    }

    /// Whether `f` stops tokio's clock itself: `tokio::time::pause()`.
    fn pauses(&self, f: &Function) -> bool {
        (f.at..f.src.item(f.at)).any(|k| {
            f.src.word(k) == Some("pause")
                && f.src.punct(k + 1, b'(')
                && f.src.word(k.wrapping_sub(3)) == Some("time")
        })
    }

    /// The names that stand for a value read off a clock.
    fn clock(&self) -> Clock {
        let mut clock = Clock::default();
        let mut fresh: BTreeSet<String> = CLOCK.iter().map(|w| (*w).to_string()).collect();
        fresh.insert("now".to_string());
        // It only grows, and names are finite. A round reads the fns that say a name of the last.
        while !fresh.is_empty() {
            let mut next = clock.clone();
            for (f, words) in self.all.iter().zip(&self.words) {
                if f.test && fresh.iter().any(|w| words.contains(w.as_str())) {
                    let mut body = Body::new(self, f, &clock, false);
                    body.bind();
                    body.gives(&mut next);
                }
            }
            fresh = next.beyond(&clock);
            clock = next;
        }
        clock
    }
}

impl Clock {
    /// The names of it that `was` has not, or not so.
    fn beyond(&self, was: &Self) -> BTreeSet<String> {
        let returns = self
            .returns
            .iter()
            .filter(|(k, v)| was.returns.get(*k) != Some(*v));
        let fields = self
            .fields
            .iter()
            .filter(|(k, v)| was.fields.get(*k) != Some(*v));
        let params = self
            .params
            .iter()
            .filter(|(k, v)| was.params.get(*k) != Some(*v));
        let names = returns.map(|(k, _)| k).chain(fields.map(|(k, _)| k));
        names.chain(params.map(|(k, _)| &k.1)).cloned().collect()
    }
}

/// Whether the fn at `at` takes `self`.
fn method(src: &Source, at: usize) -> bool {
    params(src, at)
        .first()
        .is_some_and(|&(from, to)| (from..to).any(|k| src.word(k) == Some("self")))
}

/// The parenthesis of the parameters of the fn at `at`: the first at no `<`'s depth, `->` being no
/// `>`.
fn given(src: &Source, at: usize) -> Option<usize> {
    let mut depth = 0;
    (at + 2..src.item(at)).find(|&k| {
        depth += i32::from(src.punct(k, b'<'));
        depth -= i32::from(src.punct(k, b'>') && !src.punct(k - 1, b'-'));
        src.punct(k, b'(') && depth == 0
    })
}

/// The parameters of the fn at `at`.
fn params(src: &Source, at: usize) -> Vec<Range> {
    given(src, at).map_or(Vec::new(), |k| src.parts(k + 1, src.close[k]))
}

/// Whether `word` makes a duration a number.
fn unit(word: &str) -> bool {
    let units = ["as_secs", "as_millis", "as_micros", "as_nanos"];
    units.iter().any(|unit| word.starts_with(unit))
}

/// Whether `word` is a constant's name.
fn shouted(word: &str) -> bool {
    word.starts_with(|c: char| c.is_ascii_uppercase()) && !word.contains(|c: char| c.is_lowercase())
}

/// Whether `word` is a type's name, or a variant's.
fn camel(word: &str) -> bool {
    word.starts_with(|c: char| c.is_ascii_uppercase()) && !shouted(word)
}

impl Source {
    fn word(&self, k: usize) -> Option<&str> {
        match self.tokens.get(k).map(|t| &t.tok) {
            Some(Tok::Ident(w)) => Some(w),
            _ => None,
        }
    }

    fn punct(&self, k: usize, c: u8) -> bool {
        self.tokens.get(k).is_some_and(|t| t.tok == Tok::Punct(c))
    }

    fn opens(&self, k: usize) -> bool {
        b"([{".iter().any(|&c| self.punct(k, c))
    }

    fn closes(&self, k: usize) -> bool {
        b")]}".iter().any(|&c| self.punct(k, c))
    }

    /// The index past the token at `k`, or past the bracket it closes.
    fn past(&self, k: usize) -> usize {
        if self.opens(k) {
            self.close[k] + 1
        } else {
            k + 1
        }
    }

    /// The index past the types of a call at `k`, `::<Duration>`; `k` if none is there.
    fn types(&self, k: usize) -> usize {
        if !(self.punct(k, b':') && self.punct(k + 1, b':') && self.punct(k + 2, b'<')) {
            return k;
        }
        let mut depth = 0;
        let close = (k + 2..self.tokens.len()).find(|&k| {
            depth += i32::from(self.punct(k, b'<'));
            depth -= i32::from(self.punct(k, b'>') && !self.punct(k - 1, b'-'));
            depth == 0
        });
        close.map_or(k, |close| close + 1)
    }

    /// The end of the item at `k`.
    fn item(&self, k: usize) -> usize {
        super::item_end(self, k, self.tokens.len())
    }

    /// The end of the statement or expression from `k`: its `;`, a comma or a bracket that holds it.
    fn statement(&self, mut k: usize, end: usize) -> usize {
        while k < end && !self.punct(k, b';') && !self.closes(k) {
            k = self.past(k);
        }
        k.min(end)
    }

    /// The parts of `from..to` between its commas, outside brackets; the last one if it is empty not.
    fn parts(&self, from: usize, to: usize) -> Vec<Range> {
        let (mut parts, mut start, mut k) = (Vec::new(), from, from);
        while k < to {
            // The bars of a closure's arguments hold their commas.
            let opens = k == start || self.word(k.wrapping_sub(1)) == Some("move");
            if opens && self.punct(k, b'|') && !self.punct(k + 1, b'|') {
                k += 1;
                while k < to && !self.punct(k, b'|') {
                    k = self.past(k);
                }
            }
            if self.punct(k, b',') {
                parts.push((start, k));
                start = k + 1;
            }
            k = self.past(k);
        }
        if start < to {
            parts.push((start, to));
        }
        parts
    }

    /// Whether the brace at `k` holds fields: a struct's literal or its pattern.
    fn literal(&self, k: usize) -> bool {
        let field = self.word(k + 1).is_some()
            && ((self.punct(k + 2, b':') && !self.punct(k + 3, b':'))
                || self.punct(k + 2, b',')
                || self.punct(k + 2, b'}'));
        self.word(k - 1).is_some_and(camel) && (field || self.punct(k + 1, b'.'))
    }

    /// Where the last expression of the block at `open` begins.
    fn tail(&self, open: usize) -> usize {
        let (mut start, mut k) = (open + 1, open + 1);
        while k < self.close[open] {
            let block = self.punct(k, b'{') && !self.literal(k);
            let ends = self.punct(k, b';');
            k = self.past(k);
            let next = self.word(k).is_some_and(|w| w != "else" && w != "as");
            if ends || (block && next) {
                start = k;
            }
        }
        start
    }

    /// The first token of the chain of calls and fields that ends before `k`.
    fn chain(&self, k: usize) -> usize {
        let mut at = k;
        while at > 0 {
            let last = at - 1;
            if self.punct(last, b')') || self.punct(last, b']') {
                at = self.close[last];
            } else if self.punct(last, b'.')
                || self.punct(last, b'?')
                || (self.punct(last, b':') && self.word(at).is_some())
                || (self.word(last).is_some()
                    && (self.punct(at, b'.')
                        || self.punct(at, b'?')
                        || self.punct(at, b':')
                        || self.opens(at)
                        || at == k))
            {
                at = last;
            } else {
                break;
            }
        }
        at
    }
}

/// A fn being read.
struct Body<'a> {
    reading: &'a Reading<'a>,
    f: &'a Function,
    src: &'a Source,
    clock: &'a Clock,
    /// Whether tokio's clock is paused in it.
    stopped: bool,
    /// Whether it reads std's clock: its own times may then be off it.
    std: bool,
    from: usize,
    end: usize,
    names: BTreeMap<&'a str, Read>,
    /// The values of its `let`s, for the size of a bound.
    lets: BTreeMap<&'a str, Vec<(usize, usize)>>,
}

impl<'a> Body<'a> {
    /// `stopped`: on tokio's paused clock, where the times of std's clock alone are the host's.
    fn new(reading: &'a Reading<'a>, f: &'a Function, clock: &'a Clock, stopped: bool) -> Self {
        let src: &'a Source = &f.src;
        let end = src.item(f.at);
        let named = |k: usize, path: &str| {
            src.word(k.wrapping_sub(3)) == Some("time") && src.word(k.wrapping_sub(6)) == Some(path)
        };
        let bare_is_tokio = reading.tokio.get(f.file.as_str()) == Some(&true);
        let std = (f.at..end).any(|k| {
            src.word(k) == Some("Instant")
                && src.word(k + 3) == Some("now")
                && (named(k, "std") || !(named(k, "tokio") || bare_is_tokio))
        });
        Self {
            reading,
            f,
            src,
            clock,
            stopped,
            std,
            from: (f.at..end).find(|&k| src.punct(k, b'{')).unwrap_or(end),
            end,
            names: BTreeMap::new(),
            lets: BTreeMap::new(),
        }
    }

    /// What the token at `k` reads off a clock that is the host's in the fn.
    fn token(&self, k: usize) -> Option<Read> {
        self.said(k).filter(|read| read.std || !self.stopped)
    }

    /// What the token at `k` reads off any clock.
    fn said(&self, k: usize) -> Option<Read> {
        let s = self.src;
        if let Some(Tok::Str(key)) = s.tokens.get(k).map(|t| &t.tok) {
            let index = s.punct(k - 1, b'[') && s.punct(k + 1, b']');
            // Of this file alone: a key's name says less than a field's.
            let kept = self.clock.fields.get(key)?.get(&self.f.file)?;
            return (index && !self.leaves(k + 2)).then(|| beyond(kept.clone()));
        }
        let word = s.word(k)?;
        let dotted = s.punct(k - 1, b'.') && !s.punct(k - 2, b'.');
        let pathed = s.punct(k - 1, b':') && s.punct(k - 2, b':');
        if s.punct(k + 1, b'(') {
            // Since the epoch: a date.
            let dated = (k + 2..s.close[k + 1]).any(|k| s.word(k) == Some("UNIX_EPOCH"));
            if dotted && CLOCK.contains(&word) && !dated {
                return Some(Read::of(Kind::Time, self.std));
            }
            if word == "now" && s.word(k.wrapping_sub(3)) == Some("Instant") {
                return Some(Read::of(Kind::Instant, self.std));
            }
            if !dotted && !pathed && (self.names.contains_key(word) || self.lets.contains_key(word))
            {
                return self.names.get(word).cloned();
            }
            return self.returned(k);
        }
        if dotted {
            return self.field(word).filter(|_| !self.leaves(k + 1));
        }
        let key = s.punct(k + 1, b':') && !s.punct(k + 2, b':');
        let named = s.punct(k + 1, b'!') && !s.punct(k + 2, b'=');
        if pathed || key || named {
            return None;
        }
        let read = self.names.get(word).filter(|_| !self.leaves(k + 1))?;
        // A part of a tuple by its number: `got.1`.
        if let (true, Some(Tok::Num(n))) =
            (s.punct(k + 1, b'.'), s.tokens.get(k + 2).map(|t| &t.tok))
        {
            if let Some(false) = n.parse().ok().and_then(|n: usize| read.parts.get(n)) {
                return None;
            }
            return Some(read.whole());
        }
        Some(read.clone())
    }

    /// The files whose fn the call at `k` is of: this one if it has a fn of that name; for a method
    /// or a name of std's or tokio's, no other.
    fn callee(&self, k: usize) -> Vec<&'a str> {
        let s = self.src;
        let Some(word) = s.word(k).filter(|_| s.punct(k + 1, b'(')) else {
            return Vec::new();
        };
        let here = self.f.file.as_str();
        let dotted = s.punct(k - 1, b'.');
        let mut first = k;
        while s.punct(first - 1, b':') && s.punct(first - 2, b':') && s.word(first - 3).is_some() {
            first -= 3;
        }
        if matches!(s.word(first), Some("std" | "tokio" | "core" | "futures")) {
            return Vec::new();
        }
        let given = s.parts(k + 2, s.close[k + 1]).len();
        // `Seen::ended_at(s)` is of that type; `ms(d)` and `cloud_probe::ms(d)` of none.
        let of = s.word(k.wrapping_sub(3)).filter(|_| first < k);
        let files: Vec<&str> = match of {
            Some("Self") => return vec![here],
            Some(of) if camel(of) || shouted(of) => {
                let files = self.reading.typed.get(&format!("{of}::{word}"));
                files.into_iter().flatten().copied().collect()
            }
            _ => {
                let files = self.reading.defined.get(&(word, dotted, given));
                files.into_iter().flatten().copied().collect()
            }
        };
        if files.contains(&here) {
            vec![here]
        } else if dotted && COMMON.contains(&(word, given)) {
            Vec::new()
        } else {
            files
        }
    }

    /// Whether the chain that goes on at `k` ends with something else than what it began with: a
    /// field of its own, a count, a text.
    fn leaves(&self, mut k: usize) -> bool {
        let s = self.src;
        loop {
            if s.punct(k, b'[') {
                if matches!(s.tokens.get(k + 1).map(|t| &t.tok), Some(Tok::Str(_))) {
                    return true;
                }
                k = s.past(k);
            } else if s.punct(k, b'?') {
                k += 1;
            } else if s.punct(k, b'.') && !s.punct(k + 1, b'.') {
                let next = s.types(k + 2);
                let call = s.punct(next, b'(');
                match s.word(k + 1) {
                    Some(word) if call && LEAVES.contains(&word) => return true,
                    Some(word) if !call && word != "await" => return true,
                    _ => {}
                }
                k = if call { s.past(next) } else { next };
            } else {
                return false;
            }
        }
    }

    /// What the field `name` keeps: as this file sets it if one of its own structs has it.
    fn field(&self, name: &str) -> Option<Read> {
        let files = self.clock.fields.get(name)?;
        let here = self.f.file.as_str();
        let types = self.reading.fields.get(name);
        let own = types.is_some_and(|types| types.iter().any(|t| t.0 == here));
        let reads = files.iter().filter(|(file, _)| !own || *file == here);
        joined(reads.map(|(_, read)| read.clone())).map(beyond)
    }

    /// What the call at `k` returns.
    fn returned(&self, k: usize) -> Option<Read> {
        let files = self.clock.returns.get(self.src.word(k)?)?;
        let reads = self
            .callee(k)
            .into_iter()
            .filter_map(|file| files.get(file));
        joined(reads.cloned()).map(beyond)
    }

    /// What the value of `from..to` reads off a clock: of a block, its last expression and what
    /// leaves it early; of a struct's literal or a comparison, nothing: each is read on its own.
    fn value(&self, from: usize, to: usize) -> Option<Read> {
        let s = self.src;
        let parts = if s.punct(from, b'(') && s.close[from] + 1 == to {
            s.parts(from + 1, to - 1)
        } else {
            Vec::new()
        };
        if parts.len() > 1 {
            let reads: Vec<_> = parts.iter().map(|&(a, b)| self.value(a, b)).collect();
            let mut read = joined(reads.iter().flatten().cloned())?;
            read.parts = reads.iter().map(Option::is_some).collect();
            return Some(read);
        }
        let mut found: Option<Read> = None;
        // Of a closure, what its body gives.
        let from = self.bars(from, to).map_or(from, |(_, bar)| bar + 1);
        let (mut k, mut minus, mut plus) = (from, false, false);
        while k < to {
            if self.joins(k) || self.equal(k) || self.less(k) || self.more(k) {
                return None;
            }
            let operand = k > from && (s.word(k - 1).is_some() || s.closes(k - 1));
            minus |= operand && s.punct(k, b'-') && !s.punct(k + 1, b'>');
            plus |= operand && s.punct(k, b'+') || s.word(k) == Some("checked_add");
            let read = if s.punct(k, b'{') && !s.literal(k) {
                self.block(k)
            } else if s.punct(k, b'(') && self.callee(k - 1).is_empty()
                || s.punct(k, b'[') && !operand
            {
                let parts = s.parts(k + 1, s.close[k]);
                joined(parts.iter().filter_map(|&(a, b)| self.value(a, b))).map(|read| read.whole())
            } else {
                // Of `row["took_s"]`, the key.
                let key = s.punct(k, b'[') && s.close[k] == k + 2;
                self.token(k + usize::from(key))
            };
            found = joined(found.into_iter().chain(read));
            // What is tested is no value: `if took < wait { a } else { b }`.
            k = match s.word(k) {
                Some("if" | "match" | "while") => self.head(k + 1).min(to),
                _ => s.types(s.past(k)),
            };
        }
        let mut read = found?;
        let made = (from..to).any(|k| s.word(k).is_some_and(unit));
        read.number |= made;
        read.made |= made;
        read.own |= made;
        read.kind = match read.kind {
            Kind::Instant | Kind::Deadline if minus => Kind::Time,
            Kind::Instant if plus => Kind::Deadline,
            kind => kind,
        };
        Some(read)
    }

    /// What is between the two bars of the closure at `from`; `None`: no closure is there.
    fn bars(&self, from: usize, to: usize) -> Option<Range> {
        let s = self.src;
        let bar = (from..to).find(|&k| !matches!(s.word(k), Some("async" | "move")));
        let bar = bar.filter(|&k| s.punct(k, b'|'))?;
        let end = (bar + 1..to).find(|&k| s.punct(k, b'|'))?;
        Some((bar + 1, end))
    }

    /// What the closure at `from` is given, each without its type; none if no closure is there.
    fn arguments(&self, from: usize, to: usize) -> Vec<Range> {
        let s = self.src;
        let bars = self
            .bars(from, to)
            .map_or(Vec::new(), |(a, b)| s.parts(a, b));
        let untyped = bars.into_iter().map(|(a, b)| {
            let mut k = a;
            while k < b && !(s.punct(k, b':') && !s.punct(k + 1, b':') && !s.punct(k - 1, b':')) {
                k = s.past(k);
            }
            (a, k)
        });
        untyped.collect()
    }

    /// What the block at `open` gives: its last expression, or what a `break` or a `return` does.
    fn block(&self, open: usize) -> Option<Read> {
        let (s, close) = (self.src, self.src.close[open]);
        let early = (open..close)
            .filter(|&k| matches!(s.word(k), Some("break" | "return")))
            .filter_map(|k| self.value(k + 1, s.statement(k + 1, close)));
        joined(early.chain(self.value(s.tail(open), close)))
    }

    /// Whether `a < b` is at `k`: no shift, no type's bracket.
    fn less(&self, k: usize) -> bool {
        let s = self.src;
        let of_type = s.punct(k - 1, b':') || s.word(k - 1).is_some_and(camel);
        s.punct(k, b'<') && !of_type && !s.punct(k + 1, b'<') && !s.punct(k - 1, b'<')
    }

    /// Whether `a > b` is at `k`, never `->` nor `=>`: a type's bracket, `bounds` knows.
    fn more(&self, k: usize) -> bool {
        let s = self.src;
        s.punct(k, b'>') && !b">-=".iter().any(|&c| s.punct(k - 1, c)) && !s.punct(k + 1, b'>')
    }

    /// Gives the names of the pattern `from..to` what `read` is, part by part for a tuple's.
    fn give(&mut self, from: usize, to: usize, read: &Read) -> bool {
        let s = self.src;
        let mut grew = false;
        if let Some(parts) = self.timed(from, to, read) {
            for (a, b) in parts {
                grew |= self.give(a, b, &read.whole());
            }
            return grew;
        }
        for k in from..to {
            let Some(word) = s.word(k) else { continue };
            let key = k + 1 < to && b":({".iter().any(|&c| s.punct(k + 1, c));
            let keyword = matches!(word, "mut" | "ref" | "_" | "if" | "true" | "false" | "move");
            let path = s.punct(k - 1, b':') && s.punct(k - 2, b':');
            if key || keyword || path || word.starts_with(char::is_uppercase) {
                continue;
            }
            grew |= self.name(word, read);
        }
        grew
    }

    /// The parts of the tuple's pattern in `from..to` that `read` says are times; `None`: no tuple of
    /// as many parts.
    fn timed(&self, from: usize, to: usize, read: &Read) -> Option<Vec<Range>> {
        let s = self.src;
        let tuple = (from..to).find(|&k| s.punct(k, b'(') && !s.word(k - 1).is_some_and(camel));
        let open = tuple.filter(|_| !read.parts.is_empty())?;
        let parts = s.parts(open + 1, s.close[open]);
        let timed = parts.iter().zip(&read.parts).filter(|(_, &timed)| timed);
        (parts.len() == read.parts.len()).then(|| timed.map(|(&part, _)| part).collect())
    }

    /// Whether the pattern `from..to` of what `read` is says a number or a constant for a time.
    fn fixed(&self, from: usize, to: usize, read: &Read) -> bool {
        let s = self.src;
        if let Some(parts) = self.timed(from, to, read) {
            return parts.iter().any(|&(a, b)| self.fixed(a, b, &read.whole()));
        }
        // What follows its `if` is read on its own.
        let guard = (from..to).find(|&k| s.word(k) == Some("if"));
        (from..guard.unwrap_or(to)).any(|k| {
            matches!(s.tokens.get(k).map(|t| &t.tok), Some(Tok::Num(_)))
                || s.word(k).is_some_and(shouted)
        })
    }

    fn name(&mut self, word: &'a str, read: &Read) -> bool {
        match self.names.get_mut(word) {
            Some(was) => was.join(read),
            None => {
                self.names.insert(word, read.clone());
                true
            }
        }
    }

    /// Names all that stands for a value read off a clock in the fn.
    fn bind(&mut self) {
        for k in self.f.at..self.end {
            let s = self.src;
            if s.word(k) != Some("fn") {
                continue;
            }
            let Some(name) = s.word(k + 1) else { continue };
            let own = usize::from(method(s, k));
            for (n, &(from, to)) in params(s, k).iter().skip(own).enumerate() {
                let key = (self.f.file.clone(), name.to_string(), n);
                let read = self.clock.params.get(&key);
                if let Some(read) = read.filter(|read| holds(s, from, to, read)) {
                    let colon = (from..to).find(|&k| s.punct(k, b':')).unwrap_or(to);
                    let mut read = beyond(read.whole());
                    read.own = true;
                    self.give(from, colon, &read);
                }
            }
        }
        while self.pass() {}
    }

    /// One reading of what gives a name a value; whether a name was new.
    fn pass(&mut self) -> bool {
        let (s, mut grew) = (self.src, false);
        for k in self.from..self.end {
            match s.word(k) {
                Some("let") => grew |= self.binding(k),
                Some("for") => {
                    let within = (k..self.end).find(|&k| s.word(k) == Some("in"));
                    if let Some(within) = within {
                        let open = self.head(within + 1);
                        if let Some(read) = self.value(within + 1, open) {
                            grew |= self.give(k + 1, within, &read);
                        }
                    }
                }
                Some("match") => {
                    let open = self.head(k + 1);
                    if let Some(read) = self.value(k + 1, open) {
                        for (a, b) in self.arms(open) {
                            grew |= self.give(a, b, &read);
                        }
                    }
                }
                Some("matches") if s.punct(k + 1, b'!') => {
                    let parts = s.parts(k + 3, s.close[k + 2]);
                    if let [(a, b), (c, d), ..] = parts[..] {
                        if let Some(read) = self.value(a, b) {
                            grew |= self.give(c, d, &read);
                        }
                    }
                }
                Some(word) if s.punct(k + 1, b'(') && s.punct(k - 1, b'.') => {
                    let args = s.parts(k + 2, s.close[k + 1]);
                    let on = s.chain(k - 1);
                    if KEEPS.contains(&word) {
                        for &(a, b) in &args {
                            if let Some(read) = self.value(a, b) {
                                grew |= self.keep(on, k - 1, &read);
                            }
                        }
                    }
                    for (from, to) in args
                        .iter()
                        .flat_map(|&(a, b)| self.arguments(a, b))
                        .collect::<Vec<_>>()
                    {
                        if let Some(read) = self.value(on, k - 1) {
                            grew |= self.give(from, to, &read);
                        }
                    }
                }
                // A closure of a `let`, called by its name.
                Some(word) if s.punct(k + 1, b'(') => {
                    let args = s.parts(k + 2, s.close[k + 1]);
                    let values = self.lets.get(word).into_iter().flatten();
                    let closures: Vec<_> = values.map(|&(a, b)| self.arguments(a, b)).collect();
                    for arguments in closures {
                        for (&(a, b), (from, to)) in args.iter().zip(arguments) {
                            if let Some(read) = self.value(a, b) {
                                grew |= self.give(from, to, &read);
                            }
                        }
                    }
                }
                None if s.punct(k, b'=') && !self.compares(k) => {
                    if let Some(read) = self.value(k + 1, self.expression(k + 1)) {
                        let op = b"+-*/|&".iter().any(|&c| s.punct(k - 1, c));
                        let to = k - usize::from(op);
                        grew |= self.keep(s.chain(to), to, &read);
                    }
                }
                None if s.punct(k, b'{') && s.literal(k) => {
                    for (a, b) in s.parts(k + 1, s.close[k]) {
                        let field = s.word(a).unwrap_or_default();
                        let Some(read) = self.field(field) else {
                            continue;
                        };
                        // The pattern of a struct: `Reply { took, .. }`, `Reply { took: t, .. }`.
                        let bound = if b == a + 1 { a } else { a + 2 };
                        if b == bound + 1 {
                            grew |= self.give(bound, b, &read);
                        }
                    }
                }
                _ => {}
            }
        }
        grew
    }

    /// Whether the `=` at `k` is part of `==`, `!=`, `<=`, `>=` or `=>`.
    fn compares(&self, k: usize) -> bool {
        let s = self.src;
        b"=!<>".iter().any(|&c| s.punct(k - 1, c)) || s.punct(k + 1, b'=') || s.punct(k + 1, b'>')
    }

    /// The end of the expression from `k`: a comma, a `;`, or the bracket that holds it.
    fn expression(&self, mut k: usize) -> usize {
        while k < self.end
            && !self.src.punct(k, b';')
            && !self.src.punct(k, b',')
            && !self.src.closes(k)
        {
            k = self.src.past(k);
        }
        k
    }

    /// The end of the head of a `for`, an `if let` or a `match` from `k`: the brace of its block.
    fn head(&self, mut k: usize) -> usize {
        while k < self.end
            && (!self.src.punct(k, b'{') || self.src.literal(k))
            && !self.src.punct(k, b';')
        {
            k = self.src.past(k);
        }
        k
    }

    /// The pattern of the `let` at `k`, without its type, and its value.
    fn halves(&self, k: usize) -> Option<(Range, Range)> {
        let s = self.src;
        // The first `=` out of brackets is the `let`'s: `let all: Vec<_> = ...`.
        let mut eq = k + 1;
        while eq < self.end && !s.punct(eq, b'=') {
            if s.punct(eq, b';') || s.closes(eq) {
                return None;
            }
            eq = s.past(eq);
        }
        let tested = matches!(s.word(k - 1), Some("if" | "while")) || s.punct(k - 1, b'&');
        let end = if tested {
            self.head(eq + 1)
        } else {
            s.statement(eq + 1, self.end)
        };
        let colon =
            (k..eq).find(|&k| s.punct(k, b':') && !s.punct(k + 1, b':') && !s.punct(k - 1, b':'));
        let braced = (k..eq).any(|k| s.punct(k, b'{'));
        let to = if braced { eq } else { colon.unwrap_or(eq) };
        Some(((k + 1, to), (eq + 1, end)))
    }

    /// The `let` at `k`.
    fn binding(&mut self, k: usize) -> bool {
        let s = self.src;
        let Some(((_, to), value)) = self.halves(k) else {
            return false;
        };
        if let Some(word) = s.word(k + 1 + usize::from(s.word(k + 1) == Some("mut"))) {
            let values = self.lets.entry(word).or_default();
            if !values.contains(&value) {
                values.push(value);
            }
        }
        // The two ends of a channel: what one is given, the other gives.
        if (value.0..value.1).any(|k| s.word(k).is_some_and(|w| w.contains("channel"))) {
            let sent = (k + 1..to)
                .find_map(|k| self.names.get(s.word(k)?))
                .cloned();
            return sent.is_some_and(|read| self.give(k + 1, to, &read));
        }
        self.value(value.0, value.1)
            .is_some_and(|read| self.give(k + 1, to, &read))
    }

    /// The patterns of the arms of the `match` whose block is at `open`.
    fn arms(&self, open: usize) -> Vec<Range> {
        let s = self.src;
        let mut arms = Vec::new();
        if !s.punct(open, b'{') {
            return arms;
        }
        let (mut from, mut k) = (open + 1, open + 1);
        while k < s.close[open] {
            if s.punct(k, b'=') && s.punct(k + 1, b'>') {
                arms.push((from, k));
                k += 2;
                let block = s.punct(k, b'{');
                k = if block { s.past(k) } else { self.expression(k) };
                k += usize::from(s.punct(k, b','));
                from = k;
            } else {
                k = s.past(k);
            }
        }
        arms
    }

    /// Gives `read` to the variable that the chain `from..to` begins with; a field, `gives` does.
    fn keep(&mut self, from: usize, to: usize, read: &Read) -> bool {
        match self.kept(from, to) {
            Some((false, word)) => self.name(word, read),
            _ => false,
        }
    }

    /// What the chain `from..to` keeps a value in: its last field (`true`), or its variable.
    fn kept(&self, from: usize, to: usize) -> Option<(bool, &'a str)> {
        let s = self.src;
        let field = (from..to).rev().find(|&k| {
            k > from && s.punct(k - 1, b'.') && s.word(k).is_some() && !s.punct(k + 1, b'(')
        });
        if let Some(field) = field.and_then(|k| s.word(k)).filter(|w| *w != "await") {
            return Some((true, field));
        }
        s.word(from)
            .filter(|_| !s.punct(from + 1, b'('))
            .map(|w| (false, w))
    }

    /// What the fn gives the others: its value, the fields it sets, the arguments it passes.
    fn gives(&self, clock: &mut Clock) {
        let s = self.src;
        // A field by its type; a JSON value's key has none, and says so: `took_s`.
        let says = |key: &str| {
            let times = ["s", "ms", "us", "ns", "secs", "seconds", "took", "elapsed"];
            key.split('_').any(|part| times.contains(&part))
        };
        let field = |clock: &mut Clock, name: &str, key: bool, read: &Read| {
            let types = self.reading.fields.get(name);
            let typed = |types: &Vec<_>| types.iter().any(|&(_, s, a, b)| holds(s, a, b, read));
            if (key && says(name)) || types.is_some_and(typed) {
                let files = clock.fields.entry(name.to_string()).or_default();
                let was = files.entry(self.f.file.clone());
                was.or_insert_with(|| read.clone()).join(read);
            }
        };
        for k in self.from..self.end {
            if s.punct(k, b':') && !s.punct(k + 1, b':') && !s.punct(k - 1, b':') {
                let (name, key) = match s.tokens.get(k - 1).map(|t| &t.tok) {
                    Some(Tok::Ident(w)) => (w, false),
                    Some(Tok::Str(w)) => (w, true),
                    _ => continue,
                };
                if s.punct(k - 2, b'{') || s.punct(k - 2, b',') {
                    if let Some(read) = self.value(k + 1, self.expression(k + 1)) {
                        field(clock, name, key, &read);
                    }
                }
            } else if s.punct(k, b'{') && s.literal(k) {
                for (a, b) in s.parts(k + 1, s.close[k]) {
                    let read = s
                        .word(a)
                        .filter(|_| b == a + 1)
                        .and_then(|w| self.names.get(w));
                    if let Some(read) = read {
                        field(clock, s.word(a).unwrap_or_default(), false, read);
                    }
                }
            } else if s.punct(k, b'=') && !self.compares(k) {
                let to = k - usize::from(b"+-*/|&".iter().any(|&c| s.punct(k - 1, c)));
                if let Some((true, name)) = self.kept(s.chain(to), to) {
                    if let Some(read) = self.value(k + 1, self.expression(k + 1)) {
                        field(clock, name, false, &read);
                    }
                }
            } else if let (Some(word), true) = (s.word(k), s.punct(k + 1, b'(')) {
                let dotted = s.punct(k - 1, b'.');
                let known = self.callee(k);
                let keeps = dotted && KEEPS.contains(&word);
                if (known.is_empty() && !keeps) || s.word(k - 1) == Some("fn") {
                    continue;
                }
                for (n, &(a, b)) in s.parts(k + 2, s.close[k + 1]).iter().enumerate() {
                    let Some(read) = self.value(a, b) else {
                        continue;
                    };
                    for file in &known {
                        let key = (file.to_string(), word.to_string(), n);
                        let was = clock.params.entry(key).or_insert_with(|| read.clone());
                        was.join(&read);
                    }
                    if let (true, Some((true, name))) = (keeps, self.kept(s.chain(k - 1), k - 1)) {
                        field(clock, name, false, &read);
                    }
                }
            }
        }
        // A trait's fn may have no body.
        let returns = given(s, self.f.at).map(|k| s.close[k] + 1);
        let returns = returns.filter(|&k| self.from < self.end && s.punct(k, b'-'));
        let Some(returns) = returns else {
            return;
        };
        let mut value = self.value(s.tail(self.from), self.end - 1);
        for k in self.from..self.end {
            if s.word(k) == Some("return") {
                value = value.or_else(|| self.value(k + 1, self.expression(k + 1)));
            }
        }
        let clocked = |k: usize| matches!(s.word(k), Some("Duration" | "Instant"));
        let reads = |k| self.token(k).is_some();
        if value.is_none() && (returns..self.from).any(clocked) && (self.from..self.end).any(reads)
        {
            value = Some(Read::of(Kind::Time, self.std));
        }
        let Some(mut read) = value.filter(|read| holds(s, returns, self.from, read)) else {
            return;
        };
        // Of a tuple whose type says which parts are times, those.
        let tuple = (returns..self.from).find(|&k| s.punct(k, b'(') && s.close[k] > k + 1);
        if let Some(open) = tuple {
            let parts = s.parts(open + 1, s.close[open]);
            let parts: Vec<bool> = parts.iter().map(|&(a, b)| (a..b).any(clocked)).collect();
            if parts.contains(&true) {
                read.parts = parts;
            }
        }
        let named = clock
            .returns
            .entry(self.f.called().to_string())
            .or_default();
        let was = named
            .entry(self.f.file.clone())
            .or_insert_with(|| read.clone());
        was.join(&read);
    }

    /// The lines where the fn holds a time from above.
    fn bounds(&self) -> Vec<String> {
        let s = self.src;
        let mut lines = BTreeSet::new();
        let mut typed = 0usize;
        // The brackets open at `k`, and whether an assert's; what is in one is a verdict.
        let mut open: Vec<usize> = Vec::new();
        for k in self.from..self.end {
            if s.opens(k) {
                open.push(k);
            } else if s.closes(k) {
                open.pop();
            }
            // Within a type's brackets, from `::<` or `Vec<` to the `>` that closes them: no
            // comparison.
            let of_type = s.punct(k - 1, b':') || s.word(k - 1).is_some_and(camel);
            if b";{}".iter().any(|&c| s.punct(k, c)) {
                typed = 0;
            } else if s.punct(k, b'<') && (typed > 0 || of_type) {
                typed += 1;
            } else if s.punct(k, b'>') && typed > 0 && !s.punct(k - 1, b'-') {
                typed -= 1;
                continue;
            }
            if typed > 0 {
                continue;
            }
            let assert = open.iter().position(|&at| {
                s.punct(at - 1, b'!') && s.word(at - 2).is_some_and(|w| w.contains("assert"))
            });
            if assert.is_none() && !self.f.test {
                continue;
            }
            if let Some(at) = self.held(k, assert.map(|n| &open[n..])) {
                let read = (at.0..at.1).find(|&k| self.token(k).is_some()).unwrap_or(k);
                let name = s.word(read).unwrap_or_default();
                lines.insert(format!("{} ({name})", s.tokens[k].line));
            }
        }
        lines.into_iter().collect()
    }

    /// The value that the comparison at `k`, if it is one, holds from above. `assert`: the brackets
    /// from the assert's to the one that holds `k`, if it is in one.
    fn held(&self, k: usize, assert: Option<&[usize]>) -> Option<Range> {
        let s = self.src;
        let time = |at: &Range| self.value(at.0, at.1).is_some_and(|r| r.kind == Kind::Time);
        let less = self.less(k);
        if less || self.more(k) {
            let (before, after) = (self.before(k), self.after(k + 1));
            let (low, high) = if less {
                (before, after)
            } else {
                (after, before)
            };
            // No time is under zero: `> 0` asks whether there is one.
            let zero = |at: Range| match s.tokens.get(at.0).map(|t| &t.tok) {
                Some(Tok::Num(n)) => at.0 + 1 == at.1 && n.parse() == Ok(0.0),
                _ => false,
            };
            if zero(low) {
                return None;
            }
            let kind = |at: Range| self.value(at.0, at.1).map(|read| read.kind);
            let (a, b) = (kind(low), kind(high));
            let over = |x: Option<Kind>, y: Option<Kind>| {
                x == Some(Kind::Time) || (x == Some(Kind::Instant) && y == Some(Kind::Deadline))
            };
            if over(a, b) && !self.guard(high, low) {
                return Some(low);
            }
            // A lower bound counts too where its failure is no failure of the test: beside `==`
            // or `!` in an assert, and outside one, where what follows is not read.
            let counts = over(b, a) && assert.is_none_or(|open| self.turned(open));
            return (counts && !self.guard(low, high)).then_some(high);
        }
        // Held equal to something, or not: a time of the fn's own, or beside a word of time.
        let says = |&(a, b): &Range| {
            let mut words = (a..b).filter_map(|k| s.word(k));
            words.any(|w| w == "Duration" || unit(w) || CLOCK.contains(&w))
        };
        let exact = |a: Range, b: Range| {
            let said = says(&a) || says(&b);
            let own = |at: &Range| self.value(at.0, at.1).is_some_and(|read| read.own);
            [a, b].into_iter().find(|at| time(at) && (said || own(at)))
        };
        if self.equal(k) {
            return exact(self.before(k), self.after(k + 2));
        }
        // The same of the pattern of a `match`'s arm, of a `matches!` or of a `let`.
        let (of, patterns) = match s.word(k) {
            Some("match") => {
                let open = self.head(k + 1);
                (Some((k + 1, open)), self.arms(open))
            }
            Some("matches") if s.punct(k + 1, b'!') => {
                let parts = s.parts(k + 3, s.close[k + 2]);
                (parts.first().copied(), parts.into_iter().skip(1).collect())
            }
            Some("let") => match self.halves(k) {
                Some((pattern, value)) => (Some(value), vec![pattern]),
                None => (None, Vec::new()),
            },
            _ => (None, Vec::new()),
        };
        if let Some((at, read)) = of.and_then(|at| Some((at, self.value(at.0, at.1)?))) {
            let mut fixed = patterns.iter().filter(|&&(a, b)| self.fixed(a, b, &read));
            let held = fixed.any(|pattern| read.own || says(&at) || says(pattern));
            return (held && read.kind == Kind::Time).then_some(at);
        }
        if s.punct(k + 1, b'(') && k > self.from + 1 && s.punct(k - 1, b'.') {
            let args = s.parts(k + 2, s.close[k + 1]);
            let on = (s.chain(k - 1), k - 1);
            let mut of = args.into_iter();
            return match s.word(k) {
                Some("contains") => {
                    let range = |k: usize| s.punct(k, b'.') && s.punct(k + 1, b'.');
                    let within = (on.0..on.1).any(range) && !self.guard(on, (0, 0));
                    of.find(|at| within && time(at))
                }
                Some("lt" | "le" | "gt" | "ge") => of.chain([on]).find(|at| time(at)),
                Some("eq" | "ne") => of.next().and_then(|to| exact(on, to)),
                Some("is_zero") => Some(on).filter(time),
                // `None` once the time is past what it is taken from.
                Some("checked_sub") => of.find(|at| time(at)),
                _ => None,
            };
        }
        // The two values of an `assert_eq!`.
        if assert.is_none_or(|open| open != [k]) || !self.two(k) {
            return None;
        }
        match s.parts(k + 1, s.close[k])[..] {
            [a, b, ..] => exact(a, b),
            _ => None,
        }
    }

    /// Whether the bracket at `open` is that of an `assert_eq!` or an `assert_ne!`.
    fn two(&self, open: usize) -> bool {
        let name = self.src.word(open - 2).unwrap_or_default();
        name.ends_with("_eq") || name.ends_with("_ne")
    }

    /// Whether `==` or `!=` is at `k`.
    fn equal(&self, k: usize) -> bool {
        let s = self.src;
        s.punct(k + 1, b'=')
            && (s.punct(k, b'=') || s.punct(k, b'!'))
            && !b"=!<>".iter().any(|&c| s.punct(k - 1, c))
    }

    /// Whether `&&` or `||` is at `k`.
    fn joins(&self, k: usize) -> bool {
        b"&|"
            .iter()
            .any(|&c| self.src.punct(k, c) && self.src.punct(k + 1, c))
    }

    /// The operand that ends before `k`: from a comma, a `;`, `&&`, `||`, an `=`, a closure's bar,
    /// a keyword, a block or the bracket that holds it.
    fn before(&self, k: usize) -> Range {
        let s = self.src;
        let mut from = k;
        while from > self.from {
            let last = from - 1;
            let block = s.punct(last, b'}') && !s.punct(from, b'.') && !s.literal(s.close[last]);
            let stops = b",;=|".iter().any(|&c| s.punct(last, c))
                || s.opens(last)
                || block
                || (last > 0 && self.joins(last - 1))
                || matches!(
                    s.word(last),
                    Some("if" | "while" | "return" | "in" | "match" | "else")
                );
            if stops {
                break;
            }
            from = if s.closes(last) { s.close[last] } else { last };
        }
        (from, k)
    }

    /// The operand from `k`, up to what ends one; a first `=` is the comparison's.
    fn after(&self, k: usize) -> Range {
        let s = self.src;
        let from = k + usize::from(s.punct(k, b'='));
        let mut to = from;
        while to < self.end {
            let block = s.punct(to, b'{') && !s.literal(to);
            let stops = b",;=".iter().any(|&c| s.punct(to, c)) || s.closes(to) || block;
            if stops || self.joins(to) || self.equal(to) {
                break;
            }
            to = s.past(to);
        }
        (from, to)
    }

    /// Whether what the brackets `open` of an assert hold may be false and the assert pass: beside
    /// `==`, `!=` or `!`, or in what looks for one that is.
    fn turned(&self, open: &[usize]) -> bool {
        let s = self.src;
        self.two(open[0])
            || open[1..].iter().any(|&k| {
                let (from, _) = self.before(k);
                let mut to = s.past(k);
                while to < self.end
                    && (s.punct(to, b'.')
                        || s.punct(to, b'?')
                        || s.punct(to - 1, b'.')
                        || (s.punct(to, b'(') && s.word(to - 1).is_some()))
                {
                    to = s.past(to);
                }
                let not = |k: usize| {
                    s.punct(k, b'!')
                        && !s.punct(k + 1, b'=')
                        && s.word(k.wrapping_sub(1)).is_none_or(|w| w == "if")
                };
                let seeks = |k: usize| {
                    matches!(
                        s.word(k),
                        Some("is_none" | "is_err" | "find" | "filter" | "position")
                    )
                };
                (from..to).any(|k| not(k) || seeks(k))
                    || self.equal(to)
                    || (from > 1 && self.equal(from - 2))
            })
    }

    /// Whether the bound `at` on `read` is a guard against a hang: 30 s or more.
    fn guard(&self, at: Range, read: Range) -> bool {
        half_a_minute(
            self.reading,
            Some(self),
            &self.f.file,
            self.src,
            at,
            read,
            0,
        )
    }
}

/// Whether the bound `at` is of 30 s or more as written, or by the name of a constant or a `let`.
/// Of a sum one part is enough; what is taken off or divided is not read.
fn half_a_minute(
    reading: &Reading,
    body: Option<&Body>,
    file: &str,
    s: &Source,
    at: Range,
    read: Range,
    depth: usize,
) -> bool {
    let less = (at.0..at.1).any(|k| {
        s.punct(k, b'/')
            || s.punct(k, b'{')
            || (s.punct(k, b'-') && k > at.0)
            || s.word(k)
                .is_some_and(|w| w == "min" || w.contains("sub") || w.contains("div"))
            || s.word(k).is_some_and(|w| w.starts_with("mul_f"))
    });
    if less || depth > 3 || at.1 > at.0 + 32 {
        return false;
    }
    let written = |s: &Source, k: usize| match s.tokens.get(k).map(|t| &t.tok) {
        Some(Tok::Num(n)) => n.replace('_', "").parse::<f64>().ok(),
        _ => None,
    };
    // A number, or the constant that is one: `from_secs(WAIT_SECS)`.
    let number = |k: usize| {
        written(s, k).or_else(|| match reading.constant(s.word(k)?, file)[..] {
            [(_, s, a, b)] if a + 1 == b => written(s, a),
            _ => None,
        })
    };
    let past = |k: usize, least: f64| number(k).is_some_and(|x| x >= least);
    let unit = (read.0..read.1).find_map(|k| match s.word(k)? {
        "as_secs" | "as_secs_f64" | "as_secs_f32" => Some(30.0),
        "as_millis" => Some(30e3),
        "as_micros" => Some(30e6),
        "as_nanos" => Some(30e9),
        _ => None,
    });
    let alone = at.0 + usize::from(s.punct(at.0, b'='));
    if let (true, Some(unit)) = (alone + 1 == at.1, unit) {
        if past(alone, unit) {
            return true;
        }
    }
    (at.0..at.1).any(|k| {
        let Some(word) = s.word(k) else { return false };
        match word {
            "from_secs" | "from_secs_f64" if number(k + 2).is_some() => return past(k + 2, 30.0),
            "from_millis" if number(k + 2).is_some() => return past(k + 2, 30e3),
            "from_mins" | "from_hours" => return past(k + 2, 1.0),
            _ => {}
        }
        if s.punct(k.wrapping_sub(1), b'.') || s.punct(k + 1, b'(') || s.punct(k + 1, b':') {
            return false;
        }
        if let Some(lets) = body.and_then(|b| b.lets.get(word)) {
            return lets
                .iter()
                .all(|&at| half_a_minute(reading, body, file, s, at, read, depth + 1));
        }
        let consts = reading.constant(word, file);
        let past =
            |&(f, s, a, b): &Value| half_a_minute(reading, None, f, s, (a, b), (0, 0), depth + 1);
        !consts.is_empty() && consts.iter().all(past)
    })
}

/// The type that the `impl` or the `trait` at `i` is of: its last name outside a `<`'s brackets.
pub(super) fn implemented(src: &Source, i: usize) -> String {
    let end = src.item(i);
    let (mut depth, mut of) = (0usize, "");
    for k in i + 1..end {
        if src.punct(k, b'<') {
            depth += 1;
        } else if src.punct(k, b'>') && !src.punct(k - 1, b'-') {
            depth = depth.saturating_sub(1);
        } else if src.punct(k, b'{') || src.word(k) == Some("where") {
            break;
        } else if depth == 0 {
            of = src.word(k).filter(|w| *w != "for").unwrap_or(of);
        }
    }
    of.to_string()
}

/// The fn at `i` and those written within it, of `file`, named from `owner`.
pub(super) fn functions(
    src: &Rc<Source>,
    i: usize,
    file: &str,
    owner: &str,
    (paused, test, alone): (bool, bool, bool),
) -> Vec<Function> {
    let within = (i..src.item(i)).filter(|&k| src.word(k) == Some("fn"));
    within
        .filter_map(|at| {
            let name = src.word(at + 1)?;
            Some(Function {
                file: file.to_string(),
                name: if at == i {
                    format!("{owner}{name}")
                } else {
                    name.to_string()
                },
                src: src.clone(),
                at,
                paused,
                test,
                nested: at != i,
                alone,
            })
        })
        .collect()
}
