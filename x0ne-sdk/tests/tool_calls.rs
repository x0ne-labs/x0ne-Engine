//! The tool calls of an answer (`tool_calls.rs`), read whole and in a stream, against the rule to
//! the letter ([`by_the_letter`]): a call is a whole one, all the rest is the text the model wrote.

#[path = "support/hostile.rs"]
mod hostile;

use hostile::{cases, prefixes, Campaign, Rng};
use serde_json::json;
use serde_json::value::RawValue;
use x0ne_sdk::tool_calls::{
    finish_reason, read_answer, Answer, CallReader, Piece, ToolCall, MAX_CALLS, MAX_CALL_BYTES,
    MAX_JSON_DEPTH,
};
use zeroize::Zeroizing;

const ID: &str = "chatcmpl-0123456789abcdef01234567";
const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

fn names() -> Vec<String> {
    vec!["get_weather".into(), "search_web".into()]
}

/// A call as Qwen3's template writes it.
fn call(name: &str, arguments: &str) -> String {
    format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {arguments}}}\n</tool_call>")
}

/// What is not a call, between a call's tags.
fn tagged(body: &str) -> String {
    format!("<tool_call>\n{body}\n</tool_call>")
}

fn t(text: &str) -> Piece {
    Piece::Text(Zeroizing::new(text.into()))
}

/// The `n`th call of an answer.
fn c(n: usize, name: &str, arguments: &str) -> Piece {
    Piece::Call(ToolCall {
        id: format!("call_0123456789abcdef01234567{n:02}"),
        name: name.into(),
        arguments: Zeroizing::new(arguments.into()),
    })
}

/// Adds `more` to `all`, a text to the text before it.
fn join(all: &mut Vec<Piece>, more: impl IntoIterator<Item = Piece>) {
    for piece in more {
        match (all.last_mut(), piece) {
            (_, Piece::Text(text)) if text.is_empty() => {}
            (Some(Piece::Text(before)), Piece::Text(text)) => before.push_str(&text),
            (_, piece) => all.push(piece),
        }
    }
}

/// What a reader fed `parts` passes on, its neighbouring texts joined.
fn fed<'a>(parts: impl IntoIterator<Item = &'a str>) -> Vec<Piece> {
    fed_to(names(), parts)
}

/// [`fed`], to a reader of the calls of `names`.
fn fed_to<'a>(names: Vec<String>, parts: impl IntoIterator<Item = &'a str>) -> Vec<Piece> {
    let mut reader = CallReader::new(names, ID);
    let mut all = Vec::new();
    for part in parts {
        join(&mut all, reader.push(part));
    }
    join(&mut all, [Piece::Text(reader.finish())]);
    all
}

fn characters(text: &str) -> impl Iterator<Item = &str> {
    text.char_indices().map(|(i, c)| &text[i..i + c.len_utf8()])
}

/// Fed whole, cut once at every character, and character by character.
fn fed_every_way(text: &str) -> Vec<Piece> {
    let whole = fed([text]);
    for (at, _) in text.char_indices() {
        let (a, b) = text.split_at(at);
        assert_eq!(fed([a, b]), whole, "{text:?} cut at {at}");
    }
    assert_eq!(fed(characters(text)), whole, "{text:?} by character");
    whole
}

/// The members of the JSON object `body` is, in order, a name given twice kept twice.
fn members(body: &str) -> Option<Vec<(String, &RawValue)>> {
    struct Members;
    impl<'de> serde::de::Visitor<'de> for Members {
        type Value = Vec<(String, &'de RawValue)>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an object")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut all = Vec::new();
            while let Some(member) = map.next_entry()? {
                all.push(member);
            }
            Ok(all)
        }
    }
    let mut json = serde_json::Deserializer::from_str(body);
    let all = serde::Deserializer::deserialize_map(&mut json, Members).ok()?;
    json.end().ok()?;
    Some(all)
}

/// The name and the arguments of the call `body` is. Their depth is
/// `the_bounds_of_a_call_hold`'s.
fn call_in(body: &str) -> Option<(String, &str)> {
    let mut all = members(body).filter(|_| body.len() <= MAX_CALL_BYTES)?;
    all.sort_by(|a, b| b.0.cmp(&a.0));
    let [(n, name), (a, arguments)] = &all[..] else {
        return None;
    };
    let name: String = serde_json::from_str(name.get()).ok()?;
    let whole = n == "name" && a == "arguments" && names().contains(&name);
    (whole && arguments.get().starts_with('{')).then_some((name, arguments.get()))
}

/// The rule, whatever it costs: at each opening tag from the left, the first closing tag that
/// ends a call; the rest is text, but for the line feed before a call that something precedes.
fn by_the_letter(answer: &str) -> Vec<Piece> {
    let (mut all, mut calls, mut passed, mut at) = (Vec::new(), 0, 0, 0);
    while let Some(open) = answer[at..].find(OPEN).map(|i| at + i) {
        at = open + OPEN.len();
        let mut ends = answer[at..].match_indices(CLOSE).map(|(i, _)| at + i);
        let read = ends.find_map(|end| Some((end, call_in(&answer[at..end])?)));
        let Some((end, (name, arguments))) = read.filter(|_| calls < MAX_CALLS) else {
            continue;
        };
        let line_feed = open > 1 && answer[passed..open].ends_with('\n');
        join(
            &mut all,
            [t(&answer[passed..open - usize::from(line_feed)])],
        );
        all.push(c(calls, &name, arguments));
        calls += 1;
        passed = end + CLOSE.len();
        at = passed;
    }
    join(&mut all, [t(&answer[passed..])]);
    all
}

/// What is left of `answer` once `pieces` are taken off its front as they were written: a text
/// byte for byte, a call with its tags and the line feed before it.
fn left_after<'a>(answer: &'a str, pieces: &[Piece]) -> &'a str {
    pieces.iter().fold(answer, |rest, piece| match piece {
        Piece::Text(text) => rest
            .strip_prefix(text.as_str())
            .unwrap_or_else(|| panic!("{text:?} is not what begins {rest:?}")),
        Piece::Call(c) => {
            let feed = if rest.len() < answer.len() { "\n" } else { "" };
            let body = rest.strip_prefix(feed).unwrap_or(rest);
            let body = body.strip_prefix(OPEN).expect("a call where none opens");
            let is = Some((c.name.clone(), c.arguments.as_str()));
            let mut ends = body.match_indices(CLOSE);
            let (end, _) = ends
                .find(|(i, _)| call_in(&body[..*i]) == is)
                .expect("no such call");
            &body[end + CLOSE.len()..]
        }
    })
}

#[test]
fn a_call_reads_as_the_model_wrote_it() {
    let arguments = "{\"city\":  \"Zürich\", \"n\": 1e2}";
    let Answer { content, calls } = read_answer(&call("get_weather", arguments), names(), ID);
    assert_eq!(content, None);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].to_openai(),
        json!({"id": "call_0123456789abcdef0123456700", "type": "function", "function":
            {"name": "get_weather", "arguments": arguments}})
    );
    // Members in either order, escapes in the name, any JSON blank or none.
    for body in [
        "{ \"arguments\" : {} ,\"name\":\"search\\u005fweb\"}",
        "\r\n\t {\"name\":\"search_web\",\"arguments\":{}} \n\n",
    ] {
        let text = format!("<tool_call>{body}</tool_call>");
        assert_eq!(fed_every_way(&text), [c(0, "search_web", "{}")], "{body:?}");
    }
}

#[test]
fn a_message_and_its_end_are_openais() {
    let text = format!("One.\n{}", call("get_weather", "{}"));
    let answer = read_answer(&text, names(), ID);
    let given = answer.calls[0].to_openai();
    assert_eq!(
        answer.message(),
        json!({"role": "assistant", "content": "One.", "tool_calls": [given]})
    );
    assert_eq!(finish_reason("stop", &answer.calls), "tool_calls");
    assert_eq!(finish_reason("length", &answer.calls), "length");

    let answer = read_answer(&call("get_weather", "{}"), names(), ID);
    assert_eq!(answer.message()["content"], json!(null));
    let answer = read_answer("Hello", names(), ID);
    assert_eq!(
        answer.message(),
        json!({"role": "assistant", "content": "Hello"})
    );
    assert_eq!(finish_reason("stop", &answer.calls), "stop");
}

/// OpenAI's `content` is one string: the texts around the calls, in order.
#[test]
fn the_content_is_the_texts_around_the_calls() {
    let one = call("get_weather", "{}");
    let content = |text: &str| {
        let answer = read_answer(text, names(), ID);
        answer.content.map(|t| t.to_string())
    };
    for (text, want) in [
        (String::new(), Some("")),
        ("Hello".into(), Some("Hello")),
        (format!("One.\n{one}"), Some("One.")),
        (format!("{one}\n{one}"), None),
        (format!("One.\n{one}\nTwo.\n{one}!"), Some("One.\nTwo.!")),
        ("<tool_call>".into(), Some("<tool_call>")),
    ] {
        assert_eq!(content(&text).as_deref(), want, "{text:?}");
    }
}

/// Which bytes are left out: one line feed right before a call, when a text or a call comes
/// before it. Every other blank is the model's text.
#[test]
fn one_line_feed_before_a_call_is_the_templates() {
    let one = call("get_weather", "{}");
    let (first, second) = (c(0, "get_weather", "{}"), c(1, "get_weather", "{}"));
    // Before the first call.
    for (before, text) in [
        ("", None),
        ("a", Some("a")),
        ("a\n", Some("a")),
        ("a\n\n", Some("a\n")),
        ("a \n", Some("a ")),
        ("a\r\n", Some("a\r")),
        ("a\n ", Some("a\n ")),
        ("a\t", Some("a\t")),
        ("a\r", Some("a\r")),
        // Nothing comes before it: the template writes none there.
        ("\n", Some("\n")),
        ("\n\n", Some("\n")),
        (" ", Some(" ")),
        // The text before it is a call that failed.
        ("<tool_call>\n", Some("<tool_call>")),
        ("</tool_call>\n", Some("</tool_call>")),
    ] {
        let want: Vec<Piece> = text.map(t).into_iter().chain([first.clone()]).collect();
        assert_eq!(fed_every_way(&format!("{before}{one}")), want, "{before:?}");
    }
    // Between two calls, and after the last.
    for (between, text) in [
        ("", None),
        ("\n", None),
        ("\n\n", Some("\n")),
        (" \n", Some(" ")),
        ("\n ", Some("\n ")),
        ("\r\n", Some("\r")),
        (" ", Some(" ")),
        ("\nand\n", Some("\nand")),
    ] {
        let mut want: Vec<Piece> = [first.clone()].into_iter().chain(text.map(t)).collect();
        want.push(second.clone());
        join(&mut want, [t(between)]);
        let text = format!("{one}{between}{one}{between}");
        assert_eq!(fed_every_way(&text), want, "{between:?}");
    }
}

#[test]
fn an_answer_without_a_call_is_its_text() {
    for text in [
        "",
        "  ",
        "\n",
        "Hello <b>world</b>",
        "a < b, <tool_c, </tool_cal and <<tool_call",
        "\n\nHi\n",
        "é\n<",
        "\n\n<tool_call",
        "<tools>{}</tools><tool_response>",
    ] {
        let want: Vec<Piece> = (!text.is_empty()).then(|| t(text)).into_iter().collect();
        assert_eq!(fed_every_way(text), want);
    }
}

/// What a model writes between or around tags that is no call.
fn not_calls() -> Vec<String> {
    let ok = call("get_weather", "{}");
    let mut all: Vec<String> = [
        // Not the JSON of a call.
        "{\"name\": \"get_weather\", \"arguments\": {\"city\": }}",
        "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Par",
        "{\"name\": \"get_weather\", \"arguments\": {}",
        "{\"name\": \"get_weather\", \"arguments\": {}}}",
        "{'name': 'get_weather', 'arguments': {}}",
        "get_weather()",
        "",
        "[1, 2]",
        "[\"get_weather\", {}]",
        "{\"name\": \"get_weather\"}",
        "{\"arguments\": {}}",
        "{\"name\": 7, \"arguments\": {}}",
        "{\"name\": \"get_weather\", \"arguments\": {}, \"id\": 1}",
        "{\"name\": \"get_weather\", \"arguments\": {}, \"arguments\": {}}",
        "{\"name\": \"get_weather\", \"arguments\": {}} {}",
        "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"say \"hi\"\"}}",
        "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"5\" away\"}}",
        "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"a\u{1}\"}}",
        "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"a\\\n\"}}",
        "{\"name\": \"get_weather\", \"arguments\": {}\u{a0}}",
        "{\"name\": <",
    ]
    .map(tagged)
    .into();
    all.extend([
        // Not a tool offered.
        call("rm_rf", "{}"),
        call("get_weather ", "{}"),
        call("Get_weather", "{}"),
        call("", "{}"),
        // Arguments that are not an object.
        call("get_weather", "\"{}\""),
        call("get_weather", "[{}]"),
        call("get_weather", "null"),
        // Tags alone, a call without one of its tags.
        OPEN.into(),
        CLOSE.into(),
        format!("Done.{CLOSE}"),
        format!("{OPEN}{OPEN}"),
        ok[..ok.len() - CLOSE.len()].into(),
        ok[..ok.len() - 1].into(),
        ok[OPEN.len()..].into(),
        ok.replace(OPEN, "<tool_call >"),
        ok.replace(CLOSE, "</tool_call >"),
        "<tool_response>\n18 C\n</tool_response>".into(),
    ]);
    all
}

/// Not a call: the text the model wrote, all of it, in its place; and the whole calls before
/// and after it are read.
#[test]
fn what_is_not_a_call_is_the_text_the_model_wrote() {
    let ok = call("get_weather", "{}");
    let (first, second) = (c(0, "get_weather", "{}"), c(1, "get_weather", "{}"));
    for bad in not_calls() {
        assert_eq!(fed_every_way(&bad), [t(&bad)]);
        // A call without its closing tag, or without its opening one, takes no neighbour's.
        let text = format!("{ok}{bad}.{ok}\n{bad}");
        let (between, after) = (t(&format!("{bad}.")), t(&format!("\n{bad}")));
        let want = [first.clone(), between, second.clone(), after];
        assert_eq!(fed_every_way(&text), want, "{text:?}");
    }
}

/// A call given up in the middle of a string, and written again: the second is read, though its
/// tag came inside that string.
#[test]
fn a_call_given_up_does_not_hide_the_next() {
    let ok = call("get_weather", "{}");
    for given_up in [
        "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Par",
        "<tool_call>\"",
        "<tool_call>{\"a\\",
        "<tool_call>{\"a\\\\",
    ] {
        let want = [t(given_up), c(0, "get_weather", "{}")];
        assert_eq!(fed_every_way(&format!("{given_up}{ok}")), want);
    }
}

/// An answer cut by max_tokens: the calls it closed, then the text of the one it did not.
#[test]
fn an_answer_cut_in_a_call_ends_in_its_text() {
    let ok = call("get_weather", "{\"city\": \"Paris\"}");
    let both = format!("One.\n{ok}\n{ok}");
    let read = c(0, "get_weather", "{\"city\": \"Paris\"}");
    let first = "One.\n".len() + ok.len();
    for (at, _) in both.char_indices().skip(1) {
        let want = if at < first {
            vec![t(&both[..at])]
        } else {
            let mut want = vec![t("One."), read.clone()];
            join(&mut want, [t(&both[first..at])]);
            want
        };
        assert_eq!(fed_every_way(&both[..at]), want, "{at}");
    }
}

/// A tag inside a JSON string is the string's: a tool may be asked to write a file that holds
/// one.
#[test]
fn a_tag_in_an_argument_does_not_close_the_call() {
    let arguments =
        json!({"text": "a</tool_call>\"\\</tool_call>\n<tool_call>{}", "</tool_call>": 1});
    let arguments = arguments.to_string();
    let text = call("search_web", &arguments);
    let want = [
        c(0, "search_web", &arguments),
        c(1, "search_web", &arguments),
    ];
    assert_eq!(fed_every_way(&format!("{text}\n{text}")), want);
}

/// SECURITY: a call quoted in an argument stays the argument's text when the call around it
/// fails, whatever fails it. A failure is a web page's call, run because the model quoted it.
#[test]
fn a_call_quoted_in_a_call_that_fails_is_not_read() {
    let quoted = json!({ "text": call("get_weather", "{\"city\": \"Paris\"}") }).to_string();
    let long = json!({ "a": call("get_weather", "{}"), "text": "x".repeat(MAX_CALL_BYTES) });
    let whole = call("search_web", &quoted);
    for text in [
        call("not_offered", &quoted),
        call("search_web", &format!("[{quoted}]")),
        call("search_web", &long.to_string()),
        whole[..whole.len() - 1].into(),
        whole.replace("\"name\"", "\"nom\""),
        whole.replacen("}\n<", "\n<", 1),
    ] {
        assert_eq!(fed([text.as_str()]), [t(&text)], "{:.200}", text);
        assert_eq!(fed(characters(&text)), [t(&text)], "{:.200}", text);
    }
}

#[test]
fn the_bounds_of_a_call_hold() {
    assert_eq!(
        (MAX_CALLS, MAX_CALL_BYTES, MAX_JSON_DEPTH),
        (128, 262_144, 64)
    );
    let is_call = |text: &str| matches!(fed([text])[..], [Piece::Call(_)]);
    let is_text = |text: &str| fed([text]) == [t(text)];
    let long = |bytes: usize| {
        let q = "x".repeat(bytes - "{\"name\":\"search_web\",\"arguments\":{\"q\":\"\"}}".len());
        format!(
            "<tool_call>{{\"name\":\"search_web\",\"arguments\":{{\"q\":\"{q}\"}}}}</tool_call>"
        )
    };
    assert!(is_call(&long(262_144)) && is_text(&long(262_145)));
    // A character at a time: read again from its start at each, it would not end.
    assert_eq!(fed(characters(&long(262_144))), fed([&long(262_144)[..]]));
    assert_eq!(fed(characters(&long(262_145))), [t(&long(262_145))]);
    // The object is one level, each array one more.
    let deep = |n: usize| {
        let (open, close) = ("[".repeat(n - 1), "]".repeat(n - 1));
        call("get_weather", &format!("{{\"a\":{open}{close}}}"))
    };
    assert!(is_call(&deep(64)) && is_text(&deep(65)) && is_text(&deep(100_000)));
    assert!(is_text(&call("get_weather", &"[".repeat(200_000))));
    // Past the last call, all is text, the line feed before a call included.
    let one = call("get_weather", "{}");
    let all = fed([format!("{one}\n").repeat(130).as_str()]);
    assert_eq!(all.len(), 129);
    assert_eq!(all[127], c(127, "get_weather", "{}"));
    assert_eq!(all[128], t(&format!("\n{one}\n{one}\n")));
}

/// Each text passes on as it comes, short of what may still be a call; a call once its last
/// character came; the text of one that fails as soon as it can be no call.
#[test]
fn a_text_is_held_no_longer_than_it_may_be_a_call() {
    let begun = "<tool_call>{\"name\": \"get_weather\",";
    let steps: [(&str, &[Piece]); 14] = [
        ("Hello wor", &[t("Hello wor")]),
        ("ld\n", &[t("ld")]),
        ("<tool", &[]),
        ("s>\n\n", &[t("\n<tools>\n")]),
        (begun, &[]),
        (" \"arguments\": {}}</tool_call", &[]),
        (">", &[c(0, "get_weather", "{}")]),
        // No JSON begins with a `g`, nor holds one outside a string.
        ("<tool_call>\ng", &[t("<tool_call>\ng")]),
        // A line feed in a string, a tag outside one.
        ("<tool_call>{\"name\": \"ge", &[]),
        ("\nt", &[t("<tool_call>{\"name\": \"ge\nt")]),
        (begun, &[]),
        (begun, &[t(begun)]),
        ("</tool_call>.", &[t(begun), t("</tool_call>.")]),
        (begun, &[]),
    ];
    let mut reader = CallReader::new(names(), ID);
    for (push, want) in steps {
        let (mut got, mut joined) = (Vec::new(), Vec::new());
        join(&mut got, reader.push(push));
        join(&mut joined, want.iter().cloned());
        assert_eq!(got, joined, "{push:?}");
    }
    assert_eq!(reader.finish().as_str(), begun);
}

/// No tool offered: nothing is read, nothing is held.
#[test]
fn without_a_tool_an_answer_is_its_text() {
    let text = format!("a\n{}", call("get_weather", "{}"));
    let mut reader = CallReader::new(Vec::new(), ID);
    for part in characters(&text) {
        assert_eq!(reader.push(part), [t(part)]);
    }
    assert!(reader.finish().is_empty());
}

/// What the model may write in a string.
const STRINGS: [&str; 14] = [
    "",
    "a",
    "Paris",
    "\"",
    "\\",
    "\\\"",
    "\n",
    "é",
    "\u{1f600}",
    "{",
    "}",
    "<",
    OPEN,
    CLOSE,
];

/// An answer drawn from tags, calls, broken calls and text.
fn answer(rng: &mut Rng, size: usize) -> String {
    let mut text = String::new();
    for _ in 0..rng.below(size + 1) {
        let mut string = || format!("{}{}", rng.pick(&STRINGS), rng.pick(&STRINGS));
        let arguments = json!({ string(): string() }).to_string();
        let name = *rng.pick(&["get_weather", "search_web", "get_weather", "other"]);
        let whole = call(name, &arguments);
        let at = whole.floor_char_boundary(rng.below(whole.len()));
        text.push_str(match rng.below(12) {
            0..=4 => &whole,
            5 => &whole[..at],
            6 => &whole[at..],
            7 => rng.pick(&STRINGS),
            8 => rng.pick(&[
                "<tool_call>{\"",
                "</tool_call>\n",
                "<tool_",
                "</",
                "\"",
                "{\"",
            ]),
            9 => rng.pick(&["Hello. ", "a < b", ":", ",", "\\"]),
            _ => rng.pick(&["\n", " ", "\n\n", "\t", "\r\n"]),
        });
    }
    text
}

/// SECURITY: wherever an answer is cut, the calls and the text the rule gives, and every byte of
/// it. A failure is a call that depends on the network's timing, one invented, or a text lost.
#[test]
fn a_stream_reads_as_the_rule_says_wherever_it_is_cut() {
    let (mut with_calls, mut with_both) = (0, 0);
    for case in 0..cases(1500) {
        let mut rng = Rng::new(0x436_0000 + case as u64);
        let text = answer(&mut rng, 1 + case % 8);
        let all = by_the_letter(&text);
        assert_eq!(fed_every_way(&text), all, "case {case}: {text:?}");
        assert_eq!(left_after(&text, &all), "", "case {case}: {text:?}");
        let mut parts = Vec::new();
        let mut rest = text.as_str();
        while !rest.is_empty() {
            let (a, b) = rest.split_at(rest.floor_char_boundary(rng.below(rest.len() + 1)));
            parts.push(a);
            rest = b;
        }
        assert_eq!(fed(parts), all, "case {case}: {text:?}");
        let calls = all.iter().filter(|p| matches!(p, Piece::Call(_))).count();
        with_calls += usize::from(calls > 0);
        with_both += usize::from(calls > 0 && text.matches(OPEN).count() > calls);
    }
    assert!(
        with_calls >= 500 && with_both >= 200,
        "{with_calls}, {with_both}"
    );
}

/// What a reader holds back is what may still be a call, and a call passes on with its last
/// character: neither before, nor taken back.
#[test]
fn what_is_held_back_may_still_be_a_call() {
    for case in 0..cases(300) {
        let text = answer(&mut Rng::new(0x4361_0000 + case as u64), 1 + case % 6);
        let mut reader = CallReader::new(names(), ID);
        let mut all = Vec::new();
        for (at, character) in text.char_indices() {
            let came = &text[..at + character.len_utf8()];
            let pieces = reader.push(&text[at..came.len()]);
            if pieces.iter().any(|p| matches!(p, Piece::Call(_))) {
                assert!(came.ends_with(CLOSE), "{came:?}");
            }
            join(&mut all, pieces);
            let held = left_after(came, &all);
            let tag = held.strip_prefix('\n').unwrap_or(held);
            assert!(
                tag.starts_with(OPEN) || OPEN.starts_with(tag),
                "{held:?} of {came:?}"
            );
        }
        assert_eq!(left_after(&text, &all), reader.finish().as_str());
    }
}

#[test]
fn a_hostile_answer_never_panics() {
    let mut campaign = Campaign::new("tool calls of an answer", 0x436);
    let seed = format!(
        "Checking.\n{}\n{}",
        call(
            "get_weather",
            "{\"city\": \"Zürich\", \"days\": [1, 2.5e3, null]}"
        ),
        call("search_web", "{\"q\": \"\\\"\\u00e9</tool_call>\\n\"}")
    );
    assert_eq!(read_answer(&seed, names(), ID).calls.len(), 2);
    for p in prefixes(seed.as_bytes()) {
        let Ok(p) = std::str::from_utf8(p) else {
            continue;
        };
        let read = campaign.run(p, p.len(), || fed([p]) == by_the_letter(p));
        campaign.hold(read == Some(true), "not what the rule says", p);
    }
    for _ in 0..cases(6000) {
        let (m, what) = campaign.text_mutant(&seed, "</tool_call><tool_call>{\"name\":[[[[\"");
        let whole = campaign.run(&what, m.len(), || fed([m.as_str()]));
        let at = m.floor_char_boundary(m.len() / 2);
        let halves = campaign.run(&what, m.len(), || fed([&m[..at], &m[at..]]));
        campaign.hold(whole == halves, "two readings of one answer", &what);
        campaign.hold(whole == Some(by_the_letter(&m)), "not the rule's", &what);
    }
    campaign.finish();
}

/// An answer made to be read again and again: opening tags by the ten thousand, each in the
/// string the one before it left open. A reading that is not linear runs past the campaign's limit.
#[test]
fn the_cost_of_an_answer_is_its_length() {
    let mut campaign = Campaign::new("cost of the calls of an answer", 0x4362);
    let mut units: Vec<String> = [
        "<tool_call>",
        "<tool_call>\"",
        "<tool_call>{\"",
        "<tool_call>{\\\"",
        "<tool_call>{\"\\\"",
        "<tool_call>{\"a\":\"",
        "<tool_call>{\"\":\"\\\\",
        "\n<tool_call>{",
        "</tool_call>",
        "<tool_call>{}</tool_call>",
        "<",
        "\n",
    ]
    .map(String::from)
    .into();
    units.push(call("other", "{}"));
    let tokens = [OPEN, CLOSE, "\"", "\"", "\\", "{", "}", ":", " ", "e"];
    for _ in 0..cases(20) {
        let n = 1 + campaign.rng.below(6);
        let unit: String = (0..n).map(|_| *campaign.rng.pick(&tokens)).collect();
        units.push(format!("{OPEN}{unit}"));
    }
    for unit in units {
        let text = unit.repeat((1 << 20) / unit.len());
        let read = campaign.run(&unit, text.len(), || fed([text.as_str()]));
        campaign.hold(read == Some(vec![t(&text)]), "not its text", &unit);
    }
    campaign.finish();
}

/// SECURITY: a stream without end holds one call at most, whatever it is made of.
#[test]
fn a_stream_holds_one_call_at_most() {
    let mut campaign = Campaign::new("memory of the calls of an answer", 0x4363);
    // The next power of two of a call and its tags, twice over.
    campaign.alloc_bound = |_| 4 * MAX_CALL_BYTES;
    for unit in ["x", "<tool_call>{\"", "<tool_call>{", "\n", "<tool_call>"] {
        for start in ["", "<tool_call>{\"a\":\"", "<tool_call>["] {
            let part = unit.repeat(4096 / unit.len());
            campaign.run(&format!("{start} then {unit}"), 0, || {
                let mut reader = CallReader::new(names(), ID);
                let mut passed = reader.push(start).len();
                for _ in 0..1024 {
                    passed += reader.push(&part).len();
                }
                assert!(passed > 0 && reader.finish().len() <= MAX_CALL_BYTES + 2 * CLOSE.len());
            });
        }
    }
    campaign.finish();
}

/// The arguments a caller sends back are held to the reader's own rule.
#[test]
fn arguments_are_an_object_within_the_bounds() {
    use x0ne_sdk::tool_calls::{check_arguments, CallError};
    let deep = |n: usize| format!("{{\"a\":{}{}}}", "[".repeat(n - 1), "]".repeat(n - 1));
    let long = |n: usize| format!("{{}}{}", " ".repeat(n - 2));
    for (arguments, want) in [
        ("{}".into(), Ok(())),
        (" {\"a\": [{\"b\": \"[[\"}]}\n".into(), Ok(())),
        (deep(64), Ok(())),
        (long(262_144), Ok(())),
        (deep(65), Err(CallError::TooDeep)),
        (long(262_145), Err(CallError::TooLong)),
        ("[]".into(), Err(CallError::NotAnObject)),
        ("\"{}\"".into(), Err(CallError::NotAnObject)),
        ("{} {}".into(), Err(CallError::NotAnObject)),
        (String::new(), Err(CallError::NotAnObject)),
    ] {
        assert_eq!(check_arguments(&arguments), want, "{arguments:.80}");
    }
}

/// What Qwen3-8B wrote to requests with tools (`qwen3_answers.json`): each answer, whole and cut
/// at every character, gives the calls that a parser written apart, in Python, read in it.
#[test]
fn the_calls_of_a_real_model_are_read() {
    let all: serde_json::Value = serde_json::from_str(include_str!("qwen3_answers.json")).unwrap();
    let (mut answers, mut read) = (0, 0);
    for case in all["cases"].as_array().unwrap() {
        let tools: Vec<String> = serde_json::from_value(case["tools"].clone()).unwrap();
        for answer in case["answers"].as_array().unwrap() {
            let (name, text) = (&case["name"], answer["text"].as_str().unwrap());
            let whole = fed_to(tools.clone(), [text]);
            assert_eq!(fed_to(tools.clone(), characters(text)), whole, "{name}");
            let calls: Vec<_> = whole
                .iter()
                .filter_map(|p| match p {
                    Piece::Call(c) => Some(json!({"name": c.name,
                        "arguments": serde_json::from_str::<serde_json::Value>(&c.arguments).unwrap()})),
                    Piece::Text(_) => None,
                })
                .collect();
            assert_eq!(json!(calls), answer["calls"], "{name}: {text:?}");
            answers += 1;
            read += calls.len();
        }
    }
    assert_eq!(json!([answers, read]), all["answers_and_calls"]);
}
