//! The shipped code of a Rust source: the source without the items that no
//! build that serves compiles, wherever they sit (`without_test_items`).
//! The source sweeps of x0ne-infer's tests read sources through it
//! (`cloud_source_sweep.rs`, `tls_backend_build.rs`): a sweep that cut a
//! file at its first `#[cfg(test)]` lost the shipped code after a test item,
//! most of `cloud_serve.rs` once a test helper sat near its top
//! (2026-12-19).

/// What no shipped build compiles: tests; the tests of a file x0ne-sdk
/// compiles too; and a bench's NRAS pin, whose cfg only x0ne-sdk's build
/// script sets, for its `test-anchor` feature
/// (`the_test_anchor_cfg_is_set_by_the_sdks_test_anchor_feature_alone`).
const NOT_SHIPPED: &[&[u8]] = &[
    b"#[cfg(test)]",
    b"#[cfg(all(test, not(x0ne_sdk)))]",
    b"#[cfg(x0ne_sdk_test_anchor)]",
];

/// `source` minus each item under one of [`NOT_SHIPPED`], attribute
/// included. An item ends at its `;` or `,`, after its outermost `{…}`, or
/// before the `}` closing the block around it; only braces that are code
/// count. Unsure (a `,` in `<…>`, another `#[cfg(all(test, …))]`), it cuts
/// less, never more.
pub fn without_test_items(source: &str) -> String {
    let (b, code) = (source.as_bytes(), code_mask(source));
    let (mut out, mut kept, mut i) = (String::new(), 0, 0);
    while i < b.len() {
        match NOT_SHIPPED
            .iter()
            .find(|a| code[i] && b[i..].starts_with(a))
        {
            Some(attr) => {
                out.push_str(&source[kept..i]);
                i = item_end(b, &code, i + attr.len());
                kept = i;
            }
            None => i += 1,
        }
    }
    out + &source[kept..]
}

fn item_end(b: &[u8], code: &[bool], from: usize) -> usize {
    let mut depth = 0usize; // ( and [
    for i in from..b.len() {
        if !code[i] {
            continue;
        }
        match b[i] {
            b'(' | b'[' => depth += 1,
            b')' | b']' if depth > 0 => depth -= 1,
            b')' | b']' | b'}' if depth == 0 => return i,
            b';' | b',' if depth == 0 => return i + 1,
            b'{' if depth == 0 => {
                let mut braces = 0usize;
                for j in i..b.len() {
                    match (code[j], b[j]) {
                        (true, b'{') => braces += 1,
                        (true, b'}') => {
                            braces -= 1;
                            if braces == 0 {
                                return j + 1;
                            }
                        }
                        _ => {}
                    }
                }
                return b.len();
            }
            _ => {}
        }
    }
    b.len()
}

/// Per byte: true for code, false inside a comment, a string or a char
/// literal. A lifetime (`'a`) is code.
pub fn code_mask(s: &str) -> Vec<bool> {
    let b = s.as_bytes();
    let mut mask = vec![true; b.len()];
    let mut i = 0;
    while i < b.len() {
        let text_end = if b[i..].starts_with(b"//") {
            Some(
                b[i..]
                    .iter()
                    .position(|&c| c == b'\n')
                    .map_or(b.len(), |p| i + p),
            )
        } else if b[i..].starts_with(b"/*") {
            let (mut depth, mut j) = (0usize, i);
            while j < b.len() {
                if b[j..].starts_with(b"/*") {
                    (depth, j) = (depth + 1, j + 2);
                } else if b[j..].starts_with(b"*/") {
                    (depth, j) = (depth - 1, j + 2);
                    if depth == 0 {
                        break;
                    }
                } else {
                    j += 1;
                }
            }
            Some(j.min(b.len()))
        } else if let Some(end) = raw_string_end(b, i) {
            Some(end)
        } else if b[i] == b'"' {
            let mut j = i + 1;
            while j < b.len() && b[j] != b'"' {
                j += if b[j] == b'\\' { 2 } else { 1 };
            }
            Some((j + 1).min(b.len()))
        } else if b[i] == b'\'' && b.get(i + 1) == Some(&b'\\') {
            let j = (i + 3).min(b.len());
            Some(
                b[j..]
                    .iter()
                    .position(|&c| c == b'\'')
                    .map_or(b.len(), |p| j + p + 1),
            )
        } else if b[i] == b'\'' {
            let len = s[i + 1..].chars().next().map_or(0, char::len_utf8);
            (len > 0 && b.get(i + 1 + len) == Some(&b'\'')).then_some(i + 2 + len)
        } else {
            None
        };
        match text_end {
            Some(end) => {
                mask[i..end].fill(false);
                i = end;
            }
            None => i += 1,
        }
    }
    mask
}

/// End of a raw string (`r"…"`, `r#"…"#`, `br…`, `cr…`) starting at `i`.
fn raw_string_end(b: &[u8], i: usize) -> Option<usize> {
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let prefixed = |k: usize| matches!(b[k], b'b' | b'c') && (k == 0 || !ident(b[k - 1]));
    if b[i] != b'r' || (i > 0 && ident(b[i - 1]) && !prefixed(i - 1)) {
        return None;
    }
    let hashes = b[i + 1..].iter().take_while(|&&c| c == b'#').count();
    if b.get(i + 1 + hashes) != Some(&b'"') {
        return None;
    }
    let mut close = vec![b'#'; hashes + 1];
    close[0] = b'"';
    let body = i + 2 + hashes;
    Some(
        b[body..]
            .windows(close.len())
            .position(|w| w == close.as_slice())
            .map_or(b.len(), |p| body + p + close.len()),
    )
}
