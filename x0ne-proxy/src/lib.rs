//! x0ne-proxy: the client's end of the sealed path, an OpenAI-compatible API on the client's
//! machine (README.md). Nothing of the gateway is here: the gateway depends on this crate for
//! what both ends share (`wire`, `boot`), never the reverse (tests/no_gateway_code.rs).

pub mod boot;
pub mod calls;
pub mod deadlines;
pub mod follow;
pub mod live;
pub mod page;
pub mod proxy;
pub mod release;
pub mod say;
pub mod tcb;
pub mod time;
pub mod wire;

/// Lowercase hex.
pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Hex of exactly `N` bytes.
pub fn unhex_n<const N: usize>(s: &str) -> Result<[u8; N], String> {
    let v = unhex(s)?;
    v.try_into()
        .map_err(|v: Vec<u8>| format!("{} bytes, expected {N}", v.len()))
}

/// Hex of any length, even.
pub fn unhex(s: &str) -> Result<Vec<u8>, String> {
    if !s.len().is_multiple_of(2) {
        return Err("odd hex length".into());
    }
    (0..s.len())
        .step_by(2)
        .map(|i| {
            s.get(i..i + 2)
                .and_then(|p| u8::from_str_radix(p, 16).ok())
                .ok_or_else(|| "not hex".to_string())
        })
        .collect()
}

/// Runs `f`, which may block (a file's read, its write and sync), off tokio's worker, whose other
/// tasks go on meanwhile ([`tokio::task::block_in_place`]); in place outside a multi-thread
/// runtime, where `block_in_place` panics.
pub fn off_worker<T>(f: impl FnOnce() -> T) -> T {
    match tokio::runtime::Handle::try_current().map(|h| h.runtime_flavor()) {
        Ok(tokio::runtime::RuntimeFlavor::MultiThread) => tokio::task::block_in_place(f),
        _ => f(),
    }
}

/// `N` bytes of the OS's randomness.
pub fn random_bytes<const N: usize>() -> [u8; N] {
    let mut b = [0u8; N];
    getrandom::fill(&mut b).expect("the OS gives randomness");
    b
}
