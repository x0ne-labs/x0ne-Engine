//! The Engine's buffers of a client's text, wiped.
//!
//! A buffer that holds a prompt, its token ids, a row of logits computed on
//! it or the text generated for it is a [`Zeroizing`](zeroize::Zeroizing)
//! one: zeroed when it is dropped, its spare capacity included (`zeroize`'s
//! `Vec` impl). Growing one goes through [`push_str`](crate::wiped::push_str),
//! [`push`](crate::wiped::push) or [`extend`](crate::wiped::extend), which zero the
//! allocation it leaves before it is freed: `Vec`'s own growth copies the
//! bytes to a new allocation and frees the old one as it was.
//!
//! What this cannot reach: the copies made by code the Engine calls (the
//! tokenizer, the HTTP and TLS stacks, serde, candle's tensors, `rand`'s
//! weighted index), which allocate and free their own buffers.

use zeroize::{Zeroize, Zeroizing};

/// Text that is wiped when dropped and when it grows ([`push_str`]).
pub type Text = Zeroizing<String>;

/// Token ids or a row of logits, wiped when dropped and when it grows
/// ([`push`], [`extend`]).
pub type Buf<T> = Zeroizing<Vec<T>>;

/// The smallest allocation a buffer grows to, in elements.
const MIN_GROWTH: usize = 64;

/// Wiped text holding a copy of `s`, in an allocation of its exact size.
pub fn text(s: &str) -> Text {
    let mut t = Zeroizing::new(String::with_capacity(s.len()));
    t.push_str(s);
    t
}

/// The capacity a buffer of `len` and `capacity` grows to for `more`.
fn grown(len: usize, capacity: usize, more: usize) -> usize {
    let want = len
        .checked_add(more)
        .unwrap_or_else(|| panic!("capacity overflow"));
    want.max(capacity.saturating_mul(2)).max(MIN_GROWTH)
}

/// Appends `piece` to `s`. Past its capacity, `s` moves to an allocation
/// twice as large and the one it leaves is zeroed before it is freed.
pub fn push_str(s: &mut Text, piece: &str) {
    if s.capacity() - s.len() < piece.len() {
        let mut moved = String::with_capacity(grown(s.len(), s.capacity(), piece.len()));
        moved.push_str(s);
        // The old buffer is dropped here: zeroed, then freed.
        *s = Zeroizing::new(moved);
    }
    s.push_str(piece);
}

/// Room for `more` elements in `v`, the allocation it leaves zeroed.
pub fn reserve<T: Zeroize + Copy>(v: &mut Buf<T>, more: usize) {
    if v.capacity() - v.len() < more {
        let mut moved = Vec::with_capacity(grown(v.len(), v.capacity(), more));
        moved.extend_from_slice(v);
        *v = Zeroizing::new(moved);
    }
}

/// Appends `x` to `v`, as [`push_str`] appends text.
pub fn push<T: Zeroize + Copy>(v: &mut Buf<T>, x: T) {
    reserve(v, 1);
    v.push(x);
}

/// Appends `xs` to `v`, as [`push_str`] appends text.
pub fn extend<T: Zeroize + Copy>(v: &mut Buf<T>, xs: &[T]) {
    reserve(v, xs.len());
    v.extend_from_slice(xs);
}

/// `v` emptied and filled with `xs`, in the allocation it has when that is
/// large enough: a row read again at each step reuses one buffer, each row
/// written over the last.
pub fn refill<T: Zeroize + Copy>(v: &mut Buf<T>, xs: &[T]) {
    v.clear();
    extend(v, xs);
}

/// Writes into a wiped buffer, which grows as [`extend`] grows it: for
/// `serde_json::to_writer`, whose output is then the buffer's alone.
pub struct Writer<'a>(pub &'a mut Buf<u8>);

impl std::io::Write for Writer<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        extend(self.0, bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Wiped ids or values holding a copy of `xs`, in an allocation of its exact size.
pub fn buf<T: Zeroize + Copy>(xs: &[T]) -> Buf<T> {
    let mut v = Zeroizing::new(Vec::with_capacity(xs.len()));
    v.extend_from_slice(xs);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growth_keeps_the_contents_and_the_capacity_doubles() {
        let mut t = text("ab");
        assert_eq!(t.capacity(), 2);
        push_str(&mut t, "c");
        assert_eq!(t.as_str(), "abc");
        assert_eq!(t.capacity(), MIN_GROWTH);
        let long = "x".repeat(100);
        push_str(&mut t, &long);
        assert_eq!(t.len(), 103);
        assert_eq!(t.capacity(), 128);
        let mut v: Buf<u32> = Zeroizing::new(Vec::new());
        for i in 0..200 {
            push(&mut v, i);
        }
        assert_eq!(v.as_slice(), (0..200).collect::<Vec<_>>().as_slice());
        extend(&mut v, &[7; 3]);
        assert_eq!(&v[200..], &[7, 7, 7]);
        refill(&mut v, &[1, 2]);
        assert_eq!(v.as_slice(), &[1, 2]);
        assert_eq!(buf(&[4u8, 5]).as_slice(), &[4, 5]);
    }
}
