//! Host copies of client data are zeroed before their memory goes back to the allocator.
//!
//! A plain `fill(0)` on a buffer that is dropped next is a dead store: nothing reads the
//! zeros, so the optimizer may remove them and the allocator gets the client bytes. Here
//! every byte is zeroed by a volatile write, which the compiler must perform as written,
//! and a compiler fence follows the last one, so the writes stay before whatever comes next
//! (the free). This is what `zeroize` does; the registry of this workspace is offline and the
//! few lines are kept here instead of a dependency.
//!
//! What it covers: the heap buffer it is given, its spare capacity included. What it cannot
//! cover: a copy the allocator made earlier (a plain `Vec` that grew; `Wiped` zeroes the old
//! buffer itself when it grows), and values in registers or on the stack.

use std::sync::atomic::{compiler_fence, Ordering};

/// Values that can be zeroed byte by byte: plain data for which all-zero bytes are a value.
///
/// # Safety
///
/// Every byte of the type may be overwritten with 0 and the result is a valid value; the
/// type owns nothing (it is `Copy`).
pub unsafe trait Plain: Copy {}
// SAFETY: integers and IEEE floats: all-zero bytes are 0 or +0.0.
unsafe impl Plain for u8 {}
// SAFETY: as above.
unsafe impl Plain for u32 {}
// SAFETY: as above.
unsafe impl Plain for f32 {}
// SAFETY: as above.
unsafe impl Plain for f64 {}
// SAFETY: a transparent u16 of bfloat16 bits: all-zero bytes are +0.0.
unsafe impl Plain for half::bf16 {}

/// Zeroes `n` bytes at `p`: volatile writes, then a compiler fence.
///
/// # Safety
///
/// `p` is valid for writes of `n` bytes, and all-zero bytes are a valid value of whatever
/// lives there.
unsafe fn wipe_bytes(p: *mut u8, n: usize) {
    // Bytes up to the first 8-byte boundary, then whole words, then the tail.
    let head = p.align_offset(8).min(n);
    let words = (n - head) / 8;
    for i in 0..head {
        // SAFETY: i < head <= n.
        unsafe { p.add(i).write_volatile(0) };
    }
    // SAFETY: head <= n; the address is a multiple of 8 when `words` is not 0.
    let w = unsafe { p.add(head) }.cast::<u64>();
    for i in 0..words {
        // SAFETY: head + 8 * (i + 1) <= n, and `w` is aligned for u64.
        unsafe { w.add(i).write_volatile(0) };
    }
    for i in head + words * 8..n {
        // SAFETY: i < n.
        unsafe { p.add(i).write_volatile(0) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// Zeroes every value of `v` in a way the compiler cannot remove.
pub fn wipe<T: Plain>(v: &mut [T]) {
    // SAFETY: the bytes of a live mutable slice of plain values, for which zero is a value.
    unsafe { wipe_bytes(v.as_mut_ptr().cast(), std::mem::size_of_val(v)) }
}

/// Zeroes the whole allocation of `v`, its spare capacity included (a `truncate` leaves
/// values there). The length is kept: the values read as zero afterwards.
pub fn wipe_vec<T: Plain>(v: &mut Vec<T>) {
    let n = v.capacity() * std::mem::size_of::<T>();
    // SAFETY: a Vec owns `capacity` values at `as_mut_ptr`, writable whether initialized or
    // not; zero is a valid T, so the first `len` stay valid values. With no capacity `n` is 0
    // and nothing is written through the dangling pointer.
    unsafe { wipe_bytes(v.as_mut_ptr().cast(), n) }
}

// Read by the tests of this module and by those of `ops`, hence `pub(crate)`; a crate that
// compiles this file without `ops` leaves nothing unused.
#[cfg(test)]
thread_local! {
    /// Bytes of the allocations the drops of `Wiped` released on this thread.
    pub(crate) static DROPPED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Of the bytes `Wiped` released on this thread (drops, and the buffers `push` left), those
    /// that were not zero: read from the allocation after the zeroing and before the free.
    pub(crate) static LEFT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Test-only observer: reads every byte of the allocation `v` is about to give back and
/// counts the ones that are not zero. It does not rely on the zeroing having been called: a
/// `Wiped` that frees without zeroing shows up here.
#[cfg(test)]
#[allow(clippy::ptr_arg)]
fn observe_release<T: Plain>(v: &Vec<T>) {
    let n = v.capacity() * std::mem::size_of::<T>();
    let p = v.as_ptr().cast::<u8>();
    // SAFETY: the `capacity` values of a live Vec, all written by `wipe_vec` just before.
    let left = (0..n)
        .filter(|&i| unsafe { p.add(i).read_volatile() } != 0)
        .count();
    LEFT.with(|l| l.set(l.get() + left));
}

/// A host buffer of client data that is zeroed when it is dropped, on every path: the error
/// returns and the unwinding of a panic too. It derefs to a slice, not to the `Vec`: the only
/// way it grows is `push`, which zeroes the buffer it leaves. `into_vec` hands the values to
/// the caller, who owns them from there.
pub struct Wiped<T: Plain>(Vec<T>);

impl<T: Plain> Wiped<T> {
    pub fn new(v: Vec<T>) -> Self {
        Wiped(v)
    }

    /// `n` zero values.
    pub fn zeroed(n: usize) -> Self {
        // SAFETY: all-zero bytes are a valid T (`Plain`).
        Wiped(vec![unsafe { std::mem::zeroed() }; n])
    }

    /// An empty buffer with room for `n` values.
    pub fn with_capacity(n: usize) -> Self {
        Wiped(Vec::with_capacity(n))
    }

    /// Appends `v`. A full buffer moves to a larger one and the one it leaves is zeroed
    /// before the allocator gets it back.
    pub fn push(&mut self, v: T) {
        if self.0.len() == self.0.capacity() {
            let mut larger = Vec::with_capacity((self.0.capacity() * 2).max(8));
            larger.extend_from_slice(&self.0);
            wipe_vec(&mut self.0);
            #[cfg(test)]
            observe_release(&self.0);
            self.0 = larger;
        }
        self.0.push(v);
    }

    /// The buffer itself, no longer zeroed on drop: for a result that goes to the caller.
    pub fn into_vec(mut self) -> Vec<T> {
        std::mem::take(&mut self.0)
    }

    /// Shortens the buffer; the values cut off stay in the allocation until the drop (or, after
    /// `into_vec`, are the caller's).
    pub fn truncate(&mut self, len: usize) {
        self.0.truncate(len);
    }
}

impl<T: Plain> std::ops::Deref for Wiped<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T: Plain> std::ops::DerefMut for Wiped<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

impl<T: Plain> Drop for Wiped<T> {
    fn drop(&mut self) {
        wipe_vec(&mut self.0);
        #[cfg(test)]
        {
            observe_release(&self.0);
            DROPPED.with(|d| d.set(d.get() + self.0.capacity() * std::mem::size_of::<T>()));
        }
    }
}

/// A value an entry point was about to return, zeroed in place when the call turns into an
/// error after it was built (`Kernels::scratch`).
pub trait Wipe {
    fn wipe(&mut self);
}

macro_rules! wipe_vecs {
    ($($t:ty),*) => {$(
        impl Wipe for Vec<$t> {
            fn wipe(&mut self) {
                wipe_vec(self)
            }
        }
    )*};
}
wipe_vecs!(half::bf16, f32, u32, u8);

impl Wipe for Vec<Vec<half::bf16>> {
    fn wipe(&mut self) {
        self.iter_mut().for_each(wipe_vec)
    }
}

impl Wipe for Vec<Vec<f32>> {
    fn wipe(&mut self) {
        self.iter_mut().for_each(wipe_vec)
    }
}

/// A buffer that would have been zeroed at its drop anyway, zeroed now.
impl<T: Plain> Wipe for Wiped<T> {
    fn wipe(&mut self) {
        wipe_vec(&mut self.0)
    }
}

impl<T: Plain> Wipe for Vec<Wiped<T>> {
    fn wipe(&mut self) {
        self.iter_mut().for_each(Wipe::wipe)
    }
}

impl Wipe for u32 {
    fn wipe(&mut self) {
        wipe(std::slice::from_mut(self))
    }
}

/// Wall-clock seconds of a timed entry point, which runs on constants: nothing to zero.
impl Wipe for Vec<f64> {
    fn wipe(&mut self) {}
}

/// Seconds, bytes read and split count of a timed entry point: nothing to zero.
impl Wipe for (f64, u64, u32) {
    fn wipe(&mut self) {}
}

impl<A: Wipe, B: Wipe> Wipe for (A, B) {
    fn wipe(&mut self) {
        self.0.wipe();
        self.1.wipe();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;

    /// Every byte is zero afterwards, whatever the alignment and the length, and the bytes
    /// around the range are untouched.
    #[test]
    fn wipe_zeroes_exactly_the_range() {
        for start in 0..17 {
            for len in 0..70 {
                let mut v = [0xA5u8; 96];
                wipe(&mut v[start..start + len]);
                for (i, &b) in v.iter().enumerate() {
                    let inside = (start..start + len).contains(&i);
                    assert_eq!(b, if inside { 0 } else { 0xA5 }, "{start}+{len}: byte {i}");
                }
            }
        }
    }

    #[test]
    fn wipe_zeroes_every_plain_type() {
        let mut a = vec![bf16::from_f32(1.5); 33];
        let mut b = vec![-2.5f32; 33];
        let mut c = vec![0xDEAD_BEEFu32; 33];
        wipe(&mut a);
        wipe(&mut b);
        wipe(&mut c);
        assert!(a.iter().all(|x| x.to_bits() == 0));
        assert!(b.iter().all(|x| x.to_bits() == 0));
        assert!(c.iter().all(|&x| x == 0));
        let mut one = 7u32;
        one.wipe();
        assert_eq!(one, 0);
    }

    /// The spare capacity is zeroed too: the values a `truncate` cut off are still there.
    #[test]
    fn wipe_vec_zeroes_the_spare_capacity() {
        let mut v = vec![0x1234_5678u32; 100];
        v.truncate(10);
        let cap = v.capacity();
        assert!(cap >= 100);
        wipe_vec(&mut v);
        assert_eq!(v.len(), 10);
        // SAFETY: `wipe_vec` wrote the `cap` values of the allocation: all are initialized.
        let all = unsafe { std::slice::from_raw_parts(v.as_ptr(), cap) };
        assert!(all.iter().all(|&x| x == 0));
        let mut empty: Vec<f32> = Vec::new();
        wipe_vec(&mut empty);
    }

    /// A `Wiped` zeroes its whole allocation when it is dropped, on a normal exit, on an
    /// error return and under a panic; `into_vec` hands the values over untouched. The bytes
    /// are read back from each allocation between its zeroing and its free (`LEFT`): a drop
    /// that frees without zeroing fails here, whatever it counts.
    #[test]
    fn wiped_zeroes_on_every_exit() {
        let wiped = || DROPPED.with(|d| d.get());
        let left = || LEFT.with(|l| l.get());
        assert_eq!(left(), 0);
        let at = wiped();
        drop(Wiped::new(vec![1.0f32; 50]));
        assert_eq!(wiped() - at, 200);
        assert_eq!(left(), 0, "bytes left in a dropped buffer");

        let at = wiped();
        let early = || -> Result<(), ()> {
            let _w = Wiped::new(vec![9u8; 64]);
            Err(())
        };
        assert!(early().is_err());
        assert_eq!(wiped() - at, 64);
        assert_eq!(left(), 0, "bytes left after an error return");

        let at = wiped();
        let boom = std::panic::catch_unwind(|| {
            let mut w = Wiped::new(vec![bf16::from_f32(3.0); 40]);
            w.truncate(8);
            assert_eq!(w.len(), 8);
            panic!("with client data alive");
        });
        assert!(boom.is_err());
        assert_eq!(
            wiped() - at,
            80,
            "the 40 values, not the 8 left by truncate"
        );
        assert_eq!(
            left(),
            0,
            "bytes left after a panic, the truncated ones included"
        );

        let at = wiped();
        let mut w = Wiped::<u32>::zeroed(4);
        w[2] = 5;
        let v = w.into_vec();
        assert_eq!(v, [0, 0, 5, 0]);
        assert_eq!(wiped(), at, "a result handed over is not zeroed");

        // Zeroed in place, then at the drop as well: both leave nothing.
        let mut w = Wiped::new(vec![7u8; 16]);
        w.wipe();
        assert!(w.iter().all(|&b| b == 0));
        let mut rows = vec![Wiped::new(vec![2.5f32; 3]), Wiped::new(vec![1.5f32; 2])];
        rows.wipe();
        assert!(rows.iter().all(|r| r.iter().all(|x| x.to_bits() == 0)));
        drop((w, rows));
        assert_eq!(left(), 0);
    }

    /// A push past the capacity moves to a larger buffer and keeps the values; the buffers it
    /// leaves (8 and 16 values here) are read back zero before they are freed; the drop zeroes
    /// the last one, of 32.
    #[test]
    fn wiped_grows_without_leaving_a_copy() {
        let wiped = || DROPPED.with(|d| d.get());
        let left = || LEFT.with(|l| l.get());
        let mut w = Wiped::<u32>::with_capacity(0);
        for i in 0..20 {
            w.push(i + 1);
        }
        assert_eq!(left(), 0, "bytes left in a buffer a push moved out of");
        assert_eq!(w.len(), 20);
        assert!(w.iter().copied().eq(1..21));
        let at = wiped();
        drop(w);
        assert_eq!(wiped() - at, 32 * 4);
        assert_eq!(left(), 0, "bytes left in the last buffer");
        let mut exact = Wiped::<f64>::with_capacity(3);
        let p = exact.as_ptr();
        for x in [1.0, 2.0, 3.0] {
            exact.push(x);
        }
        assert_eq!(exact.as_ptr(), p, "no move while the capacity holds");
    }

    #[test]
    fn results_are_wiped_in_place() {
        let mut r = (vec![3u32; 5], vec![1.0f32; 5]);
        r.wipe();
        assert_eq!(r, (vec![0; 5], vec![0.0; 5]));
        let mut rows = vec![vec![bf16::from_f32(2.0); 4]; 3];
        rows.wipe();
        assert!(rows.iter().flatten().all(|x| x.to_bits() == 0));
    }
}
