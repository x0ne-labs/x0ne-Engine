//! The device arena. Every buffer is planned while the arena is `Building`;
//! `freeze` makes the single allocation; `Frozen` has no allocation method at all.
//!
//! A late allocation does not compile:
//!
//! ```compile_fail
//! use x0ne_core_runtime::arena::{Arena, Class, HostBacking};
//! let mut a = Arena::new();
//! a.alloc("weights", 64, Class::Weights).unwrap();
//! let mut f = a.freeze(HostBacking::allocate).unwrap();
//! f.alloc("late", 64, Class::ClientData).unwrap();
//! ```
//!
//! Nor does reusing the `Building` arena after `freeze`:
//!
//! ```compile_fail
//! use x0ne_core_runtime::arena::{Arena, Class, HostBacking};
//! let mut a = Arena::new();
//! let _f = a.freeze(HostBacking::allocate).unwrap();
//! a.alloc("late", 64, Class::ClientData).unwrap();
//! ```
//!
//! The same code without the offending line compiles and runs:
//!
//! ```
//! use x0ne_core_runtime::arena::{Arena, Class, HostBacking};
//! let mut a = Arena::new();
//! let w = a.alloc("weights", 64, Class::Weights).unwrap();
//! let mut f = a.freeze(HostBacking::allocate).unwrap();
//! f.write(w, 0, &[1, 2, 3]).unwrap();
//! ```

use crate::error::{Error, Result};
use crate::wipe::Wiped;
use std::cell::RefCell;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicU64, Ordering};

/// Offsets are multiples of this. cudaMalloc gives 256-byte alignment; keep it per slice.
pub const ALIGN: u64 = 256;

/// What a region holds. `ClientData` is everything derived from a request:
/// KV cache, activations, logits, scratch, cuBLAS workspace. `scrub` zeroes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    Weights,
    ClientData,
}

/// A planned region. Only valid for the arena that issued it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slice {
    arena: u64,
    offset: u64,
    len: u64,
}

impl Slice {
    pub fn offset(&self) -> u64 {
        self.offset
    }
    pub fn len(&self) -> u64 {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Debug, Clone)]
pub struct Region {
    pub label: String,
    pub class: Class,
    pub offset: u64,
    pub len: u64,
}

/// The memory behind a frozen arena: host memory in tests, device memory in E1.
pub trait Backing: Sized {
    fn len(&self) -> u64;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn write(&mut self, offset: u64, data: &[u8]) -> Result<()>;
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()>;
    fn zero(&mut self, offset: u64, len: u64) -> Result<()>;
}

/// A backing whose bytes have a device address (one contiguous allocation).
pub trait DeviceAddressed: Backing {
    fn base_addr(&self) -> u64;
}

/// Host memory, poisoned with 0xA5 so that bytes never written stand out.
#[derive(Debug)]
pub struct HostBacking(Vec<u8>);

impl HostBacking {
    pub fn allocate(len: u64) -> Result<Self> {
        let len =
            usize::try_from(len).map_err(|_| Error::Arena("size exceeds host usize".into()))?;
        Ok(HostBacking(vec![0xA5; len]))
    }
    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}

fn host_range(total: usize, offset: u64, len: usize) -> Result<std::ops::Range<usize>> {
    let start = usize::try_from(offset).map_err(|_| Error::Arena("offset exceeds usize".into()))?;
    match start.checked_add(len) {
        Some(end) if end <= total => Ok(start..end),
        _ => Err(Error::Arena(format!(
            "range {offset}+{len} outside {total} bytes"
        ))),
    }
}

impl Backing for HostBacking {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }
    fn write(&mut self, offset: u64, data: &[u8]) -> Result<()> {
        let r = host_range(self.0.len(), offset, data.len())?;
        self.0[r].copy_from_slice(data);
        Ok(())
    }
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        let r = host_range(self.0.len(), offset, out.len())?;
        out.copy_from_slice(&self.0[r]);
        Ok(())
    }
    fn zero(&mut self, offset: u64, len: u64) -> Result<()> {
        let len = usize::try_from(len).map_err(|_| Error::Arena("length exceeds usize".into()))?;
        let r = host_range(self.0.len(), offset, len)?;
        self.0[r].fill(0);
        Ok(())
    }
}

pub struct Building {
    id: u64,
    regions: Vec<Region>,
    size: u64,
}

pub struct Frozen<B: Backing> {
    id: u64,
    regions: Vec<Region>,
    /// Released by `drop`, unless `unzeroed`.
    mem: ManuallyDrop<B>,
    /// A zeroing of a client region failed and no whole zeroing has succeeded since: the
    /// backing is kept when the arena is dropped.
    unzeroed: bool,
}

pub struct Arena<S> {
    state: S,
}

/// What a frozen arena held in its `ClientData` regions at the moment it was dropped, as
/// `observe_drops` reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DropRecord {
    /// Labels of the `ClientData` regions, in the order they were planned.
    pub labels: Vec<String>,
    /// Bytes of those regions.
    pub client_bytes: u64,
    /// How many of those bytes were not zero.
    pub nonzero: u64,
    /// The first region that held a non-zero byte, or the read that failed.
    pub first: Option<String>,
}

thread_local! {
    static DROPS: RefCell<Option<Vec<DropRecord>>> = const { RefCell::new(None) };
}

/// Runs `f` and returns, with its result, one record per frozen arena dropped by this thread
/// meanwhile: the `ClientData` bytes read back from the backing just before it is released.
/// For tests: outside a call nothing is read and a drop costs one thread-local check.
#[doc(hidden)]
pub fn observe_drops<T>(f: impl FnOnce() -> T) -> (T, Vec<DropRecord>) {
    /// Puts the thread back as it was before the call, on return and when `f` unwinds: the
    /// thread does not keep observing (and reading device memory at every drop) after a panic,
    /// and an outer observation gets its records back.
    struct Restore(Option<Vec<DropRecord>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let before = self.0.take();
            let _ = DROPS.try_with(|d| {
                if let Ok(mut d) = d.try_borrow_mut() {
                    *d = before;
                }
            });
        }
    }
    let restore = Restore(DROPS.with(|d| d.borrow_mut().replace(Vec::new())));
    let out = f();
    let seen = DROPS.with(|d| d.borrow_mut().take());
    drop(restore);
    (out, seen.unwrap_or_default())
}

/// True while this thread is inside `observe_drops`.
#[doc(hidden)]
pub fn observing() -> bool {
    DROPS.with(|d| d.borrow().is_some())
}

static KEPT: AtomicU64 = AtomicU64::new(0);
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);

/// Allocations this process kept instead of freeing because the last zeroing of their client
/// regions had failed (`Arena::scrub_client_data`), and the client bytes in them. Kept means
/// leaked on purpose: memory that could not be zeroed is never handed back to the allocator,
/// which would give it to the next caller with the client bytes in it. Page-locked host
/// buffers whose stream could not be drained before their zeroing are counted here too.
pub fn kept_allocations() -> (u64, u64) {
    (
        KEPT.load(Ordering::Relaxed),
        KEPT_BYTES.load(Ordering::Relaxed),
    )
}

/// Counts memory kept outside an arena for the same reason (page-locked host buffers).
pub(crate) fn count_kept(bytes: u64) {
    KEPT.fetch_add(1, Ordering::Relaxed);
    KEPT_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

impl<B: Backing> Frozen<B> {
    fn record(&self) -> DropRecord {
        let mut rec = DropRecord {
            labels: Vec::new(),
            client_bytes: 0,
            nonzero: 0,
            first: None,
        };
        // The bytes read back are client data: zeroed before the buffer is freed.
        let mut buf = Wiped::<u8>::zeroed(1 << 20);
        for r in self.regions.iter().filter(|r| r.class == Class::ClientData) {
            rec.labels.push(r.label.clone());
            rec.client_bytes += r.len;
            let mut at = 0u64;
            while at < r.len {
                let n = (r.len - at).min(buf.len() as u64) as usize;
                match self.mem.read(r.offset + at, &mut buf[..n]) {
                    Ok(()) => {
                        let bad = buf[..n].iter().filter(|&&b| b != 0).count() as u64;
                        if bad > 0 && rec.first.is_none() {
                            rec.first = Some(r.label.clone());
                        }
                        rec.nonzero += bad;
                    }
                    Err(e) => {
                        // Unread bytes count as not zero: a failed read proves nothing.
                        rec.nonzero += n as u64;
                        rec.first
                            .get_or_insert_with(|| format!("{}: read failed: {e}", r.label));
                    }
                }
                at += n as u64;
            }
        }
        rec
    }
}

impl<B: Backing> Drop for Frozen<B> {
    fn drop(&mut self) {
        let armed = DROPS.try_with(|d| d.borrow().is_some()).unwrap_or(false);
        if armed {
            let rec = self.record();
            let _ = DROPS.try_with(|d| {
                if let Some(v) = d.borrow_mut().as_mut() {
                    v.push(rec);
                }
            });
        }
        if self.unzeroed {
            // A zeroing that failed is never followed by a free.
            let bytes: u64 = self
                .regions
                .iter()
                .filter(|r| r.class == Class::ClientData)
                .map(|r| r.len)
                .sum();
            count_kept(bytes);
            eprintln!(
                "x0ne-core: an allocation of {} bytes is kept, not freed: the zeroing of its {bytes} client bytes failed",
                self.mem.len()
            );
        } else {
            // SAFETY: dropped once, here, and not used afterwards: this is the end of `drop`.
            unsafe { ManuallyDrop::drop(&mut self.mem) }
        }
    }
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

impl Default for Arena<Building> {
    fn default() -> Self {
        Self::new()
    }
}

impl Arena<Building> {
    pub fn new() -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        Arena {
            state: Building {
                id,
                regions: Vec::new(),
                size: 0,
            },
        }
    }

    pub fn alloc(&mut self, label: &str, len: u64, class: Class) -> Result<Slice> {
        if len == 0 {
            return Err(Error::Arena(format!("{label}: empty region")));
        }
        let s = &mut self.state;
        let offset = s
            .size
            .checked_next_multiple_of(ALIGN)
            .ok_or_else(|| Error::Arena("size overflow".into()))?;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| Error::Arena("size overflow".into()))?;
        s.regions.push(Region {
            label: label.to_owned(),
            class,
            offset,
            len,
        });
        s.size = end;
        Ok(Slice {
            arena: s.id,
            offset,
            len,
        })
    }

    /// An empty builder that counts from the end of this one: what is planned there takes the
    /// offsets it would take here, and this one does not change. Its slices are its own.
    pub(crate) fn after(&self) -> Self {
        let mut next = Self::new();
        next.state.size = self.state.size;
        next
    }

    /// Bytes the single allocation will take.
    pub fn planned_bytes(&self) -> u64 {
        self.state.size
    }

    pub fn regions(&self) -> &[Region] {
        &self.state.regions
    }

    /// Makes the one allocation. Consumes the builder: nothing can be added afterwards.
    pub fn freeze<B: Backing>(
        self,
        allocate: impl FnOnce(u64) -> Result<B>,
    ) -> Result<Arena<Frozen<B>>> {
        let Building { id, regions, size } = self.state;
        let mem = allocate(size.max(1))?;
        if mem.len() < size {
            return Err(Error::Arena(format!(
                "backing gave {} bytes for {size}",
                mem.len()
            )));
        }
        Ok(Arena {
            state: Frozen {
                id,
                regions,
                mem: ManuallyDrop::new(mem),
                unzeroed: false,
            },
        })
    }
}

impl<B: Backing> Arena<Frozen<B>> {
    fn check(&self, s: Slice, at: u64, len: usize) -> Result<u64> {
        if s.arena != self.state.id {
            return Err(Error::Arena("slice from another arena".into()));
        }
        match at.checked_add(len as u64) {
            Some(end) if end <= s.len => Ok(s.offset + at),
            _ => Err(Error::Arena(format!(
                "{len} bytes at {at} exceed a {}-byte slice",
                s.len
            ))),
        }
    }

    /// Refuses a slice this arena did not issue.
    pub(crate) fn check_owned(&self, s: Slice) -> Result<()> {
        self.check(s, 0, 0).map(drop)
    }

    pub fn write(&mut self, s: Slice, at: u64, data: &[u8]) -> Result<()> {
        let off = self.check(s, at, data.len())?;
        self.state.mem.write(off, data)
    }

    pub fn read(&self, s: Slice, at: u64, out: &mut [u8]) -> Result<()> {
        let off = self.check(s, at, out.len())?;
        self.state.mem.read(off, out)
    }

    /// Zeroes every `ClientData` region; returns the bytes zeroed. Weights are untouched.
    ///
    /// A region whose zeroing fails does not stop the others, and the error names the first
    /// one. From then on the arena keeps its allocation when it is dropped (a leak, counted by
    /// `kept_allocations`): memory that could not be zeroed is not freed. A later call that
    /// zeroes every region makes the arena free its allocation again.
    pub fn scrub_client_data(&mut self) -> Result<u64> {
        let Frozen {
            regions,
            mem,
            unzeroed,
            ..
        } = &mut self.state;
        let mut total = 0;
        let mut failed = None;
        for r in regions.iter().filter(|r| r.class == Class::ClientData) {
            match mem.zero(r.offset, r.len) {
                Ok(()) => total += r.len,
                Err(e) => {
                    failed.get_or_insert_with(|| format!("{}: {e}", r.label));
                }
            }
        }
        *unzeroed = failed.is_some();
        match failed {
            None => Ok(total),
            Some(first) => Err(Error::Gpu(format!(
                "zeroing of client region {first}; the allocation is kept, not freed, until a zeroing succeeds"
            ))),
        }
    }

    /// True when the last zeroing failed: dropping the arena now keeps its allocation.
    /// Zeroes the bytes from `first`'s start to `last`'s end, one memset: both slices must be of
    /// this arena, as `read` and `write` require, and every region in that span client data. A
    /// failure is kept as a failed zeroing is ([`Arena::keeps_its_allocation`]).
    pub fn zero_client_span(&mut self, first: Slice, last: Slice) -> Result<()> {
        self.check(first, 0, 0)?;
        self.check(last, 0, 0)?;
        let (from, to) = (first.offset(), last.offset() + last.len());
        let Frozen {
            regions,
            mem,
            unzeroed,
            ..
        } = &mut self.state;
        if to <= from
            || regions
                .iter()
                .any(|r| r.offset < to && r.offset + r.len > from && r.class != Class::ClientData)
        {
            return Err(Error::Arena(format!(
                "bytes {from}..{to}: not a span of client data"
            )));
        }
        mem.zero(from, to - from).inspect_err(|_| *unzeroed = true)
    }

    pub fn keeps_its_allocation(&self) -> bool {
        self.state.unzeroed
    }

    /// Labels of the `ClientData` regions that hold a byte other than zero, in the order they
    /// were planned, every one read back from the backing: the arena's own list, so no region
    /// can be left out. A read that fails is the error (it proves nothing).
    pub fn client_regions_not_zero(&self) -> Result<Vec<String>> {
        // The bytes read back are client data: zeroed before the buffer is freed.
        let mut buf = Wiped::<u8>::zeroed(1 << 20);
        let mut found = Vec::new();
        for r in self
            .state
            .regions
            .iter()
            .filter(|r| r.class == Class::ClientData)
        {
            let mut at = 0u64;
            while at < r.len {
                let n = (r.len - at).min(buf.len() as u64) as usize;
                self.state.mem.read(r.offset + at, &mut buf[..n])?;
                if buf[..n].iter().any(|&b| b != 0) {
                    found.push(r.label.clone());
                    break;
                }
                at += n as u64;
            }
        }
        Ok(found)
    }

    /// Writes `data` at byte `at` of the one `ClientData` region labelled `label`, as a request
    /// would leave it there. Refused: a label that names no client region or several, bytes past
    /// the region. For the tests of the zeroing checks; only with the `fault-hooks` feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn write_client_region(&mut self, label: &str, at: u64, data: &[u8]) -> Result<()> {
        let mut named = self
            .state
            .regions
            .iter()
            .filter(|r| r.class == Class::ClientData && r.label == label);
        let r = match (named.next(), named.next()) {
            (Some(r), None) => r,
            _ => {
                return Err(Error::Arena(format!(
                    "{label}: not the label of one client region"
                )))
            }
        };
        match at.checked_add(data.len() as u64) {
            Some(end) if end <= r.len => {}
            _ => {
                return Err(Error::Arena(format!(
                    "{} bytes at {at} exceed the {}-byte region {label}",
                    data.len(),
                    r.len
                )))
            }
        }
        let offset = r.offset + at;
        self.state.mem.write(offset, data)
    }

    pub fn regions(&self) -> &[Region] {
        &self.state.regions
    }

    pub fn backing(&self) -> &B {
        &self.state.mem
    }
}

impl<B: DeviceAddressed> Arena<Frozen<B>> {
    /// Device address of byte `at` of slice `s`, checked against the slice.
    pub fn addr(&self, s: Slice, at: u64) -> Result<u64> {
        let off = self.check(s, at, 0)?;
        if at >= s.len {
            return Err(Error::Arena(format!(
                "address {at} past a {}-byte slice",
                s.len
            )));
        }
        Ok(self.state.mem.base_addr() + off)
    }

    /// Device address of slice `s`.
    pub fn ptr(&self, s: Slice) -> Result<u64> {
        self.addr(s, 0)
    }

    /// Device address of the `len` bytes at byte `at` of slice `s`, all of them inside it.
    pub fn span(&self, s: Slice, at: u64, len: u64) -> Result<u64> {
        let n = usize::try_from(len).map_err(|_| Error::Arena(format!("span of {len} bytes")))?;
        if n == 0 {
            return Err(Error::Arena("empty span".into()));
        }
        let off = self.check(s, at, n)?;
        Ok(self.state.mem.base_addr() + off)
    }
}
