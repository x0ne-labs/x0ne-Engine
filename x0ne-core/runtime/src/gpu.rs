//! One CUDA device: its primary context, one stream, the embedded cubin for its compute
//! capability, and one cuBLAS handle. Device memory comes only from `allocate`, which
//! `Arena::freeze` calls once; everything after that works inside the frozen arena.
//!
//! The calls that take a device address or a host pointer nothing checks (a launch, a GEMM,
//! a memset, an asynchronous copy, the cuBLAS workspace, the replay of a captured graph) are
//! `unsafe`: safe code cannot make them. Each of these does not compile:
//!
//! ```compile_fail
//! fn f(g: &x0ne_core_runtime::gpu::Gpu) -> x0ne_core_runtime::Result<()> {
//!     x0ne_core_runtime::launch!(g, g.f.advance, (1, 1), 32; 0x1000u64)
//! }
//! ```
//!
//! ```compile_fail
//! use x0ne_core_runtime::gpu::{Gpu, Out};
//! fn f(g: &Gpu) -> x0ne_core_runtime::Result<()> {
//!     g.gemm(0x1000, 4096, 4096, 0x2000, 512, 0x3000, Out::F32)
//! }
//! ```
//!
//! ```compile_fail
//! use x0ne_core_runtime::gpu::{Gpu, Out};
//! fn f(g: &Gpu) -> x0ne_core_runtime::Result<()> {
//!     g.gemm_strided_batched(0x1000, 2048, 768, 1 << 20, 0x2000, 8, 768, 512, 0x3000, 8, 2048, 128, Out::F32)
//! }
//! ```
//!
//! ```compile_fail
//! fn f(g: &x0ne_core_runtime::gpu::Gpu) -> x0ne_core_runtime::Result<()> {
//!     g.memset_u32(0x1000, 0, 1 << 30)
//! }
//! ```
//!
//! ```compile_fail
//! fn f(g: &x0ne_core_runtime::gpu::Gpu) -> x0ne_core_runtime::Result<()> {
//!     let mut word = 0u32;
//!     g.copy_to_host_async((&mut word as *mut u32).cast(), 0x1000, 64)
//! }
//! ```
//!
//! ```compile_fail
//! fn f(g: &x0ne_core_runtime::gpu::Gpu) -> x0ne_core_runtime::Result<()> {
//!     let word = 7u32;
//!     g.copy_to_device_async(0x1000, (&word as *const u32).cast(), 64)
//! }
//! ```
//!
//! ```compile_fail
//! fn f(g: &x0ne_core_runtime::gpu::Gpu) -> x0ne_core_runtime::Result<()> {
//!     g.set_cublas_workspace(0x1000, 32 << 20)
//! }
//! ```
//!
//! ```compile_fail
//! use x0ne_core_runtime::gpu::{Gpu, Graph};
//! fn f(g: &Gpu, graph: &Graph) -> x0ne_core_runtime::Result<()> {
//!     g.launch_graph(graph)
//! }
//! ```
//!
//! The same calls compile inside `unsafe`, where the caller states why the addresses hold:
//!
//! ```no_run
//! use x0ne_core_runtime::gpu::{Gpu, Graph, Out};
//! fn f(g: &Gpu, graph: &Graph) -> x0ne_core_runtime::Result<()> {
//!     let mut word = 0u32;
//!     // SAFETY: none, this only shows that the calls compile in an unsafe block.
//!     unsafe {
//!         x0ne_core_runtime::launch!(g, g.f.advance, (1, 1), 32; 0x1000u64)?;
//!         g.gemm(0x1000, 4096, 4096, 0x2000, 512, 0x3000, Out::F32)?;
//!         g.gemm_strided_batched(0x1000, 2048, 768, 1 << 20, 0x2000, 8, 768, 512, 0x3000, 8, 2048, 128, Out::F32)?;
//!         g.memset_u32(0x1000, 0, 1 << 30)?;
//!         g.copy_to_host_async((&mut word as *mut u32).cast(), 0x1000, 64)?;
//!         g.copy_to_device_async(0x1000, (&word as *const u32).cast(), 64)?;
//!         g.set_cublas_workspace(0x1000, 32 << 20)?;
//!         g.launch_graph(graph)
//!     }
//! }
//! ```

use crate::arena::{Arena, Backing, DeviceAddressed, Frozen, Slice};
use crate::cuda::{
    self, check, check_blas, CUcontext, CUdevice, CUdeviceptr, CUevent, CUfunction, CUgraph,
    CUgraphExec, CUmodule, CUstream,
};
use crate::error::{Error, Result};
use crate::sizes;
use std::ffi::{c_int, c_void, CString};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Context and stream, shared by the `Gpu` and every `DeviceBacking` it allocated.
pub struct Core {
    drv: &'static cuda::Driver,
    dev: CUdevice,
    ctx: CUcontext,
    stream: CUstream,
    tally: Tally,
    /// The page-locked memory every copy between a caller's buffer and the device goes
    /// through (`DeviceBacking::write`, `read`).
    stage: Mutex<Stage>,
}

/// Driver calls made through this context (see `Counts`).
#[derive(Default)]
struct Tally {
    kernel_launches: AtomicU64,
    graph_launches: AtomicU64,
    gemms: AtomicU64,
    htod: AtomicU64,
    dtoh: AtomicU64,
    memsets: AtomicU64,
    syncs: AtomicU64,
    /// Every entry into the driver, counted only with the `fault-hooks` feature: each `bind`,
    /// which every call of a step goes through first, and each `cuCtxSetCurrent` of a drop or a
    /// release, which do not. It sees the calls `Counts` leaves out (event records and waits,
    /// releases), for the tests that look for any call at all.
    #[cfg(feature = "fault-hooks")]
    entries: AtomicU64,
    /// The counters of the fault hooks (`Faults`), which only a build with the `fault-hooks`
    /// feature has: x0ne Core's tests, never a build that serves.
    #[cfg(feature = "fault-hooks")]
    hooks: Hooks,
}

/// Calls still to refuse, per kind (`Faults`).
#[cfg(feature = "fault-hooks")]
#[derive(Default)]
struct Hooks {
    /// Zeroings of device memory.
    zeroings: AtomicU64,
    /// Event records still to let through, then records still to refuse.
    record_skips: AtomicU64,
    records: AtomicU64,
    /// Synchronizations of the stream still to let through, then synchronizations still to refuse.
    sync_skips: AtomicU64,
    syncs: AtomicU64,
    /// Kernel launches, GEMMs and 32-bit memsets, in the order they are queued: as the records.
    launch_skips: AtomicU64,
    launches: AtomicU64,
    /// Copies through the staging memory, each part of one a copy: as the records.
    copy_skips: AtomicU64,
    copies: AtomicU64,
}

/// The kinds of call a fault hook can refuse (`Core::hooked`).
#[derive(Clone, Copy)]
enum Hook {
    Zeroing,
    Record,
    Sync,
    Launch,
    Copy,
}

/// The fault hooks of one Gpu (`Gpu::faults`), for the tests of what follows a failure of the
/// driver: each makes the next calls of one kind fail without reaching the driver. Compiled
/// only with the `fault-hooks` feature, which x0ne Core's tests turn on (the runtime's
/// dev-dependency on itself) and no build that serves does.
#[cfg(feature = "fault-hooks")]
#[doc(hidden)]
pub struct Faults {
    core: Arc<Core>,
}

#[cfg(feature = "fault-hooks")]
impl Faults {
    /// The next `n` zeroings of device memory fail (as `Gpu::fail_zeroings`).
    pub fn zeroings(&self, n: u64) {
        self.core.tally.hooks.zeroings.store(n, Ordering::Relaxed);
    }

    /// After the next `after` event records, the `n` following ones fail: the work queued
    /// before them, a copy to or from the host, has no event behind it.
    pub fn event_records(&self, after: u64, n: u64) {
        let h = &self.core.tally.hooks;
        h.records.store(n, Ordering::Relaxed);
        h.record_skips.store(after, Ordering::Relaxed);
    }

    /// The next `n` synchronizations of the stream (`Gpu::sync`, and those of the arena's
    /// copies and zeroings) fail: the stream is not known drained.
    pub fn syncs(&self, n: u64) {
        self.syncs_after(0, n);
    }

    /// As `syncs`, after the next `after` synchronizations.
    pub fn syncs_after(&self, after: u64, n: u64) {
        let h = &self.core.tally.hooks;
        h.syncs.store(n, Ordering::Relaxed);
        h.sync_skips.store(after, Ordering::Relaxed);
    }

    /// The failures of `syncs` and `syncs_after` still to come.
    pub fn syncs_left(&self) -> u64 {
        self.core.tally.hooks.syncs.load(Ordering::Relaxed)
    }

    /// After the next `after` pieces of work queued on the stream (kernel launches, GEMMs,
    /// 32-bit memsets), the `n` following ones fail.
    pub fn launches(&self, after: u64, n: u64) {
        let h = &self.core.tally.hooks;
        h.launches.store(n, Ordering::Relaxed);
        h.launch_skips.store(after, Ordering::Relaxed);
    }

    /// After the next `after` copies between the host and an arena, the `n` following ones fail.
    pub fn copies(&self, after: u64, n: u64) {
        let h = &self.core.tally.hooks;
        h.copies.store(n, Ordering::Relaxed);
        h.copy_skips.store(after, Ordering::Relaxed);
    }

    /// `Gpu::counts` while the Gpu is borrowed.
    pub fn counts(&self) -> Counts {
        self.core.counts()
    }
}

/// Takes one from `c` if it is not 0: true when it did.
#[cfg(feature = "fault-hooks")]
fn take_one(c: &AtomicU64) -> bool {
    c.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
        .is_ok()
}

/// Bytes of the staging memory (`Stage`): a copy longer than this goes through it in parts.
const STAGE: usize = 8 << 20;

/// The page-locked memory that every copy between a caller's buffer and the device goes
/// through (`DeviceBacking::write`, `read`). The driver is never handed the caller's buffer: a
/// copy whose end is not known (its drain failed) may still run once the call has returned,
/// and the caller may change or free its buffer then. Such a copy runs on this memory, which
/// the context owns: nothing reads, writes, zeroes or frees it until a drain succeeds.
/// Allocated on the first copy; zeroed after each call that used it, and before it is freed
/// with the context (`release_host`).
struct Stage {
    /// STAGE bytes of cuMemHostAlloc, or null before the first copy.
    ptr: *mut u8,
    /// A copy into or out of it may still run: the drain after it failed.
    uncovered: bool,
}

impl Stage {
    /// The end of one copy through this memory: `queued` is the call that queued it. The stream
    /// is drained whether that call failed or not (a failed call may have queued it); if the
    /// drain fails the copy may still run, and the memory stays out of reach until one does.
    fn settle(&mut self, core: &Core, queued: Result<()>) -> Result<()> {
        let drained = core.sync();
        if drained.is_err() {
            self.uncovered = true;
        }
        queued.and(drained)
    }

    /// Zeroes the first `n` bytes, unless a copy may still run on them: they are zeroed then
    /// once a drain succeeds (`Core::stage`, `release_host`).
    fn wipe(&mut self, n: usize) {
        if self.uncovered || self.ptr.is_null() {
            return;
        }
        // SAFETY: n <= STAGE bytes of this live allocation; no copy runs on it (not uncovered:
        // the last copy through it was drained).
        unsafe { std::ptr::write_bytes(self.ptr, 0, n.min(STAGE)) };
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
    }
}

fn bump(c: &AtomicU64) {
    c.fetch_add(1, Ordering::Relaxed);
}

// SAFETY: a CUDA context and stream may be used from any thread once made current;
// `bind` makes the context current before every driver call that needs it.
unsafe impl Send for Core {}
// SAFETY: shared, a Core only reads its handles and bumps atomic counters; every driver call
// goes through `bind` first, and the driver API may be called from several threads.
unsafe impl Sync for Core {}

impl Core {
    /// True when a fault hook (`Faults`) refuses this call. Without the `fault-hooks` feature
    /// there is no hook: never.
    #[cfg(feature = "fault-hooks")]
    fn hooked(&self, kind: Hook) -> bool {
        let h = &self.tally.hooks;
        match kind {
            Hook::Zeroing => take_one(&h.zeroings),
            Hook::Record => !take_one(&h.record_skips) && take_one(&h.records),
            Hook::Sync => !take_one(&h.sync_skips) && take_one(&h.syncs),
            Hook::Launch => !take_one(&h.launch_skips) && take_one(&h.launches),
            Hook::Copy => !take_one(&h.copy_skips) && take_one(&h.copies),
        }
    }

    #[cfg(not(feature = "fault-hooks"))]
    fn hooked(&self, _kind: Hook) -> bool {
        false
    }

    /// The error of a launch or a copy a fault hook refuses, before the driver sees it.
    fn unhooked(&self, kind: Hook, call: &str) -> Result<()> {
        if self.hooked(kind) {
            return Err(Error::Gpu(format!("{call}: refused by a fault hook")));
        }
        Ok(())
    }

    /// The staging memory, locked, once no copy may run on it: if the drain after the last copy
    /// failed, the stream is drained now and the memory zeroed; if that fails too, an error.
    fn settled(&self) -> Result<MutexGuard<'_, Stage>> {
        let mut s = self.stage.lock().unwrap_or_else(|held| {
            // A panic while it was held: a copy through it may not have been drained.
            self.stage.clear_poison();
            let mut s = held.into_inner();
            s.uncovered = !s.ptr.is_null();
            s
        });
        if s.uncovered {
            self.sync().map_err(|e| {
                Error::Gpu(format!(
                    "a copy to or from the device is refused: one that failed may still run, \
                     and the stream could not be drained ({e})"
                ))
            })?;
            s.uncovered = false;
            s.wipe(STAGE);
        }
        Ok(s)
    }

    /// The staging memory once no copy may run on it (`settled`), allocated on first use.
    fn stage(&self) -> Result<MutexGuard<'_, Stage>> {
        let mut s = self.settled()?;
        if s.ptr.is_null() {
            self.bind()?;
            let mut p: *mut c_void = std::ptr::null_mut();
            check(
                // SAFETY: `p` is a live local; the allocation is freed by `Core::drop`.
                unsafe { (self.drv.mem_host_alloc)(&mut p, STAGE, 0) },
                "cuMemHostAlloc",
            )?;
            // SAFETY: STAGE fresh bytes, written before any copy can use them.
            unsafe { std::ptr::write_bytes(p.cast::<u8>(), 0, STAGE) };
            s.ptr = p.cast();
        }
        Ok(s)
    }

    /// True when the staging memory holds only zeros, or was never allocated; false while a
    /// copy may still run on it and the stream does not drain.
    fn stage_is_zero(&self) -> bool {
        let Ok(s) = self.settled() else {
            return false;
        };
        if s.ptr.is_null() {
            return true;
        }
        // SAFETY: STAGE bytes of the live allocation; no copy runs on it (`settled`).
        let bytes = unsafe { std::slice::from_raw_parts(s.ptr, STAGE) };
        bytes.iter().all(|&b| b == 0)
    }

    pub fn bind(&self) -> Result<()> {
        #[cfg(feature = "fault-hooks")]
        bump(&self.tally.entries);
        // SAFETY: the primary context retained in `Gpu::new`, released when the last Core goes.
        check(
            unsafe { (self.drv.ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )
    }

    pub fn sync(&self) -> Result<()> {
        if self.hooked(Hook::Sync) {
            return Err(Error::Gpu(
                "cuStreamSynchronize: refused by Faults::syncs".into(),
            ));
        }
        self.bind()?;
        bump(&self.tally.syncs);
        // SAFETY: the stream of this context, current after `bind`.
        check(
            unsafe { (self.drv.stream_synchronize)(self.stream) },
            "cuStreamSynchronize",
        )
    }

    fn counts(&self) -> Counts {
        let t = &self.tally;
        let g = |c: &AtomicU64| c.load(Ordering::Relaxed);
        Counts {
            kernel_launches: g(&t.kernel_launches),
            graph_launches: g(&t.graph_launches),
            gemms: g(&t.gemms),
            htod: g(&t.htod),
            dtoh: g(&t.dtoh),
            memsets: g(&t.memsets),
            syncs: g(&t.syncs),
        }
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        let stage = match self.stage.get_mut() {
            Ok(s) => s.ptr,
            Err(held) => held.into_inner().ptr,
        };
        if !stage.is_null() {
            // SAFETY: the STAGE bytes allocated by `stage`, as STAGE / 4 words, used by nothing
            // after this: the last reference to the context. Drained, zeroed, then freed; kept
            // if the stream cannot be drained.
            unsafe { release_host(self, stage.cast(), STAGE / 4) };
        }
        // SAFETY: the last reference to this context, so no Gpu, arena, graph, event or host
        // words remain; the stream is drained, destroyed, then the context released.
        // Errors cannot be returned from drop; the context is released either way.
        unsafe {
            (self.drv.ctx_set_current)(self.ctx);
            (self.drv.stream_synchronize)(self.stream);
            (self.drv.stream_destroy)(self.stream);
            (self.drv.primary_ctx_release)(self.dev);
        }
    }
}

/// Device memory behind a frozen arena: one cuMemAlloc, freed on drop.
pub struct DeviceBacking {
    core: Arc<Core>,
    ptr: CUdeviceptr,
    len: u64,
}

impl DeviceAddressed for DeviceBacking {
    fn base_addr(&self) -> u64 {
        self.ptr
    }
}

fn range_ok(total: u64, offset: u64, len: u64) -> Result<()> {
    match offset.checked_add(len) {
        Some(end) if end <= total => Ok(()),
        _ => Err(Error::Arena(format!(
            "device range {offset}+{len} outside {total} bytes"
        ))),
    }
}

impl Backing for DeviceBacking {
    fn len(&self) -> u64 {
        self.len
    }

    /// Through the staging memory (`Stage`), at most STAGE bytes per copy, each drained before
    /// the next: `data` is never handed to the driver, so no copy reads it once this returns,
    /// whatever failed.
    fn write(&mut self, offset: u64, data: &[u8]) -> Result<()> {
        range_ok(self.len, offset, data.len() as u64)?;
        let c = &self.core;
        let mut s = c.stage()?;
        let mut done = 0;
        let mut result = Ok(());
        while done < data.len() && result.is_ok() {
            let n = STAGE.min(data.len() - done);
            // SAFETY: n <= STAGE bytes into the staging memory, on which no copy runs (`stage`,
            // and each copy below is drained before the next).
            unsafe { std::ptr::copy_nonoverlapping(data[done..].as_ptr(), s.ptr, n) };
            let queued = c.bind().and_then(|()| {
                c.unhooked(Hook::Copy, "cuMemcpyHtoDAsync")?;
                bump(&c.tally.htod);
                check(
                    // SAFETY: `range_ok` keeps the device range inside this allocation; the
                    // source is the staging memory, which the context owns and which nothing
                    // uses again until this copy is drained (`Stage::settle`).
                    unsafe {
                        (c.drv.memcpy_htod_async)(
                            self.ptr + offset + done as u64,
                            s.ptr.cast(),
                            n,
                            c.stream,
                        )
                    },
                    "cuMemcpyHtoDAsync",
                )
            });
            result = s.settle(c, queued);
            done += n;
        }
        s.wipe(data.len());
        result
    }

    /// Through the staging memory, as `write`: the driver never writes into `out`, which
    /// receives each part once its copy is drained. On an error `out` holds the parts copied
    /// before it, and is not written again.
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        range_ok(self.len, offset, out.len() as u64)?;
        let c = &self.core;
        let mut s = c.stage()?;
        let mut done = 0;
        let mut result = Ok(());
        while done < out.len() && result.is_ok() {
            let n = STAGE.min(out.len() - done);
            let queued = c.bind().and_then(|()| {
                c.unhooked(Hook::Copy, "cuMemcpyDtoHAsync")?;
                bump(&c.tally.dtoh);
                check(
                    // SAFETY: `range_ok` keeps the device range inside this allocation; the
                    // destination is the staging memory, which the context owns and which
                    // nothing uses again until this copy is drained (`Stage::settle`).
                    unsafe {
                        (c.drv.memcpy_dtoh_async)(
                            s.ptr.cast(),
                            self.ptr + offset + done as u64,
                            n,
                            c.stream,
                        )
                    },
                    "cuMemcpyDtoHAsync",
                )
            });
            result = s.settle(c, queued);
            if result.is_ok() {
                // SAFETY: n bytes of the staging memory, whose copy is drained, into `out`.
                unsafe { std::ptr::copy_nonoverlapping(s.ptr, out[done..].as_mut_ptr(), n) };
            }
            done += n;
        }
        s.wipe(out.len());
        result
    }

    fn zero(&mut self, offset: u64, len: u64) -> Result<()> {
        range_ok(self.len, offset, len)?;
        let c = &self.core;
        if c.hooked(Hook::Zeroing) {
            return Err(Error::Gpu(
                "cuMemsetD8Async: refused by Gpu::fail_zeroings".into(),
            ));
        }
        c.bind()?;
        bump(&c.tally.memsets);
        check(
            // SAFETY: `range_ok` keeps the range inside this allocation.
            unsafe { (c.drv.memset_d8_async)(self.ptr + offset, 0, len as usize, c.stream) },
            "cuMemsetD8Async",
        )?;
        c.sync()
    }
}

impl Drop for DeviceBacking {
    fn drop(&mut self) {
        let c = &self.core;
        #[cfg(feature = "fault-hooks")]
        bump(&c.tally.entries);
        // SAFETY: the stream is drained, so no queued work uses the allocation; freed once,
        // here. The Arc keeps the context alive.
        unsafe {
            (c.drv.ctx_set_current)(c.ctx);
            (c.drv.stream_synchronize)(c.stream);
            (c.drv.mem_free)(self.ptr);
        }
    }
}

/// How the split-K decode attention is launched for one geometry (`Gpu::split_plan`).
#[derive(Clone, Copy)]
pub struct SplitPlan {
    pub kernel: Kernel,
    /// Blocks along x: kv heads when a block serves a GQA group, else q heads.
    pub grid_x: u32,
    /// q heads served by one block (1 for the per-q-head kernel).
    pub group: u32,
    /// The kernel is a grouped one (`x0ne_attention_decode_split_g*`): it takes a counter and
    /// an output and can merge in its last block (option 7).
    pub grouped: bool,
    /// Blocks of the kernel one SM holds at once.
    pub per_sm: u32,
    /// P, blocks along y: the slices of the context.
    pub splits: u32,
}

pub use x0ne_core_kernels::Param;

/// One kernel argument, by the C type of its parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Arg {
    Ptr(u64),
    U32(u32),
    F32(f32),
}

impl Arg {
    pub fn param(&self) -> Param {
        match self {
            Arg::Ptr(_) => Param::Ptr,
            Arg::U32(_) => Param::U32,
            Arg::F32(_) => Param::F32,
        }
    }
}

/// A device address.
impl From<u64> for Arg {
    fn from(v: u64) -> Self {
        Arg::Ptr(v)
    }
}

impl From<u32> for Arg {
    fn from(v: u32) -> Self {
        Arg::U32(v)
    }
}

impl From<f32> for Arg {
    fn from(v: f32) -> Self {
        Arg::F32(v)
    }
}

/// `args` against the declared parameters of kernel `name`: as many, each of the same C type.
pub fn check_args(name: &str, params: &[Param], args: &[Arg]) -> Result<()> {
    if args.len() != params.len() {
        return Err(Error::Gpu(format!(
            "{name}: {} arguments for {} parameters",
            args.len(),
            params.len()
        )));
    }
    match args.iter().zip(params).position(|(a, p)| a.param() != *p) {
        Some(i) => Err(Error::Gpu(format!(
            "{name}: argument {i} is {:?}, the kernel takes {:?}",
            args[i].param(),
            params[i]
        ))),
        None => Ok(()),
    }
}

/// Most parameters a launch passes (the kernels take 12 at most).
const MAX_ARGS: usize = 16;

/// Compares the parameters of `f` in the loaded cubin with `params`: the same count
/// (cuFuncGetParamCount), and each of the size of its declared C type (cuFuncGetParamInfo,
/// which knows sizes, not types).
fn check_cubin_params(
    drv: &cuda::Driver,
    f: CUfunction,
    name: &str,
    params: &[Param],
) -> Result<()> {
    let mut n = 0usize;
    check(
        // SAFETY: `f` is a function of a loaded module; `n` is a live local.
        unsafe { (drv.func_get_param_count)(f, &mut n) },
        &format!("cuFuncGetParamCount {name}"),
    )?;
    if n != params.len() {
        return Err(Error::Gpu(format!(
            "{name}: {n} parameters in the cubin, {} declared",
            params.len()
        )));
    }
    let (mut offset, mut size) = (0usize, 0usize);
    for (i, p) in params.iter().enumerate() {
        check(
            // SAFETY: `f` is a function of a loaded module; both out-pointers are live locals.
            unsafe { (drv.func_get_param_info)(f, i, &mut offset, &mut size) },
            &format!("cuFuncGetParamInfo {name} {i}"),
        )?;
        if size != p.size() {
            return Err(Error::Gpu(format!(
                "{name}: parameter {i} is {size} bytes in the cubin, {} declared ({p:?})",
                p.size()
            )));
        }
    }
    Ok(())
}

/// A kernel of `x0ne_core_kernels::KERNEL_NAMES`, resolved in the loaded cubin, with its
/// declared parameters (checked against the cubin when it was resolved), the id of the `Gpu`
/// whose module holds it (`Gpu::launch` refuses it on any other), its bytes of dynamic shared
/// memory (`x0ne_core_kernels::dynamic_smem_of`) and whether the driver took them as its limit.
#[derive(Clone, Copy)]
pub struct Kernel {
    f: CUfunction,
    name: &'static str,
    params: &'static [Param],
    gpu: u64,
    smem: u32,
    smem_ok: bool,
}

impl Kernel {
    pub fn name(&self) -> &'static str {
        self.name
    }
    pub fn params(&self) -> &'static [Param] {
        self.params
    }
}

pub struct Funcs {
    pub embedding: Kernel,
    pub add_rmsnorm: Kernel,
    pub qk_norm_rope_kv_write: Kernel,
    /// The blind batch's K/V write: each row at its own slot and position, dummy rows in the spare.
    pub qk_norm_rope_kv_write_rows: Kernel,
    /// Ministral 3's K/V write: no q/k norm, YaRN's attention factor, the query scale.
    pub rope_kv_write: Kernel,
    pub attention_decode: Kernel,
    pub attention_decode_split: Kernel,
    /// The split-K kernel with one block per (kv head, slice), for GQA groups of 1, 2, 4, 8.
    pub attention_decode_split_group: [(u32, Kernel); 4],
    pub attention_merge: Kernel,
    /// The blind batch's decode attention (`launch_decode_blind`): one block per (slot, kv head,
    /// slice), over the whole context class, for GQA groups of 1, 2, 4, 8; and its merge.
    pub attention_decode_blind_group: [(u32, Kernel); 4],
    pub attention_merge_blind: Kernel,
    pub attention_prefill: Kernel,
    pub attention_prefill_mma: Kernel,
    /// The blind batch's prefill attention (`launch_prefill_blind`): one chunk, its place read on
    /// the GPU, over every tile of the context class; and, for the tests, the f32 states of the
    /// tensor-core kernel and of the blind one.
    pub attention_prefill_blind_mma: Kernel,
    pub attention_prefill_mma_states: Kernel,
    pub attention_prefill_blind_mma_states: Kernel,
    pub swiglu: Kernel,
    pub argmax: Kernel,
    pub advance: Kernel,
    pub moe_route: Kernel,
    pub moe_gemv_bf16: Kernel,
    pub moe_gemv_f32: Kernel,
    pub moe_combine: Kernel,
    /// The blind batch's own kernels (cuda/batch.cu): the feed of a step's rows, the zeroing of
    /// one K/V region, the copy of a chunk's last real row to the head, the output box.
    pub batch_feed: Kernel,
    pub batch_scrub: Kernel,
    pub batch_last_row: Kernel,
    pub batch_outbox: Kernel,
    pub moe_combine_dense: Kernel,
    /// The session batch's kernels (cuda/session.cu): the feed of a step's rows, the K/V write
    /// into pages, the decode attention of every row over its own pages (GQA groups of 1, 2, 4,
    /// 5, 8), the prefill attention of one chunk, the chunk's last row, the words of a step.
    pub session_feed: Kernel,
    pub session_kv_write: Kernel,
    pub session_decode_group: [(u32, Kernel); 5],
    pub session_prefill: Kernel,
    pub session_last_row: Kernel,
    pub session_out: Kernel,
    /// gpt-oss (cuda/gpt_oss.cu): head_dim 64 attention with sinks and window, MXFP4 expert
    /// products, the clamped SwiGLU, bias additions.
    pub go_attention_decode: Kernel,
    pub go_attention_prefill: Kernel,
    pub mxfp4_dequant: Kernel,
    pub moe_gemv_mxfp4_bf16: Kernel,
    pub moe_gemv_mxfp4_f32: Kernel,
    pub gemm_mxfp4: Kernel,
    /// The MXFP4 expert products on tensor cores, every token count in one order.
    pub moe_mma_mxfp4: Kernel,
    pub swiglu_clamped: Kernel,
    pub bias_add_bf16: Kernel,
    pub bias_add_f32: Kernel,
    pub go_rope_kv_write: Kernel,
    pub go_attention_split: Kernel,
    pub go_attention_merge: Kernel,
    pub go_ring_kv_write: Kernel,
    pub go_ring_decode: Kernel,
    pub go_ring_prefill: Kernel,
    /// Mistral Large 3 (cuda/mla.cu): the MLA decode attention in its absorbed form.
    pub mla_absorb_q: Kernel,
    pub mla_decode_split: Kernel,
    pub mla_merge_v: Kernel,
    /// The build path's probe (`out[i] = i`) and the copy kernel of the bandwidth measure: no
    /// engine launches them.
    pub probe_iota: Kernel,
    pub copy_u4: Kernel,
    /// Mistral Large 3 (cuda/nvfp4.cu): NVFP4 W4A16 dequantization, GEMV and GEMM.
    pub nvfp4_dequant: Kernel,
    pub nvfp4_gemv_f32: Kernel,
    pub nvfp4_gemv_bf16: Kernel,
    pub nvfp4_gemm_f32: Kernel,
    pub nvfp4_gemm_bf16: Kernel,
    /// Mistral Large 3 (cuda/mla_prefill.cu): the MLA prefill attention, the decode's arithmetic
    /// for groups of rows.
    pub mla_prefill_absorb_q: Kernel,
    pub mla_prefill_split: Kernel,
    pub mla_prefill_merge_v: Kernel,
    /// Mistral Large 3 (cuda/mla_mma.cu): the MLA decode attention on tensor cores, in the order
    /// the prefill takes.
    pub mla_mma_absorb_q: Kernel,
    pub mla_mma_split: Kernel,
    pub mla_mma_merge_v: Kernel,
    /// The split kernel of the MLA prefill on tensor cores, in the decode's order.
    pub mla_mma_prefill_split: Kernel,
}

/// A captured launch sequence, instantiated once, replayed with `Gpu::launch_graph`.
pub struct Graph {
    core: Arc<Core>,
    graph: CUgraph,
    exec: CUgraphExec,
    nodes: usize,
}

// SAFETY: see `Core`; graph, event and host handles are used under `bind`, one thread at a time.
unsafe impl Send for Graph {}
// SAFETY: as for Graph: an event handle, used under `bind`; Event is not Sync.
unsafe impl Send for Event {}
// SAFETY: as for Graph: page-locked words and their events, used under `bind`; not Sync.
unsafe impl Send for HostWords {}

impl Graph {
    /// Nodes of the captured graph (kernels, memsets; cuBLAS may add more than one per GEMM).
    pub fn nodes(&self) -> usize {
        self.nodes
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        let c = &self.core;
        #[cfg(feature = "fault-hooks")]
        bump(&c.tally.entries);
        // SAFETY: the stream is drained, so no replay is queued; destroyed once, here.
        unsafe {
            (c.drv.ctx_set_current)(c.ctx);
            (c.drv.stream_synchronize)(c.stream);
            (c.drv.graph_exec_destroy)(self.exec);
            (c.drv.graph_destroy)(self.graph);
        }
    }
}

/// A stream event: recorded after work on the stream, waited for on the host.
pub struct Event {
    core: Arc<Core>,
    ev: CUevent,
}

impl Event {
    pub fn record(&self) -> Result<()> {
        let c = &self.core;
        if c.hooked(Hook::Record) {
            return Err(Error::Gpu(
                "cuEventRecord: refused by Faults::event_records".into(),
            ));
        }
        c.bind()?;
        // SAFETY: an event and the stream of this context, current after `bind`.
        check(
            unsafe { (c.drv.event_record)(self.ev, c.stream) },
            "cuEventRecord",
        )
    }
    /// Milliseconds from this event to `later`, two timed events (`Gpu::timing_event`) of
    /// this context whose work is done (`step-timing` only).
    #[cfg(feature = "step-timing")]
    pub fn elapsed_ms(&self, later: &Event) -> Result<f32> {
        let t = cuda::timing()?;
        let c = &self.core;
        c.bind()?;
        let mut ms = 0f32;
        check(
            // SAFETY: two events of this context and a live local; the call reads their timestamps.
            unsafe { (t.event_elapsed)(&mut ms, self.ev, later.ev) },
            "cuEventElapsedTime",
        )?;
        Ok(ms)
    }

    /// Blocks until the recorded work is done. Not counted as a stream synchronization.
    pub fn wait(&self) -> Result<()> {
        let c = &self.core;
        c.bind()?;
        // SAFETY: an event of this context; the wait touches no Rust memory.
        check(
            unsafe { (c.drv.event_synchronize)(self.ev) },
            "cuEventSynchronize",
        )
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        #[cfg(feature = "fault-hooks")]
        bump(&self.core.tally.entries);
        // SAFETY: destroyed once, here; the driver releases a recorded event once it completes.
        unsafe {
            (self.core.drv.ctx_set_current)(self.core.ctx);
            (self.core.drv.event_destroy)(self.ev);
        }
    }
}

/// Page-locked host words, the landing zone of asynchronous 4-byte copies (one per token),
/// each with the event recorded behind the last copy into it.
///
/// A copy into a word is `fetch`: 4 bytes, from a range of a frozen arena that `Arena::span`
/// checks. A word is read with `take`, which first waits for the event of the last copy into it;
/// no read skips that wait, so this does not compile:
///
/// ```compile_fail
/// fn read(w: &x0ne_core_runtime::gpu::HostWords) -> x0ne_core_runtime::Result<u32> {
///     w.get(0)
/// }
/// ```
///
/// ```no_run
/// fn read(w: &x0ne_core_runtime::gpu::HostWords) -> x0ne_core_runtime::Result<u32> {
///     w.take(0)
/// }
/// ```
///
/// A copy whose event could not be recorded is covered by the stream instead: the call that
/// failed drains it, and while no drain has succeeded every read, write and copy of the words
/// is refused (`Uncovered`).
pub struct HostWords {
    core: Arc<Core>,
    ptr: *mut u32,
    len: usize,
    /// Event `i` is recorded behind each copy into word `i`.
    events: Vec<Event>,
    uncovered: Uncovered,
}

impl HostWords {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn word(&self, i: usize) -> Result<*mut u32> {
        if i >= self.len {
            return Err(Error::Arena(format!("host word {i} outside {}", self.len)));
        }
        // SAFETY: i < len: inside the allocation of len words.
        Ok(unsafe { self.ptr.add(i) })
    }

    /// Copies the 4 bytes at byte `at` of slice `src` of `arena` into word `i`, on the stream,
    /// and records the word's event behind the copy. Counted as one device-to-host copy.
    pub fn fetch(
        &self,
        arena: &Arena<Frozen<DeviceBacking>>,
        src: Slice,
        at: u64,
        i: usize,
    ) -> Result<()> {
        let dst = self.word(i)?;
        if !Arc::ptr_eq(&arena.backing().core, &self.core) {
            return Err(Error::Gpu("host words and arena of two contexts".into()));
        }
        let src = arena.span(src, at, 4)?;
        self.uncovered.check(&self.core)?;
        let c = &self.core;
        c.bind()?;
        bump(&c.tally.dtoh);
        let queued = check(
            // SAFETY: `dst` is one page-locked word of this allocation, freed only after a stream
            // synchronization (drop); `src..src + 4` lies in a slice of a frozen arena of this
            // context. The word is read only by `take`, after the event recorded below, or after
            // a drain of the stream if that record fails.
            unsafe { (c.drv.memcpy_dtoh_async)(dst.cast(), src, 4, c.stream) },
            "cuMemcpyDtoHAsync",
        )
        .and_then(|()| self.events[i].record());
        self.uncovered.after(c, queued)
    }

    /// Word `i` once the last copy into it is done: waits for the word's event, then reads it.
    pub fn take(&self, i: usize) -> Result<u32> {
        let w = self.word(i)?;
        self.uncovered.check(&self.core)?;
        self.events[i].wait()?;
        // SAFETY: a word of this live page-locked allocation, aligned; the copies into it are
        // done (event waited). Volatile: the device wrote it outside the compiler's view.
        Ok(unsafe { std::ptr::read_volatile(w) })
    }

    /// Writes word `i` once the last copy into or from it is done (waits for the word's event).
    pub fn set(&self, i: usize, v: u32) -> Result<()> {
        let w = self.word(i)?;
        self.uncovered.check(&self.core)?;
        self.events[i].wait()?;
        // SAFETY: a word of this live page-locked allocation, aligned; no copy into or from it
        // is in flight (event waited). Volatile: a later copy reads it outside the compiler's view.
        unsafe { std::ptr::write_volatile(w, v) };
        Ok(())
    }

    /// Copies word `i` to the 4 bytes at byte `at` of slice `dst` of `arena`, on the stream,
    /// and records the word's event behind the copy. Counted as one host-to-device copy.
    pub fn send(
        &self,
        i: usize,
        arena: &Arena<Frozen<DeviceBacking>>,
        dst: Slice,
        at: u64,
    ) -> Result<()> {
        let src = self.word(i)?;
        if !Arc::ptr_eq(&arena.backing().core, &self.core) {
            return Err(Error::Gpu("host words and arena of two contexts".into()));
        }
        let dst = arena.span(dst, at, 4)?;
        self.uncovered.check(&self.core)?;
        let c = &self.core;
        c.bind()?;
        bump(&c.tally.htod);
        let queued = check(
            // SAFETY: `src` is one page-locked word of this allocation, freed only after a stream
            // synchronization (drop), written only by `set` after the event recorded below, or
            // after a drain of the stream if that record fails; `dst..dst + 4` lies in a slice
            // of a frozen arena of this context.
            unsafe { (c.drv.memcpy_htod_async)(dst, src.cast(), 4, c.stream) },
            "cuMemcpyHtoDAsync",
        )
        .and_then(|()| self.events[i].record());
        self.uncovered.after(c, queued)
    }

    /// Zeroes every word, each once its copies are done; refused while a copy without its
    /// event may run.
    pub fn zero(&self) -> Result<()> {
        (0..self.len).try_for_each(|i| self.set(i, 0))
    }

    /// True when every word reads back as 0 once its copies are done; false if a wait fails or
    /// a copy without its event may run.
    pub fn is_zero(&self) -> bool {
        (0..self.len).all(|i| self.take(i).is_ok_and(|v| v == 0))
    }
}

impl Drop for HostWords {
    fn drop(&mut self) {
        // SAFETY: the allocation of `host_words`, max(len, 1) words, not used after this.
        unsafe { release_host(&self.core, self.ptr, self.len.max(1)) }
    }
}

/// Whether a copy to or from a page-locked buffer may run with no event behind it: queued, and
/// then the record of its event failed. Such a copy is known done only once the whole stream
/// is drained; until then nothing reads, writes or copies the buffer.
struct Uncovered(AtomicBool);

impl Uncovered {
    fn new() -> Self {
        Uncovered(AtomicBool::new(false))
    }

    /// Ok when every copy of the buffer is covered by its event, or the stream drains now.
    fn check(&self, core: &Core) -> Result<()> {
        if self.0.load(Ordering::Acquire) {
            core.sync().map_err(|e| {
                Error::Gpu(format!(
                    "a host buffer is refused: a copy whose event failed may still run, and the \
                     stream could not be drained ({e})"
                ))
            })?;
            self.0.store(false, Ordering::Release);
        }
        Ok(())
    }

    /// The end of a copy call: `queued` is the copy and the record of its event. On a failure
    /// the copy may be queued with no event behind it: the stream is drained, and if that
    /// fails the buffer stays out of reach. The call's error is returned either way.
    fn after(&self, core: &Core, queued: Result<()>) -> Result<()> {
        if queued.is_err() {
            self.0.store(true, Ordering::Release);
            if core.sync().is_ok() {
                self.0.store(false, Ordering::Release);
            }
        }
        queued
    }
}

/// The end of page-locked host memory that received client data (`HostWords`, `HostFloats`,
/// the staging memory of `Stage`): the stream is drained, the words are zeroed, then the memory
/// is freed. `zero` on these buffers can fail (it waits for an event), so the free does not
/// rely on it. If the stream
/// cannot be drained a copy may still be writing into the words: they are kept, not freed,
/// and counted by `arena::kept_allocations`.
///
/// # Safety
///
/// `ptr` is a live cuMemHostAlloc allocation of `words` 4-byte words made under `core`'s
/// context, and nothing uses it after this call.
unsafe fn release_host(core: &Core, ptr: *mut u32, words: usize) {
    #[cfg(feature = "fault-hooks")]
    bump(&core.tally.entries);
    // SAFETY: the context and the stream live as long as `core`.
    let drained = unsafe {
        (core.drv.ctx_set_current)(core.ctx);
        (core.drv.stream_synchronize)(core.stream)
    } == 0;
    if !drained {
        crate::arena::count_kept(words as u64 * 4);
        eprintln!(
            "x0ne-core: {} page-locked host bytes are kept, not freed: the stream could not be drained to zero them",
            words * 4
        );
        return;
    }
    for i in 0..words {
        // SAFETY: word i of the allocation; no copy is in flight (stream drained). Volatile:
        // nothing reads the zeros before the free, and they must be written all the same.
        unsafe { ptr.add(i).write_volatile(0) };
    }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
    // SAFETY: freed once, here.
    unsafe { (core.drv.mem_free_host)(ptr.cast()) };
}

/// Page-locked host f32 values, the landing zone of one logits row per decode step, with the
/// event recorded behind the last copy into them.
///
/// A copy is `fetch`, from a range of a frozen arena that `Arena::span` checks; it takes
/// `&mut self`, so no slice of the values is borrowed while it runs. The values are read with
/// `values`, which first waits for the event; there is no read that skips the wait:
///
/// ```compile_fail
/// fn read(h: &x0ne_core_runtime::gpu::HostFloats) -> &[f32] {
///     h.as_slice()
/// }
/// ```
///
/// ```no_run
/// fn read(h: &x0ne_core_runtime::gpu::HostFloats) -> x0ne_core_runtime::Result<&[f32]> {
///     h.values()
/// }
/// ```
///
/// A copy whose event could not be recorded is covered by the stream instead, as for
/// `HostWords`: until a drain has succeeded, `values`, `zero` and `fetch` are refused.
pub struct HostFloats {
    core: Arc<Core>,
    ptr: *mut f32,
    len: usize,
    /// Recorded behind each copy into the values.
    event: Event,
    uncovered: Uncovered,
    /// True when no copy into the values was queued since the last wait for their event (or
    /// since the allocation): `waited` reads them then with no driver call.
    waited: std::cell::Cell<bool>,
}

// SAFETY: as for Graph: page-locked values and their event, used under `bind`; not Sync.
unsafe impl Send for HostFloats {}

impl HostFloats {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Copies `n` f32 values from byte `at` of slice `src` of `arena` into the first `n` values,
    /// on the stream, and records the event behind the copy. Counted as one device-to-host copy.
    pub fn fetch(
        &mut self,
        arena: &Arena<Frozen<DeviceBacking>>,
        src: Slice,
        at: u64,
        n: usize,
    ) -> Result<()> {
        if n > self.len {
            return Err(Error::Arena(format!(
                "{n} values into {} host floats",
                self.len
            )));
        }
        if !Arc::ptr_eq(&arena.backing().core, &self.core) {
            return Err(Error::Gpu("host floats and arena of two contexts".into()));
        }
        let src = arena.span(src, at, n as u64 * 4)?;
        self.uncovered.check(&self.core)?;
        let c = &self.core;
        c.bind()?;
        self.waited.set(false);
        bump(&c.tally.dtoh);
        let queued = check(
            // SAFETY: the first `n` values of this page-locked allocation, freed only after a
            // stream synchronization (drop); `&mut self`: no slice of them is borrowed, and
            // `values` waits for the event recorded below, or for a drain of the stream if that
            // record fails. The source is a checked arena span.
            unsafe { (c.drv.memcpy_dtoh_async)(self.ptr.cast(), src, n * 4, c.stream) },
            "cuMemcpyDtoHAsync",
        )
        .and_then(|()| self.event.record());
        self.uncovered.after(c, queued)
    }

    /// The values once the last copy into them is done: waits for the event first; refused
    /// while a copy without its event may run.
    pub fn values(&self) -> Result<&[f32]> {
        self.uncovered.check(&self.core)?;
        self.event.wait()?;
        self.waited.set(true);
        // SAFETY: len values of this live page-locked allocation, initialized (zeroed at
        // allocation); the last copy is done and the next one (`fetch`) needs `&mut self`.
        Ok(unsafe { std::slice::from_raw_parts(self.ptr, self.len) })
    }

    /// The values if the last copy into them was already waited for (`values`, `zero`), with
    /// no driver call; `None` if a copy was queued since.
    pub fn waited(&self) -> Option<&[f32]> {
        // SAFETY: as in `values`: `waited` is set only once the event of the last copy was
        // waited for, and cleared before a copy is queued (`fetch`, which needs `&mut self`).
        self.waited
            .get()
            .then(|| unsafe { std::slice::from_raw_parts(self.ptr, self.len) })
    }

    /// Zeroes every value once the last copy is done; refused while a copy without its event
    /// may run.
    pub fn zero(&mut self) -> Result<()> {
        self.uncovered.check(&self.core)?;
        self.event.wait()?;
        self.waited.set(true);
        // SAFETY: len values of this live allocation; no copy is in flight (event waited) and
        // `&mut self` excludes any borrowed slice.
        unsafe { std::ptr::write_bytes(self.ptr, 0, self.len) };
        Ok(())
    }

    /// True when every value reads back as +0.0 bits; false if the wait fails or a copy
    /// without its event may run.
    pub fn is_zero(&self) -> bool {
        self.values()
            .is_ok_and(|v| v.iter().all(|x| x.to_bits() == 0))
    }
}

impl Drop for HostFloats {
    fn drop(&mut self) {
        // SAFETY: the allocation of `host_floats`, max(len, 1) values of 4 bytes, aligned for
        // u32 as for f32, not used after this.
        unsafe { release_host(&self.core, self.ptr.cast(), self.len.max(1)) }
    }
}

/// Driver calls made through this module since the context was opened. Host-side counts
/// of this code's own calls: what the E2 gate "one launch and one 4-byte copy per token"
/// is measured on inside the tests (nsys is the external witness).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Counts {
    pub kernel_launches: u64,
    pub graph_launches: u64,
    pub gemms: u64,
    pub htod: u64,
    pub dtoh: u64,
    pub memsets: u64,
    pub syncs: u64,
}

/// Output element type of a GEMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Out {
    Bf16,
    F32,
}

pub struct Gpu {
    /// Unique in the process, never reused: a Kernel carries it.
    id: u64,
    core: Arc<Core>,
    module: CUmodule,
    blas: cuda::CublasHandle,
    pub f: Funcs,
    /// Compute capability (major, minor) and the cubin chosen for it.
    pub cc: (u32, u32),
    pub arch: &'static str,
    pub sms: u32,
    pub name: String,
    pub driver_version: i32,
    pub cublas_version: i32,
}

// SAFETY: see `Core`; the module and cuBLAS handle are used under `bind`, one thread at a time
// (Engine and Kernels take `&mut self` or are not shared across threads).
unsafe impl Send for Gpu {}
// SAFETY: a CUfunction is an immutable handle into the module `Gpu` owns, launched under `bind`.
unsafe impl Send for Kernel {}

/// Ids of `Gpu::new`, from 1.
static NEXT_GPU: AtomicU64 = AtomicU64::new(1);

/// Function `name` of a loaded module.
fn function(drv: &cuda::Driver, module: CUmodule, name: &str) -> Result<CUfunction> {
    let c = CString::new(name).map_err(|_| Error::Gpu(format!("kernel name {name:?}")))?;
    let mut f: CUfunction = std::ptr::null_mut();
    check(
        // SAFETY: `module` is loaded, `c` is a C string and `f` a live local.
        unsafe { (drv.module_get_function)(&mut f, module, c.as_ptr()) },
        name,
    )?;
    Ok(f)
}

fn attr(drv: &cuda::Driver, a: c_int, dev: CUdevice) -> Result<i32> {
    let mut v = 0;
    check(
        // SAFETY: `v` is a live local; `dev` comes from cuDeviceGet.
        unsafe { (drv.device_attribute)(&mut v, a, dev) },
        "cuDeviceGetAttribute",
    )?;
    Ok(v)
}

impl Gpu {
    /// GPU 0, refused when the embedded cubins hold no SASS for its compute capability.
    pub fn new() -> Result<Gpu> {
        let drv = cuda::driver()?;
        // SAFETY: flags 0, the only value documented; no Rust memory involved.
        check(unsafe { (drv.init)(0) }, "cuInit")?;
        let mut dev: CUdevice = 0;
        // SAFETY: `dev` is a live local.
        check(unsafe { (drv.device_get)(&mut dev, 0) }, "cuDeviceGet")?;
        let major = attr(drv, cuda::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev)? as u32;
        let minor = attr(drv, cuda::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev)? as u32;
        let sms = attr(drv, cuda::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev)? as u32;
        let cubin = x0ne_core_kernels::cubin_for(major, minor).ok_or_else(|| {
            Error::Gpu(format!("no cubin for compute capability {major}.{minor}"))
        })?;
        let mut name_buf = [0u8; 256];
        check(
            // SAFETY: the driver writes at most 256 bytes, the length of `name_buf`.
            unsafe { (drv.device_name)(name_buf.as_mut_ptr().cast(), 256, dev) },
            "cuDeviceGetName",
        )?;
        let name = String::from_utf8_lossy(
            &name_buf[..name_buf.iter().position(|&b| b == 0).unwrap_or(0)],
        )
        .into_owned();
        let mut driver_version = 0;
        check(
            // SAFETY: `driver_version` is a live local.
            unsafe { (drv.driver_version)(&mut driver_version) },
            "cuDriverGetVersion",
        )?;

        let mut ctx: CUcontext = std::ptr::null_mut();
        check(
            // SAFETY: `ctx` is a live local; `dev` comes from cuDeviceGet.
            unsafe { (drv.primary_ctx_retain)(&mut ctx, dev) },
            "cuDevicePrimaryCtxRetain",
        )?;
        // SAFETY: the context retained just above.
        check(unsafe { (drv.ctx_set_current)(ctx) }, "cuCtxSetCurrent")?;
        let mut stream: CUstream = std::ptr::null_mut();
        if let Err(e) = check(
            // SAFETY: `stream` is a live local; the context is current.
            unsafe { (drv.stream_create)(&mut stream, cuda::CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate",
        ) {
            // SAFETY: gives back the retain made above, which nothing uses yet.
            unsafe { (drv.primary_ctx_release)(dev) };
            return Err(e);
        }
        let core = Arc::new(Core {
            drv,
            dev,
            ctx,
            stream,
            tally: Tally::default(),
            stage: Mutex::new(Stage {
                ptr: std::ptr::null_mut(),
                uncovered: false,
            }),
        });

        let mut module: CUmodule = std::ptr::null_mut();
        check(
            // SAFETY: `cubin.bytes` is an embedded cubin, read during the call; `module` is
            // a live local.
            unsafe { (drv.module_load_data)(&mut module, cubin.bytes.as_ptr().cast()) },
            "cuModuleLoadData",
        )?;
        let id = NEXT_GPU.fetch_add(1, Ordering::Relaxed);
        let get = |name: &'static str| -> Result<Kernel> {
            let params = x0ne_core_kernels::params_of(name)
                .ok_or_else(|| Error::Gpu(format!("{name}: no declared parameters")))?;
            let f = function(drv, module, name)?;
            check_cubin_params(drv, f, name, params)?;
            let smem = x0ne_core_kernels::dynamic_smem_of(name);
            // A device that refuses the bytes refuses this kernel's launches only (`launch`).
            let smem_ok = smem == 0
                || c_int::try_from(smem).is_ok_and(|b| {
                    // SAFETY: `f` is a function of the loaded module; an attribute and a value.
                    let r = unsafe {
                        (drv.func_set_attribute)(
                            f,
                            cuda::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            b,
                        )
                    };
                    r == 0 // CUDA_SUCCESS
                });
            Ok(Kernel {
                f,
                name,
                params,
                gpu: id,
                smem,
                smem_ok,
            })
        };
        let f = Funcs {
            embedding: get("x0ne_embedding_bf16")?,
            add_rmsnorm: get("x0ne_add_rmsnorm_bf16")?,
            qk_norm_rope_kv_write: get("x0ne_qk_norm_rope_kv_write_bf16")?,
            qk_norm_rope_kv_write_rows: get("x0ne_qk_norm_rope_kv_write_rows_bf16")?,
            rope_kv_write: get("x0ne_rope_kv_write_bf16")?,
            attention_decode: get("x0ne_attention_decode_bf16")?,
            attention_decode_split: get("x0ne_attention_decode_split_bf16")?,
            attention_decode_split_group: [
                (1, get("x0ne_attention_decode_split_g1_bf16")?),
                (2, get("x0ne_attention_decode_split_g2_bf16")?),
                (4, get("x0ne_attention_decode_split_g4_bf16")?),
                (8, get("x0ne_attention_decode_split_g8_bf16")?),
            ],
            attention_merge: get("x0ne_attention_merge_bf16")?,
            attention_decode_blind_group: [
                (1, get("x0ne_attention_decode_blind_g1_bf16")?),
                (2, get("x0ne_attention_decode_blind_g2_bf16")?),
                (4, get("x0ne_attention_decode_blind_g4_bf16")?),
                (8, get("x0ne_attention_decode_blind_g8_bf16")?),
            ],
            attention_merge_blind: get("x0ne_attention_merge_blind_bf16")?,
            attention_prefill: get("x0ne_attention_prefill_bf16")?,
            attention_prefill_mma: get("x0ne_attention_prefill_mma_bf16")?,
            attention_prefill_blind_mma: get("x0ne_attention_prefill_blind_mma_bf16")?,
            attention_prefill_mma_states: get("x0ne_attention_prefill_mma_states_f32")?,
            attention_prefill_blind_mma_states: get("x0ne_attention_prefill_blind_mma_states_f32")?,
            swiglu: get("x0ne_swiglu_bf16")?,
            argmax: get("x0ne_argmax_f32")?,
            advance: get("x0ne_advance_u32")?,
            moe_route: get("x0ne_moe_route_f32")?,
            moe_gemv_bf16: get("x0ne_moe_gemv_bf16")?,
            moe_gemv_f32: get("x0ne_moe_gemv_f32")?,
            moe_combine: get("x0ne_moe_combine_bf16")?,
            batch_feed: get("x0ne_batch_feed_u32")?,
            batch_scrub: get("x0ne_batch_scrub_u32")?,
            batch_last_row: get("x0ne_batch_last_row_bf16")?,
            batch_outbox: get("x0ne_batch_outbox_f32")?,
            moe_combine_dense: get("x0ne_moe_combine_dense_bf16")?,
            session_feed: get("x0ne_session_feed_u32")?,
            session_kv_write: get("x0ne_session_kv_write_bf16")?,
            session_decode_group: [
                (1, get("x0ne_session_decode_g1_bf16")?),
                (2, get("x0ne_session_decode_g2_bf16")?),
                (4, get("x0ne_session_decode_g4_bf16")?),
                (5, get("x0ne_session_decode_g5_bf16")?),
                (8, get("x0ne_session_decode_g8_bf16")?),
            ],
            session_prefill: get("x0ne_session_prefill_bf16")?,
            session_last_row: get("x0ne_session_last_row_bf16")?,
            session_out: get("x0ne_session_out_u32")?,
            go_attention_decode: get("x0ne_attention_sinks_decode_hd64_bf16")?,
            go_attention_prefill: get("x0ne_attention_sinks_prefill_hd64_bf16")?,
            mxfp4_dequant: get("x0ne_mxfp4_dequant_bf16")?,
            moe_gemv_mxfp4_bf16: get("x0ne_moe_gemv_mxfp4_bf16")?,
            moe_gemv_mxfp4_f32: get("x0ne_moe_gemv_mxfp4_f32")?,
            gemm_mxfp4: get("x0ne_gemm_mxfp4_f32")?,
            moe_mma_mxfp4: get("x0ne_moe_mma_mxfp4_f32")?,
            swiglu_clamped: get("x0ne_swiglu_clamped_bf16")?,
            bias_add_bf16: get("x0ne_bias_add_bf16")?,
            bias_add_f32: get("x0ne_bias_add_f32")?,
            go_rope_kv_write: get("x0ne_rope_kv_write_hd64_bf16")?,
            go_attention_split: get("x0ne_attention_sinks_split_hd64_bf16")?,
            go_attention_merge: get("x0ne_attention_sinks_merge_hd64_bf16")?,
            go_ring_kv_write: get("x0ne_rope_kv_write_ring_hd64_bf16")?,
            go_ring_decode: get("x0ne_attention_sinks_ring_decode_hd64_bf16")?,
            go_ring_prefill: get("x0ne_attention_sinks_ring_prefill_hd64_bf16")?,
            mla_absorb_q: get("x0ne_mla_absorb_q_f32")?,
            mla_decode_split: get("x0ne_mla_decode_split_f32")?,
            mla_merge_v: get("x0ne_mla_merge_v_bf16")?,
            probe_iota: get("x0ne_probe_iota_u32")?,
            copy_u4: get("x0ne_copy_u4")?,
            nvfp4_dequant: get("x0ne_nvfp4_dequant_f32")?,
            nvfp4_gemv_f32: get("x0ne_nvfp4_gemv_f32")?,
            nvfp4_gemv_bf16: get("x0ne_nvfp4_gemv_bf16")?,
            nvfp4_gemm_f32: get("x0ne_nvfp4_gemm_f32")?,
            nvfp4_gemm_bf16: get("x0ne_nvfp4_gemm_bf16")?,
            mla_prefill_absorb_q: get("x0ne_mla_prefill_absorb_q_f32")?,
            mla_prefill_split: get("x0ne_mla_prefill_split_f32")?,
            mla_prefill_merge_v: get("x0ne_mla_prefill_merge_v_bf16")?,
            mla_mma_absorb_q: get("x0ne_mla_mma_absorb_q")?,
            mla_mma_split: get("x0ne_mla_mma_split_f32")?,
            mla_mma_merge_v: get("x0ne_mla_mma_merge_v_bf16")?,
            mla_mma_prefill_split: get("x0ne_mla_mma_prefill_split_f32")?,
        };

        let b = cuda::blas()?;
        let mut blas: cuda::CublasHandle = std::ptr::null_mut();
        // SAFETY: `blas` is a live local; the context is current.
        check_blas(unsafe { (b.create)(&mut blas) }, "cublasCreate")?;
        let mut cublas_version = 0;
        check_blas(
            // SAFETY: the handle just created; `cublas_version` is a live local.
            unsafe { (b.version)(blas, &mut cublas_version) },
            "cublasGetVersion",
        )?;
        // SAFETY: a live handle and the stream of the current context.
        check_blas(unsafe { (b.set_stream)(blas, stream) }, "cublasSetStream")?;
        // Every projection is computed in f32 and most are written in bf16. In the default mode
        // alone, cuBLAS adds the parts of a product it splits along K in the output type: a
        // partial sum rounded to bf16 costs a bf16 step of the partial sum, far more than a step
        // of a result that cancels. Which shapes it splits depends on its version and may depend
        // on the device, so the flag is set for all of them.
        check_blas(
            // SAFETY: a live handle.
            unsafe {
                (b.set_math_mode)(
                    blas,
                    cuda::CUBLAS_DEFAULT_MATH
                        | cuda::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
                )
            },
            "cublasSetMathMode",
        )?;
        Ok(Gpu {
            id,
            core,
            module,
            blas,
            f,
            cc: (major, minor),
            arch: cubin.arch,
            sms,
            name,
            driver_version,
            cublas_version,
        })
    }

    /// Compares kernel `name` of the loaded cubin with `params`: the check `new` makes for
    /// every kernel against `x0ne_core_kernels::KERNEL_PARAMS`.
    pub fn check_signature(&self, name: &str, params: &[Param]) -> Result<()> {
        self.core.bind()?;
        let f = function(self.core.drv, self.module, name)?;
        check_cubin_params(self.core.drv, f, name, params)
    }

    /// Blocks of `block` threads of `k` that one SM holds at once (no dynamic shared memory).
    /// `k` is looked up by name in this Gpu's module: a Kernel of an unloaded module is refused.
    pub fn blocks_per_sm(&self, k: Kernel, block: u32) -> Result<u32> {
        let c = &self.core;
        c.bind()?;
        let f = function(c.drv, self.module, k.name)?;
        let mut n: c_int = 0;
        check(
            // SAFETY: `f` is a function of this Gpu's loaded module; `n` is a live local.
            unsafe { (c.drv.occupancy_max_blocks)(&mut n, f, block as c_int, 0) },
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        )?;
        Ok(n.max(0) as u32)
    }

    /// The split-K decode attention for a geometry. A block serves the q heads of one kv head
    /// (grid kv_heads x P) when the GQA group size has a compiled kernel (1, 2, 4, 8), else one
    /// q head (grid q_heads x P). P is one wave of that kernel over the GPU: SMs times blocks
    /// per SM (driver occupancy) over the blocks along x, at least 1. Fixed per GPU and
    /// geometry, so the result of a decode step depends on ctx only. Refused: no q head or no
    /// kv head (the grid would have no block along x), q heads that are not a multiple of the kv
    /// heads, a head count beyond u32.
    pub fn split_plan(&self, q_heads: usize, kv_heads: usize) -> Result<SplitPlan> {
        if q_heads == 0 || kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
            return Err(Error::Gpu(format!(
                "{q_heads} q heads for {kv_heads} kv heads"
            )));
        }
        let u =
            |v: usize| u32::try_from(v).map_err(|_| Error::Gpu("head count exceeds u32".into()));
        let group = u(q_heads / kv_heads)?;
        let (kernel, grid_x, group, grouped) = match self
            .f
            .attention_decode_split_group
            .iter()
            .find(|(g, _)| *g == group)
        {
            Some(&(g, k)) => (k, u(kv_heads)?, g, true),
            None => (self.f.attention_decode_split, u(q_heads)?, 1, false),
        };
        let per_sm = self.blocks_per_sm(kernel, x0ne_core_kernels::SPLIT_BLOCK)?;
        Ok(SplitPlan {
            kernel,
            grid_x,
            group,
            grouped,
            per_sm,
            // grid_x is a head count, not 0 (checked above).
            splits: (self.sms.saturating_mul(per_sm) / grid_x).max(1),
        })
    }

    /// The blind batch's decode attention for `slots` slots of a geometry: a block serves the
    /// q heads of one kv head of one slot (grid slots * kv_heads x P), for the GQA group sizes
    /// with a compiled kernel (1, 2, 4, 8) only: the blind batch has no per-q-head kernel. P is
    /// one wave of that kernel over the GPU, as in `split_plan`, with slots * kv_heads blocks
    /// along x, at least 1. It depends on the GPU, the geometry and the slot count only, never
    /// on a position. Refused: what `split_plan` refuses, no slot, a group without a kernel, a
    /// grid beyond u32.
    pub fn blind_plan(&self, q_heads: usize, kv_heads: usize, slots: usize) -> Result<SplitPlan> {
        if q_heads == 0 || kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
            return Err(Error::Gpu(format!(
                "{q_heads} q heads for {kv_heads} kv heads"
            )));
        }
        if slots == 0 {
            return Err(Error::Gpu("blind decode: no slot".into()));
        }
        let group = q_heads / kv_heads;
        let Some(&(g, kernel)) = self
            .f
            .attention_decode_blind_group
            .iter()
            .find(|(g, _)| *g as usize == group)
        else {
            return Err(Error::Gpu(format!(
                "blind decode: no kernel for a GQA group of {group}"
            )));
        };
        let grid_x = slots
            .checked_mul(kv_heads)
            .and_then(|x| u32::try_from(x).ok())
            .ok_or_else(|| Error::Gpu("blind decode: grid exceeds u32".into()))?;
        let per_sm = self.blocks_per_sm(kernel, x0ne_core_kernels::SPLIT_BLOCK)?;
        Ok(SplitPlan {
            kernel,
            grid_x,
            group: g,
            grouped: false,
            per_sm,
            // grid_x is slots times kv heads, both not 0 (checked above).
            splits: (self.sms.saturating_mul(per_sm) / grid_x).max(1),
        })
    }

    /// The session batch's decode attention for a geometry (`x0ne_session_decode_g*`): a block
    /// serves the G q heads of one kv head of one row (grid rows * kv_heads x P), for the GQA
    /// groups with a compiled kernel (1, 2, 4, 5, 8). P is one wave of that kernel over the GPU
    /// for one row (SMs times blocks per SM over the kv heads, at least 1): fixed per GPU and
    /// geometry, never a function of the rows of a step, so that a row's keys are split the same
    /// way whatever runs beside it. Refused: what `split_plan` refuses, a group without a kernel.
    pub fn session_plan(&self, q_heads: usize, kv_heads: usize) -> Result<SplitPlan> {
        if q_heads == 0 || kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
            return Err(Error::Gpu(format!(
                "{q_heads} q heads for {kv_heads} kv heads"
            )));
        }
        let group = q_heads / kv_heads;
        let Some(&(g, kernel)) = self
            .f
            .session_decode_group
            .iter()
            .find(|(g, _)| *g as usize == group)
        else {
            return Err(Error::Gpu(format!(
                "session decode: no kernel for a GQA group of {group}"
            )));
        };
        let grid_x =
            u32::try_from(kv_heads).map_err(|_| Error::Gpu("head count exceeds u32".into()))?;
        let per_sm = self.blocks_per_sm(kernel, x0ne_core_kernels::SPLIT_BLOCK)?;
        Ok(SplitPlan {
            kernel,
            grid_x,
            group: g,
            grouped: true,
            per_sm,
            splits: (self.sms.saturating_mul(per_sm) / grid_x).max(1),
        })
    }

    /// The next `n` zeroings of device memory allocated by this Gpu fail without touching the
    /// device (0: none). For the tests of what follows a zeroing that fails; only with the
    /// `fault-hooks` feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn fail_zeroings(&self, n: u64) {
        self.core.tally.hooks.zeroings.store(n, Ordering::Relaxed);
    }

    /// The fault hooks of this Gpu, in a handle a test keeps while the Gpu is borrowed; only
    /// with the `fault-hooks` feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn faults(&self) -> Faults {
        Faults {
            core: self.core.clone(),
        }
    }

    /// The single device allocation of an arena (`Arena::freeze`).
    pub fn allocate(&self, len: u64) -> Result<DeviceBacking> {
        let c = &self.core;
        c.bind()?;
        let mut ptr: CUdeviceptr = 0;
        check(
            // SAFETY: `ptr` is a live local; the allocation is freed by `DeviceBacking::drop`.
            unsafe { (c.drv.mem_alloc)(&mut ptr, len as usize) },
            &format!("cuMemAlloc of {len} bytes"),
        )?;
        Ok(DeviceBacking {
            core: self.core.clone(),
            ptr,
            len,
        })
    }

    /// cuBLAS works in `len` bytes at `ptr` (inside the arena) and allocates nothing itself.
    /// cublasSetStream resets the workspace, so the stream was set first, in `new`.
    ///
    /// # Safety
    ///
    /// `ptr..ptr + len` is device memory of this context that stays allocated while this
    /// `Gpu` can run a GEMM, and nothing else writes it while a GEMM runs.
    pub unsafe fn set_cublas_workspace(&self, ptr: u64, len: u64) -> Result<()> {
        self.core.bind()?;
        let b = cuda::blas()?;
        // SAFETY: `self.blas` is this Gpu's live handle; the range is the caller's contract.
        check_blas(
            unsafe { (b.set_workspace)(self.blas, ptr as *mut c_void, len as usize) },
            "cublasSetWorkspace",
        )
    }

    /// Launches `k` on the stream with `args`, one per parameter. Refused before the driver
    /// sees them: a kernel of another `Gpu` (one on the same device shares this context, one
    /// dropped has unloaded its module), and arguments that differ from the kernel's declared
    /// parameters in number or C type (`check_args`).
    ///
    /// # Safety
    ///
    /// Every pointer argument is a device address of this context, valid for every byte the
    /// kernel reads or writes at this grid with these sizes (see its definition in `cuda/`),
    /// until the launch is done on the stream.
    pub unsafe fn launch(
        &self,
        k: Kernel,
        grid: (u32, u32),
        block: u32,
        args: &[Arg],
    ) -> Result<()> {
        if k.gpu != self.id {
            return Err(Error::Gpu(format!(
                "{}: a kernel of Gpu {}, launched by Gpu {}",
                k.name, k.gpu, self.id
            )));
        }
        check_args(k.name, k.params, args)?;
        if !k.smem_ok {
            return Err(Error::Gpu(format!(
                "{}: the device refused {} bytes of dynamic shared memory per block",
                k.name, k.smem
            )));
        }
        if args.len() > MAX_ARGS {
            return Err(Error::Gpu(format!(
                "{}: {} arguments, at most {MAX_ARGS}",
                k.name,
                args.len()
            )));
        }
        // cuLaunchKernel reads one pointer per parameter; each points into `args`, which
        // outlives the call.
        let mut ptrs = [std::ptr::null_mut::<c_void>(); MAX_ARGS];
        for (p, a) in ptrs.iter_mut().zip(args) {
            *p = match a {
                Arg::Ptr(v) => std::ptr::from_ref(v).cast_mut().cast(),
                Arg::U32(v) => std::ptr::from_ref(v).cast_mut().cast(),
                Arg::F32(v) => std::ptr::from_ref(v).cast_mut().cast(),
            };
        }
        let c = &self.core;
        c.bind()?;
        c.unhooked(Hook::Launch, "cuLaunchKernel")?;
        bump(&c.tally.kernel_launches);
        check(
            // SAFETY: a function of this Gpu's loaded module (checked above), on this context's
            // stream; one pointer per parameter, each to a value of its declared C type
            // (checked above); the device addresses are the caller's contract.
            unsafe {
                (c.drv.launch_kernel)(
                    k.f,
                    grid.0,
                    grid.1,
                    1,
                    block,
                    1,
                    1,
                    k.smem,
                    c.stream,
                    ptrs.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }

    /// `Y[n][rows] = X[n][cols] W^T` with `W [rows][cols]`, all row-major, bf16 in, f32
    /// accumulation.
    ///
    /// # Safety
    ///
    /// `w`, `x` and `y` are device addresses of this context holding `rows * cols` bf16,
    /// `n * cols` bf16 and `n * rows` values of `out`; `y` overlaps neither `w` nor `x`; all
    /// three stay allocated until the GEMM is done on the stream. The workspace was set
    /// (`set_cublas_workspace`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm(
        &self,
        w: u64,
        rows: usize,
        cols: usize,
        x: u64,
        n: usize,
        y: u64,
        out: Out,
    ) -> Result<()> {
        let i = |v: usize| {
            i32::try_from(v).map_err(|_| Error::Gpu(format!("gemm dimension {v} exceeds i32")))
        };
        let (m, nn, k) = (i(rows)?, i(n)?, i(cols)?);
        let (alpha, beta) = (1f32, 0f32);
        let ctype = match out {
            Out::Bf16 => cuda::CUDA_R_16BF,
            Out::F32 => cuda::CUDA_R_32F,
        };
        self.core.bind()?;
        self.core.unhooked(Hook::Launch, "cublasGemm")?;
        bump(&self.core.tally.gemms);
        let b = cuda::blas()?;
        // Column-major view: C (m x n, ldc m) = A^T (A = W as cols x rows, lda cols) * B (cols x n).
        check_blas(
            // SAFETY: alpha and beta live across the call (host pointer mode); the three
            // matrices are the caller's contract.
            unsafe {
                (b.gemm_ex)(
                    self.blas,
                    cuda::CUBLAS_OP_T,
                    cuda::CUBLAS_OP_N,
                    m,
                    nn,
                    k,
                    (&alpha as *const f32).cast(),
                    w as *const c_void,
                    cuda::CUDA_R_16BF,
                    k,
                    x as *const c_void,
                    cuda::CUDA_R_16BF,
                    k,
                    (&beta as *const f32).cast(),
                    y as *mut c_void,
                    ctype,
                    m,
                    cuda::CUBLAS_COMPUTE_32F,
                    cuda::CUBLAS_GEMM_DEFAULT,
                )
            },
            "cublasGemmEx",
        )
    }

    /// `batch` GEMMs of `gemm` in one cuBLAS call: for b < batch, `Y_b[n][rows] = X_b[n][cols]
    /// W_b^T`, where W_b `[rows][cols]` starts `b * w_stride` values after `w`, row i of X_b
    /// `i * x_ld + b * x_stride` values after `x`, row i of Y_b `i * y_ld + b * y_stride` after
    /// `y`. bf16 in, f32 accumulation, the types and computation of `gemm`. Sizes and strides
    /// in values. Counts as one GEMM.
    ///
    /// # Safety
    ///
    /// For every b < batch, the `rows * cols` bf16 of W_b, the `n` rows of `cols` bf16 of X_b
    /// and the `n` rows of `rows` values of `out` of Y_b are device memory of this context; no
    /// Y_b overlaps another Y_b, a W_b or an X_b; all of it stays allocated until the GEMM is done
    /// on the stream. The workspace was set (`set_cublas_workspace`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_strided_batched(
        &self,
        w: u64,
        rows: usize,
        cols: usize,
        w_stride: usize,
        x: u64,
        x_ld: usize,
        x_stride: usize,
        n: usize,
        y: u64,
        y_ld: usize,
        y_stride: usize,
        batch: usize,
        out: Out,
    ) -> Result<()> {
        let i = |v: usize| {
            i32::try_from(v)
                .map_err(|_| Error::Gpu(format!("batched gemm dimension {v} exceeds i32")))
        };
        let l = |v: usize| {
            i64::try_from(v).map_err(|_| Error::Gpu(format!("batched gemm stride {v} exceeds i64")))
        };
        let (m, nn, k, ldb, ldc, count) =
            (i(rows)?, i(n)?, i(cols)?, i(x_ld)?, i(y_ld)?, i(batch)?);
        let (sa, sb, sc) = (l(w_stride)?, l(x_stride)?, l(y_stride)?);
        if x_ld < cols || y_ld < rows {
            return Err(Error::Gpu(format!(
                "batched gemm: rows of {x_ld} inputs for {cols} columns, of {y_ld} outputs for {rows} rows"
            )));
        }
        let (alpha, beta) = (1f32, 0f32);
        let ctype = match out {
            Out::Bf16 => cuda::CUDA_R_16BF,
            Out::F32 => cuda::CUDA_R_32F,
        };
        self.core.bind()?;
        self.core.unhooked(Hook::Launch, "cublasGemm")?;
        bump(&self.core.tally.gemms);
        let b = cuda::blas()?;
        // Column-major view, per batch: C_b (m x n, ldc y_ld) = A_b^T (A_b = W_b as cols x rows,
        // lda cols) * B_b (cols x n, ldb x_ld).
        check_blas(
            // SAFETY: alpha and beta live across the call (host pointer mode); the matrices are
            // the caller's contract.
            unsafe {
                (b.gemm_strided_batched_ex)(
                    self.blas,
                    cuda::CUBLAS_OP_T,
                    cuda::CUBLAS_OP_N,
                    m,
                    nn,
                    k,
                    (&alpha as *const f32).cast(),
                    w as *const c_void,
                    cuda::CUDA_R_16BF,
                    k,
                    sa,
                    x as *const c_void,
                    cuda::CUDA_R_16BF,
                    ldb,
                    sb,
                    (&beta as *const f32).cast(),
                    y as *mut c_void,
                    ctype,
                    ldc,
                    sc,
                    count,
                    cuda::CUBLAS_COMPUTE_32F,
                    cuda::CUBLAS_GEMM_DEFAULT,
                )
            },
            "cublasGemmStridedBatchedEx",
        )
    }

    /// Fills `count` u32 words at `ptr` with `value`, on the stream.
    ///
    /// # Safety
    ///
    /// `ptr..ptr + 4 * count` is device memory of this context, allocated until the memset is
    /// done on the stream.
    pub unsafe fn memset_u32(&self, ptr: u64, value: u32, count: usize) -> Result<()> {
        let c = &self.core;
        c.bind()?;
        c.unhooked(Hook::Launch, "cuMemsetD32Async")?;
        bump(&c.tally.memsets);
        // SAFETY: the range is the caller's contract; the stream is this context's.
        check(
            unsafe { (c.drv.memset_d32_async)(ptr, value, count, c.stream) },
            "cuMemsetD32Async",
        )
    }

    /// Captures every launch `f` issues on the stream into one graph and instantiates it.
    /// Mode GLOBAL: an allocation, a synchronization or a host copy inside `f` fails the capture.
    pub fn capture(&self, f: impl FnOnce() -> Result<()>) -> Result<Graph> {
        let c = &self.core;
        c.bind()?;
        check(
            // SAFETY: the stream of this context, current after `bind`.
            unsafe { (c.drv.stream_begin_capture)(c.stream, cuda::CU_STREAM_CAPTURE_MODE_GLOBAL) },
            "cuStreamBeginCapture",
        )?;
        let body = f();
        let mut graph: CUgraph = std::ptr::null_mut();
        // SAFETY: ends the capture begun above; `graph` is a live local.
        let ended = check(
            unsafe { (c.drv.stream_end_capture)(c.stream, &mut graph) },
            "cuStreamEndCapture",
        );
        if let Err(e) = body.and(ended) {
            if !graph.is_null() {
                // SAFETY: the graph of this capture, destroyed once, here.
                unsafe { (c.drv.graph_destroy)(graph) };
            }
            return Err(e);
        }
        let mut nodes = 0usize;
        // SAFETY: a null array asks for the count only, written into the live local `nodes`.
        let counted = check(
            unsafe { (c.drv.graph_get_nodes)(graph, std::ptr::null_mut(), &mut nodes) },
            "cuGraphGetNodes",
        );
        let mut exec: CUgraphExec = std::ptr::null_mut();
        let made = counted.and_then(|_| {
            check(
                // SAFETY: `exec` is a live local; `graph` comes from the capture.
                unsafe { (c.drv.graph_instantiate)(&mut exec, graph, 0) },
                "cuGraphInstantiate",
            )
        });
        if let Err(e) = made {
            // SAFETY: the graph of this capture, destroyed once, here; no exec was made.
            unsafe { (c.drv.graph_destroy)(graph) };
            return Err(e);
        }
        Ok(Graph {
            core: self.core.clone(),
            graph,
            exec,
            nodes,
        })
    }

    /// Replays a captured graph on the stream. A graph of another `Gpu` is refused.
    ///
    /// # Safety
    ///
    /// Every device range the captured launches use is still allocated, as their contract
    /// required at capture, until the replay is done on the stream.
    pub unsafe fn launch_graph(&self, g: &Graph) -> Result<()> {
        if !Arc::ptr_eq(&g.core, &self.core) {
            return Err(Error::Gpu("graph captured by another Gpu".into()));
        }
        let c = &self.core;
        c.bind()?;
        c.unhooked(Hook::Launch, "cuGraphLaunch")?;
        bump(&c.tally.graph_launches);
        // SAFETY: a graph instantiated on this context, replayed on its stream; the ranges
        // its launches use are the caller's contract.
        check(
            unsafe { (c.drv.graph_launch)(g.exec, c.stream) },
            "cuGraphLaunch",
        )
    }

    /// An event that keeps the time it is reached at, for `Event::elapsed_ms` (`step-timing`
    /// only; `event` makes the engine's, without timing).
    #[cfg(feature = "step-timing")]
    pub fn timing_event(&self) -> Result<Event> {
        let c = &self.core;
        c.bind()?;
        let mut ev: CUevent = std::ptr::null_mut();
        check(
            // SAFETY: `ev` is a live local; destroyed by `Event::drop`.
            unsafe { (c.drv.event_create)(&mut ev, 0) },
            "cuEventCreate",
        )?;
        Ok(Event {
            core: self.core.clone(),
            ev,
        })
    }

    pub fn event(&self) -> Result<Event> {
        let c = &self.core;
        c.bind()?;
        let mut ev: CUevent = std::ptr::null_mut();
        check(
            // SAFETY: `ev` is a live local; destroyed by `Event::drop`.
            unsafe { (c.drv.event_create)(&mut ev, cuda::CU_EVENT_DISABLE_TIMING) },
            "cuEventCreate",
        )?;
        Ok(Event {
            core: self.core.clone(),
            ev,
        })
    }

    /// `n` page-locked host words, zeroed, each with its event. Refused before any driver call
    /// (an event, the allocation) when their bytes, or the vector of their events, do not fit or
    /// cannot be reserved (the product wrapped, and the words were zeroed past the
    /// allocation; the events of 2^59 words were created one by one for a vector of
    /// 2^63 bytes).
    pub fn host_words(&self, n: usize) -> Result<HostWords> {
        let bytes = sizes::buf("host_words", "words", &[("n", n.max(1))], 4)?.len;
        let mut events = sizes::host_vec::<Event>("host_words: events", "n", n)?;
        for _ in 0..n {
            events.push(self.event()?);
        }
        let c = &self.core;
        c.bind()?;
        let mut p: *mut c_void = std::ptr::null_mut();
        check(
            // SAFETY: `p` is a live local; the allocation is freed by `HostWords::drop`.
            unsafe { (c.drv.mem_host_alloc)(&mut p, bytes, 0) },
            "cuMemHostAlloc",
        )?;
        let ptr: *mut u32 = p.cast();
        // SAFETY: n.max(1) fresh words, written before any copy can target them.
        unsafe { std::ptr::write_bytes(ptr, 0, n.max(1)) };
        Ok(HostWords {
            core: self.core.clone(),
            ptr,
            len: n,
            events,
            uncovered: Uncovered::new(),
        })
    }

    /// `len` bytes from device address `src` to page-locked host memory, on the stream,
    /// without waiting. Counted as one device-to-host copy.
    ///
    /// # Safety
    ///
    /// `dst` is page-locked host memory valid for `len` bytes that nothing reads or writes
    /// until an event recorded after this copy was waited for, and stays allocated until then;
    /// `src..src + len` is device memory of this context.
    pub unsafe fn copy_to_host_async(&self, dst: *mut c_void, src: u64, len: usize) -> Result<()> {
        let c = &self.core;
        c.bind()?;
        bump(&c.tally.dtoh);
        // SAFETY: both ranges are the caller's contract; the stream is this context's.
        check(
            unsafe { (c.drv.memcpy_dtoh_async)(dst, src, len, c.stream) },
            "cuMemcpyDtoHAsync",
        )
    }

    /// `n` page-locked host f32 values, zeroed, with their event. Refused before any driver call
    /// (the event, the allocation) when their bytes do not fit (the product wrapped,
    /// and the values were zeroed past the allocation).
    pub fn host_floats(&self, n: usize) -> Result<HostFloats> {
        let bytes = sizes::buf("host_floats", "values", &[("n", n.max(1))], 4)?.len;
        let event = self.event()?;
        let c = &self.core;
        c.bind()?;
        let mut p: *mut c_void = std::ptr::null_mut();
        check(
            // SAFETY: `p` is a live local; the allocation is freed by `HostFloats::drop`.
            unsafe { (c.drv.mem_host_alloc)(&mut p, bytes, 0) },
            "cuMemHostAlloc",
        )?;
        let ptr: *mut f32 = p.cast();
        // SAFETY: n.max(1) fresh values, written before any copy can target them.
        unsafe { std::ptr::write_bytes(ptr, 0, n.max(1)) };
        Ok(HostFloats {
            core: self.core.clone(),
            ptr,
            len: n,
            event,
            uncovered: Uncovered::new(),
            waited: std::cell::Cell::new(true),
        })
    }

    /// `len` bytes from page-locked host memory `src` to device address `dst`, on the stream,
    /// without waiting. Counted as one host-to-device copy. `HostWords::send` is the checked
    /// form for one word.
    ///
    /// # Safety
    ///
    /// `src` is page-locked host memory valid for `len` bytes that nothing writes until an
    /// event recorded after this copy was waited for, and stays allocated until then;
    /// `dst..dst + len` is device memory of this context.
    pub unsafe fn copy_to_device_async(
        &self,
        dst: u64,
        src: *const c_void,
        len: usize,
    ) -> Result<()> {
        let c = &self.core;
        c.bind()?;
        bump(&c.tally.htod);
        check(
            // SAFETY: both ranges are the caller's contract; the stream is this context's.
            unsafe { (c.drv.memcpy_htod_async)(dst, src, len, c.stream) },
            "cuMemcpyHtoDAsync",
        )
    }

    pub fn sync(&self) -> Result<()> {
        self.core.sync()
    }

    /// True when the page-locked memory that copies between the host and this Gpu's arenas go
    /// through holds only zeros, or was never allocated; false while a copy may still run on
    /// it and the stream does not drain.
    pub fn staging_is_zero(&self) -> bool {
        self.core.stage_is_zero()
    }

    /// Zeroes that memory if a copy through it was left undrained (each copy that drains zeroes
    /// it already): the stream is drained first, and if it cannot be, an error, the memory left
    /// as it is.
    pub fn zero_staging(&self) -> Result<()> {
        self.core.settled().map(drop)
    }

    /// Driver calls made through this context so far.
    pub fn counts(&self) -> Counts {
        self.core.counts()
    }

    /// Entries into the driver through this context so far (`Tally::entries`); only with the
    /// `fault-hooks` feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn driver_entries(&self) -> u64 {
        self.core.tally.entries.load(Ordering::Relaxed)
    }

    /// (free, total) device bytes, as cuMemGetInfo reports them for the whole device.
    pub fn mem_info(&self) -> Result<(u64, u64)> {
        let c = &self.core;
        c.bind()?;
        let (mut free, mut total) = (0usize, 0usize);
        check(
            // SAFETY: two live locals.
            unsafe { (c.drv.mem_get_info)(&mut free, &mut total) },
            "cuMemGetInfo",
        )?;
        Ok((free as u64, total as u64))
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let _ = self.core.sync();
        // The staging memory may outlive this Gpu with the context (an arena, a host buffer):
        // zeroed now if its last copy was left undrained and the stream drains again.
        drop(self.core.settled());
        if let Ok(b) = cuda::blas() {
            // SAFETY: this Gpu's handle, destroyed once, here, after the stream is drained.
            unsafe { (b.destroy)(self.blas) };
        }
        // SAFETY: unloaded once, here, after the stream is drained. `launch` refuses a Kernel
        // of another Gpu; `blocks_per_sm` looks functions up by name.
        unsafe { (self.core.drv.module_unload)(self.module) };
    }
}

/// `Gpu::launch` with the arguments as Rust values: u64 for a device address, u32, f32 (any
/// other type does not compile). It calls `Gpu::launch`, so it is used inside `unsafe` under
/// the same contract.
#[macro_export]
macro_rules! launch {
    ($gpu:expr, $k:expr, $grid:expr, $block:expr; $($arg:expr),* $(,)?) => {
        $gpu.launch($k, $grid, $block, &[$($crate::gpu::Arg::from($arg)),*])
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_must_match_the_parameters() {
        let advance = [Param::Ptr];
        let argmax = [Param::Ptr, Param::U32, Param::Ptr];
        assert!(check_args("x0ne_advance_u32", &advance, &[Arg::Ptr(0x1000)]).is_ok());
        assert!(check_args(
            "x0ne_argmax_f32",
            &argmax,
            &[Arg::Ptr(0x1000), Arg::U32(8), Arg::Ptr(0x2000)]
        )
        .is_ok());
        // One argument short, one too many.
        assert!(check_args("x0ne_argmax_f32", &argmax, &[Arg::Ptr(0x1000), Arg::U32(8)]).is_err());
        assert!(check_args(
            "x0ne_advance_u32",
            &advance,
            &[Arg::Ptr(0x1000), Arg::U32(1)]
        )
        .is_err());
        // A 4-byte value where the kernel reads an 8-byte pointer, and the reverse.
        assert!(check_args("x0ne_advance_u32", &advance, &[Arg::U32(0x1000)]).is_err());
        assert!(check_args(
            "x0ne_argmax_f32",
            &argmax,
            &[Arg::Ptr(0x1000), Arg::Ptr(8), Arg::Ptr(0x2000)]
        )
        .is_err());
        // Same size, other type: an f32 where the kernel reads a u32.
        let e = check_args(
            "x0ne_argmax_f32",
            &argmax,
            &[Arg::Ptr(0x1000), Arg::F32(8.0), Arg::Ptr(0x2000)],
        )
        .unwrap_err();
        assert!(e.to_string().contains("x0ne_argmax_f32"), "{e}");
    }

    #[test]
    fn arguments_take_the_c_type_of_their_rust_type() {
        assert_eq!(Arg::from(0x1000u64), Arg::Ptr(0x1000));
        assert_eq!(Arg::from(7u32), Arg::U32(7));
        assert_eq!(Arg::from(0.5f32), Arg::F32(0.5));
        assert_eq!(
            [
                Arg::Ptr(0).param(),
                Arg::U32(0).param(),
                Arg::F32(0.0).param()
            ],
            [Param::Ptr, Param::U32, Param::F32]
        );
    }
}
