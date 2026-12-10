//! The memory `x0ne-engine-tlog consistency` holds does not grow with the
//! log: each body is built, verified, written and let go before the next,
//! and the tiles read are kept within a bound (`tlog::TileHashes`). Counted
//! by this binary's allocator; the one test in it, so that no other test
//! allocates while it counts.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use x0ne_infer::tlog::{self, TileSource};
use x0ne_infer::tlog_ops::Consistency;
use x0ne_infer::transparency::{self, test_log};

/// The system's allocator, with the bytes held now and the most held since
/// `PEAK` was last set.
struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to `System` with the caller's arguments; the
// counters are atomics and allocate nothing.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `alloc`, passed on.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = LIVE.fetch_add(layout.size(), Relaxed) + layout.size();
            PEAK.fetch_max(now, Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract for `dealloc`, passed on.
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The time of the TEST log's cosignatures.
const TIME: u64 = 1_800_000_000;

/// The TEST log of `n` entries in memory, as its directory serves it: the
/// checkpoint, cosigned, and the tiles.
struct Served {
    note: String,
    tiles: HashMap<String, Vec<u8>>,
}

impl Served {
    fn new(n: u64) -> Self {
        let mut log = test_log::MemoryLog::new();
        let mut level = Vec::new();
        for i in 0..n {
            let e = format!("{{\"entry\":{i}}}\n");
            log.append(e.as_bytes());
            level.push(tlog::leaf_hash(&transparency::entry(e.as_bytes())));
        }
        let mut tiles = HashMap::new();
        let mut l = 0u32;
        while !level.is_empty() {
            for (i, c) in level.chunks(256).enumerate() {
                tiles.insert(tlog::tile_path(l, i as u64, c.len() as u64), c.concat());
            }
            level = level
                .as_chunks::<256>()
                .0
                .iter()
                .map(|c| tlog::mth_of(c.as_slice()))
                .collect();
            l += 1;
        }
        Served {
            note: log.checkpoint_note(TIME),
            tiles,
        }
    }
}

impl TileSource for Served {
    fn checkpoint(&self) -> Result<String, String> {
        Ok(self.note.clone())
    }
    fn read(&self, path: &str) -> Result<Vec<u8>, String> {
        self.tiles
            .get(path)
            .cloned()
            .ok_or_else(|| format!("{path}: absent"))
    }
}

/// The bodies a run of the log at each size from 2 to `n` would have left
/// in `out`, had each run stopped after its last body: `consistency/<k>`
/// from k to k + 1, each under the checkpoint of size k + 1. Every one is a
/// prefix of the log of `n` entries, and no two share a head.
fn served_by_every_size(n: u64, out: &Path) {
    let dir = out.join("consistency");
    std::fs::create_dir_all(&dir).unwrap();
    let mut log = test_log::MemoryLog::new();
    for i in 0..n {
        log.append(format!("{{\"entry\":{i}}}\n").as_bytes());
        if i > 0 {
            std::fs::write(dir.join(i.to_string()), log.consistency(i, TIME)).unwrap();
        }
    }
}

/// The most bytes held at once over and above what was held before, while
/// the bodies of a log of `n` entries are made and written to `out`.
fn peak_of(n: u64, out: &Path) -> usize {
    let log = Served::new(n);
    let policy = test_log::policy();
    let before = LIVE.load(Relaxed);
    PEAK.store(before, Relaxed);
    let c = Consistency::of(&policy, &log).unwrap();
    assert_eq!(c.write(&policy, out).unwrap(), n - 1);
    drop(c);
    PEAK.load(Relaxed) - before
}

/// Four times the entries, the same memory give or take a few tiles: no
/// list of proofs, bodies, paths, names or heads grows with the log, into
/// a new directory or into one that already holds a body for every size,
/// each under its own head. Measured before, when the tool kept the proofs
/// and the paths it wrote (2026-12-09): 175716 bytes at 300 entries, 770155
/// at 1200.
#[test]
fn the_memory_of_consistency_does_not_grow_with_the_log() {
    let t = tempfile::tempdir().unwrap();
    peak_of(300, &t.path().join("warm"));
    let small = peak_of(300, &t.path().join("300"));
    let large = peak_of(1200, &t.path().join("1200"));
    println!("new directory: {small} bytes held at 300 entries, {large} at 1200");
    assert!(
        large < small + 128 * 1024,
        "new directory: {small} bytes held at 300 entries, {large} at 1200"
    );
    let (again_300, again_1200) = (t.path().join("again-300"), t.path().join("again-1200"));
    served_by_every_size(300, &again_300);
    served_by_every_size(1200, &again_1200);
    let small = peak_of(300, &again_300);
    let large = peak_of(1200, &again_1200);
    println!("served directory: {small} bytes held at 300 entries, {large} at 1200");
    assert!(
        large < small + 128 * 1024,
        "served directory: {small} bytes held at 300 entries, {large} at 1200"
    );
}
