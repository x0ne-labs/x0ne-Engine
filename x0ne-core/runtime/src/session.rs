//! The session batch: the requests of one client stepped together on one GPU,
//! not blind. The host may learn how many of the client's requests run (the step's time follows
//! them); nothing of one client is ever in a step of another, which the caller guarantees by
//! giving an engine the requests of one session only.
//!
//! A request holds a lane from `open` to its `Release`. Its K/V lives in pages of
//! `SESSION_PAGE` (128) positions, reserved at `open` for every position it may write and named
//! by its row of a page table; a page belongs to one lane at a time and is zeroed when its lane
//! is released, before any other lane can be given it.
//!
//! A step is, in this order on the stream: the input block copied in, the decode graph of the
//! smallest bucket of rows that holds the live decode rows (one row per lane fed a token, in lane
//! order), the graph of the step's prompt chunk if it has one, the words copied out (and the
//! logits rows of the lanes in `Mode::Host` that have a row), the pages of the released lanes
//! zeroed, then every transient buffer zeroed. Decode rows go through every layer in GEMMs of
//! `gemm_rows` rows (choice G of the report), the K/V write into pages, and one decode attention
//! for all rows, each over its own pages up to its own position (the split-K of E3, P fixed per
//! GPU); a chunk goes through its own GEMMs, never shared with decode rows, at the 64-row bucket
//! that holds it, and the tensor-core prefill attention over its lane's pages.
//!
//! Batch invariance: every kernel's work on a row depends on that row's inputs alone; the decode
//! GEMMs run at a width that does not depend on how many rows are live (`DecodeGemm::Fixed`); a
//! prompt is cut into chunks at multiples of the chunk size from position 0, so each chunk's GEMM
//! shape follows the prompt alone. So a request's tokens and logits do not depend on its
//! neighbours, its lane, its rows or its pages: the tests check it bit for bit.
//!
//! Dense Qwen3 only, for now: the FFN of a layer is one call of the layer loop, which a batched
//! MoE FFN can replace.

use crate::arena::{Arena, Backing, Class, Frozen, Slice};
use crate::batch::Mode;
use crate::config::{self, Qwen3Config, Qwen3MoeConfig};
use crate::engine::Counts;
use crate::error::{format_err, Error, Result};
use crate::gpu::{DeviceBacking, Gpu, Graph, HostFloats, Kernel, Out};
use crate::launch;
use crate::ops::{as_bytes, attn_scale, inv_freq, split_state_bytes, CUBLAS_WORKSPACE};
use crate::st::{Safetensors, TensorSource, DEFAULT_FILE_CAP};
use crate::weights::{self, WeightSlices};
use crate::wipe::{wipe, Wiped};
use std::path::Path;
use x0ne_core_kernels::{
    SESSION_DUMMY_WORD, SESSION_NO_LANE, SESSION_NO_PAGE, SESSION_OP_DEVICE, SESSION_OP_HOST,
    SESSION_PAGE, SPLIT_BLOCK,
};

/// The word of a lane with no row in a step.
pub const DUMMY_WORD: u32 = SESSION_DUMMY_WORD;
/// The word of a lane whose logits row has no finite maximum (a NaN in it): its request has
/// failed; a further `Next` is refused, `Release` frees it.
pub const FAILED_WORD: u32 = 0xFFFF_FFFF;
/// Positions per page.
pub const PAGE: usize = SESSION_PAGE;
/// The most lanes an engine serves: the largest decode bucket.
pub const MAX_LANES: usize = 32;
/// Decode buckets: a step's decode rows run in the graph of the smallest one that holds them.
pub const DECODE_BUCKETS: [usize; 6] = [1, 2, 4, 8, 16, 32];
/// Rows of one prefill block of the tensor-core attention: chunk buckets are multiples of it.
pub const CHUNK_ALIGN: usize = 64;

/// The rows of a decode step's GEMMs. `Fixed`: every bucket's GEMMs run at the largest bucket's
/// rows, so that a row meets the same GEMM whatever the number of live rows (the
/// default). `PerBucket`: each bucket at its own rows, which cuBLAS computes with
/// other kernels: a row's bits then follow the bucket (a measure, never served).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeGemm {
    Fixed,
    PerBucket,
}

/// The public shape of a session engine: `lanes` requests at once, each of at most `max_ctx`
/// positions (a multiple of `PAGE`), `pages` pages of K/V shared by the lanes (0: as many as the
/// device holds, leaving `MARGIN` free), prompt chunks of `chunk` rows (64 times a power of two),
/// the decode GEMMs' rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionShape {
    pub lanes: usize,
    pub max_ctx: usize,
    pub pages: usize,
    pub chunk: usize,
    pub decode_gemm: DecodeGemm,
}

/// Device memory left free when `pages` is 0: for the driver, cuBLAS's lazily loaded kernels and
/// the graphs.
pub const MARGIN: u64 = 768 << 20;

/// What a lane does in a step. `Idle`: no row. `Next`: feed the lane's next token at its next
/// position, the host's or, with `None`, the argmax of its last row. `Release`: end its request
/// (a cancel too, between two chunks of its prompt); its pages are zeroed in this step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneOp {
    Idle,
    Next { host_token: Option<u32> },
    Release,
}

/// One chunk of a prompt: `tokens` at positions `offset..`, `offset` a multiple of the shape's
/// chunk, every chunk but the `last` one full. The last one gives the request its first token.
#[derive(Debug, Clone, Copy)]
pub struct ChunkIn<'a> {
    pub lane: usize,
    pub offset: usize,
    pub tokens: &'a [u32],
    pub last: bool,
}

/// One step's input: an op per lane, and at most one chunk, whose lane's op is `Idle`.
#[derive(Debug, Clone, Copy)]
pub struct StepIn<'a> {
    pub ops: &'a [LaneOp],
    pub chunk: Option<ChunkIn<'a>>,
}

/// One step's output: its index and a word per lane (`DUMMY_WORD` for a lane with no row). The
/// logits rows of the lanes in `Mode::Host` that had a row: `SessionEngine::logits`.
#[derive(Debug)]
pub struct StepOut<'a> {
    pub index: u64,
    pub words: &'a [u32],
    /// Decode rows of the step, and the bucket they ran in (0: none).
    pub rows: usize,
    pub bucket: usize,
    /// Rows of the step's chunk and the bucket its graph ran in (0: no chunk).
    pub chunk_rows: usize,
    pub chunk_bucket: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Free,
    /// Opened, between two chunks of its prompt (or before the first).
    Prefill,
    Decode,
    /// Its last row had no finite maximum.
    Failed,
}

#[derive(Debug, Clone, PartialEq)]
struct Lane {
    state: State,
    mode: Mode,
    /// The position of its next row.
    next: usize,
    /// Positions its pages hold.
    reserved: usize,
    pages: Vec<u32>,
}

impl Lane {
    fn free() -> Lane {
        Lane {
            state: State::Free,
            mode: Mode::Device,
            next: 0,
            reserved: 0,
            pages: Vec::new(),
        }
    }
}

/// Words of the input block (cuda/session.cu): W decode rows, a chunk of C rows, the table.
#[derive(Clone, Copy)]
struct Layout {
    w: usize,
    c: usize,
}

impl Layout {
    fn op(&self, r: usize) -> usize {
        r
    }
    fn lane(&self, r: usize) -> usize {
        self.w + r
    }
    fn pos(&self, r: usize) -> usize {
        2 * self.w + r
    }
    fn host(&self, r: usize) -> usize {
        3 * self.w + r
    }
    fn desc(&self) -> usize {
        4 * self.w
    }
    fn tokens(&self) -> usize {
        4 * self.w + 4
    }
    fn table(&self) -> usize {
        self.tokens() + self.c
    }
    fn words(&self, lanes: usize, table_stride: usize) -> usize {
        self.table() + lanes * table_stride
    }
}

/// Activations of `rows` rows through the layers.
struct Rows {
    residual: Slice,
    delta: Slice,
    normed: Slice,
    qkv: Slice,
    q: Slice,
    attn: Slice,
    gate_up: Slice,
    act: Slice,
}

/// Client buffers (all `Class::ClientData` but `inv_freq`). `kv` and `next_tok` carry a lane from
/// one step to the next; the others, from `input` to `attn_counter`, lie side by side in that
/// order and hold nothing past their step: each step ends by zeroing them, one span.
struct Bufs {
    inv_freq: Slice,
    /// `[page][layer][k|v][PAGE][kv_dim]` bf16.
    kv: Slice,
    /// The last word of each lane: the next token of a `Next` from the device.
    next_tok: Slice,
    input: Slice,
    dec_tokens: Slice,
    dec_lane: Slice,
    dec_pos: Slice,
    chunk_tokens: Slice,
    chunk_lane: Slice,
    chunk_pos: Slice,
    dec: Rows,
    chk: Rows,
    head_in: Slice,
    /// `[W + 1][vocab]` f32: the decode rows, then the chunk's last row.
    logits: Slice,
    argmax: Slice,
    /// W + 1 words: the decode rows', then the chunk's.
    words: Slice,
    workspace: Slice,
    attn_state: Slice,
    attn_counter: Slice,
}

fn u32_of(v: usize) -> u32 {
    u32::try_from(v).expect("checked at build: every size fits u32")
}

fn product(f: &[usize]) -> Option<usize> {
    f.iter().try_fold(1usize, |p, &x| p.checked_mul(x))
}

/// The decode buckets an engine of `lanes` lanes captures: every bucket up to the smallest one
/// that holds `lanes`.
pub fn decode_buckets(lanes: usize) -> Vec<usize> {
    let top = DECODE_BUCKETS
        .iter()
        .copied()
        .find(|&b| b >= lanes)
        .unwrap_or(MAX_LANES);
    DECODE_BUCKETS
        .iter()
        .copied()
        .filter(|&b| b <= top)
        .collect()
}

/// The chunk buckets of chunks of `chunk` rows: 64, 128, ... up to `chunk`.
pub fn chunk_buckets(chunk: usize) -> Vec<usize> {
    let mut v = Vec::new();
    let mut b = CHUNK_ALIGN;
    while b <= chunk {
        v.push(b);
        b *= 2;
    }
    v
}

/// The bucket of `n` rows: the smallest of `buckets` that holds them.
fn bucket_of(buckets: &[usize], n: usize) -> Option<usize> {
    buckets.iter().position(|&b| b >= n)
}

/// Positions a request of `prompt` tokens that asks for `max_tokens` tokens writes: its last
/// token comes from the row at position `prompt + max_tokens - 2`, which needs no K/V after it,
/// so `prompt + max_tokens - 1` positions. `None` for an empty prompt or no token.
pub fn positions_for(prompt: usize, max_tokens: usize) -> Option<usize> {
    if prompt == 0 || max_tokens == 0 {
        return None;
    }
    prompt.checked_add(max_tokens - 1)
}

fn check_shape(s: SessionShape) -> Result<()> {
    if s.lanes == 0 || s.lanes > MAX_LANES {
        return format_err(format!(
            "session shape: {} lanes, 1 to {MAX_LANES}",
            s.lanes
        ));
    }
    if s.max_ctx == 0 || !s.max_ctx.is_multiple_of(PAGE) {
        return format_err(format!(
            "session shape: max_ctx {} is not a positive multiple of {PAGE}",
            s.max_ctx
        ));
    }
    if s.chunk < CHUNK_ALIGN
        || !s.chunk.is_multiple_of(CHUNK_ALIGN)
        || !(s.chunk / CHUNK_ALIGN).is_power_of_two()
        || s.chunk > 4096
    {
        return format_err(format!(
            "session shape: a chunk of {} rows is not 64 times a power of two, at most 4096",
            s.chunk
        ));
    }
    Ok(())
}

fn check_config(c: &Qwen3Config, s: SessionShape) -> Result<()> {
    if c.head_dim != x0ne_core_kernels::HEAD_DIM {
        return format_err(format!(
            "head_dim {}: kernels are built for {}",
            c.head_dim,
            x0ne_core_kernels::HEAD_DIM
        ));
    }
    if !c.hidden_size.is_multiple_of(8) {
        return format_err("hidden_size is not a multiple of 8");
    }
    if s.max_ctx > c.max_position_embeddings {
        return format_err(format!(
            "max_ctx {} past the model's {} positions",
            s.max_ctx, c.max_position_embeddings
        ));
    }
    if c.num_key_value_heads == 0 || !c.num_attention_heads.is_multiple_of(c.num_key_value_heads) {
        return format_err("q heads are not a multiple of the kv heads");
    }
    let page_stride = product(&[c.num_hidden_layers, 2, PAGE, c.kv_dim()]);
    let big = [
        Some(c.vocab_size),
        Some(c.hidden_size),
        product(&[c.intermediate_size, 2]),
        Some(c.qkv_rows()),
        page_stride,
        product(&[MAX_LANES + 1, c.vocab_size]),
        product(&[s.max_ctx, c.kv_dim()]),
    ];
    if !big
        .iter()
        .all(|x| x.is_some_and(|v| u32::try_from(v).is_ok()))
    {
        return format_err("a dimension of the session engine exceeds u32");
    }
    Ok(())
}

/// The host's book of the lanes and pages: which lane holds which request, in which state, at
/// which position, with which pages; which pages are free. Every check of a caller's step and
/// every change after a step is here, with no GPU: a page belongs to at most one lane, a lane's
/// pages hold its positions, a released lane's pages go back to the free list, a refused call
/// changes nothing (unit tests below).
#[derive(Debug, Clone, PartialEq)]
struct Book {
    lanes: Vec<Lane>,
    /// Free pages, the next one handed out last.
    free: Vec<u32>,
    pages: usize,
    max_ctx: usize,
    chunk: usize,
    vocab: usize,
}

impl Book {
    fn new(lanes: usize, pages: usize, max_ctx: usize, chunk: usize, vocab: usize) -> Book {
        Book {
            lanes: vec![Lane::free(); lanes],
            free: (0..u32_of(pages)).rev().collect(),
            pages,
            max_ctx,
            chunk,
            vocab,
        }
    }

    fn reset(&mut self) {
        self.lanes.iter_mut().for_each(|l| *l = Lane::free());
        self.free = (0..u32_of(self.pages)).rev().collect();
    }

    /// Reorders the free pages by a permutation drawn from `seed` (the tests' page placements).
    #[cfg(feature = "fault-hooks")]
    fn permute_free(&mut self, seed: u64) {
        let mut s = seed;
        let n = self.free.len();
        for i in (1..n).rev() {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let j = ((s >> 33) as usize) % (i + 1);
            self.free.swap(i, j);
        }
    }

    /// The lowest free lane, if a request of `positions` positions can be opened now: a lane is
    /// free, `positions` is 1 to `max_ctx`, and enough pages are free. What an admission asks
    /// before `open`; no GPU work.
    fn can_open(&self, positions: usize) -> Option<usize> {
        if positions == 0 || positions > self.max_ctx || positions.div_ceil(PAGE) > self.free.len()
        {
            return None;
        }
        self.lanes.iter().position(|l| l.state == State::Free)
    }

    /// Opens a request of `positions` positions (`positions_for`) on free lane `lane`: reserves
    /// its pages, every one zero (a page is zeroed when its lane is released, and at build).
    /// Refused, with nothing changed: a lane that is not free or not one, no position, more than
    /// `max_ctx`, more pages than are free.
    fn open(&mut self, lane: usize, positions: usize, mode: Mode) -> Result<()> {
        if lane >= self.lanes.len() {
            return format_err(format!("lane {lane} of {}", self.lanes.len()));
        }
        if self.lanes[lane].state != State::Free {
            return format_err(format!("lane {lane} is not free"));
        }
        if positions == 0 || positions > self.max_ctx {
            return format_err(format!(
                "a request of {positions} positions: 1 to {}",
                self.max_ctx
            ));
        }
        let need = positions.div_ceil(PAGE);
        if need > self.free.len() {
            return format_err(format!(
                "a request of {positions} positions needs {need} pages, {} free",
                self.free.len()
            ));
        }
        let at = self.free.len() - need;
        let mut pages: Vec<u32> = self.free.split_off(at);
        pages.reverse();
        self.lanes[lane] = Lane {
            state: State::Prefill,
            mode,
            next: 0,
            reserved: positions,
            pages,
        };
        Ok(())
    }

    /// The caller's step against the lanes; nothing is changed.
    fn check_step(&self, input: &StepIn) -> Result<Plan> {
        let lanes = self.lanes.len();
        let vocab = self.vocab;
        if input.ops.len() != lanes {
            return format_err(format!("{} ops for {lanes} lanes", input.ops.len()));
        }
        let mut plan = Plan {
            rows: Vec::new(),
            released: Vec::new(),
            chunk: None,
        };
        for (k, op) in input.ops.iter().enumerate() {
            let l = &self.lanes[k];
            match *op {
                LaneOp::Idle => {}
                LaneOp::Next { host_token } => {
                    match l.state {
                        State::Decode => {}
                        State::Failed => {
                            return format_err(format!(
                                "lane {k} failed (its last row had no finite maximum): release it"
                            ))
                        }
                        State::Free => return format_err(format!("Next on free lane {k}")),
                        State::Prefill => {
                            return format_err(format!("Next on lane {k} before its last chunk"))
                        }
                    }
                    if host_token.is_some_and(|t| t as usize >= vocab) {
                        return format_err(format!(
                            "lane {k}: a host token outside the vocabulary of {vocab}"
                        ));
                    }
                    if l.next >= l.reserved {
                        return format_err(format!(
                            "lane {k}: a row at position {} past its {} positions",
                            l.next, l.reserved
                        ));
                    }
                    plan.rows.push(k);
                }
                LaneOp::Release => {
                    if l.state == State::Free {
                        return format_err(format!("Release of free lane {k}"));
                    }
                    plan.released.push(k);
                }
            }
        }
        if let Some(c) = &input.chunk {
            let p = self.chunk;
            if c.lane >= lanes {
                return format_err(format!("a chunk for lane {} of {lanes}", c.lane));
            }
            if input.ops[c.lane] != LaneOp::Idle {
                return format_err(format!("lane {}: a chunk and an op in one step", c.lane));
            }
            let n = c.tokens.len();
            if n == 0 || n > p || (!c.last && n != p) {
                return format_err(format!(
                    "a chunk of {n} tokens: 1 to {p}, and {p} but for the last one"
                ));
            }
            if !c.offset.is_multiple_of(p) {
                return format_err(format!(
                    "a chunk at offset {}, not a multiple of {p}",
                    c.offset
                ));
            }
            let l = &self.lanes[c.lane];
            if l.state != State::Prefill || l.next != c.offset {
                return format_err(format!(
                    "a chunk at offset {} for lane {}, which does not continue its prompt there",
                    c.offset, c.lane
                ));
            }
            let end = c.offset + n;
            if end > l.reserved || (!c.last && end >= l.reserved) {
                return format_err(format!(
                    "lane {}: a chunk to position {end} past its {} positions",
                    c.lane, l.reserved
                ));
            }
            if c.tokens.iter().any(|&t| t as usize >= vocab) {
                return format_err(format!("a chunk token outside the vocabulary of {vocab}"));
            }
            plan.chunk = Some((c.lane, n, c.last));
        }
        Ok(plan)
    }

    /// The lanes after a step that ran, `words` the step's word per lane.
    fn apply(&mut self, plan: &Plan, words: &[u32]) {
        let vocab = self.vocab;
        for &k in &plan.rows {
            self.lanes[k].next += 1;
            if words[k] as usize >= vocab {
                self.lanes[k].state = State::Failed;
            }
        }
        if let Some((k, n, last)) = plan.chunk {
            let l = &mut self.lanes[k];
            l.next += n;
            if last {
                l.state = if words[k] as usize >= vocab {
                    State::Failed
                } else {
                    State::Decode
                };
            }
        }
        for &k in &plan.released {
            let l = std::mem::replace(&mut self.lanes[k], Lane::free());
            // Handed out again lowest-numbered first: the free list keeps its order.
            self.free.extend(l.pages.iter().rev());
        }
    }
}

/// Lanes of a dense Qwen3 model on one GPU, stepped together.
pub struct SessionEngine {
    // Dropped before the arena and the device: they replay into it or copy from it.
    decode: Vec<Graph>,
    chunk_mid: Option<Graph>,
    chunk_last: Vec<Graph>,
    host_words: Option<HostFloats>,
    host_rows: Option<HostFloats>,
    host_head: Option<HostFloats>,
    /// The words of the last step, per lane.
    words: Wiped<u32>,
    /// The input block, built on the host and zeroed once copied.
    block: Wiped<u32>,
    /// Where each lane's logits row of the last step is: decode row r, or the head row.
    row_at: Vec<Option<RowAt>>,
    /// Rows the last step copied into `host_rows`, and whether it copied the head row.
    host_rows_held: usize,
    host_head_held: bool,
    poisoned: bool,
    shape: SessionShape,
    buckets: Vec<usize>,
    chunk_buckets: Vec<usize>,
    /// The width W of the input block and of the decode buffers: the largest bucket.
    w: usize,
    table_stride: usize,
    page_stride: usize,
    pages: usize,
    cfg: Qwen3Config,
    book: Book,
    index: u64,
    splits: u32,
    decode_kernel: Kernel,
    #[cfg(feature = "fault-hooks")]
    reverse_rows: bool,
    gpu: Gpu,
    arena: Arena<Frozen<DeviceBacking>>,
    w8: WeightSlices,
    b: Bufs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RowAt {
    Decode(usize),
    Head,
}

/// What a checked step does.
struct Plan {
    /// The lanes fed a token, in row order.
    rows: Vec<usize>,
    released: Vec<usize>,
    /// The chunk's lane, its rows, last.
    chunk: Option<(usize, usize, bool)>,
}

impl SessionEngine {
    /// `build` from a model directory (config.json and safetensors).
    pub fn load(model_dir: &Path, shape: SessionShape) -> Result<SessionEngine> {
        let (cfg, moe) =
            config::read_any(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
        if moe.is_some() {
            return format_err("the session batch serves dense models only, for now");
        }
        check_shape(shape)?;
        let src = Safetensors::open_dir(model_dir, DEFAULT_FILE_CAP)?;
        SessionEngine::build(cfg, moe, &src, shape)
    }

    /// Checks the model and the shape, plans the arena (the pages last: as many as fit when the
    /// shape asks for 0), refuses one that does not fit the device's free memory before
    /// allocating it, uploads the weights, and captures every decode and chunk graph on zeroed
    /// client buffers, which it zeroes again.
    pub fn build(
        cfg: Qwen3Config,
        moe: Option<Qwen3MoeConfig>,
        src: &impl TensorSource,
        shape: SessionShape,
    ) -> Result<SessionEngine> {
        if moe.is_some() {
            return format_err("the session batch serves dense models only, for now");
        }
        check_shape(shape)?;
        weights::check(&cfg, src)?;
        check_config(&cfg, shape)?;
        let gpu = Gpu::new()?;
        let plan = gpu.session_plan(cfg.num_attention_heads, cfg.num_key_value_heads)?;
        let (decode_kernel, splits) = (plan.kernel, plan.splits);
        let buckets = decode_buckets(shape.lanes);
        let w = *buckets.last().expect("one bucket at least");
        let chunk_buckets = chunk_buckets(shape.chunk);
        let table_stride = shape.max_ctx / PAGE;
        let page_stride = cfg.num_hidden_layers * 2 * PAGE * cfg.kv_dim();
        let page_bytes = page_stride as u64 * 2;
        let layout = Layout { w, c: shape.chunk };
        let block_words = layout.words(shape.lanes, table_stride);

        // Everything but the pages, then the pages from what is left.
        let plan = |pages: usize| -> Result<(Arena<crate::arena::Building>, WeightSlices, Bufs)> {
            let mut a = Arena::new();
            let w8 = weights::plan(&cfg, &mut a)?;
            let b = plan_bufs(&cfg, shape, w, splits, block_words, pages, &mut a)?;
            Ok((a, w8, b))
        };
        let base = plan(0)?.0.planned_bytes();
        let free_now = gpu.mem_info()?.0;
        let pages = match shape.pages {
            0 => {
                let left = free_now.saturating_sub(base).saturating_sub(MARGIN);
                usize::try_from(left / page_bytes).unwrap_or(usize::MAX)
            }
            n => n,
        };
        if pages == 0 || pages >= SESSION_NO_PAGE as usize {
            return Err(Error::Gpu(format!(
                "session shape does not fit: {pages} pages of {page_bytes} bytes"
            )));
        }
        let (a, w8, b) = plan(pages)?;
        let need = a.planned_bytes();
        if need > free_now {
            return Err(Error::Gpu(format!(
                "session shape does not fit: {need} bytes, {free_now} free"
            )));
        }
        let mut arena = a.freeze(|len| gpu.allocate(len))?;
        weights::upload(&cfg, src, &w8, &mut arena)?;
        arena.write(
            b.inv_freq,
            0,
            as_bytes(&inv_freq(cfg.head_dim, cfg.rope_theta as f32)?),
        )?;
        arena.scrub_client_data()?;
        // SAFETY: a CUBLAS_WORKSPACE-byte client slice of the arena, which the engine drops
        // after the Gpu's handle has no GEMM left (field order, `Gpu::drop` synchronizes).
        unsafe { gpu.set_cublas_workspace(arena.ptr(b.workspace)?, CUBLAS_WORKSPACE)? };
        let host_words = gpu.host_floats(w + 1)?;
        let host_rows = gpu.host_floats(w * cfg.vocab_size)?;
        let host_head = gpu.host_floats(cfg.vocab_size)?;
        let mut e = SessionEngine {
            decode: Vec::new(),
            chunk_mid: None,
            chunk_last: Vec::new(),
            host_words: Some(host_words),
            host_rows: Some(host_rows),
            host_head: Some(host_head),
            words: Wiped::zeroed(shape.lanes),
            block: Wiped::zeroed(block_words),
            row_at: vec![None; shape.lanes],
            host_rows_held: 0,
            host_head_held: false,
            poisoned: true,
            shape,
            buckets,
            chunk_buckets,
            w,
            table_stride,
            page_stride,
            pages,
            book: Book::new(
                shape.lanes,
                pages,
                shape.max_ctx,
                shape.chunk,
                cfg.vocab_size,
            ),
            cfg,
            index: 0,
            splits,
            decode_kernel,
            #[cfg(feature = "fault-hooks")]
            reverse_rows: false,
            gpu,
            arena,
            w8,
            b,
        };
        e.capture()?;
        Ok(e)
    }

    pub fn shape(&self) -> SessionShape {
        self.shape
    }

    pub fn config(&self) -> &Qwen3Config {
        &self.cfg
    }

    /// Pages of the engine, and pages no lane holds.
    pub fn pages(&self) -> (usize, usize) {
        (self.book.pages, self.book.free.len())
    }

    /// Bytes of one page (every layer's K and V of `PAGE` positions).
    pub fn page_bytes(&self) -> u64 {
        self.page_stride as u64 * 2
    }

    /// P of the decode attention: fixed per GPU and model, whatever the rows.
    pub fn splits(&self) -> u32 {
        self.splits
    }

    /// The decode GEMMs' rows for decode bucket `bucket`.
    pub fn gemm_rows(&self, bucket: usize) -> usize {
        match self.shape.decode_gemm {
            DecodeGemm::Fixed => self.w,
            DecodeGemm::PerBucket => bucket,
        }
    }

    pub fn decode_buckets(&self) -> &[usize] {
        &self.buckets
    }

    pub fn chunk_buckets(&self) -> &[usize] {
        &self.chunk_buckets
    }

    /// Whether `lane` is free (no request).
    pub fn lane_free(&self, lane: usize) -> bool {
        self.book
            .lanes
            .get(lane)
            .is_some_and(|l| l.state == State::Free)
    }

    /// The pages `lane` holds, in position order.
    pub fn lane_pages(&self, lane: usize) -> Option<&[u32]> {
        self.book.lanes.get(lane).map(|l| &l.pages[..])
    }

    /// The lowest free lane, if a request of `positions` positions can be opened now: a lane is
    /// free, `positions` is 1 to `max_ctx`, and enough pages are free. What an admission asks
    /// before `open`; no GPU work.
    pub fn can_open(&self, positions: usize) -> Option<usize> {
        self.book.can_open(positions)
    }

    /// Opens a request of `positions` positions (`positions_for`) on free lane `lane`: reserves
    /// its pages, every one zero (a page is zeroed when its lane is released, and at build).
    /// Refused, with nothing changed: a lane that is not free or not one, no position, more than
    /// `max_ctx`, more pages than are free.
    pub fn open(&mut self, lane: usize, positions: usize, mode: Mode) -> Result<()> {
        self.refuse_poisoned()?;
        self.book.open(lane, positions, mode)
    }

    /// Runs one step. A caller's error (ops of another length, a `Next` on a lane with no
    /// request in decode, a chunk that does not continue its lane's prompt, a row past the
    /// lane's positions, a token outside the vocabulary) is refused before any GPU work and
    /// changes nothing. A failure on the GPU zeroes the client data and poisons the engine.
    pub fn step(&mut self, input: &StepIn) -> Result<StepOut<'_>> {
        self.step_launched(input, || {})
    }

    /// `step`, which calls `launched` once the step is submitted: its block written to the
    /// device and every graph of the step queued on the stream, before anything waits for the
    /// device to run them. A caller that holds a lock from its look at a request
    /// to the launch of the step that holds it lets it go there, not after the step's run.
    /// Not called when the step is refused (an engine poisoned, a caller's error), before
    /// anything is written or queued. Called once otherwise, as soon as the submission returns,
    /// whether it queued every graph or failed part way (a graph queued, the next refused):
    /// before anything waits for the device, and before a failed step is scrubbed. The step's
    /// error, if any, comes after the call.
    pub fn step_launched(
        &mut self,
        input: &StepIn,
        launched: impl FnOnce(),
    ) -> Result<StepOut<'_>> {
        self.refuse_poisoned()?;
        let plan = self.check_step(input)?;
        self.fill_block(input, &plan);
        let ran = self.run(&plan, launched);
        wipe(&mut self.block[..]);
        if let Err(e) = ran {
            self.fail();
            return Err(e);
        }
        let (rows, bucket) = match plan.rows.len() {
            0 => (0, 0),
            n => (
                n,
                self.buckets[bucket_of(&self.buckets, n).expect("checked")],
            ),
        };
        let (chunk_rows, chunk_bucket) = match plan.chunk {
            Some((_, n, last)) => (n, self.chunk_bucket(n, last)),
            None => (0, 0),
        };
        self.apply(&plan);
        Ok(StepOut {
            index: self.index - 1,
            words: &self.words[..],
            rows,
            bucket,
            chunk_rows,
            chunk_bucket,
        })
    }

    /// The logits row of `lane` from the last step, if the lane is in `Mode::Host` and had a
    /// row in it (a decode row, or its prompt's last chunk).
    pub fn logits(&self, lane: usize) -> Option<&[f32]> {
        let v = self.cfg.vocab_size;
        match self.row_at.get(lane).copied().flatten()? {
            RowAt::Decode(r) => self
                .host_rows
                .as_ref()?
                .waited()
                .map(|x| &x[r * v..(r + 1) * v]),
            RowAt::Head => self.host_head.as_ref()?.waited(),
        }
    }

    /// Ends every request: zeroes the arena's client data and the page-locked buffers, frees
    /// every lane and page. The way out of a poisoned engine.
    pub fn scrub_all(&mut self) -> Result<()> {
        self.poisoned = true;
        self.scrub_device()?;
        self.reset();
        self.poisoned = false;
        Ok(())
    }

    /// True when every client byte of the arena (pages, next tokens, transients) reads back as
    /// zero: what the engine holds when no lane is open.
    pub fn client_data_is_clear(&self) -> Result<bool> {
        self.regions_zero(&[])
    }

    /// True when every transient buffer reads back as zero: everything of the client data but
    /// the pages and the next tokens, which a step carries to the next one.
    pub fn transients_are_zero(&self) -> Result<bool> {
        self.regions_zero(&[self.b.kv.offset(), self.b.next_tok.offset()])
    }

    /// The pages that hold a byte other than zero.
    pub fn nonzero_pages(&self) -> Result<Vec<u32>> {
        let pb = self.page_bytes();
        let mut buf = Wiped::<u8>::zeroed(pb as usize);
        let mut out = Vec::new();
        for p in 0..self.pages {
            self.arena.read(self.b.kv, p as u64 * pb, &mut buf[..])?;
            if buf.iter().any(|&x| x != 0) {
                out.push(u32_of(p));
            }
        }
        Ok(out)
    }

    /// True when the page-locked buffers that carry client data hold none.
    pub fn host_buffers_are_clear(&self) -> bool {
        let zero = |h: &Option<HostFloats>| h.as_ref().is_some_and(HostFloats::is_zero);
        self.gpu.staging_is_zero()
            && self.block.iter().all(|&w| w == 0)
            && zero(&self.host_words)
            && zero(&self.host_rows)
            && zero(&self.host_head)
    }

    pub fn describe(&self) -> String {
        let g = &self.gpu;
        let nodes = |v: &[Graph]| v.iter().map(Graph::nodes).collect::<Vec<_>>();
        format!(
            "{} (cc {}.{}, {} SMs, cubin {}), driver {}, cuBLAS {}; session: {} lanes, max_ctx {}, \
             {} pages of {} bytes, chunk {}, decode buckets {:?} (GEMM rows {:?}, {:?}), chunk \
             buckets {:?}, decode attention P {}, decode graph nodes {:?}, chunk graph nodes {} + \
             {:?}, arena {} bytes",
            g.name,
            g.cc.0,
            g.cc.1,
            g.sms,
            g.arch,
            g.driver_version,
            g.cublas_version,
            self.shape.lanes,
            self.shape.max_ctx,
            self.pages,
            self.page_bytes(),
            self.shape.chunk,
            self.buckets,
            self.buckets
                .iter()
                .map(|&b| self.gemm_rows(b))
                .collect::<Vec<_>>(),
            self.shape.decode_gemm,
            self.chunk_buckets,
            self.splits,
            nodes(&self.decode),
            self.chunk_mid.as_ref().map_or(0, Graph::nodes),
            nodes(&self.chunk_last),
            Backing::len(self.arena.backing()),
        )
    }

    /// Driver calls made through this engine's context so far.
    pub fn counts(&self) -> Counts {
        self.gpu.counts()
    }

    /// Bytes of device memory free now.
    pub fn device_free_bytes(&self) -> Result<u64> {
        Ok(self.gpu.mem_info()?.0)
    }

    /// With `on`, the decode rows of each step go in reverse lane order: a request's rows sit
    /// at other indices of the GEMMs and kernels. Only with the `fault-hooks` feature, for the
    /// tests of row-index invariance.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn reverse_rows(&mut self, on: bool) {
        self.reverse_rows = on;
    }

    /// Reorders the free pages by a permutation drawn from `seed`: the next requests get other
    /// pages. Only with the `fault-hooks` feature, for the tests of page-placement invariance.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn permute_free_pages(&mut self, seed: u64) {
        self.book.permute_free(seed);
    }

    /// Fills every page no lane holds with NaN. Only with the `fault-hooks` feature, for the
    /// poisoned-neighbour tests: a kernel that reads a page its row does not own turns NaN.
    /// `scrub_all` (or the release path for the lane's own pages) zeroes them again; a page
    /// handed to `open` must be zero, so the test scrubs before it opens.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn poison_free_pages(&mut self) -> Result<()> {
        let pb = self.page_bytes();
        for &p in &self.book.free {
            let at = self.arena.addr(self.b.kv, p as u64 * pb)?;
            // SAFETY: one page of the K/V slice of the arena, page_bytes long (a multiple of 4).
            unsafe { self.gpu.memset_u32(at, 0x7FC0_7FC0, (pb / 4) as usize)? };
        }
        self.gpu.sync()
    }

    /// Fills rows `rows` of page `page` (positions within the page), in every layer, with NaN in
    /// K, in V, or in both. Only with the `fault-hooks` feature, for the tests of a lane whose K or
    /// V turns NaN on part of its positions (a block of 32 keys whose K is all NaN must fail its
    /// lane as a NaN in V does).
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn fill_page_nan_rows(
        &mut self,
        page: u32,
        rows: std::ops::Range<usize>,
        k: bool,
        v: bool,
    ) -> Result<()> {
        if page as usize >= self.pages || rows.start >= rows.end || rows.end > PAGE {
            return format_err(format!(
                "page {page} rows {rows:?}: {} pages of {PAGE} rows",
                self.pages
            ));
        }
        let row = (self.cfg.kv_dim() * 2) as u64;
        let plane = PAGE as u64 * row;
        for layer in 0..self.cfg.num_hidden_layers as u64 {
            for (half, on) in [(0u64, k), (1, v)] {
                if !on {
                    continue;
                }
                let at = self.arena.addr(
                    self.b.kv,
                    page as u64 * self.page_bytes()
                        + (2 * layer + half) * plane
                        + rows.start as u64 * row,
                )?;
                let n = (rows.len() as u64 * row / 4) as usize;
                // SAFETY: rows of one plane of one layer of one page of the K/V slice, inside it.
                unsafe { self.gpu.memset_u32(at, 0x7FC0_7FC0, n)? };
            }
        }
        self.gpu.sync()
    }

    /// Points entry `index` of lane `lane`'s page table at `page`, which may lie past the pool;
    /// the book is otherwise unchanged. Only with the `fault-hooks` feature, for the test that the
    /// kernels refuse a page word past the pool (they read and write nothing through it and the
    /// lane's word is the failed word). The lane must not be released afterwards: `scrub_all`
    /// resets the book.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn corrupt_lane_page(&mut self, lane: usize, index: usize, page: u32) -> Result<()> {
        match self
            .book
            .lanes
            .get_mut(lane)
            .and_then(|l| l.pages.get_mut(index))
        {
            Some(p) => {
                *p = page;
                Ok(())
            }
            None => format_err(format!("lane {lane} has no page {index}")),
        }
    }

    fn refuse_poisoned(&self) -> Result<()> {
        if self.poisoned {
            return Err(Error::Gpu(
                "the session engine is poisoned: a step or a zeroing of client data failed; \
                 nothing runs until `scrub_all` has zeroed it again"
                    .into(),
            ));
        }
        Ok(())
    }

    fn chunk_bucket(&self, rows: usize, last: bool) -> usize {
        if last {
            self.chunk_buckets[bucket_of(&self.chunk_buckets, rows).expect("checked")]
        } else {
            self.shape.chunk
        }
    }

    fn check_step(&self, input: &StepIn) -> Result<Plan> {
        #[allow(unused_mut)]
        let mut plan = self.book.check_step(input)?;
        #[cfg(feature = "fault-hooks")]
        if self.reverse_rows {
            plan.rows.reverse();
        }
        Ok(plan)
    }

    fn fill_block(&mut self, input: &StepIn, plan: &Plan) {
        let l = Layout {
            w: self.w,
            c: self.shape.chunk,
        };
        let blk = &mut self.block;
        wipe(&mut blk[..]);
        for r in 0..self.w {
            blk[l.lane(r)] = SESSION_NO_LANE;
        }
        for (r, &k) in plan.rows.iter().enumerate() {
            let LaneOp::Next { host_token } = input.ops[k] else {
                continue;
            };
            blk[l.op(r)] = match host_token {
                Some(_) => SESSION_OP_HOST,
                None => SESSION_OP_DEVICE,
            };
            blk[l.lane(r)] = u32_of(k);
            blk[l.pos(r)] = u32_of(self.book.lanes[k].next);
            blk[l.host(r)] = host_token.unwrap_or(0);
        }
        match &input.chunk {
            Some(c) => {
                blk[l.desc()] = u32_of(c.lane);
                blk[l.desc() + 1] = u32_of(c.offset);
                blk[l.desc() + 2] = u32_of(c.tokens.len());
                blk[l.desc() + 3] = u32::from(c.last);
                blk[l.tokens()..l.tokens() + c.tokens.len()].copy_from_slice(c.tokens);
            }
            None => blk[l.desc()] = SESSION_NO_LANE,
        }
        let t0 = l.table();
        for (k, lane) in self.book.lanes.iter().enumerate() {
            let row = &mut blk[t0 + k * self.table_stride..t0 + (k + 1) * self.table_stride];
            row.fill(SESSION_NO_PAGE);
            row[..lane.pages.len()].copy_from_slice(&lane.pages);
        }
    }

    /// A step's submission: its block written to the device, then its graphs launched on the
    /// stream, the decode rows' then the chunk's. Nothing here waits for them or scrubs. An error
    /// stops it part way, with what it launched before still queued.
    fn submit(&mut self, plan: &Plan) -> Result<()> {
        self.arena
            .write(self.b.input, 0, as_bytes(&self.block[..]))?;
        if !plan.rows.is_empty() {
            let i = bucket_of(&self.buckets, plan.rows.len())
                .ok_or_else(|| Error::Gpu("more decode rows than buckets".into()))?;
            let g = &self.decode[i];
            // SAFETY: the graph was captured on this engine's arena, which lives as long as it.
            unsafe { self.gpu.launch_graph(g)? };
        }
        if let Some((_, n, last)) = plan.chunk {
            let g = if last {
                let i = bucket_of(&self.chunk_buckets, n)
                    .ok_or_else(|| Error::Gpu("a chunk past the buckets".into()))?;
                &self.chunk_last[i]
            } else {
                self.chunk_mid
                    .as_ref()
                    .ok_or_else(|| Error::Gpu("no chunk graph".into()))?
            };
            // SAFETY: as above.
            unsafe { self.gpu.launch_graph(g)? };
        }
        Ok(())
    }

    /// The GPU part of a step: its submission (`submit`), `launched`, the words and rows out, the
    /// released pages zeroed, the transients zeroed. `launched` is called once `submit` returns,
    /// whether it queued every graph or failed part way, so that a submission's error never
    /// holds its caller for what follows it: a wait for the device, or the scrub of a failed
    /// step (`fail`, in `step_launched`).
    fn run(&mut self, plan: &Plan, launched: impl FnOnce()) -> Result<()> {
        let submitted = self.submit(plan);
        // The step is submitted, or its submission stopped part way: nothing has waited for
        // what it queued yet, and nothing is scrubbed.
        launched();
        submitted?;
        let v = self.cfg.vocab_size;
        let modes: Vec<Mode> = self.book.lanes.iter().map(|l| l.mode).collect();
        let host = |k: usize| modes[k] == Mode::Host;
        let rows_out = plan.rows.iter().any(|&k| host(k));
        let head_out = plan.chunk.is_some_and(|(k, _, last)| last && host(k));
        let hw = self
            .host_words
            .as_mut()
            .ok_or_else(|| Error::Gpu("host words gone".into()))?;
        hw.fetch(&self.arena, self.b.words, 0, self.w + 1)?;
        // Rows of an earlier step that this one does not overwrite are zeroed first: the host
        // buffers never keep a row past the step after the one that copied it.
        let n_rows = if rows_out { plan.rows.len() } else { 0 };
        let hr = self
            .host_rows
            .as_mut()
            .ok_or_else(|| Error::Gpu("host rows gone".into()))?;
        if self.host_rows_held > n_rows {
            hr.zero()?;
        }
        if n_rows > 0 {
            hr.fetch(&self.arena, self.b.logits, 0, n_rows * v)?;
        }
        self.host_rows_held = n_rows;
        let hh = self
            .host_head
            .as_mut()
            .ok_or_else(|| Error::Gpu("host head gone".into()))?;
        if self.host_head_held && !head_out {
            hh.zero()?;
        }
        if head_out {
            hh.fetch(&self.arena, self.b.logits, (self.w * v * 4) as u64, v)?;
        }
        self.host_head_held = head_out;
        // The pages of the released lanes and their next tokens, zeroed on the stream after the
        // step's graphs, before the zeroing of the transients, which synchronizes.
        let pb = self.page_bytes();
        for &k in &plan.released {
            for &p in &self.book.lanes[k].pages {
                let at = self.arena.addr(self.b.kv, p as u64 * pb)?;
                // SAFETY: one page of the K/V slice of the arena, page_bytes long (a multiple
                // of 4).
                unsafe { self.gpu.memset_u32(at, 0, (pb / 4) as usize)? };
            }
            let at = self.arena.addr(self.b.next_tok, k as u64 * 4)?;
            // SAFETY: lane k's word of the next tokens.
            unsafe { self.gpu.memset_u32(at, 0, 1)? };
        }
        let words = self
            .host_words
            .as_ref()
            .ok_or_else(|| Error::Gpu("host words gone".into()))?
            .values()?;
        wipe(&mut self.words[..]);
        self.words.iter_mut().for_each(|w| *w = DUMMY_WORD);
        self.row_at.iter_mut().for_each(|r| *r = None);
        for (r, &k) in plan.rows.iter().enumerate() {
            self.words[k] = words[r].to_bits();
            if host(k) {
                self.row_at[k] = Some(RowAt::Decode(r));
            }
        }
        if let Some((k, _, true)) = plan.chunk {
            self.words[k] = words[self.w].to_bits();
            if host(k) {
                self.row_at[k] = Some(RowAt::Head);
            }
        }
        if rows_out {
            self.host_rows
                .as_ref()
                .ok_or_else(|| Error::Gpu("host rows gone".into()))?
                .values()?;
        }
        if head_out {
            self.host_head
                .as_ref()
                .ok_or_else(|| Error::Gpu("host head gone".into()))?
                .values()?;
        }
        self.arena
            .zero_client_span(self.b.input, self.b.attn_counter)?;
        self.gpu.zero_staging()
    }

    /// The lanes after a step that ran.
    fn apply(&mut self, plan: &Plan) {
        self.book.apply(plan, &self.words);
        for &k in &plan.released {
            self.row_at[k] = None;
        }
        self.index += 1;
    }

    fn reset(&mut self) {
        self.book.reset();
        self.row_at.iter_mut().for_each(|r| *r = None);
        self.index = 0;
    }

    /// A step that failed or panicked: everything zeroed if it can be, every request dropped,
    /// the engine poisoned.
    fn fail(&mut self) {
        let _ = self.scrub_device();
        self.reset();
        self.poisoned = true;
    }

    /// Zeroes the arena's client data, the staging memory and the host buffers. Poisoned until
    /// it has succeeded.
    fn scrub_device(&mut self) -> Result<()> {
        self.poisoned = true;
        let mut first = self.arena.scrub_client_data().err();
        if let Err(e) = self.gpu.zero_staging() {
            first.get_or_insert(e);
        }
        wipe(&mut self.block[..]);
        wipe(&mut self.words[..]);
        self.host_rows_held = 0;
        self.host_head_held = false;
        for h in [
            &mut self.host_words,
            &mut self.host_rows,
            &mut self.host_head,
        ]
        .into_iter()
        .flatten()
        {
            if let Err(e) = h.zero() {
                first.get_or_insert(e);
            }
        }
        match first {
            Some(e) => Err(e),
            None => {
                self.poisoned = false;
                Ok(())
            }
        }
    }

    fn regions_zero(&self, skip: &[u64]) -> Result<bool> {
        const STEP: u64 = 64 << 20;
        let mut buf = Wiped::<u8>::zeroed(STEP as usize);
        for r in self
            .arena
            .regions()
            .iter()
            .filter(|r| r.class == Class::ClientData && !skip.contains(&r.offset))
        {
            let mut at = 0;
            while at < r.len {
                let n = STEP.min(r.len - at);
                self.arena
                    .backing()
                    .read(r.offset + at, &mut buf[..n as usize])?;
                if buf[..n as usize].iter().any(|&b| b != 0) {
                    return Ok(false);
                }
                at += n;
            }
        }
        Ok(true)
    }

    /// The block of a step at rest: no row, no chunk, every page word `SESSION_NO_PAGE`.
    fn rest_block(&self) -> Vec<u32> {
        let l = Layout {
            w: self.w,
            c: self.shape.chunk,
        };
        let mut blk = vec![0u32; self.block.len()];
        for r in 0..self.w {
            blk[l.lane(r)] = SESSION_NO_LANE;
        }
        blk[l.desc()] = SESSION_NO_LANE;
        blk[l.table()..].fill(SESSION_NO_PAGE);
        blk
    }

    /// For each graph: one eager run on the block of a step at rest (cuBLAS and the driver load
    /// their code lazily, which a capture must not see), then its capture, one replay on that
    /// block (the first launch of a graph costs more than the next ones: measured 67 ms against 32
    /// for a chunk step; the first request should not pay it), then the zeroing
    /// of the client buffers. Poisoned until all of it has succeeded.
    fn capture(&mut self) -> Result<()> {
        self.poisoned = true;
        let rest = self.rest_block();
        let mut decode = Vec::new();
        for &b in &self.buckets.clone() {
            self.arena.write(self.b.input, 0, as_bytes(&rest))?;
            self.decode_launches(b)?;
            self.gpu.sync()?;
            decode.push(self.gpu.capture(|| self.decode_launches(b))?);
            self.arena.scrub_client_data()?;
        }
        self.decode = decode;
        let mut last = Vec::new();
        for &c in &self.chunk_buckets.clone() {
            self.arena.write(self.b.input, 0, as_bytes(&rest))?;
            self.chunk_launches(c, true)?;
            self.gpu.sync()?;
            last.push(self.gpu.capture(|| self.chunk_launches(c, true))?);
            self.arena.scrub_client_data()?;
        }
        self.chunk_last = last;
        let c = self.shape.chunk;
        self.arena.write(self.b.input, 0, as_bytes(&rest))?;
        self.chunk_launches(c, false)?;
        self.gpu.sync()?;
        self.chunk_mid = Some(self.gpu.capture(|| self.chunk_launches(c, false))?);
        self.arena.scrub_client_data()?;
        // Every graph replayed once on the block at rest, then zeroed again.
        self.arena.write(self.b.input, 0, as_bytes(&rest))?;
        let graphs = self
            .decode
            .iter()
            .chain(&self.chunk_last)
            .chain(self.chunk_mid.iter());
        for g in graphs {
            // SAFETY: a graph captured on this engine's arena, which lives as long as it.
            unsafe { self.gpu.launch_graph(g)? };
        }
        self.gpu.sync()?;
        self.arena.scrub_client_data()?;
        self.poisoned = false;
        Ok(())
    }

    /// The launches of a decode step of bucket `b`: the feed, `b` rows through every layer
    /// (GEMMs of `gemm_rows(b)` rows), the head, the argmax and the words. Every value is read
    /// from the input block on the device, so the sequence can be captured.
    fn decode_launches(&self, b: usize) -> Result<()> {
        let (c, g, a, bf, w8) = (&self.cfg, &self.gpu, &self.arena, &self.b, &self.w8);
        let n = self.gemm_rows(b);
        let (b32, w32, lanes32) = (u32_of(b), u32_of(self.w), u32_of(self.shape.lanes));
        let head = w8.lm_head.unwrap_or(w8.embed);
        // SAFETY: every address is a slice of `self.arena` that `plan_bufs` and the weight plan
        // sized for W decode rows, C chunk rows, `pages` pages and this config; b <= n <= W.
        // The arena outlives the launches: the engine synchronizes before it drops, and a
        // replayed graph runs on the same arena.
        unsafe {
            launch!(g, g.f.session_feed, (u32_of(b.div_ceil(128)), 1), 128;
                a.ptr(bf.input)?, a.ptr(bf.next_tok)?, a.ptr(bf.dec_tokens)?, a.ptr(bf.dec_lane)?,
                a.ptr(bf.dec_pos)?, a.ptr(bf.chunk_tokens)?, a.ptr(bf.chunk_lane)?,
                a.ptr(bf.chunk_pos)?, w32, b32, 0u32, lanes32)?;
            self.layers(&bf.dec, bf.dec_tokens, bf.dec_lane, bf.dec_pos, b, n, true)?;
            g.gemm(
                a.ptr(head)?,
                c.vocab_size,
                c.hidden_size,
                a.ptr(bf.dec.normed)?,
                n,
                a.ptr(bf.logits)?,
                Out::F32,
            )?;
            launch!(g, g.f.argmax, (b32, 1), 1024; a.ptr(bf.logits)?, u32_of(c.vocab_size), a.ptr(bf.argmax)?)?;
            let head_argmax = a.addr(bf.argmax, (self.w * 4) as u64)?;
            let desc = a.addr(
                bf.input,
                (Layout {
                    w: self.w,
                    c: self.shape.chunk,
                }
                .desc()
                    * 4) as u64,
            )?;
            launch!(g, g.f.session_out, (1, 1), 64;
                a.ptr(bf.dec_lane)?, a.ptr(bf.argmax)?, desc, head_argmax, a.ptr(bf.next_tok)?,
                a.ptr(bf.words)?, w32, b32, 0u32, lanes32)?;
        }
        Ok(())
    }

    /// The launches of a chunk of bucket `cb` rows: the feed, the rows through every layer
    /// (GEMMs of `cb` rows), and, for a last chunk, its last row through the head, its argmax
    /// and its word.
    fn chunk_launches(&self, cb: usize, last: bool) -> Result<()> {
        let (c, g, a, bf, w8) = (&self.cfg, &self.gpu, &self.arena, &self.b, &self.w8);
        let (w32, lanes32) = (u32_of(self.w), u32_of(self.shape.lanes));
        let head = w8.lm_head.unwrap_or(w8.embed);
        let desc = a.addr(
            bf.input,
            (Layout {
                w: self.w,
                c: self.shape.chunk,
            }
            .desc()
                * 4) as u64,
        )?;
        // SAFETY: as in `decode_launches`; cb <= C.
        unsafe {
            launch!(g, g.f.session_feed, (u32_of(cb.div_ceil(128)), 1), 128;
                a.ptr(bf.input)?, a.ptr(bf.next_tok)?, a.ptr(bf.dec_tokens)?, a.ptr(bf.dec_lane)?,
                a.ptr(bf.dec_pos)?, a.ptr(bf.chunk_tokens)?, a.ptr(bf.chunk_lane)?,
                a.ptr(bf.chunk_pos)?, w32, 0u32, u32_of(cb), lanes32)?;
            self.layers(
                &bf.chk,
                bf.chunk_tokens,
                bf.chunk_lane,
                bf.chunk_pos,
                cb,
                cb,
                false,
            )?;
            if last {
                launch!(g, g.f.session_last_row, (1, 1), 256;
                    desc, a.ptr(bf.chk.normed)?, a.ptr(bf.head_in)?, lanes32, u32_of(c.hidden_size))?;
                let row = a.addr(bf.logits, (self.w * c.vocab_size * 4) as u64)?;
                g.gemm(
                    a.ptr(head)?,
                    c.vocab_size,
                    c.hidden_size,
                    a.ptr(bf.head_in)?,
                    1,
                    row,
                    Out::F32,
                )?;
                let head_argmax = a.addr(bf.argmax, (self.w * 4) as u64)?;
                launch!(g, g.f.argmax, (1, 1), 1024; row, u32_of(c.vocab_size), head_argmax)?;
                launch!(g, g.f.session_out, (1, 1), 64;
                    a.ptr(bf.dec_lane)?, a.ptr(bf.argmax)?, desc, head_argmax, a.ptr(bf.next_tok)?,
                    a.ptr(bf.words)?, w32, 0u32, 1u32, lanes32)?;
            }
        }
        Ok(())
    }

    /// `rows` rows (decode rows, or a chunk's) through every layer and the final norm, into
    /// `r.normed`; GEMMs of `n` rows.
    ///
    /// # Safety
    ///
    /// `tokens`, `lane` and `pos` hold `rows` u32 of this engine's arena; `r` is sized for at
    /// least `n` rows, rows <= n.
    #[allow(clippy::too_many_arguments)]
    unsafe fn layers(
        &self,
        r: &Rows,
        tokens: Slice,
        lane: Slice,
        pos: Slice,
        rows: usize,
        n: usize,
        decode: bool,
    ) -> Result<()> {
        let (c, g, a, bf, w8) = (&self.cfg, &self.gpu, &self.arena, &self.b, &self.w8);
        let (h, qd, inter) = (c.hidden_size, c.q_dim(), c.intermediate_size);
        let (qh, kvh) = (u32_of(c.num_attention_heads), u32_of(c.num_key_value_heads));
        let eps = c.rms_norm_eps as f32;
        let scale = attn_scale(c.head_dim);
        let rr = u32_of(rows);
        let lanes32 = u32_of(self.shape.lanes);
        let (ts32, ps32) = (u32_of(self.table_stride), u32_of(self.page_stride));
        let np32 = u32_of(self.pages);
        let layer_bytes = (2 * PAGE * c.kv_dim() * 2) as u64;
        let l = Layout {
            w: self.w,
            c: self.shape.chunk,
        };
        let table = a.addr(bf.input, (l.table() * 4) as u64)?;
        let desc = a.addr(bf.input, (l.desc() * 4) as u64)?;
        let (residual, delta, normed) = (a.ptr(r.residual)?, a.ptr(r.delta)?, a.ptr(r.normed)?);
        let (qkv, q, att) = (a.ptr(r.qkv)?, a.ptr(r.q)?, a.ptr(r.attn)?);
        let (gate_up, act) = (a.ptr(r.gate_up)?, a.ptr(r.act)?);
        let (lane, pos) = (a.ptr(lane)?, a.ptr(pos)?);
        // SAFETY: the caller's contract: slices of the arena sized for n >= rows rows, the K/V
        // of `pages` pages, the input block of `Layout`.
        unsafe {
            launch!(g, g.f.embedding, (rr, 1), 128; a.ptr(w8.embed)?, a.ptr(tokens)?, delta, u32_of(h), u32_of(c.vocab_size))?;
            g.memset_u32(residual, 0, rows * h)?;
            for (li, ls) in w8.layers.iter().enumerate() {
                let kv = a.addr(bf.kv, li as u64 * layer_bytes)?;
                launch!(g, g.f.add_rmsnorm, (rr, 1), 256; residual, delta, a.ptr(ls.input_norm)?, normed, u32_of(h), eps)?;
                g.gemm(a.ptr(ls.qkv)?, c.qkv_rows(), h, normed, n, qkv, Out::Bf16)?;
                // `weights::plan` gives a Qwen3 layer its q and k norms; the session batch takes
                // no family without them (`config::read_any`), as the blind batch.
                let (Some(q_norm), Some(k_norm)) = (ls.q_norm, ls.k_norm) else {
                    return Err(Error::Gpu(
                        "the session batch: a layer without q and k norms".into(),
                    ));
                };
                launch!(g, g.f.session_kv_write, (qh + kvh, rr), 64;
                    qkv, a.ptr(q_norm)?, a.ptr(k_norm)?, a.ptr(bf.inv_freq)?, q, kv, table,
                    lane, pos, qh, kvh, lanes32, ts32, ps32, np32, eps)?;
                if decode {
                    launch!(g, self.decode_kernel, (rr * kvh, self.splits), SPLIT_BLOCK;
                        q, kv, table, lane, pos, a.ptr(bf.attn_state)?, a.ptr(bf.attn_counter)?, att,
                        kvh, lanes32, ts32, ps32, np32, self.splits, scale)?;
                } else {
                    launch!(g, g.f.session_prefill, (qh, u32_of(rows.div_ceil(64))), 128;
                        q, kv, table, desc, att, qh, kvh, lanes32, ts32, ps32, np32, scale)?;
                }
                g.gemm(a.ptr(ls.o)?, h, qd, att, n, delta, Out::Bf16)?;
                launch!(g, g.f.add_rmsnorm, (rr, 1), 256; residual, delta, a.ptr(ls.post_norm)?, normed, u32_of(h), eps)?;
                g.gemm(
                    a.ptr(ls.gate_up)?,
                    2 * inter,
                    h,
                    normed,
                    n,
                    gate_up,
                    Out::Bf16,
                )?;
                launch!(g, g.f.swiglu, (u32_of(inter.div_ceil(256)), rr), 256; gate_up, act, u32_of(inter))?;
                g.gemm(a.ptr(ls.down)?, h, inter, act, n, delta, Out::Bf16)?;
            }
            launch!(g, g.f.add_rmsnorm, (rr, 1), 256; residual, delta, a.ptr(w8.final_norm)?, normed, u32_of(h), eps)
        }
    }
}

impl Drop for SessionEngine {
    fn drop(&mut self) {
        if let Err(e) = self.scrub_device() {
            eprintln!("x0ne-core: client data not zeroed when the session engine was dropped: {e}");
        }
    }
}

/// The arena plan of the client buffers: `pages` pages of K/V (none when 0, for the size of the
/// rest), then the carried buffers and the transients in the order `Bufs` documents.
#[allow(clippy::too_many_arguments)]
fn plan_bufs(
    c: &Qwen3Config,
    s: SessionShape,
    w: usize,
    splits: u32,
    block_words: usize,
    pages: usize,
    a: &mut Arena<crate::arena::Building>,
) -> Result<Bufs> {
    let cd = Class::ClientData;
    let (h, v, inter) = (
        c.hidden_size as u64,
        c.vocab_size as u64,
        c.intermediate_size as u64,
    );
    let (qkv, qd) = (c.qkv_rows() as u64, c.q_dim() as u64);
    let mut buf = |label: &str, factors: &[u64], class: Class| {
        let len = factors
            .iter()
            .try_fold(1u64, |p, &f| p.checked_mul(f))
            .ok_or_else(|| Error::Arena(format!("{label}: its size overflows")))?;
        a.alloc(label, len.max(1), class)
    };
    let page_stride = (c.num_hidden_layers * 2 * PAGE * c.kv_dim()) as u64;
    let inv_freq = buf("inv_freq", &[(c.head_dim / 2) as u64, 4], Class::Weights)?;
    let kv = buf(
        "session_kv_pages",
        &[pages.max(1) as u64, page_stride, 2],
        cd,
    )?;
    let next_tok = buf("session_next_token", &[s.lanes as u64, 4], cd)?;
    let input = buf("session_input", &[block_words as u64, 4], cd)?;
    let (w64, c64) = (w as u64, s.chunk as u64);
    let dec_tokens = buf("session_decode_tokens", &[w64, 4], cd)?;
    let dec_lane = buf("session_decode_lanes", &[w64, 4], cd)?;
    let dec_pos = buf("session_decode_positions", &[w64, 4], cd)?;
    let chunk_tokens = buf("session_chunk_tokens", &[c64, 4], cd)?;
    let chunk_lane = buf("session_chunk_lanes", &[c64, 4], cd)?;
    let chunk_pos = buf("session_chunk_positions", &[c64, 4], cd)?;
    let mut rows = |tag: &str, n: u64| -> Result<Rows> {
        Ok(Rows {
            residual: buf(&format!("{tag}_residual"), &[n, h, 4], cd)?,
            delta: buf(&format!("{tag}_delta"), &[n, h, 2], cd)?,
            normed: buf(&format!("{tag}_normed"), &[n, h, 2], cd)?,
            qkv: buf(&format!("{tag}_qkv"), &[n, qkv, 2], cd)?,
            q: buf(&format!("{tag}_q"), &[n, qd, 2], cd)?,
            attn: buf(&format!("{tag}_attn"), &[n, qd, 2], cd)?,
            gate_up: buf(&format!("{tag}_gate_up"), &[n, 2, inter, 2], cd)?,
            act: buf(&format!("{tag}_act"), &[n, inter, 2], cd)?,
        })
    };
    let dec = rows("session_decode", w64)?;
    let chk = rows("session_chunk", c64)?;
    Ok(Bufs {
        inv_freq,
        kv,
        next_tok,
        input,
        dec_tokens,
        dec_lane,
        dec_pos,
        chunk_tokens,
        chunk_lane,
        chunk_pos,
        dec,
        chk,
        head_in: buf("session_head_in", &[h, 2], cd)?,
        logits: buf("session_logits", &[w64 + 1, v, 4], cd)?,
        argmax: buf("session_argmax", &[w64 + 1, 4], cd)?,
        words: buf("session_words", &[w64 + 1, 4], cd)?,
        workspace: buf("cublas_workspace", &[CUBLAS_WORKSPACE], cd)?,
        attn_state: buf(
            "session_attention_state",
            &[split_state_bytes(w * c.num_attention_heads, splits)],
            cd,
        )?,
        attn_counter: buf(
            "session_attention_counter",
            &[w64, c.num_key_value_heads as u64, 4],
            cd,
        )?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_cover_the_lanes() {
        assert_eq!(decode_buckets(1), vec![1]);
        assert_eq!(decode_buckets(3), vec![1, 2, 4]);
        assert_eq!(decode_buckets(16), vec![1, 2, 4, 8, 16]);
        assert_eq!(decode_buckets(17), vec![1, 2, 4, 8, 16, 32]);
        assert_eq!(decode_buckets(32), vec![1, 2, 4, 8, 16, 32]);
        assert_eq!(chunk_buckets(64), vec![64]);
        assert_eq!(chunk_buckets(512), vec![64, 128, 256, 512]);
        for n in 1..=32 {
            let b = decode_buckets(32);
            let i = bucket_of(&b, n).unwrap();
            assert!(b[i] >= n && (i == 0 || b[i - 1] < n), "{n}");
        }
        assert_eq!(bucket_of(&decode_buckets(8), 9), None);
    }

    #[test]
    fn positions_of_a_request() {
        assert_eq!(positions_for(0, 4), None);
        assert_eq!(positions_for(4, 0), None);
        assert_eq!(positions_for(1, 1), Some(1));
        assert_eq!(positions_for(3600, 256), Some(3855));
        assert_eq!(positions_for(usize::MAX, 2), None);
    }

    #[test]
    fn shapes_are_checked() {
        let ok = SessionShape {
            lanes: 16,
            max_ctx: 4096,
            pages: 0,
            chunk: 512,
            decode_gemm: DecodeGemm::Fixed,
        };
        assert!(check_shape(ok).is_ok());
        for bad in [
            SessionShape { lanes: 0, ..ok },
            SessionShape { lanes: 33, ..ok },
            SessionShape { max_ctx: 0, ..ok },
            SessionShape {
                max_ctx: 4000,
                ..ok
            },
            SessionShape { chunk: 0, ..ok },
            SessionShape { chunk: 96, ..ok },
            SessionShape { chunk: 192, ..ok },
            SessionShape { chunk: 8192, ..ok },
        ] {
            assert!(check_shape(bad).is_err(), "{bad:?}");
        }
    }

    /// splitmix64, for the drawn sequences.
    struct Draw(u64);
    impl Draw {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n.max(1) as u64) as usize
        }
    }

    /// Every page owned once (by a lane or the free list), each open lane holding exactly the
    /// pages of its positions, its next position within them, a free lane holding none.
    fn invariants(b: &Book) {
        let mut seen = vec![0u8; b.pages];
        for &p in &b.free {
            seen[p as usize] += 1;
        }
        for (k, l) in b.lanes.iter().enumerate() {
            for &p in &l.pages {
                seen[p as usize] += 1;
            }
            match l.state {
                State::Free => assert!(l.pages.is_empty() && l.reserved == 0, "lane {k}: {l:?}"),
                _ => {
                    assert_eq!(l.pages.len(), l.reserved.div_ceil(PAGE), "lane {k}");
                    assert!(l.next <= l.reserved, "lane {k}: next past its positions");
                    assert!(l.reserved <= b.max_ctx);
                }
            }
        }
        assert!(
            seen.iter().all(|&n| n == 1),
            "a page owned twice or not at all"
        );
    }

    /// Drawn sequences of opens and steps, valid and invalid: a refused call leaves the book as
    /// it was; after every accepted one the invariants hold; a release gives back exactly its
    /// lane's pages; a request's positions advance by its rows.
    #[test]
    fn the_book_keeps_its_pages_over_drawn_sequences() {
        const VOCAB: usize = 1000;
        for seed in 0..64u64 {
            let mut d = Draw(seed);
            let (lanes, pages, max_ctx, chunk) = (
                1 + d.below(8),
                1 + d.below(40),
                128 * (1 + d.below(12)),
                64 << d.below(3),
            );
            let mut b = Book::new(lanes, pages, max_ctx, chunk, VOCAB);
            let (mut accepted, mut refused) = (0, 0);
            for _ in 0..3000 {
                let before = b.clone();
                if d.below(4) == 0 {
                    let lane = d.below(lanes + 1);
                    let positions = d.below(max_ctx + 2);
                    let mode = if d.below(2) == 0 {
                        Mode::Host
                    } else {
                        Mode::Device
                    };
                    let fits = before.can_open(positions).is_some()
                        && lane < lanes
                        && before.lanes[lane].state == State::Free;
                    match b.open(lane, positions, mode) {
                        Ok(()) => {
                            assert!(fits, "open accepted where can_open refused");
                            accepted += 1;
                            assert_eq!(b.free.len() + positions.div_ceil(PAGE), before.free.len());
                        }
                        Err(_) => {
                            assert_eq!(b, before, "a refused open changed the book");
                            refused += 1;
                        }
                    }
                } else {
                    // Half the steps fit each lane's state (Next for a decoding lane, Release
                    // now and then, a chunk that continues a prompt); the others are drawn.
                    let smart = d.below(2) == 0;
                    let mut ops =
                        vec![LaneOp::Idle; lanes + usize::from(!smart && d.below(50) == 0)];
                    for (k, op) in ops.iter_mut().enumerate().take(lanes) {
                        let st = before.lanes[k].state;
                        *op = if smart {
                            match (st, d.below(10)) {
                                (State::Decode, 0) | (State::Failed, _) | (State::Prefill, 0) => {
                                    LaneOp::Release
                                }
                                (State::Decode, 1..=6) => LaneOp::Next {
                                    host_token: if d.below(2) == 0 {
                                        None
                                    } else {
                                        Some(d.below(VOCAB) as u32)
                                    },
                                },
                                _ => LaneOp::Idle,
                            }
                        } else {
                            match d.below(6) {
                                0 | 1 => LaneOp::Next {
                                    host_token: Some(d.below(VOCAB + 2) as u32),
                                },
                                2 => LaneOp::Next { host_token: None },
                                3 if d.below(4) == 0 => LaneOp::Release,
                                _ => LaneOp::Idle,
                            }
                        };
                    }
                    let prefilling: Vec<usize> = (0..lanes)
                        .filter(|&k| {
                            before.lanes[k].state == State::Prefill && ops[k] == LaneOp::Idle
                        })
                        .collect();
                    let (tokens, chunk_in): (Vec<u32>, Option<(usize, usize, bool)>) =
                        if smart && !prefilling.is_empty() {
                            let lane = prefilling[d.below(prefilling.len())];
                            let l = &before.lanes[lane];
                            let room = l.reserved - l.next;
                            let n = 1 + d.below(room.min(chunk));
                            let last = n < chunk || n == room || d.below(3) == 0;
                            (
                                (0..n).map(|_| d.below(VOCAB) as u32).collect(),
                                Some((lane, l.next, last)),
                            )
                        } else if !smart && d.below(2) == 0 {
                            let lane = d.below(lanes);
                            let next = before.lanes[lane].next;
                            let off = if d.below(8) == 0 { next + chunk } else { next };
                            (
                                (0..d.below(chunk + 2))
                                    .map(|_| d.below(VOCAB + 1) as u32)
                                    .collect(),
                                Some((lane, off, d.below(2) == 0)),
                            )
                        } else {
                            (Vec::new(), None)
                        };
                    let chunk_in = chunk_in.map(|(lane, offset, last)| ChunkIn {
                        lane,
                        offset,
                        tokens: &tokens,
                        last,
                    });
                    let input = StepIn {
                        ops: &ops,
                        chunk: chunk_in,
                    };
                    match b.check_step(&input) {
                        Ok(plan) => {
                            accepted += 1;
                            // A word per lane: a token, now and then a failed row.
                            let words: Vec<u32> = (0..lanes)
                                .map(|_| {
                                    if d.below(30) == 0 {
                                        FAILED_WORD
                                    } else {
                                        d.below(VOCAB) as u32
                                    }
                                })
                                .collect();
                            let freed: usize = plan
                                .released
                                .iter()
                                .map(|&k| before.lanes[k].pages.len())
                                .sum();
                            b.apply(&plan, &words);
                            assert_eq!(b.free.len(), before.free.len() + freed, "released pages");
                            for &k in &plan.rows {
                                assert_eq!(b.lanes[k].next, before.lanes[k].next + 1);
                                assert!(before.lanes[k].next < before.lanes[k].reserved);
                            }
                            if let Some((k, n, _)) = plan.chunk {
                                assert_eq!(b.lanes[k].next, before.lanes[k].next + n);
                                assert!(b.lanes[k].next <= b.lanes[k].reserved);
                            }
                            for &k in &plan.released {
                                assert_eq!(b.lanes[k].state, State::Free);
                            }
                        }
                        Err(_) => {
                            assert_eq!(b, before, "a refused step changed the book");
                            refused += 1;
                        }
                    }
                }
                invariants(&b);
            }
            assert!(
                accepted > 100 && refused > 100,
                "seed {seed}: {accepted} accepted, {refused} refused"
            );
        }
    }

    #[test]
    fn open_takes_the_lowest_free_pages_and_release_gives_them_back() {
        let mut b = Book::new(4, 10, 1024, 64, 100);
        b.open(2, 300, Mode::Host).unwrap();
        assert_eq!(b.lanes[2].pages, vec![0, 1, 2]);
        b.open(0, 129, Mode::Device).unwrap();
        assert_eq!(b.lanes[0].pages, vec![3, 4]);
        assert!(b.open(1, 6 * PAGE, Mode::Host).is_err(), "6 pages, 5 free");
        let ops = [LaneOp::Idle, LaneOp::Idle, LaneOp::Release, LaneOp::Idle];
        let plan = b
            .check_step(&StepIn {
                ops: &ops,
                chunk: None,
            })
            .unwrap();
        b.apply(&plan, &[DUMMY_WORD; 4]);
        assert_eq!(b.can_open(3 * PAGE), Some(1));
        b.open(1, 3 * PAGE, Mode::Host).unwrap();
        assert_eq!(
            b.lanes[1].pages,
            vec![0, 1, 2],
            "the released pages, lowest first"
        );
    }

    #[test]
    fn a_failed_word_fails_its_lane_until_release() {
        let mut b = Book::new(2, 4, 512, 64, 100);
        b.open(0, 10, Mode::Device).unwrap();
        let ops = [LaneOp::Idle, LaneOp::Idle];
        let toks = [1u32, 2, 3];
        let plan = b
            .check_step(&StepIn {
                ops: &ops,
                chunk: Some(ChunkIn {
                    lane: 0,
                    offset: 0,
                    tokens: &toks,
                    last: true,
                }),
            })
            .unwrap();
        b.apply(&plan, &[FAILED_WORD, DUMMY_WORD]);
        assert_eq!(b.lanes[0].state, State::Failed);
        let next = [LaneOp::Next { host_token: None }, LaneOp::Idle];
        assert!(b
            .check_step(&StepIn {
                ops: &next,
                chunk: None
            })
            .is_err());
        let rel = [LaneOp::Release, LaneOp::Idle];
        let plan = b
            .check_step(&StepIn {
                ops: &rel,
                chunk: None,
            })
            .unwrap();
        b.apply(&plan, &[DUMMY_WORD; 2]);
        assert_eq!(b.lanes[0].state, State::Free);
        invariants(&b);
    }

    #[test]
    fn the_block_layout_does_not_overlap() {
        let l = Layout { w: 32, c: 512 };
        assert_eq!(l.op(31) + 1, l.lane(0));
        assert_eq!(l.lane(31) + 1, l.pos(0));
        assert_eq!(l.pos(31) + 1, l.host(0));
        assert_eq!(l.host(31) + 1, l.desc());
        assert_eq!(l.desc() + 4, l.tokens());
        assert_eq!(l.tokens() + 512, l.table());
        assert_eq!(l.words(16, 32), l.table() + 16 * 32);
    }
}
