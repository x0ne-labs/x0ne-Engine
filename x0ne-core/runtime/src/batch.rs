//! The blind batch: one engine serves S slots of a public shape (`BatchShape`: slots, context
//! class, prefill chunk P, cadence k, host rows), and every step does the same work whatever the
//! slots hold, how many are live, at which positions, and in which mode.
//!
//! A step is a fixed-size copy of an input block to the device, the replay of one of two graphs
//! captured at build, a fixed-size copy of the output box to the host, and a synchronization.
//! Step i is a prefill step when i is a multiple of k, a decode step otherwise. Both graphs run,
//! in this order: the feed (each row's token, slot and position, read from the input block), the
//! filling of one K/V region (a released slot, or the spare), the S decode rows through every
//! layer in GEMMs of S rows and the head; a prefill step then runs the P rows of one chunk through
//! every layer in GEMMs of P rows, and the head on the chunk's last real row; then the argmax of
//! every head row and the output box.
//!
//! Every slot has a decode row at every step. A slot with no token to feed (free, idle, held,
//! released, between two chunks of its prompt) has a dummy row: a public token, its K and V
//! written to the spare region, its output never copied out. A chunk shorter than P is padded with
//! dummy rows the same way. The spare region is one slot's size after the S slots; dummy rows use
//! distinct positions in it (a chunk's rows from 0, a decode step's from P), so the class must hold
//! P + S positions.
//!
//! The output box holds S words and S rows of logits: a slot's word is the argmax of its real row
//! (`FAILED_WORD` when that row has a NaN), `DUMMY_WORD` when it has none; its row is copied only
//! when it has a real row and its request is in `Mode::Host`, zero bytes otherwise.
//!
//! A slot is free once its release has been followed by its filling step: releases queue in the
//! order of their steps (in slot order within a step), one filled per step. A K/V word no request
//! has written holds the filler, never zero and never a word of an earlier request: K/V computed
//! at build from public tokens only (`derive_filler`), so that the attention's tensor cores see
//! values of the kind of real K/V at every position, whatever the slot holds. Every step, busy or
//! at rest, ends the same way: the transient client buffers (all but the K/V regions and the next
//! tokens) zeroed in one span, the spare filled again. When every slot is free the client data is
//! therefore already clear, each slot's K/V filled at its filling step, and the step count goes
//! on: no step tells when the batch empties. Client data on the device and in the
//! page-locked buffers is zeroed by `scrub_all` (which fills the K/V again), on drop, and when a
//! step fails or panics; such a failure also poisons the engine: nothing runs until `scrub_all`
//! has zeroed it again.
//!
//! Only dense models: a sparse feed-forward reads the experts every slot's routing chose, which
//! would follow the slots' contents.

use crate::arena::{Arena, Backing, Building, Class, Frozen, Slice};
use crate::config::{self, Qwen3Config, Qwen3MoeConfig};
use crate::engine::{Counts, EngineOptions};
use crate::error::{format_err, Error, Result};
use crate::gpu::{DeviceBacking, Gpu, Graph, HostFloats, Out, SplitPlan};
use crate::launch;
use crate::ops::{
    as_bytes, decode_blind_args, inv_freq, kv_rows_args, launch_decode_blind, launch_kv_write_rows,
    launch_prefill_blind, prefill_blind_args, split_state_bytes, Heads, CUBLAS_WORKSPACE,
};
#[cfg(feature = "fault-hooks")]
use crate::ops::{attn_scale, launch_prefill, launch_split, PrefillAttention, SplitMerge};
use crate::st::{Safetensors, TensorSource, DEFAULT_FILE_CAP};
use crate::weights::{self, WeightSlices};
use crate::wipe::{wipe, Wiped};
use std::collections::VecDeque;
use std::path::Path;
use x0ne_core_kernels::{
    BATCH_DUMMY_WORD, BATCH_EMIT_HEAD, BATCH_EMIT_ROW, BATCH_EMIT_WORD, BATCH_OP_DEVICE,
    BATCH_OP_HOST, SPLIT_TILE,
};

/// The word of a slot that has no real row in a step: free, idle, held, released, or between two
/// chunks of its prompt.
pub const DUMMY_WORD: u32 = BATCH_DUMMY_WORD;

/// The word of a slot whose logits row has no finite maximum (a NaN in it, `x0ne_argmax_f32`):
/// its request has failed. A further `Next` on the slot is refused; `Release` frees it.
pub const FAILED_WORD: u32 = 0xFFFF_FFFF;

/// Rows of one prefill block of the tensor-core attention: a chunk is a whole number of them.
const CHUNK_ALIGN: usize = 64;
/// Blocks of the filler kernel and of the output box along x: fixed, whatever the step.
const SCRUB_BLOCKS: u32 = 1024;
const OUTBOX_BLOCKS: u32 = 64;
/// Rows of the K/V filler per layer and plane (K or V): position p of a region takes filler row
/// p % FILLER_ROWS. At most a chunk (`CHUNK_ALIGN`).
const FILLER_ROWS: usize = 64;
/// The step index of the dummy tokens the filler is computed from: public, as every dummy row's.
const FILLER_STEP: u32 = 0xF111_E500;

/// The public shape of a batch: `slots` slots of `class` positions each, prompts prefilled in
/// chunks of `chunk` rows, one prefill step every `cadence` steps, `host_rows` logits rows copied
/// out per step (one per slot).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchShape {
    pub slots: usize,
    pub class: usize,
    pub chunk: usize,
    pub cadence: usize,
    pub host_rows: usize,
}

/// Where a request's next token is picked: on the device (the argmax of its row, which never
/// leaves the GPU), or on the host (its row is copied out every step it has one).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Device,
    Host,
}

/// What a slot does in a step. `Idle`: no real row (a free slot, or a prompt between two chunks).
/// `Hold`: a live request skips this step, its row a dummy one. `Next`: feed the slot's next token
/// at its next position, the host's token or, with `None`, the argmax of its last row. `Release`:
/// end the slot's request (a cancel too, between two chunks of its prompt); the slot is free
/// after its filling step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotOp {
    Idle,
    Hold,
    Next { host_token: Option<u32> },
    Release,
}

/// One chunk of a prompt, on a prefill step: `tokens` at positions `offset..`, `offset` a
/// multiple of the shape's chunk, every chunk but the `last` one full. The first chunk (offset 0)
/// takes a free slot; the last one gives the request its first token.
#[derive(Debug, Clone, Copy)]
pub struct ChunkIn<'a> {
    pub slot: usize,
    pub offset: usize,
    pub tokens: &'a [u32],
    pub last: bool,
    pub mode: Mode,
}

/// One step's input: an op per slot, and on a prefill step at most one chunk, whose slot's op is
/// `Idle`.
#[derive(Debug, Clone, Copy)]
pub struct StepIn<'a> {
    pub ops: &'a [SlotOp],
    pub chunk: Option<ChunkIn<'a>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepKind {
    Decode,
    Prefill,
}

/// One step's output: the step's kind and index, a word per slot, and a row of vocab_size f32
/// logits per slot (zero bytes for a slot with no real row or in `Mode::Device`).
#[derive(Debug)]
pub struct StepOut<'a> {
    pub kind: StepKind,
    pub index: u64,
    pub words: &'a [u32],
    pub rows: &'a [f32],
}

/// A byte range of the engine's arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvRange {
    pub offset: u64,
    pub len: u64,
}

/// What a built batch is: its shape, the nodes of its two graphs, its K/V layout (one region per
/// slot, then the spare), the decode attention's slices, the bytes each step copies in and out.
#[derive(Debug, Clone)]
pub struct BatchDescription {
    pub shape: BatchShape,
    pub decode_nodes: usize,
    pub prefill_nodes: usize,
    /// Bytes of one slot's K/V, every layer.
    pub slot_bytes: u64,
    /// Bytes of the slots' K/V and the spare region.
    pub kv_bytes: u64,
    pub slot_kv: Vec<KvRange>,
    pub spare_kv: KvRange,
    /// P of the blind decode attention.
    pub splits: u32,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub arena_bytes: u64,
    /// GPU name, compute capability, SMs, cubin, driver and cuBLAS versions.
    pub gpu: String,
}

impl std::fmt::Display for BatchDescription {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = self.shape;
        write!(
            f,
            "{}, batch {} slots x class {}, chunk {}, cadence {}, host rows {}, arena {} bytes, \
             K/V {} bytes ({} per slot), decode graph {} nodes, prefill graph {} nodes, blind \
             split-K P {}, {} bytes in and {} out per step",
            self.gpu,
            s.slots,
            s.class,
            s.chunk,
            s.cadence,
            s.host_rows,
            self.arena_bytes,
            self.kv_bytes,
            self.slot_bytes,
            self.decode_nodes,
            self.prefill_nodes,
            self.splits,
            self.bytes_in,
            self.bytes_out
        )
    }
}

/// Words of the input block (cuda/batch.cu): op, host token, position and output flags per slot,
/// the chunk descriptor (3), the region to fill, the step index, then the chunk's tokens.
struct Layout {
    slots: usize,
}

impl Layout {
    fn op(&self, s: usize) -> usize {
        s
    }
    fn host(&self, s: usize) -> usize {
        self.slots + s
    }
    fn pos(&self, s: usize) -> usize {
        2 * self.slots + s
    }
    fn emit(&self, s: usize) -> usize {
        3 * self.slots + s
    }
    fn desc(&self) -> usize {
        4 * self.slots
    }
    fn scrub(&self) -> usize {
        4 * self.slots + 3
    }
    fn step(&self) -> usize {
        4 * self.slots + 4
    }
    fn tokens(&self) -> usize {
        4 * self.slots + 5
    }
    fn words(&self, chunk: usize) -> usize {
        self.tokens() + chunk
    }
}

/// Client buffers (all `Class::ClientData` but `inv_freq`, `filler` and `spare_in`). `kv` and
/// `next_tok` carry a slot from one step to the next; the others, from `input` to `attn_state`,
/// lie side by side in that order and hold nothing past their step: each step ends by zeroing
/// them, one span (`clear_transients`).
struct Bufs {
    inv_freq: Slice,
    /// `[layer][k|v][FILLER_ROWS][kv_dim]` bf16, computed at build from public tokens only: what
    /// every K/V word not written by a request holds (`fill_kv`).
    filler: Slice,
    /// An input block of `u32::MAX` words, written at build: its scrub word names the spare, for
    /// the filler kernel that ends every step.
    spare_in: Slice,
    /// `[slot or spare][layer][k|v][class][kv_dim]` bf16.
    kv: Slice,
    input: Slice,
    /// The last word of each slot, the next token of a `Next` from the device; one more word,
    /// the spare's, that the filler kernel writes.
    next_tok: Slice,
    dec_tokens: Slice,
    dec_slot: Slice,
    chunk_tokens: Slice,
    chunk_slot: Slice,
    chunk_pos: Slice,
    residual: Slice,
    delta: Slice,
    normed: Slice,
    qkv: Slice,
    q: Slice,
    attn: Slice,
    gate_up: Slice,
    act: Slice,
    /// The chunk's last real row, the head's input on a prefill step.
    head_in: Slice,
    /// `[S + 1][vocab]` f32: the decode rows, then the chunk's last real row.
    logits: Slice,
    argmax: Slice,
    /// S words, then `[S][vocab]` f32.
    outbox: Slice,
    workspace: Slice,
    attn_state: Slice,
}

fn plan_bufs(c: &Qwen3Config, s: BatchShape, splits: u32, a: &mut Arena<Building>) -> Result<Bufs> {
    let cd = Class::ClientData;
    let (h, v, l) = (
        c.hidden_size as u64,
        c.vocab_size as u64,
        c.num_hidden_layers as u64,
    );
    let (slots, chunk) = (s.slots as u64, s.chunk as u64);
    let rows = slots.max(chunk);
    let inter = c.intermediate_size as u64;
    let block = Layout { slots: s.slots }.words(s.chunk) as u64;
    // Each size is a product of config and shape values: an overflow is refused, never wrapped.
    let mut buf = |label: &str, factors: &[u64], class: Class| {
        let len = factors
            .iter()
            .try_fold(1u64, |p, &f| p.checked_mul(f))
            .ok_or_else(|| Error::Arena(format!("{label}: its size overflows")))?;
        a.alloc(label, len, class)
    };
    let kv = [slots + 1, l, 2, s.class as u64, c.kv_dim() as u64, 2];
    let (qkv, q) = (c.qkv_rows() as u64, c.q_dim() as u64);
    Ok(Bufs {
        inv_freq: buf("inv_freq", &[(c.head_dim / 2) as u64, 4], Class::Weights)?,
        filler: buf(
            "batch_kv_filler",
            &[l, 2, FILLER_ROWS as u64, c.kv_dim() as u64, 2],
            Class::Weights,
        )?,
        spare_in: buf("batch_spare_input", &[block, 4], Class::Weights)?,
        kv: buf("batch_kv", &kv, cd)?,
        next_tok: buf("batch_next_token", &[slots + 1, 4], cd)?,
        input: buf("batch_input", &[block, 4], cd)?,
        dec_tokens: buf("batch_decode_tokens", &[slots, 4], cd)?,
        dec_slot: buf("batch_decode_slots", &[slots, 4], cd)?,
        chunk_tokens: buf("batch_chunk_tokens", &[chunk, 4], cd)?,
        chunk_slot: buf("batch_chunk_slots", &[chunk, 4], cd)?,
        chunk_pos: buf("batch_chunk_positions", &[chunk, 4], cd)?,
        residual: buf("residual", &[rows, h, 4], cd)?,
        delta: buf("delta", &[rows, h, 2], cd)?,
        normed: buf("normed", &[rows, h, 2], cd)?,
        qkv: buf("qkv", &[rows, qkv, 2], cd)?,
        q: buf("q", &[rows, q, 2], cd)?,
        attn: buf("attn", &[rows, q, 2], cd)?,
        gate_up: buf("gate_up", &[rows, 2, inter, 2], cd)?,
        act: buf("act", &[rows, inter, 2], cd)?,
        head_in: buf("batch_head_in", &[h, 2], cd)?,
        logits: buf("logits", &[slots + 1, v, 4], cd)?,
        argmax: buf("argmax", &[slots + 1, 4], cd)?,
        outbox: buf("batch_outbox", &[slots + slots * v, 4], cd)?,
        workspace: buf("cublas_workspace", &[CUBLAS_WORKSPACE], cd)?,
        attn_state: buf(
            "attention_blind_state",
            &[split_state_bytes(s.slots * c.num_attention_heads, splits)],
            cd,
        )?,
    })
}

fn u32_of(v: usize) -> u32 {
    u32::try_from(v).expect("checked at build: every size fits u32")
}

/// The shape alone, before anything else is looked at.
fn check_shape(s: BatchShape) -> Result<()> {
    if s.slots == 0 || s.cadence == 0 {
        return format_err(format!(
            "batch shape: {} slots and a cadence of {}: both must be positive",
            s.slots, s.cadence
        ));
    }
    if s.chunk == 0 || !s.chunk.is_multiple_of(CHUNK_ALIGN) {
        return format_err(format!(
            "batch shape: a chunk of {} rows is not a positive multiple of {CHUNK_ALIGN}",
            s.chunk
        ));
    }
    if s.host_rows != s.slots {
        return format_err(format!(
            "batch shape: {} host rows for {} slots: the batch copies one row per slot",
            s.host_rows, s.slots
        ));
    }
    if s.chunk
        .checked_add(s.slots)
        .is_none_or(|need| s.class < need)
    {
        return format_err(format!(
            "class must hold the chunk and the slots: a class of {} for a chunk of {} and {} slots",
            s.class, s.chunk, s.slots
        ));
    }
    if !s.class.is_multiple_of(SPLIT_TILE) {
        return format_err(format!(
            "batch shape: class {} is not a multiple of {SPLIT_TILE}",
            s.class
        ));
    }
    Ok(())
}

/// The config against the kernels and the shape: what `Engine` checks, with the class for the
/// context, and the u32 sizes of the batch's kernels.
fn check_config(c: &Qwen3Config, s: BatchShape, opts: EngineOptions) -> Result<()> {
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
    if opts.max_ctx == 0 || opts.max_ctx > c.max_position_embeddings || s.class > opts.max_ctx {
        return format_err(format!(
            "class {} and max_ctx {}: the class must be at most max_ctx, at most {}",
            s.class, opts.max_ctx, c.max_position_embeddings
        ));
    }
    let product = |f: &[usize]| f.iter().try_fold(1usize, |p, &x| p.checked_mul(x));
    let slot_stride = product(&[c.num_hidden_layers, 2, s.class, c.kv_dim()]);
    let big = [
        Some(c.vocab_size),
        Some(c.hidden_size),
        product(&[c.intermediate_size, 2]),
        Some(c.qkv_rows()),
        slot_stride,
        // The filler kernel's 16-byte words of one region, and the output box's words.
        slot_stride.and_then(|x| x.checked_mul(2)).map(|b| b / 16),
        product(&[s.slots + 1, c.vocab_size]),
        Some(s.slots + s.chunk),
        product(&[s.slots, c.num_key_value_heads]),
    ];
    if !big
        .iter()
        .all(|x| x.is_some_and(|v| u32::try_from(v).is_ok()))
    {
        return format_err("a dimension of the batch exceeds u32");
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Free,
    /// Between two chunks of its prompt.
    Prefill,
    Decode,
    /// Its last row had no finite maximum.
    Failed,
    /// Released, waiting for its filling step.
    Queued,
}

#[derive(Debug, Clone, Copy)]
struct Slot {
    state: State,
    mode: Mode,
    /// The position of its next row.
    next: usize,
}

const FREE: Slot = Slot {
    state: State::Free,
    mode: Mode::Device,
    next: 0,
};

/// What a validated step does to the slots once it has run.
struct Plan {
    /// Slots fed a token.
    fed: Vec<usize>,
    /// Slots released, in slot order.
    released: Vec<usize>,
    /// The chunk's slot, its next position after the chunk, last, mode.
    chunk: Option<(usize, usize, bool, Mode)>,
    /// The slot filled by the step, `None` for the spare.
    target: Option<usize>,
    /// Slots with a real row (their word leaves).
    emit: Vec<usize>,
}

/// The steps of `BatchEngine::free_kernels(true)`: today's kernels in place of the blind ones,
/// launched one by one, and what of the step they need on the host.
#[cfg(feature = "fault-hooks")]
struct Free {
    /// The split-K state of one slot's decode attention (the slots run one after the other).
    arena: Arena<Frozen<DeviceBacking>>,
    state: Slice,
    split: SplitPlan,
    /// The step fills a released slot (not the spare).
    scrub: bool,
    /// The step's chunk: its slot and its real rows.
    chunk: Option<(usize, u32)>,
    /// The step copies rows out: a slot in `Mode::Host` has a real row.
    rows: bool,
    /// The host buffer holds rows of an earlier step.
    dirty: bool,
}

/// S slots of a dense Qwen3 model on one GPU, stepped in a fixed shape.
pub struct BatchEngine {
    // Dropped before the arena and the device: they replay into it or copy from it.
    decode: Option<Graph>,
    prefill: Option<Graph>,
    host_out: Option<HostFloats>,
    #[cfg(feature = "fault-hooks")]
    free: Option<Free>,
    /// Driver calls the last step made once its bookkeeping of the slots (`apply`) had begun.
    #[cfg(feature = "fault-hooks")]
    after_bookkeeping: Counts,
    /// Entries into the driver the last step made once its bookkeeping of the slots had begun.
    #[cfg(feature = "fault-hooks")]
    entries_after_bookkeeping: u64,
    /// The words of the last step, copied from `host_out`.
    words: Wiped<u32>,
    /// The input block, built on the host and zeroed once copied.
    block: Wiped<u32>,
    /// The step `prepare` checked and wrote in `block`, for `launch`: its kind and its plan.
    prepared: Option<(StepKind, Plan)>,
    poisoned: bool,
    shape: BatchShape,
    cfg: Qwen3Config,
    slots: Vec<Slot>,
    queue: VecDeque<usize>,
    index: u64,
    bytes_in: u64,
    bytes_out: u64,
    gpu: Gpu,
    arena: Arena<Frozen<DeviceBacking>>,
    w: WeightSlices,
    b: Bufs,
    plan: SplitPlan,
    slot_bytes: u64,
}

impl BatchEngine {
    /// `build` from a model directory (config.json and safetensors).
    pub fn load(model_dir: &Path, opts: EngineOptions, shape: BatchShape) -> Result<BatchEngine> {
        let (cfg, moe) =
            config::read_any(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
        if moe.is_some() {
            return format_err("the blind batch serves dense models only");
        }
        check_shape(shape)?;
        let src = Safetensors::open_dir(model_dir, DEFAULT_FILE_CAP)?;
        BatchEngine::build(cfg, moe, &src, opts, shape)
    }

    /// Builds the batch: checks the model and the shape, refuses a shape whose arena does not fit
    /// the device's free memory before allocating it, uploads the weights, computes the K/V
    /// filler from public tokens (`derive_filler`), then captures the decode and the prefill
    /// graphs on zeroed client buffers and zeroes them again.
    pub fn build(
        cfg: Qwen3Config,
        moe: Option<Qwen3MoeConfig>,
        src: &impl TensorSource,
        opts: EngineOptions,
        shape: BatchShape,
    ) -> Result<BatchEngine> {
        if moe.is_some() {
            return format_err("the blind batch serves dense models only");
        }
        check_shape(shape)?;
        weights::check(&cfg, src)?;
        check_config(&cfg, shape, opts)?;
        let gpu = Gpu::new()?;
        let plan = gpu.blind_plan(
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            shape.slots,
        )?;
        let mut a = Arena::new();
        let w = weights::plan(&cfg, &mut a)?;
        let b = plan_bufs(&cfg, shape, plan.splits, &mut a)?;
        let need = a.planned_bytes();
        let free = gpu.mem_info()?.0;
        if need > free {
            return Err(Error::Gpu(format!(
                "batch shape does not fit: {need} bytes, {free} free"
            )));
        }
        let mut arena = a.freeze(|len| gpu.allocate(len))?;
        weights::upload(&cfg, src, &w, &mut arena)?;
        arena.write(
            b.inv_freq,
            0,
            as_bytes(&inv_freq(cfg.head_dim, cfg.rope_theta as f32)?),
        )?;
        arena.write(b.spare_in, 0, &vec![0xffu8; b.spare_in.len() as usize])?;
        arena.scrub_client_data()?;
        // SAFETY: a CUBLAS_WORKSPACE-byte client slice of the arena, which the engine drops
        // after the Gpu's handle has no GEMM left (field order, `Gpu::drop` synchronizes).
        unsafe { gpu.set_cublas_workspace(arena.ptr(b.workspace)?, CUBLAS_WORKSPACE)? };
        let host_out = gpu.host_floats(shape.slots + shape.slots * cfg.vocab_size)?;
        let slot_bytes = b.kv.len() / (shape.slots as u64 + 1);
        let block = Layout { slots: shape.slots }.words(shape.chunk);
        let mut e = BatchEngine {
            decode: None,
            prefill: None,
            host_out: Some(host_out),
            #[cfg(feature = "fault-hooks")]
            free: None,
            #[cfg(feature = "fault-hooks")]
            after_bookkeeping: Counts::default(),
            #[cfg(feature = "fault-hooks")]
            entries_after_bookkeeping: 0,
            words: Wiped::zeroed(shape.slots),
            block: Wiped::zeroed(block),
            prepared: None,
            poisoned: true,
            shape,
            cfg,
            slots: vec![FREE; shape.slots],
            queue: VecDeque::new(),
            index: 0,
            bytes_in: 0,
            bytes_out: 0,
            gpu,
            arena,
            w,
            b,
            plan,
            slot_bytes,
        };
        e.derive_filler()?;
        e.capture()?;
        e.fill_kv()?;
        Ok(e)
    }

    pub fn shape(&self) -> BatchShape {
        self.shape
    }

    pub fn config(&self) -> &Qwen3Config {
        &self.cfg
    }

    /// The kind of the next step: a prefill step when its index is a multiple of the cadence.
    pub fn next_kind(&self) -> StepKind {
        if self.index.is_multiple_of(self.shape.cadence as u64) {
            StepKind::Prefill
        } else {
            StepKind::Decode
        }
    }

    /// Whether a request of `prompt` tokens that asks for `max_tokens` fits the class: its last
    /// token comes from the row at position `prompt + max_tokens - 2`, which must lie in it. To be
    /// asked before the request takes a slot; `step` refuses a row past the class as well.
    pub fn admit(&self, prompt: usize, max_tokens: usize) -> Result<()> {
        if prompt == 0 || max_tokens == 0 {
            return format_err(format!(
                "a request of {prompt} prompt tokens for {max_tokens} tokens: both must be positive"
            ));
        }
        match prompt.checked_add(max_tokens - 1) {
            Some(end) if end <= self.shape.class => Ok(()),
            _ => format_err(format!(
                "prompt and completion exceed the class: {prompt} + {max_tokens} tokens for a class of {}",
                self.shape.class
            )),
        }
    }

    /// Runs one step: `prepare`, then `launch`. A caller's error (ops of another length, a chunk
    /// on a decode step, a `Next` on a slot with no live request, a chunk that does not continue
    /// its slot's prompt, a row at or past the class, a token outside the vocabulary) is refused
    /// before any GPU work and changes nothing but a step prepared before, which it drops. A
    /// failure on the GPU zeroes the client data and poisons the engine.
    pub fn step(&mut self, input: &StepIn) -> Result<StepOut<'_>> {
        self.prepare(input)?;
        self.launch()
    }

    /// The host part of a step that depends on the slots and on the input: the caller's step is
    /// checked against the slots (refused as by `step`) and written in the input block, with no
    /// driver call. A step prepared before is dropped first, refused or not. SECURITY: a caller
    /// that sets the time of its steps (a server stepping on a grid) prepares before it waits,
    /// and launches at the step's time: the time of this work, which follows the slots, then
    /// lies before the wait and not between the step's time and its first driver call.
    pub fn prepare(&mut self, input: &StepIn) -> Result<()> {
        self.prepared = None;
        wipe(&mut self.block[..]);
        self.refuse_poisoned()?;
        let kind = self.next_kind();
        let plan = self.check_step(input, kind)?;
        self.fill_block(input, &plan);
        #[cfg(feature = "fault-hooks")]
        self.free_step(input, &plan);
        self.prepared = Some((kind, plan));
        Ok(())
    }

    /// Runs the step `prepare` wrote: its first driver call (the input block in) comes before
    /// any work that depends on the slots. Refused before any GPU work if no step is prepared.
    /// A failure on the GPU zeroes the client data and poisons the engine.
    pub fn launch(&mut self) -> Result<StepOut<'_>> {
        self.refuse_poisoned()?;
        let Some((kind, plan)) = self.prepared.take() else {
            return format_err("no prepared step: prepare one first");
        };
        struct Unwound<'e> {
            e: &'e mut BatchEngine,
            done: bool,
        }
        impl Drop for Unwound<'_> {
            fn drop(&mut self) {
                if !self.done {
                    self.e.fail();
                }
            }
        }
        let mut guard = Unwound {
            e: self,
            done: false,
        };
        let ran = guard.e.run_step(kind);
        wipe(&mut guard.e.block[..]);
        if ran.is_err() {
            guard.e.fail();
        }
        guard.done = true;
        drop(guard);
        ran?;
        // Every step, busy or at rest, ends the same way: its transient buffers zeroed, the
        // spare the filler again (the graph's last launch), each released slot the filler from
        // its scrub step. So rest needs no work of its own and the count goes on: no step tells
        // when the batch empties. The zeroing is the step's last driver call: the bookkeeping of
        // the slots below, whose time depends on them, comes after it and before the next step,
        // never between two driver calls the host can time. The output box was waited for in
        // `run_step`: it is read below with no driver call (`HostFloats::waited`), and checked
        // here, so that nothing after the bookkeeping can fail.
        if let Err(err) = self.clear_transients() {
            self.fail();
            return Err(err);
        }
        if self
            .host_out
            .as_ref()
            .and_then(HostFloats::waited)
            .is_none()
        {
            self.fail();
            return Err(Error::Gpu(
                "the output box is gone, or a copy into it was not waited for".into(),
            ));
        }
        let index = self.index;
        #[cfg(feature = "fault-hooks")]
        let at_bookkeeping = (self.gpu.counts(), self.gpu.driver_entries());
        self.apply(&plan);
        let s = self.shape.slots;
        let rows = self
            .host_out
            .as_ref()
            .and_then(HostFloats::waited)
            .map_or(&[][..], |v| &v[s..]);
        #[cfg(feature = "fault-hooks")]
        {
            self.after_bookkeeping = calls_since(at_bookkeeping.0, self.gpu.counts());
            self.entries_after_bookkeeping = self.gpu.driver_entries() - at_bookkeeping.1;
        }
        Ok(StepOut {
            kind,
            index,
            words: &self.words[..],
            rows,
        })
    }

    /// True once the slot has no request and its filling step has run.
    pub fn slot_free(&self, slot: usize) -> bool {
        self.slots.get(slot).is_some_and(|s| s.state == State::Free)
    }

    /// Ends every request: zeroes the arena's client data, the page-locked buffers and the
    /// words, fills every K/V region with the filler, and frees every slot. The way out of a
    /// poisoned engine.
    pub fn scrub_all(&mut self) -> Result<()> {
        self.poisoned = true;
        self.scrub_device(true, true)?;
        self.reset();
        self.poisoned = false;
        Ok(())
    }

    /// The K/V filler, bf16 bits `[layer][k|v][FILLER_ROWS][kv_dim]`: computed at build from
    /// public tokens only (`derive_filler`), the same for every build of a model and shape.
    pub fn kv_filler(&self) -> Result<Vec<u16>> {
        let mut b = vec![0u8; self.b.filler.len() as usize];
        self.arena.read(self.b.filler, 0, &mut b)?;
        Ok(b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect())
    }

    /// The rows of `slot` (the spare for `slot` = S), at positions `from` and on, of every layer's
    /// K and V, that differ from the filler's row of their position (`p % FILLER_ROWS`).
    pub fn kv_rows_unlike_filler(&self, slot: usize, from: usize) -> Result<u64> {
        let (s, class) = (self.shape.slots, self.shape.class);
        if slot > s || from > class {
            return format_err(format!(
                "slot {slot} from position {from}: {s} slots of class {class}"
            ));
        }
        let row = self.cfg.kv_dim() * 2;
        let plane = (class * row) as u64;
        let mut filler = Wiped::<u8>::zeroed(self.b.filler.len() as usize);
        self.arena.read(self.b.filler, 0, &mut filler[..])?;
        let mut buf = Wiped::<u8>::zeroed((class - from) * row);
        let mut unlike = 0;
        for half in 0..2 * self.cfg.num_hidden_layers {
            let at = slot as u64 * self.slot_bytes + half as u64 * plane + (from * row) as u64;
            self.arena.read(self.b.kv, at, &mut buf[..])?;
            for (i, got) in buf.chunks_exact(row).enumerate() {
                let f = (half * FILLER_ROWS + (from + i) % FILLER_ROWS) * row;
                if got != &filler[f..f + row] {
                    unlike += 1;
                }
            }
        }
        Ok(unlike)
    }

    /// True when every client byte of the arena (input block, activations, logits, output box,
    /// cuBLAS workspace, next tokens) reads back as zero, and every K/V row of every slot and of
    /// the spare as the filler's row of its position: what the engine holds after any step that
    /// leaves no slot live.
    pub fn client_data_is_clear(&self) -> Result<bool> {
        const STEP: u64 = 64 << 20;
        let mut buf = Wiped::<u8>::zeroed(STEP as usize);
        let kv = self.b.kv.offset();
        for r in self
            .arena
            .regions()
            .iter()
            .filter(|r| r.class == Class::ClientData && r.offset != kv)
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
        for slot in 0..=self.shape.slots {
            if self.kv_rows_unlike_filler(slot, 0)? != 0 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// True when the transient client buffers (input block, decode and chunk rows, activations,
    /// logits, output box, cuBLAS workspace, attention state) read back as zero: everything of the
    /// arena's client data but the K/V regions and the next tokens, which a step carries to the
    /// next one.
    pub fn transients_are_zero(&self) -> Result<bool> {
        const STEP: u64 = 64 << 20;
        let mut buf = Wiped::<u8>::zeroed(STEP as usize);
        let carried = [self.b.kv.offset(), self.b.next_tok.offset()];
        for r in self
            .arena
            .regions()
            .iter()
            .filter(|r| r.class == Class::ClientData && !carried.contains(&r.offset))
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

    /// The K/V region of `slot` (the spare for S), `[layer][k|v][class][kv_dim]` bf16 bits; only
    /// with the `fault-hooks` feature, for the tests that measure what the region holds.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn slot_kv_bits(&self, slot: usize) -> Result<Vec<u16>> {
        if slot > self.shape.slots {
            return format_err(format!("slot {slot} of {}", self.shape.slots));
        }
        let mut b = vec![0u8; self.slot_bytes as usize];
        self.arena
            .read(self.b.kv, slot as u64 * self.slot_bytes, &mut b)?;
        Ok(b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect())
    }

    /// True when the host memory that carries client data holds none: the staging memory of the
    /// copies and the input block are zero, and the output box holds zero rows and `DUMMY_WORD`
    /// or zero words (what a step with no real row copies out).
    pub fn host_buffers_are_clear(&self) -> bool {
        let s = self.shape.slots;
        let quiet = |w: u32| w == 0 || w == DUMMY_WORD;
        self.gpu.staging_is_zero()
            && self.block.iter().all(|&w| w == 0)
            && self.words.iter().all(|&w| quiet(w))
            && self.host_out.as_ref().is_some_and(|h| {
                h.values().is_ok_and(|v| {
                    v[..s].iter().all(|x| quiet(x.to_bits()))
                        && v[s..].iter().all(|x| x.to_bits() == 0)
                })
            })
    }

    pub fn describe(&self) -> BatchDescription {
        let g = &self.gpu;
        let s = self.shape.slots as u64;
        let base = self.b.kv.offset();
        let range = |i: u64| KvRange {
            offset: base + i * self.slot_bytes,
            len: self.slot_bytes,
        };
        BatchDescription {
            shape: self.shape,
            decode_nodes: self.decode.as_ref().map_or(0, Graph::nodes),
            prefill_nodes: self.prefill.as_ref().map_or(0, Graph::nodes),
            slot_bytes: self.slot_bytes,
            kv_bytes: self.b.kv.len(),
            slot_kv: (0..s).map(range).collect(),
            spare_kv: range(s),
            splits: self.plan.splits,
            bytes_in: self.block_bytes(),
            bytes_out: self.out_bytes(),
            arena_bytes: Backing::len(self.arena.backing()),
            gpu: format!(
                "{} (cc {}.{}, {} SMs, cubin {}), driver {}, cuBLAS {}",
                g.name, g.cc.0, g.cc.1, g.sms, g.arch, g.driver_version, g.cublas_version
            ),
        }
    }

    /// Driver calls made through this engine's context so far.
    pub fn counts(&self) -> Counts {
        self.gpu.counts()
    }

    /// Driver calls the last step made once its bookkeeping of the slots had begun; only with the
    /// `fault-hooks` feature, for the test that no driver call follows that work, whose time
    /// depends on the slots.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn calls_after_bookkeeping(&self) -> Counts {
        self.after_bookkeeping
    }

    /// Entries into the driver (`Gpu::driver_entries`: any call, counted or not) the last step
    /// made once its bookkeeping of the slots had begun, up to its return; only with the
    /// `fault-hooks` feature, as `calls_after_bookkeeping`.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn entries_after_bookkeeping(&self) -> u64 {
        self.entries_after_bookkeeping
    }

    /// Bytes copied to the device and to the host by the steps so far.
    pub fn exchanged(&self) -> (u64, u64) {
        (self.bytes_in, self.bytes_out)
    }

    /// Fills the K/V region of `slot` (the spare for S) with NaN; only with the `fault-hooks`
    /// feature, for the tests of a slot whose rows turn NaN.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn fill_slot_nan(&mut self, slot: usize) -> Result<()> {
        if slot > self.shape.slots {
            return format_err(format!("slot {slot} of {}", self.shape.slots));
        }
        let at = self.arena.addr(self.b.kv, slot as u64 * self.slot_bytes)?;
        // SAFETY: one region of the K/V slice of the arena, slot_bytes long (a multiple of 4).
        unsafe {
            self.gpu
                .memset_u32(at, 0x7FC0_7FC0, (self.slot_bytes / 4) as usize)?
        };
        self.gpu.sync()
    }

    /// With `on`, the steps run today's kernels, which stop early, in place of the blind ones:
    /// the decode attention is the split-K kernel once per slot over its own positions, the
    /// prefill attention the tensor-core kernel over the chunk's real rows alone (none without a
    /// chunk), the filler kernel runs only for a released slot, and the output box is copied
    /// whole only when a slot in `Mode::Host` has a real row (its words alone otherwise). The
    /// launches are direct, not the captured graphs; the slots and their K/V are kept. Only with
    /// the `fault-hooks` feature: the positive control of the blindness tests, which must tell
    /// apart what the blind steps do not. A step prepared before is dropped, as it was written
    /// for the kernels of before: prepare it again.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn free_kernels(&mut self, on: bool) -> Result<()> {
        self.prepared = None;
        wipe(&mut self.block[..]);
        self.refuse_poisoned()?;
        if !on {
            if let Some(mut f) = self.free.take() {
                f.arena.scrub_client_data()?;
            }
            return Ok(());
        }
        if self.free.is_some() {
            return Ok(());
        }
        let qh = self.cfg.num_attention_heads;
        let split = self.gpu.split_plan(qh, self.cfg.num_key_value_heads)?;
        let mut a = Arena::new();
        let state = a.alloc(
            "free_split_state",
            split_state_bytes(qh, split.splits),
            Class::ClientData,
        )?;
        let mut arena = a.freeze(|len| self.gpu.allocate(len))?;
        arena.scrub_client_data()?;
        self.free = Some(Free {
            arena,
            state,
            split,
            scrub: true,
            chunk: None,
            rows: true,
            dirty: true,
        });
        Ok(())
    }

    /// What a step of `free_kernels(true)` needs on the host: whether it fills a released slot,
    /// its chunk's slot and rows, whether a slot in `Mode::Host` has a real row.
    #[cfg(feature = "fault-hooks")]
    fn free_step(&mut self, input: &StepIn, plan: &Plan) {
        let Some(f) = self.free.as_mut() else {
            return;
        };
        f.scrub = plan.target.is_some();
        f.chunk = input.chunk.map(|c| (c.slot, u32_of(c.tokens.len())));
        let fed_host = plan.fed.iter().any(|&k| self.slots[k].mode == Mode::Host);
        let chunk_host = plan
            .chunk
            .is_some_and(|(_, _, last, mode)| last && mode == Mode::Host);
        f.rows = fed_host || chunk_host;
    }

    /// The GPU part of a step of `free_kernels(true)`: the input block in, the launches one by
    /// one, the words out and the rows only if a slot in `Mode::Host` has one (the host rows are
    /// zeroed first when an earlier step left rows there).
    #[cfg(feature = "fault-hooks")]
    fn run_free(&mut self, kind: StepKind) -> Result<()> {
        let s = self.shape.slots;
        self.arena
            .write(self.b.input, 0, as_bytes(&self.block[..]))?;
        self.bytes_in += self.block_bytes();
        self.launches(kind)?;
        let f = self
            .free
            .as_mut()
            .ok_or_else(|| Error::Gpu("free kernels are off".into()))?;
        let out = self
            .host_out
            .as_mut()
            .ok_or_else(|| Error::Gpu("the output box is gone".into()))?;
        let n = if f.rows {
            s + s * self.cfg.vocab_size
        } else {
            if f.dirty {
                out.zero()?;
            }
            s
        };
        out.fetch(&self.arena, self.b.outbox, 0, n)?;
        f.dirty = f.rows;
        let v = out.values()?;
        self.bytes_out += n as u64 * 4;
        for (w, x) in self.words.iter_mut().zip(&v[..s]) {
            *w = x.to_bits();
        }
        Ok(())
    }

    /// The attention of one layer of a step of `free_kernels(true)`: the decode rows, slot by
    /// slot, the split-K kernel over positions 0..=pos of the slot's row (a dummy row reads
    /// position 0); a chunk's real rows, the tensor-core kernel over its slot's positions up to
    /// theirs, none without a chunk.
    ///
    /// # Safety
    ///
    /// `pass`'s contract: `q` and `att` hold S decode rows or P chunk rows, `kv` is one layer of
    /// the engine's K/V (S slots and the spare, `slot_bytes` apart), `row_pos` the S positions of
    /// the input block and `desc` its chunk descriptor.
    #[cfg(feature = "fault-hooks")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn free_attention(
        &self,
        f: &Free,
        q: u64,
        kv: u64,
        att: u64,
        row_pos: u64,
        desc: u64,
        decode: bool,
    ) -> Result<()> {
        let (c, g, sh) = (&self.cfg, &self.gpu, self.shape);
        let qh = u32_of(c.num_attention_heads);
        let kvh = u32_of(c.num_key_value_heads);
        let (class, scale) = (u32_of(sh.class), attn_scale(c.head_dim));
        let plane = (sh.class * c.kv_dim() * 2) as u64;
        let row = (c.q_dim() * 2) as u64;
        if decode {
            for s in 0..sh.slots as u64 {
                let k = kv + s * self.slot_bytes;
                // SAFETY: slot s's q, output and position, its K and V planes of `class` rows in
                // this layer, the split state of one slot (the launches of the stream run in
                // order: the merge of slot s reads the state before slot s + 1 writes it).
                unsafe {
                    launch_split(
                        g,
                        &f.split,
                        SplitMerge::Kernel,
                        q + s * row,
                        k,
                        k + plane,
                        f.arena.ptr(f.state)?,
                        0,
                        att + s * row,
                        row_pos + 4 * s,
                        qh,
                        kvh,
                        class,
                        scale,
                    )?
                };
            }
            return Ok(());
        }
        let Some((slot, rows)) = f.chunk else {
            return Ok(());
        };
        let k = kv + slot as u64 * self.slot_bytes;
        // SAFETY: the chunk's `rows` real rows of q and of the output, its slot's K and V planes
        // in this layer, its offset (the descriptor's second word) as the first row's position.
        unsafe {
            launch_prefill(
                g,
                PrefillAttention::Mma,
                q,
                k,
                k + plane,
                att,
                desc + 4,
                rows,
                qh,
                kvh,
                class,
                scale,
            )
        }
    }

    fn block_bytes(&self) -> u64 {
        self.block.len() as u64 * 4
    }

    fn out_bytes(&self) -> u64 {
        (self.shape.slots + self.shape.slots * self.cfg.vocab_size) as u64 * 4
    }

    fn refuse_poisoned(&self) -> Result<()> {
        if self.poisoned {
            return Err(Error::Gpu(
                "the batch is poisoned: a step or a zeroing of client data failed; nothing runs \
                 until `scrub_all` has zeroed it again"
                    .into(),
            ));
        }
        Ok(())
    }

    /// The caller's step against the slots and the shape; nothing is changed.
    fn check_step(&self, input: &StepIn, kind: StepKind) -> Result<Plan> {
        let (s, class, p) = (self.shape.slots, self.shape.class, self.shape.chunk);
        let vocab = self.cfg.vocab_size;
        let over = |rows: usize| {
            format!(
                "prompt and completion exceed the class: a row at position {rows} in a class of {class}"
            )
        };
        if input.ops.len() != s {
            return format_err(format!("{} ops for {s} slots", input.ops.len()));
        }
        let mut plan = Plan {
            fed: Vec::new(),
            released: Vec::new(),
            chunk: None,
            target: None,
            emit: Vec::new(),
        };
        for (k, op) in input.ops.iter().enumerate() {
            let slot = self.slots[k];
            match *op {
                SlotOp::Idle | SlotOp::Hold => {}
                SlotOp::Next { host_token } => {
                    match slot.state {
                        State::Decode => {}
                        State::Failed => {
                            return format_err(format!(
                                "slot {k} failed (its last row had no finite maximum): release it"
                            ))
                        }
                        State::Free => return format_err(format!("Next on free slot {k}")),
                        State::Prefill => {
                            return format_err(format!("Next on slot {k} before its last chunk"))
                        }
                        State::Queued => return format_err(format!("Next on released slot {k}")),
                    }
                    if host_token.is_some_and(|t| t as usize >= vocab) {
                        return format_err(format!(
                            "slot {k}: a host token outside the vocabulary of {vocab}"
                        ));
                    }
                    if slot.next >= class {
                        return format_err(over(slot.next));
                    }
                    plan.fed.push(k);
                    plan.emit.push(k);
                }
                SlotOp::Release => match slot.state {
                    State::Prefill | State::Decode | State::Failed => plan.released.push(k),
                    State::Free => return format_err(format!("Release of free slot {k}")),
                    State::Queued => return format_err(format!("slot {k} is already released")),
                },
            }
        }
        if let Some(c) = &input.chunk {
            if kind == StepKind::Decode {
                return format_err("a chunk on a decode step");
            }
            if c.slot >= s {
                return format_err(format!("a chunk for slot {} of {s}", c.slot));
            }
            if input.ops[c.slot] != SlotOp::Idle {
                return format_err(format!("slot {}: a chunk and an op in one step", c.slot));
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
            let slot = self.slots[c.slot];
            let continues = slot.state == State::Prefill && slot.next == c.offset;
            if c.offset == 0 && slot.state != State::Free {
                return format_err(format!(
                    "a first chunk for slot {}, which is not free",
                    c.slot
                ));
            }
            if c.offset != 0 && !(continues && slot.mode == c.mode) {
                return format_err(format!(
                    "a chunk at offset {} for slot {}, which does not continue its prompt there",
                    c.offset, c.slot
                ));
            }
            let end = c.offset + n;
            if end > class || (!c.last && end >= class) {
                return format_err(over(end));
            }
            if c.tokens.iter().any(|&t| t as usize >= vocab) {
                return format_err(format!("a chunk token outside the vocabulary of {vocab}"));
            }
            plan.chunk = Some((c.slot, end, c.last, c.mode));
            if c.last {
                plan.emit.push(c.slot);
            }
        }
        plan.target = self
            .queue
            .front()
            .copied()
            .or_else(|| plan.released.first().copied());
        Ok(plan)
    }

    /// Writes the input block of a checked step.
    fn fill_block(&mut self, input: &StepIn, plan: &Plan) {
        let s = self.shape.slots;
        let l = Layout { slots: s };
        let blk = &mut self.block;
        // A zero block: no slot has a real row (BATCH_OP_NONE), none emits, no host token.
        wipe(&mut blk[..]);
        for &k in &plan.fed {
            let SlotOp::Next { host_token } = input.ops[k] else {
                continue;
            };
            blk[l.op(k)] = match host_token {
                Some(_) => BATCH_OP_HOST,
                None => BATCH_OP_DEVICE,
            };
            blk[l.host(k)] = host_token.unwrap_or(0);
            blk[l.pos(k)] = u32_of(self.slots[k].next);
            let mut flags = BATCH_EMIT_WORD;
            if self.slots[k].mode == Mode::Host {
                flags |= BATCH_EMIT_ROW;
            }
            blk[l.emit(k)] = flags;
        }
        match &input.chunk {
            Some(c) => {
                blk[l.desc()] = u32_of(c.slot);
                blk[l.desc() + 1] = u32_of(c.offset);
                blk[l.desc() + 2] = u32_of(c.tokens.len());
                blk[l.tokens()..l.tokens() + c.tokens.len()].copy_from_slice(c.tokens);
                if c.last {
                    let mut flags = BATCH_EMIT_WORD | BATCH_EMIT_HEAD;
                    if c.mode == Mode::Host {
                        flags |= BATCH_EMIT_ROW;
                    }
                    blk[l.emit(c.slot)] = flags;
                }
            }
            None => {
                blk[l.desc()] = u32_of(s);
                blk[l.desc() + 1] = 0;
                blk[l.desc() + 2] = 1;
            }
        }
        blk[l.scrub()] = u32_of(plan.target.unwrap_or(s));
        blk[l.step()] = self.index as u32;
    }

    /// The GPU part of a step: the input block in, the graph, the output box out.
    fn run_step(&mut self, kind: StepKind) -> Result<()> {
        #[cfg(feature = "fault-hooks")]
        if self.free.is_some() {
            return self.run_free(kind);
        }
        let s = self.shape.slots;
        self.arena
            .write(self.b.input, 0, as_bytes(&self.block[..]))?;
        self.bytes_in += self.block_bytes();
        let graph = match kind {
            StepKind::Decode => self.decode.as_ref(),
            StepKind::Prefill => self.prefill.as_ref(),
        }
        .ok_or_else(|| Error::Gpu("the batch has no graph".into()))?;
        // SAFETY: the graph was captured on this engine's arena, which lives as long as it.
        unsafe { self.gpu.launch_graph(graph)? };
        let n = s + s * self.cfg.vocab_size;
        let out_bytes = self.out_bytes();
        let out = self
            .host_out
            .as_mut()
            .ok_or_else(|| Error::Gpu("the output box is gone".into()))?;
        out.fetch(&self.arena, self.b.outbox, 0, n)?;
        let v = out.values()?;
        self.bytes_out += out_bytes;
        for (w, x) in self.words.iter_mut().zip(&v[..s]) {
            *w = x.to_bits();
        }
        Ok(())
    }

    /// The end of every step: the transient client buffers zeroed, one span of the arena
    /// (`Bufs`), and the staging memory of the input block.
    fn clear_transients(&mut self) -> Result<()> {
        self.arena
            .zero_client_span(self.b.input, self.b.attn_state)?;
        self.gpu.zero_staging()
    }

    /// The slots after a step that ran.
    fn apply(&mut self, plan: &Plan) {
        let vocab = self.cfg.vocab_size;
        let failed: Vec<usize> = plan
            .emit
            .iter()
            .copied()
            .filter(|&k| self.words[k] as usize >= vocab)
            .collect();
        for &k in &plan.fed {
            self.slots[k].next += 1;
        }
        if let Some((k, end, last, mode)) = plan.chunk {
            self.slots[k] = Slot {
                state: if last { State::Decode } else { State::Prefill },
                mode,
                next: end,
            };
        }
        for &k in &failed {
            self.slots[k].state = State::Failed;
        }
        for &k in &plan.released {
            self.slots[k].state = State::Queued;
            self.queue.push_back(k);
        }
        if let Some(t) = plan.target {
            let popped = self.queue.pop_front();
            debug_assert_eq!(popped, Some(t));
            self.slots[t] = FREE;
        }
        self.index += 1;
    }

    fn reset(&mut self) {
        self.prepared = None;
        self.slots.iter_mut().for_each(|s| *s = FREE);
        self.queue.clear();
        self.index = 0;
    }

    /// A step that failed or panicked: everything zeroed if it can be, every request dropped,
    /// the engine poisoned (`scrub_all` fills the K/V again).
    fn fail(&mut self) {
        let _ = self.scrub_device(true, false);
        self.reset();
        self.poisoned = true;
    }

    /// Zeroes the arena's client data and the staging memory; with `host`, the output box and the
    /// words too; with `fill`, then fills every K/V region with the filler (`fill_kv`), as the
    /// engine holds them at rest. Poisoned until it has succeeded.
    fn scrub_device(&mut self, host: bool, fill: bool) -> Result<()> {
        self.poisoned = true;
        let mut first = self.arena.scrub_client_data().err();
        if fill && first.is_none() {
            first = self.fill_kv().err();
        }
        if let Err(e) = self.gpu.zero_staging() {
            first.get_or_insert(e);
        }
        #[cfg(feature = "fault-hooks")]
        if let Some(f) = self.free.as_mut() {
            if let Err(e) = f.arena.scrub_client_data() {
                first.get_or_insert(e);
            }
        }
        wipe(&mut self.block[..]);
        if host {
            if let Some(h) = self.host_out.as_mut() {
                if let Err(e) = h.zero() {
                    first.get_or_insert(e);
                }
            }
            wipe(&mut self.words[..]);
        }
        match first {
            Some(e) => Err(e),
            None => {
                self.poisoned = false;
                Ok(())
            }
        }
    }

    /// The K/V filler, from public tokens only, before any request: one eager prefill step whose
    /// chunk is the spare's, every row a dummy token of step `FILLER_STEP`, every row's limit its
    /// own (`rows` = P): a causal prefill of P public tokens into the spare at positions 0..P.
    /// The filler is the K and V rows P - FILLER_ROWS..P of each layer (the last ones, away from
    /// position 0, whose keys are those of an attention sink), checked finite and not all zero,
    /// then the client buffers are zeroed. Poisoned until all of it has succeeded.
    fn derive_filler(&mut self) -> Result<()> {
        self.poisoned = true;
        let (s, p) = (self.shape.slots, self.shape.chunk);
        let l = Layout { slots: s };
        self.arena
            .write(self.b.filler, 0, &vec![0u8; self.b.filler.len() as usize])?;
        let mut block = vec![0u32; l.words(p)];
        block[l.desc()] = u32_of(s);
        block[l.desc() + 2] = u32_of(p);
        block[l.scrub()] = u32_of(s);
        block[l.step()] = FILLER_STEP;
        self.arena.write(self.b.input, 0, as_bytes(&block))?;
        // Not `launches`: its last launch would fill the spare from the filler, still zero here,
        // over the rows read below.
        self.step_launches(StepKind::Prefill)?;
        self.gpu.sync()?;
        let row = (self.cfg.kv_dim() * 2) as u64;
        let plane = self.shape.class as u64 * row;
        let rows = FILLER_ROWS as u64 * row;
        let mut f = vec![0u8; self.b.filler.len() as usize];
        for (half, out) in f.chunks_exact_mut(rows as usize).enumerate() {
            let at =
                s as u64 * self.slot_bytes + half as u64 * plane + (p - FILLER_ROWS) as u64 * row;
            self.arena.read(self.b.kv, at, out)?;
        }
        let bits = || f.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c));
        if bits().any(|b| b & 0x7f80 == 0x7f80) {
            return format_err("the K/V filler has a value that is not finite");
        }
        if bits().all(|b| b & 0x7fff == 0) {
            return format_err("the K/V filler is zero");
        }
        self.arena.write(self.b.filler, 0, &f)?;
        self.arena.scrub_client_data()?;
        self.poisoned = false;
        Ok(())
    }

    /// One eager step of each kind on the zeroed client buffers (cuBLAS and the driver load their
    /// code lazily, which a capture must not see), then the capture of the same launches, then
    /// the zeroing of the client buffers (`build` then fills the K/V). Poisoned until all of it
    /// has succeeded.
    fn capture(&mut self) -> Result<()> {
        self.poisoned = true;
        for kind in [StepKind::Decode, StepKind::Prefill] {
            self.launches(kind)?;
            self.gpu.sync()?;
            let graph = self.gpu.capture(|| self.launches(kind))?;
            self.arena.scrub_client_data()?;
            match kind {
                StepKind::Decode => self.decode = Some(graph),
                StepKind::Prefill => self.prefill = Some(graph),
            }
        }
        self.poisoned = false;
        Ok(())
    }

    /// The filler kernel over `regions` K/V regions from the one the input block names (one in a
    /// step; S + 1 from region 0, the input block zeroed, in `fill_kv`).
    fn launch_fill(&self, regions: usize) -> Result<()> {
        self.launch_fill_from(self.b.input, regions)
    }

    /// The filler kernel over `regions` K/V regions from the one `named`'s scrub word names:
    /// the input block, or `spare_in` for the spare alone.
    fn launch_fill_from(&self, named: Slice, regions: usize) -> Result<()> {
        let (g, a, b) = (&self.gpu, &self.arena, &self.b);
        let row16 = self.cfg.kv_dim() * 2 / 16;
        // SAFETY: the input block of `Layout`, the K/V slice of S + 1 regions of slot_bytes (a
        // whole number of [class][kv_dim] bf16 planes, kv_dim a multiple of 8), the filler of
        // [layers][2][FILLER_ROWS][kv_dim] bf16 and S + 1 next tokens, all of `plan_bufs`; the
        // kernel clamps every region to the spare.
        unsafe {
            launch!(g, g.f.batch_scrub, (SCRUB_BLOCKS, 1), 256;
                a.ptr(named)?, a.ptr(b.kv)?, a.ptr(b.filler)?, a.ptr(b.next_tok)?,
                u32_of(self.shape.slots), u32_of((self.slot_bytes / 16) as usize), u32_of(regions),
                u32_of(row16), u32_of(self.shape.class), u32_of(FILLER_ROWS))
        }
    }

    /// Every K/V region, the S slots and the spare, filled with the filler, on zeroed client
    /// buffers (the input block names region 0): at build and in `scrub_all`, after the
    /// zeroing of the arena. No region keeps a word of a request, nor the zeros of the zeroing.
    fn fill_kv(&mut self) -> Result<()> {
        self.launch_fill(self.shape.slots + 1)?;
        self.gpu.sync()
    }

    /// The launches of one step of `kind`, every value read from the input block on the device:
    /// no host copy and no synchronization, so the sequence can be captured into a graph. The
    /// step's work, then the spare back to the filler, whatever this step's dummy rows wrote
    /// there, in every step: what the engine holds when no slot is live needs no work of its own.
    fn launches(&self, kind: StepKind) -> Result<()> {
        self.step_launches(kind)?;
        self.launch_fill_from(self.b.spare_in, 1)
    }

    /// The launches of one step of `kind` without the spare's fill that ends every step: what
    /// `derive_filler` runs, since the filler is read from the rows its prefill writes in the
    /// spare, while the filler buffer is still zero.
    fn step_launches(&self, kind: StepKind) -> Result<()> {
        let (c, g, a, b, w) = (&self.cfg, &self.gpu, &self.arena, &self.b, &self.w);
        let (s, p) = (self.shape.slots, self.shape.chunk);
        let l = Layout { slots: s };
        let (s32, p32, v32, h32) = (
            u32_of(s),
            u32_of(p),
            u32_of(c.vocab_size),
            u32_of(c.hidden_size),
        );
        let input = a.ptr(b.input)?;
        let next_tok = a.ptr(b.next_tok)?;
        let head = w.lm_head.unwrap_or(w.embed);
        let logits = a.ptr(b.logits)?;
        // A step of `free_kernels(true)` fills a released slot only, not the spare.
        #[cfg(feature = "fault-hooks")]
        let scrub = self.free.as_ref().is_none_or(|f| f.scrub);
        #[cfg(not(feature = "fault-hooks"))]
        let scrub = true;
        // SAFETY: every address is a slice of `self.arena` that `plan_bufs` and the weight plan
        // sized for this shape and config: the input block of `Layout`, S + 1 next tokens, S
        // decode and P chunk rows, S + 1 logits and argmax rows, the output box of S words and S
        // rows. The arena outlives the launches: the engine synchronizes before it drops, and a
        // replayed graph runs on the same arena.
        unsafe {
            launch!(g, g.f.batch_feed, (u32_of((s + p).div_ceil(128)), 1), 128;
                input, next_tok, a.ptr(b.dec_tokens)?, a.ptr(b.dec_slot)?, a.ptr(b.chunk_tokens)?,
                a.ptr(b.chunk_slot)?, a.ptr(b.chunk_pos)?, s32, p32, v32)?;
            if scrub {
                self.launch_fill(1)?;
            }
            let pos = a.addr(b.input, (l.pos(0) * 4) as u64)?;
            self.pass(s, a.ptr(b.dec_tokens)?, a.ptr(b.dec_slot)?, pos, p, true)?;
            g.gemm(
                a.ptr(head)?,
                c.vocab_size,
                c.hidden_size,
                a.ptr(b.normed)?,
                s,
                logits,
                Out::F32,
            )?;
            let rows = match kind {
                StepKind::Decode => s,
                StepKind::Prefill => {
                    self.pass(
                        p,
                        a.ptr(b.chunk_tokens)?,
                        a.ptr(b.chunk_slot)?,
                        a.ptr(b.chunk_pos)?,
                        0,
                        false,
                    )?;
                    launch!(g, g.f.batch_last_row, (1, 1), 256; input, a.ptr(b.normed)?, a.ptr(b.head_in)?, s32, p32, h32)?;
                    let row = a.addr(b.logits, (s * c.vocab_size * 4) as u64)?;
                    g.gemm(
                        a.ptr(head)?,
                        c.vocab_size,
                        c.hidden_size,
                        a.ptr(b.head_in)?,
                        1,
                        row,
                        Out::F32,
                    )?;
                    s + 1
                }
            };
            launch!(g, g.f.argmax, (u32_of(rows), 1), 1024; logits, v32, a.ptr(b.argmax)?)?;
            launch!(g, g.f.batch_outbox, (OUTBOX_BLOCKS, s32), 256;
                input, logits, a.ptr(b.argmax)?, next_tok, a.ptr(b.outbox)?, s32, v32)?;
        }
        Ok(())
    }

    /// One pass of `n` rows through every layer and the final norm (into `normed`): the decode
    /// rows (`decode`, one per slot, the blind decode attention) or a chunk's rows (the blind
    /// prefill attention). Each row's token, slot and position are read from the device.
    ///
    /// # Safety
    ///
    /// `tokens`, `row_slot` and `row_pos` hold `n` u32 of this engine's arena, and the input block
    /// holds the descriptor of the chunk; `n` is S for the decode rows and P for a chunk.
    #[allow(clippy::too_many_arguments)]
    unsafe fn pass(
        &self,
        n: usize,
        tokens: u64,
        row_slot: u64,
        row_pos: u64,
        spare_base: usize,
        decode: bool,
    ) -> Result<()> {
        let (c, g, a, b, w) = (&self.cfg, &self.gpu, &self.arena, &self.b, &self.w);
        let sh = self.shape;
        let (h, qd, inter) = (c.hidden_size, c.q_dim(), c.intermediate_size);
        let heads = Heads {
            q_heads: c.num_attention_heads,
            kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
        };
        let eps = c.rms_norm_eps as f32;
        let nn = u32_of(n);
        let layer = (2 * sh.class * c.kv_dim() * 2) as u64;
        let slot_stride = (self.slot_bytes / 2) as usize;
        let l = Layout { slots: sh.slots };
        let desc = a.addr(b.input, (l.desc() * 4) as u64)?;
        let (residual, delta, normed) = (a.ptr(b.residual)?, a.ptr(b.delta)?, a.ptr(b.normed)?);
        let (qkv, q, att) = (a.ptr(b.qkv)?, a.ptr(b.q)?, a.ptr(b.attn)?);
        let (gate_up, act) = (a.ptr(b.gate_up)?, a.ptr(b.act)?);
        // SAFETY: the caller's contract and `launches`'s: slices of the arena sized for max(S, P)
        // rows, the K/V of S slots and the spare, `slot_stride` bf16 each.
        unsafe {
            launch!(g, g.f.embedding, (nn, 1), 128; a.ptr(w.embed)?, tokens, delta, u32_of(h), u32_of(c.vocab_size))?;
            g.memset_u32(residual, 0, n * h)?;
            for (li, ls) in w.layers.iter().enumerate() {
                let kv = a.addr(b.kv, li as u64 * layer)?;
                launch!(g, g.f.add_rmsnorm, (nn, 1), 256; residual, delta, a.ptr(ls.input_norm)?, normed, u32_of(h), eps)?;
                g.gemm(a.ptr(ls.qkv)?, c.qkv_rows(), h, normed, n, qkv, Out::Bf16)?;
                // `weights::plan` gives a Qwen3 layer its q and k norms; the batch takes no
                // family without them (`build`).
                let (Some(q_norm), Some(k_norm)) = (ls.q_norm, ls.k_norm) else {
                    return Err(Error::Gpu(
                        "the blind batch: a layer without q and k norms".into(),
                    ));
                };
                launch_kv_write_rows(
                    g,
                    qkv,
                    a.ptr(q_norm)?,
                    a.ptr(k_norm)?,
                    a.ptr(b.inv_freq)?,
                    q,
                    kv,
                    row_slot,
                    row_pos,
                    &kv_rows_args(n, heads, sh.slots, sh.class, slot_stride, spare_base)?,
                    eps,
                )?;
                // A step of `free_kernels(true)` runs today's attention kernels instead.
                #[cfg(feature = "fault-hooks")]
                let blind = match &self.free {
                    Some(f) => {
                        self.free_attention(f, q, kv, att, row_pos, desc, decode)?;
                        false
                    }
                    None => true,
                };
                #[cfg(not(feature = "fault-hooks"))]
                let blind = true;
                if blind && decode {
                    launch_decode_blind(
                        g,
                        q,
                        kv,
                        a.ptr(b.attn_state)?,
                        att,
                        row_pos,
                        &decode_blind_args(g, self.plan, sh.slots, sh.class, slot_stride)?,
                    )?;
                } else if blind {
                    launch_prefill_blind(
                        g,
                        q,
                        kv,
                        att,
                        desc,
                        &prefill_blind_args(sh.chunk, heads, sh.slots, sh.class, slot_stride)?,
                    )?;
                }
                g.gemm(a.ptr(ls.o)?, h, qd, att, n, delta, Out::Bf16)?;
                launch!(g, g.f.add_rmsnorm, (nn, 1), 256; residual, delta, a.ptr(ls.post_norm)?, normed, u32_of(h), eps)?;
                g.gemm(
                    a.ptr(ls.gate_up)?,
                    2 * inter,
                    h,
                    normed,
                    n,
                    gate_up,
                    Out::Bf16,
                )?;
                launch!(g, g.f.swiglu, (u32_of(inter.div_ceil(256)), nn), 256; gate_up, act, u32_of(inter))?;
                g.gemm(a.ptr(ls.down)?, h, inter, act, n, delta, Out::Bf16)?;
            }
            launch!(g, g.f.add_rmsnorm, (nn, 1), 256; residual, delta, a.ptr(w.final_norm)?, normed, u32_of(h), eps)
        }
    }
}

impl Drop for BatchEngine {
    fn drop(&mut self) {
        if let Err(e) = self.scrub_device(true, false) {
            eprintln!("x0ne-core: client data not zeroed when the batch was dropped: {e}");
        }
    }
}

/// The driver calls made between two counts of the same context.
#[cfg(feature = "fault-hooks")]
fn calls_since(a: Counts, b: Counts) -> Counts {
    Counts {
        kernel_launches: b.kernel_launches - a.kernel_launches,
        graph_launches: b.graph_launches - a.graph_launches,
        gemms: b.gemms - a.gemms,
        htod: b.htod - a.htod,
        dtoh: b.dtoh - a.dtoh,
        memsets: b.memsets - a.memsets,
        syncs: b.syncs - a.syncs,
    }
}
