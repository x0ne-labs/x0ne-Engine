//! The kernel surface the tests in tests/e1_kernels.rs call: each entry point plans an
//! arena for its inputs and outputs, freezes it (the one allocation), uploads, runs one
//! kernel on GPU 0, reads the result back, and zeroes the client regions of the arena before
//! its memory is freed (`Kernels::scratch`; tests/kernels_scrub.rs).
//! Every size and position a kernel takes as a u32 is converted, and refused if it does not
//! fit, before the arena is planned: nothing is allocated and no byte of the caller reaches
//! the device for a call that is refused for its sizes.

use crate::arena::{Arena, Backing, Class, Frozen, Slice};
use crate::error::{format_err, Error, Result};
pub use crate::gpu::SplitPlan;
use crate::gpu::{DeviceBacking, Gpu, Out};
use crate::launch;
use crate::wipe::{Plain, Wipe, Wiped};
use half::bf16;

pub use x0ne_core_kernels::{
    BLIND_SPARE, HEAD_DIM, MOE_MAX_EXPERTS, MOE_NO_EXPERT, SPLIT_BLOCK, SPLIT_STATE, SPLIT_TILE,
};

/// Attention geometry shared by the attention and RoPE entry points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Heads {
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

impl Heads {
    pub fn q_dim(&self) -> usize {
        self.q_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    /// The kernels are compiled for head_dim 128 and need q_heads to be a multiple of kv_heads,
    /// with at least one head of each: after this check q_dim, kv_dim and q_heads / kv_heads
    /// are not 0, and the entry points divide by them. A row of q or of k fits the u32 the
    /// kernels take: q_dim and kv_dim are computed without wrapping and are at most u32::MAX,
    /// and so are the head counts. Nothing may call `q_dim` or `kv_dim` before this check.
    pub fn check(&self) -> Result<()> {
        if self.head_dim != x0ne_core_kernels::HEAD_DIM {
            return format_err(format!(
                "head_dim {} (kernels are built for {})",
                self.head_dim,
                x0ne_core_kernels::HEAD_DIM
            ));
        }
        if self.q_heads == 0 || self.kv_heads == 0 || !self.q_heads.is_multiple_of(self.kv_heads) {
            return format_err(format!(
                "{} q heads for {} kv heads",
                self.q_heads, self.kv_heads
            ));
        }
        let fits = |heads: usize| {
            heads
                .checked_mul(self.head_dim)
                .is_some_and(|dim| u32::try_from(dim).is_ok())
        };
        if !fits(self.q_heads) || !fits(self.kv_heads) {
            return format_err(format!(
                "{} q heads and {} kv heads of {} values: a row exceeds the u32 the kernels take",
                self.q_heads, self.kv_heads, self.head_dim
            ));
        }
        Ok(())
    }
}

/// The decode attention kernel. `PerHead` is E2's, one block per q head over the whole
/// context; it stays in the cubin as the reference of the tests. `SplitK` is E3's: tiles of
/// 128 keys at absolute positions, P blocks per q head (P fixed per GPU and geometry, from
/// the occupancy and the SM count), the partial states merged in the fixed order 0..P-1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecodeAttention {
    PerHead,
    SplitK,
}

/// How the split-K states are merged: by `x0ne_attention_merge_bf16` after the split kernel
/// (`Kernel`), or by the last block of each kv head inside it (`LastBlock`, option 7, grouped
/// kernels only, one u32 counter per kv head that the kernel leaves at 0). Same bits either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SplitMerge {
    Kernel,
    LastBlock,
}

/// The decode attention of a batch of slots that `Kernels::attention_decode_batch_timed` runs.
/// `Blind` is the blind batch's (`launch_decode_blind`): one launch for every slot, over every
/// tile of the context class whatever the positions. `SplitPerSlot` is today's split-K kernel
/// and its merge launched once per slot, up to that slot's position: its time follows the
/// positions, the positive control of the blindness tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BatchDecode {
    Blind,
    SplitPerSlot,
}

/// The prefill attention of one chunk of a batch that `Kernels::attention_prefill_batch_timed`
/// runs. `Blind` is the blind batch's (`launch_prefill_blind`): the chunk's slot and place read
/// on the GPU, every tile of the context class read. `Mma` is today's tensor-core kernel on the
/// chunk's real rows, up to its last row: its time follows the chunk, the positive control of
/// the blindness test.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BatchPrefill {
    Blind,
    Mma,
}

/// Where a prefill chunk of the blind batch lies, as its kernel reads it from GPU memory (three
/// u32, in this order): the slot (`slots`, the count, names the spare region), the position of
/// its first row, and its real rows; the rows after them up to the chunk's P are padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkDesc {
    pub slot: u32,
    pub offset: u32,
    pub rows: u32,
}

/// Where the per-row K/V write lands: the batch cache of `slots` slots then the spare region,
/// each `[layer][k|v][class][kv_dim]` bf16, at layer `layer` of `layers`; a dummy row r goes to
/// position `spare_base + r` of the spare (a prefill chunk's rows from 0, a decode step's from
/// P: distinct positions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowsAt {
    pub slots: usize,
    pub class: usize,
    pub layers: usize,
    pub layer: usize,
    pub spare_base: usize,
}

/// The split-K launches of one attention: the split kernel, then the merge kernel unless the
/// merge is `LastBlock`. Device addresses; `counter` holds one zeroed u32 per kv head.
///
/// # Safety
///
/// Device addresses of `g`'s context, allocated until the launches are done on the stream:
/// `q` and `out` hold `qh * HEAD_DIM` bf16, `k` and `v` `max_ctx * kvh * HEAD_DIM` bf16,
/// `state` `split_state_bytes(qh, plan.splits)` bytes, `counter` `kvh` zeroed u32 (unused
/// unless the merge is `LastBlock`), `pos` one u32 below `max_ctx`. `plan` is `g`'s plan for
/// (`qh`, `kvh`).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn launch_split(
    g: &Gpu,
    plan: &SplitPlan,
    merge: SplitMerge,
    q: u64,
    k: u64,
    v: u64,
    state: u64,
    counter: u64,
    out: u64,
    pos: u64,
    qh: u32,
    kvh: u32,
    max_ctx: u32,
    scale: f32,
) -> Result<()> {
    let p = plan.splits;
    match (plan.grouped, merge) {
        (true, SplitMerge::LastBlock) => {
            // SAFETY: the grouped kernel's arguments, sized by the caller's contract.
            return unsafe {
                launch!(g, plan.kernel, (plan.grid_x, p), SPLIT_BLOCK; q, k, v, state, counter, out, pos, qh, kvh, max_ctx, p, scale)
            };
        }
        (true, SplitMerge::Kernel) => {
            // SAFETY: as above; null counter and output: the kernel leaves the merge to the merge kernel.
            unsafe {
                launch!(g, plan.kernel, (plan.grid_x, p), SPLIT_BLOCK; q, k, v, state, 0u64, 0u64, pos, qh, kvh, max_ctx, p, scale)
            }?
        }
        // SAFETY: the per-q-head kernel's arguments, sized by the caller's contract.
        (false, SplitMerge::Kernel) => unsafe {
            launch!(g, plan.kernel, (plan.grid_x, p), SPLIT_BLOCK; q, k, v, state, pos, qh, kvh, max_ctx, p, scale)
        }?,
        (false, SplitMerge::LastBlock) => {
            return Err(Error::Gpu(
                "the last-block merge needs a grouped split-K kernel".into(),
            ))
        }
    }
    // SAFETY: the states written above, merged into `out`; sizes by the caller's contract.
    unsafe { launch!(g, g.f.attention_merge, (qh, 1), SPLIT_BLOCK; state, out, pos, max_ctx, p) }
}

/// The blind decode attention of `slots` slots, each over the `class` keys of its context
/// class, then its merge: two launches whose grids, loop bounds and loads follow from `plan`,
/// `slots` and `class` only, never from a position or a value. Slot s has its q at
/// `q + 2 * s * q_dim` bytes, its K `[class][kv_dim]` at `kv + 2 * s * slot_stride` bytes and its
/// V the `class` rows after; a layer of a cache holding several is reached by the caller's
/// `kv`. The kv heads and the GQA group come from `plan` (`Gpu::blind_plan` for these slots),
/// the scale is Qwen3's. A position at or past `class` is read as `class - 1`. Refused before
/// any launch: a plan of another kernel or another slot count, a class that is not a positive
/// whole number of tiles, a slot stride shorter than K and V of one slot, a size beyond u32.
///
/// # Safety
///
/// Device addresses of `g`'s context, allocated until the launches are done on the stream:
/// `q` and `out` hold `slots * q_heads * HEAD_DIM` bf16, `kv` `slots` slots of `slot_stride`
/// bf16 (the last one at least `2 * class * kv_heads * HEAD_DIM`), `state`
/// `split_state_bytes(slots * q_heads, plan.splits)` bytes, `pos` `slots` u32.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn launch_decode_blind(
    g: &Gpu,
    q: u64,
    kv: u64,
    slot_stride: usize,
    state: u64,
    out: u64,
    pos: u64,
    slots: usize,
    class: usize,
    plan: SplitPlan,
) -> Result<()> {
    let ours =
        g.f.attention_decode_blind_group
            .iter()
            .any(|&(gq, k)| gq == plan.group && k.name() == plan.kernel.name());
    if !ours || plan.grouped || plan.splits == 0 {
        return Err(Error::Gpu(format!(
            "blind decode: {} is not a blind plan",
            plan.kernel.name()
        )));
    }
    let blocks = plan.grid_x as usize;
    if slots == 0 || blocks == 0 || !blocks.is_multiple_of(slots) {
        return Err(Error::Gpu(format!(
            "blind decode: a plan of {} blocks for {slots} slots",
            plan.grid_x
        )));
    }
    let kvh = blocks / slots;
    let qh = kvh * plan.group as usize;
    if class == 0 || !class.is_multiple_of(SPLIT_TILE) {
        return Err(Error::Gpu(format!(
            "blind decode: class {class} is not a whole number of {SPLIT_TILE}-key tiles"
        )));
    }
    let one = size("blind decode", &[2, class, kvh, HEAD_DIM])?;
    if slot_stride < one {
        return Err(Error::Gpu(format!(
            "blind decode: slot stride {slot_stride} shorter than one slot's {one}"
        )));
    }
    let (kvh32, cls, stride, merge_x) = (
        u32_of(kvh, "kv_heads")?,
        u32_of(class, "class")?,
        u32_of(slot_stride, "slot_stride")?,
        u32_of(size("blind decode", &[slots, qh])?, "merge grid")?,
    );
    let (p, scale) = (plan.splits, attn_scale(HEAD_DIM));
    // SAFETY: the blind kernel's arguments, sized by the caller's contract; the grid is the plan's.
    unsafe {
        launch!(g, plan.kernel, (plan.grid_x, p), SPLIT_BLOCK; q, kv, state, pos, kvh32, cls, stride, p, scale)
    }?;
    // SAFETY: the states written above, merged into `out`; sizes by the caller's contract.
    unsafe { launch!(g, g.f.attention_merge_blind, (merge_x, 1), SPLIT_BLOCK; state, out, p) }
}

/// The prefill attention kernel. `Scalar` is E1's: one query row per warp, q.k and p.v in f32
/// on the CUDA cores, keys in tiles of 32 through shared memory. `Mma` is E4's: FlashAttention-2's
/// tiling on the tensor cores (mma.sync m16n8k16, bf16 in, f32 accumulation and softmax), 64
/// query rows per block of 4 warps, keys in tiles of 64.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrefillAttention {
    Scalar,
    Mma,
}

/// Rows of the guard after the output of `Kernels::attention_prefill_chunk`: the 64 rows of a
/// tensor-core block, the most a kernel can store past the last row.
pub const PREFILL_GUARD_ROWS: usize = 64;
/// The bf16 the guard holds: a NaN with an arbitrary payload. A finite result cannot equal
/// it, and a NaN result would have to carry this exact payload.
pub const PREFILL_GUARD_BITS: u16 = 0x7fa5;

/// The largest |q|, |k| and |v| `Kernels::attention_prefill_chunk` accepts: 2^60. With 128
/// values per head, |q.k| is then at most 2^127, inside the f32 range in which both kernels
/// sum it; and a sum of v weighted by at most 1 each stays below max_ctx x 2^60 <= 2^92.
pub const PREFILL_DOMAIN_MAX: f32 = (1u64 << 60) as f32;

/// The input domain of `Kernels::attention_prefill_chunk`: every value of `x` is finite and
/// no larger than `PREFILL_DOMAIN_MAX` in magnitude. The error names the input and the kind
/// of fault, and nothing taken from the data: neither the value nor where it is.
fn check_prefill_domain(name: &str, x: &[bf16]) -> Result<()> {
    // Without its sign a bf16 orders as its magnitude: the infinities are 0x7f80, the NaN above.
    const INF: u16 = 0x7f80;
    let most = bf16::from_f32(PREFILL_DOMAIN_MAX).to_bits();
    match x.iter().find(|v| v.to_bits() & 0x7fff > most) {
        None => Ok(()),
        Some(v) if v.to_bits() & 0x7fff >= INF => format_err(format!(
            "attention_prefill_chunk: {name} holds a value that is not finite"
        )),
        Some(_) => format_err(format!("attention_prefill_chunk: |{name}| exceeds 2^60")),
    }
}

/// The launch of one prefill attention: `rows` query rows at positions pos[0]..pos[0] + rows,
/// causal over a cache of `max_ctx` positions. Device addresses.
///
/// # Safety
///
/// Device addresses of `g`'s context, allocated until the launch is done on the stream: `q`
/// and `out` hold `rows * qh * HEAD_DIM` bf16, `k` and `v` `max_ctx * kvh * HEAD_DIM` bf16,
/// `pos` one u32.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn launch_prefill(
    g: &Gpu,
    kind: PrefillAttention,
    q: u64,
    k: u64,
    v: u64,
    out: u64,
    pos: u64,
    rows: u32,
    qh: u32,
    kvh: u32,
    max_ctx: u32,
    scale: f32,
) -> Result<()> {
    match kind {
        // SAFETY: the scalar kernel's arguments, sized by the caller's contract; grid
        // (q heads, ceil(rows / 8)), one row per warp.
        PrefillAttention::Scalar => unsafe {
            launch!(g, g.f.attention_prefill, (qh, rows.div_ceil(8)), 256; q, k, v, out, pos, rows, qh, kvh, max_ctx, scale)
        },
        // SAFETY: the same arguments; grid (q heads, ceil(rows / 64)), 4 warps of 16 rows.
        PrefillAttention::Mma => unsafe {
            launch!(g, g.f.attention_prefill_mma, (qh, rows.div_ceil(64)), 128; q, k, v, out, pos, rows, qh, kvh, max_ctx, scale)
        },
    }
}

/// Query rows per block and keys per tile of the tensor-core prefill kernels (`MMA_ROWS`,
/// `MMA_KEYS` of attention.cu).
const MMA_ROWS: usize = 64;
const MMA_KEYS: usize = 64;

/// The blind prefill attention of one chunk of the batch: `chunk` (P) rows of q at `q`, the
/// chunk's slot, offset and real rows read by the kernel from `desc` (three u32 in the order of
/// `ChunkDesc`; the kernel clamps them into the cache: the slot to `slots`, which names the spare
/// region, the offset to the class, the rows to 1..P), over every 64-key tile of the slot's
/// `class` keys whatever the descriptor: one launch whose grid, loop bounds and loads follow from
/// `chunk`, the heads and `class` only. Slot s has its K `[class][kv_dim]` at
/// `kv + 2 * s * slot_stride` bytes and its V the `class` rows after; a layer of a cache holding
/// several is reached by the caller's `kv`. A real row gets the bits of today's tensor-core
/// kernel on the chunk's real rows alone (`launch_prefill`, `PrefillAttention::Mma`, at the
/// chunk's offset); the padding rows are computed with the last real row's limit and stored
/// too. The scale is Qwen3's. Refused before any launch: a chunk that is not a positive whole
/// number of 64-row blocks, a class that is not a positive whole number of 64-key tiles, a slot
/// stride shorter than one slot's K and V, a size beyond u32 (the class plus the chunk
/// included).
///
/// # Safety
///
/// Device addresses of `g`'s context, allocated until the launch is done on the stream: `q`
/// and `out` hold `chunk * q_heads * HEAD_DIM` bf16, `kv` `slots + 1` regions of `slot_stride`
/// bf16 (the last at least `2 * class * kv_heads * HEAD_DIM`), `desc` three u32.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn launch_prefill_blind(
    g: &Gpu,
    q: u64,
    kv: u64,
    slot_stride: usize,
    out: u64,
    desc: u64,
    chunk: usize,
    h: Heads,
    slots: usize,
    class: usize,
) -> Result<()> {
    // SAFETY: the caller's contract, with the blind kernel.
    unsafe {
        launch_prefill_blind_with(
            g,
            g.f.attention_prefill_blind_mma,
            q,
            kv,
            slot_stride,
            out,
            desc,
            chunk,
            h,
            slots,
            class,
        )
    }
}

/// `launch_prefill_blind` with `kernel`: the blind kernel, or its twin that writes the f32
/// states (`out` then holds `chunk * q_heads * SPLIT_STATE` f32).
///
/// # Safety
///
/// As `launch_prefill_blind`.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_prefill_blind_with(
    g: &Gpu,
    kernel: crate::gpu::Kernel,
    q: u64,
    kv: u64,
    slot_stride: usize,
    out: u64,
    desc: u64,
    chunk: usize,
    h: Heads,
    slots: usize,
    class: usize,
) -> Result<()> {
    h.check()
        .map_err(|e| Error::Gpu(format!("blind prefill: {e}")))?;
    if chunk == 0 || !chunk.is_multiple_of(MMA_ROWS) {
        return Err(Error::Gpu(format!(
            "blind prefill: a chunk of {chunk} rows is not a whole number of {MMA_ROWS}-row blocks"
        )));
    }
    if class == 0 || !class.is_multiple_of(MMA_KEYS) {
        return Err(Error::Gpu(format!(
            "blind prefill: class {class} is not a whole number of {MMA_KEYS}-key tiles"
        )));
    }
    let one = size("blind prefill", &[2, class, h.kv_dim()])?;
    if slot_stride < one {
        return Err(Error::Gpu(format!(
            "blind prefill: slot stride {slot_stride} shorter than one slot's {one}"
        )));
    }
    let (qh, kvh, cls, stride, slots32, blocks) = (
        u32_of(h.q_heads, "q_heads")?,
        u32_of(h.kv_heads, "kv_heads")?,
        u32_of(class, "class")?,
        u32_of(slot_stride, "slot_stride")?,
        u32_of(slots, "slots")?,
        u32_of(chunk / MMA_ROWS, "chunk blocks")?,
    );
    // The kernel adds the offset (at most the class) and a row of the chunk.
    u32_of(class.saturating_add(chunk), "class + chunk")?;
    // SAFETY: the blind kernel's arguments, sized by the caller's contract; grid (q heads,
    // chunk / 64), 4 warps of 16 rows.
    unsafe {
        launch!(g, kernel, (qh, blocks), 128; q, kv, out, desc, qh, kvh, cls, stride, slots32, attn_scale(HEAD_DIM))
    }
}

/// The per-row K/V write of the blind batch: per-head RMSNorm of q and k and RoPE as
/// `Kernels::qk_norm_rope_kv_write`, for `rows` rows of the packed [q; k; v] at `qkv`, row r at
/// its own slot `row_slot[r]` and position `row_pos[r]` (both read by the kernel), its q at
/// `q_out + 2 * r * q_dim` bytes, its K and V in the cache of `slots` slots then the spare
/// region, `slot_stride` bf16 apart, each with its K `[class][kv_dim]` at the layer the
/// caller's `kv` points to and its V the `class` rows after. A row whose slot is not below
/// `slots` (`BLIND_SPARE` among them) or whose position is not below the class is a dummy row:
/// it goes to the spare at position `spare_base + r` (a chunk's rows from 0, a decode step's
/// from P), which its RoPE uses too. One launch whose grid follows from `rows` and the heads;
/// every row writes its q, one K and one V row. Refused before any launch: no row, dummy
/// positions past the class, a slot stride shorter than one slot's K and V, a size beyond u32.
///
/// # Safety
///
/// Device addresses of `g`'s context, allocated until the launch is done on the stream: `qkv`
/// holds `rows * (q_dim + 2 * kv_dim)` bf16, `q_norm` and `k_norm` `HEAD_DIM` bf16, `inv_freq`
/// `HEAD_DIM / 2` f32, `q_out` `rows * q_dim` bf16, `kv` `slots + 1` regions of `slot_stride`
/// bf16 (the last at least `2 * class * kv_dim`), `row_slot` and `row_pos` `rows` u32 each.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn launch_kv_write_rows(
    g: &Gpu,
    qkv: u64,
    q_norm: u64,
    k_norm: u64,
    inv_freq: u64,
    q_out: u64,
    kv: u64,
    row_slot: u64,
    row_pos: u64,
    rows: usize,
    h: Heads,
    slots: usize,
    class: usize,
    slot_stride: usize,
    spare_base: usize,
    eps: f32,
) -> Result<()> {
    h.check()
        .map_err(|e| Error::Gpu(format!("K/V write rows: {e}")))?;
    if rows == 0 || spare_base.checked_add(rows).is_none_or(|end| end > class) {
        return Err(Error::Gpu(format!(
            "K/V write rows: {rows} rows of dummy positions from {spare_base} in the spare of a class of {class}"
        )));
    }
    let one = size("K/V write rows", &[2, class, h.kv_dim()])?;
    if slot_stride < one {
        return Err(Error::Gpu(format!(
            "K/V write rows: slot stride {slot_stride} shorter than one slot's {one}"
        )));
    }
    let (qh, kvh, cls, stride, slots32, base, rows32, blocks) = (
        u32_of(h.q_heads, "q_heads")?,
        u32_of(h.kv_heads, "kv_heads")?,
        u32_of(class, "class")?,
        u32_of(slot_stride, "slot_stride")?,
        u32_of(slots, "slots")?,
        u32_of(spare_base, "spare_base")?,
        u32_of(rows, "rows")?,
        u32_of(h.q_heads + h.kv_heads, "heads")?,
    );
    // SAFETY: the kernel's arguments, sized by the caller's contract; grid (heads, rows).
    unsafe {
        launch!(g, g.f.qk_norm_rope_kv_write_rows, (blocks, rows32), 64;
            qkv, q_norm, k_norm, inv_freq, q_out, kv, row_slot, row_pos, qh, kvh, cls, stride, slots32, base, eps)
    }
}

/// Query rows of one prefill attention launch at a position: (pos0, rows).
pub type PrefillChunk = (usize, usize);

/// The chunks of a whole prefill of `ctx` tokens, as the engine runs it: `chunk` rows each, the
/// last one shorter.
pub fn prefill_chunks(ctx: usize, chunk: usize) -> Vec<PrefillChunk> {
    (0..ctx)
        .step_by(chunk.max(1))
        .map(|p| (p, chunk.min(ctx - p)))
        .collect()
}

/// Causal attention FLOPs of one launch over every q head of one layer: q.k and p.v,
/// 2 x 2 x head_dim per key a row sees, the keys of row r being 0..=pos0 + r (capped at `ctx`).
/// Over the chunks of a whole prefill this is FlashAttention-2's causal count, half of
/// 4 ctx^2 head_dim per head, times (1 + 1 / ctx).
///
/// The key count is a closed form in u128, saturating: a position or a row count near
/// usize::MAX neither overflows nor loops. Up to 2^53 keys the result is the one of the sum.
pub fn prefill_flops(h: Heads, ctx: usize, (pos0, rows): PrefillChunk) -> f64 {
    let (ctx, pos0, rows) = (ctx as u128, pos0 as u128, rows as u128);
    // Rows that see pos0 + r + 1 keys, below the cap; the others see `ctx` keys.
    let below = rows.min(ctx.saturating_sub(pos0));
    let keys = (below * pos0)
        .saturating_add(below * (below + 1) / 2)
        .saturating_add((rows - below).saturating_mul(ctx));
    4.0 * h.head_dim as f64 * keys as f64 * h.q_heads as f64
}

/// Bytes of the split-K partial states: q_heads x P states of `SPLIT_STATE` f32 words.
/// A count too large for a u64 saturates, and the allocation of that size is refused.
pub fn split_state_bytes(q_heads: usize, p: u32) -> u64 {
    (q_heads as u64)
        .saturating_mul(p as u64)
        .saturating_mul(x0ne_core_kernels::SPLIT_STATE as u64 * 4)
}

/// Where the KV write lands: layout `[layer][k|v][position][kv_heads * head_dim]`, bf16.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheAt {
    pub layers: usize,
    pub max_ctx: usize,
    pub layer: usize,
    pub pos: usize,
}

/// What `qk_norm_rope_kv_write` returns: the rotated q, the k and v rows read back
/// from the cache at (layer, pos), and whether every other cache byte kept its sentinel.
#[derive(Debug, Clone, PartialEq)]
pub struct QkvOut {
    pub q: Vec<bf16>,
    pub k_row: Vec<bf16>,
    pub v_row: Vec<bf16>,
    pub rest_untouched: bool,
}

/// Plain values whose bytes are their little-endian device representation: every bit pattern
/// is a value and there is no padding. Only bf16, f32, u32 and u8 qualify; a type with
/// invalid bit patterns must not be filled from raw bytes in safe code, so this does not
/// compile:
///
/// ```compile_fail
/// use x0ne_core_runtime::ops::{as_bytes_mut, Pod};
/// #[derive(Clone, Copy, Default)]
/// struct Flag(bool);
/// impl Pod for Flag {}
/// let mut v = [Flag(false)];
/// as_bytes_mut(&mut v)[0] = 2; // not a bool
/// ```
///
/// The same bytes written into a u8 compile and run:
///
/// ```
/// use x0ne_core_runtime::ops::as_bytes_mut;
/// let mut v = [0u8];
/// as_bytes_mut(&mut v)[0] = 2;
/// assert_eq!(v, [2]);
/// ```
pub trait Pod: sealed::Sealed + Copy + Default {}
impl Pod for bf16 {}
impl Pod for f32 {}
impl Pod for u32 {}
impl Pod for u8 {}

/// Seals `Pod`: the supertrait cannot be named outside this crate, so no other crate can
/// implement `Pod`.
mod sealed {
    pub trait Sealed {}
    impl Sealed for half::bf16 {}
    impl Sealed for f32 {}
    impl Sealed for u32 {}
    impl Sealed for u8 {}
}

pub fn as_bytes<T: Pod>(v: &[T]) -> &[u8] {
    // SAFETY: Pod is sealed to bf16, f32, u32 and u8: no padding, no invalid bit pattern; the
    // byte view covers the same allocation and borrows it. x86-64 is little-endian.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

pub fn as_bytes_mut<T: Pod>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: as above; every byte pattern is a valid bf16, f32, u32 or u8, and the mutable
    // borrow of `v` is held by the byte view.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), std::mem::size_of_val(v)) }
}

/// `n` values read from device memory into a host buffer that is zeroed when it is dropped:
/// what a caller holds while it can still fail. A read that fails leaves no copy behind.
pub fn read_wiped<T: Pod + Plain>(
    a: &Arena<Frozen<impl Backing>>,
    s: Slice,
    at: u64,
    n: usize,
) -> Result<Wiped<T>> {
    let mut v = Wiped::new(vec![T::default(); n]);
    a.read(s, at, as_bytes_mut(&mut v[..]))?;
    Ok(v)
}

/// `n` values read from device memory, for the caller to own: the last read of an entry
/// point, with nothing left to fail after it.
pub fn read_vec<T: Pod + Plain>(
    a: &Arena<Frozen<impl Backing>>,
    s: Slice,
    at: u64,
    n: usize,
) -> Result<Vec<T>> {
    read_wiped(a, s, at, n).map(Wiped::into_vec)
}

/// The `n` values of `s`, then the `m` values of `t`, for one result, handed to the caller only
/// once both reads succeeded: until then each is a `Wiped`, so a second read that fails zeroes
/// the first on the host before it is freed.
fn read_both<T: Pod + Plain, U: Pod + Plain>(
    a: &Arena<Frozen<impl Backing>>,
    (s, n): (Slice, usize),
    (t, m): (Slice, usize),
) -> Result<(Vec<T>, Vec<U>)> {
    let (x, y) = (read_wiped(a, s, 0, n)?, read_wiped(a, t, 0, m)?);
    Ok((x.into_vec(), y.into_vec()))
}

/// Rows of `width` values of `out`, each read at its index. A read that fails zeroes the
/// rows already on the host.
fn read_rows(
    a: &Arena<Frozen<DeviceBacking>>,
    out: Slice,
    rows: &[usize],
    width: usize,
) -> Result<Vec<Vec<bf16>>> {
    let mut got = Vec::with_capacity(rows.len());
    for &r in rows {
        got.push(read_wiped::<bf16>(a, out, (r * width * 2) as u64, width)?);
    }
    Ok(got.into_iter().map(Wiped::into_vec).collect())
}

impl Wipe for QkvOut {
    fn wipe(&mut self) {
        self.q.wipe();
        self.k_row.wipe();
        self.v_row.wipe();
    }
}

/// 1 / theta^(2i / d) in f32, the formula of transformers and of the oracle.
pub fn inv_freq(head_dim: usize, theta: f32) -> Vec<f32> {
    (0..head_dim / 2)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32))
        .collect()
}

/// Softmax scale of Qwen3 attention, head_dim^-1/2.
pub fn attn_scale(head_dim: usize) -> f32 {
    (1.0 / (head_dim as f64).sqrt()) as f32
}

/// cuBLAS workspace given to every handle (cuBLAS documents 32 MiB for Hopper and later).
pub const CUBLAS_WORKSPACE: u64 = 32 << 20;

/// The product of `factors`, the size of a buffer in values or in bytes, refused when it does
/// not fit a usize: a size that wrapped would compare equal to a short input and be allocated.
fn size(what: &str, factors: &[usize]) -> Result<usize> {
    factors
        .iter()
        .try_fold(1usize, |n, &f| n.checked_mul(f))
        .ok_or_else(|| Error::Format(format!("{what}: a size of {factors:?} exceeds usize")))
}

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Format(format!("{what} {v} exceeds u32")))
}

/// The frozen arena of one `Kernels` call. Its `ClientData` regions are zeroed before the
/// device memory is freed: by `zero`, whose error `Kernels::scratch` returns, or, when a panic
/// unwinds through the call, by `drop`, which can only write a failure to stderr. When the
/// zeroing fails the memory is not freed at all: the arena keeps it (`Arena::scrub_client_data`).
struct Scratch {
    arena: Arena<Frozen<DeviceBacking>>,
    zeroed: bool,
}

impl Scratch {
    /// Zeroes the client regions. The memsets go on the stream of the launches, after them,
    /// and are synchronized: nothing queued writes into the regions afterwards.
    /// `zeroed` is set once they have succeeded, never before.
    fn zero(&mut self) -> Result<()> {
        self.arena.scrub_client_data()?;
        self.zeroed = true;
        Ok(())
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // Not zeroed yet (a panic unwinds through the call) or the zeroing failed: once more.
        // If this fails too the arena keeps the allocation.
        if !self.zeroed {
            if let Err(e) = self.zero() {
                eprintln!("x0ne-core: client data not zeroed: {e}");
            }
        }
    }
}

/// GPU 0 with the cubin for its compute capability.
pub struct Kernels {
    gpu: Gpu,
}

impl Kernels {
    pub fn new() -> Result<Self> {
        Ok(Kernels { gpu: Gpu::new()? })
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// The one way an entry point gets device memory: freezes `a`, runs `body` on the frozen
    /// arena, then zeroes its `ClientData` regions before the allocation is freed, whether
    /// `body` succeeded or not. A zeroing that fails is the error of the call (after a failed
    /// `body`, both are reported), and the allocation is then kept, never freed with the client
    /// bytes in it (`arena::kept_allocations` counts it); the result `body` had built is zeroed
    /// on the host before it is dropped.
    fn scratch<T: Wipe>(
        &self,
        a: Arena<crate::arena::Building>,
        body: impl FnOnce(&mut Arena<Frozen<DeviceBacking>>) -> Result<T>,
    ) -> Result<T> {
        let mut s = Scratch {
            arena: a.freeze(|len| self.gpu.allocate(len))?,
            zeroed: false,
        };
        let r = body(&mut s.arena);
        match (r, s.zero()) {
            (r, Ok(())) => r,
            (Ok(mut built), Err(z)) => {
                built.wipe();
                Err(Error::Gpu(format!("client data not zeroed: {z}")))
            }
            (Err(e), Err(z)) => Err(Error::Gpu(format!("{e}; and client data not zeroed: {z}"))),
        }
    }

    /// Row `token` of a [vocab, hidden] table; the token id is read from device memory.
    pub fn embedding(&self, table: &[bf16], hidden: usize, token: u32) -> Result<Vec<bf16>> {
        if hidden == 0 || !hidden.is_multiple_of(8) || !table.len().is_multiple_of(hidden) {
            return format_err(format!(
                "embedding: hidden {hidden}, table of {}",
                table.len()
            ));
        }
        let vocab = table.len() / hidden;
        size("embedding", &[hidden, 2])?;
        let (hidden32, vocab32) = (u32_of(hidden, "hidden")?, u32_of(vocab, "vocab")?);
        let mut a = Arena::new();
        let t = a.alloc("table", (table.len() * 2) as u64, Class::Weights)?;
        let tok = a.alloc("token", 4, Class::ClientData)?;
        let out = a.alloc("out", (hidden * 2) as u64, Class::ClientData)?;
        self.scratch(a, |f| {
        f.write(t, 0, as_bytes(table))?;
        f.write(tok, 0, &token.to_le_bytes())?;
        let g = &self.gpu;
        // SAFETY: slices of `f`, sized above: a [vocab][hidden] table, one token, one row out.
        unsafe {
            launch!(g, g.f.embedding, (1, 1), 128; f.ptr(t)?, f.ptr(tok)?, f.ptr(out)?, hidden32, vocab32)
        }?;
        g.sync()?;
        read_vec(f, out, 0, hidden)
        })
    }

    /// residual += x (f32), then out = rmsnorm(residual) * w in bf16. Returns (residual, out).
    pub fn add_rmsnorm(
        &self,
        residual: &[f32],
        x: &[bf16],
        w: &[bf16],
        eps: f32,
    ) -> Result<(Vec<f32>, Vec<bf16>)> {
        let h = residual.len();
        if h == 0 || x.len() != h || w.len() != h {
            return format_err("add_rmsnorm: lengths differ");
        }
        let h32 = u32_of(h, "hidden")?;
        let mut a = Arena::new();
        let r = a.alloc("residual", (h * 4) as u64, Class::ClientData)?;
        let xs = a.alloc("x", (h * 2) as u64, Class::ClientData)?;
        let ws = a.alloc("w", (h * 2) as u64, Class::Weights)?;
        let out = a.alloc("out", (h * 2) as u64, Class::ClientData)?;
        self.scratch(a, |f| {
        f.write(r, 0, as_bytes(residual))?;
        f.write(xs, 0, as_bytes(x))?;
        f.write(ws, 0, as_bytes(w))?;
        let g = &self.gpu;
        // SAFETY: slices of `f`, sized above for one row of `h` values.
        unsafe {
            launch!(g, g.f.add_rmsnorm, (1, 1), 256; f.ptr(r)?, f.ptr(xs)?, f.ptr(ws)?, f.ptr(out)?, h32, eps)
        }?;
        g.sync()?;
        let (res, normed) = (read_wiped(f, r, 0, h)?, read_wiped(f, out, 0, h)?);
        Ok((res.into_vec(), normed.into_vec()))
        })
    }

    /// The per-row K/V write of the blind batch (`launch_kv_write_rows`) on `rows` rows of the
    /// packed [q; k; v] output, row r at slot `row_slot[r]` and position `row_pos[r]`, into a
    /// cache of `at.slots` slots then the spare, each `[layer][k|v][class][kv_dim]`, at layer
    /// `at.layer`, zeros before the write; a dummy row r (a slot from `at.slots` on, or a
    /// position past the class) at position `at.spare_base + r` of the spare. Returns the
    /// rotated q of every row and the whole cache. Refused: no row, dummy positions past the
    /// class, a layer past the layers, inputs of other lengths than the rows.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_kv_write_rows(
        &self,
        qkv: &[bf16],
        q_norm: &[bf16],
        k_norm: &[bf16],
        heads: Heads,
        theta: f32,
        eps: f32,
        row_slot: &[u32],
        row_pos: &[u32],
        at: RowsAt,
    ) -> Result<(Vec<bf16>, Vec<bf16>)> {
        let what = "qk_norm_rope_kv_write_rows";
        heads.check()?;
        let (hd, qd, kvd) = (heads.head_dim, heads.q_dim(), heads.kv_dim());
        let rows = row_slot.len();
        let width = qd + 2 * kvd;
        if rows == 0
            || row_pos.len() != rows
            || qkv.len() != size(what, &[rows, width])?
            || q_norm.len() != hd
            || k_norm.len() != hd
        {
            return format_err(format!("{what}: lengths"));
        }
        if at.layer >= at.layers {
            return format_err(format!(
                "{what}: layer {} of {} layers",
                at.layer, at.layers
            ));
        }
        if at.spare_base.saturating_add(rows) > at.class {
            return format_err(format!(
                "{what}: {rows} dummy positions from {} past the spare's class of {}",
                at.spare_base, at.class
            ));
        }
        let plane = size(what, &[at.class, kvd])?;
        let stride = size(what, &[at.layers, 2, plane])?;
        let cache_n = size(what, &[at.slots.saturating_add(1), stride])?;
        let mut a = Arena::new();
        let x = a.alloc("qkv", (qkv.len() * 2) as u64, Class::ClientData)?;
        let qn = a.alloc("q_norm", (hd * 2) as u64, Class::Weights)?;
        let kn = a.alloc("k_norm", (hd * 2) as u64, Class::Weights)?;
        let inv = a.alloc("inv_freq", (hd / 2 * 4) as u64, Class::Weights)?;
        let q = a.alloc("q", (rows * qd * 2) as u64, Class::ClientData)?;
        let cache = a.alloc("cache", (cache_n * 2) as u64, Class::ClientData)?;
        let rs = a.alloc("row_slot", (rows * 4) as u64, Class::ClientData)?;
        let rp = a.alloc("row_pos", (rows * 4) as u64, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            f.write(x, 0, as_bytes(qkv))?;
            f.write(qn, 0, as_bytes(q_norm))?;
            f.write(kn, 0, as_bytes(k_norm))?;
            f.write(inv, 0, as_bytes(&inv_freq(hd, theta)))?;
            f.write(rs, 0, as_bytes(row_slot))?;
            f.write(rp, 0, as_bytes(row_pos))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: `rows` rows of qkv and q, the norms and the
            // frequencies of these heads, `slots + 1` regions of `stride` bf16 from layer
            // `at.layer` < layers on, `rows` slots and positions.
            unsafe {
                launch_kv_write_rows(
                    g,
                    f.ptr(x)?,
                    f.ptr(qn)?,
                    f.ptr(kn)?,
                    f.ptr(inv)?,
                    f.ptr(q)?,
                    f.addr(cache, (at.layer * 2 * plane * 2) as u64)?,
                    f.ptr(rs)?,
                    f.ptr(rp)?,
                    rows,
                    heads,
                    at.slots,
                    at.class,
                    stride,
                    at.spare_base,
                    eps,
                )
            }?;
            g.sync()?;
            read_both(f, (q, rows * qd), (cache, cache_n))
        })
    }

    /// Per-head RMSNorm of q and k, RoPE (rotate-half, as transformers), then k and v
    /// written into the cache at `at`. `qkv` is one row of the packed [q; k; v] output.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_kv_write(
        &self,
        qkv: &[bf16],
        q_norm: &[bf16],
        k_norm: &[bf16],
        heads: Heads,
        theta: f32,
        eps: f32,
        at: CacheAt,
    ) -> Result<QkvOut> {
        heads.check()?;
        let (hd, qd, kvd) = (heads.head_dim, heads.q_dim(), heads.kv_dim());
        if qkv.len() != qd + 2 * kvd || q_norm.len() != hd || k_norm.len() != hd {
            return format_err("qk_norm_rope_kv_write: lengths");
        }
        if at.layer >= at.layers || at.pos >= at.max_ctx {
            return format_err(format!("qk_norm_rope_kv_write: {at:?} out of range"));
        }
        const SENTINEL: u8 = 0xA5;
        let what = "qk_norm_rope_kv_write";
        let plane = size(what, &[at.max_ctx, kvd, 2])?; // bytes of one K or V plane of one layer
        let cache_bytes = size(what, &[at.layers, 2, plane])?;
        let (qh, kvh) = (
            u32_of(heads.q_heads, "q_heads")?,
            u32_of(heads.kv_heads, "kv_heads")?,
        );
        let blocks = u32_of(heads.q_heads + heads.kv_heads, "heads")?;
        let (pos32, max_ctx32) = (u32_of(at.pos, "pos")?, u32_of(at.max_ctx, "max_ctx")?);
        let mut a = Arena::new();
        let x = a.alloc("qkv", (qkv.len() * 2) as u64, Class::ClientData)?;
        let qn = a.alloc("q_norm", (hd * 2) as u64, Class::Weights)?;
        let kn = a.alloc("k_norm", (hd * 2) as u64, Class::Weights)?;
        let inv = a.alloc("inv_freq", (hd / 2 * 4) as u64, Class::Weights)?;
        let q = a.alloc("q", (qd * 2) as u64, Class::ClientData)?;
        let cache = a.alloc("cache", cache_bytes as u64, Class::ClientData)?;
        let pos = a.alloc("pos", 4, Class::ClientData)?;
        self.scratch(a, |f| {
        f.write(x, 0, as_bytes(qkv))?;
        f.write(qn, 0, as_bytes(q_norm))?;
        f.write(kn, 0, as_bytes(k_norm))?;
        f.write(inv, 0, as_bytes(&inv_freq(hd, theta)))?;
        f.write(cache, 0, &vec![SENTINEL; cache_bytes])?;
        f.write(pos, 0, &pos32.to_le_bytes())?;
        let k_off = (at.layer * 2 * plane) as u64;
        let v_off = k_off + plane as u64;
        let g = &self.gpu;
        // SAFETY: slices of `f`, sized above for these heads; the K and V planes of layer
        // `at.layer` hold `max_ctx` rows and `at.pos < max_ctx`, checked above.
        unsafe {
            launch!(g, g.f.qk_norm_rope_kv_write, (blocks, 1), 64;
                f.ptr(x)?, f.ptr(qn)?, f.ptr(kn)?, f.ptr(inv)?, f.ptr(q)?, f.addr(cache, k_off)?, f.addr(cache, v_off)?,
                f.ptr(pos)?, qh, kvh, max_ctx32, eps)
        }?;
        g.sync()?;
        let q_out = read_wiped::<bf16>(f, q, 0, qd)?;
        // The whole cache, k and v rows of the request among the sentinels.
        let mut all = Wiped::<u8>::zeroed(cache_bytes);
        f.read(cache, 0, &mut all)?;
        let row = |off: usize| -> Vec<bf16> {
            all[off..off + kvd * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_bits(u16::from_le_bytes(b)))
                .collect()
        };
        let (k_at, v_at) = (
            k_off as usize + at.pos * kvd * 2,
            v_off as usize + at.pos * kvd * 2,
        );
        let k_row = row(k_at);
        let v_row = row(v_at);
        let rest_untouched = all.iter().enumerate().all(|(i, &b)| {
            (k_at..k_at + kvd * 2).contains(&i)
                || (v_at..v_at + kvd * 2).contains(&i)
                || b == SENTINEL
        });
        Ok(QkvOut {
            q: q_out.into_vec(),
            k_row,
            v_row,
            rest_untouched,
        })
        })
    }

    fn gemv(&self, w: &[bf16], rows: usize, cols: usize, x: &[bf16], out: Out) -> Result<Vec<u8>> {
        self.gemm(w, rows, cols, x, 1, out)
    }

    /// Y `[n][rows]` = X `[n][cols]` W^T, the engine's GEMM: one row is a decode step, more a
    /// prefill chunk.
    fn gemm(
        &self,
        w: &[bf16],
        rows: usize,
        cols: usize,
        x: &[bf16],
        n: usize,
        out: Out,
    ) -> Result<Vec<u8>> {
        let cells = size("gemm", &[rows, cols])?;
        let inputs = size("gemm", &[n, cols])?;
        let outputs = size("gemm", &[n, rows])?;
        size("gemm", &[outputs, 4])?;
        if rows == 0 || cols == 0 || n == 0 || w.len() != cells || x.len() != inputs {
            return format_err(format!(
                "gemm: W {} for {rows}x{cols}, x {} for {n} rows",
                w.len(),
                x.len()
            ));
        }
        // cuBLAS takes its dimensions as i32 (`Gpu::gemm` refuses the others, after the upload).
        if [rows, cols, n].iter().any(|&v| i32::try_from(v).is_err()) {
            return format_err(format!(
                "gemm: {rows}x{cols} on {n} rows exceeds the i32 cuBLAS takes"
            ));
        }
        let ob = match out {
            Out::Bf16 => 2,
            Out::F32 => 4,
        };
        let mut a = Arena::new();
        let ws = a.alloc("w", (w.len() * 2) as u64, Class::Weights)?;
        let xs = a.alloc("x", (inputs * 2) as u64, Class::ClientData)?;
        let ys = a.alloc("y", (outputs * ob) as u64, Class::ClientData)?;
        let work = a.alloc("cublas_workspace", CUBLAS_WORKSPACE, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(ws, 0, as_bytes(w))?;
            f.write(xs, 0, as_bytes(x))?;
            let g = &self.gpu;
            // SAFETY: `work` is a CUBLAS_WORKSPACE-byte slice of `f`, which outlives the GEMM below
            // (synchronized before return); W, x and y are slices of `f` sized above, y apart.
            unsafe {
                g.set_cublas_workspace(f.ptr(work)?, CUBLAS_WORKSPACE)?;
                g.gemm(f.ptr(ws)?, rows, cols, f.ptr(xs)?, n, f.ptr(ys)?, out)?;
            }
            g.sync()?;
            let mut y = Wiped::<u8>::zeroed(outputs * ob);
            f.read(ys, 0, &mut y)?;
            Ok(y.into_vec())
        })
    }

    /// y = W x for W [rows, cols] row-major, f32 accumulation, f32 out (logits).
    pub fn gemv_f32_out(
        &self,
        w: &[bf16],
        rows: usize,
        cols: usize,
        x: &[bf16],
    ) -> Result<Vec<f32>> {
        // The bytes of the result: zeroed once converted.
        let y = Wiped::new(self.gemv(w, rows, cols, x, Out::F32)?);
        Ok(y.as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect())
    }

    /// y = W x for W [rows, cols] row-major, f32 accumulation, bf16 out (activations).
    pub fn gemv_bf16_out(
        &self,
        w: &[bf16],
        rows: usize,
        cols: usize,
        x: &[bf16],
    ) -> Result<Vec<bf16>> {
        // The bytes of the result: zeroed once converted.
        let y = Wiped::new(self.gemv(w, rows, cols, x, Out::Bf16)?);
        Ok(y.as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_bits(u16::from_le_bytes(b)))
            .collect())
    }

    /// Y `[n][rows]` = X `[n][cols]` W^T for W [rows, cols] row-major, f32 accumulation, bf16 out:
    /// the projections of a prefill chunk of `n` rows. A test surface: the engine calls
    /// `Gpu::gemm` itself, nothing in it calls this.
    pub fn gemm_bf16_out(
        &self,
        w: &[bf16],
        rows: usize,
        cols: usize,
        x: &[bf16],
        n: usize,
    ) -> Result<Vec<bf16>> {
        // The bytes of the result: zeroed once converted.
        let y = Wiped::new(self.gemm(w, rows, cols, x, n, Out::Bf16)?);
        Ok(y.as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_bits(u16::from_le_bytes(b)))
            .collect())
    }

    /// One query position against `ctx` cached positions (layout `[pos][kv_heads][head_dim]`),
    /// GQA, scale 1/sqrt(head_dim), softmax in f32. Returns [q_heads * head_dim].
    pub fn attention_decode(
        &self,
        q: &[bf16],
        k: &[bf16],
        v: &[bf16],
        ctx: usize,
        h: Heads,
    ) -> Result<Vec<bf16>> {
        h.check()?;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let kv = size("attention_decode", &[ctx, kvd])?;
        if ctx == 0 || q.len() != qd || k.len() < kv || v.len() < kv {
            return format_err("attention_decode: lengths");
        }
        let (qh, kvh, ctx32) = (
            u32_of(h.q_heads, "q_heads")?,
            u32_of(h.kv_heads, "kv_heads")?,
            u32_of(ctx, "ctx")?,
        );
        let mut a = Arena::new();
        let qs = a.alloc("q", (qd * 2) as u64, Class::ClientData)?;
        let ks = a.alloc("k", (ctx * kvd * 2) as u64, Class::ClientData)?;
        let vs = a.alloc("v", (ctx * kvd * 2) as u64, Class::ClientData)?;
        let out = a.alloc("out", (qd * 2) as u64, Class::ClientData)?;
        let pos = a.alloc("pos", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(ks, 0, as_bytes(&k[..ctx * kvd]))?;
            f.write(vs, 0, as_bytes(&v[..ctx * kvd]))?;
            f.write(pos, 0, &(ctx32 - 1).to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above for `ctx` positions of these heads; pos = ctx - 1.
            unsafe {
                launch!(g, g.f.attention_decode, (qh, 1), 256;
                f.ptr(qs)?, f.ptr(ks)?, f.ptr(vs)?, f.ptr(out)?, f.ptr(pos)?,
                qh, kvh, ctx32, attn_scale(h.head_dim))
            }?;
            g.sync()?;
            read_vec(f, out, 0, qd)
        })
    }

    /// P, the number of split-K slices for this GPU and geometry. The output of the split-K
    /// kernel depends on the inputs, ctx and P only.
    pub fn split_count(&self, h: Heads) -> Result<u32> {
        Ok(self.split_plan(h)?.splits)
    }

    /// The split-K launch for this geometry (`Gpu::split_plan`).
    pub fn split_plan(&self, h: Heads) -> Result<SplitPlan> {
        h.check()?;
        self.gpu.split_plan(h.q_heads, h.kv_heads)
    }

    /// `attention_decode` computed by the split-K kernel (E3) instead of E2's, with the merge
    /// the engine uses by default.
    pub fn attention_decode_split(
        &self,
        q: &[bf16],
        k: &[bf16],
        v: &[bf16],
        ctx: usize,
        h: Heads,
    ) -> Result<Vec<bf16>> {
        self.attention_decode_split_merge(q, k, v, ctx, h, crate::engine::DEFAULT_SPLIT_MERGE)
    }

    /// `attention_decode_split` with the merge given.
    pub fn attention_decode_split_merge(
        &self,
        q: &[bf16],
        k: &[bf16],
        v: &[bf16],
        ctx: usize,
        h: Heads,
        merge: SplitMerge,
    ) -> Result<Vec<bf16>> {
        h.check()?;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let kv = size("attention_decode_split", &[ctx, kvd])?;
        if ctx == 0 || q.len() != qd || k.len() < kv || v.len() < kv {
            return format_err("attention_decode_split: lengths");
        }
        let plan = self.split_plan(h)?;
        let (qh, kvh, max_ctx) = (
            u32_of(h.q_heads, "q_heads")?,
            u32_of(h.kv_heads, "kv_heads")?,
            u32_of(ctx, "ctx")?,
        );
        let mut a = Arena::new();
        let qs = a.alloc("q", (qd * 2) as u64, Class::ClientData)?;
        let ks = a.alloc("k", (ctx * kvd * 2) as u64, Class::ClientData)?;
        let vs = a.alloc("v", (ctx * kvd * 2) as u64, Class::ClientData)?;
        let out = a.alloc("out", (qd * 2) as u64, Class::ClientData)?;
        let pos = a.alloc("pos", 4, Class::ClientData)?;
        let state = a.alloc(
            "split_state",
            split_state_bytes(h.q_heads, plan.splits),
            Class::ClientData,
        )?;
        let counter = a.alloc("split_counter", (h.kv_heads * 4) as u64, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            f.write(qs, 0, as_bytes(q))?;
            f.write(ks, 0, as_bytes(&k[..ctx * kvd]))?;
            f.write(vs, 0, as_bytes(&v[..ctx * kvd]))?;
            f.write(pos, 0, &(max_ctx - 1).to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above for `ctx` positions of these heads and the plan's
            // P; the counters were zeroed by the scrub; pos = ctx - 1.
            unsafe {
                launch_split(
                    g,
                    &plan,
                    merge,
                    f.ptr(qs)?,
                    f.ptr(ks)?,
                    f.ptr(vs)?,
                    f.ptr(state)?,
                    f.ptr(counter)?,
                    f.ptr(out)?,
                    f.ptr(pos)?,
                    qh,
                    kvh,
                    max_ctx,
                    attn_scale(h.head_dim),
                )
            }?;
            g.sync()?;
            let counts = read_wiped::<u32>(f, counter, 0, h.kv_heads)?;
            if counts.iter().any(|&c| c != 0) {
                // Without the counts: they are read from the device like the output.
                return Err(Error::Gpu("split-K counters not reset".into()));
            }
            read_vec(f, out, 0, qd)
        })
    }

    /// `attention_decode_split_merge` with P set to `splits` (`None`: the plan's), as
    /// `attention_decode_timed` sets it: the reference of the blind decode attention at its P.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_decode_split_at(
        &self,
        q: &[bf16],
        k: &[bf16],
        v: &[bf16],
        ctx: usize,
        h: Heads,
        merge: SplitMerge,
        splits: Option<u32>,
    ) -> Result<Vec<bf16>> {
        h.check()?;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let kv = size("attention_decode_split", &[ctx, kvd])?;
        if ctx == 0 || q.len() != qd || k.len() < kv || v.len() < kv {
            return format_err("attention_decode_split: lengths");
        }
        if splits == Some(0) {
            return format_err("attention_decode_split: splits must be positive");
        }
        let mut plan = self.split_plan(h)?;
        plan.splits = splits.unwrap_or(plan.splits);
        let (qh, kvh, max_ctx) = (
            u32_of(h.q_heads, "q_heads")?,
            u32_of(h.kv_heads, "kv_heads")?,
            u32_of(ctx, "ctx")?,
        );
        let mut a = Arena::new();
        let qs = a.alloc("q", (qd * 2) as u64, Class::ClientData)?;
        let ks = a.alloc("k", (ctx * kvd * 2) as u64, Class::ClientData)?;
        let vs = a.alloc("v", (ctx * kvd * 2) as u64, Class::ClientData)?;
        let out = a.alloc("out", (qd * 2) as u64, Class::ClientData)?;
        let pos = a.alloc("pos", 4, Class::ClientData)?;
        let state = a.alloc(
            "split_state",
            split_state_bytes(h.q_heads, plan.splits),
            Class::ClientData,
        )?;
        let counter = a.alloc("split_counter", (h.kv_heads * 4) as u64, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            f.write(qs, 0, as_bytes(q))?;
            f.write(ks, 0, as_bytes(&k[..ctx * kvd]))?;
            f.write(vs, 0, as_bytes(&v[..ctx * kvd]))?;
            f.write(pos, 0, &(max_ctx - 1).to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above for `ctx` positions of these heads and the plan's
            // P; the counters were zeroed by the scrub; pos = ctx - 1.
            unsafe {
                launch_split(
                    g,
                    &plan,
                    merge,
                    f.ptr(qs)?,
                    f.ptr(ks)?,
                    f.ptr(vs)?,
                    f.ptr(state)?,
                    f.ptr(counter)?,
                    f.ptr(out)?,
                    f.ptr(pos)?,
                    qh,
                    kvh,
                    max_ctx,
                    attn_scale(h.head_dim),
                )
            }?;
            g.sync()?;
            let counts = read_wiped::<u32>(f, counter, 0, h.kv_heads)?;
            if counts.iter().any(|&c| c != 0) {
                // Without the counts: they are read from the device like the output.
                return Err(Error::Gpu("split-K counters not reset".into()));
            }
            read_vec(f, out, 0, qd)
        })
    }

    /// P3: the decode attention alone over `layers` KV caches of `ctx` positions (as in one
    /// decode step of the model), `rounds` times, wall clock after a warm-up round. The cache
    /// holds a constant (the time does not depend on the values). `splits` overrides P for a
    /// sweep (`None`: the plan's). Returns the seconds of the `rounds`, the KV bytes they read
    /// (each K and V row once per kv head and layer) and the P used.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_decode_timed(
        &self,
        kind: DecodeAttention,
        merge: SplitMerge,
        h: Heads,
        ctx: usize,
        layers: usize,
        rounds: usize,
        splits: Option<u32>,
    ) -> Result<(f64, u64, u32)> {
        h.check()?;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        if ctx == 0 || layers == 0 || rounds == 0 || splits == Some(0) {
            return format_err(
                "attention_decode_timed: ctx, layers, rounds and splits must be positive",
            );
        }
        let mut plan = self.split_plan(h)?;
        plan.splits = splits.unwrap_or(plan.splits);
        let p = plan.splits;
        let plane = size("attention_decode_timed", &[ctx, kvd, 2])? as u64;
        let kv_bytes = size("attention_decode_timed", &[layers, 2, plane as usize])? as u64;
        let (qh, kvh, max_ctx, scale) = (
            u32_of(h.q_heads, "q_heads")?,
            u32_of(h.kv_heads, "kv_heads")?,
            u32_of(ctx, "ctx")?,
            attn_scale(h.head_dim),
        );
        let mut a = Arena::new();
        let qs = a.alloc("q", (qd * 2) as u64, Class::ClientData)?;
        let kv = a.alloc("kv", kv_bytes, Class::ClientData)?;
        let out = a.alloc("out", (qd * 2) as u64, Class::ClientData)?;
        let pos = a.alloc("pos", 4, Class::ClientData)?;
        let state = a.alloc(
            "split_state",
            split_state_bytes(h.q_heads, p),
            Class::ClientData,
        )?;
        let counter = a.alloc("split_counter", (h.kv_heads * 4) as u64, Class::ClientData)?;
        self.scratch(a, |f| {
        f.scrub_client_data()?;
        let g = &self.gpu;
        // bf16 0x3C00 = 2^-7, two per word.
        // SAFETY: `qs` holds qd bf16 (qd / 2 words), `kv` 2 * layers planes (plane / 4 words each).
        unsafe {
            g.memset_u32(f.ptr(qs)?, 0x3C00_3C00, qd / 2)?;
            g.memset_u32(f.ptr(kv)?, 0x3C00_3C00, (kv_bytes / 4) as usize)?;
        }
        f.write(pos, 0, &(max_ctx - 1).to_le_bytes())?;
        let round = || -> Result<()> {
            for l in 0..layers {
                let (kc, vc) = (
                    f.addr(kv, 2 * l as u64 * plane)?,
                    f.addr(kv, (2 * l as u64 + 1) * plane)?,
                );
                match kind {
                    // SAFETY: slices of `f`, sized above: layer l's K and V planes of `ctx` rows.
                    DecodeAttention::PerHead => unsafe {
                        launch!(g, g.f.attention_decode, (qh, 1), 256; f.ptr(qs)?, kc, vc, f.ptr(out)?, f.ptr(pos)?, qh, kvh, max_ctx, scale)
                    }?,
                    // SAFETY: as above, with the states for P = `p` (the plan's or the override)
                    // and the counters zeroed by the scrub.
                    DecodeAttention::SplitK => unsafe {
                        launch_split(
                            g,
                            &plan,
                            merge,
                            f.ptr(qs)?,
                            kc,
                            vc,
                            f.ptr(state)?,
                            f.ptr(counter)?,
                            f.ptr(out)?,
                            f.ptr(pos)?,
                            qh,
                            kvh,
                            max_ctx,
                            scale,
                        )
                    }?,
                }
            }
            Ok(())
        };
        round()?;
        g.sync()?;
        let t0 = std::time::Instant::now();
        for _ in 0..rounds {
            round()?;
        }
        g.sync()?;
        let secs = t0.elapsed().as_secs_f64();
        Ok((secs, (rounds as u64).saturating_mul(kv_bytes), p))
        })
    }

    /// The blind decode attention's launch for `slots` slots of these heads (`Gpu::blind_plan`).
    pub fn blind_plan(&self, h: Heads, slots: usize) -> Result<SplitPlan> {
        h.check()?;
        self.gpu.blind_plan(h.q_heads, h.kv_heads, slots)
    }

    /// The blind decode attention of `pos.len()` slots (`launch_decode_blind`): slot s has its
    /// q at `q[s * q_dim..]`, its K `[class][kv_dim]` then its V at `kv[s * 2 * class * kv_dim..]`,
    /// its position at `pos[s]` (one at or past `class` is read as `class - 1`) and its output
    /// at `[s * q_dim..]` of the result. `splits` sets P (`None`: the plan's for these slots).
    /// Refused: no slot, a class that is not a positive whole number of 128-key tiles, P = 0,
    /// a GQA group without a blind kernel, inputs of other lengths than the shape.
    pub fn attention_decode_blind(
        &self,
        q: &[bf16],
        kv: &[bf16],
        pos: &[u32],
        class: usize,
        h: Heads,
        splits: Option<u32>,
    ) -> Result<Vec<bf16>> {
        h.check()?;
        let slots = pos.len();
        if slots == 0 {
            return format_err("attention_decode_blind: no slot");
        }
        if class == 0 || !class.is_multiple_of(SPLIT_TILE) {
            return format_err(format!(
                "attention_decode_blind: class {class} is not a whole number of {SPLIT_TILE}-key tiles"
            ));
        }
        if splits == Some(0) {
            return format_err("attention_decode_blind: splits must be positive");
        }
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let stride = size("attention_decode_blind", &[2, class, kvd])?;
        let qn = size("attention_decode_blind", &[slots, qd])?;
        let kvn = size("attention_decode_blind", &[slots, stride])?;
        if q.len() != qn || kv.len() != kvn {
            return format_err("attention_decode_blind: lengths");
        }
        let mut plan = self.blind_plan(h, slots)?;
        plan.splits = splits.unwrap_or(plan.splits);
        let mut a = Arena::new();
        let qs = a.alloc("q", (qn * 2) as u64, Class::ClientData)?;
        let kvs = a.alloc("kv", (kvn * 2) as u64, Class::ClientData)?;
        let out = a.alloc("out", (qn * 2) as u64, Class::ClientData)?;
        let ps = a.alloc("pos", (slots * 4) as u64, Class::ClientData)?;
        let state = a.alloc(
            "blind_state",
            split_state_bytes(slots.saturating_mul(h.q_heads), plan.splits),
            Class::ClientData,
        )?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            f.write(qs, 0, as_bytes(q))?;
            f.write(kvs, 0, as_bytes(kv))?;
            f.write(ps, 0, as_bytes(pos))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above for `slots` slots of `stride` bf16 of these heads
            // and the plan's P; the plan is the blind plan for `slots`.
            unsafe {
                launch_decode_blind(
                    g,
                    f.ptr(qs)?,
                    f.ptr(kvs)?,
                    stride,
                    f.ptr(state)?,
                    f.ptr(out)?,
                    f.ptr(ps)?,
                    slots,
                    class,
                    plan,
                )
            }?;
            g.sync()?;
            read_vec(f, out, 0, qn)
        })
    }

    /// The decode attention alone of S slots of a context class of `class` positions over
    /// `layers` layers (as in one decode step of the batch), for each entry of `runs` (the S
    /// positions of the slots) in turn, all in one arena: the positions written, a warm-up round,
    /// then `rounds` rounds by the wall clock. Slot s has its cache `[layer][k|v][class][kv_dim]`
    /// at `s * layers * 2 * class * kv_dim`, holding a constant like `attention_decode_timed`'s.
    /// `Blind`: `launch_decode_blind` per layer at the blind plan's P, every slot over the whole
    /// class. `SplitPerSlot`: per layer, today's split-K kernel and its merge kernel once per
    /// slot, over that slot's `pos[s] + 1` keys, at the split plan's P. Returns the seconds of
    /// each run's `rounds`, in the order of `runs`. Refused: no run, slot, layer or round, runs
    /// of different slot counts, a class that is not a positive whole number of 128-key tiles, a
    /// position at or past the class.
    pub fn attention_decode_batch_timed(
        &self,
        kind: BatchDecode,
        h: Heads,
        class: usize,
        runs: &[&[u32]],
        layers: usize,
        rounds: usize,
    ) -> Result<Vec<f64>> {
        h.check()?;
        let slots = runs.first().map_or(0, |r| r.len());
        if slots == 0 || layers == 0 || rounds == 0 {
            return format_err(
                "attention_decode_batch_timed: runs, slots, layers and rounds must be positive",
            );
        }
        if runs.iter().any(|r| r.len() != slots) {
            return format_err("attention_decode_batch_timed: runs of different slot counts");
        }
        if class == 0 || !class.is_multiple_of(SPLIT_TILE) {
            return format_err(format!(
                "attention_decode_batch_timed: class {class} is not a whole number of {SPLIT_TILE}-key tiles"
            ));
        }
        if runs
            .iter()
            .flat_map(|r| r.iter())
            .any(|&p| p as usize >= class)
        {
            return format_err("attention_decode_batch_timed: a position at or past the class");
        }
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let plane = size("attention_decode_batch_timed", &[class, kvd])?;
        let stride = size("attention_decode_batch_timed", &[layers, 2, plane])?;
        let kv_bytes = size("attention_decode_batch_timed", &[slots, stride, 2])? as u64;
        let qn = size("attention_decode_batch_timed", &[slots, qd])?;
        let (qh, kvh, max_ctx, scale) = (
            u32_of(h.q_heads, "q_heads")?,
            u32_of(h.kv_heads, "kv_heads")?,
            u32_of(class, "class")?,
            attn_scale(h.head_dim),
        );
        let blind = self.blind_plan(h, slots)?;
        let split = self.split_plan(h)?;
        let states = match kind {
            BatchDecode::Blind => split_state_bytes(slots.saturating_mul(h.q_heads), blind.splits),
            BatchDecode::SplitPerSlot => split_state_bytes(h.q_heads, split.splits),
        };
        let mut a = Arena::new();
        let qs = a.alloc("q", (qn * 2) as u64, Class::ClientData)?;
        let kv = a.alloc("kv", kv_bytes, Class::ClientData)?;
        let out = a.alloc("out", (qn * 2) as u64, Class::ClientData)?;
        let ps = a.alloc("pos", (slots * 4) as u64, Class::ClientData)?;
        let state = a.alloc("split_state", states, Class::ClientData)?;
        let counter = a.alloc("split_counter", (h.kv_heads * 4) as u64, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            let g = &self.gpu;
            // bf16 0x3C00 = 2^-7, two per word.
            // SAFETY: `qs` holds qn bf16 (qn / 2 words), `kv` kv_bytes / 4 words.
            unsafe {
                g.memset_u32(f.ptr(qs)?, 0x3C00_3C00, qn / 2)?;
                g.memset_u32(f.ptr(kv)?, 0x3C00_3C00, (kv_bytes / 4) as usize)?;
            }
            let round = |f: &Arena<Frozen<DeviceBacking>>| -> Result<()> {
                for l in 0..layers {
                    let at = (l * 2 * plane) as u64;
                    match kind {
                        // SAFETY: slices of `f`, sized above: layer l of every slot, `stride`
                        // bf16 apart, the states of the blind plan's P for `slots` slots.
                        BatchDecode::Blind => unsafe {
                            launch_decode_blind(
                                g,
                                f.ptr(qs)?,
                                f.addr(kv, 2 * at)?,
                                stride,
                                f.ptr(state)?,
                                f.ptr(out)?,
                                f.ptr(ps)?,
                                slots,
                                class,
                                blind,
                            )
                        }?,
                        BatchDecode::SplitPerSlot => {
                            for s in 0..slots {
                                let k = (s * stride) as u64 + at;
                                // SAFETY: slices of `f`, sized above: slot s's q, output and
                                // position, layer l's K and V planes of `class` rows of slot s,
                                // the states of the split plan's P (the launches of one stream
                                // run in order: the merge of slot s reads them before slot
                                // s + 1 writes them).
                                unsafe {
                                    launch_split(
                                        g,
                                        &split,
                                        SplitMerge::Kernel,
                                        f.addr(qs, (2 * s * qd) as u64)?,
                                        f.addr(kv, 2 * k)?,
                                        f.addr(kv, 2 * (k + plane as u64))?,
                                        f.ptr(state)?,
                                        f.ptr(counter)?,
                                        f.addr(out, (2 * s * qd) as u64)?,
                                        f.addr(ps, 4 * s as u64)?,
                                        qh,
                                        kvh,
                                        max_ctx,
                                        scale,
                                    )
                                }?;
                            }
                        }
                    }
                }
                Ok(())
            };
            let mut secs = Vec::with_capacity(runs.len());
            for pos in runs {
                g.sync()?;
                f.write(ps, 0, as_bytes(pos))?;
                round(f)?;
                g.sync()?;
                let t0 = std::time::Instant::now();
                for _ in 0..rounds {
                    round(f)?;
                }
                g.sync()?;
                secs.push(t0.elapsed().as_secs_f64());
            }
            Ok(secs)
        })
    }

    /// For the tests: the f32 partial states of the blind decode attention of one slot and of
    /// today's split-K kernel, at the same P = `splits`, before their merges: slot 0's q `q`, its
    /// K `[class][kv_dim]` then V `kv`, at position `pos`; both kernels on the same buffers, the
    /// states zeroed first. Each is `q_heads * splits` states of `SPLIT_STATE` f32 (head h,
    /// slice y at `(h * splits + y) * SPLIT_STATE`). Refused as `attention_decode_blind`, and a
    /// position at or past the class.
    pub fn attention_decode_states(
        &self,
        q: &[bf16],
        kv: &[bf16],
        pos: u32,
        class: usize,
        h: Heads,
        splits: u32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        h.check()?;
        if class == 0 || !class.is_multiple_of(SPLIT_TILE) {
            return format_err(format!(
                "attention_decode_states: class {class} is not a whole number of {SPLIT_TILE}-key tiles"
            ));
        }
        if splits == 0 || pos as usize >= class {
            return format_err(
                "attention_decode_states: splits must be positive and the position below the class",
            );
        }
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let stride = size("attention_decode_states", &[2, class, kvd])?;
        if q.len() != qd || kv.len() != stride {
            return format_err("attention_decode_states: lengths");
        }
        let mut blind = self.blind_plan(h, 1)?;
        blind.splits = splits;
        let mut split = self.split_plan(h)?;
        split.splits = splits;
        let n = size(
            "attention_decode_states",
            &[h.q_heads, splits as usize, SPLIT_STATE],
        )?;
        let (qh, kvh, max_ctx) = (
            u32_of(h.q_heads, "q_heads")?,
            u32_of(h.kv_heads, "kv_heads")?,
            u32_of(class, "class")?,
        );
        let mut a = Arena::new();
        let qs = a.alloc("q", (qd * 2) as u64, Class::ClientData)?;
        let kvs = a.alloc("kv", (stride * 2) as u64, Class::ClientData)?;
        let out = a.alloc("out", (2 * qd * 2) as u64, Class::ClientData)?;
        let ps = a.alloc("pos", 4, Class::ClientData)?;
        let bs = a.alloc("blind_state", (n * 4) as u64, Class::ClientData)?;
        let ss = a.alloc("split_state", (n * 4) as u64, Class::ClientData)?;
        let counter = a.alloc("split_counter", (h.kv_heads * 4) as u64, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            f.write(qs, 0, as_bytes(q))?;
            f.write(kvs, 0, as_bytes(kv))?;
            f.write(ps, 0, &pos.to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: one slot of `stride` bf16 of these heads, the
            // states of P = `splits` of both kernels, an output of q_dim for each; pos < class.
            unsafe {
                launch_decode_blind(
                    g,
                    f.ptr(qs)?,
                    f.ptr(kvs)?,
                    stride,
                    f.ptr(bs)?,
                    f.ptr(out)?,
                    f.ptr(ps)?,
                    1,
                    class,
                    blind,
                )?;
                launch_split(
                    g,
                    &split,
                    SplitMerge::Kernel,
                    f.ptr(qs)?,
                    f.ptr(kvs)?,
                    f.addr(kvs, (class * kvd * 2) as u64)?,
                    f.ptr(ss)?,
                    f.ptr(counter)?,
                    f.addr(out, (qd * 2) as u64)?,
                    f.ptr(ps)?,
                    qh,
                    kvh,
                    max_ctx,
                    attn_scale(h.head_dim),
                )?;
            }
            g.sync()?;
            read_both(f, (bs, n), (ss, n))
        })
    }

    /// Causal attention over `t` positions, computed whole on the GPU; returns the
    /// requested rows only ([q_heads * head_dim] each).
    pub fn attention_prefill_rows(
        &self,
        q: &[bf16],
        k: &[bf16],
        v: &[bf16],
        t: usize,
        h: Heads,
        rows: &[usize],
    ) -> Result<Vec<Vec<bf16>>> {
        h.check()?;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let (qn, kn) = (
            size("attention_prefill_rows", &[t, qd, 2])? / 2,
            size("attention_prefill_rows", &[t, kvd, 2])? / 2,
        );
        if t == 0 || q.len() != qn || k.len() != kn || v.len() != kn || rows.iter().any(|&r| r >= t)
        {
            return format_err("attention_prefill_rows: lengths");
        }
        let (qh, kvh, t32) = (
            u32_of(h.q_heads, "q_heads")?,
            u32_of(h.kv_heads, "kv_heads")?,
            u32_of(t, "rows")?,
        );
        let mut a = Arena::new();
        let qs = a.alloc("q", (t * qd * 2) as u64, Class::ClientData)?;
        let ks = a.alloc("k", (t * kvd * 2) as u64, Class::ClientData)?;
        let vs = a.alloc("v", (t * kvd * 2) as u64, Class::ClientData)?;
        let out = a.alloc("out", (t * qd * 2) as u64, Class::ClientData)?;
        let pos = a.alloc("pos0", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(ks, 0, as_bytes(k))?;
            f.write(vs, 0, as_bytes(v))?;
            f.write(pos, 0, &0u32.to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above for `t` rows and positions of these heads.
            unsafe {
                launch!(g, g.f.attention_prefill, (qh, t32.div_ceil(8)), 256;
                f.ptr(qs)?, f.ptr(ks)?, f.ptr(vs)?, f.ptr(out)?, f.ptr(pos)?, t32,
                qh, kvh, t32, attn_scale(h.head_dim))
            }?;
            g.sync()?;
            read_rows(f, out, rows, qd)
        })
    }

    /// Causal attention for positions pos0..t of a t-position cache, in one launch at pos0:
    /// how the engine runs its second and later prefill chunks. `q` holds those t - pos0
    /// rows; `rows` index into them. Returns [q_heads * head_dim] per requested row.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_at(
        &self,
        q: &[bf16],
        k: &[bf16],
        v: &[bf16],
        t: usize,
        pos0: usize,
        h: Heads,
        rows: &[usize],
    ) -> Result<Vec<Vec<bf16>>> {
        h.check()?;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let m = t.saturating_sub(pos0);
        let (qn, kn) = (
            size("attention_prefill_at", &[m, qd, 2])? / 2,
            size("attention_prefill_at", &[t, kvd, 2])? / 2,
        );
        if m == 0 || q.len() != qn || k.len() != kn || v.len() != kn || rows.iter().any(|&r| r >= m)
        {
            return format_err("attention_prefill_at: lengths");
        }
        let (qh, kvh) = (
            u32_of(h.q_heads, "q_heads")?,
            u32_of(h.kv_heads, "kv_heads")?,
        );
        let (m32, t32, pos32) = (
            u32_of(m, "rows")?,
            u32_of(t, "max_ctx")?,
            u32_of(pos0, "pos0")?,
        );
        let mut a = Arena::new();
        let qs = a.alloc("q", (m * qd * 2) as u64, Class::ClientData)?;
        let ks = a.alloc("k", (t * kvd * 2) as u64, Class::ClientData)?;
        let vs = a.alloc("v", (t * kvd * 2) as u64, Class::ClientData)?;
        let out = a.alloc("out", (m * qd * 2) as u64, Class::ClientData)?;
        let pos = a.alloc("pos0", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(ks, 0, as_bytes(k))?;
            f.write(vs, 0, as_bytes(v))?;
            f.write(pos, 0, &pos32.to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: `m` query and output rows, `t` cache positions.
            unsafe {
                launch!(g, g.f.attention_prefill, (qh, m32.div_ceil(8)), 256;
                f.ptr(qs)?, f.ptr(ks)?, f.ptr(vs)?, f.ptr(out)?, f.ptr(pos)?, m32,
                qh, kvh, t32, attn_scale(h.head_dim))
            }?;
            g.sync()?;
            read_rows(f, out, rows, qd)
        })
    }

    /// One prefill attention launch of `kind`, as the engine runs a chunk: the q.len() / q_dim
    /// rows of `q` at positions pos0, pos0 + 1, ..., causal over a cache of `max_ctx` positions
    /// (`k`, `v`). Rows at pos0 + r >= max_ctx see every key, as both kernels clamp them.
    /// Returns every row, [rows * q_heads * head_dim]. The output is followed by a guard of
    /// `PREFILL_GUARD_ROWS` rows filled with `PREFILL_GUARD_BITS`: a kernel that stores past
    /// the last row is refused, where it would otherwise write unseen into the next buffer.
    ///
    /// Input domain, checked here on the host before anything is uploaded, for either kernel:
    /// every value of `q`, and every value of `k` and `v` at a position a row can read
    /// (0..min(pos0 + rows, max_ctx)), is finite, and |q|, |k|, |v| <= 2^60
    /// (`PREFILL_DOMAIN_MAX`). A value outside it is an error that names the input and the
    /// fault, not the value. Inside it |q.k| <= 2^127 and the two kernels are compared (tests/e4_kernels.rs);
    /// outside it they differ: the scalar kernel scales q before the sum and the tensor-core
    /// kernel scales the sum, so a sum beyond the f32 range is infinite in one and not in the
    /// other. The bound on v is for the output: both kernels accumulate the unnormalised
    /// sum of p x v in f32 and divide by the sum of the weights at the end, so finite values of
    /// v near the f32 limit overflow the accumulator where the weighted mean itself is
    /// representable (two keys of equal weight with v = 2^127 gave +inf). Each unnormalised
    /// weight is at most 1 (the exponential of a score minus the running maximum), so with
    /// |v| <= 2^60 the accumulator stays below max_ctx x 2^60 <= 2^32 x 2^60 = 2^92, far inside
    /// the f32 range, in both kernels. The cache positions no row reads are not checked, and
    /// not read.
    ///
    /// The engine does not go through this function, nor through this check: its prefill
    /// launches the same kernels on its own arena, on the q and k that its per-head RMSNorm
    /// and RoPE kernel wrote there, not on values a caller chose.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_chunk(
        &self,
        kind: PrefillAttention,
        q: &[bf16],
        k: &[bf16],
        v: &[bf16],
        max_ctx: usize,
        pos0: usize,
        h: Heads,
    ) -> Result<Vec<bf16>> {
        h.check()?;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let rows = q.len() / qd;
        let kn = size("attention_prefill_chunk", &[max_ctx, kvd, 2])? / 2;
        size(
            "attention_prefill_chunk",
            &[rows + PREFILL_GUARD_ROWS, qd, 2],
        )?;
        if rows == 0 || q.len() != rows * qd || k.len() != kn || v.len() != kn || pos0 >= max_ctx {
            return format_err("attention_prefill_chunk: lengths");
        }
        let seen = rows.saturating_add(pos0).min(max_ctx) * kvd;
        check_prefill_domain("q", q)?;
        check_prefill_domain("k", &k[..seen])?;
        check_prefill_domain("v", &v[..seen])?;
        let (qh, kvh) = (
            u32_of(h.q_heads, "q_heads")?,
            u32_of(h.kv_heads, "kv_heads")?,
        );
        let (rows32, max_ctx32, pos32) = (
            u32_of(rows, "rows")?,
            u32_of(max_ctx, "max_ctx")?,
            u32_of(pos0, "pos0")?,
        );
        let mut a = Arena::new();
        let qs = a.alloc("q", (rows * qd * 2) as u64, Class::ClientData)?;
        let ks = a.alloc("k", (max_ctx * kvd * 2) as u64, Class::ClientData)?;
        let vs = a.alloc("v", (max_ctx * kvd * 2) as u64, Class::ClientData)?;
        let guarded = (rows + PREFILL_GUARD_ROWS) * qd;
        let out = a.alloc("out", (guarded * 2) as u64, Class::ClientData)?;
        let pos = a.alloc("pos0", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(ks, 0, as_bytes(k))?;
            f.write(vs, 0, as_bytes(v))?;
            let guard = vec![bf16::from_bits(PREFILL_GUARD_BITS); PREFILL_GUARD_ROWS * qd];
            f.write(out, (rows * qd * 2) as u64, as_bytes(&guard))?;
            f.write(pos, 0, &pos32.to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: `rows` query and output rows, `max_ctx` cache
            // positions of these heads.
            unsafe {
                launch_prefill(
                    g,
                    kind,
                    f.ptr(qs)?,
                    f.ptr(ks)?,
                    f.ptr(vs)?,
                    f.ptr(out)?,
                    f.ptr(pos)?,
                    rows32,
                    qh,
                    kvh,
                    max_ctx32,
                    attn_scale(h.head_dim),
                )
            }?;
            g.sync()?;
            let mut all = read_wiped::<bf16>(f, out, 0, guarded)?;
            if let Some(i) = all[rows * qd..]
                .iter()
                .position(|x| x.to_bits() != PREFILL_GUARD_BITS)
            {
                return format_err(format!(
                "attention_prefill_chunk: a store past the last row ({rows} rows): guard row {}",
                i / qd
            ));
            }
            all.truncate(rows * qd);
            Ok(all.into_vec())
        })
    }

    /// The prefill attention alone, as the engine launches it: for each chunk (pos0, rows) of
    /// `chunks`, one launch per layer over that layer's cache of `ctx` positions, `rounds`
    /// times, wall clock after one warm-up round of the chunk. q and the cache hold a constant
    /// (the time does not depend on the values). Returns the seconds of the `rounds` of each
    /// chunk. A chunk fits the cache (pos0 + rows <= ctx) and holds at most `PREFILL_CHUNK` rows.
    pub fn attention_prefill_timed(
        &self,
        kind: PrefillAttention,
        h: Heads,
        ctx: usize,
        chunks: &[PrefillChunk],
        layers: usize,
        rounds: usize,
    ) -> Result<Vec<f64>> {
        h.check()?;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let most = crate::engine::PREFILL_CHUNK;
        if ctx == 0 || layers == 0 || rounds == 0 || chunks.is_empty() {
            return format_err(
                "attention_prefill_timed: ctx, layers, rounds and chunks must be positive",
            );
        }
        if let Some(c) = chunks
            .iter()
            .find(|&&(p, r)| r == 0 || r > most || p.checked_add(r).is_none_or(|end| end > ctx))
        {
            return format_err(format!(
                "attention_prefill_timed: chunk {c:?} outside a cache of {ctx} (at most {most} rows)"
            ));
        }
        let plane = size("attention_prefill_timed", &[ctx, kvd, 2])? as u64;
        let kv_bytes = size("attention_prefill_timed", &[layers, 2, plane as usize])? as u64;
        let (qh, kvh, max_ctx, scale) = (
            u32_of(h.q_heads, "q_heads")?,
            u32_of(h.kv_heads, "kv_heads")?,
            u32_of(ctx, "ctx")?,
            attn_scale(h.head_dim),
        );
        // Every chunk lies in the cache (checked above), so its position and rows fit as well.
        let launches = chunks
            .iter()
            .map(|&(pos0, rows)| Ok((u32_of(pos0, "pos0")?, u32_of(rows, "rows")?)))
            .collect::<Result<Vec<(u32, u32)>>>()?;
        let mut a = Arena::new();
        let qs = a.alloc("q", (most * qd * 2) as u64, Class::ClientData)?;
        let kv = a.alloc("kv", kv_bytes, Class::ClientData)?;
        let out = a.alloc("out", (most * qd * 2) as u64, Class::ClientData)?;
        let pos = a.alloc("pos0", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            let g = &self.gpu;
            // bf16 0x3C00 = 2^-7, two per word.
            // SAFETY: `qs` holds most * qd bf16 (half as many words), `kv` 2 * layers planes
            // (plane / 4 words each).
            unsafe {
                g.memset_u32(f.ptr(qs)?, 0x3C00_3C00, most * qd / 2)?;
                g.memset_u32(f.ptr(kv)?, 0x3C00_3C00, (kv_bytes / 4) as usize)?;
            }
            let mut secs = Vec::with_capacity(launches.len());
            for &(pos0, rows) in &launches {
                f.write(pos, 0, &pos0.to_le_bytes())?;
                let round = || -> Result<()> {
                    for l in 0..layers {
                        let (kc, vc) = (
                            f.addr(kv, 2 * l as u64 * plane)?,
                            f.addr(kv, (2 * l as u64 + 1) * plane)?,
                        );
                        // SAFETY: slices of `f`, sized above: `rows` <= PREFILL_CHUNK query and
                        // output rows, layer l's K and V planes of `ctx` positions.
                        unsafe {
                            launch_prefill(
                                g,
                                kind,
                                f.ptr(qs)?,
                                kc,
                                vc,
                                f.ptr(out)?,
                                f.ptr(pos)?,
                                rows,
                                qh,
                                kvh,
                                max_ctx,
                                scale,
                            )
                        }?;
                    }
                    Ok(())
                };
                round()?;
                g.sync()?;
                let t0 = std::time::Instant::now();
                for _ in 0..rounds {
                    round()?;
                }
                g.sync()?;
                secs.push(t0.elapsed().as_secs_f64());
            }
            Ok(secs)
        })
    }

    /// The checks of the blind prefill entry points: the chunk's P (q rows), the descriptor
    /// inside the cache, the lengths; returns (P, the slot stride in bf16).
    #[allow(clippy::too_many_arguments)]
    fn blind_chunk(
        what: &str,
        q: &[bf16],
        kv: &[bf16],
        desc: ChunkDesc,
        slots: usize,
        class: usize,
        h: Heads,
    ) -> Result<(usize, usize)> {
        h.check()?;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let chunk = q.len() / qd;
        if chunk == 0 || !chunk.is_multiple_of(MMA_ROWS) {
            return format_err(format!(
                "{what}: a chunk of {chunk} rows is not a whole number of {MMA_ROWS}-row blocks"
            ));
        }
        if class == 0 || !class.is_multiple_of(MMA_KEYS) {
            return format_err(format!(
                "{what}: class {class} is not a whole number of {MMA_KEYS}-key tiles"
            ));
        }
        let (slot, offset, rows) = (desc.slot as usize, desc.offset as usize, desc.rows as usize);
        if slot > slots || rows == 0 || rows > chunk || offset.saturating_add(rows) > class {
            return format_err(format!(
                "{what}: descriptor {desc:?} outside {slots} slots and the spare, chunks of {chunk} rows, class {class}"
            ));
        }
        let stride = size(what, &[2, class, kvd])?;
        let regions = size(what, &[slots.saturating_add(1), stride])?;
        if q.len() != chunk * qd || kv.len() != regions {
            return format_err(format!("{what}: lengths"));
        }
        Ok((chunk, stride))
    }

    /// The blind prefill attention of one chunk (`launch_prefill_blind`), one layer: `q` holds
    /// the chunk's P rows (P a positive whole number of 64-row blocks; the rows past
    /// `desc.rows` are padding, any values), `kv` the `slots` slots then the spare region, each
    /// K `[class][kv_dim]` then V; `desc` names the slot (`slots` is the spare), the position of
    /// the first row and the real rows. Returns the P output rows, the padding rows included.
    /// The values are not checked: the kernel reads every key of the class, and its real rows
    /// keep their bits whatever the keys past the chunk's last row hold. Refused: a chunk or a
    /// class that is not a whole number of blocks or tiles, a descriptor outside the cache
    /// (slot past the spare, no row, more rows than P, rows past the class), inputs of other
    /// lengths than the shape.
    pub fn attention_prefill_blind(
        &self,
        q: &[bf16],
        kv: &[bf16],
        desc: ChunkDesc,
        slots: usize,
        class: usize,
        h: Heads,
    ) -> Result<Vec<bf16>> {
        let what = "attention_prefill_blind";
        let (chunk, stride) = Self::blind_chunk(what, q, kv, desc, slots, class, h)?;
        let mut a = Arena::new();
        let qs = a.alloc("q", (q.len() * 2) as u64, Class::ClientData)?;
        let kvs = a.alloc("kv", (kv.len() * 2) as u64, Class::ClientData)?;
        let out = a.alloc("out", (q.len() * 2) as u64, Class::ClientData)?;
        let ds = a.alloc("desc", 12, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(kvs, 0, as_bytes(kv))?;
            f.write(ds, 0, as_bytes(&[desc.slot, desc.offset, desc.rows]))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: P rows of q and of the output, `slots + 1`
            // regions of `stride` bf16 of these heads, the three words of the descriptor.
            unsafe {
                launch_prefill_blind(
                    g,
                    f.ptr(qs)?,
                    f.ptr(kvs)?,
                    stride,
                    f.ptr(out)?,
                    f.ptr(ds)?,
                    chunk,
                    h,
                    slots,
                    class,
                )
            }?;
            g.sync()?;
            read_vec(f, out, 0, q.len())
        })
    }

    /// For the tests: the f32 states (m, l, two zero words, the unnormalised sum O) of the
    /// blind prefill of `attention_prefill_blind`'s arguments, `[P][q_heads][SPLIT_STATE]`, and
    /// of today's tensor-core kernel on the same buffers, the chunk's real rows alone at its
    /// offset (`launch_prefill`'s arguments, the slot's K and V of `class` positions),
    /// `[desc.rows][q_heads][SPLIT_STATE]`: each from a twin of its kernel that stores the states
    /// in place of O / l. Refused as `attention_prefill_blind`.
    pub fn attention_prefill_states(
        &self,
        q: &[bf16],
        kv: &[bf16],
        desc: ChunkDesc,
        slots: usize,
        class: usize,
        h: Heads,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let what = "attention_prefill_states";
        let (chunk, stride) = Self::blind_chunk(what, q, kv, desc, slots, class, h)?;
        let rows = desc.rows as usize;
        let (blind_n, mma_n) = (
            size(what, &[chunk, h.q_heads, SPLIT_STATE])?,
            size(what, &[rows, h.q_heads, SPLIT_STATE])?,
        );
        let (qh, kvh, cls) = (
            u32_of(h.q_heads, "q_heads")?,
            u32_of(h.kv_heads, "kv_heads")?,
            u32_of(class, "class")?,
        );
        let k_at = (desc.slot as usize * stride * 2) as u64;
        let v_at = k_at + (class * h.kv_dim() * 2) as u64;
        let mut a = Arena::new();
        let qs = a.alloc("q", (q.len() * 2) as u64, Class::ClientData)?;
        let kvs = a.alloc("kv", (kv.len() * 2) as u64, Class::ClientData)?;
        let ds = a.alloc("desc", 12, Class::ClientData)?;
        let pos = a.alloc("pos0", 4, Class::ClientData)?;
        let bs = a.alloc("blind_state", (blind_n * 4) as u64, Class::ClientData)?;
        let ms = a.alloc("mma_state", (mma_n * 4) as u64, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            f.write(qs, 0, as_bytes(q))?;
            f.write(kvs, 0, as_bytes(kv))?;
            f.write(ds, 0, as_bytes(&[desc.slot, desc.offset, desc.rows]))?;
            f.write(pos, 0, &desc.offset.to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: P rows of q, `slots + 1` regions of `stride`
            // bf16, P states per q head for the blind twin; for today's twin, `rows` rows of q
            // and of states and the K and V planes of `class` positions of the descriptor's
            // slot (at most `slots`, a region of the cache), offset + rows <= class.
            unsafe {
                launch_prefill_blind_with(
                    g,
                    g.f.attention_prefill_blind_mma_states,
                    f.ptr(qs)?,
                    f.ptr(kvs)?,
                    stride,
                    f.ptr(bs)?,
                    f.ptr(ds)?,
                    chunk,
                    h,
                    slots,
                    class,
                )?;
                launch!(g, g.f.attention_prefill_mma_states, (qh, desc.rows.div_ceil(MMA_ROWS as u32)), 128;
                    f.ptr(qs)?, f.addr(kvs, k_at)?, f.addr(kvs, v_at)?, f.ptr(ms)?, f.ptr(pos)?, desc.rows, qh, kvh, cls,
                    attn_scale(h.head_dim))?;
            }
            g.sync()?;
            read_both(f, (bs, blind_n), (ms, mma_n))
        })
    }

    /// The prefill attention alone of one chunk of the batch over `layers` layers (as in one
    /// prefill step), for each descriptor of `runs` in turn, all in one arena: a cache of
    /// `slots` slots and the spare, each `[layer][k|v][class][kv_dim]`, holding zeros, as does
    /// q; the run's descriptor written, a warm-up round, then `rounds`
    /// rounds by the wall clock. `Blind`: `launch_prefill_blind` per layer, P = `chunk` rows,
    /// the descriptor read on the GPU. `Mma`: today's tensor-core kernel per layer on the
    /// descriptor's slot, its real rows at its offset (`launch_prefill`). Returns the seconds
    /// of each run's `rounds`, in the order of `runs`. Refused: no run, layer or round, a chunk
    /// or a class that is not a whole number of blocks or tiles, a descriptor outside the cache.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_batch_timed(
        &self,
        kind: BatchPrefill,
        h: Heads,
        class: usize,
        slots: usize,
        chunk: usize,
        runs: &[ChunkDesc],
        layers: usize,
        rounds: usize,
    ) -> Result<Vec<f64>> {
        let what = "attention_prefill_batch_timed";
        h.check()?;
        if runs.is_empty() || layers == 0 || rounds == 0 {
            return format_err(format!("{what}: runs, layers and rounds must be positive"));
        }
        if chunk == 0
            || !chunk.is_multiple_of(MMA_ROWS)
            || class == 0
            || !class.is_multiple_of(MMA_KEYS)
        {
            return format_err(format!(
                "{what}: a chunk of {chunk} rows and a class of {class} are not whole numbers of {MMA_ROWS}-row blocks and {MMA_KEYS}-key tiles"
            ));
        }
        if let Some(d) = runs.iter().find(|d| {
            d.slot as usize > slots
                || d.rows == 0
                || d.rows as usize > chunk
                || (d.offset as usize).saturating_add(d.rows as usize) > class
        }) {
            return format_err(format!(
                "{what}: descriptor {d:?} outside {slots} slots and the spare, chunks of {chunk} rows, class {class}"
            ));
        }
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let plane = size(what, &[class, kvd])?;
        let stride = size(what, &[layers, 2, plane])?;
        let kv_bytes = size(what, &[slots.saturating_add(1), stride, 2])? as u64;
        let qn = size(what, &[chunk, qd])?;
        let (qh, kvh, max_ctx, scale) = (
            u32_of(h.q_heads, "q_heads")?,
            u32_of(h.kv_heads, "kv_heads")?,
            u32_of(class, "class")?,
            attn_scale(h.head_dim),
        );
        let mut a = Arena::new();
        let qs = a.alloc("q", (qn * 2) as u64, Class::ClientData)?;
        let kv = a.alloc("kv", kv_bytes, Class::ClientData)?;
        let out = a.alloc("out", (qn * 2) as u64, Class::ClientData)?;
        let ds = a.alloc("desc", 12, Class::ClientData)?;
        let pos = a.alloc("pos0", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            let g = &self.gpu;
            // q and the cache stay as scrubbed, zeros: every score is 0 and every product of
            // P V is +0, the same values whatever the descriptor. With a non-zero constant, a
            // row's sum over its visible keys grows with their count, and on the RTX 5090 the
            // blind kernel's time followed that count; zeros removed it.
            let mut secs = Vec::with_capacity(runs.len());
            for d in runs {
                f.write(ds, 0, as_bytes(&[d.slot, d.offset, d.rows]))?;
                f.write(pos, 0, &d.offset.to_le_bytes())?;
                let round = |f: &Arena<Frozen<DeviceBacking>>| -> Result<()> {
                    for l in 0..layers {
                        let at = (l * 2 * plane) as u64;
                        match kind {
                            // SAFETY: slices of `f`, sized above: layer l of every region,
                            // `stride` bf16 apart, P rows of q and of the output.
                            BatchPrefill::Blind => unsafe {
                                launch_prefill_blind(
                                    g,
                                    f.ptr(qs)?,
                                    f.addr(kv, 2 * at)?,
                                    stride,
                                    f.ptr(out)?,
                                    f.ptr(ds)?,
                                    chunk,
                                    h,
                                    slots,
                                    class,
                                )
                            }?,
                            BatchPrefill::Mma => {
                                let k = (d.slot as usize * stride) as u64 + at;
                                // SAFETY: slices of `f`, sized above: the run's real rows
                                // (at most P) of q and of the output, layer l's K and V planes
                                // of `class` positions of the run's slot (a region of the
                                // cache), offset + rows <= class.
                                unsafe {
                                    launch_prefill(
                                        g,
                                        PrefillAttention::Mma,
                                        f.ptr(qs)?,
                                        f.addr(kv, 2 * k)?,
                                        f.addr(kv, 2 * (k + plane as u64))?,
                                        f.ptr(out)?,
                                        f.ptr(pos)?,
                                        d.rows,
                                        qh,
                                        kvh,
                                        max_ctx,
                                        scale,
                                    )
                                }?
                            }
                        }
                    }
                    Ok(())
                };
                round(f)?;
                g.sync()?;
                let t0 = std::time::Instant::now();
                for _ in 0..rounds {
                    round(f)?;
                }
                g.sync()?;
                secs.push(t0.elapsed().as_secs_f64());
            }
            Ok(secs)
        })
    }

    /// silu(gate) * up on one row of the packed [gate; up] output.
    pub fn swiglu(&self, gate_up: &[bf16]) -> Result<Vec<bf16>> {
        if gate_up.is_empty() || !gate_up.len().is_multiple_of(2) {
            return format_err("swiglu: odd length");
        }
        let inter = gate_up.len() / 2;
        let inter32 = u32_of(inter, "inter")?;
        let mut a = Arena::new();
        let gu = a.alloc("gate_up", (gate_up.len() * 2) as u64, Class::ClientData)?;
        let out = a.alloc("out", (inter * 2) as u64, Class::ClientData)?;
        self.scratch(a, |f| {
        f.write(gu, 0, as_bytes(gate_up))?;
        let g = &self.gpu;
        // SAFETY: slices of `f`, sized above: 2 * inter values in, inter out.
        unsafe {
            launch!(g, g.f.swiglu, (inter32.div_ceil(256), 1), 256; f.ptr(gu)?, f.ptr(out)?, inter32)
        }?;
        g.sync()?;
        read_vec(f, out, 0, inter)
        })
    }

    /// GM1 routing of `logits.len() / experts` rows of f32 router logits: the `top_k` chosen
    /// experts of each row (larger logit first, then the smaller index) and their renormalised
    /// weights, both `[rows][top_k]`. A row with a non-finite logit gets `MOE_NO_EXPERT` and NaN.
    pub fn moe_route(
        &self,
        logits: &[f32],
        experts: usize,
        top_k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if experts == 0
            || experts > MOE_MAX_EXPERTS
            || top_k == 0
            || top_k > 32
            || top_k > experts
            || logits.is_empty()
            || !logits.len().is_multiple_of(experts)
        {
            return format_err(format!(
                "moe_route: {} logits, {experts} experts, top {top_k}",
                logits.len()
            ));
        }
        let rows = logits.len() / experts;
        let (rows32, experts32, top_k32) = (
            u32_of(rows, "rows")?,
            u32_of(experts, "experts")?,
            u32_of(top_k, "top_k")?,
        );
        let mut a = Arena::new();
        let l = a.alloc("logits", (logits.len() * 4) as u64, Class::ClientData)?;
        let ids = a.alloc("ids", (rows * top_k * 4) as u64, Class::ClientData)?;
        let w = a.alloc("weights", (rows * top_k * 4) as u64, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(l, 0, as_bytes(logits))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: rows x experts logits, rows x top_k ids and weights;
            // experts <= MOE_MAX_EXPERTS and top_k <= 32 <= the 128 threads (checked above).
            unsafe {
                launch!(g, g.f.moe_route, (rows32, 1), 128;
                f.ptr(l)?, experts32, top_k32, f.ptr(ids)?, f.ptr(w)?)
            }?;
            g.sync()?;
            let chosen = read_wiped(f, ids, 0, rows * top_k)?;
            let weights = read_wiped(f, w, 0, rows * top_k)?;
            Ok((chosen.into_vec(), weights.into_vec()))
        })
    }

    /// GM1 expert GEMVs: for each slot s of `ids` (written to device memory, read there by the
    /// kernel), `y[s] = W[ids[s]] x[s / x_group]`, W `[experts][rows][cols]` bf16 and x
    /// `[slots / x_group][cols]` bf16. f32 accumulation; y in bf16 (returned as f32) or f32.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gemv(
        &self,
        w: &[bf16],
        experts: usize,
        rows: usize,
        cols: usize,
        ids: &[u32],
        x: &[bf16],
        x_group: usize,
        f32_out: bool,
    ) -> Result<Vec<f32>> {
        let slots = ids.len();
        let cells = size("moe_gemv", &[experts, rows, cols])?;
        let inputs = size("moe_gemv", &[slots, cols])? / x_group.max(1);
        size("moe_gemv", &[slots, rows, 4])?;
        if experts == 0
            || rows == 0
            || cols == 0
            || !cols.is_multiple_of(8)
            || w.len() != cells
            || slots == 0
            || x_group == 0
            || !slots.is_multiple_of(x_group)
            || x.len() != inputs
        {
            return format_err(format!(
                "moe_gemv: W {} for {experts}x{rows}x{cols}, {slots} slots, x {} in groups of {x_group}",
                w.len(),
                x.len()
            ));
        }
        let ob = if f32_out { 4 } else { 2 };
        let (rows32, cols32, slots32) = (
            u32_of(rows, "rows")?,
            u32_of(cols, "cols")?,
            u32_of(slots, "slots")?,
        );
        let (experts32, group32) = (u32_of(experts, "experts")?, u32_of(x_group, "x_group")?);
        let mut a = Arena::new();
        let ws = a.alloc("w", (w.len() * 2) as u64, Class::Weights)?;
        let is = a.alloc("ids", (slots * 4) as u64, Class::ClientData)?;
        let xs = a.alloc("x", (x.len() * 2) as u64, Class::ClientData)?;
        let ys = a.alloc("y", (slots * rows * ob) as u64, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(ws, 0, as_bytes(w))?;
            f.write(is, 0, as_bytes(ids))?;
            f.write(xs, 0, as_bytes(x))?;
            let g = &self.gpu;
            let k = if f32_out {
                g.f.moe_gemv_f32
            } else {
                g.f.moe_gemv_bf16
            };
            // SAFETY: slices of `f`, sized above: W [experts][rows][cols], slots ids, slots / x_group
            // input rows of cols (a multiple of 8, 16-byte loads from 256-byte aligned slices),
            // slots x rows outputs. An id >= experts makes the kernel write NaN, not read.
            unsafe {
                launch!(g, k, (rows32.div_ceil(8), slots32), 256;
                f.ptr(ws)?, f.ptr(is)?, f.ptr(xs)?, f.ptr(ys)?, rows32, cols32,
                experts32, group32, cols32)
            }?;
            g.sync()?;
            if f32_out {
                read_vec(f, ys, 0, slots * rows)
            } else {
                let y = read_wiped::<bf16>(f, ys, 0, slots * rows)?;
                Ok(y.iter().map(|v| v.to_f32()).collect())
            }
        })
    }

    /// GM1 combination: `out[r] = bf16(sum_s weights[r][s] y[r][s])` for y `[rows][top_k][hidden]`
    /// f32 and weights `[rows][top_k]` f32; f32 accumulation in slot order.
    pub fn moe_combine(
        &self,
        y: &[f32],
        weights: &[f32],
        hidden: usize,
        top_k: usize,
    ) -> Result<Vec<bf16>> {
        if hidden == 0
            || top_k == 0
            || weights.is_empty()
            || !weights.len().is_multiple_of(top_k)
            || y.len() != size("moe_combine", &[weights.len(), hidden])?
        {
            return format_err(format!(
                "moe_combine: y {}, weights {}, hidden {hidden}, top {top_k}",
                y.len(),
                weights.len()
            ));
        }
        let rows = weights.len() / top_k;
        let (rows32, hidden32, top_k32) = (
            u32_of(rows, "rows")?,
            u32_of(hidden, "hidden")?,
            u32_of(top_k, "top_k")?,
        );
        let mut a = Arena::new();
        let ys = a.alloc("y", (y.len() * 4) as u64, Class::ClientData)?;
        let ws = a.alloc("weights", (weights.len() * 4) as u64, Class::ClientData)?;
        let out = a.alloc("out", (rows * hidden * 2) as u64, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(ys, 0, as_bytes(y))?;
            f.write(ws, 0, as_bytes(weights))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: rows x top_k x hidden f32, rows x top_k weights,
            // rows x hidden bf16 out.
            unsafe {
                launch!(g, g.f.moe_combine, (hidden32.div_ceil(256), rows32), 256;
                f.ptr(ys)?, f.ptr(ws)?, f.ptr(out)?, hidden32, top_k32)
            }?;
            g.sync()?;
            read_vec(f, out, 0, rows * hidden)
        })
    }

    /// silu(gate) * up on `rows` packed [gate; up] rows, as the MoE block launches it.
    pub fn swiglu_rows(&self, gate_up: &[bf16], rows: usize) -> Result<Vec<bf16>> {
        let pair = size("swiglu_rows", &[2, rows])?;
        if rows == 0 || gate_up.is_empty() || !gate_up.len().is_multiple_of(pair) {
            return format_err("swiglu_rows: length is not rows x 2 x inter");
        }
        let inter = gate_up.len() / rows / 2;
        let (rows32, inter32) = (u32_of(rows, "rows")?, u32_of(inter, "inter")?);
        let mut a = Arena::new();
        let gu = a.alloc("gate_up", (gate_up.len() * 2) as u64, Class::ClientData)?;
        let out = a.alloc("out", (rows * inter * 2) as u64, Class::ClientData)?;
        self.scratch(a, |f| {
        f.write(gu, 0, as_bytes(gate_up))?;
        let g = &self.gpu;
        // SAFETY: slices of `f`, sized above: rows x 2 x inter values in, rows x inter out.
        unsafe {
            launch!(g, g.f.swiglu, (inter32.div_ceil(256), rows32), 256; f.ptr(gu)?, f.ptr(out)?, inter32)
        }?;
        g.sync()?;
        read_vec(f, out, 0, rows * inter)
        })
    }

    /// `value + 1`, computed by the position-advance kernel on one device word.
    pub fn advance(&self, value: u32) -> Result<u32> {
        let mut a = Arena::new();
        let pos = a.alloc("pos", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(pos, 0, &value.to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: one u32 slice of `f`.
            unsafe { launch!(g, g.f.advance, (1, 1), 32; f.ptr(pos)?) }?;
            g.sync()?;
            let v = read_wiped::<u32>(f, pos, 0, 1)?;
            Ok(v[0])
        })
    }

    /// Index of the largest logit; ties go to the lowest index (torch.argmax). The
    /// result is written to device memory, then read back here.
    pub fn argmax(&self, logits: &[f32]) -> Result<u32> {
        if logits.is_empty() {
            return format_err("argmax: empty");
        }
        let vocab32 = u32_of(logits.len(), "vocab")?;
        let mut a = Arena::new();
        let l = a.alloc("logits", (logits.len() * 4) as u64, Class::ClientData)?;
        let out = a.alloc("out", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(l, 0, as_bytes(logits))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: one row of logits.len() f32, one u32 out.
            unsafe { launch!(g, g.f.argmax, (1, 1), 1024; f.ptr(l)?, vocab32, f.ptr(out)?) }?;
            g.sync()?;
            let v = read_wiped::<u32>(f, out, 0, 1)?;
            if v[0] as usize >= logits.len() {
                return Err(Error::Gpu("argmax: no finite maximum (NaN row)".into()));
            }
            Ok(v[0])
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::HostBacking;
    use crate::wipe::{DROPPED, LEFT};

    /// The bytes freed through `Wiped` on this thread, and of those the ones read back not zero
    /// after its zeroing (`wipe::DROPPED`, `wipe::LEFT`).
    fn released() -> (usize, usize) {
        (DROPPED.with(|d| d.get()), LEFT.with(|l| l.get()))
    }

    /// The two reads of one result (`read_both`). When the second fails, the first is zeroed
    /// before it is freed (`released`). When both succeed, the values are handed over as read,
    /// and nothing is zeroed.
    #[test]
    fn read_both_zeroes_the_first_read_when_the_second_fails() {
        let mut a = Arena::new();
        let x = a.alloc("x", 64, Class::ClientData).unwrap();
        let y = a.alloc("y", 16, Class::ClientData).unwrap();
        let mut f = a.freeze(HostBacking::allocate).unwrap();
        f.write(x, 0, &[0x5A; 64]).unwrap();
        f.write(y, 0, &[0x3C; 16]).unwrap();

        let (freed, left) = released();
        // 5 u32 out of a 16-byte slice: the second read is refused.
        assert!(read_both::<f32, u32>(&f, (x, 16), (y, 5)).is_err());
        let (freed_now, left_now) = released();
        assert_eq!(
            freed_now - freed,
            64 + 20,
            "the first read's 64 bytes and the refused read's 20, zeroed before they are freed"
        );
        assert_eq!(left_now, left, "bytes left in a buffer freed");

        let (freed, _) = released();
        let (xs, ys) = read_both::<u32, u8>(&f, (x, 16), (y, 16)).unwrap();
        assert!(xs.iter().all(|&v| v == 0x5A5A_5A5A));
        assert_eq!(ys, [0x3C; 16]);
        assert_eq!(released().0, freed, "a result handed over is not zeroed");
    }
}
