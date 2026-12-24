//! The kernel surface the tests in tests/e1_kernels.rs call: each entry point plans an
//! arena for its inputs and outputs, freezes it (the one allocation), uploads, runs one
//! kernel on GPU 0, reads the result back, and zeroes the client regions of the arena before
//! its memory is freed (`Kernels::scratch`; tests/kernels_scrub.rs).
//! Every size and position a kernel takes as a u32, every launch grid (within the device's
//! limits), every host buffer a caller sizes and every compatibility of a launch with its plan is
//! checked, and refused if it does not fit, before the arena is planned and, but for the plan
//! queries that the checks of P need, before the driver is entered: nothing is allocated and no
//! byte of the caller reaches the device for a call that is refused
//! (tests/e0_sizes.rs reads the entry points so).

use crate::arena::{Arena, Backing, Class, Frozen, Slice};
use crate::config::Yarn;
use crate::error::{format_err, Error, Result};
pub use crate::gpu::SplitPlan;
use crate::gpu::{DeviceBacking, Gpu, Out};
use crate::launch;
use crate::sizes::{self, Grid, Strided, GRID_Y};
use crate::wipe::{Plain, Wipe, Wiped};
use half::bf16;

pub use x0ne_core_kernels::{
    BLIND_SPARE, GO_MAX_CTX, HEAD_DIM, MOE_MAX_EXPERTS, MOE_NO_EXPERT, SESSION_NO_LANE,
    SESSION_NO_PAGE, SESSION_PAGE, SPLIT_BLOCK, SPLIT_STATE, SPLIT_TILE,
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

    /// `check`, and a row of [q; k; v] (q_dim + 2 kv_dim values) fits a u32 too: the K/V write
    /// kernels read k at `q_dim + kv_head x head_dim` and v past it in u32, so a q_dim and a
    /// kv_dim that each fit can still wrap there. The entry points of those kernels call this.
    pub fn check_packed(&self) -> Result<()> {
        self.check()?;
        let row = self
            .kv_heads
            .checked_mul(2)
            .and_then(|kv2| kv2.checked_add(self.q_heads))
            .and_then(|heads| heads.checked_mul(self.head_dim))
            .filter(|&w| u32::try_from(w).is_ok());
        if row.is_none() {
            return format_err(format!(
                "{} q heads and {} kv heads of {} values: a row of [q; k; v] exceeds the u32 the kernels take",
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
        (false, SplitMerge::LastBlock) => return Err(Error::Gpu(LAST_BLOCK.into())),
    }
    // SAFETY: the states written above, merged into `out`; sizes by the caller's contract.
    unsafe { launch!(g, g.f.attention_merge, (qh, 1), SPLIT_BLOCK; state, out, pos, max_ctx, p) }
}

/// The refusal of a last-block merge on a plan whose kernel is not grouped.
pub(crate) const LAST_BLOCK: &str = "the last-block merge needs a grouped split-K kernel";

/// The arguments of `launch_split` for the entry points of `Kernels`, built by `split_args` before
/// anything is allocated: the plan at its P, the merge, the sizes the kernels take
/// as u32. What the shapes check before the plan holds for these: a P the caller sets is 1 to
/// 65 535 (`shapes::override_p`), a last-block merge has a grouped kernel (`shapes::last_block`);
/// the plan's own blocks along x are heads (at most 2^25, `Heads::check`) and its P one wave of
/// the GPU. The engines launch `launch_split` on their own checked configs.
#[derive(Clone, Copy)]
pub(crate) struct SplitArgs {
    plan: SplitPlan,
    merge: SplitMerge,
    qh: u32,
    kvh: u32,
    ctx: u32,
}

impl SplitArgs {
    /// P, the plan's slices.
    pub(crate) fn splits(&self) -> u32 {
        self.plan.splits
    }
}

/// The arguments of `launch_split` for `plan` (at its P), `merge`, the heads `h` and a context of
/// `ctx` positions, before anything is allocated. Refused: a size beyond u32.
pub(crate) fn split_args(
    plan: SplitPlan,
    merge: SplitMerge,
    h: Heads,
    ctx: usize,
) -> Result<SplitArgs> {
    Ok(SplitArgs {
        plan,
        merge,
        qh: sizes::to_u32("q_heads", h.q_heads)?,
        kvh: sizes::to_u32("kv_heads", h.kv_heads)?,
        ctx: sizes::to_u32("ctx", ctx)?,
    })
}

/// `launch_split` with the arguments `split_args` checked, Qwen3's scale.
///
/// # Safety
///
/// As `launch_split`, for the plan, heads and context of `a`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn launch_split_checked(
    g: &Gpu,
    a: &SplitArgs,
    q: u64,
    k: u64,
    v: u64,
    state: u64,
    counter: u64,
    out: u64,
    pos: u64,
) -> Result<()> {
    // SAFETY: the caller's contract; the plan, merge, heads and context are those `a` checked.
    unsafe {
        launch_split(
            g,
            &a.plan,
            a.merge,
            q,
            k,
            v,
            state,
            counter,
            out,
            pos,
            a.qh,
            a.kvh,
            a.ctx,
            attn_scale(HEAD_DIM),
        )
    }
}

/// The decode launches of `Kernels::attention_decode_batch_timed`, checked at its plan: the blind
/// kernel's for every slot, or the split-K kernel's for one slot at a time.
enum BatchLaunch {
    Blind(DecodeBlindArgs),
    Split(SplitArgs),
}

/// The arguments of `launch_decode_blind`, checked by `decode_blind_args` before anything is
/// allocated: the plan's kernel, grid and P, and every size the kernels take as a u32.
#[derive(Clone, Copy)]
pub(crate) struct DecodeBlindArgs {
    plan: SplitPlan,
    kvh: u32,
    cls: u32,
    stride: u32,
    grid: Grid,
    merge: Grid,
}

/// The checks of `launch_decode_blind` for `slots` slots of a context class of `class` keys,
/// `slot_stride` bf16 apart, at `plan`; all of them before anything is allocated. Refused: a plan
/// of another kernel or another slot count, a class that is not a positive whole number of tiles,
/// a slot stride shorter than K and V of one slot, a size beyond u32, a grid past the device's
/// limits (the plan's, slots x kv heads by P; the merge's, slots x q heads by 1).
pub(crate) fn decode_blind_args(
    g: &Gpu,
    plan: SplitPlan,
    slots: usize,
    class: usize,
    slot_stride: usize,
) -> Result<DecodeBlindArgs> {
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
    let blocks = sizes::widen(plan.grid_x);
    if slots == 0 || blocks == 0 || !blocks.is_multiple_of(slots) {
        return Err(Error::Gpu(format!(
            "blind decode: a plan of {} blocks for {slots} slots",
            plan.grid_x
        )));
    }
    let kvh = blocks / slots;
    let qh = sizes::product(
        "blind decode",
        "q_heads",
        &[("kv_heads", kvh), ("group", sizes::widen(plan.group))],
    )?;
    if class == 0 || !class.is_multiple_of(SPLIT_TILE) {
        return Err(Error::Gpu(format!(
            "blind decode: class {class} is not a whole number of {SPLIT_TILE}-key tiles"
        )));
    }
    let one = sizes::product(
        "blind decode",
        "one slot",
        &[
            ("2", 2),
            ("class", class),
            ("kv_heads", kvh),
            ("HEAD_DIM", HEAD_DIM),
        ],
    )?;
    if slot_stride < one {
        return Err(Error::Gpu(format!(
            "blind decode: slot stride {slot_stride} shorter than one slot's {one}"
        )));
    }
    Ok(DecodeBlindArgs {
        plan,
        kvh: sizes::to_u32("kv_heads", kvh)?,
        cls: sizes::to_u32("class", class)?,
        stride: sizes::to_u32("slot_stride", slot_stride)?,
        grid: sizes::grid(
            "blind decode",
            &[("slots", slots), ("kv_heads", kvh)],
            &[("P", sizes::widen(plan.splits))],
        )?,
        merge: sizes::grid(
            "blind decode",
            &[("slots", slots), ("q_heads", qh)],
            &[("1", 1)],
        )?,
    })
}

/// The blind decode attention of the slots of `a` (`decode_blind_args`), each over the keys of
/// its context class, then its merge: two launches whose grids, loop bounds and loads follow
/// from the plan, the slots and the class only, never from a position or a value. Slot s has
/// its q at `q + 2 * s * q_dim` bytes, its K `[class][kv_dim]` at `kv + 2 * s * slot_stride`
/// bytes and its V the `class` rows after; a layer of a cache holding several is reached by the
/// caller's `kv`. The kv heads and the GQA group come from the plan (`Gpu::blind_plan` for these
/// slots), the scale is Qwen3's. A position at or past `class` is read as `class - 1`.
///
/// # Safety
///
/// Device addresses of `g`'s context, allocated until the launches are done on the stream:
/// `q` and `out` hold `slots * q_heads * HEAD_DIM` bf16, `kv` `slots` slots of `slot_stride`
/// bf16 (the last one at least `2 * class * kv_heads * HEAD_DIM`), `state`
/// `split_state_bytes(slots * q_heads, plan.splits)` bytes, `pos` `slots` u32; `a` is
/// `decode_blind_args` of `g`, those slots, that class and that stride.
pub(crate) unsafe fn launch_decode_blind(
    g: &Gpu,
    q: u64,
    kv: u64,
    state: u64,
    out: u64,
    pos: u64,
    a: &DecodeBlindArgs,
) -> Result<()> {
    let (p, scale) = (a.plan.splits, attn_scale(HEAD_DIM));
    // SAFETY: the blind kernel's arguments, sized by the caller's contract; the grid is the plan's
    // (slots x kv heads by P), checked by `decode_blind_args`.
    unsafe {
        launch!(g, a.plan.kernel, a.grid.dims(), SPLIT_BLOCK; q, kv, state, pos, a.kvh, a.cls, a.stride, p, scale)
    }?;
    // SAFETY: the states written above, merged into `out`; sizes by the caller's contract.
    unsafe { launch!(g, g.f.attention_merge_blind, a.merge.dims(), SPLIT_BLOCK; state, out, p) }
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
    let blocks = rows.div_ceil(prefill_block_rows(kind));
    match kind {
        // SAFETY: the scalar kernel's arguments, sized by the caller's contract; grid
        // (q heads, ceil(rows / 8)), one row per warp.
        PrefillAttention::Scalar => unsafe {
            launch!(g, g.f.attention_prefill, (qh, blocks), 256; q, k, v, out, pos, rows, qh, kvh, max_ctx, scale)
        },
        // SAFETY: the same arguments; grid (q heads, ceil(rows / 64)), 4 warps of 16 rows.
        PrefillAttention::Mma => unsafe {
            launch!(g, g.f.attention_prefill_mma, (qh, blocks), 128; q, k, v, out, pos, rows, qh, kvh, max_ctx, scale)
        },
    }
}

/// Query rows per block of a prefill kernel: a row per warp of 8 for the scalar kernel, 64 for
/// the tensor-core kernel.
fn prefill_block_rows(kind: PrefillAttention) -> u32 {
    match kind {
        PrefillAttention::Scalar => 8,
        PrefillAttention::Mma => 64,
    }
}

/// The arguments of `launch_prefill` for the entry points of `Kernels`, checked by
/// `prefill_args` before anything is allocated: the kernel, its rows, the sizes it
/// takes as u32. The engines launch `launch_prefill` on their own checked configs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefillArgs {
    kind: PrefillAttention,
    rows: u32,
    qh: u32,
    kvh: u32,
    max_ctx: u32,
}

/// The checks of `launch_prefill` for `rows` query rows of `h` over a cache of `max_ctx`
/// positions with the kernel `kind`, all before anything is allocated. Refused: a grid (q heads
/// by the rows' blocks) past the device's limits, a size beyond u32.
pub(crate) fn prefill_args(
    what: &str,
    kind: PrefillAttention,
    h: Heads,
    rows: usize,
    max_ctx: usize,
) -> Result<PrefillArgs> {
    let per = sizes::widen(prefill_block_rows(kind));
    let name = match kind {
        PrefillAttention::Scalar => "ceil(rows / 8)",
        PrefillAttention::Mma => "ceil(rows / 64)",
    };
    sizes::grid(
        what,
        &[("q_heads", h.q_heads)],
        &[(name, rows.div_ceil(per))],
    )?;
    Ok(PrefillArgs {
        kind,
        rows: sizes::to_u32("rows", rows)?,
        qh: sizes::to_u32("q_heads", h.q_heads)?,
        kvh: sizes::to_u32("kv_heads", h.kv_heads)?,
        max_ctx: sizes::to_u32("max_ctx", max_ctx)?,
    })
}

/// `launch_prefill` with the arguments `prefill_args` checked, Qwen3's scale.
///
/// # Safety
///
/// As `launch_prefill`, for the kernel, rows, heads and cache of `a`.
pub(crate) unsafe fn launch_prefill_checked(
    g: &Gpu,
    a: &PrefillArgs,
    q: u64,
    k: u64,
    v: u64,
    out: u64,
    pos: u64,
) -> Result<()> {
    // SAFETY: the caller's contract; the kernel, rows, heads and cache are those `a` checked.
    unsafe {
        launch_prefill(
            g,
            a.kind,
            q,
            k,
            v,
            out,
            pos,
            a.rows,
            a.qh,
            a.kvh,
            a.max_ctx,
            attn_scale(HEAD_DIM),
        )
    }
}

/// Query rows per block and keys per tile of the tensor-core prefill kernels (`MMA_ROWS`,
/// `MMA_KEYS` of attention.cu).
const MMA_ROWS: usize = 64;
const MMA_KEYS: usize = 64;

/// The arguments of `launch_prefill_blind`, checked by `prefill_blind_args` before anything is
/// allocated: every size the kernel takes as a u32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefillBlindArgs {
    qh: u32,
    kvh: u32,
    cls: u32,
    stride: u32,
    slots: u32,
    grid: Grid,
}

/// The checks of `launch_prefill_blind` for chunks of `chunk` rows of `h` over `slots` slots and
/// the spare, of a context class of `class` keys, `slot_stride` bf16 apart; all of them before
/// anything is allocated. Refused: a chunk that is not a positive whole number of 64-row blocks,
/// a class that is not a positive whole number of 64-key tiles, a slot stride shorter than one
/// slot's K and V, a size beyond u32 (the class plus the chunk included), a grid (q heads by the
/// chunk's 64-row blocks) past the device's limits.
pub(crate) fn prefill_blind_args(
    chunk: usize,
    h: Heads,
    slots: usize,
    class: usize,
    slot_stride: usize,
) -> Result<PrefillBlindArgs> {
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
    let one = sizes::product(
        "blind prefill",
        "one slot",
        &[("2", 2), ("class", class), ("kv_dim", h.kv_dim())],
    )?;
    if slot_stride < one {
        return Err(Error::Gpu(format!(
            "blind prefill: slot stride {slot_stride} shorter than one slot's {one}"
        )));
    }
    let args = PrefillBlindArgs {
        qh: sizes::to_u32("q_heads", h.q_heads)?,
        kvh: sizes::to_u32("kv_heads", h.kv_heads)?,
        cls: sizes::to_u32("class", class)?,
        stride: sizes::to_u32("slot_stride", slot_stride)?,
        slots: sizes::to_u32("slots", slots)?,
        grid: sizes::grid(
            "blind prefill",
            &[("q_heads", h.q_heads)],
            &[("chunk / 64", chunk / MMA_ROWS)],
        )?,
    };
    // The kernel adds the offset (at most the class) and a row of the chunk.
    sizes::to_u32("class + chunk", class.saturating_add(chunk))?;
    Ok(args)
}

/// The blind prefill attention of one chunk of the batch (`prefill_blind_args`): the chunk's P
/// rows of q at `q`, the chunk's slot, offset and real rows read by the kernel from `desc` (three
/// u32 in the order of `ChunkDesc`; the kernel clamps them into the cache: the slot to `slots`,
/// which names the spare region, the offset to the class, the rows to 1..P), over every 64-key
/// tile of the slot's `class` keys whatever the descriptor: one launch whose grid, loop bounds and
/// loads follow from the chunk, the heads and the class only. Slot s has its K `[class][kv_dim]`
/// at `kv + 2 * s * slot_stride` bytes and its V the `class` rows after; a layer of a cache
/// holding several is reached by the caller's `kv`. A real row gets the bits of today's
/// tensor-core kernel on the chunk's real rows alone (`launch_prefill`, `PrefillAttention::Mma`,
/// at the chunk's offset); the padding rows are computed with the last real row's limit and
/// stored too. The scale is Qwen3's.
///
/// # Safety
///
/// Device addresses of `g`'s context, allocated until the launch is done on the stream: `q`
/// and `out` hold `chunk * q_heads * HEAD_DIM` bf16, `kv` `slots + 1` regions of `slot_stride`
/// bf16 (the last at least `2 * class * kv_heads * HEAD_DIM`), `desc` three u32; `a` is
/// `prefill_blind_args` of that chunk, those heads, slots, class and stride.
pub(crate) unsafe fn launch_prefill_blind(
    g: &Gpu,
    q: u64,
    kv: u64,
    out: u64,
    desc: u64,
    a: &PrefillBlindArgs,
) -> Result<()> {
    // SAFETY: the caller's contract, with the blind kernel.
    unsafe { launch_prefill_blind_with(g, g.f.attention_prefill_blind_mma, q, kv, out, desc, a) }
}

/// `launch_prefill_blind` with `kernel`: the blind kernel, or its twin that writes the f32
/// states (`out` then holds `chunk * q_heads * SPLIT_STATE` f32).
///
/// # Safety
///
/// As `launch_prefill_blind`.
unsafe fn launch_prefill_blind_with(
    g: &Gpu,
    kernel: crate::gpu::Kernel,
    q: u64,
    kv: u64,
    out: u64,
    desc: u64,
    a: &PrefillBlindArgs,
) -> Result<()> {
    // SAFETY: the blind kernel's arguments, sized by the caller's contract; grid (q heads,
    // chunk / 64), 4 warps of 16 rows, checked by `prefill_blind_args`.
    unsafe {
        launch!(g, kernel, a.grid.dims(), 128; q, kv, out, desc, a.qh, a.kvh, a.cls, a.stride, a.slots, attn_scale(HEAD_DIM))
    }
}

/// The arguments of `launch_kv_write_rows`, checked by `kv_rows_args` before anything is
/// allocated: every size the kernel takes as a u32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvRowsArgs {
    qh: u32,
    kvh: u32,
    cls: u32,
    stride: u32,
    slots: u32,
    base: u32,
    grid: Grid,
}

/// The checks of `launch_kv_write_rows` for `rows` rows of `h` into a cache of `slots` slots and
/// the spare, of a context class of `class` positions, `slot_stride` bf16 apart, dummy rows from
/// `spare_base`; all of them before anything is allocated. Refused: a [q; k; v] row past the u32
/// the kernel indexes it with (`Heads::check_packed`, as every K/V write), no row, dummy positions
/// past the class, a slot stride shorter than one slot's K and V, a size beyond u32, a grid (the
/// heads by the rows) past the device's limits.
pub(crate) fn kv_rows_args(
    rows: usize,
    h: Heads,
    slots: usize,
    class: usize,
    slot_stride: usize,
    spare_base: usize,
) -> Result<KvRowsArgs> {
    h.check_packed()
        .map_err(|e| Error::Gpu(format!("K/V write rows: {e}")))?;
    if rows == 0 || spare_base.checked_add(rows).is_none_or(|end| end > class) {
        return Err(Error::Gpu(format!(
            "K/V write rows: {rows} rows of dummy positions from {spare_base} in the spare of a class of {class}"
        )));
    }
    let one = sizes::product(
        "K/V write rows",
        "one slot",
        &[("2", 2), ("class", class), ("kv_dim", h.kv_dim())],
    )?;
    if slot_stride < one {
        return Err(Error::Gpu(format!(
            "K/V write rows: slot stride {slot_stride} shorter than one slot's {one}"
        )));
    }
    Ok(KvRowsArgs {
        qh: sizes::to_u32("q_heads", h.q_heads)?,
        kvh: sizes::to_u32("kv_heads", h.kv_heads)?,
        cls: sizes::to_u32("class", class)?,
        stride: sizes::to_u32("slot_stride", slot_stride)?,
        slots: sizes::to_u32("slots", slots)?,
        base: sizes::to_u32("spare_base", spare_base)?,
        grid: sizes::grid(
            "K/V write rows",
            &[(
                "q_heads + kv_heads",
                sizes::sum(
                    "K/V write rows",
                    "heads",
                    &[("q_heads", h.q_heads), ("kv_heads", h.kv_heads)],
                )?,
            )],
            &[("rows", rows)],
        )?,
    })
}

/// The per-row K/V write of the blind batch: per-head RMSNorm of q and k and RoPE as
/// `Kernels::qk_norm_rope_kv_write`, for the rows of `a` (`kv_rows_args`) of the packed
/// [q; k; v] at `qkv`, row r at its own slot `row_slot[r]` and position `row_pos[r]` (both read
/// by the kernel), its q at `q_out + 2 * r * q_dim` bytes, its K and V in the cache of `slots`
/// slots then the spare region, `slot_stride` bf16 apart, each with its K `[class][kv_dim]` at
/// the layer the caller's `kv` points to and its V the `class` rows after. A row whose slot is not
/// below `slots` (`BLIND_SPARE` among them) or whose position is not below the class is a dummy
/// row: it goes to the spare at position `spare_base + r` (a chunk's rows from 0, a decode step's
/// from P), which its RoPE uses too. One launch whose grid follows from the rows and the heads;
/// every row writes its q, one K and one V row.
///
/// # Safety
///
/// Device addresses of `g`'s context, allocated until the launch is done on the stream: `qkv`
/// holds `rows * (q_dim + 2 * kv_dim)` bf16, `q_norm` and `k_norm` `HEAD_DIM` bf16, `inv_freq`
/// `HEAD_DIM / 2` f32, `q_out` `rows * q_dim` bf16, `kv` `slots + 1` regions of `slot_stride`
/// bf16 (the last at least `2 * class * kv_dim`), `row_slot` and `row_pos` `rows` u32 each; `a`
/// is `kv_rows_args` of those rows, heads, slots, class, stride and spare base.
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
    a: &KvRowsArgs,
    eps: f32,
) -> Result<()> {
    // SAFETY: the kernel's arguments, sized by the caller's contract; grid (heads, rows), checked by
    // `kv_rows_args`.
    unsafe {
        launch!(g, g.f.qk_norm_rope_kv_write_rows, a.grid.dims(), 64;
            qkv, q_norm, k_norm, inv_freq, q_out, kv, row_slot, row_pos, a.qh, a.kvh, a.cls, a.stride, a.slots, a.base, eps)
    }
}

/// Query rows of one prefill attention launch at a position: (pos0, rows).
pub type PrefillChunk = (usize, usize);

/// The chunks of a whole prefill of `ctx` tokens, as the engine runs it: `chunk` rows each, the
/// last one shorter. Refused, before anything is taken, when their count does not fit the host
/// (2^59 chunks of one token panicked on the vector's capacity).
pub fn prefill_chunks(ctx: usize, chunk: usize) -> Result<Vec<PrefillChunk>> {
    let step = chunk.max(1);
    let mut v = sizes::host_vec("prefill_chunks", "ceil(ctx / chunk)", ctx.div_ceil(step))?;
    v.extend((0..ctx).step_by(step).map(|p| (p, chunk.min(ctx - p))));
    Ok(v)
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
/// what a caller holds while it can still fail. A read that fails leaves no copy behind. A read
/// whose bytes do not fit, or end past the slice, is refused before the buffer is taken
/// (it was taken first, and 2^61 values panicked on its capacity).
pub fn read_wiped<T: Pod + Plain>(
    a: &Arena<Frozen<impl Backing>>,
    s: Slice,
    at: u64,
    n: usize,
) -> Result<Wiped<T>> {
    let len = sizes::bytes("read", "n", &[("n", n)], std::mem::size_of::<T>())?;
    sizes::within(at, len, s.len())?;
    let mut v = sizes::host_vec::<T>("read", "n", n)?;
    v.resize(n, T::default());
    let mut v = Wiped::new(v);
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

/// Rows of `width` values of `out`, each read at its index, row r from byte `at.at(r)`. A read
/// that fails zeroes the rows already on the host.
fn read_rows(
    a: &Arena<Frozen<DeviceBacking>>,
    out: Slice,
    rows: &[usize],
    at: Strided,
    width: usize,
) -> Result<Vec<Vec<bf16>>> {
    let mut got = sizes::host_vec::<Wiped<bf16>>("read_rows", "rows", rows.len())?;
    let mut all = sizes::host_vec::<Vec<bf16>>("read_rows", "rows", rows.len())?;
    for &r in rows {
        got.push(read_wiped::<bf16>(a, out, at.at(r)?, width)?);
    }
    all.extend(got.into_iter().map(Wiped::into_vec));
    Ok(all)
}

impl Wipe for QkvOut {
    fn wipe(&mut self) {
        self.q.wipe();
        self.k_row.wipe();
        self.v_row.wipe();
    }
}

/// 1 / theta^(2i / d) in f32, the formula of transformers and of the oracle. Refused, before
/// anything is taken, when the `head_dim / 2` values do not fit the host (2^61
/// values panicked on the vector's capacity).
pub fn inv_freq(head_dim: usize, theta: f32) -> Result<Vec<f32>> {
    let half = head_dim / 2;
    let mut v = sizes::host_vec("inv_freq", "head_dim / 2", half)?;
    v.extend((0..half).map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32)));
    Ok(v)
}

/// YaRN's inverse frequencies in f32, the formula of transformers 5 (`_compute_yarn_parameters`
/// with `truncate` true) and of the oracle, each operation rounded as torch rounds it:
/// pos_freqs = theta^(2i/d), extra = 1 / pos_freqs, inter = 1 / (factor * pos_freqs),
/// ramp = clamp((i - low) / (high - low), 0, 1), e = 1 - ramp, inter * (1 - e) + extra * e.
/// (low, high) is transformers' correction range, computed in f64 from `theta` as the config
/// writes it (Python floats there), floored and ceiled; the powers take `theta` rounded to f32.
/// Refused, before anything is taken, when the `head_dim / 2` values do not fit the host, as
/// `inv_freq` is.
pub fn yarn_inv_freq(head_dim: usize, theta: f64, y: &Yarn) -> Result<Vec<f32>> {
    let half = head_dim / 2;
    let mut v = sizes::host_vec("yarn_inv_freq", "head_dim / 2", half)?;
    let dim = head_dim as f64;
    let at = |rot: f64| {
        dim * (y.original_max_position_embeddings as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()
            / (2.0 * theta.ln())
    };
    let low = at(y.beta_fast).floor().max(0.0);
    let high = at(y.beta_slow).ceil().min(dim - 1.0);
    // transformers' linear_ramp_factor: `if min == max: max += 0.001`.
    let high = if low == high { high + 0.001 } else { high };
    let span = (high - low) as f32;
    let factor = y.factor as f32;
    let base = theta as f32;
    v.extend((0..half).map(|i| {
        let pos_freq = base.powf((2 * i) as f32 / head_dim as f32);
        let extra = 1.0 / pos_freq;
        let inter = 1.0 / (factor * pos_freq);
        let ramp = ((i as f32 - low as f32) / span).clamp(0.0, 1.0);
        let e = 1.0 - ramp;
        inter * (1.0 - e) + extra * e
    }));
    Ok(v)
}

/// Llama 4's query scale as the table the RoPE kernel of Ministral 3 reads: entry j is the
/// scale of the positions j * original .. (j + 1) * original, 1 + beta * ln(1 + j) in f32, one
/// entry per block that holds a position below `max_ctx`. transformers 5 and the oracle take
/// the block of a position as floor(position / original) in f32, the kernel as an integer
/// quotient: a table is refused when the two differ at the first or the last position of a
/// block (the f32 quotient does not decrease in between), so every position below `max_ctx`
/// reads the scale the oracle computes for it. Refused too: no position, `original` 0, and,
/// before anything is taken, a table that does not fit the host (`sizes::host_vec`).
pub fn query_scales(beta: f64, original: usize, max_ctx: usize) -> Result<Vec<f32>> {
    // No block for no position or for blocks of none: refused once the count is checked.
    let blocks = match (original, max_ctx) {
        (0, _) | (_, 0) => 0,
        _ => (max_ctx - 1) / original + 1,
    };
    let mut table = sizes::host_vec("query_scales", "blocks", blocks)?;
    if blocks == 0 {
        return format_err(format!(
            "query scale: blocks of {original} positions for {max_ctx} positions"
        ));
    }
    let f32_block = |pos: usize| (pos as f32 / original as f32).floor();
    for j in 0..blocks {
        let first = j * original;
        let last = (first.saturating_add(original) - 1).min(max_ctx - 1);
        if f32_block(first) != j as f32 || f32_block(last) != j as f32 {
            return format_err(format!(
                "query scale: positions {first} to {last} are not block {j} of {original} in f32"
            ));
        }
        table.push(1.0 + beta as f32 * (1.0 + j as f32).ln());
    }
    Ok(table)
}

/// Softmax scale of Qwen3 attention, head_dim^-1/2.
pub fn attn_scale(head_dim: usize) -> f32 {
    (1.0 / (head_dim as f64).sqrt()) as f32
}

/// cuBLAS workspace given to every handle (cuBLAS documents 32 MiB for Hopper and later).
pub const CUBLAS_WORKSPACE: u64 = 32 << 20;

/// A lane's capacity, `table_stride` pages of `SESSION_PAGE` positions, fits the u32 in which the
/// kernels count positions: the check of the session entry points, before any allocation or
/// launch. Taken modulo 2^32, the capacity of a longer row of the table is a shorter context (none
/// at all for 2^32 / `SESSION_PAGE` words) and the rows' outputs are wrong with no error. The
/// error names `table_stride`.
fn check_capacity(what: &str, table_stride: usize) -> Result<()> {
    let capacity = [
        ("table_stride", table_stride),
        ("SESSION_PAGE", SESSION_PAGE),
    ];
    if sizes::product_u32(what, "lane capacity", &capacity).is_err() {
        return format_err(format!(
            "{what}: table_stride {table_stride}: a lane of {table_stride} pages of {SESSION_PAGE} positions exceeds u32"
        ));
    }
    Ok(())
}

/// Every page word of `table` is `SESSION_NO_PAGE` or below `npages`: the check of the session
/// entry points, before any allocation or launch. The error names the count, not the word.
fn check_pages(what: &str, table: &[u32], npages: usize) -> Result<()> {
    if table
        .iter()
        .any(|&p| p != SESSION_NO_PAGE && sizes::widen(p) >= npages)
    {
        return format_err(format!(
            "{what}: a page word of the table is not a page of the pool of {npages} pages"
        ));
    }
    Ok(())
}

/// Every row of a request (its lane below `lanes`; `SESSION_NO_LANE` and any lane past them are
/// no request) has its position below its lane's capacity, `table_stride` x `SESSION_PAGE`: the
/// check of `session_decode`, before any allocation or launch. The kernel reads a
/// row at or past it as a row at the capacity's last position, so a K/V write its caller missed
/// would go unseen. The error names `row_pos` and the capacity, not a position.
fn check_positions(
    what: &str,
    row_lane: &[u32],
    row_pos: &[u32],
    lanes: usize,
    table_stride: usize,
) -> Result<()> {
    let cap = sizes::product(
        what,
        "lane capacity",
        &[
            ("table_stride", table_stride),
            ("SESSION_PAGE", SESSION_PAGE),
        ],
    )?;
    if row_lane
        .iter()
        .zip(row_pos)
        .any(|(&l, &p)| sizes::widen(l) < lanes && sizes::widen(p) >= cap)
    {
        return format_err(format!(
            "{what}: row_pos: a row of a request is at or past its lane's capacity of {cap} positions"
        ));
    }
    Ok(())
}

/// The chunk of `desc` = {lane, offset, rows, last}, when it is one (a lane below `lanes` and at
/// least one row), holds at most the `rows_cap` rows of q and ends at or before its lane's
/// capacity, `table_stride` x `SESSION_PAGE`: the check of `session_prefill`, before any
/// allocation or launch. The kernel reads a row past the capacity as the
/// capacity's last and computes no row past `rows_cap`, so a K/V write or a row its caller missed
/// would go unseen. The error names `desc` and the size it exceeds, not the descriptor's words.
fn check_chunk(
    what: &str,
    desc: [u32; 4],
    lanes: usize,
    table_stride: usize,
    rows_cap: usize,
) -> Result<()> {
    let [lane, offset, rows, _] = desc.map(sizes::widen);
    if lane >= lanes || rows == 0 {
        return Ok(());
    }
    if rows > rows_cap {
        return format_err(format!(
            "{what}: desc: the chunk holds more rows than the {rows_cap} rows of q"
        ));
    }
    let cap = sizes::product(
        what,
        "lane capacity",
        &[
            ("table_stride", table_stride),
            ("SESSION_PAGE", SESSION_PAGE),
        ],
    )?;
    if offset.checked_add(rows).is_none_or(|end| end > cap) {
        return format_err(format!(
            "{what}: desc: the chunk ends past its lane's capacity of {cap} positions"
        ));
    }
    Ok(())
}

/// Token rows of one SwiGLU launch of the dense MoE block: each launch puts tokens x `experts`
/// blocks along y, at most 256 tokens and at most `GRID_Y` blocks.
pub(crate) fn dense_swiglu_tokens(experts: usize) -> usize {
    256.min(GRID_Y / experts.max(1)).max(1)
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
        let s = shapes::embedding(table.len(), hidden)?;
        let mut a = Arena::new();
        let t = a.alloc("table", s.table_bytes, Class::Weights)?;
        let tok = a.alloc("token", 4, Class::ClientData)?;
        let out = a.alloc("out", s.out_bytes, Class::ClientData)?;
        self.scratch(a, |f| {
        f.write(t, 0, as_bytes(table))?;
        f.write(tok, 0, &token.to_le_bytes())?;
        let g = &self.gpu;
        // SAFETY: slices of `f`, sized above: a [vocab][hidden] table, one token, one row out.
        unsafe {
            launch!(g, g.f.embedding, (1, 1), 128; f.ptr(t)?, f.ptr(tok)?, f.ptr(out)?, s.hidden32, s.vocab32)
        }?;
        g.sync()?;
        read_vec(f, out, 0, s.hidden)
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
        let s = shapes::add_rmsnorm(residual.len(), x.len(), w.len())?;
        let mut a = Arena::new();
        let r = a.alloc("residual", s.f32_bytes, Class::ClientData)?;
        let xs = a.alloc("x", s.bf16_bytes, Class::ClientData)?;
        let ws = a.alloc("w", s.bf16_bytes, Class::Weights)?;
        let out = a.alloc("out", s.bf16_bytes, Class::ClientData)?;
        self.scratch(a, |f| {
        f.write(r, 0, as_bytes(residual))?;
        f.write(xs, 0, as_bytes(x))?;
        f.write(ws, 0, as_bytes(w))?;
        let g = &self.gpu;
        // SAFETY: slices of `f`, sized above for one row of `h` values.
        unsafe {
            launch!(g, g.f.add_rmsnorm, (1, 1), 256; f.ptr(r)?, f.ptr(xs)?, f.ptr(ws)?, f.ptr(out)?, s.h32, eps)
        }?;
        g.sync()?;
        let (res, normed) = (read_wiped(f, r, 0, s.h)?, read_wiped(f, out, 0, s.h)?);
        Ok((res.into_vec(), normed.into_vec()))
        })
    }

    /// The per-row K/V write of the blind batch (`launch_kv_write_rows`) on `rows` rows of the
    /// packed [q; k; v] output, row r at slot `row_slot[r]` and position `row_pos[r]`, into a
    /// cache of `at.slots` slots then the spare, each `[layer][k|v][class][kv_dim]`, at layer
    /// `at.layer`, zeros before the write; a dummy row r (a slot from `at.slots` on, or a
    /// position past the class) at position `at.spare_base + r` of the spare. Returns the
    /// rotated q of every row and the whole cache. Refused, before anything is allocated: no row,
    /// dummy positions past the class, a layer past the layers, inputs of other lengths than the
    /// rows, a cache whose size or bytes overflow, a slot stride (`at.layers` x 2 x class x kv_dim)
    /// past the u32 the kernel takes (it was refused only after the cache was
    /// allocated and zeroed).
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
        let s = shapes::qk_norm_rope_kv_write_rows(
            qkv.len(),
            q_norm.len(),
            k_norm.len(),
            row_slot.len(),
            row_pos.len(),
            heads,
            theta,
            at,
        )?;
        let mut a = Arena::new();
        let x = a.alloc("qkv", s.qkv_bytes, Class::ClientData)?;
        let qn = a.alloc("q_norm", s.norms.norm_bytes, Class::Weights)?;
        let kn = a.alloc("k_norm", s.norms.norm_bytes, Class::Weights)?;
        let inv = a.alloc("inv_freq", s.norms.inv_bytes, Class::Weights)?;
        let q = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let cache = a.alloc("cache", s.cache.bytes, Class::ClientData)?;
        let rs = a.alloc("row_slot", s.words_bytes, Class::ClientData)?;
        let rp = a.alloc("row_pos", s.words_bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            f.write(x, 0, as_bytes(qkv))?;
            f.write(qn, 0, as_bytes(q_norm))?;
            f.write(kn, 0, as_bytes(k_norm))?;
            f.write(inv, 0, as_bytes(&s.inv))?;
            f.write(rs, 0, as_bytes(row_slot))?;
            f.write(rp, 0, as_bytes(row_pos))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: `rows` rows of qkv and q, the norms and the
            // frequencies of these heads, `slots + 1` regions of `stride` bf16 from layer
            // `at.layer` < layers on, `rows` slots and positions; `s.args` is `kv_rows_args` of
            // those rows, heads, slots, class and stride.
            unsafe {
                launch_kv_write_rows(
                    g,
                    f.ptr(x)?,
                    f.ptr(qn)?,
                    f.ptr(kn)?,
                    f.ptr(inv)?,
                    f.ptr(q)?,
                    f.addr(cache, s.layer_at)?,
                    f.ptr(rs)?,
                    f.ptr(rp)?,
                    &s.args,
                    eps,
                )
            }?;
            g.sync()?;
            read_both(f, (q, s.q.n), (cache, s.cache.n))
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
        const SENTINEL: u8 = 0xA5;
        let s =
            shapes::qk_norm_rope_kv_write(qkv.len(), q_norm.len(), k_norm.len(), heads, theta, at)?;
        let mut a = Arena::new();
        let x = a.alloc("qkv", s.qkv_bytes, Class::ClientData)?;
        let qn = a.alloc("q_norm", s.norms.norm_bytes, Class::Weights)?;
        let kn = a.alloc("k_norm", s.norms.norm_bytes, Class::Weights)?;
        let inv = a.alloc("inv_freq", s.norms.inv_bytes, Class::Weights)?;
        let q = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let cache = a.alloc("cache", s.cache.bytes, Class::ClientData)?;
        let pos = a.alloc("pos", 4, Class::ClientData)?;
        self.scratch(a, |f| {
        f.write(x, 0, as_bytes(qkv))?;
        f.write(qn, 0, as_bytes(q_norm))?;
        f.write(kn, 0, as_bytes(k_norm))?;
        f.write(inv, 0, as_bytes(&s.inv))?;
        f.write(cache, 0, &vec![SENTINEL; s.cache.len])?;
        f.write(pos, 0, &s.pos32.to_le_bytes())?;
        let g = &self.gpu;
        // SAFETY: slices of `f`, sized above for these heads; the K and V planes of layer
        // `at.layer` hold `max_ctx` rows and `at.pos < max_ctx`, checked above.
        unsafe {
            launch!(g, g.f.qk_norm_rope_kv_write, s.grid.dims(), 64;
                f.ptr(x)?, f.ptr(qn)?, f.ptr(kn)?, f.ptr(inv)?, f.ptr(q)?, f.addr(cache, s.k_off)?, f.addr(cache, s.v_off)?,
                f.ptr(pos)?, s.qh, s.kvh, s.max_ctx32, eps)
        }?;
        g.sync()?;
        let q_out = read_wiped::<bf16>(f, q, 0, s.q.n)?;
        // The whole cache, k and v rows of the request among the sentinels.
        let mut all = Wiped::<u8>::zeroed(s.cache.len);
        f.read(cache, 0, &mut all)?;
        let row = |r: std::ops::Range<usize>| -> Vec<bf16> {
            all[r]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_bits(u16::from_le_bytes(b)))
                .collect()
        };
        let k_row = row(s.k_row.clone());
        let v_row = row(s.v_row.clone());
        let rest_untouched = all
            .iter()
            .enumerate()
            .all(|(i, &b)| s.k_row.contains(&i) || s.v_row.contains(&i) || b == SENTINEL);
        Ok(QkvOut {
            q: q_out.into_vec(),
            k_row,
            v_row,
            rest_untouched,
        })
        })
    }

    /// Ministral 3's K/V write (`x0ne_rope_kv_write_bf16`): no norm, RoPE of q and k on the
    /// frequencies `inv_freq` with cos and sin times `attention_factor`, q times
    /// `q_scale[min(pos / scale_period, q_scale.len() - 1)]`, then k and v written into the
    /// cache at `at`. `qkv` is one row of the packed [q; k; v] output. Refused, by its shape before
    /// anything is allocated: a packed row past u32 (`Heads::check_packed`), other lengths, an
    /// empty table, a period of 0, a position or a layer out of range, a size past its type.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_kv_write(
        &self,
        qkv: &[bf16],
        heads: Heads,
        inv_freq: &[f32],
        attention_factor: f32,
        q_scale: &[f32],
        scale_period: usize,
        at: CacheAt,
    ) -> Result<QkvOut> {
        const SENTINEL: u8 = 0xA5;
        let s = shapes::rope_kv_write(
            qkv.len(),
            heads,
            inv_freq.len(),
            q_scale.len(),
            scale_period,
            at,
        )?;
        let mut a = Arena::new();
        let x = a.alloc("qkv", s.qkv_bytes, Class::ClientData)?;
        let inv = a.alloc("inv_freq", s.inv_bytes, Class::Weights)?;
        let qs = a.alloc("q_scale", s.scale_bytes, Class::Weights)?;
        let q = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let cache = a.alloc("cache", s.cache.bytes, Class::ClientData)?;
        let pos = a.alloc("pos", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(x, 0, as_bytes(qkv))?;
            f.write(inv, 0, as_bytes(inv_freq))?;
            f.write(qs, 0, as_bytes(q_scale))?;
            f.write(cache, 0, &vec![SENTINEL; s.cache.len])?;
            f.write(pos, 0, &s.pos32.to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized by the shape for these heads; the K and V planes of
            // layer `at.layer` hold `max_ctx` rows and `at.pos < max_ctx`; the table holds
            // `s.scales32` entries, at least one, and the period is not 0: checked by the shape.
            unsafe {
                launch!(g, g.f.rope_kv_write, s.grid.dims(), 64;
                    f.ptr(x)?, f.ptr(inv)?, f.ptr(qs)?, f.ptr(q)?, f.addr(cache, s.k_off)?, f.addr(cache, s.v_off)?,
                    f.ptr(pos)?, s.qh, s.kvh, s.max_ctx32, s.period32, s.scales32, attention_factor)
            }?;
            g.sync()?;
            let q_out = read_wiped::<bf16>(f, q, 0, s.q.n)?;
            // The whole cache, k and v rows of the request among the sentinels.
            let mut all = Wiped::<u8>::zeroed(s.cache.len);
            f.read(cache, 0, &mut all)?;
            let row = |r: std::ops::Range<usize>| -> Vec<bf16> {
                all[r]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| bf16::from_bits(u16::from_le_bytes(b)))
                    .collect()
            };
            let k_row = row(s.k_row.clone());
            let v_row = row(s.v_row.clone());
            let rest_untouched = all
                .iter()
                .enumerate()
                .all(|(i, &b)| s.k_row.contains(&i) || s.v_row.contains(&i) || b == SENTINEL);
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
        let s = shapes::gemm(w.len(), rows, cols, x.len(), n, out)?;
        let mut a = Arena::new();
        let ws = a.alloc("w", s.w_bytes, Class::Weights)?;
        let xs = a.alloc("x", s.x_bytes, Class::ClientData)?;
        let ys = a.alloc("y", s.y.bytes, Class::ClientData)?;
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
            let mut y = Wiped::<u8>::zeroed(s.y.len);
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
        let y = self.gemv(w, rows, cols, x, Out::F32)?;
        // The bytes of the result: zeroed once converted.
        let y = Wiped::new(y);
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
        let y = self.gemv(w, rows, cols, x, Out::Bf16)?;
        // The bytes of the result: zeroed once converted.
        let y = Wiped::new(y);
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
        let y = self.gemm(w, rows, cols, x, n, Out::Bf16)?;
        // The bytes of the result: zeroed once converted.
        let y = Wiped::new(y);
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
        let s = shapes::decode("attention_decode", q.len(), k.len(), v.len(), ctx, h)?;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let ks = a.alloc("k", s.kv.bytes, Class::ClientData)?;
        let vs = a.alloc("v", s.kv.bytes, Class::ClientData)?;
        let out = a.alloc("out", s.q.bytes, Class::ClientData)?;
        let pos = a.alloc("pos", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(ks, 0, as_bytes(&k[..s.kv.n]))?;
            f.write(vs, 0, as_bytes(&v[..s.kv.n]))?;
            f.write(pos, 0, &s.last.to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above for `ctx` positions of these heads; pos = ctx - 1.
            unsafe {
                launch!(g, g.f.attention_decode, s.grid.dims(), 256;
                f.ptr(qs)?, f.ptr(ks)?, f.ptr(vs)?, f.ptr(out)?, f.ptr(pos)?,
                s.qh, s.kvh, s.ctx32, attn_scale(h.head_dim))
            }?;
            g.sync()?;
            read_vec(f, out, 0, s.q.n)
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
        self.attention_decode_split_at(q, k, v, ctx, h, merge, None)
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
        let what = "attention_decode_split";
        let s = shapes::decode_split(
            what,
            q.len(),
            k.len(),
            v.len(),
            ctx,
            h,
            (merge, splits),
            &self.gpu.f.attention_decode_split_group,
        )?;
        let plan = self.split_plan(h)?;
        let (args, state_bytes) = s.at_plan(what, plan, merge, h)?;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let ks = a.alloc("k", s.kv.bytes, Class::ClientData)?;
        let vs = a.alloc("v", s.kv.bytes, Class::ClientData)?;
        let out = a.alloc("out", s.q.bytes, Class::ClientData)?;
        let pos = a.alloc("pos", 4, Class::ClientData)?;
        let state = a.alloc("split_state", state_bytes, Class::ClientData)?;
        let counter = a.alloc("split_counter", s.counter_bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            f.write(qs, 0, as_bytes(q))?;
            f.write(ks, 0, as_bytes(&k[..s.kv.n]))?;
            f.write(vs, 0, as_bytes(&v[..s.kv.n]))?;
            f.write(pos, 0, &s.last.to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above for `ctx` positions of these heads and the plan's
            // P; the counters were zeroed by the scrub; pos = ctx - 1; `args` is `split_args` of
            // that plan, merge, heads and context.
            unsafe {
                launch_split_checked(
                    g,
                    &args,
                    f.ptr(qs)?,
                    f.ptr(ks)?,
                    f.ptr(vs)?,
                    f.ptr(state)?,
                    f.ptr(counter)?,
                    f.ptr(out)?,
                    f.ptr(pos)?,
                )
            }?;
            g.sync()?;
            let counts = read_wiped::<u32>(f, counter, 0, s.kv_heads)?;
            if counts.iter().any(|&c| c != 0) {
                // Without the counts: they are read from the device like the output.
                return Err(Error::Gpu("split-K counters not reset".into()));
            }
            read_vec(f, out, 0, s.q.n)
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
        let s = shapes::decode_timed(
            h,
            (ctx, layers, rounds),
            (kind, merge, splits),
            &self.gpu.f.attention_decode_split_group,
        )?;
        let plan = self.split_plan(h)?;
        let (args, state_bytes) = s.at_plan(plan, merge, h)?;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let kv = a.alloc("kv", s.kv_bytes, Class::ClientData)?;
        let out = a.alloc("out", s.q.bytes, Class::ClientData)?;
        let pos = a.alloc("pos", 4, Class::ClientData)?;
        let state = a.alloc("split_state", state_bytes, Class::ClientData)?;
        let counter = a.alloc("split_counter", s.counter_bytes, Class::ClientData)?;
        self.scratch(a, |f| {
        f.scrub_client_data()?;
        let g = &self.gpu;
        let scale = attn_scale(HEAD_DIM);
        // bf16 0x3C00 = 2^-7, two per word.
        // SAFETY: `qs` holds qd bf16 (qd / 2 words), `kv` 2 * layers planes (plane / 4 words each).
        unsafe {
            g.memset_u32(f.ptr(qs)?, 0x3C00_3C00, s.q_words)?;
            g.memset_u32(f.ptr(kv)?, 0x3C00_3C00, s.kv_words)?;
        }
        f.write(pos, 0, &s.last.to_le_bytes())?;
        let round = || -> Result<()> {
            for l in 0..s.layers {
                let (kc, vc) = (
                    f.addr(kv, s.k_planes.at(l)?)?,
                    f.addr(kv, s.v_planes.at(l)?)?,
                );
                match kind {
                    // SAFETY: slices of `f`, sized above: layer l's K and V planes of `ctx` rows.
                    DecodeAttention::PerHead => unsafe {
                        launch!(g, g.f.attention_decode, s.grid.dims(), 256; f.ptr(qs)?, kc, vc, f.ptr(out)?, f.ptr(pos)?, s.qh, s.kvh, s.ctx32, scale)
                    }?,
                    // SAFETY: as above, with the states for the P of `args` (the plan's or the
                    // override) and the counters zeroed by the scrub; `args` is `split_args` of
                    // that plan, merge, heads and context.
                    DecodeAttention::SplitK => unsafe {
                        launch_split_checked(
                            g,
                            &args,
                            f.ptr(qs)?,
                            kc,
                            vc,
                            f.ptr(state)?,
                            f.ptr(counter)?,
                            f.ptr(out)?,
                            f.ptr(pos)?,
                        )
                    }?,
                }
            }
            Ok(())
        };
        round()?;
        g.sync()?;
        let t0 = std::time::Instant::now();
        for _ in 0..s.rounds {
            round()?;
        }
        g.sync()?;
        let secs = t0.elapsed().as_secs_f64();
        Ok((secs, s.read, args.splits()))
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
        let s = shapes::decode_blind(q.len(), kv.len(), pos.len(), class, h, splits)?;
        let plan = self.blind_plan(h, pos.len())?;
        let (args, state_bytes) = s.at_plan(&self.gpu, plan)?;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let kvs = a.alloc("kv", s.kv_bytes, Class::ClientData)?;
        let out = a.alloc("out", s.q.bytes, Class::ClientData)?;
        let ps = a.alloc("pos", s.pos_bytes, Class::ClientData)?;
        let state = a.alloc("blind_state", state_bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            f.write(qs, 0, as_bytes(q))?;
            f.write(kvs, 0, as_bytes(kv))?;
            f.write(ps, 0, as_bytes(pos))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above for `slots` slots of `stride` bf16 of these heads
            // and the plan's P; `args` is `decode_blind_args` of the blind plan for `slots`.
            unsafe {
                launch_decode_blind(
                    g,
                    f.ptr(qs)?,
                    f.ptr(kvs)?,
                    f.ptr(state)?,
                    f.ptr(out)?,
                    f.ptr(ps)?,
                    &args,
                )
            }?;
            g.sync()?;
            read_vec(f, out, 0, s.q.n)
        })
    }

    /// P of the session batch's decode attention for a geometry (`Gpu::session_plan`).
    pub fn session_plan(&self, h: Heads) -> Result<SplitPlan> {
        h.check()?;
        self.gpu.session_plan(h.q_heads, h.kv_heads)
    }

    /// The session batch's decode attention (`x0ne_session_decode_g*`) of `row_lane.len()` rows
    /// over one layer's pages: `pages` holds the page pool `[page][k|v][SESSION_PAGE][kv_dim]`,
    /// `table` `lanes` rows of `table_stride` page words; row r has its q at `q[r * q_dim..]`, its
    /// lane `row_lane[r]` (`SESSION_NO_LANE`, or any lane past `lanes`: no request, its output left
    /// as it was: zero) and its position `row_pos[r]`; its output at `[r * q_dim..]`. `splits` sets
    /// P (`None`: the plan's). Refused, before anything is allocated or launched: no row, inputs of
    /// other lengths, a `table_stride` whose lane capacity `table_stride * SESSION_PAGE` does not
    /// fit a u32, a table entry that is neither `SESSION_NO_PAGE` nor a page of the pool, a row of
    /// a request whose position is at or past its lane's capacity (a K/V write its caller missed:
    /// an error), P = 0, a group without a session kernel. (The kernel refuses such
    /// an entry too: it reads nothing through it and writes NaN for the row; it counts the capacity
    /// without a 32-bit wrap, and reads a position past it as the capacity's last.)
    #[allow(clippy::too_many_arguments)]
    pub fn session_decode(
        &self,
        q: &[bf16],
        pages: &[bf16],
        table: &[u32],
        lanes: usize,
        table_stride: usize,
        row_lane: &[u32],
        row_pos: &[u32],
        h: Heads,
        splits: Option<u32>,
    ) -> Result<Vec<bf16>> {
        self.session_decode_inner(
            (q, pages, table, lanes, table_stride, row_lane, row_pos),
            h,
            splits,
            true,
        )
    }

    /// `session_decode` without the checks of the table's capacity and entries and of the rows'
    /// positions, so that the kernel's own handling of each can be tested; only with the
    /// `fault-hooks` feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn session_decode_unchecked(
        &self,
        q: &[bf16],
        pages: &[bf16],
        table: &[u32],
        lanes: usize,
        table_stride: usize,
        row_lane: &[u32],
        row_pos: &[u32],
        h: Heads,
        splits: Option<u32>,
    ) -> Result<Vec<bf16>> {
        self.session_decode_inner(
            (q, pages, table, lanes, table_stride, row_lane, row_pos),
            h,
            splits,
            false,
        )
    }

    #[allow(clippy::type_complexity)]
    fn session_decode_inner(
        &self,
        (q, pages, table, lanes, table_stride, row_lane, row_pos): (
            &[bf16],
            &[bf16],
            &[u32],
            usize,
            usize,
            &[u32],
            &[u32],
        ),
        h: Heads,
        splits: Option<u32>,
        check: bool,
    ) -> Result<Vec<bf16>> {
        let s = shapes::session_decode(
            q.len(),
            pages.len(),
            table.len(),
            lanes,
            table_stride,
            row_lane.len(),
            row_pos.len(),
            h,
            splits,
        )?;
        if check {
            check_capacity("session_decode", table_stride)?;
            check_pages("session_decode", table, s.npages)?;
            check_positions("session_decode", row_lane, row_pos, lanes, table_stride)?;
        }
        let plan = self.session_plan(h)?;
        let l = s.at_plan(plan, h)?;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let ks = a.alloc("pages", s.pages_bytes, Class::ClientData)?;
        let ts = a.alloc("table", s.table_bytes, Class::ClientData)?;
        let ls = a.alloc("row_lane", s.words_bytes, Class::ClientData)?;
        let ps = a.alloc("row_pos", s.words_bytes, Class::ClientData)?;
        let out = a.alloc("out", s.q.bytes, Class::ClientData)?;
        let state = a.alloc("session_state", l.states, Class::ClientData)?;
        let counter = a.alloc("session_counter", s.counter_bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            f.write(qs, 0, as_bytes(q))?;
            f.write(ks, 0, as_bytes(pages))?;
            f.write(ts, 0, as_bytes(table))?;
            f.write(ls, 0, as_bytes(row_lane))?;
            f.write(ps, 0, as_bytes(row_pos))?;
            let g = &self.gpu;
            // SAFETY: slices of `f` sized above: `rows` rows of q and output, the pool of whole
            // pages, `lanes` x `table_stride` page words, the states of `rows` rows at the plan's
            // P and their counters (zero); the grid (rows x kv heads by P) checked by the shape.
            unsafe {
                launch!(g, l.kernel, l.grid.dims(), SPLIT_BLOCK;
                    f.ptr(qs)?, f.ptr(ks)?, f.ptr(ts)?, f.ptr(ls)?, f.ptr(ps)?, f.ptr(state)?,
                    f.ptr(counter)?, f.ptr(out)?, s.kvh, s.lanes32, s.ts32, s.ps32, s.np32, l.splits,
                    attn_scale(h.head_dim))
            }?;
            g.sync()?;
            read_vec(f, out, 0, s.q.n)
        })
    }

    /// The session batch's prefill attention (`x0ne_session_prefill_bf16`) of one chunk over one
    /// layer's pages: q of `rows_cap` rows (64 times a whole number), the pool and table as in
    /// `session_decode`, `desc` = {lane, offset, rows, last}; returns `rows_cap` rows of output,
    /// the rows at or past `desc[2]` left as they were (zero). A descriptor with no lane (any lane
    /// past `lanes`) or no row is no chunk: nothing is written. Refused, before anything is
    /// allocated or launched: inputs of other lengths, `rows_cap` not a positive multiple of 64, a
    /// `table_stride` whose lane capacity `table_stride * SESSION_PAGE` does not fit a u32, a
    /// table entry that is neither `SESSION_NO_PAGE` nor a page of the pool (the kernel refuses
    /// it too: it reads nothing through it and writes NaN for the rows of its blocks), a chunk of
    /// more rows than `rows_cap` or one that ends past its lane's capacity (the
    /// kernel counts the capacity without a 32-bit wrap and reads a row past it as the
    /// capacity's last).
    #[allow(clippy::too_many_arguments)]
    pub fn session_prefill(
        &self,
        q: &[bf16],
        pages: &[bf16],
        table: &[u32],
        lanes: usize,
        table_stride: usize,
        desc: [u32; 4],
        rows_cap: usize,
        h: Heads,
    ) -> Result<Vec<bf16>> {
        self.session_prefill_inner(
            (q, pages, table, lanes, table_stride),
            desc,
            rows_cap,
            h,
            true,
        )
    }

    /// `session_prefill` without the checks of the table's capacity and entries and of the
    /// chunk's rows and end, so that the kernel's own handling of each can be tested; only with
    /// the `fault-hooks` feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn session_prefill_unchecked(
        &self,
        q: &[bf16],
        pages: &[bf16],
        table: &[u32],
        lanes: usize,
        table_stride: usize,
        desc: [u32; 4],
        rows_cap: usize,
        h: Heads,
    ) -> Result<Vec<bf16>> {
        self.session_prefill_inner(
            (q, pages, table, lanes, table_stride),
            desc,
            rows_cap,
            h,
            false,
        )
    }

    #[allow(clippy::type_complexity)]
    fn session_prefill_inner(
        &self,
        (q, pages, table, lanes, table_stride): (&[bf16], &[bf16], &[u32], usize, usize),
        desc: [u32; 4],
        rows_cap: usize,
        h: Heads,
        check: bool,
    ) -> Result<Vec<bf16>> {
        let s = shapes::session_prefill(
            q.len(),
            pages.len(),
            table.len(),
            lanes,
            table_stride,
            rows_cap,
            h,
        )?;
        if check {
            check_capacity("session_prefill", table_stride)?;
            check_pages("session_prefill", table, s.npages)?;
            check_chunk("session_prefill", desc, lanes, table_stride, rows_cap)?;
        }
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let ks = a.alloc("pages", s.pages_bytes, Class::ClientData)?;
        let ts = a.alloc("table", s.table_bytes, Class::ClientData)?;
        let ds = a.alloc("desc", 16, Class::ClientData)?;
        let out = a.alloc("out", s.q.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            f.write(qs, 0, as_bytes(q))?;
            f.write(ks, 0, as_bytes(pages))?;
            f.write(ts, 0, as_bytes(table))?;
            f.write(ds, 0, as_bytes(&desc))?;
            let g = &self.gpu;
            // SAFETY: slices of `f` sized above: `rows_cap` rows of q and output, the pool of
            // whole pages, the table, the 4-word descriptor.
            unsafe {
                launch!(g, g.f.session_prefill, s.grid.dims(), 128;
                    f.ptr(qs)?, f.ptr(ks)?, f.ptr(ts)?, f.ptr(ds)?, f.ptr(out)?, s.qh, s.kvh, s.lanes32,
                    s.ts32, s.ps32, s.np32, attn_scale(h.head_dim))
            }?;
            g.sync()?;
            read_vec(f, out, 0, s.q.n)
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
    /// each run's `rounds`, in the order of `runs`. Refused, before anything is allocated: no run,
    /// slot, layer or round, runs of different slot counts, a class that is not a positive whole
    /// number of 128-key tiles, a position at or past the class, sizes that overflow, and for
    /// `Blind` a slot stride (`layers` x 2 x class x kv_dim) past the u32 the kernel takes
    /// (it was refused only after the cache was allocated and filled).
    pub fn attention_decode_batch_timed(
        &self,
        kind: BatchDecode,
        h: Heads,
        class: usize,
        runs: &[&[u32]],
        layers: usize,
        rounds: usize,
    ) -> Result<Vec<f64>> {
        let s = shapes::decode_batch_timed(kind, h, class, runs, (layers, rounds))?;
        // Only the plan of the kernel the batch runs: the split-per-slot decode has no use of a
        // blind plan, which a geometry without a blind kernel does not have.
        let (launch, states) = match kind {
            BatchDecode::Blind => s.blind(&self.gpu, self.blind_plan(h, s.slots)?)?,
            BatchDecode::SplitPerSlot => s.split(self.split_plan(h)?, h)?,
        };
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let kv = a.alloc("kv", s.kv_bytes, Class::ClientData)?;
        let out = a.alloc("out", s.q.bytes, Class::ClientData)?;
        let ps = a.alloc("pos", s.pos_bytes, Class::ClientData)?;
        let state = a.alloc("split_state", states, Class::ClientData)?;
        let counter = a.alloc("split_counter", s.counter_bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            let g = &self.gpu;
            // bf16 0x3C00 = 2^-7, two per word.
            // SAFETY: `qs` holds qn bf16 (qn / 2 words), `kv` kv_bytes / 4 words.
            unsafe {
                g.memset_u32(f.ptr(qs)?, 0x3C00_3C00, s.q_words)?;
                g.memset_u32(f.ptr(kv)?, 0x3C00_3C00, s.kv_words)?;
            }
            let round = |f: &Arena<Frozen<DeviceBacking>>| -> Result<()> {
                for l in 0..s.layers {
                    match &launch {
                        // SAFETY: slices of `f`, sized above: layer l of every slot, `stride`
                        // bf16 apart, the states of the blind plan's P for `slots` slots; `args`
                        // is `decode_blind_args` of that plan, these slots, class and stride.
                        BatchLaunch::Blind(args) => unsafe {
                            launch_decode_blind(
                                g,
                                f.ptr(qs)?,
                                f.addr(kv, s.layer_k.at(l)?)?,
                                f.ptr(state)?,
                                f.ptr(out)?,
                                f.ptr(ps)?,
                                args,
                            )
                        }?,
                        BatchLaunch::Split(args) => {
                            for sl in 0..s.slots {
                                let at = s.slot_kv.at(sl)?;
                                // SAFETY: slices of `f`, sized above: slot sl's q, output and
                                // position, layer l's K and V planes of `class` rows of slot sl,
                                // the states of the split plan's P (the launches of one stream
                                // run in order: the merge of slot sl reads them before slot
                                // sl + 1 writes them); `args` is `split_args` of that plan, the
                                // merge kernel, these heads and the class.
                                unsafe {
                                    launch_split_checked(
                                        g,
                                        args,
                                        f.addr(qs, s.slot_q.at(sl)?)?,
                                        f.addr(kv, s.layer_k.at_from(at, l)?)?,
                                        f.addr(kv, s.layer_v.at_from(at, l)?)?,
                                        f.ptr(state)?,
                                        f.ptr(counter)?,
                                        f.addr(out, s.slot_q.at(sl)?)?,
                                        f.addr(ps, s.slot_pos.at(sl)?)?,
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
                for _ in 0..s.rounds {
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
        let s = shapes::decode_states(q.len(), kv.len(), pos, class, h, splits)?;
        let blind = self.blind_plan(h, 1)?;
        let split = self.split_plan(h)?;
        let (args, split_at) = s.at_plans(&self.gpu, blind, split, h)?;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let kvs = a.alloc("kv", s.kv.bytes, Class::ClientData)?;
        let out = a.alloc("out", s.out_bytes, Class::ClientData)?;
        let ps = a.alloc("pos", 4, Class::ClientData)?;
        let bs = a.alloc("blind_state", s.states.bytes, Class::ClientData)?;
        let ss = a.alloc("split_state", s.states.bytes, Class::ClientData)?;
        let counter = a.alloc("split_counter", s.counter_bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            f.write(qs, 0, as_bytes(q))?;
            f.write(kvs, 0, as_bytes(kv))?;
            f.write(ps, 0, &pos.to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: one slot of `stride` bf16 of these heads, the
            // states of P = `splits` of both kernels, an output of q_dim for each; pos < class;
            // `args` is `decode_blind_args` of the blind plan for one slot.
            unsafe {
                launch_decode_blind(
                    g,
                    f.ptr(qs)?,
                    f.ptr(kvs)?,
                    f.ptr(bs)?,
                    f.ptr(out)?,
                    f.ptr(ps)?,
                    &args,
                )?;
                launch_split_checked(
                    g,
                    &split_at,
                    f.ptr(qs)?,
                    f.ptr(kvs)?,
                    f.addr(kvs, s.v_at)?,
                    f.ptr(ss)?,
                    f.ptr(counter)?,
                    f.addr(out, s.out_at)?,
                    f.ptr(ps)?,
                )?;
            }
            g.sync()?;
            read_both(f, (bs, s.states.n), (ss, s.states.n))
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
        self.prefill_rows("attention_prefill_rows", (q, k, v), t, 0, h, rows)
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
        self.prefill_rows("attention_prefill_at", (q, k, v), t, pos0, h, rows)
    }

    /// `attention_prefill_rows` and `attention_prefill_at`: rows pos0..t of a t-position cache.
    fn prefill_rows(
        &self,
        what: &str,
        (q, k, v): (&[bf16], &[bf16], &[bf16]),
        t: usize,
        pos0: usize,
        h: Heads,
        rows: &[usize],
    ) -> Result<Vec<Vec<bf16>>> {
        let s = shapes::prefill_rows(what, q.len(), k.len(), v.len(), t, pos0, h, rows)?;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let ks = a.alloc("k", s.kv.bytes, Class::ClientData)?;
        let vs = a.alloc("v", s.kv.bytes, Class::ClientData)?;
        let out = a.alloc("out", s.q.bytes, Class::ClientData)?;
        let pos = a.alloc("pos0", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(ks, 0, as_bytes(k))?;
            f.write(vs, 0, as_bytes(v))?;
            f.write(pos, 0, &s.pos32.to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: `m` query and output rows, `t` cache positions.
            unsafe {
                launch!(g, g.f.attention_prefill, s.grid.dims(), 256;
                f.ptr(qs)?, f.ptr(ks)?, f.ptr(vs)?, f.ptr(out)?, f.ptr(pos)?, s.m32,
                s.qh, s.kvh, s.t32, attn_scale(h.head_dim))
            }?;
            g.sync()?;
            read_rows(f, out, rows, s.rows_at, s.qd)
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
        let s = shapes::prefill_chunk(kind, q.len(), k.len(), v.len(), max_ctx, pos0, h)?;
        check_prefill_domain("q", q)?;
        check_prefill_domain("k", &k[..s.seen])?;
        check_prefill_domain("v", &v[..s.seen])?;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let ks = a.alloc("k", s.kv.bytes, Class::ClientData)?;
        let vs = a.alloc("v", s.kv.bytes, Class::ClientData)?;
        let out = a.alloc("out", s.out.bytes, Class::ClientData)?;
        let pos = a.alloc("pos0", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(ks, 0, as_bytes(k))?;
            f.write(vs, 0, as_bytes(v))?;
            let guard = vec![bf16::from_bits(PREFILL_GUARD_BITS); s.guard_n];
            f.write(out, s.guard_at, as_bytes(&guard))?;
            f.write(pos, 0, &s.pos32.to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: `rows` query and output rows, `max_ctx` cache
            // positions of these heads; `s.args` is `prefill_args` of that kernel, those rows,
            // heads and cache.
            unsafe {
                launch_prefill_checked(
                    g,
                    &s.args,
                    f.ptr(qs)?,
                    f.ptr(ks)?,
                    f.ptr(vs)?,
                    f.ptr(out)?,
                    f.ptr(pos)?,
                )
            }?;
            g.sync()?;
            let mut all = read_wiped::<bf16>(f, out, 0, s.out.n)?;
            if let Some(i) = all[s.q.n..]
                .iter()
                .position(|x| x.to_bits() != PREFILL_GUARD_BITS)
            {
                return format_err(format!(
                    "attention_prefill_chunk: a store past the last row ({} rows): guard row {}",
                    s.rows32,
                    i / s.qd
                ));
            }
            all.truncate(s.q.n);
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
        let s = shapes::prefill_timed(kind, h, ctx, chunks, (layers, rounds))?;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let kv = a.alloc("kv", s.kv_bytes, Class::ClientData)?;
        let out = a.alloc("out", s.q.bytes, Class::ClientData)?;
        let pos = a.alloc("pos0", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.scrub_client_data()?;
            let g = &self.gpu;
            // bf16 0x3C00 = 2^-7, two per word.
            // SAFETY: `qs` holds most * qd bf16 (half as many words), `kv` 2 * layers planes
            // (plane / 4 words each).
            unsafe {
                g.memset_u32(f.ptr(qs)?, 0x3C00_3C00, s.q_words)?;
                g.memset_u32(f.ptr(kv)?, 0x3C00_3C00, s.kv_words)?;
            }
            let mut secs = Vec::with_capacity(s.launches.len());
            for (pos0, args) in &s.launches {
                f.write(pos, 0, &pos0.to_le_bytes())?;
                let round = || -> Result<()> {
                    for l in 0..s.layers {
                        let (kc, vc) = (
                            f.addr(kv, s.k_planes.at(l)?)?,
                            f.addr(kv, s.v_planes.at(l)?)?,
                        );
                        // SAFETY: slices of `f`, sized above: the chunk's rows (at most
                        // PREFILL_CHUNK) of q and of the output, layer l's K and V planes of `ctx`
                        // positions; `args` is `prefill_args` of that kernel, those rows, heads
                        // and cache.
                        unsafe {
                            launch_prefill_checked(
                                g,
                                args,
                                f.ptr(qs)?,
                                kc,
                                vc,
                                f.ptr(out)?,
                                f.ptr(pos)?,
                            )
                        }?;
                    }
                    Ok(())
                };
                round()?;
                g.sync()?;
                let t0 = std::time::Instant::now();
                for _ in 0..s.rounds {
                    round()?;
                }
                g.sync()?;
                secs.push(t0.elapsed().as_secs_f64());
            }
            Ok(secs)
        })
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
        let s = shapes::blind_chunk(what, q.len(), kv.len(), desc, slots, class, h)?;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let kvs = a.alloc("kv", s.kv_bytes, Class::ClientData)?;
        let out = a.alloc("out", s.q.bytes, Class::ClientData)?;
        let ds = a.alloc("desc", 12, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(kvs, 0, as_bytes(kv))?;
            f.write(ds, 0, as_bytes(&[desc.slot, desc.offset, desc.rows]))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: P rows of q and of the output, `slots + 1`
            // regions of `stride` bf16 of these heads, the three words of the descriptor;
            // `s.args` is `prefill_blind_args` of that chunk, heads, slots, class and stride.
            unsafe {
                launch_prefill_blind(g, f.ptr(qs)?, f.ptr(kvs)?, f.ptr(out)?, f.ptr(ds)?, &s.args)
            }?;
            g.sync()?;
            read_vec(f, out, 0, s.q.n)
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
        let c = shapes::blind_chunk(what, q.len(), kv.len(), desc, slots, class, h)?;
        let s = shapes::prefill_states(&c, desc, class, h)?;
        let mut a = Arena::new();
        let qs = a.alloc("q", c.q.bytes, Class::ClientData)?;
        let kvs = a.alloc("kv", c.kv_bytes, Class::ClientData)?;
        let ds = a.alloc("desc", 12, Class::ClientData)?;
        let pos = a.alloc("pos0", 4, Class::ClientData)?;
        let bs = a.alloc("blind_state", s.blind.bytes, Class::ClientData)?;
        let ms = a.alloc("mma_state", s.mma.bytes, Class::ClientData)?;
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
            // slot (at most `slots`, a region of the cache), offset + rows <= class; `c.args` is
            // `prefill_blind_args` of that chunk, heads, slots, class and stride.
            unsafe {
                launch_prefill_blind_with(
                    g,
                    g.f.attention_prefill_blind_mma_states,
                    f.ptr(qs)?,
                    f.ptr(kvs)?,
                    f.ptr(bs)?,
                    f.ptr(ds)?,
                    &c.args,
                )?;
                launch!(g, g.f.attention_prefill_mma_states, s.mma_grid.dims(), 128;
                    f.ptr(qs)?, f.addr(kvs, s.k_at)?, f.addr(kvs, s.v_at)?, f.ptr(ms)?, f.ptr(pos)?, desc.rows, s.qh, s.kvh, s.class32,
                    attn_scale(h.head_dim))?;
            }
            g.sync()?;
            read_both(f, (bs, s.blind.n), (ms, s.mma.n))
        })
    }

    /// The prefill attention alone of one chunk of the batch over `layers` layers (as in one
    /// prefill step), for each descriptor of `runs` in turn, all in one arena: a cache of
    /// `slots` slots and the spare, each `[layer][k|v][class][kv_dim]`, holding zeros, as does
    /// q; the run's descriptor written, a warm-up round, then `rounds`
    /// rounds by the wall clock. `Blind`: `launch_prefill_blind` per layer, P = `chunk` rows,
    /// the descriptor read on the GPU. `Mma`: today's tensor-core kernel per layer on the
    /// descriptor's slot, its real rows at its offset (`launch_prefill`). Returns the seconds
    /// of each run's `rounds`, in the order of `runs`. Refused, before anything is allocated: no
    /// run, layer or round, a chunk or a class that is not a whole number of blocks or tiles, a
    /// descriptor outside the cache, sizes that overflow (q of `chunk` rows among them), and for
    /// `Blind` a slot stride (`layers` x 2 x class x kv_dim) past the u32 the kernel takes
    /// (both were found only after the cache was allocated and zeroed, or wrapped).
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
        let s =
            shapes::prefill_batch_timed(kind, h, (class, slots, chunk), runs, (layers, rounds))?;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let kv = a.alloc("kv", s.kv_bytes, Class::ClientData)?;
        let out = a.alloc("out", s.q.bytes, Class::ClientData)?;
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
            for (d, mma) in runs.iter().zip(&s.mma) {
                f.write(ds, 0, as_bytes(&[d.slot, d.offset, d.rows]))?;
                f.write(pos, 0, &d.offset.to_le_bytes())?;
                let round = |f: &Arena<Frozen<DeviceBacking>>| -> Result<()> {
                    for l in 0..s.layers {
                        match (kind, &s.blind) {
                            // SAFETY: slices of `f`, sized above: layer l of every region,
                            // `stride` bf16 apart, P rows of q and of the output; `args` is
                            // `prefill_blind_args` of that chunk, heads, slots, class and stride.
                            (BatchPrefill::Blind, Some(args)) => unsafe {
                                launch_prefill_blind(
                                    g,
                                    f.ptr(qs)?,
                                    f.addr(kv, s.layer_k.at(l)?)?,
                                    f.ptr(out)?,
                                    f.ptr(ds)?,
                                    args,
                                )
                            }?,
                            (BatchPrefill::Blind, None) => {
                                return Err(Error::Gpu("blind prefill: no arguments".into()))
                            }
                            (BatchPrefill::Mma, _) => {
                                let at = s.slot_kv.at(sizes::widen(d.slot))?;
                                // SAFETY: slices of `f`, sized above: the run's real rows
                                // (at most P) of q and of the output, layer l's K and V planes
                                // of `class` positions of the run's slot (a region of the
                                // cache), offset + rows <= class; `mma` is `prefill_args` of the
                                // tensor-core kernel, those rows, heads and class.
                                unsafe {
                                    launch_prefill_checked(
                                        g,
                                        mma,
                                        f.ptr(qs)?,
                                        f.addr(kv, s.layer_k.at_from(at, l)?)?,
                                        f.addr(kv, s.layer_v.at_from(at, l)?)?,
                                        f.ptr(out)?,
                                        f.ptr(pos)?,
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
                for _ in 0..s.rounds {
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
        self.swiglu_of("swiglu", gate_up, 1)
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
        let s = shapes::moe_route(logits.len(), experts, top_k)?;
        let mut a = Arena::new();
        let l = a.alloc("logits", s.logits_bytes, Class::ClientData)?;
        let ids = a.alloc("ids", s.out.bytes, Class::ClientData)?;
        let w = a.alloc("weights", s.out.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(l, 0, as_bytes(logits))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: rows x experts logits, rows x top_k ids and weights;
            // experts <= MOE_MAX_EXPERTS and top_k <= 32 <= the 128 threads (checked above).
            unsafe {
                launch!(g, g.f.moe_route, s.grid.dims(), 128;
                f.ptr(l)?, s.experts32, s.top_k32, f.ptr(ids)?, f.ptr(w)?)
            }?;
            g.sync()?;
            let chosen = read_wiped(f, ids, 0, s.out.n)?;
            let weights = read_wiped(f, w, 0, s.out.n)?;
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
        let s = shapes::moe_gemv(
            w.len(),
            (experts, rows, cols),
            ids.len(),
            x.len(),
            x_group,
            f32_out,
        )?;
        let mut a = Arena::new();
        let ws = a.alloc("w", s.w_bytes, Class::Weights)?;
        let is = a.alloc("ids", s.ids_bytes, Class::ClientData)?;
        let xs = a.alloc("x", s.x_bytes, Class::ClientData)?;
        let ys = a.alloc("y", s.y.bytes, Class::ClientData)?;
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
                launch!(g, k, s.grid.dims(), 256;
                f.ptr(ws)?, f.ptr(is)?, f.ptr(xs)?, f.ptr(ys)?, s.rows32, s.cols32,
                s.experts32, s.group32, s.cols32)
            }?;
            g.sync()?;
            if f32_out {
                read_vec(f, ys, 0, s.y.n)
            } else {
                let y = read_wiped::<bf16>(f, ys, 0, s.y.n)?;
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
        let s = shapes::moe_combine(y.len(), weights.len(), hidden, top_k)?;
        let mut a = Arena::new();
        let ys = a.alloc("y", s.y_bytes, Class::ClientData)?;
        let ws = a.alloc("weights", s.w_bytes, Class::ClientData)?;
        let out = a.alloc("out", s.out.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(ys, 0, as_bytes(y))?;
            f.write(ws, 0, as_bytes(weights))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: rows x top_k x hidden f32, rows x top_k weights,
            // rows x hidden bf16 out.
            unsafe {
                launch!(g, g.f.moe_combine, s.grid.dims(), 256;
                f.ptr(ys)?, f.ptr(ws)?, f.ptr(out)?, s.hidden32, s.top_k32)
            }?;
            g.sync()?;
            read_vec(f, out, 0, s.out.n)
        })
    }

    /// GM1 combination of the dense path, where every expert has run on every row:
    /// `out[r] = bf16(sum_s weights[r][s] y[r][ids[r][s]])` for y `[rows][experts][hidden]` f32,
    /// ids and weights `[rows][top_k]`. Each slot takes its expert's value by selection, so an
    /// unchosen expert's value, finite or not, does not reach the output; a slot that names no
    /// expert (`MOE_NO_EXPERT`, or an index past the last) makes its row NaN. The bits of
    /// `moe_combine` on the chosen rows.
    pub fn moe_combine_dense(
        &self,
        y: &[f32],
        ids: &[u32],
        weights: &[f32],
        hidden: usize,
        experts: usize,
        top_k: usize,
    ) -> Result<Vec<bf16>> {
        let s =
            shapes::moe_combine_dense(y.len(), ids.len(), weights.len(), hidden, experts, top_k)?;
        let mut a = Arena::new();
        let ys = a.alloc("y", s.y_bytes, Class::ClientData)?;
        let is = a.alloc("ids", s.ids_bytes, Class::ClientData)?;
        let ws = a.alloc("weights", s.w_bytes, Class::ClientData)?;
        let out = a.alloc("out", s.out.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(ys, 0, as_bytes(y))?;
            f.write(is, 0, as_bytes(ids))?;
            f.write(ws, 0, as_bytes(weights))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: rows x experts x hidden f32, rows x top_k ids
            // and weights, rows x hidden bf16 out; top_k <= 32 and rows <= GRID_Y (checked above).
            unsafe {
                launch!(g, g.f.moe_combine_dense, s.grid.dims(), 256;
                f.ptr(ys)?, f.ptr(is)?, f.ptr(ws)?, f.ptr(out)?, s.hidden32, s.experts32, s.top_k32)
            }?;
            g.sync()?;
            read_vec(f, out, 0, s.out.n)
        })
    }

    /// The dense feed-forward of an MoE layer on `rows` rows of `x` (`[rows][hidden]` bf16), after
    /// the routing: every expert runs on every row and the routing's choice (ids and weights
    /// `[rows][top_k]`, as `moe_route` gives them) is kept by selection in the combination
    /// (`moe_combine_dense`). gate_up_w `[experts][2 inter][hidden]` (an expert's gate rows, then
    /// its up rows) is one GEMM of `experts x 2 inter` rows; SwiGLU runs in launches of at most
    /// 256 rows of tokens, so that a launch stays within the grid's blocks along y; down_w
    /// `[experts][hidden][inter]` is one batched GEMM of `experts` batches, f32 out. No address,
    /// no size and no launch count depends on the routing: they depend on `rows`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_ffn_dense(
        &self,
        gate_up_w: &[bf16],
        down_w: &[bf16],
        x: &[bf16],
        ids: &[u32],
        weights: &[f32],
        rows: usize,
        hidden: usize,
        experts: usize,
        inter: usize,
        top_k: usize,
    ) -> Result<Vec<bf16>> {
        let s = shapes::moe_ffn_dense(
            gate_up_w.len(),
            down_w.len(),
            x.len(),
            ids.len(),
            weights.len(),
            rows,
            hidden,
            experts,
            inter,
            top_k,
        )?;
        let mut a = Arena::new();
        let gw = a.alloc("gate_up_w", s.gw_bytes, Class::Weights)?;
        let dw = a.alloc("down_w", s.dw_bytes, Class::Weights)?;
        let xs = a.alloc("x", s.x_bytes, Class::ClientData)?;
        let is = a.alloc("ids", s.words_bytes, Class::ClientData)?;
        let ws = a.alloc("weights", s.words_bytes, Class::ClientData)?;
        let gu = a.alloc("gate_up", s.gu_bytes, Class::ClientData)?;
        let act = a.alloc("act", s.act_bytes, Class::ClientData)?;
        let ys = a.alloc("y", s.y_bytes, Class::ClientData)?;
        let out = a.alloc("out", s.out.bytes, Class::ClientData)?;
        let work = a.alloc("cublas_workspace", CUBLAS_WORKSPACE, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(gw, 0, as_bytes(gate_up_w))?;
            f.write(dw, 0, as_bytes(down_w))?;
            f.write(xs, 0, as_bytes(x))?;
            f.write(is, 0, as_bytes(ids))?;
            f.write(ws, 0, as_bytes(weights))?;
            let g = &self.gpu;
            // SAFETY: `work` is a CUBLAS_WORKSPACE-byte slice of `f`, which outlives the GEMMs
            // (synchronized before return). Slices of `f`, sized above: [gate; up] W of gu_rows x
            // hidden, x of rows x hidden, gate_up of rows x gu_rows; SwiGLU from token t0, n pairs
            // of 2 inter values in, n x inter out, t0 + n / experts <= rows; down batch e: W at
            // e x hidden x inter, its inputs at e x inter + t x act_ld of act, its outputs at
            // e x hidden + t x y_ld of y, disjoint; rows x experts x hidden f32 into the
            // combination, rows x top_k ids and weights, top_k <= 32, rows <= GRID_Y.
            unsafe {
                g.set_cublas_workspace(f.ptr(work)?, CUBLAS_WORKSPACE)?;
                g.gemm(
                    f.ptr(gw)?,
                    s.gu_rows,
                    hidden,
                    f.ptr(xs)?,
                    rows,
                    f.ptr(gu)?,
                    Out::Bf16,
                )?;
                for &(src, dst, grid) in &s.launches {
                    let (src, dst) = (f.addr(gu, src)?, f.addr(act, dst)?);
                    launch!(g, g.f.swiglu, grid.dims(), 256; src, dst, s.inter32)?;
                }
                g.gemm_strided_batched(
                    f.ptr(dw)?,
                    hidden,
                    inter,
                    s.w_stride,
                    f.ptr(act)?,
                    s.act_ld,
                    inter,
                    rows,
                    f.ptr(ys)?,
                    s.y_ld,
                    hidden,
                    experts,
                    Out::F32,
                )?;
                launch!(g, g.f.moe_combine_dense, s.combine_grid.dims(), 256;
                f.ptr(ys)?, f.ptr(is)?, f.ptr(ws)?, f.ptr(out)?, s.hidden32, s.experts32, s.top_k32)?;
            }
            g.sync()?;
            read_vec(f, out, 0, s.out.n)
        })
    }

    /// silu(gate) * up on `rows` packed [gate; up] rows, as the MoE block launches it.
    pub fn swiglu_rows(&self, gate_up: &[bf16], rows: usize) -> Result<Vec<bf16>> {
        self.swiglu_of("swiglu_rows", gate_up, rows)
    }

    /// `swiglu` and `swiglu_rows`: one block row per row of tokens.
    fn swiglu_of(&self, what: &str, gate_up: &[bf16], rows: usize) -> Result<Vec<bf16>> {
        let s = shapes::swiglu(what, gate_up.len(), rows)?;
        let mut a = Arena::new();
        let gu = a.alloc("gate_up", s.in_bytes, Class::ClientData)?;
        let out = a.alloc("out", s.out.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(gu, 0, as_bytes(gate_up))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: rows x 2 x inter values in, rows x inter out.
            unsafe {
                launch!(g, g.f.swiglu, s.grid.dims(), 256; f.ptr(gu)?, f.ptr(out)?, s.inter32)
            }?;
            g.sync()?;
            read_vec(f, out, 0, s.out.n)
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
        let s = shapes::argmax(logits.len())?;
        let mut a = Arena::new();
        let l = a.alloc("logits", s.logits_bytes, Class::ClientData)?;
        let out = a.alloc("out", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(l, 0, as_bytes(logits))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: one row of logits.len() f32, one u32 out.
            unsafe { launch!(g, g.f.argmax, (1, 1), 1024; f.ptr(l)?, s.vocab32, f.ptr(out)?) }?;
            g.sync()?;
            let v = read_wiped::<u32>(f, out, 0, 1)?;
            if sizes::widen(v[0]) >= logits.len() {
                return Err(Error::Gpu("argmax: no finite maximum (NaN row)".into()));
            }
            Ok(v[0])
        })
    }
}

/// The shapes of the entry points of `Kernels`, each from the lengths of
/// the inputs and the caller's sizes, by the checked functions of `crate::sizes`: every check of
/// the call (heads, lengths, positions, the caller's P, the merge against the kernels of its
/// geometry), every product of sizes, every count of values in bytes, every u32 a kernel takes and
/// every i32 cuBLAS takes, every launch grid within the device's limits, every byte offset into
/// the arena, before anything is allocated, cleared, copied, launched or asked of the driver. An
/// entry point calls its shape first and takes from it every size it uses after; what needs the
/// plan's P (its states, the grids along P) is a method of the shape, called with the plan and
/// before the arena (tests/e0_sizes.rs reads them so). The shapes need no GPU: their unit tests
/// give them sizes that overflow.
/// GO1: the gpt-oss kernels (cuda/gpt_oss.cu) as single calls, for tests/go1_kernels.rs.
impl Kernels {
    /// GO1 K4: MXFP4 blocks (16 bytes, low nibble first) and their E8M0 scales to bf16.
    pub fn mxfp4_dequant(&self, blocks: &[u8], scales: &[u8]) -> Result<Vec<bf16>> {
        let s = shapes::go_mxfp4_dequant(blocks.len(), scales.len())?;
        let mut a = Arena::new();
        let bs = a.alloc("blocks", s.w.blocks_bytes, Class::Weights)?;
        let ss = a.alloc("scales", s.w.scales_bytes, Class::Weights)?;
        let os = a.alloc("out", s.out.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(bs, 0, blocks)?;
            f.write(ss, 0, scales)?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: n x 16 bytes, n scales, n x 32 outputs.
            unsafe {
                launch!(g, g.f.mxfp4_dequant, s.grid.dims(), 256;
                f.ptr(bs)?, f.ptr(ss)?, f.ptr(os)?, s.blocks32)
            }?;
            g.sync()?;
            read_vec(f, os, 0, s.out.n)
        })
    }

    /// GO1 K5: y = W x + b for the expert of each slot, W MXFP4 `[experts][rows][cols]` (blocks
    /// `[experts][rows][cols / 32][16]`, scales `[experts][rows][cols / 32]`), bias
    /// `[experts][rows]`, x in groups of `x_group` slots; y f32 when `f32_out`, else bf16 returned
    /// as f32. An id >= experts gives NaN.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gemv_mxfp4(
        &self,
        blocks: &[u8],
        scales: &[u8],
        bias: &[bf16],
        dims: (usize, usize, usize),
        ids: &[u32],
        x: &[bf16],
        x_group: usize,
        f32_out: bool,
    ) -> Result<Vec<f32>> {
        let s = shapes::go_moe_gemv_mxfp4(
            dims,
            (blocks.len(), scales.len(), bias.len()),
            ids.len(),
            x.len(),
            x_group,
            f32_out,
        )?;
        let mut a = Arena::new();
        let bs = a.alloc("blocks", s.w.blocks_bytes, Class::Weights)?;
        let ss = a.alloc("scales", s.w.scales_bytes, Class::Weights)?;
        let bi = a.alloc("bias", s.bias_bytes, Class::Weights)?;
        let is = a.alloc("ids", s.ids_bytes, Class::ClientData)?;
        let xs = a.alloc("x", s.x_bytes, Class::ClientData)?;
        let ys = a.alloc("y", s.y.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(bs, 0, blocks)?;
            f.write(ss, 0, scales)?;
            f.write(bi, 0, as_bytes(bias))?;
            f.write(is, 0, as_bytes(ids))?;
            f.write(xs, 0, as_bytes(x))?;
            let g = &self.gpu;
            let k = if f32_out {
                g.f.moe_gemv_mxfp4_f32
            } else {
                g.f.moe_gemv_mxfp4_bf16
            };
            // SAFETY: slices of `f`, sized above; 256-byte aligned slices and cols % 32 == 0, so
            // the 16-byte loads of blocks and x are aligned; x_stride = cols. An id >= experts
            // makes the kernel write NaN, not read.
            unsafe {
                launch!(g, k, s.grid.dims(), 256;
                f.ptr(bs)?, f.ptr(ss)?, f.ptr(bi)?, f.ptr(is)?, f.ptr(xs)?, f.ptr(ys)?,
                s.rows32, s.cols32, s.experts32, s.group32, s.cols32)
            }?;
            g.sync()?;
            if f32_out {
                read_vec(f, ys, 0, s.y.n)
            } else {
                let y = read_wiped::<bf16>(f, ys, 0, s.y.n)?;
                Ok(y.iter().map(|v| v.to_f32()).collect())
            }
        })
    }

    /// GO1 K5, prefill: x `[n][cols]` through expert `expert`, y `[n][rows]` f32, equal to
    /// `moe_gemv_mxfp4` in f32 bit for bit.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mxfp4(
        &self,
        blocks: &[u8],
        scales: &[u8],
        bias: &[bf16],
        dims: (usize, usize, usize),
        expert: u32,
        x: &[bf16],
        n: usize,
    ) -> Result<Vec<f32>> {
        let s = shapes::go_gemm_mxfp4(dims, (blocks.len(), scales.len(), bias.len()), n, x.len())?;
        let mut a = Arena::new();
        let bs = a.alloc("blocks", s.w.blocks_bytes, Class::Weights)?;
        let ss = a.alloc("scales", s.w.scales_bytes, Class::Weights)?;
        let bi = a.alloc("bias", s.bias_bytes, Class::Weights)?;
        let es = a.alloc("expert", 4, Class::ClientData)?;
        let xs = a.alloc("x", s.x_bytes, Class::ClientData)?;
        let ys = a.alloc("y", s.y.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(bs, 0, blocks)?;
            f.write(ss, 0, scales)?;
            f.write(bi, 0, as_bytes(bias))?;
            f.write(es, 0, &expert.to_le_bytes())?;
            f.write(xs, 0, as_bytes(x))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above; cols % 32 == 0, 256-byte aligned slices. An
            // expert >= experts makes the kernel write NaN, not read.
            unsafe {
                launch!(g, g.f.gemm_mxfp4, s.grid.dims(), 256;
                f.ptr(bs)?, f.ptr(ss)?, f.ptr(bi)?, f.ptr(es)?, f.ptr(xs)?, f.ptr(ys)?,
                s.n32, s.rows32, s.cols32, s.experts32)
            }?;
            g.sync()?;
            read_vec(f, ys, 0, s.y.n)
        })
    }

    /// The MXFP4 expert products on tensor cores (refs/thresholds.json, kernel_mxfp4_mma): slot
    /// s through expert `ids[s]`, `n` tokens each, x `[slots / x_group][n][cols]`, y
    /// `[slots][n][rows]` f32 with the bias; each token's row the same bits whatever `n` and its
    /// neighbours. With n = 1 it is the decode's call. After the call whose y is returned,
    /// `rounds` more launches on the same buffers are timed: returns y and their seconds.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_mma_mxfp4(
        &self,
        blocks: &[u8],
        scales: &[u8],
        bias: &[bf16],
        dims: (usize, usize, usize),
        ids: &[u32],
        (x, n, x_group): (&[bf16], usize, usize),
        rounds: usize,
    ) -> Result<(Vec<f32>, f64)> {
        let s = shapes::go_moe_mma_mxfp4(
            dims,
            (blocks.len(), scales.len(), bias.len()),
            (ids.len(), n, x.len(), x_group),
            rounds,
        )?;
        let mut a = Arena::new();
        let bs = a.alloc("blocks", s.w.blocks_bytes, Class::Weights)?;
        let ss = a.alloc("scales", s.w.scales_bytes, Class::Weights)?;
        let bi = a.alloc("bias", s.bias_bytes, Class::Weights)?;
        let is = a.alloc("ids", s.ids_bytes, Class::ClientData)?;
        let xs = a.alloc("x", s.x_bytes, Class::ClientData)?;
        let ys = a.alloc("y", s.y.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(bs, 0, blocks)?;
            f.write(ss, 0, scales)?;
            f.write(bi, 0, as_bytes(bias))?;
            f.write(is, 0, as_bytes(ids))?;
            f.write(xs, 0, as_bytes(x))?;
            let g = &self.gpu;
            let launch = || -> Result<()> {
                // SAFETY: slices of `f`, sized above; 256-byte aligned slices and cols % 32 == 0,
                // so the 16-byte loads of blocks and the 4-byte loads of x are aligned. An id >=
                // experts makes the kernel write NaN, not read.
                unsafe {
                    launch!(g, g.f.moe_mma_mxfp4, s.grid.dims(), 256;
                    f.ptr(bs)?, f.ptr(ss)?, f.ptr(bi)?, f.ptr(is)?, f.ptr(xs)?, f.ptr(ys)?,
                    s.rows32, s.cols32, s.experts32, s.group32, s.n32)
                }
            };
            launch()?;
            g.sync()?;
            // Held through the launches below, which can fail.
            let y = read_wiped(f, ys, 0, s.y.n)?;
            let t0 = std::time::Instant::now();
            for _ in 0..s.rounds {
                launch()?;
            }
            g.sync()?;
            Ok((y.into_vec(), t0.elapsed().as_secs_f64()))
        })
    }

    /// The seconds of `rounds` launches of `moe_gemv_mxfp4`'s f32 kernel on resident buffers, after
    /// one untimed launch: the CUDA-core decode that `moe_mma_mxfp4` is compared with.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gemv_mxfp4_time(
        &self,
        blocks: &[u8],
        scales: &[u8],
        bias: &[bf16],
        dims: (usize, usize, usize),
        ids: &[u32],
        (x, x_group): (&[bf16], usize),
        rounds: usize,
    ) -> Result<f64> {
        let s = shapes::go_moe_gemv_mxfp4(
            dims,
            (blocks.len(), scales.len(), bias.len()),
            ids.len(),
            x.len(),
            x_group,
            true,
        )?;
        let mut a = Arena::new();
        let bs = a.alloc("blocks", s.w.blocks_bytes, Class::Weights)?;
        let ss = a.alloc("scales", s.w.scales_bytes, Class::Weights)?;
        let bi = a.alloc("bias", s.bias_bytes, Class::Weights)?;
        let is = a.alloc("ids", s.ids_bytes, Class::ClientData)?;
        let xs = a.alloc("x", s.x_bytes, Class::ClientData)?;
        let ys = a.alloc("y", s.y.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(bs, 0, blocks)?;
            f.write(ss, 0, scales)?;
            f.write(bi, 0, as_bytes(bias))?;
            f.write(is, 0, as_bytes(ids))?;
            f.write(xs, 0, as_bytes(x))?;
            let g = &self.gpu;
            let launch = || -> Result<()> {
                // SAFETY: as `moe_gemv_mxfp4`: slices of `f`, sized above, 256-byte aligned,
                // cols % 32 == 0, x_stride = cols.
                unsafe {
                    launch!(g, g.f.moe_gemv_mxfp4_f32, s.grid.dims(), 256;
                    f.ptr(bs)?, f.ptr(ss)?, f.ptr(bi)?, f.ptr(is)?, f.ptr(xs)?, f.ptr(ys)?,
                    s.rows32, s.cols32, s.experts32, s.group32, s.cols32)
                }
            };
            launch()?;
            g.sync()?;
            let t0 = std::time::Instant::now();
            for _ in 0..rounds {
                launch()?;
            }
            g.sync()?;
            Ok(t0.elapsed().as_secs_f64())
        })
    }

    /// The seconds of `rounds` launches of `gemm_mxfp4`'s kernel on resident buffers, after one
    /// untimed launch: the CUDA-core prefill that `moe_mma_mxfp4` is compared with.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mxfp4_time(
        &self,
        blocks: &[u8],
        scales: &[u8],
        bias: &[bf16],
        dims: (usize, usize, usize),
        expert: u32,
        (x, n): (&[bf16], usize),
        rounds: usize,
    ) -> Result<f64> {
        let s = shapes::go_gemm_mxfp4(dims, (blocks.len(), scales.len(), bias.len()), n, x.len())?;
        let mut a = Arena::new();
        let bs = a.alloc("blocks", s.w.blocks_bytes, Class::Weights)?;
        let ss = a.alloc("scales", s.w.scales_bytes, Class::Weights)?;
        let bi = a.alloc("bias", s.bias_bytes, Class::Weights)?;
        let es = a.alloc("expert", 4, Class::ClientData)?;
        let xs = a.alloc("x", s.x_bytes, Class::ClientData)?;
        let ys = a.alloc("y", s.y.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(bs, 0, blocks)?;
            f.write(ss, 0, scales)?;
            f.write(bi, 0, as_bytes(bias))?;
            f.write(es, 0, &expert.to_le_bytes())?;
            f.write(xs, 0, as_bytes(x))?;
            let g = &self.gpu;
            let launch = || -> Result<()> {
                // SAFETY: as `gemm_mxfp4`: slices of `f`, sized above, 256-byte aligned,
                // cols % 32 == 0.
                unsafe {
                    launch!(g, g.f.gemm_mxfp4, s.grid.dims(), 256;
                    f.ptr(bs)?, f.ptr(ss)?, f.ptr(bi)?, f.ptr(es)?, f.ptr(xs)?, f.ptr(ys)?,
                    s.n32, s.rows32, s.cols32, s.experts32)
                }
            };
            launch()?;
            g.sync()?;
            let t0 = std::time::Instant::now();
            for _ in 0..rounds {
                launch()?;
            }
            g.sync()?;
            Ok(t0.elapsed().as_secs_f64())
        })
    }

    /// GO1 K3: the clamped SwiGLU of `rows` rows of interleaved f32 [gate; up].
    pub fn swiglu_clamped(
        &self,
        gate_up: &[f32],
        rows: usize,
        alpha: f32,
        limit: f32,
    ) -> Result<Vec<bf16>> {
        let s = shapes::go_swiglu_clamped(gate_up.len(), rows)?;
        let mut a = Arena::new();
        let gu = a.alloc("gate_up", s.in_bytes, Class::ClientData)?;
        let os = a.alloc("out", s.out.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(gu, 0, as_bytes(gate_up))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: rows x 2 inter f32 in, rows x inter bf16 out.
            unsafe {
                launch!(g, g.f.swiglu_clamped, s.grid.dims(), 256;
                f.ptr(gu)?, f.ptr(os)?, s.inter32, alpha, limit)
            }?;
            g.sync()?;
            read_vec(f, os, 0, s.out.n)
        })
    }

    /// GO1 K2: bf16(y + bias) per row, y f32 `[rows][n]`, the bias added in f32.
    pub fn bias_add_bf16(&self, y: &[f32], bias: &[bf16]) -> Result<Vec<bf16>> {
        let s = shapes::go_bias_add(y.len(), bias.len())?;
        let mut a = Arena::new();
        let ys = a.alloc("y", s.y.bytes, Class::ClientData)?;
        let bs = a.alloc("bias", s.bias_bytes, Class::Weights)?;
        let os = a.alloc("out", s.out.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(ys, 0, as_bytes(y))?;
            f.write(bs, 0, as_bytes(bias))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: rows x n f32 in, rows x n bf16 out, n bias.
            unsafe {
                launch!(g, g.f.bias_add_bf16, s.grid.dims(), 256;
                f.ptr(ys)?, f.ptr(bs)?, f.ptr(os)?, s.n32)
            }?;
            g.sync()?;
            read_vec(f, os, 0, s.out.n)
        })
    }

    /// GO1 K2: y + bias in f32, per row (the router's logits).
    pub fn bias_add_f32(&self, y: &[f32], bias: &[bf16]) -> Result<Vec<f32>> {
        let s = shapes::go_bias_add(y.len(), bias.len())?;
        let mut a = Arena::new();
        let ys = a.alloc("y", s.y.bytes, Class::ClientData)?;
        let bs = a.alloc("bias", s.bias_bytes, Class::Weights)?;
        self.scratch(a, |f| {
            f.write(ys, 0, as_bytes(y))?;
            f.write(bs, 0, as_bytes(bias))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: rows x n f32 in place, n bias.
            unsafe {
                launch!(g, g.f.bias_add_f32, s.grid.dims(), 256; f.ptr(ys)?, f.ptr(bs)?, s.n32)
            }?;
            g.sync()?;
            read_vec(f, ys, 0, s.y.n)
        })
    }

    /// GO1 K1: attention of one query at `pos` with one sink per q head, head_dim 64; window 0
    /// = every key, else the last `window` keys, the query's own included. K and V
    /// `[max_ctx][kv_heads][64]`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_sinks_decode(
        &self,
        q: &[bf16],
        k_cache: &[bf16],
        v_cache: &[bf16],
        sinks: &[bf16],
        heads: (usize, usize),
        max_ctx: usize,
        pos: u32,
        window: u32,
        scale: f32,
    ) -> Result<Vec<bf16>> {
        self.attention_sinks(
            false,
            (q, k_cache, v_cache, sinks),
            heads,
            (max_ctx, pos, 1),
            window,
            scale,
        )
    }

    /// GO1 K1, prefill: `rows` queries `[rows][q_heads][64]` at pos0, pos0 + 1, ..., their keys
    /// already in the cache.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_sinks_prefill(
        &self,
        q: &[bf16],
        k_cache: &[bf16],
        v_cache: &[bf16],
        sinks: &[bf16],
        heads: (usize, usize),
        max_ctx: usize,
        pos0: u32,
        rows: usize,
        window: u32,
        scale: f32,
    ) -> Result<Vec<bf16>> {
        self.attention_sinks(
            true,
            (q, k_cache, v_cache, sinks),
            heads,
            (max_ctx, pos0, rows),
            window,
            scale,
        )
    }

    /// GO2: the K/V write of gpt-oss, `rope_kv_write` at head_dim 64 with no query scale (a
    /// table of one 1.0): RoPE of q and k on `inv_freq` (32 frequencies) with cos and sin times
    /// `attention_factor`, then k and v written into the cache at `at`. Refused by its shape
    /// before anything is allocated, as `rope_kv_write`, and for a head_dim other than 64.
    pub fn rope_kv_write_hd64(
        &self,
        qkv: &[bf16],
        heads: Heads,
        inv_freq: &[f32],
        attention_factor: f32,
        at: CacheAt,
    ) -> Result<QkvOut> {
        const SENTINEL: u8 = 0xA5;
        let s = shapes::rope_kv_write_hd64(qkv.len(), heads, inv_freq.len(), at)?;
        let mut a = Arena::new();
        let x = a.alloc("qkv", s.qkv_bytes, Class::ClientData)?;
        let inv = a.alloc("inv_freq", s.inv_bytes, Class::Weights)?;
        let qs = a.alloc("q_scale", s.scale_bytes, Class::Weights)?;
        let q = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let cache = a.alloc("cache", s.cache.bytes, Class::ClientData)?;
        let pos = a.alloc("pos", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(x, 0, as_bytes(qkv))?;
            f.write(inv, 0, as_bytes(inv_freq))?;
            f.write(qs, 0, as_bytes(&[1.0f32]))?;
            f.write(cache, 0, &vec![SENTINEL; s.cache.len])?;
            f.write(pos, 0, &s.pos32.to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized by the shape for these heads at head_dim 64; the K and V
            // planes of layer `at.layer` hold `max_ctx` rows and `at.pos < max_ctx`; the table
            // holds one entry and the period is 1: checked by the shape.
            unsafe {
                launch!(g, g.f.go_rope_kv_write, s.grid.dims(), 32;
                    f.ptr(x)?, f.ptr(inv)?, f.ptr(qs)?, f.ptr(q)?, f.addr(cache, s.k_off)?, f.addr(cache, s.v_off)?,
                    f.ptr(pos)?, s.qh, s.kvh, s.max_ctx32, s.period32, s.scales32, attention_factor)
            }?;
            g.sync()?;
            let q_out = read_wiped::<bf16>(f, q, 0, s.q.n)?;
            let mut all = Wiped::<u8>::zeroed(s.cache.len);
            f.read(cache, 0, &mut all)?;
            let row = |r: std::ops::Range<usize>| -> Vec<bf16> {
                all[r]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| bf16::from_bits(u16::from_le_bytes(b)))
                    .collect()
            };
            let k_row = row(s.k_row.clone());
            let v_row = row(s.v_row.clone());
            let rest_untouched = all
                .iter()
                .enumerate()
                .all(|(i, &b)| s.k_row.contains(&i) || s.v_row.contains(&i) || b == SENTINEL);
            Ok(QkvOut {
                q: q_out.into_vec(),
                k_row,
                v_row,
                rest_untouched,
            })
        })
    }

    /// GO2: decode attention with sinks at head_dim 64 by split-K: `splits` blocks per q head
    /// over tiles of 128 keys from the tile of the window's first key, then the merge with the
    /// sink. Same inputs and bound as `attention_sinks_decode`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_sinks_decode_split(
        &self,
        q: &[bf16],
        k_cache: &[bf16],
        v_cache: &[bf16],
        sinks: &[bf16],
        heads: (usize, usize),
        max_ctx: usize,
        pos: u32,
        window: u32,
        scale: f32,
        splits: u32,
    ) -> Result<Vec<bf16>> {
        let s = shapes::go_sink_attention(
            (q.len(), k_cache.len(), v_cache.len(), sinks.len()),
            heads,
            max_ctx,
            pos,
            1,
        )?;
        let p = shapes::go_sink_split(heads.0, splits)?;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let ks = a.alloc("k", s.kv_bytes, Class::ClientData)?;
        let vs = a.alloc("v", s.kv_bytes, Class::ClientData)?;
        let si = a.alloc("sinks", s.sinks_bytes, Class::Weights)?;
        let st = a.alloc("state", p.state_bytes, Class::ClientData)?;
        let os = a.alloc("out", s.q.bytes, Class::ClientData)?;
        let ps = a.alloc("pos", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(ks, 0, as_bytes(k_cache))?;
            f.write(vs, 0, as_bytes(v_cache))?;
            f.write(si, 0, as_bytes(sinks))?;
            f.write(ps, 0, &pos.to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: q_heads x 64 queries and outputs, a cache of
            // max_ctx rows with pos < max_ctx, q_heads x splits states of GO_SPLIT_STATE f32;
            // 256-byte aligned for the 16-byte loads of K.
            unsafe {
                launch!(g, g.f.go_attention_split, p.split_grid.dims(), 128;
                    f.ptr(qs)?, f.ptr(ks)?, f.ptr(vs)?, f.ptr(st)?, f.ptr(ps)?,
                    p.rows32, s.q_heads32, s.kv_heads32, s.max_ctx32, window, p.splits, scale)
            }?;
            // SAFETY: the states written above, the sinks, q_heads x 64 outputs.
            unsafe {
                launch!(g, g.f.go_attention_merge, p.merge_grid.dims(), 64;
                    f.ptr(st)?, f.ptr(si)?, f.ptr(os)?, f.ptr(ps)?, p.rows32, s.q_heads32, s.max_ctx32,
                    window, p.splits)
            }?;
            g.sync()?;
            read_vec(f, os, 0, s.q.n)
        })
    }

    /// GO6: `rows` queries `[rows][q_heads][64]` at pos0, pos0 + 1, ..., their keys already in
    /// the cache, through the decode's split-K kernels: row r over the tiles of its own keys, the
    /// same `splits` slices merged in the same order, so each row is `attention_sinks_decode_split`
    /// at its position, bit for bit.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_sinks_prefill_split(
        &self,
        q: &[bf16],
        k_cache: &[bf16],
        v_cache: &[bf16],
        sinks: &[bf16],
        heads: (usize, usize),
        max_ctx: usize,
        pos0: u32,
        rows: usize,
        window: u32,
        scale: f32,
        splits: u32,
    ) -> Result<Vec<bf16>> {
        let s = shapes::go_sink_attention(
            (q.len(), k_cache.len(), v_cache.len(), sinks.len()),
            heads,
            max_ctx,
            pos0,
            rows,
        )?;
        let p = shapes::go_sink_split_rows(heads.0, rows, splits)?;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let ks = a.alloc("k", s.kv_bytes, Class::ClientData)?;
        let vs = a.alloc("v", s.kv_bytes, Class::ClientData)?;
        let si = a.alloc("sinks", s.sinks_bytes, Class::Weights)?;
        let st = a.alloc("state", p.state_bytes, Class::ClientData)?;
        let os = a.alloc("out", s.q.bytes, Class::ClientData)?;
        let ps = a.alloc("pos", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(ks, 0, as_bytes(k_cache))?;
            f.write(vs, 0, as_bytes(v_cache))?;
            f.write(si, 0, as_bytes(sinks))?;
            f.write(ps, 0, &pos0.to_le_bytes())?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above: rows x q_heads x 64 queries and outputs, a cache
            // of max_ctx rows with pos0 + rows <= max_ctx, rows x q_heads x splits states of
            // GO_SPLIT_STATE f32; 256-byte aligned for the 16-byte loads of K.
            unsafe {
                launch!(g, g.f.go_attention_split, p.split_grid.dims(), 128;
                    f.ptr(qs)?, f.ptr(ks)?, f.ptr(vs)?, f.ptr(st)?, f.ptr(ps)?,
                    p.rows32, s.q_heads32, s.kv_heads32, s.max_ctx32, window, p.splits, scale)
            }?;
            // SAFETY: the states written above, the sinks, rows x q_heads x 64 outputs.
            unsafe {
                launch!(g, g.f.go_attention_merge, p.merge_grid.dims(), 64;
                    f.ptr(st)?, f.ptr(si)?, f.ptr(os)?, f.ptr(ps)?, p.rows32, s.q_heads32, s.max_ctx32,
                    window, p.splits)
            }?;
            g.sync()?;
            read_vec(f, os, 0, s.q.n)
        })
    }

    #[allow(clippy::type_complexity)]
    fn attention_sinks(
        &self,
        prefill: bool,
        (q, k, v, sinks): (&[bf16], &[bf16], &[bf16], &[bf16]),
        heads: (usize, usize),
        (max_ctx, pos0, rows): (usize, u32, usize),
        window: u32,
        scale: f32,
    ) -> Result<Vec<bf16>> {
        let s = shapes::go_sink_attention(
            (q.len(), k.len(), v.len(), sinks.len()),
            heads,
            max_ctx,
            pos0,
            rows,
        )?;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q.bytes, Class::ClientData)?;
        let ks = a.alloc("k", s.kv_bytes, Class::ClientData)?;
        let vs = a.alloc("v", s.kv_bytes, Class::ClientData)?;
        let si = a.alloc("sinks", s.sinks_bytes, Class::Weights)?;
        let os = a.alloc("out", s.q.bytes, Class::ClientData)?;
        let ps = a.alloc("pos", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(ks, 0, as_bytes(k))?;
            f.write(vs, 0, as_bytes(v))?;
            f.write(si, 0, as_bytes(sinks))?;
            f.write(ps, 0, &pos0.to_le_bytes())?;
            let g = &self.gpu;
            if prefill {
                // SAFETY: slices of `f`, sized above: rows x q_heads x 64 queries and outputs,
                // positions up to pos0 + rows - 1 < max_ctx, 256-byte aligned for 16-byte loads.
                unsafe {
                    launch!(g, g.f.go_attention_prefill, s.grid.dims(), 256;
                    f.ptr(qs)?, f.ptr(ks)?, f.ptr(vs)?, f.ptr(si)?, f.ptr(os)?, f.ptr(ps)?,
                    s.rows32, s.q_heads32, s.kv_heads32, s.max_ctx32, window, scale)
                }?;
            } else {
                // SAFETY: as the prefill, one row at pos < max_ctx.
                unsafe {
                    launch!(g, g.f.go_attention_decode, s.grid.dims(), 256;
                    f.ptr(qs)?, f.ptr(ks)?, f.ptr(vs)?, f.ptr(si)?, f.ptr(os)?, f.ptr(ps)?,
                    s.q_heads32, s.kv_heads32, s.max_ctx32, window, scale)
                }?;
            }
            g.sync()?;
            read_vec(f, os, 0, s.q.n)
        })
    }
}

mod shapes {
    use super::{
        format_err, BatchDecode, BatchLaunch, BatchPrefill, CacheAt, ChunkDesc, DecodeAttention,
        DecodeBlindArgs, Heads, KvRowsArgs, PrefillArgs, PrefillAttention, PrefillBlindArgs,
        Result, RowsAt, SplitArgs, SplitMerge, SplitPlan, GO_MAX_CTX, GRID_Y, MMA_KEYS, MMA_ROWS,
        MOE_MAX_EXPERTS, SESSION_PAGE, SPLIT_STATE, SPLIT_TILE,
    };
    use crate::error::Error;
    use crate::gpu::{Gpu, Kernel, Out};
    use crate::sizes::{
        buf, bytes, grid, product, product_u32, sum, to_i32, to_u32, widen, Buf, Grid, Strided,
    };
    use std::ops::Range;

    const BF16: usize = 2;
    const F32: usize = 4;
    const WORD: usize = 4;

    /// q_dim + 2 kv_dim: a row of the packed [q; k; v].
    fn qkv_width(w: &str, h: Heads) -> Result<usize> {
        let kv2 = product(w, "2 kv_dim", &[("2", 2), ("kv_dim", h.kv_dim())])?;
        sum(
            w,
            "q_dim + 2 kv_dim",
            &[("q_dim", h.q_dim()), ("2 kv_dim", kv2)],
        )
    }

    /// Bytes of `n` u32 words.
    fn words(w: &str, name: &str, n: usize) -> Result<u64> {
        bytes(w, name, &[(name, n)], WORD)
    }

    /// The split-K states of `rows` rows of `q_heads` q heads at P = `splits`, in bytes.
    fn states(w: &str, rows: usize, q_heads: usize, splits: u32) -> Result<u64> {
        bytes(
            w,
            "split states",
            &[
                ("rows", rows),
                ("q_heads", q_heads),
                ("P", widen(splits)),
                ("SPLIT_STATE", SPLIT_STATE),
            ],
            F32,
        )
    }

    /// A P the caller sets: positive, and no more blocks than a grid holds along y.
    fn override_p(w: &str, splits: Option<u32>) -> Result<()> {
        match splits {
            Some(0) => format_err(format!("{w}: splits must be positive")),
            Some(p) => grid(w, &[("1", 1)], &[("splits", widen(p))]).map(|_| ()),
            None => Ok(()),
        }
    }

    /// A last-block merge needs a grouped split-K kernel for the GQA group of `h`: one in `groups`,
    /// the table `Gpu::split_plan` picks its kernel from, so that the merge is refused before the
    /// plan queries the driver (it was refused by the launch, after a cache of 16 GiB
    /// was allocated, cleared and filled).
    fn last_block(w: &str, h: Heads, merge: SplitMerge, groups: &[(u32, Kernel)]) -> Result<()> {
        let group = h.q_heads / h.kv_heads;
        if merge == SplitMerge::LastBlock && !groups.iter().any(|&(g, _)| widen(g) == group) {
            return Err(Error::Gpu(format!("{w}: {}", super::LAST_BLOCK)));
        }
        Ok(())
    }

    pub(super) struct Embedding {
        pub hidden: usize,
        pub hidden32: u32,
        pub vocab32: u32,
        pub table_bytes: u64,
        pub out_bytes: u64,
    }

    pub(super) fn embedding(table: usize, hidden: usize) -> Result<Embedding> {
        const W: &str = "embedding";
        if hidden == 0 || !hidden.is_multiple_of(8) || !table.is_multiple_of(hidden) {
            return format_err(format!("embedding: hidden {hidden}, table of {table}"));
        }
        let out_bytes = bytes(W, "out", &[("hidden", hidden)], BF16)?;
        Ok(Embedding {
            hidden,
            hidden32: to_u32("hidden", hidden)?,
            vocab32: to_u32("vocab", table / hidden)?,
            table_bytes: bytes(W, "table", &[("table", table)], BF16)?,
            out_bytes,
        })
    }

    pub(super) struct Rmsnorm {
        pub h: usize,
        pub h32: u32,
        pub f32_bytes: u64,
        pub bf16_bytes: u64,
    }

    pub(super) fn add_rmsnorm(residual: usize, x: usize, w: usize) -> Result<Rmsnorm> {
        const W: &str = "add_rmsnorm";
        let h = residual;
        if h == 0 || x != h || w != h {
            return format_err("add_rmsnorm: lengths differ");
        }
        Ok(Rmsnorm {
            h,
            h32: to_u32("hidden", h)?,
            f32_bytes: bytes(W, "residual", &[("hidden", h)], F32)?,
            bf16_bytes: bytes(W, "x", &[("hidden", h)], BF16)?,
        })
    }

    /// The norms and frequencies of one head: `HEAD_DIM` bf16 and `HEAD_DIM / 2` f32.
    pub(super) struct Norms {
        pub norm_bytes: u64,
        pub inv_bytes: u64,
    }

    fn norms(w: &str, h: Heads) -> Result<Norms> {
        Ok(Norms {
            norm_bytes: bytes(w, "norm", &[("head_dim", h.head_dim)], BF16)?,
            inv_bytes: bytes(w, "inv_freq", &[("head_dim / 2", h.head_dim / 2)], F32)?,
        })
    }

    pub(super) struct KvWriteRows {
        pub qkv_bytes: u64,
        pub norms: Norms,
        pub inv: Vec<f32>,
        pub q: Buf,
        pub cache: Buf,
        pub layer_at: u64,
        pub words_bytes: u64,
        pub args: KvRowsArgs,
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn qk_norm_rope_kv_write_rows(
        qkv: usize,
        q_norm: usize,
        k_norm: usize,
        rows: usize,
        row_pos: usize,
        heads: Heads,
        theta: f32,
        at: RowsAt,
    ) -> Result<KvWriteRows> {
        const W: &str = "qk_norm_rope_kv_write_rows";
        heads.check_packed()?;
        let (hd, qd, kvd) = (heads.head_dim, heads.q_dim(), heads.kv_dim());
        let width = qkv_width(W, heads)?;
        if rows == 0
            || row_pos != rows
            || qkv != product(W, "qkv", &[("rows", rows), ("q_dim + 2 kv_dim", width)])?
            || q_norm != hd
            || k_norm != hd
        {
            return format_err(format!("{W}: lengths"));
        }
        if at.layer >= at.layers {
            return format_err(format!("{W}: layer {} of {} layers", at.layer, at.layers));
        }
        if at.spare_base.saturating_add(rows) > at.class {
            return format_err(format!(
                "{W}: {rows} dummy positions from {} past the spare's class of {}",
                at.spare_base, at.class
            ));
        }
        let stride = [
            ("layers", at.layers),
            ("2", 2),
            ("class", at.class),
            ("kv_dim", kvd),
        ];
        // The kernel takes the slot stride as a u32: named here with its factors.
        product_u32(W, "slot_stride", &stride)?;
        let slot_stride = product(W, "slot_stride", &stride)?;
        let slots = sum(W, "slots + 1", &[("slots", at.slots), ("1", 1)])?;
        let cache = buf(
            W,
            "cache",
            &[
                ("slots + 1", slots),
                ("layers", at.layers),
                ("2", 2),
                ("class", at.class),
                ("kv_dim", kvd),
            ],
            BF16,
        )?;
        let layer_at = bytes(
            W,
            "layer offset",
            &[
                ("layer", at.layer),
                ("2", 2),
                ("class", at.class),
                ("kv_dim", kvd),
            ],
            BF16,
        )?;
        Ok(KvWriteRows {
            qkv_bytes: bytes(W, "qkv", &[("qkv", qkv)], BF16)?,
            norms: norms(W, heads)?,
            inv: super::inv_freq(hd, theta)?,
            q: buf(W, "q", &[("rows", rows), ("q_dim", qd)], BF16)?,
            cache,
            layer_at,
            words_bytes: words(W, "rows", rows)?,
            args: super::kv_rows_args(rows, heads, at.slots, at.class, slot_stride, at.spare_base)?,
        })
    }

    pub(super) struct KvWrite {
        pub qkv_bytes: u64,
        pub norms: Norms,
        pub inv: Vec<f32>,
        pub q: Buf,
        pub cache: Buf,
        pub k_off: u64,
        pub v_off: u64,
        pub k_row: Range<usize>,
        pub v_row: Range<usize>,
        pub qh: u32,
        pub kvh: u32,
        pub grid: Grid,
        pub pos32: u32,
        pub max_ctx32: u32,
    }

    pub(super) fn qk_norm_rope_kv_write(
        qkv: usize,
        q_norm: usize,
        k_norm: usize,
        heads: Heads,
        theta: f32,
        at: CacheAt,
    ) -> Result<KvWrite> {
        const W: &str = "qk_norm_rope_kv_write";
        heads.check_packed()?;
        let (hd, qd, kvd) = (heads.head_dim, heads.q_dim(), heads.kv_dim());
        if qkv != qkv_width(W, heads)? || q_norm != hd || k_norm != hd {
            return format_err("qk_norm_rope_kv_write: lengths");
        }
        if at.layer >= at.layers || at.pos >= at.max_ctx {
            return format_err(format!("qk_norm_rope_kv_write: {at:?} out of range"));
        }
        // Bytes of one K or V plane of one layer, of one row, the cache's, then the offsets.
        let plane = product(
            W,
            "plane",
            &[("max_ctx", at.max_ctx), ("kv_dim", kvd), ("2", 2)],
        )?;
        let cache = buf(
            W,
            "cache",
            &[("layers", at.layers), ("2", 2), ("plane bytes", plane)],
            1,
        )?;
        let row = product(W, "row", &[("kv_dim", kvd), ("2", 2)])?;
        let k_off = product(
            W,
            "K offset",
            &[("layer", at.layer), ("2", 2), ("plane bytes", plane)],
        )?;
        let v_off = sum(
            W,
            "V offset",
            &[("K offset", k_off), ("plane bytes", plane)],
        )?;
        let pos = product(W, "position", &[("pos", at.pos), ("row bytes", row)])?;
        let (k_at, v_at) = (
            sum(W, "K row", &[("K offset", k_off), ("position", pos)])?,
            sum(W, "V row", &[("V offset", v_off), ("position", pos)])?,
        );
        let (k_end, v_end) = (
            sum(W, "K row end", &[("K row", k_at), ("row bytes", row)])?,
            sum(W, "V row end", &[("V row", v_at), ("row bytes", row)])?,
        );
        Ok(KvWrite {
            qkv_bytes: bytes(W, "qkv", &[("qkv", qkv)], BF16)?,
            norms: norms(W, heads)?,
            inv: super::inv_freq(hd, theta)?,
            q: buf(W, "q", &[("q_dim", qd)], BF16)?,
            cache,
            k_off: bytes(W, "K offset", &[("K offset", k_off)], 1)?,
            v_off: bytes(W, "V offset", &[("V offset", v_off)], 1)?,
            k_row: k_at..k_end,
            v_row: v_at..v_end,
            qh: to_u32("q_heads", heads.q_heads)?,
            kvh: to_u32("kv_heads", heads.kv_heads)?,
            grid: grid(
                W,
                &[(
                    "q_heads + kv_heads",
                    sum(
                        W,
                        "heads",
                        &[("q_heads", heads.q_heads), ("kv_heads", heads.kv_heads)],
                    )?,
                )],
                &[("1", 1)],
            )?,
            pos32: to_u32("pos", at.pos)?,
            max_ctx32: to_u32("max_ctx", at.max_ctx)?,
        })
    }

    pub(super) struct RopeKvWrite {
        pub qkv_bytes: u64,
        pub inv_bytes: u64,
        pub scale_bytes: u64,
        pub q: Buf,
        pub cache: Buf,
        pub k_off: u64,
        pub v_off: u64,
        pub k_row: Range<usize>,
        pub v_row: Range<usize>,
        pub qh: u32,
        pub kvh: u32,
        pub grid: Grid,
        pub pos32: u32,
        pub max_ctx32: u32,
        pub period32: u32,
        pub scales32: u32,
    }

    /// Ministral 3's K/V write: the cache of `qk_norm_rope_kv_write`, the
    /// frequencies and the query scale table given by the caller, no norm.
    pub(super) fn rope_kv_write(
        qkv: usize,
        heads: Heads,
        inv_freq: usize,
        q_scale: usize,
        scale_period: usize,
        at: CacheAt,
    ) -> Result<RopeKvWrite> {
        heads.check_packed()?;
        rope_kv_write_checked(qkv, heads, inv_freq, q_scale, scale_period, at)
    }

    /// gpt-oss's K/V write (GO2): `rope_kv_write` at head_dim 64, with a query scale table of
    /// one entry. The head counts are checked as at head_dim 128, which bounds every row at 64.
    pub(super) fn rope_kv_write_hd64(
        qkv: usize,
        heads: Heads,
        inv_freq: usize,
        at: CacheAt,
    ) -> Result<RopeKvWrite> {
        if heads.head_dim != GO_HEAD_DIM {
            return format_err(format!(
                "rope_kv_write_hd64: head_dim {} (this kernel is built for {GO_HEAD_DIM})",
                heads.head_dim
            ));
        }
        Heads {
            head_dim: x0ne_core_kernels::HEAD_DIM,
            ..heads
        }
        .check_packed()?;
        rope_kv_write_checked(qkv, heads, inv_freq, 1, 1, at)
    }

    /// `rope_kv_write` once the heads are checked for the kernel's head_dim.
    fn rope_kv_write_checked(
        qkv: usize,
        heads: Heads,
        inv_freq: usize,
        q_scale: usize,
        scale_period: usize,
        at: CacheAt,
    ) -> Result<RopeKvWrite> {
        const W: &str = "rope_kv_write";
        let kvd = heads.kv_dim();
        if qkv != qkv_width(W, heads)? || inv_freq != heads.head_dim / 2 {
            return format_err("rope_kv_write: lengths");
        }
        if q_scale == 0 || scale_period == 0 {
            return format_err("rope_kv_write: an empty query scale table or a period of 0");
        }
        if at.layer >= at.layers || at.pos >= at.max_ctx {
            return format_err(format!("rope_kv_write: {at:?} out of range"));
        }
        // Bytes of one K or V plane of one layer, of one row, the cache's, then the offsets.
        let plane = product(
            W,
            "plane",
            &[("max_ctx", at.max_ctx), ("kv_dim", kvd), ("2", 2)],
        )?;
        let cache = buf(
            W,
            "cache",
            &[("layers", at.layers), ("2", 2), ("plane bytes", plane)],
            1,
        )?;
        let row = product(W, "row", &[("kv_dim", kvd), ("2", 2)])?;
        let k_off = product(
            W,
            "K offset",
            &[("layer", at.layer), ("2", 2), ("plane bytes", plane)],
        )?;
        let v_off = sum(
            W,
            "V offset",
            &[("K offset", k_off), ("plane bytes", plane)],
        )?;
        let pos = product(W, "position", &[("pos", at.pos), ("row bytes", row)])?;
        let (k_at, v_at) = (
            sum(W, "K row", &[("K offset", k_off), ("position", pos)])?,
            sum(W, "V row", &[("V offset", v_off), ("position", pos)])?,
        );
        let (k_end, v_end) = (
            sum(W, "K row end", &[("K row", k_at), ("row bytes", row)])?,
            sum(W, "V row end", &[("V row", v_at), ("row bytes", row)])?,
        );
        Ok(RopeKvWrite {
            qkv_bytes: bytes(W, "qkv", &[("qkv", qkv)], BF16)?,
            inv_bytes: bytes(W, "inv_freq", &[("inv_freq", inv_freq)], F32)?,
            scale_bytes: bytes(W, "q_scale", &[("q_scale", q_scale)], F32)?,
            q: buf(W, "q", &[("q_dim", heads.q_dim())], BF16)?,
            cache,
            k_off: bytes(W, "K offset", &[("K offset", k_off)], 1)?,
            v_off: bytes(W, "V offset", &[("V offset", v_off)], 1)?,
            k_row: k_at..k_end,
            v_row: v_at..v_end,
            qh: to_u32("q_heads", heads.q_heads)?,
            kvh: to_u32("kv_heads", heads.kv_heads)?,
            grid: grid(
                W,
                &[(
                    "q_heads + kv_heads",
                    sum(
                        W,
                        "heads",
                        &[("q_heads", heads.q_heads), ("kv_heads", heads.kv_heads)],
                    )?,
                )],
                &[("1", 1)],
            )?,
            pos32: to_u32("pos", at.pos)?,
            max_ctx32: to_u32("max_ctx", at.max_ctx)?,
            period32: to_u32("scale_period", scale_period)?,
            scales32: to_u32("query scales", q_scale)?,
        })
    }

    pub(super) struct Gemm {
        pub w_bytes: u64,
        pub x_bytes: u64,
        pub y: Buf,
    }

    /// Y `[n][rows]` = X `[n][cols]` W^T, Y in `out`.
    pub(super) fn gemm(
        w: usize,
        rows: usize,
        cols: usize,
        x: usize,
        n: usize,
        out: Out,
    ) -> Result<Gemm> {
        const W: &str = "gemm";
        let ob = match out {
            Out::Bf16 => BF16,
            Out::F32 => F32,
        };
        let cells = product(W, "W", &[("rows", rows), ("cols", cols)])?;
        let inputs = product(W, "x", &[("n", n), ("cols", cols)])?;
        let y = buf(W, "y", &[("n", n), ("rows", rows)], ob)?;
        if rows == 0 || cols == 0 || n == 0 || w != cells || x != inputs {
            return format_err(format!("gemm: W {w} for {rows}x{cols}, x {x} for {n} rows"));
        }
        // cuBLAS takes its dimensions as i32 (`Gpu::gemm` refuses the others, after the upload).
        for (name, v) in [("rows", rows), ("cols", cols), ("n", n)] {
            to_i32(W, name, v)?;
        }
        Ok(Gemm {
            w_bytes: bytes(W, "W", &[("rows", rows), ("cols", cols)], BF16)?,
            x_bytes: bytes(W, "x", &[("n", n), ("cols", cols)], BF16)?,
            y,
        })
    }

    /// One query against `ctx` cached positions, E2's and E3's decode attention.
    pub(super) struct Decode {
        pub q: Buf,
        pub kv: Buf,
        pub qh: u32,
        pub kvh: u32,
        pub ctx32: u32,
        pub last: u32,
        pub kv_heads: usize,
        pub counter_bytes: u64,
        pub grid: Grid,
        ctx: usize,
        splits: Option<u32>,
    }

    impl Decode {
        /// The plan at P = the caller's `splits` or its own, its launch and the bytes of its states.
        pub(super) fn at_plan(
            &self,
            w: &str,
            mut plan: SplitPlan,
            merge: SplitMerge,
            h: Heads,
        ) -> Result<(SplitArgs, u64)> {
            plan.splits = self.splits.unwrap_or(plan.splits);
            let states = states(w, 1, h.q_heads, plan.splits)?;
            Ok((super::split_args(plan, merge, h, self.ctx)?, states))
        }
    }

    pub(super) fn decode(
        w: &str,
        q: usize,
        k: usize,
        v: usize,
        ctx: usize,
        h: Heads,
    ) -> Result<Decode> {
        h.check()?;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let kv = buf(w, "k", &[("ctx", ctx), ("kv_dim", kvd)], BF16)?;
        if ctx == 0 || q != qd || k < kv.n || v < kv.n {
            return format_err(format!("{w}: lengths"));
        }
        let ctx32 = to_u32("ctx", ctx)?;
        Ok(Decode {
            q: buf(w, "q", &[("q_dim", qd)], BF16)?,
            kv,
            qh: to_u32("q_heads", h.q_heads)?,
            kvh: to_u32("kv_heads", h.kv_heads)?,
            ctx32,
            last: ctx32 - 1,
            kv_heads: h.kv_heads,
            counter_bytes: words(w, "kv_heads", h.kv_heads)?,
            grid: grid(w, &[("q_heads", h.q_heads)], &[("1", 1)])?,
            ctx,
            splits: None,
        })
    }

    /// `decode` for the split-K kernel, at P = `splits` (`None`: the plan's) with `merge`; refused
    /// before the plan: a P of 0 or past a grid's 65 535 blocks along y, a last-block merge for a
    /// group without a grouped kernel in `groups`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_split(
        w: &str,
        q: usize,
        k: usize,
        v: usize,
        ctx: usize,
        h: Heads,
        (merge, splits): (SplitMerge, Option<u32>),
        groups: &[(u32, Kernel)],
    ) -> Result<Decode> {
        let mut d = decode(w, q, k, v, ctx, h)?;
        override_p(w, splits)?;
        last_block(w, h, merge, groups)?;
        d.splits = splits;
        Ok(d)
    }

    pub(super) struct DecodeTimed {
        pub q: Buf,
        pub q_words: usize,
        pub kv_bytes: u64,
        pub kv_words: usize,
        pub k_planes: Strided,
        pub v_planes: Strided,
        pub qh: u32,
        pub kvh: u32,
        pub ctx32: u32,
        pub last: u32,
        pub counter_bytes: u64,
        pub read: u64,
        pub grid: Grid,
        pub layers: usize,
        pub rounds: usize,
        ctx: usize,
        split_k: bool,
        splits: Option<u32>,
    }

    impl DecodeTimed {
        /// The plan at P = the caller's `splits` or its own, its launch and the bytes of its states.
        /// The per-head kernel merges nothing: its launch takes the merge kernel.
        pub(super) fn at_plan(
            &self,
            mut plan: SplitPlan,
            merge: SplitMerge,
            h: Heads,
        ) -> Result<(SplitArgs, u64)> {
            const W: &str = "attention_decode_timed";
            plan.splits = self.splits.unwrap_or(plan.splits);
            let merge = if self.split_k {
                merge
            } else {
                SplitMerge::Kernel
            };
            let states = states(W, 1, h.q_heads, plan.splits)?;
            Ok((super::split_args(plan, merge, h, self.ctx)?, states))
        }
    }

    /// The KV of `layers` layers of `ctx` positions, its planes and what `rounds` rounds read;
    /// refused before the plan: a size of 0, a P of 0 or past a grid's 65 535 blocks along y, a
    /// last-block merge of the split-K kernel for a group without a grouped kernel in `groups`, a
    /// count of bytes read past isize::MAX (it saturated at u64::MAX).
    pub(super) fn decode_timed(
        h: Heads,
        (ctx, layers, rounds): (usize, usize, usize),
        (kind, merge, splits): (DecodeAttention, SplitMerge, Option<u32>),
        groups: &[(u32, Kernel)],
    ) -> Result<DecodeTimed> {
        const W: &str = "attention_decode_timed";
        h.check()?;
        if ctx == 0 || layers == 0 || rounds == 0 || splits == Some(0) {
            return format_err(
                "attention_decode_timed: ctx, layers, rounds and splits must be positive",
            );
        }
        override_p(W, splits)?;
        let split_k = kind == DecodeAttention::SplitK;
        if split_k {
            last_block(W, h, merge, groups)?;
        }
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let plane = bytes(W, "plane", &[("ctx", ctx), ("kv_dim", kvd)], BF16)?;
        let kv = buf(
            W,
            "kv",
            &[("layers", layers), ("2", 2), ("ctx", ctx), ("kv_dim", kvd)],
            BF16,
        )?;
        let step = bytes(W, "layer", &[("2", 2), ("ctx", ctx), ("kv_dim", kvd)], BF16)?;
        let q = buf(W, "q", &[("q_dim", qd)], BF16)?;
        let ctx32 = to_u32("ctx", ctx)?;
        let (qh, kvh) = (
            to_u32("q_heads", h.q_heads)?,
            to_u32("kv_heads", h.kv_heads)?,
        );
        Ok(DecodeTimed {
            q,
            q_words: qd / 2,
            kv_bytes: kv.bytes,
            kv_words: kv.len / WORD,
            k_planes: Strided::new(W, 0, step, layers)?,
            v_planes: Strided::new(W, plane, step, layers)?,
            qh,
            kvh,
            ctx32,
            last: ctx32 - 1,
            counter_bytes: words(W, "kv_heads", h.kv_heads)?,
            read: bytes(
                W,
                "bytes read",
                &[("rounds", rounds), ("kv bytes", kv.len)],
                1,
            )?,
            grid: grid(W, &[("q_heads", h.q_heads)], &[("1", 1)])?,
            layers,
            rounds,
            ctx,
            split_k,
            splits,
        })
    }

    pub(super) struct DecodeBlind {
        pub q: Buf,
        pub kv_bytes: u64,
        pub pos_bytes: u64,
        slots: usize,
        class: usize,
        q_heads: usize,
        slot_stride: usize,
        splits: Option<u32>,
    }

    impl DecodeBlind {
        /// The plan at P = the caller's `splits` or its own, its checked launch and the bytes of its
        /// states.
        pub(super) fn at_plan(
            &self,
            g: &Gpu,
            mut plan: SplitPlan,
        ) -> Result<(DecodeBlindArgs, u64)> {
            plan.splits = self.splits.unwrap_or(plan.splits);
            let states = states(
                "attention_decode_blind",
                self.slots,
                self.q_heads,
                plan.splits,
            )?;
            let args = super::decode_blind_args(g, plan, self.slots, self.class, self.slot_stride)?;
            Ok((args, states))
        }
    }

    /// Refused before the plan: no slot, a class that is not a positive whole number of 128-key
    /// tiles, a P of 0 or past a grid's 65 535 blocks along y, the blind kernel's or its merge's
    /// grid past the device's limits along x.
    pub(super) fn decode_blind(
        q: usize,
        kv: usize,
        slots: usize,
        class: usize,
        h: Heads,
        splits: Option<u32>,
    ) -> Result<DecodeBlind> {
        const W: &str = "attention_decode_blind";
        h.check()?;
        if slots == 0 {
            return format_err("attention_decode_blind: no slot");
        }
        if class == 0 || !class.is_multiple_of(SPLIT_TILE) {
            return format_err(format!(
                "attention_decode_blind: class {class} is not a whole number of {SPLIT_TILE}-key tiles"
            ));
        }
        override_p(W, splits)?;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let stride = product(
            W,
            "slot_stride",
            &[("2", 2), ("class", class), ("kv_dim", kvd)],
        )?;
        let qb = buf(W, "q", &[("slots", slots), ("q_dim", qd)], BF16)?;
        let kvb = buf(W, "kv", &[("slots", slots), ("slot_stride", stride)], BF16)?;
        if q != qb.n || kv != kvb.n {
            return format_err("attention_decode_blind: lengths");
        }
        grid(
            W,
            &[("slots", slots), ("kv_heads", h.kv_heads)],
            &[("1", 1)],
        )?;
        grid(W, &[("slots", slots), ("q_heads", h.q_heads)], &[("1", 1)])?;
        Ok(DecodeBlind {
            q: qb,
            kv_bytes: kvb.bytes,
            pos_bytes: words(W, "slots", slots)?,
            slots,
            class,
            q_heads: h.q_heads,
            slot_stride: stride,
            splits,
        })
    }

    pub(super) struct SessionDecode {
        pub q: Buf,
        pub npages: usize,
        pub pages_bytes: u64,
        pub table_bytes: u64,
        pub words_bytes: u64,
        pub counter_bytes: u64,
        pub lanes32: u32,
        pub ts32: u32,
        pub ps32: u32,
        pub np32: u32,
        pub kvh: u32,
        rows: usize,
        splits: Option<u32>,
    }

    /// The session decode's launch at its plan: the kernel, the grid (rows x kv heads by P), P,
    /// the bytes of the states.
    pub(super) struct SessionLaunch {
        pub kernel: Kernel,
        pub grid: Grid,
        pub splits: u32,
        pub states: u64,
    }

    impl SessionDecode {
        /// The plan at P = the caller's `splits` or its own.
        pub(super) fn at_plan(&self, mut plan: SplitPlan, h: Heads) -> Result<SessionLaunch> {
            const W: &str = "session_decode";
            plan.splits = self.splits.unwrap_or(plan.splits);
            Ok(SessionLaunch {
                kernel: plan.kernel,
                grid: grid(
                    W,
                    &[("rows", self.rows), ("kv_heads", h.kv_heads)],
                    &[("P", widen(plan.splits))],
                )?,
                splits: plan.splits,
                states: states(W, self.rows, h.q_heads, plan.splits)?,
            })
        }
    }

    /// The page stride and the pool's pages, common to both session entry points.
    fn pool(w: &str, pages: usize, h: Heads) -> Result<(usize, usize)> {
        let page = product(
            w,
            "page_stride",
            &[
                ("2", 2),
                ("SESSION_PAGE", SESSION_PAGE),
                ("kv_dim", h.kv_dim()),
            ],
        )?;
        if pages == 0 || !pages.is_multiple_of(page) {
            return format_err(format!("{w}: lengths"));
        }
        Ok((page, pages / page))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn session_decode(
        q: usize,
        pages: usize,
        table: usize,
        lanes: usize,
        table_stride: usize,
        rows: usize,
        row_pos: usize,
        h: Heads,
        splits: Option<u32>,
    ) -> Result<SessionDecode> {
        const W: &str = "session_decode";
        h.check()?;
        let qd = h.q_dim();
        let qb = buf(W, "q", &[("rows", rows), ("q_dim", qd)], BF16)?;
        if rows == 0
            || row_pos != rows
            || q != qb.n
            || table
                != product(
                    W,
                    "table",
                    &[("lanes", lanes), ("table_stride", table_stride)],
                )?
        {
            return format_err("session_decode: lengths");
        }
        let (page, npages) = pool(W, pages, h)?;
        override_p(W, splits)?;
        grid(W, &[("rows", rows), ("kv_heads", h.kv_heads)], &[("1", 1)])?;
        Ok(SessionDecode {
            q: qb,
            npages,
            pages_bytes: bytes(W, "pages", &[("pages", pages)], BF16)?,
            table_bytes: words(W, "table", table.max(1))?,
            words_bytes: words(W, "rows", rows)?,
            counter_bytes: bytes(
                W,
                "counters",
                &[("rows", rows), ("kv_heads", h.kv_heads)],
                WORD,
            )?,
            lanes32: to_u32("lanes", lanes)?,
            ts32: to_u32("table_stride", table_stride)?,
            ps32: to_u32("page_stride", page)?,
            np32: to_u32("pages", npages)?,
            kvh: to_u32("kv_heads", h.kv_heads)?,
            rows,
            splits,
        })
    }

    pub(super) struct SessionPrefill {
        pub q: Buf,
        pub npages: usize,
        pub pages_bytes: u64,
        pub table_bytes: u64,
        pub lanes32: u32,
        pub ts32: u32,
        pub ps32: u32,
        pub np32: u32,
        pub qh: u32,
        pub kvh: u32,
        pub grid: Grid,
    }

    pub(super) fn session_prefill(
        q: usize,
        pages: usize,
        table: usize,
        lanes: usize,
        table_stride: usize,
        rows_cap: usize,
        h: Heads,
    ) -> Result<SessionPrefill> {
        const W: &str = "session_prefill";
        h.check()?;
        let qd = h.q_dim();
        let qb = buf(W, "q", &[("rows_cap", rows_cap), ("q_dim", qd)], BF16)?;
        if rows_cap == 0
            || !rows_cap.is_multiple_of(MMA_ROWS)
            || q != qb.n
            || table
                != product(
                    W,
                    "table",
                    &[("lanes", lanes), ("table_stride", table_stride)],
                )?
        {
            return format_err("session_prefill: lengths");
        }
        let (page, npages) = pool(W, pages, h)?;
        Ok(SessionPrefill {
            q: qb,
            npages,
            pages_bytes: bytes(W, "pages", &[("pages", pages)], BF16)?,
            table_bytes: words(W, "table", table.max(1))?,
            np32: to_u32("pages", npages)?,
            lanes32: to_u32("lanes", lanes)?,
            ts32: to_u32("table_stride", table_stride)?,
            ps32: to_u32("page_stride", page)?,
            qh: to_u32("q_heads", h.q_heads)?,
            kvh: to_u32("kv_heads", h.kv_heads)?,
            grid: grid(
                W,
                &[("q_heads", h.q_heads)],
                &[("rows_cap / 64", rows_cap / MMA_ROWS)],
            )?,
        })
    }

    pub(super) struct DecodeBatchTimed {
        pub q: Buf,
        pub q_words: usize,
        pub kv_bytes: u64,
        pub kv_words: usize,
        pub pos_bytes: u64,
        pub counter_bytes: u64,
        pub slot_stride: usize,
        /// Layer l of slot 0: its K, its V.
        pub layer_k: Strided,
        pub layer_v: Strided,
        /// Slot s: its K/V region, its q and output row, its position.
        pub slot_kv: Strided,
        pub slot_q: Strided,
        pub slot_pos: Strided,
        pub slots: usize,
        pub layers: usize,
        pub rounds: usize,
        class: usize,
        q_heads: usize,
    }

    impl DecodeBatchTimed {
        /// The blind batch's launch at the blind plan and the bytes of its states.
        pub(super) fn blind(&self, g: &Gpu, plan: SplitPlan) -> Result<(BatchLaunch, u64)> {
            const W: &str = "attention_decode_batch_timed";
            let states = states(W, self.slots, self.q_heads, plan.splits)?;
            let args = super::decode_blind_args(g, plan, self.slots, self.class, self.slot_stride)?;
            Ok((BatchLaunch::Blind(args), states))
        }

        /// The split-per-slot launches at the split plan and the bytes of one slot's states.
        pub(super) fn split(&self, plan: SplitPlan, h: Heads) -> Result<(BatchLaunch, u64)> {
            const W: &str = "attention_decode_batch_timed";
            let states = states(W, 1, self.q_heads, plan.splits)?;
            let args = super::split_args(plan, SplitMerge::Kernel, h, self.class)?;
            Ok((BatchLaunch::Split(args), states))
        }
    }

    /// Refused before the plans: no run, slot, layer or round, runs of different slot counts, a
    /// class that is not a positive whole number of 128-key tiles, a position at or past the
    /// class, sizes that overflow; for `Blind`, a slot stride past the u32 the kernel takes, and
    /// the blind kernel's or its merge's grid past the device's limits along x (the
    /// merge grid was refused after the plans had queried the driver).
    pub(super) fn decode_batch_timed(
        kind: BatchDecode,
        h: Heads,
        class: usize,
        runs: &[&[u32]],
        (layers, rounds): (usize, usize),
    ) -> Result<DecodeBatchTimed> {
        const W: &str = "attention_decode_batch_timed";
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
            .any(|&p| widen(p) >= class)
        {
            return format_err("attention_decode_batch_timed: a position at or past the class");
        }
        let blind = kind == BatchDecode::Blind;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let stride = [
            ("layers", layers),
            ("2", 2),
            ("class", class),
            ("kv_dim", kvd),
        ];
        let slot_stride = product(W, "slot_stride", &stride)?;
        let kv = buf(
            W,
            "kv",
            &[("slots", slots), ("slot_stride", slot_stride)],
            BF16,
        )?;
        let q = buf(W, "q", &[("slots", slots), ("q_dim", qd)], BF16)?;
        let plane = bytes(W, "plane", &[("class", class), ("kv_dim", kvd)], BF16)?;
        let layer = bytes(
            W,
            "layer",
            &[("2", 2), ("class", class), ("kv_dim", kvd)],
            BF16,
        )?;
        to_u32("q_heads", h.q_heads)?;
        to_u32("kv_heads", h.kv_heads)?;
        to_u32("class", class)?;
        if blind {
            product_u32(W, "slot_stride", &stride)?;
            // The grids of the blind kernel and of its merge, before the plan.
            grid(
                W,
                &[("slots", slots), ("kv_heads", h.kv_heads)],
                &[("1", 1)],
            )?;
            grid(W, &[("slots", slots), ("q_heads", h.q_heads)], &[("1", 1)])?;
        }
        Ok(DecodeBatchTimed {
            q,
            q_words: q.n / 2,
            kv_bytes: kv.bytes,
            kv_words: kv.len / WORD,
            pos_bytes: words(W, "slots", slots)?,
            counter_bytes: words(W, "kv_heads", h.kv_heads)?,
            slot_stride,
            layer_k: Strided::new(W, 0, layer, layers)?,
            layer_v: Strided::new(W, plane, layer, layers)?,
            slot_kv: Strided::new(
                W,
                0,
                bytes(W, "slot", &[("slot_stride", slot_stride)], BF16)?,
                slots,
            )?,
            slot_q: Strided::new(W, 0, bytes(W, "q row", &[("q_dim", qd)], BF16)?, slots)?,
            slot_pos: Strided::new(W, 0, words(W, "position", 1)?, slots)?,
            slots,
            layers,
            rounds,
            class,
            q_heads: h.q_heads,
        })
    }

    pub(super) struct DecodeStates {
        pub q: Buf,
        pub kv: Buf,
        pub out_bytes: u64,
        pub states: Buf,
        pub v_at: u64,
        pub out_at: u64,
        pub counter_bytes: u64,
        class: usize,
        slot_stride: usize,
        splits: u32,
    }

    impl DecodeStates {
        /// The blind decode's launch for one slot and the split-K kernel's, both at P = `splits`.
        pub(super) fn at_plans(
            &self,
            g: &Gpu,
            mut blind: SplitPlan,
            mut split: SplitPlan,
            h: Heads,
        ) -> Result<(DecodeBlindArgs, SplitArgs)> {
            blind.splits = self.splits;
            split.splits = self.splits;
            Ok((
                super::decode_blind_args(g, blind, 1, self.class, self.slot_stride)?,
                super::split_args(split, SplitMerge::Kernel, h, self.class)?,
            ))
        }
    }

    pub(super) fn decode_states(
        q: usize,
        kv: usize,
        pos: u32,
        class: usize,
        h: Heads,
        splits: u32,
    ) -> Result<DecodeStates> {
        const W: &str = "attention_decode_states";
        h.check()?;
        if class == 0 || !class.is_multiple_of(SPLIT_TILE) {
            return format_err(format!(
                "attention_decode_states: class {class} is not a whole number of {SPLIT_TILE}-key tiles"
            ));
        }
        if splits == 0 || widen(pos) >= class {
            return format_err(
                "attention_decode_states: splits must be positive and the position below the class",
            );
        }
        override_p(W, Some(splits))?;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let kvb = buf(
            W,
            "kv",
            &[("2", 2), ("class", class), ("kv_dim", kvd)],
            BF16,
        )?;
        if q != qd || kv != kvb.n {
            return format_err("attention_decode_states: lengths");
        }
        let states = buf(
            W,
            "states",
            &[
                ("q_heads", h.q_heads),
                ("splits", widen(splits)),
                ("SPLIT_STATE", SPLIT_STATE),
            ],
            F32,
        )?;
        let q = buf(W, "q", &[("q_dim", qd)], BF16)?;
        Ok(DecodeStates {
            q,
            kv: kvb,
            out_bytes: bytes(W, "out", &[("2", 2), ("q_dim", qd)], BF16)?,
            states,
            v_at: bytes(W, "V", &[("class", class), ("kv_dim", kvd)], BF16)?,
            out_at: q.bytes,
            counter_bytes: words(W, "kv_heads", h.kv_heads)?,
            class,
            slot_stride: kvb.n,
            splits,
        })
    }

    /// Causal attention over `t` positions from `pos0`: `m` = t - pos0 query rows.
    pub(super) struct PrefillRows {
        pub q: Buf,
        pub kv: Buf,
        pub rows_at: Strided,
        pub qd: usize,
        pub qh: u32,
        pub kvh: u32,
        pub m32: u32,
        pub t32: u32,
        pub pos32: u32,
        pub grid: Grid,
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_rows(
        w: &str,
        q: usize,
        k: usize,
        v: usize,
        t: usize,
        pos0: usize,
        h: Heads,
        rows: &[usize],
    ) -> Result<PrefillRows> {
        h.check()?;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let m = t.saturating_sub(pos0);
        let qb = buf(w, "q", &[("t - pos0", m), ("q_dim", qd)], BF16)?;
        let kvb = buf(w, "k", &[("t", t), ("kv_dim", kvd)], BF16)?;
        if m == 0 || q != qb.n || k != kvb.n || v != kvb.n || rows.iter().any(|&r| r >= m) {
            return format_err(format!("{w}: lengths"));
        }
        let (qh, kvh) = (
            to_u32("q_heads", h.q_heads)?,
            to_u32("kv_heads", h.kv_heads)?,
        );
        let m32 = to_u32("rows", m)?;
        Ok(PrefillRows {
            q: qb,
            kv: kvb,
            rows_at: Strided::new(w, 0, bytes(w, "row", &[("q_dim", qd)], BF16)?, m)?,
            qd,
            qh,
            kvh,
            m32,
            t32: to_u32("max_ctx", t)?,
            pos32: to_u32("pos0", pos0)?,
            grid: grid(
                w,
                &[("q_heads", h.q_heads)],
                &[("ceil((t - pos0) / 8)", m.div_ceil(8))],
            )?,
        })
    }

    pub(super) struct PrefillChunk {
        pub q: Buf,
        pub kv: Buf,
        pub out: Buf,
        pub seen: usize,
        pub guard_n: usize,
        pub guard_at: u64,
        pub qd: usize,
        pub rows32: u32,
        pub pos32: u32,
        pub args: PrefillArgs,
    }

    pub(super) fn prefill_chunk(
        kind: PrefillAttention,
        q: usize,
        k: usize,
        v: usize,
        max_ctx: usize,
        pos0: usize,
        h: Heads,
    ) -> Result<PrefillChunk> {
        const W: &str = "attention_prefill_chunk";
        h.check()?;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let rows = q / qd;
        let kvb = buf(W, "k", &[("max_ctx", max_ctx), ("kv_dim", kvd)], BF16)?;
        let guarded = sum(
            W,
            "rows + guard",
            &[
                ("rows", rows),
                ("PREFILL_GUARD_ROWS", super::PREFILL_GUARD_ROWS),
            ],
        )?;
        let out = buf(W, "out", &[("rows + guard", guarded), ("q_dim", qd)], BF16)?;
        let qb = buf(W, "q", &[("rows", rows), ("q_dim", qd)], BF16)?;
        if rows == 0 || q != qb.n || k != kvb.n || v != kvb.n || pos0 >= max_ctx {
            return format_err("attention_prefill_chunk: lengths");
        }
        let seen = product(
            W,
            "seen",
            &[
                (
                    "min(rows + pos0, max_ctx)",
                    rows.saturating_add(pos0).min(max_ctx),
                ),
                ("kv_dim", kvd),
            ],
        )?;
        Ok(PrefillChunk {
            q: qb,
            kv: kvb,
            out,
            seen,
            guard_n: product(
                W,
                "guard",
                &[
                    ("PREFILL_GUARD_ROWS", super::PREFILL_GUARD_ROWS),
                    ("q_dim", qd),
                ],
            )?,
            guard_at: qb.bytes,
            qd,
            rows32: to_u32("rows", rows)?,
            pos32: to_u32("pos0", pos0)?,
            args: super::prefill_args(W, kind, h, rows, max_ctx)?,
        })
    }

    pub(super) struct PrefillTimed {
        pub q: Buf,
        pub q_words: usize,
        pub kv_bytes: u64,
        pub kv_words: usize,
        pub k_planes: Strided,
        pub v_planes: Strided,
        pub layers: usize,
        pub rounds: usize,
        /// The launches: each chunk's first position and its checked arguments.
        pub launches: Vec<(u32, PrefillArgs)>,
    }

    /// Refused: a size of 0, a chunk outside the cache or of more rows than `PREFILL_CHUNK`, sizes
    /// that overflow or do not fit the u32 of a kernel, a grid past the device's limits.
    pub(super) fn prefill_timed(
        kind: PrefillAttention,
        h: Heads,
        ctx: usize,
        chunks: &[(usize, usize)],
        (layers, rounds): (usize, usize),
    ) -> Result<PrefillTimed> {
        const W: &str = "attention_prefill_timed";
        h.check()?;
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
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let plane = bytes(W, "plane", &[("ctx", ctx), ("kv_dim", kvd)], BF16)?;
        let kv = buf(
            W,
            "kv",
            &[("layers", layers), ("2", 2), ("ctx", ctx), ("kv_dim", kvd)],
            BF16,
        )?;
        let step = bytes(W, "layer", &[("2", 2), ("ctx", ctx), ("kv_dim", kvd)], BF16)?;
        let q = buf(W, "q", &[("PREFILL_CHUNK", most), ("q_dim", qd)], BF16)?;
        to_u32("q_heads", h.q_heads)?;
        to_u32("kv_heads", h.kv_heads)?;
        to_u32("ctx", ctx)?;
        // Every chunk lies in the cache (checked above), so its position and rows fit as well.
        let launches = chunks
            .iter()
            .map(|&(pos0, rows)| {
                Ok((
                    to_u32("pos0", pos0)?,
                    super::prefill_args(W, kind, h, rows, ctx)?,
                ))
            })
            .collect::<Result<Vec<(u32, PrefillArgs)>>>()?;
        Ok(PrefillTimed {
            q,
            q_words: q.n / 2,
            kv_bytes: kv.bytes,
            kv_words: kv.len / WORD,
            k_planes: Strided::new(W, 0, step, layers)?,
            v_planes: Strided::new(W, plane, step, layers)?,
            layers,
            rounds,
            launches,
        })
    }

    /// One chunk of the blind batch (`attention_prefill_blind`, `attention_prefill_states`).
    pub(super) struct BlindChunk {
        pub chunk: usize,
        pub q: Buf,
        pub kv_bytes: u64,
        pub slot_stride: usize,
        pub args: PrefillBlindArgs,
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn blind_chunk(
        w: &str,
        q: usize,
        kv: usize,
        desc: ChunkDesc,
        slots: usize,
        class: usize,
        h: Heads,
    ) -> Result<BlindChunk> {
        h.check()?;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let chunk = q / qd;
        if chunk == 0 || !chunk.is_multiple_of(MMA_ROWS) {
            return format_err(format!(
                "{w}: a chunk of {chunk} rows is not a whole number of {MMA_ROWS}-row blocks"
            ));
        }
        if class == 0 || !class.is_multiple_of(MMA_KEYS) {
            return format_err(format!(
                "{w}: class {class} is not a whole number of {MMA_KEYS}-key tiles"
            ));
        }
        let (slot, offset, rows) = (widen(desc.slot), widen(desc.offset), widen(desc.rows));
        if slot > slots || rows == 0 || rows > chunk || offset.saturating_add(rows) > class {
            return format_err(format!(
                "{w}: descriptor {desc:?} outside {slots} slots and the spare, chunks of {chunk} rows, class {class}"
            ));
        }
        let stride = product(
            w,
            "slot_stride",
            &[("2", 2), ("class", class), ("kv_dim", kvd)],
        )?;
        let regions = sum(w, "slots + 1", &[("slots", slots), ("1", 1)])?;
        let kvb = buf(
            w,
            "kv",
            &[("slots + 1", regions), ("slot_stride", stride)],
            BF16,
        )?;
        let qb = buf(w, "q", &[("chunk", chunk), ("q_dim", qd)], BF16)?;
        if q != qb.n || kv != kvb.n {
            return format_err(format!("{w}: lengths"));
        }
        Ok(BlindChunk {
            chunk,
            q: qb,
            kv_bytes: kvb.bytes,
            slot_stride: stride,
            args: super::prefill_blind_args(chunk, h, slots, class, stride)?,
        })
    }

    /// The states of `attention_prefill_states`, beside its `BlindChunk`.
    pub(super) struct PrefillStates {
        pub blind: Buf,
        pub mma: Buf,
        pub k_at: u64,
        pub v_at: u64,
        pub qh: u32,
        pub kvh: u32,
        pub class32: u32,
        pub mma_grid: Grid,
    }

    pub(super) fn prefill_states(
        c: &BlindChunk,
        desc: ChunkDesc,
        class: usize,
        h: Heads,
    ) -> Result<PrefillStates> {
        const W: &str = "attention_prefill_states";
        let rows = widen(desc.rows);
        let k_at = bytes(
            W,
            "K of the slot",
            &[("slot", widen(desc.slot)), ("slot_stride", c.slot_stride)],
            BF16,
        )?;
        let v = bytes(
            W,
            "V of the slot",
            &[("class", class), ("kv_dim", h.kv_dim())],
            BF16,
        )?;
        Ok(PrefillStates {
            blind: buf(
                W,
                "blind states",
                &[
                    ("chunk", c.chunk),
                    ("q_heads", h.q_heads),
                    ("SPLIT_STATE", SPLIT_STATE),
                ],
                F32,
            )?,
            mma: buf(
                W,
                "states",
                &[
                    ("rows", rows),
                    ("q_heads", h.q_heads),
                    ("SPLIT_STATE", SPLIT_STATE),
                ],
                F32,
            )?,
            k_at,
            v_at: k_at
                .checked_add(v)
                .ok_or_else(|| Error::Format(format!("{W}: V of the slot exceeds u64")))?,
            qh: to_u32("q_heads", h.q_heads)?,
            kvh: to_u32("kv_heads", h.kv_heads)?,
            class32: to_u32("class", class)?,
            mma_grid: grid(
                W,
                &[("q_heads", h.q_heads)],
                &[("ceil(rows / 64)", rows.div_ceil(MMA_ROWS))],
            )?,
        })
    }

    pub(super) struct PrefillBatchTimed {
        pub q: Buf,
        pub kv_bytes: u64,
        pub layer_k: Strided,
        pub layer_v: Strided,
        pub slot_kv: Strided,
        pub layers: usize,
        pub rounds: usize,
        /// The blind kernel's arguments, for `BatchPrefill::Blind` only.
        pub blind: Option<PrefillBlindArgs>,
        /// The tensor-core kernel's arguments for each run's real rows.
        pub mma: Vec<PrefillArgs>,
    }

    /// Refused before anything is allocated: no run, layer or round, a chunk or a class that is
    /// not a whole number of blocks or tiles, a descriptor outside the cache, sizes that overflow,
    /// for `Blind` a slot stride past the u32 the kernel takes, a grid past the device's limits
    /// (the blind kernel's grid of chunk / 64 blocks along y).
    pub(super) fn prefill_batch_timed(
        kind: BatchPrefill,
        h: Heads,
        (class, slots, chunk): (usize, usize, usize),
        runs: &[ChunkDesc],
        (layers, rounds): (usize, usize),
    ) -> Result<PrefillBatchTimed> {
        const W: &str = "attention_prefill_batch_timed";
        h.check()?;
        if runs.is_empty() || layers == 0 || rounds == 0 {
            return format_err(format!("{W}: runs, layers and rounds must be positive"));
        }
        if chunk == 0
            || !chunk.is_multiple_of(MMA_ROWS)
            || class == 0
            || !class.is_multiple_of(MMA_KEYS)
        {
            return format_err(format!(
                "{W}: a chunk of {chunk} rows and a class of {class} are not whole numbers of {MMA_ROWS}-row blocks and {MMA_KEYS}-key tiles"
            ));
        }
        if let Some(d) = runs.iter().find(|d| {
            widen(d.slot) > slots
                || d.rows == 0
                || widen(d.rows) > chunk
                || widen(d.offset).saturating_add(widen(d.rows)) > class
        }) {
            return format_err(format!(
                "{W}: descriptor {d:?} outside {slots} slots and the spare, chunks of {chunk} rows, class {class}"
            ));
        }
        let blind = kind == BatchPrefill::Blind;
        let (qd, kvd) = (h.q_dim(), h.kv_dim());
        let stride = [
            ("layers", layers),
            ("2", 2),
            ("class", class),
            ("kv_dim", kvd),
        ];
        let slot_stride = product(W, "slot_stride", &stride)?;
        let regions = sum(W, "slots + 1", &[("slots", slots), ("1", 1)])?;
        let kv = buf(
            W,
            "kv",
            &[("slots + 1", regions), ("slot_stride", slot_stride)],
            BF16,
        )?;
        let q = buf(W, "q", &[("chunk", chunk), ("q_dim", qd)], BF16)?;
        let plane = bytes(W, "plane", &[("class", class), ("kv_dim", kvd)], BF16)?;
        let layer = bytes(
            W,
            "layer",
            &[("2", 2), ("class", class), ("kv_dim", kvd)],
            BF16,
        )?;
        to_u32("q_heads", h.q_heads)?;
        to_u32("kv_heads", h.kv_heads)?;
        to_u32("class", class)?;
        let blind = if blind {
            product_u32(W, "slot_stride", &stride)?;
            Some(super::prefill_blind_args(
                chunk,
                h,
                slots,
                class,
                slot_stride,
            )?)
        } else {
            None
        };
        let mma = runs
            .iter()
            .map(|d| super::prefill_args(W, PrefillAttention::Mma, h, widen(d.rows), class))
            .collect::<Result<Vec<PrefillArgs>>>()?;
        Ok(PrefillBatchTimed {
            q,
            kv_bytes: kv.bytes,
            layer_k: Strided::new(W, 0, layer, layers)?,
            layer_v: Strided::new(W, plane, layer, layers)?,
            slot_kv: Strided::new(
                W,
                0,
                bytes(W, "slot", &[("slot_stride", slot_stride)], BF16)?,
                regions,
            )?,
            layers,
            rounds,
            blind,
            mma,
        })
    }

    pub(super) struct Swiglu {
        pub in_bytes: u64,
        pub out: Buf,
        pub inter32: u32,
        pub grid: Grid,
    }

    /// `rows` packed [gate; up] rows of `len` values in all.
    pub(super) fn swiglu(w: &str, len: usize, rows: usize) -> Result<Swiglu> {
        let pair = product(w, "rows x 2", &[("2", 2), ("rows", rows)])?;
        if rows == 0 || len == 0 || !len.is_multiple_of(pair) {
            return format_err(if w == "swiglu" {
                "swiglu: odd length"
            } else {
                "swiglu_rows: length is not rows x 2 x inter"
            });
        }
        let inter = len / pair;
        let inter32 = to_u32("inter", inter)?;
        Ok(Swiglu {
            in_bytes: bytes(w, "gate_up", &[("gate_up", len)], BF16)?,
            out: buf(w, "out", &[("rows", rows), ("inter", inter)], BF16)?,
            inter32,
            grid: grid(
                w,
                &[("ceil(inter / 256)", inter.div_ceil(256))],
                &[("rows", rows)],
            )?,
        })
    }

    pub(super) struct MoeRoute {
        pub logits_bytes: u64,
        pub out: Buf,
        pub experts32: u32,
        pub top_k32: u32,
        pub grid: Grid,
    }

    pub(super) fn moe_route(logits: usize, experts: usize, top_k: usize) -> Result<MoeRoute> {
        const W: &str = "moe_route";
        if experts == 0
            || experts > MOE_MAX_EXPERTS
            || top_k == 0
            || top_k > 32
            || top_k > experts
            || logits == 0
            || !logits.is_multiple_of(experts)
        {
            return format_err(format!(
                "moe_route: {logits} logits, {experts} experts, top {top_k}"
            ));
        }
        let rows = logits / experts;
        Ok(MoeRoute {
            logits_bytes: bytes(W, "logits", &[("logits", logits)], F32)?,
            out: buf(W, "ids", &[("rows", rows), ("top_k", top_k)], WORD)?,
            experts32: to_u32("experts", experts)?,
            top_k32: to_u32("top_k", top_k)?,
            grid: grid(W, &[("rows", rows)], &[("1", 1)])?,
        })
    }

    pub(super) struct MoeGemv {
        pub w_bytes: u64,
        pub ids_bytes: u64,
        pub x_bytes: u64,
        pub y: Buf,
        pub rows32: u32,
        pub cols32: u32,
        pub experts32: u32,
        pub group32: u32,
        pub grid: Grid,
    }

    /// W `[experts][rows][cols]`, `slots` ids, x of `x` values in groups of `x_group` slots, y in
    /// f32 when `f32_out`, else bf16.
    pub(super) fn moe_gemv(
        w: usize,
        (experts, rows, cols): (usize, usize, usize),
        slots: usize,
        x: usize,
        x_group: usize,
        f32_out: bool,
    ) -> Result<MoeGemv> {
        const W: &str = "moe_gemv";
        let out = if f32_out { F32 } else { BF16 };
        let cells = product(
            W,
            "W",
            &[("experts", experts), ("rows", rows), ("cols", cols)],
        )?;
        let inputs = product(W, "x", &[("slots", slots), ("cols", cols)])? / x_group.max(1);
        let y = buf(W, "y", &[("slots", slots), ("rows", rows)], out)?;
        if experts == 0
            || rows == 0
            || cols == 0
            || !cols.is_multiple_of(8)
            || w != cells
            || slots == 0
            || x_group == 0
            || !slots.is_multiple_of(x_group)
            || x != inputs
        {
            return format_err(format!(
                "moe_gemv: W {w} for {experts}x{rows}x{cols}, {slots} slots, x {x} in groups of {x_group}"
            ));
        }
        Ok(MoeGemv {
            w_bytes: bytes(W, "W", &[("W", w)], BF16)?,
            ids_bytes: words(W, "slots", slots)?,
            x_bytes: bytes(W, "x", &[("x", x)], BF16)?,
            y,
            rows32: to_u32("rows", rows)?,
            cols32: to_u32("cols", cols)?,
            experts32: to_u32("experts", experts)?,
            group32: to_u32("x_group", x_group)?,
            grid: grid(
                W,
                &[("ceil(rows / 8)", rows.div_ceil(8))],
                &[("slots", slots)],
            )?,
        })
    }

    /// GO1: the bytes of an MXFP4 weight `[experts][rows][cols]`.
    pub(super) struct GoMxfp4 {
        pub blocks_bytes: u64,
        pub scales_bytes: u64,
    }

    /// Blocks of 16 bytes per 32 values, one scale byte per block; cols a multiple of 32.
    fn go_mxfp4(
        w: &str,
        (experts, rows, cols): (usize, usize, usize),
        blocks: usize,
        scales: usize,
    ) -> Result<GoMxfp4> {
        if experts == 0 || rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
            return format_err(format!(
                "{w}: {experts}x{rows}x{cols}: cols is not a non-zero multiple of 32"
            ));
        }
        let n = product(
            w,
            "scales",
            &[
                ("experts", experts),
                ("rows", rows),
                ("cols / 32", cols / 32),
            ],
        )?;
        let want = product(w, "blocks", &[("scales", n), ("16", 16)])?;
        if blocks != want || scales != n {
            return format_err(format!(
                "{w}: {blocks} block bytes and {scales} scales for {experts}x{rows}x{cols}, \
                 expected {want} and {n}"
            ));
        }
        Ok(GoMxfp4 {
            blocks_bytes: bytes(w, "blocks", &[("blocks", blocks)], 1)?,
            scales_bytes: bytes(w, "scales", &[("scales", n)], 1)?,
        })
    }

    pub(super) struct GoDequant {
        pub w: GoMxfp4,
        pub out: Buf,
        pub blocks32: u32,
        pub grid: Grid,
    }

    /// `scales` blocks of 32 values, `blocks` bytes.
    pub(super) fn go_mxfp4_dequant(blocks: usize, scales: usize) -> Result<GoDequant> {
        const W: &str = "mxfp4_dequant";
        let w = go_mxfp4(W, (1, scales, 32), blocks, scales)?;
        // The kernel bounds its threads by n_blocks x 16 bytes, a u32 (cuda/gpt_oss.cu): past it
        // the bound would wrap, and the blocks past it would be left unwritten.
        product_u32(W, "block bytes", &[("blocks", scales), ("16", 16)])?;
        Ok(GoDequant {
            w,
            out: buf(W, "out", &[("scales", scales), ("32", 32)], BF16)?,
            blocks32: to_u32("blocks", scales)?,
            grid: grid(
                W,
                &[("ceil(block bytes / 256)", blocks.div_ceil(256))],
                &[("1", 1)],
            )?,
        })
    }

    pub(super) struct GoGemv {
        pub w: GoMxfp4,
        pub bias_bytes: u64,
        pub ids_bytes: u64,
        pub x_bytes: u64,
        pub y: Buf,
        pub rows32: u32,
        pub cols32: u32,
        pub experts32: u32,
        pub group32: u32,
        pub grid: Grid,
    }

    /// `slots` ids, x of `x` values in groups of `x_group` slots (`slots / x_group` rows of
    /// cols), bias `[experts][rows]`, y `[slots][rows]` in f32 or bf16.
    pub(super) fn go_moe_gemv_mxfp4(
        dims: (usize, usize, usize),
        (blocks, scales, bias): (usize, usize, usize),
        slots: usize,
        x: usize,
        x_group: usize,
        f32_out: bool,
    ) -> Result<GoGemv> {
        const W: &str = "moe_gemv_mxfp4";
        let (experts, rows, cols) = dims;
        let w = go_mxfp4(W, dims, blocks, scales)?;
        if slots == 0 || x_group == 0 || !slots.is_multiple_of(x_group) {
            return format_err(format!("{W}: {slots} slots in groups of {x_group}"));
        }
        let inputs = product(
            W,
            "x",
            &[("slots / x_group", slots / x_group), ("cols", cols)],
        )?;
        let biases = product(W, "bias", &[("experts", experts), ("rows", rows)])?;
        if x != inputs || bias != biases {
            return format_err(format!(
                "{W}: x {x} (expected {inputs}), bias {bias} (expected {biases})"
            ));
        }
        Ok(GoGemv {
            w,
            bias_bytes: bytes(W, "bias", &[("bias", bias)], BF16)?,
            ids_bytes: words(W, "slots", slots)?,
            x_bytes: bytes(W, "x", &[("x", x)], BF16)?,
            y: buf(
                W,
                "y",
                &[("slots", slots), ("rows", rows)],
                if f32_out { F32 } else { BF16 },
            )?,
            rows32: to_u32("rows", rows)?,
            cols32: to_u32("cols", cols)?,
            experts32: to_u32("experts", experts)?,
            group32: to_u32("x_group", x_group)?,
            grid: grid(
                W,
                &[("ceil(rows / 8)", rows.div_ceil(8))],
                &[("slots", slots)],
            )?,
        })
    }

    pub(super) struct GoGemm {
        pub w: GoMxfp4,
        pub bias_bytes: u64,
        pub x_bytes: u64,
        pub y: Buf,
        pub n32: u32,
        pub rows32: u32,
        pub cols32: u32,
        pub experts32: u32,
        pub grid: Grid,
    }

    /// x `[n][cols]` through one expert, bias `[experts][rows]`, y `[n][rows]` f32; tiles of 8
    /// tokens.
    pub(super) fn go_gemm_mxfp4(
        dims: (usize, usize, usize),
        (blocks, scales, bias): (usize, usize, usize),
        n: usize,
        x: usize,
    ) -> Result<GoGemm> {
        const W: &str = "gemm_mxfp4";
        let (experts, rows, cols) = dims;
        let w = go_mxfp4(W, dims, blocks, scales)?;
        let inputs = product(W, "x", &[("n", n), ("cols", cols)])?;
        let biases = product(W, "bias", &[("experts", experts), ("rows", rows)])?;
        if n == 0 || x != inputs || bias != biases {
            return format_err(format!(
                "{W}: x {x} for {n} tokens of {cols}, bias {bias} (expected {biases})"
            ));
        }
        Ok(GoGemm {
            w,
            bias_bytes: bytes(W, "bias", &[("bias", bias)], BF16)?,
            x_bytes: bytes(W, "x", &[("x", x)], BF16)?,
            y: buf(W, "y", &[("n", n), ("rows", rows)], F32)?,
            n32: to_u32("n", n)?,
            rows32: to_u32("rows", rows)?,
            cols32: to_u32("cols", cols)?,
            experts32: to_u32("experts", experts)?,
            grid: grid(
                W,
                &[("ceil(rows / 8)", rows.div_ceil(8))],
                &[("ceil(n / 8)", n.div_ceil(8))],
            )?,
        })
    }

    pub(super) struct GoMma {
        pub w: GoMxfp4,
        pub bias_bytes: u64,
        pub ids_bytes: u64,
        pub x_bytes: u64,
        pub y: Buf,
        pub rows32: u32,
        pub cols32: u32,
        pub experts32: u32,
        pub group32: u32,
        pub n32: u32,
        pub rounds: usize,
        pub grid: Grid,
    }

    /// `slots` ids, `n` tokens per slot, x of `x` values `[slots / x_group][n][cols]`, bias
    /// `[experts][rows]`, y `[slots][n][rows]` f32; blocks of 64 weight rows by 64 tokens, the
    /// tiles of tokens of every slot along y.
    pub(super) fn go_moe_mma_mxfp4(
        dims: (usize, usize, usize),
        (blocks, scales, bias): (usize, usize, usize),
        (slots, n, x, x_group): (usize, usize, usize, usize),
        rounds: usize,
    ) -> Result<GoMma> {
        const W: &str = "moe_mma_mxfp4";
        let (experts, rows, cols) = dims;
        let w = go_mxfp4(W, dims, blocks, scales)?;
        if slots == 0 || n == 0 || x_group == 0 || !slots.is_multiple_of(x_group) {
            return format_err(format!(
                "{W}: {slots} slots in groups of {x_group}, {n} tokens per slot"
            ));
        }
        let inputs = product(
            W,
            "x",
            &[
                ("slots / x_group", slots / x_group),
                ("n", n),
                ("cols", cols),
            ],
        )?;
        let biases = product(W, "bias", &[("experts", experts), ("rows", rows)])?;
        if x != inputs || bias != biases {
            return format_err(format!(
                "{W}: x {x} (expected {inputs}), bias {bias} (expected {biases})"
            ));
        }
        Ok(GoMma {
            w,
            bias_bytes: bytes(W, "bias", &[("bias", bias)], BF16)?,
            ids_bytes: words(W, "slots", slots)?,
            x_bytes: bytes(W, "x", &[("x", x)], BF16)?,
            y: buf(W, "y", &[("slots", slots), ("n", n), ("rows", rows)], F32)?,
            rows32: to_u32("rows", rows)?,
            cols32: to_u32("cols", cols)?,
            experts32: to_u32("experts", experts)?,
            group32: to_u32("x_group", x_group)?,
            n32: to_u32("n", n)?,
            rounds,
            grid: grid(
                W,
                &[("ceil(rows / 64)", rows.div_ceil(64))],
                &[("slots", slots), ("ceil(n / 64)", n.div_ceil(64))],
            )?,
        })
    }

    pub(super) struct GoSwiglu {
        pub in_bytes: u64,
        pub out: Buf,
        pub inter32: u32,
        pub grid: Grid,
    }

    /// `rows` rows of `inter` interleaved f32 pairs in, `[rows][inter]` bf16 out.
    pub(super) fn go_swiglu_clamped(len: usize, rows: usize) -> Result<GoSwiglu> {
        const W: &str = "swiglu_clamped";
        let pair = product(W, "rows x 2", &[("rows", rows), ("2", 2)])?;
        if rows == 0 || len == 0 || !len.is_multiple_of(pair) {
            return format_err(format!("{W}: {len} values are not {rows} rows of pairs"));
        }
        let inter = len / pair;
        Ok(GoSwiglu {
            in_bytes: bytes(W, "gate_up", &[("gate_up", len)], F32)?,
            out: buf(W, "out", &[("rows", rows), ("inter", inter)], BF16)?,
            inter32: to_u32("inter", inter)?,
            grid: grid(
                W,
                &[("ceil(inter / 256)", inter.div_ceil(256))],
                &[("rows", rows)],
            )?,
        })
    }

    pub(super) struct GoBias {
        pub y: Buf,
        pub out: Buf,
        pub bias_bytes: u64,
        pub n32: u32,
        pub grid: Grid,
    }

    /// y `[rows][n]` f32, bias `[n]` bf16: rows = len / n.
    pub(super) fn go_bias_add(len: usize, n: usize) -> Result<GoBias> {
        const W: &str = "bias_add";
        if n == 0 || len == 0 || !len.is_multiple_of(n) {
            return format_err(format!("{W}: {len} values, bias of {n}"));
        }
        let rows = len / n;
        Ok(GoBias {
            y: buf(W, "y", &[("y", len)], F32)?,
            out: buf(W, "out", &[("y", len)], BF16)?,
            bias_bytes: bytes(W, "bias", &[("bias", n)], BF16)?,
            n32: to_u32("n", n)?,
            grid: grid(W, &[("ceil(n / 256)", n.div_ceil(256))], &[("rows", rows)])?,
        })
    }

    pub(super) struct GoSinks {
        pub q: Buf,
        pub kv_bytes: u64,
        pub sinks_bytes: u64,
        pub q_heads32: u32,
        pub kv_heads32: u32,
        pub max_ctx32: u32,
        pub rows32: u32,
        pub grid: Grid,
    }

    /// q `[rows][q_heads][64]`, K and V `[max_ctx][kv_heads][64]`, sinks `[q_heads]`, queries at
    /// pos0 .. pos0 + rows, all below max_ctx; max_ctx at most GO_MAX_CTX, so that the kernels'
    /// last tile and one-pass stride stay within u32.
    pub(super) fn go_sink_attention(
        (q, k, v, sinks): (usize, usize, usize, usize),
        (q_heads, kv_heads): (usize, usize),
        max_ctx: usize,
        pos0: u32,
        rows: usize,
    ) -> Result<GoSinks> {
        const W: &str = "attention_sinks";
        let qb = buf(
            W,
            "q",
            &[("rows", rows), ("q_heads", q_heads), ("64", 64)],
            BF16,
        )?;
        let kv = product(
            W,
            "cache",
            &[("max_ctx", max_ctx), ("kv_heads", kv_heads), ("64", 64)],
        )?;
        let end = sum(W, "pos0 + rows", &[("pos0", widen(pos0)), ("rows", rows)])?;
        if rows == 0
            || kv_heads == 0
            || q_heads == 0
            || !q_heads.is_multiple_of(kv_heads)
            || q != qb.n
            || k != kv
            || v != kv
            || sinks != q_heads
            || end > max_ctx
        {
            return format_err(format!(
                "{W}: q {q}, k {k}, v {v}, sinks {sinks} for {rows} rows of {q_heads} q heads, \
                 {kv_heads} kv heads, cache {max_ctx}, positions {pos0} to {end} (excluded)"
            ));
        }
        if max_ctx > GO_MAX_CTX {
            return format_err(format!(
                "{W}: max_ctx {max_ctx} past {GO_MAX_CTX}: the kernels' last tile of keys would \
                 wrap u32"
            ));
        }
        // The kernels step from one cache row to the next by kv_dim = kv_heads x 64, a u32
        // (cuda/gpt_oss.cu, `attention_sinks_row` and the split kernel): past it the stride
        // would wrap, and two positions would read the same row.
        product_u32(W, "kv_dim", &[("kv_heads", kv_heads), ("64", GO_HEAD_DIM)])?;
        Ok(GoSinks {
            q: qb,
            kv_bytes: bytes(W, "cache", &[("cache", kv)], BF16)?,
            sinks_bytes: bytes(W, "sinks", &[("sinks", sinks)], BF16)?,
            q_heads32: to_u32("q_heads", q_heads)?,
            kv_heads32: to_u32("kv_heads", kv_heads)?,
            max_ctx32: to_u32("max_ctx", max_ctx)?,
            rows32: to_u32("rows", rows)?,
            grid: grid(W, &[("q_heads", q_heads)], &[("rows", rows)])?,
        })
    }

    /// The head_dim of the gpt-oss kernels (cuda/gpt_oss.cu).
    pub(super) const GO_HEAD_DIM: usize = 64;
    /// The split-K state of `go_sink_split`: f32 per (q head, split), m, l, 2 unused, `o[64]`.
    pub(super) const GO_SPLIT_STATE: usize = GO_HEAD_DIM + 4;
    /// The largest split count of `attention_sinks_decode_split`.
    pub(super) const GO_MAX_SPLITS: u32 = 1024;

    pub(super) struct GoSplit {
        pub state_bytes: u64,
        pub splits: u32,
        /// The queries of one call, as the kernels take them.
        pub rows32: u32,
        pub split_grid: Grid,
        pub merge_grid: Grid,
    }

    /// GO2 split-K decode with sinks: `splits` in 1..=GO_MAX_SPLITS blocks per q head, one query.
    pub(super) fn go_sink_split(q_heads: usize, splits: u32) -> Result<GoSplit> {
        go_sink_split_rows(q_heads, 1, splits)
    }

    /// GO6, the same kernels for `rows` queries: `splits` blocks per (query, q head), the split
    /// grid's x the query times q_heads plus the head; states `[rows][q_heads][splits]`; the
    /// merge's grid (q_heads, rows).
    pub(super) fn go_sink_split_rows(q_heads: usize, rows: usize, splits: u32) -> Result<GoSplit> {
        const W: &str = "attention_sinks_split";
        if splits == 0 || splits > GO_MAX_SPLITS {
            return format_err(format!("{W}: {splits} splits (1 to {GO_MAX_SPLITS})"));
        }
        if rows == 0 {
            return format_err(format!("{W}: no query"));
        }
        let p = widen(splits);
        Ok(GoSplit {
            state_bytes: bytes(
                W,
                "state",
                &[
                    ("rows", rows),
                    ("q_heads", q_heads),
                    ("splits", p),
                    ("state", GO_SPLIT_STATE),
                ],
                F32,
            )?,
            splits,
            rows32: to_u32("rows", rows)?,
            split_grid: grid(W, &[("rows", rows), ("q_heads", q_heads)], &[("splits", p)])?,
            merge_grid: grid(W, &[("q_heads", q_heads)], &[("rows", rows)])?,
        })
    }

    pub(super) struct MoeCombine {
        pub y_bytes: u64,
        pub w_bytes: u64,
        pub ids_bytes: u64,
        pub out: Buf,
        pub hidden32: u32,
        pub experts32: u32,
        pub top_k32: u32,
        pub grid: Grid,
    }

    pub(super) fn moe_combine(
        y: usize,
        weights: usize,
        hidden: usize,
        top_k: usize,
    ) -> Result<MoeCombine> {
        const W: &str = "moe_combine";
        if hidden == 0
            || top_k == 0
            || weights == 0
            || !weights.is_multiple_of(top_k)
            || y != product(W, "y", &[("weights", weights), ("hidden", hidden)])?
        {
            return format_err(format!(
                "moe_combine: y {y}, weights {weights}, hidden {hidden}, top {top_k}"
            ));
        }
        let rows = weights / top_k;
        Ok(MoeCombine {
            y_bytes: bytes(W, "y", &[("y", y)], F32)?,
            w_bytes: bytes(W, "weights", &[("weights", weights)], F32)?,
            ids_bytes: 0,
            out: buf(W, "out", &[("rows", rows), ("hidden", hidden)], BF16)?,
            hidden32: to_u32("hidden", hidden)?,
            experts32: 0,
            top_k32: to_u32("top_k", top_k)?,
            grid: grid(
                W,
                &[("ceil(hidden / 256)", hidden.div_ceil(256))],
                &[("rows", rows)],
            )?,
        })
    }

    pub(super) fn moe_combine_dense(
        y: usize,
        slots: usize,
        weights: usize,
        hidden: usize,
        experts: usize,
        top_k: usize,
    ) -> Result<MoeCombine> {
        const W: &str = "moe_combine_dense";
        if hidden == 0
            || experts == 0
            || experts > MOE_MAX_EXPERTS
            || top_k == 0
            || top_k > 32
            || top_k > experts
            || slots == 0
            || !slots.is_multiple_of(top_k)
            || weights != slots
            || slots / top_k > GRID_Y
            || y != product(
                W,
                "y",
                &[
                    ("rows", slots / top_k),
                    ("experts", experts),
                    ("hidden", hidden),
                ],
            )?
        {
            return format_err(format!(
                "moe_combine_dense: y {y}, ids {slots}, weights {weights}, hidden {hidden}, {experts} experts, top {top_k}"
            ));
        }
        let rows = slots / top_k;
        let out = buf(W, "out", &[("rows", rows), ("hidden", hidden)], BF16)?;
        let hidden32 = to_u32("hidden", hidden)?;
        Ok(MoeCombine {
            y_bytes: bytes(W, "y", &[("y", y)], F32)?,
            w_bytes: words(W, "weights", slots)?,
            ids_bytes: words(W, "ids", slots)?,
            out,
            hidden32,
            experts32: to_u32("experts", experts)?,
            top_k32: to_u32("top_k", top_k)?,
            grid: grid(
                W,
                &[("ceil(hidden / 256)", hidden.div_ceil(256))],
                &[("rows", rows)],
            )?,
        })
    }

    pub(super) struct MoeFfnDense {
        pub gw_bytes: u64,
        pub dw_bytes: u64,
        pub x_bytes: u64,
        pub words_bytes: u64,
        pub gu_bytes: u64,
        pub act_bytes: u64,
        pub y_bytes: u64,
        pub out: Buf,
        pub gu_rows: usize,
        pub act_ld: usize,
        pub y_ld: usize,
        pub w_stride: usize,
        pub inter32: u32,
        pub hidden32: u32,
        pub experts32: u32,
        pub top_k32: u32,
        pub combine_grid: Grid,
        /// The SwiGLU launches: the bytes of their first row in gate_up and in act, their grid.
        pub launches: Vec<(u64, u64, Grid)>,
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_ffn_dense(
        gate_up_w: usize,
        down_w: usize,
        x: usize,
        ids: usize,
        weights: usize,
        rows: usize,
        hidden: usize,
        experts: usize,
        inter: usize,
        top_k: usize,
    ) -> Result<MoeFfnDense> {
        const W: &str = "moe_ffn_dense";
        let gu_rows = product(
            W,
            "gate_up rows",
            &[("experts", experts), ("2", 2), ("inter", inter)],
        )?;
        let slots = product(W, "slots", &[("rows", rows), ("top_k", top_k)])?;
        if rows == 0
            || hidden == 0
            || inter == 0
            || experts == 0
            || experts > MOE_MAX_EXPERTS
            || top_k == 0
            || top_k > 32
            || top_k > experts
            || rows > GRID_Y
            || gate_up_w
                != product(
                    W,
                    "gate_up_w",
                    &[("gate_up rows", gu_rows), ("hidden", hidden)],
                )?
            || down_w
                != product(
                    W,
                    "down_w",
                    &[("experts", experts), ("hidden", hidden), ("inter", inter)],
                )?
            || x != product(W, "x", &[("rows", rows), ("hidden", hidden)])?
            || ids != slots
            || weights != slots
        {
            return format_err(format!(
                "{W}: [gate; up] {gate_up_w}, down {down_w}, x {x}, ids {ids}, weights {weights} for {rows} rows, hidden {hidden}, \
                 {experts} experts of {inter}, top {top_k}"
            ));
        }
        let act_ld = product(W, "act row", &[("experts", experts), ("inter", inter)])?;
        let y_ld = product(W, "y row", &[("experts", experts), ("hidden", hidden)])?;
        // cuBLAS takes its dimensions as i32 (the GEMMs refuse the others, after the upload).
        if [gu_rows, hidden, rows, inter, act_ld, y_ld, experts]
            .iter()
            .any(|&v| i32::try_from(v).is_err())
        {
            return format_err(format!(
                "{W}: {experts} experts of {inter} on {rows} rows of {hidden} exceed the i32 cuBLAS takes"
            ));
        }
        let gu_bytes = bytes(
            W,
            "gate_up",
            &[("rows", rows), ("gate_up rows", gu_rows)],
            BF16,
        )?;
        let act_bytes = bytes(W, "act", &[("rows", rows), ("act row", act_ld)], BF16)?;
        let y_bytes = bytes(W, "y", &[("rows", rows), ("y row", y_ld)], F32)?;
        let (inter32, hidden32) = (to_u32("inter", inter)?, to_u32("hidden", hidden)?);
        let (experts32, top_k32) = (to_u32("experts", experts)?, to_u32("top_k", top_k)?);
        // SwiGLU: launches of `per` rows of tokens, per x experts (row, expert) pairs along y.
        let per = super::dense_swiglu_tokens(experts);
        let launches = (0..rows)
            .step_by(per)
            .map(|t0| {
                Ok((
                    bytes(
                        W,
                        "gate_up from",
                        &[("t0", t0), ("gate_up rows", gu_rows)],
                        BF16,
                    )?,
                    bytes(W, "act from", &[("t0", t0), ("act row", act_ld)], BF16)?,
                    grid(
                        W,
                        &[("ceil(inter / 256)", inter.div_ceil(256))],
                        &[("swiglu rows", per.min(rows - t0)), ("experts", experts)],
                    )?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(MoeFfnDense {
            gw_bytes: bytes(W, "gate_up_w", &[("gate_up_w", gate_up_w)], BF16)?,
            dw_bytes: bytes(W, "down_w", &[("down_w", down_w)], BF16)?,
            x_bytes: bytes(W, "x", &[("x", x)], BF16)?,
            words_bytes: words(W, "slots", slots)?,
            gu_bytes,
            act_bytes,
            y_bytes,
            out: buf(W, "out", &[("rows", rows), ("hidden", hidden)], BF16)?,
            gu_rows,
            act_ld,
            y_ld,
            w_stride: product(W, "down_w stride", &[("hidden", hidden), ("inter", inter)])?,
            inter32,
            hidden32,
            experts32,
            top_k32,
            combine_grid: grid(
                W,
                &[("ceil(hidden / 256)", hidden.div_ceil(256))],
                &[("rows", rows)],
            )?,
            launches,
        })
    }

    pub(super) struct Argmax {
        pub logits_bytes: u64,
        pub vocab32: u32,
    }

    pub(super) fn argmax(logits: usize) -> Result<Argmax> {
        if logits == 0 {
            return format_err("argmax: empty");
        }
        Ok(Argmax {
            logits_bytes: bytes("argmax", "logits", &[("logits", logits)], F32)?,
            vocab32: to_u32("vocab", logits)?,
        })
    }

    /// Keys per tile of the MLA split kernel, heads per block, the largest latent, rope, nope
    /// and value widths and split count, and the floats of a state ahead of its latent sum
    /// (cuda/mla.cu: MLA_TILE, MLA_HPB, MLA_MAX_*, MLA_STATE_HEAD).
    pub(super) const MLA_HPB: usize = 8;
    pub(super) const MLA_MAX_LORA: usize = 512;
    pub(super) const MLA_MAX_ROPE: usize = 64;
    pub(super) const MLA_MAX_DIM: usize = 256;
    pub(super) const MLA_MAX_SPLITS: u32 = 256;
    pub(super) const MLA_STATE_HEAD: usize = 4;

    pub(super) struct MlaDecode {
        pub q_bytes: u64,
        pub cache_bytes: u64,
        pub w_bytes: u64,
        pub q_lat_bytes: u64,
        pub state_bytes: u64,
        pub out: Buf,
        pub heads32: u32,
        pub kv_lora32: u32,
        pub nope32: u32,
        pub rope32: u32,
        pub v32: u32,
        pub max_ctx32: u32,
        pub splits: u32,
        pub rounds: usize,
        pub absorb_grid: Grid,
        pub split_grid: Grid,
        pub merge_grid: Grid,
    }

    /// q `[rows][heads][nope + rope]`, the cache `[max_ctx][kv_lora + rope]`, wkv_b
    /// `[heads][nope + v][kv_lora]`; rows at pos0 .. pos0 + rows, all below max_ctx; kv_lora a
    /// multiple of 32 up to MLA_MAX_LORA, rope even up to MLA_MAX_ROPE, nope and v in 1 ..=
    /// MLA_MAX_DIM, splits in 1 ..= MLA_MAX_SPLITS.
    pub(super) fn mla_decode(
        (q, cache, w): (usize, usize, usize),
        d: super::MlaDims,
        (max_ctx, pos0, rows): (usize, u32, usize),
        splits: u32,
        rounds: usize,
    ) -> Result<MlaDecode> {
        const W: &str = "mla_decode";
        let dims_ok = d.heads > 0
            && d.kv_lora > 0
            && d.kv_lora.is_multiple_of(32)
            && d.kv_lora <= MLA_MAX_LORA
            && d.rope > 0
            && d.rope.is_multiple_of(2)
            && d.rope <= MLA_MAX_ROPE
            && (1..=MLA_MAX_DIM).contains(&d.nope)
            && (1..=MLA_MAX_DIM).contains(&d.v)
            && (1..=MLA_MAX_SPLITS).contains(&splits);
        if !dims_ok {
            return format_err(format!(
                "{W}: {d:?} with {splits} splits: kv_lora a multiple of 32 up to {MLA_MAX_LORA}, \
                 rope even up to {MLA_MAX_ROPE}, nope and v 1 to {MLA_MAX_DIM}, heads at least 1, \
                 splits 1 to {MLA_MAX_SPLITS}"
            ));
        }
        let qk = sum(W, "nope + rope", &[("nope", d.nope), ("rope", d.rope)])?;
        let width = sum(
            W,
            "kv_lora + rope",
            &[("kv_lora", d.kv_lora), ("rope", d.rope)],
        )?;
        let kvw = sum(W, "nope + v", &[("nope", d.nope), ("v", d.v)])?;
        let qn = product(
            W,
            "q",
            &[("rows", rows), ("heads", d.heads), ("nope + rope", qk)],
        )?;
        let cn = product(
            W,
            "cache",
            &[("max_ctx", max_ctx), ("kv_lora + rope", width)],
        )?;
        let wn = product(
            W,
            "wkv_b",
            &[
                ("heads", d.heads),
                ("nope + v", kvw),
                ("kv_lora", d.kv_lora),
            ],
        )?;
        let end = sum(W, "pos0 + rows", &[("pos0", widen(pos0)), ("rows", rows)])?;
        if rows == 0 || q != qn || cache != cn || w != wn || end > max_ctx {
            return format_err(format!(
                "{W}: q {q}, cache {cache}, wkv_b {w} for {rows} rows of {d:?}, cache of \
                 {max_ctx} positions, positions {pos0} to {end} (excluded)"
            ));
        }
        let p = widen(splits);
        let state = sum(
            W,
            "state",
            &[("MLA_STATE_HEAD", MLA_STATE_HEAD), ("kv_lora", d.kv_lora)],
        )?;
        Ok(MlaDecode {
            q_bytes: bytes(W, "q", &[("q", qn)], BF16)?,
            cache_bytes: bytes(W, "cache", &[("cache", cn)], BF16)?,
            w_bytes: bytes(W, "wkv_b", &[("wkv_b", wn)], BF16)?,
            q_lat_bytes: bytes(
                W,
                "q_lat",
                &[("rows", rows), ("heads", d.heads), ("kv_lora", d.kv_lora)],
                F32,
            )?,
            state_bytes: bytes(
                W,
                "state",
                &[
                    ("rows", rows),
                    ("heads", d.heads),
                    ("splits", p),
                    ("state", state),
                ],
                F32,
            )?,
            out: buf(
                W,
                "out",
                &[("rows", rows), ("heads", d.heads), ("v", d.v)],
                BF16,
            )?,
            heads32: to_u32("heads", d.heads)?,
            kv_lora32: to_u32("kv_lora", d.kv_lora)?,
            nope32: to_u32("nope", d.nope)?,
            rope32: to_u32("rope", d.rope)?,
            v32: to_u32("v", d.v)?,
            max_ctx32: to_u32("max_ctx", max_ctx)?,
            splits,
            rounds,
            absorb_grid: grid(W, &[("heads", d.heads)], &[("rows", rows)])?,
            split_grid: grid(
                W,
                &[("ceil(heads / MLA_HPB)", d.heads.div_ceil(MLA_HPB))],
                &[("splits", p), ("rows", rows)],
            )?,
            merge_grid: grid(W, &[("heads", d.heads)], &[("rows", rows)])?,
        })
    }

    /// The bytes and u32 sizes of an NVFP4 weight `[experts][rows][cols]` (`super::Nvfp4`).
    pub(super) struct Nvfp4W {
        pub packed_bytes: u64,
        pub scales_bytes: u64,
        pub global_bytes: u64,
        pub rows32: u32,
        pub cols32: u32,
        pub experts32: u32,
    }

    /// Two values per packed byte, one scale code per 16 values, one f32 global scale per expert;
    /// cols a non-zero multiple of 32 (cuda/nvfp4.cu reads pairs of groups, 16 bytes at a time).
    fn nvfp4_weight(
        w: &str,
        (packed, scales, global): (usize, usize, usize),
        (experts, rows, cols): (usize, usize, usize),
    ) -> Result<Nvfp4W> {
        if experts == 0 || rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
            return format_err(format!(
                "{w}: {experts}x{rows}x{cols}: experts and rows at least 1, cols a non-zero \
                 multiple of 32"
            ));
        }
        let n = product(
            w,
            "values",
            &[("experts", experts), ("rows", rows), ("cols", cols)],
        )?;
        if packed != n / 2 || scales != n / 16 || global != experts {
            return format_err(format!(
                "{w}: {packed} packed bytes, {scales} scales and {global} global scales for \
                 {experts}x{rows}x{cols}, expected {} {} {experts}",
                n / 2,
                n / 16
            ));
        }
        Ok(Nvfp4W {
            packed_bytes: bytes(w, "packed", &[("packed", packed)], 1)?,
            scales_bytes: bytes(w, "scales", &[("scales", scales)], 1)?,
            global_bytes: bytes(w, "global", &[("global", global)], F32)?,
            rows32: to_u32("rows", rows)?,
            cols32: to_u32("cols", cols)?,
            experts32: to_u32("experts", experts)?,
        })
    }

    pub(super) struct Nvfp4Dequant {
        pub w: Nvfp4W,
        pub out: Buf,
        pub bytes32: u32,
        pub expert_groups32: u32,
        pub grid: Grid,
    }

    /// out `[experts][rows][cols]` f32; one thread per packed byte.
    pub(super) fn nvfp4_dequant(
        lens: (usize, usize, usize),
        dims: (usize, usize, usize),
    ) -> Result<Nvfp4Dequant> {
        const W: &str = "nvfp4_dequant";
        let w = nvfp4_weight(W, lens, dims)?;
        let (experts, rows, cols) = dims;
        let groups = product(
            W,
            "expert groups",
            &[("rows", rows), ("cols / 16", cols / 16)],
        )?;
        Ok(Nvfp4Dequant {
            w,
            out: buf(
                W,
                "out",
                &[("experts", experts), ("rows", rows), ("cols", cols)],
                F32,
            )?,
            bytes32: to_u32("packed", lens.0)?,
            expert_groups32: to_u32("expert groups", groups)?,
            grid: grid(
                W,
                &[("ceil(packed / 256)", lens.0.div_ceil(256))],
                &[("1", 1)],
            )?,
        })
    }

    pub(super) struct Nvfp4Gemv {
        pub w: Nvfp4W,
        pub ids_bytes: u64,
        pub x_bytes: u64,
        pub y: Buf,
        pub group32: u32,
        pub rounds: usize,
        pub grid: Grid,
    }

    /// `slots` ids, x of `x` values in groups of `x_group` slots (`slots / x_group` rows of
    /// cols), y `[slots][rows]` in f32 or BF16; one row per warp, 8 per block.
    pub(super) fn nvfp4_gemv(
        lens: (usize, usize, usize),
        dims: (usize, usize, usize),
        (slots, x, x_group): (usize, usize, usize),
        f32_out: bool,
        rounds: usize,
    ) -> Result<Nvfp4Gemv> {
        const W: &str = "nvfp4_gemv";
        let w = nvfp4_weight(W, lens, dims)?;
        let (_, rows, cols) = dims;
        if slots == 0 || x_group == 0 || !slots.is_multiple_of(x_group) {
            return format_err(format!("{W}: {slots} slots in groups of {x_group}"));
        }
        let inputs = product(
            W,
            "x",
            &[("slots / x_group", slots / x_group), ("cols", cols)],
        )?;
        if x != inputs {
            return format_err(format!("{W}: x {x}, expected {inputs}"));
        }
        Ok(Nvfp4Gemv {
            w,
            ids_bytes: words(W, "slots", slots)?,
            x_bytes: bytes(W, "x", &[("x", x)], BF16)?,
            y: buf(
                W,
                "y",
                &[("slots", slots), ("rows", rows)],
                if f32_out { F32 } else { BF16 },
            )?,
            group32: to_u32("x_group", x_group)?,
            rounds,
            grid: grid(
                W,
                &[("ceil(rows / 8)", rows.div_ceil(8))],
                &[("slots", slots)],
            )?,
        })
    }

    pub(super) struct Nvfp4Gemm {
        pub w: Nvfp4W,
        pub x_bytes: u64,
        pub y: Buf,
        pub n32: u32,
        pub rounds: usize,
        pub grid: Grid,
    }

    /// x `[n][cols]` through one expert, y `[n][rows]` in f32 or BF16; tiles of 8 tokens.
    pub(super) fn nvfp4_gemm(
        lens: (usize, usize, usize),
        dims: (usize, usize, usize),
        (n, x): (usize, usize),
        f32_out: bool,
        rounds: usize,
    ) -> Result<Nvfp4Gemm> {
        const W: &str = "nvfp4_gemm";
        let w = nvfp4_weight(W, lens, dims)?;
        let (_, rows, cols) = dims;
        let inputs = product(W, "x", &[("n", n), ("cols", cols)])?;
        if n == 0 || x != inputs {
            return format_err(format!("{W}: x {x} for {n} tokens of {cols}"));
        }
        Ok(Nvfp4Gemm {
            w,
            x_bytes: bytes(W, "x", &[("x", x)], BF16)?,
            y: buf(
                W,
                "y",
                &[("n", n), ("rows", rows)],
                if f32_out { F32 } else { BF16 },
            )?,
            n32: to_u32("n", n)?,
            rounds,
            grid: grid(
                W,
                &[("ceil(rows / 8)", rows.div_ceil(8))],
                &[("ceil(n / 8)", n.div_ceil(8))],
            )?,
        })
    }

    /// Rows per group of the MLA prefill kernels (cuda/mla_prefill.cu: MLA_PF_ROWS).
    pub(super) const MLA_PF_ROWS: usize = 4;

    /// The decode's buffers and limits (`mla_decode`), the prefill's grids, and the row count.
    pub(super) struct MlaPrefill {
        pub base: MlaDecode,
        pub rows32: u32,
    }

    /// The arguments of `mla_decode`, for the prefill: the same limits and buffers; the grids
    /// of groups of MLA_PF_ROWS rows, the groups by blocks of heads along x and the splits along
    /// y for the split kernel, so the row count is bounded by the grid's x, not its y.
    pub(super) fn mla_prefill(
        (q, cache, w): (usize, usize, usize),
        d: super::MlaDims,
        (max_ctx, pos0, rows): (usize, u32, usize),
        splits: u32,
        rounds: usize,
    ) -> Result<MlaPrefill> {
        const W: &str = "mla_prefill";
        let dims_ok = d.heads > 0
            && d.kv_lora > 0
            && d.kv_lora.is_multiple_of(32)
            && d.kv_lora <= MLA_MAX_LORA
            && d.rope > 0
            && d.rope.is_multiple_of(2)
            && d.rope <= MLA_MAX_ROPE
            && (1..=MLA_MAX_DIM).contains(&d.nope)
            && (1..=MLA_MAX_DIM).contains(&d.v)
            && (1..=MLA_MAX_SPLITS).contains(&splits);
        if !dims_ok {
            return format_err(format!(
                "{W}: {d:?} with {splits} splits: kv_lora a multiple of 32 up to {MLA_MAX_LORA}, \
                 rope even up to {MLA_MAX_ROPE}, nope and v 1 to {MLA_MAX_DIM}, heads at least 1, \
                 splits 1 to {MLA_MAX_SPLITS}"
            ));
        }
        let qk = sum(W, "nope + rope", &[("nope", d.nope), ("rope", d.rope)])?;
        let width = sum(
            W,
            "kv_lora + rope",
            &[("kv_lora", d.kv_lora), ("rope", d.rope)],
        )?;
        let kvw = sum(W, "nope + v", &[("nope", d.nope), ("v", d.v)])?;
        let qn = product(
            W,
            "q",
            &[("rows", rows), ("heads", d.heads), ("nope + rope", qk)],
        )?;
        let cn = product(
            W,
            "cache",
            &[("max_ctx", max_ctx), ("kv_lora + rope", width)],
        )?;
        let wn = product(
            W,
            "wkv_b",
            &[
                ("heads", d.heads),
                ("nope + v", kvw),
                ("kv_lora", d.kv_lora),
            ],
        )?;
        let end = sum(W, "pos0 + rows", &[("pos0", widen(pos0)), ("rows", rows)])?;
        if rows == 0 || q != qn || cache != cn || w != wn || end > max_ctx {
            return format_err(format!(
                "{W}: q {q}, cache {cache}, wkv_b {w} for {rows} rows of {d:?}, cache of \
                 {max_ctx} positions, positions {pos0} to {end} (excluded)"
            ));
        }
        let p = widen(splits);
        let state = sum(
            W,
            "state",
            &[("MLA_STATE_HEAD", MLA_STATE_HEAD), ("kv_lora", d.kv_lora)],
        )?;
        let groups = ("ceil(rows / MLA_PF_ROWS)", rows.div_ceil(MLA_PF_ROWS));
        let base = MlaDecode {
            q_bytes: bytes(W, "q", &[("q", qn)], BF16)?,
            cache_bytes: bytes(W, "cache", &[("cache", cn)], BF16)?,
            w_bytes: bytes(W, "wkv_b", &[("wkv_b", wn)], BF16)?,
            q_lat_bytes: bytes(
                W,
                "q_lat",
                &[("rows", rows), ("heads", d.heads), ("kv_lora", d.kv_lora)],
                F32,
            )?,
            state_bytes: bytes(
                W,
                "state",
                &[
                    ("rows", rows),
                    ("heads", d.heads),
                    ("splits", p),
                    ("state", state),
                ],
                F32,
            )?,
            out: buf(
                W,
                "out",
                &[("rows", rows), ("heads", d.heads), ("v", d.v)],
                BF16,
            )?,
            heads32: to_u32("heads", d.heads)?,
            kv_lora32: to_u32("kv_lora", d.kv_lora)?,
            nope32: to_u32("nope", d.nope)?,
            rope32: to_u32("rope", d.rope)?,
            v32: to_u32("v", d.v)?,
            max_ctx32: to_u32("max_ctx", max_ctx)?,
            splits,
            rounds,
            absorb_grid: grid(W, &[("heads", d.heads)], &[groups])?,
            split_grid: grid(
                W,
                &[("ceil(heads / MLA_HPB)", d.heads.div_ceil(MLA_HPB)), groups],
                &[("splits", p)],
            )?,
            merge_grid: grid(W, &[("heads", d.heads)], &[groups])?,
        };
        Ok(MlaPrefill {
            base,
            rows32: to_u32("rows", rows)?,
        })
    }

    /// Keys per tile, heads per tile, the largest rope width and split count of the tensor-core
    /// MLA decode (cuda/mla_mma.cu: MLM_TILE, MLM_HEADS, MLM_MAX_ROPE, MLM_MAX_SPLITS); the
    /// latent, nope and value limits and the state's head are mla.cu's.
    pub(super) const MLM_TILE: u32 = 32;
    pub(super) const MLM_HEADS: usize = 16;
    pub(super) const MLM_MAX_ROPE: usize = 64;
    pub(super) const MLM_MAX_SPLITS: usize = 1024;

    pub(super) struct MlaDecodeMma {
        pub q_bytes: u64,
        pub cache_bytes: u64,
        pub w_bytes: u64,
        pub qa_bytes: u64,
        pub state_bytes: u64,
        pub out: Buf,
        pub heads32: u32,
        pub kv_lora32: u32,
        pub nope32: u32,
        pub rope32: u32,
        pub v32: u32,
        pub max_ctx32: u32,
        pub split_keys: u32,
        pub rounds: usize,
        pub absorb_grid: Grid,
        pub split_grid: Grid,
        pub merge_grid: Grid,
    }

    /// The arguments of `mla_decode` with splits of `split_keys` keys: rope a multiple of 16 up
    /// to MLM_MAX_ROPE (the k16 steps), split_keys a positive multiple of MLM_TILE with
    /// ceil(max_ctx / split_keys) at most MLM_MAX_SPLITS and max_ctx + split_keys in a u32.
    pub(super) fn mla_decode_mma(
        (q, cache, w): (usize, usize, usize),
        d: super::MlaDims,
        (max_ctx, pos0, rows): (usize, u32, usize),
        split: super::MlaSplit,
        rounds: usize,
    ) -> Result<MlaDecodeMma> {
        const W: &str = "mla_decode_mma";
        // One split size for the call: the rule's for its first and its last row.
        let first = sum(W, "pos0 + 1", &[("pos0", widen(pos0)), ("1", 1)])?;
        let last = sum(W, "pos0 + rows", &[("pos0", widen(pos0)), ("rows", rows)])?;
        let split_keys = split.keys(first);
        if split.keys(last) != split_keys {
            return format_err(format!(
                "{W}: rows of {first} to {last} keys take splits of {split_keys} and {} keys: \
                 one split size per call, the prefill's entry point takes several",
                split.keys(last)
            ));
        }
        let dims_ok = d.heads > 0
            && d.kv_lora > 0
            && d.kv_lora.is_multiple_of(32)
            && d.kv_lora <= MLA_MAX_LORA
            && d.rope > 0
            && d.rope.is_multiple_of(16)
            && d.rope <= MLM_MAX_ROPE
            && (1..=MLA_MAX_DIM).contains(&d.nope)
            && (1..=MLA_MAX_DIM).contains(&d.v)
            && split_keys > 0
            && split_keys.is_multiple_of(MLM_TILE);
        if !dims_ok {
            return format_err(format!(
                "{W}: {d:?} with splits of {split_keys} keys: kv_lora a multiple of 32 up to \
                 {MLA_MAX_LORA}, rope a multiple of 16 up to {MLM_MAX_ROPE}, nope and v 1 to \
                 {MLA_MAX_DIM}, heads at least 1, split_keys a positive multiple of {MLM_TILE}"
            ));
        }
        let qk = sum(W, "nope + rope", &[("nope", d.nope), ("rope", d.rope)])?;
        let width = sum(
            W,
            "kv_lora + rope",
            &[("kv_lora", d.kv_lora), ("rope", d.rope)],
        )?;
        let kvw = sum(W, "nope + v", &[("nope", d.nope), ("v", d.v)])?;
        let arow = sum(
            W,
            "3 kv_lora + rope",
            &[
                ("kv_lora", d.kv_lora),
                ("kv_lora", d.kv_lora),
                ("kv_lora", d.kv_lora),
                ("rope", d.rope),
            ],
        )?;
        let qn = product(
            W,
            "q",
            &[("rows", rows), ("heads", d.heads), ("nope + rope", qk)],
        )?;
        let cn = product(
            W,
            "cache",
            &[("max_ctx", max_ctx), ("kv_lora + rope", width)],
        )?;
        let wn = product(
            W,
            "wkv_b",
            &[
                ("heads", d.heads),
                ("nope + v", kvw),
                ("kv_lora", d.kv_lora),
            ],
        )?;
        let end = sum(W, "pos0 + rows", &[("pos0", widen(pos0)), ("rows", rows)])?;
        if rows == 0 || q != qn || cache != cn || w != wn || end > max_ctx {
            return format_err(format!(
                "{W}: q {q}, cache {cache}, wkv_b {w} for {rows} rows of {d:?}, cache of \
                 {max_ctx} positions, positions {pos0} to {end} (excluded)"
            ));
        }
        let sk = widen(split_keys);
        let splits = max_ctx.div_ceil(sk);
        let reach = sum(
            W,
            "max_ctx + split_keys",
            &[("max_ctx", max_ctx), ("split_keys", sk)],
        )?;
        if splits > MLM_MAX_SPLITS {
            return format_err(format!(
                "{W}: {splits} splits of {split_keys} keys over {max_ctx} positions, at most \
                 {MLM_MAX_SPLITS}"
            ));
        }
        to_u32("max_ctx + split_keys", reach)?;
        let state = sum(
            W,
            "state",
            &[("MLA_STATE_HEAD", MLA_STATE_HEAD), ("kv_lora", d.kv_lora)],
        )?;
        Ok(MlaDecodeMma {
            q_bytes: bytes(W, "q", &[("q", qn)], BF16)?,
            cache_bytes: bytes(W, "cache", &[("cache", cn)], BF16)?,
            w_bytes: bytes(W, "wkv_b", &[("wkv_b", wn)], BF16)?,
            qa_bytes: bytes(
                W,
                "qa",
                &[
                    ("rows", rows),
                    ("heads", d.heads),
                    ("3 kv_lora + rope", arow),
                ],
                BF16,
            )?,
            state_bytes: bytes(
                W,
                "state",
                &[
                    ("rows", rows),
                    ("heads", d.heads),
                    ("splits", splits),
                    ("state", state),
                ],
                F32,
            )?,
            out: buf(
                W,
                "out",
                &[("rows", rows), ("heads", d.heads), ("v", d.v)],
                BF16,
            )?,
            heads32: to_u32("heads", d.heads)?,
            kv_lora32: to_u32("kv_lora", d.kv_lora)?,
            nope32: to_u32("nope", d.nope)?,
            rope32: to_u32("rope", d.rope)?,
            v32: to_u32("v", d.v)?,
            max_ctx32: to_u32("max_ctx", max_ctx)?,
            split_keys,
            rounds,
            absorb_grid: grid(W, &[("heads", d.heads)], &[("rows", rows)])?,
            split_grid: grid(
                W,
                &[("ceil(heads / MLM_HEADS)", d.heads.div_ceil(MLM_HEADS))],
                &[("splits", splits), ("rows", rows)],
            )?,
            merge_grid: grid(W, &[("heads", d.heads)], &[("rows", rows)])?,
        })
    }

    /// The bytes of states one chunk of the tensor-core MLA prefill may take
    /// (refs/thresholds-ml3.json, kernel_mla_mma_prefill.order.state_budget_bytes).
    pub(super) const MLM_PF_STATE_BUDGET: u64 = 1_073_741_824;

    /// One launch of the prefill's three kernels: consecutive rows with one split size. The
    /// kernels take the key count of its last row as their max_ctx: every row of the chunk sees
    /// its own keys, and the chunk's states are ceil(keys / split_keys) per row and head.
    pub(super) struct MlmChunk {
        /// Byte offsets of its first row in q and in the output, of its first position in the
        /// positions buffer.
        pub q_at: u64,
        pub out_at: u64,
        pub pos_at: u64,
        pub keys32: u32,
        pub split_keys: u32,
        pub absorb_grid: Grid,
        pub split_grid: Grid,
        pub merge_grid: Grid,
    }

    pub(super) struct MlaPrefillMma {
        pub q_bytes: u64,
        pub cache_bytes: u64,
        pub w_bytes: u64,
        /// The A rows and the states of the largest chunk, reused by every chunk.
        pub qa_bytes: u64,
        pub state_bytes: u64,
        pub pos_bytes: u64,
        pub out: Buf,
        pub heads32: u32,
        pub kv_lora32: u32,
        pub nope32: u32,
        pub rope32: u32,
        pub v32: u32,
        /// The position of each chunk's first row.
        pub firsts: Vec<u32>,
        pub chunks: Vec<MlmChunk>,
        pub rounds: usize,
    }

    /// The arguments of `mla_decode_mma` for the rows of a prompt chunk, each row with the split
    /// size `split` gives its key count: chunks of consecutive rows with one split size, each
    /// within MLM_PF_STATE_BUDGET bytes of states and GRID_Y blocks along y, at most
    /// MLM_MAX_SPLITS splits per row.
    pub(super) fn mla_prefill_mma(
        (q, cache, w): (usize, usize, usize),
        d: super::MlaDims,
        (max_ctx, pos0, rows): (usize, u32, usize),
        split: super::MlaSplit,
        rounds: usize,
    ) -> Result<MlaPrefillMma> {
        const W: &str = "mla_prefill_mma";
        let fixed_ok = match split {
            super::MlaSplit::Keys(p) => p > 0 && p.is_multiple_of(MLM_TILE),
            super::MlaSplit::ByKeys => true,
        };
        let dims_ok = d.heads > 0
            && d.kv_lora > 0
            && d.kv_lora.is_multiple_of(32)
            && d.kv_lora <= MLA_MAX_LORA
            && d.rope > 0
            && d.rope.is_multiple_of(16)
            && d.rope <= MLM_MAX_ROPE
            && (1..=MLA_MAX_DIM).contains(&d.nope)
            && (1..=MLA_MAX_DIM).contains(&d.v)
            && fixed_ok;
        if !dims_ok {
            return format_err(format!(
                "{W}: {d:?} with {split:?}: kv_lora a multiple of 32 up to {MLA_MAX_LORA}, rope a \
                 multiple of 16 up to {MLM_MAX_ROPE}, nope and v 1 to {MLA_MAX_DIM}, heads at \
                 least 1, a split size a positive multiple of {MLM_TILE}"
            ));
        }
        let qk = sum(W, "nope + rope", &[("nope", d.nope), ("rope", d.rope)])?;
        let width = sum(
            W,
            "kv_lora + rope",
            &[("kv_lora", d.kv_lora), ("rope", d.rope)],
        )?;
        let kvw = sum(W, "nope + v", &[("nope", d.nope), ("v", d.v)])?;
        let arow = sum(
            W,
            "3 kv_lora + rope",
            &[
                ("kv_lora", d.kv_lora),
                ("kv_lora", d.kv_lora),
                ("kv_lora", d.kv_lora),
                ("rope", d.rope),
            ],
        )?;
        let qn = product(
            W,
            "q",
            &[("rows", rows), ("heads", d.heads), ("nope + rope", qk)],
        )?;
        let cn = product(
            W,
            "cache",
            &[("max_ctx", max_ctx), ("kv_lora + rope", width)],
        )?;
        let wn = product(
            W,
            "wkv_b",
            &[
                ("heads", d.heads),
                ("nope + v", kvw),
                ("kv_lora", d.kv_lora),
            ],
        )?;
        let end = sum(W, "pos0 + rows", &[("pos0", widen(pos0)), ("rows", rows)])?;
        if rows == 0 || q != qn || cache != cn || w != wn || end > max_ctx {
            return format_err(format!(
                "{W}: q {q}, cache {cache}, wkv_b {w} for {rows} rows of {d:?}, cache of \
                 {max_ctx} positions, positions {pos0} to {end} (excluded)"
            ));
        }
        let state = sum(
            W,
            "state",
            &[("MLA_STATE_HEAD", MLA_STATE_HEAD), ("kv_lora", d.kv_lora)],
        )?;
        let mut chunks = crate::sizes::host_vec::<MlmChunk>(W, "chunks", rows)?;
        let mut firsts = crate::sizes::host_vec::<u32>(W, "chunks", rows)?;
        let (mut qa_most, mut st_most) = (0u64, 0u64);
        let mut row = 0usize;
        while row < rows {
            let first = sum(W, "pos0 + row", &[("pos0", widen(pos0)), ("row", row)])?;
            let split_keys = split.keys(sum(W, "keys", &[("position", first), ("1", 1)])?);
            let sk = widen(split_keys);
            // Rows while they take the first row's split size and fit the grid and the budget.
            let (mut take, mut splits) = (0usize, 0usize);
            loop {
                let r = sum(W, "row + take", &[("row", row), ("take", take)])?;
                if r >= rows {
                    break;
                }
                let n = sum(W, "keys", &[("pos0", widen(pos0)), ("row", r), ("1", 1)])?;
                if split.keys(n) != split_keys {
                    break;
                }
                let ns = n.div_ceil(sk);
                if ns > MLM_MAX_SPLITS {
                    return format_err(format!(
                        "{W}: a row of {n} keys in splits of {split_keys} keys: {ns} splits, at \
                         most {MLM_MAX_SPLITS}"
                    ));
                }
                let more = sum(W, "take + 1", &[("take", take), ("1", 1)])?;
                let blocks = product(W, "splits x rows", &[("splits", ns), ("rows", more)])?;
                let st = bytes(
                    W,
                    "states",
                    &[
                        ("rows", more),
                        ("heads", d.heads),
                        ("splits", ns),
                        ("state", state),
                    ],
                    F32,
                )?;
                if take > 0 && (blocks > GRID_Y || st > MLM_PF_STATE_BUDGET) {
                    break;
                }
                take = more;
                splits = ns;
            }
            let keys = sum(
                W,
                "keys of the last row",
                &[("first", first), ("rows", take)],
            )?;
            to_u32(
                "keys + split_keys",
                sum(
                    W,
                    "keys + split_keys",
                    &[("keys", keys), ("split_keys", sk)],
                )?,
            )?;
            let qa = bytes(
                W,
                "qa",
                &[
                    ("rows", take),
                    ("heads", d.heads),
                    ("3 kv_lora + rope", arow),
                ],
                BF16,
            )?;
            let st = bytes(
                W,
                "state",
                &[
                    ("rows", take),
                    ("heads", d.heads),
                    ("splits", splits),
                    ("state", state),
                ],
                F32,
            )?;
            qa_most = qa_most.max(qa);
            st_most = st_most.max(st);
            let pos_at = bytes(W, "pos_at", &[("chunk", chunks.len())], WORD)?;
            chunks.push(MlmChunk {
                q_at: bytes(
                    W,
                    "q_at",
                    &[("row", row), ("heads", d.heads), ("nope + rope", qk)],
                    BF16,
                )?,
                out_at: bytes(
                    W,
                    "out_at",
                    &[("row", row), ("heads", d.heads), ("v", d.v)],
                    BF16,
                )?,
                pos_at,
                keys32: to_u32("keys", keys)?,
                split_keys,
                absorb_grid: grid(W, &[("heads", d.heads)], &[("rows", take)])?,
                split_grid: grid(
                    W,
                    &[("ceil(heads / MLM_HEADS)", d.heads.div_ceil(MLM_HEADS))],
                    &[("splits", splits), ("rows", take)],
                )?,
                merge_grid: grid(W, &[("heads", d.heads)], &[("rows", take)])?,
            });
            firsts.push(to_u32("position", first)?);
            row = sum(W, "row + take", &[("row", row), ("take", take)])?;
        }
        Ok(MlaPrefillMma {
            q_bytes: bytes(W, "q", &[("q", qn)], BF16)?,
            cache_bytes: bytes(W, "cache", &[("cache", cn)], BF16)?,
            w_bytes: bytes(W, "wkv_b", &[("wkv_b", wn)], BF16)?,
            qa_bytes: qa_most,
            state_bytes: st_most,
            pos_bytes: bytes(W, "positions", &[("chunks", chunks.len())], WORD)?,
            out: buf(
                W,
                "out",
                &[("rows", rows), ("heads", d.heads), ("v", d.v)],
                BF16,
            )?,
            heads32: to_u32("heads", d.heads)?,
            kv_lora32: to_u32("kv_lora", d.kv_lora)?,
            nope32: to_u32("nope", d.nope)?,
            rope32: to_u32("rope", d.rope)?,
            v32: to_u32("v", d.v)?,
            firsts,
            chunks,
            rounds,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::HostBacking;

    const PER_HEAD: DecodeAttention = DecodeAttention::PerHead;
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
        // 5 u32 out of a 16-byte slice: the second read is refused, before it takes a buffer
        // (it took its 20 bytes first).
        assert!(read_both::<f32, u32>(&f, (x, 16), (y, 5)).is_err());
        let (freed_now, left_now) = released();
        assert_eq!(
            freed_now - freed,
            64,
            "the first read's 64 bytes, zeroed before they are freed, and nothing of the refused read"
        );
        assert_eq!(left_now, left, "bytes left in a buffer freed");

        let (freed, _) = released();
        let (xs, ys) = read_both::<u32, u8>(&f, (x, 16), (y, 16)).unwrap();
        assert!(xs.iter().all(|&v| v == 0x5A5A_5A5A));
        assert_eq!(ys, [0x3C; 16]);
        assert_eq!(released().0, freed, "a result handed over is not zeroed");
    }

    /// The public helpers that size a host buffer from a caller's count refuse a count past the
    /// host before they take anything, where they panicked on the capacity or took the buffer
    /// first (the fourth audit's findings 3 and 7): a read of 2^61 u32 out of a
    /// 16-byte slice, and one of 2^20 (4 MiB taken, then refused); the chunks of a prefill of 2^59
    /// tokens one by one; the frequencies of a head of 2^62 dimensions.
    #[test]
    fn host_buffers_a_caller_sizes_are_refused_before_they_are_taken() {
        use std::panic::AssertUnwindSafe;
        let mut a = Arena::new();
        let y = a.alloc("y", 16, Class::ClientData).unwrap();
        let f = a.freeze(HostBacking::allocate).unwrap();
        let quiet = |what: &str, r: std::thread::Result<bool>| match r {
            Ok(true) => None,
            Ok(false) => Some(format!("{what}: accepted")),
            Err(_) => Some(format!("{what}: panicked")),
        };
        let mut faults = Vec::new();
        let (freed, _) = released();
        let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
            read_vec::<u32>(&f, y, 0, 1 << 61).is_err()
        }));
        faults.extend(quiet("read_vec of 2^61 u32", r));
        let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
            read_vec::<u32>(&f, y, 0, 1 << 20).is_err()
        }));
        faults.extend(quiet("read_vec of 2^20 u32", r));
        let taken = released().0 - freed;
        if taken != 0 {
            faults.push(format!("the refused reads took {taken} bytes first"));
        }
        let r = std::panic::catch_unwind(|| prefill_chunks(1 << 59, 1).is_err());
        faults.extend(quiet("prefill_chunks of 2^59 tokens", r));
        let r = std::panic::catch_unwind(|| inv_freq(1 << 62, 1e6).is_err());
        faults.extend(quiet("inv_freq of 2^62 dimensions", r));
        let yarn = Yarn {
            factor: 16.0,
            original_max_position_embeddings: 16_384,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: 1.0,
        };
        let r = std::panic::catch_unwind(|| yarn_inv_freq(1 << 62, 1e9, &yarn).is_err());
        faults.extend(quiet("yarn_inv_freq of 2^62 dimensions", r));
        let r = std::panic::catch_unwind(|| query_scales(0.1, 1, usize::MAX).is_err());
        faults.extend(quiet("query_scales of usize::MAX blocks", r));
        assert!(faults.is_empty(), "{}", faults.join("\n"));
        let named = [
            (
                read_vec::<u32>(&f, y, 0, 1 << 61).map(|_| ()),
                "read: n: n = 2305843009213693952 values of 4 bytes",
            ),
            (
                read_vec::<u32>(&f, y, 0, 5).map(|_| ()),
                "20 bytes at 0 exceed a 16-byte slice",
            ),
            (
                prefill_chunks(1 << 59, 1).map(|_| ()),
                "ceil(ctx / chunk) = 576460752303423488 values of 16 bytes",
            ),
            (
                inv_freq(1 << 62, 1e6).map(|_| ()),
                "head_dim / 2 = 2305843009213693952 values of 4 bytes",
            ),
            (
                yarn_inv_freq(1 << 62, 1e9, &yarn).map(|_| ()),
                "yarn_inv_freq: head_dim / 2: head_dim / 2 = 2305843009213693952 values of 4 bytes",
            ),
            (
                query_scales(0.1, 1, usize::MAX).map(|_| ()),
                "query_scales: blocks: blocks = 18446744073709551615 values of 4 bytes",
            ),
        ];
        for (r, text) in named {
            let e = r.unwrap_err().to_string();
            assert!(e.contains(text), "{e}");
        }
        // The counts that fit are served as before.
        assert_eq!(prefill_chunks(1000, 512).unwrap(), [(0, 512), (512, 488)]);
        assert_eq!(inv_freq(128, 1e6).unwrap().len(), 64);
        assert_eq!(yarn_inv_freq(128, 1e9, &yarn).unwrap().len(), 64);
        assert_eq!(query_scales(0.1, 16_384, 262_144).unwrap().len(), 16);
        assert_eq!(read_vec::<u32>(&f, y, 0, 4).unwrap().len(), 4);
    }

    /// Every launch grid an entry point takes is checked against the device's limits in its shape
    /// or its `*_args`, before anything is allocated and before the plan queries the driver
    /// (the fourth audit's findings 1 and 6), the refusal naming the parameter; so is
    /// a P the caller sets, a last-block merge on a group with no grouped kernel (finding 4) and a
    /// count of bytes read that overflows (finding 9). No GPU: the shapes compute sizes only.
    #[test]
    fn every_grid_and_merge_is_checked_in_the_shape() {
        let one = Heads {
            q_heads: 1,
            kv_heads: 1,
            head_dim: 128,
        };
        let wide = Heads {
            q_heads: 65_536,
            kv_heads: 8_192,
            head_dim: 128,
        };
        let desc = ChunkDesc {
            slot: 0,
            offset: 0,
            rows: 1,
        };
        let at = RowsAt {
            slots: 1,
            class: 65_536,
            layers: 1,
            layer: 0,
            spare_base: 0,
        };
        let zeros = vec![0u32; 65_536];
        let e = |r: Result<()>| r.err().map(|e| e.to_string());
        let cases: Vec<(&str, Option<String>, &[&str])> = vec![
            (
                "the audit's blind prefill chunk of 2^25 rows",
                e(shapes::prefill_batch_timed(
                    BatchPrefill::Blind,
                    one,
                    (64, 0, 1 << 25),
                    &[desc],
                    (1, 1),
                )
                .map(|_| ())),
                &["grid y: chunk / 64 = 524288"],
            ),
            (
                "the blind prefill",
                e(shapes::blind_chunk(
                    "attention_prefill_blind",
                    (1 << 22) * 128,
                    2 * 64 * 128,
                    desc,
                    0,
                    64,
                    one,
                )
                .map(|_| ())),
                &["grid y: chunk / 64 = 65536"],
            ),
            (
                "swiglu_rows of 65536 rows",
                e(shapes::swiglu("swiglu_rows", 2 * 65_536, 65_536).map(|_| ())),
                &["grid y: rows = 65536"],
            ),
            (
                "the per-row K/V write of 65536 rows",
                e(shapes::qk_norm_rope_kv_write_rows(
                    65_536 * 384,
                    128,
                    128,
                    65_536,
                    65_536,
                    one,
                    1e6,
                    at,
                )
                .map(|_| ())),
                &["grid y: rows = 65536"],
            ),
            (
                "the split-K decode at P = 65536",
                e(shapes::decode_split(
                    "attention_decode_split",
                    128,
                    128,
                    128,
                    1,
                    one,
                    (SplitMerge::Kernel, Some(65_536)),
                    &[],
                )
                .map(|_| ())),
                &["grid y: splits = 65536"],
            ),
            (
                "the split-K decode at P = 0",
                e(shapes::decode_split(
                    "attention_decode_split",
                    128,
                    128,
                    128,
                    1,
                    one,
                    (SplitMerge::Kernel, Some(0)),
                    &[],
                )
                .map(|_| ())),
                &["attention_decode_split: splits must be positive"],
            ),
            (
                "the audit's last-block merge for a group without a grouped kernel",
                e(shapes::decode_timed(
                    Heads { q_heads: 3, ..one },
                    (32_768, 1024, 1),
                    (DecodeAttention::SplitK, SplitMerge::LastBlock, None),
                    &[],
                )
                .map(|_| ())),
                &["attention_decode_timed: the last-block merge needs a grouped split-K kernel"],
            ),
            (
                "the last-block merge of the split decode",
                e(shapes::decode_split(
                    "attention_decode_split",
                    128,
                    128,
                    128,
                    1,
                    one,
                    (SplitMerge::LastBlock, None),
                    &[],
                )
                .map(|_| ())),
                &["the last-block merge needs a grouped split-K kernel"],
            ),
            (
                "the timed decode's bytes read past u64",
                e(shapes::decode_timed(
                    one,
                    (1, 1, 1 << 55),
                    (PER_HEAD, SplitMerge::Kernel, None),
                    &[],
                )
                .map(|_| ())),
                &["rounds = 36028797018963968", "kv bytes = 512"],
            ),
            (
                "the timed decode at P = 65536",
                e(shapes::decode_timed(
                    one,
                    (1, 1, 1),
                    (PER_HEAD, SplitMerge::Kernel, Some(65_536)),
                    &[],
                )
                .map(|_| ())),
                &["grid y: splits = 65536"],
            ),
            (
                "the audit's blind merge grid of 2^32 blocks",
                e(
                    shapes::decode_batch_timed(
                        BatchDecode::Blind,
                        wide,
                        128,
                        &[&zeros[..]],
                        (1, 1),
                    )
                    .map(|_| ()),
                ),
                &["grid x: slots = 65536 x q_heads = 65536"],
            ),
            (
                "the blind decode's merge grid of 2^32 blocks",
                e(shapes::decode_blind(
                    65_536 * wide.q_dim(),
                    65_536 * 2 * 128 * wide.kv_dim(),
                    65_536,
                    128,
                    wide,
                    None,
                )
                .map(|_| ())),
                &["grid x: slots = 65536 x q_heads = 65536"],
            ),
            (
                "the blind decode at P = 65536",
                e(shapes::decode_blind(128, 2 * 128 * 128, 1, 128, one, Some(65_536)).map(|_| ())),
                &["grid y: splits = 65536"],
            ),
            (
                "the session decode at P = 65536",
                e(
                    shapes::session_decode(128, 2 * 128 * 128, 2, 1, 2, 1, 1, one, Some(65_536))
                        .map(|_| ()),
                ),
                &["grid y: splits = 65536"],
            ),
            (
                "the session decode's grid of 2^31 blocks",
                e(shapes::session_decode(
                    (1 << 16) * (1 << 22),
                    1 << 30,
                    1,
                    1,
                    1,
                    1 << 16,
                    1 << 16,
                    Heads {
                        q_heads: 1 << 15,
                        kv_heads: 1 << 15,
                        head_dim: 128,
                    },
                    None,
                )
                .map(|_| ())),
                &["grid x: rows = 65536 x kv_heads = 32768"],
            ),
            (
                "the session prefill of 2^22 rows",
                e(
                    shapes::session_prefill((1 << 22) * 128, 2 * 128 * 128, 2, 1, 2, 1 << 22, one)
                        .map(|_| ()),
                ),
                &["grid y: rows_cap / 64 = 65536"],
            ),
            (
                "the decode states at P = 65536",
                e(shapes::decode_states(128, 2 * 128 * 128, 0, 128, one, 65_536).map(|_| ())),
                &["grid y: splits = 65536"],
            ),
            (
                "the rows of a prefill of 524296 positions",
                e(shapes::prefill_rows(
                    "attention_prefill_rows",
                    524_296 * 128,
                    524_296 * 128,
                    524_296 * 128,
                    524_296,
                    0,
                    one,
                    &[],
                )
                .map(|_| ())),
                &["grid y: ceil((t - pos0) / 8) = 65537"],
            ),
            (
                "the scalar prefill chunk of 524296 rows",
                e(shapes::prefill_chunk(
                    PrefillAttention::Scalar,
                    524_296 * 128,
                    524_296 * 128,
                    524_296 * 128,
                    524_296,
                    0,
                    one,
                )
                .map(|_| ())),
                &["grid y: ceil(rows / 8) = 65537"],
            ),
            (
                "the tensor-core prefill chunk of 2^22 + 1 rows",
                e(shapes::prefill_chunk(
                    PrefillAttention::Mma,
                    ((1 << 22) + 1) * 128,
                    ((1 << 22) + 1) * 128,
                    ((1 << 22) + 1) * 128,
                    (1 << 22) + 1,
                    0,
                    one,
                )
                .map(|_| ())),
                &["grid y: ceil(rows / 64) = 65537"],
            ),
            (
                "the MoE GEMV of 65536 slots",
                e(shapes::moe_gemv(64, (1, 8, 8), 65_536, 65_536 * 8, 1, true).map(|_| ())),
                &["grid y: slots = 65536"],
            ),
            (
                "the MoE combination of 65536 rows",
                e(shapes::moe_combine(65_536 * 8, 65_536, 8, 1).map(|_| ())),
                &["grid y: rows = 65536"],
            ),
            (
                "the MoE routing of 2^31 rows",
                e(shapes::moe_route(1 << 31, 1, 1).map(|_| ())),
                &["grid x: rows = 2147483648"],
            ),
        ];
        let mut faults = Vec::new();
        for (what, err, names) in &cases {
            match err {
                None => faults.push(format!("{what}: accepted")),
                Some(e) if names.iter().all(|n| e.contains(n)) => {}
                Some(e) => faults.push(format!("{what}: the refusal does not name {names:?}: {e}")),
            }
        }
        assert!(faults.is_empty(), "{}", faults.join("\n"));
        // The edges are served: 65535 blocks along y, P = 65535.
        assert!(shapes::swiglu("swiglu_rows", 2 * 65_535, 65_535).is_ok());
        assert!(shapes::decode_split(
            "attention_decode_split",
            128,
            128,
            128,
            1,
            one,
            (SplitMerge::Kernel, Some(65_535)),
            &[]
        )
        .is_ok());
        assert!(shapes::session_prefill(
            (1 << 22) * 128 - 64 * 128,
            2 * 128 * 128,
            2,
            1,
            2,
            (1 << 22) - 64,
            one
        )
        .is_ok());
        assert!(shapes::prefill_rows(
            "attention_prefill_rows",
            524_280 * 128,
            524_280 * 128,
            524_280 * 128,
            524_280,
            0,
            one,
            &[]
        )
        .is_ok());
        assert!(shapes::decode_timed(
            one,
            (1, 1, 1 << 30),
            (PER_HEAD, SplitMerge::LastBlock, None),
            &[]
        )
        .is_ok());
    }

    /// One refused size per entry point of `Kernels` that allocates: its shape,
    /// from the lengths of its inputs and the caller's sizes, refuses a size that overflows, or
    /// that does not fit the u32 or i32 its kernel or cuBLAS takes, with an error that names the
    /// parameter, where the entry point would have allocated, zeroed or launched with it. The
    /// audit's case first. No GPU: a shape computes sizes only.
    #[test]
    fn every_shape_refuses_a_size_past_its_type() {
        let one = Heads {
            q_heads: 1,
            kv_heads: 1,
            head_dim: 128,
        };
        let rows_at = |layers: usize| RowsAt {
            slots: 1,
            class: 1,
            layers,
            layer: 0,
            spare_base: 0,
        };
        let cache_at = CacheAt {
            layers: 1 << 60,
            max_ctx: 1,
            layer: 0,
            pos: 0,
        };
        let desc = ChunkDesc {
            slot: 0,
            offset: 0,
            rows: 1,
        };
        let e = |r: Result<()>| r.err().map(|e| e.to_string());
        let cases: Vec<(&str, Option<String>, &[&str])> = vec![
            (
                "qk_norm_rope_kv_write_rows, layers 2^54",
                e(shapes::qk_norm_rope_kv_write_rows(
                    384,
                    128,
                    128,
                    1,
                    1,
                    one,
                    1e6,
                    rows_at(1 << 54),
                )
                .map(|_| ())),
                &["layers = 18014398509481984"],
            ),
            (
                "qk_norm_rope_kv_write_rows, layers 2^24",
                e(shapes::qk_norm_rope_kv_write_rows(
                    384,
                    128,
                    128,
                    1,
                    1,
                    one,
                    1e6,
                    rows_at(1 << 24),
                )
                .map(|_| ())),
                &["slot_stride", "layers = 16777216", "u32"],
            ),
            (
                "embedding",
                e(shapes::embedding(0, 1 << 63).map(|_| ())),
                &["hidden = 9223372036854775808"],
            ),
            (
                "add_rmsnorm",
                e(shapes::add_rmsnorm(1 << 62, 1 << 62, 1 << 62).map(|_| ())),
                &["hidden 4611686018427387904 exceeds u32"],
            ),
            (
                "qk_norm_rope_kv_write",
                e(shapes::qk_norm_rope_kv_write(384, 128, 128, one, 1e6, cache_at).map(|_| ())),
                &["layers = 1152921504606846976"],
            ),
            (
                "rope_kv_write",
                e(shapes::rope_kv_write(384, one, 64, 1, 16_384, cache_at).map(|_| ())),
                &["rope_kv_write", "layers = 1152921504606846976"],
            ),
            (
                "rope_kv_write, a period past u32",
                e(shapes::rope_kv_write(
                    384,
                    one,
                    64,
                    1,
                    1 << 32,
                    CacheAt {
                        layers: 1,
                        ..cache_at
                    },
                )
                .map(|_| ())),
                &["scale_period 4294967296 exceeds u32"],
            ),
            (
                "gemv and gemm, a product",
                e(shapes::gemm(0, 1 << 33, 1 << 31, 1, 1, Out::Bf16).map(|_| ())),
                &["rows = 8589934592", "cols = 2147483648"],
            ),
            (
                "gemv and gemm, the i32 of cuBLAS",
                e(shapes::gemm(1 << 31, 1 << 31, 1, 1, 1, Out::Bf16).map(|_| ())),
                &["rows 2147483648 exceeds i32"],
            ),
            (
                "attention_decode and the split",
                e(shapes::decode("attention_decode", 128, 0, 0, 1 << 60, one).map(|_| ())),
                &["ctx = 1152921504606846976"],
            ),
            (
                "attention_decode_timed",
                e(shapes::decode_timed(
                    one,
                    (1 << 40, 1 << 20, 1),
                    (PER_HEAD, SplitMerge::Kernel, None),
                    &[],
                )
                .map(|_| ())),
                &["layers = 1048576", "ctx = 1099511627776"],
            ),
            (
                "attention_decode_blind",
                e(shapes::decode_blind(128, 0, 1, 1 << 56, one, None).map(|_| ())),
                &["class = 72057594037927936"],
            ),
            (
                "session_decode",
                e(
                    shapes::session_decode(128, 0, 0, 1 << 40, 1 << 40, 1, 1, one, None)
                        .map(|_| ()),
                ),
                &["lanes = 1099511627776", "table_stride = 1099511627776"],
            ),
            (
                "session_prefill",
                e(shapes::session_prefill(64 * 128, 0, 0, 1 << 40, 1 << 40, 64, one).map(|_| ())),
                &["lanes = 1099511627776", "table_stride = 1099511627776"],
            ),
            (
                "attention_decode_batch_timed, the blind slot stride",
                e(shapes::decode_batch_timed(
                    BatchDecode::Blind,
                    one,
                    128,
                    &[&[0][..]],
                    (1 << 17, 1),
                )
                .map(|_| ())),
                &["slot_stride", "layers = 131072", "u32"],
            ),
            (
                "attention_decode_batch_timed, a product",
                e(shapes::decode_batch_timed(
                    BatchDecode::SplitPerSlot,
                    one,
                    128,
                    &[&[0][..]],
                    (1 << 60, 1),
                )
                .map(|_| ())),
                &["layers = 1152921504606846976"],
            ),
            (
                "attention_decode_states",
                e(shapes::decode_states(128, 0, 0, 1 << 56, one, 1).map(|_| ())),
                &["class = 72057594037927936"],
            ),
            (
                "attention_prefill_rows and _at",
                e(
                    shapes::prefill_rows("attention_prefill_rows", 0, 0, 0, 1 << 60, 0, one, &[])
                        .map(|_| ()),
                ),
                &["t - pos0 = 1152921504606846976"],
            ),
            (
                "attention_prefill_chunk",
                e(
                    shapes::prefill_chunk(PrefillAttention::Mma, 128, 0, 0, 1 << 60, 0, one)
                        .map(|_| ()),
                ),
                &["max_ctx = 1152921504606846976"],
            ),
            (
                "attention_prefill_timed",
                e(shapes::prefill_timed(
                    PrefillAttention::Mma,
                    one,
                    1 << 40,
                    &[(0, 1)],
                    (1 << 20, 1),
                )
                .map(|_| ())),
                &["layers = 1048576", "ctx = 1099511627776"],
            ),
            (
                "attention_prefill_blind and _states",
                e(shapes::blind_chunk(
                    "attention_prefill_blind",
                    64 * 128,
                    0,
                    desc,
                    1 << 62,
                    64,
                    one,
                )
                .map(|_| ())),
                &["slots + 1 = 4611686018427387905"],
            ),
            (
                "attention_prefill_batch_timed, q of the chunk",
                e(shapes::prefill_batch_timed(
                    BatchPrefill::Blind,
                    one,
                    (64, 0, 1 << 56),
                    &[desc],
                    (1, 1),
                )
                .map(|_| ())),
                &["chunk = 72057594037927936"],
            ),
            (
                "attention_prefill_batch_timed, the blind slot stride",
                e(shapes::prefill_batch_timed(
                    BatchPrefill::Blind,
                    one,
                    (64, 0, 64),
                    &[desc],
                    (1 << 18, 1),
                )
                .map(|_| ())),
                &["slot_stride", "layers = 262144", "u32"],
            ),
            (
                "swiglu",
                e(shapes::swiglu("swiglu", 1 << 62, 1).map(|_| ())),
                &["inter 2305843009213693952 exceeds u32"],
            ),
            (
                "swiglu_rows",
                e(shapes::swiglu("swiglu_rows", 2, 1 << 63).map(|_| ())),
                &["rows = 9223372036854775808"],
            ),
            (
                "moe_route",
                e(shapes::moe_route(1 << 62, 1, 1).map(|_| ())),
                &["logits = 4611686018427387904"],
            ),
            (
                "moe_gemv",
                e(shapes::moe_gemv(0, (1 << 40, 1 << 40, 8), 1, 8, 1, true).map(|_| ())),
                &["experts = 1099511627776", "rows = 1099511627776"],
            ),
            (
                "moe_combine",
                e(shapes::moe_combine(0, 2, usize::MAX, 1).map(|_| ())),
                &["hidden = 18446744073709551615"],
            ),
            (
                "moe_combine_dense",
                e(shapes::moe_combine_dense(0, 1, 1, usize::MAX, 2, 1).map(|_| ())),
                &["experts = 2", "hidden = 18446744073709551615"],
            ),
            (
                "moe_ffn_dense",
                e(shapes::moe_ffn_dense(0, 0, 0, 1, 1, 1, 8, 1 << 40, 1 << 40, 1).map(|_| ())),
                &["experts = 1099511627776", "inter = 1099511627776"],
            ),
            (
                "argmax",
                e(shapes::argmax(1 << 62).map(|_| ())),
                &["logits = 4611686018427387904"],
            ),
            (
                "the K/V write's launch",
                e(kv_rows_args(1, one, 1, 1, 1 << 32, 0).map(|_| ())),
                &["slot_stride 4294967296 exceeds u32"],
            ),
            (
                "the blind prefill's launch",
                e(prefill_blind_args(1 << 38, one, 0, 64, 1 << 14).map(|_| ())),
                &["grid y: chunk / 64 = 4294967296"],
            ),
        ];
        let mut faults = Vec::new();
        for (what, err, names) in &cases {
            match err {
                None => faults.push(format!("{what}: accepted")),
                Some(e) if names.iter().all(|n| e.contains(n)) => {}
                Some(e) => faults.push(format!("{what}: the refusal does not name {names:?}: {e}")),
            }
        }
        assert!(faults.is_empty(), "{}", faults.join("\n"));
    }

    /// The same shapes serve the sizes that fit: the bytes, counts and u32 the entry points then
    /// take are the products they took before these checks.
    #[test]
    fn the_shapes_serve_sizes_that_fit() {
        let h = Heads {
            q_heads: 32,
            kv_heads: 8,
            head_dim: 128,
        };
        let at = RowsAt {
            slots: 3,
            class: 256,
            layers: 4,
            layer: 2,
            spare_base: 0,
        };
        let width = 32 * 128 + 2 * 8 * 128;
        let s = shapes::qk_norm_rope_kv_write_rows(5 * width, 128, 128, 5, 5, h, 1e6, at).unwrap();
        let stride = 4 * 2 * 256 * 1024;
        assert_eq!(s.cache.n, 4 * stride);
        assert_eq!(s.cache.bytes, 8 * stride as u64);
        assert_eq!(s.layer_at, (2 * 2 * 256 * 1024 * 2) as u64);
        assert_eq!((s.q.n, s.q.bytes), (5 * 4096, 2 * 5 * 4096));
        assert_eq!(s.args, kv_rows_args(5, h, 3, 256, stride, 0).unwrap());
        let d = shapes::decode_batch_timed(BatchDecode::Blind, h, 256, &[&[0, 0, 0][..]], (4, 1))
            .unwrap();
        assert_eq!(d.slot_stride, stride);
        assert_eq!(d.kv_bytes, (3 * stride * 2) as u64);
        assert_eq!(d.layer_k.at(3).unwrap(), (3 * 2 * 256 * 1024 * 2) as u64);
        assert_eq!(
            d.layer_v.at_from(d.slot_kv.at(2).unwrap(), 1).unwrap(),
            (2 * stride * 2 + (2 + 1) * 256 * 1024 * 2) as u64
        );
        let c = shapes::prefill_chunk(
            PrefillAttention::Mma,
            70 * 4096,
            4000 * 1024,
            4000 * 1024,
            4000,
            100,
            h,
        )
        .unwrap();
        assert_eq!(
            (c.q.n, c.out.n, c.guard_n, c.guard_at),
            (70 * 4096, 134 * 4096, 64 * 4096, 2 * 70 * 4096)
        );
        assert_eq!(c.seen, 170 * 1024);
        let g = shapes::gemm(6 * 10, 6, 10, 3 * 10, 3, Out::F32).unwrap();
        assert_eq!(
            (g.w_bytes, g.x_bytes, g.y.bytes, g.y.len),
            (120, 60, 72, 72)
        );
        // Ministral 3's K/V write: the cache of qk_norm_rope_kv_write, the tables as given.
        let cache_at = CacheAt {
            layers: 4,
            max_ctx: 256,
            layer: 2,
            pos: 7,
        };
        let r = shapes::rope_kv_write(width, h, 64, 3, 16_384, cache_at).unwrap();
        let n = shapes::qk_norm_rope_kv_write(width, 128, 128, h, 1e9, cache_at).unwrap();
        let plane = 256 * 1024 * 2;
        assert_eq!(
            (r.cache.len, r.cache.bytes),
            (4 * 2 * plane, (4 * 2 * plane) as u64)
        );
        assert_eq!(
            (r.k_off, r.v_off),
            ((2 * 2 * plane) as u64, (5 * plane) as u64)
        );
        assert_eq!(r.k_row, 2 * 2 * plane + 7 * 2048..2 * 2 * plane + 8 * 2048);
        assert_eq!((r.cache, r.k_off, r.v_off), (n.cache, n.k_off, n.v_off));
        assert_eq!((r.k_row.clone(), r.v_row.clone()), (n.k_row, n.v_row));
        assert_eq!((r.q, r.qkv_bytes), (n.q, n.qkv_bytes));
        assert_eq!((r.inv_bytes, r.scale_bytes), (256, 12));
        assert_eq!(r.grid.dims(), (40, 1));
        assert_eq!(
            (r.qh, r.kvh, r.pos32, r.max_ctx32, r.period32, r.scales32),
            (32, 8, 7, 256, 16_384, 3)
        );
    }

    /// The positions a session entry point serves: a row of a request below its
    /// lane's capacity, a chunk that ends on it at the latest and holds at most the rows of q;
    /// rows and chunks with no request at any position.
    #[test]
    fn positions_past_a_lanes_capacity_are_refused() {
        let cap = 2 * SESSION_PAGE as u32;
        let e = |r: Result<()>| r.unwrap_err().to_string();
        assert!(check_positions("d", &[0, 1], &[cap - 1, 0], 2, 2).is_ok());
        for pos in [cap, cap + 1, u32::MAX] {
            let err = e(check_positions("d", &[1, 0], &[0, pos], 2, 2));
            assert!(
                err.contains("row_pos") && err.contains("capacity of 256"),
                "{err}"
            );
        }
        for lane in [2, SESSION_NO_LANE] {
            assert!(check_positions("d", &[lane], &[u32::MAX], 2, 2).is_ok());
        }
        for desc in [
            [0, cap - 64, 64, 1],
            [0, 0, 64, 0],
            [5, u32::MAX, 999, 1],
            [0, u32::MAX, 0, 1],
        ] {
            check_chunk("p", desc, 1, 2, 64).unwrap_or_else(|err| panic!("{desc:?}: {err}"));
        }
        for desc in [[0, cap - 63, 64, 1], [0, cap, 1, 1], [0, u32::MAX, 64, 1]] {
            let err = e(check_chunk("p", desc, 1, 2, 64));
            assert!(
                err.contains("desc") && err.contains("capacity of 256"),
                "{desc:?}: {err}"
            );
        }
        let err = e(check_chunk("p", [0, 0, 65, 1], 1, 2, 64));
        assert!(
            err.contains("desc") && err.contains("64 rows of q"),
            "{err}"
        );
    }

    /// `check_capacity` at its edge: 2^25 - 1 pages of 128 positions (2^32 - 128 positions) fit
    /// a u32; 2^25 pages (2^32 positions, 0 modulo 2^32) and more do not, and the refusal names
    /// `table_stride`.
    #[test]
    fn a_table_capacity_past_u32_is_refused() {
        let edge = (u32::MAX as usize + 1) / SESSION_PAGE;
        assert_eq!(edge, 33_554_432);
        for fits in [0, 1, 320, edge - 1] {
            check_capacity("t", fits).unwrap_or_else(|e| panic!("table_stride {fits}: {e}"));
        }
        for past in [
            edge,
            edge + 1,
            u32::MAX as usize,
            u32::MAX as usize + 1,
            usize::MAX,
        ] {
            let e = check_capacity("t", past)
                .expect_err("a capacity past u32 accepted")
                .to_string();
            assert!(e.contains(&format!("table_stride {past}")), "{e}");
        }
    }

    /// `kv_rows_args`, the check of the blind batch's per-row K/V write (`launch_kv_write_rows`),
    /// refuses a geometry whose [q; k; v] row does not fit the u32 the kernel indexes it with, as
    /// `Heads::check_packed` does for the other K/V writes: 33 554 430 q heads of 128 and 3 kv
    /// heads pass `Heads::check` (q_dim 2^32 - 256, kv_dim 384), and their row of 2^32 + 512
    /// values wraps. The edge: a row of 2^32 values
    /// is refused, one of 2^32 - 128, the largest a head_dim of 128 can make below 2^32, passes
    /// (2^32 - 1 is no multiple of 128). The refusal comes from the arguments, before any launch.
    #[test]
    fn kv_rows_args_refuses_a_packed_row_past_u32() {
        let heads = |q_heads, kv_heads| Heads {
            q_heads,
            kv_heads,
            head_dim: 128,
        };
        let h = heads(33_554_430, 3);
        h.check().expect("q_dim and kv_dim each fit a u32");
        let e = kv_rows_args(1, h, 1, 1, 768, 0)
            .expect_err("a row of 2^32 + 512 values")
            .to_string();
        assert!(
            e.contains("K/V write rows") && e.contains("[q; k; v]"),
            "{e}"
        );
        // q_dim + 2 kv_dim = 2^32: refused.
        let e = kv_rows_args(1, heads((1 << 25) - 2, 1), 1, 1, 256, 0)
            .expect_err("a row of 2^32 values")
            .to_string();
        assert!(e.contains("[q; k; v]"), "{e}");
        // q_dim + 2 kv_dim = 2^32 - 128: served.
        let a = kv_rows_args(1, heads((1 << 25) - 3, 1), 1, 1, 256, 0).expect("2^32 - 128");
        assert_eq!((a.qh, a.kvh), ((1 << 25) - 3, 1));
    }
}

#[cfg(test)]
mod go1_shapes {
    use super::shapes::*;
    use super::{CacheAt, Heads};

    #[test]
    fn mxfp4_sizes_of_gpt_oss_20b_experts() {
        // gate_up: blocks [32][5760][90][16], scales [32][5760][90]; down: [32][2880][90][16].
        let g = go_moe_gemv_mxfp4(
            (32, 5760, 2880),
            (32 * 5760 * 90 * 16, 32 * 5760 * 90, 32 * 5760),
            4,
            2880,
            4,
            true,
        )
        .unwrap();
        assert_eq!(g.w.scales_bytes, 16_588_800);
        assert_eq!(g.w.blocks_bytes, 265_420_800);
        assert_eq!(g.grid.dims(), (720, 4));
        assert!(go_gemm_mxfp4(
            (32, 2880, 2880),
            (32 * 2880 * 90 * 16, 32 * 2880 * 90, 32 * 2880),
            1,
            2880
        )
        .is_ok());
    }

    #[test]
    fn mxfp4_refuses_a_wrong_count_or_a_partial_block() {
        assert!(go_mxfp4_dequant(15, 1).is_err());
        assert!(go_mxfp4_dequant(16, 2).is_err());
        assert!(go_mxfp4_dequant(0, 0).is_err());
        let d = go_mxfp4_dequant(32, 2).unwrap();
        assert_eq!((d.out.n, d.blocks32, d.grid.dims()), (64, 2, (1, 1)));
        assert!(go_gemm_mxfp4((1, 1, 48), (32, 2, 1), 1, 48).is_err());
    }

    #[test]
    fn gemv_refuses_x_bias_and_groups_that_do_not_match() {
        let d = (2, 8, 64);
        let w = (2 * 8 * 2 * 16, 2 * 8 * 2, 2 * 8);
        assert!(go_moe_gemv_mxfp4(d, w, 4, 4 * 64, 1, true).is_ok());
        assert!(go_moe_gemv_mxfp4(d, w, 4, 64, 4, true).is_ok());
        assert!(go_moe_gemv_mxfp4(d, w, 4, 2 * 64, 4, true).is_err());
        assert!(go_moe_gemv_mxfp4(d, w, 4, 4 * 64, 3, true).is_err());
        assert!(go_moe_gemv_mxfp4(d, (w.0, w.1, 8), 4, 4 * 64, 1, true).is_err());
        let g = go_moe_gemv_mxfp4(d, w, 4, 4 * 64, 1, false).unwrap();
        assert_eq!((g.y.n, g.y.bytes, g.grid.dims()), (32, 64, (1, 4)));
    }

    #[test]
    fn gemm_grid_covers_partial_tiles() {
        let d = (1, 2880, 2880);
        let w = (2880 * 90 * 16, 2880 * 90, 2880);
        let g = go_gemm_mxfp4(d, w, 13, 13 * 2880).unwrap();
        assert_eq!(g.grid.dims(), (360, 2));
        assert!(go_gemm_mxfp4(d, w, 0, 0).is_err());
        assert!(go_gemm_mxfp4(d, w, 13, 12 * 2880).is_err());
    }

    #[test]
    fn mma_grid_holds_every_slot_and_tile_of_tokens() {
        // gate_up of gpt-oss: 5760 rows, 2880 columns; 128 experts.
        let d = (128, 5760, 2880);
        let w = (128 * 5760 * 90 * 16, 128 * 5760 * 90, 128 * 5760);
        // The decode: 4 slots of one token sharing x.
        let g = go_moe_mma_mxfp4(d, w, (4, 1, 2880, 4), 0).unwrap();
        assert_eq!((g.grid.dims(), g.y.n, g.n32), ((90, 4), 4 * 5760, 1));
        // A chunk of 1024 tokens through one expert, then through every expert.
        let g = go_moe_mma_mxfp4(d, w, (1, 1024, 1024 * 2880, 1), 3).unwrap();
        assert_eq!((g.grid.dims(), g.y.n, g.rounds), ((90, 16), 1024 * 5760, 3));
        let g = go_moe_mma_mxfp4(d, w, (128, 1024, 1024 * 2880, 128), 0).unwrap();
        assert_eq!(g.grid.dims(), (90, 128 * 16));
        // 65 tokens take two tiles; a partial block of rows takes one block.
        let g = go_moe_mma_mxfp4(
            (5, 77, 480),
            (5 * 77 * 15 * 16, 5 * 77 * 15, 5 * 77),
            (2, 65, 2 * 65 * 480, 1),
            0,
        )
        .unwrap();
        assert_eq!(g.grid.dims(), (2, 4));
        for bad in [
            (0, 1, 0, 1),
            (4, 0, 0, 4),
            (4, 1, 2880, 3),
            (4, 1, 2 * 2880, 4),
            (4, 2, 4 * 2880, 1),
            (4, 1, 2880, 0),
        ] {
            assert!(go_moe_mma_mxfp4(d, w, bad, 0).is_err(), "{bad:?}");
        }
        assert!(go_moe_mma_mxfp4(d, (w.0, w.1, 5760), (4, 1, 2880, 4), 0).is_err());
        assert!(go_moe_mma_mxfp4((1, 8, 48), (8 * 24, 8 * 2, 8), (1, 1, 48, 1), 0).is_err());
        // More tiles than the grid's y holds.
        assert!(go_moe_mma_mxfp4(d, w, (128, 65536, 65536 * 2880, 128), 0).is_err());
    }

    #[test]
    fn swiglu_and_bias_split_rows() {
        let s = go_swiglu_clamped(3 * 2 * 2880, 3).unwrap();
        assert_eq!(
            (s.out.n, s.inter32, s.grid.dims()),
            (3 * 2880, 2880, (12, 3))
        );
        assert!(go_swiglu_clamped(3 * 2880 + 2, 2).is_err());
        let b = go_bias_add(5 * 4103, 4103).unwrap();
        assert_eq!((b.out.n, b.grid.dims()), (5 * 4103, (17, 5)));
        assert!(go_bias_add(10, 3).is_err());
    }

    #[test]
    fn sink_attention_checks_cache_sinks_and_positions() {
        let kv = 320 * 8 * 64;
        let s = go_sink_attention((60 * 64 * 64, kv, kv, 64), (64, 8), 320, 100, 60).unwrap();
        assert_eq!(s.grid.dims(), (64, 60));
        // The last query at 319 is the last cache row; one more is refused.
        assert!(go_sink_attention((64 * 64, kv, kv, 64), (64, 8), 320, 319, 1).is_ok());
        assert!(go_sink_attention((64 * 64, kv, kv, 64), (64, 8), 320, 320, 1).is_err());
        assert!(go_sink_attention((64 * 64, kv, kv, 63), (64, 8), 320, 0, 1).is_err());
        assert!(go_sink_attention((64 * 64, 1, 1, 64), (64, 8), 320, 0, 1).is_err());
        let kv7 = 320 * 7 * 64;
        assert!(go_sink_attention((64 * 64, kv7, kv7, 64), (64, 7), 320, 0, 1).is_err());
        assert!(go_sink_attention((64 * 64, kv, kv, 64), (64, 8), 320, u32::MAX, 1).is_err());
    }

    #[test]
    fn sink_split_takes_1_to_1024_splits() {
        let s = go_sink_split(64, 8).unwrap();
        assert_eq!(
            (s.split_grid.dims(), s.merge_grid.dims()),
            ((64, 8), (64, 1))
        );
        assert_eq!(s.state_bytes, 64 * 8 * 68 * 4);
        assert!(go_sink_split(64, 1024).is_ok());
        assert!(go_sink_split(64, 0).is_err());
        assert!(go_sink_split(64, 1025).is_err());
    }

    /// A query position whose last tile of 128 keys, or the one-pass kernel's stride of 256 keys,
    /// would wrap the kernels' u32: refused by the shape (the audit's scenario: max_ctx 2^32 - 1,
    /// pos0 2^32 - 2), one step inside the bound accepted.
    #[test]
    fn sink_attention_refuses_a_cache_whose_tiles_wrap_u32() {
        let top = u32::MAX as usize;
        let kv = |ctx: usize| ctx * 8 * 64;
        assert!(go_sink_attention(
            (64 * 64, kv(top), kv(top), 64),
            (64, 8),
            top,
            u32::MAX - 1,
            1
        )
        .is_err());
        let last = top - 255;
        assert!(go_sink_attention(
            (64 * 64, kv(last + 1), kv(last + 1), 64),
            (64, 8),
            last + 1,
            (last - 1) as u32,
            1
        )
        .is_err());
        assert!(go_sink_attention(
            (64 * 64, kv(last), kv(last), 64),
            (64, 8),
            last,
            (last - 1) as u32,
            1
        )
        .is_ok());
    }

    #[test]
    fn sink_split_by_rows_takes_rows_times_heads_blocks() {
        let s = go_sink_split_rows(64, 129, 13).unwrap();
        assert_eq!(
            (s.split_grid.dims(), s.merge_grid.dims(), s.rows32),
            ((129 * 64, 13), (64, 129), 129)
        );
        assert_eq!(s.state_bytes, 129 * 64 * 13 * 68 * 4);
        let one = go_sink_split(64, 13).unwrap();
        assert_eq!(
            (one.split_grid.dims(), one.merge_grid.dims(), one.rows32),
            ((64, 13), (64, 1), 1)
        );
        assert!(go_sink_split_rows(64, 0, 13).is_err());
        assert!(go_sink_split_rows(64, 65_536, 13).is_err());
        assert!(go_sink_split_rows(64, 1, 0).is_err());
    }

    #[test]
    fn rope_kv_write_hd64_takes_head_dim_64_only() {
        let h = Heads {
            q_heads: 64,
            kv_heads: 8,
            head_dim: 64,
        };
        let at = CacheAt {
            layers: 2,
            max_ctx: 4096,
            layer: 1,
            pos: 4095,
        };
        let width = (64 + 2 * 8) * 64;
        let s = rope_kv_write_hd64(width, h, 32, at).unwrap();
        assert_eq!((s.scales32, s.period32), (1, 1));
        assert_eq!(s.q.n, 64 * 64);
        assert!(
            rope_kv_write_hd64(width, h, 64, at).is_err(),
            "32 frequencies"
        );
        let h128 = Heads { head_dim: 128, ..h };
        assert!(rope_kv_write_hd64(2 * width, h128, 64, at).is_err());
        assert!(
            rope_kv_write(width, h, 32, 1, 1, at).is_err(),
            "the head_dim 128 kernel"
        );
    }

    /// kv_dim = kv_heads x 64 past u32: the attention kernels step a cache row by it in u32, so
    /// it would wrap and two positions would read one row. Refused by the shape of the four entry
    /// points of those kernels (one-pass and split-K, decode and prefill), in the audit's
    /// scenario of 2026-12-20 (67 108 864 q and kv heads, max_ctx 2, the query at 1) and at two
    /// rows; one kv head fewer is accepted. The split's own shape takes these heads: the
    /// refusal is the attention shape's.
    #[test]
    fn sink_attention_refuses_a_kv_dim_past_u32() {
        let shape = |heads: usize, pos0: u32, rows: usize| {
            let (q, kv) = (rows * heads * 64, 2 * heads * 64);
            go_sink_attention((q, kv, kv, heads), (heads, heads), 2, pos0, rows)
        };
        let over = 1usize << 26;
        for (pos0, rows) in [(1, 1), (0, 2)] {
            match shape(over, pos0, rows) {
                Ok(_) => panic!("kv_dim 2^32 accepted at {pos0}, {rows} rows"),
                Err(e) => assert!(e.to_string().contains("kv_dim"), "{e}"),
            }
            let s = shape(over - 1, pos0, rows).expect("kv_dim 2^32 - 64");
            assert_eq!((s.kv_heads32, s.rows32), (over as u32 - 1, rows as u32));
        }
        assert!(go_sink_split_rows(over, 1, 1).is_ok());
    }

    /// The dequantization bounds its threads by n_blocks x 16 bytes, a u32: 2^28 blocks would
    /// wrap it to 0 and leave every block unwritten. Refused; one block fewer accepted.
    #[test]
    fn mxfp4_dequant_refuses_block_bytes_past_u32() {
        let over = 1usize << 28;
        match go_mxfp4_dequant(over * 16, over) {
            Ok(_) => panic!("2^32 block bytes accepted"),
            Err(e) => assert!(e.to_string().contains("block bytes"), "{e}"),
        }
        let d = go_mxfp4_dequant((over - 1) * 16, over - 1).unwrap();
        assert_eq!((d.blocks32, d.grid.dims()), (over as u32 - 1, (1 << 24, 1)));
    }

    /// The split kernel takes its row and head from blockIdx.x (r x q_heads <= blockIdx.x): the
    /// grid's x, rows x q_heads, at most CUDA's 2^31 - 1, bounds both. At the edge and one past it.
    #[test]
    fn sink_split_holds_rows_times_heads_within_the_grid_x() {
        let most = crate::sizes::GRID_X;
        assert_eq!(
            go_sink_split_rows(most, 1, 1).unwrap().split_grid.dims(),
            (most as u32, 1)
        );
        assert!(go_sink_split_rows(1 << 30, 2, 1).is_err());
        assert_eq!(
            go_sink_split_rows((1 << 30) - 1, 2, 1)
                .unwrap()
                .split_grid
                .dims(),
            (most as u32 - 1, 1)
        );
    }

    /// The K/V write reads k at q_dim + kv_head x 64 and v past it in u32: its shape checks the
    /// row of [q; k; v] at head_dim 128, twice the kernel's, so (q + 2 kv) x 64 stays below 2^31.
    /// At that bound and one past it.
    #[test]
    fn rope_kv_write_hd64_holds_the_packed_row_within_u32() {
        let at = CacheAt {
            layers: 1,
            max_ctx: 1,
            layer: 0,
            pos: 0,
        };
        let h = |q_heads: usize| Heads {
            q_heads,
            kv_heads: 1,
            head_dim: 64,
        };
        // (q + 2) x 128 = 2^32: refused.
        let q = (1usize << 25) - 2;
        match rope_kv_write_hd64((q + 2) * 64, h(q), 32, at) {
            Ok(_) => panic!("a packed row of 2^32 at head_dim 128 accepted"),
            Err(e) => assert!(e.to_string().contains("[q; k; v]"), "{e}"),
        }
        let s = rope_kv_write_hd64((q + 1) * 64, h(q - 1), 32, at).unwrap();
        assert_eq!((s.qh, s.kvh), (q as u32 - 1, 1));
    }

    /// The MXFP4 GEMV and GEMM take their row as blockIdx.x x 8 + warp, within u32 for rows within
    /// u32 (the grid holds ceil(rows / 8) blocks along x), and the GEMM its first token as
    /// blockIdx.y x 8, within its grid's y. Each at the edge and one past it.
    #[test]
    fn mxfp4_gemv_and_gemm_hold_their_rows_and_tokens_within_u32() {
        let top = u32::MAX as usize;
        // One expert of `rows` rows of 32 columns: one block of 16 bytes per row.
        let w = |rows: usize| (rows * 16, rows, rows);
        let g = go_moe_gemv_mxfp4((1, top, 32), w(top), 1, 32, 1, true).unwrap();
        assert_eq!((g.rows32, g.grid.dims()), (u32::MAX, (1 << 29, 1)));
        assert!(go_moe_gemv_mxfp4((1, top + 1, 32), w(top + 1), 1, 32, 1, true).is_err());
        assert_eq!(
            go_gemm_mxfp4((1, top, 32), w(top), 1, 32).unwrap().rows32,
            u32::MAX
        );
        assert!(go_gemm_mxfp4((1, top + 1, 32), w(top + 1), 1, 32).is_err());
        let n = 8 * 65_535;
        assert_eq!(
            go_gemm_mxfp4((1, 8, 32), w(8), n, n * 32)
                .unwrap()
                .grid
                .dims(),
            (1, 65_535)
        );
        assert!(go_gemm_mxfp4((1, 8, 32), w(8), n + 1, (n + 1) * 32).is_err());
    }

    /// The MXFP4 MMA counts tiles of 64 tokens as (n + 63) / 64 in u32: its grid's y, slots x
    /// ceil(n / 64), keeps n within 64 x 65 535. At the edge and one past it.
    #[test]
    fn mxfp4_mma_holds_its_tokens_within_the_grid_y() {
        let (d, w) = ((1, 64, 32), (64 * 16, 64, 64));
        let n = 64 * 65_535;
        let g = go_moe_mma_mxfp4(d, w, (1, n, n * 32, 1), 0).unwrap();
        assert_eq!((g.n32, g.grid.dims()), (n as u32, (1, 65_535)));
        assert!(go_moe_mma_mxfp4(d, w, (1, n + 1, (n + 1) * 32, 1), 0).is_err());
    }

    /// The SwiGLU and the bias addition take their element as blockIdx.x x 256 + thread, within
    /// u32 for inter or n within u32. At the edge and one past it.
    #[test]
    fn swiglu_and_bias_hold_their_elements_within_u32() {
        let top = u32::MAX as usize;
        assert_eq!(go_swiglu_clamped(2 * top, 1).unwrap().inter32, u32::MAX);
        assert!(go_swiglu_clamped(2 * (top + 1), 1).is_err());
        assert_eq!(go_bias_add(top, top).unwrap().n32, u32::MAX);
        assert!(go_bias_add(top + 1, top + 1).is_err());
    }

    /// The bf16 GEMV of the projections (q/k/v, o, the router) takes its row as the MXFP4 one,
    /// and steps its columns by 8 within cols / 8: rows and cols within u32 bound both. At the
    /// edge and one past it.
    #[test]
    fn projection_gemv_holds_its_rows_and_columns_within_u32() {
        let top = u32::MAX as usize;
        let g = moe_gemv(top * 8, (1, top, 8), 1, 8, 1, true).unwrap();
        assert_eq!((g.rows32, g.grid.dims()), (u32::MAX, (1 << 29, 1)));
        assert!(moe_gemv((top + 1) * 8, (1, top + 1, 8), 1, 8, 1, true).is_err());
        let cols = top - 7;
        let g = moe_gemv(cols, (1, 1, cols), 1, cols, 1, true).unwrap();
        assert_eq!(g.cols32, cols as u32);
        assert!(moe_gemv(top + 1, (1, 1, top + 1), 1, top + 1, 1, true).is_err());
    }
}

/// The sizes of one layer's MLA (Mistral Large 3): q heads, the latent and rope widths of the
/// cache, the nope and value widths of a head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaDims {
    pub heads: usize,
    pub kv_lora: usize,
    pub nope: usize,
    pub rope: usize,
    pub v: usize,
}

/// The split size of the tensor-core MLA attention (refs/thresholds-ml3.json,
/// kernel_mla_mma_prefill.split_rule): `(up to keys, split keys)`, the first entry whose bound
/// holds a row's key count gives its split size. Measured on the decode of 2026-12-20: 64 best
/// at 1024 keys, 128 at 4096, 512 at 32768; the bounds between are not measured.
pub const MLA_SPLIT_RULE: [(usize, u32); 4] =
    [(2048, 64), (8192, 128), (16384, 256), (usize::MAX, 512)];

/// The split size of a row of the tensor-core MLA attention, the one choice the decode
/// (`Kernels::mla_decode_mma`) and every row of the prefill (`Kernels::mla_prefill_mma`) make.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlaSplit {
    /// The same split size for every row: a positive multiple of the tile of 32 keys.
    Keys(u32),
    /// The split size of `MLA_SPLIT_RULE` for the row's key count, its position + 1, and
    /// nothing else: not the row count, the chunk or the batch of the call.
    ByKeys,
}

impl MlaSplit {
    /// The split size of a row of `keys` keys.
    pub fn keys(self, keys: usize) -> u32 {
        match self {
            MlaSplit::Keys(p) => p,
            MlaSplit::ByKeys => MLA_SPLIT_RULE
                .iter()
                .find(|&&(up_to, _)| keys <= up_to)
                .map_or(MLA_SPLIT_RULE[3].1, |&(_, p)| p),
        }
    }
}

/// Mistral Large 3's MLA decode attention in its absorbed form (cuda/mla.cu), for
/// tests/ml3_mla_kernels.rs. Gates: refs/thresholds-ml3.json, kernel_mla.
impl Kernels {
    /// Rows of queries at positions pos0 .. pos0 + rows, each over the keys 0 ..= its position:
    /// q `[rows][heads][nope + rope]` after RoPE and the query scale, the cache
    /// `[max_ctx][kv_lora + rope]` (the normed latent, then the rotated rope key), wkv_b
    /// `[heads][nope + v][kv_lora]`; `splits` blocks per head over tiles of keys. The output
    /// `[rows][heads][v]`, before wo; then, when `rounds` is not zero, the wall time of `rounds`
    /// more launches of the three kernels on the same buffers, in seconds (else 0).
    pub fn mla_decode(
        &self,
        (q, cache, wkv_b): (&[bf16], &[bf16], &[bf16]),
        dims: MlaDims,
        at: (usize, u32, usize),
        scale: f32,
        splits: u32,
        rounds: usize,
    ) -> Result<(Vec<bf16>, f64)> {
        let s = shapes::mla_decode(
            (q.len(), cache.len(), wkv_b.len()),
            dims,
            at,
            splits,
            rounds,
        )?;
        let pos0 = at.1;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q_bytes, Class::ClientData)?;
        let cs = a.alloc("cache", s.cache_bytes, Class::ClientData)?;
        let ws = a.alloc("wkv_b", s.w_bytes, Class::Weights)?;
        let ls = a.alloc("q_lat", s.q_lat_bytes, Class::ClientData)?;
        let st = a.alloc("state", s.state_bytes, Class::ClientData)?;
        let os = a.alloc("out", s.out.bytes, Class::ClientData)?;
        let ps = a.alloc("pos0", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(cs, 0, as_bytes(cache))?;
            f.write(ws, 0, as_bytes(wkv_b))?;
            f.write(ps, 0, &pos0.to_le_bytes())?;
            let g = &self.gpu;
            let launch = || -> Result<()> {
                // SAFETY: slices of `f`, sized above by the shape: rows x heads queries of nope
                // + rope, the q_lat of rows x heads x kv_lora f32, wkv_b of heads x (nope + v)
                // x kv_lora; nope at most MLA_MAX_DIM, the kernel's shared row.
                unsafe {
                    launch!(g, g.f.mla_absorb_q, s.absorb_grid.dims(), 256;
                        f.ptr(qs)?, f.ptr(ws)?, f.ptr(ls)?,
                        s.heads32, s.kv_lora32, s.nope32, s.rope32, s.v32)
                }?;
                // SAFETY: as above; the cache of max_ctx rows of kv_lora + rope with every
                // position below max_ctx, the states of rows x heads x splits; kv_lora at most
                // MLA_MAX_LORA and rope at most MLA_MAX_ROPE, the kernel's shared tile.
                unsafe {
                    launch!(g, g.f.mla_decode_split, s.split_grid.dims(), 256;
                        f.ptr(ls)?, f.ptr(qs)?, f.ptr(cs)?, f.ptr(st)?, f.ptr(ps)?,
                        s.heads32, s.kv_lora32, s.nope32, s.rope32, s.max_ctx32, s.splits, scale)
                }?;
                // SAFETY: the states written above (the splits that hold a key), wkv_b, rows x
                // heads x v outputs; splits at most MLA_MAX_SPLITS, the kernel's shared factors.
                unsafe {
                    launch!(g, g.f.mla_merge_v, s.merge_grid.dims(), 256;
                        f.ptr(st)?, f.ptr(ws)?, f.ptr(os)?, f.ptr(ps)?,
                        s.heads32, s.kv_lora32, s.nope32, s.v32, s.max_ctx32, s.splits)
                }?;
                Ok(())
            };
            launch()?;
            g.sync()?;
            let out = read_vec(f, os, 0, s.out.n)?;
            let t0 = std::time::Instant::now();
            for _ in 0..s.rounds {
                launch()?;
            }
            g.sync()?;
            Ok((out, t0.elapsed().as_secs_f64()))
        })
    }
}

/// Wall-clock seconds of `mla_decode`'s timed launches: nothing to zero.
impl Wipe for f64 {
    fn wipe(&mut self) {}
}

#[cfg(test)]
mod mla_shapes {
    use super::shapes::*;
    use super::MlaDims;

    const REAL: MlaDims = MlaDims {
        heads: 128,
        kv_lora: 512,
        nope: 128,
        rope: 64,
        v: 128,
    };

    fn lens(d: MlaDims, max_ctx: usize, rows: usize) -> (usize, usize, usize) {
        (
            rows * d.heads * (d.nope + d.rope),
            max_ctx * (d.kv_lora + d.rope),
            d.heads * (d.nope + d.v) * d.kv_lora,
        )
    }

    #[test]
    fn sizes_of_mistral_large_3() {
        let s = mla_decode(lens(REAL, 4096, 1), REAL, (4096, 4095, 1), 16, 0).unwrap();
        // The cache: 576 BF16 per position; wkv_b: 128 x 256 x 512 BF16.
        assert_eq!(s.cache_bytes, 4096 * 576 * 2);
        assert_eq!(s.w_bytes, 128 * 256 * 512 * 2);
        assert_eq!(s.state_bytes, 128 * 16 * (4 + 512) * 4);
        assert_eq!(s.out.n, 128 * 128);
        assert_eq!(s.split_grid.dims(), (16, 16));
        assert_eq!(s.absorb_grid.dims(), (128, 1));
        assert_eq!(s.merge_grid.dims(), (128, 1));
    }

    #[test]
    fn refuses_what_the_kernels_cannot_take_and_sizes_that_overflow() {
        let ok = |d: MlaDims| mla_decode(lens(d, 8, 1), d, (8, 0, 1), 1, 0).is_ok();
        assert!(ok(REAL));
        assert!(!ok(MlaDims {
            kv_lora: 544,
            ..REAL
        }));
        assert!(!ok(MlaDims {
            kv_lora: 500,
            ..REAL
        }));
        assert!(!ok(MlaDims { rope: 66, ..REAL }));
        assert!(!ok(MlaDims { rope: 63, ..REAL }));
        assert!(!ok(MlaDims { nope: 257, ..REAL }));
        assert!(!ok(MlaDims { v: 0, ..REAL }));
        assert!(!ok(MlaDims { heads: 0, ..REAL }));
        for p in [0, MLA_MAX_SPLITS + 1] {
            assert!(mla_decode(lens(REAL, 8, 1), REAL, (8, 0, 1), p, 0).is_err());
        }
        assert!(mla_decode(lens(REAL, 8, 2), REAL, (8, 7, 2), 1, 0).is_err());
        assert!(mla_decode((usize::MAX, 0, 0), REAL, (usize::MAX, 0, usize::MAX), 1, 0).is_err());
        assert!(mla_decode(lens(REAL, 8, 1), REAL, (8, u32::MAX, 1), 1, 0).is_err());
    }
}

/// An NVFP4 weight `[experts][rows][cols]` as Mistral Large 3 publishes it: `packed`
/// `[experts][rows][cols / 2]` (two E2M1 per byte, the value of even index in the low nibble),
/// `scales` `[experts][rows][cols / 16]` E4M3 codes, `global` one f32 `weight_global_scale` per
/// expert. A linear is an expert of one.
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4<'a> {
    pub packed: &'a [u8],
    pub scales: &'a [u8],
    pub global: &'a [f32],
    pub experts: usize,
    pub rows: usize,
    pub cols: usize,
}

/// Mistral Large 3's NVFP4 W4A16 products (cuda/nvfp4.cu), for tests/ml3_nvfp4_kernels.rs. Gates:
/// refs/thresholds-ml3.json, kernel_nvfp4.
impl Kernels {
    /// The f32 values of every expert of `w`, `[experts][rows][cols]`: e2m1 x f32(scale /
    /// global), as `x0ne_core_oracle::nvfp4::dequant`. A NaN or negative scale code, or a global
    /// scale that is not a positive normal f32, gives NaN (the reader refuses them first).
    pub fn nvfp4_dequant(&self, w: Nvfp4<'_>) -> Result<Vec<f32>> {
        let s = shapes::nvfp4_dequant(
            (w.packed.len(), w.scales.len(), w.global.len()),
            (w.experts, w.rows, w.cols),
        )?;
        let mut a = Arena::new();
        let ps = a.alloc("packed", s.w.packed_bytes, Class::Weights)?;
        let ss = a.alloc("scales", s.w.scales_bytes, Class::Weights)?;
        let gs = a.alloc("global", s.w.global_bytes, Class::Weights)?;
        let os = a.alloc("out", s.out.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(ps, 0, w.packed)?;
            f.write(ss, 0, w.scales)?;
            f.write(gs, 0, as_bytes(w.global))?;
            let g = &self.gpu;
            // SAFETY: slices of `f`, sized above by the shape: the packed bytes (one thread each),
            // a scale per 8 of them, a global scale per expert_groups scales, two outputs each.
            unsafe {
                launch!(g, g.f.nvfp4_dequant, s.grid.dims(), 256;
                f.ptr(ps)?, f.ptr(ss)?, f.ptr(gs)?, f.ptr(os)?, s.bytes32, s.expert_groups32)
            }?;
            g.sync()?;
            read_vec(f, os, 0, s.out.n)
        })
    }

    /// Decode: y `[slots][rows]` = `W[ids[slot]] x[slot / x_group]`, x `[slots / x_group][cols]`;
    /// f32 when `f32_out`, else BF16 returned as f32. An id >= experts gives NaN. Then, when
    /// `rounds` is not zero, the wall time of `rounds` more launches on the same buffers, in
    /// seconds (else 0).
    pub fn nvfp4_gemv(
        &self,
        w: Nvfp4<'_>,
        ids: &[u32],
        (x, x_group): (&[bf16], usize),
        f32_out: bool,
        rounds: usize,
    ) -> Result<(Vec<f32>, f64)> {
        let s = shapes::nvfp4_gemv(
            (w.packed.len(), w.scales.len(), w.global.len()),
            (w.experts, w.rows, w.cols),
            (ids.len(), x.len(), x_group),
            f32_out,
            rounds,
        )?;
        let mut a = Arena::new();
        let ps = a.alloc("packed", s.w.packed_bytes, Class::Weights)?;
        let ss = a.alloc("scales", s.w.scales_bytes, Class::Weights)?;
        let gs = a.alloc("global", s.w.global_bytes, Class::Weights)?;
        let is = a.alloc("ids", s.ids_bytes, Class::ClientData)?;
        let xs = a.alloc("x", s.x_bytes, Class::ClientData)?;
        let ys = a.alloc("y", s.y.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(ps, 0, w.packed)?;
            f.write(ss, 0, w.scales)?;
            f.write(gs, 0, as_bytes(w.global))?;
            f.write(is, 0, as_bytes(ids))?;
            f.write(xs, 0, as_bytes(x))?;
            let g = &self.gpu;
            let k = if f32_out {
                g.f.nvfp4_gemv_f32
            } else {
                g.f.nvfp4_gemv_bf16
            };
            let launch = || -> Result<()> {
                // SAFETY: slices of `f`, sized above; 256-byte aligned slices and cols % 32 == 0,
                // so the 16-byte loads of packed and x and the 2-byte loads of scales are aligned;
                // x_stride = cols. An id >= experts makes the kernel write NaN, not read.
                unsafe {
                    launch!(g, k, s.grid.dims(), 256;
                    f.ptr(ps)?, f.ptr(ss)?, f.ptr(gs)?, f.ptr(is)?, f.ptr(xs)?, f.ptr(ys)?,
                    s.w.rows32, s.w.cols32, s.w.experts32, s.group32, s.w.cols32)
                }
            };
            launch()?;
            g.sync()?;
            let y = if f32_out {
                read_vec(f, ys, 0, s.y.n)?
            } else {
                let y = read_wiped::<bf16>(f, ys, 0, s.y.n)?;
                y.iter().map(|v| v.to_f32()).collect()
            };
            let t0 = std::time::Instant::now();
            for _ in 0..s.rounds {
                launch()?;
            }
            g.sync()?;
            Ok((y, t0.elapsed().as_secs_f64()))
        })
    }

    /// Prefill: x `[n][cols]` through expert `expert`, y `[n][rows]`; row t equal bit for bit to
    /// `nvfp4_gemv` of token t on that expert with the same output type. `rounds` as there.
    pub fn nvfp4_gemm(
        &self,
        w: Nvfp4<'_>,
        expert: u32,
        (x, n): (&[bf16], usize),
        f32_out: bool,
        rounds: usize,
    ) -> Result<(Vec<f32>, f64)> {
        let s = shapes::nvfp4_gemm(
            (w.packed.len(), w.scales.len(), w.global.len()),
            (w.experts, w.rows, w.cols),
            (n, x.len()),
            f32_out,
            rounds,
        )?;
        let mut a = Arena::new();
        let ps = a.alloc("packed", s.w.packed_bytes, Class::Weights)?;
        let ss = a.alloc("scales", s.w.scales_bytes, Class::Weights)?;
        let gs = a.alloc("global", s.w.global_bytes, Class::Weights)?;
        let es = a.alloc("expert", 4, Class::ClientData)?;
        let xs = a.alloc("x", s.x_bytes, Class::ClientData)?;
        let ys = a.alloc("y", s.y.bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(ps, 0, w.packed)?;
            f.write(ss, 0, w.scales)?;
            f.write(gs, 0, as_bytes(w.global))?;
            f.write(es, 0, &expert.to_le_bytes())?;
            f.write(xs, 0, as_bytes(x))?;
            let g = &self.gpu;
            let k = if f32_out {
                g.f.nvfp4_gemm_f32
            } else {
                g.f.nvfp4_gemm_bf16
            };
            let launch = || -> Result<()> {
                // SAFETY: slices of `f`, sized above; cols % 32 == 0, 256-byte aligned slices. An
                // expert >= experts makes the kernel write NaN, not read.
                unsafe {
                    launch!(g, k, s.grid.dims(), 256;
                    f.ptr(ps)?, f.ptr(ss)?, f.ptr(gs)?, f.ptr(es)?, f.ptr(xs)?, f.ptr(ys)?,
                    s.n32, s.w.rows32, s.w.cols32, s.w.experts32)
                }
            };
            launch()?;
            g.sync()?;
            let y = if f32_out {
                read_vec(f, ys, 0, s.y.n)?
            } else {
                let y = read_wiped::<bf16>(f, ys, 0, s.y.n)?;
                y.iter().map(|v| v.to_f32()).collect()
            };
            let t0 = std::time::Instant::now();
            for _ in 0..s.rounds {
                launch()?;
            }
            g.sync()?;
            Ok((y, t0.elapsed().as_secs_f64()))
        })
    }
}

#[cfg(test)]
mod nvfp4_shapes {
    use super::shapes::*;

    /// Buffer lengths of a weight `[experts][rows][cols]`.
    fn lens(experts: usize, rows: usize, cols: usize) -> (usize, usize, usize) {
        let n = experts * rows * cols;
        (n / 2, n / 16, experts)
    }

    #[test]
    fn sizes_of_mistral_large_3() {
        // Every routed w1 of a layer: 128 x 4096 x 7168, 4 slots.
        let d = (128, 4096, 7168);
        let s = nvfp4_gemv(lens(128, 4096, 7168), d, (4, 4 * 7168, 1), true, 0).unwrap();
        assert_eq!(s.w.packed_bytes, 128 * 4096 * 3584);
        assert_eq!(s.w.scales_bytes, 128 * 4096 * 448);
        assert_eq!(s.w.global_bytes, 128 * 4);
        assert_eq!(s.y.n, 4 * 4096);
        assert_eq!(s.y.bytes, 4 * 4096 * 4);
        assert_eq!(s.grid.dims(), (512, 4));
        // A dense w2: 7168 x 16384, 512 tokens, BF16 out.
        let d = (1, 7168, 16384);
        let s = nvfp4_gemm(lens(1, 7168, 16384), d, (512, 512 * 16384), false, 0).unwrap();
        assert_eq!(s.y.bytes, 512 * 7168 * 2);
        assert_eq!(s.grid.dims(), (896, 64));
        let s = nvfp4_dequant(lens(1, 7168, 16384), d).unwrap();
        assert_eq!(s.out.n, 7168 * 16384);
        assert_eq!(s.expert_groups32, 7168 * 1024);
        assert_eq!(s.grid.dims(), (7168 * 8192 / 256, 1));
    }

    #[test]
    fn refuses_what_the_kernels_cannot_take_and_sizes_that_overflow() {
        let ok = |e: usize, r: usize, c: usize| nvfp4_dequant(lens(e, r, c), (e, r, c)).is_ok();
        assert!(ok(1, 1, 32));
        for (e, r, c) in [(0, 8, 64), (2, 0, 64), (2, 8, 0), (2, 8, 16), (2, 8, 48)] {
            assert!(!ok(e, r, c), "{e}x{r}x{c}");
        }
        let d = (2, 8, 64);
        let (p, s, g) = lens(2, 8, 64);
        for bad in [(p - 1, s, g), (p, s + 1, g), (p, s, 1), (p, s, 3)] {
            assert!(nvfp4_dequant(bad, d).is_err(), "{bad:?}");
        }
        let l = lens(2, 8, 64);
        assert!(nvfp4_gemv(l, d, (2, 128, 1), true, 0).is_ok());
        assert!(nvfp4_gemv(l, d, (0, 0, 1), true, 0).is_err());
        assert!(nvfp4_gemv(l, d, (3, 128, 2), true, 0).is_err());
        assert!(nvfp4_gemv(l, d, (2, 128, 0), true, 0).is_err());
        assert!(nvfp4_gemv(l, d, (2, 127, 1), true, 0).is_err());
        assert!(
            nvfp4_gemv(l, d, (1 << 16, 64 << 16, 1), true, 0).is_err(),
            "grid y"
        );
        assert!(nvfp4_gemm(l, d, (3, 192), true, 0).is_ok());
        assert!(nvfp4_gemm(l, d, (0, 0), true, 0).is_err());
        assert!(nvfp4_gemm(l, d, (3, 191), true, 0).is_err());
        let huge = (usize::MAX, usize::MAX, usize::MAX);
        assert!(nvfp4_dequant(huge, (usize::MAX, usize::MAX, 1 << 40)).is_err());
        assert!(nvfp4_gemm(l, d, (usize::MAX, usize::MAX), true, 0).is_err());
        // More than u32 packed bytes: the dequant's thread index is a u32.
        let big = (1 << 20, 1 << 10, 1 << 13);
        assert!(nvfp4_dequant(lens(big.0, big.1, big.2), big).is_err());
    }
}

/// Mistral Large 3's MLA prefill attention (cuda/mla_prefill.cu), for tests/ml3_mla_prefill.rs.
/// Gates: refs/thresholds-ml3.json, kernel_mla_prefill.
impl Kernels {
    /// The arguments and the output of `mla_decode`, for the rows of a prompt chunk: each row is
    /// the decode of its position with the same split count, bit for bit, computed for groups of
    /// rows that share each staged tile of keys and each read of wkv_b.
    #[allow(clippy::too_many_arguments)]
    pub fn mla_prefill(
        &self,
        (q, cache, wkv_b): (&[bf16], &[bf16], &[bf16]),
        dims: MlaDims,
        at: (usize, u32, usize),
        scale: f32,
        splits: u32,
        rounds: usize,
    ) -> Result<(Vec<bf16>, f64)> {
        let p = shapes::mla_prefill(
            (q.len(), cache.len(), wkv_b.len()),
            dims,
            at,
            splits,
            rounds,
        )?;
        let (s, rows32, pos0) = (&p.base, p.rows32, at.1);
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q_bytes, Class::ClientData)?;
        let cs = a.alloc("cache", s.cache_bytes, Class::ClientData)?;
        let ws = a.alloc("wkv_b", s.w_bytes, Class::Weights)?;
        let ls = a.alloc("q_lat", s.q_lat_bytes, Class::ClientData)?;
        let st = a.alloc("state", s.state_bytes, Class::ClientData)?;
        let os = a.alloc("out", s.out.bytes, Class::ClientData)?;
        let ps = a.alloc("pos0", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(cs, 0, as_bytes(cache))?;
            f.write(ws, 0, as_bytes(wkv_b))?;
            f.write(ps, 0, &pos0.to_le_bytes())?;
            let g = &self.gpu;
            let launch = || -> Result<()> {
                // SAFETY: slices of `f`, sized above by the shape: rows x heads queries of nope
                // + rope, the q_lat of rows x heads x kv_lora f32, wkv_b of heads x (nope + v)
                // x kv_lora; nope at most MLA_MAX_DIM, the kernel's shared rows; the groups of
                // MLA_PF_ROWS rows past `rows` are neither read nor written.
                unsafe {
                    launch!(g, g.f.mla_prefill_absorb_q, s.absorb_grid.dims(), 256;
                        f.ptr(qs)?, f.ptr(ws)?, f.ptr(ls)?,
                        s.heads32, s.kv_lora32, s.nope32, s.rope32, s.v32, rows32)
                }?;
                // SAFETY: as above; the cache of max_ctx rows of kv_lora + rope with every
                // position below max_ctx, the states of rows x heads x splits; kv_lora at most
                // MLA_MAX_LORA and rope at most MLA_MAX_ROPE, the kernel's shared tile.
                unsafe {
                    launch!(g, g.f.mla_prefill_split, s.split_grid.dims(), 256;
                        f.ptr(ls)?, f.ptr(qs)?, f.ptr(cs)?, f.ptr(st)?, f.ptr(ps)?,
                        s.heads32, s.kv_lora32, s.nope32, s.rope32, s.max_ctx32, rows32,
                        s.splits, scale)
                }?;
                // SAFETY: the states written above (the splits that hold a key of each row),
                // wkv_b, rows x heads x v outputs; splits at most MLA_MAX_SPLITS, the kernel's
                // shared factors.
                unsafe {
                    launch!(g, g.f.mla_prefill_merge_v, s.merge_grid.dims(), 256;
                        f.ptr(st)?, f.ptr(ws)?, f.ptr(os)?, f.ptr(ps)?,
                        s.heads32, s.kv_lora32, s.nope32, s.v32, s.max_ctx32, rows32, s.splits)
                }?;
                Ok(())
            };
            launch()?;
            g.sync()?;
            let out = read_vec(f, os, 0, s.out.n)?;
            let t0 = std::time::Instant::now();
            for _ in 0..s.rounds {
                launch()?;
            }
            g.sync()?;
            Ok((out, t0.elapsed().as_secs_f64()))
        })
    }
}

#[cfg(test)]
mod mla_prefill_shapes {
    use super::shapes::*;
    use super::MlaDims;

    const REAL: MlaDims = MlaDims {
        heads: 128,
        kv_lora: 512,
        nope: 128,
        rope: 64,
        v: 128,
    };

    fn lens(d: MlaDims, max_ctx: usize, rows: usize) -> (usize, usize, usize) {
        (
            rows * d.heads * (d.nope + d.rope),
            max_ctx * (d.kv_lora + d.rope),
            d.heads * (d.nope + d.v) * d.kv_lora,
        )
    }

    #[test]
    fn grids_of_groups_of_rows() {
        let p = mla_prefill(lens(REAL, 4096, 4093), REAL, (4096, 3, 4093), 16, 0).unwrap();
        // 1024 groups of 4 rows (the last of one), 16 blocks of 8 heads.
        assert_eq!(p.rows32, 4093);
        assert_eq!(p.base.split_grid.dims(), (16 * 1024, 16));
        assert_eq!(p.base.absorb_grid.dims(), (128, 1024));
        assert_eq!(p.base.merge_grid.dims(), (128, 1024));
        assert_eq!(p.base.state_bytes, 4093 * 128 * 16 * (4 + 512) * 4);
        assert_eq!(p.base.out.n, 4093 * 128 * 128);
        // A row count the decode's grid refuses (splits x rows past 65 535 along y).
        let (rows, d) = (32768, REAL);
        assert!(mla_decode(lens(d, rows, rows), d, (rows, 0, rows), 16, 0).is_err());
        let p = mla_prefill(lens(d, rows, rows), d, (rows, 0, rows), 16, 0).unwrap();
        assert_eq!(p.base.split_grid.dims(), (16 * 8192, 16));
    }

    #[test]
    fn refuses_what_the_kernels_cannot_take_and_sizes_that_overflow() {
        let ok = |d: MlaDims| mla_prefill(lens(d, 8, 3), d, (8, 0, 3), 1, 0).is_ok();
        assert!(ok(REAL));
        for d in [
            MlaDims {
                kv_lora: 544,
                ..REAL
            },
            MlaDims {
                kv_lora: 500,
                ..REAL
            },
            MlaDims { rope: 66, ..REAL },
            MlaDims { rope: 63, ..REAL },
            MlaDims { nope: 257, ..REAL },
            MlaDims { v: 0, ..REAL },
            MlaDims { heads: 0, ..REAL },
        ] {
            assert!(!ok(d), "{d:?}");
        }
        for p in [0, MLA_MAX_SPLITS + 1] {
            assert!(mla_prefill(lens(REAL, 8, 1), REAL, (8, 0, 1), p, 0).is_err());
        }
        assert!(mla_prefill(lens(REAL, 8, 2), REAL, (8, 7, 2), 1, 0).is_err());
        assert!(mla_prefill(lens(REAL, 8, 0), REAL, (8, 0, 0), 1, 0).is_err());
        assert!(mla_prefill((usize::MAX, 0, 0), REAL, (usize::MAX, 0, usize::MAX), 1, 0).is_err());
        assert!(mla_prefill(lens(REAL, 8, 1), REAL, (8, u32::MAX, 1), 1, 0).is_err());
    }
}

/// Mistral Large 3's MLA decode attention on tensor cores (cuda/mla_mma.cu), in the order the
/// prefill takes, for tests/ml3_mla_mma.rs. Gates: refs/thresholds-ml3.json, kernel_mla_mma.
impl Kernels {
    /// The arguments and the output of `mla_decode`, with splits of `split_keys` keys (a multiple
    /// of the tile of 32 keys) in place of a split count, `split` giving it: split y holds the
    /// keys y split_keys .. (y + 1) split_keys of each row. Every row of a call takes the same
    /// split size (`MlaSplit::ByKeys` over rows of two sizes is refused).
    pub fn mla_decode_mma(
        &self,
        (q, cache, wkv_b): (&[bf16], &[bf16], &[bf16]),
        dims: MlaDims,
        at: (usize, u32, usize),
        scale: f32,
        split: MlaSplit,
        rounds: usize,
    ) -> Result<(Vec<bf16>, f64)> {
        let s =
            shapes::mla_decode_mma((q.len(), cache.len(), wkv_b.len()), dims, at, split, rounds)?;
        let pos0 = at.1;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q_bytes, Class::ClientData)?;
        let cs = a.alloc("cache", s.cache_bytes, Class::ClientData)?;
        let ws = a.alloc("wkv_b", s.w_bytes, Class::Weights)?;
        let qa = a.alloc("qa", s.qa_bytes, Class::ClientData)?;
        let st = a.alloc("state", s.state_bytes, Class::ClientData)?;
        let os = a.alloc("out", s.out.bytes, Class::ClientData)?;
        let ps = a.alloc("pos0", 4, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(cs, 0, as_bytes(cache))?;
            f.write(ws, 0, as_bytes(wkv_b))?;
            f.write(ps, 0, &pos0.to_le_bytes())?;
            let g = &self.gpu;
            let launch = || -> Result<()> {
                // SAFETY: slices of `f`, sized above by the shape: rows x heads queries of nope
                // + rope, wkv_b of heads x (nope + v) x kv_lora, the A rows of rows x heads x
                // (3 kv_lora + rope); nope at most MLA_MAX_DIM, the kernel's shared row.
                unsafe {
                    launch!(g, g.f.mla_mma_absorb_q, s.absorb_grid.dims(), 256;
                        f.ptr(qs)?, f.ptr(ws)?, f.ptr(qa)?,
                        s.heads32, s.kv_lora32, s.nope32, s.rope32, s.v32)
                }?;
                // SAFETY: as above; the cache of max_ctx rows of kv_lora + rope with every
                // position below max_ctx, the states of rows x heads x ceil(max_ctx /
                // split_keys); kv_lora and rope within the kernel's shared tile.
                unsafe {
                    launch!(g, g.f.mla_mma_split, s.split_grid.dims(), 128;
                        f.ptr(qa)?, f.ptr(cs)?, f.ptr(st)?, f.ptr(ps)?,
                        s.heads32, s.kv_lora32, s.rope32, s.max_ctx32, s.split_keys, scale)
                }?;
                // SAFETY: the states written above (the splits that hold a key), wkv_b, rows x
                // heads x v outputs; at most MLM_MAX_SPLITS splits, the kernel's shared factors.
                unsafe {
                    launch!(g, g.f.mla_mma_merge_v, s.merge_grid.dims(), 256;
                        f.ptr(st)?, f.ptr(ws)?, f.ptr(os)?, f.ptr(ps)?,
                        s.heads32, s.kv_lora32, s.nope32, s.v32, s.max_ctx32, s.split_keys)
                }?;
                Ok(())
            };
            launch()?;
            g.sync()?;
            let out = read_vec(f, os, 0, s.out.n)?;
            let t0 = std::time::Instant::now();
            for _ in 0..s.rounds {
                launch()?;
            }
            g.sync()?;
            Ok((out, t0.elapsed().as_secs_f64()))
        })
    }
}

#[cfg(test)]
mod mla_mma_shapes {
    use super::shapes::*;
    use super::MlaDims;
    use super::MlaSplit::{ByKeys, Keys};

    const REAL: MlaDims = MlaDims {
        heads: 128,
        kv_lora: 512,
        nope: 128,
        rope: 64,
        v: 128,
    };

    fn lens(d: MlaDims, max_ctx: usize, rows: usize) -> (usize, usize, usize) {
        (
            rows * d.heads * (d.nope + d.rope),
            max_ctx * (d.kv_lora + d.rope),
            d.heads * (d.nope + d.v) * d.kv_lora,
        )
    }

    #[test]
    fn sizes_of_mistral_large_3() {
        let s =
            mla_decode_mma(lens(REAL, 32768, 1), REAL, (32768, 32767, 1), Keys(256), 0).unwrap();
        // 128 splits of 256 keys, 8 tiles of 16 heads; the A rows of 3 x 512 + 64 BF16.
        assert_eq!(s.split_grid.dims(), (8, 128));
        assert_eq!(s.qa_bytes, 128 * (3 * 512 + 64) * 2);
        assert_eq!(s.state_bytes, 128 * 128 * (4 + 512) * 4);
        assert_eq!(s.absorb_grid.dims(), (128, 1));
        assert_eq!(s.merge_grid.dims(), (128, 1));
        let s = mla_decode_mma(lens(REAL, 100, 70), REAL, (100, 30, 70), Keys(32), 0).unwrap();
        assert_eq!(s.split_grid.dims(), (8, 4 * 70));
    }

    #[test]
    fn refuses_what_the_kernels_cannot_take_and_sizes_that_overflow() {
        let ok =
            |d: MlaDims, p: u32| mla_decode_mma(lens(d, 64, 1), d, (64, 0, 1), Keys(p), 0).is_ok();
        assert!(ok(REAL, MLM_TILE));
        assert!(ok(MlaDims { rope: 16, ..REAL }, 64));
        assert!(!ok(MlaDims { rope: 8, ..REAL }, MLM_TILE));
        assert!(!ok(
            MlaDims {
                rope: 48 + 8,
                ..REAL
            },
            MLM_TILE
        ));
        assert!(!ok(MlaDims { rope: 80, ..REAL }, MLM_TILE));
        assert!(!ok(
            MlaDims {
                kv_lora: 500,
                ..REAL
            },
            MLM_TILE
        ));
        assert!(!ok(MlaDims { heads: 0, ..REAL }, MLM_TILE));
        for p in [0, 16, MLM_TILE + 1, 48] {
            assert!(!ok(REAL, p), "splits of {p}");
        }
        let small = MlaDims {
            heads: 2,
            kv_lora: 32,
            nope: 4,
            rope: 16,
            v: 4,
        };
        let most = MLM_MAX_SPLITS * MLM_TILE as usize;
        assert!(
            mla_decode_mma(lens(small, most, 1), small, (most, 0, 1), Keys(MLM_TILE), 0).is_ok()
        );
        let over = most + 1;
        assert!(
            mla_decode_mma(lens(small, over, 1), small, (over, 0, 1), Keys(MLM_TILE), 0).is_err()
        );
        let huge = 1u32 << 31;
        let big = 1usize << 32;
        assert!(mla_decode_mma(lens(small, big, 1), small, (big, 0, 1), Keys(huge), 0).is_err());
        assert!(mla_decode_mma(
            (usize::MAX, 0, 0),
            REAL,
            (usize::MAX, 0, usize::MAX),
            Keys(32),
            0
        )
        .is_err());
        assert!(mla_decode_mma(lens(REAL, 8, 2), REAL, (8, 7, 2), Keys(32), 0).is_err());
    }

    #[test]
    fn the_split_rule_gives_one_size_per_call() {
        let s = mla_decode_mma(lens(REAL, 4096, 1), REAL, (4096, 4095, 1), ByKeys, 0).unwrap();
        assert_eq!(s.split_keys, 128);
        assert_eq!(s.split_grid.dims(), (8, 32));
        let s = mla_decode_mma(lens(REAL, 4096, 1), REAL, (4096, 0, 1), ByKeys, 0).unwrap();
        assert_eq!(s.split_keys, 64);
        // Rows of 2047 and 2048 keys take splits of 64; a row of 2049 keys takes 128.
        assert!(mla_decode_mma(lens(REAL, 4096, 2), REAL, (4096, 2046, 2), ByKeys, 0).is_ok());
        assert!(mla_decode_mma(lens(REAL, 4096, 3), REAL, (4096, 2046, 3), ByKeys, 0).is_err());
    }
}

#[cfg(test)]
mod mla_prefill_mma_shapes {
    use super::shapes::*;
    use super::MlaDims;
    use super::MlaSplit::{self, ByKeys, Keys};

    const REAL: MlaDims = MlaDims {
        heads: 128,
        kv_lora: 512,
        nope: 128,
        rope: 64,
        v: 128,
    };

    fn lens(d: MlaDims, max_ctx: usize, rows: usize) -> (usize, usize, usize) {
        (
            rows * d.heads * (d.nope + d.rope),
            max_ctx * (d.kv_lora + d.rope),
            d.heads * (d.nope + d.v) * d.kv_lora,
        )
    }

    /// The chunks cover the rows in order, each with the split size of every row it holds, within
    /// the grid, the budget and max_splits; the buffers are the largest chunk's.
    fn check(d: MlaDims, max_ctx: usize, pos0: u32, rows: usize, split: MlaSplit) -> usize {
        let s =
            mla_prefill_mma(lens(d, max_ctx, rows), d, (max_ctx, pos0, rows), split, 0).unwrap();
        assert_eq!(s.chunks.len(), s.firsts.len());
        assert_eq!(s.pos_bytes, 4 * s.chunks.len() as u64);
        let state = (4 + d.kv_lora) as u64 * 4;
        let mut next = pos0 as usize;
        let (mut qa, mut st) = (0u64, 0u64);
        for (i, (c, &first)) in s.chunks.iter().zip(&s.firsts).enumerate() {
            let first = first as usize;
            assert_eq!(first, next, "chunk {i}");
            let keys = c.keys32 as usize;
            let take = keys - first;
            assert!(take >= 1);
            for n in first + 1..=keys {
                assert_eq!(split.keys(n), c.split_keys, "chunk {i}, {n} keys");
            }
            let ns = keys.div_ceil(c.split_keys as usize);
            assert!(ns <= MLM_MAX_SPLITS);
            assert_eq!(
                c.split_grid.dims(),
                (d.heads.div_ceil(16) as u32, (ns * take) as u32)
            );
            assert_eq!(c.absorb_grid.dims(), (d.heads as u32, take as u32));
            assert_eq!(c.merge_grid.dims(), (d.heads as u32, take as u32));
            let bytes = (take * d.heads * ns) as u64 * state;
            assert!(
                take == 1 || bytes <= MLM_PF_STATE_BUDGET,
                "chunk {i}: {bytes} bytes"
            );
            let row = first - pos0 as usize;
            assert_eq!(c.q_at, (row * d.heads * (d.nope + d.rope) * 2) as u64);
            assert_eq!(c.out_at, (row * d.heads * d.v * 2) as u64);
            assert_eq!(c.pos_at, 4 * i as u64);
            qa = qa.max((take * d.heads * (3 * d.kv_lora + d.rope) * 2) as u64);
            st = st.max(bytes);
            next = keys;
        }
        assert_eq!(next, pos0 as usize + rows);
        assert_eq!((s.qa_bytes, s.state_bytes), (qa, st));
        assert_eq!(s.out.n, rows * d.heads * d.v);
        s.chunks.len()
    }

    #[test]
    fn chunks_of_one_split_size_within_the_grid_and_the_budget() {
        check(REAL, 512, 0, 512, ByKeys);
        // Rows of 1 to 4096 keys: splits of 64 up to 2048 keys, then 128.
        let n = check(REAL, 4096, 0, 4096, ByKeys);
        assert!(n >= 2);
        // Rows of 32257 to 32768 keys, 64 splits of 512: 16.9 MB of states per row.
        assert_eq!(check(REAL, 32768, 32256, 512, ByKeys), 9);
        check(REAL, 300, 3, 297, Keys(96));
        check(
            MlaDims {
                heads: 10,
                kv_lora: 96,
                nope: 24,
                rope: 16,
                v: 40,
            },
            300,
            0,
            300,
            Keys(32),
        );
    }

    #[test]
    fn refuses_what_the_kernels_cannot_take() {
        let ok = |p: MlaSplit| mla_prefill_mma(lens(REAL, 64, 4), REAL, (64, 0, 4), p, 0).is_ok();
        assert!(ok(ByKeys) && ok(Keys(32)) && ok(Keys(96)));
        for p in [0, 16, 33, 48] {
            assert!(!ok(Keys(p)), "splits of {p}");
        }
        let small = MlaDims {
            heads: 2,
            kv_lora: 32,
            nope: 4,
            rope: 16,
            v: 4,
        };
        let at = |max_ctx: usize, pos0: u32, rows: usize, p: MlaSplit| {
            mla_prefill_mma(
                lens(small, max_ctx, rows),
                small,
                (max_ctx, pos0, rows),
                p,
                0,
            )
        };
        // max_splits splits of 32 keys, then one key more.
        assert!(at(32768, 32767, 1, Keys(32)).is_ok());
        assert!(at(32769, 32768, 1, Keys(32)).is_err());
        // The rule up to 524288 keys.
        assert!(at(524_288, 524_287, 1, ByKeys).is_ok());
        assert!(at(524_289, 524_288, 1, ByKeys).is_err());
        assert!(at(8, 7, 2, Keys(32)).is_err(), "rows past the cache");
        assert!(at(8, 0, 0, Keys(32)).is_err(), "no row");
        assert!(mla_prefill_mma((1, 0, 0), REAL, (usize::MAX, 0, usize::MAX), ByKeys, 0).is_err());
        assert!(mla_prefill_mma(lens(REAL, 8, 1), REAL, (8, u32::MAX, 1), ByKeys, 0).is_err());
    }
}

/// Mistral Large 3's MLA prefill attention on tensor cores (cuda/mla_mma.cu), each row the
/// tensor-core decode of its position bit for bit, for tests/ml3_mla_mma_prefill.rs. Gates:
/// refs/thresholds-ml3.json, kernel_mla_mma_prefill.
impl Kernels {
    /// The arguments and the output of `mla_decode_mma` for the rows of a prompt chunk, each row
    /// with the split size `split` gives its key count.
    pub fn mla_prefill_mma(
        &self,
        (q, cache, wkv_b): (&[bf16], &[bf16], &[bf16]),
        dims: MlaDims,
        at: (usize, u32, usize),
        scale: f32,
        split: MlaSplit,
        rounds: usize,
    ) -> Result<(Vec<bf16>, f64)> {
        let s =
            shapes::mla_prefill_mma((q.len(), cache.len(), wkv_b.len()), dims, at, split, rounds)?;
        let mut a = Arena::new();
        let qs = a.alloc("q", s.q_bytes, Class::ClientData)?;
        let cs = a.alloc("cache", s.cache_bytes, Class::ClientData)?;
        let ws = a.alloc("wkv_b", s.w_bytes, Class::Weights)?;
        let qa = a.alloc("qa", s.qa_bytes, Class::ClientData)?;
        let st = a.alloc("state", s.state_bytes, Class::ClientData)?;
        let os = a.alloc("out", s.out.bytes, Class::ClientData)?;
        let ps = a.alloc("positions", s.pos_bytes, Class::ClientData)?;
        self.scratch(a, |f| {
            f.write(qs, 0, as_bytes(q))?;
            f.write(cs, 0, as_bytes(cache))?;
            f.write(ws, 0, as_bytes(wkv_b))?;
            f.write(ps, 0, as_bytes(&s.firsts))?;
            let g = &self.gpu;
            let launch = || -> Result<()> {
                for c in &s.chunks {
                    // SAFETY: slices of `f`, sized above by the shape: the chunk's rows of q from
                    // q_at, wkv_b of heads x (nope + v) x kv_lora, the A rows of the chunk's rows
                    // x heads x (3 kv_lora + rope) within the largest chunk's; nope at most
                    // MLA_MAX_DIM, the kernel's shared row.
                    unsafe {
                        launch!(g, g.f.mla_mma_absorb_q, c.absorb_grid.dims(), 256;
                            f.addr(qs, c.q_at)?, f.ptr(ws)?, f.ptr(qa)?,
                            s.heads32, s.kv_lora32, s.nope32, s.rope32, s.v32)
                    }?;
                    // SAFETY: as above; the cache of max_ctx rows of kv_lora + rope, of which the
                    // chunk reads the keys below keys32, at most max_ctx; the states of the
                    // chunk's rows x heads x ceil(keys32 / split_keys) within the largest
                    // chunk's; the chunk's first position at pos_at; kv_lora and rope within
                    // the kernel's shared rows, its dynamic shared memory set by `Gpu::new`.
                    unsafe {
                        launch!(g, g.f.mla_mma_prefill_split, c.split_grid.dims(), 256;
                            f.ptr(qa)?, f.ptr(cs)?, f.ptr(st)?, f.addr(ps, c.pos_at)?,
                            s.heads32, s.kv_lora32, s.rope32, c.keys32, c.split_keys, scale)
                    }?;
                    // SAFETY: the states written above (the splits that hold a key), wkv_b, the
                    // chunk's rows x heads x v outputs from out_at; at most MLM_MAX_SPLITS
                    // splits, the kernel's shared factors.
                    unsafe {
                        launch!(g, g.f.mla_mma_merge_v, c.merge_grid.dims(), 256;
                            f.ptr(st)?, f.ptr(ws)?, f.addr(os, c.out_at)?, f.addr(ps, c.pos_at)?,
                            s.heads32, s.kv_lora32, s.nope32, s.v32, c.keys32, c.split_keys)
                    }?;
                }
                Ok(())
            };
            launch()?;
            g.sync()?;
            let out = read_vec(f, os, 0, s.out.n)?;
            let t0 = std::time::Instant::now();
            for _ in 0..s.rounds {
                launch()?;
            }
            g.sync()?;
            Ok((out, t0.elapsed().as_secs_f64()))
        })
    }
}
