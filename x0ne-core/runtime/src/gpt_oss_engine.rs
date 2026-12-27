//! gpt-oss on GPU 0. A decode step runs one position: embedding, the layers, final norm, LM
//! head, argmax. Its launches are captured once, at load, into a CUDA graph that each step
//! replays: the token and the position are read on the device, so the graph holds addresses and
//! sizes, no client value. `DecodeMode::Eager` launches the same calls one by one from the host,
//! the witness of the graph; so does a traced step, which reads the device between the layers.
//! The prefill's passes are always launched from the host. A prompt is fed position by position at
//! `GptOssOptions::chunk` 1, or prefilled in passes of `chunk` rows: every kernel takes the rows on
//! its grid and computes each row with the decode's operations in their order, so each row has
//! the decode's bits at its position, and the LM head runs on the last row alone. `forward` stays
//! position by position: it reads every position's logits. One arena (weights, K/V, activations, logits, cuBLAS workspace) is frozen at
//! load; client bytes are zeroed when a call returns, an error included, and when a panic
//! unwinds through it. A session keeps them between its steps and zeroes them at its end, or at
//! once when a step fails or panics. Such a panic, like a zeroing that fails, poisons the
//! engine: `forward` and `greedy` then refuse, and `session` zeroes again before it opens. A
//! session forgotten without its drop is zeroed by the next call, before it reads its prompt.
//! On the host, a result that is not returned is zeroed before its memory is freed; the last
//! row is the engine's. What a call returns belongs to its caller.
//!
//! Per layer, the recipe of tests/go3_layer.rs: add_rmsnorm, [q; k; v] in f32 plus its bias, the
//! K/V write at head_dim 64 (YaRN, untruncated), attention with sinks, o plus its bias,
//! add_rmsnorm, router in f32 plus its bias, top-k, the experts' [gate; up] W4A16 plus bias,
//! the clamped SwiGLU, down W4A16 plus bias, the weighted combination. [q; k; v], o and the router
//! run through Core's GEMV (`x0ne_moe_gemv_f32` at one expert, one slot per row), whose order per
//! row does not depend on the rows of a call; cuBLAS computes the LM head of the last row.
//!
//! Sliding layers keep their K and V in a ring of `ring_rows(window, chunk)` rows (position p at row
//! p % ring) and attend with the one-pass kernel: their window is one or two tiles. Full layers
//! keep `max_ctx` rows and attend by split-K, `split_count` slices per q head. With
//! `GptOssOptions::ring` false the sliding layers keep `max_ctx` rows too: the same keys in the
//! same order, so the same bits (the control of the ring).
//!
//! `GptOssSession`: a caller that picks each token itself (Engine's decode loop) opens a session
//! on a prompt, reads the logits row of its last position, steps the token it chose, and
//! finishes. Its refusals are decided on the host by `GptOssCursor` before any launch. Its
//! prompt is fed as `greedy`'s, each step runs the decode step of `forward`: the same launches
//! on the same buffers, so the same bits.

use crate::arena::{Arena, Building, Class, Frozen, Region, Slice};
use crate::engine::DecodeMode;
use crate::error::{format_err, Error, Result};
use crate::gpt_oss::{GptOssConfig, LayerType, SWIGLU_ALPHA};
use crate::gpu::{DeviceBacking, Gpu, Graph, Out};
use crate::launch;
use crate::ops::{as_bytes, as_bytes_mut, CUBLAS_WORKSPACE};
use crate::st::{Safetensors, TensorSource, DEFAULT_FILE_CAP};
use crate::weights::{self, GptOssWeightSlices};
use crate::wipe::{wipe, wipe_vec, Wiped};
use std::path::Path;
#[cfg(feature = "fault-hooks")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use x0ne_core_kernels::{GO_MAX_CTX, MOE_MAX_EXPERTS, SPLIT_BLOCK, SPLIT_TILE};

/// The head size the gpt-oss kernels are compiled for.
pub const GO_HEAD_DIM: usize = 64;

/// Split-K slices the decode attention with sinks takes (`go_sink_split` of ops).
pub const GO_MAX_SPLITS: u32 = 1024;

/// Blocks on a grid's y axis: a pass's expert slots (chunk x top_k) and its merged rows.
const GRID_Y_MAX: usize = 65_535;

/// Blocks on a grid's x axis: a pass's split-K blocks (chunk x q_heads), the K/V write's heads.
const GRID_X_MAX: usize = 2_147_483_647;

/// f32 values of one split-K state (`GO_SPLIT_STATE` in gpt_oss.cu): m, l, two spare, 64 of o.
pub const GO_SPLIT_STATE: usize = 4 + GO_HEAD_DIM;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GptOssOptions {
    /// Positions a sequence may reach, at most the config's `max_position_embeddings`.
    pub max_ctx: usize,
    /// Sliding layers in a ring (the default); false keeps `max_ctx` rows for them too.
    pub ring: bool,
    /// Split-K slices of the full layers' decode attention; `None` takes `split_count` for the GPU.
    pub splits: Option<u32>,
    /// Rows of one prefill pass: a prompt in chunks of `chunk` positions, each row the bits the
    /// decode gives at its position. 1 (the default): position by position, the decode step.
    pub chunk: usize,
}

impl GptOssOptions {
    pub fn new(max_ctx: usize) -> Self {
        GptOssOptions {
            max_ctx,
            ring: true,
            splits: None,
            chunk: 1,
        }
    }
}

/// Rows of a sliding layer's ring when a pass writes the K/V of `chunk` positions before its
/// queries read: window + chunk - 1. A key a query reads is at most window - 1 behind the
/// chunk's first position, a row the chunk writes at most chunk - 1 ahead of it; two positions
/// share a row only when ring apart. Refused: a window or chunk of 0, a sum past usize.
pub fn ring_rows(window: usize, chunk: usize) -> Result<usize> {
    if window == 0 || chunk == 0 {
        return format_err(format!("ring of window {window} and chunk {chunk}"));
    }
    window
        .checked_add(chunk - 1)
        .ok_or_else(|| Error::Format("ring rows overflow".into()))
}

/// Split-K slices of a full layer's decode attention: one wave of the split kernel (SMs times
/// blocks per SM) over the q heads, at least 1, and no more than the tiles of `max_ctx` (a slice
/// past the last tile has no key). Depends on the GPU and the geometry only, never on a position.
pub fn split_count(sms: u32, per_sm: u32, q_heads: usize, max_ctx: usize) -> Result<u32> {
    if q_heads == 0 || max_ctx == 0 {
        return format_err(format!(
            "split count for {q_heads} q heads and {max_ctx} positions"
        ));
    }
    let q = u32::try_from(q_heads).map_err(|_| Error::Format("q heads past u32".into()))?;
    let tiles = u32::try_from(max_ctx.div_ceil(SPLIT_TILE))
        .map_err(|_| Error::Format("tiles past u32".into()))?;
    Ok((sms.saturating_mul(per_sm) / q).clamp(1, tiles.clamp(1, GO_MAX_SPLITS)))
}

/// YaRN's frequencies as gpt-oss sets them (`truncate` false): transformers' correction range in
/// f64 without floor and ceil, then the ramp in f32 (oracle `gpt_oss::yarn_inv_freq_raw`).
pub fn inv_freq(c: &GptOssConfig) -> Vec<f32> {
    let ramp = c.yarn_ramp();
    (0..c.head_dim / 2).map(|i| c.yarn_freq(&ramp, i)).collect()
}

/// YaRN's attention factor: 0.1 ln(factor) + 1, in f64, rounded once.
pub fn attention_factor(c: &GptOssConfig) -> f32 {
    (0.1 * c.yarn.factor.ln() + 1.0) as f32
}

/// Activations and caches of a gpt-oss engine, every one `ClientData` but the two tables.
#[derive(Debug, Clone)]
pub struct GptOssBufs {
    /// The decode's token and position.
    pub token: Slice,
    pub pos: Slice,
    /// u32 `[max_ctx]`: a prefilled prompt, copied once before its first pass.
    pub prompt: Slice,
    /// Weights class, u32: k x chunk for each pass k of a prompt, the first position it reads.
    pub starts: Slice,
    /// Activations of `chunk` rows. bf16 `[chunk][hidden]`: the embedding, then each layer's MoE
    /// output (added at the next norm).
    pub x: Slice,
    /// f32 `[chunk][hidden]`.
    pub residual: Slice,
    pub normed: Slice,
    pub qkv_f: Slice,
    pub qkv: Slice,
    pub q: Slice,
    pub attn: Slice,
    pub o_f: Slice,
    pub o: Slice,
    pub router: Slice,
    pub ids: Slice,
    pub weights: Slice,
    /// f32 `[chunk][top_k][2 intermediate]`, bf16 `[chunk][top_k][intermediate]`, f32
    /// `[chunk][top_k][hidden]`.
    pub gate_up: Slice,
    pub act: Slice,
    pub y: Slice,
    /// f32 `[chunk][q_heads][splits][GO_SPLIT_STATE]`.
    pub state: Slice,
    pub logits: Slice,
    pub argmax: Slice,
    /// Per layer, K and V `[rows][kv_heads][64]` bf16; rows in `cache_rows`.
    pub k: Vec<Slice>,
    pub v: Vec<Slice>,
    pub cache_rows: Vec<usize>,
    /// Weights class: YaRN's 32 frequencies and the query scale table (one 1.0).
    pub inv_freq: Slice,
    pub q_scale: Slice,
    /// Weights class: `chunk` u32 zeros, the expert id of every slot of the projections' GEMV
    /// (q/k/v, o and the router are its one expert).
    pub zero_ids: Slice,
    pub workspace: Slice,
}

#[derive(Debug, Clone)]
pub struct GptOssPlan {
    pub weights: GptOssWeightSlices,
    pub bufs: GptOssBufs,
    /// Rows of a sliding layer's ring, `None` without the ring.
    pub ring: Option<usize>,
    pub splits: u32,
}

impl GptOssPlan {
    /// The model and how this plan decodes it, from the config and options alone: layers by
    /// kind, window, experts, positions, the sliding layers' caches, the split-K slices of the
    /// full layers, one position per step or prompts in passes of `chunk` rows.
    pub fn describe(&self, c: &GptOssConfig, o: GptOssOptions) -> String {
        let sliding = c
            .layer_types
            .iter()
            .filter(|t| **t == LayerType::Sliding)
            .count();
        let full = c.layer_types.len() - sliding;
        let caches = match self.ring {
            Some(r) => format!("sliding layers' K/V in a ring of {r} rows"),
            None => format!("sliding layers' K/V on {} rows (no ring)", o.max_ctx),
        };
        let feed = if o.chunk == 1 {
            "one position per step, one CUDA graph captured at load (no prefill pass)".to_string()
        } else {
            format!(
                "prompts prefilled in passes of {} rows launched from the host, the decode one \
                 position per step, one CUDA graph captured at load",
                o.chunk
            )
        };
        format!(
            "gpt-oss, {} layers ({full} full, {sliding} sliding of window {}), {} experts top {} \
             (MXFP4), vocabulary {}, max_ctx {}, {caches}, full layers' decode attention \
             split-K over {} slices, {feed}",
            c.num_hidden_layers,
            c.sliding_window,
            c.num_local_experts,
            c.num_experts_per_tok,
            c.vocab_size,
            o.max_ctx,
            self.splits
        )
    }
}

/// The checks of a prompt that the whole calls and a session share: at least one token, at
/// most `max_ctx` positions with `extra` more, every token inside the vocabulary. A refusal
/// names no token of the prompt.
fn check_prompt(ids: &[u32], extra: usize, max_ctx: usize, vocab: usize) -> Result<()> {
    if ids.is_empty() {
        return format_err("gpt-oss engine: no token");
    }
    let positions = ids.len().saturating_add(extra);
    if positions > max_ctx {
        return format_err(format!(
            "gpt-oss engine: {positions} positions past max_ctx {max_ctx}"
        ));
    }
    if ids.iter().any(|&t| t as usize >= vocab) {
        return format_err("gpt-oss engine: a token outside the vocabulary");
    }
    Ok(())
}

/// Where a session stands, on the host: the positions its K/V caches hold, the bounds it was
/// opened with, and whether it may step again. Every refusal of a session is decided here,
/// before anything reaches the device; a refused step runs nothing and changes nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GptOssCursor {
    max_ctx: usize,
    vocab: usize,
    pos: usize,
    state: CursorState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CursorState {
    Open,
    /// A step failed on the device: the logits are no longer the next position's.
    Failed,
    Finished,
}

impl GptOssCursor {
    /// A session on `prompt` for an engine of config `c` and options `o`. Refused: an empty
    /// prompt, one longer than `max_ctx`, a token outside the vocabulary.
    pub fn open(c: &GptOssConfig, o: GptOssOptions, prompt: &[u32]) -> Result<Self> {
        check_prompt(prompt, 0, o.max_ctx, c.vocab_size)?;
        Ok(GptOssCursor {
            max_ctx: o.max_ctx,
            vocab: c.vocab_size,
            pos: prompt.len(),
            state: CursorState::Open,
        })
    }

    /// Positions in the K/V caches: the prompt's, then one per step.
    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// One step on `token`: `run` computes it at the position it is given. Refused before
    /// `run`, the cursor unchanged: a token outside the vocabulary, a position at `max_ctx`,
    /// a cursor finished or after a failed step. A `run` that fails or panics ends the steps.
    pub fn step(&mut self, token: u32, run: impl FnOnce(usize) -> Result<()>) -> Result<()> {
        match self.state {
            CursorState::Open => {}
            CursorState::Failed => {
                return Err(Error::Gpu("gpt-oss session: a previous step failed".into()))
            }
            CursorState::Finished => return format_err("gpt-oss session: finished"),
        }
        if token as usize >= self.vocab {
            return format_err("gpt-oss session: a token outside the vocabulary");
        }
        if self.pos >= self.max_ctx {
            return format_err(format!(
                "gpt-oss session: position {} at max_ctx {}",
                self.pos, self.max_ctx
            ));
        }
        // Failed until `run` has returned Ok: a panic a caller catches leaves it so.
        self.state = CursorState::Failed;
        run(self.pos)?;
        self.pos += 1;
        self.state = CursorState::Open;
        Ok(())
    }

    /// No step after this.
    pub fn finish(&mut self) {
        self.state = CursorState::Finished;
    }

    pub fn is_failed(&self) -> bool {
        self.state == CursorState::Failed
    }

    pub fn is_finished(&self) -> bool {
        self.state == CursorState::Finished
    }
}

/// What the engine needs of a config, checked before anything is planned: numbers that hold as
/// f32 and keep YaRN in its domain (`GptOssConfig::check_numbers`), head_dim 64, whole
/// GQA groups, one type per layer, experts and top-k the routing kernel takes, widths in whole
/// MXFP4 blocks, a window, 1 <= max_ctx <= max_position_embeddings within u32, and sizes the
/// kernels' u32 arguments and cuBLAS's i32 dimensions hold, composite ones included: max_ctx at
/// most GO_MAX_CTX (the attention's last tile within u32), a pass's expert slots and its rows on a
/// grid's y axis, its split-K blocks (chunk x q_heads) and the K/V write's heads on the x axis, a
/// sliding ring of window + chunk - 1 rows within u32, and an arena, its regions aligned, that
/// one allocation can hold.
pub fn check(c: &GptOssConfig, o: GptOssOptions) -> Result<()> {
    let refuse = |what: String| format_err(format!("gpt-oss engine: {what}"));
    if c.head_dim != GO_HEAD_DIM {
        return refuse(format!(
            "head_dim {} (the kernels are built for 64)",
            c.head_dim
        ));
    }
    c.check_numbers()?;
    let (qh, kvh) = (c.num_attention_heads, c.num_key_value_heads);
    if qh == 0 || kvh == 0 || !qh.is_multiple_of(kvh) {
        return refuse(format!("{qh} q heads for {kvh} kv heads"));
    }
    if c.layer_types.len() != c.num_hidden_layers || c.num_hidden_layers == 0 {
        return refuse(format!(
            "{} layer types for {} layers",
            c.layer_types.len(),
            c.num_hidden_layers
        ));
    }
    let (e, k) = (c.num_local_experts, c.num_experts_per_tok);
    if e == 0 || e > MOE_MAX_EXPERTS || k == 0 || k > 32 || k > e {
        return refuse(format!("{e} experts, top {k}"));
    }
    if c.hidden_size == 0 || !c.hidden_size.is_multiple_of(32) {
        return refuse(format!("hidden {}", c.hidden_size));
    }
    if c.intermediate_size == 0 || !c.intermediate_size.is_multiple_of(32) {
        return refuse(format!("intermediate {}", c.intermediate_size));
    }
    if c.sliding_window == 0 {
        return refuse("a window of 0".into());
    }
    if o.max_ctx == 0 || o.max_ctx > c.max_position_embeddings || u32::try_from(o.max_ctx).is_err()
    {
        return refuse(format!(
            "max_ctx {} (the model has {} positions)",
            o.max_ctx, c.max_position_embeddings
        ));
    }
    if let Some(p) = o.splits {
        if p == 0 || p > GO_MAX_SPLITS {
            return refuse(format!("{p} splits (1 to {GO_MAX_SPLITS})"));
        }
    }
    if o.chunk == 0 || o.chunk > o.max_ctx {
        return refuse(format!(
            "a prefill chunk of {} rows (1 to max_ctx {})",
            o.chunk, o.max_ctx
        ));
    }
    // The decode step hands these to the kernels as u32 (a launch argument or a grid size), and
    // cuBLAS takes the GEMM dimensions as i32: a size past them is refused here, before anything
    // is planned, not wrapped at a launch nor met at the first GEMM of a request.
    let (u32_max, i32_max) = (u32::MAX as usize, i32::MAX as usize);
    let past = |v: Option<usize>, max: usize| v.is_none_or(|v| v > max);
    let qd = qh.checked_mul(c.head_dim);
    let qkvd = qd.and_then(|q| kvh.checked_mul(2 * c.head_dim)?.checked_add(q));
    if past(Some(c.vocab_size), i32_max) {
        return refuse(format!(
            "vocab_size {} past the LM head's GEMM (i32)",
            c.vocab_size
        ));
    }
    if past(Some(c.hidden_size), i32_max) {
        return refuse(format!(
            "hidden_size {} past the GEMMs (i32)",
            c.hidden_size
        ));
    }
    if past(c.intermediate_size.checked_mul(2), u32_max) {
        return refuse(format!(
            "intermediate_size {}: 2 x intermediate past the experts' u32 rows",
            c.intermediate_size
        ));
    }
    if past(qkvd, i32_max) || past(qh.checked_add(kvh), u32_max) {
        return refuse(format!(
            "{qh} q heads and {kvh} kv heads of {}: [q; k; v] past the GEMMs (i32)",
            c.head_dim
        ));
    }
    if past(Some(c.sliding_window), u32_max) {
        return refuse(format!(
            "sliding_window {} past the kernels' u32",
            c.sliding_window
        ));
    }
    // Composite sizes: what the kernels take as u32 or as a grid's dimension once the chunk, the
    // heads and the window are combined, each refused here, its dimension named, so that no
    // launch wraps one.
    if o.max_ctx > GO_MAX_CTX {
        return refuse(format!(
            "max_ctx {} past {GO_MAX_CTX}: the attention kernels' last tile of keys would wrap u32",
            o.max_ctx
        ));
    }
    if past(o.chunk.checked_mul(k), GRID_Y_MAX) {
        return refuse(format!(
            "a prefill chunk of {} rows: its expert slots (x top {k}) past a grid's y axis \
             ({GRID_Y_MAX})",
            o.chunk
        ));
    }
    if o.ring && past(c.sliding_window.checked_add(o.chunk - 1), u32_max) {
        return refuse(format!(
            "a sliding ring of window {} + chunk {} - 1 rows past the kernels' u32",
            c.sliding_window, o.chunk
        ));
    }
    if past(o.chunk.checked_mul(qh), GRID_X_MAX) {
        return refuse(format!(
            "the split-K grid of chunk {} x {qh} q heads blocks past a grid's x axis ({GRID_X_MAX})",
            o.chunk
        ));
    }
    if past(qh.checked_add(kvh), GRID_X_MAX) {
        return refuse(format!(
            "the K/V write's grid of {qh} + {kvh} heads past a grid's x axis ({GRID_X_MAX})"
        ));
    }
    fits(c, o, Arena::new())
}

/// Refuses a plan that one allocation cannot hold after what `scratch` already counts: the plan
/// itself, laid out there and never allocated, its sizes and alignment, not a copy of its list.
/// Unknown splits count for the most `plan` takes.
fn fits(c: &GptOssConfig, o: GptOssOptions, mut scratch: Arena<Building>) -> Result<()> {
    let refuse = |what: String| format_err(format!("gpt-oss engine: {what}"));
    let laid = lay_out(c, o, o.splits.unwrap_or(GO_MAX_SPLITS), &mut scratch);
    if let Err(e) = laid {
        return refuse(format!("arena size: {e}"));
    }
    let bytes = scratch.planned_bytes();
    if bytes > isize::MAX as u64 {
        return refuse(format!(
            "arena size {bytes} past one allocation ({})",
            isize::MAX
        ));
    }
    Ok(())
}

fn mul(f: &[usize]) -> Result<u64> {
    f.iter()
        .try_fold(1u64, |a, &d| a.checked_mul(u64::try_from(d).ok()?))
        .ok_or_else(|| Error::Format("gpt-oss engine: a buffer size overflows".into()))
}

/// Plans the weights, then the buffers and caches, in a building arena, after the regions it
/// holds; refused, it is left as it was.
pub fn plan(
    c: &GptOssConfig,
    o: GptOssOptions,
    splits: u32,
    a: &mut Arena<Building>,
) -> Result<GptOssPlan> {
    let splits_known = GptOssOptions {
        splits: Some(splits),
        ..o
    };
    check(c, splits_known)?;
    fits(c, splits_known, a.after())?;
    lay_out(c, o, splits, a)
}

/// The regions of `plan`, for a config and options that `check` holds or is checking.
fn lay_out(
    c: &GptOssConfig,
    o: GptOssOptions,
    splits: u32,
    a: &mut Arena<Building>,
) -> Result<GptOssPlan> {
    let weights = weights::plan_gpt_oss(c, a)?;
    let d = Class::ClientData;
    let (h, i, e, k) = (
        c.hidden_size,
        c.intermediate_size,
        c.num_local_experts,
        c.num_experts_per_tok,
    );
    let (qd, kvd) = (c.q_dim(), c.kv_dim());
    let qkvd = qd + 2 * kvd;
    let ring = if o.ring {
        Some(ring_rows(c.sliding_window, o.chunk)?)
    } else {
        None
    };
    let n = o.chunk;
    let mut kc = Vec::with_capacity(c.num_hidden_layers);
    let mut vc = Vec::with_capacity(c.num_hidden_layers);
    let mut cache_rows = Vec::with_capacity(c.num_hidden_layers);
    for (l, t) in c.layer_types.iter().enumerate() {
        let rows = match (t, ring) {
            (LayerType::Sliding, Some(r)) => r,
            _ => o.max_ctx,
        };
        kc.push(a.alloc(&format!("l{l}.k"), mul(&[rows, kvd, 2])?, d)?);
        vc.push(a.alloc(&format!("l{l}.v"), mul(&[rows, kvd, 2])?, d)?);
        cache_rows.push(rows);
    }
    let bufs = GptOssBufs {
        token: a.alloc("token", 4, d)?,
        pos: a.alloc("pos", 4, d)?,
        x: a.alloc("x", mul(&[n, h, 2])?, d)?,
        residual: a.alloc("residual", mul(&[n, h, 4])?, d)?,
        normed: a.alloc("normed", mul(&[n, h, 2])?, d)?,
        qkv_f: a.alloc("qkv_f", mul(&[n, qkvd, 4])?, d)?,
        qkv: a.alloc("qkv", mul(&[n, qkvd, 2])?, d)?,
        q: a.alloc("q", mul(&[n, qd, 2])?, d)?,
        attn: a.alloc("attn", mul(&[n, qd, 2])?, d)?,
        o_f: a.alloc("o_f", mul(&[n, h, 4])?, d)?,
        o: a.alloc("o", mul(&[n, h, 2])?, d)?,
        router: a.alloc("router_logits", mul(&[n, e, 4])?, d)?,
        ids: a.alloc("expert_ids", mul(&[n, k, 4])?, d)?,
        weights: a.alloc("expert_weights", mul(&[n, k, 4])?, d)?,
        gate_up: a.alloc("gate_up", mul(&[n, k, 2 * i, 4])?, d)?,
        act: a.alloc("act", mul(&[n, k, i, 2])?, d)?,
        y: a.alloc("y", mul(&[n, k, h, 4])?, d)?,
        state: a.alloc(
            "split_state",
            mul(&[n, c.num_attention_heads, splits as usize, GO_SPLIT_STATE, 4])?,
            d,
        )?,
        prompt: a.alloc("prompt", mul(&[o.max_ctx, 4])?, d)?,
        starts: a.alloc(
            "chunk_starts",
            mul(&[o.max_ctx.div_ceil(n), 4])?,
            Class::Weights,
        )?,
        logits: a.alloc("logits", mul(&[c.vocab_size, 4])?, d)?,
        argmax: a.alloc("argmax", 4, d)?,
        k: kc,
        v: vc,
        cache_rows,
        inv_freq: a.alloc("inv_freq", mul(&[c.head_dim / 2, 4])?, Class::Weights)?,
        q_scale: a.alloc("q_scale", 4, Class::Weights)?,
        zero_ids: a.alloc("zero_ids", mul(&[o.chunk, 4])?, Class::Weights)?,
        workspace: a.alloc("cublas_workspace", CUBLAS_WORKSPACE, d)?,
    };
    Ok(GptOssPlan {
        weights,
        bufs,
        ring,
        splits,
    })
}

/// What `forward` keeps of each position's logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GptOssWant {
    /// Top ids and logits per position.
    pub top: usize,
    /// Full logits rows of the last `tail` positions.
    pub tail: usize,
    /// The residual stream after every layer at every position.
    pub trace: bool,
}

#[derive(Debug, Clone, Default)]
pub struct GptOssForward {
    /// The device's argmax per position.
    pub argmax: Vec<u32>,
    /// Per position: top ids (larger logit first, lower id on ties) and their logits.
    pub top_ids: Vec<Vec<u32>>,
    pub top_logits: Vec<Vec<f32>>,
    /// Per position: logsumexp of the logits, in f64.
    pub lse: Vec<f64>,
    /// The last `tail` logits rows, in order.
    pub tail: Vec<Vec<f32>>,
    /// `[layers][positions][hidden]` when traced: residual plus the layer's MoE output.
    pub layers: Vec<f32>,
}

pub struct GptOssEngine {
    c: GptOssConfig,
    o: GptOssOptions,
    p: GptOssPlan,
    /// One decode step (`step_launches`), captured at load. Dropped before the arena it runs on.
    graph: Option<Graph>,
    mode: DecodeMode,
    arena: Arena<Frozen<DeviceBacking>>,
    gpu: Gpu,
    factor: f32,
    /// The logits row of a session's last position, `vocab_size` values: here and not in the
    /// session, so that `scrub` reaches it when the session was forgotten.
    row: Wiped<f32>,
    poisoned: bool,
    /// A session was opened and its drop has not run (`mem::forget`): its bytes may be left.
    session_open: bool,
    /// Panics still to raise where a request has read client data back (`panic_after_reads`).
    #[cfg(feature = "fault-hooks")]
    panics: AtomicU64,
    /// Reads still to let through before them (`panic_after_reads_past`).
    #[cfg(feature = "fault-hooks")]
    panic_skips: AtomicU64,
}

/// A `GptOssForward` being built: wiped if it is dropped before it is handed over, on an
/// error, a zeroing that fails or a panic.
struct Partial(GptOssForward);

impl Partial {
    /// Room for `n` positions: no buffer of values grows, so none is left behind.
    fn new(n: usize) -> Self {
        Partial(GptOssForward {
            argmax: Vec::with_capacity(n),
            lse: Vec::with_capacity(n),
            ..Default::default()
        })
    }

    fn hand_over(mut self) -> GptOssForward {
        std::mem::take(&mut self.0)
    }
}

impl Drop for Partial {
    fn drop(&mut self) {
        let f = &mut self.0;
        wipe_vec(&mut f.argmax);
        f.top_ids.iter_mut().for_each(wipe_vec);
        f.top_logits.iter_mut().for_each(wipe_vec);
        wipe_vec(&mut f.lse);
        f.tail.iter_mut().for_each(wipe_vec);
        wipe_vec(&mut f.layers);
    }
}

/// Where a traced step writes its position's hidden states: position `at` of `of` in
/// `[layers][positions][hidden]`.
struct Trace<'a> {
    out: &'a mut [f32],
    at: usize,
    of: usize,
}

/// Top `k` of a row: larger logit first, then the lower index; and the row's logsumexp in f64.
/// The ranking of the whole row is wiped; the values returned are the caller's.
pub fn top_and_lse(row: &[f32], k: usize) -> (Vec<u32>, Vec<f32>, f64) {
    let mut idx = Wiped::<u32>::new((0..row.len() as u32).collect());
    let k = k.min(row.len());
    let cmp = |a: &u32, b: &u32| row[*b as usize].total_cmp(&row[*a as usize]).then(a.cmp(b));
    if k > 0 && k < idx.len() {
        idx.select_nth_unstable_by(k - 1, cmp);
    }
    let best = &mut idx[..k];
    best.sort_unstable_by(cmp);
    let m = row.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
    let s: f64 = row.iter().map(|&v| (v as f64 - m).exp()).sum();
    let logits = best.iter().map(|&j| row[j as usize]).collect();
    (best.to_vec(), logits, m + s.ln())
}

impl GptOssEngine {
    /// `config.json` and the safetensors of `dir`.
    pub fn load(dir: &Path, o: GptOssOptions) -> Result<Self> {
        let c = GptOssConfig::from_file(&dir.join("config.json"))?;
        check(&c, o)?;
        let src = Safetensors::open_dir(dir, DEFAULT_FILE_CAP)?;
        Self::load_from(c, &src, o)
    }

    pub fn load_from(c: GptOssConfig, src: &impl TensorSource, o: GptOssOptions) -> Result<Self> {
        check(&c, o)?;
        let gpu = Gpu::new()?;
        let splits = match o.splits {
            Some(p) => p,
            None => split_count(
                gpu.sms,
                gpu.blocks_per_sm(gpu.f.go_attention_split, SPLIT_BLOCK)?,
                c.num_attention_heads,
                o.max_ctx,
            )?,
        };
        let mut a = Arena::new();
        let p = plan(&c, o, splits, &mut a)?;
        let mut arena = a.freeze(|len| gpu.allocate(len))?;
        // The allocation holds what the device memory held before it. Zeroed before anything
        // here can fail; if this does, the arena is kept, not freed.
        arena.scrub_client_data()?;
        weights::upload_gpt_oss(&c, src, &p.weights, &mut arena)?;
        arena.write(p.bufs.inv_freq, 0, as_bytes(&inv_freq(&c)))?;
        arena.write(p.bufs.q_scale, 0, as_bytes(&[1.0f32]))?;
        arena.write(p.bufs.zero_ids, 0, &vec![0u8; o.chunk * 4])?;
        let starts: Vec<u32> = (0..o.max_ctx.div_ceil(o.chunk))
            .map(|k| (k * o.chunk) as u32)
            .collect();
        arena.write(p.bufs.starts, 0, as_bytes(&starts))?;
        // SAFETY: the workspace is a CUBLAS_WORKSPACE-byte slice of `arena`, which this engine
        // owns and drops after its last GEMM; only GEMMs use it.
        unsafe { gpu.set_cublas_workspace(arena.ptr(p.bufs.workspace)?, CUBLAS_WORKSPACE)? };
        let factor = attention_factor(&c);
        let row = Wiped::zeroed(c.vocab_size);
        let mut e = GptOssEngine {
            c,
            o,
            p,
            graph: None,
            mode: DecodeMode::Graph,
            arena,
            gpu,
            factor,
            row,
            poisoned: false,
            session_open: false,
            #[cfg(feature = "fault-hooks")]
            panics: AtomicU64::new(0),
            #[cfg(feature = "fault-hooks")]
            panic_skips: AtomicU64::new(0),
        };
        // Ends with the zeroing of the staging memory too, and the engine is not poisoned: a
        // first request that is refused finds zeros.
        e.capture_step()?;
        Ok(e)
    }

    pub fn config(&self) -> &GptOssConfig {
        &self.c
    }

    /// Positions a sequence may reach.
    pub fn max_ctx(&self) -> usize {
        self.o.max_ctx
    }

    /// GPU, cubin, driver and cuBLAS versions, arena size, and the plan's `describe`.
    pub fn describe(&self) -> String {
        let g = &self.gpu;
        format!(
            "{} (cc {}.{}, {} SMs, cubin {}), driver {}, cuBLAS {}, arena {} bytes; {}",
            g.name,
            g.cc.0,
            g.cc.1,
            g.sms,
            g.arch,
            g.driver_version,
            g.cublas_version,
            crate::arena::Backing::len(self.arena.backing()),
            self.p.describe(&self.c, self.o)
        )
    }

    /// The arena's regions as planned: labels, classes, offsets and lengths, no content.
    pub fn regions(&self) -> &[Region] {
        self.arena.regions()
    }

    /// Opens one request: feeds `prompt` position by position and holds the logits row of its
    /// last position. A refused prompt runs nothing; a failed opening leaves the client bytes
    /// zeroed (or the engine poisoned), and so does a panic inside it. This is the way out of a
    /// poisoned engine: before it reads the prompt it zeroes what a poisoned engine or a
    /// session forgotten without its drop (`mem::forget`) still holds, and it goes on only if
    /// that succeeded.
    pub fn session(&mut self, prompt: &[u32]) -> Result<GptOssSession<'_>> {
        if self.poisoned || self.session_open {
            self.scrub()?;
            self.session_open = false;
        }
        let cur = GptOssCursor::open(&self.c, self.o, prompt)?;
        // The session exists before the first launch: its drop zeroes on an error and on a
        // panic.
        self.session_open = true;
        let mut s = GptOssSession { e: self, cur };
        s.open(prompt)?;
        Ok(s)
    }

    /// Zeroes what a forgotten session or a zeroing that failed left, before `forward` or
    /// `greedy` looks at its arguments. An engine that was poisoned stays so: only `session`
    /// clears that.
    fn reclaim(&mut self) -> Result<()> {
        if self.poisoned || self.session_open {
            let poisoned = self.poisoned;
            self.scrub().map_err(|e| {
                let still = if poisoned { "poisoned, and " } else { "" };
                Error::Gpu(format!("gpt-oss engine: {still}{e}"))
            })?;
            self.poisoned = poisoned;
            self.session_open = false;
        }
        Ok(())
    }

    /// The next `n` times a request has read client data back from the device (a logits row,
    /// an argmax), it panics there, with that data on the device and on the host. For the
    /// tests of what follows a panic inside a request; only with the `fault-hooks` feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn panic_after_reads(&self, n: u64) {
        self.panic_after_reads_past(0, n);
    }

    /// As `panic_after_reads`, once `past` more reads have gone through.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn panic_after_reads_past(&self, past: u64, n: u64) {
        self.panics.store(n, Ordering::Relaxed);
        self.panic_skips.store(past, Ordering::Relaxed);
    }

    /// Where `panic_after_reads` strikes; nothing without the `fault-hooks` feature.
    fn seam(&self) {
        #[cfg(feature = "fault-hooks")]
        {
            let one = |c: &AtomicU64| {
                c.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
                    .is_ok()
            };
            if !one(&self.panic_skips) && one(&self.panics) {
                panic!("x0ne-core: GptOssEngine::panic_after_reads");
            }
        }
    }

    /// The host logits row the engine owns between two requests; only with the `fault-hooks`
    /// feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn held_row(&self) -> &[f32] {
        &self.row
    }

    /// Writes `data` at byte `at` of the client region `label`, as a request would leave it.
    /// For the tests of the zeroing check; only with the `fault-hooks` feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn write_client_region(&mut self, label: &str, at: u64, data: &[u8]) -> Result<()> {
        self.arena.write_client_region(label, at, data)
    }

    pub fn splits(&self) -> u32 {
        self.p.splits
    }

    pub fn ring(&self) -> Option<usize> {
        self.p.ring
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    pub fn decode_mode(&self) -> DecodeMode {
        self.mode
    }

    /// How the next steps are issued: the graph captured at load (the default), or the same
    /// launches one by one from the host, its witness.
    pub fn set_decode_mode(&mut self, mode: DecodeMode) -> Result<()> {
        if mode == DecodeMode::Graph && self.graph.is_none() {
            return Err(Error::Gpu("gpt-oss engine: no decode graph".into()));
        }
        self.mode = mode;
        Ok(())
    }

    /// Nodes of the decode graph.
    pub fn graph_nodes(&self) -> usize {
        self.graph.as_ref().map_or(0, Graph::nodes)
    }

    /// One step launched from the host on token 0 at position 0 (cuBLAS and the driver load
    /// their code lazily, which a capture must not see), then the capture of the same launches,
    /// then the zeroing of what the step wrote. The engine stays poisoned if any of it fails.
    fn capture_step(&mut self) -> Result<()> {
        self.graph = None;
        self.poisoned = true;
        let b = self.p.bufs.clone();
        self.arena.write(b.token, 0, &0u32.to_le_bytes())?;
        self.arena.write(b.pos, 0, &0u32.to_le_bytes())?;
        self.step_launches(None)?;
        self.gpu.sync()?;
        let graph = self.gpu.capture(|| self.step_launches(None))?;
        self.scrub()?;
        self.graph = Some(graph);
        Ok(())
    }

    /// Zeroes every client byte: the host row, then, once the stream has drained, each client
    /// region of the arena (its own list), then the staging memory of the copies between the
    /// host and the arena. Every zeroing is attempted whatever the others did; the first failure is the
    /// error. Poisoned until all of them succeeded; a caller that must leave the engine
    /// poisoned even then (a panic is unwinding) sets it again afterwards. An engine dropped
    /// after a failed zeroing of its arena does not free the device memory
    /// (`Arena::scrub_client_data`).
    fn scrub(&mut self) -> Result<()> {
        self.poisoned = true;
        wipe(&mut self.row);
        let mut first = self.gpu.sync().err();
        if let Err(e) = self.arena.scrub_client_data() {
            first.get_or_insert(e);
        }
        if let Err(e) = self.gpu.zero_staging() {
            first.get_or_insert(e);
        }
        match first {
            Some(e) => Err(Error::Gpu(format!("client data not zeroed: {e}"))),
            None => {
                self.poisoned = false;
                Ok(())
            }
        }
    }

    /// Runs `body` with a guard armed: if a panic unwinds through it the guard zeroes, and
    /// poisons the engine whether or not that zeroing succeeded.
    fn armed<T>(&mut self, body: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        struct Unwound<'a> {
            e: &'a mut GptOssEngine,
            done: bool,
        }
        impl Drop for Unwound<'_> {
            fn drop(&mut self) {
                if !self.done {
                    let _ = self.e.scrub();
                    self.e.poisoned = true;
                }
            }
        }
        let mut guard = Unwound {
            e: self,
            done: false,
        };
        let r = body(&mut *guard.e);
        guard.done = true;
        r
    }

    /// Zeroes after the error `e`, which carries the reason if that fails too.
    fn scrub_after(&mut self, e: Error) -> Error {
        match self.scrub() {
            Ok(()) => e,
            Err(z) => Error::Gpu(format!("{e}; and {z}")),
        }
    }

    /// Runs `body`, which puts client data on the device, then zeroes it whatever `body`
    /// returned, a panic included (`armed`); a zeroing that fails poisons the engine, and the
    /// result `body` built is dropped: it must wipe itself. Refused on a poisoned engine.
    fn scrubbed<T>(&mut self, body: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if self.poisoned {
            return Err(Error::Gpu(
                "gpt-oss engine: poisoned, a zeroing of client data failed or a request \
                 panicked; nothing runs until a session has zeroed it again"
                    .into(),
            ));
        }
        self.armed(|e| match body(e) {
            Ok(v) => e.scrub().map(|()| v),
            Err(err) => Err(e.scrub_after(err)),
        })
    }

    fn check_ids(&self, ids: &[u32], extra: usize) -> Result<()> {
        check_prompt(ids, extra, self.o.max_ctx, self.c.vocab_size)
    }

    /// One decode step: `token` at `pos`, its K/V written, logits into `logits`, argmax into
    /// `argmax`. With `trace`, the residual stream after each layer is read to the host.
    fn step(&mut self, token: u32, pos: usize, trace: Option<Trace>) -> Result<()> {
        let b = self.p.bufs.clone();
        self.arena.write(b.token, 0, &token.to_le_bytes())?;
        self.arena.write(b.pos, 0, &(pos as u32).to_le_bytes())?;
        match &self.graph {
            // SAFETY: captured from `step_launches` on this engine's arena, frozen at load and
            // dropped after the graph (field order).
            Some(g) if self.mode == DecodeMode::Graph && trace.is_none() => unsafe {
                self.gpu.launch_graph(g)
            },
            _ => self.step_launches(trace),
        }
    }

    /// The launches of one decode step on the device's `token` at the device's `pos`. Without a
    /// trace: no copy and no synchronization, what a capture requires.
    fn step_launches(&self, trace: Option<Trace>) -> Result<()> {
        let b = &self.p.bufs;
        self.rows(self.arena.ptr(b.token)?, self.arena.ptr(b.pos)?, 1, trace)?;
        self.head(0)
    }

    /// The prompt `ids` in chunks of `chunk` rows, positions 0 to n - 1, then the last row's
    /// logits into `logits` and its argmax into `argmax`. The prompt is copied to the device
    /// once, before the first launch; chunk k reads its tokens there and its first position in
    /// `starts` (k * chunk, written at load): nothing waits for the device and nothing is copied
    /// between the chunks. Each row computes, in each kernel, the operations of the decode at its
    /// position in their order: the decode's bits.
    fn prefill(&mut self, ids: &[u32]) -> Result<()> {
        let b = self.p.bufs.clone();
        let chunk = self.o.chunk;
        self.arena.write(b.prompt, 0, as_bytes(ids))?;
        let mut last = 0;
        for (k, part) in ids.chunks(chunk).enumerate() {
            let tokens = self.arena.addr(b.prompt, (k * chunk * 4) as u64)?;
            let pos0 = self.arena.addr(b.starts, (k * 4) as u64)?;
            self.rows(tokens, pos0, part.len(), None)?;
            last = part.len() - 1;
        }
        self.head(last)
    }

    /// `rows` rows (1 to `chunk`) through the embedding and every layer: the tokens at device
    /// address `tokens`, row r at the position read at `pos0` plus r. Launches only, but the
    /// trace's reads (one row). Every kernel takes the rows on its grid; at one row the launches
    /// are the decode step's.
    fn rows(&self, tokens: u64, pos0: u64, rows: usize, mut trace: Option<Trace>) -> Result<()> {
        let b = &self.p.bufs;
        let c = &self.c;
        let (h, e, k) = (c.hidden_size, c.num_local_experts, c.num_experts_per_tok);
        let (qh, kvh) = (c.num_attention_heads, c.num_key_value_heads);
        let (qd, kvd) = (c.q_dim(), c.kv_dim());
        let qkvd = qd + 2 * kvd;
        let u = |v: usize| v as u32;
        let blocks = |n: usize, per: usize| u(n.div_ceil(per));
        let n = u(rows);
        // The split-K grid's x axis, rows x q_heads: bounded by `check` for chunk rows.
        let split_x = rows
            .checked_mul(qh)
            .filter(|&x| x <= GRID_X_MAX)
            .map(u)
            .ok_or_else(|| {
                Error::Format(format!(
                    "gpt-oss engine: a split-K grid of {rows} x {qh} blocks past a grid's x axis"
                ))
            })?;
        let scale = 1.0 / (GO_HEAD_DIM as f32).sqrt();
        let eps = c.rms_norm_eps as f32;
        let window = u(c.sliding_window);
        let g = &self.gpu;
        let f = &self.arena;
        let w = &self.p.weights;
        if rows == 0 || rows > self.o.chunk {
            return format_err(format!(
                "gpt-oss engine: {rows} rows in a pass of at most {}",
                self.o.chunk
            ));
        }
        // SAFETY: every launch below takes slices of `f`, planned by `plan` for this config and
        // `chunk` rows: hidden, q/kv dims, experts, top-k and vocab as the kernels read them; the
        // activations hold `chunk` rows and rows <= chunk; `tokens` holds `rows` ids and `pos0`
        // one position, with pos0 + rows <= max_ctx (`check_ids`); a full layer's cache holds
        // max_ctx rows, a ring window + chunk - 1 (`ring_rows`), so no key a row reads is
        // overwritten by a later row of the pass; 256-byte aligned slices, hidden, q_dim and
        // intermediate multiples of 32, for the 16-byte loads. The arena outlives the stream's
        // work: `scrubbed` and the session's drop synchronize before it can go.
        unsafe {
            launch!(g, g.f.embedding, (n, 1), 128;
                f.ptr(w.embed)?, tokens, f.ptr(b.x)?, u(h), u(c.vocab_size))?;
            g.memset_u32(f.ptr(b.residual)?, 0, rows * h)?;
            for l in 0..c.num_hidden_layers {
                let lw = &w.layers[l];
                launch!(g, g.f.add_rmsnorm, (n, 1), 256;
                    f.ptr(b.residual)?, f.ptr(b.x)?, f.ptr(lw.input_norm)?, f.ptr(b.normed)?, u(h), eps)?;
                // The projections through Core's GEMV at one expert (id 0), one slot per row: a
                // row's bits do not depend on how many rows the call holds.
                launch!(g, g.f.moe_gemv_f32, (blocks(qkvd, 8), n), 256;
                    f.ptr(lw.qkv)?, f.ptr(b.zero_ids)?, f.ptr(b.normed)?, f.ptr(b.qkv_f)?, u(qkvd), u(h),
                    1u32, 1u32, u(h))?;
                launch!(g, g.f.bias_add_bf16, (blocks(qkvd, 256), n), 256;
                    f.ptr(b.qkv_f)?, f.ptr(lw.qkv_bias)?, f.ptr(b.qkv)?, u(qkvd))?;
                let cache = u32::try_from(b.cache_rows[l]).map_err(|_| {
                    Error::Format(format!(
                        "gpt-oss engine: layer {l}'s cache of {} rows past u32",
                        b.cache_rows[l]
                    ))
                })?;
                let sliding = c.layer_types[l] == LayerType::Sliding;
                let ring = sliding && self.p.ring.is_some();
                let kv_write = if ring {
                    g.f.go_ring_kv_write
                } else {
                    g.f.go_rope_kv_write
                };
                launch!(g, kv_write, (u(qh + kvh), n), 32;
                    f.ptr(b.qkv)?, f.ptr(b.inv_freq)?, f.ptr(b.q_scale)?, f.ptr(b.q)?,
                    f.ptr(b.k[l])?, f.ptr(b.v[l])?, pos0, u(qh), u(kvh), cache, 1u32, 1u32,
                    self.factor)?;
                // Sliding layers: the one-pass kernel, the decode's at one row and the same
                // function per row in the prefill's. Full layers: split-K by rows, P slices.
                match (ring, sliding, rows) {
                    (true, _, 1) => launch!(g, g.f.go_ring_decode, (u(qh), 1), 256;
                        f.ptr(b.q)?, f.ptr(b.k[l])?, f.ptr(b.v[l])?, f.ptr(lw.sinks)?, f.ptr(b.attn)?,
                        pos0, u(qh), u(kvh), cache, window, scale)?,
                    (true, _, _) => launch!(g, g.f.go_ring_prefill, (u(qh), n), 256;
                        f.ptr(b.q)?, f.ptr(b.k[l])?, f.ptr(b.v[l])?, f.ptr(lw.sinks)?, f.ptr(b.attn)?,
                        pos0, n, u(qh), u(kvh), cache, window, scale)?,
                    (false, true, 1) => launch!(g, g.f.go_attention_decode, (u(qh), 1), 256;
                        f.ptr(b.q)?, f.ptr(b.k[l])?, f.ptr(b.v[l])?, f.ptr(lw.sinks)?, f.ptr(b.attn)?,
                        pos0, u(qh), u(kvh), cache, window, scale)?,
                    (false, true, _) => launch!(g, g.f.go_attention_prefill, (u(qh), n), 256;
                        f.ptr(b.q)?, f.ptr(b.k[l])?, f.ptr(b.v[l])?, f.ptr(lw.sinks)?, f.ptr(b.attn)?,
                        pos0, n, u(qh), u(kvh), cache, window, scale)?,
                    (false, false, _) => {
                        let p = self.p.splits;
                        launch!(g, g.f.go_attention_split, (split_x, p), SPLIT_BLOCK;
                            f.ptr(b.q)?, f.ptr(b.k[l])?, f.ptr(b.v[l])?, f.ptr(b.state)?, pos0,
                            n, u(qh), u(kvh), cache, 0u32, p, scale)?;
                        launch!(g, g.f.go_attention_merge, (u(qh), n), 64;
                            f.ptr(b.state)?, f.ptr(lw.sinks)?, f.ptr(b.attn)?, pos0, n, u(qh),
                            cache, 0u32, p)?;
                    }
                }
                launch!(g, g.f.moe_gemv_f32, (blocks(h, 8), n), 256;
                    f.ptr(lw.o)?, f.ptr(b.zero_ids)?, f.ptr(b.attn)?, f.ptr(b.o_f)?, u(h), u(qd), 1u32,
                    1u32, u(qd))?;
                launch!(g, g.f.bias_add_bf16, (blocks(h, 256), n), 256;
                    f.ptr(b.o_f)?, f.ptr(lw.o_bias)?, f.ptr(b.o)?, u(h))?;
                launch!(g, g.f.add_rmsnorm, (n, 1), 256;
                    f.ptr(b.residual)?, f.ptr(b.o)?, f.ptr(lw.post_norm)?, f.ptr(b.normed)?, u(h), eps)?;
                launch!(g, g.f.moe_gemv_f32, (blocks(e, 8), n), 256;
                    f.ptr(lw.router)?, f.ptr(b.zero_ids)?, f.ptr(b.normed)?, f.ptr(b.router)?, u(e), u(h),
                    1u32, 1u32, u(h))?;
                launch!(g, g.f.bias_add_f32, (blocks(e, 256), n), 256;
                    f.ptr(b.router)?, f.ptr(lw.router_bias)?, u(e))?;
                launch!(g, g.f.moe_route, (n, 1), 128;
                    f.ptr(b.router)?, u(e), u(k), f.ptr(b.ids)?, f.ptr(b.weights)?)?;
                self.experts(l, rows)?;
                if let Some(t) = trace.as_mut() {
                    g.sync()?;
                    let mut r = Wiped::<u8>::zeroed(h * 4);
                    f.read(b.residual, 0, &mut r)?;
                    let mut x = Wiped::<u8>::zeroed(h * 2);
                    f.read(b.x, 0, &mut x)?;
                    let rs = r.as_chunks::<4>().0.iter().map(|v| f32::from_le_bytes(*v));
                    let xs = x
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|v| half::bf16::from_bits(u16::from_le_bytes(*v)).to_f32());
                    let to = &mut t.out[(l * t.of + t.at) * h..][..h];
                    for (o, (a, b)) in to.iter_mut().zip(rs.zip(xs)) {
                        *o = a + b;
                    }
                }
            }
        }
        Ok(())
    }

    /// The experts of layer `l` for `rows` rows: from `normed` and the routing (`ids`,
    /// `weights`, top_k per row) to the MoE output in `x`, bf16. The one place that chooses how
    /// experts run. Here, the decode's: the MXFP4 GEMV launched once for rows x top_k slots
    /// ([gate; up], the clamped SwiGLU, down), then the weighted combination; no launch shape
    /// depends on the routing, and each slot's operations are those of the decode.
    fn experts(&self, l: usize, rows: usize) -> Result<()> {
        let b = &self.p.bufs;
        let c = &self.c;
        let lw = &self.p.weights.layers[l];
        let (h, i, e, k) = (
            c.hidden_size,
            c.intermediate_size,
            c.num_local_experts,
            c.num_experts_per_tok,
        );
        let u = |v: usize| v as u32;
        let blocks = |n: usize, per: usize| u(n.div_ceil(per));
        let slots = u(rows * k);
        let (alpha, limit) = (SWIGLU_ALPHA as f32, c.swiglu_limit as f32);
        let g = &self.gpu;
        let f = &self.arena;
        // SAFETY: as in `rows`: rows <= chunk, and the expert buffers hold chunk x top_k slots;
        // an id past the last expert (a non-finite router logit) makes the GEMV write NaN.
        unsafe {
            launch!(g, g.f.moe_gemv_mxfp4_f32, (blocks(2 * i, 8), slots), 256;
                f.ptr(lw.gate_up_blocks)?, f.ptr(lw.gate_up_scales)?, f.ptr(lw.gate_up_bias)?,
                f.ptr(b.ids)?, f.ptr(b.normed)?, f.ptr(b.gate_up)?, u(2 * i), u(h), u(e), u(k), u(h))?;
            launch!(g, g.f.swiglu_clamped, (blocks(i, 256), slots), 256;
                f.ptr(b.gate_up)?, f.ptr(b.act)?, u(i), alpha, limit)?;
            launch!(g, g.f.moe_gemv_mxfp4_f32, (blocks(h, 8), slots), 256;
                f.ptr(lw.down_blocks)?, f.ptr(lw.down_scales)?, f.ptr(lw.down_bias)?,
                f.ptr(b.ids)?, f.ptr(b.act)?, f.ptr(b.y)?, u(h), u(i), u(e), 1u32, u(i))?;
            launch!(g, g.f.moe_combine, (blocks(h, 256), u(rows)), 256;
                f.ptr(b.y)?, f.ptr(b.weights)?, f.ptr(b.x)?, u(h), u(k))?;
        }
        Ok(())
    }

    /// The final norm of row `r` of the last pass into `normed` (its first row), the LM head on
    /// it (cuBLAS, one row) into `logits`, and the argmax.
    fn head(&self, r: usize) -> Result<()> {
        let b = &self.p.bufs;
        let c = &self.c;
        let h = c.hidden_size;
        let u = |v: usize| v as u32;
        let eps = c.rms_norm_eps as f32;
        let g = &self.gpu;
        let f = &self.arena;
        let w = &self.p.weights;
        // SAFETY: row r < chunk of the residual and of x (r is the last row of the pass that
        // just ran), the first row of `normed`; the LM head and argmax as in the decode.
        unsafe {
            launch!(g, g.f.add_rmsnorm, (1, 1), 256;
                f.addr(b.residual, (r * h * 4) as u64)?, f.addr(b.x, (r * h * 2) as u64)?,
                f.ptr(w.final_norm)?, f.ptr(b.normed)?, u(h), eps)?;
            g.gemm(
                f.ptr(w.lm_head)?,
                c.vocab_size,
                h,
                f.ptr(b.normed)?,
                1,
                f.ptr(b.logits)?,
                Out::F32,
            )?;
            launch!(g, g.f.argmax, (1, 1), 1024;
                f.ptr(b.logits)?, u(c.vocab_size), f.ptr(b.argmax)?)?;
        }
        Ok(())
    }

    /// K and V of layer `layer` at positions `at`, read back from the device, `kv_dim` bf16
    /// values per position in position order: a ring's position p is its row p % rows, and a
    /// ring holds the last `rows` positions only. Refused: a layer past the last, a position at
    /// or past `held` (the positions the caches hold), or one a ring no longer holds.
    #[cfg(feature = "fault-hooks")]
    fn kv_rows(
        &self,
        layer: usize,
        at: std::ops::Range<usize>,
        held: usize,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let b = &self.p.bufs;
        let Some(&rows) = b.cache_rows.get(layer) else {
            return format_err(format!("gpt-oss engine: no layer {layer}"));
        };
        let ring = self.c.layer_types[layer] == LayerType::Sliding && self.p.ring.is_some();
        let oldest = if ring { held.saturating_sub(rows) } else { 0 };
        if at.start > at.end || at.end > held || at.start < oldest {
            return format_err(format!(
                "gpt-oss engine: positions {at:?} of layer {layer} ({held} held, {rows} rows)"
            ));
        }
        let width = self.c.kv_dim() * 2;
        self.gpu.sync()?;
        let mut all = (
            Wiped::<u8>::zeroed(rows * width),
            Wiped::<u8>::zeroed(rows * width),
        );
        self.arena.read(b.k[layer], 0, &mut all.0)?;
        self.arena.read(b.v[layer], 0, &mut all.1)?;
        let pick = |plane: &[u8]| -> Vec<u8> {
            let mut out = Vec::with_capacity(at.len() * width);
            for p in at.clone() {
                let r = if ring { p % rows } else { p };
                out.extend_from_slice(&plane[r * width..(r + 1) * width]);
            }
            out
        };
        Ok((pick(&all.0), pick(&all.1)))
    }

    /// A prompt at positions 0 to n - 1: position by position at chunk 1, else `prefill`.
    fn feed(&mut self, prompt: &[u32]) -> Result<()> {
        if self.o.chunk == 1 {
            for (t, &id) in prompt.iter().enumerate() {
                self.step(id, t, None)?;
            }
            Ok(())
        } else {
            self.prefill(prompt)
        }
    }

    fn read_argmax(&self) -> Result<u32> {
        self.gpu.sync()?;
        let mut v = [0u8; 4];
        self.arena.read(self.p.bufs.argmax, 0, &mut v)?;
        let t = u32::from_le_bytes(v);
        self.seam();
        if t as usize >= self.c.vocab_size {
            return format_err(format!("gpt-oss engine: argmax {t:#x} (a NaN logit)"));
        }
        Ok(t)
    }

    /// The logits row into the engine's own host row, once the stream has drained.
    fn read_row(&mut self) -> Result<()> {
        self.gpu.sync()?;
        self.arena
            .read(self.p.bufs.logits, 0, as_bytes_mut(&mut self.row))?;
        self.seam();
        Ok(())
    }

    fn read_logits(&self) -> Result<Wiped<f32>> {
        self.gpu.sync()?;
        let mut v = Wiped::zeroed(self.c.vocab_size);
        self.arena
            .read(self.p.bufs.logits, 0, as_bytes_mut(&mut v))?;
        self.seam();
        Ok(v)
    }

    /// Every position of `ids` in order, what `want` asks of its logits.
    pub fn forward(&mut self, ids: &[u32], want: GptOssWant) -> Result<GptOssForward> {
        self.reclaim()?;
        self.check_ids(ids, 0)?;
        let out = self.scrubbed(|s| {
            let n = ids.len();
            let mut p = Partial::new(n);
            let out = &mut p.0;
            if want.trace {
                out.layers = vec![0.0; n * s.c.num_hidden_layers * s.c.hidden_size];
            }
            for (t, &id) in ids.iter().enumerate() {
                let trace = want.trace.then_some(Trace {
                    out: &mut out.layers,
                    at: t,
                    of: n,
                });
                s.step(id, t, trace)?;
                out.argmax.push(s.read_argmax()?);
                let row = s.read_logits()?;
                let (ti, tl, lse) = top_and_lse(&row, want.top);
                out.top_ids.push(ti);
                out.top_logits.push(tl);
                out.lse.push(lse);
                if n - t <= want.tail {
                    out.tail.push(row.into_vec());
                }
            }
            Ok(p)
        })?;
        Ok(out.hand_over())
    }

    /// The prompt, then up to `n` tokens picked by the device's argmax, stopping after a token
    /// of `stop`. Returns the tokens and the seconds of each generated token's step.
    pub fn greedy(
        &mut self,
        prompt: &[u32],
        n: usize,
        stop: &[u32],
    ) -> Result<(Vec<u32>, Vec<f64>)> {
        self.reclaim()?;
        self.check_ids(prompt, n)?;
        let (out, secs) = self.scrubbed(|s| {
            s.feed(prompt)?;
            let (mut out, mut secs) = (Wiped::with_capacity(n), Vec::with_capacity(n));
            let mut next = s.read_argmax()?;
            for j in 0..n {
                out.push(next);
                if stop.contains(&next) || j + 1 == n {
                    break;
                }
                let t0 = Instant::now();
                s.step(next, prompt.len() + j, None)?;
                next = s.read_argmax()?;
                secs.push(t0.elapsed().as_secs_f64());
            }
            Ok((out, secs))
        })?;
        Ok((out.into_vec(), secs))
    }

    /// Labels of the client regions of the arena that hold a byte other than zero, every one
    /// read back from the device (`Arena::client_regions_not_zero`).
    pub fn client_regions_not_zero(&self) -> Result<Vec<String>> {
        self.arena.client_regions_not_zero()
    }

    /// True when every byte of every client region of the arena reads zero (after a call):
    /// the arena's own list of regions, none left out.
    pub fn client_data_is_zero(&self) -> Result<bool> {
        Ok(self.client_regions_not_zero()?.is_empty())
    }
}

impl Drop for GptOssEngine {
    fn drop(&mut self) {
        // The staging memory too: the context that owns it may outlive the engine. Tried twice: an
        // arena whose zeroing failed is kept, its client bytes in it, for the life of the process,
        // which one refused call must not cost.
        if self.scrub().is_err() {
            let _ = self.scrub();
        }
    }
}

/// One request on the engine: the prompt is fed when the session opens; each `step` feeds
/// the token the caller chose and computes the logits of the next position. Client bytes are
/// zeroed by `finish`, on drop, or at once by a step that fails or panics.
///
/// A step after `finish` does not compile:
///
/// ```compile_fail
/// use x0ne_core_runtime::gpt_oss_engine::GptOssEngine;
/// fn after(e: &mut GptOssEngine) {
///     let mut s = e.session(&[1, 2, 3]).unwrap();
///     s.finish().unwrap();
///     s.step(4).unwrap();
/// }
/// ```
///
/// The same code without that step compiles:
///
/// ```no_run
/// use x0ne_core_runtime::gpt_oss_engine::GptOssEngine;
/// fn after(e: &mut GptOssEngine) {
///     let mut s = e.session(&[1, 2, 3]).unwrap();
///     s.step(4).unwrap();
///     s.finish().unwrap();
/// }
/// ```
pub struct GptOssSession<'e> {
    e: &'e mut GptOssEngine,
    cur: GptOssCursor,
}

impl GptOssSession<'_> {
    /// Every position of the prompt (prefilled in chunks when `chunk` > 1), then the last
    /// one's logits row.
    fn open(&mut self, prompt: &[u32]) -> Result<()> {
        self.e.feed(prompt)?;
        self.e.read_row()
    }

    /// f32 logits of the last position, `vocab_size` values; empty after a failed step (the
    /// row is no longer the next position's, and is zeroed).
    pub fn logits(&self) -> &[f32] {
        if self.cur.is_failed() {
            return &[];
        }
        &self.e.row
    }

    /// Positions in the K/V caches.
    pub fn position(&self) -> usize {
        self.cur.position()
    }

    /// One step on `token`. A token outside the vocabulary or a full context is refused with
    /// the session unchanged, its logits included; a device failure or a panic ends the
    /// session's steps, and every client byte is zeroed before this returns or unwinds.
    pub fn step(&mut self, token: u32) -> Result<()> {
        let GptOssSession { e, cur } = self;
        cur.step(token, |pos| {
            e.armed(|e| {
                e.step(token, pos, None)
                    .and_then(|()| e.read_row())
                    .map_err(|err| e.scrub_after(err))
            })
        })
    }

    /// Zeroes the client bytes and reports a failure to do so (the engine is then poisoned).
    pub fn finish(mut self) -> Result<()> {
        self.end()
    }

    /// The end of the session. An engine a step poisoned stays so until the next session.
    fn end(&mut self) -> Result<()> {
        self.cur.finish();
        let poisoned = self.e.poisoned;
        self.e.scrub()?;
        self.e.poisoned = poisoned;
        Ok(())
    }

    /// `GptOssEngine::panic_after_reads` while the session holds the engine; only with the
    /// `fault-hooks` feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn panic_after_reads(&self, n: u64) {
        self.e.panic_after_reads(n)
    }

    /// K and V of layer `layer` at positions `at` (`GptOssEngine::kv_rows`), for the tests of the
    /// prefill's bits against the decode's; only with the `fault-hooks` feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn kv_rows(&self, layer: usize, at: std::ops::Range<usize>) -> Result<(Vec<u8>, Vec<u8>)> {
        self.e.kv_rows(layer, at, self.cur.position())
    }

    /// The logits row the session holds, a failed session's included; only with the
    /// `fault-hooks` feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn held_row(&self) -> &[f32] {
        &self.e.row
    }

    /// `GptOssEngine::client_regions_not_zero` while the session holds the engine: the
    /// positive control of the zeroing tests; only with the `fault-hooks` feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn client_regions_not_zero(&self) -> Result<Vec<String>> {
        self.e.client_regions_not_zero()
    }
}

/// A session that ends without `finish` (an error, a caller that stops, a panic) zeroes here.
impl Drop for GptOssSession<'_> {
    fn drop(&mut self) {
        if !self.cur.is_finished() {
            let _ = self.end();
            // A panic is unwinding through the session: as for the whole calls, the engine is
            // poisoned whether or not the zeroing succeeded.
            if std::thread::panicking() {
                self.e.poisoned = true;
            }
        }
        self.e.session_open = false;
    }
}
