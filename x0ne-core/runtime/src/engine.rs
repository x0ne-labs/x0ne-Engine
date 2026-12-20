//! E2 engine: Qwen3 dense bf16 on GPU 0, cuBLAS for every projection. One arena (weights,
//! KV cache, activations, logits, cuBLAS workspace) is frozen at load; client bytes are zeroed
//! after each request. The decode step (embedding, 36 layers, final norm, lm_head, argmax,
//! position advance) is captured once into a CUDA graph and replayed per token: the token
//! and the position stay on the device, the host receives 4 bytes per token.
//! Per layer: add_rmsnorm, qkv, qk_norm_rope_kv_write (Ministral 3: rope_kv_write), attention, o,
//! add_rmsnorm, gate_up, swiglu, down.
//! E3: the decode attention is split-K (P blocks per q head over interleaved 128-key tiles,
//! then a merge per q head in a fixed order); E2's per-head kernel stays selectable.
//! `Session`: a caller that picks each token itself (a server) gets the prefill's last logits
//! row, then per step sends one token up, replays the graph and gets one logits row back.
//! `Session::into_greedy`: the device picks and feeds each token itself, the host reads 4 bytes.
//! GM1, Qwen3-MoE: the feed-forward is the router GEMM (f32 logits), the routing kernel, the
//! [gate; up] and down GEMVs of the chosen experts (indices read on the device), SwiGLU and the
//! weighted combination. A MoE engine prefills by chunks through the dense constant-shape block
//! (`MoePrefill::Dense`): every expert on every row, [gate; up] as one GEMM, down as one batched
//! GEMM, then a combination that keeps the chosen experts' terms by selection, so that no
//! address, size or launch of a prefill depends on the routing. The decode step keeps the GEMVs.
//! Ministral 3 (its text model): Qwen3 dense with another preparation of q and k, `QkPrep::Rope`:
//! no q/k norm, YaRN's frequencies and attention factor, Llama 4's query scale on q; one kernel
//! (`rope_kv_write`) takes the place of `qk_norm_rope_kv_write` in every pass and in the graph.
//!
//! Client data never outlives its request on the device. Every entry point that puts some there
//! (`run`, `stats`, `logits_at`, the `greedy` family, `moe_routing`, `session`) zeroes it on
//! the way out, and holds a guard that zeroes it when a panic unwinds through the call; such a
//! panic, like a zeroing that fails, poisons the engine: those entry points then refuse to
//! work, except `session`, which zeroes again before it opens. An engine that is dropped zeroes
//! first, and device memory that could not be zeroed is kept, not freed.

use crate::arena::{Arena, Building, Class, Frozen, Slice};
use crate::config::{self, Ministral3Config, MoeConfig, Qwen3Config};
use crate::error::{format_err, Error, Result};
#[cfg(feature = "fault-hooks")]
use crate::gpu::Faults;
use crate::gpu::{DeviceBacking, Gpu, Graph, HostFloats, HostWords, Out, SplitPlan};
use crate::launch;
use crate::metrics;
use crate::ops::{
    as_bytes, as_bytes_mut, attn_scale, dense_swiglu_tokens, inv_freq, launch_prefill,
    launch_split, query_scales, read_vec, read_wiped, split_state_bytes, yarn_inv_freq,
    CUBLAS_WORKSPACE,
};
use crate::st::{Safetensors, TensorSource, DEFAULT_FILE_CAP};
use crate::weights::{self, WeightSlices};
use crate::wipe::{Plain, Wipe, Wiped};
use std::path::Path;
#[cfg(feature = "fault-hooks")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub use crate::gpu::Counts;
pub use crate::ops::{DecodeAttention, PrefillAttention, SplitMerge};

/// The split-K merge of a loaded engine (when its kernel is grouped) and of
/// `Kernels::attention_decode_split`.
pub const DEFAULT_SPLIT_MERGE: SplitMerge = SplitMerge::Kernel;

/// The prefill attention of a loaded engine (E4: the tensor-core kernel).
pub const DEFAULT_PREFILL_ATTENTION: PrefillAttention = PrefillAttention::Mma;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineOptions {
    pub max_ctx: usize,
}

/// How logits are produced: one prefill over the sequence, or one decode step per token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Route {
    Prefill,
    Decode,
}

/// How a decode step is issued: every launch from the host (E1), or the graph captured at
/// load, replayed per token, token and position read on the device (E2, the default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecodeMode {
    Eager,
    Graph,
}

/// How a MoE engine prefills (`Engine::set_moe_prefill`). The decode step is the same captured
/// graph under every route: the chosen experts' GEMVs, one row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MoePrefill {
    /// Chunks of rows through every expert, the chosen experts' terms kept by selection (never
    /// by a product with zero). The GEMMs, their sizes, their addresses and the number of
    /// launches depend on the number of rows of the chunk only, never on the routing or on the
    /// text. The default.
    #[default]
    Dense,
    /// Chunks of rows through the chosen experts' GEMVs, as the decode step runs them: the time
    /// can follow the routing, hence the text. Test control, never served.
    Sparse,
    /// One row per pass through the decode kernels.
    Decode,
}

/// Per position i: argmax and log-sum-exp of the logits predicting token i + 1, and the
/// log-probability of the actual token i + 1 (NaN at the last position).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PosStats {
    pub argmax: u32,
    pub logsumexp: f32,
    pub next_logprob: f32,
}

/// Rows of one prefill launch sequence. Activations and logits are sized for it.
pub const PREFILL_CHUNK: usize = 512;

/// Decode steps in flight ahead of the host in graph mode: one host word (and its event) each.
const RING: usize = 16;

/// Most steps a greedy session runs ahead of its caller (`Session::into_greedy_ahead`).
pub const GREEDY_AHEAD_MAX: usize = RING - 1;

/// Steps `Session::into_greedy` runs ahead of its caller. X7 on the 5090, 2026-11-04: 8B decode
/// at 2 ahead is within 0.02 % of 15 ahead (82.10 against 82.08 tok/s at 16k) and a stop waits
/// 28 ms instead of 186 ms; 1 ahead loses 0.1 to 0.24 %.
pub const GREEDY_AHEAD: usize = 2;

/// What a family does to q and k between their projection and the attention.
#[derive(Debug, Clone, Copy, PartialEq)]
enum QkPrep {
    /// Qwen3: RMSNorm of each head, then RoPE.
    NormRope,
    /// Ministral 3: RoPE whose cos and sin are multiplied by `attention_factor` (YaRN), then q
    /// times the query scale of its position: entry `min(pos / period, blocks - 1)` of
    /// `Bufs::q_scale`.
    Rope {
        attention_factor: f32,
        period: u32,
        blocks: u32,
    },
}

/// The RoPE of a Ministral 3 engine, computed on the host before any device memory is taken.
struct RopeTables {
    /// `head_dim / 2` frequencies: YaRN's, or plain RoPE's when the config has no YaRN.
    inv_freq: Vec<f32>,
    attention_factor: f32,
    /// Positions per entry of `scales`.
    period: usize,
    /// The query scale of each block of `period` positions below `max_ctx`.
    scales: Vec<f32>,
}

impl RopeTables {
    fn of(m: &Ministral3Config, max_ctx: usize) -> Result<RopeTables> {
        let (head_dim, theta) = (m.base.head_dim, m.base.rope_theta);
        let (inv_freq, attention_factor) = match &m.rope.yarn {
            None => (inv_freq(head_dim, theta as f32)?, 1.0),
            Some(y) => {
                // The config reader refuses such a factor; a config built by hand is refused here.
                let cs = y.attention_factor as f32;
                if !(cs > 0.0 && cs.is_normal()) {
                    return format_err("the attention factor is not a positive normal f32");
                }
                (yarn_inv_freq(head_dim, theta, y)?, cs)
            }
        };
        let period = m.rope.original_max_position_embeddings;
        let scales = query_scales(m.rope.llama_4_scaling_beta, period, max_ctx)?;
        if inv_freq.iter().chain(&scales).any(|x| !x.is_finite()) {
            return format_err("a RoPE frequency or a query scale is not finite");
        }
        Ok(RopeTables {
            inv_freq,
            attention_factor,
            period,
            scales,
        })
    }
}

/// Client buffers (all `Class::ClientData` but `inv_freq` and `q_scale`).
struct Bufs {
    inv_freq: Slice,
    /// Ministral 3 only: the query scale of each block of positions, f32.
    q_scale: Option<Slice>,
    /// [layer][k|v][max_ctx][kv_dim] bf16.
    kv: Slice,
    tokens: Slice,
    pos: Slice,
    residual: Slice,
    delta: Slice,
    normed: Slice,
    qkv: Slice,
    q: Slice,
    attn: Slice,
    gate_up: Slice,
    act: Slice,
    logits: Slice,
    argmax: Slice,
    workspace: Slice,
    /// Split-K partial states of one decode step: [q_heads][P][SPLIT_STATE] f32.
    attn_state: Slice,
    /// One u32 per kv head for the last-block merge (option 7); the kernel leaves it at 0.
    attn_counter: Slice,
    moe: Option<MoeBufs>,
}

/// The MoE block's buffers. `gate_up` and `act` of `Bufs` hold `num_experts` rows per token:
/// the dense prefill's; the GEMV routes use the first `top_k` per token.
struct MoeBufs {
    /// `[chunk][num_experts]` f32.
    router_logits: Slice,
    /// `[layer][chunk][top_k]` u32: each layer keeps its routing until the next step.
    ids: Slice,
    /// `[layer][chunk][top_k]` f32.
    weights: Slice,
    /// `[chunk][top_k][hidden]` f32: the down outputs before the combination (GEMV routes).
    y: Slice,
    /// `[chunk][num_experts][hidden]` f32: every expert's down output (dense prefill).
    dense_y: Slice,
}

pub struct Engine {
    // Dropped before the arena and the device: they replay into it.
    graph: Option<Graph>,
    ring: Option<HostWords>,
    /// A session's logits row (vocab_size values) and its fed token, page-locked.
    host_logits: Option<HostFloats>,
    host_token: Option<HostWords>,
    /// A zeroing failed, or a panic unwound through a request: nothing runs until `session`
    /// has zeroed again.
    poisoned: bool,
    /// Set when a session opens, cleared by its drop after the zeroing: still set after a
    /// session forgotten with `mem::forget`, and then a route change and a new session are refused.
    session_open: bool,
    /// Panics still to raise where a request has read client data back (`panic_after_reads`).
    #[cfg(feature = "fault-hooks")]
    panics: AtomicU64,
    /// The timed events between the steps of the prefill passes (`steps_begin`).
    #[cfg(feature = "step-timing")]
    steps: std::cell::RefCell<StepTimer>,
    cfg: Qwen3Config,
    /// How q and k are made ready for the attention: the family's.
    qk: QkPrep,
    /// `Some`: Qwen3-MoE, every layer's feed-forward is this sparse block.
    moe: Option<MoeConfig>,
    /// How a MoE engine prefills (unused by a dense one).
    moe_prefill: MoePrefill,
    max_ctx: usize,
    chunk: usize,
    gpu: Gpu,
    arena: Arena<Frozen<DeviceBacking>>,
    w: WeightSlices,
    b: Bufs,
    mode: DecodeMode,
    attention: DecodeAttention,
    /// The attention kernel of the prefill passes (not in the decode graph).
    prefill: PrefillAttention,
    /// The split-K launch (kernel, grid, P), fixed at load from the GPU's SMs and occupancy.
    split: SplitPlan,
    merge: SplitMerge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Attn {
    Decode,
    Prefill,
}

fn u32_of(v: usize) -> u32 {
    u32::try_from(v).expect("checked at load: every size fits u32")
}

/// `q_scales`: the entries of Ministral 3's query scale table; `None` plans no table.
fn plan_bufs(
    c: &Qwen3Config,
    moe: Option<&MoeConfig>,
    q_scales: Option<usize>,
    max_ctx: usize,
    chunk: usize,
    splits: u32,
    a: &mut Arena<Building>,
) -> Result<Bufs> {
    let cd = Class::ClientData;
    let (h, n, l) = (
        c.hidden_size as u64,
        chunk as u64,
        c.num_hidden_layers as u64,
    );
    // Each size is a product of config values: an overflow is refused, never wrapped.
    let mut buf = |label: &str, factors: &[u64], class: Class| {
        let len = factors
            .iter()
            .try_fold(1u64, |p, &f| p.checked_mul(f))
            .ok_or_else(|| Error::Arena(format!("{label}: its size overflows")))?;
        a.alloc(label, len, class)
    };
    // SwiGLU rows per token: one, or one per expert (the dense MoE prefill runs them all).
    let (per_token, inter) = match moe {
        None => (1, c.intermediate_size as u64),
        Some(m) => (m.num_experts as u64, m.moe_intermediate_size as u64),
    };
    let moe_bufs = match moe {
        None => None,
        Some(m) => {
            let (e, k) = (m.num_experts as u64, m.num_experts_per_tok as u64);
            Some(MoeBufs {
                router_logits: buf("moe_router_logits", &[n, e, 4], cd)?,
                ids: buf("moe_ids", &[l, n, k, 4], cd)?,
                weights: buf("moe_weights", &[l, n, k, 4], cd)?,
                y: buf("moe_y", &[n, k, h, 4], cd)?,
                dense_y: buf("moe_dense_y", &[n, e, h, 4], cd)?,
            })
        }
    };
    let kv = [l, 2, max_ctx as u64, c.kv_dim() as u64, 2];
    let (qkv, q) = (c.qkv_rows() as u64, c.q_dim() as u64);
    Ok(Bufs {
        inv_freq: buf("inv_freq", &[(c.head_dim / 2) as u64, 4], Class::Weights)?,
        q_scale: match q_scales {
            Some(n) => Some(buf("q_scale", &[n as u64, 4], Class::Weights)?),
            None => None,
        },
        kv: buf("kv_cache", &kv, cd)?,
        tokens: buf("tokens", &[n, 4], cd)?,
        pos: buf("pos", &[4], cd)?,
        residual: buf("residual", &[n, h, 4], cd)?,
        delta: buf("delta", &[n, h, 2], cd)?,
        normed: buf("normed", &[n, h, 2], cd)?,
        qkv: buf("qkv", &[n, qkv, 2], cd)?,
        q: buf("q", &[n, q, 2], cd)?,
        attn: buf("attn", &[n, q, 2], cd)?,
        gate_up: buf("gate_up", &[n, per_token, 2, inter, 2], cd)?,
        act: buf("act", &[n, per_token, inter, 2], cd)?,
        logits: buf("logits", &[n, c.vocab_size as u64, 4], cd)?,
        argmax: buf("argmax", &[n, 4], cd)?,
        workspace: buf("cublas_workspace", &[CUBLAS_WORKSPACE], cd)?,
        attn_state: buf(
            "attention_split_state",
            &[split_state_bytes(c.num_attention_heads, splits)],
            cd,
        )?,
        attn_counter: buf(
            "attention_split_counter",
            &[c.num_key_value_heads as u64, 4],
            cd,
        )?,
        moe: moe_bufs,
    })
}

/// The product of `factors`, `None` past usize, which is past u32 as well.
fn product(factors: &[usize]) -> Option<usize> {
    factors.iter().try_fold(1usize, |p, &f| p.checked_mul(f))
}

/// True when every size fits the u32 a kernel takes.
fn all_fit_u32(sizes: &[Option<usize>]) -> bool {
    sizes
        .iter()
        .all(|s| s.is_some_and(|v| u32::try_from(v).is_ok()))
}

/// Limits of the kernels and of the u32 sizes they take.
fn check_config(c: &Qwen3Config, moe: Option<&MoeConfig>, opts: EngineOptions) -> Result<()> {
    if let Some(m) = moe {
        if m.num_experts == 0 || m.num_experts > crate::ops::MOE_MAX_EXPERTS {
            return format_err(format!(
                "num_experts {} outside 1..={}",
                m.num_experts,
                crate::ops::MOE_MAX_EXPERTS
            ));
        }
        if m.num_experts_per_tok == 0 || m.num_experts_per_tok > 32 {
            return format_err(format!(
                "num_experts_per_tok {} outside 1..=32",
                m.num_experts_per_tok
            ));
        }
        if m.moe_intermediate_size == 0 || !m.moe_intermediate_size.is_multiple_of(8) {
            return format_err("moe_intermediate_size is not a positive multiple of 8");
        }
        let big = [
            product(&[m.num_experts, 2, m.moe_intermediate_size]),
            product(&[m.num_experts_per_tok, c.hidden_size]),
        ];
        if !all_fit_u32(&big) {
            return format_err("a MoE dimension exceeds u32");
        }
        // cuBLAS takes the dense prefill's dimensions as i32: [gate; up] of every expert as one
        // matrix, and the rows of act and dense_y, num_experts wide.
        let dense = [
            product(&[m.num_experts, 2, m.moe_intermediate_size]),
            product(&[m.num_experts, c.hidden_size]),
        ];
        if !dense
            .iter()
            .all(|s| s.is_some_and(|v| i32::try_from(v).is_ok()))
        {
            return format_err("a dense MoE prefill dimension exceeds i32");
        }
    }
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
    if opts.max_ctx == 0 || opts.max_ctx > c.max_position_embeddings {
        return format_err(format!(
            "max_ctx {} outside 1..={}",
            opts.max_ctx, c.max_position_embeddings
        ));
    }
    let big = [
        Some(c.vocab_size),
        Some(c.hidden_size),
        product(&[c.intermediate_size, 2]),
        Some(c.qkv_rows()),
        product(&[opts.max_ctx, c.kv_dim()]),
    ];
    if !all_fit_u32(&big) {
        return format_err("a dimension exceeds u32");
    }
    Ok(())
}

impl Engine {
    pub fn load(model_dir: &Path, opts: EngineOptions) -> Result<Engine> {
        let model = config::read_model(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
        check_config(model.base(), model.moe().map(|m| &m.moe), opts)?;
        let src = Safetensors::open_dir(model_dir, DEFAULT_FILE_CAP)?;
        Engine::build(model, &src, opts)
    }

    /// `load` from a config text and tensors already in memory (`st::SliceSource`).
    pub fn load_from(
        config_json: &str,
        weights: &impl TensorSource,
        opts: EngineOptions,
    ) -> Result<Engine> {
        let model = config::read_model(config_json)?;
        check_config(model.base(), model.moe().map(|m| &m.moe), opts)?;
        Engine::build(model, weights, opts)
    }

    fn build(model: config::Model, src: &impl TensorSource, opts: EngineOptions) -> Result<Engine> {
        use config::Model;
        let cfg = model.base().clone();
        match &model {
            Model::Qwen3(c) => weights::check(c, src)?,
            Model::Qwen3Moe(m) => weights::check_moe(m, src)?,
            // The names of the vision tower's tensors, which nothing reads.
            Model::Ministral3(m) => drop(weights::check_ministral3(m, src)?),
        }
        // Ministral 3's RoPE: refused here, before the device, when it cannot be computed.
        let rope = match &model {
            Model::Ministral3(m) => Some(RopeTables::of(m, opts.max_ctx)?),
            _ => None,
        };
        let qk = match &rope {
            None => QkPrep::NormRope,
            Some(t) => QkPrep::Rope {
                attention_factor: t.attention_factor,
                period: u32::try_from(t.period)
                    .map_err(|_| Error::Format("the query scale's period exceeds u32".into()))?,
                blocks: u32::try_from(t.scales.len())
                    .map_err(|_| Error::Format("the query scale's table exceeds u32".into()))?,
            },
        };
        let gpu = Gpu::new()?;
        let chunk = PREFILL_CHUNK.min(opts.max_ctx);
        let split = gpu.split_plan(cfg.num_attention_heads, cfg.num_key_value_heads)?;
        let mut a = Arena::new();
        let w = match &model {
            Model::Qwen3(c) => weights::plan(c, &mut a)?,
            Model::Qwen3Moe(m) => weights::plan_moe(m, &mut a)?,
            Model::Ministral3(m) => weights::plan_ministral3(m, &mut a)?,
        };
        let moe_cfg = model.moe().map(|m| m.moe.clone());
        let b = plan_bufs(
            &cfg,
            moe_cfg.as_ref(),
            rope.as_ref().map(|t| t.scales.len()),
            opts.max_ctx,
            chunk,
            split.splits,
            &mut a,
        )?;
        let mut arena = a.freeze(|len| gpu.allocate(len))?;
        match &model {
            Model::Qwen3(c) => weights::upload(c, src, &w, &mut arena)?,
            Model::Qwen3Moe(m) => weights::upload_moe(m, src, &w, &mut arena)?,
            Model::Ministral3(m) => weights::upload_ministral3(m, src, &w, &mut arena)?,
        };
        match (&rope, b.q_scale) {
            (None, None) => arena.write(
                b.inv_freq,
                0,
                as_bytes(&inv_freq(cfg.head_dim, cfg.rope_theta as f32)?),
            )?,
            (Some(t), Some(q_scale)) => {
                arena.write(b.inv_freq, 0, as_bytes(&t.inv_freq))?;
                arena.write(q_scale, 0, as_bytes(&t.scales))?;
            }
            _ => {
                return Err(Error::Gpu(
                    "the query scale table and its plan disagree".into(),
                ))
            }
        }
        arena.scrub_client_data()?;
        // SAFETY: a CUBLAS_WORKSPACE-byte client slice of the arena, which the engine drops
        // after the Gpu's handle has no GEMM left (field order, `Gpu::drop` synchronizes).
        unsafe { gpu.set_cublas_workspace(arena.ptr(b.workspace)?, CUBLAS_WORKSPACE)? };
        let ring = gpu.host_words(RING)?;
        let host_logits = gpu.host_floats(cfg.vocab_size)?;
        let host_token = gpu.host_words(1)?;
        let mut e = Engine {
            graph: None,
            ring: Some(ring),
            host_logits: Some(host_logits),
            host_token: Some(host_token),
            poisoned: false,
            session_open: false,
            #[cfg(feature = "fault-hooks")]
            panics: AtomicU64::new(0),
            #[cfg(feature = "step-timing")]
            steps: std::cell::RefCell::new(StepTimer::default()),
            cfg,
            qk,
            moe: moe_cfg,
            moe_prefill: MoePrefill::default(),
            max_ctx: opts.max_ctx,
            chunk,
            gpu,
            arena,
            w,
            b,
            mode: DecodeMode::Graph,
            attention: DecodeAttention::SplitK,
            prefill: DEFAULT_PREFILL_ATTENTION,
            merge: if split.grouped {
                DEFAULT_SPLIT_MERGE
            } else {
                SplitMerge::Kernel
            },
            split,
        };
        e.capture_decode_step()?;
        Ok(e)
    }

    /// Opens one request: prefills `prompt` and holds the logits of its last position.
    /// A failed opening leaves the client bytes zeroed (or the engine poisoned), and so does
    /// a panic inside it. This is the way out of a poisoned engine: it zeroes first, and
    /// opens only if that succeeded. Refused after a session forgotten with `mem::forget`.
    pub fn session(&mut self, prompt: &[u32]) -> Result<Session<'_>> {
        self.refuse_unzeroed_session()?;
        if self.poisoned {
            self.scrub()?;
        }
        self.check_ids(prompt)?;
        // The session exists before the prefill: its drop zeroes on an error and on a panic.
        self.session_open = true;
        let s = Session {
            e: self,
            pos: prompt.len(),
            open: true,
            failed: false,
        };
        s.e.open_session(prompt)?;
        Ok(s)
    }

    /// Prefill as `greedy_inner` does (last row's logits into row 0), the position for the
    /// decode graph, then that row on the host.
    fn open_session(&mut self, prompt: &[u32]) -> Result<()> {
        let rows = self.prefill_rows();
        let mut start = 0;
        while start < prompt.len() {
            let len = rows.min(prompt.len() - start);
            self.put_tokens(&prompt[start..start + len])?;
            let last = start + len == prompt.len();
            self.forward(
                start,
                len,
                self.prefill_attn(),
                last.then_some((len - 1, 1)),
            )?;
            start += len;
        }
        self.set_pos(prompt.len())?;
        self.pull_logits()?;
        self.seam();
        Ok(())
    }

    /// Logits row 0 into the host row: one asynchronous copy, then its event.
    fn pull_logits(&mut self) -> Result<()> {
        let host = self
            .host_logits
            .as_mut()
            .ok_or_else(|| Error::Gpu("no host logits row".into()))?;
        host.fetch(&self.arena, self.b.logits, 0, self.cfg.vocab_size)?;
        host.values().map(|_| ())
    }

    /// One decode step of an open session on `token` at the device's `pos`: the token goes up
    /// from a host word, the graph runs, the logits row comes back.
    fn session_step(&mut self, token: u32) -> Result<()> {
        let word = self
            .host_token
            .as_ref()
            .ok_or_else(|| Error::Gpu("no host token word".into()))?;
        word.set(0, token)?;
        word.send(0, &self.arena, self.b.tokens, 0)?;
        let g = self.graph()?;
        // SAFETY: the graph launches on `self.arena`, frozen at load and dropped after the
        // graph (field order).
        unsafe { self.gpu.launch_graph(g) }?;
        self.pull_logits()
    }

    /// Zeroes every client byte: the arena's, then the host buffers (the staging memory of the
    /// copies to and from the arena included), each once the copies into it are done. Every
    /// zeroing is attempted whatever the others did; the first failure is the
    /// error and poisons the engine. An engine dropped after a failed zeroing of its arena does
    /// not free the device memory (`Arena::scrub_client_data`), and the host buffers are zeroed
    /// again where they are freed.
    fn scrub(&mut self) -> Result<()> {
        // Poisoned until every zeroing below has succeeded. A caller that must leave the engine
        // poisoned even then (a panic is unwinding) sets it again afterwards.
        self.poisoned = true;
        let mut first = self.arena.scrub_client_data().err();
        if let Err(e) = self.gpu.zero_staging() {
            first.get_or_insert(e);
        }
        for h in self.host_logits.iter_mut() {
            if let Err(e) = h.zero() {
                first.get_or_insert(e);
            }
        }
        for w in self.host_token.iter().chain(self.ring.iter()) {
            if let Err(e) = w.zero() {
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

    /// True when the host buffers that receive or send client data (a session's logits row
    /// and token, the greedy ring, the staging memory of the copies to and from the arena)
    /// hold only zeros.
    pub fn host_buffers_are_zero(&self) -> bool {
        self.gpu.staging_is_zero()
            && self.host_logits.iter().all(HostFloats::is_zero)
            && self
                .host_token
                .iter()
                .chain(self.ring.iter())
                .all(HostWords::is_zero)
    }

    /// One eager decode step on the zeroed client buffers (cuBLAS and the driver load their
    /// code lazily, which a capture must not see), then the capture of the same launches.
    /// Nothing of it survives: the client buffers are scrubbed afterwards. The graph is kept
    /// only once that zeroing succeeded. Any failure (the step, the drain after it, the
    /// capture, the zeroing), or a panic, leaves no graph and the engine poisoned: the step
    /// may have left values in the client buffers, which only `session` zeroes again.
    fn capture_decode_step(&mut self) -> Result<()> {
        self.graph = None;
        // Poisoned until the zeroing below has succeeded (a panic leaves it so).
        self.poisoned = true;
        self.decode_step_launches()?;
        self.gpu.sync()?;
        let graph = self.gpu.capture(|| self.decode_step_launches())?;
        self.arena.scrub_client_data()?;
        self.graph = Some(graph);
        self.poisoned = false;
        Ok(())
    }

    /// The launches of one decode step at the device's `pos` on the device's `tokens[0]`:
    /// forward, logits, argmax into `tokens[0]`, `pos += 1`. No host copy, no synchronization.
    fn decode_step_launches(&self) -> Result<()> {
        self.step_launches(1, Attn::Decode, Some((0, 1)))?;
        self.launch_argmax(1, self.b.tokens)?;
        let g = &self.gpu;
        // SAFETY: `pos` is a one-word client slice of the arena.
        unsafe { launch!(g, g.f.advance, (1, 1), 32; self.arena.ptr(self.b.pos)?) }
    }

    pub fn config(&self) -> &Qwen3Config {
        &self.cfg
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn decode_mode(&self) -> DecodeMode {
        self.mode
    }

    /// Eager mode is the witness of the graph: same launches, issued one by one from the host.
    pub fn set_decode_mode(&mut self, mode: DecodeMode) -> Result<()> {
        if mode == DecodeMode::Graph && self.graph.is_none() {
            return Err(Error::Gpu("no decode graph captured".into()));
        }
        self.mode = mode;
        Ok(())
    }

    /// The decode attention kernel the step (eager and graph) uses.
    pub fn decode_attention(&self) -> DecodeAttention {
        self.attention
    }

    /// Selects the decode attention kernel (E3 split-K by default, E2 per head as the
    /// reference); the decode graph is captured again for it, which zeroes the client
    /// buffers: call it between requests. If the capture fails, no graph is left and the
    /// engine is poisoned. Refused on a poisoned engine: the capture first runs a step on the
    /// client buffers.
    pub fn set_decode_attention(&mut self, a: DecodeAttention) -> Result<()> {
        self.refuse_poisoned()?;
        if a == self.attention && self.graph.is_some() {
            return Ok(());
        }
        self.attention = a;
        self.graph = None;
        self.capture_decode_step()
    }

    /// The attention kernel of the prefill passes (sessions, greedy requests, the prefill route).
    pub fn prefill_attention(&self) -> PrefillAttention {
        self.prefill
    }

    /// Selects the prefill attention kernel. The decode graph does not hold it: nothing is
    /// captured again and the client buffers are left as they are. Call it between requests.
    pub fn set_prefill_attention(&mut self, p: PrefillAttention) -> Result<()> {
        self.prefill = p;
        Ok(())
    }

    /// How a MoE engine prefills (sessions, greedy requests, the prefill route, `moe_routing`);
    /// `None` for a dense model.
    pub fn moe_prefill(&self) -> Option<MoePrefill> {
        self.moe.as_ref().map(|_| self.moe_prefill)
    }

    /// Selects how a MoE engine prefills; refused on a dense model, and after a session forgotten
    /// with `mem::forget`. The decode graph does not hold it: nothing is captured again and the
    /// client buffers are left as they are. A session holds the engine until it ends, so the
    /// route cannot change while one is open:
    ///
    /// ```compile_fail,E0499
    /// use x0ne_core_runtime::engine::{Engine, MoePrefill};
    /// fn f(e: &mut Engine) -> x0ne_core_runtime::Result<()> {
    ///     let mut s = e.session(&[1, 2, 3])?;
    ///     e.set_moe_prefill(MoePrefill::Decode)?;
    ///     s.step(4)
    /// }
    /// ```
    ///
    /// Between two sessions it can:
    ///
    /// ```no_run
    /// use x0ne_core_runtime::engine::{Engine, MoePrefill};
    /// fn f(e: &mut Engine) -> x0ne_core_runtime::Result<()> {
    ///     let mut s = e.session(&[1, 2, 3])?;
    ///     s.step(4)?;
    ///     s.finish()?;
    ///     e.set_moe_prefill(MoePrefill::Decode)
    /// }
    /// ```
    pub fn set_moe_prefill(&mut self, p: MoePrefill) -> Result<()> {
        self.refuse_unzeroed_session()?;
        if self.moe.is_none() {
            return format_err(format!(
                "MoE prefill {p:?}: a dense model has no MoE feed-forward"
            ));
        }
        self.moe_prefill = p;
        Ok(())
    }

    /// How the split-K states are merged.
    pub fn split_merge(&self) -> SplitMerge {
        self.merge
    }

    /// Selects the split-K merge (`LastBlock` needs a grouped kernel); the decode graph is
    /// captured again, which zeroes the client buffers: call it between requests. Refused on a
    /// poisoned engine, as `set_decode_attention`.
    pub fn set_split_merge(&mut self, m: SplitMerge) -> Result<()> {
        self.refuse_poisoned()?;
        if m == SplitMerge::LastBlock && !self.split.grouped {
            return Err(Error::Gpu(
                "the last-block merge needs a grouped split-K kernel".into(),
            ));
        }
        if m == self.merge && self.graph.is_some() {
            return Ok(());
        }
        self.merge = m;
        self.graph = None;
        self.capture_decode_step()
    }

    /// P, the split-K slices of the context.
    pub fn splits(&self) -> u32 {
        self.split.splits
    }

    /// Driver calls this engine's context has made so far (see `gpu::Counts`).
    pub fn counts(&self) -> Counts {
        self.gpu.counts()
    }

    /// The next `n` zeroings of this engine's device memory fail (`Gpu::fail_zeroings`). For
    /// the tests of what follows a zeroing that fails; only with the `fault-hooks` feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn fail_zeroings(&self, n: u64) {
        self.gpu.fail_zeroings(n)
    }

    /// The fault hooks of this engine's context (`Gpu::faults`), in a handle a test keeps
    /// while a session borrows the engine; only with the `fault-hooks` feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn faults(&self) -> Faults {
        self.gpu.faults()
    }

    /// The next `n` times a request has read client data back from the device (logits, a
    /// token, routing ids), it panics there, with that data on the device and on the host. For
    /// the tests of what follows a panic inside a request; only with the `fault-hooks` feature.
    #[cfg(feature = "fault-hooks")]
    #[doc(hidden)]
    pub fn panic_after_reads(&self, n: u64) {
        self.panics.store(n, Ordering::Relaxed);
    }

    /// Where `panic_after_reads` strikes; nothing without the `fault-hooks` feature.
    fn seam(&self) {
        #[cfg(feature = "fault-hooks")]
        {
            if self
                .panics
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
                .is_ok()
            {
                panic!("x0ne-core: Engine::panic_after_reads");
            }
        }
    }

    /// The error of a route change or a new session after a session whose drop never ran.
    fn refuse_unzeroed_session(&self) -> Result<()> {
        if self.session_open {
            return Err(Error::Gpu(
                "a previous session was neither finished nor dropped: its client data is not zeroed"
                    .into(),
            ));
        }
        Ok(())
    }

    /// The error of an entry point called on a poisoned engine.
    fn refuse_poisoned(&self) -> Result<()> {
        if self.poisoned {
            return Err(Error::Gpu(
                "the engine is poisoned: a zeroing of client data failed or a request panicked; \
                 nothing runs until `session` has zeroed it again"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Runs `body`, which puts client data on the device, then zeroes it (`scrubbed`). While
    /// `body` and that zeroing run a guard is armed: if a panic unwinds through them it zeroes,
    /// and poisons the engine whether or not that zeroing succeeded.
    fn guarded<T: Wipe>(&mut self, body: impl FnOnce(&mut Engine) -> Result<T>) -> Result<T> {
        struct Unwound<'e> {
            e: &'e mut Engine,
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
        let result = body(&mut *guard.e);
        let out = guard.e.scrubbed(result);
        guard.done = true;
        out
    }

    /// Nodes of the captured decode graph.
    pub fn graph_nodes(&self) -> usize {
        self.graph.as_ref().map_or(0, Graph::nodes)
    }

    /// The compute capability (major, minor) of the device this engine runs on, as the driver
    /// gave it: what picked the cubin, and what a measure pinned on one device is filed under
    /// (the regression gate of tests/corpus_gate).
    pub fn compute_capability(&self) -> (u32, u32) {
        self.gpu.cc
    }

    /// GPU name, cubin architecture, driver and cuBLAS versions, arena size, graph nodes, the
    /// decode and prefill attention kernels, the feed-forward and a MoE engine's prefill route;
    /// for Ministral 3, its preparation of q and k as well.
    pub fn describe(&self) -> String {
        let g = &self.gpu;
        let qk = match self.qk {
            QkPrep::NormRope => String::new(),
            QkPrep::Rope {
                attention_factor,
                period,
                blocks,
            } => format!(
                ", q and k without norm, RoPE attention factor {attention_factor}, query scale over {blocks} block(s) of {period} positions"
            ),
        };
        format!(
            "{} (cc {}.{}, {} SMs, cubin {}), driver {}, cuBLAS {}, arena {} bytes, decode graph {} nodes, decode attention {}, prefill attention {}, feed-forward {}{qk}",
            g.name,
            g.cc.0,
            g.cc.1,
            g.sms,
            g.arch,
            g.driver_version,
            g.cublas_version,
            crate::arena::Backing::len(self.arena.backing()),
            self.graph_nodes(),
            match self.attention {
                DecodeAttention::SplitK => format!(
                    "split-K P {} (grid {} x {}, {} q heads per block, {} blocks per SM, merge {:?})",
                    self.split.splits, self.split.grid_x, self.split.splits, self.split.group, self.split.per_sm, self.merge
                ),
                DecodeAttention::PerHead => "per head (E2)".to_string(),
            },
            match (self.moe_prefill(), self.prefill) {
                (Some(MoePrefill::Decode), _) => "decode kernel, one row per pass",
                (_, PrefillAttention::Scalar) => "scalar (E1, one row per warp)",
                (_, PrefillAttention::Mma) => "mma (E4, tensor cores, 64-row by 64-key tiles)",
            },
            match &self.moe {
                None => "dense".to_string(),
                Some(m) => format!(
                    "MoE, {} experts of width {}, {} per token, moe prefill: {}",
                    m.num_experts,
                    m.moe_intermediate_size,
                    m.num_experts_per_tok,
                    match self.moe_prefill {
                        MoePrefill::Dense => "dense (every expert on every row, the chosen ones selected)",
                        MoePrefill::Sparse => "sparse (the chosen experts' GEMVs on every row, test control)",
                        MoePrefill::Decode => "decode route (one row per pass)",
                    }
                ),
            }
        )
    }

    /// The sparse feed-forward of a Qwen3-MoE engine; `None` for a dense one.
    pub fn moe(&self) -> Option<&MoeConfig> {
        self.moe.as_ref()
    }

    /// GM1 diagnostic: the experts every layer chose at each position of `ids`, through the
    /// engine's MoE prefill route (its passes, eager); `[position][layer][top_k]`, flattened.
    /// Empty for a dense engine. Client bytes are zeroed afterwards.
    pub fn moe_routing(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        self.refuse_poisoned()?;
        self.check_ids(ids)?;
        self.guarded(|e| e.moe_routing_inner(ids))
    }

    fn moe_routing_inner(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        let (k, slice) = match (&self.moe, &self.b.moe) {
            (Some(m), Some(mb)) => (m.num_experts_per_tok, mb.ids),
            _ => return Ok(Vec::new()),
        };
        let layers = self.cfg.num_hidden_layers;
        let per = layers * k;
        let mut out = Wiped::<u32>::zeroed(ids.len() * per);
        // One layer's ids of one pass, [rows][top_k].
        let mut part = Wiped::<u32>::zeroed(self.chunk * k);
        let rows = self.prefill_rows();
        let mut start = 0;
        while start < ids.len() {
            let n = rows.min(ids.len() - start);
            self.put_tokens(&ids[start..start + n])?;
            self.forward(start, n, self.prefill_attn(), None)?;
            self.gpu.sync()?;
            // The ids slice is [layer][chunk][top_k]: the first n rows of each layer.
            for l in 0..layers {
                let at = (l * self.chunk * k * 4) as u64;
                self.arena
                    .read(slice, at, as_bytes_mut(&mut part[..n * k]))?;
                for r in 0..n {
                    let o = (start + r) * per + l * k;
                    out[o..o + k].copy_from_slice(&part[r * k..(r + 1) * k]);
                }
            }
            self.seam();
            start += n;
        }
        Ok(out.into_vec())
    }

    /// Free device bytes as cuMemGetInfo reports them (whole device, every process).
    pub fn device_free_bytes(&self) -> Result<u64> {
        Ok(self.gpu.mem_info()?.0)
    }

    /// True when every client byte of the arena (KV cache, activations, logits,
    /// cuBLAS workspace) reads back as zero.
    pub fn client_data_is_zero(&self) -> Result<bool> {
        use crate::arena::Backing;
        const STEP: u64 = 64 << 20;
        // Client bytes when the answer is no: zeroed before the buffer is freed.
        let mut buf = Wiped::<u8>::zeroed(STEP as usize);
        for r in self
            .arena
            .regions()
            .iter()
            .filter(|r| r.class == Class::ClientData)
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

    fn check_ids(&self, ids: &[u32]) -> Result<()> {
        if ids.is_empty() || ids.len() > self.max_ctx {
            return format_err(format!("{} tokens for max_ctx {}", ids.len(), self.max_ctx));
        }
        if ids.iter().any(|&t| t as usize >= self.cfg.vocab_size) {
            // An error text carries sizes and shapes, never a value of the request's content.
            return format_err("a token outside the vocabulary");
        }
        Ok(())
    }

    /// The attention of a prefill pass: the decode kernel on a MoE engine's decode route.
    fn prefill_attn(&self) -> Attn {
        match self.moe_prefill() {
            Some(MoePrefill::Decode) => Attn::Decode,
            _ => Attn::Prefill,
        }
    }

    /// Rows of a prefill pass: one on a MoE engine's decode route, else a chunk.
    fn prefill_rows(&self) -> usize {
        match self.moe_prefill() {
            Some(MoePrefill::Decode) => 1,
            _ => self.chunk,
        }
    }

    fn put_tokens(&mut self, ids: &[u32]) -> Result<()> {
        self.arena.write(self.b.tokens, 0, as_bytes(ids))
    }

    fn set_pos(&mut self, pos: usize) -> Result<()> {
        self.arena.write(self.b.pos, 0, &u32_of(pos).to_le_bytes())
    }

    /// One pass over `n` tokens already in `tokens`, at positions pos0..pos0+n (the host
    /// writes `pos`). Writes their K and V into the cache; with `logits = Some((first, count))`,
    /// writes f32 logits of rows first..first+count into `logits`.
    fn forward(
        &mut self,
        pos0: usize,
        n: usize,
        attn: Attn,
        logits: Option<(usize, usize)>,
    ) -> Result<()> {
        if n == 0 || n > self.chunk || pos0 + n > self.max_ctx || (attn == Attn::Decode && n != 1) {
            return format_err(format!("forward: {n} rows at {pos0}"));
        }
        self.set_pos(pos0)?;
        self.step_launches(n, attn, logits)
    }

    /// From now until `steps_end`, a timed event after each step of every prefill pass (decode
    /// passes and the captured graph have none), `cap` events at most; the events are made here,
    /// none while a request runs. `step-timing` only.
    #[cfg(feature = "step-timing")]
    pub fn steps_begin(&self, cap: usize) -> Result<()> {
        let mut t = self.steps.borrow_mut();
        while t.pool.len() < cap {
            t.pool.push(self.gpu.timing_event()?);
        }
        t.names.clear();
        t.overflow = 0;
        t.on = true;
        Ok(())
    }

    /// Waits for the stream, stops the events, and returns each step's name with the GPU
    /// milliseconds from the event before it to its own; the first event only opens. More marks
    /// than the `cap` of `steps_begin` is an error. `step-timing` only.
    #[cfg(feature = "step-timing")]
    pub fn steps_end(&self) -> Result<Vec<(&'static str, f64)>> {
        self.gpu.sync()?;
        let mut t = self.steps.borrow_mut();
        if !t.on {
            return format_err("steps_end without steps_begin");
        }
        t.on = false;
        if t.overflow > 0 {
            return format_err(format!(
                "{} step marks past the {} events of steps_begin",
                t.overflow,
                t.pool.len()
            ));
        }
        (1..t.names.len())
            .map(|i| Ok((t.names[i], f64::from(t.pool[i - 1].elapsed_ms(&t.pool[i])?))))
            .collect()
    }

    /// Records the next timed event after step `name` of a prefill pass, between `steps_begin`
    /// and `steps_end`.
    #[cfg(feature = "step-timing")]
    fn step_mark(&self, attn: Attn, name: &'static str) -> Result<()> {
        if attn != Attn::Prefill {
            return Ok(());
        }
        let mut t = self.steps.borrow_mut();
        if !t.on {
            return Ok(());
        }
        let i = t.names.len();
        if i < t.pool.len() {
            t.pool[i].record()?;
            t.names.push(name);
        } else {
            t.overflow += 1;
        }
        Ok(())
    }

    /// Without `step-timing`: nothing.
    #[cfg(not(feature = "step-timing"))]
    #[inline(always)]
    fn step_mark(&self, _attn: Attn, _name: &'static str) -> Result<()> {
        Ok(())
    }

    /// The kernel and GEMM launches of one pass over `n` rows at the device's `pos`: no host
    /// copy and no synchronization, so the sequence can be captured into a graph. A MoE layer
    /// runs the dense block on a prefill pass under `MoePrefill::Dense`, the chosen experts'
    /// GEMVs otherwise (every decode step, the captured one included).
    fn step_launches(&self, n: usize, attn: Attn, logits: Option<(usize, usize)>) -> Result<()> {
        let (c, g, a, b, w) = (&self.cfg, &self.gpu, &self.arena, &self.b, &self.w);
        let (h, qd, kvd, inter) = (c.hidden_size, c.q_dim(), c.kv_dim(), c.intermediate_size);
        let (qh, kvh) = (u32_of(c.num_attention_heads), u32_of(c.num_key_value_heads));
        let eps = c.rms_norm_eps as f32;
        let scale = attn_scale(c.head_dim);
        let nn = u32_of(n);
        let plane = (self.max_ctx * kvd * 2) as u64;
        let (tokens, pos) = (a.ptr(b.tokens)?, a.ptr(b.pos)?);
        let (residual, delta, normed) = (a.ptr(b.residual)?, a.ptr(b.delta)?, a.ptr(b.normed)?);
        let (qkv, q, att) = (a.ptr(b.qkv)?, a.ptr(b.q)?, a.ptr(b.attn)?);
        let (gate_up, act) = (a.ptr(b.gate_up)?, a.ptr(b.act)?);
        if n == 0 || n > self.chunk {
            return format_err(format!("step: {n} rows for chunks of {}", self.chunk));
        }
        if let Some((first, count)) = logits {
            if first + count > n {
                return format_err("forward: logits rows outside the pass");
            }
        }
        let dense_ffn = attn == Attn::Prefill && self.moe_prefill == MoePrefill::Dense;

        // SAFETY: every address is a slice of `self.arena` that `plan_bufs` and the weight plan
        // sized for `chunk` rows, `max_ctx` positions and this config; n <= chunk and the logits
        // rows lie in the pass (checked above). Ministral 3's RoPE kernel reads `blocks` entries
        // of `q_scale`, planned with that many, at least one, and a period that is not 0
        // (`query_scales`). The arena outlives the launches: the engine
        // synchronizes before it drops, and a replayed graph runs on the same arena. The dense
        // MoE block: gate_up holds chunk x experts x 2 inter bf16 and act chunk x experts x
        // inter, the [gate; up] weights experts x 2 inter rows of hidden, down experts x hidden
        // x inter; a SwiGLU block of `rows` tokens from token t0 reads rows x experts pairs of 2
        // inter from t0 x experts x 2 inter and writes as many rows of inter from t0 x experts x
        // inter, t0 + rows <= n; batch e of the down GEMM reads W at e x hidden x inter and act at
        // e x inter (rows of experts x inter), writes dense_y (chunk x experts x hidden f32) at e
        // x hidden (rows of experts x hidden), n rows; the combination reads n rows of dense_y
        // and of the layer's ids and weights (top_k <= 32) and writes n rows of delta.
        unsafe {
            self.step_mark(attn, "between")?;
            launch!(g, g.f.embedding, (nn, 1), 128; a.ptr(w.embed)?, tokens, delta, u32_of(h), u32_of(c.vocab_size))?;
            g.memset_u32(residual, 0, n * h)?;
            self.step_mark(attn, "embedding")?;
            for (l, ls) in w.layers.iter().enumerate() {
                let kc = a.addr(b.kv, 2 * l as u64 * plane)?;
                let vc = a.addr(b.kv, (2 * l as u64 + 1) * plane)?;
                launch!(g, g.f.add_rmsnorm, (nn, 1), 256; residual, delta, a.ptr(ls.input_norm)?, normed, u32_of(h), eps)?;
                self.step_mark(attn, "norm")?;
                g.gemm(a.ptr(ls.qkv)?, c.qkv_rows(), h, normed, n, qkv, Out::Bf16)?;
                self.step_mark(attn, "qkv")?;
                match (self.qk, ls.q_norm, ls.k_norm, b.q_scale) {
                    (QkPrep::NormRope, Some(q_norm), Some(k_norm), None) => {
                        launch!(g, g.f.qk_norm_rope_kv_write, (qh + kvh, nn), 64;
                            qkv, a.ptr(q_norm)?, a.ptr(k_norm)?, a.ptr(b.inv_freq)?, q, kc, vc, pos, qh, kvh,
                            u32_of(self.max_ctx), eps)?
                    }
                    (
                        QkPrep::Rope {
                            attention_factor,
                            period,
                            blocks,
                        },
                        None,
                        None,
                        Some(q_scale),
                    ) => launch!(g, g.f.rope_kv_write, (qh + kvh, nn), 64;
                            qkv, a.ptr(b.inv_freq)?, a.ptr(q_scale)?, q, kc, vc, pos, qh, kvh,
                            u32_of(self.max_ctx), period, blocks, attention_factor)?,
                    _ => {
                        return Err(Error::Gpu(
                            "the preparation of q and k and the weight plan disagree".into(),
                        ))
                    }
                }
                self.step_mark(attn, "qk_norm_rope")?;
                match attn {
                    Attn::Decode => match self.attention {
                        DecodeAttention::PerHead => launch!(g, g.f.attention_decode, (qh, 1), 256;
                            q, kc, vc, att, pos, qh, kvh, u32_of(self.max_ctx), scale)?,
                        DecodeAttention::SplitK => launch_split(
                            g,
                            &self.split,
                            self.merge,
                            q,
                            kc,
                            vc,
                            a.ptr(b.attn_state)?,
                            a.ptr(b.attn_counter)?,
                            att,
                            pos,
                            qh,
                            kvh,
                            u32_of(self.max_ctx),
                            scale,
                        )?,
                    },
                    Attn::Prefill => launch_prefill(
                        g,
                        self.prefill,
                        q,
                        kc,
                        vc,
                        att,
                        pos,
                        nn,
                        qh,
                        kvh,
                        u32_of(self.max_ctx),
                        scale,
                    )?,
                }
                self.step_mark(attn, "attention")?;
                g.gemm(a.ptr(ls.o)?, h, qd, att, n, delta, Out::Bf16)?;
                self.step_mark(attn, "o_proj")?;
                launch!(g, g.f.add_rmsnorm, (nn, 1), 256; residual, delta, a.ptr(ls.post_norm)?, normed, u32_of(h), eps)?;
                self.step_mark(attn, "norm")?;
                match (&self.moe, &b.moe, ls.router) {
                    (None, _, _) => {
                        g.gemm(
                            a.ptr(ls.gate_up)?,
                            2 * inter,
                            h,
                            normed,
                            n,
                            gate_up,
                            Out::Bf16,
                        )?;
                        self.step_mark(attn, "gate_up")?;
                        launch!(g, g.f.swiglu, (u32_of(inter.div_ceil(256)), nn), 256; gate_up, act, u32_of(inter))?;
                        self.step_mark(attn, "swiglu")?;
                        g.gemm(a.ptr(ls.down)?, h, inter, act, n, delta, Out::Bf16)?;
                        self.step_mark(attn, "down")?;
                    }
                    (Some(m), Some(mb), Some(router)) => {
                        let (ne, k, mi) = (
                            m.num_experts,
                            m.num_experts_per_tok,
                            m.moe_intermediate_size,
                        );
                        let (ne32, k32, slots) = (u32_of(ne), u32_of(k), u32_of(n * k));
                        let logits_r = a.ptr(mb.router_logits)?;
                        let ids = a.addr(mb.ids, (l * self.chunk * k * 4) as u64)?;
                        let wts = a.addr(mb.weights, (l * self.chunk * k * 4) as u64)?;
                        g.gemm(a.ptr(router)?, ne, h, normed, n, logits_r, Out::F32)?;
                        self.step_mark(attn, "router_gemm")?;
                        launch!(g, g.f.moe_route, (nn, 1), 128; logits_r, ne32, k32, ids, wts)?;
                        self.step_mark(attn, "route")?;
                        if dense_ffn {
                            // Every expert on every row: [gate; up] of all experts as one GEMM,
                            // SwiGLU by blocks of tokens (tokens x experts blocks along y),
                            // down as one GEMM of `ne` batches into dense_y, then the combination
                            // selects each chosen expert's row. Nothing here reads the routing
                            // but the combination's selection.
                            let gu_rows = ne * 2 * mi;
                            let dense_y = a.ptr(mb.dense_y)?;
                            g.gemm(
                                a.ptr(ls.gate_up)?,
                                gu_rows,
                                h,
                                normed,
                                n,
                                gate_up,
                                Out::Bf16,
                            )?;
                            self.step_mark(attn, "gate_up")?;
                            for (t0, rows) in swiglu_blocks(n, dense_swiglu_tokens(ne)) {
                                let src = a.addr(b.gate_up, (t0 * gu_rows * 2) as u64)?;
                                let dst = a.addr(b.act, (t0 * ne * mi * 2) as u64)?;
                                launch!(g, g.f.swiglu, (u32_of(mi.div_ceil(256)), u32_of(rows * ne)), 256; src, dst, u32_of(mi))?;
                            }
                            self.step_mark(attn, "swiglu")?;
                            g.gemm_strided_batched(
                                a.ptr(ls.down)?,
                                h,
                                mi,
                                h * mi,
                                act,
                                ne * mi,
                                mi,
                                n,
                                dense_y,
                                ne * h,
                                h,
                                ne,
                                Out::F32,
                            )?;
                            self.step_mark(attn, "down")?;
                            launch!(g, g.f.moe_combine_dense, (u32_of(h.div_ceil(256)), nn), 256;
                                dense_y, ids, wts, delta, u32_of(h), ne32, k32)?;
                            self.step_mark(attn, "combine")?;
                        } else {
                            let y = a.ptr(mb.y)?;
                            launch!(g, g.f.moe_gemv_bf16, (u32_of((2 * mi).div_ceil(8)), slots), 256;
                                a.ptr(ls.gate_up)?, ids, normed, gate_up, u32_of(2 * mi), u32_of(h), ne32, k32, u32_of(h))?;
                            self.step_mark(attn, "gate_up")?;
                            launch!(g, g.f.swiglu, (u32_of(mi.div_ceil(256)), slots), 256; gate_up, act, u32_of(mi))?;
                            self.step_mark(attn, "swiglu")?;
                            launch!(g, g.f.moe_gemv_f32, (u32_of(h.div_ceil(8)), slots), 256;
                                a.ptr(ls.down)?, ids, act, y, u32_of(h), u32_of(mi), ne32, 1u32, u32_of(mi))?;
                            self.step_mark(attn, "down")?;
                            launch!(g, g.f.moe_combine, (u32_of(h.div_ceil(256)), nn), 256; y, wts, delta, u32_of(h), k32)?;
                            self.step_mark(attn, "combine")?;
                        }
                    }
                    _ => {
                        return Err(Error::Gpu(
                            "MoE config without its buffers or router".into(),
                        ))
                    }
                }
            }
            launch!(g, g.f.add_rmsnorm, (nn, 1), 256; residual, delta, a.ptr(w.final_norm)?, normed, u32_of(h), eps)?;
            self.step_mark(attn, "final_norm")?;
            if let Some((first, count)) = logits {
                let head = w.lm_head.unwrap_or(w.embed);
                let x = a.addr(b.normed, (first * h * 2) as u64)?;
                g.gemm(
                    a.ptr(head)?,
                    c.vocab_size,
                    h,
                    x,
                    count,
                    a.ptr(b.logits)?,
                    Out::F32,
                )?;
                self.step_mark(attn, "lm_head")?;
            }
        }
        Ok(())
    }

    /// Argmax of logits rows 0..count into `out` (device), launched, not waited for.
    fn launch_argmax(&self, count: usize, out: Slice) -> Result<()> {
        let (g, a) = (&self.gpu, &self.arena);
        if count == 0 || count > self.chunk || out.len() < count as u64 * 4 {
            return format_err(format!("argmax: {count} rows"));
        }
        // SAFETY: `logits` holds `chunk` rows of vocab_size f32 and `out` at least `count`
        // words (checked above), both slices of the arena.
        unsafe {
            launch!(g, g.f.argmax, (u32_of(count), 1), 1024; a.ptr(self.b.logits)?, u32_of(self.cfg.vocab_size), a.ptr(out)?)
        }
    }

    /// `count` argmax words read back from `out` after the stream is drained.
    fn read_argmax(&self, count: usize, out: Slice) -> Result<Wiped<u32>> {
        self.gpu.sync()?;
        let v = read_wiped::<u32>(&self.arena, out, 0, count)?;
        if v.iter().any(|&t| t as usize >= self.cfg.vocab_size) {
            return Err(Error::Gpu(
                "argmax: a logits row has no finite maximum".into(),
            ));
        }
        Ok(v)
    }

    /// Argmax of logits rows 0..count, written to `out` (device) and returned.
    fn argmax_rows(&self, count: usize, out: Slice) -> Result<Wiped<u32>> {
        self.launch_argmax(count, out)?;
        self.read_argmax(count, out)
    }

    /// Stats of logits rows 0..count for positions start..start+count; full rows kept for
    /// positions listed in `keep` (index into `rows`). `am` holds the argmax of each row.
    #[allow(clippy::too_many_arguments)]
    fn collect(
        &self,
        ids: &[u32],
        start: usize,
        count: usize,
        am: &[u32],
        keep: &[usize],
        stats: &mut Wiped<PosStats>,
        rows: &mut [Wiped<f32>],
    ) -> Result<()> {
        let vocab = self.cfg.vocab_size;
        // The logits rows and what is computed from them are zeroed when this returns.
        let logits = read_wiped::<f32>(&self.arena, self.b.logits, 0, count * vocab)?;
        self.seam();
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(count);
        let per = count.div_ceil(threads);
        let mut lse = Wiped::<f64>::zeroed(count);
        // Each worker fills its own part of `lse`; a worker that panics makes the scope panic.
        std::thread::scope(|s| {
            for (part, dst) in logits.chunks(per * vocab).zip(lse.chunks_mut(per)) {
                s.spawn(move || {
                    for (row, d) in part.chunks_exact(vocab).zip(dst) {
                        *d = metrics::logsumexp(row);
                    }
                });
            }
        });
        for i in 0..count {
            let p = start + i;
            let row = &logits[i * vocab..(i + 1) * vocab];
            let next_logprob = match ids.get(p + 1) {
                Some(&t) => (row[t as usize] as f64 - lse[i]) as f32,
                None => f32::NAN,
            };
            stats.push(PosStats {
                argmax: am[i],
                logsumexp: lse[i] as f32,
                next_logprob,
            });
            for (k, &want) in keep.iter().enumerate() {
                if want == p {
                    rows[k] = Wiped::new(row.to_vec());
                }
            }
        }
        Ok(())
    }

    /// Teacher-forced pass over `ids`: stats at every position, full logits at `keep`.
    pub fn run(
        &mut self,
        ids: &[u32],
        route: Route,
        keep: &[usize],
    ) -> Result<(Vec<PosStats>, Vec<Vec<f32>>)> {
        let (stats, rows) = self.run_wiped(ids, route, keep)?;
        Ok((
            stats.into_vec(),
            rows.into_iter().map(Wiped::into_vec).collect(),
        ))
    }

    /// `run` with its result still in buffers that are zeroed when dropped: the public entry
    /// points take out of them what they return, and the rest is zeroed, not just freed.
    fn run_wiped(
        &mut self,
        ids: &[u32],
        route: Route,
        keep: &[usize],
    ) -> Result<(Wiped<PosStats>, Vec<Wiped<f32>>)> {
        self.refuse_poisoned()?;
        self.check_ids(ids)?;
        if let Some(&p) = keep.iter().find(|&&p| p >= ids.len()) {
            return format_err(format!("position {p} outside {} tokens", ids.len()));
        }
        self.guarded(|e| e.run_inner(ids, route, keep))
    }

    /// Scrubs, then gives `result` to the caller. If the scrub fails its error is returned
    /// and the result is zeroed on the host before it is dropped.
    fn scrubbed<T: Wipe>(&mut self, mut result: Result<T>) -> Result<T> {
        if let Err(e) = self.scrub() {
            if let Ok(built) = result.as_mut() {
                built.wipe();
            }
            return Err(e);
        }
        result
    }

    fn graph(&self) -> Result<&Graph> {
        self.graph
            .as_ref()
            .ok_or_else(|| Error::Gpu("no decode graph captured".into()))
    }

    fn run_inner(
        &mut self,
        ids: &[u32],
        route: Route,
        keep: &[usize],
    ) -> Result<(Wiped<PosStats>, Vec<Wiped<f32>>)> {
        // Zeroed on the host if a later chunk or step fails.
        let mut stats = Wiped::<PosStats>::with_capacity(ids.len());
        let mut rows: Vec<Wiped<f32>> = keep.iter().map(|_| Wiped::zeroed(0)).collect();
        match route {
            Route::Prefill => {
                let pass = self.prefill_rows();
                let mut start = 0;
                while start < ids.len() {
                    let n = pass.min(ids.len() - start);
                    self.put_tokens(&ids[start..start + n])?;
                    self.forward(start, n, self.prefill_attn(), Some((0, n)))?;
                    let am = self.argmax_rows(n, self.b.argmax)?;
                    self.collect(ids, start, n, &am, keep, &mut stats, &mut rows)?;
                    start += n;
                }
            }
            Route::Decode => match self.mode {
                DecodeMode::Eager => {
                    for p in 0..ids.len() {
                        self.put_tokens(&ids[p..p + 1])?;
                        self.forward(p, 1, Attn::Decode, Some((0, 1)))?;
                        let am = self.argmax_rows(1, self.b.argmax)?;
                        self.collect(ids, p, 1, &am, keep, &mut stats, &mut rows)?;
                    }
                }
                DecodeMode::Graph => {
                    // The graph reads the token and the position on the device, and leaves
                    // the argmax in tokens[0] and pos + 1: the host feeds the next token only.
                    self.set_pos(0)?;
                    for p in 0..ids.len() {
                        self.put_tokens(&ids[p..p + 1])?;
                        let g = self.graph()?;
                        // SAFETY: the graph launches on `self.arena`, frozen at load and
                        // dropped after the graph (field order).
                        unsafe { self.gpu.launch_graph(g) }?;
                        let am = self.read_argmax(1, self.b.tokens)?;
                        self.collect(ids, p, 1, &am, keep, &mut stats, &mut rows)?;
                    }
                }
            },
        }
        Ok((stats, rows))
    }

    /// Stats for every position of `ids`, teacher-forced.
    pub fn stats(&mut self, ids: &[u32], route: Route) -> Result<Vec<PosStats>> {
        Ok(self.run_wiped(ids, route, &[])?.0.into_vec())
    }

    /// Full f32 logits at `positions` of `ids`, teacher-forced.
    pub fn logits_at(
        &mut self,
        ids: &[u32],
        positions: &[usize],
        route: Route,
    ) -> Result<Vec<Vec<f32>>> {
        // The stats of every position are computed on the way and not returned: zeroed here.
        let (_stats, rows) = self.run_wiped(ids, route, positions)?;
        Ok(rows.into_iter().map(Wiped::into_vec).collect())
    }

    /// `n` greedy tokens after `prompt`.
    pub fn greedy(&mut self, prompt: &[u32], n: usize) -> Result<Vec<u32>> {
        // What is dropped here is the wall-clock times, which hold no client data.
        Ok(self.greedy_timed(prompt, n)?.0)
    }

    /// The checks of a greedy request, before anything is allocated for it or sent to the
    /// device: the prompt, and `n` tokens that fit the context.
    fn check_greedy(&self, prompt: &[u32], n: usize) -> Result<()> {
        self.refuse_poisoned()?;
        self.check_ids(prompt)?;
        greedy_fits(prompt.len(), n, self.max_ctx)
    }

    /// `n` greedy tokens after `prompt`, with the wall time (seconds from the call) at which
    /// each token was back on the host. Each token goes from the argmax kernel to the next
    /// step's embedding through device memory; the host copy is only for the caller.
    pub fn greedy_timed(&mut self, prompt: &[u32], n: usize) -> Result<(Vec<u32>, Vec<f64>)> {
        self.check_greedy(prompt, n)?;
        self.guarded(|e| e.greedy_inner(prompt, n))
    }

    /// `n` greedy tokens after `prompt`, and the f32 logits row that gave the last one (the
    /// prefill's last row when n = 1, else the last decode step's).
    pub fn greedy_with_last_logits(
        &mut self,
        prompt: &[u32],
        n: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        self.check_greedy(prompt, n)?;
        self.guarded(|e| {
            // The times are dropped: wall clock, no client data.
            let (tokens, _times) = e.greedy_inner(prompt, n)?;
            let tokens = Wiped::new(tokens);
            e.gpu.sync()?;
            let last = read_vec(&e.arena, e.b.logits, 0, e.cfg.vocab_size)?;
            Ok((tokens.into_vec(), last))
        })
    }

    fn greedy_inner(&mut self, prompt: &[u32], n: usize) -> Result<(Vec<u32>, Vec<f64>)> {
        let t0 = Instant::now();
        // The tokens are zeroed on the host if a later step fails.
        let (mut out, mut times) = (Wiped::<u32>::with_capacity(n), Vec::with_capacity(n));
        let rows = self.prefill_rows();
        let mut start = 0;
        while start < prompt.len() {
            let len = rows.min(prompt.len() - start);
            self.put_tokens(&prompt[start..start + len])?;
            let last = start + len == prompt.len();
            self.forward(
                start,
                len,
                self.prefill_attn(),
                last.then_some((len - 1, 1)),
            )?;
            start += len;
        }
        // The first token comes from the prefill; its argmax lands in tokens[0] for the steps.
        let tok = self.argmax_rows(1, self.b.tokens)?;
        out.push(tok[0]);
        self.seam();
        times.push(t0.elapsed().as_secs_f64());
        match self.mode {
            DecodeMode::Eager => {
                for i in 1..n {
                    self.forward(prompt.len() + i - 1, 1, Attn::Decode, Some((0, 1)))?;
                    let tok = self.argmax_rows(1, self.b.tokens)?;
                    out.push(tok[0]);
                    times.push(t0.elapsed().as_secs_f64());
                }
            }
            DecodeMode::Graph => {
                // One position write per request; then per token: one graph launch, one
                // 4-byte copy into a host word, one event. The host runs up to RING - 1
                // steps ahead and collects tokens in order as their events complete.
                self.set_pos(prompt.len())?;
                let ring = self
                    .ring
                    .as_ref()
                    .ok_or_else(|| Error::Gpu("no host ring".into()))?;
                let vocab = self.cfg.vocab_size;
                let mut next = 1;
                let collect =
                    |j: usize, out: &mut Wiped<u32>, times: &mut Vec<f64>| -> Result<()> {
                        let t = ring.take(j % RING)?;
                        if t as usize >= vocab {
                            return Err(Error::Gpu(
                                "argmax: a logits row has no finite maximum".into(),
                            ));
                        }
                        out.push(t);
                        times.push(t0.elapsed().as_secs_f64());
                        Ok(())
                    };
                for i in 1..n {
                    let g = self.graph()?;
                    // SAFETY: the graph launches on `self.arena`, frozen at load and dropped
                    // after the graph (field order).
                    unsafe { self.gpu.launch_graph(g) }?;
                    ring.fetch(&self.arena, self.b.tokens, 0, i % RING)?;
                    if i + 1 - next >= RING - 1 {
                        collect(next, &mut out, &mut times)?;
                        next += 1;
                    }
                }
                while next < n {
                    collect(next, &mut out, &mut times)?;
                    next += 1;
                }
            }
        }
        Ok((out.into_vec(), times))
    }
}

/// The SwiGLU launches of the dense MoE block over `n` token rows: (first token, tokens), at most
/// `per` tokens each (`ops::dense_swiglu_tokens`). They depend on `n` and `per` only.
fn swiglu_blocks(n: usize, per: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n)
        .step_by(per.max(1))
        .map(move |t0| (t0, per.min(n - t0)))
}

/// `n` greedy tokens after a prompt of `prompt` tokens are the prefill's and `n - 1` decode
/// steps at positions prompt.., which must end inside `max_ctx`. Checked arithmetic: an `n`
/// near usize::MAX is refused like any other that does not fit, in every build profile.
fn greedy_fits(prompt: usize, n: usize, max_ctx: usize) -> Result<()> {
    let end = n.checked_sub(1).and_then(|steps| prompt.checked_add(steps));
    if end.is_some_and(|end| end <= max_ctx) {
        Ok(())
    } else {
        format_err(format!("{prompt} + {n} tokens exceed max_ctx {max_ctx}"))
    }
}

// SAFETY: a u32 and two f32, no padding: all-zero bytes are a value.
unsafe impl Plain for PosStats {}

/// The last line of defence: whatever a request left on the device is zeroed before the
/// arena and the host buffers are freed (fields are dropped after this returns). Device memory
/// whose zeroing fails here is kept by the arena, not freed (`arena::kept_allocations`).
impl Drop for Engine {
    fn drop(&mut self) {
        if let Err(e) = self.scrub() {
            eprintln!("x0ne-core: client data not zeroed when the engine was dropped: {e}");
        }
    }
}

/// One request on the engine: the prompt is prefilled when the session opens; then each
/// `step` feeds the token the caller chose and computes the logits of the next position.
/// Client bytes (device and host) are zeroed by `finish`, or on drop, panics included.
pub struct Session<'e> {
    e: &'e mut Engine,
    pos: usize,
    open: bool,
    /// A step failed on the device: the logits are no longer the next position's.
    failed: bool,
}

impl<'e> Session<'e> {
    /// f32 logits of the last position, `vocab_size` values; empty after a failed step (its
    /// copy may still run, and the row is not the next position's) and if the wait for their
    /// copy fails.
    pub fn logits(&self) -> &[f32] {
        if self.failed {
            return &[];
        }
        self.e
            .host_logits
            .as_ref()
            .and_then(|h| h.values().ok())
            .unwrap_or(&[])
    }

    /// Tokens in the KV cache.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// One decode step on `token`. A token outside the vocabulary or a full context is refused
    /// with the session unchanged; a device failure ends the session's steps.
    pub fn step(&mut self, token: u32) -> Result<()> {
        if self.failed {
            return Err(Error::Gpu("a previous step failed".into()));
        }
        if token as usize >= self.e.cfg.vocab_size {
            return format_err("a token outside the vocabulary");
        }
        if self.pos >= self.e.max_ctx {
            return format_err(format!(
                "position {} at max_ctx {}",
                self.pos, self.e.max_ctx
            ));
        }
        if let Err(err) = self.e.session_step(token) {
            self.failed = true;
            return Err(err);
        }
        self.pos += 1;
        Ok(())
    }

    /// Zeroes the client bytes and reports a failure to do so (the engine is then poisoned).
    pub fn finish(mut self) -> Result<()> {
        self.open = false;
        self.e.scrub()
    }

    /// Greedy decoding on the device from the current position, for at most `max_tokens`
    /// tokens: the argmax kernel picks each token and the graph feeds it, so the host reads one
    /// word per token and no logits row. Refused when `max_tokens - 1` steps would pass
    /// max_ctx; the session's client bytes are zeroed on every way out, as for `Session`.
    /// `GREEDY_AHEAD` steps run ahead of the caller (`into_greedy_ahead`).
    pub fn into_greedy(self, max_tokens: usize) -> Result<Greedy<'e>> {
        self.into_greedy_ahead(max_tokens, GREEDY_AHEAD)
    }

    /// `into_greedy` with at most `ahead` steps (1 to `GREEDY_AHEAD_MAX`) launched past the
    /// caller's last token. A caller that stops (EOS, a stop sequence, a cancel) leaves those
    /// steps computed for nothing, and `finish` waits for them.
    pub fn into_greedy_ahead(self, max_tokens: usize, ahead: usize) -> Result<Greedy<'e>> {
        if !(1..=GREEDY_AHEAD_MAX).contains(&ahead) {
            return format_err(format!(
                "{ahead} greedy steps ahead: 1 to {GREEDY_AHEAD_MAX}"
            ));
        }
        if self.failed {
            return Err(Error::Gpu("a previous step failed".into()));
        }
        if max_tokens == 0 {
            return format_err("0 greedy tokens asked".to_string());
        }
        let room = self.e.max_ctx.saturating_sub(self.pos);
        if max_tokens - 1 > room {
            return format_err(format!(
                "{max_tokens} greedy tokens at position {} pass max_ctx {}",
                self.pos, self.e.max_ctx
            ));
        }
        let mut g = Greedy {
            s: self,
            max_tokens,
            ahead,
            taken: 0,
            launched: 0,
            first: 0,
        };
        let tokens = g.s.e.b.tokens;
        match g.s.e.argmax_rows(1, tokens) {
            Ok(v) => g.first = v[0],
            Err(err) => {
                g.s.failed = true;
                return Err(err);
            }
        }
        g.fill()?;
        Ok(g)
    }
}

/// A session decoding greedily on the device (`Session::into_greedy`). Per token after the
/// first: one graph launch, one 4-byte device-to-host copy into the greedy ring, one event; no
/// host-to-device copy. Up to `ahead` steps run ahead of the caller, never past the tokens it
/// asked for: steps computed after its last token are zeroed with the client bytes.
pub struct Greedy<'e> {
    s: Session<'e>,
    /// Tokens the caller may take, the current position's argmax included.
    max_tokens: usize,
    /// Steps launched past the caller's last token, at most (1 to `GREEDY_AHEAD_MAX`).
    ahead: usize,
    /// Tokens returned so far.
    taken: usize,
    /// Graph steps launched; step j writes token j into ring word j % RING.
    launched: usize,
    /// The argmax of the position the session was at, returned first.
    first: u32,
}

impl Greedy<'_> {
    /// The next greedy token, already fed to the model; refused past `max_tokens` or after a
    /// failed step.
    pub fn next_token(&mut self) -> Result<u32> {
        if self.s.failed {
            return Err(Error::Gpu("a previous step failed".into()));
        }
        if self.taken == self.max_tokens {
            return format_err(format!("all {} greedy tokens taken", self.max_tokens));
        }
        let t = if self.taken == 0 {
            self.first
        } else {
            let ring = self
                .s
                .e
                .ring
                .as_ref()
                .ok_or_else(|| Error::Gpu("no host ring".into()));
            match ring.and_then(|r| r.take(self.taken % RING)) {
                Ok(t) => t,
                Err(err) => {
                    self.s.failed = true;
                    return Err(err);
                }
            }
        };
        if t as usize >= self.s.e.cfg.vocab_size {
            self.s.failed = true;
            return Err(Error::Gpu(
                "argmax: a logits row has no finite maximum".into(),
            ));
        }
        self.taken += 1;
        self.fill()?;
        Ok(t)
    }

    /// Tokens returned so far.
    pub fn taken(&self) -> usize {
        self.taken
    }

    /// Tokens in the KV cache, the steps run ahead included.
    pub fn position(&self) -> usize {
        self.s.pos
    }

    /// Zeroes the client bytes and reports a failure to do so (the engine is then poisoned).
    pub fn finish(self) -> Result<()> {
        self.s.finish()
    }

    /// Launches steps until `ahead` tokens are in flight or every token asked is launched.
    /// Token j (j >= 1) is the step j's argmax: its word is taken before step j + RING - 1
    /// reuses it.
    fn fill(&mut self) -> Result<()> {
        while self.launched + 1 < self.max_tokens
            && self.launched - self.taken.saturating_sub(1) < self.ahead
        {
            let j = self.launched + 1;
            let e = &*self.s.e;
            let launched = e.graph().and_then(|g| {
                // SAFETY: the graph launches on `e.arena`, frozen at load and dropped after the
                // graph (field order).
                unsafe { e.gpu.launch_graph(g) }?;
                e.ring
                    .as_ref()
                    .ok_or_else(|| Error::Gpu("no host ring".into()))?
                    .fetch(&e.arena, e.b.tokens, 0, j % RING)
            });
            if let Err(err) = launched {
                self.s.failed = true;
                return Err(err);
            }
            self.launched = j;
            self.s.pos += 1;
        }
        Ok(())
    }
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        if self.open {
            self.open = false;
            let _ = self.e.scrub();
            // A panic is unwinding through the session: as for the other entry points, the
            // engine is poisoned whether or not the zeroing succeeded.
            if std::thread::panicking() {
                self.e.poisoned = true;
            }
        }
        self.e.session_open = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense(layers: usize) -> Qwen3Config {
        Qwen3Config {
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: layers,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 151936,
            max_position_embeddings: 4096,
            rms_norm_eps: 1e-6,
            rope_theta: 1e6,
            tie_word_embeddings: true,
        }
    }

    fn plan(c: &Qwen3Config, moe: Option<&MoeConfig>) -> Result<Arena<Building>> {
        plan_scaled(c, moe, None)
    }

    /// `plan` with a query scale table of `q_scales` entries (Ministral 3).
    fn plan_scaled(
        c: &Qwen3Config,
        moe: Option<&MoeConfig>,
        q_scales: Option<usize>,
    ) -> Result<Arena<Building>> {
        let mut a = Arena::new();
        plan_bufs(c, moe, q_scales, 4096, 512, 4, &mut a)?;
        Ok(a)
    }

    fn sizes(a: &Arena<Building>) -> Vec<(&str, u64)> {
        a.regions()
            .iter()
            .map(|r| (r.label.as_str(), r.len))
            .collect()
    }

    #[test]
    fn plan_bufs_refuses_a_kv_cache_that_overflows() {
        // 2^50 layers x 2 x 2^12 positions x 2^10 bytes x 2 = 2^74.
        let err = plan(&dense(1 << 50), None).err().expect("planned");
        assert!(err.to_string().contains("kv_cache"), "{err}");
    }

    #[test]
    fn plan_bufs_refuses_a_moe_buffer_that_overflows() {
        // 512 rows x 2^54 experts x 4 bytes = 2^65.
        let moe = MoeConfig {
            num_experts: 1 << 54,
            num_experts_per_tok: 8,
            moe_intermediate_size: 2048,
        };
        let err = plan(&dense(36), Some(&moe)).err().expect("planned");
        assert!(err.to_string().contains("moe_router_logits"), "{err}");
    }

    /// Two tokens and usize::MAX to generate. `2 + usize::MAX - 1` wraps
    /// (a panic with overflow checks, 0 without them, which passed the old check); here it is
    /// refused by checked arithmetic, the same way in a debug and in a release build.
    #[test]
    fn a_greedy_length_that_overflows_is_refused() {
        for (prompt, n, max_ctx) in [
            (2, usize::MAX, 2),
            (2, usize::MAX, 40960),
            (2, usize::MAX - 1, 40960),
            (usize::MAX, 2, usize::MAX),
            (1, 0, 8),
            (8, 2, 8),
            (3, 7, 8),
        ] {
            let err = greedy_fits(prompt, n, max_ctx).expect_err("refused");
            assert_eq!(
                err.to_string(),
                format!("format: {prompt} + {n} tokens exceed max_ctx {max_ctx}")
            );
        }
        for (prompt, n, max_ctx) in [(1, 1, 1), (8, 1, 8), (3, 6, 8), (2, 40959, 40960)] {
            assert!(greedy_fits(prompt, n, max_ctx).is_ok(), "{prompt} + {n}");
        }
    }

    /// The layout the launches address, bytes per buffer in arena order.
    #[test]
    fn plan_bufs_keeps_its_layout() {
        let split = 16 * 4 * x0ne_core_kernels::SPLIT_STATE as u64 * 4;
        let shared = |gate_up: u64, act: u64| {
            vec![
                ("inv_freq", 256),
                ("kv_cache", 36 * 2 * 4096 * 1024 * 2),
                ("tokens", 512 * 4),
                ("pos", 4),
                ("residual", 512 * 1024 * 4),
                ("delta", 512 * 1024 * 2),
                ("normed", 512 * 1024 * 2),
                ("qkv", 512 * 4096 * 2),
                ("q", 512 * 2048 * 2),
                ("attn", 512 * 2048 * 2),
                ("gate_up", gate_up),
                ("act", act),
                ("logits", 512 * 151936 * 4),
                ("argmax", 512 * 4),
                ("cublas_workspace", CUBLAS_WORKSPACE),
                ("attention_split_state", split),
                ("attention_split_counter", 8 * 4),
            ]
        };
        let a = plan(&dense(36), None).unwrap();
        assert_eq!(
            sizes(&a),
            shared(512 * 2 * 3072 * 2, 512 * 3072 * 2),
            "dense"
        );

        let moe = MoeConfig {
            num_experts: 128,
            num_experts_per_tok: 8,
            moe_intermediate_size: 2048,
        };
        let a = plan(&dense(36), Some(&moe)).unwrap();
        let mut want = vec![
            ("moe_router_logits", 512 * 128 * 4),
            ("moe_ids", 36 * 512 * 8 * 4),
            ("moe_weights", 36 * 512 * 8 * 4),
            ("moe_y", 512 * 8 * 1024 * 4),
            ("moe_dense_y", 512 * 128 * 1024 * 4),
        ];
        // gate_up and act: every expert's rows, for the dense prefill.
        want.extend(shared(512 * 128 * 2 * 2048 * 2, 512 * 128 * 2048 * 2));
        assert_eq!(sizes(&a), want, "MoE");

        // Ministral 3: the query scale table right after the frequencies, nothing else moved.
        let a = plan_scaled(&dense(36), None, Some(16)).unwrap();
        let mut want = shared(512 * 2 * 3072 * 2, 512 * 3072 * 2);
        want.insert(1, ("q_scale", 16 * 4));
        assert_eq!(sizes(&a), want, "dense with a query scale table");
        let weights = |a: &Arena<Building>| -> Vec<String> {
            a.regions()
                .iter()
                .filter(|r| r.class == Class::Weights)
                .map(|r| r.label.clone())
                .collect()
        };
        // Public constants, not client data: a scrub leaves them, as it leaves the frequencies.
        assert_eq!(weights(&a), ["inv_freq", "q_scale"]);
    }

    fn ministral3(original: usize, beta: f64, attention_factor: Option<f64>) -> Ministral3Config {
        let mut base = dense(2);
        base.max_position_embeddings = 262_144;
        base.rope_theta = 1e9;
        Ministral3Config {
            base,
            rope: config::Ministral3Rope {
                yarn: attention_factor.map(|a| config::Yarn {
                    factor: 16.0,
                    original_max_position_embeddings: original,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    attention_factor: a,
                }),
                llama_4_scaling_beta: beta,
                original_max_position_embeddings: original,
            },
            prefix: "language_model.",
        }
    }

    /// The tables a Ministral 3 engine uploads: YaRN's frequencies and factor or plain RoPE's,
    /// and one query scale per block of positions below max_ctx, the first one exactly 1.
    #[test]
    fn rope_tables_follow_the_config_and_max_ctx() {
        let t = RopeTables::of(&ministral3(16_384, 0.1, Some(1.0)), 4096).unwrap();
        assert_eq!(
            (t.inv_freq.len(), t.attention_factor, t.period),
            (64, 1.0, 16_384)
        );
        assert_eq!(t.scales, [1.0]);
        let y = ministral3(16_384, 0.1, Some(1.0)).rope.yarn.unwrap();
        assert_eq!(t.inv_freq, yarn_inv_freq(128, 1e9, &y).unwrap());
        assert_ne!(
            t.inv_freq,
            inv_freq(128, 1e9).unwrap(),
            "YaRN's frequencies are not plain RoPE's"
        );

        let t = RopeTables::of(&ministral3(16_384, 0.1, Some(1.25)), 16_385).unwrap();
        assert_eq!(t.attention_factor, 1.25);
        assert_eq!(t.scales, [1.0, 1.0 + 0.1f32 * 2f32.ln()]);
        let t = RopeTables::of(&ministral3(16_384, 0.1, Some(1.0)), 262_144).unwrap();
        assert_eq!(t.scales.len(), 16);

        // No YaRN: plain RoPE of theta, factor 1; the query scale stays.
        let t = RopeTables::of(&ministral3(1000, 0.5, None), 2001).unwrap();
        assert_eq!(
            (t.inv_freq.clone(), t.attention_factor),
            (inv_freq(128, 1e9).unwrap(), 1.0)
        );
        assert_eq!(t.scales.len(), 3);
    }

    /// A hand-built config whose attention factor is not a positive normal f32 is refused
    /// before any device memory is taken, as the config reader refuses it.
    #[test]
    fn rope_tables_refuse_an_attention_factor_that_is_not_a_normal_f32() {
        for bad in [0.0, -1.0, 1e100, 1e-100, 1e-40, f64::NAN, f64::INFINITY] {
            let err = RopeTables::of(&ministral3(16_384, 0.1, Some(bad)), 4096)
                .err()
                .unwrap_or_else(|| panic!("attention factor {bad} accepted"));
            assert!(err.to_string().contains("attention factor"), "{err}");
        }
        // A beta whose scales overflow f32 is refused as well.
        let err = RopeTables::of(&ministral3(1, 1e39, Some(1.0)), 8)
            .err()
            .expect("a beta past f32 accepted");
        assert!(err.to_string().contains("not finite"), "{err}");
    }

    /// The dense prefill's SwiGLU launches cover the rows once, in order, at most `per` tokens
    /// each; for 128 experts `per` is 256 (256 x 128 = 32 768 blocks along y), so a full chunk
    /// is two launches and 513 rows three.
    #[test]
    fn dense_swiglu_blocks_cover_the_rows() {
        assert_eq!(crate::ops::dense_swiglu_tokens(128), 256);
        assert_eq!(crate::ops::dense_swiglu_tokens(1024), 63);
        for (n, want) in [
            (1, vec![(0, 1)]),
            (255, vec![(0, 255)]),
            (256, vec![(0, 256)]),
            (300, vec![(0, 256), (256, 44)]),
            (511, vec![(0, 256), (256, 255)]),
            (512, vec![(0, 256), (256, 256)]),
            (513, vec![(0, 256), (256, 256), (512, 1)]),
        ] {
            assert_eq!(swiglu_blocks(n, 256).collect::<Vec<_>>(), want, "{n} rows");
        }
        for experts in [1, 64, 128, 160, 512, 1024] {
            let per = crate::ops::dense_swiglu_tokens(experts);
            assert!(
                per >= 1 && per * experts <= 65_535,
                "{experts} experts: {per}"
            );
            let mut next = 0;
            for (t0, rows) in swiglu_blocks(512, per) {
                assert!(t0 == next && (1..=per).contains(&rows), "{experts} experts");
                next = t0 + rows;
            }
            assert_eq!(next, 512, "{experts} experts");
        }
    }
}

/// The timed events of `Engine::steps_begin`: `names[i]` is the step whose end `pool[i]` marks.
#[cfg(feature = "step-timing")]
#[derive(Default)]
struct StepTimer {
    pool: Vec<crate::gpu::Event>,
    names: Vec<&'static str>,
    on: bool,
    overflow: usize,
}
