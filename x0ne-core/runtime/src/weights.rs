//! Qwen3 dense, Qwen3-MoE and Ministral 3 weights. The checkpoint's tensor set is checked whole
//! before any byte is copied; then the weights are written into the arena with [q; k; v] and
//! [gate; up] concatenated by rows (row-major [out, in], so a byte concatenation). MoE experts
//! are packed by expert index: `[e][gate; up][hidden]` and `[e][hidden][moe_intermediate]`.
//! Ministral 3 is Qwen3 dense without the q and k norms, its text tensors under the config's
//! prefix; the vision tower's tensors are named, never read.

use crate::arena::{Arena, Backing, Building, Class, Frozen, Slice};
use crate::config::{Ministral3Config, Qwen3Config, Qwen3MoeConfig};
use crate::error::{format_err, Error, Result};
use crate::gpt_oss::GptOssConfig;
use crate::st::TensorSource;
use safetensors::Dtype;

pub const EMBED: &str = "model.embed_tokens.weight";
pub const FINAL_NORM: &str = "model.norm.weight";
pub const LM_HEAD: &str = "lm_head.weight";

pub fn layer_name(i: usize, leaf: &str) -> String {
    format!("model.layers.{i}.{leaf}.weight")
}

/// Leaf names of one layer, in the order the arena lays them out.
pub const LAYER_LEAVES: [&str; 11] = [
    "input_layernorm",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.q_norm",
    "self_attn.k_norm",
    "self_attn.o_proj",
    "post_attention_layernorm",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

fn leaf_shape(c: &Qwen3Config, leaf: &str) -> Vec<usize> {
    let (h, i) = (c.hidden_size, c.intermediate_size);
    match leaf {
        "input_layernorm" | "post_attention_layernorm" => vec![h],
        "self_attn.q_proj" => vec![c.q_dim(), h],
        "self_attn.k_proj" | "self_attn.v_proj" => vec![c.kv_dim(), h],
        "self_attn.q_norm" | "self_attn.k_norm" => vec![c.head_dim],
        "self_attn.o_proj" => vec![h, c.q_dim()],
        "mlp.gate_proj" | "mlp.up_proj" => vec![i, h],
        "mlp.down_proj" => vec![h, i],
        _ => unreachable!("unknown leaf {leaf}"),
    }
}

/// Every tensor the checkpoint must hold, with its shape. A tied checkpoint may
/// also carry `lm_head.weight`; `check` then requires it to equal the embedding.
pub fn expected(c: &Qwen3Config) -> Vec<(String, Vec<usize>)> {
    expected_each(c).collect()
}

type Expected = (String, Vec<usize>);

/// The tensors after the layers: the final norm, and the LM head unless tied.
fn tail(c: &Qwen3Config) -> impl Iterator<Item = Expected> {
    let head =
        (!c.tie_word_embeddings).then(|| (LM_HEAD.to_owned(), vec![c.vocab_size, c.hidden_size]));
    std::iter::once((FINAL_NORM.to_owned(), vec![c.hidden_size])).chain(head)
}

/// `expected`, one tensor at a time: nothing is built for a layer that is not reached.
fn expected_each(c: &Qwen3Config) -> impl Iterator<Item = Expected> + '_ {
    let layers = (0..c.num_hidden_layers).flat_map(move |l| {
        LAYER_LEAVES
            .iter()
            .map(move |leaf| (layer_name(l, leaf), leaf_shape(c, leaf)))
    });
    std::iter::once((EMBED.to_owned(), vec![c.vocab_size, c.hidden_size]))
        .chain(layers)
        .chain(tail(c))
}

/// A decimal index below `end`, written as `layer_name` writes it (no sign, no leading zero).
fn index_below(text: &str, end: usize) -> bool {
    text.parse::<usize>()
        .is_ok_and(|i| i < end && i.to_string() == text)
}

/// The leaf of `model.layers.<l>.<leaf>.weight` when `l` is a layer of the config.
fn layer_leaf<'a>(c: &Qwen3Config, name: &'a str) -> Option<&'a str> {
    let rest = name
        .strip_prefix("model.layers.")?
        .strip_suffix(".weight")?;
    let (l, leaf) = rest.split_once('.')?;
    index_below(l, c.num_hidden_layers).then_some(leaf)
}

/// True for the tensors outside the layers; a tied checkpoint may carry `lm_head.weight` too.
fn is_outer(name: &str) -> bool {
    [EMBED, FINAL_NORM, LM_HEAD].contains(&name)
}

/// True when `expected` lists `name` (or it is a tied checkpoint's `lm_head.weight`), without
/// listing: the config states how many layers there are, the checkpoint how many are looked at.
fn is_expected(c: &Qwen3Config, name: &str) -> bool {
    is_outer(name) || layer_leaf(c, name).is_some_and(|leaf| LAYER_LEAVES.contains(&leaf))
}

/// As `is_expected`, for the tensor set of `moe_expected`.
fn is_moe_expected(c: &Qwen3MoeConfig, name: &str) -> bool {
    let expert = |leaf: &str| {
        leaf.strip_prefix("mlp.experts.")
            .and_then(|rest| rest.split_once('.'))
            .is_some_and(|(e, proj)| {
                index_below(e, c.moe.num_experts)
                    && ["gate_proj", "up_proj", "down_proj"].contains(&proj)
            })
    };
    is_outer(name)
        || layer_leaf(&c.base, name).is_some_and(|leaf| {
            leaf == "mlp.gate"
                || expert(leaf)
                || (!leaf.starts_with("mlp.") && LAYER_LEAVES.contains(&leaf))
        })
}

/// Refuses a missing tensor, an extra tensor, a dtype other than BF16, a wrong shape,
/// or a tied checkpoint whose `lm_head.weight` differs from the embedding. The expected
/// tensors are looked up one at a time and the first one missing ends the check: its cost
/// follows the checkpoint, not the number of layers the config states.
pub fn check(c: &Qwen3Config, src: &impl TensorSource) -> Result<()> {
    c.check_sizes()?;
    check_set(
        expected_each(c),
        |name| is_expected(c, name),
        c.tie_word_embeddings.then_some((EMBED, LM_HEAD)),
        src,
    )
}

/// `tied`: the names of the embedding and of the LM head, when the config ties them.
fn check_set(
    want: impl Iterator<Item = Expected>,
    allowed: impl Fn(&str) -> bool,
    tied: Option<(&str, &str)>,
    src: &impl TensorSource,
) -> Result<()> {
    for name in src.names() {
        if !allowed(&name) {
            return format_err(format!("{name}: unexpected tensor"));
        }
    }
    for (name, shape) in want {
        let t = src.tensor(&name)?;
        if t.dtype != Dtype::BF16 {
            return format_err(format!("{name}: dtype {:?}, expected BF16", t.dtype));
        }
        if t.shape != shape {
            return format_err(format!("{name}: shape {:?}, expected {shape:?}", t.shape));
        }
        // Each tensor on its own: a source may declare a shape and hold other bytes, and the
        // upload checks only the total of each packed region ([q; k; v], [gate; up]).
        let bytes = bf16_bytes(&shape)?;
        if t.data.len() as u64 != bytes {
            return format_err(format!(
                "{name}: {} bytes, {bytes} for its shape {shape:?} in bf16",
                t.data.len()
            ));
        }
    }
    if let Some((embed, lm_head)) = tied.filter(|&(_, h)| src.names().iter().any(|n| n == h)) {
        let (head, embed) = (src.tensor(lm_head)?, src.tensor(embed)?);
        if head.dtype != Dtype::BF16 || head.shape != embed.shape || head.data != embed.data {
            return format_err("tied config, but lm_head.weight differs from the embedding");
        }
    }
    Ok(())
}

/// Every tensor of a Qwen3-MoE checkpoint, with its shape: the attention and norms of Qwen3,
/// then per layer the router `mlp.gate` and the experts `mlp.experts.<e>.{gate,up,down}_proj`.
pub fn moe_expected(c: &Qwen3MoeConfig) -> Vec<(String, Vec<usize>)> {
    moe_expected_each(c).collect()
}

/// `moe_expected`, one tensor at a time.
fn moe_expected_each(c: &Qwen3MoeConfig) -> impl Iterator<Item = Expected> + '_ {
    let b = &c.base;
    let (h, i, n) = (
        b.hidden_size,
        c.moe.moe_intermediate_size,
        c.moe.num_experts,
    );
    let layers = (0..b.num_hidden_layers).flat_map(move |l| {
        let attention = LAYER_LEAVES
            .iter()
            .filter(|leaf| !leaf.starts_with("mlp."))
            .map(move |leaf| (layer_name(l, leaf), leaf_shape(b, leaf)));
        let router = std::iter::once((layer_name(l, "mlp.gate"), vec![n, h]));
        let experts = (0..n).flat_map(move |e| {
            let x = move |leaf: &str| layer_name(l, &format!("mlp.experts.{e}.{leaf}"));
            [
                (x("gate_proj"), vec![i, h]),
                (x("up_proj"), vec![i, h]),
                (x("down_proj"), vec![h, i]),
            ]
        });
        attention.chain(router).chain(experts)
    });
    std::iter::once((EMBED.to_owned(), vec![b.vocab_size, h]))
        .chain(layers)
        .chain(tail(b))
}

/// As `check`, for a Qwen3-MoE checkpoint: the exact tensor set of `c`, all BF16.
pub fn check_moe(c: &Qwen3MoeConfig, src: &impl TensorSource) -> Result<()> {
    c.check_sizes()?;
    check_set(
        moe_expected_each(c),
        |name| is_moe_expected(c, name),
        c.base.tie_word_embeddings.then_some((EMBED, LM_HEAD)),
        src,
    )
}

/// Prefixes of the tensors of the mistral3 wrapper outside its text model: the vision tower
/// and the projector. Never read.
pub const MISTRAL3_VISION_PREFIXES: [&str; 2] = ["vision_tower.", "multi_modal_projector."];

/// The leaves of a Ministral 3 layer: Qwen3's, without the q and k norms.
fn ministral3_leaf(leaf: &str) -> bool {
    LAYER_LEAVES.contains(&leaf) && !matches!(leaf, "self_attn.q_norm" | "self_attn.k_norm")
}

/// Every text tensor of a Ministral 3 checkpoint, with its shape, under `c.prefix`: the tensor
/// set of Qwen3 dense without `q_norm` and `k_norm`.
pub fn ministral3_expected(c: &Ministral3Config) -> Vec<(String, Vec<usize>)> {
    ministral3_expected_each(c).collect()
}

/// `ministral3_expected`, one tensor at a time: nothing is built for a layer that is not reached.
fn ministral3_expected_each(c: &Ministral3Config) -> impl Iterator<Item = Expected> + '_ {
    expected_each(&c.base)
        .filter(|(name, _)| layer_leaf(&c.base, name).is_none_or(ministral3_leaf))
        .map(|(name, shape)| (format!("{}{name}", c.prefix), shape))
}

/// As `check`, for Ministral 3: the text tensors of `ministral3_expected`, all BF16, looked up
/// one at a time (the first one missing ends the check: its cost follows the checkpoint, not the
/// number of layers the config states). Inside the mistral3 wrapper, the tensors of
/// `MISTRAL3_VISION_PREFIXES` are allowed and not read; their names are returned, sorted. Any
/// other tensor is refused.
pub fn check_ministral3(c: &Ministral3Config, src: &impl TensorSource) -> Result<Vec<String>> {
    c.base.check_sizes()?;
    let text = |name: &str| {
        name.strip_prefix(c.prefix)
            .is_some_and(|n| is_outer(n) || layer_leaf(&c.base, n).is_some_and(ministral3_leaf))
    };
    let vision = |name: &str| {
        !c.prefix.is_empty() && MISTRAL3_VISION_PREFIXES.iter().any(|p| name.starts_with(p))
    };
    let (embed, head) = (
        format!("{}{EMBED}", c.prefix),
        format!("{}{LM_HEAD}", c.prefix),
    );
    check_set(
        ministral3_expected_each(c),
        |name| text(name) || vision(name),
        c.base
            .tie_word_embeddings
            .then_some((embed.as_str(), head.as_str())),
        src,
    )?;
    let mut skipped: Vec<String> = src.names().into_iter().filter(|n| vision(n)).collect();
    skipped.sort();
    Ok(skipped)
}

#[derive(Debug, Clone)]
pub struct LayerSlices {
    pub input_norm: Slice,
    /// [q_dim + 2 kv_dim, hidden]: q rows, then k rows, then v rows.
    pub qkv: Slice,
    /// `None` for a family without q and k norms (Ministral 3), and then `k_norm` is too.
    pub q_norm: Option<Slice>,
    pub k_norm: Option<Slice>,
    pub o: Slice,
    pub post_norm: Slice,
    /// Dense: [2 intermediate, hidden], gate rows then up rows. MoE: the same per expert,
    /// [num_experts][2 moe_intermediate, hidden].
    pub gate_up: Slice,
    /// Dense: [hidden, intermediate]. MoE: [num_experts][hidden, moe_intermediate].
    pub down: Slice,
    /// MoE only: the router `mlp.gate`, [num_experts, hidden].
    pub router: Option<Slice>,
}

#[derive(Debug, Clone)]
pub struct WeightSlices {
    pub embed: Slice,
    pub layers: Vec<LayerSlices>,
    pub final_norm: Slice,
    /// `None` when tied: the LM head reads `embed`.
    pub lm_head: Option<Slice>,
}

/// Bytes of a bf16 tensor of `shape`. A product past u64 is refused, never wrapped.
fn bf16_bytes(shape: &[usize]) -> Result<u64> {
    shape
        .iter()
        .try_fold(2u64, |bytes, &dim| {
            bytes.checked_mul(u64::try_from(dim).ok()?)
        })
        .ok_or_else(|| {
            Error::Format(format!(
                "a bf16 tensor of shape {shape:?} overflows u64 bytes"
            ))
        })
}

/// Bytes of several tensors packed in one region.
fn packed_bytes(shapes: &[Vec<usize>]) -> Result<u64> {
    shapes.iter().try_fold(0u64, |sum, shape| {
        sum.checked_add(bf16_bytes(shape)?)
            .ok_or_else(|| Error::Format("packed tensors overflow u64 bytes".into()))
    })
}

/// Plans every weight region in a building arena. A config whose sizes overflow is refused.
pub fn plan(c: &Qwen3Config, a: &mut Arena<Building>) -> Result<WeightSlices> {
    c.check_sizes()?;
    let gate_up = packed_bytes(&[leaf_shape(c, "mlp.gate_proj"), leaf_shape(c, "mlp.up_proj")])?;
    let down = bf16_bytes(&leaf_shape(c, "mlp.down_proj"))?;
    plan_with(c, a, true, |a, l| {
        Ok((
            a.alloc(&format!("l{l}.gate_up"), gate_up, Class::Weights)?,
            a.alloc(&format!("l{l}.down"), down, Class::Weights)?,
            None,
        ))
    })
}

/// As `plan`, for Ministral 3's text model: the regions of Qwen3 dense without the q and k
/// norms, which its checkpoint does not hold.
pub fn plan_ministral3(c: &Ministral3Config, a: &mut Arena<Building>) -> Result<WeightSlices> {
    let b = &c.base;
    b.check_sizes()?;
    let gate_up = packed_bytes(&[leaf_shape(b, "mlp.gate_proj"), leaf_shape(b, "mlp.up_proj")])?;
    let down = bf16_bytes(&leaf_shape(b, "mlp.down_proj"))?;
    plan_with(b, a, false, |a, l| {
        Ok((
            a.alloc(&format!("l{l}.gate_up"), gate_up, Class::Weights)?,
            a.alloc(&format!("l{l}.down"), down, Class::Weights)?,
            None,
        ))
    })
}

/// As `plan`, for Qwen3-MoE: per layer the router, then every expert's [gate; up] packed by
/// expert index, then every expert's down.
pub fn plan_moe(c: &Qwen3MoeConfig, a: &mut Arena<Building>) -> Result<WeightSlices> {
    let (h, i, n) = (
        c.base.hidden_size,
        c.moe.moe_intermediate_size,
        c.moe.num_experts,
    );
    c.check_sizes()?;
    let router = bf16_bytes(&[n, h])?;
    let gate_up = bf16_bytes(&[n, 2, i, h])?;
    let down = bf16_bytes(&[n, h, i])?;
    plan_with(&c.base, a, true, |a, l| {
        let w = Class::Weights;
        let router = a.alloc(&format!("l{l}.router"), router, w)?;
        Ok((
            a.alloc(&format!("l{l}.experts_gate_up"), gate_up, w)?,
            a.alloc(&format!("l{l}.experts_down"), down, w)?,
            Some(router),
        ))
    })
}

type FfnPlan = (Slice, Slice, Option<Slice>);

/// `qk_norm`: whether each layer has the q and k norm regions (Qwen3) or none (Ministral 3).
fn plan_with(
    c: &Qwen3Config,
    a: &mut Arena<Building>,
    qk_norm: bool,
    mut ffn: impl FnMut(&mut Arena<Building>, usize) -> Result<FfnPlan>,
) -> Result<WeightSlices> {
    let s = |leaf: &str| bf16_bytes(&leaf_shape(c, leaf));
    let w = Class::Weights;
    let table = bf16_bytes(&[c.vocab_size, c.hidden_size])?;
    // The sizes of a layer are those of every layer: computed, and refused, once.
    let qkv_bytes = packed_bytes(&[
        leaf_shape(c, "self_attn.q_proj"),
        leaf_shape(c, "self_attn.k_proj"),
        leaf_shape(c, "self_attn.v_proj"),
    ])?;
    let (norm, head_norm, o_bytes) = (
        s("input_layernorm")?,
        s("self_attn.q_norm")?,
        s("self_attn.o_proj")?,
    );
    let embed = a.alloc("embed", table, w)?;
    let mut layers = Vec::with_capacity(c.num_hidden_layers);
    for l in 0..c.num_hidden_layers {
        let input_norm = a.alloc(&format!("l{l}.input_norm"), norm, w)?;
        let qkv = a.alloc(&format!("l{l}.qkv"), qkv_bytes, w)?;
        let (q_norm, k_norm) = if qk_norm {
            (
                Some(a.alloc(&format!("l{l}.q_norm"), head_norm, w)?),
                Some(a.alloc(&format!("l{l}.k_norm"), head_norm, w)?),
            )
        } else {
            (None, None)
        };
        let o = a.alloc(&format!("l{l}.o"), o_bytes, w)?;
        let post_norm = a.alloc(&format!("l{l}.post_norm"), norm, w)?;
        let (gate_up, down, router) = ffn(a, l)?;
        layers.push(LayerSlices {
            input_norm,
            qkv,
            q_norm,
            k_norm,
            o,
            post_norm,
            gate_up,
            down,
            router,
        });
    }
    let final_norm = a.alloc("final_norm", norm, w)?;
    let lm_head = if c.tie_word_embeddings {
        None
    } else {
        Some(a.alloc("lm_head", table, w)?)
    };
    Ok(WeightSlices {
        embed,
        layers,
        final_norm,
        lm_head,
    })
}

/// Copies the checked checkpoint into the frozen arena. Returns the bytes written.
pub fn upload<B: Backing>(
    c: &Qwen3Config,
    src: &impl TensorSource,
    ws: &WeightSlices,
    a: &mut Arena<Frozen<B>>,
) -> Result<u64> {
    check(c, src)?;
    let want = PlanShape {
        layers: c.num_hidden_layers,
        qk_norms: true,
        lm_head: !c.tie_word_embeddings,
    };
    upload_with(src, ws, a, "", want, |l| {
        let n = |leaf: &str| layer_name(l, leaf);
        (
            vec![n("mlp.gate_proj"), n("mlp.up_proj")],
            vec![n("mlp.down_proj")],
            Vec::new(),
        )
    })
}

/// As `upload`, for a Ministral 3 checkpoint planned by `plan_ministral3`: the text tensors
/// under `c.prefix`, checked by `check_ministral3` first. No tensor of the vision tower is read.
pub fn upload_ministral3<B: Backing>(
    c: &Ministral3Config,
    src: &impl TensorSource,
    ws: &WeightSlices,
    a: &mut Arena<Frozen<B>>,
) -> Result<u64> {
    check_ministral3(c, src)?;
    let want = PlanShape {
        layers: c.base.num_hidden_layers,
        qk_norms: false,
        lm_head: !c.base.tie_word_embeddings,
    };
    upload_with(src, ws, a, c.prefix, want, |l| {
        let n = |leaf: &str| layer_name(l, leaf);
        (
            vec![n("mlp.gate_proj"), n("mlp.up_proj")],
            vec![n("mlp.down_proj")],
            Vec::new(),
        )
    })
}

/// As `upload`, for a Qwen3-MoE checkpoint planned by `plan_moe`.
pub fn upload_moe<B: Backing>(
    c: &Qwen3MoeConfig,
    src: &impl TensorSource,
    ws: &WeightSlices,
    a: &mut Arena<Frozen<B>>,
) -> Result<u64> {
    check_moe(c, src)?;
    let n = c.moe.num_experts;
    let want = PlanShape {
        layers: c.base.num_hidden_layers,
        qk_norms: true,
        lm_head: !c.base.tie_word_embeddings,
    };
    upload_with(src, ws, a, "", want, |l| {
        let x = |e: usize, leaf: &str| layer_name(l, &format!("mlp.experts.{e}.{leaf}"));
        (
            (0..n)
                .flat_map(|e| [x(e, "gate_proj"), x(e, "up_proj")])
                .collect(),
            (0..n).map(|e| x(e, "down_proj")).collect(),
            vec![layer_name(l, "mlp.gate")],
        )
    })
}

/// Tensor names of one layer's feed-forward: [gate; up] slice, down slice, router slice.
type FfnNames = (Vec<String>, Vec<String>, Vec<String>);

/// The regions a family's plan of a config has: its layers, whether each holds q and k norms,
/// and whether the LM head is its own (untied).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlanShape {
    layers: usize,
    qk_norms: bool,
    lm_head: bool,
}

/// `prefix` goes before every tensor name (Ministral 3's `language_model.` in the mistral3
/// wrapper; empty otherwise). The plan must have the regions `want` says, checked before any
/// byte is written: a plan of another family (Ministral 3's without the q and k norms, for
/// Qwen3) or of another config (no LM head for an untied model) would leave weights unwritten.
fn upload_with<B: Backing>(
    src: &impl TensorSource,
    ws: &WeightSlices,
    a: &mut Arena<Frozen<B>>,
    prefix: &str,
    want: PlanShape,
    ffn: impl Fn(usize) -> FfnNames,
) -> Result<u64> {
    let got_norms = |ls: &LayerSlices| match (ls.q_norm, ls.k_norm) {
        (Some(_), Some(_)) => Some(true),
        (None, None) => Some(false),
        _ => None,
    };
    if let Some(l) = ws.layers.iter().position(|ls| got_norms(ls).is_none()) {
        return format_err(format!("layer {l}: one of the q and k norms is planned"));
    }
    if ws.layers.len() != want.layers
        || ws.lm_head.is_some() != want.lm_head
        || ws
            .layers
            .iter()
            .any(|ls| got_norms(ls) != Some(want.qk_norms))
    {
        return format_err(format!(
            "the weight plan is not this model's: {} layers, q and k norms {}, LM head {} (the model: {want:?})",
            ws.layers.len(),
            ws.layers.first().is_some_and(|ls| ls.q_norm.is_some()),
            ws.lm_head.is_some()
        ));
    }
    let mut written = 0u64;
    let mut put = |a: &mut Arena<Frozen<B>>, slice: Slice, names: &[String]| -> Result<()> {
        let mut at = 0u64;
        for n in names {
            let t = src.tensor(&format!("{prefix}{n}"))?;
            if t.data.len() as u64 != bf16_bytes(&t.shape)? {
                return format_err(format!("{prefix}{n}: its bytes are not its shape's"));
            }
            a.write(slice, at, t.data)?;
            at += t.data.len() as u64;
        }
        if at != slice.len() {
            return format_err(format!(
                "{names:?}: wrote {at} bytes into a {}-byte slice",
                slice.len()
            ));
        }
        written += at;
        Ok(())
    };
    put(a, ws.embed, &[EMBED.to_owned()])?;
    for (l, ls) in ws.layers.iter().enumerate() {
        let n = |leaf: &str| layer_name(l, leaf);
        put(a, ls.input_norm, &[n("input_layernorm")])?;
        put(
            a,
            ls.qkv,
            &[
                n("self_attn.q_proj"),
                n("self_attn.k_proj"),
                n("self_attn.v_proj"),
            ],
        )?;
        if let (Some(q), Some(k)) = (ls.q_norm, ls.k_norm) {
            put(a, q, &[n("self_attn.q_norm")])?;
            put(a, k, &[n("self_attn.k_norm")])?;
        }
        put(a, ls.o, &[n("self_attn.o_proj")])?;
        put(a, ls.post_norm, &[n("post_attention_layernorm")])?;
        let (gate_up, down, router) = ffn(l);
        put(a, ls.gate_up, &gate_up)?;
        put(a, ls.down, &down)?;
        match (ls.router, router.is_empty()) {
            (Some(slice), false) => put(a, slice, &router)?,
            (None, true) => {}
            _ => return format_err(format!("layer {l}: router slice and tensor disagree")),
        }
    }
    put(a, ws.final_norm, &[FINAL_NORM.to_owned()])?;
    if let Some(head) = ws.lm_head {
        put(a, head, &[LM_HEAD.to_owned()])?;
    }
    Ok(written)
}

/// Resident weight bytes, embedding and (untied) LM head included.
pub fn resident_bytes(c: &Qwen3Config) -> u64 {
    total_bytes(expected_each(c))
}

/// The bytes of a tensor set. A parsed config cannot overflow them; one built by hand can, and
/// panics here instead of wrapping, as the sizes of `config.rs` do.
fn total_bytes(mut tensors: impl Iterator<Item = Expected>) -> u64 {
    tensors
        .try_fold(0u64, |sum, (_, shape)| {
            sum.checked_add(bf16_bytes(&shape).ok()?)
        })
        .expect("a config's weight bytes overflow; from_json refuses such a config")
}

/// As `resident_bytes`, for Ministral 3's text model: the vision tower is not resident.
pub fn resident_bytes_ministral3(c: &Ministral3Config) -> u64 {
    total_bytes(ministral3_expected_each(c))
}

/// As `resident_bytes`, for Qwen3-MoE: every expert of every layer is resident.
pub fn resident_bytes_moe(c: &Qwen3MoeConfig) -> u64 {
    total_bytes(moe_expected_each(c))
}

/// Decodes bf16 bytes (little-endian) to f32. Exact: every bf16 is an f32.
pub fn bf16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| half::bf16::from_bits(u16::from_le_bytes(b)).to_f32())
        .collect()
}

// ---- gpt-oss ---------------------------------------------------------------------------------

/// The regions of one gpt-oss layer. Attention as Qwen3's ([q; k; v] by rows) with its biases
/// packed the same way; the experts as the checkpoint holds them, MXFP4 blocks and E8M0 scales
/// apart, gate and up interleaved by row (gate at 2j, up at 2j + 1).
#[derive(Debug, Clone)]
pub struct GptOssLayerSlices {
    pub input_norm: Slice,
    /// `[q_dim + 2 kv_dim, hidden]` bf16.
    pub qkv: Slice,
    /// `[q_dim + 2 kv_dim]` bf16.
    pub qkv_bias: Slice,
    /// `[hidden, q_dim]` bf16 and its bias `[hidden]`.
    pub o: Slice,
    pub o_bias: Slice,
    /// `[q_heads]` bf16.
    pub sinks: Slice,
    pub post_norm: Slice,
    /// `[experts, hidden]` bf16 and its bias `[experts]`.
    pub router: Slice,
    pub router_bias: Slice,
    /// `[experts][2 intermediate][hidden / 32][16]` u8, `[experts][2 intermediate][hidden / 32]` u8,
    /// `[experts][2 intermediate]` bf16.
    pub gate_up_blocks: Slice,
    pub gate_up_scales: Slice,
    pub gate_up_bias: Slice,
    /// `[experts][hidden][intermediate / 32][16]` u8, `[experts][hidden][intermediate / 32]` u8,
    /// `[experts][hidden]` bf16.
    pub down_blocks: Slice,
    pub down_scales: Slice,
    pub down_bias: Slice,
}

#[derive(Debug, Clone)]
pub struct GptOssWeightSlices {
    pub embed: Slice,
    pub layers: Vec<GptOssLayerSlices>,
    pub final_norm: Slice,
    pub lm_head: Slice,
}

/// `model.layers.<l>.<leaf>`: gpt-oss leaves carry their own suffix (`.weight`, `.bias`, none).
fn gpt_oss_name(l: usize, leaf: &str) -> String {
    format!("model.layers.{l}.{leaf}")
}

/// The checkpoint tensors of each region of a gpt-oss layer, in the order of
/// `GptOssLayerSlices`; a region of several tensors holds them concatenated.
const GPT_OSS_REGIONS: [&[&str]; 15] = [
    &["input_layernorm.weight"],
    &[
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
    ],
    &[
        "self_attn.q_proj.bias",
        "self_attn.k_proj.bias",
        "self_attn.v_proj.bias",
    ],
    &["self_attn.o_proj.weight"],
    &["self_attn.o_proj.bias"],
    &["self_attn.sinks"],
    &["post_attention_layernorm.weight"],
    &["mlp.router.weight"],
    &["mlp.router.bias"],
    &["mlp.experts.gate_up_proj_blocks"],
    &["mlp.experts.gate_up_proj_scales"],
    &["mlp.experts.gate_up_proj_bias"],
    &["mlp.experts.down_proj_blocks"],
    &["mlp.experts.down_proj_scales"],
    &["mlp.experts.down_proj_bias"],
];

/// The scale regions of `GPT_OSS_REGIONS` and the block region each one scales.
const GPT_OSS_SCALES: [(&str, &str); 2] = [
    (
        "mlp.experts.gate_up_proj_scales",
        "mlp.experts.gate_up_proj_blocks",
    ),
    (
        "mlp.experts.down_proj_scales",
        "mlp.experts.down_proj_blocks",
    ),
];

impl GptOssLayerSlices {
    fn regions(&self) -> [Slice; 15] {
        [
            self.input_norm,
            self.qkv,
            self.qkv_bias,
            self.o,
            self.o_bias,
            self.sinks,
            self.post_norm,
            self.router,
            self.router_bias,
            self.gate_up_blocks,
            self.gate_up_scales,
            self.gate_up_bias,
            self.down_blocks,
            self.down_scales,
            self.down_bias,
        ]
    }
}

/// (name, bytes) of every tensor of `c`, checked: a size past u64 is refused by its name.
fn gpt_oss_tensor_bytes(c: &GptOssConfig) -> Result<std::collections::HashMap<String, u64>> {
    crate::gpt_oss::expected_checked(c)?
        .into_iter()
        .map(|(name, dtype, shape)| {
            let bytes = crate::gpt_oss::tensor_bytes(&name, dtype, &shape)?;
            Ok((name, bytes))
        })
        .collect()
}

/// The bytes of the region holding `leaves` of layer `l`.
fn gpt_oss_region_bytes(
    sizes: &std::collections::HashMap<String, u64>,
    l: usize,
    leaves: &[&str],
) -> Result<u64> {
    leaves.iter().try_fold(0u64, |sum, leaf| {
        let name = gpt_oss_name(l, leaf);
        let n = sizes
            .get(&name)
            .ok_or_else(|| Error::Format(format!("{name}: not a gpt-oss tensor")))?;
        sum.checked_add(*n).ok_or_else(|| {
            Error::Format(format!("gpt-oss: the region that holds {name} overflows"))
        })
    })
}

/// Plans every gpt-oss weight region of `c` in a building arena: the embedding, per layer the
/// regions of `GptOssLayerSlices`, the final norm and the LM head (gpt-oss never ties them).
/// Refused, with `a` left as it was, when a size overflows or when one allocation cannot hold
/// the plan after the regions `a` holds: it is laid out first in an empty builder.
pub fn plan_gpt_oss(c: &GptOssConfig, a: &mut Arena<Building>) -> Result<GptOssWeightSlices> {
    let mut scratch = a.after();
    lay_out_gpt_oss(c, &mut scratch).map_err(|e| match e {
        Error::Arena(m) => Error::Arena(format!("gpt-oss weights, arena size: {m}")),
        e => e,
    })?;
    let bytes = scratch.planned_bytes();
    if bytes > isize::MAX as u64 {
        return Err(Error::Format(format!(
            "gpt-oss weights: arena size {bytes} past one allocation ({})",
            isize::MAX
        )));
    }
    lay_out_gpt_oss(c, a)
}

/// The regions of `plan_gpt_oss`, added to `a` one by one.
fn lay_out_gpt_oss(c: &GptOssConfig, a: &mut Arena<Building>) -> Result<GptOssWeightSlices> {
    let sizes = gpt_oss_tensor_bytes(c)?;
    let w = Class::Weights;
    let outer = |name: &str| sizes[name];
    let embed = a.alloc("embed", outer(EMBED), w)?;
    let mut layers = Vec::with_capacity(c.num_hidden_layers);
    for l in 0..c.num_hidden_layers {
        let mut r = Vec::with_capacity(GPT_OSS_REGIONS.len());
        for leaves in GPT_OSS_REGIONS {
            let label = format!("l{l}.{}", leaves[0]);
            r.push(a.alloc(&label, gpt_oss_region_bytes(&sizes, l, leaves)?, w)?);
        }
        layers.push(GptOssLayerSlices {
            input_norm: r[0],
            qkv: r[1],
            qkv_bias: r[2],
            o: r[3],
            o_bias: r[4],
            sinks: r[5],
            post_norm: r[6],
            router: r[7],
            router_bias: r[8],
            gate_up_blocks: r[9],
            gate_up_scales: r[10],
            gate_up_bias: r[11],
            down_blocks: r[12],
            down_scales: r[13],
            down_bias: r[14],
        });
    }
    let final_norm = a.alloc("final_norm", outer(FINAL_NORM), w)?;
    let lm_head = a.alloc("lm_head", outer(LM_HEAD), w)?;
    Ok(GptOssWeightSlices {
        embed,
        layers,
        final_norm,
        lm_head,
    })
}

/// The first MXFP4 block of `scales` and `blocks` (one scale byte per 16-byte block) that the
/// kernels cannot take: a scale of 0xFF (NaN in E8M0), or a value whose product with its scale
/// leaves f32. Values have at most two significant bits, so a finite product is exact in f32
/// and in bf16. Only scales of 253 and above can leave f32 (6 x 2^125 does not).
fn mxfp4_refusal(scales: &[u8], blocks: &[u8]) -> Option<(usize, &'static str)> {
    // The largest |E2M1| by nibble magnitude (bits 0-2): 0, 0.5, 1, 1.5, 2, 3, 4, 6.
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for (b, &s) in scales.iter().enumerate() {
        if s == 0xFF {
            return Some((b, "a NaN scale (0xFF)"));
        }
        if s >= 253 {
            let scale = f32::from_bits(u32::from(s) << 23);
            let Some(block) = blocks.get(b * 16..(b + 1) * 16) else {
                return Some((b, "no block"));
            };
            if block.iter().any(|&x| {
                !(MAG[usize::from(x & 7)] * scale).is_finite()
                    || !(MAG[usize::from((x >> 4) & 7)] * scale).is_finite()
            }) {
                return Some((b, "a value past f32"));
            }
        }
    }
    None
}

/// Scales per host copy of `upload_gpt_oss`, each with its 16-byte block: 8.5 MiB.
const MXFP4_COPY: usize = 1 << 19;

/// Copies a gpt-oss checkpoint into the arena planned by `plan_gpt_oss` for the same config.
/// Before any byte is written: the tensor set (`gpt_oss::check`: names, dtypes, shapes, bytes),
/// the plan (its layers, the size of every region, no two over the same bytes), and every MXFP4
/// block (`mxfp4_refusal`). Each tensor is asked for once and its checked view is written.
///
/// The bytes of a mapped file can still change under that view (`st::Buffer::Mapped`): scales
/// and blocks are copied to host memory a part at a time and each copy is checked again, then
/// written, so no block reaches the arena that the kernels cannot take; the call fails with a
/// part of the arena written. The bf16 tensors have no refused value: they are written as read.
/// Returns the bytes written.
pub fn upload_gpt_oss<B: Backing>(
    c: &GptOssConfig,
    src: &impl TensorSource,
    ws: &GptOssWeightSlices,
    a: &mut Arena<Frozen<B>>,
) -> Result<u64> {
    let views = crate::gpt_oss::checked_views(c, src)?;
    let view = |name: &str| {
        views
            .get(name)
            .copied()
            .ok_or_else(|| Error::Format(format!("{name}: not a gpt-oss tensor")))
    };
    let sizes = gpt_oss_tensor_bytes(c)?;
    if ws.layers.len() != c.num_hidden_layers
        || ws.embed.len() != sizes[EMBED]
        || ws.final_norm.len() != sizes[FINAL_NORM]
        || ws.lm_head.len() != sizes[LM_HEAD]
    {
        return format_err(format!(
            "the weight plan is not this model's: {} layers for {}",
            ws.layers.len(),
            c.num_hidden_layers
        ));
    }
    let mut placed = vec![ws.embed, ws.final_norm, ws.lm_head];
    placed.extend(ws.layers.iter().flat_map(|l| l.regions()));
    for s in &placed {
        a.check_owned(*s)?;
    }
    placed.sort_unstable_by_key(|s| s.offset());
    // No overflow: a slice of a planned arena ends within its u64 size.
    if placed
        .windows(2)
        .any(|w| w[1].offset() - w[0].offset() < w[0].len())
    {
        return format_err("the weight plan is not this model's: two of its regions overlap");
    }
    let refused = |name: &str, at: usize, why: &str| {
        Error::Format(format!("{name}: block {at} has {why}: refused"))
    };
    for (l, ls) in ws.layers.iter().enumerate() {
        for (slice, leaves) in ls.regions().iter().zip(GPT_OSS_REGIONS) {
            if slice.len() != gpt_oss_region_bytes(&sizes, l, leaves)? {
                return format_err(format!(
                    "the weight plan is not this model's: layer {l} {}",
                    leaves[0]
                ));
            }
        }
        for (scales, blocks) in GPT_OSS_SCALES {
            let name = gpt_oss_name(l, scales);
            let (s, b) = (view(&name)?, view(&gpt_oss_name(l, blocks))?);
            if let Some((at, why)) = mxfp4_refusal(s, b) {
                return Err(refused(&name, at, why));
            }
        }
    }
    let mut written = 0u64;
    let mut put = |a: &mut Arena<Frozen<B>>, slice: Slice, at: u64, data: &[u8]| -> Result<u64> {
        a.write(slice, at, data)?;
        written += data.len() as u64;
        Ok(at + data.len() as u64)
    };
    put(a, ws.embed, 0, view(EMBED)?)?;
    let (mut s_copy, mut b_copy) = (Vec::new(), Vec::new());
    for (l, ls) in ws.layers.iter().enumerate() {
        for (slice, leaves) in ls.regions().iter().zip(GPT_OSS_REGIONS) {
            if GPT_OSS_SCALES
                .iter()
                .any(|(s, b)| leaves == [*s] || leaves == [*b])
            {
                continue;
            }
            let mut at = 0;
            for leaf in leaves {
                at = put(a, *slice, at, view(&gpt_oss_name(l, leaf))?)?;
            }
        }
        let experts = [
            (ls.gate_up_scales, ls.gate_up_blocks),
            (ls.down_scales, ls.down_blocks),
        ];
        for ((scales, blocks), (s_slice, b_slice)) in GPT_OSS_SCALES.iter().zip(experts) {
            let name = gpt_oss_name(l, scales);
            let (s, b) = (view(&name)?, view(&gpt_oss_name(l, blocks))?);
            let (mut s_at, mut b_at) = (0, 0);
            for (s, b) in s.chunks(MXFP4_COPY).zip(b.chunks(MXFP4_COPY * 16)) {
                s_copy.clear();
                s_copy.extend_from_slice(s);
                b_copy.clear();
                b_copy.extend_from_slice(b);
                if let Some((at, why)) = mxfp4_refusal(&s_copy, &b_copy) {
                    return Err(refused(&name, s_at as usize + at, why));
                }
                s_at = put(a, s_slice, s_at, &s_copy)?;
                b_at = put(a, b_slice, b_at, &b_copy)?;
            }
        }
    }
    put(a, ws.final_norm, 0, view(FINAL_NORM)?)?;
    put(a, ws.lm_head, 0, view(LM_HEAD)?)?;
    Ok(written)
}

/// Resident bytes of a gpt-oss model: every tensor of `gpt_oss::expected`.
pub fn resident_bytes_gpt_oss(c: &GptOssConfig) -> u64 {
    gpt_oss_tensor_bytes(c)
        .expect("a config's weight bytes overflow; from_json refuses such a config")
        .values()
        .sum()
}
