//! gpt-oss: `config.json` and the checkpoint's tensor set, read strictly. The
//! experts are MXFP4 (`*_blocks` U8 `[experts, rows, cols / 32, 16]`, `*_scales` U8
//! `[experts, rows, cols / 32]`), every other tensor BF16, as openai/gpt-oss-20b and -120b
//! publish them. Anything this engine does not implement is refused, never guessed.

use crate::config::{f64_of, get, parse, usize_of};
use crate::error::{format_err, Result};
use crate::st::TensorSource;
use safetensors::Dtype;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// The attention of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerType {
    /// The last `sliding_window` positions, the query's own included.
    Sliding,
    Full,
}

/// YaRN as gpt-oss configures it: `truncate` false, the attention factor derived from `factor`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GptOssYarn {
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GptOssConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub yarn: GptOssYarn,
    pub num_local_experts: usize,
    pub num_experts_per_tok: usize,
    pub sliding_window: usize,
    pub layer_types: Vec<LayerType>,
    pub swiglu_limit: f64,
    /// The checkpoint's layer count: `truncated` lowers `num_hidden_layers` only, and `check`
    /// allows the dropped layers' tensors.
    pub checkpoint_layers: usize,
}

/// MXFP4 block: 32 values, 16 bytes.
const MX_BLOCK: usize = 32;

/// The modules openai/gpt-oss leaves in BF16; every other linear is MXFP4.
const NOT_CONVERTED: [&str; 4] = [
    "model.layers.*.self_attn",
    "model.layers.*.mlp.router",
    "model.embed_tokens",
    "lm_head",
];

const ROPE_KEYS: [&str; 6] = [
    "beta_fast",
    "beta_slow",
    "factor",
    "original_max_position_embeddings",
    "rope_type",
    "truncate",
];

/// The tensors of one layer, after `model.layers.{i}.`.
const LAYER_LEAVES: [&str; 19] = [
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.q_proj.bias",
    "self_attn.k_proj.weight",
    "self_attn.k_proj.bias",
    "self_attn.v_proj.weight",
    "self_attn.v_proj.bias",
    "self_attn.o_proj.weight",
    "self_attn.o_proj.bias",
    "self_attn.sinks",
    "post_attention_layernorm.weight",
    "mlp.router.weight",
    "mlp.router.bias",
    "mlp.experts.gate_up_proj_blocks",
    "mlp.experts.gate_up_proj_scales",
    "mlp.experts.gate_up_proj_bias",
    "mlp.experts.down_proj_blocks",
    "mlp.experts.down_proj_scales",
    "mlp.experts.down_proj_bias",
];

fn yarn_of(v: &Value) -> Result<GptOssYarn> {
    let r = match get(v, "rope_scaling")? {
        Value::Object(o) => o,
        _ => return format_err("config.json: rope_scaling is not an object"),
    };
    for k in r.keys() {
        if !ROPE_KEYS.contains(&k.as_str()) {
            return format_err(format!(
                "config.json: rope_scaling.{k} is set, not implemented"
            ));
        }
    }
    if r.get("rope_type").and_then(Value::as_str) != Some("yarn") {
        return format_err("config.json: rope_scaling.rope_type is not yarn");
    }
    if r.get("truncate") != Some(&Value::Bool(false)) {
        return format_err("config.json: rope_scaling.truncate is not false");
    }
    let rv = Value::Object(r.clone());
    // `check_numbers` holds their domain.
    Ok(GptOssYarn {
        factor: f64_of(&rv, "factor")?,
        original_max_position_embeddings: usize_of(&rv, "original_max_position_embeddings")?,
        beta_fast: f64_of(&rv, "beta_fast")?,
        beta_slow: f64_of(&rv, "beta_slow")?,
    })
}

fn quantization_of(v: &Value) -> Result<()> {
    let q = get(v, "quantization_config")?;
    if q.get("quant_method").and_then(Value::as_str) != Some("mxfp4") {
        return format_err("config.json: quantization_config.quant_method is not mxfp4");
    }
    let keep = q.get("modules_to_not_convert").and_then(Value::as_array);
    // An element that is not a string is `None`, equal to no name.
    if !keep.is_some_and(|a| {
        a.iter()
            .map(Value::as_str)
            .eq(NOT_CONVERTED.iter().map(|m| Some(*m)))
    }) {
        return format_err(format!(
            "config.json: quantization_config.modules_to_not_convert is not {NOT_CONVERTED:?}"
        ));
    }
    Ok(())
}

/// SwiGLU's alpha: both references hard-code it; a config that sets another is refused.
pub const SWIGLU_ALPHA: f64 = 1.702;

/// The most layers a config may have (gpt-oss-120b has 36): what is listed per layer, names,
/// shapes and arena regions, is bounded by it.
pub const GPT_OSS_MAX_LAYERS: usize = 1024;

/// YaRN's correction range as the f32 ramp of `inv_freq` takes it.
pub(crate) struct YarnRamp {
    low: f32,
    span: f32,
}

impl GptOssConfig {
    /// transformers' correction range in f64, without floor and ceil (`truncate` false). It widens
    /// equal bounds by 0.001; here their span stays 0, which `check_numbers` refuses.
    pub(crate) fn yarn_ramp(&self) -> YarnRamp {
        let y = &self.yarn;
        let dim = self.head_dim as f64;
        let at = |rot: f64| {
            dim * (y.original_max_position_embeddings as f64 / (rot * 2.0 * std::f64::consts::PI))
                .ln()
                / (2.0 * self.rope_theta.ln())
        };
        let low = at(y.beta_fast).max(0.0);
        let high = at(y.beta_slow).min(dim - 1.0);
        YarnRamp {
            low: low as f32,
            span: (high - low) as f32,
        }
    }

    /// Rotary frequency `i` of `head_dim / 2`, in f32.
    pub(crate) fn yarn_freq(&self, ramp: &YarnRamp, i: usize) -> f32 {
        let factor = self.yarn.factor as f32;
        let base = self.rope_theta as f32;
        let pos_freq = base.powf((2 * i) as f32 / self.head_dim as f32);
        let extra = 1.0 / pos_freq;
        let inter = 1.0 / (factor * pos_freq);
        let ramp = ((i as f32 - ramp.low) / ramp.span).clamp(0.0, 1.0);
        let e = 1.0 - ramp;
        inter * (1.0 - e) + extra * e
    }

    /// Refuses a number the kernels would take as an f32 that is not finite, not positive or
    /// subnormal, and one that puts YaRN out of its domain: rope_theta at most 1, a correction
    /// range of no positive width, a first or last frequency that leaves f32. In between, the
    /// frequencies fall from the first to the last.
    pub fn check_numbers(&self) -> Result<()> {
        let y = &self.yarn;
        let normal = |x: f32| x > 0.0 && x.is_normal();
        for (key, x) in [
            ("rms_norm_eps", self.rms_norm_eps),
            ("rope_theta", self.rope_theta),
            ("swiglu_limit", self.swiglu_limit),
            ("rope_scaling.factor", y.factor),
            ("rope_scaling.beta_fast", y.beta_fast),
            ("rope_scaling.beta_slow", y.beta_slow),
        ] {
            if !normal(x as f32) {
                return format_err(format!("config.json: {key} {x:e} is not a normal f32"));
            }
        }
        if self.rope_theta as f32 <= 1.0 {
            return format_err(format!(
                "config.json: rope_theta {} is not above 1",
                self.rope_theta
            ));
        }
        if y.factor < 1.0 || y.beta_fast <= y.beta_slow {
            return format_err(
                "config.json: rope_scaling: factor below 1 or beta_fast <= beta_slow",
            );
        }
        let ramp = self.yarn_ramp();
        if !ramp.low.is_finite() || !normal(ramp.span) {
            return format_err(format!(
                "config.json: YaRN's correction range has no positive width ({} from {})",
                ramp.span, ramp.low
            ));
        }
        for i in [0, (self.head_dim / 2).saturating_sub(1)] {
            let f = self.yarn_freq(&ramp, i);
            if !normal(f) {
                return format_err(format!(
                    "config.json: rotary frequency {i} is {f:e}, not a normal f32"
                ));
            }
        }
        Ok(())
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let v = parse(text)?;
        if get(&v, "model_type")?.as_str() != Some("gpt_oss") {
            return format_err("config.json: model_type is not gpt_oss");
        }
        for (key, want) in [("attention_bias", true), ("tie_word_embeddings", false)] {
            if v.get(key) != Some(&Value::Bool(want)) {
                return format_err(format!("config.json: {key} is not {want}"));
            }
        }
        if get(&v, "hidden_act")?.as_str() != Some("silu") {
            return format_err("config.json: hidden_act is not silu");
        }
        let c = GptOssConfig {
            hidden_size: usize_of(&v, "hidden_size")?,
            intermediate_size: usize_of(&v, "intermediate_size")?,
            num_hidden_layers: usize_of(&v, "num_hidden_layers")?,
            num_attention_heads: usize_of(&v, "num_attention_heads")?,
            num_key_value_heads: usize_of(&v, "num_key_value_heads")?,
            head_dim: usize_of(&v, "head_dim")?,
            vocab_size: usize_of(&v, "vocab_size")?,
            max_position_embeddings: usize_of(&v, "max_position_embeddings")?,
            rms_norm_eps: f64_of(&v, "rms_norm_eps")?,
            rope_theta: f64_of(&v, "rope_theta")?,
            yarn: yarn_of(&v)?,
            num_local_experts: usize_of(&v, "num_local_experts")?,
            num_experts_per_tok: usize_of(&v, "num_experts_per_tok")?,
            sliding_window: usize_of(&v, "sliding_window")?,
            layer_types: Vec::new(),
            swiglu_limit: f64_of(&v, "swiglu_limit")?,
            checkpoint_layers: 0,
        };
        let c = GptOssConfig {
            layer_types: layer_types_of(&v, c.num_hidden_layers)?,
            checkpoint_layers: c.num_hidden_layers,
            ..c
        };
        match v.get("experts_per_token") {
            None | Some(Value::Null) => {}
            Some(x) if x.as_u64() == Some(c.num_experts_per_tok as u64) => {}
            Some(_) => {
                return format_err(
                    "config.json: experts_per_token differs from num_experts_per_tok",
                )
            }
        }
        match v.get("swiglu_alpha") {
            None | Some(Value::Null) => {}
            Some(x) if x.as_f64() == Some(SWIGLU_ALPHA) => {}
            Some(_) => {
                return format_err(format!("config.json: swiglu_alpha is not {SWIGLU_ALPHA}"))
            }
        }
        quantization_of(&v)?;
        if c.num_experts_per_tok > c.num_local_experts {
            return format_err("config.json: num_experts_per_tok exceeds num_local_experts");
        }
        if c.num_local_experts > u32::MAX as usize {
            return format_err("config.json: num_local_experts does not fit a u32 expert id");
        }
        if !c.num_attention_heads.is_multiple_of(c.num_key_value_heads) {
            return format_err(
                "config.json: num_key_value_heads does not divide num_attention_heads",
            );
        }
        for (key, n) in [
            ("hidden_size", c.hidden_size),
            ("intermediate_size", c.intermediate_size),
        ] {
            if !n.is_multiple_of(MX_BLOCK) {
                return format_err(format!(
                    "config.json: {key} is not a multiple of {MX_BLOCK}"
                ));
            }
        }
        if !c.head_dim.is_multiple_of(2) {
            return format_err("config.json: head_dim is odd");
        }
        c.check_numbers()?;
        c.weight_bytes()?;
        Ok(c)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }

    /// The first `layers` layers: embedding, final norm and LM head unchanged.
    pub fn truncated(&self, layers: usize) -> Result<Self> {
        if layers == 0 || layers > self.num_hidden_layers {
            return format_err(format!(
                "truncation to {layers} layers: the config has {}",
                self.num_hidden_layers
            ));
        }
        self.layer_counts()?;
        if self.layer_types.len() != self.num_hidden_layers {
            return format_err(format!(
                "gpt-oss: {} layer_types for {} layers",
                self.layer_types.len(),
                self.num_hidden_layers
            ));
        }
        let mut c = self.clone();
        c.num_hidden_layers = layers;
        c.layer_types.truncate(layers);
        Ok(c)
    }

    /// Refuses a checkpoint of fewer layers than the config reads, or of more than
    /// `GPT_OSS_MAX_LAYERS`: called before any list per layer is built or copied.
    fn layer_counts(&self) -> Result<()> {
        let (read, held) = (self.num_hidden_layers, self.checkpoint_layers);
        layers_bounded(read)?;
        layers_bounded(held)?;
        if read > held {
            return format_err(format!(
                "gpt-oss: {read} layers of a checkpoint of {held} layers"
            ));
        }
        Ok(())
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    /// Bytes of every tensor of `expected`; refused on overflow.
    fn weight_bytes(&self) -> Result<u64> {
        expected_checked(self)?
            .iter()
            .try_fold(0u64, |total, (name, dtype, shape)| {
                total
                    .checked_add(tensor_bytes(name, *dtype, shape)?)
                    .ok_or_else(|| overflows("the bytes of all the weights"))
            })
    }
}

/// Every tensor of the checkpoint, its dtype and shape, layers in order.
pub fn expected(c: &GptOssConfig) -> Vec<(String, Dtype, Vec<usize>)> {
    expected_checked(c).expect("a config whose shapes cannot be derived; from_json refuses it")
}

fn layer_types_of(v: &Value, layers: usize) -> Result<Vec<LayerType>> {
    layers_bounded(layers)?;
    let a = get(v, "layer_types")?
        .as_array()
        .filter(|a| a.len() == layers)
        .ok_or_else(|| {
            crate::Error::Format(format!(
                "config.json: layer_types is not a list of num_hidden_layers ({layers}) entries"
            ))
        })?;
    a.iter()
        .map(|t| match t.as_str() {
            Some("sliding_attention") => Ok(LayerType::Sliding),
            Some("full_attention") => Ok(LayerType::Full),
            _ => format_err(format!(
                "config.json: layer_types holds {t}, not implemented"
            )),
        })
        .collect()
}

/// Refuses more than `GPT_OSS_MAX_LAYERS` layers: called before any list per layer is built.
fn layers_bounded(layers: usize) -> Result<()> {
    if layers > GPT_OSS_MAX_LAYERS {
        return format_err(format!(
            "gpt-oss: {layers} layers, at most {GPT_OSS_MAX_LAYERS}"
        ));
    }
    Ok(())
}

fn overflows(what: &str) -> crate::Error {
    crate::Error::Format(format!("gpt-oss: {what} overflows"))
}

/// The bytes of a tensor, refused by its name and shape when they overflow.
pub(crate) fn tensor_bytes(name: &str, dtype: Dtype, shape: &[usize]) -> Result<u64> {
    let unit = if dtype == Dtype::U8 { 1u64 } else { 2 };
    shape
        .iter()
        .try_fold(unit, |a, &d| a.checked_mul(u64::try_from(d).ok()?))
        .ok_or_else(|| overflows(&format!("the size of {name}, shape {shape:?},")))
}

/// `expected`, refused when a shape overflows, when a width is not whole MXFP4 blocks (the shapes
/// below divide by them) or when the layer counts are refused (`layer_counts`).
pub(crate) fn expected_checked(c: &GptOssConfig) -> Result<Vec<(String, Dtype, Vec<usize>)>> {
    use Dtype::{BF16, U8};
    c.layer_counts()?;
    let (h, i, e) = (c.hidden_size, c.intermediate_size, c.num_local_experts);
    for (key, n) in [("hidden_size", h), ("intermediate_size", i)] {
        if !n.is_multiple_of(MX_BLOCK) {
            return format_err(format!(
                "gpt-oss: {key} {n} is not a multiple of {MX_BLOCK}"
            ));
        }
    }
    let by = |what: &str, a: usize, b: usize| {
        a.checked_mul(b)
            .ok_or_else(|| overflows(&format!("{what} ({a} x {b})")))
    };
    let q = by(
        "num_attention_heads x head_dim",
        c.num_attention_heads,
        c.head_dim,
    )?;
    let kv = by(
        "num_key_value_heads x head_dim",
        c.num_key_value_heads,
        c.head_dim,
    )?;
    let gu = by("intermediate_size x 2", i, 2)?;
    let mut out = vec![(
        "model.embed_tokens.weight".to_owned(),
        BF16,
        vec![c.vocab_size, h],
    )];
    for l in 0..c.num_hidden_layers {
        let shapes: [(Dtype, Vec<usize>); 19] = [
            (BF16, vec![h]),
            (BF16, vec![q, h]),
            (BF16, vec![q]),
            (BF16, vec![kv, h]),
            (BF16, vec![kv]),
            (BF16, vec![kv, h]),
            (BF16, vec![kv]),
            (BF16, vec![h, q]),
            (BF16, vec![h]),
            (BF16, vec![c.num_attention_heads]),
            (BF16, vec![h]),
            (BF16, vec![e, h]),
            (BF16, vec![e]),
            (U8, vec![e, gu, h / MX_BLOCK, MX_BLOCK / 2]),
            (U8, vec![e, gu, h / MX_BLOCK]),
            (BF16, vec![e, gu]),
            (U8, vec![e, h, i / MX_BLOCK, MX_BLOCK / 2]),
            (U8, vec![e, h, i / MX_BLOCK]),
            (BF16, vec![e, h]),
        ];
        for (leaf, (d, s)) in LAYER_LEAVES.iter().zip(shapes) {
            out.push((format!("model.layers.{l}.{leaf}"), d, s));
        }
    }
    out.push(("model.norm.weight".to_owned(), BF16, vec![h]));
    out.push(("lm_head.weight".to_owned(), BF16, vec![c.vocab_size, h]));
    Ok(out)
}

/// A layer tensor of the checkpoint that a truncated config does not read.
fn dropped_layer(c: &GptOssConfig, name: &str) -> bool {
    let Some(rest) = name.strip_prefix("model.layers.") else {
        return false;
    };
    let Some((idx, leaf)) = rest.split_once('.') else {
        return false;
    };
    let in_range = idx
        .parse::<usize>()
        .is_ok_and(|n| n >= c.num_hidden_layers && n < c.checkpoint_layers && n.to_string() == idx);
    in_range && LAYER_LEAVES.contains(&leaf)
}

/// The checkpoint holds exactly `expected(c)` (a truncated config: its layers' tensors, and
/// those of the layers it dropped, which are allowed and never read), each tensor of its dtype
/// and shape, its bytes those of its shape.
pub fn check(c: &GptOssConfig, src: &impl TensorSource) -> Result<()> {
    checked_views(c, src).map(drop)
}

/// `check`, and the views it checked, by name: each tensor asked for once, so that a caller
/// uses the very bytes that passed whatever the source would answer next.
pub(crate) fn checked_views<'s>(
    c: &GptOssConfig,
    src: &'s impl TensorSource,
) -> Result<HashMap<String, &'s [u8]>> {
    c.weight_bytes()?;
    let want = expected_checked(c)?;
    let names: HashSet<&str> = want.iter().map(|(n, _, _)| n.as_str()).collect();
    let mut listed = HashSet::new();
    for name in src.names() {
        if !names.contains(name.as_str()) && !dropped_layer(c, &name) {
            return format_err(format!("{name}: unexpected tensor"));
        }
        if let Some(name) = listed.replace(name) {
            return format_err(format!("{name}: listed twice"));
        }
    }
    if let Some((name, _, _)) = want.iter().find(|(n, _, _)| !listed.contains(n)) {
        return format_err(format!("{name}: missing"));
    }
    let mut views = HashMap::with_capacity(want.len());
    for (name, dtype, shape) in &want {
        let t = src
            .tensor(name)
            .map_err(|_| crate::Error::Format(format!("{name}: missing")))?;
        if t.dtype != *dtype {
            return format_err(format!("{name}: dtype {:?}, expected {dtype:?}", t.dtype));
        }
        if t.shape != *shape {
            return format_err(format!("{name}: shape {:?}, expected {shape:?}", t.shape));
        }
        let unit = if *dtype == Dtype::U8 { 1u64 } else { 2 };
        let bytes = shape.iter().fold(unit, |a, &d| a * d as u64);
        if t.data.len() as u64 != bytes {
            return format_err(format!(
                "{name}: {} bytes, {bytes} for its shape {shape:?}",
                t.data.len()
            ));
        }
        views.insert(name.clone(), t.data);
    }
    Ok(views)
}
