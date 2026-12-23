//! Qwen3 dense, Qwen3-MoE and Ministral 3 `config.json`, and Mistral Large 3's native
//! `params.json` with its tensor set, read strictly: an unknown key or a value off what is
//! implemented is refused. One exception: Mistral Large 3's two published quantization schemes
//! also quantize activations, which nothing here implements; they are required as published and
//! the activations are left unquantized (see `Ml3Quant`). `read_model` reads the three families
//! for `Engine`;
//! `read_any` reads the two Qwen3 families only, for what does not take Ministral 3 (the blind
//! batch, the roofline tool).

use crate::error::{format_err, Result};
use crate::st::TensorSource;
use safetensors::Dtype;
use serde_json::Value;
use std::collections::HashSet;
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3Config {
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
    pub tie_word_embeddings: bool,
}

/// A parsed config cannot overflow its derived sizes; the fields are public, so one built by
/// hand can, and panics here instead of wrapping (2^57 heads gave q_dim 0 in release, 2026-11-04).
const SIZES_FIT: &str = "a config's derived sizes overflow; from_json refuses such a config";

pub(crate) fn get<'a>(v: &'a Value, key: &str) -> Result<&'a Value> {
    v.get(key)
        .ok_or_else(|| crate::Error::Format(format!("config.json: missing {key}")))
}

pub(crate) fn usize_of(v: &Value, key: &str) -> Result<usize> {
    let n = get(v, key)?.as_u64().filter(|&n| n > 0);
    match n.and_then(|n| usize::try_from(n).ok()) {
        Some(n) => Ok(n),
        None => format_err(format!("config.json: {key} is not a positive integer")),
    }
}

pub(crate) fn f64_of(v: &Value, key: &str) -> Result<f64> {
    match get(v, key)?.as_f64() {
        Some(x) if x.is_finite() && x > 0.0 => Ok(x),
        _ => format_err(format!("config.json: {key} is not a positive number")),
    }
}

/// `true` when the key is absent, null, or false.
fn off(v: &Value, key: &str) -> bool {
    matches!(
        v.get(key),
        None | Some(Value::Null) | Some(Value::Bool(false))
    )
}

pub(crate) fn parse(text: &str) -> Result<Value> {
    serde_json::from_str(text).map_err(|e| crate::Error::Format(format!("config.json: {e}")))
}

impl Qwen3Config {
    pub fn from_json(text: &str) -> Result<Self> {
        Self::from_value(&parse(text)?, "qwen3")
    }

    /// The fields Qwen3 dense and Qwen3-MoE share, for a config of `model_type`.
    fn from_value(v: &Value, model_type: &str) -> Result<Self> {
        if get(v, "model_type")?.as_str() != Some(model_type) {
            return format_err(format!("config.json: model_type is not {model_type}"));
        }
        // Newer transformers write "dtype", older ones "torch_dtype".
        let dtype = v
            .get("dtype")
            .or_else(|| v.get("torch_dtype"))
            .and_then(Value::as_str);
        if dtype != Some("bfloat16") {
            return format_err(format!(
                "config.json: dtype {dtype:?}, only bfloat16 is served"
            ));
        }
        if get(v, "hidden_act")?.as_str() != Some("silu") {
            return format_err("config.json: hidden_act is not silu");
        }
        for key in ["attention_bias", "use_sliding_window", "rope_scaling"] {
            if !off(v, key) {
                return format_err(format!("config.json: {key} is set, not implemented"));
            }
        }
        let tie = match v.get("tie_word_embeddings") {
            Some(Value::Bool(b)) => *b,
            None => false,
            _ => return format_err("config.json: tie_word_embeddings is not a boolean"),
        };
        let c = Qwen3Config {
            hidden_size: usize_of(v, "hidden_size")?,
            intermediate_size: usize_of(v, "intermediate_size")?,
            num_hidden_layers: usize_of(v, "num_hidden_layers")?,
            num_attention_heads: usize_of(v, "num_attention_heads")?,
            num_key_value_heads: usize_of(v, "num_key_value_heads")?,
            head_dim: usize_of(v, "head_dim")?,
            vocab_size: usize_of(v, "vocab_size")?,
            max_position_embeddings: usize_of(v, "max_position_embeddings")?,
            rms_norm_eps: f64_of(v, "rms_norm_eps")?,
            rope_theta: f64_of(v, "rope_theta")?,
            tie_word_embeddings: tie,
        };
        c.checked()
    }

    /// The checks every family's shared fields pass: whole GQA groups, RoPE pairs, u32 token
    /// ids, derived sizes that fit.
    fn checked(self) -> Result<Self> {
        let c = self;
        if c.num_key_value_heads == 0
            || !c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
        {
            return format_err("config.json: attention heads are not a multiple of KV heads");
        }
        if !c.head_dim.is_multiple_of(2) {
            return format_err("config.json: head_dim is odd, RoPE needs pairs");
        }
        if c.vocab_size > u32::MAX as usize {
            return format_err("config.json: vocab_size does not fit a u32 token id");
        }
        c.check_sizes()?;
        Ok(c)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }

    /// Refuses a config one of whose derived sizes overflows: the rows of a projection, the
    /// parameters of a layer, the KV bytes of a position, the bytes of all the weights. A parsed
    /// config has passed it; the fields are public, so what takes a config checks it again.
    pub(crate) fn check_sizes(&self) -> Result<()> {
        let fit = self.linear_params().is_some()
            && self.norm_params().is_some()
            && self.kv_bytes().is_some()
            && self.weight_bytes().is_some();
        if !fit {
            return format_err("config.json: a size derived from the config overflows");
        }
        Ok(())
    }

    fn q_rows(&self) -> Option<usize> {
        self.num_attention_heads.checked_mul(self.head_dim)
    }

    fn kv_rows(&self) -> Option<usize> {
        self.num_key_value_heads.checked_mul(self.head_dim)
    }

    fn packed_rows(&self) -> Option<usize> {
        self.q_rows()?.checked_add(self.kv_rows()?.checked_mul(2)?)
    }

    fn linear_params(&self) -> Option<u64> {
        let h = self.hidden_size as u64;
        let attn = h
            .checked_mul(self.packed_rows()? as u64)?
            .checked_add((self.q_rows()? as u64).checked_mul(h)?)?;
        let mlp = h
            .checked_mul(3)?
            .checked_mul(self.intermediate_size as u64)?;
        attn.checked_add(mlp)
    }

    fn norm_params(&self) -> Option<u64> {
        (self.hidden_size as u64)
            .checked_mul(2)?
            .checked_add((self.head_dim as u64).checked_mul(2)?)
    }

    fn kv_bytes(&self) -> Option<u64> {
        let bytes = self.num_hidden_layers.checked_mul(4)?;
        Some(bytes.checked_mul(self.kv_rows()?)? as u64)
    }

    /// The embedding, the final norm and the LM head unless tied, in parameters.
    fn outer_params(&self) -> Option<u64> {
        let embed = (self.vocab_size as u64).checked_mul(self.hidden_size as u64)?;
        let copies = if self.tie_word_embeddings { 1 } else { 2 };
        embed
            .checked_mul(copies)?
            .checked_add(self.hidden_size as u64)
    }

    /// Bytes of every weight of the dense model, bf16.
    fn weight_bytes(&self) -> Option<u64> {
        let layer = self.linear_params()?.checked_add(self.norm_params()?)?;
        (self.num_hidden_layers as u64)
            .checked_mul(layer)?
            .checked_add(self.outer_params()?)?
            .checked_mul(2)
    }

    pub fn q_dim(&self) -> usize {
        self.q_rows().expect(SIZES_FIT)
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_rows().expect(SIZES_FIT)
    }

    /// Output rows of the packed [q; k; v] projection.
    pub fn qkv_rows(&self) -> usize {
        self.packed_rows().expect(SIZES_FIT)
    }

    /// Parameters of the seven projections of one layer (norms excluded).
    pub fn linear_params_per_layer(&self) -> u64 {
        self.linear_params().expect(SIZES_FIT)
    }

    /// Parameters of the norm weights of one layer.
    pub fn norm_params_per_layer(&self) -> u64 {
        self.norm_params().expect(SIZES_FIT)
    }

    /// K and V bytes stored per cached position, all layers, bf16.
    pub fn kv_bytes_per_position(&self) -> u64 {
        self.kv_bytes().expect(SIZES_FIT)
    }
}

/// The sparse feed-forward of Qwen3-MoE: every layer routes each token to
/// `num_experts_per_tok` of `num_experts` SwiGLU experts and renormalises their weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
}

/// Qwen3-MoE `config.json` (`model_type` qwen3_moe), read strictly. `base` holds what Qwen3
/// dense has (attention, norms, vocabulary, positions); its `intermediate_size` is unused.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3MoeConfig {
    pub base: Qwen3Config,
    pub moe: MoeConfig,
}

impl Qwen3MoeConfig {
    pub fn from_json(text: &str) -> Result<Self> {
        let v = parse(text)?;
        let base = Qwen3Config::from_value(&v, "qwen3_moe")?;
        // Shared experts (Qwen2-MoE, DeepSeek) are another block: GM2.
        for key in ["shared_expert_intermediate_size", "n_shared_experts"] {
            if !matches!(v.get(key), None | Some(Value::Null)) {
                return format_err(format!("config.json: {key} is set, not implemented"));
            }
        }
        if usize_of(&v, "decoder_sparse_step")? != 1 {
            return format_err(
                "config.json: decoder_sparse_step is not 1, dense layers are not implemented",
            );
        }
        match v.get("mlp_only_layers") {
            None | Some(Value::Null) => {}
            Some(Value::Array(a)) if a.is_empty() => {}
            _ => {
                return format_err(
                    "config.json: mlp_only_layers is not empty, dense layers are not implemented",
                )
            }
        }
        if v.get("norm_topk_prob") != Some(&Value::Bool(true)) {
            return format_err(
                "config.json: norm_topk_prob is not true, only renormalised top-k is implemented",
            );
        }
        let moe = MoeConfig {
            num_experts: usize_of(&v, "num_experts")?,
            num_experts_per_tok: usize_of(&v, "num_experts_per_tok")?,
            moe_intermediate_size: usize_of(&v, "moe_intermediate_size")?,
        };
        if moe.num_experts_per_tok > moe.num_experts {
            return format_err("config.json: num_experts_per_tok exceeds num_experts");
        }
        if moe.num_experts > u32::MAX as usize {
            return format_err("config.json: num_experts does not fit a u32 expert id");
        }
        let c = Qwen3MoeConfig { base, moe };
        c.check_sizes()?;
        Ok(c)
    }

    /// As `Qwen3Config::check_sizes`, with the router and the experts of every layer.
    pub(crate) fn check_sizes(&self) -> Result<()> {
        self.base.check_sizes()?;
        if self.weight_bytes().is_none() {
            return format_err("config.json: a size derived from the config overflows");
        }
        Ok(())
    }

    /// Bytes of every weight of the MoE model, bf16: per layer the attention, the norms, the
    /// router and three projections per expert.
    fn weight_bytes(&self) -> Option<u64> {
        let (b, m) = (&self.base, &self.moe);
        let (h, n) = (b.hidden_size as u64, m.num_experts as u64);
        let attn = h
            .checked_mul(b.packed_rows()? as u64)?
            .checked_add((b.q_rows()? as u64).checked_mul(h)?)?;
        let expert = h
            .checked_mul(3)?
            .checked_mul(m.moe_intermediate_size as u64)?;
        let layer = attn
            .checked_add(b.norm_params()?)?
            .checked_add(n.checked_mul(h)?)?
            .checked_add(n.checked_mul(expert)?)?;
        (b.num_hidden_layers as u64)
            .checked_mul(layer)?
            .checked_add(b.outer_params()?)?
            .checked_mul(2)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }

    /// The first `layers` layers: embedding, final norm and LM head unchanged.
    pub fn truncated(&self, layers: usize) -> Result<Self> {
        if layers == 0 || layers > self.base.num_hidden_layers {
            return format_err(format!(
                "truncation to {layers} layers: the config has {}",
                self.base.num_hidden_layers
            ));
        }
        let mut c = self.clone();
        c.base.num_hidden_layers = layers;
        Ok(c)
    }
}

/// A `config.json` of Qwen3 dense (`model_type` qwen3) or Qwen3-MoE (qwen3_moe): the fields
/// both share, and the sparse block when there is one. Any other model_type is refused,
/// Ministral 3 included: `read_model` reads it, for `Engine`.
pub fn read_any(text: &str) -> Result<(Qwen3Config, Option<Qwen3MoeConfig>)> {
    if parse(text)?.get("model_type").and_then(Value::as_str) == Some("qwen3_moe") {
        let m = Qwen3MoeConfig::from_json(text)?;
        return Ok((m.base.clone(), Some(m)));
    }
    Ok((Qwen3Config::from_json(text)?, None))
}

/// A model `Engine` loads, by the family of its `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub enum Model {
    Qwen3(Qwen3Config),
    Qwen3Moe(Qwen3MoeConfig),
    Ministral3(Ministral3Config),
}

impl Model {
    /// The fields every family shares.
    pub fn base(&self) -> &Qwen3Config {
        match self {
            Model::Qwen3(c) => c,
            Model::Qwen3Moe(m) => &m.base,
            Model::Ministral3(m) => &m.base,
        }
    }

    /// The sparse feed-forward of Qwen3-MoE; `None` for a dense family.
    pub fn moe(&self) -> Option<&Qwen3MoeConfig> {
        match self {
            Model::Qwen3Moe(m) => Some(m),
            _ => None,
        }
    }
}

/// A `config.json` of any family `Engine` loads, by its `model_type`: qwen3, qwen3_moe,
/// ministral3 or the mistral3 wrapper of a ministral3 text model. Each is read by its own
/// strict reader; any other model_type is refused.
pub fn read_model(text: &str) -> Result<Model> {
    match parse(text)?.get("model_type").and_then(Value::as_str) {
        Some("qwen3_moe") => Ok(Model::Qwen3Moe(Qwen3MoeConfig::from_json(text)?)),
        Some("ministral3" | "mistral3") => {
            Ok(Model::Ministral3(Ministral3Config::from_json(text)?))
        }
        _ => Ok(Model::Qwen3(Qwen3Config::from_json(text)?)),
    }
}

/// YaRN as transformers 5 `_compute_yarn_parameters` reads it, with `truncate` true: RoPE
/// frequencies blended between `1 / theta^(2i/d)` and the same divided by `factor` over the
/// dimensions between the correction dimensions of `beta_fast` and `beta_slow`, and cos and sin
/// multiplied by `attention_factor`.
#[derive(Debug, Clone, PartialEq)]
pub struct Yarn {
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    /// `attention_factor` when written, else get_mscale(factor, mscale) /
    /// get_mscale(factor, mscale_all_dim) when both are set and not 0, else get_mscale(factor).
    pub attention_factor: f64,
}

/// Ministral 3's `rope_parameters`: YaRN (or plain RoPE), and Llama 4's query scale, which
/// transformers 5 applies whatever the rope type: after RoPE, q is multiplied by
/// `1 + llama_4_scaling_beta * ln(1 + floor(position / original_max_position_embeddings))`.
#[derive(Debug, Clone, PartialEq)]
pub struct Ministral3Rope {
    /// `None`: `rope_type` default, plain RoPE of `base.rope_theta`.
    pub yarn: Option<Yarn>,
    pub llama_4_scaling_beta: f64,
    pub original_max_position_embeddings: usize,
}

/// Mistral AI's Ministral 3 (`model_type` ministral3), alone or inside the vision-language
/// wrapper `mistral3` (`Mistral3ForConditionalGeneration`: the text model's `text_config`, its
/// tensors under `language_model.`; the vision tower is not read). Read strictly, as
/// transformers 5 reads it. `base` holds what Qwen3 dense has; `rope_theta` comes from
/// `rope_parameters`, and the q/k norm sizes `base` counts are not in the checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct Ministral3Config {
    pub base: Qwen3Config,
    pub rope: Ministral3Rope,
    /// Prefix of every text tensor name: `language_model.` in the wrapper, empty alone.
    pub prefix: &'static str,
}

/// The `rope_parameters` keys transformers 5 reads for Ministral 3.
const MINISTRAL3_ROPE_KEYS: [&str; 12] = [
    "rope_type",
    "type",
    "rope_theta",
    "factor",
    "original_max_position_embeddings",
    "attention_factor",
    "beta_fast",
    "beta_slow",
    "mscale",
    "mscale_all_dim",
    "truncate",
    "llama_4_scaling_beta",
];

/// A number of `obj`, or `None` when absent or null; anything else that is not a finite number
/// is refused.
fn opt_num(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<f64>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(x) if x.is_finite() => Ok(Some(x)),
            _ => format_err(format!(
                "config.json: rope_parameters.{key} is not a number"
            )),
        },
    }
}

fn req_num(obj: &serde_json::Map<String, Value>, key: &str) -> Result<f64> {
    opt_num(obj, key)?.ok_or_else(|| {
        crate::Error::Format(format!("config.json: rope_parameters.{key} is missing"))
    })
}

/// A position count written as a number: whole and at least 1.
fn count_of(obj: &serde_json::Map<String, Value>, key: &str) -> Result<usize> {
    let x = req_num(obj, key)?;
    if x >= 1.0 && x.fract() == 0.0 && x <= u32::MAX as f64 {
        Ok(x as usize)
    } else {
        format_err(format!(
            "config.json: rope_parameters.{key} is not a whole count"
        ))
    }
}

fn ministral3_rope(text: &Value) -> Result<(f64, Ministral3Rope)> {
    let Some(obj) = get(text, "rope_parameters")?.as_object() else {
        return format_err("config.json: rope_parameters is not an object");
    };
    if let Some(k) = obj
        .keys()
        .find(|k| !MINISTRAL3_ROPE_KEYS.contains(&k.as_str()))
    {
        return format_err(format!(
            "config.json: rope_parameters.{k} is not implemented"
        ));
    }
    let kind = |k: &str| obj.get(k).and_then(Value::as_str);
    if let (Some(a), Some(b)) = (obj.get("rope_type"), obj.get("type")) {
        if a != b {
            return format_err("config.json: rope_parameters rope_type and type disagree");
        }
    }
    let rope_type = kind("rope_type")
        .or_else(|| kind("type"))
        .unwrap_or("default");
    if !matches!(obj.get("truncate"), None | Some(Value::Bool(true))) {
        return format_err(
            "config.json: rope_parameters.truncate other than true is not implemented",
        );
    }
    let theta = req_num(obj, "rope_theta")?;
    if theta <= 0.0 {
        return format_err("config.json: rope_parameters.rope_theta is not a positive number");
    }
    let beta = req_num(obj, "llama_4_scaling_beta")?;
    if beta < 0.0 {
        return format_err("config.json: rope_parameters.llama_4_scaling_beta is negative");
    }
    let original = count_of(obj, "original_max_position_embeddings")?;
    let yarn = match rope_type {
        "default" => {
            for k in [
                "factor",
                "attention_factor",
                "beta_fast",
                "beta_slow",
                "mscale",
                "mscale_all_dim",
            ] {
                if obj.get(k).is_some_and(|v| !v.is_null()) {
                    return format_err(format!(
                        "config.json: rope_parameters.{k} with the default rope type"
                    ));
                }
            }
            None
        }
        "yarn" => {
            let factor = req_num(obj, "factor")?;
            if factor < 1.0 {
                return format_err("config.json: rope_parameters.factor is below 1");
            }
            // transformers: `get("beta_fast") or 32`, so 0 and null take the default.
            let beta_or = |k: &str, default: f64| -> Result<f64> {
                match opt_num(obj, k)? {
                    None | Some(0.0) => Ok(default),
                    Some(b) if b > 0.0 => Ok(b),
                    Some(_) => format_err(format!("config.json: rope_parameters.{k} is negative")),
                }
            };
            let get_mscale = |m: f64| {
                if factor <= 1.0 {
                    1.0
                } else {
                    0.1 * m * factor.ln() + 1.0
                }
            };
            let attention_factor = match opt_num(obj, "attention_factor")? {
                Some(a) if a > 0.0 => a,
                Some(_) => {
                    return format_err(
                        "config.json: rope_parameters.attention_factor is not positive",
                    )
                }
                None => match (opt_num(obj, "mscale")?, opt_num(obj, "mscale_all_dim")?) {
                    (Some(m), Some(a)) if m != 0.0 && a != 0.0 => get_mscale(m) / get_mscale(a),
                    _ => get_mscale(1.0),
                },
            };
            // cos and sin are multiplied by it in f32. Derived from finite numbers it can still be
            // infinite, NaN or negative (a zero or negative get_mscale); finite and positive in
            // f64, it can be infinite in f32 (NaN from position 0) or round to 0 or a subnormal
            // (q and k erased). The value as it is used must be a positive normal f32.
            let used = attention_factor as f32;
            if !(attention_factor > 0.0 && used.is_normal()) {
                return format_err(
                    "config.json: rope_parameters: the attention factor is not a positive normal f32",
                );
            }
            Some(Yarn {
                factor,
                original_max_position_embeddings: original,
                beta_fast: beta_or("beta_fast", 32.0)?,
                beta_slow: beta_or("beta_slow", 1.0)?,
                attention_factor,
            })
        }
        other => {
            return format_err(format!(
                "config.json: rope type {other:?} is not implemented"
            ))
        }
    };
    Ok((
        theta,
        Ministral3Rope {
            yarn,
            llama_4_scaling_beta: beta,
            original_max_position_embeddings: original,
        },
    ))
}

/// The value of `key` in the text config, else in the wrapper; refused when both are set and
/// differ.
fn text_or_top<'a>(text: &'a Value, top: &'a Value, key: &str) -> Result<Option<&'a Value>> {
    let pick = |v: &'a Value| v.get(key).filter(|x| !x.is_null());
    match (pick(text), pick(top)) {
        (Some(a), Some(b)) if a != b => format_err(format!(
            "config.json: {key} differs between text_config and the wrapper"
        )),
        (a, b) => Ok(a.or(b)),
    }
}

impl Ministral3Config {
    pub fn from_json(text: &str) -> Result<Self> {
        let top = parse(text)?;
        let (t, prefix) = match top.get("model_type").and_then(Value::as_str) {
            Some("ministral3") => (&top, ""),
            Some("mistral3") => {
                let t = get(&top, "text_config")?;
                if t.get("model_type").and_then(Value::as_str) != Some("ministral3") {
                    return format_err("config.json: text_config.model_type is not ministral3");
                }
                (t, "language_model.")
            }
            _ => return format_err("config.json: model_type is not mistral3 nor ministral3"),
        };
        for at in [&top, t] {
            if at.get("quantization_config").is_some_and(|q| !q.is_null()) {
                return format_err(
                    "config.json: quantization_config is set, only bfloat16 is served",
                );
            }
        }
        // The dtype of the text config, of the wrapper, under either name: every one written
        // must be bfloat16, and one must be.
        let dtypes: Vec<&Value> = [t, &top]
            .into_iter()
            .flat_map(|v| [v.get("dtype"), v.get("torch_dtype")])
            .flatten()
            .filter(|d| !d.is_null())
            .collect();
        if dtypes.is_empty() || dtypes.iter().any(|d| d.as_str() != Some("bfloat16")) {
            return format_err(format!(
                "config.json: dtype {dtypes:?}, only bfloat16 is served"
            ));
        }
        if get(t, "hidden_act")?.as_str() != Some("silu") {
            return format_err("config.json: hidden_act is not silu");
        }
        for key in [
            "attention_bias",
            "use_sliding_window",
            "sliding_window",
            "rope_scaling",
            "rope_theta",
        ] {
            if !off(t, key) {
                return format_err(format!("config.json: {key} is set, not implemented"));
            }
        }
        let tie = match text_or_top(t, &top, "tie_word_embeddings")? {
            Some(Value::Bool(b)) => *b,
            None => false,
            _ => return format_err("config.json: tie_word_embeddings is not a boolean"),
        };
        let (theta, rope) = ministral3_rope(t)?;
        let base = Qwen3Config {
            hidden_size: usize_of(t, "hidden_size")?,
            intermediate_size: usize_of(t, "intermediate_size")?,
            num_hidden_layers: usize_of(t, "num_hidden_layers")?,
            num_attention_heads: usize_of(t, "num_attention_heads")?,
            num_key_value_heads: usize_of(t, "num_key_value_heads")?,
            head_dim: usize_of(t, "head_dim")?,
            vocab_size: usize_of(t, "vocab_size")?,
            max_position_embeddings: usize_of(t, "max_position_embeddings")?,
            rms_norm_eps: f64_of(t, "rms_norm_eps")?,
            rope_theta: theta,
            tie_word_embeddings: tie,
        }
        .checked()?;
        Ok(Ministral3Config { base, rope, prefix })
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }
}

/// First components of the vision tower's tensor names in Mistral Large 3's native checkpoints;
/// allowed beside the text tensors when params.json has a `vision_encoder`, and not read.
pub const ML3_VISION_PREFIXES: [&str; 4] = [
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
];

/// The two published quantizations of Mistral Large 3 (compressed-tensors 0.12, format
/// `nvfp4-pack-quantized` or `float-quantized` with 128 x 128 blocks).
///
/// Both schemes quantize the activations of the quantized linears too (`input_activations`:
/// NVFP4 groups of 16 scaled by `input_global_scale`, block FP8 dynamic groups of 128). The reader
/// requires that part as published, but the activation quantization is not applied: weights are
/// dequantized and activations kept wider (W4A16 or W8A16, the precision aimed at), where vLLM
/// quantizes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ml3Quant {
    /// Every feed-forward linear (dense layers, routed and shared experts) in NVFP4: E2M1 pairs
    /// packed in U8, an E4M3 scale per 16 values, an F32 global scale; the rest in BF16. Each
    /// also holds its input's global scale, F32 on a routed expert and BF16 on the dense
    /// feed-forward and on the shared expert, as the published shards store them.
    Nvfp4,
    /// wq_b, wkv_b, wo and every feed-forward linear in E4M3 with a BF16 scale per 128 x 128
    /// block; the rest in BF16.
    Fp8Block,
}

/// Mistral AI's Mistral Large 3 in its native format (`params.json`, `consolidated-*.safetensors`):
/// MLA with a q LoRA, `first_k_dense_replace` dense layers, then MoE layers with a softmax router
/// and one shared expert. Read strictly, as vLLM reads it: an unknown key, a value off what is
/// implemented, or a quantization other than the two published ones is refused (their activation
/// quantization is required and not applied, see `Ml3Quant`).
#[derive(Debug, Clone, PartialEq)]
pub struct MistralLarge3Config {
    pub dim: usize,
    pub n_layers: usize,
    /// Layers in the checkpoint: `n_layers` unless `truncated`.
    pub checkpoint_layers: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub norm_eps: f64,
    pub rope_theta: f64,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub expert_hidden_dim: usize,
    pub first_k_dense_replace: usize,
    /// `yarn.beta` is beta_fast, `yarn.alpha` beta_slow; `apply_scale` false is an attention
    /// factor of 1 on cos and sin, and no mscale on the softmax.
    pub yarn: Yarn,
    pub llama_4_scaling_beta: f64,
    pub llama_4_original_max_position_embeddings: usize,
    /// params.json has a `vision_encoder`: the vision tower's tensors are allowed, not read.
    pub vision: bool,
    pub quant: Ml3Quant,
}

const ML3_KEYS: [&str; 21] = [
    "dim",
    "head_dim",
    "hidden_dim",
    "kv_lora_rank",
    "llama_4_scaling",
    "max_position_embeddings",
    "moe",
    "n_heads",
    "n_kv_heads",
    "n_layers",
    "norm_eps",
    "q_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "quantization_config",
    "rope_theta",
    "tied_embeddings",
    "v_head_dim",
    "vision_encoder",
    "vocab_size",
    "yarn",
];
const ML3_MOE_KEYS: [&str; 11] = [
    "expert_hidden_dim",
    "expert_model_parallel",
    "expert_parallel",
    "first_k_dense_replace",
    "num_expert_groups",
    "num_expert_groups_per_tok",
    "num_experts",
    "num_experts_per_tok",
    "num_shared_experts",
    "route_every_n",
    "routed_scale",
];
const ML3_YARN_KEYS: [&str; 5] = [
    "alpha",
    "apply_scale",
    "beta",
    "factor",
    "original_max_position_embeddings",
];
const ML3_LLAMA4_KEYS: [&str; 2] = ["beta", "original_max_position_embeddings"];

/// The first key that occurs twice in one object of `text` (valid JSON), or that is written
/// with an escape: serde_json keeps the last of two equal keys silently.
fn ml3_odd_key(text: &str) -> Option<String> {
    let b = text.as_bytes();
    // One frame per open object (its keys, and whether a key comes next) or array (None).
    let mut stack: Vec<Option<(HashSet<String>, bool)>> = Vec::new();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'{' => stack.push(Some((HashSet::new(), true))),
            b'[' => stack.push(None),
            b'}' | b']' => {
                stack.pop();
            }
            b',' => {
                if let Some(Some((_, next))) = stack.last_mut() {
                    *next = true;
                }
            }
            b'"' => {
                let start = i + 1;
                let mut escaped = false;
                i += 1;
                while i < b.len() && b[i] != b'"' {
                    if b[i] == b'\\' {
                        escaped = true;
                        i += 1;
                    }
                    i += 1;
                }
                let s = text.get(start..i.min(b.len())).unwrap_or_default();
                if let Some(Some((keys, next))) = stack.last_mut() {
                    if *next {
                        if escaped || !keys.insert(s.to_owned()) {
                            return Some(s.to_owned());
                        }
                        *next = false;
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn ml3_object<'a>(
    v: &'a Value,
    key: &str,
    allowed: &[&str],
) -> Result<&'a serde_json::Map<String, Value>> {
    let Some(obj) = v.get(key).and_then(Value::as_object) else {
        return format_err(format!("params.json: {key} is not an object"));
    };
    if let Some(k) = obj.keys().find(|k| !allowed.contains(&k.as_str())) {
        return format_err(format!("params.json: {key}.{k} is not implemented"));
    }
    if let Some(k) = allowed.iter().find(|k| !obj.contains_key(**k)) {
        return format_err(format!("params.json: {key}.{k} is missing"));
    }
    Ok(obj)
}

/// A whole number from `min` to 2^32 - 1, written as an integer.
fn ml3_int(obj: &serde_json::Map<String, Value>, key: &str, min: u64) -> Result<usize> {
    match obj.get(key).and_then(Value::as_u64) {
        Some(n) if n >= min && n <= u32::MAX as u64 => Ok(n as usize),
        _ => format_err(format!(
            "params.json: {key} is not an integer from {min} to {}",
            u32::MAX
        )),
    }
}

fn ml3_num(obj: &serde_json::Map<String, Value>, key: &str) -> Result<f64> {
    match obj.get(key).and_then(Value::as_f64) {
        Some(x) if x.is_finite() => Ok(x),
        _ => format_err(format!("params.json: {key} is not a number")),
    }
}

fn ml3_exact(obj: &serde_json::Map<String, Value>, key: &str, want: u64) -> Result<()> {
    if obj.get(key).and_then(Value::as_u64) != Some(want) {
        return format_err(format!("params.json: {key} is not {want}, not implemented"));
    }
    Ok(())
}

/// The quantization_config of each published repository, `version` apart (it is checked to be
/// a string): compressed-tensors 0.12.3.dev29 wrote it so for both, 2025-11-19.
fn ml3_quant(v: &Value) -> Result<Ml3Quant> {
    let Some(q) = v.get("quantization_config").and_then(Value::as_object) else {
        return format_err("params.json: quantization_config is not an object");
    };
    if !q.get("version").is_some_and(Value::is_string) {
        return format_err("params.json: quantization_config.version is not a string");
    }
    let mut q = q.clone();
    q.remove("version");
    let q = Value::Object(q);
    let common = |format: &str, group: &str, scheme: Value, ignore: Value| {
        serde_json::json!({
            "config_groups": { group: scheme },
            "format": format,
            "global_compression_ratio": null,
            "ignore": ignore,
            "kv_cache_scheme": null,
            "quant_method": "compressed-tensors",
            "quantization_status": "compressed",
            "sparsity_config": {},
            "transform_config": {},
        })
    };
    let nvfp4 = common(
        "nvfp4-pack-quantized",
        "NVFP4",
        serde_json::json!({
            "format": "nvfp4-pack-quantized",
            "input_activations": {
                "actorder": null, "block_structure": null, "dynamic": "local", "group_size": 16,
                "num_bits": 4, "observer": "static_minmax", "observer_kwargs": {},
                "strategy": "tensor_group", "symmetric": true, "type": "float"
            },
            "output_activations": null,
            "targets": ["Linear"],
            "weights": {
                "actorder": null, "block_structure": null, "dynamic": false, "group_size": 16,
                "num_bits": 4, "observer": "static_minmax", "observer_kwargs": {},
                "strategy": "tensor_group", "symmetric": true, "type": "float"
            }
        }),
        serde_json::json!([
            "model.embed_tokens",
            "re:patch_merger.*",
            "re:vision_encoder.*",
            "re:vision_language_adapter.*",
            "re:.*attn.*",
            "re:.*gate$",
            "lm_head"
        ]),
    );
    let fp8 = common(
        "float-quantized",
        "FP8_BLOCK",
        serde_json::json!({
            "format": "float-quantized",
            "input_activations": {
                "actorder": null, "block_structure": null, "dynamic": true, "group_size": 128,
                "num_bits": 8, "observer": null, "observer_kwargs": {}, "strategy": "group",
                "symmetric": true, "type": "float"
            },
            "output_activations": null,
            "targets": ["Linear"],
            "weights": {
                "actorder": null, "block_structure": [128, 128], "dynamic": false,
                "group_size": null, "num_bits": 8, "observer": "static_minmax",
                "observer_kwargs": {}, "strategy": "block", "symmetric": true, "type": "float"
            }
        }),
        serde_json::json!([
            "model.embed_tokens",
            "re:patch_merger.*",
            "re:vision_encoder.*",
            "re:vision_language_adapter.*",
            "re:.*kv_a_proj_with_mqa$",
            "re:.*q_a_proj$",
            "re:.*gate$",
            "lm_head"
        ]),
    );
    if q == nvfp4 {
        Ok(Ml3Quant::Nvfp4)
    } else if q == fp8 {
        Ok(Ml3Quant::Fp8Block)
    } else {
        format_err("params.json: quantization_config is neither the published NVFP4 nor the block FP8 scheme")
    }
}

/// NVFP4 groups of 16 values per scale along the input dimension.
const ML3_NVFP4_GROUP: usize = 16;
/// Ceilings on what a params.json may ask of the tensor list, which grows with their product:
/// the published model has 61 layers, 128 experts and 90430 text tensors (NVFP4).
const ML3_MAX_LAYERS: usize = 1024;
const ML3_MAX_EXPERTS: usize = 4096;
const ML3_MAX_TENSORS: u64 = 1 << 20;
/// Block FP8 scales cover 128 x 128 weights; compressed-tensors requires whole blocks.
const ML3_FP8_BLOCK: usize = 128;

impl MistralLarge3Config {
    pub fn from_json(text: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(text)
            .map_err(|e| crate::Error::Format(format!("params.json: {e}")))?;
        if let Some(k) = ml3_odd_key(text) {
            return format_err(format!(
                "params.json: key {k:?} repeated or escaped in one object"
            ));
        }
        let Some(top) = v.as_object() else {
            return format_err("params.json: not an object");
        };
        if let Some(k) = top.keys().find(|k| !ML3_KEYS.contains(&k.as_str())) {
            return format_err(format!("params.json: {k} is not implemented"));
        }
        if let Some(k) = ML3_KEYS
            .iter()
            .find(|k| **k != "vision_encoder" && !top.contains_key(**k))
        {
            return format_err(format!("params.json: {k} is missing"));
        }
        let vision = match top.get("vision_encoder") {
            None => false,
            Some(Value::Object(_)) => true,
            Some(_) => return format_err("params.json: vision_encoder is not an object"),
        };
        if top.get("tied_embeddings") != Some(&Value::Bool(false)) {
            return format_err("params.json: tied_embeddings is not false, not implemented");
        }
        let moe = ml3_object(&v, "moe", &ML3_MOE_KEYS)?;
        let yarn = ml3_object(&v, "yarn", &ML3_YARN_KEYS)?;
        let l4 = ml3_object(&v, "llama_4_scaling", &ML3_LLAMA4_KEYS)?;
        for key in [
            "num_shared_experts",
            "num_expert_groups",
            "num_expert_groups_per_tok",
            "route_every_n",
            "expert_parallel",
            "expert_model_parallel",
        ] {
            ml3_exact(moe, key, 1)?;
        }
        if moe.get("routed_scale").and_then(Value::as_f64) != Some(1.0) {
            return format_err("params.json: moe.routed_scale is not 1, not implemented");
        }
        if yarn.get("apply_scale") != Some(&Value::Bool(false)) {
            return format_err("params.json: yarn.apply_scale is not false, not implemented");
        }
        let (factor, beta_fast, beta_slow) = (
            ml3_num(yarn, "factor")?,
            ml3_num(yarn, "beta")?,
            ml3_num(yarn, "alpha")?,
        );
        if !(factor >= 1.0 && beta_slow > 0.0 && beta_fast > beta_slow) {
            return format_err("params.json: yarn needs factor >= 1 and beta > alpha > 0");
        }
        let l4_beta = ml3_num(l4, "beta")?;
        if l4_beta < 0.0 {
            return format_err("params.json: llama_4_scaling.beta is negative");
        }
        let orig = ml3_int(yarn, "original_max_position_embeddings", 1)?;
        let l4_orig = ml3_int(l4, "original_max_position_embeddings", 1)?;
        if orig != l4_orig {
            return format_err(
                "params.json: yarn and llama_4_scaling differ in original_max_position_embeddings",
            );
        }
        let pos = |key: &str| ml3_int(top, key, 1);
        let num = |key: &str| match top.get(key).and_then(Value::as_f64) {
            Some(x) if x.is_finite() && x > 0.0 => Ok(x),
            _ => format_err(format!("params.json: {key} is not a positive number")),
        };
        let c = MistralLarge3Config {
            dim: pos("dim")?,
            n_layers: pos("n_layers")?,
            checkpoint_layers: pos("n_layers")?,
            hidden_dim: pos("hidden_dim")?,
            n_heads: pos("n_heads")?,
            q_lora_rank: pos("q_lora_rank")?,
            kv_lora_rank: pos("kv_lora_rank")?,
            qk_nope_head_dim: pos("qk_nope_head_dim")?,
            qk_rope_head_dim: pos("qk_rope_head_dim")?,
            v_head_dim: pos("v_head_dim")?,
            vocab_size: pos("vocab_size")?,
            max_position_embeddings: pos("max_position_embeddings")?,
            norm_eps: num("norm_eps")?,
            rope_theta: match num("rope_theta") {
                Ok(theta) if theta > 1.0 => theta,
                // ln(theta) divides YaRN's correction range.
                _ => return format_err("params.json: rope_theta is not above 1"),
            },
            num_experts: ml3_int(moe, "num_experts", 1)?,
            num_experts_per_tok: ml3_int(moe, "num_experts_per_tok", 1)?,
            expert_hidden_dim: ml3_int(moe, "expert_hidden_dim", 1)?,
            first_k_dense_replace: ml3_int(moe, "first_k_dense_replace", 0)?,
            yarn: Yarn {
                factor,
                original_max_position_embeddings: orig,
                beta_fast,
                beta_slow,
                attention_factor: 1.0,
            },
            llama_4_scaling_beta: l4_beta,
            llama_4_original_max_position_embeddings: l4_orig,
            vision,
            quant: ml3_quant(&v)?,
        };
        if c.n_layers > ML3_MAX_LAYERS {
            return format_err(format!(
                "params.json: n_layers {} is over {ML3_MAX_LAYERS}",
                c.n_layers
            ));
        }
        if c.num_experts > ML3_MAX_EXPERTS {
            return format_err(format!(
                "params.json: moe.num_experts {} is over {ML3_MAX_EXPERTS}",
                c.num_experts
            ));
        }
        if pos("n_kv_heads")? != c.n_heads {
            return format_err(
                "params.json: n_kv_heads differs from n_heads, MLA has one per head",
            );
        }
        if pos("head_dim")? != c.qk_nope_head_dim + c.qk_rope_head_dim {
            return format_err("params.json: head_dim is not qk_nope_head_dim + qk_rope_head_dim");
        }
        if !c.qk_rope_head_dim.is_multiple_of(2) {
            return format_err("params.json: qk_rope_head_dim is odd, RoPE needs pairs");
        }
        if c.num_experts_per_tok > c.num_experts {
            return format_err("params.json: moe.num_experts_per_tok exceeds moe.num_experts");
        }
        if c.first_k_dense_replace >= c.n_layers {
            return format_err("params.json: moe.first_k_dense_replace leaves no MoE layer");
        }
        c.check_quant_dims()?;
        // The count and the bytes of the tensor list, before anything lists it.
        match c.sizes_checked() {
            None => return format_err("params.json: a size derived from it overflows"),
            Some((n, _)) if n > ML3_MAX_TENSORS => {
                return format_err(format!(
                    "params.json: {n} tensors, over the {ML3_MAX_TENSORS} this reader lists"
                ))
            }
            Some(_) => {}
        }
        Ok(c)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }

    /// The quantized dimensions divide into whole NVFP4 groups or whole FP8 blocks.
    fn check_quant_dims(&self) -> Result<()> {
        let c = self;
        let ffn_in = [c.dim, c.hidden_dim, c.expert_hidden_dim];
        let (dims, unit): (Vec<usize>, usize) = match c.quant {
            Ml3Quant::Nvfp4 => (ffn_in.to_vec(), ML3_NVFP4_GROUP),
            Ml3Quant::Fp8Block => {
                let mut d = ffn_in.to_vec();
                d.extend([c.q_lora_rank, c.kv_lora_rank]);
                for per_head in [
                    c.qk_nope_head_dim + c.qk_rope_head_dim,
                    c.qk_nope_head_dim + c.v_head_dim,
                    c.v_head_dim,
                ] {
                    match c.n_heads.checked_mul(per_head) {
                        Some(n) => d.push(n),
                        None => return format_err("params.json: heads overflow"),
                    }
                }
                (d, ML3_FP8_BLOCK)
            }
        };
        if let Some(d) = dims.iter().find(|d| !d.is_multiple_of(unit)) {
            return format_err(format!(
                "params.json: dimension {d} of a quantized linear is not a multiple of {unit}"
            ));
        }
        Ok(())
    }

    /// The same model cut to its first `layers` layers (1..=checkpoint_layers): the checkpoint
    /// may still hold the others, which `check` then allows.
    pub fn truncated(&self, layers: usize) -> Result<Self> {
        if layers == 0 || layers > self.checkpoint_layers {
            return format_err(format!(
                "a cut to {layers} layers of a {}-layer checkpoint",
                self.checkpoint_layers
            ));
        }
        Ok(MistralLarge3Config {
            n_layers: layers,
            ..self.clone()
        })
    }

    pub fn is_moe_layer(&self, layer: usize) -> bool {
        layer >= self.first_k_dense_replace && layer < self.n_layers
    }

    /// (qk_nope_head_dim + qk_rope_head_dim)^-0.5, with no YaRN mscale. SUPPOSED: read in vLLM's
    /// source (apply_scale false skips the mscale^2 of its MLA), not compared with it yet; the
    /// attention_scale gate of refs/thresholds-ml3.json compares it on the real model.
    pub fn softmax_scale(&self) -> f64 {
        ((self.qk_nope_head_dim + self.qk_rope_head_dim) as f64).powf(-0.5)
    }

    /// Every text tensor of the native checkpoint, with its dtype and shape.
    pub fn expected(&self) -> Vec<(String, Dtype, Vec<usize>)> {
        self.expected_checked().expect(SIZES_FIT)
    }

    /// The number of tensors `expected` lists and the sum of their byte lengths, computed
    /// without listing them.
    pub fn expected_sizes(&self) -> (u64, u64) {
        self.sizes_checked().expect(SIZES_FIT)
    }

    /// `expected_sizes` in checked arithmetic: `None` when a shape, a tensor's bytes, the count
    /// or the sum does not fit in u64. Mirrors `expected_checked` tensor for tensor.
    fn sizes_checked(&self) -> Option<(u64, u64)> {
        let c = self;
        let n = |x: usize| u64::try_from(x).ok();
        let sum = |parts: &[Option<(u64, u64)>]| {
            parts.iter().try_fold((0u64, 0u64), |a, p| {
                let p = (*p)?;
                Some((a.0.checked_add(p.0)?, a.1.checked_add(p.1)?))
            })
        };
        let times = |a: (u64, u64), k: u64| Some((a.0.checked_mul(k)?, a.1.checked_mul(k)?));
        let bf16 = |len: usize| Some((1u64, n(len)?.checked_mul(2)?));
        // (tensors, bytes) of a linear [rows, cols]: BF16, or quantized (`Some`, with the bytes
        // of the input_global_scale NVFP4 gives it).
        let linear = |rows: usize, cols: usize, quantized: Option<u64>| {
            let (r, k) = (n(rows)?, n(cols)?);
            let Some(input_scale) = quantized else {
                return Some((1u64, r.checked_mul(k)?.checked_mul(2)?));
            };
            match c.quant {
                Ml3Quant::Nvfp4 => {
                    let packed = r.checked_mul(k / 2)?;
                    let scale = r.checked_mul(k / ML3_NVFP4_GROUP as u64)?;
                    // The weight's global scale, F32 [1], and the input's, [1].
                    Some((4, packed.checked_add(scale)?.checked_add(4 + input_scale)?))
                }
                Ml3Quant::Fp8Block => {
                    let b = ML3_FP8_BLOCK as u64;
                    let scale = (r / b).checked_mul(k / b)?.checked_mul(2)?;
                    Some((2, r.checked_mul(k)?.checked_add(scale)?))
                }
            }
        };
        // The attention is quantized in block FP8 only, which has no input_global_scale.
        let attn_q = (c.quant == Ml3Quant::Fp8Block).then_some(4);
        let (d, v) = (c.dim, c.vocab_size);
        let q_rows = c
            .n_heads
            .checked_mul(c.qk_nope_head_dim.checked_add(c.qk_rope_head_dim)?)?;
        let kv_rows = c
            .n_heads
            .checked_mul(c.qk_nope_head_dim.checked_add(c.v_head_dim)?)?;
        let o_cols = c.n_heads.checked_mul(c.v_head_dim)?;
        let kva_rows = c.kv_lora_rank.checked_add(c.qk_rope_head_dim)?;
        // input_global_scale: F32 (4 bytes) on a routed expert, BF16 (2) elsewhere.
        let mlp = |i: usize, s: u64| {
            sum(&[
                linear(i, d, Some(s)),
                linear(d, i, Some(s)),
                linear(i, d, Some(s)),
            ])
        };
        let top = sum(&[linear(v, d, None), bf16(d), linear(v, d, None)])?;
        let layer = sum(&[
            bf16(d),
            bf16(c.q_lora_rank),
            bf16(c.kv_lora_rank),
            bf16(d),
            linear(c.q_lora_rank, d, None),
            linear(q_rows, c.q_lora_rank, attn_q),
            linear(kva_rows, d, None),
            linear(kv_rows, c.kv_lora_rank, attn_q),
            linear(d, o_cols, attn_q),
        ])?;
        let moe_layers = c.n_layers.saturating_sub(c.first_k_dense_replace);
        let dense_layers = c.n_layers - moe_layers;
        let moe = sum(&[
            linear(c.num_experts, d, None),
            mlp(c.expert_hidden_dim, 2),
            times(mlp(c.expert_hidden_dim, 4)?, n(c.num_experts)?),
        ])?;
        sum(&[
            Some(top),
            times(layer, n(c.n_layers)?),
            times(mlp(c.hidden_dim, 2)?, n(dense_layers)?),
            times(moe, n(moe_layers)?),
        ])
    }

    fn expected_checked(&self) -> Option<Vec<(String, Dtype, Vec<usize>)>> {
        let c = self;
        // Nothing is listed before its count and its bytes are known to fit.
        if c.sizes_checked()?.0 > ML3_MAX_TENSORS {
            return None;
        }
        let mut out: Vec<(String, Dtype, Vec<usize>)> = Vec::new();
        let mul = |a: usize, b: usize| a.checked_mul(b);
        let bf16 = |out: &mut Vec<_>, name: String, shape: Vec<usize>| {
            out.push((name, Dtype::BF16, shape));
        };
        // A linear [rows, cols]: BF16, or quantized as the variant stores it (`Some`, with the
        // dtype NVFP4 gives its input_global_scale).
        let linear = |out: &mut Vec<(String, Dtype, Vec<usize>)>,
                      pre: String,
                      rows: usize,
                      cols: usize,
                      quantized: Option<Dtype>| {
            let Some(input_scale) = quantized else {
                out.push((format!("{pre}.weight"), Dtype::BF16, vec![rows, cols]));
                return;
            };
            match c.quant {
                Ml3Quant::Nvfp4 => {
                    out.push((
                        format!("{pre}.weight_packed"),
                        Dtype::U8,
                        vec![rows, cols / 2],
                    ));
                    out.push((
                        format!("{pre}.weight_scale"),
                        Dtype::F8_E4M3,
                        vec![rows, cols / ML3_NVFP4_GROUP],
                    ));
                    out.push((format!("{pre}.weight_global_scale"), Dtype::F32, vec![1]));
                    out.push((format!("{pre}.input_global_scale"), input_scale, vec![1]));
                }
                Ml3Quant::Fp8Block => {
                    out.push((format!("{pre}.weight"), Dtype::F8_E4M3, vec![rows, cols]));
                    out.push((
                        format!("{pre}.weight_scale"),
                        Dtype::BF16,
                        vec![rows / ML3_FP8_BLOCK, cols / ML3_FP8_BLOCK],
                    ));
                }
            }
        };
        // The attention is quantized in block FP8 only, which has no input_global_scale.
        let attn_q = (c.quant == Ml3Quant::Fp8Block).then_some(Dtype::F32);
        let (d, v) = (c.dim, c.vocab_size);
        bf16(&mut out, "tok_embeddings.weight".into(), vec![v, d]);
        bf16(&mut out, "norm.weight".into(), vec![d]);
        bf16(&mut out, "output.weight".into(), vec![v, d]);
        let q_rows = mul(c.n_heads, c.qk_nope_head_dim + c.qk_rope_head_dim)?;
        let kv_rows = mul(c.n_heads, c.qk_nope_head_dim + c.v_head_dim)?;
        let o_cols = mul(c.n_heads, c.v_head_dim)?;
        let kva_rows = c.kv_lora_rank.checked_add(c.qk_rope_head_dim)?;
        for l in 0..c.n_layers {
            let a = format!("layers.{l}.attention");
            bf16(
                &mut out,
                format!("layers.{l}.attention_norm.weight"),
                vec![d],
            );
            bf16(
                &mut out,
                format!("{a}.q_a_norm.weight"),
                vec![c.q_lora_rank],
            );
            bf16(
                &mut out,
                format!("{a}.kv_a_norm.weight"),
                vec![c.kv_lora_rank],
            );
            bf16(&mut out, format!("layers.{l}.ffn_norm.weight"), vec![d]);
            linear(&mut out, format!("{a}.wq_a"), c.q_lora_rank, d, None);
            linear(&mut out, format!("{a}.wq_b"), q_rows, c.q_lora_rank, attn_q);
            linear(&mut out, format!("{a}.wkv_a_with_mqa"), kva_rows, d, None);
            linear(
                &mut out,
                format!("{a}.wkv_b"),
                kv_rows,
                c.kv_lora_rank,
                attn_q,
            );
            linear(&mut out, format!("{a}.wo"), d, o_cols, attn_q);
            let mlp = |out: &mut Vec<_>, pre: String, i: usize, input_scale: Dtype| {
                linear(out, format!("{pre}.w1"), i, d, Some(input_scale));
                linear(out, format!("{pre}.w2"), d, i, Some(input_scale));
                linear(out, format!("{pre}.w3"), i, d, Some(input_scale));
            };
            if c.is_moe_layer(l) {
                linear(&mut out, format!("layers.{l}.gate"), c.num_experts, d, None);
                mlp(
                    &mut out,
                    format!("layers.{l}.shared_experts"),
                    c.expert_hidden_dim,
                    Dtype::BF16,
                );
                for e in 0..c.num_experts {
                    mlp(
                        &mut out,
                        format!("layers.{l}.experts.{e}"),
                        c.expert_hidden_dim,
                        Dtype::F32,
                    );
                }
            } else {
                mlp(
                    &mut out,
                    format!("layers.{l}.feed_forward"),
                    c.hidden_dim,
                    Dtype::BF16,
                );
            }
        }
        // Every tensor's byte length, and their sum, fit in u64.
        out.iter().try_fold(0u64, |total, (_, dtype, shape)| {
            let n = shape
                .iter()
                .try_fold(dtype.bitsize() as u64 / 8, |a, &s| a.checked_mul(s as u64))?;
            total.checked_add(n)
        })?;
        Some(out)
    }

    /// A layer index past `n_layers` that the checkpoint holds (a truncated config).
    fn dropped_layer(&self, name: &str) -> bool {
        name.strip_prefix("layers.")
            .and_then(|r| r.split('.').next())
            .and_then(|n| n.parse::<usize>().ok())
            .is_some_and(|l| l >= self.n_layers && l < self.checkpoint_layers)
    }

    /// The names the whole checkpoint has under the layers a truncated config drops.
    fn dropped_names(&self) -> Option<HashSet<String>> {
        if self.checkpoint_layers <= self.n_layers {
            return Some(HashSet::new());
        }
        let whole = MistralLarge3Config {
            n_layers: self.checkpoint_layers,
            ..self.clone()
        };
        let names = whole.expected_checked()?.into_iter().map(|(n, _, _)| n);
        Some(names.filter(|n| self.dropped_layer(n)).collect())
    }

    /// The text tensors of `src` are exactly `expected`, with their dtype, shape and byte length;
    /// the vision tower's tensors are allowed when params.json has a `vision_encoder`, and so are,
    /// by name, the tensors of the layers a truncated config drops.
    pub fn check(&self, src: &impl TensorSource) -> Result<()> {
        let want = self
            .expected_checked()
            .ok_or_else(|| crate::Error::Format("params.json: a derived size overflows".into()))?;
        let names: HashSet<&str> = want.iter().map(|(n, _, _)| n.as_str()).collect();
        let dropped = self
            .dropped_names()
            .ok_or_else(|| crate::Error::Format("params.json: a derived size overflows".into()))?;
        for name in src.names() {
            let vision = self.vision && ML3_VISION_PREFIXES.iter().any(|p| name.starts_with(p));
            if !names.contains(name.as_str()) && !vision && !dropped.contains(name.as_str()) {
                return format_err(format!("{name}: unexpected tensor"));
            }
        }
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
            let bytes = shape
                .iter()
                .fold(dtype.bitsize() as u64 / 8, |a, &d| a * d as u64);
            if t.data.len() as u64 != bytes {
                return format_err(format!(
                    "{name}: {} bytes, {bytes} for its shape {shape:?}",
                    t.data.len()
                ));
            }
        }
        Ok(())
    }
}
