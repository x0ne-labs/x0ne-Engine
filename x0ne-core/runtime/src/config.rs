//! Qwen3 dense, Qwen3-MoE and Ministral 3 `config.json`, read strictly: anything this engine
//! does not implement is refused. `read_model` reads the three families for `Engine`;
//! `read_any` reads the two Qwen3 families only, for what does not take Ministral 3 (the blind
//! batch, the roofline tool).

use crate::error::{format_err, Result};
use serde_json::Value;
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

fn get<'a>(v: &'a Value, key: &str) -> Result<&'a Value> {
    v.get(key)
        .ok_or_else(|| crate::Error::Format(format!("config.json: missing {key}")))
}

fn usize_of(v: &Value, key: &str) -> Result<usize> {
    let n = get(v, key)?.as_u64().filter(|&n| n > 0);
    match n.and_then(|n| usize::try_from(n).ok()) {
        Some(n) => Ok(n),
        None => format_err(format!("config.json: {key} is not a positive integer")),
    }
}

fn f64_of(v: &Value, key: &str) -> Result<f64> {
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

fn parse(text: &str) -> Result<Value> {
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
