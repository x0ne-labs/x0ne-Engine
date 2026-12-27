//! x0ne Core as a backend: `--backend core`. Core computes, Engine decides:
//! Core prefills and returns the logits of each position (`Engine::session`),
//! and the token, EOS, stop sequences, budget, stream and cancellation are
//! Engine's ([`crate::stepped`]), the same code for every backend that hands
//! out logits. Greedy requests let Core pick each token on the GPU
//! ([`crate::stepped::DevicePick::Greedy`]): the host reads 4 bytes per token
//! instead of a row of logits, and gets the same token.
//!
//! Qwen3 dense, Qwen3-MoE and Ministral 3 (its text model) configs are taken,
//! bf16, `head_dim` 128, and gpt-oss's, its experts in MXFP4, served one
//! answer at a time in harmony ([`gpt_oss`](crate::core_backend::gpt_oss)), on
//! GPU 0 only; anything else is refused at load. The context is the model's
//! `max_position_embeddings`, for Ministral 3 no more than the positions
//! before its query scale, and for gpt-oss no more than
//! [`GPT_OSS_CONTEXT`](crate::core_backend::GPT_OSS_CONTEXT)
//! ([`core_context`](crate::core_backend::core_context)); a model whose arena
//! does not fit the GPU is refused at load. A chat is prompted with its
//! family's template and the messages it holds, nothing added
//! ([`core_chat_prompt`](crate::core_backend::core_chat_prompt)); what
//! Ministral 3's template refuses is refused, a 400
//! ([`core_try_chat_prompt`](crate::core_backend::core_try_chat_prompt)), and
//! Ministral 3 and gpt-oss are each served with the release's tokenizer.json
//! alone ([`core_tokenizer_check`](crate::core_backend::core_tokenizer_check)). Core's
//! crates are `x0ne-core/` (its `PROVENANCE.md`), linked with the `cuda`
//! feature only: their kernels are
//! compiled by nvcc. What reads a config or a device name, renders a chat or
//! names a family's end tokens is compiled in every build.

use serde_json::Value;

use crate::arch::Architecture;
use crate::model_spec::ModelSpec;
use crate::prompt::Prompt;
use crate::server::ChatMessage;

pub mod gpt_oss;
pub use gpt_oss::{GPT_OSS_CONTEXT, GPT_OSS_PREFILL_CHUNK, GPT_OSS_TOKENIZER_SHA256};

/// The fingerprint `x0ne-core/PROVENANCE.md` gives the copy of Core's files.
pub const CORE_COPY_SHA256: &str =
    "cdfdb656feab3c630c7818807837aef4bdf01e0f8c941802728c140733aefdf4";

/// `config.json` for Core's strict reader, read first by Engine's parser. A
/// Qwen3 dense or Qwen3-MoE config: `rope_theta` nested under
/// `rope_parameters` (recent `transformers`) is lifted to the top, any other
/// RoPE type is refused. A Ministral 3 config, alone or in its `mistral3`
/// envelope: the text as written, since Core's reader takes its
/// `rope_parameters` (YaRN, the query scale) where the release puts them. A
/// gpt-oss config: the text as written too, which x0ne Core's gpt-oss reader
/// takes as published (`GptOssConfig::from_json`). Nothing else is changed:
/// which variants of a family are served is Core's reader's to say. Any other
/// family is refused.
pub fn core_config(config_json: &[u8]) -> anyhow::Result<String> {
    let spec = ModelSpec::parse(config_json)?;
    match spec.arch {
        Architecture::Qwen3 | Architecture::Qwen3Moe => {}
        Architecture::Ministral3 | Architecture::GptOss => {
            return String::from_utf8(config_json.to_vec())
                .map_err(|_| anyhow::anyhow!("config.json: not UTF-8"));
        }
        _ => anyhow::bail!(
            "--backend core serves Qwen3 dense, Qwen3-MoE, Ministral 3 and gpt-oss only, not {}",
            spec.arch.name()
        ),
    }
    let mut v: Value =
        serde_json::from_slice(config_json).map_err(|e| anyhow::anyhow!("config.json: {e}"))?;
    let obj = v
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("config.json: not an object"))?;
    if let Some(p) = obj.get("rope_parameters").cloned() {
        match p.get("rope_type").and_then(Value::as_str) {
            None | Some("default") => {}
            Some(t) => {
                anyhow::bail!("config.json: RoPE type {t:?}, Core implements the default only")
            }
        }
        if !obj.contains_key("rope_theta") {
            if let Some(theta) = p.get("rope_theta") {
                obj.insert("rope_theta".into(), theta.clone());
            }
        }
    }
    Ok(serde_json::to_string(&v)?)
}

/// The tokens of the context Core serves a model with: its
/// `max_position_embeddings`; for Ministral 3 no more than its
/// `original_max_position_embeddings` (16 384 for Ministral-3-14B, whose own
/// bound is 262 144), past which the family multiplies q by a scale that
/// grows with the position (Llama 4's): x0ne Core checks it on its kernel,
/// and its reference of the whole model covers the first 1,024 positions
/// past that bound alone (`docs/models.md`), so no answer is computed there;
/// for gpt-oss no more than [`GPT_OSS_CONTEXT`]. A prompt of that many tokens
/// or more is a 413, as past any model's context.
pub fn core_context(spec: &ModelSpec) -> usize {
    let whole = spec.decoder.max_position_embeddings;
    match (spec.arch, &spec.decoder.query_scale) {
        (Architecture::Ministral3, Some(scale)) => {
            whole.min(scale.original_max_position_embeddings)
        }
        (Architecture::GptOss, _) => whole.min(GPT_OSS_CONTEXT),
        _ => whole,
    }
}

/// The prompt of a chat served on Core: the family's template and the
/// messages the chat holds. Ministral 3's release template would open a chat
/// that has no system message with its own, which carries the day's date:
/// none is added here, whatever the release, so a prompt follows from the
/// request alone; a caller's system message is written as the template
/// writes one. A message is text in it, never a control token
/// ([`crate::prompt`]).
pub fn core_chat_prompt(arch: Architecture, messages: &[ChatMessage]) -> Prompt {
    arch.chat_prompt_with(messages, None)
}

/// [`core_chat_prompt`], or a [`crate::backend::ChatRefused`] that says why
/// the family's own template refuses the messages (Ministral 3's refuses an
/// empty assistant turn, a single message that is not the user's or a
/// system's, and some orders of roles: [`crate::arch::ministral3_refusal`]).
/// The server answers it 400, before the model runs.
pub fn core_try_chat_prompt(
    arch: Architecture,
    messages: &[ChatMessage],
) -> anyhow::Result<Prompt> {
    arch.try_chat_prompt_with(messages, None)
        .map_err(|why| crate::backend::ChatRefused(why).into())
}

/// SHA-256 of the one tokenizer.json x0ne Core serves Ministral 3 with: the
/// catalog's, of `ministral3:14b` (revision e4cc0348).
pub const MINISTRAL3_TOKENIZER_SHA256: &str =
    "d5f6046775b112f0e2d456ee9dba450684ab964fe5c4e231599bdc6773028135";

/// Refuses, for Ministral 3, any tokenizer.json but the release's, by its
/// SHA-256, before it is parsed. That a message cannot type a marker of the
/// template is a property of the tokenizer, not of the markers being declared
/// special: a byte-level BPE that reads a whole word from its vocabulary reads
/// a typed `[/INST]` as the control token
/// (`generation_prop_tests::a_tokenizer_that_reads_a_whole_word_from_its_vocabulary_is_not_refused_at_load_today`).
/// The release's file cuts every marker typed in a message
/// (`tests/control_tokens.rs`), so it alone is taken. gpt-oss is held the same
/// way to its release's file, [`GPT_OSS_TOKENIZER_SHA256`], the one whose
/// markers a message types as text (`tests/harmony_tokens.rs`). The Qwen3
/// families keep the check of their markers
/// ([`crate::prompt::require_control_markers`]), as both these do.
pub fn core_tokenizer_check(arch: Architecture, tokenizer_json: &[u8]) -> anyhow::Result<()> {
    let (family, pinned) = match arch {
        Architecture::Ministral3 => ("Ministral 3", MINISTRAL3_TOKENIZER_SHA256),
        Architecture::GptOss => ("gpt-oss", GPT_OSS_TOKENIZER_SHA256),
        _ => return Ok(()),
    };
    use sha2::{Digest, Sha256};
    let got: String = Sha256::digest(tokenizer_json)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if got != pinned {
        anyhow::bail!(
            "tokenizer.json: SHA-256 {got}; x0ne Core serves {family} with the release's \
             tokenizer.json alone ({pinned}), whose markers no message can type"
        );
    }
    Ok(())
}

/// The names of the tokens that end an answer of `arch` on Core: Ministral
/// 3's `</s>`, harmony's three for gpt-oss ([`crate::harmony::EOS_NAMES`],
/// its `generation_config.json`'s), ChatML's two for the Qwen3 families.
pub fn core_eos_names(arch: Architecture) -> &'static [&'static str] {
    match arch {
        Architecture::Ministral3 => &["</s>"],
        Architecture::GptOss => &crate::harmony::EOS_NAMES,
        _ => &["<|im_end|>", "<|endoftext|>"],
    }
}

/// GPU 0 only: `cuda` or `cuda:0`.
pub fn check_device(device: &str) -> anyhow::Result<()> {
    match device {
        "cuda" | "cuda:0" => Ok(()),
        _ => anyhow::bail!("--backend core runs on GPU 0 only (cuda or cuda:0), not {device:?}"),
    }
}

/// Which engine a cloud config asks of Core: one answer at a time, the
/// default, or the batch its `batch` field names by its scope: the blind
/// batch under `client`, the session batch under `sealed_caller`,
/// never one for the other. Off unless the config names a batch:
/// the relay names the session batch only when it is asked for one, which
/// no caller of this tree asks; the tests and the bench ask for it too. Both batches take Qwen3 dense models alone
/// ([`CoreEngine::admits`]): Ministral 3 and gpt-oss are served one answer at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreEngine {
    /// One answer at a time, on one lane.
    One,
    /// Answers served together in steps of `shape`
    /// ([`crate::core_batch::CoreBatchModel`]), each step its kind's window
    /// of `windows` after the one before, on a fixed grid. A cloud config
    /// names one window for both kinds.
    Batch {
        shape: crate::core_batch::BatchShape,
        windows: crate::core_batch::Windows,
    },
    /// The requests of one client served together by x0ne Core's session
    /// engine, not blind, its steps back to back
    /// ([`crate::session_batch::SessionBatchModel`]).
    Session {
        shape: crate::session_batch::SessionShape,
    },
    /// The same engine and steps, whose lanes may hold sealed requests of
    /// different callers (the scope `across_callers`).
    SessionAcross {
        shape: crate::session_batch::SessionShape,
        /// Its model's ([`CoreEngine::timed`]): without it nothing loads.
        turn: Option<crate::session_batch::TurnTime>,
    },
}

impl CoreEngine {
    /// SECURITY (invariant 7): the engine `batch` names, by its
    /// scope, of the shape it names: none is [`CoreEngine::One`], `client`
    /// the blind batch, `sealed_caller` the session batch. No scope falls on
    /// another's engine.
    pub fn of(batch: Option<&crate::cloud_config::ScopedBatch>) -> Self {
        let n = |v: u32| usize::try_from(v).unwrap_or(usize::MAX);
        let session = |s: &crate::cloud_config::SessionBatch| crate::session_batch::SessionShape {
            lanes: n(s.lanes),
            max_ctx: n(s.max_ctx),
            pages: n(s.pages),
            chunk: n(s.chunk),
        };
        match batch {
            None => Self::One,
            Some(crate::cloud_config::ScopedBatch::Client(b)) => Self::Batch {
                shape: crate::core_batch::BatchShape::of(b),
                windows: crate::core_batch::Windows::same(std::time::Duration::from_millis(
                    u64::from(b.host_window_ms),
                )),
            },
            Some(crate::cloud_config::ScopedBatch::SealedCaller(s)) => {
                Self::Session { shape: session(s) }
            }
            Some(crate::cloud_config::ScopedBatch::AcrossCallers(s)) => {
                let shape = session(s);
                Self::SessionAcross { shape, turn: None }
            }
        }
    }

    /// The same engine, with the time of its turns across callers:
    /// that of `config`'s model.
    #[must_use]
    pub fn timed(mut self, config: &crate::cloud_config::CloudConfig) -> Self {
        if let Self::SessionAcross { turn, .. } = &mut self {
            *turn = config.across_callers_model().map(|m| m.turn);
        }
        self
    }

    /// The turns that run at once, one per slot; none for one at a time.
    pub fn lanes(&self) -> Option<usize> {
        match self {
            Self::One => None,
            Self::Batch { shape, .. } => Some(shape.slots),
            Self::Session { shape } | Self::SessionAcross { shape, .. } => Some(shape.lanes),
        }
    }

    /// Whether this build can serve it: a batch is stepped by x0ne Core's
    /// `BatchEngine` or `SessionEngine`, linked with the `cuda` feature only;
    /// a build without it refuses a config that names one before anything is
    /// served.
    pub fn linked(&self) -> Result<(), String> {
        match self {
            Self::One => Ok(()),
            _ if cfg!(feature = "cuda") => Ok(()),
            _ => Err(
                "the cloud config names a batch, and this build links no engine that steps one"
                    .into(),
            ),
        }
    }

    /// Whether this engine takes a model of the family `arch`, judged from
    /// its config before anything is loaded (`open_engine`) and again by
    /// each batch's load. One answer at a time takes every family Core
    /// reads through Engine: Qwen3 dense, Qwen3-MoE, Ministral 3 and gpt-oss,
    /// whose session Engine's decode loop drives ([`gpt_oss`]). The blind
    /// batch and the session batch take Qwen3 dense alone: their reader takes
    /// the two Qwen3 families only (`config::read_any`), they build no
    /// Qwen3-MoE, their layers need the q and k norms Ministral 3 has none
    /// of, and gpt-oss has an engine of its own, which batches nothing (nor
    /// would a batch split its channels: `harmony::servable`). A model either
    /// batch refuses is served one answer at a time, by a config that names
    /// no batch.
    pub fn admits(&self, arch: Architecture) -> Result<(), String> {
        let batch = match self {
            Self::One => {
                return match arch {
                    Architecture::Qwen3
                    | Architecture::Qwen3Moe
                    | Architecture::Ministral3
                    | Architecture::GptOss => Ok(()),
                    other => Err(format!(
                        "--backend core serves Qwen3 dense, Qwen3-MoE, Ministral 3 and gpt-oss \
                         only, not {}",
                        other.name()
                    )),
                }
            }
            Self::Batch { .. } => "the blind batch",
            Self::Session { .. } | Self::SessionAcross { .. } => "the session batch",
        };
        match arch {
            Architecture::Qwen3 => Ok(()),
            Architecture::Qwen3Moe => {
                Err(format!("{batch} serves dense models only, not Qwen3-MoE"))
            }
            Architecture::Ministral3 => {
                Err(format!("{batch} serves Qwen3 dense only, not Ministral 3"))
            }
            other => Err(format!(
                "{batch} serves Qwen3 dense only, not {}",
                other.name()
            )),
        }
    }

    /// Whether a loaded model is the one this engine asks for: a batch
    /// declares the requests of one client batched together and nothing
    /// more ([`crate::backend::Isolation::WITHIN_ONE_CLIENT`]), one at a time
    /// declares no batch; a model that batches across clients is refused by
    /// all but the scope that names it, which takes no other.
    pub fn serves(&self, isolation: crate::backend::Isolation) -> Result<(), String> {
        if let Self::SessionAcross { .. } = self {
            return if isolation == crate::backend::Isolation::ACROSS_CLIENTS {
                Ok(())
            } else {
                Err(
                    "the config names a batch across callers, and the model declares another"
                        .into(),
                )
            };
        }
        if isolation.requests_batched_across_clients {
            return Err("the model batches requests across clients: never served".into());
        }
        match (self, isolation.requests_batched_within_client) {
            (Self::One, true) => {
                Err("the model batches requests, and the config names no batch".into())
            }
            (Self::One, false) | (_, true) => Ok(()),
            (_, false) => {
                Err("the config names a batch, and the model serves one request at a time".into())
            }
        }
    }
}

/// Core's sessions as the Engine's loop drives them, for the GPU tests of the
/// ids an answer is made of (`ministral3_core_tests`, `gpt_oss_core_tests`).
#[cfg(all(test, feature = "cuda"))]
pub(crate) use gpt_oss::GptOssCoreSession;
#[cfg(feature = "cuda")]
pub use gpt_oss::GptOssModel;
#[cfg(all(test, feature = "cuda"))]
pub(crate) use linked::CoreSession;
#[cfg(feature = "cuda")]
pub use linked::{
    open_engine, open_engine_with, CoreBackend, CoreBatchStep, CoreEntry, CoreModel,
    CoreSessionStep, EngineFacts, PREFILL_CHUNK,
};

/// x0ne Core's session batch over weights already open, as itself: for the tests that read
/// what its step thread holds, and, recording, the history of its launches.
#[cfg(all(feature = "cuda", test))]
pub(crate) use linked::{load_session, load_session_recording};

// x0ne Core's fault hooks (calls that make the driver's next zeroings, stream
// synchronizations or event records fail, or a request panic) are for Core's tests. A
// build of x0ne-infer with `cuda`, the only one whose code calls x0ne Core, does not
// compile if it also turns the runtime's `fault-hooks` feature on, even from the command
// line (`--features cuda,x0ne-core-runtime/fault-hooks`).
#[cfg(feature = "cuda")]
const _: () = assert!(
    !x0ne_core_runtime::FAULT_HOOKS,
    "x0ne-infer is not built with x0ne Core's fault hooks (x0ne-core-runtime/fault-hooks)"
);

/// The GPU driver's text in a failure of x0ne Core, which names no value of
/// a request (`linked::step_error`); `None` for any other failure.
#[cfg(feature = "cuda")]
pub(crate) fn driver_text(e: &anyhow::Error) -> Option<String> {
    match e.downcast_ref::<x0ne_core_runtime::error::Error>()? {
        x0ne_core_runtime::error::Error::Gpu(text) => Some(format!("x0ne Core: {text}")),
        _ => None,
    }
}

/// A build without the engine has none of its failures.
#[cfg(not(feature = "cuda"))]
pub(crate) fn driver_text(_: &anyhow::Error) -> Option<String> {
    None
}

#[cfg(feature = "cuda")]
mod linked {
    use std::sync::{Mutex, PoisonError};

    use tokenizers::Tokenizer;
    use x0ne_core_runtime::batch::{self as core_batch, BatchEngine};
    use x0ne_core_runtime::engine::{Engine, EngineOptions, Greedy, Session};
    use x0ne_core_runtime::error::Error as CoreError;
    use x0ne_core_runtime::session::{self as core_session, SessionEngine};
    use x0ne_core_runtime::st::SliceSource;
    use zeroize::Zeroize;

    use super::{
        check_device, core_chat_prompt, core_config, core_context, core_eos_names,
        core_try_chat_prompt, CoreEngine, CORE_COPY_SHA256,
    };
    use crate::arch::Architecture;
    use crate::backend::{
        Completion, GenerationParams, InferenceBackend, Isolation, LoadedModel, NoSink, TokenSink,
        WeightFiles,
    };
    use crate::backends::NamedBackend;
    use crate::core_batch::{BatchShape, BatchStep, CoreBatchModel, Mode, SlotOp, StepIn};
    use crate::core_batch::{LaunchIn, StepKind, StepOut};
    use crate::keys::ReleasedKey;
    use crate::model_spec::{served_digest, ModelArtifacts, ModelSpec};
    use crate::prompt::Prompt;
    use crate::session_batch::{self, SessionBatchModel, SessionShape, SessionStep};
    use crate::stepped::{self, DevicePick, LogitsSession};

    /// Rows of one prefill pass in Core (`PREFILL_CHUNK`).
    pub const PREFILL_CHUNK: usize = x0ne_core_runtime::engine::PREFILL_CHUNK;

    /// What the loaded engine says of itself: the copy of Core, its kernels and
    /// their compiler, how it decodes. Printed at load; not in a receipt.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct EngineFacts {
        /// `x0ne-core/PROVENANCE.md`'s fingerprint of the copied files.
        pub core_copy_sha256: &'static str,
        /// Hash of the embedded cubins (`x0ne_core_kernels::KERNEL_SET_SHA256`).
        pub kernel_set_sha256: &'static str,
        /// `nvcc --version`'s release line at build time.
        pub nvcc_release: &'static str,
        /// `Engine::describe`: decode mode, attention, splits.
        pub decode: String,
    }

    /// A loaded model on Core.
    pub struct CoreModel {
        pub(crate) engine: Mutex<Engine>,
        /// The family: its chat template and its end tokens.
        arch: Architecture,
        pub(crate) tokenizer: Tokenizer,
        pub(crate) eos_ids: Vec<u32>,
        /// The vocabulary as bytes, for `json_schema` masks: read once.
        token_table: stepped::TableCache,
        digest_hex: String,
        pub(crate) context_tokens: usize,
        facts: EngineFacts,
    }

    /// What every load of Core reads before the GPU: the config for Core's
    /// reader, the served digest, the tokenizer and its end ids, the context.
    pub(super) struct Opened {
        pub(super) config: String,
        pub(super) arch: Architecture,
        pub(super) digest_hex: String,
        pub(super) tokenizer: Tokenizer,
        pub(super) eos_ids: Vec<u32>,
        pub(super) context_tokens: usize,
    }

    impl Opened {
        /// `weights` with the metadata `artifacts`, checked for `device`.
        pub(super) fn of(
            artifacts: &ModelArtifacts,
            weights: &WeightFiles<'_>,
            device: &str,
        ) -> anyhow::Result<Self> {
            check_device(device)?;
            let config = core_config(&artifacts.config_json)?;
            let spec = ModelSpec::parse(&artifacts.config_json)?;
            // Ministral 3: the release's tokenizer.json alone, before it is parsed.
            super::core_tokenizer_check(spec.arch, &artifacts.tokenizer_json)?;
            if weights.files.is_empty() || weights.files.iter().any(|(_, b)| b.is_empty()) {
                anyhow::bail!("no weight bytes given");
            }
            if weights.files.iter().any(|(_, b)| crate::seal::is_sealed(b)) {
                anyhow::bail!("sealed weights are opened only through load() and the released key");
            }
            // The index and the headers agree, as for every backend (shards.rs).
            crate::shards::Routing::check(weights.index_json, &weights.files)
                .map_err(|e| anyhow::anyhow!("safetensors: {e:#}"))?;
            let digest_hex =
                served_digest(&artifacts.config_json, &artifacts.tokenizer_json, weights)?;
            // A message's text never becomes a control token (crate::prompt).
            let tokenizer = crate::prompt::text_only(
                Tokenizer::from_bytes(&artifacts.tokenizer_json)
                    .map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?,
            );
            // As every backend's load: a marker that is a plain word could be
            // typed by a message, and an answer needs a token that ends it.
            // Qwen3-MoE's template is Qwen3's, its markers included.
            crate::prompt::require_control_markers(&tokenizer, spec.arch)
                .map_err(|e| anyhow::anyhow!(e))?;
            let eos_ids = crate::prompt::eos_ids(&tokenizer, core_eos_names(spec.arch))
                .map_err(|e| anyhow::anyhow!(e))?;
            let context_tokens = core_context(&spec);
            Ok(Self {
                config,
                arch: spec.arch,
                digest_hex,
                tokenizer,
                eos_ids,
                context_tokens,
            })
        }
    }

    impl CoreModel {
        /// Loads `weights` with the metadata `artifacts` on `device`.
        pub fn load(
            artifacts: &ModelArtifacts,
            weights: &WeightFiles<'_>,
            device: &str,
        ) -> anyhow::Result<Self> {
            let Opened {
                config,
                arch,
                digest_hex,
                tokenizer,
                eos_ids,
                context_tokens,
            } = Opened::of(artifacts, weights, device)?;
            if arch == Architecture::GptOss {
                anyhow::bail!(
                    "gpt_oss is loaded by x0ne Core's gpt-oss engine (core_backend::GptOssModel)"
                );
            }
            let source = SliceSource::new(weights.index_json, &weights.files)?;
            let engine = Engine::load_from(
                &config,
                &source,
                EngineOptions {
                    max_ctx: context_tokens,
                },
            )?;
            let (kernel_set_sha256, nvcc_release) = x0ne_core_runtime::kernel_set();
            let facts = EngineFacts {
                core_copy_sha256: CORE_COPY_SHA256,
                kernel_set_sha256,
                nvcc_release,
                decode: engine.describe(),
            };
            eprintln!(
                "x0ne-infer: core: copy {}, kernels {}, {}; {}",
                &facts.core_copy_sha256[..12],
                &facts.kernel_set_sha256[..12.min(facts.kernel_set_sha256.len())],
                facts.nvcc_release,
                facts.decode
            );
            Ok(Self {
                engine: Mutex::new(engine),
                arch,
                tokenizer,
                eos_ids,
                token_table: stepped::TableCache::default(),
                digest_hex,
                context_tokens,
                facts,
            })
        }

        /// What the loaded engine says of itself.
        pub fn facts(&self) -> &EngineFacts {
            &self.facts
        }
    }

    /// A Core session seen by Engine's loop: stepped by the host, or, once
    /// the loop asks, deciding greedy tokens on the GPU.
    pub(crate) enum CoreSession<'e> {
        Stepping(Session<'e>),
        Device(Greedy<'e>),
        /// `into_greedy` refused: the session was dropped, and cleared by its `Drop`.
        Gone,
    }

    impl LogitsSession for CoreSession<'_> {
        fn logits(&self) -> &[f32] {
            match self {
                Self::Stepping(s) => s.logits(),
                // Never read on the device path (stepped::run): no row is copied.
                Self::Device(_) | Self::Gone => &[],
            }
        }
        fn step(&mut self, token: u32) -> anyhow::Result<()> {
            match self {
                Self::Stepping(s) => Ok(s.step(token)?),
                _ => anyhow::bail!("core: a step on a session that decides on the GPU"),
            }
        }
        fn finish(self) -> anyhow::Result<()> {
            match self {
                Self::Stepping(s) => Ok(s.finish()?),
                Self::Device(g) => Ok(g.finish()?),
                Self::Gone => Ok(()),
            }
        }
        fn picks_on_device(&self, rule: DevicePick) -> bool {
            matches!((self, rule), (Self::Stepping(_), DevicePick::Greedy))
        }
        fn next_on_device(&mut self, rule: DevicePick, budget: usize) -> anyhow::Result<u32> {
            let DevicePick::Greedy = rule;
            if let Self::Stepping(_) = self {
                let Self::Stepping(s) = std::mem::replace(self, Self::Gone) else {
                    unreachable!("matched above")
                };
                *self = Self::Device(s.into_greedy(budget)?);
            }
            match self {
                Self::Device(g) => Ok(g.next_token()?),
                _ => anyhow::bail!("core: the session was refused the GPU's greedy decoding"),
            }
        }
    }

    impl LoadedModel for CoreModel {
        fn generate(
            &self,
            prompt: &Prompt,
            max_tokens: usize,
        ) -> anyhow::Result<(String, (u32, u32))> {
            let mut c = self.generate_with(prompt, &GenerationParams::greedy(max_tokens))?;
            Ok((
                std::mem::take(&mut c.text),
                (c.prompt_tokens, c.completion_tokens),
            ))
        }
        fn generate_with(
            &self,
            prompt: &Prompt,
            params: &GenerationParams,
        ) -> anyhow::Result<Completion> {
            self.generate_streaming(prompt, params, &mut NoSink)
        }
        fn generate_whole(
            &self,
            prompt: &Prompt,
            params: &GenerationParams,
            sink: &mut dyn TokenSink,
        ) -> anyhow::Result<Completion> {
            self.generate_streaming(prompt, params, sink)
        }
        fn generate_streaming(
            &self,
            prompt: &Prompt,
            params: &GenerationParams,
            sink: &mut dyn TokenSink,
        ) -> anyhow::Result<Completion> {
            let req = stepped::prepare(
                &self.tokenizer,
                prompt,
                params.max_tokens,
                self.context_tokens,
            )?;
            // Before the lock: the table is read once, and a schema this
            // vocabulary cannot hold is refused without waiting for the engine.
            let table = self
                .token_table
                .get(&self.tokenizer, &self.eos_ids, params)?;
            // A panic under this lock dropped its session: that drop zeroed the
            // client bytes and poisoned the engine, as a failed zeroing does, and
            // `session` zeroes again before any prefill.
            let mut guard = self.engine.lock().unwrap_or_else(PoisonError::into_inner);
            let engine: &mut Engine = &mut guard;
            stepped::run_with_table(
                &self.tokenizer,
                &self.eos_ids,
                table,
                &req,
                params,
                sink,
                move |ids| {
                    let engine = engine;
                    Ok(CoreSession::Stepping(engine.session(ids)?))
                },
            )
        }
        fn chat_prompt(&self, messages: &[crate::server::ChatMessage]) -> Prompt {
            core_chat_prompt(self.arch, messages)
        }
        fn try_chat_prompt(
            &self,
            messages: &[crate::server::ChatMessage],
        ) -> anyhow::Result<Prompt> {
            core_try_chat_prompt(self.arch, messages)
        }
        fn try_thinking_prompt(
            &self,
            messages: &[crate::server::ChatMessage],
        ) -> anyhow::Result<Prompt> {
            self.arch.try_thinking_prompt(messages)
        }
        fn model_digest_hex(&self) -> String {
            self.digest_hex.clone()
        }
        fn compute_device(&self) -> String {
            "cuda:0".into()
        }
        fn isolation(&self) -> Isolation {
            Isolation::NONE_OF_IT
        }
        fn serving_limits(&self) -> Option<(usize, usize)> {
            Some((self.context_tokens, PREFILL_CHUNK.min(self.context_tokens)))
        }
        fn prefill_chunk_for(&self, _prompt_tokens: usize) -> Option<usize> {
            Some(PREFILL_CHUNK.min(self.context_tokens))
        }
    }

    /// Core over a model's metadata, for loads through the released key:
    /// one answer at a time, or the blind batch, as the config asks.
    pub struct CoreBackend {
        artifacts: ModelArtifacts,
        device: String,
        engine: CoreEngine,
        /// gpt-oss's prompt positions per prefill pass (`--gpt-oss-prefill-chunk`).
        gpt_oss_prefill_chunk: usize,
    }

    impl CoreBackend {
        /// The model `engine` asks for, over `weights`: one answer at a time
        /// on x0ne Core's engine of the family, gpt-oss's its own.
        fn model(&self, weights: &WeightFiles<'_>) -> anyhow::Result<Box<dyn LoadedModel>> {
            let model: Box<dyn LoadedModel> = match self.engine {
                CoreEngine::One => match Architecture::detect(&self.artifacts.config_json)? {
                    Architecture::GptOss => Box::new(super::GptOssModel::load(
                        &self.artifacts,
                        weights,
                        &self.device,
                        self.gpt_oss_prefill_chunk,
                    )?),
                    _ => Box::new(CoreModel::load(&self.artifacts, weights, &self.device)?),
                },
                CoreEngine::Batch { shape, windows } => Box::new(load_batch(
                    &self.artifacts,
                    weights,
                    &self.device,
                    shape,
                    windows,
                    |step| Box::new(step),
                )?),
                CoreEngine::Session { shape } => {
                    Box::new(load_session(&self.artifacts, weights, &self.device, shape)?)
                }
                CoreEngine::SessionAcross { shape, turn } => {
                    let turn = turn.ok_or_else(|| {
                        anyhow::anyhow!("a batch across callers, and no turn time of its model")
                    })?;
                    Box::new(
                        load_session(&self.artifacts, weights, &self.device, shape)?
                            .across_callers(turn)?,
                    )
                }
            };
            Ok(model)
        }
    }

    /// Core's blind batch over `weights`, on the grid of `windows`: dense
    /// models only, each slot's context the shape's class. The step thread
    /// steps what `wrap` makes of Core's engine: the engine itself, but in
    /// make bench's step gauge (`step_gauge`, test builds only).
    pub(super) fn load_batch(
        artifacts: &ModelArtifacts,
        weights: &WeightFiles<'_>,
        device: &str,
        shape: BatchShape,
        windows: crate::core_batch::Windows,
        wrap: impl FnOnce(CoreBatchStep) -> Box<dyn BatchStep>,
    ) -> anyhow::Result<CoreBatchModel> {
        shape.check()?;
        let opened = Opened::of(artifacts, weights, device)?;
        CoreEngine::Batch { shape, windows }
            .admits(opened.arch)
            .map_err(anyhow::Error::msg)?;
        let (cfg, moe) = x0ne_core_runtime::config::read_any(&opened.config)?;
        if moe.is_some() {
            anyhow::bail!("the blind batch serves dense models only, not Qwen3-MoE");
        }
        let source = SliceSource::new(weights.index_json, &weights.files)?;
        let engine = BatchEngine::build(
            cfg,
            None,
            &source,
            EngineOptions {
                max_ctx: shape.class,
            },
            core_shape(shape),
        )?;
        let (kernel_set_sha256, nvcc_release) = x0ne_core_runtime::kernel_set();
        eprintln!(
            "x0ne-infer: core: copy {}, kernels {}, {}; {}",
            &CORE_COPY_SHA256[..12],
            &kernel_set_sha256[..12.min(kernel_set_sha256.len())],
            nvcc_release,
            engine.describe()
        );
        CoreBatchModel::over(
            wrap(CoreBatchStep::new(engine)),
            windows,
            opened.tokenizer,
            opened.eos_ids,
            opened.digest_hex,
            device.into(),
        )
    }

    // A step's words mean the same on both sides.
    const _: () = assert!(crate::core_batch::DUMMY_WORD == core_batch::DUMMY_WORD);
    const _: () = assert!(crate::core_batch::FAILED_WORD == core_batch::FAILED_WORD);

    pub(super) fn core_shape(s: BatchShape) -> core_batch::BatchShape {
        core_batch::BatchShape {
            slots: s.slots,
            class: s.class,
            chunk: s.chunk,
            cadence: s.cadence,
            host_rows: s.host_rows,
        }
    }

    fn core_mode(m: Mode) -> core_batch::Mode {
        match m {
            Mode::Device => core_batch::Mode::Device,
            Mode::Host => core_batch::Mode::Host,
        }
    }

    fn core_op(op: SlotOp) -> core_batch::SlotOp {
        match op {
            SlotOp::Idle => core_batch::SlotOp::Idle,
            SlotOp::Hold => core_batch::SlotOp::Hold,
            SlotOp::Next { host_token } => core_batch::SlotOp::Next { host_token },
            SlotOp::Release => core_batch::SlotOp::Release,
        }
    }

    /// A step's or a scrub's error, for the TD's log: the driver's text, or
    /// the kind alone. Core's refusals of an input name a chunk's length and
    /// offset, and a step's error names no value of a request
    /// ([`BatchStep::launch`]).
    fn step_error(e: CoreError) -> anyhow::Error {
        match e {
            CoreError::Gpu(text) => crate::backend::Disclosed(format!("x0ne Core: {text}")).into(),
            CoreError::Format(_) => anyhow::anyhow!("x0ne Core refused the step's input"),
            CoreError::Arena(_) => anyhow::anyhow!("x0ne Core: an arena misuse"),
            CoreError::Io(_) => anyhow::anyhow!("x0ne Core: an I/O error"),
            CoreError::NotImplemented(what) => {
                crate::backend::Disclosed(format!("x0ne Core: {what} is not implemented")).into()
            }
        }
    }

    /// x0ne Core's blind batch, as [`CoreBatchModel`] steps it.
    pub struct CoreBatchStep {
        engine: BatchEngine,
        /// One step's ops in Core's type: refilled each step, zeroed after it.
        ops: Vec<core_batch::SlotOp>,
    }

    impl CoreBatchStep {
        pub fn new(engine: BatchEngine) -> Self {
            let slots = engine.shape().slots;
            Self {
                engine,
                ops: Vec::with_capacity(slots),
            }
        }
    }

    /// Zeroes the host tokens of a copy of the ops and leaves each idle:
    /// after each step, in `scrub_all` (which the step thread calls after a
    /// step that panicked), and on drop.
    fn wipe_ops(ops: &mut [core_batch::SlotOp]) {
        for op in ops {
            if let core_batch::SlotOp::Next {
                host_token: Some(t),
            } = op
            {
                t.zeroize();
            }
            *op = core_batch::SlotOp::Idle;
        }
    }

    impl Drop for CoreBatchStep {
        fn drop(&mut self) {
            wipe_ops(&mut self.ops);
        }
    }

    impl BatchStep for CoreBatchStep {
        fn shape(&self) -> BatchShape {
            let s = self.engine.shape();
            BatchShape {
                slots: s.slots,
                class: s.class,
                chunk: s.chunk,
                cadence: s.cadence,
                host_rows: s.host_rows,
            }
        }
        fn next_kind(&self) -> StepKind {
            match self.engine.next_kind() {
                core_batch::StepKind::Decode => StepKind::Decode,
                core_batch::StepKind::Prefill => StepKind::Prefill,
            }
        }
        fn prepare(&mut self, input: &StepIn<'_>) -> anyhow::Result<()> {
            self.ops.clear();
            self.ops.extend(input.ops.iter().map(|&op| core_op(op)));
            let chunk = input.chunk.map(|c| core_batch::ChunkIn {
                slot: c.slot,
                offset: c.offset,
                tokens: c.tokens,
                last: c.last,
                mode: core_mode(c.mode),
            });
            // Core copies the ops and the chunk into its input block, with no
            // call to the device.
            let prepared = self.engine.prepare(&core_batch::StepIn {
                ops: &self.ops,
                chunk,
            });
            // The host tokens of the copy, zeroed as the Engine's own ops are.
            wipe_ops(&mut self.ops);
            prepared.map_err(step_error)
        }
        fn launch(&mut self, _at: LaunchIn) -> anyhow::Result<StepOut<'_>> {
            let out = self.engine.launch().map_err(step_error)?;
            Ok(StepOut {
                kind: match out.kind {
                    core_batch::StepKind::Decode => StepKind::Decode,
                    core_batch::StepKind::Prefill => StepKind::Prefill,
                },
                index: out.index,
                words: out.words,
                rows: out.rows,
            })
        }
        fn slot_free(&self, slot: usize) -> bool {
            self.engine.slot_free(slot)
        }
        fn scrub_all(&mut self) -> anyhow::Result<()> {
            wipe_ops(&mut self.ops);
            self.engine.scrub_all().map_err(step_error)
        }
    }

    /// x0ne Core's session engine over `weights`, as `shape` asks (`pages` 0:
    /// as many as the device holds), and the model's metadata: dense models
    /// only, its decode GEMMs at one width whatever the rows
    /// (`DecodeGemm::Fixed`), so that a request's tokens do not follow its
    /// neighbours. What [`load_session`] serves, and what its recording twin
    /// of the tests steps: one engine, built here.
    fn session_engine(
        artifacts: &ModelArtifacts,
        weights: &WeightFiles<'_>,
        device: &str,
        shape: SessionShape,
    ) -> anyhow::Result<(SessionEngine, Opened)> {
        shape.check()?;
        let opened = Opened::of(artifacts, weights, device)?;
        CoreEngine::Session { shape }
            .admits(opened.arch)
            .map_err(anyhow::Error::msg)?;
        let (cfg, moe) = x0ne_core_runtime::config::read_any(&opened.config)?;
        if moe.is_some() {
            anyhow::bail!("the session batch serves dense models only, not Qwen3-MoE");
        }
        let source = SliceSource::new(weights.index_json, &weights.files)?;
        let engine = SessionEngine::build(
            cfg,
            None,
            &source,
            core_session::SessionShape {
                lanes: shape.lanes,
                max_ctx: shape.max_ctx,
                pages: shape.pages,
                chunk: shape.chunk,
                decode_gemm: core_session::DecodeGemm::Fixed,
            },
        )?;
        Ok((engine, opened))
    }

    /// The session batch over [`session_engine`]: x0ne Core's session engine
    /// over `weights`, as `shape` asks.
    pub(crate) fn load_session(
        artifacts: &ModelArtifacts,
        weights: &WeightFiles<'_>,
        device: &str,
        shape: SessionShape,
    ) -> anyhow::Result<SessionBatchModel> {
        let (engine, opened) = session_engine(artifacts, weights, device, shape)?;
        let (kernel_set_sha256, nvcc_release) = x0ne_core_runtime::kernel_set();
        eprintln!(
            "x0ne-infer: core: copy {}, kernels {}, {}; {}",
            &CORE_COPY_SHA256[..12],
            &kernel_set_sha256[..12.min(kernel_set_sha256.len())],
            nvcc_release,
            engine.describe()
        );
        SessionBatchModel::over(
            Box::new(CoreSessionStep::new(engine)),
            opened.tokenizer,
            opened.eos_ids,
            opened.digest_hex,
            device.into(),
        )
    }

    /// [`load_session`] for the tests of the TD (stage 4b): the
    /// same engine ([`session_engine`]), its step thread recording each
    /// launch to the file `X0NE_STEP_KEYS` names (`crate::step_keys`), each
    /// whole answer naming its request. A test build with `cuda` alone has
    /// it: no build that serves does. Without the variable it loads nothing.
    #[cfg(test)]
    pub(crate) fn load_session_recording(
        artifacts: &ModelArtifacts,
        weights: &WeightFiles<'_>,
        device: &str,
        shape: SessionShape,
    ) -> anyhow::Result<SessionBatchModel> {
        let keys = crate::step_keys::StepKeys::from_env()?
            .ok_or_else(|| anyhow::anyhow!("{} names no history file", crate::step_keys::ENV))?;
        let (engine, opened) = session_engine(artifacts, weights, device, shape)?;
        SessionBatchModel::over_recording(
            Box::new(CoreSessionStep::new(engine)),
            opened.tokenizer,
            opened.eos_ids,
            opened.digest_hex,
            device.into(),
            keys,
        )
    }

    // The session engine's words and bounds mean the same on both sides.
    const _: () = assert!(crate::core_batch::DUMMY_WORD == core_session::DUMMY_WORD);
    const _: () = assert!(crate::core_batch::FAILED_WORD == core_session::FAILED_WORD);
    const _: () = assert!(session_batch::PAGE == core_session::PAGE);
    const _: () = assert!(session_batch::LANES_AT_MOST == core_session::MAX_LANES);
    const _: () = assert!(session_batch::CHUNK_ALIGN == core_session::CHUNK_ALIGN);

    fn core_lane_op(op: session_batch::LaneOp) -> core_session::LaneOp {
        match op {
            session_batch::LaneOp::Idle => core_session::LaneOp::Idle,
            session_batch::LaneOp::Next { host_token } => core_session::LaneOp::Next { host_token },
            session_batch::LaneOp::Release => core_session::LaneOp::Release,
        }
    }

    /// Zeroes the host tokens of a copy of a step's ops and leaves each idle:
    /// after each step, in `scrub_all`, and on drop.
    fn wipe_lane_ops(ops: &mut [core_session::LaneOp]) {
        for op in ops {
            if let core_session::LaneOp::Next {
                host_token: Some(t),
            } = op
            {
                t.zeroize();
            }
            *op = core_session::LaneOp::Idle;
        }
    }

    /// x0ne Core's session engine, as [`SessionBatchModel`] steps it: every
    /// call is one of the engine's, the step's words copied out of it.
    pub struct CoreSessionStep {
        engine: SessionEngine,
        /// One step's ops in Core's type: refilled each step, zeroed after it.
        ops: Vec<core_session::LaneOp>,
        /// The words of the last step, read back by the step thread.
        words: crate::wiped::Buf<u32>,
        /// `X0NE_A1_CHECK_RELEASES` set: after every step that releases a
        /// lane, every page of K/V that holds a byte is a page of an open
        /// lane, read back from the device; and the counts of checks and
        /// opens. That is the pages of K/V alone: while another lane is
        /// open, the engine's other buffers hold that lane's data and are
        /// not told apart here. When the step leaves no lane open, the whole
        /// engine is read back instead (`whole`).
        #[cfg(test)]
        check_releases: bool,
        #[cfg(test)]
        checked: (u64, u64),
        /// Releases that left no lane open, after each of which x0ne Core
        /// read back no byte of a client in its arena nor in its
        /// page-locked buffers.
        #[cfg(test)]
        whole: u64,
    }

    impl CoreSessionStep {
        pub fn new(engine: SessionEngine) -> Self {
            let lanes = engine.shape().lanes;
            Self {
                engine,
                ops: Vec::with_capacity(lanes),
                words: crate::wiped::Buf::default(),
                #[cfg(test)]
                check_releases: std::env::var_os("X0NE_A1_CHECK_RELEASES").is_some(),
                #[cfg(test)]
                checked: (0, 0),
                #[cfg(test)]
                whole: 0,
            }
        }

        /// After a step that released `released` lanes: no page of K/V
        /// outside the open lanes holds a client's byte; and, when no lane
        /// is open after it, nothing of a client is left anywhere in the
        /// engine.
        #[cfg(test)]
        fn check_released(&mut self, released: usize) -> anyhow::Result<()> {
            let lanes = self.engine.shape().lanes;
            let mut held = std::collections::BTreeSet::new();
            for k in (0..lanes).filter(|&k| !self.engine.lane_free(k)) {
                held.extend(
                    self.engine
                        .lane_pages(k)
                        .unwrap_or_default()
                        .iter()
                        .copied(),
                );
            }
            let nonzero = self.engine.nonzero_pages().map_err(step_error)?;
            if let Some(p) = nonzero.iter().find(|p| !held.contains(*p)) {
                anyhow::bail!("page {p}, no open lane's, holds a byte after a release");
            }
            self.checked.0 += released as u64;
            if (0..lanes).all(|k| self.engine.lane_free(k)) {
                let clear = self.engine.client_data_is_clear().map_err(step_error)?
                    && self.engine.host_buffers_are_clear();
                anyhow::ensure!(
                    clear,
                    "no lane is open after a release and the engine holds a client's byte"
                );
                self.whole += 1;
            }
            Ok(())
        }
    }

    impl Drop for CoreSessionStep {
        fn drop(&mut self) {
            wipe_lane_ops(&mut self.ops);
        }
    }

    impl SessionStep for CoreSessionStep {
        fn shape(&self) -> SessionShape {
            let s = self.engine.shape();
            SessionShape {
                lanes: s.lanes,
                max_ctx: s.max_ctx,
                pages: self.engine.pages().0,
                chunk: s.chunk,
            }
        }
        fn can_open(&self, prompt: usize, max_tokens: usize) -> Option<usize> {
            core_session::positions_for(prompt, max_tokens).and_then(|p| self.engine.can_open(p))
        }
        fn open(
            &mut self,
            lane: usize,
            prompt: usize,
            max_tokens: usize,
            mode: Mode,
        ) -> anyhow::Result<()> {
            let positions = core_session::positions_for(prompt, max_tokens)
                .ok_or_else(|| anyhow::anyhow!("x0ne Core: a request of no position"))?;
            self.engine
                .open(lane, positions, core_mode(mode))
                .map_err(step_error)?;
            #[cfg(test)]
            {
                self.checked.1 += 1;
            }
            Ok(())
        }
        fn step(
            &mut self,
            ops: &[session_batch::LaneOp],
            chunk: Option<session_batch::ChunkIn<'_>>,
            launched: &mut dyn FnMut(),
        ) -> anyhow::Result<&[u32]> {
            self.ops.clear();
            self.ops.extend(ops.iter().map(|&op| core_lane_op(op)));
            let input = core_session::StepIn {
                ops: &self.ops,
                chunk: chunk.map(|c| core_session::ChunkIn {
                    lane: c.lane,
                    offset: c.offset,
                    tokens: c.tokens,
                    last: c.last,
                }),
            };
            // The step goes to x0ne Core, which checks it, stages it, submits
            // it (its graphs queued on the stream), then waits for the
            // device. Core calls `launched` once the submission returns,
            // whether it queued every graph or failed part way, and before it
            // waits or scrubs a failed step: the step thread's locks are held
            // for the submission, not for the run or the scrub. Never called
            // here.
            let stepped = self
                .engine
                .step_launched(&input, launched)
                .map(|out| crate::wiped::refill(&mut self.words, out.words));
            // The host tokens of the copy, zeroed as the Engine's own ops are.
            wipe_lane_ops(&mut self.ops);
            stepped.map_err(step_error)?;
            #[cfg(test)]
            {
                let released = ops
                    .iter()
                    .filter(|op| **op == session_batch::LaneOp::Release)
                    .count();
                if self.check_releases && released > 0 {
                    self.check_released(released)?;
                }
            }
            Ok(&self.words)
        }
        fn row(&self, lane: usize) -> Option<&[f32]> {
            self.engine.logits(lane)
        }
        fn lane_free(&self, lane: usize) -> bool {
            self.engine.lane_free(lane)
        }
        fn pages(&self) -> (usize, usize) {
            self.engine.pages()
        }
        fn scrub_all(&mut self) -> anyhow::Result<()> {
            wipe_lane_ops(&mut self.ops);
            self.words.zeroize();
            self.engine.scrub_all().map_err(step_error)
        }
        #[cfg(test)]
        fn holds_no_client_data(&self) -> anyhow::Result<bool> {
            Ok(self.engine.client_data_is_clear().map_err(step_error)?
                && self.engine.host_buffers_are_clear())
        }
        #[cfg(test)]
        fn release_checks(&self) -> (u64, u64) {
            self.checked
        }
        #[cfg(test)]
        fn whole_checks(&self) -> u64 {
            self.whole
        }
    }

    /// Core over `artifacts` on `device`, as `engine` asks: refused here, as
    /// by [`CoreEntry`], for another device or family, and for a shape out of
    /// its bounds.
    pub fn open_engine(
        artifacts: ModelArtifacts,
        device: &str,
        engine: CoreEngine,
    ) -> anyhow::Result<Box<dyn InferenceBackend + Send + Sync>> {
        open_engine_with(artifacts, device, engine, super::GPT_OSS_PREFILL_CHUNK)
    }

    /// `open_engine`, gpt-oss's prompts fed in passes of `gpt_oss_prefill_chunk`
    /// positions (the server's `--gpt-oss-prefill-chunk`), refused unless 1 to
    /// [`super::GPT_OSS_CONTEXT`]; the load refuses one past a model's smaller
    /// context. The other families ignore it.
    pub fn open_engine_with(
        artifacts: ModelArtifacts,
        device: &str,
        engine: CoreEngine,
        gpt_oss_prefill_chunk: usize,
    ) -> anyhow::Result<Box<dyn InferenceBackend + Send + Sync>> {
        if !(1..=super::GPT_OSS_CONTEXT).contains(&gpt_oss_prefill_chunk) {
            anyhow::bail!(
                "--gpt-oss-prefill-chunk {gpt_oss_prefill_chunk}: 1 to {}",
                super::GPT_OSS_CONTEXT
            );
        }
        check_device(device)?;
        core_config(&artifacts.config_json)?;
        let arch = ModelSpec::parse(&artifacts.config_json)?.arch;
        engine.admits(arch).map_err(anyhow::Error::msg)?;
        super::core_tokenizer_check(arch, &artifacts.tokenizer_json)?;
        match engine {
            CoreEngine::One => {}
            CoreEngine::Batch { shape, .. } => shape.check()?,
            CoreEngine::Session { shape } | CoreEngine::SessionAcross { shape, .. } => {
                shape.check()?;
            }
        }
        Ok(Box::new(CoreBackend {
            artifacts,
            device: device.into(),
            engine,
            gpt_oss_prefill_chunk,
        }))
    }

    impl InferenceBackend for CoreBackend {
        /// Named by the family it serves when that is Ministral 3 or
        /// gpt-oss; `core-qwen3` otherwise, its name since its first version.
        fn name(&self) -> &'static str {
            match Architecture::detect(&self.artifacts.config_json) {
                Ok(Architecture::Ministral3) => "core-ministral3",
                Ok(Architecture::GptOss) => "core-gpt-oss",
                _ => "core-qwen3",
            }
        }
        fn load(
            &self,
            encrypted_weights: &[u8],
            key: &ReleasedKey,
        ) -> anyhow::Result<Box<dyn LoadedModel>> {
            if encrypted_weights.is_empty() {
                anyhow::bail!("no weight bytes given to load()");
            }
            let unsealed;
            let bytes: &[u8] = if crate::seal::is_sealed(encrypted_weights) {
                unsealed = key.with_material(|m| -> anyhow::Result<_> {
                    let m: &[u8; 32] = m
                        .try_into()
                        .map_err(|_| anyhow::anyhow!("released key is not 32 bytes"))?;
                    crate::seal::unseal(encrypted_weights, m)
                })?;
                &unsealed
            } else {
                encrypted_weights
            };
            let files = WeightFiles {
                index_json: None,
                files: vec![(crate::shards::SINGLE_FILE, bytes)],
            };
            self.model(&files)
        }
        fn load_files(
            &self,
            weights: &WeightFiles<'_>,
            key: &ReleasedKey,
        ) -> anyhow::Result<Box<dyn LoadedModel>> {
            let _ = key;
            if weights.files.iter().any(|(_, b)| crate::seal::is_sealed(b)) {
                anyhow::bail!("sealed weights are one file, opened through load()");
            }
            self.model(weights)
        }
    }

    /// The registry entry: `--backend core`.
    pub struct CoreEntry;

    impl NamedBackend for CoreEntry {
        fn name(&self) -> &'static str {
            "core"
        }
        fn open(
            &self,
            artifacts: ModelArtifacts,
            device: &str,
        ) -> anyhow::Result<Box<dyn InferenceBackend + Send + Sync>> {
            open_engine(artifacts, device, CoreEngine::One)
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) mod step_gauge;
