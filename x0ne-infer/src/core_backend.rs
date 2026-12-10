//! x0ne Core as a backend: `--backend core`. Core computes, Engine decides:
//! Core prefills and returns the logits of each position (`Engine::session`),
//! and the token, EOS, stop sequences, budget, stream and cancellation are
//! Engine's ([`crate::stepped`]), the same code for every backend that hands
//! out logits. Greedy requests let Core pick each token on the GPU
//! ([`crate::stepped::DevicePick::Greedy`]): the host reads 4 bytes per token
//! instead of a row of logits, and gets the same token.
//!
//! Qwen3 dense and Qwen3-MoE configs are taken, bf16, `head_dim` 128, on GPU 0
//! only; anything else is refused at load. The context is the model's `max_position_embeddings`; a model
//! whose arena does not fit the GPU is refused at load. Core's crates are
//! `x0ne-core/` (its `PROVENANCE.md`), linked with the `cuda` feature only:
//! their kernels are compiled by nvcc. What reads a config or a device name
//! is compiled in every build.

use serde_json::Value;

use crate::arch::Architecture;
use crate::model_spec::ModelSpec;

/// The fingerprint `x0ne-core/PROVENANCE.md` gives the copy of Core's files.
pub const CORE_COPY_SHA256: &str =
    "b9f62c524862a3bcf4473dfa019ef1e90b9988f7cc54bc41ffad60a3f9128183";

/// `config.json` for Core's strict reader: a Qwen3 dense or Qwen3-MoE config,
/// read first by Engine's parser; `rope_theta` nested under `rope_parameters`
/// (recent `transformers`) is lifted to the top, any other RoPE type is
/// refused. Nothing else is changed: which Qwen3-MoE variants are served is
/// Core's reader's to say.
pub fn core_config(config_json: &[u8]) -> anyhow::Result<String> {
    let spec = ModelSpec::parse(config_json)?;
    if !matches!(spec.arch, Architecture::Qwen3 | Architecture::Qwen3Moe) {
        anyhow::bail!(
            "--backend core serves Qwen3 dense and Qwen3-MoE only, not {}",
            spec.arch.name()
        );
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

/// GPU 0 only: `cuda` or `cuda:0`.
pub fn check_device(device: &str) -> anyhow::Result<()> {
    match device {
        "cuda" | "cuda:0" => Ok(()),
        _ => anyhow::bail!("--backend core runs on GPU 0 only (cuda or cuda:0), not {device:?}"),
    }
}

/// Which engine a cloud config asks of Core: one answer at a time, the
/// default, or the blind batch its `batch` field shapes. Off unless the
/// config names a batch.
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
}

impl CoreEngine {
    /// The engine `batch` asks for: none is [`CoreEngine::One`].
    pub fn of(batch: Option<&crate::cloud_config::Batch>) -> Self {
        batch.map_or(Self::One, |b| Self::Batch {
            shape: crate::core_batch::BatchShape::of(b),
            windows: crate::core_batch::Windows::same(std::time::Duration::from_millis(u64::from(
                b.host_window_ms,
            ))),
        })
    }

    /// The turns that run at once, one per slot; none for one at a time.
    pub fn lanes(&self) -> Option<usize> {
        match self {
            Self::One => None,
            Self::Batch { shape, .. } => Some(shape.slots),
        }
    }

    /// Whether this build can serve it: the batch is stepped by x0ne Core's
    /// `BatchEngine`, linked with the `cuda` feature only; a build without
    /// it refuses a config that names one before anything is served.
    pub fn linked(&self) -> Result<(), String> {
        match self {
            Self::One => Ok(()),
            Self::Batch { .. } if cfg!(feature = "cuda") => Ok(()),
            Self::Batch { .. } => Err(
                "the cloud config names a batch, and this build links no engine that steps one"
                    .into(),
            ),
        }
    }

    /// Whether a loaded model is the one this engine asks for: a batch
    /// declares requests batched across clients, and one at a time does not.
    pub fn serves(&self, isolation: crate::backend::Isolation) -> Result<(), String> {
        let batched = isolation.requests_batched_across_clients;
        match (self, batched) {
            (Self::One, false) | (Self::Batch { .. }, true) => Ok(()),
            (Self::One, true) => Err(
                "the model batches requests across clients, and the config names no batch".into(),
            ),
            (Self::Batch { .. }, false) => {
                Err("the config names a batch, and the model serves one request at a time".into())
            }
        }
    }
}

#[cfg(feature = "cuda")]
pub use linked::{
    open_engine, CoreBackend, CoreBatchStep, CoreEntry, CoreModel, EngineFacts, PREFILL_CHUNK,
};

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

#[cfg(feature = "cuda")]
mod linked {
    use std::sync::{Mutex, PoisonError};

    use tokenizers::Tokenizer;
    use x0ne_core_runtime::batch::{self as core_batch, BatchEngine};
    use x0ne_core_runtime::engine::{Engine, EngineOptions, Greedy, Session};
    use x0ne_core_runtime::error::Error as CoreError;
    use x0ne_core_runtime::st::SliceSource;
    use zeroize::Zeroize;

    use super::{check_device, core_config, CoreEngine, CORE_COPY_SHA256};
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
        digest_hex: String,
        tokenizer: Tokenizer,
        eos_ids: Vec<u32>,
        context_tokens: usize,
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
            crate::prompt::require_control_markers(&tokenizer, crate::arch::Architecture::Qwen3)
                .map_err(|e| anyhow::anyhow!(e))?;
            let eos_ids = crate::prompt::eos_ids(&tokenizer, &["<|im_end|>", "<|endoftext|>"])
                .map_err(|e| anyhow::anyhow!(e))?;
            let context_tokens = ModelSpec::parse(&artifacts.config_json)?
                .decoder
                .max_position_embeddings;
            Ok(Self {
                config,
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
                digest_hex,
                tokenizer,
                eos_ids,
                context_tokens,
            } = Opened::of(artifacts, weights, device)?;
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
    pub(super) enum CoreSession<'e> {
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
    }

    impl CoreBackend {
        /// The model `engine` asks for, over `weights`.
        fn model(&self, weights: &WeightFiles<'_>) -> anyhow::Result<Box<dyn LoadedModel>> {
            let model: Box<dyn LoadedModel> = match self.engine {
                CoreEngine::One => {
                    Box::new(CoreModel::load(&self.artifacts, weights, &self.device)?)
                }
                CoreEngine::Batch { shape, windows } => Box::new(load_batch(
                    &self.artifacts,
                    weights,
                    &self.device,
                    shape,
                    windows,
                    |step| Box::new(step),
                )?),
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
            CoreError::Gpu(text) => anyhow::anyhow!("x0ne Core: {text}"),
            CoreError::Format(_) => anyhow::anyhow!("x0ne Core refused the step's input"),
            CoreError::Arena(_) => anyhow::anyhow!("x0ne Core: an arena misuse"),
            CoreError::Io(_) => anyhow::anyhow!("x0ne Core: an I/O error"),
            CoreError::NotImplemented(what) => {
                anyhow::anyhow!("x0ne Core: {what} is not implemented")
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

    /// Core over `artifacts` on `device`, as `engine` asks: refused here, as
    /// by [`CoreEntry`], for another device or family, and for a shape out of
    /// its bounds.
    pub fn open_engine(
        artifacts: ModelArtifacts,
        device: &str,
        engine: CoreEngine,
    ) -> anyhow::Result<Box<dyn InferenceBackend + Send + Sync>> {
        check_device(device)?;
        core_config(&artifacts.config_json)?;
        if let CoreEngine::Batch { shape, .. } = engine {
            shape.check()?;
        }
        Ok(Box::new(CoreBackend {
            artifacts,
            device: device.into(),
            engine,
        }))
    }

    impl InferenceBackend for CoreBackend {
        fn name(&self) -> &'static str {
            "core-qwen3"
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
