//! gpt-oss on x0ne Core, one answer at a time: Engine's decode loop
//! ([`crate::stepped`]) drives x0ne Core's gpt-oss session
//! (`GptOssEngine::session`, `x0ne-core/runtime/src/gpt_oss_engine.rs`). Core
//! feeds the prompt in passes of `--gpt-oss-prefill-chunk` positions
//! ([`GPT_OSS_PREFILL_CHUNK`], 128, unless the server is started with
//! another length), each position with the bits one position per step gives,
//! and reads the logits row of the last back; Engine picks each token from it, feeds it, and stops at an end
//! token, a stop or the budget; `finish`, or the session's drop on an error or
//! a panic, zeroes every client region of Core's arena and staging memory.
//!
//! The model speaks harmony ([`crate::harmony`]): the servers write its
//! prompt, with the effort asked and the day of the signed start, and ask its
//! answer of [`LoadedModel::generate_harmony`], which splits what the loop
//! wrote by channel ([`crate::harmony::generate`]). [`LoadedModel::generate`]
//! answers a plain text, as a cloud TD's warm-up asks of any model; a chat
//! template is never asked of it ([`crate::arch::GPT_OSS_NOT_PROMPTED`]).
//!
//! Served within [`GPT_OSS_CONTEXT`] tokens of context, the prompt and the
//! completion together, with the release's tokenizer.json alone
//! ([`GPT_OSS_TOKENIZER_SHA256`], harmony's markers special tokens of it), on
//! GPU 0, its experts in MXFP4 as published. Both
//! batches refuse the family ([`super::CoreEngine::admits`]). What reads a
//! config or names a bound is compiled in every build; the model, which calls
//! x0ne Core, with the `cuda` feature only.
//!
//! [`LoadedModel::generate_harmony`]: crate::backend::LoadedModel::generate_harmony
//! [`LoadedModel::generate`]: crate::backend::LoadedModel::generate

/// The context gpt-oss is served with, at most, in tokens: the prompt and
/// the completion together, as Engine counts every model's context
/// ([`crate::backend::generation_budget`]). A prompt of this many tokens or
/// more is refused before the engine (a 413), and a completion stops where
/// the two fill it: a prompt of 2047 tokens gets one token. Decided on
/// 2026-12-20, when x0ne Core fed a gpt-oss prompt one position per step;
/// kept with passes of [`GPT_OSS_PREFILL_CHUNK`]. 2048 of the 20B's and
/// the 120B's 131 072; a model whose own context is smaller keeps its own
/// ([`super::core_context`]). The engine is loaded for this context
/// (`GptOssOptions::new`): the positions it holds are the ones served.
pub const GPT_OSS_CONTEXT: usize = 2048;

/// The prompt positions x0ne Core's gpt-oss engine feeds in one prefill pass
/// when the server is not told otherwise (`--gpt-oss-prefill-chunk`, 1 to
/// [`GPT_OSS_CONTEXT`]). On the 120B on an H100, the first token of a
/// 1,000-token prompt took 1.81 s at 128 and 7.69 s at 1 (docs/models.md).
/// Core gives each position of a pass the bits one position per step gives
/// (`GptOssOptions::chunk`); a pass's length is a server option, the
/// same for every request, so no request's prompt chooses it.
pub const GPT_OSS_PREFILL_CHUNK: usize = 128;

/// SHA-256 of the one tokenizer.json x0ne Core serves gpt-oss with: the
/// catalog's, of `gpt-oss:20b` (revision 6cee5e81) and of `gpt-oss:120b`
/// (revision b5c939de), the same bytes, o200k_harmony, the file
/// harmony's golden prompts were tokenized with
/// (`tests/arch/gpt_oss/harmony_golden.json`). A message that types
/// harmony's markers is text in it (`tests/harmony_tokens.rs`).
pub const GPT_OSS_TOKENIZER_SHA256: &str =
    "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3";

/// SECURITY: refuses a gpt-oss whose served digest is not one the embedded
/// catalog pins for the family. The loader asks it before the engine, so no
/// start path puts other weights on the card, `--model-dir` with or without
/// `--expected-model-digest` included: the reservation a receipt states is
/// found by that digest (`registry::catalog::reservation_of`).
pub fn pinned(digest_hex: &str) -> Result<(), String> {
    if crate::registry::catalog::is_gpt_oss_digest(digest_hex) {
        return Ok(());
    }
    Err(format!(
        "gpt-oss: the served digest {digest_hex} is not one the catalog pins for gpt-oss; \
         refused before its weights are loaded"
    ))
}

#[cfg(all(test, feature = "cuda"))]
pub(crate) use linked::GptOssCoreSession;
#[cfg(feature = "cuda")]
pub use linked::GptOssModel;

#[cfg(feature = "cuda")]
mod linked {
    use std::sync::{Mutex, PoisonError};

    use tokenizers::Tokenizer;
    use x0ne_core_runtime::gpt_oss::GptOssConfig;
    use x0ne_core_runtime::gpt_oss_engine::{GptOssEngine, GptOssOptions, GptOssSession};
    use x0ne_core_runtime::st::SliceSource;

    use crate::arch::Architecture;
    use crate::backend::{
        Completion, GenerationParams, Isolation, LoadedModel, NoSink, TokenSink, WeightFiles,
    };
    use crate::core_backend::linked::Opened;
    use crate::core_backend::CORE_COPY_SHA256;
    use crate::core_backend::{core_chat_prompt, core_try_chat_prompt, EngineFacts};
    use crate::model_spec::ModelArtifacts;
    use crate::prompt::Prompt;
    use crate::stepped::{self, LogitsSession};

    // Engine's lock over the engine is Sync, as every LoadedModel must be,
    // only over an engine that is Send: held here, not deduced.
    const _: () = {
        const fn send<T: Send>() {}
        const fn send_sync<T: Send + Sync>() {}
        send::<GptOssEngine>();
        send_sync::<GptOssModel>();
    };

    /// gpt-oss loaded on x0ne Core.
    pub struct GptOssModel {
        pub(crate) engine: Mutex<GptOssEngine>,
        pub(crate) tokenizer: Tokenizer,
        /// harmony's three end tokens ([`crate::harmony::EOS_NAMES`]).
        pub(crate) eos_ids: Vec<u32>,
        /// The vocabulary as bytes, for `json_schema` masks of the plain
        /// path: read once. The servers ask no schema of gpt-oss
        /// ([`crate::harmony::NO_SCHEMA`]).
        token_table: stepped::TableCache,
        digest_hex: String,
        pub(crate) context_tokens: usize,
        /// Prompt positions per prefill pass of Core, 1 to `context_tokens`.
        pub(crate) prefill_chunk: usize,
        facts: EngineFacts,
    }

    impl GptOssModel {
        /// Loads `weights` with the metadata `artifacts` on `device`: what
        /// every load of Core reads first (the config, the served digest, the
        /// pinned tokenizer, harmony's markers and end tokens, the context),
        /// the catalog's pin ([`super::pinned`]), then x0ne Core's gpt-oss engine over the weights as published, its
        /// prompts fed in passes of `prefill_chunk` positions, refused before
        /// the engine unless 1 to the context served.
        pub fn load(
            artifacts: &ModelArtifacts,
            weights: &WeightFiles<'_>,
            device: &str,
            prefill_chunk: usize,
        ) -> anyhow::Result<Self> {
            let opened = Opened::of(artifacts, weights, device)?;
            if opened.arch != Architecture::GptOss {
                anyhow::bail!(
                    "the gpt-oss engine serves gpt_oss only, not {}",
                    opened.arch.name()
                );
            }
            super::pinned(&opened.digest_hex).map_err(anyhow::Error::msg)?;
            if !(1..=opened.context_tokens).contains(&prefill_chunk) {
                anyhow::bail!(
                    "--gpt-oss-prefill-chunk {prefill_chunk}: 1 to the context served, {}",
                    opened.context_tokens
                );
            }
            let config = GptOssConfig::from_json(&opened.config)?;
            let source = SliceSource::new(weights.index_json, &weights.files)?;
            let engine = GptOssEngine::load_from(
                config,
                &source,
                GptOssOptions {
                    chunk: prefill_chunk,
                    ..GptOssOptions::new(opened.context_tokens)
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
                tokenizer: opened.tokenizer,
                eos_ids: opened.eos_ids,
                token_table: stepped::TableCache::default(),
                digest_hex: opened.digest_hex,
                context_tokens: opened.context_tokens,
                prefill_chunk,
                facts,
            })
        }

        /// What the loaded engine says of itself.
        pub fn facts(&self) -> &EngineFacts {
            &self.facts
        }
    }

    /// x0ne Core's gpt-oss session as Engine's loop drives it: the host picks
    /// each token from the row Core reads back; Core picks none on the device.
    pub(crate) struct GptOssCoreSession<'e>(pub(crate) GptOssSession<'e>);

    impl LogitsSession for GptOssCoreSession<'_> {
        fn logits(&self) -> &[f32] {
            self.0.logits()
        }
        fn step(&mut self, token: u32) -> anyhow::Result<()> {
            Ok(self.0.step(token)?)
        }
        fn finish(self) -> anyhow::Result<()> {
            Ok(self.0.finish()?)
        }
    }

    impl LoadedModel for GptOssModel {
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
            let table = self
                .token_table
                .get(&self.tokenizer, &self.eos_ids, params)?;
            // A panic under this lock dropped its session: that drop zeroed the
            // client bytes and poisoned the engine, and `session` zeroes again
            // before the prompt's first position.
            let mut guard = self.engine.lock().unwrap_or_else(PoisonError::into_inner);
            let engine: &mut GptOssEngine = &mut guard;
            stepped::run_with_table(
                &self.tokenizer,
                &self.eos_ids,
                table,
                &req,
                params,
                sink,
                move |ids| Ok(GptOssCoreSession(engine.session(ids)?)),
            )
        }
        fn chat_prompt(&self, messages: &[crate::server::ChatMessage]) -> Prompt {
            core_chat_prompt(Architecture::GptOss, messages)
        }
        fn try_chat_prompt(
            &self,
            messages: &[crate::server::ChatMessage],
        ) -> anyhow::Result<Prompt> {
            core_try_chat_prompt(Architecture::GptOss, messages)
        }
        fn speaks_harmony(&self) -> bool {
            true
        }
        fn generate_harmony(
            &self,
            prompt: &Prompt,
            params: &GenerationParams,
            sink: &mut dyn TokenSink,
        ) -> anyhow::Result<crate::harmony::Answer> {
            let req = stepped::prepare(
                &self.tokenizer,
                prompt,
                params.max_tokens,
                self.context_tokens,
            )?;
            let mut guard = self.engine.lock().unwrap_or_else(PoisonError::into_inner);
            let engine: &mut GptOssEngine = &mut guard;
            crate::harmony::generate(
                &self.tokenizer,
                &self.eos_ids,
                &req,
                params,
                sink,
                move |ids| Ok(GptOssCoreSession(engine.session(ids)?)),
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
        /// The context, and the positions of one prefill pass of x0ne
        /// Core's gpt-oss engine, the server's option, whatever the prompt.
        fn serving_limits(&self) -> Option<(usize, usize)> {
            Some((self.context_tokens, self.prefill_chunk))
        }
        fn prefill_chunk_for(&self, _prompt_tokens: usize) -> Option<usize> {
            Some(self.prefill_chunk)
        }
    }
}
