//! `gpt-oss:20b` served by x0ne Core, end to end on a GPU: the catalog's
//! files, loaded as a server loads them, prompted in harmony
//! ([`crate::harmony`]) and answering as x0ne Core's own engine and the
//! published references say. Kept out of `core_backend::`, as
//! `ministral3_core_tests` is: `make core-gpu` runs every ignored test of that
//! module with the Qwen3 models alone. Run it alone, with the 14 GB of the
//! model:
//!
//! ```bash
//! X0NE_INFER_CORE_GPT_OSS_20B=/path/to/gpt-oss-20b \
//!   cargo test --release -p x0ne-infer --features cuda --lib \
//!   gpt_oss_core_tests:: -- --include-ignored --test-threads=1 --nocapture
//! ```
//!
//! The five golden prompts, their ids and the 16 greedy ids transformers
//! generated from each in f32 are `tests/arch/gpt_oss/harmony_golden.json`.
//! The test of the TD's server speaks HTTP over 127.0.0.1.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

use crate::backend::{GenerationParams, LoadedModel, PromptTooLong};
use crate::backends::Registry;
use crate::harmony::{Day, Effort};
use crate::model_spec::ModelArtifacts;
use crate::prompt::Prompt;
use crate::registry::catalog::Catalog;
use crate::server::ChatMessage;
use crate::stepped::LogitsSession;

/// The ids a greedy answer of each golden prompt is held to, Engine's and
/// x0ne Core's alike, at most.
const GREEDY: usize = 128;

fn golden() -> serde_json::Value {
    serde_json::from_str(include_str!("../tests/arch/gpt_oss/harmony_golden.json")).unwrap()
}

fn ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|i| u32::try_from(i.as_u64().unwrap()).unwrap())
        .collect()
}

fn messages(v: &serde_json::Value) -> Vec<ChatMessage> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|m| ChatMessage {
            role: m["role"].as_str().unwrap().into(),
            content: m["content"].as_str().unwrap().into(),
        })
        .collect()
}

/// The effort a golden prompt was rendered with: its `reasoning_effort`,
/// else the template's default.
fn effort(p: &serde_json::Value) -> Effort {
    p["kwargs"]
        .get("reasoning_effort")
        .map(|e| Effort::parse(e.as_str().unwrap()).unwrap())
        .unwrap_or(Effort::DEFAULT)
}

fn dir() -> PathBuf {
    dir_of("X0NE_INFER_CORE_GPT_OSS_20B")
}

fn dir_of(var: &str) -> PathBuf {
    PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var}")))
}

fn artifacts(d: &Path) -> ModelArtifacts {
    let read = |f: &str| crate::fsread::read_model_file(d, f).unwrap();
    ModelArtifacts {
        config_json: read("config.json"),
        tokenizer_json: read("tokenizer.json"),
    }
}

fn user(content: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: content.into(),
    }]
}

/// A question in harmony, at low effort, whose prompt is exactly `n` ids.
fn question_of(model: &crate::core_backend::GptOssModel, today: &Day, n: usize) -> Prompt {
    let asked = |t: &str| crate::harmony::prompt(&user(t), Effort::Low, today).unwrap();
    let count = |t: &str| {
        crate::prompt::encode(&model.tokenizer, &asked(t))
            .unwrap()
            .len()
    };
    let filler = "The river runs north past the old mill. ";
    let per = (count(&filler.repeat(20)) - count(&filler.repeat(10))) / 10;
    let mut reps = n / per;
    while count(&filler.repeat(reps)) > n {
        reps -= 1;
    }
    let mut text = filler.repeat(reps);
    for have in count(&text)..n {
        let piece = [" a", " b", "a", ".", " the"]
            .into_iter()
            .find(|p| count(&format!("{text}{p}")) == have + 1)
            .expect("a piece that adds one token");
        text.push_str(piece);
    }
    assert_eq!(count(&text), n);
    asked(&text)
}

/// A session that records the time of each step it is fed: a decode step,
/// the logits row of the next position read back.
struct Timed<S> {
    inner: S,
    steps: Rc<RefCell<Vec<f64>>>,
}

impl<S: LogitsSession> LogitsSession for Timed<S> {
    fn logits(&self) -> &[f32] {
        self.inner.logits()
    }
    fn step(&mut self, token: u32) -> anyhow::Result<()> {
        let t0 = Instant::now();
        let stepped = self.inner.step(token);
        self.steps.borrow_mut().push(t0.elapsed().as_secs_f64());
        stepped
    }
    fn finish(self) -> anyhow::Result<()> {
        self.inner.finish()
    }
}

/// What one greedy answer through Engine's loop was made of.
struct Greedy {
    /// The ids the session was opened on: the prompt as it reached Core.
    opened: Vec<u32>,
    /// The ids chosen, then the end token that stopped the loop, if one did.
    ids: Vec<u32>,
    /// Seconds of the session's opening: the prompt fed position by position.
    open_secs: f64,
    /// Seconds of each decode step.
    steps: Vec<f64>,
    /// Seconds of the whole answer, the opening included, as the loop ran it
    /// (its picks on the host among them).
    wall: f64,
}

/// The ids `model` answers `prompt` with, greedy, `n` at most: Engine's loop
/// (`stepped::run_written`) over x0ne Core's gpt-oss session, as
/// `GptOssModel` runs it, the end token apart as the loop hands it over.
fn greedy_ids(model: &crate::core_backend::GptOssModel, prompt: &Prompt, n: usize) -> Greedy {
    greedy_ids_past(model, prompt, n, &model.eos_ids)
}

/// [`greedy_ids`], ended by the ids of `eos` alone: none of them, an answer
/// goes on to `n` ids or the end of the context.
fn greedy_ids_past(
    model: &crate::core_backend::GptOssModel,
    prompt: &Prompt,
    n: usize,
    eos: &[u32],
) -> Greedy {
    let req = crate::stepped::prepare(&model.tokenizer, prompt, n, model.context_tokens).unwrap();
    let steps = Rc::new(RefCell::new(Vec::new()));
    let opened = RefCell::new((Vec::new(), 0.0));
    // A reader that panicked before leaves the lock poisoned and the engine usable.
    let mut guard = model
        .engine
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let engine: &mut x0ne_core_runtime::gpt_oss_engine::GptOssEngine = &mut guard;
    let timed = steps.clone();
    let record = &opened;
    let t0 = Instant::now();
    let (_, written) = crate::stepped::run_written(
        &model.tokenizer,
        eos,
        None,
        &req,
        &GenerationParams::greedy(n),
        &mut crate::backend::NoSink,
        move |ids: &[u32]| {
            let engine = engine;
            let t0 = Instant::now();
            let session = crate::core_backend::GptOssCoreSession(engine.session(ids)?);
            *record.borrow_mut() = (ids.to_vec(), t0.elapsed().as_secs_f64());
            Ok(Timed {
                inner: session,
                steps: timed,
            })
        },
    )
    .unwrap();
    let wall = t0.elapsed().as_secs_f64();
    let mut ids = written.ids.to_vec();
    ids.extend(written.end);
    let (opened, open_secs) = opened.take();
    let steps = steps.take();
    Greedy {
        opened,
        ids,
        open_secs,
        steps,
        wall,
    }
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s.get(s.len() / 2).copied().unwrap_or(f64::NAN)
}

/// The served path's load, once: the catalog's files (their served digest is
/// its pin), the registry's default backend, a model that speaks harmony and
/// serves one request at a time within a context of 8192 tokens, 128
/// positions per prefill pass; a chat template is never asked of it. Then a
/// question through the TD's server (`server::chat`, HTTP on 127.0.0.1): the
/// prompt harmony's, with the effort asked and the day of the signed start,
/// the answer split by channel, `reasoning_content` and `content`, each
/// opened against its commitment in the receipt, the effort signed, the
/// prompt commitment opened on the prompt rebuilt from the request and the
/// receipt alone, and x0ne-sdk's check of the whole answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "GPU: X0NE_INFER_CORE_GPT_OSS_20B"]
async fn gpt_oss_20b_is_served_as_a_server_loads_it_and_answers_through_the_tds_server() {
    use crate::receipt::{self, CommitmentKind};
    let d = dir();
    let catalog = Catalog::embedded();
    let entry = catalog.get("gpt-oss:20b").unwrap();
    let pin = entry.digest_sha256.clone().expect("a served digest");
    let weights = crate::shards::map_dir(&d).unwrap();
    let a = artifacts(&d);
    let t0 = Instant::now();
    let served =
        crate::model_spec::served_digest(&a.config_json, &a.tokenizer_json, &weights.as_files())
            .unwrap();
    println!(
        "MEASURE gpt-oss:20b served digest {served} in {:.1} s",
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(served, pin, "the files are not the catalog's");
    assert_eq!(entry.check_served_digest(&served), Ok(()));

    let key = crate::keys::test_released_key(vec![7u8; 32]);
    let backend = Registry::default()
        .get(crate::backends::DEFAULT)
        .expect("a default backend")
        .open(artifacts(&d), "cuda")
        .unwrap();
    assert_eq!(backend.name(), "core-gpt-oss");
    let t0 = Instant::now();
    let model = backend.load_files(&weights.as_files(), &key).unwrap();
    println!(
        "MEASURE gpt-oss:20b loaded in {:.1} s",
        t0.elapsed().as_secs_f64()
    );
    drop(weights);
    assert_eq!(model.model_digest_hex(), pin);
    assert_eq!(model.compute_device(), "cuda:0");
    assert_eq!(model.serving_limits(), Some((8192, 128)));
    assert_eq!(model.prefill_chunk_for(100), Some(128));
    assert_eq!(model.isolation(), crate::backend::Isolation::NONE_OF_IT);
    assert!(model.speaks_harmony());
    assert_eq!(
        crate::harmony::servable("gpt-oss:20b", model.as_ref()),
        Ok(())
    );
    let refused = model
        .try_chat_prompt(&user("hi"))
        .expect_err("harmony's prompt is the server's");
    assert!(
        refused
            .downcast_ref::<crate::backend::ChatRefused>()
            .is_some(),
        "{refused:#}"
    );
    // A plain text, as a cloud TD's warm-up asks of any model: answered.
    let (_, (p, c)) = model
        .generate(&Prompt::text("Hello"), 4)
        .expect("the warm-up's plain text");
    assert!(p > 0 && c > 0, "{p} {c}");

    let tokenizer =
        crate::prompt::text_only(tokenizers::Tokenizer::from_bytes(&a.tokenizer_json).unwrap());
    let question = "What is the capital of France? Answer in one word.";
    let addr =
        crate::server::tests::spawn_serving_under(model, crate::server::tests::short_tick(), 1024)
            .await;
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": question}],
        "reasoning_effort": "low",
        "max_completion_tokens": 512,
    });
    let t0 = Instant::now();
    let r = reqwest::Client::new()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&body)
        .send()
        .await
        .unwrap();
    let status = r.status().as_u16();
    let text = r.text().await.unwrap();
    let took = t0.elapsed().as_secs_f64();
    assert_eq!(status, 200, "{text}");
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    let message = &v["choices"][0]["message"];
    let content = message["content"].as_str().unwrap().to_string();
    let reasoning = message["reasoning_content"].as_str().unwrap().to_string();
    println!(
        "MEASURE gpt-oss:20b through the TD's server in {took:.2} s, usage {}, finish {}: \
         reasoning {reasoning:?} content {content:?}",
        v["usage"], v["choices"][0]["finish_reason"]
    );
    assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
    assert_eq!(message["reasoning"], reasoning.as_str(), "{v}");
    assert!(!reasoning.is_empty(), "the analysis channel: {v}");
    assert!(content.contains("Paris"), "{v}");
    assert!(!content.contains("<|"), "no marker is text: {v}");

    let rcpt: receipt::InferenceReceipt =
        serde_json::from_value(v["x0ne"]["receipt"].clone()).unwrap();
    let opening: receipt::CommitmentOpening =
        serde_json::from_value(v["x0ne"]["opening"].clone()).unwrap();
    assert!(receipt::verify_signed(&rcpt));
    assert_eq!(rcpt.model_digest_hex, pin);
    assert_eq!(rcpt.compute_device, "cuda:0");
    assert!(receipt::verify_commitment(
        CommitmentKind::Output,
        &rcpt.output_commitment_hex,
        &opening,
        &content
    ));
    assert!(receipt::verify_commitment(
        CommitmentKind::Reasoning,
        rcpt.reasoning_commitment_hex
            .as_deref()
            .expect("always committed"),
        &opening,
        &reasoning
    ));
    assert_eq!(rcpt.reasoning_effort, Some(Effort::Low));
    let day = Day::of_unix(rcpt.execution.started_at_unix);
    let rebuilt = crate::harmony::prompt(&user(question), Effort::Low, &day).unwrap();
    assert!(receipt::verify_commitment(
        CommitmentKind::Prompt,
        &rcpt.prompt_commitment_hex,
        &opening,
        rebuilt.as_str()
    ));
    let prompt_ids = crate::prompt::encode(&tokenizer, &rebuilt).unwrap();
    assert_eq!(rcpt.prompt_tokens as usize, prompt_ids.len());
    assert_eq!(v["usage"]["prompt_tokens"], prompt_ids.len());

    let key_hex = v["x0ne"]["receipt"]["session_public_key_hex"]
        .as_str()
        .unwrap();
    let session_key: [u8; 32] = (0..32)
        .map(|i| u8::from_str_radix(&key_hex[2 * i..2 * i + 2], 16).unwrap())
        .collect::<Vec<u8>>()
        .try_into()
        .unwrap();
    let checked =
        x0ne_sdk::receipt::check_answer(text.as_bytes(), &session_key, Some(pin.as_str()))
            .expect("x0ne-sdk checks the answer");
    assert_eq!(checked.text, content);
    assert_eq!(checked.reasoning.as_deref(), Some(reasoning.as_str()));
    assert_eq!(checked.signed["reasoning_effort"], "low");
}

/// The ids, not only the text: x0ne Core's gpt-oss session driven by Engine's
/// loop as `GptOssModel` drives it. Each golden prompt, rendered in harmony
/// and tokenized as the model tokenizes it, opens the session on the
/// reference's ids; Engine's greedy ids (the end token included) are those of
/// x0ne Core's own `greedy` on the same engine, bit for bit, the first 16
/// those transformers generated in f32; every client region of the arena
/// reads zero after each answer. The context served is 8192 tokens, the
/// prompt and the completion together: a prompt of 8191 is answered with its
/// one token, one of 8192 refused before the engine, and the first answer is
/// the same after both. Times printed: the
/// prompt's positions, the decode steps of Engine's loop (each reads a
/// logits row back) and those of Core's `greedy` (each reads an argmax).
#[test]
#[ignore = "GPU: X0NE_INFER_CORE_GPT_OSS_20B"]
fn gpt_oss_20b_greedy_ids_are_cores_bit_for_bit_and_the_references() {
    let d = dir();
    let weights = crate::shards::map_dir(&d).unwrap();
    let files = weights.as_files();
    let model = crate::core_backend::GptOssModel::load(
        &artifacts(&d),
        &files,
        "cuda",
        crate::core_backend::GPT_OSS_PREFILL_CHUNK,
    )
    .unwrap();
    assert_eq!(model.context_tokens, 8192);
    assert_eq!(model.engine.lock().unwrap().max_ctx(), 8192);
    println!("MEASURE gpt-oss:20b engine {}", model.facts().decode);
    let g = golden();
    let today = Day::parse(g["date_pinned"].as_str().unwrap()).unwrap();
    let (mut equal, mut published) = (0usize, 0usize);
    let mut first = None;
    let (mut engine_steps, mut core_steps) = (Vec::new(), Vec::new());
    let (mut decode_secs, mut decoded) = (0f64, 0usize);
    for p in g["prompts"].as_array().unwrap() {
        let name = p["name"].as_str().unwrap();
        let prompt = crate::harmony::prompt(&messages(&p["messages"]), effort(p), &today).unwrap();
        let want_prompt = ids(&p["ids"]);
        assert_eq!(
            crate::prompt::encode(&model.tokenizer, &prompt).unwrap(),
            want_prompt,
            "{name}: the prompt's ids"
        );
        let got = greedy_ids(&model, &prompt, GREEDY);
        assert_eq!(
            got.opened, want_prompt,
            "{name}: the ids the session opened on"
        );
        let mut guard = model.engine.lock().unwrap();
        assert!(
            guard.client_data_is_zero().unwrap(),
            "{name}: a client region holds a byte after Engine's answer"
        );
        let (core, secs) = guard.greedy(&want_prompt, GREEDY, &model.eos_ids).unwrap();
        assert!(guard.client_data_is_zero().unwrap());
        drop(guard);
        let same = got
            .ids
            .iter()
            .zip(&core)
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "MEASURE gpt-oss:20b {name}: {} prompt ids opened in {:.3} s; engine {} ids, core {} ids, \
             {same} equal from the first; decode median {:.3} ms engine, {:.3} ms core",
            got.opened.len(),
            got.open_secs,
            got.ids.len(),
            core.len(),
            median(&got.steps) * 1e3,
            median(&secs) * 1e3
        );
        assert_eq!(got.ids, core, "{name}: Engine's greedy ids are not Core's");
        equal += got.ids.len();
        let reference = ids(&p["greedy_ids"]);
        assert_eq!(reference.len(), 16);
        assert_eq!(
            &got.ids[..16],
            &reference[..],
            "{name}: not the published ids"
        );
        published += 16;
        decode_secs += got.wall - got.open_secs;
        decoded += got.steps.len();
        engine_steps.extend(got.steps);
        core_steps.extend(secs);
        if first.is_none() {
            first = Some((prompt, got.ids));
        }
    }
    let (e, c) = (median(&engine_steps), median(&core_steps));
    println!(
        "MEASURE gpt-oss:20b {equal} ids equal to Core's greedy, {published} of 80 published ids; \
         decode over {} steps: engine step median {:.3} ms ({:.1} tok/s), engine loop {:.1} tok/s \
         ({decoded} steps in {decode_secs:.2} s), core greedy median {:.3} ms ({:.1} tok/s)",
        engine_steps.len(),
        e * 1e3,
        1.0 / e,
        decoded as f64 / decode_secs,
        c * 1e3,
        1.0 / c
    );

    // The context served: 8192 tokens. One token under it, the last position
    // is answered; at it, the prompt is refused before the engine.
    let context = 8192;
    let t0 = Instant::now();
    let last = model
        .generate_with(
            &question_of(&model, &today, context - 1),
            &GenerationParams::greedy(8),
        )
        .unwrap();
    println!(
        "MEASURE gpt-oss:20b prompt of {} tokens: {} token(s) in {:.2} s",
        last.prompt_tokens,
        last.completion_tokens,
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(
        (last.prompt_tokens as usize, last.completion_tokens),
        (context - 1, 1),
        "the last position of the context served, and no more"
    );
    let refused = model
        .generate_with(
            &question_of(&model, &today, context),
            &GenerationParams::greedy(8),
        )
        .expect_err("a prompt of the whole context");
    assert!(
        refused.downcast_ref::<PromptTooLong>().is_some(),
        "{refused:#}"
    );
    assert!(model.engine.lock().unwrap().client_data_is_zero().unwrap());
    let (prompt, ids) = first.unwrap();
    assert_eq!(
        greedy_ids(&model, &prompt, GREEDY).ids,
        ids,
        "the answer changed after the long prompts"
    );
}

/// SECURITY: the published files with one byte added to config.json, still
/// the same JSON, are another served digest: refused by name, no engine
/// loaded. A failure: a gpt-oss served under a digest the catalog lacks.
#[test]
#[ignore = "GPU: X0NE_INFER_CORE_GPT_OSS_20B"]
fn gpt_oss_20b_with_another_config_is_not_loaded() {
    let d = dir();
    let weights = crate::shards::map_dir(&d).unwrap();
    let mut other = artifacts(&d);
    other.config_json.push(b'\n');
    let why = crate::core_backend::GptOssModel::load(
        &other,
        &weights.as_files(),
        "cuda",
        crate::core_backend::GPT_OSS_PREFILL_CHUNK,
    )
    .err()
    .expect("an unpinned gpt-oss was loaded");
    assert!(why.to_string().starts_with("gpt-oss: "), "{why:#}");
}

/// A reader that panics, then one that leaves, at the third piece of the answer
/// to `prompt`: after each, and after every whole answer, the client regions
/// read zero, and the answer is the one before.
fn nothing_is_kept_of_a_reader_that_panics_or_leaves(
    model: &crate::core_backend::GptOssModel,
    prompt: &Prompt,
) {
    use std::ops::ControlFlow;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::PoisonError;
    struct Third {
        seen: usize,
        panics: bool,
    }
    impl crate::backend::TokenSink for Third {
        fn started(&mut self) -> ControlFlow<()> {
            ControlFlow::Continue(())
        }
        fn delta(&mut self, _: &str) -> ControlFlow<()> {
            self.seen += 1;
            match self.seen {
                3 if self.panics => panic!("a reader panicked"),
                3 => ControlFlow::Break(()),
                _ => ControlFlow::Continue(()),
            }
        }
    }
    let params = GenerationParams::greedy(64);
    let zero = |at: &str| {
        let engine = model.engine.lock().unwrap_or_else(PoisonError::into_inner);
        assert!(engine.client_data_is_zero().unwrap(), "{at}: a client byte");
    };
    let whole = || {
        let a = model
            .generate_harmony(prompt, &params, &mut crate::backend::NoSink)
            .unwrap();
        (
            a.channels().reasoning().to_string(),
            a.channels().content().to_string(),
        )
    };
    let first = whole();
    zero("a whole answer");
    for panics in [true, false] {
        let mut reader = Third { seen: 0, panics };
        let ended = catch_unwind(AssertUnwindSafe(|| {
            model.generate_harmony(prompt, &params, &mut reader)
        }));
        assert_eq!(reader.seen, 3, "the reader did not reach its third piece");
        assert_eq!(ended.is_err(), panics);
        assert!(!matches!(ended, Ok(Ok(_))), "an answer without its reader");
        zero(if panics { "a panic" } else { "a reader gone" });
        assert_eq!(whole(), first, "the answer after it changed");
        zero("the answer after it");
    }
}

/// SECURITY: a harmony request whose reader panics or leaves in the middle of
/// its answer, through the path the server takes
/// ([`LoadedModel::generate_harmony`]), leaves no client byte in the arena of
/// x0ne Core's engine, and the answer after it is the one before. A failure:
/// a request's K/V, rows or ids kept on the card for the next caller.
#[test]
#[ignore = "GPU: X0NE_INFER_CORE_GPT_OSS_20B"]
fn gpt_oss_20b_keeps_no_client_byte_of_a_harmony_request_that_panics_or_leaves() {
    let d = dir();
    let weights = crate::shards::map_dir(&d).unwrap();
    let model = crate::core_backend::GptOssModel::load(
        &artifacts(&d),
        &weights.as_files(),
        "cuda",
        crate::core_backend::GPT_OSS_PREFILL_CHUNK,
    )
    .unwrap();
    let today = Day::parse("2026-12-18").unwrap();
    let asked = user("Name the largest planet of the solar system.");
    let prompt = crate::harmony::prompt(&asked, Effort::Low, &today).unwrap();
    nothing_is_kept_of_a_reader_that_panics_or_leaves(&model, &prompt);
}

/// SECURITY: `gpt-oss:120b` at the edges of the context served, 8192 tokens,
/// its client regions read zero after each request: a prompt of 8191 ids
/// answered with its one token, one of 8192 refused before the engine, an
/// answer that takes every position left, past every end token, a reader that
/// panics or leaves on a prompt past the 2048 tokens served before, and a
/// short answer the same after all of them. A failure: a longer context that
/// keeps a byte, or that answers one position too far or too few.
#[test]
#[ignore = "GPU: X0NE_INFER_CORE_GPT_OSS_120B, one H100 80GB"]
fn gpt_oss_120b_keeps_its_bounds_and_no_client_byte_at_8192_tokens() {
    let d = dir_of("X0NE_INFER_CORE_GPT_OSS_120B");
    let weights = crate::shards::map_dir(&d).unwrap();
    let model = crate::core_backend::GptOssModel::load(
        &artifacts(&d),
        &weights.as_files(),
        "cuda",
        crate::core_backend::GPT_OSS_PREFILL_CHUNK,
    )
    .unwrap();
    let context = 8192;
    assert_eq!(model.context_tokens, context);
    let zero = |at: &str| {
        let engine = model
            .engine
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(engine.client_data_is_zero().unwrap(), "{at}: a client byte");
    };
    let today = Day::parse("2026-12-18").unwrap();
    let short = question_of(&model, &today, 100);
    let first = greedy_ids(&model, &short, 64).ids;
    zero("a short answer");

    let last = model
        .generate_with(
            &question_of(&model, &today, context - 1),
            &GenerationParams::greedy(8),
        )
        .unwrap();
    assert_eq!(
        (last.prompt_tokens as usize, last.completion_tokens),
        (context - 1, 1),
        "the last position of the context served, and no more"
    );
    zero("a prompt one token under the context");
    let refused = model
        .generate_with(
            &question_of(&model, &today, context),
            &GenerationParams::greedy(8),
        )
        .expect_err("a prompt of the whole context");
    assert!(
        refused.downcast_ref::<PromptTooLong>().is_some(),
        "{refused:#}"
    );
    zero("a prompt refused");

    let left = 512;
    let filled = greedy_ids_past(
        &model,
        &question_of(&model, &today, context - left),
        context,
        &[],
    );
    println!(
        "MEASURE gpt-oss:120b {} prompt ids opened in {:.2} s, then {} ids to the end of the context, \
         decode median {:.3} ms",
        filled.opened.len(),
        filled.open_secs,
        filled.ids.len(),
        median(&filled.steps) * 1e3
    );
    assert_eq!(filled.ids.len(), left, "an answer that fills the context");
    zero("an answer that fills the context");

    nothing_is_kept_of_a_reader_that_panics_or_leaves(&model, &question_of(&model, &today, 3000));
    assert_eq!(
        greedy_ids(&model, &short, 64).ids,
        first,
        "the short answer changed after the long ones"
    );
    zero("the short answer again");
}

/// The rules every backend passes (`crate::conformance`), on the catalog's
/// files loaded through `--backend core`, with two harmony prompts: an answer
/// does not change after another prompt, a shared prefix, a sampled answer, a
/// request cancelled or panicking mid-way, nor when two arrive at once.
#[test]
#[ignore = "GPU: X0NE_INFER_CORE_GPT_OSS_20B"]
fn gpt_oss_20b_passes_the_conformance_rules() {
    let d = dir();
    let weights = crate::shards::map_dir(&d).unwrap();
    let today = Day::parse("2026-12-18").unwrap();
    let ask = |q: &str| crate::harmony::prompt(&user(q), Effort::Low, &today).unwrap();
    let key = crate::keys::test_released_key(vec![7u8; 32]);
    let r = crate::conformance::check(
        &crate::core_backend::CoreEntry,
        artifacts(&d),
        &weights.as_files(),
        "cuda",
        &key,
        |_| crate::conformance::Probe {
            prompts: [
                ask("Name the largest planet of the solar system."),
                ask("Write one sentence about rivers."),
            ],
            max_tokens: 8,
        },
    );
    assert_eq!(r, Ok(()));
}

/// The served path's speed at one prefill chunk, for the kit that measures an H100 (no
/// threshold here): the model loaded as a server loads it, its prompts fed in passes of
/// `X0NE_INFER_BENCH_CHUNK` positions (default `GPT_OSS_PREFILL_CHUNK`), behind the TD's server
/// (`server::chat`, HTTP on 127.0.0.1). For each length N of `X0NE_INFER_BENCH_LENGTHS` (default
/// 1000,2047): a question whose harmony prompt is exactly N tokens, its text the ordinary ids
/// of the speed prompt of N tokens in `X0NE_INFER_BENCH_SPEED` (x0ne Core's kit,
/// make-speed-prompts.py), cut to fit, answered with one token: the time of the request, 1 warm-up
/// then the median of 3. Then the decode: a short question answered with up to 256 tokens, its
/// tokens past the first over its time past the one-token answer's. The model is
/// `X0NE_INFER_BENCH_MODEL` (default `X0NE_INFER_CORE_GPT_OSS_20B`); with `X0NE_INFER_BENCH_OUT`, the
/// rows are written there as served-chunk<C>-<model directory>.json. One chunk per process: two
/// engines of the 120b do not fit one H100.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "GPU: X0NE_INFER_BENCH_SPEED and a gpt-oss model"]
async fn gpt_oss_served_time_to_first_token_and_decode_at_one_prefill_chunk() {
    use crate::harmony::Day;
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let d =
        PathBuf::from(env("X0NE_INFER_BENCH_MODEL").unwrap_or_else(|| dir().display().to_string()));
    let chunk: usize = env("X0NE_INFER_BENCH_CHUNK")
        .map(|v| v.parse().expect("X0NE_INFER_BENCH_CHUNK: a number"))
        .unwrap_or(crate::core_backend::GPT_OSS_PREFILL_CHUNK);
    let lengths: Vec<usize> = env("X0NE_INFER_BENCH_LENGTHS")
        .unwrap_or_else(|| "1000,2047".into())
        .split(',')
        .map(|v| v.trim().parse().expect("X0NE_INFER_BENCH_LENGTHS: numbers"))
        .collect();
    let speed: serde_json::Value = serde_json::from_slice(
        &std::fs::read(env("X0NE_INFER_BENCH_SPEED").expect("set X0NE_INFER_BENCH_SPEED")).unwrap(),
    )
    .unwrap();
    let a = artifacts(&d);
    let tokenizer =
        crate::prompt::text_only(tokenizers::Tokenizer::from_bytes(&a.tokenizer_json).unwrap());
    let weights = crate::shards::map_dir(&d).unwrap();
    let key = crate::keys::test_released_key(vec![7u8; 32]);
    let backend = crate::core_backend::open_engine_with(
        artifacts(&d),
        "cuda",
        crate::core_backend::CoreEngine::One,
        chunk,
    )
    .unwrap();
    let t0 = Instant::now();
    let model = backend.load_files(&weights.as_files(), &key).unwrap();
    let load_s = t0.elapsed().as_secs_f64();
    drop(weights);
    assert_eq!(model.prefill_chunk_for(1), Some(chunk));
    let (context, _) = model.serving_limits().unwrap();
    println!(
        "MEASURE served {}: loaded in {load_s:.1} s, context {context}, prefill chunk {chunk}",
        d.display()
    );
    // The day the server will sign, so the token count below is the one it writes.
    let day = Day::of_unix(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs(),
    );
    let count = |content: &str| {
        let p = crate::harmony::prompt(&user(content), Effort::Low, &day).unwrap();
        crate::prompt::encode(&tokenizer, &p).unwrap().len()
    };
    let addr =
        crate::server::tests::spawn_serving_under(model, crate::server::tests::short_tick(), 1024)
            .await;
    let client = reqwest::Client::new();
    // (seconds, prompt tokens, completion tokens) of one request.
    let ask = |content: String, max: usize| {
        let client = client.clone();
        async move {
            let body = serde_json::json!({
                "messages": [{"role": "user", "content": content}],
                "reasoning_effort": "low",
                "max_completion_tokens": max,
            });
            let t0 = Instant::now();
            let r = client
                .post(format!("http://{addr}/v1/chat/completions"))
                .json(&body)
                .send()
                .await
                .unwrap();
            let status = r.status().as_u16();
            let text = r.text().await.unwrap();
            let took = t0.elapsed().as_secs_f64();
            assert_eq!(status, 200, "{text}");
            let v: serde_json::Value = serde_json::from_str(&text).unwrap();
            let usage = |k: &str| v["usage"][k].as_u64().unwrap() as usize;
            (took, usage("prompt_tokens"), usage("completion_tokens"))
        }
    };
    let mut rows = Vec::new();
    for &n in &lengths {
        let row = speed["ttft"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["tokens"].as_u64() == Some(n as u64))
            .unwrap_or_else(|| panic!("no prompt of {n} tokens in X0NE_INFER_BENCH_SPEED"));
        let ordinary: Vec<u32> = ids(&row["ids"])
            .into_iter()
            .filter(|&t| t < 199_998)
            .collect();
        let text = |k: usize| tokenizer.decode(&ordinary[..k], false).unwrap();
        // The most ordinary ids whose harmony prompt holds at most N tokens, then one-token
        // words until N.
        let (mut lo, mut hi) = (0, ordinary.len());
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if count(&text(mid)) <= n {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let mut content = text(lo);
        while count(&content) < n {
            content.push_str(" x");
        }
        let tokens = count(&content);
        let mut secs = Vec::new();
        let mut served = 0;
        for i in 0..4 {
            let (s, p, c) = ask(content.clone(), 1).await;
            assert_eq!(c, 1);
            served = p;
            if i > 0 {
                secs.push(s);
            }
        }
        let ttft = median(&secs);
        println!(
            "MEASURE served ttft chunk {chunk}: {tokens} prompt tokens (server {served}), {:.3} s median of 3 ({:.3}-{:.3})",
            ttft,
            secs.iter().cloned().fold(f64::INFINITY, f64::min),
            secs.iter().cloned().fold(0.0, f64::max)
        );
        rows.push(
            serde_json::json!({"tokens": tokens, "server_prompt_tokens": served,
            "ttft_s": ttft, "runs_s": secs}),
        );
    }
    let question = "Write a long, detailed history of Paris, century by century.".to_string();
    let mut rates = Vec::new();
    let mut last = (0.0, 0);
    for i in 0..4 {
        let (first, _, _) = ask(question.clone(), 1).await;
        let (whole, _, c) = ask(question.clone(), 256).await;
        if i > 0 && c > 1 {
            rates.push((c - 1) as f64 / (whole - first));
        }
        last = (whole, c);
    }
    let rate = median(&rates);
    println!(
        "MEASURE served decode chunk {chunk}: {rate:.1} tok/s median of {} (last answer {} tokens in {:.2} s)",
        rates.len(),
        last.1,
        last.0
    );
    if let Some(out) = env("X0NE_INFER_BENCH_OUT") {
        let name = d.file_name().unwrap().to_string_lossy().to_string();
        let doc = serde_json::json!({"model": name, "prefill_chunk": chunk, "context": context,
            "load_s": load_s, "ttft": rows, "decode_tok_s": rate, "decode_runs": rates});
        let path = PathBuf::from(out).join(format!("served-chunk{chunk}-{name}.json"));
        std::fs::write(&path, format!("{doc:#}\n")).unwrap();
    }
}
