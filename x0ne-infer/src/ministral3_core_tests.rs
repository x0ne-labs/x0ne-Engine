//! `ministral3:14b` served by x0ne Core, end to end on a GPU: the catalog's
//! files, loaded as a server loads them, prompted with the family's template
//! and answering as x0ne Core's own references say. Kept out of
//! `core_backend::`: `make core-gpu` runs every ignored test of that module
//! with the Qwen3 models alone. Run it alone, with the 28 GB of the model:
//!
//! ```bash
//! X0NE_INFER_CORE_MINISTRAL3_14B=/path/to/ministral3/14b \
//!   cargo test --release -p x0ne-infer --features cuda --lib \
//!   ministral3_core_tests:: -- --include-ignored --test-threads=1 --nocapture
//! ```

use std::path::{Path, PathBuf};

use crate::backend::{GenerationParams, LoadedModel, PromptTooLong};
use crate::backends::Registry;
use crate::model_spec::ModelArtifacts;
use crate::prompt::Prompt;
use crate::registry::catalog::Catalog;
use crate::server::ChatMessage;

/// The question of x0ne Core's short reference sequence.
const QUESTION: &str = "Explain how a CPU cache works.";

/// Its ids in x0ne Core's references (`refs/prompts/ministral3/short.ids.json`,
/// the first 11): `<s>[INST]`, the question, `[/INST]`.
const CORE_PROMPT: [u32; 11] = [1, 3, 2763, 44122, 2606, 1261, 24861, 15009, 6113, 1046, 4];

/// The first greedy token after that prompt in x0ne Core's frozen reference
/// (`refs/ministral3-14b/manifest.json`: its CPU oracle in f32, all 40 layers).
const CORE_FIRST_TOKEN: u32 = 1065;

/// The first 32 greedy tokens after that prompt from x0ne Core's own engine on
/// the GPU (its `tests/m1_model.rs`, `session_and_device_greedy_equal_engine_greedy`,
/// the code of the copy `b48db04f8138` on an RTX 5090, 2026-12-12), the first of
/// them the reference's.
const CORE_GREEDY: [u32; 32] = [
    1065, 1603, 81038, 15009, 1438, 1395, 1261, 3709, 1044, 43398, 3421, 1642, 6628, 6240, 2396,
    1278, 1603, 81038, 1319, 62082, 52453, 19658, 9047, 1321, 1603, 10860, 6628, 1319, 90292, 9047,
    1455, 21888,
];

/// A session that records each token it is fed, or picks on the device.
struct Recording<S> {
    inner: S,
    seen: std::rc::Rc<std::cell::RefCell<Vec<u32>>>,
}

impl<S: crate::stepped::LogitsSession> crate::stepped::LogitsSession for Recording<S> {
    fn logits(&self) -> &[f32] {
        self.inner.logits()
    }
    fn step(&mut self, token: u32) -> anyhow::Result<()> {
        self.seen.borrow_mut().push(token);
        self.inner.step(token)
    }
    fn finish(self) -> anyhow::Result<()> {
        self.inner.finish()
    }
    fn picks_on_device(&self, rule: crate::stepped::DevicePick) -> bool {
        self.inner.picks_on_device(rule)
    }
    fn next_on_device(
        &mut self,
        rule: crate::stepped::DevicePick,
        budget: usize,
    ) -> anyhow::Result<u32> {
        let t = self.inner.next_on_device(rule, budget)?;
        self.seen.borrow_mut().push(t);
        Ok(t)
    }
}

/// The ids `model` answers `prompt` with, greedy, `n` at most: the Engine's
/// loop (`stepped::run`) over Core's session, as `CoreModel` runs it,
/// recorded as they come.
fn greedy_ids(model: &crate::core_backend::CoreModel, prompt: &Prompt, n: usize) -> Vec<u32> {
    let req = crate::stepped::prepare(&model.tokenizer, prompt, n, model.context_tokens).unwrap();
    let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let mut guard = model.engine.lock().unwrap();
    let engine: &mut x0ne_core_runtime::engine::Engine = &mut guard;
    let recorded = seen.clone();
    crate::stepped::run(
        &model.tokenizer,
        &model.eos_ids,
        &req,
        &GenerationParams::greedy(n),
        &mut crate::backend::NoSink,
        move |ids: &[u32]| {
            Ok(Recording {
                inner: crate::core_backend::CoreSession::Stepping(engine.session(ids)?),
                seen: recorded,
            })
        },
    )
    .unwrap();
    seen.take()
}

fn dir() -> PathBuf {
    let var = "X0NE_INFER_CORE_MINISTRAL3_14B";
    PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var}")))
}

fn artifacts(d: &Path) -> ModelArtifacts {
    let read = |f: &str| crate::fsread::read_model_file(d, f).unwrap();
    ModelArtifacts {
        config_json: read("config.json"),
        tokenizer_json: read("tokenizer.json"),
    }
}

fn ask(model: &dyn LoadedModel, system: Option<&str>, question: &str) -> Prompt {
    let mut messages = Vec::new();
    if let Some(s) = system {
        messages.push(ChatMessage {
            role: "system".into(),
            content: s.into(),
        });
    }
    messages.push(ChatMessage {
        role: "user".into(),
        content: question.into(),
    });
    model.chat_prompt(&messages)
}

/// The whole path, once: the files are the catalog's (their served digest is
/// its pin), the registry's default backend loads them, the context served is
/// 16 384 tokens, the question of x0ne Core's reference gets the reference's
/// prompt ids and its answer starts with x0ne Core's tokens; a caller's system
/// message is written, none is added; a prompt is refused at the context
/// served and answered one token under it; the conformance suite passes.
#[test]
#[ignore = "GPU: X0NE_INFER_CORE_MINISTRAL3_14B"]
fn ministral3_14b_answers_as_cores_reference() {
    let d = dir();
    let catalog = Catalog::embedded();
    let entry = catalog.get("ministral3:14b").unwrap();
    let pin = entry.digest_sha256.clone().expect("a served digest");
    let weights = crate::shards::map_dir(&d).unwrap();
    let files = weights.as_files();
    let a = artifacts(&d);
    let t0 = std::time::Instant::now();
    let served =
        crate::model_spec::served_digest(&a.config_json, &a.tokenizer_json, &files).unwrap();
    println!(
        "MEASURE ministral3:14b served digest {served} in {:.1} s",
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(served, pin, "the files are not the catalog's");
    assert_eq!(entry.check_served_digest(&served), Ok(()));

    let tokenizer =
        crate::prompt::text_only(tokenizers::Tokenizer::from_bytes(&a.tokenizer_json).unwrap());
    let key = crate::keys::test_released_key(vec![7u8; 32]);
    {
        let registry = Registry::default();
        let backend = registry
            .get(crate::backends::DEFAULT)
            .expect("a default backend")
            .open(artifacts(&d), "cuda")
            .unwrap();
        assert_eq!(backend.name(), "core-ministral3");
        let t0 = std::time::Instant::now();
        let model = backend.load_files(&files, &key).unwrap();
        println!(
            "MEASURE ministral3:14b loaded in {:.1} s",
            t0.elapsed().as_secs_f64()
        );
        assert_eq!(model.model_digest_hex(), pin);
        assert_eq!(model.compute_device(), "cuda:0");
        assert_eq!(model.serving_limits(), Some((16_384, 512)));

        // What the release's template refuses, the loaded model refuses: a
        // ChatRefused, which the server answers 400, before any prompt.
        let refused = model
            .try_chat_prompt(&[
                ChatMessage {
                    role: "user".into(),
                    content: "a".into(),
                },
                ChatMessage {
                    role: "assistant".into(),
                    content: String::new(),
                },
                ChatMessage {
                    role: "user".into(),
                    content: "b".into(),
                },
            ])
            .expect_err("an empty assistant turn");
        assert!(
            refused
                .downcast_ref::<crate::backend::ChatRefused>()
                .is_some(),
            "{refused:#}"
        );

        // The reference's question: the reference's prompt, then its tokens.
        let prompt = ask(model.as_ref(), None, QUESTION);
        assert_eq!(prompt.as_str(), format!("<s>[INST]{QUESTION}[/INST]"));
        let ids = crate::prompt::encode(&tokenizer, &prompt).unwrap();
        assert_eq!(ids, CORE_PROMPT, "not the ids of x0ne Core's reference");
        let one = model
            .generate_with(&prompt, &GenerationParams::greedy(1))
            .unwrap();
        assert_eq!((one.prompt_tokens, one.completion_tokens), (11, 1));
        assert_eq!(
            one.text.as_str(),
            tokenizer.decode(&[CORE_FIRST_TOKEN], true).unwrap(),
            "the first token is not the reference's"
        );
        assert_eq!(CORE_GREEDY[0], CORE_FIRST_TOKEN);
        let t0 = std::time::Instant::now();
        let answer = model
            .generate_with(&prompt, &GenerationParams::greedy(CORE_GREEDY.len()))
            .unwrap();
        let took = t0.elapsed().as_secs_f64();
        println!(
            "MEASURE ministral3:14b {} tokens after {} in {took:.2} s: {:?}",
            answer.completion_tokens,
            answer.prompt_tokens,
            answer.text.as_str()
        );
        assert_eq!(answer.completion_tokens as usize, CORE_GREEDY.len());
        assert_eq!(
            answer.text.as_str(),
            tokenizer.decode(&CORE_GREEDY, true).unwrap(),
            "the answer does not start with x0ne Core's tokens"
        );
        // A longer answer, for the record: it ends on </s> or at its budget.
        let long = model
            .generate_with(&prompt, &GenerationParams::greedy(256))
            .unwrap();
        println!(
            "MEASURE ministral3:14b answer of {} tokens (stopped by its end token: {}): {:?}",
            long.completion_tokens,
            long.completion_tokens < 256,
            long.text.as_str()
        );
        assert!(long.text.as_str().starts_with(answer.text.as_str()));
        assert!(
            !long.text.as_str().contains("</s>"),
            "the end token is not text"
        );

        // A caller's system message is the only one: written as the template writes it.
        let with = ask(model.as_ref(), Some("Answer in French."), QUESTION);
        assert_eq!(
            with.as_str(),
            format!("<s>[SYSTEM_PROMPT]Answer in French.[/SYSTEM_PROMPT][INST]{QUESTION}[/INST]")
        );
        let with_ids = crate::prompt::encode(&tokenizer, &with).unwrap();
        assert_eq!((with_ids[0], with_ids[1]), (1, 17));
        let french = model
            .generate_with(&with, &GenerationParams::greedy(32))
            .unwrap();
        println!(
            "MEASURE ministral3:14b with a system message, {} tokens: {:?}",
            french.completion_tokens,
            french.text.as_str()
        );
        assert_ne!(french.text.as_str(), answer.text.as_str());

        // The context served: 16 384 tokens. One token under it, the last position is
        // answered; at it, the prompt is refused before the device.
        let filler = "The river runs north past the old mill. ";
        let context = 16_384;
        let grown = |n_text: usize| -> (Prompt, usize) {
            let p = ask(model.as_ref(), None, &filler.repeat(n_text));
            let n = crate::prompt::encode(&tokenizer, &p).unwrap().len();
            (p, n)
        };
        let (_, per) = {
            let (_, a) = grown(10);
            let (_, b) = grown(20);
            ((), (b - a) / 10)
        };
        let mut reps = context / per;
        while grown(reps).1 >= context {
            reps -= 1;
        }
        // Grow by one token at a time up to context - 1 tokens exactly: each step takes the
        // first of a few short pieces that adds one token.
        let mut text = filler.repeat(reps);
        let count = |t: &str| {
            crate::prompt::encode(&tokenizer, &ask(model.as_ref(), None, t))
                .unwrap()
                .len()
        };
        let mut have = count(&text);
        assert!(have < context, "{have} tokens before the padding");
        while have < context - 1 {
            let piece = [" a", " b", "a", ".", " the"]
                .into_iter()
                .find(|p| count(&format!("{text}{p}")) == have + 1)
                .expect("a piece that adds one token");
            text.push_str(piece);
            have += 1;
        }
        assert_eq!(count(&text), context - 1, "one token under the context");
        let t0 = std::time::Instant::now();
        let last = model
            .generate_with(
                &ask(model.as_ref(), None, &text),
                &GenerationParams::greedy(8),
            )
            .unwrap();
        println!(
            "MEASURE ministral3:14b prompt of {} tokens: {} token(s) in {:.2} s",
            last.prompt_tokens,
            last.completion_tokens,
            t0.elapsed().as_secs_f64()
        );
        assert_eq!(
            (last.prompt_tokens as usize, last.completion_tokens),
            (context - 1, 1),
            "the last position of the context served, and no more"
        );
        let piece = [" a", " b", "a", ".", " the"]
            .into_iter()
            .find(|p| count(&format!("{text}{p}")) == context)
            .expect("a piece that adds one token");
        text.push_str(piece);
        assert_eq!(count(&text), context);
        let refused = model
            .generate_with(
                &ask(model.as_ref(), None, &text),
                &GenerationParams::greedy(8),
            )
            .expect_err("a prompt of the whole context");
        assert!(
            refused.downcast_ref::<PromptTooLong>().is_some(),
            "{refused:#}"
        );
        // The engine still answers the reference's question the same way after it.
        let again = model
            .generate_with(&prompt, &GenerationParams::greedy(CORE_GREEDY.len()))
            .unwrap();
        assert!(again == answer, "the answer changed after the long prompts");
    }

    // The ids of the answer, not only its text: a model loaded as the backend
    // loads one, its generation recorded token by token as the Engine's loop
    // feeds them (a same text from other ids would pass the text's check;
    // review of 2026-12-13).
    {
        let core = crate::core_backend::CoreModel::load(&artifacts(&d), &files, "cuda").unwrap();
        let prompt = crate::core_backend::core_chat_prompt(
            crate::arch::Architecture::Ministral3,
            &[ChatMessage {
                role: "user".into(),
                content: QUESTION.into(),
            }],
        );
        let ids = greedy_ids(&core, &prompt, CORE_GREEDY.len());
        println!("MEASURE ministral3:14b greedy ids through the Engine's loop {ids:?}");
        assert_eq!(ids, CORE_GREEDY, "not x0ne Core's tokens");
    }

    // The rules every backend passes, on the same files (a second load).
    let r = crate::conformance::check(
        &crate::core_backend::CoreEntry,
        artifacts(&d),
        &files,
        "cuda",
        &key,
        crate::conformance::Probe::chat,
    );
    assert_eq!(r, Ok(()));
}

/// SHA-256 of x0ne Core's reference of Ministral 3's quality gate (its
/// `refs/ministral3-14b-tf-f32/manifest.json`: transformers 5.27.0 in f32 on
/// CPU over the corpus of its `refs/make_corpus.py`), which pins every file
/// it names by its SHA-256: the reference cannot be swapped.
const CORE_CORPUS_REFS_SHA256: &str =
    "3e61c6b572bb0ad8836f61d7306450e63bd9c57ded7bc59029c4288deda31052";

/// The gates of the positions the Engine serves (below 16 384), x0ne Core's
/// `model.ministral3_14b.block0` and `kl_ceiling` of `refs/thresholds.json`:
/// what transformers bf16 shows against the f32 reference
/// on the same rows and positions, each statistic at the upper edge of its
/// sampling uncertainty there (three standard deviations for the KL mean,
/// the agreement and the perplexity; the order statistics that bound the
/// median and the 99th percentile), and a ceiling at three times the largest
/// row, for the catastrophic only. Written before the Engine ran against
/// them.
const SERVED_KL_MEAN_MAX: f64 = 0.00276044546177607;
const SERVED_KL_MEDIAN_MAX: f64 = 0.00016682462846451208;
const SERVED_KL_P99_MAX: f64 = 0.0074960409341747625;
const SERVED_TOP1_MIN: f64 = 0.9676692725923858;
const SERVED_KL_CEILING: f64 = 5.020577557201866;
const SERVED_PERPLEXITY_REL_MAX: f64 = 0.002437943530378961;

fn var(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

/// The quality gate of `ministral3:14b` on the route the Engine serves: each
/// sequence of x0ne Core's corpus fed through a session of the served model
/// (the Engine's `LogitsSession` over Core's), up to the context served; each
/// step's logits compared with the f32 reference's where it has a row, pooled
/// over the corpus and judged by the gates above.
#[test]
#[ignore = "GPU: X0NE_INFER_CORE_MINISTRAL3_14B, X0NE_INFER_MINISTRAL3_REFS, X0NE_INFER_MINISTRAL3_REFS_BIG"]
// A gate is `if !(x <= max)`: a NaN measure fails it, which `x > max` would let pass.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn ministral3_14b_passes_the_corpus_gates_on_the_served_route() {
    use crate::stepped::LogitsSession;
    use sha2::{Digest, Sha256};
    use x0ne_core_runtime::metrics;
    let small = var("X0NE_INFER_MINISTRAL3_REFS");
    let big = var("X0NE_INFER_MINISTRAL3_REFS_BIG");
    let manifest = std::fs::read(small.join("manifest.json")).unwrap();
    let got: String = Sha256::digest(&manifest)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(got, CORE_CORPUS_REFS_SHA256, "not x0ne Core's reference");
    let seqs = x0ne_core_runtime::refs::RefSet::open(&small, &big)
        .unwrap()
        .sequences()
        .unwrap();
    let d = dir();
    let weights = crate::shards::map_dir(&d).unwrap();
    let files = weights.as_files();
    let core = crate::core_backend::CoreModel::load(&artifacts(&d), &files, "cuda").unwrap();
    let served = core.context_tokens;
    assert_eq!(served, 16_384);
    let mut guard = core.engine.lock().unwrap();
    let engine: &mut x0ne_core_runtime::engine::Engine = &mut guard;
    let (mut kls, mut non_finite) = (Vec::new(), 0usize);
    let (mut positions, mut agree, mut next) = (0usize, 0usize, 0usize);
    let (mut nll_ref, mut nll_got) = (0f64, 0f64);
    let t0 = std::time::Instant::now();
    for s in &seqs {
        let n = s.ids.len().min(served);
        let want = s.full_logits().unwrap();
        let mut sess =
            crate::core_backend::CoreSession::Stepping(engine.session(&s.ids[..1]).unwrap());
        let mut k = 0;
        for p in 0..n {
            let row = sess.logits();
            positions += 1;
            agree += usize::from(metrics::argmax(row) == Some(s.stats[p].argmax));
            if let Some(&t) = s.ids.get(p + 1) {
                nll_got -= row[t as usize] as f64 - metrics::logsumexp(row);
                nll_ref -= s.stats[p].next_logprob as f64;
                next += 1;
            }
            if s.full_positions.get(k) == Some(&p) {
                non_finite += row.iter().filter(|x| !x.is_finite()).count();
                kls.push(metrics::kl(&want[k], row));
                k += 1;
            }
            if p + 1 < n {
                sess.step(s.ids[p + 1]).unwrap();
            }
        }
        sess.finish().unwrap();
        println!(
            "MEASURE ministral3:14b corpus {} positions {n} rows {k} at {:.0} s",
            s.name,
            t0.elapsed().as_secs_f64()
        );
    }
    let mean = kls.iter().sum::<f64>() / kls.len() as f64;
    let median = metrics::quantile(&kls, 0.5);
    let p99 = metrics::quantile(&kls, 0.99);
    let max = kls.iter().fold(0f64, |m, &k| {
        if k.is_nan() || m.is_nan() {
            f64::NAN
        } else {
            m.max(k)
        }
    });
    let top1 = agree as f64 / positions as f64;
    let ppl_rel = ((nll_got - nll_ref) / next as f64).exp() - 1.0;
    println!(
        "MEASURE ministral3:14b served route against f32 rows {} kl_mean {mean:.4e} kl_median {median:.4e} kl_p99 {p99:.4e} kl_max {max:.4e} positions {positions} top1_agreement {top1:.6} perplexity_rel {ppl_rel:.4e} non_finite {non_finite}",
        kls.len()
    );
    let mut bad = Vec::new();
    if !(mean <= SERVED_KL_MEAN_MAX) {
        bad.push(format!("KL mean {mean:.4e} > {SERVED_KL_MEAN_MAX:.4e}"));
    }
    if !(median <= SERVED_KL_MEDIAN_MAX) {
        bad.push(format!(
            "KL median {median:.4e} > {SERVED_KL_MEDIAN_MAX:.4e}"
        ));
    }
    if !(p99 <= SERVED_KL_P99_MAX) {
        bad.push(format!("KL p99 {p99:.4e} > {SERVED_KL_P99_MAX:.4e}"));
    }
    if !(top1 >= SERVED_TOP1_MIN) {
        bad.push(format!("top-1 {top1:.6} < {SERVED_TOP1_MIN:.6}"));
    }
    if !(max <= SERVED_KL_CEILING) || non_finite > 0 {
        bad.push(format!(
            "KL max {max:.4e} (ceiling {SERVED_KL_CEILING:.4e}), {non_finite} non-finite"
        ));
    }
    if !(ppl_rel.abs() <= SERVED_PERPLEXITY_REL_MAX) {
        bad.push(format!(
            "|perplexity gap| {:.4e} > {SERVED_PERPLEXITY_REL_MAX:.4e}",
            ppl_rel.abs()
        ));
    }
    assert!(bad.is_empty(), "{}", bad.join("; "));
}
