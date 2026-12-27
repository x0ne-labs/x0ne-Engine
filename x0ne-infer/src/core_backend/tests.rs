use super::*;
use std::path::{Path, PathBuf};

/// Qwen3-0.6B's `config.json` (transformers 4.51), with `edit` applied.
fn config(edit: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>)) -> Vec<u8> {
    let mut v = serde_json::json!({
        "architectures": ["Qwen3ForCausalLM"], "attention_bias": false, "attention_dropout": 0.0,
        "bos_token_id": 151643, "eos_token_id": 151645, "head_dim": 128, "hidden_act": "silu",
        "hidden_size": 1024, "initializer_range": 0.02, "intermediate_size": 3072,
        "max_position_embeddings": 40960, "max_window_layers": 28, "model_type": "qwen3",
        "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06, "rope_scaling": null, "rope_theta": 1000000, "sliding_window": null,
        "tie_word_embeddings": true, "torch_dtype": "bfloat16", "transformers_version": "4.51.0",
        "use_cache": true, "use_sliding_window": false, "vocab_size": 151936
    });
    edit(v.as_object_mut().unwrap());
    serde_json::to_vec(&v).unwrap()
}

fn olmo(c: &mut serde_json::Map<String, serde_json::Value>) {
    c.insert("model_type".into(), "olmo2".into());
    c.insert(
        "architectures".into(),
        serde_json::json!(["Olmo2ForCausalLM"]),
    );
}

fn read(text: &str) -> serde_json::Value {
    serde_json::from_str(text).unwrap()
}

/// Engine's parser first, then Core's: a nested `rope_theta` is lifted, a top
/// one kept; another family, or a RoPE type Core does not implement, refused.
#[test]
fn the_config_is_read_by_engine_then_normalized_for_core() {
    let plain = read(&core_config(&config(|_| {})).unwrap());
    assert_eq!(plain["rope_theta"], 1000000);

    let nested = config(|c| {
        c.remove("rope_theta");
        c.insert(
            "rope_parameters".into(),
            serde_json::json!({"rope_theta": 5000000, "rope_type": "default"}),
        );
    });
    assert_eq!(read(&core_config(&nested).unwrap())["rope_theta"], 5000000);

    let both = config(|c| {
        c.insert(
            "rope_parameters".into(),
            serde_json::json!({"rope_theta": 7}),
        );
    });
    assert_eq!(
        read(&core_config(&both).unwrap())["rope_theta"],
        1000000,
        "a top-level value is kept"
    );

    let yarn = config(|c| {
        c.insert(
            "rope_parameters".into(),
            serde_json::json!({"rope_theta": 1000000, "rope_type": "yarn", "factor": 4.0}),
        );
    });
    assert!(core_config(&yarn).is_err(), "yarn");
    let other = core_config(&config(olmo)).unwrap_err().to_string();
    assert!(
        other.contains("Qwen3 dense, Qwen3-MoE, Ministral 3 and gpt-oss only, not olmo2"),
        "{other}"
    );
    assert!(core_config(b"{").is_err());
}

/// mistralai/Ministral-3-14B-Instruct-2512-BF16 `config.json` (the catalog's
/// `ministral3:14b`, sha256 b1897778…).
const MINISTRAL3_14B: &[u8] =
    include_bytes!("../../tests/arch/real/ministral3-14b-instruct-2512.json");

/// The 14B's config with `edit` applied to its `text_config`.
fn ministral3(edit: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>)) -> Vec<u8> {
    let mut v: serde_json::Value = serde_json::from_slice(MINISTRAL3_14B).unwrap();
    edit(v["text_config"].as_object_mut().unwrap());
    serde_json::to_vec(&v).unwrap()
}

/// A Ministral 3 config goes to Core as the release wrote it, byte for byte:
/// Core's reader takes the `mistral3` envelope and its `rope_parameters`
/// itself. Engine's parser reads it first, so what Engine refuses of the
/// family never reaches Core.
#[test]
fn a_ministral3_config_goes_to_core_as_written() {
    use sha2::{Digest, Sha256};
    let hex: String = Sha256::digest(MINISTRAL3_14B)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        hex,
        "b1897778395bb1795489a048ebde2e6d216eee21014ce9c18193d15f097454a6"
    );
    let core = core_config(MINISTRAL3_14B).unwrap();
    assert_eq!(core.as_bytes(), MINISTRAL3_14B);
    let v = read(&core);
    assert_eq!(v["model_type"], "mistral3");
    assert_eq!(v["text_config"]["rope_parameters"]["rope_type"], "yarn");
    assert!(v.get("rope_theta").is_none(), "nothing is lifted");

    for (what, bad) in [
        (
            "a sliding window",
            ministral3(|t| {
                t.insert("sliding_window".into(), 4096.into());
            }),
        ),
        (
            "a RoPE type it does not implement",
            ministral3(|t| {
                t["rope_parameters"]["rope_type"] = "linear".into();
            }),
        ),
        (
            "a negative query-scale beta",
            ministral3(|t| {
                t["rope_parameters"]["llama_4_scaling_beta"] = (-0.1).into();
            }),
        ),
    ] {
        assert!(core_config(&bad).is_err(), "{what} reached Core");
    }
    let mut fp8: serde_json::Value = serde_json::from_slice(MINISTRAL3_14B).unwrap();
    fp8["quantization_config"] = serde_json::json!({"quant_method": "fp8"});
    assert!(
        core_config(&serde_json::to_vec(&fp8).unwrap()).is_err(),
        "FP8 weights reached Core"
    );
}

/// The context Core serves: a Qwen3's own; Ministral 3's cut at its
/// `original_max_position_embeddings`, the positions before its query scale
/// (16 384 of the 14B's 262 144), and never above the model's own.
#[test]
fn the_context_served_stops_before_ministral3s_query_scale() {
    let spec = |c: &[u8]| ModelSpec::parse(c).unwrap();
    assert_eq!(core_context(&spec(&config(|_| {}))), 40_960);
    let m14 = spec(MINISTRAL3_14B);
    assert_eq!(m14.decoder.max_position_embeddings, 262_144);
    assert_eq!(core_context(&m14), 16_384);
    // The bound is the first position the scale changes at: every position served has scale 1.
    let scale = m14.decoder.query_scale.expect("the 14B has a query scale");
    assert_eq!(scale.at(core_context(&m14) - 1), 1.0);
    assert!(scale.at(core_context(&m14)) > 1.0);

    let short = ministral3(|t| {
        t.insert("max_position_embeddings".into(), 8192.into());
    });
    assert_eq!(core_context(&spec(&short)), 8192, "the model's own bound");
    let far = ministral3(|t| {
        t["rope_parameters"]["original_max_position_embeddings"] = 32_768.into();
    });
    assert_eq!(core_context(&spec(&far)), 32_768);
}

fn chat(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.into(),
        content: content.into(),
    }
}

/// A chat on Core is its family's template over the messages it holds. For
/// Ministral 3 nothing is added, also under the digest whose release has a
/// default system message (the engine before Core added it): a caller's
/// system message is the only one. A failure is a prompt that follows from
/// the release or the day, not from the request.
#[test]
fn a_chat_on_core_holds_the_callers_messages_alone() {
    let m = Architecture::Ministral3;
    let hi = [chat("user", "hi")];
    let p = core_chat_prompt(m, &hi);
    assert_eq!(p.as_str(), "<s>[INST]hi[/INST]");
    assert_eq!(p.markers(), ["<s>", "[INST]", "[/INST]"]);
    assert!(p.specials_written(), "the template wrote <s>");
    // The catalog's digest of ministral3:14b names a release with a default system message.
    let pin = "ba565c1c9abcd7ef89a0c9e9ffbf66fc7cfee4a0a7e7d39caba4857d6b2d169b";
    let default = m.default_system(pin).expect("the 14B's release");
    assert_ne!(
        m.chat_prompt_with(&hi, Some(default)).as_str(),
        p.as_str(),
        "the release's template adds one"
    );
    let own = core_chat_prompt(m, &[chat("system", "Be brief."), chat("user", "hi")]);
    assert_eq!(
        own.as_str(),
        "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]hi[/INST]"
    );
    assert!(!own.as_str().contains("You are Ministral"));

    // Every conversation of the release's template, as transformers renders it.
    let fixture = read(include_str!(
        "../../tests/arch/ministral3_core_template.json"
    ));
    let mut same = 0;
    for case in fixture["cases"].as_array().unwrap() {
        let messages: Vec<ChatMessage> = serde_json::from_value(case["messages"].clone()).unwrap();
        if messages.iter().any(|m| m.role == "developer") {
            continue;
        }
        assert_eq!(
            core_chat_prompt(m, &messages).as_str(),
            case["text"].as_str().unwrap(),
            "{messages:?}"
        );
        same += 1;
    }
    assert_eq!(same, 15);

    // The Qwen3 families: ChatML, as before.
    for arch in [Architecture::Qwen3, Architecture::Qwen3Moe] {
        assert_eq!(core_chat_prompt(arch, &hi), crate::server::chat_prompt(&hi));
    }
}

/// Messages Ministral 3's template refuses are refused on Core, before any
/// prompt is written, with the template's reason: a `ChatRefused`, which the
/// server answers 400 (review of 2026-12-13: they were rendered). The
/// table of every such conversation is `arch::tests`'s.
#[test]
fn a_chat_its_template_refuses_is_refused_on_core() {
    let m = Architecture::Ministral3;
    for (messages, why) in [
        (
            vec![chat("user", "a"), chat("assistant", ""), chat("user", "b")],
            "Assistant message must have a string or a list of chunks in content or a list of tool calls.",
        ),
        (
            vec![chat("assistant", "ok")],
            "Conversation must start with a user message or system message",
        ),
        (
            vec![chat("user", "a"), chat("tool", "t")],
            "Unexpected role after role 'user': the template takes assistant, system or user there.",
        ),
        (
            vec![chat("assistant", "a"), chat("system", "s")],
            "Unexpected role after role 'assistant': the template takes assistant, user or tool there.",
        ),
        (
            vec![chat("observer", "o"), chat("user", "u")],
            "Conversation must start with a user, system or assistant message.",
        ),
    ] {
        let e = core_try_chat_prompt(m, &messages).expect_err(why);
        let refused = e
            .downcast_ref::<crate::backend::ChatRefused>()
            .unwrap_or_else(|| panic!("{e}: not a ChatRefused"));
        assert_eq!(refused.0, why, "{messages:?}");
        let (status, message) = crate::server::generate_error(e);
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST, "{message}");
    }
    // What the template writes is written, as before: an answer first is one.
    let opening = [chat("assistant", "ok"), chat("user", "hi")];
    assert_eq!(
        core_try_chat_prompt(m, &opening).unwrap().as_str(),
        "<s>ok</s>[INST]hi[/INST]"
    );
    // The Qwen3 families refuse nothing here: ChatML, as before.
    for arch in [Architecture::Qwen3, Architecture::Qwen3Moe] {
        assert_eq!(
            core_try_chat_prompt(arch, &[chat("assistant", "")]).unwrap(),
            crate::server::chat_prompt(&[chat("assistant", "")])
        );
    }
}

/// Ministral 3 on Core takes the release's tokenizer.json and no other: its
/// SHA-256 is checked before the file is parsed (review of 2026-12-13). A
/// marker declared special is not text a message can type only when the
/// tokenizer cuts it; that was proven for this file, and an accepted other
/// file could read a typed `[/INST]` as the control token
/// (`generation_prop_tests`). The Qwen3 families keep their check of the
/// markers alone.
#[test]
fn ministral3_on_core_takes_the_pinned_tokenizer_alone() {
    assert_eq!(
        MINISTRAL3_TOKENIZER_SHA256,
        "d5f6046775b112f0e2d456ee9dba450684ab964fe5c4e231599bdc6773028135",
        "the catalog's tokenizer.json of ministral3:14b"
    );
    let e = core_tokenizer_check(Architecture::Ministral3, br#"{"version": "1.0"}"#)
        .expect_err("another tokenizer");
    let text = e.to_string();
    assert!(text.contains("tokenizer.json"), "{text}");
    assert!(text.contains(MINISTRAL3_TOKENIZER_SHA256), "{text}");
    for arch in [Architecture::Qwen3, Architecture::Qwen3Moe] {
        core_tokenizer_check(arch, b"any bytes").expect("no pin for the Qwen3 families");
    }
}

/// The tokens that end an answer are the family's: `</s>` for Ministral 3,
/// whose tokenizer has none of ChatML's, and ChatML's for the Qwen3 families.
#[test]
fn an_answer_on_core_ends_on_its_familys_tokens() {
    assert_eq!(core_eos_names(Architecture::Ministral3), ["</s>"]);
    for arch in [Architecture::Qwen3, Architecture::Qwen3Moe] {
        assert_eq!(core_eos_names(arch), ["<|im_end|>", "<|endoftext|>"]);
    }
    for arch in [
        Architecture::Qwen3,
        Architecture::Qwen3Moe,
        Architecture::Ministral3,
    ] {
        // Each is a marker the family's template is held to as a special token.
        let markers = arch.control_markers();
        assert!(
            core_eos_names(arch).iter().any(|e| markers.contains(e)),
            "{}",
            arch.name()
        );
    }
}

/// A session config without `batch` is served as it was: Core's model of
/// one request at a time, one lane without tick edges, the cloud TD's
/// admission. One with a batch asks for the batched engine and its lanes,
/// which this build refuses by name (exit 80 in `run_cloud`), and a model
/// is served only under the engine it is: lanes over a model of one
/// request at a time would overlap its answers. A failure is the default
/// path changed by the flag's existence, or a batch served by the wrong
/// model.
#[test]
fn batch_flag_off_uses_core_model() {
    use crate::backend::Isolation;
    let batched = Isolation::WITHIN_ONE_CLIENT;
    let across = Isolation {
        requests_batched_across_clients: true,
        ..Isolation::NONE_OF_IT
    };
    let off = CoreEngine::of(None);
    assert_eq!(off, CoreEngine::One);
    assert_eq!(off.lanes(), None);
    assert_eq!(off.linked(), Ok(()));
    assert_eq!(off.serves(Isolation::NONE_OF_IT), Ok(()));
    assert!(off.serves(batched).is_err(), "a batched model, no batch");
    assert!(off.serves(across).is_err(), "across clients, no batch");
    let admission = crate::server::Admission::cloud_lanes(off.lanes());
    assert_eq!(admission.capacity(), 1);

    let batch = crate::cloud_config::ScopedBatch::Client(crate::cloud_config::Batch {
        slots: 4,
        class: 4096,
        chunk: 512,
        cadence: 4,
        host_rows: 4,
        host_window_ms: 3,
    });
    let on = CoreEngine::of(Some(&batch));
    assert_eq!(
        on,
        CoreEngine::Batch {
            shape: crate::core_batch::BatchShape {
                slots: 4,
                class: 4096,
                chunk: 512,
                cadence: 4,
                host_rows: 4,
            },
            windows: crate::core_batch::Windows::same(std::time::Duration::from_millis(3)),
        }
    );
    assert_eq!(on.lanes(), Some(4));
    // A build with Core's kernels steps the batch; one without refuses it.
    if cfg!(feature = "cuda") {
        assert_eq!(on.linked(), Ok(()));
    } else {
        let refused = on.linked().unwrap_err();
        assert!(refused.contains("batch"), "{refused}");
    }
    assert!(
        on.serves(Isolation::NONE_OF_IT).is_err(),
        "a batch, one at a time"
    );
    assert_eq!(on.serves(batched), Ok(()));
    for across in [
        across,
        Isolation {
            requests_batched_across_clients: true,
            ..batched
        },
    ] {
        let refused = on.serves(across).unwrap_err();
        assert!(refused.contains("across clients"), "{refused}");
    }
    assert_eq!(
        crate::server::Admission::cloud_lanes(on.lanes()).capacity(),
        4
    );
}

/// openai/gpt-oss-20b's `config.json` at the catalog's revision (6cee5e81).
const GPT_OSS_20B: &[u8] = include_bytes!("../../tests/arch/real/gpt-oss-20b.json");

/// openai/gpt-oss-120b's `config.json` at the catalog's revision (b5c939de).
const GPT_OSS_120B: &[u8] = include_bytes!("../../tests/arch/real/gpt-oss-120b.json");

/// The `config.json` of each model of the catalog, the bytes it pins (their
/// sha256 is held to the pin by the test that reads them).
const CATALOG_CONFIGS: [&[u8]; 8] = [
    include_bytes!("../../tests/arch/real/qwen3-0.6b.json"),
    include_bytes!("../../tests/arch/real/qwen3-1.7b.json"),
    include_bytes!("../../tests/arch/real/qwen3-8b.json"),
    include_bytes!("../../tests/arch/real/qwen3-14b.json"),
    include_bytes!("../../tests/arch/real/qwen3-32b.json"),
    MINISTRAL3_14B,
    GPT_OSS_20B,
    GPT_OSS_120B,
];

/// A session batch within x0ne Core's bounds, as the bench names one.
fn a_session() -> CoreEngine {
    CoreEngine::Session {
        shape: crate::session_batch::SessionShape {
            lanes: 8,
            max_ctx: 4096,
            pages: 0,
            chunk: 512,
        },
    }
}

/// A blind batch, as a cloud config names one.
fn a_blind_batch() -> CoreEngine {
    CoreEngine::of(Some(&crate::cloud_config::ScopedBatch::Client(
        crate::cloud_config::Batch {
            slots: 4,
            class: 4096,
            chunk: 512,
            cadence: 4,
            host_rows: 4,
            host_window_ms: 3,
        },
    )))
}

/// The session batch a cloud config names under the scope `sealed_caller`.
fn a_named_session() -> CoreEngine {
    CoreEngine::of(Some(&crate::cloud_config::ScopedBatch::SealedCaller(
        crate::cloud_config::SessionBatch {
            lanes: 8,
            max_ctx: 4096,
            chunk: 512,
            pages: 0,
        },
    )))
}

/// SECURITY (invariant 7): a cloud config names the engine
/// its batch is, by its scope, and the engine takes the shape it names:
/// `sealed_caller` is x0ne Core's session batch, never the blind batch;
/// `client` is the blind batch, never the session batch; no batch, one
/// answer at a time. Read from the bytes a relay would write, and over a
/// grid of shapes. The session batch it names takes the Qwen3 dense models
/// alone (`CoreEngine::admits`). A failure is a node that falls on an
/// engine its config did not name, the blind batch by default above all.
#[test]
fn a_config_names_its_engine_and_never_falls_on_the_blind_batch() {
    use crate::cloud_config::{Batch, ScopedBatch, SessionBatch};
    use crate::session_batch::SessionShape;
    let shape = SessionShape {
        lanes: 8,
        max_ctx: 4096,
        pages: 0,
        chunk: 512,
    };
    assert_eq!(a_named_session(), CoreEngine::Session { shape });
    assert_eq!(a_named_session(), a_session(), "the bench's session batch");
    assert_eq!(a_named_session().lanes(), Some(8));
    assert!(matches!(a_blind_batch(), CoreEngine::Batch { .. }));
    assert_eq!(CoreEngine::of(None), CoreEngine::One);
    let config = format!(
        r#"{{"schema":"x0ne-engine/cloud-config/v1","model":"qwen3:8b","client_spki_sha256":"{}","client_nonce":"{}","expires_at_unix":1760303100,"attest":"cpu+gpu","listen_port":443,"max_completion_tokens":4096,"batch":{{"scope":"sealed_caller","lanes":32,"max_ctx":16384,"chunk":512,"pages":0}}}}"#,
        "ab".repeat(32),
        "cd".repeat(32)
    );
    let loaded = crate::cloud_config::parse(config.as_bytes()).unwrap();
    assert_eq!(
        CoreEngine::of(loaded.config.batch.as_ref()),
        CoreEngine::Session {
            shape: SessionShape {
                lanes: 32,
                max_ctx: 16384,
                pages: 0,
                chunk: 512,
            }
        }
    );
    for lanes in [1u32, 2, 16, 32] {
        for (max_ctx, chunk, pages) in [(128u32, 64u32, 0u32), (4096, 512, 9), (16384, 4096, 1)] {
            let s = SessionBatch {
                lanes,
                max_ctx,
                chunk,
                pages,
            };
            let want = SessionShape {
                lanes: lanes as usize,
                max_ctx: max_ctx as usize,
                pages: pages as usize,
                chunk: chunk as usize,
            };
            assert_eq!(
                CoreEngine::of(Some(&ScopedBatch::SealedCaller(s))),
                CoreEngine::Session { shape: want },
                "{s:?}"
            );
        }
    }
    let blind = Batch {
        slots: 8,
        class: 4096,
        chunk: 512,
        cadence: 4,
        host_rows: 8,
        host_window_ms: 3,
    };
    assert!(
        matches!(
            CoreEngine::of(Some(&ScopedBatch::Client(blind))),
            CoreEngine::Batch { shape, .. } if shape.slots == 8
        ),
        "the scope client is the blind batch"
    );
    let named = a_named_session();
    assert_eq!(named.admits(Architecture::Qwen3), Ok(()));
    assert!(named.admits(Architecture::Ministral3).is_err());
    assert!(named.admits(Architecture::Qwen3Moe).is_err());
}

/// The engines of each model of the catalog, judged from the config.json the
/// catalog pins (its bytes, their sha256 held to the pin) by the family Engine
/// reads in it, as `open_engine` judges before anything is loaded. One answer
/// at a time takes every model. The blind batch and the session batch take
/// the Qwen3 dense models alone: Ministral 3, whose layers have no q and k
/// norms, and gpt-oss are refused by both, by name, and stay one answer at a
/// time, the engine a config that names no batch gets
/// (`gpt_oss_is_served_one_answer_at_a_time_and_refused_by_both_batches`). A
/// model added to the catalog without its config here, or without its line
/// below, fails this test.
#[test]
fn each_catalog_model_goes_to_the_engines_of_its_family() {
    use sha2::{Digest, Sha256};
    let sha256 = |b: &[u8]| -> String {
        Sha256::digest(b)
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect()
    };
    // The model, then whether one answer at a time, the blind batch and the
    // session batch take it.
    let want = [
        ("qwen3:0.6b", [true, true, true]),
        ("qwen3:1.7b", [true, true, true]),
        ("qwen3:8b", [true, true, true]),
        ("qwen3:14b", [true, true, true]),
        ("qwen3:32b", [true, true, true]),
        ("ministral3:14b", [true, false, false]),
        ("gpt-oss:20b", [true, false, false]),
        ("gpt-oss:120b", [true, false, false]),
    ];
    let catalog = crate::registry::catalog::Catalog::embedded();
    let names: Vec<&str> = catalog.models.iter().map(|e| e.name.as_str()).collect();
    let listed: Vec<&str> = want.iter().map(|(n, _)| *n).collect();
    assert_eq!(
        names, listed,
        "each model of the catalog, once, in its order"
    );
    let engines = [CoreEngine::of(None), a_blind_batch(), a_session()];
    assert_eq!(engines[0], CoreEngine::One, "no batch named: one at a time");
    assert!(matches!(engines[1], CoreEngine::Batch { .. }));
    for (entry, (name, takes)) in catalog.models.iter().zip(want) {
        let pin = &entry
            .files
            .iter()
            .find(|f| f.path == "config.json")
            .unwrap_or_else(|| panic!("{name}: no config.json in the catalog"))
            .sha256;
        let config = CATALOG_CONFIGS
            .iter()
            .find(|c| sha256(c) == *pin)
            .unwrap_or_else(|| panic!("{name}: no config.json here whose sha256 is {pin}"));
        // The config goes to x0ne Core exactly when one answer at a time takes the model.
        match (core_config(config), takes[0]) {
            (Ok(_), true) => {}
            (Err(e), true) => panic!("{name}: {e:#}"),
            (Ok(_), false) => {
                panic!("{name}: its config goes to x0ne Core, no engine of which takes it")
            }
            (Err(e), false) => {
                let why = format!("{e:#}");
                assert!(why.contains(&entry.architecture), "{name}: {why}");
            }
        }
        let arch = ModelSpec::parse(config).unwrap().arch;
        assert_eq!(arch.name(), entry.architecture, "{name}");
        for (engine, take) in engines.iter().zip(takes) {
            let got = engine.admits(arch);
            assert_eq!(got.is_ok(), take, "{name} on {engine:?}: {got:?}");
        }
    }
    let m = Architecture::Ministral3;
    assert_eq!(
        a_session().admits(m),
        Err("the session batch serves Qwen3 dense only, not Ministral 3".into())
    );
    assert_eq!(
        a_blind_batch().admits(m),
        Err("the blind batch serves Qwen3 dense only, not Ministral 3".into())
    );
    // Qwen3-MoE, in no entry of the catalog: one at a time, no batch.
    assert_eq!(CoreEngine::One.admits(Architecture::Qwen3Moe), Ok(()));
    for engine in [a_blind_batch(), a_session()] {
        let refused = engine.admits(Architecture::Qwen3Moe).unwrap_err();
        assert!(
            refused.ends_with("serves dense models only, not Qwen3-MoE"),
            "{refused}"
        );
    }
}

/// gpt-oss is a family Engine reads (its config, harmony's markers and the
/// tokens that end its answer) and that x0ne Core serves through Engine one
/// answer at a time: Engine's decode loop drives Core's gpt-oss session
/// (`GptOssEngine::session`, `core_backend::gpt_oss`). Its config goes to
/// Core as published, as Ministral 3's: Core's reader takes it as the
/// release writes it. One answer at a time takes it; the blind batch and the
/// session batch refuse it by name, their reader taking the two Qwen3
/// families alone, and a batch splitting no channel (`harmony::servable`).
/// The relay asks the engine's before any VM (`relay::engine_takes`): one
/// answer at a time gets its config, a session batch 96. A failure means a
/// gpt-oss config reached a batch, or one answer at a time refused it.
#[test]
fn gpt_oss_is_served_one_answer_at_a_time_and_refused_by_both_batches() {
    let arch = Architecture::from_name("gpt_oss").expect("a family Engine reads");
    assert_eq!(arch.name(), "gpt_oss");
    assert_eq!(ModelSpec::parse(GPT_OSS_20B).unwrap().arch, arch);
    assert_eq!(arch.control_markers(), crate::harmony::CONTROL_MARKERS);
    assert_eq!(core_eos_names(arch), crate::harmony::EOS_NAMES);
    assert_eq!(
        core_config(GPT_OSS_20B).unwrap().as_bytes(),
        GPT_OSS_20B,
        "the config as published"
    );
    assert_eq!(CoreEngine::One.admits(arch), Ok(()));
    assert_eq!(
        a_blind_batch().admits(arch),
        Err("the blind batch serves Qwen3 dense only, not gpt_oss".into())
    );
    assert_eq!(
        a_session().admits(arch),
        Err("the session batch serves Qwen3 dense only, not gpt_oss".into())
    );
    // What Engine's parser refuses of the family is refused before Core.
    let mut fp: serde_json::Value = serde_json::from_slice(GPT_OSS_20B).unwrap();
    fp.as_object_mut().unwrap().remove("quantization_config");
    assert!(
        core_config(&serde_json::to_vec(&fp).unwrap()).is_err(),
        "experts that are not MXFP4 reached Core"
    );
}

/// gpt-oss is served with a bounded context: the context served is
/// `GPT_OSS_CONTEXT`, 8192 tokens of the 20B's and the 120B's 131 072, and
/// never more than the model's own. A context counts the prompt and the
/// completion together. A prompt of that many tokens or more is a 413, as
/// past any model's context.
/// A failure means a longer prompt reaches the engine, or the bound moved
/// without this test.
#[test]
fn gpt_oss_is_served_with_a_bounded_context() {
    assert_eq!(GPT_OSS_CONTEXT, 8192);
    // The default pass fits the context: a start without the flag loads.
    assert!((1..=GPT_OSS_CONTEXT).contains(&GPT_OSS_PREFILL_CHUNK));
    let spec = |c: &[u8]| ModelSpec::parse(c).unwrap();
    for config in [GPT_OSS_20B, GPT_OSS_120B] {
        let g = spec(config);
        assert_eq!(g.decoder.max_position_embeddings, 131_072);
        assert_eq!(core_context(&g), 8192);
        let mut short: serde_json::Value = serde_json::from_slice(config).unwrap();
        short["max_position_embeddings"] = 1024.into();
        assert_eq!(
            core_context(&spec(&serde_json::to_vec(&short).unwrap())),
            1024,
            "the model's own bound"
        );
        // The budget at the bound: a prompt one token under it gets one token,
        // a prompt of the bound none (crate::backend::generation_budget).
        assert_eq!(
            crate::backend::generation_budget(8191, 64, core_context(&g)).unwrap(),
            1
        );
        assert!(crate::backend::generation_budget(8192, 64, core_context(&g)).is_err());
    }
}

/// The bound at its edge on the two paths that serve gpt-oss, each from the
/// request's ids as `GptOssModel` prepares them (`stepped::prepare`, with the
/// context `core_context` gives the 20B's and the 120B's configs): Engine's
/// decode loop (`stepped::run`) and harmony's (`harmony::generate`). A prompt
/// of 8191 tokens is answered with one token, 8192 in all; one of 8192 is
/// refused before any session opens (`PromptTooLong`, the 413); a shorter
/// prompt that asks for more stops where the prompt and the completion fill
/// 8192. The positions the engine is fed, the prompt's and one per token
/// stepped, stay under 8192, where x0ne Core's session would refuse a step
/// (`GptOssCursor::step`, max_ctx the same context). A failure means a
/// gpt-oss answer runs past 8192 tokens or stops short of them.
#[test]
fn gpt_oss_answers_within_8192_tokens_prompt_and_completion_together() {
    use crate::backend::{GenerationParams, NoSink, PromptTooLong};
    use std::cell::Cell;

    /// A session that always prefers token 1 and counts the positions fed.
    struct Counted<'a> {
        row: Vec<f32>,
        fed: &'a Cell<usize>,
    }
    impl crate::stepped::LogitsSession for Counted<'_> {
        fn logits(&self) -> &[f32] {
            &self.row
        }
        fn step(&mut self, _token: u32) -> anyhow::Result<()> {
            self.fed.set(self.fed.get() + 1);
            Ok(())
        }
        fn finish(self) -> anyhow::Result<()> {
            Ok(())
        }
    }

    let tk = crate::stepped::tests::tokenizer(16);
    let words = |n: usize| vec!["t1"; n].join(" ");
    for config in [GPT_OSS_20B, GPT_OSS_120B] {
        let context = core_context(&ModelSpec::parse(config).unwrap());
        assert_eq!(context, 8192);
        let answer = |prompt: usize, max_tokens: usize| {
            let req = crate::stepped::prepare(&tk, &words(prompt).into(), max_tokens, context)?;
            let fed = Cell::new(0);
            let c = crate::stepped::run(
                &tk,
                &[],
                &req,
                &GenerationParams::greedy(max_tokens),
                &mut NoSink,
                |ids: &[u32]| {
                    fed.set(ids.len());
                    let mut row = vec![0.0f32; 16];
                    row[1] = 1.0;
                    Ok(Counted { row, fed: &fed })
                },
            )?;
            anyhow::Ok((c.prompt_tokens, c.completion_tokens, c.length, fed.get()))
        };
        // One token under the bound: answered with one token, nothing stepped.
        assert_eq!(answer(8191, 64).unwrap(), (8191, 1, true, 8191));
        // At the bound and past it: refused before any session opens.
        for prompt in [8192, 8193] {
            let refused = answer(prompt, 64).expect_err("at or past the bound");
            assert_eq!(
                refused.downcast_ref::<PromptTooLong>(),
                Some(&PromptTooLong {
                    prompt_tokens: prompt,
                    context_tokens: 8192
                }),
                "{refused:#}"
            );
        }
        // Asked for more than is left: the completion fills the context, the
        // engine fed at most 8191 positions.
        assert_eq!(answer(1000, 16_384).unwrap(), (1000, 7192, true, 8191));
        assert_eq!(answer(1, 16_384).unwrap(), (1, 8191, true, 8191));
        // The context this one replaces is no edge any more.
        assert_eq!(answer(2048, 64).unwrap(), (2048, 64, true, 2111));
        assert_eq!(answer(1000, 16).unwrap(), (1000, 16, true, 1015));
    }

    // harmony's path: the same rule on a harmony prompt of exactly 8191 and
    // 8192 tokens.
    use crate::harmony::{scripted, Day, Effort, Ending};
    let tok = scripted::tokenizer();
    let today = Day::parse("2026-12-20").unwrap();
    let asked = |n: usize| {
        let text = vec!["river"; n].join(" ");
        let m = crate::server::ChatMessage {
            role: "user".into(),
            content: text,
        };
        crate::harmony::prompt(&[m], Effort::Low, &today).unwrap()
    };
    let count = |p: &crate::prompt::Prompt| crate::prompt::encode(&tok, p).unwrap().len();
    let frame = count(&asked(1)) - 1;
    let of = |tokens: usize| asked(tokens - frame);
    assert_eq!(count(&of(8191)), 8191);
    assert_eq!(count(&of(8192)), 8192);
    let context = core_context(&ModelSpec::parse(GPT_OSS_120B).unwrap());
    let req = crate::stepped::prepare(&tok, &of(8191), 64, context).unwrap();
    assert_eq!(req.max_tokens, 1);
    let a = crate::harmony::generate(
        &tok,
        &scripted::eos(&tok),
        &req,
        &GenerationParams::greedy(64),
        &mut NoSink,
        |_| {
            Ok(scripted::Session::new(
                &tok,
                scripted::ids(&tok, scripted::ANSWERED),
            ))
        },
    )
    .unwrap();
    assert_eq!(
        (a.tokens(), a.channels().ending()),
        ((8191, 1), Ending::Length)
    );
    let Err(refused) = crate::stepped::prepare(&tok, &of(8192), 64, context) else {
        panic!("a harmony prompt of 8192 tokens was prepared");
    };
    assert_eq!(
        refused.downcast_ref::<PromptTooLong>(),
        Some(&PromptTooLong {
            prompt_tokens: 8192,
            context_tokens: 8192
        })
    );
}

/// gpt-oss on Core takes the release's tokenizer.json and no other, as
/// Ministral 3: the catalog's of `gpt-oss:20b`, the file harmony's golden
/// prompts were tokenized with, which `gpt-oss:120b` pins too, the same
/// bytes; checked by its SHA-256 before it is parsed.
/// That file reads no marker a message types as harmony's control token
/// (`tests/harmony_tokens.rs`, with the file); another file could.
#[test]
fn gpt_oss_on_core_takes_the_pinned_tokenizer_alone() {
    let catalog = crate::registry::catalog::Catalog::embedded();
    let entry = catalog.get("gpt-oss:20b").unwrap();
    let pinned = &entry
        .files
        .iter()
        .find(|f| f.path == "tokenizer.json")
        .unwrap()
        .sha256;
    assert_eq!(
        pinned,
        "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3"
    );
    let golden: serde_json::Value =
        serde_json::from_str(include_str!("../../tests/arch/gpt_oss/harmony_golden.json")).unwrap();
    assert_eq!(golden["files"][0]["path"], "tokenizer.json");
    assert_eq!(golden["files"][0]["sha256"], pinned.as_str());
    let e = core_tokenizer_check(Architecture::GptOss, br#"{"version": "1.0"}"#)
        .expect_err("another tokenizer");
    let text = e.to_string();
    assert!(text.contains("tokenizer.json"), "{text}");
    assert!(text.contains(pinned.as_str()), "{text}");
    assert!(text.contains("gpt-oss"), "{text}");
    // Ministral 3's pin is not gpt-oss's.
    assert!(core_tokenizer_check(Architecture::Ministral3, &[]).is_err());
    assert_ne!(pinned, MINISTRAL3_TOKENIZER_SHA256);
    // One pin for every gpt-oss of the catalog: the 120B's tokenizer.json is
    // the 20B's, byte for byte.
    let gpt_oss: Vec<&str> = catalog
        .models
        .iter()
        .filter(|e| e.architecture == "gpt_oss")
        .map(|e| e.name.as_str())
        .collect();
    assert_eq!(gpt_oss, ["gpt-oss:20b", "gpt-oss:120b"]);
    for name in gpt_oss {
        let e = catalog.get(name).unwrap();
        let t = e.files.iter().find(|f| f.path == "tokenizer.json").unwrap();
        assert_eq!(
            (t.sha256.as_str(), t.size),
            (GPT_OSS_TOKENIZER_SHA256, 27_868_174),
            "{name}"
        );
    }
}

/// Core runs on GPU 0 only.
#[test]
fn the_device_is_gpu_zero() {
    assert!(check_device("cuda").is_ok());
    assert!(check_device("cuda:0").is_ok());
    for d in ["cpu", "cuda:1", "cuda:", "metal:0", ""] {
        assert!(check_device(d).is_err(), "{d:?}");
    }
}

fn core_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../x0ne-core")
}

/// The files `x0ne-core/PROVENANCE.md` lists as copied, in its order.
fn listed() -> Vec<String> {
    let text = std::fs::read_to_string(core_dir().join("PROVENANCE.md")).unwrap();
    let list = text
        .split_once("\n- `")
        .map(|(_, rest)| rest)
        .expect("a list of copied files");
    let list = list.split("\n\n").next().unwrap();
    std::iter::once(list)
        .flat_map(|l| l.split("\n- `"))
        .map(|item| item.trim_end_matches('`').to_string())
        .collect()
}

/// The copy of Core is the one PROVENANCE.md fingerprints, and the build
/// prints: `sha256sum <files> | sha256sum`, recomputed from the files. It is
/// x0ne Core's gpt-oss engine with a session Engine's decode loop can drive,
/// its prompts prefilled in passes of rows: the kernels, the reader of the
/// config and the engine are three of the 43 files, and the fingerprint is the one x0ne Core's own tree gives that list
/// in that version, written here in full, so that a list, a constant and a
/// PROVENANCE.md moved together to another copy still fail here.
/// PROVENANCE.md names the copy by that fingerprint alone: no other word of
/// seven hex digits or more, so no commit of x0ne Core's history, which is
/// not public.
#[test]
fn the_copy_of_core_is_the_one_provenance_fingerprints() {
    use sha2::{Digest, Sha256};
    let hex = |b: &[u8]| -> String { b.iter().map(|x| format!("{x:02x}")).collect() };
    let files = listed();
    assert_eq!(files.len(), 43, "{files:?}");
    for f in [
        "kernels/cuda/gpt_oss.cu",
        "runtime/src/gpt_oss.rs",
        "runtime/src/gpt_oss_engine.rs",
    ] {
        assert!(files.iter().any(|l| l == f), "{f} is not in the list");
    }
    let mut lines = String::new();
    for f in &files {
        let bytes = std::fs::read(core_dir().join(f)).unwrap_or_else(|e| panic!("{f}: {e}"));
        lines.push_str(&format!("{}  {f}\n", hex(&Sha256::digest(&bytes))));
    }
    let fingerprint = hex(&Sha256::digest(lines.as_bytes()));
    assert_eq!(
        fingerprint, "cdfdb656feab3c630c7818807837aef4bdf01e0f8c941802728c140733aefdf4",
        "the files are not x0ne Core's gpt-oss engine with a prefill in passes"
    );
    assert_eq!(fingerprint, CORE_COPY_SHA256);
    let text = std::fs::read_to_string(core_dir().join("PROVENANCE.md")).unwrap();
    assert!(
        text.contains(CORE_COPY_SHA256),
        "PROVENANCE.md prints another fingerprint"
    );
    let hex_words: Vec<&str> = text
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| {
            w.len() >= 7
                && w.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                && w.bytes().any(|b| b.is_ascii_digit())
        })
        .collect();
    assert_eq!(
        hex_words,
        [CORE_COPY_SHA256],
        "PROVENANCE.md names the copy by something else than its fingerprint"
    );
}

/// Every file under `kernels/` and `runtime/` is a listed copy: nothing is
/// written in Core's crates here without being in the fingerprint.
#[test]
fn nothing_unlisted_lives_in_cores_crates() {
    fn walk(dir: &Path, root: &Path, out: &mut Vec<String>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(&p, root, out);
            } else {
                out.push(p.strip_prefix(root).unwrap().to_string_lossy().into_owned());
            }
        }
    }
    let root = core_dir();
    let mut found = Vec::new();
    for d in ["kernels", "runtime"] {
        walk(&root.join(d), &root, &mut found);
    }
    found.sort();
    let mut want = listed();
    want.sort();
    assert_eq!(found, want);
}

/// The primitives every backend shares compile without candle: no candle
/// crate, nor the candle backend, is named in their code (tests and comments
/// aside). candle stays the reference their tests compare against.
#[test]
fn the_shared_primitives_name_no_candle() {
    let sources = [
        ("core_backend.rs", include_str!("../core_backend.rs")),
        ("sampler.rs", include_str!("../sampler.rs")),
        ("stepped.rs", include_str!("../stepped.rs")),
        ("model_spec.rs", include_str!("../model_spec.rs")),
        ("decode_stream.rs", include_str!("../decode_stream.rs")),
        ("shards.rs", include_str!("../shards.rs")),
        ("arch.rs", include_str!("../arch.rs")),
        ("backend.rs", include_str!("../backend.rs")),
        ("prompt.rs", include_str!("../prompt.rs")),
        ("constrain.rs", include_str!("../constrain.rs")),
        ("model_digest.rs", include_str!("../model_digest.rs")),
        ("seal.rs", include_str!("../seal.rs")),
    ];
    let names = [
        "candle_core",
        "candle_nn",
        "candle_transformers",
        "candle_backend",
        "candle_shards",
        "candle::",
    ];
    for (file, src) in sources {
        let code = &src[..src.find("#[cfg(test)]").unwrap_or(src.len())];
        for (n, line) in code.lines().enumerate() {
            let l = line.trim_start();
            if l.starts_with("//") {
                continue;
            }
            if let Some(name) = names.iter().find(|w| l.contains(*w)) {
                panic!("{file}:{}: names {name}: {line}", n + 1);
            }
        }
    }
}

/// No log statement of the backend takes the caller's text: the rule
/// `x0ne-infer` holds for its own sources.
#[test]
fn no_log_statement_names_the_text() {
    let src = include_str!("../core_backend.rs");
    let macros = [
        "println!",
        "eprintln!",
        "print!",
        "eprint!",
        "dbg!",
        "tracing::",
        "log::",
    ];
    let lines: Vec<&str> = src.lines().collect();
    for (n, line) in lines.iter().enumerate() {
        if !macros.iter().any(|m| line.contains(m)) {
            continue;
        }
        // The statement up to its closing `);`.
        let end = (n..lines.len())
            .find(|&k| lines[k].trim_end().ends_with(");"))
            .unwrap_or(n);
        let stmt = lines[n..=end].join("\n").to_lowercase();
        for w in ["prompt", "text", "completion", "logits", "ids", "token"] {
            assert!(
                !stmt.contains(w),
                "core_backend.rs:{}: names {w}: {stmt}",
                n + 1
            );
        }
    }
}

/// The code of `CoreSessionStep::step` in `src`, its comments left out:
/// from the `fn step(` of `impl SessionStep for CoreSessionStep` to the end
/// of its body.
fn session_step_body(src: &str) -> String {
    let at = src
        .find("impl SessionStep for CoreSessionStep {")
        .expect("no impl SessionStep for CoreSessionStep");
    let at = at + src[at..].find("fn step(").expect("no fn step in it");
    let code: String = src[at..]
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    let open = code.find('{').expect("no body");
    let mut depth = 0usize;
    for (i, c) in code[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return code[..open + i + 1].to_string();
                }
            }
            _ => {}
        }
    }
    panic!("the body of CoreSessionStep::step does not end");
}

/// How many times `word` stands alone in `code`, not inside a longer name.
fn names(code: &str, word: &str) -> usize {
    let ident = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
    code.match_indices(word)
        .filter(|(i, _)| {
            !ident(code[..*i].chars().next_back()) && !ident(code[i + word.len()..].chars().next())
        })
        .count()
}

/// Finding C of the fourth pass: the session step goes to x0ne Core with the
/// step thread's `launched`, which Core calls once the step is submitted
/// (its graphs queued on the stream) and before it waits for the device
/// (`SessionEngine::step_launched`). The adapter never calls it itself:
/// before Core's step, it lets the requests' locks go before the step is
/// submitted; after it, it holds them for the step's run. Read in the
/// source: the adapter is compiled with `cuda` only, and x0ne Core holds the
/// place of its own call by a reading of its step (`e0_session_launched`).
/// Each misplaced call is then written into the source and read as one.
#[test]
fn the_session_step_hands_launched_to_core() {
    let read = |src: &str| -> Result<(), String> {
        let body = session_step_body(src);
        let flat: String = body.chars().filter(|c| !c.is_whitespace()).collect();
        // The parameter, and its one use in the body.
        let used = names(&body, "launched").saturating_sub(1);
        if used != 1 {
            return Err(format!(
                "`launched` is named {used} times in the body of the step; once, handed \
                 to x0ne Core, is the rule"
            ));
        }
        if !flat.contains(".step_launched(&input,launched)") {
            return Err("the step does not hand `launched` to Core's step_launched".into());
        }
        if flat.contains(".step(&input)") {
            return Err("the step calls Core's step, which takes no `launched`".into());
        }
        Ok(())
    };
    let src = include_str!("../core_backend.rs");
    read(src).unwrap_or_else(|e| panic!("core_backend.rs: {e}"));
    let at = ".step_launched(&input, launched)";
    assert_eq!(src.matches(at).count(), 1, "the anchor {at:?}");
    for (what, to) in [
        (
            "called before Core's step",
            ".step_launched(&input, {\n                launched();\n                || {}\n            })",
        ),
        (
            "called after Core's step",
            ".step_launched(&input, || {})\n                .inspect(|_| launched())",
        ),
        ("never called", ".step_launched(&input, || {})"),
        (
            "called twice",
            ".step_launched(&input, || {\n                launched();\n                launched();\n            })",
        ),
        ("Core's step", ".step(&input)"),
    ] {
        let mutated = src.replacen(at, to, 1);
        assert!(read(&mutated).is_err(), "{what}: read as right");
    }
}

#[cfg(feature = "cuda")]
mod linked_tests {
    use super::*;
    use crate::backend::WeightFiles;
    use crate::backends::{NamedBackend, Registry};
    use crate::model_spec::ModelArtifacts;

    /// `core` is the default, first in the list; candle, the tests'
    /// reference, follows it.
    #[test]
    fn core_is_the_default_before_candle() {
        let r = Registry::default();
        assert_eq!(r.names(), vec!["core", "candle"]);
        assert_eq!(
            r.get(crate::backends::DEFAULT).map(|b| b.name()),
            Some("core")
        );
        assert!(r.with(Box::new(CoreEntry)).is_err(), "a second core");
    }

    /// What is refused before the GPU is touched: by `open`, another device or
    /// family; by the loads, empty weights, and sealed ones through `load_files`.
    #[test]
    fn refusals_come_before_the_gpu() {
        let qwen3 = || ModelArtifacts {
            config_json: config(|_| {}),
            tokenizer_json: b"{}".to_vec(),
        };
        for d in ["cpu", "cuda:1"] {
            assert!(CoreEntry.open(qwen3(), d).is_err(), "{d}");
        }
        let other = ModelArtifacts {
            config_json: config(olmo),
            tokenizer_json: b"{}".to_vec(),
        };
        assert!(CoreEntry.open(other, "cuda").is_err(), "olmo2");

        let key = crate::keys::test_released_key(vec![7u8; 32]);
        let backend = CoreEntry.open(qwen3(), "cuda").unwrap();
        let sealed = crate::seal::seal(b"weights", &[1u8; 32], &[0u8; 12]).unwrap();
        let files = WeightFiles {
            index_json: None,
            files: vec![(crate::shards::SINGLE_FILE, &sealed[..])],
        };
        let e = backend
            .load_files(&files, &key)
            .err()
            .expect("sealed through load_files");
        assert!(format!("{e:#}").contains("sealed"), "{e:#}");
        assert!(backend.load(b"", &key).is_err(), "no bytes");
        let empty = WeightFiles {
            index_json: None,
            files: vec![],
        };
        assert!(backend.load_files(&empty, &key).is_err(), "no files");
    }

    /// The family is judged by `open_engine` before the GPU, before any weight
    /// and before the tokenizer: Ministral 3's config (the catalog's
    /// `ministral3:14b`) is refused by the session batch and by the blind
    /// batch, by name; one at a time goes on to the tokenizer check, the one
    /// Ministral 3 is held to. Every Qwen3 config of the catalog opens on the
    /// three engines.
    #[test]
    fn the_batches_refuse_ministral3_before_the_gpu() {
        let open = |config: &[u8], engine: CoreEngine| {
            crate::core_backend::open_engine(
                ModelArtifacts {
                    config_json: config.to_vec(),
                    tokenizer_json: b"{}".to_vec(),
                },
                "cuda",
                engine,
            )
            .map(|_| ())
            .map_err(|e| format!("{e:#}"))
        };
        assert_eq!(
            open(MINISTRAL3_14B, a_session()),
            Err("the session batch serves Qwen3 dense only, not Ministral 3".into())
        );
        assert_eq!(
            open(MINISTRAL3_14B, a_blind_batch()),
            Err("the blind batch serves Qwen3 dense only, not Ministral 3".into())
        );
        let one = open(MINISTRAL3_14B, CoreEngine::One).unwrap_err();
        assert!(one.contains("tokenizer.json"), "{one}");
        for config in &CATALOG_CONFIGS[..5] {
            for engine in [CoreEngine::One, a_blind_batch(), a_session()] {
                assert_eq!(open(config, engine), Ok(()), "{engine:?}");
            }
        }
    }

    /// On a GPU (`--ignored`, `make core-gpu`), with the models it names.
    mod gpu {
        use super::*;
        use crate::backend::{GenerationParams, LoadedModel, NoSink};
        use crate::prompt::Prompt;
        use crate::stepped::{self, LogitsSession};

        fn dir(var: &str) -> PathBuf {
            PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var}")))
        }

        fn artifacts(d: &Path) -> ModelArtifacts {
            let read = |f: &str| crate::fsread::read_model_file(d, f).unwrap();
            ModelArtifacts {
                config_json: read("config.json"),
                tokenizer_json: read("tokenizer.json"),
            }
        }

        /// Core passes the suite candle passes, loaded through the released key.
        fn suite(var: &str) {
            let d = dir(var);
            let weights = crate::shards::map_dir(&d).unwrap();
            let key = crate::keys::test_released_key(vec![7u8; 32]);
            let r = crate::conformance::check(
                &CoreEntry,
                artifacts(&d),
                &weights.as_files(),
                "cuda",
                &key,
                crate::conformance::Probe::chat,
            );
            assert_eq!(r, Ok(()));
        }

        #[test]
        #[ignore = "GPU: X0NE_INFER_CORE_QWEN3_0_6B"]
        fn core_passes_the_suite_0_6b() {
            suite("X0NE_INFER_CORE_QWEN3_0_6B");
        }

        #[test]
        #[ignore = "GPU: X0NE_INFER_CORE_QWEN3_8B"]
        fn core_passes_the_suite_8b() {
            suite("X0NE_INFER_CORE_QWEN3_8B");
        }

        /// `BatchEngine` driven directly, one request in slot 0, greedy on
        /// the device: its tokens, cut at the first end id.
        fn direct(
            engine: &mut x0ne_core_runtime::batch::BatchEngine,
            ids: &[u32],
            max: usize,
            eos: &[u32],
        ) -> Vec<u32> {
            use x0ne_core_runtime::batch::{ChunkIn, Mode, SlotOp, StepIn, StepKind};
            let s = engine.shape();
            let mut ops = vec![SlotOp::Idle; s.slots];
            let (mut done, mut live, mut out) = (0usize, false, Vec::new());
            while out.len() < max && !out.last().is_some_and(|t| eos.contains(t)) {
                let chunk = (!live && engine.next_kind() == StepKind::Prefill).then(|| {
                    let end = (done + s.chunk).min(ids.len());
                    ChunkIn {
                        slot: 0,
                        offset: done,
                        tokens: &ids[done..end],
                        last: end == ids.len(),
                        mode: Mode::Device,
                    }
                });
                ops[0] = if live {
                    SlotOp::Next { host_token: None }
                } else {
                    SlotOp::Idle
                };
                let word = engine.step(&StepIn { ops: &ops, chunk }).unwrap().words[0];
                match chunk {
                    Some(c) => {
                        done += c.tokens.len();
                        if c.last {
                            live = true;
                            out.push(word);
                        }
                    }
                    None if live => out.push(word),
                    None => {}
                }
            }
            ops[0] = SlotOp::Release;
            engine
                .step(&StepIn {
                    ops: &ops,
                    chunk: None,
                })
                .unwrap();
            ops[0] = SlotOp::Idle;
            while !engine.slot_free(0) {
                engine
                    .step(&StepIn {
                        ops: &ops,
                        chunk: None,
                    })
                    .unwrap();
            }
            if let Some(at) = out.iter().position(|t| eos.contains(t)) {
                out.truncate(at);
            }
            out
        }

        /// Three prompts: one of a few tokens, one under a chunk, one of
        /// several chunks.
        fn batch_prompts() -> Vec<String> {
            let line = "The river runs north past the old mill, and the town counts \
                        its bridges every spring. ";
            vec![
                "The capital of France is".into(),
                "Write a short list of three colors and say why each one matters.".into(),
                format!(
                    "{}Summarize the text above in one sentence.",
                    line.repeat(12)
                ),
            ]
        }

        /// The blind batch through the Engine (`CoreBatchModel` over
        /// `CoreBatchStep`) gives each prompt the tokens `BatchEngine` gives
        /// it driven directly, alone in slot 0: one request at a time, then
        /// all at once. A failure is a token the adapter or the step thread
        /// changed, or one that follows what the other slots hold.
        #[test]
        #[ignore = "GPU: X0NE_INFER_CORE_QWEN3_0_6B"]
        fn slot_session_matches_batch_engine() {
            let d = dir("X0NE_INFER_CORE_QWEN3_0_6B");
            let weights = crate::shards::map_dir(&d).unwrap();
            let files = weights.as_files();
            let shape = crate::core_batch::BatchShape {
                slots: 4,
                class: 1024,
                chunk: 64,
                cadence: 4,
                host_rows: 4,
            };
            let max = 48;
            let tokenizer = crate::prompt::text_only(
                tokenizers::Tokenizer::from_bytes(artifacts(&d).tokenizer_json).unwrap(),
            );
            let eos = crate::prompt::eos_ids(&tokenizer, &["<|im_end|>", "<|endoftext|>"]).unwrap();
            let prompts = batch_prompts();
            let want: Vec<(usize, String, usize)> = {
                let opened =
                    crate::core_backend::linked::Opened::of(&artifacts(&d), &files, "cuda")
                        .unwrap();
                let (cfg, _) = x0ne_core_runtime::config::read_any(&opened.config).unwrap();
                let source =
                    x0ne_core_runtime::st::SliceSource::new(files.index_json, &files.files)
                        .unwrap();
                let mut engine = x0ne_core_runtime::batch::BatchEngine::build(
                    cfg,
                    None,
                    &source,
                    x0ne_core_runtime::engine::EngineOptions {
                        max_ctx: shape.class,
                    },
                    crate::core_backend::linked::core_shape(shape),
                )
                .unwrap();
                prompts
                    .iter()
                    .map(|p| {
                        let ids =
                            crate::prompt::encode(&tokenizer, &Prompt::text(p.as_str())).unwrap();
                        let got = direct(&mut engine, &ids, max, &eos);
                        (ids.len(), tokenizer.decode(&got, true).unwrap(), got.len())
                    })
                    .collect()
            };
            let key = crate::keys::test_released_key(vec![7u8; 32]);
            let backend = crate::core_backend::linked::open_engine(
                artifacts(&d),
                "cuda",
                CoreEngine::Batch {
                    shape,
                    windows: crate::core_batch::Windows::same(std::time::Duration::from_millis(2)),
                },
            )
            .unwrap();
            let model = backend.load_files(&files, &key).unwrap();
            let check = |how: &str, i: usize, c: &crate::backend::Completion| {
                let (pt, text, ct) = &want[i];
                let ok = c.text == *text
                    && c.completion_tokens as usize == *ct
                    && c.prompt_tokens as usize == *pt;
                println!(
                    "MEASURE batch {how} prompt {i}: {pt} prompt tokens, {} generated, identical {ok}",
                    c.completion_tokens
                );
                ok
            };
            let mut same = 0;
            // One client's requests: a batch serves one key at a time.
            let client = crate::backend::BatchKey::Client([9u8; 32]);
            for (i, p) in prompts.iter().enumerate() {
                let c = model
                    .generate_turn_as(
                        client,
                        &Prompt::text(p.as_str()),
                        &GenerationParams::greedy(max),
                        None,
                        &mut NoSink,
                    )
                    .unwrap();
                same += usize::from(check("alone", i, &c));
            }
            let together: Vec<crate::backend::Completion> = std::thread::scope(|scope| {
                let model = &model;
                let runs: Vec<_> = prompts
                    .iter()
                    .map(|p| {
                        scope.spawn(move || {
                            model
                                .generate_turn_as(
                                    client,
                                    &Prompt::text(p.as_str()),
                                    &GenerationParams::greedy(max),
                                    None,
                                    &mut NoSink,
                                )
                                .unwrap()
                        })
                    })
                    .collect();
                runs.into_iter().map(|r| r.join().unwrap()).collect()
            });
            for (i, c) in together.iter().enumerate() {
                same += usize::from(check("together", i, c));
            }
            assert_eq!(same, 2 * prompts.len());
        }

        /// The five bench prompts: short, 31 tokens, 4k, 8k, 16k.
        fn prompts(model: &CoreModel) -> Vec<(&'static str, String)> {
            let p = dir("X0NE_INFER_CORE_PROMPTS");
            let text =
                |s: &str| std::fs::read_to_string(p.join(format!("{s}.prompt.txt"))).unwrap();
            let four = text("4k");
            let ids = model
                .tokenizer
                .encode(four.as_str(), true)
                .unwrap()
                .get_ids()
                .to_vec();
            let s31 = model.tokenizer.decode(&ids[..31], false).unwrap();
            vec![
                ("s20", text("short")),
                ("s31", s31),
                ("4k", four),
                ("8k", text("8k")),
                ("16k", text("16k")),
            ]
        }

        fn load(var: &str) -> CoreModel {
            let d = dir(var);
            let weights = crate::shards::map_dir(&d).unwrap();
            CoreModel::load(&artifacts(&d), &weights.as_files(), "cuda").unwrap()
        }

        /// `CoreModel::generate` (greedy, 256: the device path) gives the text
        /// and the count of `Engine::greedy`'s tokens cut at the first EOS.
        #[test]
        #[ignore = "GPU: X0NE_INFER_CORE_QWEN3_8B, X0NE_INFER_CORE_PROMPTS"]
        fn generate_is_cores_greedy() {
            let model = load("X0NE_INFER_CORE_QWEN3_8B");
            let prompts = prompts(&model);
            let mut same = 0;
            for (name, prompt) in &prompts {
                let ids = model
                    .tokenizer
                    .encode(prompt.as_str(), true)
                    .unwrap()
                    .get_ids()
                    .to_vec();
                let mut want = model.engine.lock().unwrap().greedy(&ids, 256).unwrap();
                if let Some(at) = want.iter().position(|t| model.eos_ids.contains(t)) {
                    want.truncate(at);
                }
                let want_text = model.tokenizer.decode(&want, true).unwrap();
                let (got, (pt, ct)) = model.generate(&Prompt::text(prompt.as_str()), 256).unwrap();
                let ok = got == want_text && ct as usize == want.len() && pt as usize == ids.len();
                println!(
                    "MEASURE generate vs greedy {name}: prompt {} tokens, {} generated, identical {ok}",
                    ids.len(),
                    ct
                );
                same += ok as usize;
            }
            assert_eq!(same, prompts.len());
        }

        /// A Core session that never picks on the device: the host reads
        /// each row and feeds each token.
        struct HostOnly<'e>(crate::core_backend::linked::CoreSession<'e>);

        impl LogitsSession for HostOnly<'_> {
            fn logits(&self) -> &[f32] {
                self.0.logits()
            }
            fn step(&mut self, token: u32) -> anyhow::Result<()> {
                self.0.step(token)
            }
            fn finish(self) -> anyhow::Result<()> {
                self.0.finish()
            }
        }

        fn on_host(
            model: &CoreModel,
            prompt: &Prompt,
            max_tokens: usize,
        ) -> crate::backend::Completion {
            let req = stepped::prepare(&model.tokenizer, prompt, max_tokens, model.context_tokens)
                .unwrap();
            let mut guard = model.engine.lock().unwrap();
            let engine = &mut *guard;
            stepped::run(
                &model.tokenizer,
                &model.eos_ids,
                &req,
                &GenerationParams::greedy(max_tokens),
                &mut NoSink,
                move |ids| {
                    let engine = engine;
                    Ok(HostOnly(
                        crate::core_backend::linked::CoreSession::Stepping(engine.session(ids)?),
                    ))
                },
            )
            .unwrap()
        }

        /// The host path (each row read, argmax on the host) gives the device
        /// path's answer; the time of each, on the same engine.
        #[test]
        #[ignore = "GPU: X0NE_INFER_CORE_QWEN3_8B, X0NE_INFER_CORE_PROMPTS"]
        fn the_device_path_is_the_host_path() {
            let model = load("X0NE_INFER_CORE_QWEN3_8B");
            let mut same = 0;
            let prompts = prompts(&model);
            for (name, prompt) in &prompts {
                let prompt = Prompt::text(prompt.as_str());
                let device = GenerationParams::greedy(256);
                let t0 = std::time::Instant::now();
                let d = model
                    .generate_streaming(&prompt, &device, &mut NoSink)
                    .unwrap();
                let td = t0.elapsed().as_secs_f64();
                let t1 = std::time::Instant::now();
                let h = on_host(&model, &prompt, 256);
                let th = t1.elapsed().as_secs_f64();
                let ok = d.text == h.text && d.completion_tokens == h.completion_tokens;
                println!(
                    "MEASURE device vs host {name}: {} tokens, identical {ok}, device {:.3} s, host {:.3} s",
                    d.completion_tokens, td, th
                );
                same += ok as usize;
            }
            assert_eq!(same, prompts.len());
        }
    }
}

/// SECURITY: gpt-oss is loaded under a served digest the catalog pins for the
/// family, or not at all: its receipt's reservation is found by that digest.
/// The two pins pass, in either case; another digest, one of the catalog's
/// other models and none are refused by name. A failure: a gpt-oss of other
/// bytes served, its reservation gone from its receipts.
#[test]
fn a_gpt_oss_the_catalog_does_not_pin_is_refused_by_name() {
    let catalog = crate::registry::Catalog::embedded();
    let pin = |name: &str| catalog.get(name).unwrap().digest_sha256.clone().unwrap();
    for name in ["gpt-oss:20b", "gpt-oss:120b"] {
        assert_eq!(super::gpt_oss::pinned(&pin(name)), Ok(()), "{name}");
        assert_eq!(super::gpt_oss::pinned(&pin(name).to_uppercase()), Ok(()));
    }
    for other in ["ab".repeat(32), pin("qwen3:0.6b"), String::new()] {
        let why = super::gpt_oss::pinned(&other).expect_err(&other);
        assert!(
            why.starts_with("gpt-oss: ") && why.contains("catalog"),
            "{why}"
        );
    }
}

/// SECURITY: the one load of x0ne Core's gpt-oss engine asks the rule above
/// first, of the digest of the files it was given, with nothing between that
/// could skip it: every start path (`--model-dir`, the store, a TD, sealed
/// weights) loads through it. Read in the source, which a build without
/// `cuda` does not compile. A failure: a path that puts unpinned weights on
/// the card.
#[test]
fn the_gpt_oss_loader_asks_the_catalogs_pin_before_any_weight() {
    let src = include_str!("gpt_oss.rs");
    let at = "GptOssEngine::load_from(";
    assert_eq!(src.matches(at).count(), 1, "one load of the engine");
    let load = &src[src.find("pub fn load(").unwrap()..src.find(at).unwrap()];
    assert!(
        load.contains("super::pinned(&opened.digest_hex).map_err(anyhow::Error::msg)?;"),
        "the engine is loaded without the catalog's pin"
    );
    for file in ["../core_backend.rs", "../main.rs", "../backend.rs"] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/core_backend")
            .join(file);
        let other = std::fs::read_to_string(path).unwrap();
        assert!(!other.contains(at), "{file} loads the engine itself");
    }
}

/// SECURITY: the scope `across_callers` is an engine of its own: it serves the
/// model that declares it and no other, no other engine serves that model, and
/// it takes no family but Qwen3 dense.
#[test]
fn the_engine_across_callers_and_its_model_go_together() {
    use crate::backend::Isolation;
    let shape = crate::cloud_config::SessionBatch {
        lanes: 32,
        max_ctx: 16384,
        chunk: 512,
        pages: 0,
    };
    let of = |b| CoreEngine::of(Some(&b));
    let across = of(crate::cloud_config::ScopedBatch::AcrossCallers(shape));
    let within = of(crate::cloud_config::ScopedBatch::SealedCaller(shape));
    assert!(matches!(across, CoreEngine::SessionAcross { .. }));
    assert_eq!(across.lanes(), Some(32));
    assert_eq!(across.serves(Isolation::ACROSS_CLIENTS), Ok(()));
    // The time of its turns is its model's, or none, and no other
    // engine has one.
    let injected =
        crate::cloud_config::InjectedModels::of(crate::cloud_config::InjectedModels::ONE);
    let mut config =
        crate::cloud_config::CloudConfig::new("qwen3:32b", [1; 32], [2; 32], 1, "cpu+gpu", 1, 1);
    let timed = |e: CoreEngine, c: &crate::cloud_config::CloudConfig| match e.timed(c) {
        CoreEngine::SessionAcross { turn, .. } => turn,
        _ => None,
    };
    let its = crate::cloud_config::InjectedModels::ONE[0].turn;
    assert_eq!(timed(across, &config), Some(its));
    assert_eq!(within.timed(&config), within);
    config.model = "qwen3:8b".into();
    assert_eq!(timed(across, &config), None);
    drop(injected);
    for other in [Isolation::NONE_OF_IT, Isolation::WITHIN_ONE_CLIENT] {
        assert!(across.serves(other).is_err());
    }
    for engine in [CoreEngine::One, within] {
        assert!(engine.serves(Isolation::ACROSS_CLIENTS).is_err());
    }
    assert_eq!(across.admits(Architecture::Qwen3), Ok(()));
    for arch in [
        Architecture::Qwen3Moe,
        Architecture::Ministral3,
        Architecture::GptOss,
    ] {
        assert!(across.admits(arch).is_err(), "{arch:?}");
    }
}
