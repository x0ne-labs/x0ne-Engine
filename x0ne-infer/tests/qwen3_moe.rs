//! Qwen3-MoE (`model_type` qwen3_moe): the family is detected and read, the
//! Core backend takes its config as written, and x0ne Core's strict reader is
//! the one that refuses the variants Core does not implement.
//!
//! The fixture is Qwen/Qwen3-30B-A3B's `config.json` as published (sha256
//! below). Core's reader is compiled here from this tree's copy of its files
//! (`x0ne-core/runtime/src/`), read in place: the code the Core backend links.

use sha2::{Digest, Sha256};
use x0ne_infer::arch::{Architecture, SUPPORTED};
use x0ne_infer::core_backend::core_config;
use x0ne_infer::model_spec::{ModelSpec, MoeSpec};
use x0ne_infer::server::ChatMessage;

#[allow(dead_code, clippy::all, clippy::pedantic)]
#[rustfmt::skip]
#[path = "../../x0ne-core/runtime/src/config.rs"]
mod config;
#[allow(dead_code, clippy::all, clippy::pedantic)]
#[rustfmt::skip]
#[path = "../../x0ne-core/runtime/src/error.rs"]
mod error;
// `config.rs` names it `crate::Error`, as in Core's runtime.
use error::Error;
// `config.rs` checks a Mistral Large 3 checkpoint through Core's `st::TensorSource`: the two items it names, declared
// as `x0ne-core/runtime/src/st.rs` declares them, without the rest of that file.
#[allow(dead_code)]
mod st {
    pub struct TensorView<'a> {
        pub dtype: safetensors::Dtype,
        pub shape: Vec<usize>,
        pub data: &'a [u8],
    }
    pub trait TensorSource {
        fn names(&self) -> Vec<String>;
        fn tensor(&self, name: &str) -> crate::error::Result<TensorView<'_>>;
    }
}

const CONFIG: &[u8] = include_bytes!("arch/qwen3_moe/config.json");
const CONFIG_SHA256: &str = "2850ddb3bf7aecad20b611e2d44f3077fc8193f4827c93beddd4c02ad63c2297";

/// The fixture with `edit` applied.
fn edited(edit: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>)) -> Vec<u8> {
    let mut v: serde_json::Value = serde_json::from_slice(CONFIG).unwrap();
    edit(v.as_object_mut().unwrap());
    serde_json::to_vec(&v).unwrap()
}

/// A failure means the published config of a Qwen3-MoE model is not read as
/// one: another family, another expert block, or a prompt that is not Qwen3's.
#[test]
fn qwen3_moe_config_detected_and_parsed() {
    let sha: String = Sha256::digest(CONFIG)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(sha, CONFIG_SHA256, "the fixture is not the published file");

    assert_eq!(
        Architecture::detect(CONFIG).unwrap(),
        Architecture::Qwen3Moe
    );
    assert_eq!(Architecture::Qwen3Moe.name(), "qwen3_moe");
    assert_eq!(
        serde_json::to_value(Architecture::Qwen3Moe).unwrap(),
        "qwen3_moe"
    );
    assert_eq!(
        SUPPORTED,
        "qwen3, qwen3_moe, olmo2, olmo3, ministral3, gpt_oss"
    );
    for alone in [
        r#"{"model_type":"qwen3_moe"}"#,
        r#"{"architectures":["Qwen3MoeForCausalLM"]}"#,
    ] {
        assert_eq!(
            Architecture::detect(alone.as_bytes()).unwrap(),
            Architecture::Qwen3Moe,
            "{alone}"
        );
    }

    let spec = ModelSpec::parse(CONFIG).unwrap();
    assert_eq!(spec.arch, Architecture::Qwen3Moe);
    assert_eq!(
        spec.moe,
        Some(MoeSpec {
            num_experts: 128,
            num_experts_per_tok: 8,
            moe_intermediate_size: 768,
        })
    );
    assert_eq!(spec.decoder.arch, Architecture::Qwen3Moe);
    assert_eq!(spec.decoder.max_position_embeddings, 40960);
    assert_eq!(
        (spec.decoder.num_layers, spec.decoder.hidden_size),
        (48, 2048)
    );

    // A dense config has no expert block.
    let dense = ModelSpec::parse(include_bytes!("arch/qwen3/config.json")).unwrap();
    assert_eq!((dense.arch, dense.moe), (Architecture::Qwen3, None));

    // The chat template is Qwen3's, byte for byte: same markers, same prompt.
    assert_eq!(
        Architecture::Qwen3Moe.control_markers(),
        Architecture::Qwen3.control_markers()
    );
    let chat = [
        ChatMessage {
            role: "system".into(),
            content: "Be brief.".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: "Hello".into(),
        },
    ];
    assert_eq!(
        Architecture::Qwen3Moe.chat_prompt(&chat),
        Architecture::Qwen3.chat_prompt(&chat)
    );
}

/// A failure means a config whose `model_type` and class name two different
/// families was loaded as one of them: sparse weights read as dense, or the
/// reverse.
#[test]
fn qwen3_moe_class_type_mismatch_refused() {
    for (json, says) in [
        (
            r#"{"model_type":"qwen3_moe","architectures":["Qwen3ForCausalLM"]}"#,
            "model_type says qwen3_moe but architectures says qwen3",
        ),
        (
            r#"{"model_type":"qwen3","architectures":["Qwen3MoeForCausalLM"]}"#,
            "model_type says qwen3 but architectures says qwen3_moe",
        ),
    ] {
        let err = Architecture::detect(json.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(err.contains(says), "{json}: {err}");
    }
    let mismatch = edited(|c| {
        c.insert(
            "architectures".into(),
            serde_json::json!(["Qwen3ForCausalLM"]),
        );
    });
    assert!(ModelSpec::parse(&mismatch).is_err());
    assert!(core_config(&mismatch).is_err());
}

/// A failure means the Core backend refuses a Qwen3-MoE config, rewrites it
/// on the way to Core, or serves a family Core does not run.
#[test]
fn core_config_accepts_qwen3_moe() {
    let passed: serde_json::Value = serde_json::from_str(&core_config(CONFIG).unwrap()).unwrap();
    let written: serde_json::Value = serde_json::from_slice(CONFIG).unwrap();
    assert_eq!(passed, written, "the config reaches Core as written");

    let err = core_config(include_bytes!("arch/olmo2/config.json"))
        .unwrap_err()
        .to_string();
    assert_eq!(
        err,
        "--backend core serves Qwen3 dense, Qwen3-MoE, Ministral 3 and gpt-oss only, not olmo2"
    );
}

/// A failure means a Qwen3-MoE variant Core does not implement (dense layers
/// among the sparse ones, top-k weights left unnormalised, more experts per
/// token than experts) got past Core's reader on the Core backend's path.
#[test]
fn core_refuses_moe_variants() {
    let (base, moe) = config::read_any(&core_config(CONFIG).unwrap()).unwrap();
    let moe = moe.expect("a Qwen3-MoE config").moe;
    assert_eq!(
        (
            moe.num_experts,
            moe.num_experts_per_tok,
            moe.moe_intermediate_size
        ),
        (128, 8, 768)
    );
    assert_eq!(base.max_position_embeddings, 40960);

    let variants: [(&str, serde_json::Value, &str); 4] = [
        (
            "decoder_sparse_step",
            2.into(),
            "decoder_sparse_step is not 1",
        ),
        (
            "mlp_only_layers",
            serde_json::json!([0]),
            "mlp_only_layers is not empty",
        ),
        ("norm_topk_prob", false.into(), "norm_topk_prob is not true"),
        (
            "num_experts_per_tok",
            129.into(),
            "num_experts_per_tok exceeds num_experts",
        ),
    ];
    for (key, value, says) in variants {
        let variant = edited(|c| {
            c.insert(key.into(), value.clone());
        });
        // Engine passes the config as written: the refusal is Core's.
        let for_core = core_config(&variant).unwrap_or_else(|e| panic!("{key} = {value}: {e}"));
        let err = config::read_any(&for_core)
            .expect_err("a variant Core does not implement")
            .to_string();
        assert!(err.contains(says), "{key} = {value}: {err}");
    }
}
