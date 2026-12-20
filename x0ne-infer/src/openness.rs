//! What the engine knows about a model's openness, looked up by a digest of
//! its files — never by a name, which anyone can write in a config. A
//! generative base is looked up by its served-model digest (v2,
//! `model_digest.rs`: config, tokenizer, every weight file); one weight
//! file by its sha256.
//!
//! Levels, from the Open Source Initiative's Open Source AI Definition 1.0
//! (2024-10-28, <https://opensource.org/ai/open-source-ai-definition>):
//!
//! - `fully-open`: weights, the complete training code, and the training data
//!   (or, per OSAID, enough information to rebuild an equivalent set) are
//!   published under open licences. This table only says `fully-open` when
//!   the DATA itself is published, which is stricter than OSAID and matches
//!   Class I of the Linux Foundation's Model Openness Framework.
//! - `open-weights`: the weights are under an open licence; data or training
//!   code are not published.
//! - `unknown`: not in this table. Not a judgement: the engine has not checked.
//!
//! Each entry was measured on the date written (download, sha256, model card).
//! A licence is the one the publisher states for the weights; where the
//! repository holds no licence file, the entry says so.

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Level {
    FullyOpen,
    OpenWeights,
    Unknown,
}

#[derive(Debug, Clone, Serialize)]
pub struct Openness {
    pub level: Level,
    /// The key of a generative base: its served-model digest (v2).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub served_digest: Option<String>,
    /// The weight file's sha256: the file a known entry names.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weights_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weights_license: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<&'static str>,
}

struct Known {
    /// The sha256 of `model.safetensors`, when the weights are that one
    /// file. None when they come in shards: no shard is the model, and the
    /// index alone is not either (two shard sets under one index had one
    /// key), so a sharded base is found by its served digest only.
    sha256: Option<&'static str>,
    /// The served-model digest (v2) of the catalog entry with these
    /// weights; None for a model the catalog does not serve (the encoder).
    served_digest: Option<&'static str>,
    level: Level,
    name: &'static str,
    weights_license: &'static str,
    data: &'static str,
    code: &'static str,
    source: &'static str,
}

/// The weights as published. The first two entries: `model.safetensors`,
/// measured 2026-09-25/26.
const KNOWN: &[Known] = &[
    Known {
        sha256: Some("36d044c73655bb904f822915e6294ba3dae8e6e1af5e703e9d452f2d6a3a294f"),
        served_digest: Some("084ebfa73b958301de45a991f3f037bc5f50ac8e272d9813279b5c6641508d76"),
        level: Level::FullyOpen,
        name: "allenai/OLMo-2-0425-1B-Instruct",
        weights_license: "Apache-2.0",
        data: "published by Ai2: Dolma (pretraining), Tülu 3 SFT mix, \
               olmo-2-0425-1b-preference-mix (DPO), RLVR-MATH (RL)",
        code: "published by Ai2: OLMo-core (training), open-instruct (post-training), olmes (evaluation)",
        source: "https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct/tree/48d788eca847d4d7548f375ad03d3c9312f6139e",
    },
    Known {
        sha256: Some("f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"),
        served_digest: Some("b430888f3024072a1e7dd46e501bca046ed5fdd8e74397e3068a9a66d575d2a4"),
        level: Level::OpenWeights,
        name: "Qwen/Qwen3-0.6B",
        weights_license: "Apache-2.0",
        data: "not published",
        code: "inference code published; training code not published",
        source: "https://huggingface.co/Qwen/Qwen3-0.6B",
    },
    // Ministral 3 14B Instruct 2512, the bf16 weights the catalog serves: six
    // shards and their index, so no file's sha256 is its key. Measured
    // 2026-12-15 on the Hub, at the commit the catalog pins:
    // - the licence: the model card's metadata says `license: apache-2.0` and
    //   its text "This model is licensed under the Apache 2.0 License"; the
    //   repository has no LICENSE file, so the card is the only statement;
    // - the weights: the repository is public and not gated, and the LFS
    //   sha256 of its six shards are the catalog's;
    // - not fully open: the card names no training set and no training code.
    Known {
        sha256: None,
        served_digest: Some("ba565c1c9abcd7ef89a0c9e9ffbf66fc7cfee4a0a7e7d39caba4857d6b2d169b"),
        level: Level::OpenWeights,
        name: "mistralai/Ministral-3-14B-Instruct-2512-BF16",
        weights_license: "Apache-2.0",
        data: "not published",
        code: "inference code published (mistral-common, vLLM); training code not published",
        source: "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16/tree/e4cc03482199411cf0051723b3303e2c6a93c8b6",
    },
];

impl Level {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FullyOpen => "fully-open",
            Self::OpenWeights => "open-weights",
            Self::Unknown => "unknown",
        }
    }
}

fn found(
    k: Option<&Known>,
    served_digest: Option<String>,
    weights_sha256: Option<String>,
) -> Openness {
    match k {
        Some(k) => Openness {
            level: k.level,
            served_digest,
            weights_sha256: weights_sha256.or_else(|| k.sha256.map(Into::into)),
            name: Some(k.name),
            weights_license: Some(k.weights_license),
            data: Some(k.data),
            code: Some(k.code),
            source: Some(k.source),
        },
        None => Openness {
            level: Level::Unknown,
            served_digest,
            weights_sha256,
            name: None,
            weights_license: None,
            data: None,
            code: None,
            source: None,
        },
    }
}

/// By the sha256 of one weight file.
pub fn lookup(weights_sha256: &str) -> Openness {
    let k = KNOWN.iter().find(|k| {
        k.sha256
            .is_some_and(|s| s.eq_ignore_ascii_case(weights_sha256))
    });
    found(k, None, Some(weights_sha256.to_ascii_lowercase()))
}

/// By the served-model digest (v2): a generative base, one file or shards.
pub fn lookup_served(digest: &str) -> Openness {
    let k = KNOWN.iter().find(|k| {
        k.served_digest
            .is_some_and(|d| d.eq_ignore_ascii_case(digest))
    });
    found(k, Some(digest.to_ascii_lowercase()), None)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A failure means a model is declared open because of its NAME, or an
    /// unlisted model is declared anything but unknown.
    #[test]
    fn openness_is_keyed_on_the_weights_digest_only() {
        let o = lookup("36D044C73655BB904F822915E6294BA3DAE8E6E1AF5E703E9D452F2D6A3A294F");
        assert_eq!(o.level, Level::FullyOpen);
        assert_eq!(o.name, Some("allenai/OLMo-2-0425-1B-Instruct"));
        let o = lookup(&"0".repeat(64));
        assert_eq!(o.level, Level::Unknown);
        assert!(o.name.is_none() && o.data.is_none());
        assert_eq!(
            serde_json::to_value(lookup("x")).unwrap()["level"],
            "unknown"
        );
        for k in KNOWN {
            let Some(sha256) = k.sha256 else { continue };
            assert_eq!(sha256.len(), 64);
            assert!(sha256.chars().all(|c| c.is_ascii_hexdigit()));
        }
    }

    /// A generative entry's served digest is the catalog's pin of one entry,
    /// and follows from the catalog's own file hashes: a catalog that moves
    /// to other bytes leaves no level behind on the old digest's word. What
    /// the table says of the entry is what the catalog says: its repository
    /// and its licence. A weight file's sha256 alone finds no served model.
    #[test]
    fn a_generative_base_is_found_by_its_served_digest_only() {
        let catalog = crate::registry::Catalog::embedded();
        let mut served = Vec::new();
        for k in KNOWN {
            let Some(d) = k.served_digest else { continue };
            let Some(entry) = catalog
                .models
                .iter()
                .find(|e| e.digest_sha256.as_deref() == Some(d))
            else {
                // Out of the served catalog since 2026-11-04.
                assert_eq!(k.name, "allenai/OLMo-2-0425-1B-Instruct");
                continue;
            };
            served.push(entry.name.as_str());
            assert_eq!(entry.digest_sha256.as_deref(), Some(d), "{}", entry.name);
            assert_eq!(entry.catalog_digest().unwrap(), d, "{}", entry.name);
            assert_eq!(entry.repo, k.name, "{}", entry.name);
            assert_eq!(entry.license, k.weights_license, "{}", entry.name);
            assert!(k.source.contains(&entry.repo), "{}", entry.name);
            // A source that names a commit names the one the catalog pins.
            if let Some((_, commit)) = k.source.split_once("/tree/") {
                assert_eq!(commit, entry.revision, "{}", entry.name);
            }
            // One weight file: the table's sha256 is its. Shards: the table
            // names no file, and no shard or index stands for the model.
            let single = entry.files.iter().find(|f| f.path == "model.safetensors");
            assert_eq!(
                single.map(|f| f.sha256.as_str()),
                k.sha256,
                "{}",
                entry.name
            );
            assert_eq!(entry.is_sharded(), k.sha256.is_none(), "{}", entry.name);
            let o = lookup_served(d);
            assert_eq!((o.level, o.name), (k.level, Some(k.name)));
            assert_eq!(o.served_digest.as_deref(), Some(d));
            assert_eq!(o.weights_sha256.as_deref(), k.sha256, "{}", entry.name);
            if let Some(sha256) = k.sha256 {
                assert_eq!(lookup_served(sha256).level, Level::Unknown);
            }
            for f in entry.served_files() {
                assert_eq!(lookup_served(&f.sha256).level, Level::Unknown, "{}", f.path);
                if Some(f.sha256.as_str()) != k.sha256 {
                    assert_eq!(lookup(&f.sha256).level, Level::Unknown, "{}", f.path);
                }
            }
        }
        assert_eq!(served.len(), 2, "Qwen3-0.6B, Ministral 3 14B");
        assert_eq!(served, ["qwen3:0.6b", "ministral3:14b"]);
        let o = lookup_served(&"0".repeat(64));
        assert_eq!(o.level, Level::Unknown);
        assert!(o.weights_sha256.is_none() && o.name.is_none());
    }

    /// Ministral 3 14B, as the catalog serves it: open weights, by the served
    /// digest of its nine files and by nothing else. A failure means the
    /// engine says `unknown` of a model it serves and has checked, or says a
    /// level of it on the word of a name, a shard or another digest.
    #[test]
    fn ministral3_14b_is_open_weights_by_its_served_digest() {
        const DIGEST: &str = "ba565c1c9abcd7ef89a0c9e9ffbf66fc7cfee4a0a7e7d39caba4857d6b2d169b";
        let catalog = crate::registry::Catalog::embedded();
        let entry = catalog.get("ministral3:14b").unwrap();
        assert_eq!(entry.digest_sha256.as_deref(), Some(DIGEST));
        let o = lookup_served(DIGEST);
        assert_eq!(o.level, Level::OpenWeights);
        assert_eq!(o.name, Some("mistralai/Ministral-3-14B-Instruct-2512-BF16"));
        assert_eq!(o.weights_license, Some("Apache-2.0"));
        assert_eq!(o.data, Some("not published"));
        assert_eq!(
            o.source,
            Some(
                "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16/tree/\
                 e4cc03482199411cf0051723b3303e2c6a93c8b6"
            )
        );
        // Not fully open: the level this table keeps for published data.
        assert_ne!(o.level, Level::FullyOpen);
        // Six shards: no one file is the model, and the answer names none.
        assert!(o.weights_sha256.is_none());
        let v = serde_json::to_value(&o).unwrap();
        assert_eq!(v["level"], "open-weights");
        assert_eq!(v["served_digest"], DIGEST);
        assert!(v.get("weights_sha256").is_none(), "{v}");
        // The digest in upper case is the same digest; one digit off is not.
        assert_eq!(
            lookup_served(&DIGEST.to_ascii_uppercase()).level,
            Level::OpenWeights
        );
        let off = format!("{}c", &DIGEST[..63]);
        assert_ne!(off, DIGEST);
        assert_eq!(lookup_served(&off).level, Level::Unknown);
        // Neither its name nor its repository is a key.
        for name in [
            "ministral3:14b",
            "mistralai/Ministral-3-14B-Instruct-2512-BF16",
        ] {
            assert_eq!(lookup_served(name).level, Level::Unknown);
            assert_eq!(lookup(name).level, Level::Unknown);
        }
        // The digest of a served model is not a weight file's sha256.
        assert_eq!(lookup(DIGEST).level, Level::Unknown);
    }

    /// Every entry has a key and says a level; no key is written twice, so no
    /// lookup depends on the order of the table.
    #[test]
    fn every_entry_has_a_key_of_its_own_and_a_level() {
        let mut keys = std::collections::BTreeSet::new();
        for k in KNOWN {
            assert!(
                k.sha256.is_some() || k.served_digest.is_some(),
                "{}",
                k.name
            );
            assert_ne!(k.level, Level::Unknown, "{}", k.name);
            for key in k.sha256.iter().chain(k.served_digest.iter()) {
                assert_eq!(key.len(), 64, "{}", k.name);
                assert!(
                    key.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
                    "{}",
                    k.name
                );
                assert!(keys.insert(*key), "{}: {key} is written twice", k.name);
            }
        }
    }
}
