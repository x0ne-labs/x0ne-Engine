//! The model catalog: a name maps to one pinned set of bytes.
//!
//! Same idea as a `Cargo.lock` checksum: the name is only a handle, what is
//! trusted is the revision and the sha256 of every file. The catalog is
//! untrusted input when it comes from `--catalog`, so every field is checked
//! here, and the embedded one goes through the same checks.

use std::collections::BTreeSet;

use serde::Deserialize;

/// The catalog shipped inside the binary.
pub const EMBEDDED: &str = include_str!("../../catalog/models.toml");

/// Families of the catalog, those x0ne Core runs: Qwen3 (2026-11-04),
/// Ministral 3's text model (2026-12-12) and gpt-oss (pinned 2026-12-19,
/// served one answer at a time since Engine's decode loop drives x0ne Core's
/// gpt-oss session, `core_backend::gpt_oss`). A catalog entry for anything
/// else would download bytes the server then refuses. `arch.rs` still reads
/// OLMo.
pub const ARCHITECTURES: &[&str] = &["qwen3", "ministral3", "gpt_oss"];

const MAX_FILE_BYTES: u64 = 256 << 30;

/// The longest [`Entry::reservation`]: a statement, not a document; every receipt carries it.
pub const MAX_RESERVATION_BYTES: usize = 512;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Catalog {
    pub models: Vec<Entry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub name: String,
    pub repo: String,
    pub revision: String,
    pub architecture: String,
    pub license: String,
    #[serde(default)]
    pub openness: Option<String>,
    #[serde(default)]
    pub measured: Option<String>,
    /// The served-model digest (v2, `model_digest`) of [`Entry::served_files`]:
    /// what the engine reports and every receipt carries; the TD and the client
    /// refuse any other. Must equal [`Entry::catalog_digest`]. Absent: not served in cloud mode.
    #[serde(default)]
    pub digest_sha256: Option<String>,
    /// What every receipt of this model signs as `model_reservation`: a quality gate it is
    /// served with red, say. Known to the server by the served digest ([`reservation_of`]).
    #[serde(default)]
    pub reservation: Option<String>,
    pub files: Vec<FileSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct FileSpec {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Raw {
    schema: u32,
    #[serde(default)]
    model: Vec<Entry>,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum CatalogError {
    #[error("catalog is not valid TOML for schema 1: {0}")]
    Syntax(String),
    #[error("catalog schema {0} is not supported (this build reads schema 1)")]
    Schema(u32),
    #[error("catalog entry {name:?}: {reason}")]
    Entry { name: String, reason: String },
}

impl Entry {
    /// `qwen3:0.6b` → (`qwen3`, `0.6b`). Valid after `Catalog::parse`.
    pub fn family_tag(&self) -> (&str, &str) {
        split_name(&self.name).unwrap_or((&self.name, ""))
    }

    /// True when the weights come in shards and their index.
    pub fn is_sharded(&self) -> bool {
        self.files.iter().any(|f| f.path == INDEX)
    }

    /// What a served model is made of: every file but LICENSE, NOTICE and
    /// USAGE_POLICY (a release's usage policy, OpenAI's for gpt-oss), which
    /// the engine never reads.
    pub fn served_files(&self) -> impl Iterator<Item = &FileSpec> {
        self.files
            .iter()
            .filter(|f| !matches!(f.path.as_str(), "LICENSE" | "NOTICE" | "USAGE_POLICY"))
    }

    /// The weight files: `model.safetensors`, or every shard.
    pub fn weight_files(&self) -> impl Iterator<Item = &FileSpec> {
        self.files
            .iter()
            .filter(|f| f.path == "model.safetensors" || is_shard(&f.path))
    }

    /// The served-model digest the catalog's own sha256s give: what `pull`
    /// installs, file by file, can only be served under this value.
    pub fn catalog_digest(&self) -> Result<String, String> {
        crate::model_digest::from_hashes(
            self.served_files()
                .map(|f| (f.path.as_str(), f.sha256.as_str())),
        )
    }

    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// Why cloud mode does not serve this entry, if it does not: no pinned
    /// served digest, single file or sharded; or a family x0ne Core's engine
    /// of one answer at a time does not take (`CoreEngine::admits`, the TD's
    /// own judgement at load), its digest pinned or not. One test for the TD
    /// (exit 96), the relay, which asks it before any VM exists, and the
    /// cloud CLI's list (`x0ne-engine-cloud/src/catalog.rs`).
    pub fn cloud_refusal(&self) -> Option<String> {
        if self.digest_sha256.is_none() {
            return Some(format!(
                "{}: no served digest pinned yet, not served in cloud mode",
                self.name
            ));
        }
        let engine = match crate::arch::Architecture::from_name(&self.architecture) {
            Some(arch) => crate::core_backend::CoreEngine::One.admits(arch),
            None => Err(format!(
                "architecture {:?} is not one this engine reads",
                self.architecture
            )),
        };
        engine.err().map(|why| format!("{}: {why}", self.name))
    }

    /// The TD's last check before it serves: the digest of what `pull`
    /// installed (the merge, for shards) is the catalog's pin.
    pub fn check_served_digest(&self, got: &str) -> Result<(), String> {
        match self.digest_sha256.as_deref() {
            Some(pin) if pin == got => Ok(()),
            Some(pin) => Err(format!(
                "{}: served digest {got} is not the catalog's pin {pin}; not served",
                self.name
            )),
            None => Err(self.cloud_refusal().unwrap_or_default()),
        }
    }
}

const INDEX: &str = "model.safetensors.index.json";

/// `family:tag`, each `[a-z0-9][a-z0-9._-]{0,31}`. Starting with an
/// alphanumeric means neither part can be `.` or `..`: both become path
/// components of the cache.
pub fn split_name(name: &str) -> Option<(&str, &str)> {
    let (family, tag) = name.split_once(':')?;
    let ok = |s: &str| {
        (1..=32).contains(&s.len())
            && s.as_bytes()[0].is_ascii_alphanumeric()
            && s.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"._-".contains(&b))
    };
    (ok(family) && ok(tag)).then_some((family, tag))
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_repo(s: &str) -> bool {
    let Some((owner, name)) = s.split_once('/') else {
        return false;
    };
    let ok = |p: &str| {
        (1..=96).contains(&p.len())
            && p.as_bytes()[0].is_ascii_alphanumeric()
            && p.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    };
    ok(owner) && ok(name) && !s.contains("..")
}

/// One line of printable ASCII, 1 to [`MAX_RESERVATION_BYTES`], no space at its ends: it is signed
/// into receipts and shown to a person as it is.
fn is_reservation(r: &str) -> bool {
    (1..=MAX_RESERVATION_BYTES).contains(&r.len())
        && r.trim() == r
        && r.bytes().all(|b| (b' '..=b'~').contains(&b))
}

fn is_shard(p: &str) -> bool {
    // model-00001-of-00002.safetensors
    let Some(mid) = p
        .strip_prefix("model-")
        .and_then(|r| r.strip_suffix(".safetensors"))
    else {
        return false;
    };
    let Some((a, b)) = mid.split_once("-of-") else {
        return false;
    };
    !a.is_empty() && !b.is_empty() && a.bytes().chain(b.bytes()).all(|c| c.is_ascii_digit())
}

/// Allow-list of file names. Everything not on it is refused, which is how
/// pickle checkpoints and repository Python stay out without a deny-list.
fn check_path(p: &str) -> Result<(), String> {
    const NAMED: &[&str] = &[
        "config.json",
        "tokenizer.json",
        "model.safetensors",
        INDEX,
        "LICENSE",
        "NOTICE",
        "USAGE_POLICY",
    ];
    if NAMED.contains(&p) || is_shard(p) {
        return Ok(());
    }
    let ext = std::path::Path::new(p)
        .extension()
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let ext = ext.to_str().unwrap_or("");
    let why = if ["bin", "pt", "pth", "pkl", "pickle", "ckpt"].contains(&ext) {
        "pickle checkpoints can run code when loaded; only safetensors weights are accepted"
    } else if ext == "py" {
        "repository Python is remote code; this engine never runs it"
    } else {
        "not a file the engine reads (config.json, tokenizer.json, model.safetensors, \
         model-N-of-M.safetensors + model.safetensors.index.json, LICENSE, NOTICE, USAGE_POLICY)"
    };
    Err(format!("file {p:?} refused: {why}"))
}

fn check_entry(e: &Entry) -> Result<(), String> {
    split_name(&e.name)
        .ok_or("name must be family:tag, lowercase [a-z0-9._-], each part at most 32")?;
    if !is_repo(&e.repo) {
        return Err(format!("repo {:?} is not owner/name", e.repo));
    }
    if !is_hex(&e.revision, 40) {
        return Err(format!(
            "revision {:?} must be a full commit sha (40 lowercase hex): a branch or tag can move",
            e.revision
        ));
    }
    if !ARCHITECTURES.contains(&e.architecture.as_str()) {
        return Err(format!(
            "architecture {:?} is not served by this engine ({})",
            e.architecture,
            ARCHITECTURES.join(", ")
        ));
    }
    if e.license.trim().is_empty() || e.license.len() > 64 {
        return Err("license must be a short non-empty SPDX-like name".into());
    }
    if let Some(d) = &e.digest_sha256 {
        if !is_hex(d, 64) {
            return Err("digest_sha256 must be 64 lowercase hex".into());
        }
    }
    if e.reservation.as_deref().is_some_and(|r| !is_reservation(r)) {
        return Err(format!(
            "reservation must be one line of printable ASCII, 1 to {MAX_RESERVATION_BYTES} bytes, \
             no space at its ends"
        ));
    }
    if e.files.is_empty() {
        return Err("files is empty".into());
    }
    check_files(e)?;
    if let Some(d) = &e.digest_sha256 {
        let want = e.catalog_digest()?;
        if *d != want {
            return Err(format!(
                "digest_sha256 {d} is not the served-model digest of the files listed ({want})"
            ));
        }
    }
    Ok(())
}

fn check_files(e: &Entry) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    for f in &e.files {
        check_path(&f.path)?;
        if !seen.insert(f.path.as_str()) {
            return Err(format!("file {:?} listed twice", f.path));
        }
        if !is_hex(&f.sha256, 64) {
            return Err(format!(
                "file {:?}: sha256 must be 64 lowercase hex",
                f.path
            ));
        }
        if f.size == 0 || f.size > MAX_FILE_BYTES {
            return Err(format!("file {:?}: size {} out of range", f.path, f.size));
        }
    }
    for needed in ["config.json", "tokenizer.json"] {
        if !seen.contains(needed) {
            return Err(format!("{needed} is missing"));
        }
    }
    let single = seen.contains("model.safetensors");
    let shards = e.files.iter().filter(|f| is_shard(&f.path)).count();
    match (single, seen.contains(INDEX), shards) {
        (true, false, 0) | (false, true, 1..) => Ok(()),
        (true, _, _) => Err("model.safetensors and shards: list one or the other".into()),
        _ => Err(
            "weights missing: model.safetensors, or shards with model.safetensors.index.json"
                .into(),
        ),
    }
}

/// The entry of the embedded catalog pinned under this served digest, whatever name or `--catalog`
/// it is served under; `None` for a model the catalog lacks.
fn pinned_under(digest_hex: &str) -> Option<&'static Entry> {
    static EMBEDDED_CATALOG: std::sync::OnceLock<Catalog> = std::sync::OnceLock::new();
    let catalog = EMBEDDED_CATALOG.get_or_init(Catalog::embedded);
    let is_it = |d: &str| d.eq_ignore_ascii_case(digest_hex);
    catalog
        .models
        .iter()
        .find(|e| e.digest_sha256.as_deref().is_some_and(is_it))
}

/// The reservation the embedded catalog holds for the model of this served digest; `None` for a
/// model without one, or that the catalog lacks.
pub fn reservation_of(digest_hex: &str) -> Option<&'static str> {
    pinned_under(digest_hex)?.reservation.as_deref()
}

/// Whether the embedded catalog pins this served digest for a gpt-oss.
pub fn is_gpt_oss_digest(digest_hex: &str) -> bool {
    pinned_under(digest_hex).is_some_and(|e| crate::harmony::is_gpt_oss(&e.name))
}

/// Whether `name` is what the embedded catalog calls the model of this served digest, or the
/// digest itself.
pub fn is_named(digest_hex: &str, name: &str) -> bool {
    pinned_under(digest_hex)
        .is_some_and(|e| name == e.name || name.eq_ignore_ascii_case(digest_hex))
}

/// Why a session of `model` is not given weights its owner sealed, if it is not: gpt-oss is served
/// from the catalog's files alone, by whose digest its receipt states its reservation. One rule for
/// the relay, before any VM exists, and the TD, before it reads or fetches them (exit 96).
pub fn sealed_refusal(model: &str) -> Option<String> {
    crate::harmony::is_gpt_oss(model).then(|| {
        format!(
            "{model}: served from the catalog's published files only, not from weights sealed by \
             their owner"
        )
    })
}

impl Catalog {
    pub fn parse(text: &str) -> Result<Self, CatalogError> {
        let raw: Raw = toml::from_str(text).map_err(|e| CatalogError::Syntax(e.to_string()))?;
        if raw.schema != 1 {
            return Err(CatalogError::Schema(raw.schema));
        }
        let mut names = BTreeSet::new();
        for e in &raw.model {
            check_entry(e).map_err(|reason| CatalogError::Entry {
                name: e.name.clone(),
                reason,
            })?;
            if !names.insert(e.name.as_str()) {
                return Err(CatalogError::Entry {
                    name: e.name.clone(),
                    reason: "name listed twice".into(),
                });
            }
        }
        Ok(Self { models: raw.model })
    }

    pub fn embedded() -> Self {
        Self::parse(EMBEDDED).expect("the embedded catalog is validated by the tests")
    }

    /// The entry for `name`, or a sentence saying what exists instead.
    pub fn get(&self, name: &str) -> Result<&Entry, String> {
        if let Some(e) = self.models.iter().find(|e| e.name == name) {
            return Ok(e);
        }
        let family = name.split(':').next().unwrap_or(name);
        let tags: Vec<&str> = self
            .models
            .iter()
            .filter(|e| e.family_tag().0 == family)
            .map(|e| e.name.as_str())
            .collect();
        Err(if tags.is_empty() {
            let all: Vec<&str> = self.models.iter().map(|e| e.name.as_str()).collect();
            format!(
                "{name:?} is not in the catalog. Available: {}",
                all.join(", ")
            )
        } else {
            format!(
                "{name:?} is not in the catalog. Name a tag: {}",
                tags.join(", ")
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHA: &str = "0000000000000000000000000000000000000000000000000000000000000000";
    const REV: &str = "c1899de289a04d12100db370d81485cdf75e47ca";

    fn entry(files: &str) -> String {
        format!(
            "schema = 1\n[[model]]\nname = \"m:1\"\nrepo = \"o/m\"\nrevision = \"{REV}\"\n\
             architecture = \"qwen3\"\nlicense = \"Apache-2.0\"\nfiles = [{files}]\n"
        )
    }
    fn f(path: &str) -> String {
        format!("{{ path = \"{path}\", size = 1, sha256 = \"{SHA}\" }},")
    }
    fn base() -> String {
        f("config.json") + &f("tokenizer.json")
    }
    /// `text` with its one entry pinned to the digest of its own files.
    fn pinned(text: &str) -> (String, String) {
        let d = Catalog::parse(text).unwrap().models[0]
            .catalog_digest()
            .unwrap();
        let t = text.replace(
            "license = ",
            &format!("digest_sha256 = \"{d}\"\nlicense = "),
        );
        (t, d)
    }
    fn reason(text: &str) -> String {
        match Catalog::parse(text) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("accepted:\n{text}"),
        }
    }

    #[test]
    fn the_embedded_catalog_is_valid_and_has_the_reference_model() {
        let c = Catalog::embedded();
        let q = c.get("qwen3:0.6b").unwrap();
        assert_eq!(q.architecture, "qwen3");
        // An entry's family is its name's: nothing else is in the catalog.
        // gpt-oss's name writes its family with a hyphen, as OpenAI and
        // Ollama do; its architecture is its config's model_type, gpt_oss.
        for e in &c.models {
            let family = match e.family_tag().0 {
                "gpt-oss" => "gpt_oss",
                other => other,
            };
            assert_eq!(e.architecture, family, "{}", e.name);
            assert!(
                ARCHITECTURES.contains(&e.architecture.as_str()),
                "{}",
                e.name
            );
        }
        let families: BTreeSet<&str> = c.models.iter().map(|e| e.family_tag().0).collect();
        assert_eq!(
            families.into_iter().collect::<Vec<_>>(),
            ["gpt-oss", "ministral3", "qwen3"]
        );
    }

    /// Two independent measurements of the same bytes must agree: the
    /// openness table (2026-09-25) and the catalog (2026-10-10).
    #[test]
    fn catalog_weights_agree_with_the_openness_table() {
        for e in Catalog::embedded().models {
            let Some(w) = e.files.iter().find(|f| f.path == "model.safetensors") else {
                continue;
            };
            let o = crate::openness::lookup(&w.sha256);
            if let Some(level) = &e.openness {
                assert_eq!(o.level.as_str(), level, "{}", e.name);
            }
        }
    }

    /// Cloud mode serves an entry, sharded or not, only when the catalog pins
    /// its served digest (the TD checks it before serving, the relay refuses a
    /// TD whose digest differs): every entry it serves pins one. A pinned
    /// entry is refused for its family alone, when x0ne Core's engine of one
    /// answer at a time does not take it (`CoreEngine::admits`, the TD's own
    /// judgement at load): it takes every family of the catalog, gpt-oss
    /// since Engine drives its session.
    #[test]
    fn every_cloud_servable_entry_pins_its_served_digest() {
        let mut served = Vec::new();
        for e in Catalog::embedded().models {
            match e.cloud_refusal() {
                None => {
                    assert!(
                        e.digest_sha256.as_deref().is_some_and(|d| is_hex(d, 64)),
                        "{}: served in cloud mode without a served digest",
                        e.name
                    );
                    served.push(e.name.clone());
                }
                Some(why) if e.digest_sha256.is_none() => {
                    assert!(why.contains("no served digest pinned yet"), "{why}");
                }
                Some(why) => {
                    let arch = crate::arch::Architecture::from_name(&e.architecture).unwrap();
                    let engine = crate::core_backend::CoreEngine::One.admits(arch);
                    let no = engine.expect_err(&format!("{}: pinned yet refused", e.name));
                    assert_eq!(why, format!("{}: {no}", e.name));
                }
            }
        }
        assert_eq!(
            served,
            [
                "qwen3:0.6b",
                "qwen3:1.7b",
                "qwen3:8b",
                "qwen3:14b",
                "qwen3:32b",
                "ministral3:14b",
                "gpt-oss:20b",
                "gpt-oss:120b"
            ]
        );
    }

    /// The pins, frozen. Each is the v2 digest of the entry's own files
    /// (`catalog_digest`; the coreutils command of docs/cloud.md gives the same).
    /// A failure means a served model changed, or the definition did.
    #[test]
    fn the_pins_are_the_v2_digests_of_the_catalog_files() {
        let c = Catalog::embedded();
        for (name, pin) in [
            (
                "qwen3:0.6b",
                "b430888f3024072a1e7dd46e501bca046ed5fdd8e74397e3068a9a66d575d2a4",
            ),
            (
                "qwen3:1.7b",
                "24d5d12d410a39c0349f16d8f491bc826bf5779e284dfff04fced644383b7dba",
            ),
            (
                "qwen3:8b",
                "e1776f7c45e778bbca09ccad38b8b57508da04d862019453ad287cf6715a3b81",
            ),
            (
                "qwen3:14b",
                "a59e04e0949a1f57b3c602fc728a5c8577e9ad06ebc96455259d1fd68452ea1f",
            ),
            (
                "qwen3:32b",
                "745f026c07a33ff5c1b704b04efff392168f4312244e9d1027f26b0c9ae10f51",
            ),
            (
                "ministral3:14b",
                "ba565c1c9abcd7ef89a0c9e9ffbf66fc7cfee4a0a7e7d39caba4857d6b2d169b",
            ),
            (
                "gpt-oss:20b",
                "3d675142eb550fc787556e9c129489bfe0372c4c5786e228b747cc2c817dc2f1",
            ),
            (
                "gpt-oss:120b",
                "b5f2242d4341d80bc5ad2c490287c21161f92c44809ede1ccebad681e41ec296",
            ),
        ] {
            let e = c.get(name).unwrap();
            assert_eq!(e.digest_sha256.as_deref(), Some(pin), "{name}");
            assert_eq!(e.catalog_digest().unwrap(), pin, "{name}");
            // LICENSE is listed, downloaded, and outside the digest.
            let has_licence = e.files.iter().any(|f| f.path == "LICENSE");
            assert_eq!(
                has_licence,
                e.served_files().count() < e.files.len(),
                "{name}"
            );
        }
    }

    /// A pin that is not the digest of the files listed could never be served:
    /// every served file is checked against those sha256s. Refused at parse.
    #[test]
    fn a_pin_other_than_the_files_digest_is_refused() {
        let (ok, d) = pinned(&entry(&(base() + &f("model.safetensors"))));
        assert!(Catalog::parse(&ok).is_ok());
        let other = "1".repeat(64);
        let r = reason(&ok.replace(&d, &other));
        assert!(
            r.contains("is not the served-model digest") && r.contains(&d),
            "{r}"
        );
    }

    /// OpenAI's releases carry their usage policy beside their licence, in a
    /// file named USAGE_POLICY: an entry lists it as it lists LICENSE, it is
    /// downloaded and checked as every file listed is, and like LICENSE it is
    /// no served file and no part of the digest. Any other name stays out.
    #[test]
    fn a_usage_policy_is_listed_beside_the_licence_outside_the_digest() {
        let weights = base() + &f("model.safetensors");
        let with = entry(&(weights.clone() + &f("LICENSE") + &f("USAGE_POLICY")));
        let c = Catalog::parse(&with).unwrap();
        let e = &c.models[0];
        assert_eq!(e.files.len(), 5);
        let served: Vec<&str> = e.served_files().map(|f| f.path.as_str()).collect();
        assert_eq!(
            served,
            ["config.json", "tokenizer.json", "model.safetensors"]
        );
        let alone = Catalog::parse(&entry(&weights)).unwrap();
        assert_eq!(
            e.catalog_digest().unwrap(),
            alone.models[0].catalog_digest().unwrap()
        );
        let r = reason(&entry(&(weights + &f("USAGE"))));
        assert!(r.contains("LICENSE, NOTICE, USAGE_POLICY)"), "{r}");
    }

    /// Frozen 2026-10-16 from the Hub API tree at each commit. A failure means
    /// the catalog changed what `qwen3:8b`, `:14b` or `:32b` downloads.
    #[test]
    fn the_large_qwen3_entries_are_pinned() {
        let c = Catalog::embedded();
        let sha = |e: &Entry, p: &str| {
            e.files
                .iter()
                .find(|f| f.path == p)
                .map(|f| f.sha256.clone())
        };
        let small = c.get("qwen3:0.6b").unwrap();
        let d8b = "e1776f7c45e778bbca09ccad38b8b57508da04d862019453ad287cf6715a3b81";
        let d14b = "a59e04e0949a1f57b3c602fc728a5c8577e9ad06ebc96455259d1fd68452ea1f";
        let d32b = "745f026c07a33ff5c1b704b04efff392168f4312244e9d1027f26b0c9ae10f51";
        for (name, repo, rev, files, shards, bytes, served) in [
            (
                "qwen3:8b",
                "Qwen/Qwen3-8B",
                "b968826d9c46dd6066d109eabc6255188de91218",
                9,
                5,
                16_392_984_379u64,
                Some(d8b),
            ),
            (
                "qwen3:14b",
                "Qwen/Qwen3-14B",
                "40c069824f4251a91eefaf281ebe4c544efd3e18",
                12,
                8,
                29_548_136_879,
                Some(d14b),
            ),
            (
                "qwen3:32b",
                "Qwen/Qwen3-32B",
                "9216db5781bf21249d130ec9da846c4624c16137",
                21,
                17,
                65_535_821_615,
                Some(d32b),
            ),
        ] {
            let e = c.get(name).unwrap();
            assert_eq!(
                (
                    e.repo.as_str(),
                    e.revision.as_str(),
                    e.architecture.as_str()
                ),
                (repo, rev, "qwen3"),
                "{name}"
            );
            assert_eq!(e.files.len(), files, "{name}");
            assert_eq!(e.total_bytes(), bytes, "{name}");
            let mut got: Vec<&str> = e
                .files
                .iter()
                .map(|f| f.path.as_str())
                .filter(|p| is_shard(p))
                .collect();
            got.sort_unstable();
            let want: Vec<String> = (1..=shards)
                .map(|i| format!("model-{i:05}-of-{shards:05}.safetensors"))
                .collect();
            assert_eq!(got, want, "{name}: every shard, once");
            assert!(e.is_sharded(), "{name}");
            assert_eq!(e.digest_sha256.as_deref(), served, "{name}");
            // Same bytes as qwen3:0.6b's, which were downloaded and hashed on 2026-10-10.
            for p in ["tokenizer.json", "LICENSE"] {
                assert_eq!(sha(e, p), sha(small, p), "{name}: {p}");
            }
        }
    }

    /// Each entry's config.json as published (tests/arch/real) is the catalog's
    /// file and parses as qwen3. KV bytes per token, bf16: 2 x layers x KV heads
    /// x head_dim x 2, the figure the H100 budget in docs/pull-run.md uses.
    #[test]
    fn the_large_qwen3_configs_are_the_catalogs_and_parse() {
        use sha2::{Digest, Sha256};
        let c = Catalog::embedded();
        let configs: [(&str, &[u8], usize, usize); 3] = [
            (
                "qwen3:8b",
                include_bytes!("../../tests/arch/real/qwen3-8b.json"),
                36,
                147_456,
            ),
            (
                "qwen3:14b",
                include_bytes!("../../tests/arch/real/qwen3-14b.json"),
                40,
                163_840,
            ),
            (
                "qwen3:32b",
                include_bytes!("../../tests/arch/real/qwen3-32b.json"),
                64,
                262_144,
            ),
        ];
        for (name, json, layers, kv_bytes_per_token) in configs {
            let e = c.get(name).unwrap();
            let want = e.files.iter().find(|f| f.path == "config.json").unwrap();
            let got: String = Sha256::digest(json)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            assert_eq!(
                (got, json.len() as u64),
                (want.sha256.clone(), want.size),
                "{name}"
            );
            let d = crate::arch::DecoderConfig::parse(json).unwrap();
            assert_eq!(d.arch, crate::arch::Architecture::Qwen3, "{name}");
            assert_eq!(
                (
                    d.num_layers,
                    d.num_kv_heads,
                    d.head_dim,
                    d.max_position_embeddings
                ),
                (layers, 8, 128, 40_960),
                "{name}"
            );
            assert!(!d.tie_word_embeddings, "{name}: lm_head is its own tensor");
            assert_eq!(
                2 * d.num_layers * d.num_kv_heads * d.head_dim * 2,
                kv_bytes_per_token,
                "{name}"
            );
        }
    }

    /// `ministral3:14b`, frozen 2026-12-12: the -BF16 repository at the commit
    /// of 2026-11-24, the nine files the engine reads (no LICENSE file is in
    /// that repository), 27 907 278 830 bytes. Its config.json as published
    /// (tests/arch/real) is the catalog's file, parses as Ministral 3 in its
    /// `mistral3` envelope and goes to x0ne Core as written. KV bytes per
    /// token as for the Qwen3 entries; the context x0ne Core serves it with
    /// is 16 384 tokens of the model's 262 144 (`core_backend::core_context`),
    /// a KV cache of 2 684 354 560 bytes. A failure means the catalog changed
    /// what `ministral3:14b` downloads, or what is served of it.
    #[test]
    fn ministral3_14b_is_pinned_and_served_by_core() {
        use sha2::{Digest, Sha256};
        let c = Catalog::embedded();
        let e = c.get("ministral3:14b").unwrap();
        assert_eq!(
            (
                e.repo.as_str(),
                e.revision.as_str(),
                e.architecture.as_str(),
                e.license.as_str()
            ),
            (
                "mistralai/Ministral-3-14B-Instruct-2512-BF16",
                "e4cc03482199411cf0051723b3303e2c6a93c8b6",
                "ministral3",
                "Apache-2.0"
            )
        );
        assert_eq!(e.files.len(), 9);
        assert_eq!(e.total_bytes(), 27_907_278_830);
        assert_eq!(e.served_files().count(), 9, "every file listed is served");
        // Each file's own size and SHA-256, as measured on the files of that
        // revision (2026-12-12, sha256sum and stat): the totals alone let two
        // shards' sizes trade places, which the digest does not see (review of
        // 2026-12-13). Written (sha256, size, path).
        let measured: [(&str, u64, &str); 9] = [
            (
                "b1897778395bb1795489a048ebde2e6d216eee21014ce9c18193d15f097454a6",
                1_550,
                "config.json",
            ),
            (
                "d5f6046775b112f0e2d456ee9dba450684ab964fe5c4e231599bdc6773028135",
                17_078_128,
                "tokenizer.json",
            ),
            (
                "50d07948f11d89b5eddc5fb21485484555376c0627a9537b37f3f17cc9f5a103",
                57_944,
                "model.safetensors.index.json",
            ),
            (
                "a381935aa826a6960e752ab889f51b26870fa4ae34580dc5d33bba3b616a1e3b",
                4_925_537_056,
                "model-00001-of-00006.safetensors",
            ),
            (
                "f71f44e7d6408e2933ecf1fe007be40993c1ce2f5a6dec4a73ac85d8d6d4de0b",
                4_865_565_920,
                "model-00002-of-00006.safetensors",
            ),
            (
                "4d680c111fee9689b2c170ef058ead26887b88816f05b7701363754e23caa771",
                4_865_565_968,
                "model-00003-of-00006.safetensors",
            ),
            (
                "e7d394bc2e748439194f5ccbea3900e31987f5e740cfdef24c94a3ada1097290",
                4_865_565_968,
                "model-00004-of-00006.safetensors",
            ),
            (
                "727054c31319d016cce95822b67d0dfee7b67793f59c9d1fd171931692bee12c",
                4_865_565_968,
                "model-00005-of-00006.safetensors",
            ),
            (
                "56eb280079466b136fd33638f1b3095cfa9fdb84006a23b36c8944dc7156fdb7",
                3_502_340_328,
                "model-00006-of-00006.safetensors",
            ),
        ];
        let listed: Vec<(&str, u64, &str)> = e
            .files
            .iter()
            .map(|f| (f.sha256.as_str(), f.size, f.path.as_str()))
            .collect();
        assert_eq!(listed, measured, "each file's size and SHA-256");
        let mut shards: Vec<&str> = e.weight_files().map(|f| f.path.as_str()).collect();
        shards.sort_unstable();
        let want: Vec<String> = (1..=6)
            .map(|i| format!("model-{i:05}-of-00006.safetensors"))
            .collect();
        assert_eq!(shards, want, "every shard, once");
        assert_eq!(
            e.weight_files().map(|f| f.size).sum::<u64>(),
            27_890_141_208
        );
        assert_eq!(
            e.digest_sha256.as_deref(),
            Some("ba565c1c9abcd7ef89a0c9e9ffbf66fc7cfee4a0a7e7d39caba4857d6b2d169b")
        );
        assert_eq!(e.cloud_refusal(), None);

        let json: &[u8] = include_bytes!("../../tests/arch/real/ministral3-14b-instruct-2512.json");
        let pinned = e.files.iter().find(|f| f.path == "config.json").unwrap();
        let got: String = Sha256::digest(json)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            (got, json.len() as u64),
            (pinned.sha256.clone(), pinned.size)
        );
        let spec = crate::model_spec::ModelSpec::parse(json).unwrap();
        let d = &spec.decoder;
        assert_eq!(d.arch, crate::arch::Architecture::Ministral3);
        assert_eq!(
            (
                d.num_layers,
                d.num_kv_heads,
                d.head_dim,
                d.max_position_embeddings
            ),
            (40, 8, 128, 262_144)
        );
        assert_eq!(d.weights_prefix, "language_model.");
        assert!(!d.tie_word_embeddings, "lm_head is its own tensor");
        let kv_bytes_per_token = 2 * d.num_layers * d.num_kv_heads * d.head_dim * 2;
        assert_eq!(kv_bytes_per_token, 163_840);
        assert_eq!(
            crate::core_backend::core_config(json).unwrap().as_bytes(),
            json
        );
        let context = crate::core_backend::core_context(&spec);
        assert_eq!(context, 16_384);
        assert_eq!(context * kv_bytes_per_token, 2_684_354_560);
    }

    /// `gpt-oss:20b`, frozen 2026-12-19: openai/gpt-oss-20b at the commit of
    /// its chat template read for harmony (`crate::harmony`), the six files
    /// the engine reads, its LICENSE (Apache-2.0) and its USAGE_POLICY
    /// (OpenAI's usage policy, measured 2026-12-21 on the file of that
    /// revision), 13 789 234 796 bytes; the engine reads neither of the two.
    /// The shards are numbered from 00000, as published. Its config.json as
    /// published (tests/arch/real) is the catalog's file and parses as
    /// gpt-oss: 24 layers, every other one attending to the last 128
    /// positions, the experts in MXFP4. KV bytes per token as for the other
    /// entries, the 12 full layers alone, the 12 sliding ones holding 128
    /// positions each. Engine's decode loop drives x0ne Core's gpt-oss
    /// session: `--backend core` takes the config as published
    /// (`core_backend::core_config`) and serves it one answer at a time, and
    /// cloud mode serves the entry, its digest pinned (`cloud_refusal`). A
    /// failure means the catalog changed what `gpt-oss:20b` downloads, or
    /// what is said of serving it.
    #[test]
    fn gpt_oss_20b_is_pinned_and_served_one_answer_at_a_time() {
        use sha2::{Digest, Sha256};
        let c = Catalog::embedded();
        let e = c.get("gpt-oss:20b").unwrap();
        assert_eq!(
            (
                e.repo.as_str(),
                e.revision.as_str(),
                e.architecture.as_str(),
                e.license.as_str()
            ),
            (
                "openai/gpt-oss-20b",
                "6cee5e81ee83917806bbde320786a8fb61efebee",
                "gpt_oss",
                "Apache-2.0"
            )
        );
        assert_eq!(e.files.len(), 8);
        assert_eq!(e.total_bytes(), 13_789_234_796);
        assert_eq!(
            e.served_files().count(),
            6,
            "every file but LICENSE and USAGE_POLICY is served"
        );
        // Each file's own size and SHA-256, as measured on the files of that
        // revision (2026-12-19, sha256sum and stat; USAGE_POLICY 2026-12-21).
        // Written (sha256, size, path).
        let measured: [(&str, u64, &str); 8] = [
            (
                "3a2a26ded679375b7928ddeca59764df7cea83220c1961035f6d6e232659e9ce",
                1_806,
                "config.json",
            ),
            (
                "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3",
                27_868_174,
                "tokenizer.json",
            ),
            (
                "0e085b977c4c9942f85938828e8c989ed7d5cdabf852e4da6a67c116cd502cd1",
                36_355,
                "model.safetensors.index.json",
            ),
            (
                "16d0f997dcfc4462089d536bffe51b4bcea2f872f5c430be09ef8ed392312427",
                4_792_272_488,
                "model-00000-of-00002.safetensors",
            ),
            (
                "4fbe328ab445455d6f58dc73852b85873bd626986310abd91cd4d2ce3245eaea",
                4_798_702_184,
                "model-00001-of-00002.safetensors",
            ),
            (
                "a18106b209e9ab35c3406db4f6f12a927364a058b21e9d1373d682e20674b303",
                4_170_342_232,
                "model-00002-of-00002.safetensors",
            ),
            (
                "58d1e17ffe5109a7ae296caafcadfdbe6a7d176f0bc4ab01e12a689b0499d8bd",
                11_357,
                "LICENSE",
            ),
            (
                "d6387ef7985019c45db8d9801e6ac5fd9f98f02b9f1c56f8c5af80c3e8f385d0",
                200,
                "USAGE_POLICY",
            ),
        ];
        let listed: Vec<(&str, u64, &str)> = e
            .files
            .iter()
            .map(|f| (f.sha256.as_str(), f.size, f.path.as_str()))
            .collect();
        assert_eq!(listed, measured, "each file's size and SHA-256");
        let mut shards: Vec<&str> = e.weight_files().map(|f| f.path.as_str()).collect();
        shards.sort_unstable();
        let want: Vec<String> = (0..=2)
            .map(|i| format!("model-{i:05}-of-00002.safetensors"))
            .collect();
        assert_eq!(shards, want, "every shard, once");
        assert!(e.is_sharded());
        assert_eq!(
            e.weight_files().map(|f| f.size).sum::<u64>(),
            13_761_316_904
        );
        assert_eq!(
            e.digest_sha256.as_deref(),
            Some("3d675142eb550fc787556e9c129489bfe0372c4c5786e228b747cc2c817dc2f1")
        );
        assert_eq!(e.cloud_refusal(), None, "served in cloud mode");

        let json: &[u8] = include_bytes!("../../tests/arch/real/gpt-oss-20b.json");
        let pinned = e.files.iter().find(|f| f.path == "config.json").unwrap();
        let got: String = Sha256::digest(json)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            (got, json.len() as u64),
            (pinned.sha256.clone(), pinned.size)
        );
        let spec = crate::model_spec::ModelSpec::parse(json).unwrap();
        let d = &spec.decoder;
        assert_eq!(d.arch.name(), "gpt_oss");
        assert_eq!(
            (
                d.num_layers,
                d.num_heads,
                d.num_kv_heads,
                d.head_dim,
                d.max_position_embeddings
            ),
            (24, 64, 8, 64, 131_072)
        );
        assert_eq!(d.weights_prefix, "");
        assert!(!d.tie_word_embeddings, "lm_head is its own tensor");
        assert!(d.attention_bias);
        let windows: Vec<Option<usize>> = d.layers.iter().map(|l| l.window).collect();
        let want: Vec<Option<usize>> = (0..24).map(|i| (i % 2 == 0).then_some(128)).collect();
        assert_eq!(windows, want, "sliding, then full, in turn");
        let per_layer = 2 * d.num_kv_heads * d.head_dim * 2;
        let full = windows.iter().filter(|w| w.is_none()).count();
        assert_eq!(full * per_layer, 24_576, "KV bytes per token, full layers");
        assert_eq!(
            (24 - full) * 128 * per_layer,
            3_145_728,
            "the sliding layers' rings"
        );
        assert_eq!(
            crate::core_backend::core_config(json).unwrap().as_bytes(),
            json,
            "the config goes to x0ne Core as published"
        );
        assert_eq!(
            crate::core_backend::CoreEngine::One.admits(spec.arch),
            Ok(())
        );
    }

    /// `gpt-oss:120b`, frozen 2026-12-20: openai/gpt-oss-120b at b5c939de,
    /// pinned as `gpt-oss:20b` is: the 18 files the engine reads (its
    /// config, the tokenizer, the index and the 15 shards), its LICENSE
    /// (Apache-2.0) and its USAGE_POLICY (OpenAI's usage policy), 20 files of
    /// 65 276 829 516 bytes; the release's chat template, generation config,
    /// tokenizer config and special tokens map are not taken, as for the 20B.
    /// Each size and SHA-256 was measured on the files of that revision
    /// (sha256sum and stat), the 16 LFS files also equal to the Hub's LFS
    /// sha256, the 8 others to the Hub's git blob ids. Its tokenizer.json is byte for byte the 20B's: the
    /// one pin x0ne Core serves gpt-oss with covers both. Its config.json as
    /// published (tests/arch/real) is the catalog's file and parses as
    /// gpt-oss: 36 layers, every other one attending to the last 128
    /// positions, 128 experts of which 4 per token, in MXFP4; KV bytes per
    /// token as for the 20B, the 18 full layers alone. It goes to x0ne Core as
    /// published, one answer at a time takes it, and its context is the bound
    /// gpt-oss is served with. Its digest pinned, cloud mode takes the entry as
    /// it takes the 20B's (`cloud_refusal`); no test of this tree loads it on
    /// the RTX 5090, whose 32 GB its weights do not fit (it ran on an H100:
    /// docs/models.md). A failure means the catalog changed what
    /// `gpt-oss:120b` downloads, or what is said of serving it.
    #[test]
    fn gpt_oss_120b_is_pinned_as_the_20b_is_with_the_same_tokenizer() {
        use sha2::{Digest, Sha256};
        let c = Catalog::embedded();
        let e = c.get("gpt-oss:120b").expect("gpt-oss:120b in the catalog");
        assert_eq!(
            (
                e.repo.as_str(),
                e.revision.as_str(),
                e.architecture.as_str(),
                e.license.as_str()
            ),
            (
                "openai/gpt-oss-120b",
                "b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
                "gpt_oss",
                "Apache-2.0"
            )
        );
        assert_eq!(e.files.len(), 20);
        assert_eq!(e.total_bytes(), 65_276_829_516);
        assert_eq!(
            e.served_files().count(),
            18,
            "every file but LICENSE and USAGE_POLICY is served"
        );
        // Each file's own size and SHA-256, as measured on the files of that
        // revision (2026-12-20, sha256sum and stat). Written (sha256, size, path).
        let measured: [(&str, u64, &str); 20] = [
            (
                "933aeb666a3fd851133ddd7686414f369bc564c4185fb5704416550879f10566",
                2_089,
                "config.json",
            ),
            (
                "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3",
                27_868_174,
                "tokenizer.json",
            ),
            (
                "ede2655fdc05008561983b6e0829c600727c28d591e071077377059f03a6c00e",
                54_511,
                "model.safetensors.index.json",
            ),
            (
                "695218884684c611fe08a74751ee443f971e9bd9bc062edba822da3fe45969b7",
                4_625_017_896,
                "model-00000-of-00014.safetensors",
            ),
            (
                "a881aa5f561b26a22b14a8262aa61849ace349ffd73d74769e030ac90a1fcf8a",
                4_115_586_736,
                "model-00001-of-00014.safetensors",
            ),
            (
                "022478dd04398c5bdb545a5be0a6437ecc2eb53d1dbd29edafcfff4b3ddf0a41",
                4_625_017_888,
                "model-00002-of-00014.safetensors",
            ),
            (
                "47aee9e7b9d5bedb215042c01ccededd9bd9c30b0dddea862dc2506b9d6c74de",
                4_115_586_752,
                "model-00003-of-00014.safetensors",
            ),
            (
                "f6c2752acda607b1d5ca52df9e75c1b9b2761e6875ff10c9bd6ddac473c0262e",
                4_625_017_896,
                "model-00004-of-00014.safetensors",
            ),
            (
                "0c8dd401544c31cb93b8459eee7da20ea2a07626a59455d7d92b85257df9b46c",
                4_115_586_696,
                "model-00005-of-00014.safetensors",
            ),
            (
                "28d839f2e027985a8b14e45f2323798862eddb7770ee9800ea6b7c803abee489",
                4_625_017_856,
                "model-00006-of-00014.safetensors",
            ),
            (
                "c8958c5f183c04f6ea959cfd90562b5128124154b2bbf979b8a22b9405b30ed8",
                4_060_267_176,
                "model-00007-of-00014.safetensors",
            ),
            (
                "bf1f2a88868ffc37d520dcf77d26f0e823710b5e682d473ff10f6974fa3b7517",
                4_625_017_896,
                "model-00008-of-00014.safetensors",
            ),
            (
                "f72d34a4004241b45c332b61f8ffa124e9a913bc1ab442b66e717d3e94e741ce",
                4_170_906_304,
                "model-00009-of-00014.safetensors",
            ),
            (
                "f48c867c2cb0a44bfc2f8768cb98e4aec9a350946fceacfebdcad5d32ad4a471",
                4_625_017_896,
                "model-00010-of-00014.safetensors",
            ),
            (
                "a06851b2cfd35f48722f823bc1ab8f7bcb4a878a5b8e975f4d3544f230454eeb",
                4_115_586_752,
                "model-00011-of-00014.safetensors",
            ),
            (
                "3af33667c307e20ae2a7648ea52653de46dd0171601ec5c696e47a2f5d5bf1e4",
                4_064_660_808,
                "model-00012-of-00014.safetensors",
            ),
            (
                "bcbcb74b043e071d1e05471d500d74dcf661175e00878ed302ccdf1801a75aef",
                4_625_017_896,
                "model-00013-of-00014.safetensors",
            ),
            (
                "54b1be1609696c307cc5ca117b1fa54feaddebffa04e9c2db117652a01964230",
                4_115_586_736,
                "model-00014-of-00014.safetensors",
            ),
            (
                "58d1e17ffe5109a7ae296caafcadfdbe6a7d176f0bc4ab01e12a689b0499d8bd",
                11_357,
                "LICENSE",
            ),
            (
                "fc48d386a7a7ff8b066f743cfe62df683ab16892450f5bb7357bb4de261cd037",
                201,
                "USAGE_POLICY",
            ),
        ];
        let listed: Vec<(&str, u64, &str)> = e
            .files
            .iter()
            .map(|f| (f.sha256.as_str(), f.size, f.path.as_str()))
            .collect();
        assert_eq!(listed, measured, "each file's size and SHA-256");
        let mut shards: Vec<&str> = e.weight_files().map(|f| f.path.as_str()).collect();
        shards.sort_unstable();
        let want: Vec<String> = (0..=14)
            .map(|i| format!("model-{i:05}-of-00014.safetensors"))
            .collect();
        assert_eq!(shards, want, "every shard, once");
        assert!(e.is_sharded());
        assert_eq!(
            e.weight_files().map(|f| f.size).sum::<u64>(),
            65_248_893_184
        );
        assert_eq!(
            e.digest_sha256.as_deref(),
            Some("b5f2242d4341d80bc5ad2c490287c21161f92c44809ede1ccebad681e41ec296")
        );
        assert_eq!(e.cloud_refusal(), None, "taken in cloud mode, as the 20B");

        // One tokenizer for both, the one x0ne Core serves gpt-oss with; one
        // LICENSE text too.
        let small = c.get("gpt-oss:20b").unwrap();
        let file = |e: &Entry, p: &str| {
            e.files
                .iter()
                .find(|f| f.path == p)
                .map(|f| (f.sha256.clone(), f.size))
                .unwrap()
        };
        assert_eq!(
            file(e, "tokenizer.json"),
            file(small, "tokenizer.json"),
            "the 20B's tokenizer.json, byte for byte"
        );
        assert_eq!(
            file(e, "tokenizer.json").0,
            crate::core_backend::GPT_OSS_TOKENIZER_SHA256
        );
        assert_eq!(file(e, "LICENSE"), file(small, "LICENSE"));

        let json: &[u8] = include_bytes!("../../tests/arch/real/gpt-oss-120b.json");
        let pinned = e.files.iter().find(|f| f.path == "config.json").unwrap();
        let got: String = Sha256::digest(json)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            (got, json.len() as u64),
            (pinned.sha256.clone(), pinned.size)
        );
        let raw: serde_json::Value = serde_json::from_slice(json).unwrap();
        assert_eq!(
            (
                raw["num_local_experts"].as_u64(),
                raw["num_experts_per_tok"].as_u64(),
                raw["quantization_config"]["quant_method"].as_str()
            ),
            (Some(128), Some(4), Some("mxfp4"))
        );
        let spec = crate::model_spec::ModelSpec::parse(json).unwrap();
        let d = &spec.decoder;
        assert_eq!(d.arch.name(), "gpt_oss");
        assert_eq!(
            (
                d.num_layers,
                d.num_heads,
                d.num_kv_heads,
                d.head_dim,
                d.max_position_embeddings
            ),
            (36, 64, 8, 64, 131_072)
        );
        assert_eq!(d.weights_prefix, "");
        assert!(!d.tie_word_embeddings, "lm_head is its own tensor");
        assert!(d.attention_bias);
        let windows: Vec<Option<usize>> = d.layers.iter().map(|l| l.window).collect();
        let want: Vec<Option<usize>> = (0..36).map(|i| (i % 2 == 0).then_some(128)).collect();
        assert_eq!(windows, want, "sliding, then full, in turn");
        let per_layer = 2 * d.num_kv_heads * d.head_dim * 2;
        let full = windows.iter().filter(|w| w.is_none()).count();
        assert_eq!(full * per_layer, 36_864, "KV bytes per token, full layers");
        assert_eq!(
            (36 - full) * 128 * per_layer,
            4_718_592,
            "the sliding layers' rings"
        );
        assert_eq!(
            crate::core_backend::core_config(json).unwrap().as_bytes(),
            json,
            "the config goes to x0ne Core as published"
        );
        assert_eq!(
            crate::core_backend::CoreEngine::One.admits(spec.arch),
            Ok(())
        );
        assert_eq!(
            crate::core_backend::core_context(&spec),
            2048,
            "the bound gpt-oss is served with"
        );
    }

    /// What the relay and the TD refuse: an entry, single file or sharded,
    /// whose served digest the catalog does not pin, and a pinned one whose
    /// family x0ne Core's engine of one answer at a time does not take; any
    /// other pinned one passes.
    #[test]
    fn cloud_mode_refuses_exactly_the_entries_without_a_served_digest_or_an_engine() {
        for e in Catalog::embedded().models {
            let arch = crate::arch::Architecture::from_name(&e.architecture).unwrap();
            let engine = crate::core_backend::CoreEngine::One.admits(arch);
            assert_eq!(
                e.cloud_refusal().is_some(),
                e.digest_sha256.is_none() || engine.is_err(),
                "{}",
                e.name
            );
        }
        let unpinned = Catalog::parse(&entry(&(base() + &f("model.safetensors")))).unwrap();
        let why = unpinned.models[0].cloud_refusal().unwrap();
        assert!(why.contains("no served digest pinned yet"), "{why}");
        let shards = base()
            + &f("model.safetensors.index.json")
            + &f("model-00001-of-00002.safetensors")
            + &f("model-00002-of-00002.safetensors");
        let c = Catalog::parse(&pinned(&entry(&shards)).0).unwrap();
        assert!(c.models[0].is_sharded());
        assert_eq!(c.models[0].cloud_refusal(), None);
        // A pinned entry whose family one answer at a time does not take is
        // refused for that family, by the engine's own words. No entry of the
        // catalog is one: it holds the families of ARCHITECTURES alone.
        let mut other = c.models[0].clone();
        other.architecture = "olmo3".into();
        let no = crate::core_backend::CoreEngine::One
            .admits(crate::arch::Architecture::Olmo3)
            .unwrap_err();
        assert_eq!(other.cloud_refusal(), Some(format!("m:1: {no}")));
        other.architecture = "llama".into();
        let why = other.cloud_refusal().unwrap();
        assert!(why.contains("is not one this engine reads"), "{why}");
    }

    /// The TD's last check before it serves (main.rs, `registry::pull_served`).
    #[test]
    fn the_served_digest_must_be_the_pinned_one() {
        let (text, pin) = pinned(&entry(&(base() + &f("model.safetensors"))));
        let e = &Catalog::parse(&text).unwrap().models[0];
        assert_eq!(e.check_served_digest(&pin), Ok(()));
        let other = "1".repeat(64);
        let why = e.check_served_digest(&other).unwrap_err();
        assert!(why.contains(&other) && why.contains(&pin), "{why}");
        let unpinned = Catalog::parse(&entry(&(base() + &f("model.safetensors")))).unwrap();
        let why = unpinned.models[0].check_served_digest(SHA).unwrap_err();
        assert!(why.contains("no served digest pinned yet"), "{why}");
    }

    #[test]
    fn a_malformed_served_digest_is_refused() {
        let text = entry(&(base() + &f("model.safetensors")))
            .replace("license = ", "digest_sha256 = \"ABC\"\nlicense = ");
        assert!(reason(&text).contains("digest_sha256"));
    }

    /// gpt-oss:120b, and no other entry, is served with a reservation, the text its receipts sign:
    /// the gate that is red, the prompts, the measured values against thresholds left unchanged,
    /// and where the documentation says it whole (the heading is there). A failure: the model
    /// loses its reservation, or another gains one, without this test.
    #[test]
    fn gpt_oss_120b_alone_is_served_with_a_reservation() {
        let raw: toml::Value = toml::from_str(EMBEDDED).unwrap();
        let named: Vec<(&str, &str)> = raw["model"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|e| Some((e["name"].as_str()?, e.get("reservation")?.as_str()?)))
            .collect();
        let [(name, text)] = named[..] else {
            panic!("one reservation expected: {named:?}");
        };
        assert_eq!(name, "gpt-oss:120b");
        for said in [
            "go5 is red",
            "dev-multiturn 0.391, threshold 0.2",
            "en-capital 89.9 %, threshold 90 %",
            "Thresholds unchanged",
            "docs/limitations.md#gpt-oss-120b-does-not-pass-its-quality-gate-on-the-h100",
        ] {
            assert!(text.contains(said), "{said}: {text}");
        }
        assert!(include_str!("../../../docs/limitations.md")
            .contains("\n### gpt-oss-120b does not pass its quality gate on the H100\n"));
    }

    /// A reservation is signed into receipts and shown to a person: one line of printable ASCII,
    /// 1 to 512 bytes, no space at its ends. Anything else is refused as the catalog is parsed.
    #[test]
    fn a_reservation_that_is_empty_oversized_or_not_one_line_is_refused() {
        let files = base() + &f("model.safetensors");
        let with = |r: &str| {
            entry(&files).replace("license = ", &format!("reservation = \"{r}\"\nlicense = "))
        };
        for ok in ["x".to_string(), "x".repeat(512), "Gate g is red.".into()] {
            assert!(Catalog::parse(&with(&ok)).is_ok(), "{ok}");
        }
        for bad in [
            String::new(),
            " ".into(),
            " x".into(),
            "x ".into(),
            "x".repeat(513),
            "a\\nb".into(),
            "a\\u001bb".into(),
            "\u{e9}".into(),
        ] {
            let why = reason(&with(&bad));
            assert!(why.contains("reservation must be"), "{bad:?}: {why}");
        }
    }

    #[test]
    fn a_valid_single_file_entry_parses() {
        let c = Catalog::parse(&entry(&(base() + &f("model.safetensors")))).unwrap();
        assert_eq!(c.models[0].family_tag(), ("m", "1"));
        assert!(!c.models[0].is_sharded());
    }

    #[test]
    fn a_valid_sharded_entry_parses() {
        let files = base()
            + &f("model.safetensors.index.json")
            + &f("model-00001-of-00002.safetensors")
            + &f("model-00002-of-00002.safetensors");
        assert!(Catalog::parse(&entry(&files)).unwrap().models[0].is_sharded());
    }

    #[test]
    fn pickle_python_and_unknown_files_are_refused() {
        for (file, why) in [
            ("pytorch_model.bin", "pickle"),
            ("model.pt", "pickle"),
            ("modeling_qwen.py", "remote code"),
            ("../config.json", "not a file the engine reads"),
            ("sub/config.json", "not a file the engine reads"),
            ("vocab.json", "not a file the engine reads"),
        ] {
            let r = reason(&entry(&(base() + &f("model.safetensors") + &f(file))));
            assert!(r.contains(why), "{file}: {r}");
        }
    }

    #[test]
    fn malformed_fields_are_refused() {
        let ok = entry(&(base() + &f("model.safetensors")));
        let cases = [
            (ok.replace(REV, "main"), "full commit sha"),
            (ok.replace(REV, &REV.to_uppercase()), "full commit sha"),
            (ok.replace(SHA, "abc"), "64 lowercase hex"),
            (ok.replace("size = 1,", "size = 0,"), "out of range"),
            (ok.replace("\"qwen3\"", "\"llama\""), "not served"),
            (ok.replace("\"m:1\"", "\"M:1\""), "family:tag"),
            (ok.replace("\"m:1\"", "\"m\""), "family:tag"),
            (ok.replace("\"m:1\"", "\"m:..\""), "family:tag"),
            (ok.replace("\"o/m\"", "\"o/../m\""), "owner/name"),
            (ok.replace("\"o/m\"", "\"m\""), "owner/name"),
            (ok.replace("schema = 1", "schema = 2"), "schema 2"),
            (
                ok.replace("license = \"Apache-2.0\"", "license = \"\""),
                "license",
            ),
            (ok.replace("license", "licence"), "not valid TOML"),
        ];
        for (text, why) in cases {
            let r = reason(&text);
            assert!(r.contains(why), "expected {why:?} in {r:?}");
        }
    }

    #[test]
    fn incomplete_or_ambiguous_file_sets_are_refused() {
        assert!(reason(&entry(&base())).contains("weights missing"));
        assert!(
            reason(&entry(&(f("config.json") + &f("model.safetensors"))))
                .contains("tokenizer.json is missing")
        );
        let both = base() + &f("model.safetensors") + &f("model-00001-of-00001.safetensors");
        assert!(reason(&entry(&both)).contains("one or the other"));
        let no_index = base() + &f("model-00001-of-00001.safetensors");
        assert!(reason(&entry(&no_index)).contains("weights missing"));
        let twice = base() + &f("model.safetensors") + &f("model.safetensors");
        assert!(reason(&entry(&twice)).contains("listed twice"));
    }

    #[test]
    fn duplicate_names_are_refused() {
        let one = entry(&(base() + &f("model.safetensors")));
        let model = one.split_once("[[model]]").unwrap().1;
        assert!(reason(&format!("{one}[[model]]{model}")).contains("name listed twice"));
    }

    /// The cloud CLI reads the catalog without this crate
    /// (`x0ne-engine-cloud/src/catalog.rs`): the families it lists as served,
    /// its `CLOUD_FAMILIES`, are those of the catalog that x0ne Core's engine
    /// of one answer at a time takes, which the relay asks before any config.
    /// A failure means the CLI lists a model the relay refuses, or hides one
    /// it serves.
    #[test]
    fn the_cloud_cli_lists_the_families_core_takes() {
        let cli = include_str!("../../../x0ne-engine-cloud/src/catalog.rs");
        let line = cli
            .lines()
            .find(|l| l.trim_start().starts_with("pub const CLOUD_FAMILIES"))
            .expect("the cloud CLI names CLOUD_FAMILIES");
        let listed: Vec<&str> = line.split('"').skip(1).step_by(2).collect();
        let taken: Vec<&str> = ARCHITECTURES
            .iter()
            .copied()
            .filter(|f| {
                let arch = crate::arch::Architecture::from_name(f).unwrap();
                crate::core_backend::CoreEngine::One.admits(arch).is_ok()
            })
            .collect();
        assert_eq!(listed, taken, "{line}");
        assert!(listed.contains(&"gpt_oss"), "{line}");
    }

    #[test]
    fn an_unknown_name_says_what_exists() {
        let c = Catalog::embedded();
        assert!(c.get("qwen3").unwrap_err().contains("qwen3:0.6b"));
        assert!(c.get("mistral:7b").unwrap_err().contains("Available"));
    }
}
