//! `x0ne-infer fetch`: the model a cloud config names, brought into the store
//! before the engine starts.
//!
//! The TD started with `--egress-socket` downloads nothing: it serves the
//! catalog model and the owner's sealed file from the store only
//! (`registry::Source::offline`). This sub-command fills that store, by the
//! same code and to the same layout as the TD's own pull: every file against
//! the catalog, the served digest against the catalog's pin, the sealed file
//! against the config's SHA-256. One difference: it hashes each weight file
//! in order while the file arrives, where the TD's own pull hashes it on its
//! mapping once every file is there; the TD that serves hashes the installed
//! files again either way. It collects no evidence, attests nothing and
//! serves nothing.

use std::path::{Path, PathBuf};

use crate::cloud_config::{self, CloudConfig};
use crate::registry::{self, Catalog, Quiet, Source, Store};

/// How the sealed file reaches a TD whose config names one.
#[derive(Debug, PartialEq, Eq)]
pub enum SealedPlan {
    /// `--sealed-weights`: read and checked before anything is collected.
    Given(Vec<u8>),
    /// The config's source: fetched after the attestation, as the catalog
    /// model is, and checked then.
    Fetch(cloud_config::SealedSource),
}

/// The sealed file a sealed config names, read and checked before anything
/// is collected, or where to fetch it later; `None` for public weights. 95 a
/// flag the config excludes or needs, 96 a model not served from sealed
/// weights ([`registry::catalog::sealed_refusal`]), 71 unreadable, 77 not the
/// file the config names.
pub fn sealed_intake(
    config: &CloudConfig,
    file: Option<&Path>,
) -> Result<Option<SealedPlan>, (i32, String)> {
    if let Some(why) = config
        .sealed
        .as_ref()
        .and_then(|_| registry::catalog::sealed_refusal(&config.model))
    {
        return Err((96, why));
    }
    let path =
        match (&config.sealed, file) {
            (None, None) => return Ok(None),
            (None, Some(_)) => {
                return Err((
                    95,
                    "--sealed-weights but the config names no sealed weights".into(),
                ))
            }
            (Some(s), None) => return match &s.source {
                Some(src) => Ok(Some(SealedPlan::Fetch(src.clone()))),
                None => Err((
                    95,
                    "the config names sealed weights and no source: pass --sealed-weights <file>"
                        .into(),
                )),
            },
            (Some(_), Some(p)) => p,
        };
    let sealed = config.sealed.as_ref().expect("matched above");
    let bytes = crate::fsread::read_capped(path, crate::fsread::cap_for("model.sealed"))
        .map_err(|e| (71, format!("--sealed-weights {}: {e}", path.display())))?;
    crate::model_key::check_sealed_file(&bytes, sealed)
        .map_err(|e| (77, format!("--sealed-weights {}: {e}", path.display())))?;
    Ok(Some(SealedPlan::Given(bytes)))
}

/// The one source the TD pulls through: offline under `--egress-socket`
/// (`egress`), whatever `endpoint` says (the command line refuses
/// `--catalog-endpoint` there), else `endpoint`'s (96 refused). The sealed
/// fetch follows it (`fetch_sealed(.., source.is_offline())`).
pub fn serving_source(egress: bool, endpoint: &str) -> Result<Source, (i32, String)> {
    if egress {
        Ok(Source::offline())
    } else {
        Source::new(endpoint).map_err(|e| (96, e))
    }
}

/// The base model's files without its weights (`model_key::base_entry`),
/// for sealed weights, in `<store_root>/sealed-base`: pulled from `source`,
/// or found there by an offline source. 96 when the pull fails or the store
/// does not hold them, verified.
pub async fn pull_base(
    store_root: &Path,
    source: &Source,
    entry: &registry::Entry,
) -> Result<registry::Pulled, (i32, String)> {
    let base = crate::model_key::base_entry(entry);
    let base_store = Store::new(store_root.join("sealed-base"));
    registry::pull(&base_store, source, &base, &mut Quiet)
        .await
        .map_err(|e| match e {
            registry::PullError::Offline(m) => (96, format!("base files: {m}")),
            e => (96, format!("pull {} (base files): {e}", base.name)),
        })
}

/// The model `config` names, from `source` into the store at `store_root`,
/// where the TD looks for it (`--model-store`). In order: the model is in
/// `catalog` (95) and its name servable (96); then, for sealed weights, the
/// base model's files without the weights into `<store_root>/sealed-base`
/// (96) and, when the config names a source, the sealed file into
/// `<store_root>/sealed` (`model_key::fetch_sealed`: 96, 77, 71); for public
/// weights, `registry::fetch_served`, which hashes each weight file in order
/// while it arrives: 96 the catalog does not serve it in cloud mode or the
/// pull failed, 71 unreadable, 72 index and shards disagree, 77 not the
/// catalog's pin. A sealed config without a source
/// brings the base files only: its sealed file is given to the TD
/// (`--sealed-weights`).
pub async fn fetch(
    config: &CloudConfig,
    catalog: &Catalog,
    store_root: &Path,
    source: &Source,
) -> Result<(), (i32, String)> {
    let entry = catalog.get(&config.model).map_err(|e| (95, e))?;
    crate::openai::models::servable(&entry.name)
        .map_err(|e| (96, format!("{}: {e}", entry.name)))?;
    if let Some(sealed) = &config.sealed {
        pull_base(store_root, source, entry).await?;
        if let Some(src) = &sealed.source {
            let offline = source.is_offline();
            crate::model_key::fetch_sealed(store_root, src, sealed, &entry.name, offline).await?;
        }
    } else {
        registry::fetch_served(
            &Store::new(store_root.to_path_buf()),
            source,
            entry,
            &mut Quiet,
        )
        .await?;
    }
    Ok(())
}

/// Where the TD looks for the model by default (`--model-store`).
pub const DEFAULT_MODEL_STORE: &str = "/run/x0ne/models";

/// What `x0ne-infer fetch` was given.
#[derive(Debug, PartialEq, Eq)]
struct Line {
    cloud_config: PathBuf,
    model_store: PathBuf,
    catalog_endpoint: String,
}

/// `--cloud-config <file> [--model-store <dir>] [--catalog-endpoint <url>]`,
/// each once and with a value, else the refusal: an unknown argument is
/// named, never printed if it may be a secret.
fn parse(args: &[String]) -> Result<Line, String> {
    let mut cloud_config = None;
    let mut model_store = None;
    let mut catalog_endpoint = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let slot = match arg.as_str() {
            "--cloud-config" => &mut cloud_config,
            "--model-store" => &mut model_store,
            "--catalog-endpoint" => &mut catalog_endpoint,
            other => return Err(format!("unknown argument {}", crate::argv::shown(other))),
        };
        if slot.is_some() {
            return Err(format!("{arg} is given twice"));
        }
        let value = it
            .next()
            .filter(|v| !v.is_empty())
            .ok_or_else(|| format!("{arg} needs a value"))?;
        *slot = Some(value.clone());
    }
    Ok(Line {
        cloud_config: cloud_config
            .ok_or("--cloud-config <file> is required")?
            .into(),
        model_store: model_store.map_or_else(|| PathBuf::from(DEFAULT_MODEL_STORE), PathBuf::from),
        catalog_endpoint: catalog_endpoint
            .unwrap_or_else(|| registry::DEFAULT_ENDPOINT.to_string()),
    })
}

/// What [`fetch`] brings for `config`, for the line that ends it.
fn fetched(config: &CloudConfig) -> &'static str {
    match &config.sealed {
        None => "the model",
        Some(s) if s.source.is_some() => "the base files and the sealed file",
        Some(_) => {
            "the base files only (the config names no source: the sealed file is given \
             with --sealed-weights)"
        }
    }
}

/// `x0ne-infer fetch <args>`: the exit code. 0 the model is in the store,
/// 2 command line, 95 the config is refused, 96 the catalog endpoint is
/// refused; otherwise [`fetch`]'s code.
pub async fn run(args: &[String]) -> i32 {
    let line = match parse(args) {
        Ok(line) => line,
        Err(e) => {
            eprintln!("x0ne-infer fetch: {e} (see --help)");
            return 2;
        }
    };
    let loaded = match cloud_config::load(&line.cloud_config) {
        Ok(loaded) => loaded,
        Err(e) => {
            eprintln!("x0ne-infer fetch: --cloud-config {e}");
            return 95;
        }
    };
    let source = match Source::new(&line.catalog_endpoint) {
        Ok(source) => source,
        Err(e) => {
            eprintln!("x0ne-infer fetch: {e}");
            return 96;
        }
    };
    let (model, store) = (&loaded.config.model, line.model_store.display());
    eprintln!("x0ne-infer fetch: {model} into {store}");
    match fetch(
        &loaded.config,
        &Catalog::embedded(),
        &line.model_store,
        &source,
    )
    .await
    {
        Ok(()) => {
            let what = fetched(&loaded.config);
            eprintln!("x0ne-infer fetch: {model}: {what} in {store}, verified");
            0
        }
        Err((code, e)) => {
            eprintln!("x0ne-infer fetch: {e}");
            code
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud_config::{hex, sha256, SealedSource, SealedWeights};
    use crate::registry::tests::{
        counted_files, entry_for, fixture, model_files, no_lock_possible, pinned, Mode, REV,
    };
    use crate::registry::{pull, pull_served, sha256_hex};

    fn config(model: &str) -> CloudConfig {
        CloudConfig::new(model, [1; 32], [2; 32], 9, "cpu", 443, 8)
    }

    /// The command line: `--cloud-config` required, the TD's defaults for the
    /// rest, each flag once and with a value.
    #[test]
    fn the_command_line_takes_three_flags_once() {
        let parse = |line: &str| {
            parse(
                &line
                    .split_whitespace()
                    .map(String::from)
                    .collect::<Vec<_>>(),
            )
        };
        assert_eq!(
            parse("--cloud-config c.json"),
            Ok(Line {
                cloud_config: "c.json".into(),
                model_store: DEFAULT_MODEL_STORE.into(),
                catalog_endpoint: registry::DEFAULT_ENDPOINT.into(),
            })
        );
        assert_eq!(
            parse("--catalog-endpoint http://127.0.0.1:1 --model-store /m --cloud-config c"),
            Ok(Line {
                cloud_config: "c".into(),
                model_store: "/m".into(),
                catalog_endpoint: "http://127.0.0.1:1".into(),
            })
        );
        for (line, says) in [
            ("", "--cloud-config <file> is required"),
            ("--cloud-config", "--cloud-config needs a value"),
            (
                "--cloud-config a --cloud-config b",
                "--cloud-config is given twice",
            ),
            (
                "--cloud-config c --egress-socket /s",
                "unknown argument \"--egress-socket\"",
            ),
        ] {
            assert_eq!(parse(line).unwrap_err(), says, "{line}");
        }
        assert_eq!(
            super::parse(&["--cloud-config".to_string(), String::new()]).unwrap_err(),
            "--cloud-config needs a value"
        );
    }

    /// Under the egress socket the TD's source is offline, whatever endpoint
    /// it was given, and its sealed fetch (`source.is_offline()`) downloads
    /// nothing; without it, the endpoint's source, which downloads.
    #[tokio::test]
    async fn the_serving_source_is_offline_under_the_egress_socket() {
        let online = registry::DEFAULT_ENDPOINT;
        assert!(serving_source(true, online).unwrap().is_offline());
        assert!(!serving_source(false, online).unwrap().is_offline());
        assert!(serving_source(true, "http://mirror.example:8080")
            .unwrap()
            .is_offline());
        let (code, why) = serving_source(false, "http://mirror.example:8080").unwrap_err();
        assert_eq!(code, 96, "{why}");

        let sealed = crate::seal::seal(b"private weights", &[0x5a; 32], &[7; 12]).unwrap();
        let mut files = model_files();
        files.insert("model.sealed".into(), sealed.clone());
        let fx = fixture(files, Mode::Honest).await;
        let src = SealedSource {
            url: format!("{}/o/m/resolve/{REV}/model.sealed", fx.source.endpoint),
            size: sealed.len() as u64,
        };
        let cfg = SealedWeights {
            sealed_sha256: sha256_hex(&sealed),
            digest_hex: "44".repeat(32),
            source: Some(src.clone()),
        };
        let root = tempfile::tempdir().unwrap();
        let source = serving_source(true, &fx.source.endpoint).unwrap();
        let (code, why) =
            crate::model_key::fetch_sealed(root.path(), &src, &cfg, "m:5", source.is_offline())
                .await
                .unwrap_err();
        assert_eq!(code, 96, "{why}");
        assert!(why.contains("downloads nothing"), "{why}");
        assert_eq!(fx.hub.seen.lock().unwrap().gets, 0, "no request");
        let source = serving_source(false, &fx.source.endpoint).unwrap();
        let got =
            crate::model_key::fetch_sealed(root.path(), &src, &cfg, "m:5", source.is_offline())
                .await
                .unwrap();
        assert_eq!(got, sealed);
        assert!(fx.hub.seen.lock().unwrap().gets > 0);
    }

    /// What `x0ne-infer fetch` says it brought: a sealed config without a
    /// source brings the base files only.
    #[test]
    fn the_end_line_names_what_was_fetched() {
        let public = config("m:1");
        let sealed = |source: Option<SealedSource>| {
            config("m:1").with_sealed(SealedWeights {
                sealed_sha256: "11".repeat(32),
                digest_hex: "44".repeat(32),
                source,
            })
        };
        assert_eq!(fetched(&public), "the model");
        let src = SealedSource {
            url: "https://w.example/model.sealed".into(),
            size: 5,
        };
        assert_eq!(
            fetched(&sealed(Some(src))),
            "the base files and the sealed file"
        );
        assert_eq!(
            fetched(&sealed(None)),
            "the base files only (the config names no source: the sealed file is given \
             with --sealed-weights)"
        );
    }

    /// What `fetch` brought is what the server, offline, serves: the catalog's
    /// pin, no request and no lock.
    #[tokio::test]
    async fn fetch_then_serve_reads_the_store_offline() {
        let files = counted_files("fetch-then-serve");
        let e = pinned(&files, "m:2");
        let fx = fixture(files, Mode::Honest).await;
        let catalog = Catalog {
            models: vec![e.clone()],
        };
        let root = tempfile::tempdir().unwrap();
        fetch(&config("m:2"), &catalog, root.path(), &fx.source)
            .await
            .unwrap();
        let gets = fx.hub.seen.lock().unwrap().gets;
        assert!(gets > 0, "the files came from the source");
        no_lock_possible(root.path());
        let Ok(served) = pull_served(
            &Store::new(root.path().to_path_buf()),
            &Source::offline(),
            &e,
            &mut Quiet,
        )
        .await
        else {
            panic!("the fetched model is not served offline");
        };
        assert_eq!(Some(served.digest_hex), e.digest_sha256);
        assert_eq!(fx.hub.seen.lock().unwrap().gets, gets, "no new request");
    }

    /// A sealed config: the base model's files (no weights) and the owner's
    /// sealed file from the config's source, both read back offline.
    #[tokio::test]
    async fn fetch_sealed_config_brings_base_files_and_the_sealed_file() {
        let sealed = crate::seal::seal(b"private weights", &[0x5a; 32], &[7; 12]).unwrap();
        let files = model_files();
        let e = entry_for(&files, "m:3");
        let mut served_files = files;
        served_files.insert("model.sealed".into(), sealed.clone());
        let fx = fixture(served_files, Mode::Honest).await;
        let src = SealedSource {
            url: format!("{}/o/m/resolve/{REV}/model.sealed", fx.source.endpoint),
            size: sealed.len() as u64,
        };
        let cfg = SealedWeights {
            sealed_sha256: sha256_hex(&sealed),
            digest_hex: "44".repeat(32),
            source: Some(src.clone()),
        };
        let catalog = Catalog {
            models: vec![e.clone()],
        };
        let root = tempfile::tempdir().unwrap();
        fetch(
            &config("m:3").with_sealed(cfg.clone()),
            &catalog,
            root.path(),
            &fx.source,
        )
        .await
        .unwrap();
        let gets = fx.hub.seen.lock().unwrap().gets;
        assert_eq!(
            fx.hub.seen.lock().unwrap().by_file.get("model.safetensors"),
            None,
            "the base model's weights are not fetched"
        );
        no_lock_possible(&root.path().join("sealed"));
        no_lock_possible(&root.path().join("sealed-base"));
        let bytes = crate::model_key::fetch_sealed(root.path(), &src, &cfg, "m:3", true)
            .await
            .unwrap();
        assert_eq!(bytes, sealed);
        let base = crate::model_key::base_entry(&e);
        let base_store = Store::new(root.path().join("sealed-base"));
        let pulled = pull(&base_store, &Source::offline(), &base, &mut Quiet)
            .await
            .unwrap();
        assert!(pulled.already);
        assert_eq!(fx.hub.seen.lock().unwrap().gets, gets, "no new request");
    }

    /// `fetch` downloads from `source` only: given an offline source, a sealed
    /// file the store lost is refused (96), not fetched from the config's
    /// source, though the base files are there.
    #[tokio::test]
    async fn fetch_with_an_offline_source_downloads_nothing() {
        let sealed = crate::seal::seal(b"private weights", &[0x5a; 32], &[7; 12]).unwrap();
        let files = model_files();
        let e = entry_for(&files, "m:4");
        let mut served_files = files;
        served_files.insert("model.sealed".into(), sealed.clone());
        let fx = fixture(served_files, Mode::Honest).await;
        let cfg = SealedWeights {
            sealed_sha256: sha256_hex(&sealed),
            digest_hex: "44".repeat(32),
            source: Some(SealedSource {
                url: format!("{}/o/m/resolve/{REV}/model.sealed", fx.source.endpoint),
                size: sealed.len() as u64,
            }),
        };
        let config = config("m:4").with_sealed(cfg.clone());
        let catalog = Catalog {
            models: vec![e.clone()],
        };
        let root = tempfile::tempdir().unwrap();
        fetch(&config, &catalog, root.path(), &fx.source)
            .await
            .unwrap();
        let part = Store::new(root.path().join("sealed")).partial(&cfg.sealed_sha256);
        std::fs::remove_file(&part).unwrap();
        let gets = fx.hub.seen.lock().unwrap().gets;
        let (code, why) = fetch(&config, &catalog, root.path(), &Source::offline())
            .await
            .unwrap_err();
        assert_eq!(code, 96, "{why}");
        assert!(why.contains("downloads nothing"), "{why}");
        assert_eq!(fx.hub.seen.lock().unwrap().gets, gets, "no new request");
        assert!(!part.exists());
    }

    /// A model the catalog does not list: 95, and nothing is written.
    #[tokio::test]
    async fn fetch_refuses_an_unknown_model_with_95() {
        let catalog = Catalog {
            models: vec![entry_for(&model_files(), "m:1")],
        };
        let root = tempfile::tempdir().unwrap();
        let store = root.path().join("models");
        let (code, why) = fetch(&config("no:such"), &catalog, &store, &Source::offline())
            .await
            .unwrap_err();
        assert_eq!(code, 95, "{why}");
        assert!(why.contains("not in the catalog"), "{why}");
        assert!(!store.exists());
    }

    /// The sealed file and the config agree, or nothing is attested: a
    /// sealed config without the file, the file with a public config, or a
    /// file that is not the one the config names (77) stop the TD first.
    #[test]
    fn the_sealed_file_and_the_config_agree_before_anything_is_attested() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.sealed");
        let sealed = crate::seal::seal(b"weights", &[1; 32], &[2; 12]).unwrap();
        std::fs::write(&file, &sealed).unwrap();
        let public = CloudConfig::new("qwen3:0.6b", [1; 32], [2; 32], 9, "cpu", 443, 8);
        let with = |sha: [u8; 32]| {
            public.clone().with_sealed(SealedWeights {
                sealed_sha256: hex(&sha),
                digest_hex: "44".repeat(32),
                source: None,
            })
        };
        assert!(sealed_intake(&public, None).unwrap().is_none());
        // gpt-oss is served from the catalog's files alone: refused by name,
        // its sealed file given, to fetch, or missing.
        for model in ["gpt-oss:20b", "gpt-oss:120b"] {
            let mut own = with(sha256(&sealed));
            own.model = model.into();
            for given in [None, Some(file.as_path())] {
                let (code, why) = sealed_intake(&own, given).unwrap_err();
                assert_eq!(code, 96, "{why}");
                assert!(why.starts_with(&format!("{model}: ")), "{why}");
                assert!(why.contains("sealed"), "{why}");
            }
        }
        assert_eq!(sealed_intake(&public, Some(&file)).unwrap_err().0, 95);
        assert_eq!(
            sealed_intake(&with(sha256(&sealed)), None).unwrap_err().0,
            95
        );
        assert_eq!(
            sealed_intake(&with(sha256(&sealed)), Some(&file)).unwrap(),
            Some(SealedPlan::Given(sealed.clone()))
        );
        // A source in the config: the file is fetched after the attestation;
        // a file on the command line still wins, checked now.
        let src = SealedSource {
            url: "https://w.example/model.sealed".into(),
            size: sealed.len() as u64,
        };
        let mut sourced = with(sha256(&sealed));
        sourced.sealed.as_mut().unwrap().source = Some(src.clone());
        assert_eq!(
            sealed_intake(&sourced, None).unwrap(),
            Some(SealedPlan::Fetch(src))
        );
        assert_eq!(
            sealed_intake(&sourced, Some(&file)).unwrap(),
            Some(SealedPlan::Given(sealed.clone()))
        );
        let (code, why) = sealed_intake(&with([9; 32]), Some(&file)).unwrap_err();
        assert_eq!(code, 77, "{why}");
        assert_eq!(
            sealed_intake(&with(sha256(&sealed)), Some(&dir.path().join("none")))
                .unwrap_err()
                .0,
            71
        );
    }
}
