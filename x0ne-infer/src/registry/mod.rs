//! `x0ne-engine pull`: fetch a catalog model, verify it, then install it.
//!
//! Order matters, and is the point of this module:
//!
//! 1. download the files to `partial/<sha256>.part`, several at once and a large
//!    one in byte ranges (`transfer.rs`), resuming what a previous attempt left;
//! 2. hash the whole file from disk and compare to the catalog; a mismatch
//!    deletes the partial file and fails the pull. Cloud mode's intake
//!    (`pull_served`) hashes each weight file once instead, on the mapping it
//!    serves, in `staging/` once every file is there: that one pass is this
//!    check and the weights' part of the served digest. `x0ne-infer fetch`
//!    (`fetch_served`) hashes each weight file in order while its bytes
//!    arrive, from byte 0 up to the first range not yet whole, and never
//!    writes a byte it hashed again; the sha256 of every byte is compared to
//!    the catalog's as in this step;
//! 3. refuse a `config.json` that asks for remote code (`auto_map`) or names
//!    another architecture than the catalog;
//! 4. keep shards as published: the engine maps each file (`shards.rs`);
//! 5. write the record, then rename the staging directory into `models/`.
//!
//! Nothing under `models/` is ever partially written or unverified. Nothing
//! downloaded is executed: the catalog admits safetensors, JSON and licences.
//!
//! Precedents: Cargo (`Cargo.lock` checksums checked before a crate is
//! unpacked), `huggingface-cli download --revision <sha>` (pinned commit,
//! XDG cache), Ollama (`pull`/`run`/`list`/`rm`, digest-addressed blobs).

pub mod catalog;
pub mod store;
mod transfer;

use std::io::Write;
use std::path::Path;
use std::time::Duration;

use sha2::{Digest, Sha256};

pub use catalog::{Catalog, Entry, FileSpec};
pub use store::{Installed, Lock, Record, Store};
pub use transfer::Transfer;
use transfer::WeightHash;

pub const DEFAULT_ENDPOINT: &str = "https://huggingface.co";

#[derive(Debug, thiserror::Error)]
pub enum PullError {
    /// The bytes are not the ones the catalog pins. Exit 65.
    #[error("{0}")]
    Integrity(String),
    /// Network or server trouble; a retry resumes. Exit 69.
    #[error("{0}")]
    Network(String),
    /// Local file system or configuration. Exit 74.
    #[error("{0}")]
    Local(String),
    /// The store does not hold it, verified, and the source is offline
    /// ([`Source::offline`]): nothing is downloaded, and a retry changes
    /// nothing until `x0ne-infer fetch` brings it. The message says why the
    /// store's copy, if any, is not served. Cloud mode exits 96.
    #[error("{0}")]
    Offline(String),
}

/// The download source. `https://huggingface.co` unless overridden; plain
/// HTTP only towards the loopback (tests, a local mirror). An offline source
/// ([`Source::offline`]) has no HTTP client.
#[derive(Debug, Clone)]
pub struct Source {
    pub endpoint: String,
    client: Option<reqwest::Client>,
    transfer: Transfer,
}

/// Parsed, not prefix-matched: `http://127.0.0.1:x@evil.example` starts like
/// the loopback but its host is `evil.example` (userinfo, 2026-10-10).
fn is_loopback_http(url: &str) -> bool {
    reqwest::Url::parse(url).is_ok_and(|u| {
        u.scheme() == "http"
            && u.username().is_empty()
            && u.password().is_none()
            && u.host_str().is_some_and(is_loopback_name)
    })
}

fn is_loopback_name(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "[::1]" | "localhost")
}

/// A URL as a message shows it: without its userinfo, which may be a
/// credential. A string that does not parse loses what would be userinfo.
pub fn shown_url(url: &str) -> String {
    if let Ok(mut u) = reqwest::Url::parse(url) {
        if u.username().is_empty() && u.password().is_none() {
            return url.to_string();
        }
        if u.set_username("").is_ok() && u.set_password(None).is_ok() {
            return u.to_string();
        }
    }
    let (scheme, rest) = url.split_at(url.find("://").map_or(0, |i| i + 3));
    let end = rest.find(['/', '\\', '?', '#']).unwrap_or(rest.len());
    match rest[..end].rfind('@') {
        Some(at) => format!("{scheme}{}", &rest[at + 1..]),
        None => url.to_string(),
    }
}

/// Metadata services answer on these names inside a cloud VM (GCE, EC2).
pub const METADATA_HOSTS: &[&str] = &["metadata.google.internal", "metadata", "instance-data"];

/// Why a TD may not fetch from `host` (a URL's `host_str`): a literal
/// loopback, link-local, private (RFC 1918, ULA) or unspecified address, or a
/// metadata or loopback name. Names are not resolved: a public name may still
/// lead to such an address.
fn non_public_host(host: &str) -> Option<&'static str> {
    use std::net::{Ipv4Addr, Ipv6Addr};
    let v4 = |a: Ipv4Addr| {
        if a.is_loopback() {
            Some("a loopback address")
        } else if a.is_link_local() {
            Some("a link-local address")
        } else if a.is_private() {
            Some("a private address (RFC 1918)")
        } else if a.octets()[0] == 0 {
            Some("an unspecified address")
        } else {
            None
        }
    };
    if let Some(v6) = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')) {
        let a: Ipv6Addr = v6.parse().ok()?;
        return if let Some(m) = a.to_ipv4_mapped() {
            v4(m)
        } else if a.is_loopback() {
            Some("a loopback address")
        } else if a.is_unspecified() {
            Some("an unspecified address")
        } else if a.is_unicast_link_local() {
            Some("a link-local address")
        } else if a.is_unique_local() {
            Some("a unique local address (fc00::/7)")
        } else {
            None
        };
    }
    if let Ok(a) = host.parse::<Ipv4Addr>() {
        return v4(a);
    }
    let name = host.trim_end_matches('.').to_ascii_lowercase();
    if METADATA_HOSTS.contains(&name.as_str()) {
        Some("a cloud metadata name")
    } else if name == "localhost" || name.ends_with(".localhost") {
        Some("a loopback name")
    } else {
        None
    }
}

/// A URL a TD may fetch one file from: https to a host that is not a literal
/// loopback, link-local, private or unspecified address nor a metadata name,
/// or plain http towards the loopback (tests, a bench), with no userinfo
/// anywhere (a signed URL carries its token in the query). DNS is not
/// resolved here: a name that resolves to such an address passes. A redirect
/// from such a source is held to the same hosts (`redirect_refusal`).
pub fn check_source_url(url: &str) -> Result<(), String> {
    let shown = shown_url(url);
    let parsed = reqwest::Url::parse(url).map_err(|e| format!("{shown:?}: {e}; https only"))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(format!("{shown:?} carries userinfo: refused"));
    }
    if parsed.scheme() == "https" {
        if let Some(host) = parsed.host_str() {
            return match non_public_host(host) {
                None => Ok(()),
                Some(why) => Err(format!(
                    "{shown:?} refused: {host} is {why}; the source must be a public https host \
                     (names are not resolved here)"
                )),
            };
        }
    }
    if is_loopback_http(url) {
        return Ok(());
    }
    Err(format!(
        "{shown:?} refused: https only (plain http is allowed to the loopback)"
    ))
}

/// What an endpoint is, for where its redirects may lead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reach {
    /// https to a host [`non_public_host`] passes: the Hub, a TD's sealed source.
    Public,
    /// Plain http to the loopback: tests, a bench.
    Loopback,
    /// https to a host [`non_public_host`] refuses, named by the operator (a
    /// mirror); [`check_source_url`] keeps a TD's sealed source from being one.
    Private,
}

impl Reach {
    fn of(endpoint: &str) -> Self {
        if is_loopback_http(endpoint) {
            return Self::Loopback;
        }
        let url = reqwest::Url::parse(endpoint).ok();
        match url.as_ref().and_then(reqwest::Url::host_str) {
            Some(host) if non_public_host(host).is_none() => Self::Public,
            _ => Self::Private,
        }
    }
}

/// Why a redirect from an endpoint of this `reach` may not go to `to`; None
/// follows it. SECURITY: a source may not send the TD where [`check_source_url`]
/// would not let it go; a host of a redirect is judged the same way, names not
/// resolved. A refusal names the host only: the target's URL may carry a signature.
fn redirect_refusal(reach: Reach, to: &reqwest::Url) -> Option<String> {
    let host = to.host_str().unwrap_or_default();
    if to.scheme() != "https" {
        if reach == Reach::Loopback && is_loopback_http(to.as_str()) {
            return None;
        }
        let scheme = to.scheme();
        return Some(format!(
            "redirect to a non-https URL refused: {scheme}://{host}"
        ));
    }
    let why = non_public_host(host)?;
    match reach {
        Reach::Private => None,
        Reach::Loopback if is_loopback_name(host) => None,
        Reach::Public | Reach::Loopback => Some(format!(
            "redirect to {host} refused: it is {why}; a source leads to a public https host \
             only (names are not resolved here)"
        )),
    }
}

/// One file by its URL into `store`'s partial area, verified against `spec`
/// (`size`, `sha256`) as a catalog file is: ranges, resumes and the hash of
/// the whole, by the same `transfer` code. Returns the verified file's path,
/// `partial/<sha256>.part`, which a later call finds complete and does not
/// fetch again. `source` was made from this URL (its rule applies to redirects:
/// `redirect_refusal`), or is offline and serves that complete file only;
/// `name` names the download in messages.
pub async fn fetch_file(
    store: &Store,
    source: &Source,
    name: &str,
    url: &str,
    spec: &FileSpec,
    progress: &mut dyn Progress,
) -> Result<std::path::PathBuf, PullError> {
    // A complete, verified partial needs no lock and no network: the lock is
    // only for writers, and a read-only store cannot make one.
    if complete_partial(store, spec) {
        return Ok(store.partial(&spec.sha256));
    }
    if source.is_offline() {
        let held = std::fs::symlink_metadata(store.partial(&spec.sha256)).is_ok();
        let why = if held {
            "in the store but incomplete or not the pinned bytes"
        } else {
            NOT_IN_STORE
        };
        return Err(offline_refusal(name, why));
    }
    let _lock = store.lock_file(&spec.sha256).map_err(PullError::Local)?;
    let partial = store.root.join("partial");
    std::fs::create_dir_all(&partial).map_err(local(partial.display()))?;
    transfer::fetch_one(store, source, name, url, spec, progress).await?;
    Ok(store.partial(&spec.sha256))
}

/// True when `partial/<sha256>.part` exists with exactly `spec.size` bytes, no
/// `.ranges` file beside it, and a SHA-256 equal to `spec.sha256`.
fn complete_partial(store: &Store, spec: &FileSpec) -> bool {
    let path = store.partial(&spec.sha256);
    let Ok(meta) = std::fs::metadata(&path) else {
        return false;
    };
    meta.is_file()
        && meta.len() == spec.size
        && !store.partial_ranges(&spec.sha256).exists()
        && store::sha256_file(&path).is_ok_and(|h| h == spec.sha256)
}

impl Source {
    pub fn new(endpoint: &str) -> Result<Self, String> {
        let endpoint = endpoint.trim_end_matches('/').to_string();
        let loopback = is_loopback_http(&endpoint);
        if !endpoint.starts_with("https://") && !loopback {
            return Err(format!(
                "endpoint {:?} refused: https only (plain http is allowed to the loopback)",
                shown_url(&endpoint)
            ));
        }
        // Redirects: the Hub sends LFS files to a CDN.
        let reach = Reach::of(&endpoint);
        let policy = reqwest::redirect::Policy::custom(move |attempt| {
            if attempt.previous().len() >= 10 {
                attempt.error("more than 10 redirects")
            } else if let Some(why) = redirect_refusal(reach, attempt.url()) {
                attempt.error(why)
            } else {
                attempt.follow()
            }
        });
        let client = reqwest::Client::builder()
            .user_agent(concat!("x0ne-engine/", env!("CARGO_PKG_VERSION")))
            .redirect(policy)
            .https_only(!loopback)
            .connect_timeout(Duration::from_secs(30))
            .read_timeout(Duration::from_secs(60))
            .build()
            .map_err(|e| format!("http client: {e}"))?;
        Ok(Self {
            endpoint,
            client: Some(client),
            transfer: Transfer::default(),
        })
    }

    /// A source that downloads nothing: it has no HTTP client. Given it,
    /// [`pull`] and [`fetch_file`] serve what the store holds once it is
    /// verified, as with any source, and refuse anything else before they take
    /// a lock or write to the store (`x0ne-infer fetch` brings the files first).
    pub fn offline() -> Self {
        Self {
            endpoint: String::new(),
            client: None,
            transfer: Transfer::default(),
        }
    }

    /// True for [`Source::offline`].
    pub fn is_offline(&self) -> bool {
        self.client.is_none()
    }

    /// The HTTP client, for the download `name`; an offline source refuses.
    fn client(&self, name: &str) -> Result<reqwest::Client, PullError> {
        self.client
            .clone()
            .ok_or_else(|| offline_refusal(name, NOT_IN_STORE))
    }

    /// Other bounds than [`Transfer::default`].
    #[must_use]
    pub fn with_transfer(mut self, transfer: Transfer) -> Self {
        self.transfer = transfer;
        self
    }

    fn url(&self, entry: &Entry, file: &str) -> String {
        format!(
            "{}/{}/resolve/{}/{}",
            self.endpoint, entry.repo, entry.revision, file
        )
    }
}

/// The reason an offline source gives when the store holds nothing of it.
const NOT_IN_STORE: &str = "not in the store";

/// What an offline source answers for `name` when the store does not hold it,
/// verified: `why` says what the store holds instead.
fn offline_refusal(name: &str, why: &str) -> PullError {
    PullError::Offline(format!(
        "{name}: {why}, and this process downloads nothing: x0ne-infer fetch brings it first"
    ))
}

/// Progress lines on stderr. Kept out of the logic so tests stay quiet.
pub trait Progress {
    fn file(&mut self, _path: &str, _done: u64, _total: u64) {}
    fn note(&mut self, _msg: &str) {}
    /// Every file is in the store, downloaded or found there: what follows
    /// is the check of the copy, the weights' hash pass (`startup`). Told
    /// twice when an installed copy fails that check and is downloaded again.
    fn fetched(&mut self) {}
}
pub struct Quiet;
impl Progress for Quiet {}

/// What `pull` did.
#[derive(Debug)]
pub struct Pulled {
    pub installed: Installed,
    pub already: bool,
    pub downloaded_bytes: u64,
}

fn local(ctx: impl std::fmt::Display) -> impl FnOnce(std::io::Error) -> PullError {
    move |e| PullError::Local(format!("{ctx}: {e}"))
}

/// A weight file as the cloud intake verified it: mapped once, hashed once on
/// that mapping, the hash found equal to the catalog's.
struct Mapped {
    name: String,
    map: memmap2::Mmap,
    sha256: String,
}

/// Why the intake stopped: the pull failed, or a weight file cannot be mapped
/// (`pull_served`: 96 and 71).
enum Intake {
    Pull(PullError),
    Unreadable(String),
}

impl From<PullError> for Intake {
    fn from(e: PullError) -> Self {
        Self::Pull(e)
    }
}

/// The catalog's weight files of `dir`, mapped, in the catalog's order.
fn map_weights(dir: &Path, entry: &Entry) -> Result<Vec<(String, memmap2::Mmap)>, Intake> {
    entry
        .weight_files()
        .map(|f| {
            crate::fsread::map_model_file(dir, &f.path)
                .map(|m| (f.path.clone(), m))
                .map_err(|e| Intake::Unreadable(format!("{}: {e}", dir.join(&f.path).display())))
        })
        .collect()
}

/// sha256 of each mapping, each on its own thread (as `model_digest::of_contents`),
/// against the catalog's. Err: the first file that is not the pinned one, and
/// the sha256 found. The mappings come from [`map_weights`] on the same entry.
fn hash_mapped(
    maps: Vec<(String, memmap2::Mmap)>,
    entry: &Entry,
) -> Result<Vec<Mapped>, (FileSpec, String)> {
    let hashes: Vec<String> = std::thread::scope(|s| {
        let jobs: Vec<_> = maps
            .iter()
            .map(|(_, m)| {
                s.spawn(move || {
                    let got = sha256_hex(&m[..]);
                    crate::hash_passes::note(&got);
                    got
                })
            })
            .collect();
        jobs.into_iter()
            .map(|j| j.join().expect("sha256 thread"))
            .collect()
    });
    let mut out = Vec::with_capacity(maps.len());
    for (((name, map), sha256), f) in maps.into_iter().zip(hashes).zip(entry.weight_files()) {
        if sha256 != f.sha256 {
            return Err((f.clone(), sha256));
        }
        out.push(Mapped { name, map, sha256 });
    }
    Ok(out)
}

/// [`Store::verify`] for the cloud intake: the weight files are hashed on
/// their mappings, which are returned; the other files are read. The inner
/// Err is a damaged copy, to replace.
fn verify_mapped(
    store: &Store,
    installed: &Installed,
    entry: &Entry,
) -> Result<Result<Vec<Mapped>, String>, Intake> {
    let is_weight = |f: &FileSpec| entry.weight_files().any(|w| w.path == f.path);
    let small = store
        .check_sizes(installed)
        .and_then(|()| store.verify_files(installed, |f| !is_weight(f)));
    if let Err(e) = small {
        return Ok(Err(e));
    }
    let maps = map_weights(&installed.dir, entry)?;
    Ok(hash_mapped(maps, entry).map_err(|(f, got)| {
        format!(
            "{}: sha256 {got}, the record says {}",
            installed.dir.join(&f.path).display(),
            f.sha256
        )
    }))
}

/// The weight files in `staging`, mapped. With `hash`, those `fetch_all`
/// left unhashed (`WeightHash::OnTheMapping`): hashed on the mapping and
/// compared to the catalog. Without, those it hashed in order and found equal
/// to the catalog's (`WeightHash::InOrder`): mapped for the headers' check,
/// each named by the catalog's sha256, the one its hash equalled. The
/// mappings outlive the renames that install the model (same files).
///
/// On a refusal nothing stays in `staging`: the refused file is deleted, the
/// others go back to `partial/` as a failed pull leaves them, whole files the
/// next run hashes before it installs them.
fn verify_staged(
    store: &Store,
    entry: &Entry,
    staging: &Path,
    hash: bool,
) -> Result<Vec<Mapped>, Intake> {
    let (refused, err) = match map_weights(staging, entry) {
        Ok(maps) if !hash => {
            let hashed = maps.into_iter().zip(entry.weight_files());
            return Ok(hashed
                .map(|((name, map), f)| Mapped {
                    name,
                    map,
                    sha256: f.sha256.clone(),
                })
                .collect());
        }
        Ok(maps) => match hash_mapped(maps, entry) {
            Ok(weights) => return Ok(weights),
            Err((f, got)) => {
                let e = transfer::mismatch(&entry.name, &f, &got);
                (Some(f.path), Intake::Pull(e))
            }
        },
        Err(e) => (None, e),
    };
    for f in &entry.files {
        if refused.as_deref() != Some(f.path.as_str()) {
            let _ = std::fs::rename(staging.join(&f.path), store.partial(&f.sha256));
        }
    }
    let _ = std::fs::remove_dir_all(staging);
    Err(err)
}

/// Pull `entry` into `store`. A model already installed at the same pinned
/// revision and digests is left untouched (`already`).
pub async fn pull(
    store: &Store,
    source: &Source,
    entry: &Entry,
    progress: &mut dyn Progress,
) -> Result<Pulled, PullError> {
    match pull_with(store, source, entry, progress, WeightHash::AtTheEnd).await {
        Ok((pulled, _)) => Ok(pulled),
        Err(Intake::Pull(e)) => Err(e),
        // Nothing is mapped without `map`.
        Err(Intake::Unreadable(e)) => Err(PullError::Local(e)),
    }
}

/// [`pull`]; `weights` says when the weight files of a download are hashed.
/// Other than `AtTheEnd`, their mappings are returned: hashed on them once
/// (`OnTheMapping`, `pull_served`), or mapped only, the transfer having hashed
/// them in order (`InOrder`, `fetch_served`). An installed copy is hashed on
/// its mappings in both. Nothing enters `models/` before every file is
/// verified, whatever `weights` says.
async fn pull_with(
    store: &Store,
    source: &Source,
    entry: &Entry,
    progress: &mut dyn Progress,
    weights: WeightHash,
) -> Result<(Pulled, Vec<Mapped>), Intake> {
    let map = weights != WeightHash::AtTheEnd;
    let (family, tag) = entry.family_tag();
    // Why the installed copy, if any, is not served as it is.
    let replaced = match store.installed(family, tag).map_err(PullError::Local)? {
        None => None,
        Some(i) if i.record.is_merged() => {
            Some("installed copy has its shards merged (pulled before 0.2.0-beta.6)".to_string())
        }
        Some(i) if !i.record.matches(entry) => Some(format!(
            "installed revision {} differs from the catalog's {}",
            short(&i.record.revision),
            short(&entry.revision)
        )),
        Some(i) => {
            progress.fetched();
            // The record says what was installed, not what is on disk now.
            let verified = if map {
                verify_mapped(store, &i, entry)?
            } else {
                store.verify(&i).map(|()| Vec::new())
            };
            match verified {
                Ok(weights) => {
                    let pulled = Pulled {
                        installed: i,
                        already: true,
                        downloaded_bytes: 0,
                    };
                    return Ok((pulled, weights));
                }
                Err(e) => Some(format!("installed copy is damaged ({e})")),
            }
        }
    };
    // Not installed, or not as the catalog pins it: an offline source stops
    // here, before the lock and before any write, and says why.
    if source.is_offline() {
        let why = replaced.as_deref().unwrap_or(NOT_IN_STORE);
        return Err(offline_refusal(&entry.name, why).into());
    }
    if let Some(why) = &replaced {
        progress.note(&format!("{why}: replacing"));
    }
    let _lock = store.lock(family, tag).map_err(PullError::Local)?;
    // partial/<sha256>.part is shared by every name listing that file.
    let _file_locks = entry
        .files
        .iter()
        .map(|f| store.lock_file(&f.sha256))
        .collect::<Result<Vec<_>, _>>()
        .map_err(PullError::Local)?;

    for d in ["partial", "staging"] {
        let p = store.root.join(d);
        std::fs::create_dir_all(&p).map_err(local(p.display()))?;
    }
    let staging = store.staging().join(format!("{family}-{tag}")); // unique: we hold the lock
    if staging.exists() {
        std::fs::remove_dir_all(&staging).map_err(local(staging.display()))?;
    }
    std::fs::create_dir(&staging).map_err(local(staging.display()))?;
    let result = assemble(store, source, entry, &staging, weights, progress).await;
    let downloaded_bytes = match result {
        Ok(v) => v,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(e.into());
        }
    };

    let record = Record {
        name: entry.name.clone(),
        repo: entry.repo.clone(),
        revision: entry.revision.clone(),
        architecture: entry.architecture.clone(),
        license: entry.license.clone(),
        downloaded: Vec::new(),
        files: entry.files.clone(),
        pulled_at_unix: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
    };
    progress.fetched();
    let rec_path = staging.join(store::RECORD);
    let json = serde_json::to_vec_pretty(&record).expect("record serializes");
    write_synced(&rec_path, &json).map_err(local(rec_path.display()))?;
    store::restrict(&staging).map_err(local(staging.display()))?;
    store::sync(&staging).map_err(local(staging.display()))?;
    // The weights' one pass, last before the rename into models/, unless
    // the transfer hashed them in order.
    let weights = match weights {
        WeightHash::AtTheEnd => Vec::new(),
        WeightHash::OnTheMapping => verify_staged(store, entry, &staging, true)?,
        WeightHash::InOrder => verify_staged(store, entry, &staging, false)?,
    };
    let dir = store
        .install(&staging, family, tag)
        .map_err(local("install"))?;
    let pulled = Pulled {
        installed: Installed { dir, record },
        already: false,
        downloaded_bytes,
    };
    Ok((pulled, weights))
}

/// What cloud mode serves: the files the served digest covers, the weights
/// mapped read-only, and that digest, already checked against the catalog's pin.
pub struct Served {
    pub config_json: Vec<u8>,
    pub tokenizer_json: Vec<u8>,
    pub index_json: Option<Vec<u8>>,
    /// The catalog's weight files, by name, in the catalog's order.
    pub weights: Vec<(String, memmap2::Mmap)>,
    pub digest_hex: String,
}

impl Served {
    pub fn weight_files(&self) -> crate::backend::WeightFiles<'_> {
        crate::backend::WeightFiles {
            index_json: self.index_json.as_deref(),
            files: self
                .weights
                .iter()
                .map(|(n, m)| (n.as_str(), &m[..]))
                .collect(),
        }
    }
}

/// Cloud mode's intake: `pull` checks every file; the CATALOG's weight files are
/// mapped, never a directory listing; index and headers agree (72); the v2 served
/// digest is the pin (77). 96 unpinned or pull failed, 71 unreadable.
///
/// Each weight file is hashed once here, on the mapping returned: that sha256
/// is compared to the catalog's before the model is installed (or, installed
/// already, before it is served) and is the file's line of the served digest.
/// A backend takes the digest again on the same mappings when it loads them.
pub async fn pull_served(
    store: &Store,
    source: &Source,
    entry: &Entry,
    progress: &mut dyn Progress,
) -> Result<Served, (i32, String)> {
    intake(store, source, entry, progress, WeightHash::OnTheMapping).await
}

/// `x0ne-infer fetch`'s intake: what [`pull_served`] checks, with its codes,
/// but each weight file of a download is hashed in order while its bytes
/// arrive (`transfer::InOrder`), not in a pass once every file is there, and
/// compared to the catalog's before anything is staged. No byte it hashed
/// is written again: a write behind that hash fails the fetch (the pull's
/// integrity error, 96) and deletes the file. The weights are mapped for the
/// headers' check (72) only, and nothing is returned: the process that serves
/// maps and hashes the installed files itself (`pull_served`), and its pass
/// sets the served digest. A copy already installed is hashed on its
/// mappings, as by `pull_served`.
pub async fn fetch_served(
    store: &Store,
    source: &Source,
    entry: &Entry,
    progress: &mut dyn Progress,
) -> Result<(), (i32, String)> {
    intake(store, source, entry, progress, WeightHash::InOrder)
        .await
        .map(drop)
}

/// [`pull_served`] and [`fetch_served`], by when the weights are hashed.
async fn intake(
    store: &Store,
    source: &Source,
    entry: &Entry,
    progress: &mut dyn Progress,
    weights: WeightHash,
) -> Result<Served, (i32, String)> {
    if let Some(why) = entry.cloud_refusal() {
        return Err((96, why));
    }
    let (pulled, mapped) = pull_with(store, source, entry, progress, weights)
        .await
        .map_err(|e| match e {
            // Nothing was pulled: the refusal names the model and why.
            Intake::Pull(PullError::Offline(m)) => (96, m),
            Intake::Pull(e) => (96, format!("pull {}: {e}", entry.name)),
            Intake::Unreadable(e) => (71, e),
        })?;
    let dir = pulled.installed.dir;
    let unreadable = |f: &str, e: std::io::Error| (71, format!("{}: {e}", dir.join(f).display()));
    let read = |f: &str| crate::fsread::read_model_file(&dir, f).map_err(|e| unreadable(f, e));
    let config_json = read("config.json")?;
    let tokenizer_json = read("tokenizer.json")?;
    let index_json = if entry.is_sharded() {
        Some(read(crate::shards::INDEX_FILE)?)
    } else {
        None
    };
    // The small files as read here; the weights by the hash of their mapping.
    let mut hashes = vec![
        ("config.json".to_string(), sha256_hex(&config_json)),
        ("tokenizer.json".to_string(), sha256_hex(&tokenizer_json)),
    ];
    if let Some(index) = &index_json {
        hashes.push((crate::shards::INDEX_FILE.to_string(), sha256_hex(index)));
    }
    let mut weights = Vec::with_capacity(mapped.len());
    for m in mapped {
        hashes.push((m.name.clone(), m.sha256));
        weights.push((m.name, m.map));
    }
    let mut served = Served {
        config_json,
        tokenizer_json,
        index_json,
        weights,
        digest_hex: String::new(),
    };
    let digest_hex = {
        let files = served.weight_files();
        crate::shards::Routing::check(files.index_json, &files.files)
            .map_err(|e| (72, format!("{}: {e:#}", entry.name)))?;
        // `model_spec::served_digest` of these bytes, without a second pass.
        crate::model_digest::from_hashes(hashes.iter().map(|(n, h)| (n.as_str(), h.as_str())))
            .map_err(|e| (77, format!("served digest: {e}")))?
    };
    entry
        .check_served_digest(&digest_hex)
        .map_err(|e| (77, e))?;
    served.digest_hex = digest_hex;
    Ok(served)
}

fn write_synced(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut f = std::fs::File::create(path)?;
    f.write_all(bytes)?;
    f.sync_all()
}

fn short(rev: &str) -> &str {
    &rev[..rev.len().min(12)]
}

/// Download and verify every file into `staging`, shards as published; with
/// `OnTheMapping`, every file but the weights. Returns the bytes transferred.
async fn assemble(
    store: &Store,
    source: &Source,
    entry: &Entry,
    staging: &Path,
    weights: WeightHash,
    progress: &mut dyn Progress,
) -> Result<u64, PullError> {
    // Every file verified in partial/ first: an interrupted pull leaves only
    // resumable partials behind, never half a staging directory. With
    // `OnTheMapping` the weight files are whole but not hashed yet: the
    // caller hashes them in staging (`verify_staged`).
    let downloaded = transfer::fetch_all(store, source, entry, weights, progress).await?;
    for f in &entry.files {
        let dest = staging.join(&f.path);
        // Same file system (both under the root): a rename, not a copy.
        std::fs::rename(store.partial(&f.sha256), &dest).map_err(local(dest.display()))?;
    }
    check_config(entry, &staging.join("config.json"))?;
    Ok(downloaded)
}

/// The architecture check and the remote-code check, on the verified file.
fn check_config(entry: &Entry, path: &Path) -> Result<(), PullError> {
    let bytes = crate::fsread::read_capped(path, crate::fsread::CONFIG_CAP)
        .map_err(local(path.display()))?;
    let v: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|e| PullError::Integrity(format!("config.json: {e}")))?;
    if v.get("auto_map").is_some() {
        return Err(PullError::Integrity(
            "config.json declares auto_map (code shipped with the model, trust_remote_code): \
             refused, this engine never runs repository code"
                .into(),
        ));
    }
    let arch = crate::arch::Architecture::detect(&bytes)
        .map_err(|e| PullError::Integrity(format!("{e:#}")))?;
    if arch.name() != entry.architecture {
        return Err(PullError::Integrity(format!(
            "config.json says {}, the catalog says {}",
            arch.name(),
            entry.architecture
        )));
    }
    Ok(())
}

fn short_source(name: &str, path: &str, size: u64, got: u64) -> PullError {
    PullError::Integrity(format!(
        "{name} {path}: the source's file ends at {got} bytes, the catalog says {size}; the \
         partial download was deleted. Either the source serves another file or the catalog is wrong"
    ))
}

/// The full size the server says the file has: `Content-Range: bytes a-b/N`
/// on a 206, `Content-Length` on a 200. `None` when it does not say.
fn declared_total(resp: &reqwest::Response, status: u16) -> Option<u64> {
    match status {
        206 => resp
            .headers()
            .get(reqwest::header::CONTENT_RANGE)?
            .to_str()
            .ok()?
            .rsplit_once('/')?
            .1
            .parse()
            .ok(),
        200 => resp.content_length(),
        _ => None,
    }
}

/// sha256 of a byte slice, lowercase hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    store::hex(&Sha256::digest(bytes))
}

#[cfg(test)]
pub(crate) mod tests;
