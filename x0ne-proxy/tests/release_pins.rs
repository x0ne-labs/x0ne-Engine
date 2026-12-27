//! The pins of `pins/x0ne-cvm-0.2.17/`, as served on 2026-12-23, and of two older images kept as
//! test data: `tests/pins/x0ne-cvm-0.2.14/` (qwen3:8b, as published on 2026-12-10) and
//! `tests/pins/x0ne-cvm-0.2.15/` (four models, as served on 2026-12-18), all written by
//! x0ne-proxy/scripts/proxy-pins.py. A build without `dev-node` admits each reference under the
//! release key and the transparency log it pins, with no gateway, and names it a release; past
//! the age of the proof's cosignatures it refuses it (code 100).

use std::path::{Path, PathBuf};
use x0ne_proxy::proxy::{self, Attested};

/// The pins of one image: its directory, when the two witnesses cosigned the checkpoint of its
/// proof, the entry and the size of the log in that proof, and each model with its digest.
struct Image {
    dir: &'static str,
    cosigned_unix: u64,
    #[cfg(not(feature = "dev-node"))]
    entry: (u64, u64),
    models: &'static [(&'static str, &'static str)],
}

/// Cosigned on 2026-12-10T03:24:58Z.
const V0_2_14: Image = Image {
    dir: "tests/pins/x0ne-cvm-0.2.14",
    cosigned_unix: 1_796_873_098,
    #[cfg(not(feature = "dev-node"))]
    entry: (1, 2),
    models: &[(
        "qwen3:8b",
        "e1776f7c45e778bbca09ccad38b8b57508da04d862019453ad287cf6715a3b81",
    )],
};

/// Cosigned on 2026-12-18T03:22:07Z: the proof the chat page served that day.
const V0_2_15: Image = Image {
    dir: "tests/pins/x0ne-cvm-0.2.15",
    cosigned_unix: 1_797_564_127,
    #[cfg(not(feature = "dev-node"))]
    entry: (2, 3),
    models: &[
        (
            "ministral3:14b",
            "ba565c1c9abcd7ef89a0c9e9ffbf66fc7cfee4a0a7e7d39caba4857d6b2d169b",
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
            "qwen3:8b",
            "e1776f7c45e778bbca09ccad38b8b57508da04d862019453ad287cf6715a3b81",
        ),
    ],
};

/// Cosigned on 2026-12-23T12:29:54Z: the pins this tree ships.
const V0_2_17: Image = Image {
    dir: "pins/x0ne-cvm-0.2.17",
    cosigned_unix: 1_798_028_994,
    #[cfg(not(feature = "dev-node"))]
    entry: (4, 5),
    models: &[
        (
            "gpt-oss:120b",
            "b5f2242d4341d80bc5ad2c490287c21161f92c44809ede1ccebad681e41ec296",
        ),
        (
            "ministral3:14b",
            "ba565c1c9abcd7ef89a0c9e9ffbf66fc7cfee4a0a7e7d39caba4857d6b2d169b",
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
            "qwen3:8b",
            "e1776f7c45e778bbca09ccad38b8b57508da04d862019453ad287cf6715a3b81",
        ),
    ],
};

const IMAGES: [&Image; 3] = [&V0_2_14, &V0_2_15, &V0_2_17];

fn pins(image: &Image) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(image.dir)
        .join("pins.toml")
}

/// The key source of a proxy started on the image's pins at `now`: its gateway is never asked.
/// The pins name the image's models and no other, each with its digest and no development anchor.
fn source(image: &Image, now: u64) -> Attested {
    let (digests, anchors) = proxy::load_pins(&pins(image)).unwrap();
    assert_eq!(digests.len(), image.models.len(), "{}", image.dir);
    for (model, digest) in image.models {
        assert_eq!(digests[*model], *digest, "{} {model}", image.dir);
        assert!(anchors[*model].dev.is_none(), "{} {model}", image.dir);
    }
    let http = proxy::gateway_client().unwrap();
    Attested::new(
        "http://127.0.0.1:9",
        "x0ne-sk-k1.secret",
        http,
        anchors,
        None,
    )
    .with_clock(move || now)
}

#[cfg(not(feature = "dev-node"))]
mod a_release_build {
    use super::*;
    use x0ne_proxy::proxy::KeySource;
    use x0ne_proxy::release::{self, Kind};

    /// How long the pinned log takes a cosignature for (x0ne-infer `transparency::RELEASE`).
    const MAX_AGE_SECS: u64 = 604_800;
    const PRIMARY: &str = "4ABAB3DA15976EB6054D030B2467A45BD3127429";
    const SUBKEY: &str = "1054FEC1C2E322CA3F4B6D6930C53031996C1A89";

    #[tokio::test]
    async fn the_published_reference_is_admitted_offline_as_a_release() {
        for image in IMAGES {
            let (index, size) = image.entry;
            for now in [image.cosigned_unix + 60, image.cosigned_unix + 5 * 86_400] {
                let a = source(image, now);
                for (model, _) in image.models {
                    assert_eq!(a.release_kind(model), None, "before any admission");
                }
                assert_eq!(a.check_references().await, Ok(()), "{} at {now}", image.dir);
                let admitted = a.admitted();
                assert_eq!(admitted.len(), image.models.len(), "{}", image.dir);
                for (model, _) in image.models {
                    assert_eq!(a.release_kind(model), Some(Kind::Release));
                    let p = &admitted[*model];
                    assert_eq!(release::kind(p), Kind::Release);
                    assert_eq!(p["signed_by"]["primary_fingerprint"], PRIMARY);
                    assert_eq!(p["signed_by"]["subkey_fingerprint"], SUBKEY);
                    assert_eq!(p["signed_by"]["test_key"], false);
                    assert_eq!(p["log"]["origin"], "x0ne.co/tlog/engine");
                    assert_eq!(
                        (&p["log"]["index"], &p["log"]["size"]),
                        (&index.into(), &size.into())
                    );
                    assert_eq!(
                        proxy::admitted_line(model, p),
                        format!(
                            "x0ne-proxy: {model}: reference admitted as a release: signed by \
                             {PRIMARY} (subkey {SUBKEY}), shown in the log x0ne.co/tlog/engine, \
                             entry {index} of {size}"
                        )
                    );
                }
            }
        }
    }

    /// Past the cosignatures' age, with no gateway to give a fresher proof, the start is
    /// refused by the log's check, not by the signature's, and says what to do.
    #[tokio::test]
    async fn the_proof_is_refused_once_its_cosignatures_are_too_old() {
        for image in IMAGES {
            let a = source(image, image.cosigned_unix + MAX_AGE_SECS + 60);
            let e = a.check_references().await.unwrap_err();
            let named = image.models.iter().any(|(model, _)| {
                e.starts_with(&format!(
                    "x0ne-proxy did not start: the log proof in your pins is too old, or this \
                     machine's clock is wrong, and x0ne-proxy could take no newer one from the \
                     gateway. Check the clock, write new pins from the pins.json of x0ne's chat \
                     page, then start x0ne-proxy again. {model}: release:"
                ))
            });
            assert!(named && e.ends_with("(code 100)"), "{}: {e}", image.dir);
            for (model, _) in image.models {
                assert_eq!(a.release_kind(model), None);
            }
        }
    }

    /// A changed reference is not the one the release key signed.
    #[test]
    fn a_changed_reference_is_refused_by_its_signature() {
        for image in IMAGES {
            let (_, mut anchors) = proxy::load_pins(&pins(image)).unwrap();
            for (model, _) in image.models {
                let signed = &mut anchors.get_mut(*model).unwrap().release;
                let at = signed.json.iter().position(|&b| b == b'4').unwrap();
                signed.json[at] = b'5';
                let mut memory = x0ne_sdk::attest::LogMemory::new();
                let e = release::policy(signed, None, &mut memory, image.cosigned_unix + 60)
                    .err()
                    .expect("refused");
                assert!(
                    e.starts_with("release:") && e.ends_with("(code 99)"),
                    "{} {model}: {e}",
                    image.dir
                );
            }
        }
    }
}

/// A `dev-node` build carries the TEST keys: it refuses a release's reference.
#[cfg(feature = "dev-node")]
#[tokio::test]
async fn a_development_build_refuses_the_published_reference() {
    for image in IMAGES {
        let e = source(image, image.cosigned_unix + 60)
            .check_references()
            .await
            .unwrap_err();
        assert!(e.contains("TEST release key"), "{}: {e}", image.dir);
    }
}

/// A proxy that ran on the pins of 0.2.15 with `--log-memory-dir`, then takes those of 0.2.17: the
/// log went from 3 entries to 5. Real bytes throughout: both pins, and the consistency proof the
/// log's service gave on 2026-12-24 (`/tlog/engine/consistency/3`).
#[cfg(not(feature = "dev-node"))]
mod a_log_grown_past_the_memory {
    use super::*;
    use serde_json::{json, Map, Value};
    use std::collections::BTreeMap;
    use std::ffi::OsStr;
    use std::process::Output;
    use std::sync::{Arc, Mutex};
    use std::time::SystemTime;
    use x0ne_proxy::proxy::KeySource as _;
    use x0ne_proxy::release::CONSISTENCY_MAX_BYTES;

    const PROOF: &str = "tests/pins/engine-log-consistency-3";
    /// What the start says without the proof: the size to ask for is in it.
    const REFUSED: &str = "release: log-consistency: consistency with the last checkpoint \
         verified here: the log grew from 3 to 5: a consistency proof from 3 is required, none \
         was given (code 100)";

    fn here(path: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(path)
    }

    /// Standard base64, padded.
    fn b64(bytes: &[u8]) -> String {
        const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let n = chunk
                .iter()
                .enumerate()
                .fold(0u32, |n, (i, b)| n | (u32::from(*b) << (16 - 8 * i)));
            for i in 0..4 {
                out.push(if i <= chunk.len() {
                    ABC[(n >> (18 - 6 * i)) as usize & 63] as char
                } else {
                    '='
                });
            }
        }
        out
    }

    /// The gateway: every request is noted. It gives the log's public files it holds, as the
    /// service gives them, 503 for any other under `/tlog/` or the proof's route, and answers
    /// nothing else: a key asked of it is seen, and never comes.
    struct Gateway {
        url: String,
        holds: Arc<Mutex<BTreeMap<String, Vec<u8>>>>,
        seen: Arc<Mutex<Vec<String>>>,
    }

    impl Gateway {
        async fn new() -> Self {
            let holds: Arc<Mutex<BTreeMap<String, Vec<u8>>>> = Arc::default();
            let seen: Arc<Mutex<Vec<String>>> = Arc::default();
            let (files, noted) = (holds.clone(), seen.clone());
            let app = axum::Router::new().fallback(move |uri: axum::http::Uri| {
                let (files, noted) = (files.clone(), noted.clone());
                async move {
                    let asked = uri.to_string();
                    noted.lock().unwrap().push(asked.clone());
                    if !asked.starts_with("/tlog/") && uri.path() != "/v2/e2e/tlog-proof" {
                        std::future::pending::<()>().await;
                    }
                    match files.lock().unwrap().get(&asked) {
                        Some(file) => (axum::http::StatusCode::OK, file.clone()),
                        None => (axum::http::StatusCode::SERVICE_UNAVAILABLE, Vec::new()),
                    }
                }
            });
            let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", l.local_addr().unwrap());
            tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
            Gateway { url, holds, seen }
        }

        /// What was asked since the last call.
        fn asked(&self) -> Vec<String> {
            std::mem::take(&mut *self.seen.lock().unwrap())
        }

        /// It holds the log proof of each model of 0.2.17, and `consistency` from size 3.
        fn serves(&self, consistency: Vec<u8>) {
            let (_, anchors) = proxy::load_pins(&pins(&V0_2_17)).unwrap();
            let mut holds = self.holds.lock().unwrap();
            for (model, anchor) in anchors {
                let proof = anchor.release.tlog_proof.into_bytes();
                holds.insert(proof_route(&model), proof);
            }
            holds.insert(CONSISTENCY_ROUTE.into(), consistency);
        }
    }

    const CONSISTENCY_ROUTE: &str = "/tlog/engine/consistency/3";

    /// Where the gateway gives the log proof of `model`'s reference of 0.2.17.
    fn proof_route(model: &str) -> String {
        use sha2::Digest as _;
        let (_, anchors) = proxy::load_pins(&pins(&V0_2_17)).unwrap();
        let sum = sha2::Sha256::digest(&anchors[model].release.json);
        let hex: String = sum.iter().map(|b| format!("{b:02x}")).collect();
        let model = model.replace(':', "%3A");
        format!("/v2/e2e/tlog-proof?model={model}&reference={hex}")
    }

    /// A user's directory: the pins.json served for 0.2.17, and the log memory of a proxy that
    /// ran on the pins of 0.2.15 (four models, each at size 3; gpt-oss:120b was not pinned).
    struct User {
        tmp: tempfile::TempDir,
        gateway: Gateway,
    }

    impl User {
        async fn new() -> Self {
            let user = User {
                tmp: tempfile::tempdir().unwrap(),
                gateway: Gateway::new().await,
            };
            std::fs::create_dir(user.memory()).unwrap();
            std::fs::write(user.at("pins.json"), published(&V0_2_17)).unwrap();
            let before = user.source(&pins(&V0_2_15), V0_2_15.cosigned_unix + 60);
            assert_eq!(before.check_references().await, Ok(()));
            assert_eq!(user.kept().len(), V0_2_15.models.len());
            assert_eq!(user.gateway.asked(), Vec::<String>::new());
            user
        }

        fn at(&self, name: &str) -> PathBuf {
            self.tmp.path().join(name)
        }

        fn memory(&self) -> PathBuf {
            self.at("memory")
        }

        /// Every file of the memory: its bytes and when it was written.
        fn kept(&self) -> BTreeMap<PathBuf, (Vec<u8>, SystemTime)> {
            std::fs::read_dir(self.memory())
                .unwrap()
                .map(|f| {
                    let p = f.unwrap().path();
                    let written = p.metadata().unwrap().modified().unwrap();
                    (p.clone(), (std::fs::read(&p).unwrap(), written))
                })
                .collect()
        }

        /// The size of the log each file of the memory holds.
        fn sizes(&self) -> Vec<String> {
            let size = |(note, _): &(Vec<u8>, SystemTime)| {
                let note = String::from_utf8(note.clone()).unwrap();
                note.lines().nth(1).unwrap().to_string()
            };
            self.kept().values().map(size).collect()
        }

        /// The key source of a proxy started on `pins` with this memory at `now`.
        fn source(&self, pins: &Path, now: u64) -> Attested {
            self.source_of(proxy::load_pins(pins).unwrap().1, now)
        }

        fn source_of(&self, anchors: BTreeMap<String, proxy::Anchor>, now: u64) -> Attested {
            let http = proxy::gateway_client().unwrap();
            let memory = Some(self.memory());
            Attested::new(
                &self.gateway.url,
                "x0ne-sk-k1.secret",
                http,
                anchors,
                memory,
            )
            .with_clock(move || now)
        }

        /// The same on pins of 0.2.17, a minute after its log proof was cosigned.
        fn today(&self, pins: &Path) -> Attested {
            self.source(pins, V0_2_17.cosigned_unix + 60)
        }

        /// proxy-pins.py on the pins.json, into the new directory `out`, with `options`.
        fn script(&self, out: &str, options: &[&OsStr]) -> Output {
            std::process::Command::new("python3")
                .arg("-I")
                .arg(here("scripts/proxy-pins.py"))
                .args([self.at("pins.json"), self.at(out)])
                .args(options)
                .output()
                .expect("python3 (make ci runs it in its container)")
        }

        /// The same with the consistency proof in `proof`: the memory is read, never written.
        fn with_proof(&self, out: &str, proof: &Path) -> Output {
            let (before, memory) = (self.kept(), self.memory());
            let done = self.script(
                out,
                &[
                    "--consistency".as_ref(),
                    proof.as_ref(),
                    "--log-memory-dir".as_ref(),
                    memory.as_ref(),
                ],
            );
            assert_eq!(self.kept(), before, "the script wrote in the memory");
            done
        }
    }

    /// The pins.json that `image`'s pins were written from, its models' fields as they hold them.
    fn published(image: &Image) -> String {
        let (_, anchors) = proxy::load_pins(&pins(image)).unwrap();
        let mut models = Map::new();
        for (model, digest) in image.models {
            let r = &anchors[*model].release;
            let pin = json!({
                "reference_json": std::str::from_utf8(&r.json).unwrap(),
                "reference_sig_b64": b64(&r.signature),
                "reference_tlog_proof": r.tlog_proof,
                "machine_type": r.machine_type,
                "model_digest_hex": digest,
                "attest": "cpu+gpu",
            });
            models.insert(model.to_string(), pin);
        }
        json!({ "models": Value::Object(models) }).to_string()
    }

    /// Every file under `dir`, by its path from there.
    fn files(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
        let (mut out, mut dirs) = (BTreeMap::new(), vec![dir.to_path_buf()]);
        while let Some(d) = dirs.pop() {
            for f in std::fs::read_dir(d).unwrap() {
                let p = f.unwrap().path();
                if p.is_dir() {
                    dirs.push(p);
                } else {
                    let name = p.strip_prefix(dir).unwrap().to_path_buf();
                    out.insert(name, std::fs::read(&p).unwrap());
                }
            }
        }
        out
    }

    /// `pins` without the two lines that name the pins.json they were written from.
    fn after_the_head(pins: &[u8]) -> Vec<&str> {
        let text = std::str::from_utf8(pins).unwrap();
        text.lines().skip(2).collect()
    }

    fn said(o: &Output) -> (String, String) {
        let text = |b: &[u8]| String::from_utf8(b.to_vec()).unwrap();
        (text(&o.stdout), text(&o.stderr))
    }

    /// With no option the script writes the pins this tree ships and nothing else; with a proof
    /// the same files, `pins.toml` the same bytes, and two more.
    #[tokio::test]
    async fn the_script_writes_the_same_pins_with_a_proof_and_two_files_more() {
        let user = User::new().await;
        let plain = user.script("plain", &[]);
        assert!(plain.status.success(), "{plain:?}");
        let mut plain_files = files(&user.at("plain"));
        let mut shipped = files(&here(V0_2_17.dir));
        let (ours, theirs) = (
            plain_files.remove(Path::new("pins.toml")).unwrap(),
            shipped.remove(Path::new("pins.toml")).unwrap(),
        );
        assert_eq!(after_the_head(&ours), after_the_head(&theirs));
        assert_eq!(plain_files, shipped);

        let proof = here(PROOF);
        let done = user.with_proof("new", &proof);
        assert!(done.status.success(), "{done:?}");
        let mut new = files(&user.at("new"));
        assert_eq!(new.remove(Path::new("pins.toml")), Some(ours));
        assert_eq!(
            new.remove(Path::new("log-consistency-3")),
            Some(std::fs::read(&proof).unwrap())
        );
        let once = new.remove(Path::new("pins-once.toml")).unwrap();
        assert_eq!(new, shipped);
        // The proof is named for the models kept at size 3, and for no other.
        let (_, anchors) = proxy::load_pins(&user.at("new/pins-once.toml")).unwrap();
        let named: Vec<&str> = anchors.keys().map(String::as_str).collect();
        let before: Vec<&str> = V0_2_15.models.iter().map(|(m, _)| *m).collect();
        assert_eq!(named, before);
        for (model, a) in &anchors {
            assert!(a.release.consistency.is_some(), "{model}");
        }
        let once = String::from_utf8(once).unwrap();
        assert!(once.contains("one start only"), "{once}");
        let (_, anchors) = proxy::load_pins(&user.at("new/pins.toml")).unwrap();
        assert!(anchors.values().all(|a| a.release.consistency.is_none()));

        // What it says ends with the two starts, in their order.
        let ((plain, _), (new, _)) = (said(&plain), said(&done));
        assert!(!plain.contains("once"), "{plain}");
        let at = |line: &str| new.find(line).unwrap_or_else(|| panic!("{line}: {new}"));
        let (out, memory) = (user.at("new"), user.memory());
        let start = |n: u8, pins: &str| {
            let (out, memory) = (out.display(), memory.display());
            format!("{n}. x0ne-proxy --pins {out}/{pins} --log-memory-dir {memory} ")
        };
        let (first, then) = (at(&start(1, "pins-once.toml")), at(&start(2, "pins.toml")));
        assert!(first < then && new[first..then].contains("one start only"));
        assert!(new[then..].trim_end().lines().count() == 1, "{new}");
        assert!(
            new.contains("gpt-oss:120b: no checkpoint kept: not in pins-once.toml"),
            "{new}"
        );
        // No model is kept at another size: the two starts are all there is to do.
        assert!(new.contains("Two starts, in this order"), "{new}");
        assert!(!new.contains("older checkpoint"), "{new}");
    }

    /// A model kept at another size than the proof's is not moved by that one start: the script
    /// says to update each such checkpoint first, names the size, and does not say "Two starts".
    #[tokio::test]
    async fn a_model_kept_at_another_size_is_told_before_the_starts() {
        let user = User::new().await;
        let (path, (note, _)) = user.kept().into_iter().next().unwrap();
        let note = String::from_utf8(note).unwrap();
        let (name, rest) = note.split_once('\n').unwrap();
        let rest = rest.strip_prefix("3\n").expect("kept at size 3");
        std::fs::write(&path, format!("{name}\n4\n{rest}")).unwrap();

        let done = user.with_proof("new", &here(PROOF));
        assert!(done.status.success(), "{done:?}");
        let (new, _) = said(&done);
        assert!(
            new.contains(": kept at size 4: not in pins-once.toml"),
            "{new}"
        );
        let first = "Update each older checkpoint first. Stop at READY after each update. Then \
             start with pins.toml.";
        let at = |line: &str| new.find(line).unwrap_or_else(|| panic!("{line}: {new}"));
        assert!(at(first) < at("For size 4: "), "{new}");
        assert!(at("For size 4: ") < at("1. x0ne-proxy --pins "), "{new}");
        assert!(!new.contains("Two starts"), "{new}");
    }

    /// The pins of 0.2.17 alone, on a gateway that serves the log's files: the start asks it for
    /// the proof from the size kept, for each model that ran before and no other, and keeps the
    /// log's new size. The starts after ask nothing, and an older log is refused.
    #[tokio::test]
    async fn a_start_on_the_new_pins_takes_the_proof_from_the_gateway() {
        let user = User::new().await;
        user.gateway.serves(std::fs::read(here(PROOF)).unwrap());
        let new = pins(&V0_2_17);
        assert_eq!(user.today(&new).check_references().await, Ok(()));
        assert_eq!(user.sizes(), ["5"; 5]);
        let mut asked: Vec<String> = Vec::new();
        for (model, _) in V0_2_15.models {
            asked.extend([proof_route(model), CONSISTENCY_ROUTE.into()]);
        }
        assert_eq!(user.gateway.asked(), asked);
        for start in 1..=2 {
            let a = user.today(&new);
            assert_eq!(a.check_references().await, Ok(()), "start {start}");
            assert_eq!(a.admitted().len(), V0_2_17.models.len(), "start {start}");
        }
        assert_eq!(user.gateway.asked(), Vec::<String>::new());
        let back = user.source(&pins(&V0_2_15), V0_2_15.cosigned_unix + 60);
        let e = back.check_references().await.unwrap_err();
        assert!(e.contains("log-rollback: the log went back"), "{e}");
        assert_eq!(user.sizes(), ["5"; 5]);
    }

    /// The same with one byte of the gateway's proof changed, in a hash, in the size or in the
    /// root: refused in the words of a start without it, and the memory stays where it was.
    #[tokio::test]
    async fn a_proof_the_gateway_changed_is_refused_and_the_memory_stays() {
        let user = User::new().await;
        let proof = std::fs::read(here(PROOF)).unwrap();
        let text = std::str::from_utf8(&proof).unwrap();
        let line_at = |n: usize| text.lines().take(n).map(|l| l.len() + 1).sum::<usize>();
        let before = user.kept();
        for line in [0, 1, 2, 3, 4, 7, 8] {
            let mut changed = proof.clone();
            // Line 0 is `old 3`: its digit is the last byte.
            let at = line_at(line) + if line == 0 { 4 } else { 0 };
            changed[at] = if changed[at] == b'4' { b'5' } else { b'4' };
            user.gateway.serves(changed);
            let e = user.today(&pins(&V0_2_17)).check_references().await;
            assert_eq!(e, Err(format!("ministral3:14b: {REFUSED}")), "line {line}");
            let asked = [proof_route("ministral3:14b"), CONSISTENCY_ROUTE.into()];
            assert_eq!(user.gateway.asked(), asked, "line {line}");
            // gpt-oss:120b, which had no memory, is admitted before and gets one: a first run.
            let mut kept = user.kept();
            kept.retain(|file, _| before.contains_key(file));
            assert_eq!(kept, before, "line {line}");
        }
    }

    /// Without the proof, the gateway giving none, the start is refused, whatever number of
    /// times. One start on the pins that name it, and the ordinary pins are admitted from then
    /// on; the memory still refuses a log that went back.
    #[tokio::test]
    async fn one_start_on_the_proof_and_the_new_pins_are_admitted_from_then_on() {
        let user = User::new().await;
        assert!(user.script("plain", &[]).status.success());
        for _ in 0..2 {
            let a = user.today(&user.at("plain/pins.toml"));
            let e = a.check_references().await;
            assert_eq!(e, Err(format!("ministral3:14b: {REFUSED}")));
        }
        let done = user.with_proof("new", &here(PROOF));
        assert!(done.status.success(), "{done:?}");
        let (once, new) = (user.at("new/pins-once.toml"), user.at("new/pins.toml"));
        // The new pins alone are refused as before: the start on the proof comes first.
        let e = user.today(&new).check_references().await;
        assert_eq!(e, Err(format!("ministral3:14b: {REFUSED}")));
        assert_eq!(user.today(&once).check_references().await, Ok(()));
        assert_eq!(user.sizes(), ["5"; 5]);
        for _ in 0..2 {
            let a = user.today(&new);
            assert_eq!(a.check_references().await, Ok(()));
            assert_eq!(a.admitted().len(), V0_2_17.models.len());
        }
        let back = user.source(&pins(&V0_2_15), V0_2_15.cosigned_unix + 60);
        let e = back.check_references().await.unwrap_err();
        assert!(
            e.contains("log-rollback: the log went back") && e.ends_with("(code 100)"),
            "{e}"
        );
        assert_eq!(user.sizes(), ["5"; 5]);
    }

    /// One pins file for every start: the proof is named for each model, for gpt-oss:120b too,
    /// which has no memory, or one at the log's size after a start refused for want of the proof.
    /// The start is admitted, every question goes on to the gateway, and so for the starts after.
    /// The proof still named lets no older log in.
    #[tokio::test]
    async fn a_proof_left_in_the_pins_serves_one_start_and_refuses_nothing_after() {
        for refused_first in [false, true] {
            let user = User::new().await;
            assert!(user.script("new", &[]).status.success());
            let new = user.at("new/pins.toml");
            if refused_first {
                let a = user.today(&new);
                let e = a.check_references().await.unwrap_err();
                assert!(e.contains(REFUSED), "{e}");
                user.gateway.asked();
            }
            std::fs::copy(here(PROOF), user.at("new/log-consistency-3")).unwrap();
            let machine = "machine_type = \"a3-highgpu-1g\"\n";
            let named = format!("{machine}consistency_file = \"log-consistency-3\"\n");
            let text = std::fs::read_to_string(&new).unwrap();
            assert_eq!(text.matches(machine).count(), V0_2_17.models.len());
            std::fs::write(&new, text.replace(machine, &named)).unwrap();
            for start in 1..=2 {
                let a = user.today(&new);
                assert_eq!(a.check_references().await, Ok(()), "start {start}");
                assert_eq!(user.sizes(), ["5"; 5]);
                assert_eq!(user.gateway.asked(), Vec::<String>::new(), "start {start}");
                for model in ["gpt-oss:120b", "qwen3:8b"] {
                    let wait = std::time::Duration::from_millis(200);
                    let asked = tokio::time::timeout(wait, a.key(model)).await;
                    assert!(asked.is_err(), "{model}, start {start}: refused here");
                    let asked = user.gateway.asked();
                    assert!(
                        !asked.is_empty() && asked.iter().all(|a| a.starts_with("/v2/e2e/")),
                        "{model}, start {start}: {asked:?}"
                    );
                }
            }
            let (_, mut older) = proxy::load_pins(&pins(&V0_2_15)).unwrap();
            for a in older.values_mut() {
                a.release.consistency = Some(std::fs::read_to_string(here(PROOF)).unwrap());
            }
            let back = user.source_of(older, V0_2_15.cosigned_unix + 60);
            let e = back.check_references().await.unwrap_err();
            assert!(e.contains("log-rollback"), "{e}");
            assert_eq!(user.sizes(), ["5"; 5]);
        }
    }

    /// One byte changed in a hash, in the checkpoint's size or in its root: the start on it is
    /// refused at `log-consistency`, and the memory stays where it was.
    #[tokio::test]
    async fn a_consistency_proof_changed_by_one_byte_is_refused_and_the_memory_stays() {
        let user = User::new().await;
        let proof = std::fs::read(here(PROOF)).unwrap();
        let text = std::str::from_utf8(&proof).unwrap();
        let line_at = |n: usize| text.lines().take(n).map(|l| l.len() + 1).sum::<usize>();
        // Lines 1 to 4 are hashes; line 5 is empty; the checkpoint is its origin, size and root.
        for line in [1, 2, 3, 4, 7, 8] {
            let mut changed = proof.clone();
            let at = line_at(line);
            changed[at] = if changed[at] == b'4' { b'5' } else { b'4' };
            let (file, out) = (user.at(&format!("proof-{line}")), format!("new-{line}"));
            std::fs::write(&file, &changed).unwrap();
            let done = user.with_proof(&out, &file);
            assert!(done.status.success(), "line {line}: {done:?}");
            let before = user.kept();
            let once = user.at(&out).join("pins-once.toml");
            let e = user.today(&once).check_references().await.unwrap_err();
            assert!(
                e.starts_with("ministral3:14b: release: log-consistency: ")
                    && e.ends_with("(code 100)"),
                "line {line}: {e}"
            );
            assert_eq!(user.kept(), before, "line {line}");
        }
    }

    /// Refused in one line, with no directory made: a file that is not such a proof, one over the
    /// proxy's own bound, one that does not read, an option without the other, a memory that
    /// does not read, and a proof from a size no model is kept at.
    #[tokio::test]
    async fn a_proof_the_script_cannot_use_is_refused_and_nothing_is_written() {
        let user = User::new().await;
        let refused = |done: Output, code: i32, why: &str| {
            let (out, err) = said(&done);
            assert_eq!(done.status.code(), Some(code), "{why}: {err}");
            assert!(out.is_empty() && err.contains(why), "{why}: {err}");
            assert_eq!(err.lines().count(), 1, "{err}");
            assert!(!user.at("new").exists(), "{why}: something was written");
        };
        let proof = std::fs::read(here(PROOF)).unwrap();
        let most = usize::try_from(CONSISTENCY_MAX_BYTES).unwrap();
        let mut whole = proof.clone();
        whole.resize(most, b'\n');
        let mut over = whole.clone();
        over.push(b'\n');
        let mut not_utf8 = proof.clone();
        not_utf8[20] = 0xff;
        let first_line = "does not begin with \"old <size>\"";
        let cases: [(&[u8], &str); 9] = [
            (b"", first_line),
            (b"old 3", first_line),
            (b"old \n", first_line),
            (b"old 03\n", first_line),
            (b"old -3\n", first_line),
            (b"new 3\n", first_line),
            (b"<html>404</html>\n", first_line),
            (&over, "over 69632 bytes"),
            (&not_utf8, "not UTF-8"),
        ];
        let file = user.at("proof");
        for (bytes, why) in cases {
            std::fs::write(&file, bytes).unwrap();
            refused(user.with_proof("new", &file), 1, why);
        }
        refused(user.with_proof("new", &user.at("none")), 1, "not a file");
        refused(user.with_proof("new", user.tmp.path()), 1, "not a file");
        let (c, m) = (OsStr::new("--consistency"), OsStr::new("--log-memory-dir"));
        let (body, memory) = (here(PROOF), user.memory());
        for options in [
            &[c, body.as_ref()][..],
            &[m, memory.as_ref()],
            &[c],
            &[c, body.as_ref(), m],
            &[c, body.as_ref(), c, body.as_ref()],
        ] {
            refused(user.script("new", options), 2, "usage: proxy-pins.py");
        }
        // From a size no model is kept at: another one, and the right one with no memory.
        std::fs::write(&file, text_of(&proof).replacen("old 3\n", "old 2\n", 1)).unwrap();
        let done = user.with_proof("new", &file);
        refused(done, 1, "no model is kept at size 2");
        let with_memory = |dir: &Path| user.script("new", &[c, body.as_ref(), m, dir.as_ref()]);
        std::fs::create_dir(user.at("empty")).unwrap();
        let done = with_memory(&user.at("empty"));
        refused(done, 1, "no model is kept at size 3");
        refused(with_memory(&user.at("none")), 1, "not a directory");
        let (note, _) = user.kept().pop_first().unwrap();
        std::fs::write(note, "not a checkpoint\n").unwrap();
        refused(user.with_proof("new", &here(PROOF)), 1, "not a checkpoint");
        // The control: at the bound, the script copies what it does not judge.
        let user = User::new().await;
        std::fs::write(&file, &whole).unwrap();
        assert!(user.with_proof("new", &file).status.success());
    }

    fn text_of(bytes: &[u8]) -> &str {
        std::str::from_utf8(bytes).unwrap()
    }
}
