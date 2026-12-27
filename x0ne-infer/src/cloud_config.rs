//! The client's session config for a cloud TD.
//!
//! The relay writes it, the lifecycle puts the exact bytes in the VM
//! metadata (`x0ne-config`), the image writes the exact bytes to a file,
//! `x0ne-infer --cloud-config` reads them. The quote binds
//! `SHA-256(bytes)`: no canonicalisation anywhere, the bytes are the
//! contract. Nothing in it is secret.

use sha2::{Digest, Sha256};
use std::path::Path;

// Moved to hex.rs (2026-10-24; `unhex` 2026-11-20): x0ne-sdk compiles that
// file, not this one.
pub use crate::hex::{hex_array, hex_bytes, unhex};

// The types moved to cloud_config_types.rs (2026-10-30): x0ne-sdk compiles that file.
pub use crate::cloud_config_types::{
    Batch, BatchScope, CloudConfig, E2eStream, ScopedBatch, SealedSource, SealedWeights,
    SessionBatch, ATTEST_VALUES, MAX_BYTES, SCHEMA,
};

/// Per-completion ceiling a config may ask for (the TD clamps requests to it).
pub const MAX_COMPLETION_TOKENS_CEILING: usize = 65_536;

/// The config as bytes, parsed, and hashed — the three forms every side uses.
#[derive(Debug, Clone)]
pub struct Loaded {
    pub bytes: Vec<u8>,
    pub config: CloudConfig,
    pub sha256: [u8; 32],
}

/// A model a step may serve to different callers, and the time of the turns
/// of its session batch, which holds up to a shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcrossCallersModel {
    /// Its catalog name.
    pub name: &'static str,
    /// The most lanes, positions of one and rows of a chunk `turn` holds for.
    pub lanes: u32,
    pub max_ctx: u32,
    pub chunk: u32,
    pub turn: crate::session_batch::TurnTime,
}

/// SECURITY: the models a step may serve to different callers: the one list,
/// read by the relay before a VM and by the TD at start-up
/// ([`CloudConfig::validate`]). A model enters it by one entry and its test.
pub const ACROSS_CALLERS_MODELS: &[AcrossCallersModel] = &[AcrossCallersModel {
    name: "qwen3:32b",
    lanes: 4,
    max_ctx: 8192,
    chunk: 512,
    turn: crate::session_batch::TurnTime {
        read: 59_200,
        read_per_1000: 5_932,
        write: 28_100,
        write_per_1000: 371,
        page: 100,
    },
}];

/// The list [`CloudConfig::validate`] reads: [`ACROSS_CALLERS_MODELS`], in
/// every build but a test's, which may put another ([`InjectedModels`]).
fn across_callers_models() -> &'static [AcrossCallersModel] {
    #[cfg(test)]
    if let Some(injected) = INJECTED.with(std::cell::Cell::get) {
        return injected;
    }
    ACROSS_CALLERS_MODELS
}

#[cfg(test)]
std::thread_local! {
    static INJECTED: std::cell::Cell<Option<&'static [AcrossCallersModel]>> =
        const { std::cell::Cell::new(None) };
}

/// The models served across callers on this thread, until dropped.
#[cfg(test)]
pub(crate) struct InjectedModels;

#[cfg(test)]
impl InjectedModels {
    /// One model, at 4 lanes of 8,192 and chunks of 512 at most, its times a
    /// test's.
    pub(crate) const ONE: &'static [AcrossCallersModel] = &[AcrossCallersModel {
        name: "qwen3:32b",
        lanes: 4,
        max_ctx: 8192,
        chunk: 512,
        turn: crate::session_batch::TurnTime {
            read: 5,
            read_per_1000: 4,
            write: 3,
            write_per_1000: 2,
            page: 1,
        },
    }];

    pub(crate) fn of(models: &'static [AcrossCallersModel]) -> Self {
        INJECTED.with(|i| i.set(Some(models)));
        Self
    }
}

#[cfg(test)]
impl Drop for InjectedModels {
    fn drop(&mut self) {
        INJECTED.with(|i| i.set(None));
    }
}

impl CloudConfig {
    pub fn new(
        model: &str,
        client_spki_sha256: [u8; 32],
        client_nonce: [u8; 32],
        expires_at_unix: u64,
        attest: &str,
        listen_port: u16,
        max_completion_tokens: usize,
    ) -> Self {
        Self {
            schema: SCHEMA.into(),
            model: model.into(),
            client_spki_sha256: hex(&client_spki_sha256),
            client_nonce: hex(&client_nonce),
            expires_at_unix,
            attest: attest.into(),
            listen_port,
            max_completion_tokens,
            sealed: None,
            e2e_stream: None,
            batch: None,
        }
    }

    /// The same session, for the owner's sealed weights.
    #[must_use]
    pub fn with_sealed(mut self, sealed: SealedWeights) -> Self {
        self.sealed = Some(sealed);
        self
    }

    pub fn is_sealed(&self) -> bool {
        self.sealed.is_some()
    }

    /// The same session, its requests served in `batch`: the blind batch
    /// of its one client, or the session batch of its sealed callers, by
    /// its scope. The relay calls it under `--session-batch` alone, with the
    /// scope `sealed_caller`, which `--across-callers` then changes
    /// ([`Self::batching_across_callers`]); nothing in this tree passes
    /// those flags.
    #[must_use]
    pub fn with_batch(mut self, batch: ScopedBatch) -> Self {
        self.batch = Some(batch);
        self
    }

    /// SECURITY: whether the TD's sealed route keys each
    /// request by the batch secret its sealed body names
    /// (`crate::e2e_gateway::E2e::batching_by_secret`): under the scope
    /// `sealed_caller` or `across_callers` alone.
    pub fn batches_by_secret(&self) -> bool {
        matches!(
            self.batch,
            Some(ScopedBatch::SealedCaller(_) | ScopedBatch::AcrossCallers(_))
        )
    }

    /// SECURITY: the same config, its session batch under the scope
    /// `across_callers` in place of `sealed_caller`. The relay calls it under
    /// `--across-callers` alone; refused without a session batch.
    pub fn batching_across_callers(mut self) -> Result<Self, String> {
        let Some(ScopedBatch::SealedCaller(shape)) = self.batch else {
            return Err("--across-callers needs --session-batch".into());
        };
        self.batch = Some(ScopedBatch::AcrossCallers(shape));
        Ok(self)
    }

    /// The entry of its model in [`ACROSS_CALLERS_MODELS`].
    pub fn across_callers_model(&self) -> Option<&'static AcrossCallersModel> {
        across_callers_models()
            .iter()
            .find(|m| m.name == self.model)
    }

    /// SECURITY: under the scope `across_callers`, the model is one of
    /// [`ACROSS_CALLERS_MODELS`], within the shape its times hold for, from
    /// the catalog's public weights: a model owner's sealed weights are served
    /// to its own callers alone.
    fn across_callers_takes(&self) -> Result<(), String> {
        let Some(ScopedBatch::AcrossCallers(s)) = self.batch else {
            return Ok(());
        };
        let Some(served) = self.across_callers_model() else {
            let names: Vec<_> = across_callers_models().iter().map(|m| m.name).collect();
            return Err(format!(
                "batch.scope `across_callers` serves {names:?} only, not {}",
                self.model
            ));
        };
        let most = [served.lanes, served.max_ctx, served.chunk];
        let asked = [s.lanes, s.max_ctx, s.chunk];
        if asked.iter().zip(most).any(|(&asked, most)| asked > most) {
            let [lanes, max_ctx, chunk] = most;
            return Err(format!(
                "batch.scope `across_callers` serves {} on {lanes} lanes of {max_ctx} positions \
                 and in chunks of {chunk} at most",
                served.name
            ));
        }
        if self.is_sealed() {
            return Err("batch.scope `across_callers` serves no sealed weights".into());
        }
        Ok(())
    }

    /// SECURITY (invariant 4): the batch key of every `/v1` request
    /// (`crate::server::Serving::batch_client`): the one client the TD's
    /// mutual TLS accepts, except under the scopes `sealed_caller` and
    /// `across_callers`, where `/v1` carries no batch secret and the relay's
    /// key is every caller's behind a gateway: none, so each `/v1` request is
    /// a key of its own, never beside a sealed request or another `/v1`
    /// request, and `across_callers` refuses it.
    pub fn v1_batch_client(&self) -> Option<[u8; 32]> {
        (!self.batches_by_secret()).then(|| self.client_spki())
    }

    /// Everything a parser cannot judge: schema, hex shapes, enumerations,
    /// and that the model is one the embedded catalog knows.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != SCHEMA {
            return Err(format!("schema {:?}, expected {SCHEMA:?}", self.schema));
        }
        crate::registry::Catalog::embedded()
            .get(&self.model)
            .map_err(|e| format!("model: {e}"))?;
        unhex32(&self.client_spki_sha256).map_err(|e| format!("client_spki_sha256: {e}"))?;
        unhex32(&self.client_nonce).map_err(|e| format!("client_nonce: {e}"))?;
        if self.expires_at_unix == 0 {
            return Err("expires_at_unix is 0".into());
        }
        if !ATTEST_VALUES.contains(&self.attest.as_str()) {
            return Err(format!(
                "attest {:?}, expected one of {ATTEST_VALUES:?}",
                self.attest
            ));
        }
        if self.listen_port == 0 {
            return Err("listen_port is 0".into());
        }
        if self.max_completion_tokens == 0
            || self.max_completion_tokens > MAX_COMPLETION_TOKENS_CEILING
        {
            return Err(format!(
                "max_completion_tokens {} outside 1..={MAX_COMPLETION_TOKENS_CEILING}",
                self.max_completion_tokens
            ));
        }
        if let Some(stream) = &self.e2e_stream {
            stream.check()?;
        }
        if let Some(batch) = &self.batch {
            batch.check()?;
        }
        self.across_callers_takes()?;
        if let Some(s) = &self.sealed {
            unhex32(&s.sealed_sha256).map_err(|e| format!("sealed.sealed_sha256: {e}"))?;
            unhex32(&s.digest_hex).map_err(|e| format!("sealed.digest_hex: {e}"))?;
            if let Some(src) = &s.source {
                crate::registry::check_source_url(&src.url)
                    .map_err(|e| format!("sealed.source.url: {e}"))?;
                if src.size == 0 || src.size > crate::fsread::WEIGHTS_CAP {
                    return Err(format!(
                        "sealed.source.size {} outside 1..={}",
                        src.size,
                        crate::fsread::WEIGHTS_CAP
                    ));
                }
            }
        }
        Ok(())
    }

    /// The bytes that travel. Serialized once by the relay; every other side
    /// only ever hashes and compares what it received.
    pub fn to_loaded(&self) -> Result<Loaded, String> {
        self.validate()?;
        let bytes = serde_json::to_vec(self).map_err(|e| e.to_string())?;
        let sha256 = sha256(&bytes);
        Ok(Loaded {
            bytes,
            config: self.clone(),
            sha256,
        })
    }

    pub fn gpu_required(&self) -> bool {
        self.attest != "cpu"
    }

    /// Validated by [`CloudConfig::validate`]; panics only on an unvalidated value.
    pub fn client_spki(&self) -> [u8; 32] {
        unhex32(&self.client_spki_sha256).expect("validated")
    }
    pub fn nonce(&self) -> [u8; 32] {
        unhex32(&self.client_nonce).expect("validated")
    }
}

impl SessionBatch {
    /// SECURITY: the relay's `--session-batch` value,
    /// `LANES,MAX_CTX,CHUNK[,PAGES]`, whole numbers (`PAGES` 0 when not
    /// given: as many as the device holds), held to x0ne Core's session
    /// engine's bounds ([`SessionBatch::check`]). A refusal names the flag,
    /// and the field when the shape is out of bounds.
    pub fn from_flag(value: &str) -> Result<SessionBatch, String> {
        let shape =
            || format!("--session-batch {value:?}: LANES,MAX_CTX,CHUNK[,PAGES], whole numbers");
        let numbers = value
            .split(',')
            .map(|n| n.parse::<u32>().map_err(|_| shape()))
            .collect::<Result<Vec<u32>, String>>()?;
        let (lanes, max_ctx, chunk, pages) = match numbers[..] {
            [lanes, max_ctx, chunk] => (lanes, max_ctx, chunk, 0),
            [lanes, max_ctx, chunk, pages] => (lanes, max_ctx, chunk, pages),
            _ => return Err(shape()),
        };
        let batch = SessionBatch {
            lanes,
            max_ctx,
            chunk,
            pages,
        };
        batch
            .check()
            .map_err(|e| format!("--session-batch {value:?}: {e}"))?;
        Ok(batch)
    }
}

/// Parse and validate the exact bytes a peer sent.
pub fn parse(bytes: &[u8]) -> Result<Loaded, String> {
    if bytes.len() as u64 > MAX_BYTES {
        return Err(format!("config is {} bytes, cap {MAX_BYTES}", bytes.len()));
    }
    let config: CloudConfig =
        serde_json::from_slice(bytes).map_err(|e| format!("config is not a cloud config: {e}"))?;
    config.validate()?;
    Ok(Loaded {
        bytes: bytes.to_vec(),
        sha256: sha256(bytes),
        config,
    })
}

/// `--cloud-config FILE`: a regular file, capped, bytes kept verbatim.
pub fn load(path: &Path) -> Result<Loaded, String> {
    let bytes = crate::fsread::read_capped(path, MAX_BYTES)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// 64 lowercase hex characters, or a refusal naming what was wrong.
pub fn unhex32(s: &str) -> Result<[u8; 32], String> {
    unhex::<32>(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> CloudConfig {
        CloudConfig::new(
            "qwen3:0.6b",
            [0xab; 32],
            [0xcd; 32],
            1_760_303_100,
            "cpu+gpu",
            443,
            4096,
        )
    }

    /// The serialized shape, byte for byte in field order: the quote binds
    /// the hash of these exact bytes.
    #[test]
    fn serializes_in_the_documented_field_order() {
        let l = sample().to_loaded().unwrap();
        let text = String::from_utf8(l.bytes.clone()).unwrap();
        assert!(text.starts_with(
            r#"{"schema":"x0ne-engine/cloud-config/v1","model":"qwen3:0.6b","client_spki_sha256":""#
        ));
        assert!(
            text.ends_with(r#""attest":"cpu+gpu","listen_port":443,"max_completion_tokens":4096}"#)
        );
        assert_eq!(l.sha256, sha256(&l.bytes));
        let back = parse(&l.bytes).unwrap();
        assert_eq!(back.config, l.config);
        assert_eq!(back.sha256, l.sha256);
    }

    /// A config without `batch` is the config written before the field
    /// existed: the same 326 bytes, the same hash, so the same quote. A
    /// failure is a field that serializes when absent, or moved the others.
    #[test]
    fn a_config_without_batch_keeps_its_bytes() {
        let l = sample().to_loaded().unwrap();
        let want = format!(
            r#"{{"schema":"x0ne-engine/cloud-config/v1","model":"qwen3:0.6b","client_spki_sha256":"{}","client_nonce":"{}","expires_at_unix":1760303100,"attest":"cpu+gpu","listen_port":443,"max_completion_tokens":4096}}"#,
            "ab".repeat(32),
            "cd".repeat(32)
        );
        assert_eq!(String::from_utf8(l.bytes.clone()).unwrap(), want);
        assert_eq!(
            hex(&l.sha256),
            "b3c98a3dec4966fcab8a53d84ebc36b909b6c976d8a4e8d6bcbd6cd44c3f6968"
        );
        assert_eq!(parse(&l.bytes).unwrap().config.batch, None);
    }

    fn blind() -> Batch {
        Batch {
            slots: 4,
            class: 4096,
            chunk: 512,
            cadence: 4,
            host_rows: 4,
            host_window_ms: 3,
        }
    }

    fn batch() -> ScopedBatch {
        ScopedBatch::Client(blind())
    }

    /// x0ne Core's session batch at the shape measured on an H100 on
    /// 2026-12-16 (32 lanes, 16 384 positions, chunks of 512, every page).
    fn session() -> SessionBatch {
        SessionBatch {
            lanes: 32,
            max_ctx: 16384,
            chunk: 512,
            pages: 0,
        }
    }

    /// A batch travels last, every field named, and is read back as sent.
    /// Half a batch, or a field it does not know, is no config: all of it
    /// or none. A failure is a default filled in for a field the relay did
    /// not write, or a batch the quote binds that the TD reads otherwise.
    #[test]
    fn a_batch_is_carried_whole_or_refused() {
        let l = sample().with_batch(batch()).to_loaded().unwrap();
        let text = String::from_utf8(l.bytes.clone()).unwrap();
        assert!(
            text.ends_with(
                r#""max_completion_tokens":4096,"batch":{"scope":"client","slots":4,"class":4096,"chunk":512,"cadence":4,"host_rows":4,"host_window_ms":3}}"#
            ),
            "{text}"
        );
        assert_eq!(parse(&l.bytes).unwrap().config.batch, Some(batch()));
        let half = text.replace(r#","host_window_ms":3"#, "");
        assert!(
            parse(half.as_bytes())
                .unwrap_err()
                .contains("missing field `host_window_ms`"),
            "{half}"
        );
        let more = text.replace(r#""slots":4,"#, r#""slots":4,"lanes":4,"#);
        assert!(parse(more.as_bytes())
            .unwrap_err()
            .contains("unknown field"));
    }

    /// SECURITY: a batch names its scope, and only `client` parses: the
    /// requests of the one client the TD authenticates. A batch across
    /// clients, a scope left out, or one of another spelling is no config.
    /// A failure is a cross-client batch a quote could bind, or a batch whose
    /// scope the TD would read as a default.
    #[test]
    fn a_batch_serves_one_client_and_names_it() {
        let l = sample().with_batch(batch()).to_loaded().unwrap();
        let text = String::from_utf8(l.bytes.clone()).unwrap();
        assert!(text.contains(r#""batch":{"scope":"client","#), "{text}");
        for scope in ["clients", "Client", "session", "", "any"] {
            let other = text.replace(r#""scope":"client""#, &format!(r#""scope":"{scope}""#));
            let e = parse(other.as_bytes()).unwrap_err();
            assert!(e.contains("unknown variant"), "{scope}: {e}");
        }
        let none = text.replace(r#""scope":"client","#, "");
        assert!(
            parse(none.as_bytes())
                .unwrap_err()
                .contains("missing field `scope`"),
            "{none}"
        );
    }

    /// Each bound of a batch, one past it: refused, the field named. At
    /// each bound: taken. A failure is a shape the batched engine refuses
    /// that the config let through, or a field the refusal does not name.
    #[test]
    fn every_invalid_batch_field_is_named() {
        let cases: Vec<(&str, Box<dyn Fn(&mut Batch)>)> = vec![
            ("batch.slots", Box::new(|b| (b.slots, b.host_rows) = (0, 0))),
            ("batch.host_rows", Box::new(|b| b.host_rows = 3)),
            ("batch.host_rows", Box::new(|b| b.host_rows = 5)),
            ("batch.cadence", Box::new(|b| b.cadence = 1)),
            ("batch.chunk", Box::new(|b| b.chunk = 0)),
            ("batch.class", Box::new(|b| b.class = 515)),
            ("batch.host_window_ms", Box::new(|b| b.host_window_ms = 0)),
        ];
        for (field, mutate) in cases {
            let mut b = blind();
            mutate(&mut b);
            let err = sample()
                .with_batch(ScopedBatch::Client(b))
                .validate()
                .expect_err(field);
            assert!(err.starts_with(field), "{field}: {err}");
        }
        let least = Batch {
            slots: 1,
            class: 2,
            chunk: 1,
            cadence: 2,
            host_rows: 1,
            host_window_ms: 1,
        };
        sample()
            .with_batch(ScopedBatch::Client(least))
            .validate()
            .unwrap();
        let tight = Batch {
            class: 516,
            ..blind()
        };
        sample()
            .with_batch(ScopedBatch::Client(tight))
            .validate()
            .unwrap();
    }

    /// The models served across callers, exactly, each at the shape it is
    /// served at: the K/V of four callers' whole contexts fits an H100 beside
    /// its weights. A model added to the list is one line more here, its
    /// layers and K/V width from its published config.json.
    #[test]
    fn the_models_served_across_callers_are_these_and_each_has_room() {
        // Model, layers, K/V width, lanes, positions.
        let served = [("qwen3:32b", 64, 8 * 128, 4, 8192)];
        let listed = |m: &AcrossCallersModel| (m.name, m.lanes, m.max_ctx, m.chunk);
        let listed: Vec<_> = ACROSS_CALLERS_MODELS.iter().map(listed).collect();
        assert_eq!(listed, served.map(|m| (m.0, m.3, m.4, 512)));
        // Whole microseconds, each at least the longest of the runs of
        // 2026-12-26 on an H100, the engine alone and the whole server.
        let turns: Vec<_> = ACROSS_CALLERS_MODELS.iter().map(|m| m.turn).collect();
        let time = crate::session_batch::TurnTime {
            read: 59_200,
            read_per_1000: 5_932,
            write: 28_100,
            write_per_1000: 371,
            page: 100,
        };
        assert_eq!(turns, [time]);
        let catalog = crate::registry::Catalog::embedded();
        for (model, layers, width, lanes, max_ctx) in served {
            let weights: u64 = catalog
                .get(model)
                .unwrap()
                .files
                .iter()
                .map(|f| f.size)
                .sum();
            let page_bytes = layers * 2 * crate::session_batch::PAGE as u64 * width * 2;
            // The card's nominal 80 GB, less 2 GB for x0ne Core's margin
            // (768 MiB) and the buffers of a step.
            let pages = (80_000_000_000 - 2_000_000_000 - weights) / page_bytes;
            let least = crate::session_batch::pages_across(lanes as usize, max_ctx as usize) as u64;
            assert!(pages >= least, "{model}: {pages} pages, {least} needed");
        }
        assert_eq!(crate::session_batch::pages_across(4, 8192), 256);
        assert_eq!(crate::session_batch::pages_across(32, 16384), 1408);
    }

    /// SECURITY: the scope `across_callers` takes a listed model, from public
    /// weights, on 4 lanes at least; every other model of the catalog, sealed
    /// weights and the blind batch's fields are refused.
    #[test]
    fn the_across_callers_scope_takes_the_listed_models_alone() {
        let injected = InjectedModels::of(InjectedModels::ONE);
        let shape = SessionBatch {
            lanes: 4,
            max_ctx: 8192,
            chunk: 512,
            pages: 0,
        };
        let of = |model: &str, s: SessionBatch| {
            let mut config = sample().with_batch(ScopedBatch::AcrossCallers(s));
            config.model = model.into();
            config
        };
        let ours = of("qwen3:32b", shape);
        ours.validate().unwrap();
        assert!(ours.batches_by_secret());
        assert_eq!(ours.v1_batch_client(), None);
        let text = String::from_utf8(ours.to_loaded().unwrap().bytes).unwrap();
        let named =
            r#""batch":{"scope":"across_callers","lanes":4,"max_ctx":8192,"chunk":512,"pages":0}}"#;
        assert!(text.ends_with(named), "{text}");
        assert_eq!(parse(text.as_bytes()).unwrap().config, ours);
        let mut refused = 0;
        for entry in &crate::registry::Catalog::embedded().models {
            if entry.name != "qwen3:32b" {
                let why = of(&entry.name, shape).validate().unwrap_err();
                assert!(why.contains("across_callers"), "{}: {why}", entry.name);
                refused += 1;
            }
        }
        assert!(refused >= 5, "{refused} models refused");
        // Within the shape its times hold for, and past each of its bounds.
        let within = SessionBatch {
            chunk: 256,
            max_ctx: 4096,
            ..shape
        };
        of("qwen3:32b", within).validate().unwrap();
        let wide = SessionBatch { lanes: 5, ..shape };
        let far = SessionBatch {
            max_ctx: 8192 + 128,
            ..shape
        };
        let long = SessionBatch {
            chunk: 1024,
            ..shape
        };
        for larger in [wide, far, long] {
            let why = of("qwen3:32b", larger).validate().unwrap_err();
            assert!(
                why.contains("on 4 lanes of 8192 positions and in chunks of 512"),
                "{why}"
            );
        }
        let few = SessionBatch { lanes: 3, ..shape };
        assert!(of("qwen3:32b", few)
            .validate()
            .unwrap_err()
            .contains("at least 4"));
        let sealed = of("qwen3:32b", shape).with_sealed(SealedWeights {
            sealed_sha256: "ab".repeat(32),
            digest_hex: "cd".repeat(32),
            source: None,
        });
        assert!(sealed.validate().unwrap_err().contains("sealed weights"));
        let blind = serde_json::to_string(&sample().with_batch(batch())).unwrap();
        let blind = blind.replace(r#""scope":"client""#, r#""scope":"across_callers""#);
        assert!(blind.contains("across_callers") && parse(blind.as_bytes()).is_err());
        drop(injected);
        // The list of every other build: the same model, no other.
        for entry in &crate::registry::Catalog::embedded().models {
            let taken = of(&entry.name, shape).validate().is_ok();
            assert_eq!(taken, entry.name == "qwen3:32b", "{}", entry.name);
        }
        assert_eq!(across_callers_models(), ACROSS_CALLERS_MODELS);
    }

    /// SECURITY (invariant 7): the scope `sealed_caller` names
    /// x0ne Core's session batch and its shape, every field of it: it travels
    /// last, after the scope, and is read back as sent. Its fields and the
    /// blind batch's never mix under one scope, half a shape or a field it
    /// does not know is no config, the scope given twice is no config, and
    /// no other spelling of it parses. A failure is a session batch the TD
    /// reads with a default, a blind batch's field taken under the session's
    /// scope (or the other way round), or a scope a quote could bind that
    /// the TD reads otherwise.
    #[test]
    fn the_sealed_caller_scope_names_the_session_batch_whole() {
        let l = sample()
            .with_batch(ScopedBatch::SealedCaller(session()))
            .to_loaded()
            .unwrap();
        let text = String::from_utf8(l.bytes.clone()).unwrap();
        assert!(
            text.ends_with(
                r#""max_completion_tokens":4096,"batch":{"scope":"sealed_caller","lanes":32,"max_ctx":16384,"chunk":512,"pages":0}}"#
            ),
            "{text}"
        );
        let back = parse(&l.bytes).unwrap().config.batch;
        assert_eq!(back, Some(ScopedBatch::SealedCaller(session())));
        assert_eq!(back.map(|b| b.scope()), Some(BatchScope::SealedCaller));
        assert_eq!(batch().scope(), BatchScope::Client);
        for field in ["lanes", "max_ctx", "chunk", "pages"] {
            let at = text.find(&format!(r#""{field}":"#)).unwrap();
            let end = at + text[at..].find([',', '}']).unwrap();
            let cut = if text.as_bytes()[end] == b',' {
                format!("{}{}", &text[..at], &text[end + 1..])
            } else {
                format!("{}{}", &text[..at - 1], &text[end..])
            };
            let e = parse(cut.as_bytes()).unwrap_err();
            assert!(
                e.contains(&format!("missing field `{field}`")),
                "{cut}: {e}"
            );
        }
        // A field of the blind batch under the session's scope, and the
        // session's under the client's: neither is a config.
        let more = text.replace(r#""lanes":32,"#, r#""lanes":32,"slots":32,"#);
        assert!(parse(more.as_bytes())
            .unwrap_err()
            .contains("unknown field"));
        let blind_text =
            String::from_utf8(sample().with_batch(batch()).to_loaded().unwrap().bytes).unwrap();
        let swapped = text.replace(r#""scope":"sealed_caller""#, r#""scope":"client""#);
        assert!(parse(swapped.as_bytes()).is_err(), "{swapped}");
        let swapped = blind_text.replace(r#""scope":"client""#, r#""scope":"sealed_caller""#);
        assert!(parse(swapped.as_bytes()).is_err(), "{swapped}");
        let twice = text.replace(
            r#""scope":"sealed_caller","#,
            r#""scope":"sealed_caller","scope":"sealed_caller","#,
        );
        assert!(parse(twice.as_bytes()).is_err(), "{twice}");
        for scope in [
            "sealed",
            "sealed-caller",
            "Sealed_caller",
            "sealedCaller",
            "sealed_callers",
            "caller",
            "session",
        ] {
            let other = text.replace(
                r#""scope":"sealed_caller""#,
                &format!(r#""scope":"{scope}""#),
            );
            let e = parse(other.as_bytes()).unwrap_err();
            assert!(e.contains("unknown variant"), "{scope}: {e}");
        }
        assert_ne!(
            l.sha256,
            sample().with_batch(batch()).to_loaded().unwrap().sha256
        );
    }

    /// Each bound of the session batch, one past it: refused, the field
    /// named; at each bound, taken; `pages` takes any count (0: every page
    /// the device holds). The bounds are those of x0ne Core's session engine
    /// (`session_batch::SessionShape::check`), held to it here over a grid
    /// of values: the config takes a shape exactly when the engine does. A
    /// failure is a shape the session engine refuses that the config let
    /// through, the other way round, or a refusal that does not name its
    /// field.
    #[test]
    fn every_invalid_session_batch_field_is_named_and_the_engine_agrees() {
        let cases: Vec<(&str, Box<dyn Fn(&mut SessionBatch)>)> = vec![
            ("batch.lanes", Box::new(|s| s.lanes = 0)),
            ("batch.lanes", Box::new(|s| s.lanes = 33)),
            ("batch.max_ctx", Box::new(|s| s.max_ctx = 0)),
            ("batch.max_ctx", Box::new(|s| s.max_ctx = 127)),
            ("batch.max_ctx", Box::new(|s| s.max_ctx = 16_383)),
            ("batch.chunk", Box::new(|s| s.chunk = 0)),
            ("batch.chunk", Box::new(|s| s.chunk = 32)),
            ("batch.chunk", Box::new(|s| s.chunk = 192)),
            ("batch.chunk", Box::new(|s| s.chunk = 8192)),
        ];
        for (field, mutate) in cases {
            let mut s = session();
            mutate(&mut s);
            let err = sample()
                .with_batch(ScopedBatch::SealedCaller(s))
                .validate()
                .expect_err(field);
            assert!(err.starts_with(field), "{field}: {err}");
        }
        for s in [
            SessionBatch {
                lanes: 1,
                max_ctx: 128,
                chunk: 64,
                pages: 1,
            },
            SessionBatch {
                lanes: 32,
                max_ctx: 128,
                chunk: 4096,
                pages: u32::MAX,
            },
        ] {
            sample()
                .with_batch(ScopedBatch::SealedCaller(s))
                .validate()
                .unwrap_or_else(|e| panic!("{s:?}: {e}"));
        }
        let mut seen = [0usize; 2];
        for lanes in [0, 1, 2, 31, 32, 33, 64] {
            for max_ctx in [0, 64, 127, 128, 129, 256, 4096, 16_383, 16_384, 16_385] {
                for chunk in [
                    0, 1, 32, 63, 64, 96, 128, 192, 256, 512, 4096, 4097, 6144, 8192,
                ] {
                    for pages in [0, 7] {
                        let s = SessionBatch {
                            lanes,
                            max_ctx,
                            chunk,
                            pages,
                        };
                        let shape = crate::session_batch::SessionShape {
                            lanes: lanes as usize,
                            max_ctx: max_ctx as usize,
                            pages: pages as usize,
                            chunk: chunk as usize,
                        };
                        let config = sample().with_batch(ScopedBatch::SealedCaller(s)).validate();
                        let engine = shape.check();
                        assert_eq!(
                            config.is_ok(),
                            engine.is_ok(),
                            "{s:?}: config {config:?}, engine {engine:?}"
                        );
                        seen[usize::from(config.is_ok())] += 1;
                    }
                }
            }
        }
        assert!(seen[0] > 0 && seen[1] > 0, "{seen:?}");
    }

    /// SECURITY: the hash is over the bytes as sent. A re-serialization
    /// that changed one byte would change the hash, and must.
    #[test]
    fn the_hash_follows_the_bytes_not_the_meaning() {
        let l = sample().to_loaded().unwrap();
        let spaced = String::from_utf8(l.bytes.clone())
            .unwrap()
            .replace(',', ", ");
        let other = parse(spaced.as_bytes()).unwrap();
        assert_eq!(other.config, l.config, "same meaning");
        assert_ne!(other.sha256, l.sha256, "different bytes");
    }

    #[test]
    fn every_invalid_field_is_named() {
        let cases: Vec<(&str, Box<dyn Fn(&mut CloudConfig)>)> = vec![
            (
                "schema",
                Box::new(|c| c.schema = "x0ne-engine/cloud-config/v0".into()),
            ),
            ("model", Box::new(|c| c.model = "nope:1b".into())),
            (
                "client_spki_sha256",
                Box::new(|c| c.client_spki_sha256.truncate(10)),
            ),
            (
                "client_nonce",
                Box::new(|c| c.client_nonce = c.client_nonce.to_uppercase()),
            ),
            ("expires_at_unix", Box::new(|c| c.expires_at_unix = 0)),
            ("attest", Box::new(|c| c.attest = "gpu".into())),
            ("listen_port", Box::new(|c| c.listen_port = 0)),
            (
                "max_completion_tokens",
                Box::new(|c| c.max_completion_tokens = 0),
            ),
        ];
        for (field, mutate) in cases {
            let mut c = sample();
            mutate(&mut c);
            let err = c.validate().expect_err(field);
            assert!(err.contains(field), "{field}: {err}");
        }
        let extra = br#"{"schema":"x0ne-engine/cloud-config/v1","model":"qwen3:0.6b","client_spki_sha256":"00","client_nonce":"00","expires_at_unix":1,"attest":"cpu","listen_port":443,"max_completion_tokens":1,"debug":true}"#;
        assert!(parse(extra).unwrap_err().contains("unknown field"));
    }

    fn sealed() -> SealedWeights {
        SealedWeights {
            sealed_sha256: "33".repeat(32),
            digest_hex: "44".repeat(32),
            source: None,
        }
    }

    fn sourced(url: &str, size: u64) -> SealedWeights {
        SealedWeights {
            source: Some(SealedSource {
                url: url.into(),
                size,
            }),
            ..sealed()
        }
    }

    /// A sealed source travels with the config (so it is in the quote), as
    /// an https URL, or plain http towards the loopback only; its size is
    /// bounded like a weight file. A config without one is unchanged.
    #[test]
    fn a_sealed_source_is_carried_and_judged() {
        let l = sample()
            .with_sealed(sourced("https://w.example/m/model.sealed", 5))
            .to_loaded()
            .unwrap();
        let text = String::from_utf8(l.bytes.clone()).unwrap();
        assert!(
            text.ends_with(r#","source":{"url":"https://w.example/m/model.sealed","size":5}}}"#),
            "{text}"
        );
        assert_eq!(
            parse(&l.bytes).unwrap().config.sealed.unwrap().source,
            Some(SealedSource {
                url: "https://w.example/m/model.sealed".into(),
                size: 5
            })
        );
        assert!(sample()
            .with_sealed(sourced("http://127.0.0.1:1/model.sealed", 5))
            .validate()
            .is_ok());
        for (url, size, why) in [
            ("http://w.example/model.sealed", 5, "https"),
            ("http://127.0.0.1:1@w.example/model.sealed", 5, "userinfo"),
            ("https://u:p@w.example/model.sealed", 5, "userinfo"),
            ("https://169.254.169.254/model.sealed", 5, "link-local"),
            (
                "https://metadata.google.internal/model.sealed",
                5,
                "metadata",
            ),
            ("https://172.16.0.1/model.sealed", 5, "RFC 1918"),
            ("ftp://w.example/model.sealed", 5, "https"),
            ("not a url", 5, "https"),
            ("https://w.example/model.sealed", 0, "size"),
            (
                "https://w.example/model.sealed",
                crate::fsread::WEIGHTS_CAP + 1,
                "size",
            ),
        ] {
            let err = sample()
                .with_sealed(sourced(url, size))
                .validate()
                .expect_err(url);
            assert!(err.contains("sealed.source"), "{url}: {err}");
            assert!(err.contains(why), "{url}: {err}");
            assert!(!err.contains("u:p@"), "{url}: {err}");
        }
        let text = String::from_utf8(
            sample()
                .with_sealed(sourced("https://w.example/model.sealed", 5))
                .to_loaded()
                .unwrap()
                .bytes,
        )
        .unwrap()
        .replace(r#""size":5"#, r#""size":5,"token":"x""#);
        assert!(parse(text.as_bytes())
            .unwrap_err()
            .contains("unknown field"));
    }

    /// A config without sealed weights is byte for byte what it was before
    /// the field existed: every running session's hash stays the same.
    #[test]
    fn a_public_config_has_no_sealed_field_at_all() {
        let l = sample().to_loaded().unwrap();
        assert!(!String::from_utf8(l.bytes).unwrap().contains("sealed"));
    }

    /// A sealed config names the sealed file and the digest the TD must
    /// serve; both are hashed into the quote with the rest.
    #[test]
    fn a_sealed_config_round_trips_and_is_bound() {
        let public = sample().to_loaded().unwrap();
        let l = sample().with_sealed(sealed()).to_loaded().unwrap();
        let text = String::from_utf8(l.bytes.clone()).unwrap();
        assert!(text.ends_with(&format!(
            r#""max_completion_tokens":4096,"sealed":{{"sealed_sha256":"{}","digest_hex":"{}"}}}}"#,
            "33".repeat(32),
            "44".repeat(32)
        )));
        assert_ne!(l.sha256, public.sha256);
        assert_eq!(parse(&l.bytes).unwrap().config.sealed, Some(sealed()));
        assert!(l.config.is_sealed() && !public.config.is_sealed());
    }

    #[test]
    fn a_sealed_fields_bad_hex_or_unknown_field_is_named() {
        let mut c = sample().with_sealed(sealed());
        c.sealed.as_mut().unwrap().sealed_sha256.truncate(10);
        assert!(c.validate().unwrap_err().contains("sealed_sha256"));
        let mut c = sample().with_sealed(sealed());
        c.sealed.as_mut().unwrap().digest_hex = "ab".repeat(32).to_uppercase();
        assert!(c.validate().unwrap_err().contains("digest_hex"));
        let text = String::from_utf8(sample().with_sealed(sealed()).to_loaded().unwrap().bytes)
            .unwrap()
            .replace(r#""digest_hex""#, r#""key":"00","digest_hex""#);
        assert!(parse(text.as_bytes())
            .unwrap_err()
            .contains("unknown field"));
    }

    #[test]
    fn a_file_is_read_verbatim_and_capped() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("config.json");
        let l = sample().to_loaded().unwrap();
        std::fs::write(&p, &l.bytes).unwrap();
        assert_eq!(load(&p).unwrap().sha256, l.sha256);
        std::fs::write(&p, vec![b' '; MAX_BYTES as usize + 1]).unwrap();
        assert!(load(&p).is_err());
    }
    /// The cadence of caller-sealed streams travels in the config when the
    /// relay sets one, so the quote binds it, and is judged; absent, the
    /// bytes are those of a config written before it existed.
    #[test]
    fn an_e2e_stream_cadence_is_carried_and_judged() {
        let plain = sample().to_loaded().unwrap();
        assert!(!String::from_utf8_lossy(&plain.bytes).contains("e2e_stream"));
        let mut c = sample();
        c.e2e_stream = Some(E2eStream {
            chunk_bytes: 512,
            tick_ms: 50,
        });
        let l = c.to_loaded().unwrap();
        let text = String::from_utf8(l.bytes.clone()).unwrap();
        assert!(
            text.ends_with(r#""e2e_stream":{"chunk_bytes":512,"tick_ms":50}}"#),
            "{text}"
        );
        assert_eq!(parse(&l.bytes).unwrap().config, c);
        assert_ne!(l.sha256, plain.sha256);
        for (chunk_bytes, tick_ms) in [(127, 100), (4097, 100), (256, 19), (256, 1001), (0, 0)] {
            c.e2e_stream = Some(E2eStream {
                chunk_bytes,
                tick_ms,
            });
            assert!(c.validate().is_err(), "{chunk_bytes} {tick_ms}");
        }
        c.e2e_stream = Some(E2eStream::DEFAULT);
        assert!(c.validate().is_ok());
    }
}
