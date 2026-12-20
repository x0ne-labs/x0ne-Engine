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
    /// scope `sealed_caller`; nothing in this tree passes
    /// that flag.
    #[must_use]
    pub fn with_batch(mut self, batch: ScopedBatch) -> Self {
        self.batch = Some(batch);
        self
    }

    /// SECURITY: whether the TD's sealed route keys each
    /// request by the batch secret its sealed body names
    /// (`crate::e2e_gateway::E2e::batching_by_secret`): under the scope
    /// `sealed_caller` alone.
    pub fn batches_by_secret(&self) -> bool {
        matches!(self.batch, Some(ScopedBatch::SealedCaller(_)))
    }

    /// SECURITY (invariant 4): the batch key of every `/v1`
    /// request (`crate::server::Serving::batch_client`): the one client the
    /// TD's mutual TLS accepts, except under the scope `sealed_caller`,
    /// where `/v1` carries no batch secret and the relay's key is every
    /// caller's behind a gateway: none, so each `/v1` request is a key of
    /// its own, never beside a sealed request or another `/v1` request.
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
