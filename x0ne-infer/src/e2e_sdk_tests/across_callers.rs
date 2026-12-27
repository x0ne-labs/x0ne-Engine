//! The scope `across_callers`, from a caller's side: a TD whose steps hold
//! different callers' requests is taken by a policy that says so and by no
//! other, and the config the quote binds and the receipt must say the same.

use super::*;
use crate::backend::{BatchKey, Isolation, LoadedModel};
use crate::cloud_config::{ScopedBatch, SessionBatch};

/// Callers at once, over the real step thread.
mod real_batch;

/// The config a relay writes for `scope`, on 4 lanes: its bytes as they are,
/// whatever models this build serves under it.
fn config_of(scope: fn(SessionBatch) -> ScopedBatch) -> Loaded {
    config_on(4, scope)
}

/// [`config_of`], on `lanes` lanes.
fn config_on(lanes: u32, scope: fn(SessionBatch) -> ScopedBatch) -> Loaded {
    let mut config = CloudConfig::new(MODEL, RELAY_SPKI, [0x43; 32], now() + 3600, "cpu", 443, 64);
    config.batch = Some(scope(SessionBatch {
        lanes,
        max_ctx: 4096,
        chunk: 512,
        pages: 0,
    }));
    let bytes = serde_json::to_vec(&config).unwrap();
    let sha256 = crate::cloud_config::sha256(&bytes);
    Loaded {
        bytes,
        config,
        sha256,
    }
}

/// A model that declares `0` of its steps and records the key of each
/// request it is handed.
struct Declares(Isolation, Arc<Mutex<Vec<BatchKey>>>);

impl LoadedModel for Declares {
    fn generate(
        &self,
        _prompt: &crate::prompt::Prompt,
        _max_tokens: usize,
    ) -> anyhow::Result<(String, (u32, u32))> {
        Ok(("rose over the river".into(), (3, 4)))
    }
    fn generate_turn_as(
        &self,
        key: BatchKey,
        prompt: &crate::prompt::Prompt,
        params: &crate::backend::GenerationParams,
        conversation: Option<&crate::conversation::Turn>,
        sink: &mut dyn crate::backend::TokenSink,
    ) -> anyhow::Result<crate::backend::Completion> {
        self.1.lock().unwrap().push(key);
        self.generate_turn(prompt, params, conversation, sink)
    }
    fn model_digest_hex(&self) -> String {
        "ab".repeat(32)
    }
    fn compute_device(&self) -> String {
        "cpu".into()
    }
    fn isolation(&self) -> Isolation {
        self.0
    }
}

/// A TD booted under `config` whose model signs `isolation`.
struct Shared {
    td: Td,
    chat: Arc<ServerState>,
    digest: String,
    config: Loaded,
    keys: Arc<Mutex<Vec<BatchKey>>>,
}

impl Shared {
    fn under(config: Loaded, isolation: Isolation) -> Self {
        let bound = SessionIdentity::generate([7; 32], [9; 32]);
        let keys = Arc::<Mutex<Vec<BatchKey>>>::default();
        let model = Box::new(Declares(isolation, keys.clone()));
        let (chat, digest) = chat_server_with(bound.clone(), Some(model));
        let e2e = gateway([5; 32], &bound, &config)
            .batching_by_secret()
            .expect("a boot key");
        let td = Td {
            intel: Arc::new(FakeIntel::new()),
            e2e,
            lie: Lie::None,
        };
        Self {
            td,
            chat,
            digest,
            config,
            keys,
        }
    }

    /// The key this TD proves, under a policy that accepts it.
    fn key(&self, nonce: [u8; 32]) -> attest::VerifiedKey {
        let p = policy(&self.td.intel).accepting_across_callers();
        let doc = self.td.key_document(&nonce);
        let col = collateral(&self.td.intel, &[]);
        attest::verify_key(&doc, &col, &p, &nonce, now()).expect("accepted by name")
    }

    /// `client`'s question asked whole, then streamed: what its SDK made of
    /// each receipt.
    async fn ask(&self, client: &Client, n: u8) -> [Result<Value, String>; 2] {
        let nonce = |b: u8| [b; ohttp::RESPONSE_NONCE_LEN];
        let asked = tokio::time::Instant::now();
        let (sealed, pending) = client.seal_chat(&question(), &[n; 32], now()).unwrap();
        let (e2e, chat) = (&self.td.e2e, self.chat.clone());
        let whole = crate::e2e_gateway::answer(
            e2e,
            chat,
            None,
            &sealed,
            &self.digest,
            nonce(n),
            now(),
            asked,
            None,
        )
        .await;
        assert_eq!(whole.status(), 200);
        let bytes = axum::body::to_bytes(whole.into_body(), 8 << 20)
            .await
            .unwrap();
        let whole = pending
            .open_verified(&bytes, &self.digest, now())
            .map(|(_, checked)| checked.expect("a 200 carries a receipt").signed)
            .map_err(|e| e.to_string());

        let mut body: Value = serde_json::from_slice(&question()).unwrap();
        body["stream"] = json!(true);
        let body = serde_json::to_vec(&body).unwrap();
        let (sealed, mut pending) = client.seal_chat_stream(&body, &[n + 1; 32], now()).unwrap();
        let terms = crate::e2e_gateway::StreamTerms {
            cadence: crate::e2e_stream::cadence_of(&self.config.config),
            ends: now() + 3600,
        };
        let chat = self.chat.clone();
        let streamed = crate::e2e_gateway::answer_stream(
            e2e,
            chat,
            None,
            &sealed,
            &self.digest,
            nonce(n + 1),
            now(),
            asked,
            terms,
            None,
        )
        .await;
        assert_eq!(streamed.status(), 200);
        let bytes = axum::body::to_bytes(streamed.into_body(), 8 << 20)
            .await
            .unwrap();
        pending.push(&bytes).expect("as the TD sealed it");
        let streamed = pending
            .finish(&self.digest, now())
            .map(|(_, checked)| checked.expect("a whole stream carries a receipt").signed)
            .map_err(|e| e.to_string());
        [whole, streamed]
    }
}

/// SECURITY: refused by default, by the scope's name; taken by the policy
/// that accepts it, natively and through the page's module.
#[test]
fn a_td_across_callers_is_taken_by_a_policy_that_says_so_alone() {
    let nonce = [0x6c; 32];
    let served = config_of(ScopedBatch::AcrossCallers);
    let (doc, col, p) = session_case(&served, nonce);
    let refused = attest::verify_key(&doc, &col, &p, &nonce, now()).unwrap_err();
    assert_eq!((refused.step, refused.code), ("session", 88), "{refused}");
    assert!(refused.reason.contains("`across_callers`"), "{refused}");
    let taking = p.accepting_across_callers();
    let key = attest::verify_key(&doc, &col, &taking, &nonce, now()).expect("accepted by name");
    assert!(key.batches_across_callers());
    let sealed = config_of(ScopedBatch::SealedCaller);
    let (doc, col, p) = session_case(&sealed, nonce);
    let p = p.accepting_across_callers();
    let key = attest::verify_key(&doc, &col, &p, &nonce, now()).expect("the scope of before");
    assert!(!key.batches_across_callers());

    let intel = Arc::new(FakeIntel::new());
    let identity = SessionIdentity::generate([7; 32], [9; 32]);
    let td = Td::under(intel.clone(), 5, &identity, Lie::None, &served);
    for (said, taken) in [(None, false), (Some(false), false), (Some(true), true)] {
        let mut pol = abi_policy(json!({
            "machine_type": MACHINE, "model_digest_hex": hex(&[0xab; 32]), "attest": "cpu",
            "root_der_b64": b64(&intel.root_der), "gce_root_der_b64": b64(&google_root()),
        }));
        if let Some(said) = said {
            pol["across_callers"] = json!(said);
        }
        let input = json!({ "document": td.key_document(&nonce),
            "collateral": collateral(&intel, &[]), "policy": pol,
            "client_nonce_hex": hex(&nonce), "now": now() });
        let input = serde_json::to_vec(&input).unwrap();
        let out = x0ne_sdk::abi::call(x0ne_sdk::abi::OP_VERIFY_KEY, &input);
        assert_eq!(out["ok"], json!(taken), "{said:?}: {out}");
        if !taken {
            assert_eq!(
                (&out["step"], &out["code"]),
                (&json!("session"), &json!(88))
            );
        }
    }
}

/// Two callers of two secrets, and each answer's receipt signs the batch the
/// config names, whole and streamed, though each was alone in its steps.
#[tokio::test(start_paused = true)]
async fn every_receipt_of_a_td_across_callers_signs_it() {
    let shared = Shared::under(
        config_of(ScopedBatch::AcrossCallers),
        Isolation::ACROSS_CLIENTS,
    );
    let key = shared.key([0x6d; 32]);
    for (b, n) in [(0x4d, 0x70), (0x4e, 0x74)] {
        let client = Client::with_batch_secret(key.clone(), secret(b));
        for signed in shared.ask(&client, n).await {
            let signed = signed.expect("the receipt checks");
            let isolation = &signed["isolation"];
            assert_eq!(isolation["requests_batched_across_clients"], json!(true));
            assert_eq!(isolation["requests_batched_within_client"], json!(true));
            assert_eq!(isolation["kv_cache_shared_between_requests"], json!(false));
        }
    }
    let keys = shared.keys.lock().unwrap();
    assert_eq!(keys.len(), 4);
    assert!(keys.iter().all(|k| matches!(k, BatchKey::Sealed(_))));
    assert!(keys[0] == keys[1] && keys[2] == keys[3] && keys[0] != keys[2]);
}

/// SECURITY: a config and a receipt that disagree are refused, both ways,
/// whole and streamed, even by a caller that accepts the scope. Under it, the
/// receipt signs both flags of the batch.
#[tokio::test(start_paused = true)]
async fn a_receipt_that_disagrees_with_the_config_is_refused() {
    let across: fn(SessionBatch) -> ScopedBatch = ScopedBatch::AcrossCallers;
    let across_alone = Isolation {
        requests_batched_within_client: false,
        ..Isolation::ACROSS_CLIENTS
    };
    for (scope, isolation) in [
        (across, across_alone),
        (across, Isolation::WITHIN_ONE_CLIENT),
        (across, Isolation::NONE_OF_IT),
        (ScopedBatch::SealedCaller, Isolation::ACROSS_CLIENTS),
    ] {
        let shared = Shared::under(config_of(scope), isolation);
        let client = Client::with_batch_secret(shared.key([0x6e; 32]), secret(0x4d));
        for refused in shared.ask(&client, 0x78).await {
            let why = refused.expect_err("they disagree");
            assert!(why.contains("across"), "{why}");
        }
    }
}
