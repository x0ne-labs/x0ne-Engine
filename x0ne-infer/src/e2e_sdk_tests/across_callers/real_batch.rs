//! Four callers of four secrets at once, through the SDK, over the real step
//! thread of the session batch: each has the answer it gets alone.

use super::*;

const LANES: usize = 8;

/// A TD whose model is the session batch over a stand-in of the engine.
struct Served {
    td: Td,
    chat: Arc<ServerState>,
    digest: String,
    config: Loaded,
}

impl Served {
    /// `client`'s `n`th question: its text and what its receipt signs of the
    /// isolation, both checked by the SDK.
    async fn ask(&self, client: &Client, caller: u8, n: u8, stream: bool) -> (String, Value) {
        let words = format!("t{caller} t{} t3", caller + n);
        let body = json!({ "messages": [{ "role": "user", "content": words }],
            "max_tokens": 40, "stream": stream });
        let body = serde_json::to_vec(&body).unwrap();
        let once = caller * 8 + n;
        let (seed, nonce) = ([once; 32], [once; ohttp::RESPONSE_NONCE_LEN]);
        let (e2e, chat, digest) = (&self.td.e2e, self.chat.clone(), &self.digest);
        let asked = tokio::time::Instant::now();
        let (text, checked) = if stream {
            let (sealed, mut pending) = client.seal_chat_stream(&body, &seed, now()).unwrap();
            let terms = crate::e2e_gateway::StreamTerms {
                cadence: crate::e2e_stream::cadence_of(&self.config.config),
                ends: now() + 3600,
            };
            let carried = crate::e2e_gateway::answer_stream(
                e2e,
                chat,
                None,
                &sealed,
                digest,
                nonce,
                now(),
                asked,
                terms,
                None,
            )
            .await;
            pending.push(&bytes_of(carried).await).expect("as sealed");
            let (answer, checked) = pending.finish(digest, now()).expect("the stream checks");
            (answer.text, checked)
        } else {
            let (sealed, pending) = client.seal_chat(&body, &seed, now()).unwrap();
            let carried = crate::e2e_gateway::answer(
                e2e,
                chat,
                None,
                &sealed,
                digest,
                nonce,
                now(),
                asked,
                None,
            )
            .await;
            let (answer, checked) = pending
                .open_verified(&bytes_of(carried).await, digest, now())
                .expect("the answer checks");
            let said: Value = serde_json::from_slice(&answer.body).unwrap();
            let text = &said["choices"][0]["message"]["content"];
            (text.as_str().expect("a text").to_owned(), checked)
        };
        let signed = checked.expect("an answer carries a receipt").signed;
        (text, signed["isolation"].clone())
    }
}

async fn bytes_of(carried: Response) -> Bytes {
    assert_eq!(carried.status(), 200);
    axum::body::to_bytes(carried.into_body(), 8 << 20)
        .await
        .unwrap()
}

/// SECURITY: whole and streamed, sealed by four SDK clients of a policy that
/// takes the scope. A failure is a text that changes beside other callers, a
/// receipt that does not sign the batch, or callers never in one step.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn four_callers_at_once_have_the_answers_they_get_alone() {
    let mut runs = Vec::new();
    for together in [false, true] {
        let config = config_on(LANES as u32, ScopedBatch::AcrossCallers);
        let bound = SessionIdentity::generate([7; 32], [9; 32]);
        let digest = "ab".repeat(32);
        let (model, widest) = crate::session_batch::tests::across_stand_in(LANES, digest);
        let (mut chat, digest) = chat_server_with(bound.clone(), Some(Box::new(model)));
        let state = Arc::get_mut(&mut chat).expect("one owner");
        state.lease = server::tests::live_lease().with_lanes(LANES);
        let e2e = gateway([5; 32], &bound, &config)
            .batching_by_secret()
            .expect("a boot key");
        let intel = Arc::new(FakeIntel::new());
        let policy = policy(&intel).accepting_across_callers();
        let col = collateral(&intel, &[]);
        let td = Td {
            intel,
            e2e,
            lie: Lie::None,
        };
        let nonce = [0x6f; 32];
        let doc = td.key_document(&nonce);
        let key = attest::verify_key(&doc, &col, &policy, &nonce, now()).expect("accepted by name");
        let served = Arc::new(Served {
            td,
            chat,
            digest,
            config,
        });
        let mut said = Vec::new();
        let mut at_once = Vec::new();
        for caller in 1..=4u8 {
            let client = Client::with_batch_secret(key.clone(), secret(caller));
            let served = served.clone();
            let asks = async move {
                let mut said = Vec::new();
                for (n, stream) in [(0, false), (1, true), (2, false), (3, true)] {
                    said.push(served.ask(&client, caller, n, stream).await);
                }
                said
            };
            if together {
                at_once.push(tokio::spawn(asks));
            } else {
                said.push(asks.await);
            }
        }
        for asks in at_once {
            said.push(asks.await.unwrap());
        }
        assert_eq!(widest() > 1, together, "{} at most in a step", widest());
        runs.push(said);
    }
    assert_eq!(runs[0], runs[1]);
    for (text, isolation) in runs[1].iter().flatten() {
        assert!(!text.is_empty());
        assert_eq!(isolation["requests_batched_across_clients"], json!(true));
        assert_eq!(isolation["requests_batched_within_client"], json!(true));
    }
}
