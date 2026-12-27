//! A proxy that follows a document, before a node that runs what the test says.

use super::*;
use crate::proxy::{
    self, Evidence, KeyRefusal, KeySource, Opener, Proxy, RetryGuard, Reuse, TdKey,
};
use serde_json::{json, Value};
use std::collections::VecDeque;

const MACHINE: &str = "a3-highgpu-1g";

/// The node of every model: at each verification, the image it runs, by the number of the
/// document that names it, and its machine type. It checks nothing itself.
#[derive(Clone)]
struct Node {
    watch: Arc<Watch>,
    clock: Clock,
    /// What it runs at each verification; the last one stays.
    runs: Arc<Mutex<VecDeque<(u64, &'static str)>>>,
    /// The document published, and read, while the next verification runs.
    meanwhile: Arc<Mutex<Option<(Gateway, u64)>>>,
    /// The models whose key was asked for, by a question and ahead of any.
    asked: Arc<Mutex<Vec<String>>>,
    ahead: Arc<Mutex<Vec<String>>>,
    seals: Arc<Mutex<u32>>,
    /// The gateway is too busy for the next verification.
    busy: Arc<Mutex<bool>>,
}

struct Key {
    reference: String,
    machine: &'static str,
    at: u64,
    seals: Arc<Mutex<u32>>,
}

impl TdKey for Key {
    fn session_pubkey(&self) -> [u8; 32] {
        [1; 32]
    }

    fn verified(&self) -> Value {
        json!({ "by": "the test" })
    }

    fn evidence(&self) -> Evidence {
        let far = self.at + 1_000_000;
        Evidence {
            verified_at_unix: self.at,
            session_expires_at_unix: far,
            gpu_verdict_expires_at_unix: None,
            collateral_expires_at_unix: far,
            reuse_expires_at_unix: far,
            use_bounds_read: true,
            all_read: true,
        }
    }

    fn runs(&self) -> Option<(&str, &str)> {
        Some((&self.reference, self.machine))
    }

    fn seal(&self, _: &[u8], _: &[u8; 32], _: u64) -> Result<(Vec<u8>, Box<dyn Opener>), String> {
        *self.seals.lock().unwrap() += 1;
        Err("sealed as far as this test goes".into())
    }
}

impl Node {
    /// A node that runs `runs`, before a proxy that read `g`'s log.
    async fn of(g: &Gateway, clock: &Clock, runs: &[(u64, &'static str)]) -> Self {
        Self::before(watch(g, clock), clock, runs).await
    }

    /// The same, before a proxy that follows by `watch`.
    async fn before(watch: Arc<Watch>, clock: &Clock, runs: &[(u64, &'static str)]) -> Self {
        watch.look().await;
        Node {
            watch,
            clock: clock.clone(),
            runs: Arc::new(Mutex::new(runs.iter().copied().collect())),
            meanwhile: Arc::default(),
            asked: Arc::default(),
            ahead: Arc::default(),
            seals: Arc::default(),
            busy: Arc::default(),
        }
    }

    fn seals(&self) -> u32 {
        *self.seals.lock().unwrap()
    }

    fn asked(&self) -> usize {
        self.asked.lock().unwrap().len()
    }

    async fn gives(&self) -> Result<Box<dyn TdKey>, KeyRefusal> {
        if std::mem::take(&mut *self.busy.lock().unwrap()) {
            return Err(KeyRefusal::Busy);
        }
        let meanwhile = self.meanwhile.lock().unwrap().take();
        if let Some((g, serial)) = meanwhile {
            g.log(&logged(serial), 1);
            g.publishes(serial);
            self.watch.look().await;
        }
        let (image, machine) = {
            let mut runs = self.runs.lock().unwrap();
            let now = runs[0];
            if runs.len() > 1 {
                runs.pop_front();
            }
            now
        };
        use sha2::{Digest, Sha256};
        Ok(Box::new(Key {
            reference: crate::hex(&Sha256::digest(reference(image))),
            machine,
            at: self.clock.now().unix,
            seals: self.seals.clone(),
        }))
    }
}

impl KeySource for Node {
    fn key<'a>(&'a self, model: &'a str) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>> {
        self.asked.lock().unwrap().push(model.into());
        Box::pin(self.gives())
    }

    fn key_if_up<'a>(
        &'a self,
        model: &'a str,
    ) -> Option<Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>>> {
        Some(Box::pin(async move {
            self.ahead.lock().unwrap().push(model.into());
            self.gives().await
        }))
    }

    fn follows(&self) -> Option<&Arc<Watch>> {
        Some(&self.watch)
    }
}

/// A proxy before `node`, and its address.
async fn proxy_before(node: &Node) -> (Arc<Proxy>, String) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let bound = listener.local_addr().unwrap();
    let clock = node.clock.clone();
    let every = Duration::from_millis(1);
    let p = Arc::new(Proxy {
        gateway: "http://127.0.0.1:9".into(),
        api_key: "x0ne-sk-k1.secret".into(),
        pins: BTreeMap::new(),
        keys: Box::new(node.clone()),
        reuse: Reuse::with_clock(300, move || clock.now().unix).warm_keys(every, 500 * every),
        http: reqwest::Client::new(),
        local_token: None,
        bound,
        dev: false,
        retries: RetryGuard::new(true),
    });
    let app = proxy::router(p.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (p, format!("http://{bound}/v1"))
}

/// A question to `model`: the refusal's code and message. Every one is refused here, one that
/// was sealed too.
async fn ask(base: &str, model: &str) -> (String, String) {
    let question = json!({ "model": model, "messages": [{ "role": "user", "content": "q" }] });
    let http = reqwest::Client::new();
    let r = http
        .post(format!("{base}/chat/completions"))
        .json(&question);
    let said: Value = r.send().await.unwrap().json().await.unwrap();
    let of = |k: &str| said["error"][k].as_str().unwrap().to_string();
    (of("code"), of("message"))
}

/// SECURITY: a key verified on an image is sealed to no more from the moment the document that
/// leaves that image out is read, though the key is still in the window it is reused in.
#[tokio::test]
async fn a_key_held_on_an_image_withdrawn_is_sealed_to_no_more() {
    let (g, clock) = (serving(1), Clock::default());
    let node = Node::of(&g, &clock, &[(1, MACHINE)]).await;
    let (_, base) = proxy_before(&node).await;
    for n in 1..=2 {
        ask(&base, "m").await;
        assert_eq!((node.seals(), node.asked()), (n, 1), "the key is held");
    }
    g.log(&logged(2), 1);
    g.publishes(2);
    node.watch.look().await;
    let (code, message) = ask(&base, "m").await;
    assert_eq!(code, "td_key_refused");
    assert!(message.contains("the question was not sent"), "{message}");
    assert_eq!((node.seals(), node.asked()), (2, 2), "asked once more");
    *node.runs.lock().unwrap() = [(2, MACHINE)].into();
    ask(&base, "m").await;
    assert_eq!((node.seals(), node.asked()), (3, 3));
}

/// A busy gateway is told as one: a 503 that says when to ask again, in no word against the node,
/// and the next question goes on.
#[tokio::test]
async fn a_busy_gateway_is_not_told_as_a_node_refused() {
    let (g, clock) = (serving(1), Clock::default());
    let node = Node::of(&g, &clock, &[(1, MACHINE)]).await;
    let (_, base) = proxy_before(&node).await;
    *node.busy.lock().unwrap() = true;
    let question = json!({ "model": "m", "messages": [{ "role": "user", "content": "q" }] });
    let http = reqwest::Client::new();
    let r = http
        .post(format!("{base}/chat/completions"))
        .json(&question);
    let r = r.send().await.unwrap();
    assert_eq!(r.status(), 503);
    assert_eq!(r.headers()["retry-after"], "1");
    let said: Value = r.json().await.unwrap();
    assert_eq!(said["error"]["code"], "gateway_busy");
    let message = said["error"]["message"].as_str().unwrap();
    assert!(message.contains("the question was not sent"), "{message}");
    assert_eq!(node.seals(), 0);
    ask(&base, "m").await;
    assert_eq!((node.seals(), node.asked()), (1, 2));
}

/// SECURITY: an image the document accepts on one machine type is not accepted on another, nor
/// is a key that does not say what it was verified on.
#[tokio::test]
async fn an_image_on_a_machine_the_document_does_not_give_it_is_refused() {
    let (g, clock) = (serving(1), Clock::default());
    let node = Node::of(&g, &clock, &[(1, "a3-ultragpu-8g")]).await;
    let (_, base) = proxy_before(&node).await;
    assert_eq!(ask(&base, "m").await.0, "td_key_refused");
    assert_eq!(node.seals(), 0);
}

/// SECURITY: the image of the key and the digest of the model come from one document, the one
/// accepted when the key is there: never the model of one with the image of another.
#[tokio::test]
async fn the_image_and_the_model_are_of_one_document() {
    let (g, clock) = (serving(1), Clock::default());
    let node = Node::of(&g, &clock, &[(1, MACHINE), (2, MACHINE)]).await;
    *node.meanwhile.lock().unwrap() = Some((g, 2));
    let (p, _) = proxy_before(&node).await;
    let (lease, digest) = p.key_and_digest("m").await.ok().unwrap();
    use sha2::{Digest, Sha256};
    let second = crate::hex(&Sha256::digest(reference(2)));
    assert_eq!(lease.key.runs(), Some((&*second, MACHINE)));
    assert_eq!(digest, weights(2));
    assert_eq!(node.asked(), 2, "the first key was of the image withdrawn");
}

/// SECURITY: a document held back stops the questions, no node is asked for a key, and the next
/// question a minute later has the log read again: they go on once the document is there.
#[tokio::test]
async fn a_document_held_back_stops_the_questions_until_it_comes() {
    let (g, clock) = (serving(1), Clock::default());
    g.log(&logged(2), 0);
    let node = Node::of(&g, &clock, &[(2, MACHINE)]).await;
    let (_, base) = proxy_before(&node).await;
    g.asked();
    for _ in 0..2 {
        let (code, message) = ask(&base, "m").await;
        assert_eq!(code, "pins_not_current");
        assert!(message.contains("the question was not sent"), "{message}");
    }
    assert_eq!((g.asked().len(), node.asked()), (0, 0));
    g.publishes(2);
    clock.set(60);
    ask(&base, "m").await;
    assert_eq!((node.seals(), node.asked()), (1, 1));
}

/// SECURITY: a silent gateway stops the questions at the end of what its last checkpoint gave,
/// a key held or not.
#[tokio::test]
async fn a_silent_gateway_stops_the_questions_in_time() {
    let (g, clock) = (serving(1), Clock::default());
    let node = Node::of(&g, &clock, &[(1, MACHINE)]).await;
    let (_, base) = proxy_before(&node).await;
    g.drops("checkpoint");
    clock.set(pins::MAX_AGE_S);
    ask(&base, "m").await;
    assert_eq!(node.seals(), 1);
    clock.set(pins::MAX_AGE_S + 1);
    assert_eq!(ask(&base, "m").await.0, "pins_not_current");
    assert_eq!(node.seals(), 1);
}

/// The models are those of the document, each with its digest there. One it does not name has
/// the log read again: a later document may.
#[tokio::test]
async fn the_models_are_those_of_the_document() {
    let (g, clock) = (serving(1), Clock::default());
    let node = Node::of(&g, &clock, &[(1, MACHINE), (2, MACHINE)]).await;
    let (_, base) = proxy_before(&node).await;
    let listed = || async {
        let r = reqwest::get(format!("{base}/models")).await.unwrap();
        let listed: Value = r.json().await.unwrap();
        let of = |m: &Value| {
            let digest = m["x0ne"]["pinned_digest_hex"].as_str().unwrap();
            (m["id"].as_str().unwrap().to_string(), digest.to_string())
        };
        let mut all: Vec<_> = listed["data"].as_array().unwrap().iter().map(of).collect();
        all.sort();
        all
    };
    let expected = |serial: u64| {
        let other = document(serial);
        let other: Value = serde_json::from_slice(&other).unwrap();
        let other = other["models"][1]["digest_hex"].as_str().unwrap().into();
        [
            ("m".into(), weights(serial)),
            (format!("only-{serial}"), other),
        ]
    };
    assert_eq!(listed().await, expected(1));
    let (code, message) = ask(&base, "only-2").await;
    assert_eq!(code, "model_not_pinned");
    assert!(message.ends_with("m, only-1"), "{message}");
    assert_eq!(node.asked(), 0);
    g.log(&logged(2), 60);
    g.publishes(2);
    clock.set(60);
    *node.runs.lock().unwrap() = [(2, MACHINE)].into();
    ask(&base, "only-2").await;
    assert_eq!(node.seals(), 1);
    assert_eq!(listed().await, expected(2));
    g.drops("checkpoint");
    clock.set(60 + pins::MAX_AGE_S + 1);
    assert_eq!(listed().await, []);
}

/// Keys are verified ahead of the questions for the models of the document, and for those a
/// later one adds.
#[tokio::test]
async fn the_models_a_later_document_adds_are_verified_ahead_too() {
    let (g, clock) = (serving(1), Clock::default());
    let node = Node::of(&g, &clock, &[(1, MACHINE)]).await;
    let (p, _) = proxy_before(&node).await;
    p.warm_keys();
    let ahead = || {
        let mut models = node.ahead.lock().unwrap().clone();
        models.sort();
        models
    };
    until("the models of the first", || ahead() == ["m", "only-1"]).await;
    g.log(&logged(2), 1);
    g.publishes(2);
    node.watch.look().await;
    let all = ["m", "only-1", "only-2"];
    until("the model the second adds", || ahead() == all).await;
    assert_eq!(node.asked(), 0);
}

/// SECURITY: a client that leaves while the later document is awaited changes nothing: no
/// question is sealed to the image that document leaves out, and one that comes meanwhile waits
/// for it, then goes on under it.
#[tokio::test]
async fn a_client_that_leaves_does_not_keep_an_image_withdrawn() {
    let (g, clock) = (serving(1), Clock::default());
    let slow = Slow::of(&g);
    let runs = [(1, MACHINE), (2, MACHINE)];
    let node = Node::before(slow.watch(&clock), &clock, &runs).await;
    let (p, base) = proxy_before(&node).await;
    ask(&base, "m").await;
    assert_eq!((node.seals(), node.asked()), (1, 1));
    g.log(&logged(2), 60);
    g.publishes(2);
    slow.holds(Some("service-pins/"));
    clock.set(60);
    let question = json!({ "model": "only-2", "messages": [{ "role": "user", "content": "q" }] });
    let http = reqwest::Client::builder().timeout(Duration::from_millis(300));
    let left = http
        .build()
        .unwrap()
        .post(format!("{base}/chat/completions"));
    assert!(left.json(&question).send().await.is_err());
    let asks = tokio::spawn(async move { ask(&base, "m").await });
    // Past the first look at the pins, when the log is read: it waits there too.
    let key = tokio::spawn(async move { p.key_and_digest("m").await.ok().unwrap().1 });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!asks.is_finished() && !key.is_finished());
    assert_eq!(
        node.seals(),
        1,
        "sealed to image 1, which the log read withdraws"
    );
    slow.holds(None);
    let (code, message) = asks.await.unwrap();
    assert_eq!(key.await.unwrap(), weights(2));
    assert_ne!(code, "pins_not_current", "{message}");
    assert_eq!((node.seals(), node.asked()), (2, 2), "{code}: {message}");
}
