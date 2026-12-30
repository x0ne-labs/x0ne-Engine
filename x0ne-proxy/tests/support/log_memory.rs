use crate::wire::hold;
use std::fs;
use std::os::unix::process::ExitStatusExt as _;
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::process::{Child, ChildStderr, Command};
use tokio::time::timeout;

const LIMIT: Duration = Duration::from_secs(20);
const POINTS: [&str; 8] = [
    "files", "waiting", hold::READING, hold::MADE, hold::RENAMING, "renamed", "bind", "bound",
];

pub(super) fn pins(dir: &Path, size: u8, end: Option<u64>) {
    let now = crate::time::now_unix();
    let json = reference();
    let (signature, _) = crate::release::sign_under_test_keys(&json, now);
    fs::write(dir.join("key"), "x0ne-sk-k1.secret").unwrap();
    chmod(&dir.join("key"), 0o600);
    fs::write(dir.join("reference"), json).unwrap();
    fs::write(dir.join("signature"), signature).unwrap();
    let log = tree(size);
    let at = end.map_or(now, |t| t - HOLDS);
    fs::write(dir.join("proof"), log.proof(0, at)).unwrap();
    let old = if size == 6 { 5 } else { 4 };
    fs::write(dir.join("body"), log.consistency(old, now)).unwrap();
    let model = |name, proof| format!(
        "[models.{name}]\ndigest_hex = '{}'\nreference_file = 'reference'\n\
         signature_file = 'signature'\ntlog_proof_file = '{proof}'\nconsistency_file = 'body'\n\
         machine_type = 'a3-highgpu-1g'\ndev_root_file = 'reference'\ndev_gce_root_file = 'reference'\n",
        "ab".repeat(32)
    );
    let mut text = model("m", "proof");
    if end.is_some() {
        fs::write(dir.join("second"), log.proof(0, now - HOLDS + 3600)).unwrap();
        text.push_str(&model("n", "second"));
    }
    fs::write(dir.join("pins"), text).unwrap();
}

// The child runs the same start and listener with the file holds of the library tests.
async fn serve(point: &str) {
    let dir = Path::new(".");
    let at = Path::new("pins");
    let gateway = std::env::var("X0NE_TEST_GATEWAY").unwrap();
    let wait = POINTS.into_iter().find(|&p| p == point).map(|p| {
        let file = match p {
            "files" | "bind" | "bound" => at.to_path_buf(),
            "waiting" => dir.join("log-memory.lock"),
            _ => memory_file(dir, "m"),
        };
        hold::arm(&file, p)
    });
    let _input = tokio::task::spawn_blocking(move || {
        let mut go = wait.map(|(reached, go)| {
            reached.recv_timeout(LIMIT).unwrap();
            eprintln!("held {}", std::process::id());
            go
        });
        for line in std::io::stdin().lines() {
            match line.unwrap().as_str() {
                "go" => go.take().unwrap().send(()).unwrap(),
                kind @ ("TERM" | "INT") => {
                    let status = std::process::Command::new("sh")
                        .args(["-c", &format!("kill -{kind} {}", std::process::id())])
                        .status().unwrap();
                    assert!(status.success());
                }
                _ => panic!("unknown command"),
            }
        }
    });
    let result = run(Cli {
        gateway: &gateway, key_file: Path::new("key"), pins_file: at,
        listen: "127.0.0.1:0", local_token_file: None, log_memory_dir: Some(dir),
        key_max_age_secs: Some("0"), retry_guard: true, tcb: x0ne_sdk::TcbMode::Transparent,
        chat: false,
    }).await;
    if let Err(why) = result {
        eprintln!("{why}");
        std::process::exit(1);
    }
    std::process::exit(0);
}

struct Start(Child, tokio::io::Lines<BufReader<ChildStderr>>);

impl Start {
    fn new(dir: &Path, gateway: &str, point: &str, init: bool) -> Self {
        let exe = std::env::current_exe().unwrap();
        let mut cmd = if init {
            let mut cmd = Command::new("unshare");
            cmd.args(["--user", "--map-current-user", "--pid", "--fork", "--kill-child"]).arg(exe);
            cmd
        } else {
            Command::new(exe)
        };
        let mut child = cmd.current_dir(dir)
            .args(["--exact", "proxy::tests::fresher_proof::process::killed_at_each_step", "--nocapture"])
            .env("X0NE_TEST_POINT", point).env("X0NE_TEST_GATEWAY", gateway)
            // Its libtest lines are not this run's: ci/host-clock-ran.py reads every line.
            .stdout(std::process::Stdio::null())
            .stdin(std::process::Stdio::piped()).stderr(std::process::Stdio::piped())
            .kill_on_drop(true).spawn().unwrap();
        let lines = BufReader::new(child.stderr.take().unwrap()).lines();
        Self(child, lines)
    }

    async fn until(&mut self, word: &str) -> String {
        timeout(LIMIT, async {
            let mut said = String::new();
            while let Some(line) = self.1.next_line().await.unwrap() {
                if line.contains(word) {
                    return line;
                }
                assert!(!line.contains("READY"), "{line}");
                said.push_str(&line);
            }
            panic!("expected {word}: {said}");
        }).await.unwrap()
    }

    async fn send(&mut self, cmd: &str) {
        self.0.stdin.as_mut().unwrap().write_all(cmd.as_bytes()).await.unwrap();
    }

    async fn refused(mut self, code: Option<i32>) -> String {
        let _input = self.0.stdin.take();
        let mut said = String::new();
        while let Some(line) = timeout(LIMIT, self.1.next_line()).await.unwrap().unwrap() {
            assert!(!line.contains("READY"), "{line}");
            said.push_str(&line);
        }
        let status = timeout(LIMIT, self.0.wait()).await.unwrap().unwrap();
        assert_eq!(status.code(), code, "{said}");
        if code.is_none() {
            assert_eq!(status.signal(), Some(9));
        }
        said
    }
}

fn held_lock(dir: &Path, point: &str) -> Option<fs::File> {
    (point == "waiting").then(|| {
        let file = fs::File::create(dir.join("log-memory.lock")).unwrap();
        chmod(&dir.join("log-memory.lock"), 0o600);
        file.try_lock().unwrap();
        file
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn killed_at_each_step() {
    if let Ok(point) = std::env::var("X0NE_TEST_POINT") {
        serve(&point).await;
        return;
    }
    let g = ProofGateway::answering(404, "").await;
    for point in POINTS {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let file = at_five(dir);
        pins(dir, 6, None);
        let old = fs::read(&file).unwrap();
        let new = fs::read_to_string(dir.join("proof")).unwrap();
        let new = new.split_once("\n\n").unwrap().1.as_bytes();
        let lock = held_lock(dir, point);
        let mut child = Start::new(dir, &g.url, point, false);
        child.until("held ").await;
        if !matches!(point, "files" | "waiting") {
            let check = fs::File::open(dir.join("log-memory.lock")).unwrap();
            if matches!(point, "bind" | "bound") {
                check.try_lock().unwrap();
            } else {
                assert!(matches!(check.try_lock(), Err(fs::TryLockError::WouldBlock)));
            }
        }
        child.0.start_kill().unwrap();
        child.refused(None).await;
        drop(lock);
        let after = fs::read(&file).unwrap();
        let renamed = matches!(point, "renamed" | "bind" | "bound");
        assert_eq!(after, if renamed { new } else { &old }, "{point}");
        let mut next = Start::new(dir, &g.url, "", false);
        next.until("READY").await;
        next.0.kill().await.unwrap();
        assert_eq!(fs::read(&file).unwrap(), new);
        pins(dir, 5, None);
        let behind = Start::new(dir, &g.url, "", false).refused(Some(1)).await;
        assert!(behind.contains("log-rollback"), "{point}: {behind}");
        assert_eq!(fs::read(&file).unwrap(), new);
    }
}

#[tokio::test]
async fn a_signal_before_ready() {
    for (init, kind) in [(false, "TERM"), (true, "TERM"), (false, "INT"), (true, "INT")] {
        for point in ["files", "waiting", "gateway", hold::RENAMING] {
            let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", l.local_addr().unwrap());
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path();
            let file = at_five(dir);
            let before = fs::read(&file).unwrap();
            let _lock = held_lock(dir, point);
            pins(dir, 6, (point == "gateway").then(|| crate::time::now_unix() + 3600));
            let mut child = Start::new(dir, &url, point, init);
            let _silent = if point == "gateway" {
                Some(timeout(LIMIT, l.accept()).await.unwrap().unwrap())
            } else {
                let held = child.until("held ").await;
                assert_eq!(held == "held 1", init);
                None
            };
            child.send(&format!("{kind}\n")).await;
            timeout(Duration::from_secs(2), child.refused(Some(0))).await.unwrap();
            assert_eq!(fs::read(file).unwrap(), before);
        }
    }
}

#[tokio::test]
async fn one_instant() {
    for point in ["gateway", hold::RENAMING, "bound"] {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        at_five(dir);
        // Past the start's own steps, and short of PROOF_TIMEOUT, which would end the ask held.
        let end = crate::time::now_unix() + 7;
        pins(dir, 6, Some(end));
        let mut child = Start::new(dir, &url, point, false);
        let wait = || async {
            assert!(crate::time::now_unix() <= end);
            tokio::time::sleep(Duration::from_secs(end + 1 - crate::time::now_unix())).await;
        };
        for model in ["m", "n"] {
            let (mut socket, _) = timeout(LIMIT, l.accept()).await.unwrap().unwrap();
            let mut request = String::new();
            BufReader::new(&mut socket).read_line(&mut request).await.unwrap();
            assert!(request.contains(&format!("model={model}&")), "{request}");
            if point == "gateway" && model == "n" {
                wait().await;
            }
            socket.write_all(b"HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
                .await.unwrap();
        }
        if point != "gateway" {
            child.until("held ").await;
            wait().await;
            child.send("go\n").await;
        }
        let said = child.refused(Some(1)).await;
        assert!(said.contains("m: release") && said.contains("checkpoint stale"), "{said}");
    }
}
