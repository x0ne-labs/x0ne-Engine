//! `x0ne-infer egress`, the binary: it serves on the socket systemd passes
//! (`LISTEN_PID`, `LISTEN_FDS=1`, fd 3), and what it refuses before serving
//! has an exit code of its own.

use std::os::fd::{AsRawFd as _, RawFd};
use std::os::unix::process::CommandExt as _;
use std::process::{Command, Output, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_x0ne-infer");
/// Shaped like an NGC key (`nvapi-` and 64 characters); a canary.
const KEY: &str = "nvapi-CANARY0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKL_-xyz";

/// `x0ne-infer egress <args>` as systemd starts it: `LISTEN_PID` set to
/// `pid` (`$$`, its own, or another), `LISTEN_FDS=1`, and `fd` as fd 3.
fn as_systemd(pid: &str, fd: RawFd, args: &[&str]) -> Command {
    let mut cmd = Command::new("sh");
    cmd.arg("-c")
        .arg(format!(
            "LISTEN_PID={pid} LISTEN_FDS=1 exec \"$0\" egress \"$@\""
        ))
        .arg(BIN)
        .args(args);
    plain(&mut cmd);
    // SAFETY: between fork and exec, only async-signal-safe calls (dup2,
    // fcntl) on descriptors this process holds open.
    unsafe {
        cmd.pre_exec(move || {
            if fd == 3 {
                // Already fd 3: clear the close-on-exec flag std set on it.
                let flags = libc::fcntl(3, libc::F_GETFD);
                if flags == -1 || libc::fcntl(3, libc::F_SETFD, flags & !libc::FD_CLOEXEC) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
            } else if libc::dup2(fd, 3) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    cmd
}

/// No inherited `LISTEN_*` variable, nothing on stdin or stdout.
fn plain(cmd: &mut Command) -> &mut Command {
    // cargo sets LD_LIBRARY_PATH for tests; a release x0ne-infer refuses it (73).
    cmd.env_remove("LD_LIBRARY_PATH")
        .env_remove("LISTEN_PID")
        .env_remove("LISTEN_FDS")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
}

fn egress(args: &[&str]) -> Command {
    let mut cmd = Command::new(BIN);
    cmd.arg("egress").args(args);
    plain(&mut cmd);
    cmd
}

/// The exit code, and stderr.
fn ran(out: &Output) -> (i32, String) {
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// `cmd` run to its exit, killed if it still runs after 30 s: a process
/// that serves on what it should refuse would otherwise hold the test.
fn exit_of(cmd: &mut Command) -> (i32, String) {
    let mut child = cmd.spawn().unwrap();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while child.try_wait().unwrap().is_none() {
        if std::time::Instant::now() > until {
            child.kill().unwrap();
            let (_, stderr) = ran(&child.wait_with_output().unwrap());
            return (-1, format!("still running after 30 s: {stderr}"));
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    ran(&child.wait_with_output().unwrap())
}

/// With the socket systemd passes and a key file, it serves: an unknown
/// path is a 404, and stderr has the start line and one line for the
/// request, never the key.
#[tokio::test]
async fn egress_serves_the_socket_systemd_passes() {
    let dir = tempfile::tempdir().unwrap();
    let sock = dir.path().join("s");
    let listener = std::os::unix::net::UnixListener::bind(&sock).unwrap();
    let key = dir.path().join("nras.key");
    std::fs::write(&key, format!("{KEY}\n")).unwrap();
    let mut child = as_systemd(
        "$$",
        listener.as_raw_fd(),
        &["--nras-key-file", key.to_str().unwrap()],
    )
    .spawn()
    .unwrap();
    let client = reqwest::Client::builder()
        .unix_socket(sock.as_path())
        .no_proxy()
        .timeout(std::time::Duration::from_secs(60))
        .build()
        .unwrap();
    let status = client
        .get("http://x0ne-egress/nope")
        .send()
        .await
        .map(|r| r.status().as_u16());
    child.kill().unwrap();
    let (_, stderr) = ran(&child.wait_with_output().unwrap());
    assert_eq!(status.ok(), Some(404), "{stderr}");
    assert!(
        stderr.contains("x0ne-infer egress: serving 6 routes, NVIDIA key: held"),
        "{stderr}"
    );
    assert!(stderr.contains("-> 404"), "{stderr}");
    assert!(!stderr.contains("CANARY"), "{stderr}");
    assert!(!stderr.contains("nope"), "{stderr}");
}

/// No listening socket from systemd, whatever the reason, is exit 105: no
/// variable, a `LISTEN_PID` that is another process's, fd 3 a regular file,
/// fd 3 a Unix socket that does not listen (accepting on it would fail
/// forever), fd 3 a listening socket that is not a Unix one.
#[test]
fn egress_without_a_socket_exits_105() {
    let dir = tempfile::tempdir().unwrap();
    let listener = std::os::unix::net::UnixListener::bind(dir.path().join("s")).unwrap();
    let file = std::fs::File::create(dir.path().join("f")).unwrap();
    let (connected, _peer) = std::os::unix::net::UnixStream::pair().unwrap();
    let tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    for (case, mut cmd) in [
        ("no LISTEN_* variable", egress(&[])),
        ("LISTEN_PID=1", as_systemd("1", listener.as_raw_fd(), &[])),
        (
            "fd 3 a regular file",
            as_systemd("$$", file.as_raw_fd(), &[]),
        ),
        (
            "fd 3 a Unix socket that does not listen",
            as_systemd("$$", connected.as_raw_fd(), &[]),
        ),
        (
            "fd 3 a listening TCP socket",
            as_systemd("$$", tcp.as_raw_fd(), &[]),
        ),
    ] {
        let (code, stderr) = exit_of(&mut cmd);
        assert_eq!(code, 105, "{case}: exit {code}, want 105: {stderr}");
        assert!(stderr.contains("x0ne-infer egress: "), "{case}: {stderr}");
    }
}

/// An argument it does not know is exit 2, named, before the socket is
/// looked for (there is none here: that would be 105).
#[test]
fn egress_refuses_an_unknown_argument_exits_2() {
    let (code, stderr) = ran(&egress(&["--nope"]).output().unwrap());
    assert_eq!(code, 2, "exit {code}, want 2: {stderr}");
    assert!(stderr.contains("\"--nope\""), "{stderr}");
    let (code, stderr) = ran(&egress(&["--nras-key-file"]).output().unwrap());
    assert_eq!(code, 2, "a flag without its value: exit {code}: {stderr}");
}

/// A key file it refuses is exit 101, before the socket is looked for, and
/// the refusal never prints the file's content.
#[test]
fn egress_refuses_a_bad_key_file_exits_101() {
    let dir = tempfile::tempdir().unwrap();
    let big = dir.path().join("nras.key");
    let mut content = KEY.as_bytes().to_vec();
    content.resize(4097, b'x');
    std::fs::write(&big, content).unwrap();
    let (code, stderr) = ran(&egress(&["--nras-key-file", big.to_str().unwrap()])
        .output()
        .unwrap());
    assert_eq!(code, 101, "exit {code}, want 101: {stderr}");
    assert!(stderr.contains("--nras-key-file"), "{stderr}");
    assert!(!stderr.contains("CANARY"), "{stderr}");
}
