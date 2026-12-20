//! x0ne-infer's build script: one judgement, of a build that turns on the
//! `step-keys` feature. That feature compiles the session
//! batch's history of launches (`src/step_keys.rs`), which names every
//! request and batch key of each step: a test instrument. The release
//! profile, the one every shipped binary is built with (`Cargo.toml`, one
//! recipe), refuses it whatever its debug assertions say; `src/step_keys.rs`
//! refuses it again in any build without debug assertions, and a binary that
//! carries it serves nothing (`src/main.rs`, exit 88).

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    // Cargo names the profile a build inherits from: `release` or `debug`.
    if std::env::var_os("CARGO_FEATURE_STEP_KEYS").is_some()
        && std::env::var("PROFILE").as_deref() == Ok("release")
    {
        panic!(
            "the step-keys hook is for test builds of x0ne-infer: the release profile refuses it, \
             whatever its debug assertions"
        );
    }
}
