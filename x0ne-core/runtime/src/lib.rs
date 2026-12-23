//! x0ne Core runtime: Qwen3 dense bf16, one request, one GPU.
//! E0 holds the parts that run without a GPU (arena, loader, ceiling, references)
//! and the E1 surfaces (`ops`, `engine`) that its red tests call.
//!
//! Client data on the host: a copy this crate makes of values derived from a request (logits,
//! tokens, activations, statistics) is zeroed before its memory is freed (`wipe`), the parts
//! of a result an internal caller does not return included. What a function returns to its
//! caller is the caller's from then on: this crate zeroes nothing it has handed back.
//!
//! Every `unsafe` block and impl carries a `// SAFETY:` comment, and an `unsafe fn` states
//! each unsafe operation in its own block.
#![deny(clippy::undocumented_unsafe_blocks)]
#![deny(unsafe_op_in_unsafe_fn)]

pub mod arena;
pub mod batch;
pub mod config;
pub mod cuda;
pub mod engine;
pub mod error;
pub mod gpt_oss;
pub mod gpt_oss_engine;
pub mod gpu;
pub mod metrics;
pub mod ops;
pub mod refs;
pub mod roofline;
pub mod session;
mod sizes;
pub mod st;
pub mod weights;
pub mod wipe;

pub use error::{Error, Result};

// Device sizes and addresses are u64 and are cast to usize for the driver: a narrower host would
// truncate them.
const _: () = assert!(usize::BITS >= 64, "x0ne Core needs a 64-bit host");

/// Whether this build has the fault hooks (`gpu::Faults`, `Engine::fail_zeroings`,
/// `Engine::panic_after_reads`: calls that make the driver's next zeroings, stream
/// synchronizations or event records fail, or a request panic). They are compiled only with
/// the `fault-hooks` feature, which this crate's tests turn on. A crate that serves requests
/// asserts at compile time that this is false (`const _: () = assert!(!FAULT_HOOKS);`), so
/// that no build of it turns the feature on.
pub const FAULT_HOOKS: bool = cfg!(feature = "fault-hooks");

/// Kernel set hash and compiler of the embedded cubins, for receipts.
pub fn kernel_set() -> (&'static str, &'static str) {
    (
        x0ne_core_kernels::KERNEL_SET_SHA256,
        x0ne_core_kernels::NVCC_RELEASE,
    )
}
