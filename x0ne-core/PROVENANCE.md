# Provenance of `x0ne-core/`

The crates `x0ne-core-kernels` (`kernels/`) and `x0ne-core-runtime`
(`runtime/`) are x0ne Core's, copied unchanged (2026-11-04: greedy decoding on
the device through a session, `Session::into_greedy`, 2 steps ahead of the
caller, and `Session::into_greedy_ahead`; 2026-11-10: a config whose sizes
overflow is refused, and a checkpoint is checked without listing the layers
the config states; 2026-11-28 and 2026-12-01: a host copy of client data is
zeroed before it is freed (`runtime/src/wipe.rs`), a panic inside a request
zeroes its client bytes and poisons the engine, device memory whose zeroing
failed is kept rather than freed, a page-locked host buffer whose copy has no
event behind it is read and zeroed only once the stream is drained, a copy
between the GPU and a caller's buffer goes through page-locked memory of the
runtime's own and never hands the caller's buffer to the driver, a poisoned
engine captures no decode graph again and a failed capture keeps none and
poisons the engine, the fault hooks of the tests are compiled only with the
runtime's `fault-hooks` feature, which the runtime's `FAULT_HOOKS` reports, an
error text carries no value of a request, a size that overflows the kernels'
`u32` is refused, a dense model's prefill attention runs on the tensor cores
by default, and the residual add and RMSNorm keep in registers a row of
whole 8-value chunks, at most 8192 values on 16-byte aligned memory, with
the same bits as before; 2026-12-04: the cuBLAS handle forbids reducing the
parts of a split product in a type below the compute type
(`CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION`), so that a product
written in bf16 adds them in f32, and `Kernels::gemm_bf16_out` is a surface
of the tests that nothing serving calls; 2026-12-08: x0ne Core's blind
batch, `BatchEngine` (`runtime/src/batch.rs`) and its kernels
(`kernels/cuda/batch.cu`), steps of one public shape over a fixed number of
slots, and a cubin for sm_103a; 2026-12-09: every step of the blind batch
ends the same way, idle slots included, its transients are zeroed before
the slots' bookkeeping and no driver call follows that bookkeeping, and a
step is prepared with no driver call (`BatchEngine::prepare`) before it is
launched (`BatchEngine::launch`), and an entry point of the tests that
returns two reads from the device hands them over only once both
succeeded, so that a second read that fails zeroes the first on the host
(`runtime/src/ops.rs`)). The copy is named by its
content, not by a commit: the fingerprint below, whose first 12 digits
`x0ne-infer` prints when it loads a model (`core: copy ...`). Nothing in them is changed here: a change is made in
x0ne Core, then copied. x0ne Core's repository is not public: the fingerprint
below is the reference for this copy, and `crates/<path>` names a path there
that a reader cannot check.

Copied (`crates/<path>` there, `<path>` here). Run from `crates/` there or
from this directory here, `sha256sum <these files, in this order> | sha256sum`
prints `b9f62c524862a3bcf4473dfa019ef1e90b9988f7cc54bc41ffad60a3f9128183`.

- `kernels/Cargo.toml`
- `kernels/build.rs`
- `kernels/cuda/advance.cu`
- `kernels/cuda/argmax.cu`
- `kernels/cuda/attention.cu`
- `kernels/cuda/batch.cu`
- `kernels/cuda/common.cuh`
- `kernels/cuda/embedding.cu`
- `kernels/cuda/moe.cu`
- `kernels/cuda/probe.cu`
- `kernels/cuda/rmsnorm.cu`
- `kernels/cuda/rope.cu`
- `kernels/cuda/swiglu.cu`
- `kernels/cuda/x0ne_kernels.cu`
- `kernels/cuda/x0ne_kernels.h`
- `kernels/src/lib.rs`
- `runtime/Cargo.toml`
- `runtime/src/arena.rs`
- `runtime/src/batch.rs`
- `runtime/src/bin/x0ne-core-roofline.rs`
- `runtime/src/config.rs`
- `runtime/src/cuda.rs`
- `runtime/src/engine.rs`
- `runtime/src/error.rs`
- `runtime/src/gpu.rs`
- `runtime/src/lib.rs`
- `runtime/src/metrics.rs`
- `runtime/src/ops.rs`
- `runtime/src/refs.rs`
- `runtime/src/roofline.rs`
- `runtime/src/st.rs`
- `runtime/src/weights.rs`
- `runtime/src/wipe.rs`

Written here, not copied: `Cargo.toml`, the workspace the two manifests
inherit from. Its values are x0ne Core's (`version`, `edition`,
`rust-version`, `authors`, `publish`, the pinned `half`, `memmap2`,
`safetensors`, `serde_json`, `sha2`), except `license`: here the two crates
are under AGPL-3.0-only, as the rest of the server (`LICENSING.md`,
2026-11-02); and its members are these two crates and `oracle/`.

Written here too: `oracle/` (`x0ne-core-oracle`), a CPU reference of every
kernel and of the forward pass, and the tests of this copy against it. It is
not x0ne Core's oracle and shares no file with it: it was written from the
kernels' and the runtime's source, and restates x0ne Core's tolerances
(`oracle/tests/common/mod.rs`). No shipped crate depends on it. Its
dev-dependency on the runtime turns on the runtime's `fault-hooks` feature,
for the tests of the copy that make a request panic; a build of `x0ne-infer`
with `cuda` that turns it on does not compile (an assertion on the runtime's
`FAULT_HOOKS` in `x0ne-infer/src/core_backend.rs`). Its `cpu_*` tests need no
GPU (step `core` of `make ci`); its `gpu_*` tests and the `core-perf` example
need one (`make core-gpu`), and are ignored without it, "needs the GPU": no
test of it is ignored for another reason. The rates of `core-perf` are held to
`ci/core-perf-baseline.json`, the regression ratchet of `make core-gpu`, not a
published benchmark: it holds one run, Qwen3-0.6B on an RTX 5090 (2026-11-10).
A defect of the copy that its tests find is fixed in x0ne Core, then copied.

Not copied, kept in x0ne Core with the tests that need them: its own CPU oracle
(`crates/oracle`, a dev-dependency of the runtime that a build of Engine
never resolves), the tools (`crates/tools`: references, throughput benches),
the frozen references (`refs/`), the runtime's integration tests
(`crates/runtime/tests`), the build and test scripts. `x0ne-infer` serves
through `runtime/src/engine.rs` and what it uses; `refs.rs`, `roofline.rs` and
the `x0ne-core-roofline` binary are copied so that `runtime/src/lib.rs` stays
x0ne Core's, and serving uses none of them.
