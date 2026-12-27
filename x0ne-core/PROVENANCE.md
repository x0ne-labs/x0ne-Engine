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
(`runtime/src/ops.rs`); 2026-12-12: Ministral 3's text model runs on the
GPU, read by `config::read_model`, which `Engine::load` and `load_from`
call (`config::read_any` still takes the two Qwen3 families alone, for the
blind batch): its weights are planned without the q and k norms and
uploaded from the tensors under the config's prefix, the vision tower's
never read, and one kernel, `x0ne_rope_kv_write_bf16`
(`kernels/cuda/rope.cu`), takes the place of the K/V write of Qwen3, with
no norm, YaRN's frequencies and attention factor and Llama 4's query scale
from two tables computed on the host (`ops::yarn_inv_freq`,
`ops::query_scales`); with it comes what x0ne Core merged since
2026-12-09: a Qwen3-MoE engine prefills by chunks through every expert,
the chosen ones kept by selection (`MoePrefill::Dense`, its default; a
batched GEMM of cuBLAS, `cublasGemmStridedBatchedEx`, and a combination
kernel in `kernels/cuda/moe.cu`), a route change or a new session after a
session that was forgotten without being dropped is an error, the
attention kernels outside the blind batch normalize their output by the
fast path of the division alone, the tensor-core prefill kernels compute
their exponentials with a flush to zero below 2^-126
(`kernels/cuda/attention.cu`, `common.cuh`), and the runtime gains a
`step-timing` feature for its tests, off here as `fault-hooks` is;
2026-12-13: each tensor's bytes are checked against its shape before any
upload, and a weight plan whose layers, q and k norms or LM head are not
the model's is refused before any write (`runtime/src/weights.rs`), and the
K/V write entry points refuse a row of [q; k; v] that does not fit the u32
their kernels index it with (`Heads::check_packed`, `runtime/src/ops.rs`);
2026-12-13 too, on another line of x0ne Core: its session batch,
`SessionEngine` (`runtime/src/session.rs`) and its kernels
(`kernels/cuda/session.cu`), the requests of one client stepped together,
not blind (a step's time follows how many of them run), each holding a
lane from `open` to its release and its K/V in pages of 128 positions
reserved at `open` (`session::positions_for`) and zeroed at its release
before another lane can be given them; every entry point of
`ops::Kernels` checks its whole shape, its launch grids and the host
buffers a caller sizes before any allocation or driver call
(`runtime/src/sizes.rs`), so that `ops::prefill_chunks` and
`ops::inv_freq` return a `Result`; 2026-12-15:
`SessionEngine::step_launched`, a step that calls its caller's `launched`
once its submission returns, its graphs queued on the stream or the
submission failed part way, and before anything waits for the device or a
failed step is scrubbed, `step` being it with a `launched` that does
nothing; 2026-12-17: x0ne Core's merge of these two lines, the session
batch and Ministral 3. The session batch, as the blind batch, reads a
config with `config::read_any`, the two Qwen3 families alone, builds
dense models only, and refuses a layer without q and k norms: Ministral 3
is served by `Engine`, one answer at a time. Ministral 3's K/V write
(`Kernels::rope_kv_write`) checks its whole shape, its launch grid and
every size before any allocation or driver call, as every entry point of
`ops::Kernels`, and writes the cache in the layout of the session side's
`qk_norm_rope_kv_write`; `ops::yarn_inv_freq` and `ops::query_scales` take
their buffers through `sizes::host_vec` and return a `Result`, a table the
host cannot hold refused; `Heads::check_packed` counts the row of
[q; k; v] with checked arithmetic, and the blind batch's per-row K/V
write checks it too (`ops::kv_rows_args`); 2026-12-18: comments
alone are reworded in six files, no code changes; 2026-12-19: x0ne Core's
gpt-oss engine, `GptOssEngine` (`runtime/src/gpt_oss_engine.rs`), its
reader (`runtime/src/gpt_oss.rs`) and its 15 kernels
(`kernels/cuda/gpt_oss.cu`). The reader takes the `config.json` and the
tensor set of openai/gpt-oss-20b and -120b as published, the experts in
MXFP4 and every other tensor in bf16, and refuses what the engine does not
implement, a config without that quantization included; the weights are
planned and uploaded as the checkpoint holds them, each MXFP4 block checked
before any write (`runtime/src/weights.rs`). A layer is an attention at
`head_dim` 64 with sinks, over a sliding window kept in a ring or over the
whole context by split-K as the config says of it, then a router with its
bias, the chosen experts' products on the MXFP4 blocks, a clamped SwiGLU and
their weighted sum. Every position is one decode step launched from the
host, a prompt fed position by position: no prefill pass, no graph. With
x0ne Core's next version, the same day, the engine has a session a decode
loop can drive (`GptOssEngine::session`, `GptOssSession`): the prompt fed
position by position, then one token at a time at its caller's choice, the
last position's logits row read back, `finish` zeroing; `GptOssCursor`
refuses on the host, before any launch, an empty prompt, one past the
context, a token outside the vocabulary, a step at the end of the context,
after a failed step or after `finish`, and its refusals name no token.
Every client region of the arena and the staging memory is zeroed once the
stream has drained, on `finish`, on a session's drop and when a panic
unwinds through a session, `forward` or `greedy`; such a panic, like a
zeroing that fails, poisons the engine (`Error::Gpu`), and a session zeroes
first and opens only if that succeeded. The engine's own check of that
zeroing, `client_data_is_zero`, reads every client region from the arena's
own list (`Arena::client_regions_not_zero`, `runtime/src/arena.rs`), no
longer a hand list of eight. `x0ne-infer` serves gpt-oss through that
session, one answer at a time (`x0ne-infer/src/core_backend/gpt_oss.rs`):
it loads the engine with its reader, opens a session per answer, picks each
token and finishes it. Of the files that were here before,
`ops.rs`, `weights.rs`, `kernels/src/lib.rs` and `kernels/cuda/x0ne_kernels.h`
gain its entry points and its kernels' names, `x0ne_kernels.cu` includes
`gpt_oss.cu`, `config.rs` opens four of its helpers to the crate, and
`lib.rs` names the two modules. `gpu.rs` resolves the 15 kernels with the
others when any engine loads, so that a load of Qwen3 or Ministral 3 also
asks the cubin for them. One
line of the other engines' code moves: the shape check of Ministral 3's K/V
write (`rope_kv_write` in `ops.rs`) hands its second half to a function the
`head_dim` 64 write shares, the same checks in the same order; with
that version, `arena.rs` gains the list of client regions that are not zero,
and a test hook compiled only with `fault-hooks`).
2026-12-20: x0ne Core's gpt-oss engine prefills a prompt in passes of rows,
each row with the bits its decode gives at its position: the split-K
attention with sinks takes the queries of a call (row r at the position of
the first plus r, the same slices merged in the same order), every other
kernel of a layer takes the rows on its grid, the prompt is copied once
before the first pass and each pass reads its first position from a table
written at load, and the LM head runs on the last row alone
(`GptOssOptions::chunk`, 1 by default: one position per step). The
experts' MXFP4 products read each E2M1 value from an exact table, with the
same bits; q/k/v, o and the router go through Core's own GEMV at one expert
(`x0ne_moe_gemv_f32`, one slot per row), whose order per row does not depend
on the rows of a call, and cuBLAS keeps the LM head: the decode's bits
changed once there. The engine's `check` refuses, each by its name, the
composite sizes a pass would hand the kernels past their u32 or a grid's
axis: a sliding ring of window + chunk - 1 rows, a pass's split-K blocks and
expert slots, and a context past `GO_MAX_CTX` (2^32 - 256, so that the
attention's last tile of keys stays within u32), which the attention's
entry points in `ops.rs` refuse too. With it come x0ne Core's MXFP4 expert
products on tensor cores (`x0ne_moe_mma_mxfp4_f32`, `Kernels::moe_mma_mxfp4`),
which nothing serving calls, and Mistral Large 3's kernels and readers, its
latent attention and its NVFP4 products (`kernels/cuda/mla.cu`, `mla_mma.cu`,
`mla_prefill.cu`, `nvfp4.cu`; `MistralLarge3Config` in `config.rs`,
`open_dir_consolidated` in `st.rs`), copied so that `x0ne_kernels.cu`, which
includes them, and the runtime stay x0ne Core's: Engine serves none of them.
`x0ne-infer` feeds gpt-oss's prompts in passes of `--gpt-oss-prefill-chunk`
positions, 128 unless the server is started with another length.
2026-12-22: the loader and the drop of the same engine, no kernel. The loader
reads each tensor once and writes the bytes it checked; it refuses a name
given twice in the index, a source whose list lies, a checkpoint past 1,024
layers, a YaRN range of no width, an arena whose size overflows, by its name
and before any plan, and a plan or a slice over another's. Client regions and
staging are zeroed at load, before the refusal of an engine a failed step left
poisoned, and twice in the drop before an arena is kept rather than freed. Its
tests' gates refuse a NaN on either side.
2026-12-23: gpt-oss's decode step is captured once, at load, into a CUDA graph
that each token replays: one submission from the host instead of 563 on the
120b, the same kernels on the same addresses (`runtime/src/gpt_oss_engine.rs`).
The host's launches stay behind `DecodeMode::Eager`, and a refused replay is a
fault the tests can arm (`runtime/src/gpu.rs`). The prefill's passes are still
launched from the host.
The copy is named by its content, not by a commit: the
fingerprint below, whose first 12 digits
`x0ne-infer` prints when it loads a model (`core: copy ...`). Nothing in them is changed here: a change is made in
x0ne Core, then copied. x0ne Core's repository is not public: the fingerprint
below is the reference for this copy, and `crates/<path>` names a path there
that a reader cannot check.

Copied (`crates/<path>` there, `<path>` here). Run from `crates/` there or
from this directory here, `sha256sum <these files, in this order> | sha256sum`
prints `cdfdb656feab3c630c7818807837aef4bdf01e0f8c941802728c140733aefdf4`.

- `kernels/Cargo.toml`
- `kernels/build.rs`
- `kernels/cuda/advance.cu`
- `kernels/cuda/argmax.cu`
- `kernels/cuda/attention.cu`
- `kernels/cuda/batch.cu`
- `kernels/cuda/common.cuh`
- `kernels/cuda/embedding.cu`
- `kernels/cuda/gpt_oss.cu`
- `kernels/cuda/mla.cu`
- `kernels/cuda/mla_mma.cu`
- `kernels/cuda/mla_prefill.cu`
- `kernels/cuda/moe.cu`
- `kernels/cuda/nvfp4.cu`
- `kernels/cuda/probe.cu`
- `kernels/cuda/rmsnorm.cu`
- `kernels/cuda/rope.cu`
- `kernels/cuda/session.cu`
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
- `runtime/src/gpt_oss.rs`
- `runtime/src/gpt_oss_engine.rs`
- `runtime/src/gpu.rs`
- `runtime/src/lib.rs`
- `runtime/src/metrics.rs`
- `runtime/src/ops.rs`
- `runtime/src/refs.rs`
- `runtime/src/roofline.rs`
- `runtime/src/session.rs`
- `runtime/src/sizes.rs`
- `runtime/src/st.rs`
- `runtime/src/weights.rs`
- `runtime/src/wipe.rs`

Written here, not copied: `Cargo.toml`, the workspace the two manifests
inherit from. Its values are x0ne Core's (`version`, `edition`,
`rust-version`, `authors`, `publish`, the pinned `half`, `memmap2`,
`safetensors`, `serde_json`, `sha2`), except `license`: here the two crates
are under AGPL-3.0-only, as the rest of the server (`LICENSING.md`,
2026-11-02); and its members are these two crates and `oracle/`.

Written here too: `oracle/` (`x0ne-core-oracle`), a CPU reference of the
kernels and of the forward pass of the engine of one answer at a time
(`runtime/src/engine.rs`), and the tests of this copy against it. It is not a
reference of every kernel of the copy. It holds none of the gpt-oss kernels
(`kernels/cuda/gpt_oss.cu`), of MXFP4, of the gpt-oss engine or of its
reader, and none of its tests launches a gpt-oss kernel, loads that engine
or calls that reader. Of gpt-oss, step `core` of `make ci` runs the
unit tests `ops.rs` carries on the shapes of its entry points, without a
device, and `make core-gpu` those of the kernels crate, which ask each
cubin for every kernel's name and hold the parameters declared for it to
the header. The tests of this tree that load the engine are `x0ne-infer`'s
GPU tests of gpt-oss-20b (`x0ne-infer/src/gpt_oss_core_tests.rs`), run
alone with the model, by neither `make ci` nor `make core-gpu`: Engine's
greedy ids held to the engine's own greedy and to the first 16 ids
transformers generated for each of five prompts, every client region of
the arena read back zero after each answer. x0ne Core tests the rest
against its own oracle and its own references, which are not copied: here
the gpt-oss files are held to their fingerprint and to those tests alone.
The oracle holds none of the kernels of the two batches either
(`kernels/cuda/batch.cu`, `session.cu`): its GPU tests call no entry point
of theirs. It is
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
through `runtime/src/engine.rs`, `batch.rs` and `session.rs` and what they
use; `refs.rs`, `roofline.rs` and
the `x0ne-core-roofline` binary are copied so that `runtime/src/lib.rs` stays
x0ne Core's, and serving uses none of them. gpt-oss is served through
`gpt_oss_engine.rs` and its reader `gpt_oss.rs`.
