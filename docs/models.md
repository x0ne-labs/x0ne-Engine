# Models

The engine serves Qwen3, dense, in BF16, on x0ne Core
(`x0ne-infer/src/core_backend.rs`, `x0ne-core/`), since 2026-12-12 the
text model of Ministral 3 14B, in BF16 ([below](#ministral-3-14b)), and
gpt-oss 20b and 120b, their experts in MXFP4, one answer at a time
([below](#gpt-oss)). OLMo 2,
OLMo 3 and Ministral 3, which the engine before x0ne Core served, left the
catalog on 2026-11-04; Ministral 3 14B is back in it, the other two are not
([CHANGELOG](../CHANGELOG.md)).

The family is read from `config.json` (`model_type`, else
`architectures[0]`). What x0ne Core does not implement is refused at load,
with a sentence naming it. Refusing is the point: a model built with the
wrong arithmetic answers fluent nonsense, not an error. Refused
(`core_backend.rs`, `core_config`; `x0ne-core/runtime/src/config.rs` and
`weights.rs`):

- a family other than Qwen3 dense, Qwen3-MoE, Ministral 3 and gpt-oss.
  The catalog lists Qwen3 dense, Ministral 3, and gpt-oss 20b and 120b
  (`registry::catalog::ARCHITECTURES`). gpt-oss is read by x0ne Core's
  reader of its own (`x0ne-core/runtime/src/gpt_oss.rs`), which takes its
  config as published and refuses what its engine does not implement: its
  attention biases, YaRN, sliding layers and MXFP4 experts are not refused,
  as the items below refuse them for the other families;
- a `dtype` other than `bfloat16` in `config.json`, or a tensor stored in
  another type; for Ministral 3, a `quantization_config` (its FP8 release);
- `attention_bias`, `use_sliding_window` or `rope_scaling` set, or a RoPE
  type other than the default; for Ministral 3, a sliding window, a RoPE
  type other than the default and YaRN, a key of `rope_parameters` it does
  not know, or an attention factor that is not a positive number in f32;
- an activation other than SiLU;
- a missing or extra tensor, a tensor of another shape, and a tied
  configuration whose `lm_head.weight` differs from the embedding. In
  Ministral 3's vision-language checkpoint the tensors of the vision tower
  and of its projector are named, allowed and never read; any other tensor
  outside the text model is refused.

Testable with `make core-gpu` (`scripts/core-gpu.sh`) on an NVIDIA GPU: a
conformance suite on Qwen3-0.6B and Qwen3-8B, the server's answers equal to
x0ne Core's own greedy decoding on five prompts, compute-sanitizer over
the Qwen3-0.6B suite, the kernels of the engine of one answer at a time and
that engine against a CPU reference (`x0ne-core/oracle`, which holds none of
the two batches' kernels nor of gpt-oss's: `x0ne-core/PROVENANCE.md`) and a
performance ratchet held to
`ci/core-perf-baseline.json`, a regression ratchet for later runs on the same
card, not a published benchmark: it holds one run, Qwen3-0.6B on an RTX 5090
(2026-11-10). A run without a GPU marks those steps skipped
(`out/core-gpu/<sha>.json`). Where the card is held for a microVM and no
container can have it, `CORE_GPU_RUNNER` names a launcher that runs one
program on the card (for example one that starts a microVM the card is
passed to; none ships in this repository): the GPU steps then run the
binaries the build
step left, one by one, through it. In that mode compute-sanitizer is not in
the guest and its step is skipped unless a copy of the tool is given, the
tests that need Qwen3-8B are named and left out when it is not given (the
step is then skipped, not passed), and a launcher that reports the card
lost stops the run, red (the header of `scripts/core-gpu.sh` has the
details). x0ne
Core's own tests, not this target, passed on an H100 in CC mode on
2026-11-03 ([hardware-runs.md](hardware-runs.md)).

**"Fully open"** here means weights, training code AND training data are
published under open licences: stricter than the OSI Open Source AI
Definition 1.0 (which accepts a description of unshareable data), close to
Class I of the Model Openness Framework. Qwen3 is open-weights (Apache-2.0
weights; training data and code not published), not fully open. So is
`ministral3:14b`, by what was read on 2026-12-15 at the catalog's commit of
its repository: its model card states Apache-2.0 for the weights, in its
metadata and in its text, and is the only statement, as the repository holds
no licence file; the repository is public and not gated; the card names no
training set and no training code.

The level is looked up by the served digest (v2: config, tokenizer and every
weight file, shards with their index) in a table in
`x0ne-infer/src/openness.rs` — never by name, which any config can claim. A
digest not in the table is `unknown`, which means unchecked, not closed. Of
the catalog's eight models the table holds two, `qwen3:0.6b` and, since
2026-12-15, `ministral3:14b`; the other four Qwen3 and the two gpt-oss read
`unknown` there. A model in shards has no file of its own in the table: no
shard and no index gives a level, only the served digest does.

The chat template of a Qwen3 model is Qwen3's, with an empty `<think>` block;
Ministral 3's is its release's ([below](#ministral-3-14b)). Each marker a
template writes as a control token (`<|im_start|>`, `<|im_end|>`; for
Ministral 3 `<s>`, `</s>`, `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`,
`[/SYSTEM_PROMPT]`) must be a special added token of the tokenizer, or the
model is refused at load (since 2026-10-28): as a plain word, a message could
type it and write a turn. The tokenizers the catalog pins pass
(`tests/control_tokens.rs`).

Only the template's own markers are control tokens. A message is tokenized as
text: `<|im_end|>`, `<|im_start|>` or `<|endoftext|>` typed in it stays text
and opens no turn, and so does `[/INST]` or `[SYSTEM_PROMPT]` typed in a
message to Ministral 3 (`x0ne-infer/src/prompt.rs`, since 2026-10-26; before,
the whole rendered prompt was tokenized and a message could write a system
turn). A prompt whose messages hold no special token's string has the same
token ids as before.

## gpt-oss

`gpt-oss:20b` and `gpt-oss:120b` are OpenAI's gpt-oss-20b and gpt-oss-120b,
Apache-2.0, mixtures of experts (32 and 128 experts, 4 chosen per token),
their experts in MXFP4 and every other tensor in BF16, as published. The
catalog pins both releases file by file; their tokenizer.json is one file,
byte for byte, the only one they are served with
(`core_backend::GPT_OSS_TOKENIZER_SHA256`). What is served, and what is not:

- **One answer at a time.** Engine's decode loop drives x0ne Core's gpt-oss
  session (`core_backend::gpt_oss`); the blind batch and the session batch
  refuse the family.
- **The context served is 8192 tokens**, the prompt and the completion
  together, of the 131,072 the configs state (`core_backend::GPT_OSS_CONTEXT`):
  x0ne Core's gpt-oss engine feeds a prompt in passes of 128 positions, or of
  the n the server is started with (`--gpt-oss-prefill-chunk <n>`, 1 to
  8192), each position with the bits one position per step gives, the same
  pass length for every request. A prompt of 8192 tokens or more gets a
  413, as past any model's context, and a completion stops where the two
  fill 8192, or before at the server's ceiling for one answer (4096 tokens by
  default): a prompt of 8191 tokens gets one token. The bound was 2048 up to
  0.2.0-beta.10. On 2026-12-25 an H100 in confidential computing mode ran the
  120b at that length, driven by Engine's own tests: the context filled to its
  last position, and every client region read back zero after each answer.
  Prompts of up to 8191 tokens went through the server's HTTP path there, each
  answered with one token. Not run there at that length: the sealed path, and a
  long answer to a long prompt through HTTP. The longer the conversation, the
  later the first word: the whole conversation is read again at each question.
- **harmony, not a chat template.** The TD's server writes the prompt and
  splits the answer by channel, whole answers only
  ([api.md](api.md#gpt-oss-harmony-its-channels-and-its-reasoning-effort)).
- **What was run.** gpt-oss-20b on a local RTX 5090 on 2026-12-20, then
  within 8192 tokens of context (`x0ne-infer/src/gpt_oss_core_tests.rs`):
  Engine's greedy ids equal to x0ne Core's own greedy on the same engine,
  the first 16 of each of five prompts equal to the ids transformers
  generated in f32, every client region of the arena read back zero after
  each answer, the conformance rules every backend passes, and an answer
  through the TD's server. gpt-oss-120b, whose 65 GB of weights do not fit
  that card, ran on one H100 on 2026-12-20, in a VM that is not x0ne's image
  ([below](#gpt-oss-120b-on-an-h100)).

Each gpt-oss entry of the catalog also lists its release's `USAGE_POLICY`,
OpenAI's usage policy for the model, beside its `LICENSE` (Apache-2.0):
both are downloaded with the model, neither is part of the served digest,
and the engine reads neither.

### gpt-oss-120b on an H100

On 2026-12-20 gpt-oss-120b ran on one H100 80GB in confidential computing
mode, in a GCP `a3-highgpu-1g` VM (an Intel TDX guest) that is not x0ne's
image, its files fetched and checked by a test kit rather than by
`x0ne pull`. Two things ran there:

- **Engine's served path**, in x0ne-infer's GPU tests
  (`gpt_oss_core_tests`) built from the gpt-oss work this release merges:
  the model loaded as a server loads it, behind the
  TD's server over HTTP on 127.0.0.1, within the 2048 tokens served then. A
  request of 1,000 prompt tokens answered with one token took 7.69 s with
  the prompt fed one position per step and 1.81 s with
  `--gpt-oss-prefill-chunk 128`, the default since 2026-12-22, the median of
  three each; the decode ran at 123.6 tokens per second either way. The time
  of these passes varies with the prompt's content: measured in x0ne Core
  alone, not through the server, the 20b on two GPUs and the 120b on this one
  ([limitations.md](limitations.md#the-prompts-content-changes-the-gpus-speed)).
- **x0ne Core's quality gate of the model** (`go5` in x0ne Core's
  `refs/thresholds.json`), in x0ne Core's own tests: its engine decoding
  step by step, compared with x0ne Core's f32 reference of the model on
  five prompts, under values written before the model's first run. The
  gate is **red** on two values, each on one prompt: on `dev-multiturn`
  the largest KL divergence over the prompt's last four positions is
  0.391, gate 0.2; on `en-capital` the engine's top token is the
  reference's at 89.9 % of the 79 positions, gate 90 %. Every other value
  holds on the five prompts: each layer's output within its gate, the last
  positions' logits at most 0.169 from the reference in relative L2 (gate
  0.375), and on the other prompts a KL of at most 0.029 and a top-1
  agreement of at least 91.1 %. The 16 greedy tokens, measured and not
  gated, are the reference's on four prompts and part from them at the
  eleventh on `dev-multiturn`. Run again on 2026-12-22 with the copy of x0ne
  Core this release builds and the cuBLAS its CVM image ships (13.4.0.1),
  the gate gives the same values. vLLM 0.35.0 on a VM of the same type, on
  2026-12-21, against the same reference: on `dev-multiturn` a KL of at
  least 0.251 (a lower bound its 20 most likely tokens prove), over the
  gate too; on `en-capital` a top-1 agreement of 92.4 %, where x0ne Core is
  71 positions of 79, one under the gate.

gpt-oss-120b is served with that gate red and its values unchanged
([limitations.md](limitations.md#gpt-oss-120b-does-not-pass-its-quality-gate-on-the-h100)).
The cause is not established.

## Ministral 3 14B

`ministral3:14b` is Mistral AI's Ministral 3 14B Instruct 2512, Apache-2.0
by its model card (the repository has no licence file), its text model, in
BF16. The catalog pins `mistralai/Ministral-3-14B-Instruct-2512-BF16` at its
commit of 2026-11-24; the repository of the same name without `-BF16` holds
FP8 weights, a format x0ne Core does not load. What is served, and what is not:

- **The text model only.** The checkpoint is a vision-language one
  (`Mistral3ForConditionalGeneration`): the engine reads `text_config` and
  the tensors under `language_model.`, 40 layers, and never the vision tower
  or its projector. A request is text; an image has no way in.
- **Its attention is not Qwen3's**: no q/k norm, YaRN frequencies, and a
  scale on q that grows with the position past 16,384 (Llama 4's). x0ne Core
  has it in a kernel of its own (`x0ne-core/PROVENANCE.md`).
- **The context served is 16,384 tokens**, of the 262,144 the model's
  `config.json` states: the positions before that scale changes
  (`core_backend::core_context`). Since 2026-12-13 x0ne Core's reference of
  the whole model reaches 17,408 positions and its quality gate covers the
  1,024 past 16,384, the first block of that scale (below); the context
  served has not changed with it. A prompt of 16,384 tokens or more gets a
  413, as past any model's context, and `/v2/ready` reports
  `context_tokens: 16384`.
- **The chat template is the release's**, `chat_template.jinja` at the
  pinned commit, for text: `<s>`, `[SYSTEM_PROMPT]…[/SYSTEM_PROMPT]` for a
  system message, `[INST]…[/INST]` for a user's, the answer closed by `</s>`,
  messages of one role in a row joined by a blank line. Held to what
  transformers 5.27.0 renders and tokenizes from the release's own files on
  16 conversations (`tests/arch/ministral3_core_template.json`,
  `tests/control_tokens.rs`), and to what it renders and refuses on 1,965
  (`tests/arch/ministral3_template_table.json`, every conversation of one to
  three messages over six roles, each empty or not, and of four over
  system, user and assistant).
- **What that template refuses is refused**, a 400 with the template's
  reason in a fixed sentence, which names the roles the template takes and
  never the role it was given, before the model runs (`core_backend::core_try_chat_prompt`): a
  single message that is not a user's or a system's, an assistant turn with
  no text (an empty assistant message between two user ones, for one), a
  conversation that opens on a tool message or a role the template does not
  know, and a role its predecessor does not allow (a system message after
  an assistant's, a tool message after a user's or a system's). 1,518 of the
  1,965 conversations are refused, in the same words. A conversation that
  opens on an assistant message followed by a user's is written, as the
  template writes it. With three differences in what is written, all by
  choice:
  - **no default system message.** The release's template opens a chat that
    has no system message with its own, about 2,300 characters that state
    the day's date; the engine adds none, so a prompt follows from the
    request alone. A caller that wants one sends it as a `system` message.
    (The engine before x0ne Core added it, with the date left as a
    placeholder.)
  - a `developer` message is a user's turn; the release's template reads it
    as `system`, and what it refuses with one is refused all the same.
  - no tool: a `tool` message the template takes (after an assistant's) is
    a user's turn, and the template's tool markers are never written.
- **The release's tokenizer.json alone.** Its SHA-256 (`d5f60467…`, the
  catalog's) is checked at load, before the file is parsed
  (`core_backend::core_tokenizer_check`): no message can type a marker of
  the template with that file (`tests/control_tokens.rs`), and that is a
  property of the tokenizer, not of the markers being declared special; a
  byte-level tokenizer that reads a whole word from its vocabulary would
  read a typed `[/INST]` as the control token.
- **An answer ends on `</s>`**, which is never part of its text.
- **One request at a time.** A session config that names a batch is refused
  for this family: the blind batch serves Qwen3 dense only.

Measured on 2026-12-12 and 2026-12-13 on an RTX 5090 (32 GB), not on an H100
and in no TD. Since 2026-12-13 x0ne Core's quality gate of this model compares
each route of its engine with the same model in F32, transformers 5.27.0 on a
CPU, over a corpus of ten sequences: 24,735 positions, every logit kept at
5,798 of them, 1,024 past 16,384. Below 16,384 positions and past them, its
gates are the KL divergence's mean, median and 99th percentile, the share of
positions with the same top token and the perplexity, with a ceiling on any
position for the catastrophic only. Each is what transformers in BF16 shows
against F32 on the same positions (below 16,384: KL mean 1.2e-3, median
1.5e-4, 99th percentile 3.4e-3, the same top token at 97.1% of them), taken at
the upper edge of its sampling uncertainty and written before the engine ran
against them. **Every route passes every gate**: below 16,384 the prefill,
which computes the first token, has a KL median of 1.2e-5, a 99th percentile
of 1.3e-3 and the same top token at 99.7%; the decode and the session a served
answer takes, 1.3e-5, 1.2e-3 and 99.6%; past 16,384 the medians are 9.5e-6 and
1.1e-5. The engine is about ten times nearer F32 than transformers in BF16 is,
which rounds its logits where the engine keeps them in F32. The mean is not
the bulk: on the decode one position of a 3,818-token sequence, where the
model gives its own top token a probability of 0.55, is 4.1 nats from F32 (the
prefill is 0.03 from it there) and makes 71% of the mean, 1.2e-3; a single
position is not gated under the ceiling (5.0). Seven defects made on purpose
were run against those gates, each on the routes it reaches. Six were caught:
the rows of a prefill chunk rotated at its first position, plain RoPE's
frequencies, the prefill's scale without its log2(e) factor, two KV heads
swapped, the decode's window one key too long (by the share of the same top
token too, which the gate against BF16 missed), and the scale on q left at 1
past 16,384, by the gates of those positions alone. q and k stored by
truncation instead of rounding were not: against F32 the defect shows, the KL
median moving from 1.3e-5 to 1.8e-5 on the decode and from 1.2e-5 to 2.0e-5 on
the prefill, but gates set at what transformers in BF16 costs sit five to nine
times above it. Two checks added to x0ne Core on 2026-12-13 catch it, measured
on the same card on 2026-12-13 and 2026-12-14. A kernel test holds every BF16
value that kernel stores to the BF16 nearest the F32 it computed, ties to
even, to the last bit and with no tolerance, on 71,680 values, 5,512 of them
on an exact tie between two BF16 values and 6,080 one F32 step from one: the
truncation fails it, as do a store rounded up and a tie rounded away from
zero. And a regression gate, named as one, holds each route's KL median, below
16,384 and past it, to the value a recorded run of the engine gave, within
7.8%, which is how far apart the medians of the engine's four correct
computations are: the truncation moves the medians to 1.40 to 1.80 times the
recorded ones and fails it on the prefill and on the decode. That gate shows
that a build computes what the recorded build computed, not that either is
right; the kernel test is the one that says the stores are right. Through this
engine, the corpus fed as a server feeds it, below the 16,384 positions
served, passes the gates of those positions (KL mean 1.2e-3, median 1.3e-5,
99th percentile 1.2e-3, the same top token at 99.6%) (`ministral3_core_tests`,
run by hand with the model: `make core-gpu` runs the Qwen3 models alone), and
the question of x0ne Core's first reference is answered with the 32 tokens
x0ne Core gives, their ids compared. The arena was 28.02 GiB.
