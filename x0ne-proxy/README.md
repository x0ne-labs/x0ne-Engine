# x0ne proxy

Use x0ne's hosted models from your OpenAI client, with the checks made on your
own machine. Your client talks to `http://127.0.0.1:8627/v1`. The proxy checks
the hardware proof of x0ne's server, encrypts your question for that server,
and checks the answer before you see it.

You need Linux x86-64 and an x0ne API key. This is a preview.
The service is not end-to-end confidential yet ("What it does not do").

With `--chat`, the same address serves a chat page from the binary, for a
browser on your machine ("Chat in your browser").

The crate and its binary are named `x0ne-proxy`. It is a crate of x0ne
Engine's repository, next to the SDK (`x0ne-sdk`) it verifies with, under the
Apache License, Version 2.0 like it (`LICENSE`).

## Status

Preview, first released with x0ne Engine 0.2.0-beta.10, whose version number
it carries. It is not `x0ne-engine-proxy`, the relay that `x0ne cloud` runs.

- A release build has x0ne's release key and transparency log compiled in,
  through `x0ne-sdk`: the archive key with primary
  fingerprint `4ABAB3DA15976EB6054D030B2467A45BD3127429` and the log
  `x0ne.co/tlog/engine`. At start it checks each image reference of your pins,
  and exits on a refusal: `release: ... (code 99)` when the reference is not
  signed under that key, `(code 100)` when the log does not prove it.
- It is built from this repository's tree, with the `x0ne-sdk` crate next to
  it: the code that verifies a node is the SDK's, not a copy. Its tests run in
  x0ne Engine's CI (`make ci`), with and without `dev-node`.
- **The log held 5 entries on 2026-12-23** (tree size 5). Entry 4 records
  the SHA-256 of the reference of image x0ne-cvm 0.2.17, signed by the subkey
  `1054FEC1C2E322CA3F4B6D6930C53031996C1A89` of that key. A release build of
  this tree admits it from its pins, `pins/x0ne-cvm-0.2.17/`, with no network,
  on a clock set inside the 7 days of its log proof (`tests/release_pins.rs`).
  That proof ends on 2026-12-30 at 12:29 UTC: past its end the proxy needs a
  fresher proof from the gateway, or refuses to start ("The pins").
- **One request has been served by a release build of this tree**, on
  2026-12-23: the binary of sha256 `a127fe0f...f9f6c` sealed one question to
  `qwen3:8b` on a real node of image x0ne-cvm 0.2.17, a TD on Intel TDX with
  one NVIDIA H100, and verified the answer: 28 tokens in, 49 out. It is one
  request, of one model, and shows no more than that.
- The transparency log's two witnesses are run by x0ne, until independent
  witnesses cosign it and a later release pins them. They do not protect
  against x0ne itself.
- Earlier versions of x0ne proxy, built in the repository it came from, ran
  against real nodes, TDs on Intel TDX with an NVIDIA H100: a bench on
  2026-11-26 and a session on 2026-12-03, with `qwen3:8b` both times. Those
  two days and the request of 2026-12-23 are records: nothing in this
  repository replays them. The tests of this tree run against a fake relay
  and against development nodes on a **simulated** TDX platform, with a
  separate `dev-node` build that is not released and not confidential.
- The chat page has been driven in one browser, headless Chromium 145, and
  against a fake relay only (2026-12-10): a record of that day, which no test
  here replays. The page's tests read its three files as text.
- x0ne Engine's release workflow builds it (`scripts/proxy-release.sh`): the files, and how to check
  them, are below.
- x0ne Engine's README says "not end-to-end confidential yet". Nothing here
  changes that. Read "What it does not do" before you rely on anything.

Linux x86-64 only: one static binary, with no runtime dependency.

## Verify the download

x0ne proxy is released with x0ne Engine. A release of x0ne Engine holds its
three files, listed with x0ne Engine's own in that release's one
`SHA256SUMS`:

```
x0ne-proxy-x86_64-unknown-linux-musl.tar.gz          the binary, this README, the pins, proxy-pins.py, the licenses, its release notes
x0ne-proxy-x86_64-unknown-linux-musl-debug.tar.gz    the debug file of the binary
x0ne-proxy.cdx.json                                  SBOM, CycloneDX 1.5
SHA256SUMS                                           the release's list
SHA256SUMS.sig                                       the maintainer's signature of SHA256SUMS
```

`SHA256SUMS.sig` is an SSH signature of `SHA256SUMS`, in the namespace
`x0ne-engine-release`, made with the maintainer's key,
`SHA256:+8onkVcMPL3D/8vOL/xn5TrHLGWNYOKWbWIMwM+BPtE`: the key x0ne Engine's
`install.sh` pins for its own files. It is not the archive key the binary
pins for image references, and x0ne proxy has no list and no signature of its
own.

The check is x0ne Engine's: the block of `docs/install.md`, "Verify a release
by hand", with `asset=x0ne-proxy-x86_64-unknown-linux-musl.tar.gz`. That block
holds the key. As it is written, it downloads `SHA256SUMS` and its signature,
verifies the signature against the key and the list's first line against the
tag, and only then downloads the archive and checks it against the list,
under `set -eu`: a check that fails ends it. Take the block from a clone of this repository, not
from where you took the release: a key that comes with the download proves
nothing more than the download. Then, in the directory the block names:

```bash
tar -xzf x0ne-proxy-x86_64-unknown-linux-musl.tar.gz
cd x0ne-proxy-x86_64-unknown-linux-musl
./x0ne-proxy --version
sha256sum x0ne-proxy      # the "Binary sha256" of the release notes, in that directory
```

x0ne Engine's tests replay that block on x0ne Engine's own archive
(`ci/tests/installer.sh`), not on x0ne proxy's. The signature tells you that the holder of the maintainer's key signed the
list; to check the binary against the source, rebuild it ("Rebuild it
yourself").

The release key and the transparency log that image references are checked
against are compiled into the binary. A binary from another source proves
nothing, whatever it prints.

## Run it

If you started it with `x0ne chat` or `x0ne proxy`, this is done: once it says
READY, go to the first question below. To run the binary of the archive by
hand, you need three things:

- your x0ne API key in a file of mode 600, which its owner alone reads;
- a pins file: per model, the model's digest and the signed image reference
  of the node's image, with its signature and its log proof ("The pins"). The
  archive holds one for the service: `pins/x0ne-cvm-0.2.17/pins.toml`;
- the gateway's URL, `https://inference.x0ne.co`.

```bash
install -m 600 /dev/null x0ne.key && cat > x0ne.key
```

This command waits: paste the key, then press Enter and Ctrl-D. Then start the
proxy:

```bash
mkdir -p -m 700 ~/.x0ne-proxy
./x0ne-proxy --gateway https://inference.x0ne.co --key-file x0ne.key \
  --pins pins/x0ne-cvm-0.2.17/pins.toml --log-memory-dir ~/.x0ne-proxy
```

`install` puts a new, empty file of mode 600 in the place of `x0ne.key`. If it
cannot, `&&` stops there and the key is written nowhere. The key stays out of
the shell history. With `umask 077` alone, a file of that name that others
could read stays readable by them when the key is written into it (measured on
2026-12-22 and 2026-12-24).

The proxy verifies every pinned reference, says what each was admitted as,
then prints `x0ne-proxy: READY http://127.0.0.1:8627/v1`. If a reference is
refused it exits before it listens.

```
x0ne-proxy: gpt-oss:120b: reference admitted as a release: signed by 4ABAB3DA15976EB6054D030B2467A45BD3127429 (subkey 1054FEC1C2E322CA3F4B6D6930C53031996C1A89), shown in the log x0ne.co/tlog/engine, entry 4 of 5
```

A line that begins with `WARNING:` and says `REHEARSAL release` instead means
that this binary pins a rehearsal's key or log, not x0ne's: it is not a
release, and nothing it serves is confidential. The same is said in
`/v1/models` (`x0ne.release_kind`, `release` or `rehearsal`), in the header
`x0ne-warning`, in `x0ne_proxy.warning` of every answer, and on the chat page.

Ask a first question, from another terminal:

```bash
curl --noproxy '*' http://127.0.0.1:8627/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3:8b", "messages": [{"role": "user", "content": "Say hello."}]}'
```

The answer's `x0ne_proxy` field says what was verified. If the request is
refused, the error says why ("When a request is refused").

READY says that the pinned references verified, on this machine. It checks
neither your API key nor the gateway. Right after it the proxy asks the
gateway for the key of each pinned model's node, by a request it is to answer
without starting a node or billing anything (its rule: no test here holds it
to that), and verifies it: where the gateway gives it (a
session paid ahead whose node is ready, a node that always runs), your first
request does not wait for that verification, or only for what is left of it.
Otherwise, and whenever that fails, the key is verified at the first request
as before, and a refusal comes back as that request's error. With
`--key-max-age-secs 0` nothing is asked ahead: every request verifies its
node.

| Option | |
|---|---|
| `--key-file <file>` | The API key. A regular file that only its owner may read or write (`chmod 600`); a group or world permission is refused. The mode is read on the file once opened, and the key from that same opening. The key is never an argument. |
| `--pins <file>` | The pins file. Paths in it are relative to it. Unknown fields are refused. This or `--follow`, not both. |
| `--follow <service>` | Takes the images and the models of this service's last document in x0ne's log, as of the proxy's last reading. See "Following a service". |
| `--gateway <url>` | `https://`, the certificate checked against the public roots compiled in; no option turns that check off. `http://` is taken for an address of `127.0.0.0/8`, `[::1]` or `localhost` only, a development gateway; `localhost` is connected to as this machine, whatever a resolver says. A URL with a user, a password, a query or a fragment is refused. |
| `--listen <ip:port>` | `127.0.0.1:8627` by default. A loopback address only, with no exception: another machine comes in through an SSH tunnel or a reverse proxy of its own. |
| `--log-memory-dir <dir>` | Keeps the last transparency log checkpoint between runs. Without it, a log rolled back between two runs is not noticed. With `--follow`, it also keeps how far the log was read and which document it named. The proxy does not create the directory: make it first, mode 700 (`mkdir -p -m 700`). |
| `--local-token-file <file>` | Local clients must send this token as their API key; the chat page asks you for it. 16 characters at least, without a space (`openssl rand -hex 16` makes one). Same mode rule as the key file. |
| `--key-max-age-secs <s>` | How long, at most, a verified node key is reused: 300 by default, 86400 at most, `0` verifies the node for every request. It comes before `key_max_age_secs` in the pins file. See "What it does for every request". |
| `--retry-guard on\|off` | `on` by default: an OpenAI client's automatic retry that carries no `Idempotency-Key` is refused ("One Idempotency-Key per call"). `off` lets it through as a new request, which may be billed again. |
| `--accept-across-callers` | Takes a node that computes your requests in the same steps as other callers'. Off by default. It takes no value. See "A node that serves several requests at once". |
| `--tcb transparent\|strict` | `transparent` by default: a node is accepted on Intel's `standard` collateral, and every answer names Intel's latest (`early`) verdict (`x0ne_proxy.verified.tcb`) or warns that it is missing (`x0ne_proxy.verified.tcb_warning`, the `x0ne-tcb-warning` header). `strict` refuses a node Intel's latest collateral does not accept, a forged or withheld one included. |

### The pins

`pins/x0ne-cvm-0.2.17/pins.toml` pins `gpt-oss:120b`, `ministral3:14b`,
`qwen3:14b`, `qwen3:32b` and `qwen3:8b` on image x0ne-cvm 0.2.17 and machine
type `a3-highgpu-1g`: the reference, its signature and its log proof as x0ne's
chat page served them on 2026-12-23 (`pins.json`, sha256 `8776d207...573a`).
For another image, write the same files from the `pins.json` the page serves
now, with `proxy-pins.py`. It is beside this file in the release archive, and
in `x0ne-proxy/scripts/` in the repository; it needs Python 3.6 or later and
nothing else:

```bash
curl -fsS -o pins.json https://x0ne.ai/chat/seal/pins.json
python3 -I proxy-pins.py pins.json my-pins     # a new directory
```

With `--log-memory-dir`, the proxy remembers the last state of the log it
verified. When the log has grown, it starts only with a proof that the earlier
entries did not change. It asks the gateway for that proof, without your API
key, and verifies it. If the gateway gives none, or one that does not verify,
the proxy refuses, say with `the log grew from 5 to 6: a consistency proof from
5 is required, none was given`. To give it the proof yourself, take the one
from the first number of that sentence, 5 here, and write the pins with it:

```bash
curl -fsS -o log-from-5 https://inference.x0ne.co/tlog/engine/consistency/5
python3 -I proxy-pins.py pins.json new-pins \
  --consistency log-from-5 --log-memory-dir ~/.x0ne-proxy
```

Then start the proxy twice, in this order, with your other options. If some
models are kept at another size, `proxy-pins.py` says `Update each
older checkpoint first` in the place of `Two starts`: repeat the first start
for each older size with its own proof, then do the second.

1. With `--pins new-pins/pins-once.toml`, for one start only. At READY the
   proxy has kept the log's new checkpoint: stop it. These pins may not name
   all your models.
2. With `--pins new-pins/pins.toml`, this time and from then on.

Emptying the directory would work too, but the proxy would then not notice a
log that went back behind the checkpoint you erased.

For any pins:

- The image must be x0ne-cvm 0.2.17 or later: this version requires NVIDIA's
  verdict on a node's GPU in claims 4.0, which the nodes of the images before
  do not carry. With their pins the proxy refuses the node, before the
  question is sealed.
- The proxy verifies the reference's signature and its log proof, whoever
  wrote the files. The model's digest and the choice of the image are not
  signed: they are what you pin ("What it does not do", "The pins are yours").
- A log proof is taken for 7 days after its witnesses cosigned it: the one of
  `pins/x0ne-cvm-0.2.17/` was cosigned on 2026-12-23 at 12:29 UTC. From a day
  before its end the proxy asks the gateway for a fresher proof of the same
  reference and verifies it as it does the pinned one. Past that end and
  without one, it refuses to start or, when it runs, refuses the question,
  with `(code 100)`, and says to write new pins. That refresh is tested
  against a gateway double only, never against `inference.x0ne.co`. If the log
  has grown since the pinned proof, the fresher one is taken only with the
  log's consistency proof, asked and verified in the same way: tried once
  against `inference.x0ne.co`, on 2026-12-24, by a proxy that had run on the
  pins of x0ne-cvm 0.2.15.
- `pins.example.toml` shows every field.

### Following a service

`--follow <service>`, in the place of `--pins`, takes the images and the
models from a document that x0ne signs for that service and names in its log,
and from the next one once the log names it: a new image or a new model then
asks nothing of you.
**On 2026-12-24 x0ne's log holds no such document: until it does, use
`--pins`.**

```bash
service=x0ne.co/service/inference
./x0ne-proxy --gateway https://inference.x0ne.co --key-file x0ne.key \
  --follow "$service" --log-memory-dir ~/.x0ne-proxy
```

What the proxy does with it:

- At its start, then each day at least, it reads the transparency log from
  where it stopped, every entry, up to a checkpoint that the log's two
  witnesses cosigned in the last three days. The last entry of the service
  names the document it goes by. The gateway serves the log, the document and
  the references; it is asked for them without your API key.
- It checks the document's signature, under the archive key compiled in, and
  that it is the one the log names, for this service and under this number.
  Each image's reference is then verified as a pinned one is: its signature
  and its log proof.
- It accepts a node on any image the document lists, on the machine types it
  lists for it. An image that the next document no longer lists is withdrawn:
  the key of its node is forgotten and nothing more is sealed to it.
- A node on an image, or a question for a model, that the document does not
  name has the log read again, once a minute at most.
- It says on stderr which document it follows, with its images, then a line
  for each model with the start of its digest. A later document may give a
  model other weights under the same name: a new line shows it.

When it does not answer:

- No checkpoint of the last three days: every question is refused with the
  code `pins_not_current`, before the node is asked for a key, until the log
  is read again. A proxy started while the gateway is away starts, and
  refuses the same way.
- The gateway says to come back later (HTTP 429 or 503): this stops no start.
  The proxy asks again by itself after 60 to 90 seconds, a time drawn each
  time. Until then it accepts nothing without the document that the log it
  read names last, and no image whose reference it lacks. An image's log proof
  is asked for once more, one to three seconds later. A question that still
  lacks it is refused with HTTP 503 and the code `gateway_busy`, before the
  node is asked for a key, and the next question asks for it again.
- A log gone back behind what was read, or that no longer holds it, is one the
  proxy does not read: while it runs, the document it has stays good until
  those three days end; at a start, every question is refused. From one start
  to the next, only `--log-memory-dir` tells: without it the proxy says at its
  start that it cannot.
- The log names no document for the service, or names one that the gateway
  otherwise does not give or that does not verify: the proxy does not start.
  While it runs, it refuses every question with `pins_not_current`.

What it leaves to trust:

- **x0ne chooses, not you.** With `--pins` you name the image and the digest;
  with `--follow` whoever holds the archive key does. The log keeps the hash of
  each choice, in order: it does not judge it.
- **A withdrawal is not seen at once**: an image that x0ne withdraws is still
  accepted until the proxy reads the log again, a day later at most. A gateway
  that keeps serving the log as it was holds the proxy on the document before
  for three days at most after the witnesses cosigned that log.
- The log's two witnesses are run by x0ne, which could show one user another
  history than the rest.

This is tested against a gateway double, on a log and with documents signed
by TEST keys, and with the evidence of one recorded node of a simulated
platform. It has not been run against `inference.x0ne.co`.

## Use it from the openai Python package

On Debian 13, Debian's package (openai 1.69.0) installs it:

```bash
sudo apt install python3-openai
```

Elsewhere, install the `openai` package in a virtual environment: Debian 13's
`pip` refuses to install into the system's Python.

```python
from uuid import uuid4

from openai import DefaultHttpxClient, OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8627/v1",
    api_key="unused",
    http_client=DefaultHttpxClient(trust_env=False),  # no proxy taken from the environment
)
answer = client.chat.completions.create(
    model="qwen3:8b",
    messages=[{"role": "user", "content": "..."}],
    extra_headers={"Idempotency-Key": str(uuid4())},  # one random value per call
)
print(answer.choices[0].message.content)
print(answer.usage)                      # the token counts the TD signed
print(answer.model_extra["x0ne_proxy"])  # what was verified for this answer
```

`api_key` is ignored unless the proxy runs with `--local-token-file`; it must
then be that token. Your x0ne API key never goes into the client.

Between your client and the proxy the question is clear text. An HTTP client
that takes `HTTP_PROXY`, `ALL_PROXY` or their lowercase forms from the
environment sends a request for `127.0.0.1` to that proxy, the question with
it, unless `NO_PROXY` exempts the address: curl 7.88.1 did, measured on
2026-12-22. `trust_env=False` (the openai package) and `--noproxy '*'` (curl) turn that off
for the client that carries them. The curl form was run. The Python form was
run on 2026-12-24 with openai 3.26.1, against a development build of the proxy
and a simulated node, not a real model: it answered, and what it does with a
proxy of the environment was not measured.

### One Idempotency-Key per call

The openai package resends a call on its own when it times out or loses the
connection, and on a 408, 409, 429 or 5xx unless told not to: twice by
default, the same question. Through the proxy, a resending is a new request
unless the call names itself: if the first one ran (your client gave up
waiting, the node did not), both are billed.

Name each call with a random `Idempotency-Key`, as above. The openai package
sends the header again with each of its retries (openai-python 3.36.0
`openai/_base_client.py`, lines 1127 to 1143 and 532 to 534; openai-node
4.104.0 `core.js`, the per-request option `{ headers: { 'Idempotency-Key':
randomUUID() } }`, lines 219, 264 and 452; both read, not run here). The proxy
derives the request's reference from it, so every sending of the call carries
the same reference, however long after and whichever proxy process sends it.
The rest is the gateway's. When it refuses a reference as one it has seen,
the proxy gives your client a `409 already_sent` ("already sent; billed once
at most"), which your client does not resend. That a reference is billed
once is the service's rule: the tests of this repository hold the proxy's
part against a double, and none holds a gateway to what it bills. A `409` is
not promised to every second sending: one whose first try stopped before
anything was sent may be answered.

- The key is 1 to 255 characters of visible ASCII, no space, given once;
  anything else is refused with a `400` before anything is sent.
- Use a random value (a UUID). The proxy never sends the header to the
  gateway, but the gateway can check a guess of it: a key built from a user
  id or a counter lets it link your calls.
- One key, one call: the same key with another question carries the same
  reference, and is refused as a duplicate once the first was sent.
- The answer is not kept. If your client gave up on a call that then ran, the
  retry gets the `409`, not the answer; that the call is billed once is the
  gateway's part, above. Ask again under a new key: that is a new call.
- Sealing does not depend on the key: every sending is sealed afresh.

Without an `Idempotency-Key`, set `max_retries=0`
(`OpenAI(..., max_retries=0)`). The proxy refuses a resending the openai
package marks as one (`x-stainless-retry-count`) when it names no call: `400
retry_without_idempotency_key`, nothing sent. That includes the package's
retry of a refusal from before anything was sent (`503 node_starting`, for
instance), which was sent again before: with `max_retries=0` your client gets
that first error itself and asks again when it chooses.

Whether Debian's openai 1.69.0 marks its retries was not checked. A client that does not mark its retries
(curl, other SDKs, LiteLLM's `num_retries`, a router's fallbacks, your own
loop) and sends no `Idempotency-Key` is not protected: each resending is a new
request and may be billed beside the first. Give such a caller its own key per
call, the same across its retries, or do not resend a question whose outcome
is unknown.

With curl:

```bash
curl --noproxy '*' http://127.0.0.1:8627/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3:8b", "messages": [{"role": "user", "content": "..."}]}'
```

`stream=True` works, but it is not incremental: the proxy waits for the whole
answer, verifies it, then sends it as one chunk of text. No token of an answer
is sent to the client before the answer verified. An error is not an answer:
it may carry the gateway's own words, which nothing verifies ("When a request
is refused").

## Chat in your browser

The binary holds a small chat page. With `--chat` it serves it at `/` on the
address it listens on; without it, the address serves the API alone and `/`
is refused like any path the API does not serve. Start the proxy as in "Run
it", with `--chat`; it names the page before READY:

```
x0ne-proxy: chat in your browser at http://127.0.0.1:8627/ (the page is in this binary)
x0ne-proxy: READY http://127.0.0.1:8627/v1
```

Open that address in a browser on the same machine. The proxy opens no
browser itself.

- **Where the page comes from.** Three files compiled into the binary
  (`chat/`: the page, its style, its script). While the proxy you started is
  what listens on that address, no other server sends any part of it: it is
  the release you verified, as the rest of the binary is. One exception is
  your browser's: a page another program served from this same address before
  may have left a service worker there, which can answer in the proxy's
  place. If one did, clear the browser's data for the address first.
- **What it talks to.** The proxy, on the page's own address, and nothing
  else: `GET /v1/models` and `POST /v1/chat/completions`. Its
  `Content-Security-Policy` allows this origin's script, style and requests
  only: no image, no font, no frame, no other address. The proxy verifies the
  node, seals each message and checks each answer as for every client; under
  each answer the page shows what the proxy verified. What the gateway said
  without a signature is not verified, wherever the page shows it ("Unsigned
  fields").
- **An answer comes whole**, once the proxy has verified it. Nothing is shown
  while the node generates, and an answer that does not verify is not shown.
- **Nothing is kept.** The conversation is in the page's memory: a reload
  loses all of it, "New chat" drops the messages and their keys. The page
  writes nothing in the browser, no cookie and no storage.
- **With `--local-token-file`** the page asks for the token: paste it. It is
  held in the page's memory, sent to the page's own address alone, and asked
  again after a reload. The page's three files are served without it: they hold no secret.
- **What it asks of the model.** Sampling at temperature 0.7 and top_p 0.8,
  at most 4096 tokens an answer, and one `Idempotency-Key` per message.
- **"send again".** A message that got no answer can be sent again from its
  button: the same messages under the same `Idempotency-Key`, so the gateway
  sees one reference for the call ("One Idempotency-Key per call" says what
  that is worth). If its first sending ran, the page shows the proxy's `409
  already_sent`, not the answer. Written again in the box, the message is a
  new call, under a new key.
- **A tab outlives the proxy.** The page talks to its own address, not to a
  process. Once the proxy has stopped, a program of this machine that listens
  on that address next receives what an open tab sends: your messages, and
  the local token if you use one. It can answer in the proxy's shape, and the
  page would show that answer as verified. The page cannot tell one process
  from another, and a local token does not help: the page gives it to whoever
  listens there. Close the tab when you stop the proxy, and open the page
  again from the proxy you started.

Read "What it does not do": your browser is one more program that holds the
text.

## Your usage

```bash
curl --noproxy '*' http://127.0.0.1:8627/v1/usage
```

The proxy asks the gateway with your API key and passes on what it answers,
read as JSON and written again with the secrets this process holds struck
out: this month's requests and token counts, in all, per model and per day,
your plan's limits and when they reset, and the billed lines the gateway
lists (the newest 1 000 of a month at most), each with the usage record it
gives for it. `?month=YYYY-MM` reads another month. The proxy checks none of
it, not a signature, not a sum, not that the list is whole, and says so in
the header `x0ne-proxy: from the gateway; not verified`.

## When a request is refused

For a refusal of the proxy's own, the error's message says what happened in
one sentence, then gives the detail and its code. Two refusals say what to do
before the detail: the one below, and the one of a log proof that is too old.

```
x0ne-proxy could not verify that the node runs the image your pins name; the question was not sent. Sending it again is unlikely to help. If x0ne has announced a new image, write its pins and restart x0ne-proxy. If not, stop here and tell x0ne (verify_key: measurement: … (code 65))
```

The proxy says this each time the check of the node's measurements fails
(`measurement` in the detail). Another image fails it. So does a boot log that
the proxy cannot read, or Google's firmware evidence when it is missing. Your
question is not sent in any of these cases.

A refusal of the gateway (a refused API key, a failed payment, a node that is
starting) comes back with the gateway's HTTP status, and with its `code` when
the proxy lists it (`invalid_api_key`, `payment_failed`, `node_starting`…);
another code is said as `unlisted_code`. Its message is the gateway's and
nothing verifies it: the proxy strikes out the secrets it holds, writes
control characters as their code points and cuts it at a bound.

The header `x0ne-proxy-relayed` says who wrote a refusal the proxy hands on:
`from the gateway; not verified`, or `from the node, sealed; no receipt` for
the node's own, opened from its sealed envelope. A refusal in the proxy's
words carries none. Every answer of the proxy, whoever wrote it, carries
`X-Content-Type-Options: nosniff`.

## What it does for every request

1. Takes the node's key it verified earlier, while that key holds (below).
   Otherwise it draws a nonce, fetches the TD's key document quoted over that
   nonce and its collateral from the gateway, and runs `x0ne_sdk::attest::verify_key`
   against the pinned reference: quote chain, TCB, measurements, event log,
   launch endorsement, session configuration. The attested session must serve
   the model asked. These two requests carry your API key and no question. The
   gateway receives the key whole ("Metadata is visible"); the certificate
   check keeps it from a server that holds no certificate for the name in
   `--gateway`.
2. Seals the question to the verified key, with a reference of this request
   inside it.
3. Posts the sealed bytes to `/v2/e2e/chat` under the `--gateway` URL. Its
   code names no plain route of the gateway and falls back to none; a
   `--gateway` URL that holds a path of its own decides what that address is.
4. Opens the answer and checks its receipt: signed by the session key the quote
   bound, over the text returned, for the pinned model digest, and for this
   request's reference.
5. Checks the usage record the gateway bills on: same key, same receipt, same
   counts, same reference.
6. Returns the answer in OpenAI's shape. `usage` holds the signed counts,
   `x0ne` the TD's receipt, `x0ne_proxy` what was verified.

A step that fails returns an error and no text. The proxy's own refusal of a
step is a `502`, type `x0ne_proxy_refusal`; a request it does not take gets
a `4xx` of its own (`400`, `401`, `403`, `404`, `405`, `413`, `415`); a refusal of the
gateway keeps the gateway's status (`401`, `409`, `429`, `503`…). A key that does not verify stops before the question is
sealed or sent: the two reads of step 1 have carried your API key by then.

A verified key is reused until the first of: `--key-max-age-secs` after its
verification (300 s by default, on the wall clock and on a monotonic clock),
its session's end less 60 s, the expiry of NVIDIA's verdict on the GPUs that
came with it, and the first deadline of the collateral and certificates it was
accepted on (nextUpdate of Intel's TCB info, QE identity and CRLs, their age,
the certificates' notAfter, the OCSP of NVIDIA's signing chain under
`required`): past those, the key is not used at all. A deadline the policy
accepts past (a stale OCSP `good` under `transparent`, Intel's rated `early`
collateral) only stops the reuse: the key serves the request that verified it,
and the next one verifies again. Under `required`, the certificates of the
stapled OCSP responses are among the deadlines past which the key is not used;
under `transparent` they only stop the reuse. A deadline that does not read
gives a log line naming the part, never its content: if it is one the key is
held to, the key is used for nothing and the request is refused before
anything is sealed; otherwise it means no reuse, and the key is held to every
deadline that did read. The reference is admitted and the evidence judged
at the time read once the documents arrived. The window is checked again when
the question is sealed. Requests that arrive at once without a key share
one verification. Every request still has its own reference (two sendings
under one `Idempotency-Key` share theirs), receipt check
and usage-record check, and `x0ne_proxy.verified` says when its key was
verified (`verified_at_unix`), until when it is reused (`valid_until_unix`)
and until when its evidence holds (`evidence_until_unix`).

### A node that serves several requests at once

A node may compute several requests in one step. By default x0ne-proxy takes
such a node only if the node groups requests by a secret sealed inside them,
and refuses any other kind of batch. x0ne-proxy draws that secret: 32 random
bytes for each start of a node, kept in memory, never written or logged. Your
requests can then run together, and none runs with a request that carries
another secret.

People who share one x0ne-proxy share its secret, so their requests can run
together. No one gets another's text, but the time an answer takes can tell
one of them that others are asking too. To keep them apart, run one
x0ne-proxy for each person.

With `--accept-across-callers`, x0ne-proxy also takes a node that computes
your requests in the same steps as other people's. Each request and each
answer is sealed apart. Inside the node, the separation between people is
software, not hardware. The time your answer takes can tell you that other
requests run and, in part, how long their texts are; theirs can tell them the
same of yours. One x0ne-proxy has one of the node's four lanes at most, its
waiting requests included: one more gets a 503, which x0ne-proxy does not send
again. The node also has few places for streams, and one that is turned down
holds its place for a moment: someone who opens them without end can leave you
none. Every answer's receipt must say that the node works this
way.

Once x0ne serves image x0ne-cvm 0.2.19, the node of the free trial on
https://x0ne.ai may compute the requests of up to four people in the same
steps. For now, this is for the free trial only. Requests from paying
customers are never computed together: they take turns.

The proxy sends a question again only when none of it left: a connection to
the gateway that fails before any byte is sent (a name that does not resolve,
a connection refused, a TLS handshake refused) is tried twice more at most,
the same sealed bytes, after 250 and 500 ms, and not once the window of the
key they are sealed to has closed; then the error comes back with
`x-should-retry: false`. Once the sealed request has left,
whether the node ran it cannot be known from here: the gateway is not trusted,
and may have kept an answer whatever it says next. So every error answer from
then on carries `x-should-retry: false` and no `Retry-After`, which keeps
OpenAI's SDKs from resending it on their own (they retry a 408, 409, 429 and
every 5xx otherwise, as a new request). The gateway's status is kept, and its
error code when the proxy lists it (`429`, `503 queue_full`, ...); its
message is followed by the proxy's: outcome unknown, not resent, and a retry is a new request that may be
billed separately. When the node refuses the sealed request before answering
(a node that restarted holds another key; another node of the model holds its
own), the proxy forgets the key and answers `502`, code
`node_refused_sealed_request`; the next request verifies the node again. Each
such request's reference is in the answer (header `x0ne-proxy-not-resent`) and
in the log, `outcome unknown, not resent ref=<64 hex>`; a duplicate is logged
in other words, `already sent under its Idempotency-Key`. That local record
is what you hold to dispute a bill for it. An error before anything was sent (a
key that does not verify, a node that is starting) is unchanged, and your
client may retry it.

## What it does not do

- **It does not make the service end-to-end confidential.** The TD reads the
  question and the answer while it computes. What a TD on TDX hides from its
  host and what it does not (side channels, physical access, the GPU's own
  evidence) is x0ne Engine's threat model, unchanged by this proxy.
- **Metadata is visible.** The gateway receives your API key whole, its secret
  included (the bearer of the sealed requests, of the key and collateral reads
  and of `/v1/usage`; `GET /healthz`, the log, its proofs and the signed documents go without it: a
  gateway that keeps it can spend your allowance), and sees the model, the times, the sizes of the sealed
  messages (in buckets) and the token counts.
- **Your machine is not protected.** Between your client and the proxy the
  question and the answer are clear text over loopback HTTP, and in both
  processes' memory. The proxy answers every local process and every local
  user: each can spend your quota. `--local-token-file` asks them for a token.
  The `Host` check, the `Origin` check and the JSON content type keep a web
  page of another origin from reading the proxy's answers and from posting a
  chat through your browser. They do not stop every request: a page can make
  your browser send a `GET` that carries no `Origin`, `/v1/usage` for one,
  which the proxy serves when it asks no local token; the page cannot read
  the answer, and the gateway was asked all the same. None of this protects
  against the machine's administrator or malware on it.
- **The chat page is one of those clients.** Between the browser's tab and the
  proxy the text is clear over loopback HTTP, and it is in the browser's
  memory: the browser, and an extension you let read every page, hold it.
  The page cannot tell which process answers at its address: after the proxy
  stops, another program of this machine can take the address, receive what
  an open tab sends and be shown as verified ("Chat in your browser", "A tab
  outlives the proxy"). A local token does not protect against that.
- **The pins are yours**, unless you follow a service ("Following a service").
  A wrong reference refuses every request. A reference
  of another image signed under the release key and present in the log would
  be accepted: the proxy checks that a node runs the image you pinned, not
  that the image is the right one.
- **Unsigned fields.** `finish_reason`, `id`, `created`, the model's name and
  `x0ne_proxy.gateway_says` are not signed. The text, the model digest, the
  token counts, the decoding and the reference are.
- **A refused answer can still be billed.** The gateway bills on the usage
  record before the proxy opens the answer.
- **Three routes.** Chat completions, the list of pinned models, and your
  usage as the gateway gives it. No embeddings, no Responses API, no files,
  no audio. The chat page sends text only.
- **Tool calls** are read for the Qwen3 models, in an answer that verified. This
  engine has not run tools with a model's weights yet, and Qwen3-8B loses some
  calls whose code holds an apostrophe
  ([docs/limitations.md](https://github.com/x0ne-labs/x0ne-Engine/blob/main/docs/limitations.md#qwen3-8b-often-breaks-an-apostrophe-in-code)). The proxy runs no tool, and does
  not check a call's arguments against the tool's schema: your program does
  ([docs/api.md](https://github.com/x0ne-labs/x0ne-Engine/blob/main/docs/api.md#tool-calls)).
- **Intel's latest verdict can be withheld.** By default (`--tcb transparent`)
  a node is accepted on Intel's `standard` collateral. The gateway relays
  Intel's latest (`early`) collateral too, and whoever relays it can withhold
  it whole, or change its TCB info so that its signature no longer verifies
  (the two cases measured, 2026-12-12): the proxy still accepts the node, and
  says that the latest verdict is missing in
  `x0ne_proxy.verified.tcb_warning`, in the `x0ne-tcb-warning` header of each
  answer (a refusal after the sealed question left included) and in its log.
  Some other alterations are refused instead, read in the SDK and not run: a
  latest collateral relayed in part, or whose signer certificate does not read
  or is not issued by Intel's root. One that keeps its signer and loses the
  rest of its chain is accepted with the warning. A warning stops nothing:
  `--tcb strict` refuses such a node, and any node Intel's latest collateral
  rates out of date.
- **A revocation is seen at the next verification, once it is relayed.** While
  a key is reused, a change Intel or NVIDIA publishes about the node (a TCB
  recovery, a revocation, another verdict on its GPUs) is seen up to
  `--key-max-age-secs` later, on top of the day the SDK already accepts Intel's
  relayed collateral for, and of the root CA's CRL, accepted until its
  `nextUpdate` (a year on the CRL of 2026-02-26). "Latest" names Intel's
  `early` channel as the gateway relays it, not Intel's last publication: a
  gateway that keeps relaying an earlier admissible document leaves no
  warning, under `strict` too. `--key-max-age-secs 0` verifies the node for every request.
- **No retry of a refusal.** A node that is starting answers `503` with
  `Retry-After` before anything is sealed, passed to your client. No question
  whose bytes may have left is sent twice by the proxy. Your client's own
  retry carries the same reference, which the gateway is to bill once, only
  when the call has an `Idempotency-Key` ("One Idempotency-Key per call"); without one it is
  a new request and may be billed beside the first. The proxy refuses the
  openai package's marked retry that names no call, not that of a client
  which does not say it is one.
- **Several nodes for one model.** A request carries no affinity to the node
  whose key was verified: one that reaches another node is refused, answered
  with a `502` your client does not resend, and not resent. A limit of this
  version.
- **No update of a pins file.** When the node's image changes, each request that verifies
  the node is refused, and that question is neither sealed nor sent. When the
  verifier's refusal is the measurement's, the `502` says `x0ne-proxy could
  not verify that the node runs the image your pins name; the question was
  not sent` (held by tests
  against a double and against a node of another image on the simulated
  platform), then what to do; a verification or a transport that fails
  otherwise says its own sentence. If x0ne has announced a new image, write
  its pins from the `pins.json` x0ne's chat page serves ("The pins") and
  restart the proxy on them. If not, stop there and tell x0ne.
- **Outbound HTTP proxies are ignored** (`HTTPS_PROXY` and its kin), and no
  redirect is followed.

## What it logs

A line on stderr for a request the proxy takes up: the time, the model, the
HTTP status and the outcome. A request turned away before that (a `Host` or
a token it does not take, a path it does not serve) may leave none, and a
call sent again leaves a line each time. A refusal of the gateway is logged with its error code
(`not served by the gateway: invalid_api_key`), a key that does not verify
with its one-sentence reason, an answer shown with the signed token counts
and the first 16 hex digits of the request's reference, and an error after
the sealed request left (its node's refusal among them) as `outcome unknown,
not resent`, with its whole reference. The proxy writes neither the question
nor the answer. The API key, its secret half and the local token are struck
out of a line before it is written, in the gateway's and the node's words
too (`src/say.rs`, `tests/secrets_stay_in.rs`): a secret this process does
not hold, or one written in another form, is not recognised.
Nothing is written to disk except the log memory, when `--log-memory-dir` is
given (a file made with mode 600).

## What is in the binary

The client's end only: the crate depends on no crate of the gateway. A test
fails if its dependency tree reaches one or if the binary holds one of the
strings `forbidden-strings.txt` lists (`tests/no_gateway_code.rs`): known
names, whose absence is all it proves. The SBOM of a
release lists the crates compiled into the binary or run to build it.

The chat page is in it too: the three files of `chat/`, as text. A test fails
if one of them names another address, or uses one of the ways it lists to keep
something in the browser or to make markup from a string
(`tests/chat_page.rs`): a search of their text, not a run in a browser.

## Rebuild it yourself

`scripts/proxy-release.sh` makes the release files from a commit, in a clone
of this repository, with podman (`CONTAINER=docker` for Docker):

```bash
scripts/proxy-release.sh /tmp/x0ne-proxy-files <commit>     # a directory that does not exist yet
```

It exports the commit and builds x0ne proxy from it twice, in two different
directories: for `x86_64-unknown-linux-musl`, statically linked, without
`dev-node`, in an image of Rust on Alpine named by digest, on the crates
`Cargo.lock` names (a directory of them given in `X0NE_VENDOR` is trusted as
it is). One step has a network, the first, which fetches those
crates; the builds have none. It strips both binaries and refuses, leaving
no file in the directory you named, when they or their debug files differ by
a byte, when the binary asks for a loader or a library, when a copy of it
says another version, when a file it packs is a symbolic link, and when the
binary holds a string it searches for: those of `forbidden-strings.txt`, a
fixed list of build paths, this machine's name and its own directories.
Otherwise it writes the archive, the debug archive, the SBOM and
`x0ne-proxy.sha256`, once the binary read back from the archive has the
sha256 taken before it was run, and ends on `NOT SIGNED, NOT PUBLISHED`: it
signs nothing. These are searches for what they name: they do not prove
that the binary holds nothing else of the machine that built it.

It prints the binary's sha256 (`proxy-pack: x0ne-proxy <version>, sha256
...`) and writes it in `x0ne-proxy.sha256`: compare it with the sha256 of the
binary you downloaded.

The release workflow runs the same script on two runners and compares their
files: with one that differs, there is no release.

Without containers, from a clone, a build that pins x0ne's release key and
transparency log, without `dev-node`:

```bash
cargo build --release --locked -p x0ne-proxy
```

It is not the static binary of a release, and it proves only what its tests
prove.
