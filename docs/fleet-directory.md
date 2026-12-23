# The fleet directory: x0ne-fleet/directory/v1

Status: the format is frozen on 2026-11-19. x0ne-sdk reads and checks a
directory (`x0ne_sdk::fleet::Directory::parse`), chooses a TD from it and
reads the gateway's answers below (`fleet::Selector`, `fleet::classify`;
[How x0ne-sdk chooses a TD](#how-x0ne-sdk-chooses-a-td)). Tested against
simulated TDs behind a simulated gateway, never against a real fleet.
Nothing here changes what the README says: the product is not end-to-end
confidential today.

## What it is

A gateway in front of several TDs that serve one model publishes the list
of them: an id, a state and a load for each. The list is hints only. It is
not authenticated and carries no attestation: whoever serves it can list a
TD that does not exist, leave one out, or give a false state or load.

The client uses the directory only to choose which TD to ask for evidence.
It then fetches that TD's key document under a nonce it draws itself
(`e2e/key?nonce=` below) and verifies it with `attest::verify_key`
([sdk-e2e.md](sdk-e2e.md)) before it seals anything to that TD. Each TD is
verified under the client's own nonce; no proof is published in advance,
since a proof under a nonce the client did not draw would not show that the
TD answered now. A false directory can send a client to a TD that is busy,
draining or absent, which costs availability. It cannot make the client
seal to a TD the client did not verify.

The gateway sees the model the directory is for, the TD the client
chooses, and the sizes and timing of what the client sends and receives.

## The document

```json
{
  "schema": "x0ne-fleet/directory/v1",
  "model": "<catalogue name>",
  "issued_at_unix": 1763500000,
  "expires_at_unix": 1763500300,
  "tds": [
    {"id": "td-a1", "state": "ready", "load": 0},
    {"id": "td-b2", "state": "draining", "load": 1000}
  ]
}
```

Exactly these fields, at both levels: a field added, missing or repeated
is refused. Each rule below refuses the whole directory; nothing in a
refused directory is used.

| What | Rule |
|---|---|
| the bytes | at most 65536 (64 KiB, `fleet::MAX_DIRECTORY_BYTES`), checked before parsing |
| `schema` | `x0ne-fleet/directory/v1` (`fleet::DIRECTORY_SCHEMA`) |
| `model` | a string: the catalogue name of the model the listed TDs serve, a hint like the rest; no bound of its own but the 64 KiB; the client compares it with the model it asks for |
| `issued_at_unix`, `expires_at_unix` | unsigned integers, seconds since the Unix epoch; `expires_at_unix` after `issued_at_unix`, and `expires_at_unix - issued_at_unix <= 300` (`fleet::MAX_DIRECTORY_TTL_SECS`) |
| the caller's clock | `now < expires_at_unix`; x0ne-sdk reads no clock, the caller passes `now`; `issued_at_unix` is not compared with `now` |
| `tds` | at most 256 entries (`fleet::MAX_TDS`); an empty list is accepted |
| `id` | matches `^[a-z0-9][a-z0-9-]{0,62}$` (1 to 63 characters), and is unique in the list |
| `state` | `ready` or `draining` |
| `load` | an integer from 0 to 1000 (`fleet::MAX_LOAD`) |

## The paths to one TD

A request to one TD of the directory goes through the gateway under that
TD's id:

```
/v2/fleet/td/<id>/<rest>
```

with `<rest>` one of:

| `<rest>` | |
|---|---|
| `e2e/key?nonce=<64 lowercase hex>` | the TD's key document, under the client's nonce |
| `e2e/collateral` | the collateral the key document is judged on |
| `e2e/chat` | a sealed question and its sealed answer |
| `model-key/recipient?nonce=<64 lowercase hex>` | the TD's recipient key for a model key, under the client's nonce |
| `model-key` | a wrapped model key |

`<rest>` is the path the same request has without a gateway, `/v2/<rest>`,
on the TD or on its carrier ([sdk-e2e.md](sdk-e2e.md),
[model-key.md](model-key.md)). There is no path to NVIDIA's NRAS: the TD
calls NRAS itself, and its key document carries the answer
([sdk-e2e.md](sdk-e2e.md)).

## The gateway's answers

Besides the TD's own answers, the gateway may answer a request under
`/v2/fleet/td/<id>/` with one of these, exactly:

| Status | Body |
|---|---|
| 409 | `{"error":"td_draining","td":"<id>"}` |
| 404 | `{"error":"td_unknown","td":"<id>"}` |
| 429 | `{"error":"rate_limited","retry_after_s":N}`, N an integer from 1 to 3600 |
| 503 | `{"error":"td_starting","td":"<id>","retry_after_s":N}`, N an integer from 1 to 3600 |

`<id>` is the id of the request. 409: the TD is leaving the pool; the
client may retry once, on another TD it has verified, never on a TD it has
not. 404: no such TD for this client; it is not retried. 429 and 503
`td_starting`: the client waits N seconds and asks the same TD again. Each
of the four is the gateway saying that the request did not reach the TD.
Any other status from the gateway, one of these with another body, or a
503 of the TD's own, is an error: the request fails and is not sent again.

## How x0ne-sdk chooses a TD

`fleet::Selector` drives one request at a time. It opens no socket and
reads no clock: the caller passes `now` (Unix seconds), a `draw` and each
answer, fetches, seals and sends. `draw` is a fresh random `u64` on each
call: a value the caller fixes or reuses chooses the TD in its stead, not
by load.

- **The caller's model.** A directory for another model is refused, and so
  is a TD whose verified key serves another one.
- **The draw.** A TD is drawn among the `ready` TDs not dropped, with a
  weight of `1001 - load`. The state and the load are not authenticated: a
  gateway that lies about them steers clients towards a TD or away from
  one. That costs availability, never confidentiality.
- **Verified first.** The client fetches the drawn TD's key document under a
  nonce it draws itself and verifies it (`attest::verify_key`). It seals only
  to a TD whose key passed, serves its model and is live: before the
  session's `expires_at_unix` less 60 s
  (`attest::SESSION_EXPIRY_GUARD_SECS`). A TD refused, of another model, or
  answering 404 or 409 is dropped for good. Nothing is drawn from an expired
  directory; `Selector::refresh` takes a new one and keeps the keys of the
  TDs it still lists.
- **A sealed request stays on its TD.** Once sealed to a TD, a request stays
  there: a refresh does not move it, whatever the new directory says of that
  TD. Its 2xx ends it, judged on the session as it stood when the request
  was sealed: an answer that comes back past the guard, or once the TD left
  the directory, is the answer, and the request is not sent again.
- **Sent again only on the gateway's word, once.** A request goes out again
  only after one of the four answers above, and once at most in total. 429
  and `td_starting`: to the same TD, after the wait. 409: to one other
  verified TD; leaving the TD a request was sealed to always spends that
  one retry. 404: the request fails. A 409, 429 or `td_starting` that
  answers the request's second send fails it. Any other failure once the
  request is sent (another status, a connection lost or a send that timed
  out with no status, an answer that does not open) is final: the request
  may have run. The client cannot check the gateway's word: a hostile
  gateway can make a request run at most twice, each time sealed to a
  verified TD; besides billing, the host sees the timing of both runs.
  The second run is a second opening and a second computation: the body is
  read twice and a sampled answer is drawn twice, so whatever a run's time
  or size tells of the request is told twice, and never a third time
  (`fleet::MAX_SENDS`).
- **Bounded.** A request may last 600 s from its first step
  (`fleet::DEFAULT_REQUEST_SECS`) and wait 8 times
  (`fleet::DEFAULT_MAX_WAITS`), its key fetches' waits and its own
  together. A 429 or `td_starting` that answers the request itself is
  honoured once at most: one that answers its second send fails it (above).
  The waits of its key fetches stay under the 8, on the next TD after a 409
  too, and a request runs twice at most. The caller may set other
  limits (`fleet::Limits`, `Selector::with_limits`); a request keeps the
  limits it began with. A step after the first at the deadline, its send
  reported or not, a wait that would end at or past it, or a ninth wait
  fails the request at once: a gateway that answers 429 and `td_starting`
  without end gets a failure at the request's second send, or after 8
  waits on its key fetches, and one that asks for an hour gets it with no
  wait.
- **The caller's part.** The caller bounds each send by
  `Selector::deadline`, and reports its answer to `Selector::answered`; a
  send that got no HTTP status at all (the connection lost, a timeout) is
  reported as `GatewayAnswer::Error`. Until the answer is reported,
  `Selector::next` answers `Next::Report` and changes nothing. A `next`
  at or past the deadline fails the request, its send reported or not,
  and an answer reported after that call, a 2xx too, is a failure. A 2xx
  reported before any such call is `Next::Done`, whatever the time of the
  report: the TD's key was live when the request was sealed, and bounding
  the send by the deadline is the caller's part. A caller that will not
  report a send ends its request with `Selector::abandon`.

Pinned by `fleet::tests` and, against simulated TDs behind a simulated
gateway, by `e2e_sdk_tests::a_fleet_of_two_tds`,
`a_fleet_request_runs_once_and_waits_a_bounded_time` and
`a_gateway_that_carries_every_send_has_it_run_twice_at_most` (the gateway
carries every send to the TD and answers 429: the TD runs the chat twice).

## A late release

When the model owner's SDK releases the key itself (`x0ne-engine-proxy
--owner-key-from-client`, [model-key.md](model-key.md)), the relay reports
`verified`, then `releasing` with `awaiting the model owner's key`: its
local endpoint is open from that line, on its fixed `--listen` port, and
the release comes later, from the owner's code. The relay reports
`serving` only once the TD has loaded the model; the gateway sends that TD
no question before. Until then the local API's status
(`GET /x0ne/v1/status`) says `state` `releasing`, never `serving`; its
states are `releasing` (the TD is not ready: it awaits the model owner's
key or loads the model), `serving`, `expiring` (the local API takes no new
request in the last 60 s before the session's `expires_at_unix`) and
`lost`. How late the release may come is the TD's rule, not the relay's:

- The relay keeps no deadline of its own, only the session's. A release
  posted 301 s after `verified` by the relay's clock, to a TD whose
  evidence is fresh, is accepted (202); the TD loads, and the relay reports
  `loading`, then `serving`. A TD that stops answering is another matter:
  `/v2/ready` failing for 20 polls' time in a row, or a carried exchange
  failing, ends the session with `refused` 72 and no `serving`
  ([model-key.md](model-key.md)). A session that reaches its local API's
  last 60 s with no release taken ends with `refused` 72, the reason `the
  session expired before the model owner's release`, and the relay exits
  72. At that point the relay closes admissions, in one step with each
  admission: a post admitted before the close is followed to its answer,
  one after it gets 503 `the session expires at ...: no new requests`, and
  once the relay has stopped its local API server, a later post gets a
  refused connection, not a 503. The relay waits for the posts admitted
  before the close only, each one bounded by its timeouts towards the TD
  (10 s to connect, 10 s for TLS, 60 s per exchange): a key one of them got
  taken is followed as any release, none ends the session as above, and
  posts that keep coming after the close do not keep it
  (`cloud_e2e_tests::host_clock::in_that_mode_a_session_that_expires_before_the_release_ends`,
  `in_that_mode_a_post_on_its_way_at_expiry_is_followed_to_its_answer`,
  `in_that_mode_a_flood_of_posts_at_expiry_does_not_keep_the_relay`).
- The TD judges the release on the evidence of its last attestation, and
  refuses evidence older than 300 s
  (`x0ne_confidential::model::MAX_EVIDENCE_AGE_SECS`). That evidence is
  renewed only by `GET /v2/attestation` once it is older than 120 s
  (`REFRESH_AFTER_SECS`); the relay asks it once, at the start, and a client
  cannot ask it through the relay. A release that reaches the TD 301 s
  after that evidence gets 403 (`model key refused: ... is outside the
  freshness window (300s) ...`), and the TD fails with code 70 and is spent:
  its recipient key is gone (409), its key document is refused (503,
  `state is failed`). A new TD is needed. The relay ends that session as
  on a failed load: `refused` with code 70, and no `serving`.
- So the owner's code has between about 180 s and 300 s after `verified`,
  less the relay's verification time, depending on how old the TD's
  evidence was when the relay asked for it.

Pinned against the simulated TD, with both clocks shifted
(`cloud_e2e_tests::a_late_release`). Not measured on a real TD.

## A gateway in front of relays in that mode

What a gateway that runs relays with `--owner-key-from-client` must do:

- **A TD image with this change or a later one.** The TD serves its key
  document before it is ready only to a sealed session awaiting its
  owner's key. An older image answers that document with 503 `not serving:
  state is attested`, so the owner's SDK can never verify the TD, and never
  releases the key ([model-key.md](model-key.md)).
- **What to route while `releasing`.** `e2e/key`, `e2e/collateral`,
  `model-key/recipient` and `model-key`, which the owner's SDK needs to
  verify the TD and release the key; no `e2e/chat` before `serving`.
- **Stop a TD left in `releasing`.** A release succeeds only within about
  180 to 300 s after `verified` (above); a later one spends the TD (code
  70). With no release at all, the TD holds its GPU and serves nobody, and
  the relay waits until its session expires, then ends with `refused` 72.
  The gateway stops a TD whose relay is still in `releasing` past that
  window, without waiting for the session to expire.
- **One runtime directory per relay.** The relay writes its local API's
  bearer to `x0ne-engine/local.key` under its runtime directory:
  `XDG_RUNTIME_DIR` when it is an absolute path, else `/run/user/<uid>`
  when that directory exists, else `<temp dir>/x0ne-engine-<uid>`. The name
  is fixed, the file is written before the `releasing` line, and only
  `serving` names it. Relays that share a runtime directory replace
  each other's key file: give each relay its own `XDG_RUNTIME_DIR`.
- **Four recipient quotes per boot.** A TD issues 4 recipient documents
  per boot (`cloud_serve::MAX_RECIPIENT_QUOTES`); the fifth request gets 429
  `recipient quotes exhausted for this boot`. An owner whose release failed
  after that needs a new TD.
