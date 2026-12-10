# The OpenAI-compatible API

## What the API honours, and what it refuses

`POST /v1/chat/completions` reads `model` (the id
`GET /v1/models` lists, or none; any other gets a 404 `model_not_found`
that quotes nothing of it, and every answer names the id served), `messages` (each
message is `role` and `content`, a string; the content is text: a special
token's string typed in it, such as `<|im_end|>`, is tokenized as text and
never as that token, since 2026-10-26, `docs/models.md`), `max_completion_tokens` or its
deprecated alias `max_tokens` (two different values: 400; neither: 256
tokens, a default of this server, so an answer may end at 256 tokens with
`finish_reason: "length"`), `temperature` (0 to
2; 0 or absent decodes greedily, where OpenAI's default is 1), `top_p` (0 to 1),
`seed` (drawn from `/dev/urandom` when sampling without one), `stop` (a string
or up to 4, each at most 256 bytes: the answer ends before the first one met,
`finish_reason: "stop"`), `response_format` (`text` or `json_schema`, below)
and `x0ne` (`conversation` and `end_conversation`,
[below](#x0neconversation-a-conversations-keys-and-values-kept-between-turns);
x0ne Core, the engine served, refuses `conversation` with a 400; `reference`,
64 lowercase hex digits the receipt signs as `reference_hex`, since
2026-11-18, which ties a receipt to a usage record, `docs/sdk-e2e.md`). Greedy decoding
draws nothing, so without a `temperature` above 0 a `top_p` below 1 or any
`seed` gets a 400 that names it. `n` is accepted only at `1`. `stream: true`
answers OpenAI's `chat.completion.chunk` events, the receipt on the final
chunk only, and `stream_options` takes `include_usage` alone, with
`stream: true` only. A stream is padded, without an option to turn it off:
one frame every 100 ms, all of one size per stream (512 to 768 bytes, set by
the id served, the same for every stream of a server), and a
last frame of 16 KiB, success or error. The number of frames, the last
included, is rounded up to a Padme size (PURBs, Nikitin et al., PETS 2019)
of at least 10 frames and at most 8704: the last frame waits for it, after
the text has passed on, so the final chunk comes 0.9 s after the 200 at the
soonest (ten frames 100 ms apart, the first with the 200) and at most
11.6 % later than without the rounding. 8704 frames, 870.4 s, is the last
size within the 15 minutes a relay waits for a chat: a stream whose text is
not out by then ends there with an error event, and its generation is
cancelled. A whole answer is padded in size, not in time: its body ends in
spaces up to a Padme size of at least 16 KiB, and it leaves the TD as soon
as it is built (since 2026-12-04; until then it left once a Padme number of
100 ms ticks had passed since its turn began, at least 10, so never within
one second). An error or a refusal of a whole answer leaves the same way:
`{"error": ...}` padded to the same size, when it is decided, its head of
the same length whatever the status (an `x0ne-pad` header makes up the
reason phrase). So the time of a whole answer follows its prompt's length
and its own, and the time of an error tells where it happened
([limitations.md](limitations.md#a-whole-answers-time-is-not-padded)). One
answer runs at a time, in the model's turn. A stream's turn ends at a Padme
size of ticks after it began, at least 10, counted when the generation
ends, an error's included, and its place comes back only then, not when
the model frees up. A whole answer's turn ends at the instant the answer
or its error leaves the TD, and its place comes back at that instant. The
cloud TD keeps no queue (since 2026-11-23): a request that comes while an
answer holds the model, or a stream request that comes while its two
stream bodies are open, gets a 503 at once, `Retry-After: 5` and `code:
"busy"` whatever the answer that holds it, and is never started when that
answer ends. "At once" is once its own body is in: since 2026-11-24 the
TD reads that body and drops it before the 503 leaves, nothing of it
parsed, logged or kept, so that its connection takes the next request; the
TD served directly in plain HTTP does the same when its queue is full. The
503 itself does not change: its status, headers and text are the same. It
reads up to the route's limit (2 MiB on `/v1/chat/completions`, the
largest chunked sealed request on `/v2/e2e/chat`) and for 30 s at most,
the time a request let in has for its body (`server::BUSY_BODY_DRAIN`); a
body declared past that limit gets the same 503 unread, and a slower one
the same 503 at 30 s, and their connection closes. Tested on the
plain-HTTP server's routes with no place free: a body of 1 MiB answered
busy leaves its connection open for the next request
(`server::tests::a_busy_answer_reads_the_body_and_keeps_the_connection`),
and, with the clock paused, a body that sends 1 KiB of a declared 1 MiB
and then nothing gets the 503 at 30 s and one declared at 3 MiB at once,
both connections closed after it
(`server::tests::a_busy_answer_reads_a_body_for_its_time_and_up_to_its_limit_only`);
in the lab at the production tick (T = 100 ms), a sealed body of 3 MiB
answered busy leaves its connection open for the next request
(`cloud_e2e_tests::a_busy_sealed_request_is_read_up_to_the_sealed_routes_limit`).
At most 16 such bodies are read at once on one server
(`server::BUSY_DRAINS_AT_MOST`, since 2026-11-24): past that, the 503
leaves at once, the body unread, and the connection closes. A body being
read holds its connection and a task, not the model's place. Tested on
the plain-HTTP server's routes with the cloud TD's admission, the bound
set to 2, at T = 5 ms: while two stalled bodies are read, two more busy
requests get the 503 at once and their connections close after it, and a
request sent once the model is free is answered while the two are still
read
(`server::tests::busy_answers_read_a_few_bodies_at_once_and_hold_no_place_of_the_model`).
The TD's TLS connections as a whole are not counted: it bounds the
handshakes in flight, not the connections they open.
On the
caller-sealed path (`POST /v2/e2e/chat`) this 503 is plain, not sealed,
and comes before the request is opened: it depends on the model and the
count of open streams, not on what was sealed, and the same sealed bytes
are served once the model or a stream place is free (tested for a whole
request after a model taken and a chunked one after both stream places
taken; since 2026-11-23 for the open streams, which until then got their
refusal inside 16 sealed chunks). The wait moves to
the TD's caller. The relay waits for its own local callers (since
2026-11-23): it sends their chat requests to the TD one at a time, in the
order in which their bodies were fully received, whole, streamed and
sealed alike, each holding its turn until its local answer's body ends
or its caller leaves. A request takes its place in that line once its
whole body is in, not when its head arrives: one whose body comes slowly
may see a later request go first, and its own wait still counts from its
head's arrival (below). A request the TD
answers with this busy 503 is sent again, the same bytes, 100 ms after
each busy answer when its body is 64 KiB or less
(`local_api::TD_BUSY_RETRY_EVERY`, `local_api::TD_BUSY_LARGE_BODY`); a
larger one, which takes the user's uplink each time, 100 ms after the
first busy answer, then twice the wait before after each further one, at
most 1 s apart (`local_api::TD_BUSY_RETRY_AT_MOST`). A new connection to
the TD that its quote limits refuse while the request waits for it (429
"too many quotes", or their 503) is not passed on: the relay waits the
refusal's `Retry-After`, 1 s when it names none, and sends again. A
request waits 120 s at most from its arrival at the relay (since
2026-11-24 its head's arrival, the time its body takes to come in
included; until then, once its body was in), its wait for a turn and
these waits included, and a sealed request 60 s, half of the TD's replay
window: the TD refuses a sealed request dated more than 120 s
before its clock with the opaque 400, and the other half is left for the
caller's clock behind the TD's and the way to it. Then its local caller
gets the TD's last busy 503, `Retry-After` and `code` kept, or, still
waiting for its turn, the same busy 503 from the relay (`Retry-After: 5`,
`code: "busy"`), and the session goes on; no send starts once the wait
has run out. Nor is the request handed to a connection to the TD then
(since 2026-11-24): the relay looks at the clock last, right before it
hands the request over, and a new connection whose handshake or session
quote has not ended by then is dropped, the request not handed to it,
and the caller gets the busy 503 at once, the TD's last one, or the
relay's own when the TD had not answered busy yet; until then the
request left once that connection was ready, past its wait. A request
handed over in time has its first byte written as soon as the
connection's task runs, and the end of the wait does not cut a request
whose first byte is written. Any other
503 is passed on after one attempt, and so is a quote refusal before the
TD answered busy. A request whose caller the relay has seen hang up is
not handed to a connection to the TD: the relay looks at its caller
every 100 ms while the request waits for its turn, between two sends
and, since 2026-11-25, while a connection to the TD is opened and
attested for a send, and once more, with the clock, right before it
hands the request over. Its place in line or its turn then goes to the
next request, and a connection still in its handshake or session quote
is dropped. Until 2026-11-25 a caller who left while a new connection
was attested, as after a busy answer that closed the previous one, still
had its request sent once that connection was ready. A request already
handed over is not cut by its caller leaving or by the end of the wait:
the relay's call timeout of 15 minutes still ends it, and its caller,
if still there, then gets a 502 and nothing is sent again. Tested in the
lab at the production tick (T = 100 ms), the model held about 2 s by
another caller of the TD: a whole sealed request in the 1 MiB bucket,
carried to the TD at 4 MiB/s, and a question of 300 KiB are answered, at
most one more TLS handshake and one more session quote taken at the TD
(`cloud_e2e_tests::a_large_sealed_request_sent_again_over_a_slow_uplink_keeps_its_connection`,
`cloud_e2e_tests::a_large_question_sent_again_while_the_td_is_busy_keeps_its_connection`),
where until 2026-11-24 the sealed one took eleven of each and got a 503
without the busy code after about 1.3 s; against a lab TD that closes the
connection after each busy answer, once it has read the body, the sealed
one is sent at most five times in the first 2 s and answered
(`cloud_e2e_tests::a_large_request_to_a_td_that_closes_on_busy_is_sent_again_slower_and_served`),
and a quote refused during the wait is waited out, the question answered
(`cloud_e2e_tests::a_quote_refused_while_the_td_is_busy_is_waited_out`);
with the clock paused, the sends of a 1 MiB body leave 0, 100, 300, 700
and 1500 ms after the first and none at the end of a wait of 2.5 s
(`local_api::tests::streams::a_busy_request_is_sent_again_at_its_pace_until_its_wait`);
at the production tick, the TD closing the connection after each busy
answer and its session quotes coming 1.5 s late, a question with a wait
of 1 s is sent once, its next connection cut at the end of the wait, the
question never reaching the TD again, and its caller gets the busy 503
within 250 ms of that end
(`cloud_e2e_tests::a_send_whose_connection_is_ready_only_after_its_wait_never_reaches_the_td`);
with the clock paused, a send whose connection is not ready in time ends
the wait, the relay's busy 503 on a first send and the TD's last busy 503
after one, no send after it
(`local_api::tests::streams::a_send_too_late_to_be_handed_over_ends_the_wait`);
over an in-memory pipe, a connection not ready by a deadline 200 ms on
gives up at that deadline, and one ready at once, given a deadline
already reached, gives up on each of the relay's five sends, no byte
reaching the TD's end of the pipe
(`remote_verify::tests::nothing_is_handed_to_a_connection_once_the_deadline_has_passed`);
at the production tick, the TD closing the connection after each busy
answer and its session quotes coming 1.5 s late, a whole question, and a
whole sealed request, whose caller closes its socket while the session
quote of the next connection is awaited reaches the TD's chat routes
once and no more, and within 500 ms of that close the relay asks the
session quote of a connection for the next caller, who is answered
(`cloud_e2e_tests::a_caller_who_leaves_while_a_new_connection_is_attested_is_not_sent_again`,
`cloud_e2e_tests::a_sealed_caller_who_leaves_while_a_new_connection_is_attested_is_not_sent_again`);
over an in-memory pipe, a connection not ready whose caller leaves
250 ms on gives up within 150 ms of that, and one ready at once, its
caller already gone, gives up on each of the relay's five sends, no byte
reaching the TD's end of the pipe
(`remote_verify::tests::nothing_is_handed_to_a_connection_once_the_caller_has_left`),
while a question of 1 MiB whose caller leaves once the TD's end has read
its first bytes still arrives whole
(`remote_verify::tests::a_request_handed_over_goes_out_whole_when_its_caller_leaves`);
with the clock paused, a send not handed over because its caller had
left ends the request, on a first send as after a busy answer, no send
after it and the turn free
(`local_api::tests::streams::a_send_whose_caller_left_before_the_hand_over_frees_the_turn`).
Also tested in the lab: eight local
requests at once, whole and streamed, are all answered, never two at the
TD's chat routes at once
(`cloud_e2e_tests::eight_local_callers_at_once_are_all_answered`); at
T = 5 ms, three whole questions asked 50 ms apart behind a held stream
reach the TD's model in the order they were asked
(`cloud_e2e_tests::callers_in_line_reach_the_td_in_the_order_they_came`),
and, the waits shortened to 500 ms for a sealed request and 3 s for the
others, a whole sealed request still in line behind a held stream gets
the busy 503 some 500 ms after it was asked and never reaches the TD
(`cloud_e2e_tests::a_sealed_request_still_in_line_at_its_wait_is_told_busy_never_stale`),
and a whole sealed request whose body comes in two halves 800 ms apart,
its wait shortened to 500 ms, gets the busy 503 once its body is in and
never reaches the TD
(`cloud_e2e_tests::a_sealed_request_whose_body_comes_slower_than_its_wait_is_told_busy_never_sent`). So
an answer's 200, its end and its count of frames or chunks depend on that
answer alone: on the simulated TD, a sealed stream asked alone and the
same stream asked while another was sent 0, 50 or 100 ms after it took the
model had the same head, the same end within half a tick and 16 chunks,
the other getting the busy 503 before its first tick; of two sent
together, one took 16 chunks and the other got the busy 503 (2026-11-23).
Another caller still learns that an answer runs, and when its turn ends,
from the busy 503s: a size of ticks after a stream began, and the instant
a whole answer left, so how long that one ran. The TD served directly in
plain HTTP keeps its queue: `--max-queue` callers (8 by default) may wait
behind the one running, the next gets the same busy 503, and an answer
asked while another runs starts when that turn ends: behind a stream, it
tells how long the stream ran to within a size; behind a whole answer, it
tells when that answer left
(`server::tests::a_stream_queued_behind_a_stream_does_not_tell_how_long_it_ran`).
A caller who closes the TD's connection stops its generation at
the next token, a whole answer's as a stream's, and one who left before
its turn has no prompt read; the turn still ends on a size of ticks, ten
at least, and nothing is signed. On the cloud TD, and with
`--max-queue 0`, a request sent as a stream ends may get a 503 until that
stream's turn ends. None of this can be turned off. The aim is that the
VM's host sees neither the size nor the timing of the tokens, and the
length of an answer only to within a size. On the wire between the relay
and a simulated TD (loopback, 2026-10-22), every frame is one TLS record of
one size whatever its text, the gaps between records did not differ with
the text, and the last frame is a full record and a short one whatever the
size of the `x0ne` block. An error after the 200 ends with the same two
records, the chunked end included, and the connection stays open after
both and carries the next request. With the length padding (same bench,
2026-10-23): whole answers of 1 byte to 8 KiB of content, seven lengths
that left as seven record traces of 6194 to 14391 bytes within 3 ms, leave
as one trace, a full record and a 170-byte one, 16581 bytes (2026-10-24,
the `x0ne-pad` header included; 16539 without it). That trace left 1.00 s
after the request then; since 2026-12-04 it leaves when the answer is
ready, the same two records
(`cloud_e2e_tests::two_answers_of_different_lengths_leave_the_same_records_on_the_wire`);
16 KiB of content takes a larger size, 22725 bytes, its body the sixth
size above 16 KiB (from 16 KiB to 32 KiB the sizes step by 1 KiB); a whole
answer that fails and one refused for an adapter leave the same records as
one that succeeds (2026-10-24). Streams of 1, 4 and 16 steps, three traces
before, are one trace of nine frames and the final pair, ending at 0.92 s
instead of 0.21 to 0.41 s; a stream of 9.0 s ends at 9.5 s and costs 4 %
more bytes, one of 4.6 s one more frame.

What the host still reads: the frame cadence, one every 100 ms, the same
for every stream, which tells a stream from a whole answer; a stream's
total duration, from its 200 to its last frame, which is its number of
frames, so the answer's length to within a size (one of 117 counts from 10
to 8704); when a stream starts: on the cloud TD its 200 leaves a tick
after the request, whatever the model does (on the simulated TD, a
generation that started 700 ms late sent its 200 within half a tick of
100 ms, as one that started at once, its frames until then padding
comments, `cloud_e2e_tests::a_cloud_streams_head_leaves_a_tick_after_admission`,
2026-11-24), and on the TD served directly once the generation starts,
after the turns queued before it; a whole answer's time as it is (since
2026-12-04), so its prompt's length, its own, and where an error
happened, and, past 16 KiB, its size to within a size; a stream refused
before its turn (a field the validator refuses, a model not served here,
empty messages, an adapter, a lease expired), padded to the size of a
whole answer's refusal, a second after the request, which tells a refusal
from a stream; one refused in its turn (a prompt past the context, a lease
expired at the model, a failure or a panic before the generation starts),
on the TD served directly padded to that size, a size of ticks after its turn
began, which tells it too, and on the cloud TD a 200 whose last event is
the refusal (on the simulated TD at T = 5 ms, a prompt past the context
left a size of frames, padding comments of a successful stream's frame
size, then a last frame of a stream's 16 KiB,
`cloud_e2e_tests::a_refusal_in_the_turn_reaches_the_local_caller_as_its_status`,
2026-11-24, at the body: not measured on the wire); a busy model (a full
queue on the TD served
directly) or a full set of open streams (a short 503 at once,
`code: "busy"`, its sentence set by the server); a foreign `Host` on
the TD served directly (421) and a panic of a stream before its generation
(500), each a short status at once; the request's
size; and a failure the relay detects (receipt, protocol), since the
session then stops and its connections close. No topic classifier has
been run on what is left.
On the caller-sealed path (`POST /v2/e2e/chat`, [sdk-e2e.md](sdk-e2e.md)),
since 2026-10-30, `stream: true` is sealed as a chunked OHTTP request
(`message/ohttp-chunked-req`, draft-ietf-ohai-chunked-ohttp-08) and
answered as a chunked response with the same `chat.completion.chunk`
events inside, at the cadence the session config sets (`e2e_stream`: L
bytes of plaintext every T ms, 256 and 100 by default, the first chunk T
after the request) and a last chunk of 16 KiB; the number of chunks is a
power of two, 16 at least, refusals included, which leave as a stream of
16 chunks holding the status and the error above; the busy 503 of a model
taken or of both open stream places taken leaves plain instead, at once,
before the request is opened. A request sealed whole
must not ask to stream, a chunked one must. Since 2026-10-31 the relay's
local endpoint carries a chunked request and its stream frame by frame, as
the TD writes it, and bounds it by the cadence's bytes, 30 s between frames
and 15 min in all; a cut breaks the body short of its end and is counted
under its code in `/x0ne/v1/status` (`sealed_streams`); a request over the
largest of its kind gets 413 and `sealed_request_too_large` before the TD.
Tool calling (`tools`,
`tool_choice`, `functions`, `function_call`, `parallel_tool_calls`, a `tool`
message or `tool_calls`) gets a 400 saying it is not supported yet. Any other
field (`logprobs`, penalties, `user`…) gets a 400 that names it. A message
whose `content` is an array of parts, not a string, gets a 422
(`api_contract_tests.rs`, "content in parts"). An ignored
parameter is an answer to a question the caller did not ask. The receipt
commits to the text returned, and names the sampling, its seed and the
digest of a `json_schema` ([below](#response_format-json-held-to-a-schema)).
The lists live in `HONOURED_FIELDS`, `PINNED_FIELDS` and
`TOOL_FIELDS` (`openai/request.rs`); field names as in openai-python
(`types/chat/completion_create_params.py`).

Every error before a 200 is OpenAI's shape on all three servers (the TD
served directly, the cloud TD and the relay):
`{"error": {"message", "type": "x0ne_engine", "param", "code"}}`, `param`
and `code` a string or null (`openai/error.rs`). On the TD, every
error of `/v1/chat/completions` that names part of the request is padded
as a whole answer's, its status and message kept: a whole answer's, a
stream's before its 200, and a body axum's JSON extractor rejects (400 for
a body that is not valid JSON, its message naming where the JSON broke,
413 past axum's 2 MiB body limit, 415 without a JSON content type), and
a body that is not whole 30 s after the request took its queue place, which
the head takes before the body is read (408; the place is free again and the
connection is closed). A busy
model (a full queue on the TD served directly), a full set of open streams
and a foreign `Host` leave at once, their sentences set by the server; the
first two are 503s with `Retry-After: 5` and `code: "busy"`
(`server::BUSY_CODE`), the one refusal a caller may send again unchanged.
An error quotes at most 64 bytes of a
field name or JSON path of the request, cut on a character, so that none
grows past 16 KiB. An error after a stream's 200
is one event, `{"error": {"message", "type": "x0ne_engine", "code"}}`,
without `param`. On the cloud TD, whose stream's 200 leaves a tick after
the request, whether or not the generation has started, a refusal found
in the model's turn (a prompt past the context, a lease expired at the
model, a failure or a panic before the generation starts) is the
stream's one event after its padding:
`{"error": {...}, "x0ne_status": <status>}`, the error OpenAI's four
keys and `x0ne_status` the status it had as an HTTP status. The relay
answers its caller with that status and error, as when the TD answered
with them; the same event after a chunk, or with a status that is not a
4xx or 5xx, is a protocol error, and the session stops
(`local_api::tests::streams::a_td_refusal_in_its_turn_is_the_only_item_and_out_of_place_breaks_the_protocol`).
Compatibility: a relay from before reads that event as an error out of
place, so the first refusal in the turn of a `/v1` stream gives its caller
`stream_protocol` after the 200 and stops the session (65), and it passes
the TD's busy 503 on to its callers instead of waiting: deploy the relay
with or before the TD image.

A lease that ends while a generation runs (the key-release lease of
[limitations.md](limitations.md), and the platform's standing under
Intel's live verdict, judged with it) stops the generation at its
next step. A receipt is handed out only if the lease is judged live
immediately before its signature and again immediately after it
(limitations.md says what this leaves). Otherwise a whole answer, or a
stream before its start, gets the 503 a request gets once the lease has
ended; a stream past its start ends with the error event above,
`generation failed`, after the text it has sent, and without a receipt
(`server::tests::a_lease_that_ends_during_a_stream_ends_it_unsigned`,
`server::tests::a_lease_that_ends_as_the_receipt_is_built_signs_nothing`).

`GET /v1/models` lists the one model a server serves, as OpenAI's `Model`
objects: `id` is the name its answers give when a request names none (the
TD served directly: the model digest; the relay: the session's model name),
`owned_by` is `"x0ne-engine"`, `created` is when serving began, and `x0ne`
holds `digest_hex` (with `attested: true` from the relay). The TD answers it
at once, unpadded and outside the queue: the list depends on no request.

Since 2026-12-09 each model also lists its limits, beside OpenAI's fields:
`context_length`, the most tokens a prompt and its answer hold together, as
the model was loaded (the context its `config.json` gives, or less where the
load cut it: a GPU's memory, the class of a blind batch's slot), and
`max_completion_tokens`, the server's ceiling on one answer, to which a
request's `max_completion_tokens` is cut. `context_length` is the name
OpenRouter's model list uses (vLLM lists `max_model_len`);
`max_completion_tokens` is the name of the request field it bounds. The relay
lists what the TD's `/v2/ready` said (`context_tokens`, and since the same day
`max_completion_tokens`), and neither before the TD is ready nor from a TD
that does not say it. A prompt of `context_length` tokens or more gets a 413
(on a blind batch, so does one whose `max_completion_tokens` does not fit
beside it in the class); an answer stops at the ceiling or where the context
ends, with `finish_reason: "length"`.

### `response_format`: JSON held to a schema

`response_format` is read since 2026-10-30, on both servers and on the
sealed path (`/v2/e2e/chat` hands its request to the same handler, so the
same schema is held and the same refusals come back, OpenAI-shaped, inside
the sealed answer). Absent, `null` or `{"type": "text"}` asks nothing.
`{"type": "json_schema", "json_schema": {"name", "schema", "strict",
"description"}}` holds the answer to `schema`: at each step the tokens
whose bytes would make the answer something other than the start of a
document of the schema are masked before the token is chosen, greedy or
sampled, and the end-of-sequence token is offered only once the document
is complete. A document that can take no further byte (its object or array
closed) ends the answer there. `strict` is read and changes nothing: the
schema is always held. `{"type": "json_object"}` gets a 400: it names no
schema to hold. `stop` beside a `json_schema` gets a 400 naming `stop`: a
stop sequence would cut the document.

The schema is compiled (`json_schema.rs`) from this subset of JSON Schema:
`type` (`null`, `boolean`, `integer`, `number`, `string`, `object`,
`array`, or a list of them), `enum`, `const`, `properties`, `required`,
`additionalProperties` (absent or `false`: an object holds its declared
properties only, each at most once, in any order), `items`, `minItems` and
`maxItems`. `$schema`, `$comment`, `title`, `description`, `default` and
`examples` are accepted and change nothing. Any other keyword (`pattern`,
`format`, `minimum`, `minLength`, `anyOf`, `$ref`...) gets a 400 that
names its path in the schema, before the model runs: a keyword the mask
does not hold is refused rather than ignored. Bounds, each a 400 naming
it: 16 KiB of compact schema, 10 levels of nesting, 512 subschemas, 64
properties per object, 256 values per `enum`. The answer takes at most one
space between two tokens of an object or an array, and no other whitespace,
nor any before or after the document: Outlines' default, `[ ]?`, since
its PR 916 of 2024-05-24 (github.com/outlines-dev/outlines, issues 839 and
908: a small model given room repeats its spaces and newlines). Measured
2026-10-30 on Qwen3-0.6B, greedy, four prompts (`x0ne-infer-lab`, CPU):
without the space, two answers were degenerate
(`{"name":", ","skills":["","",""],"born":2000}`), since the model writes
a space after a colon; with it, none. A number has at most 18 digits
before its point and 2 in its exponent, so that every number written
parses (measured 2026-10-30: `504e+657853570652060901548415` is RFC 8259
JSON that serde_json refuses); an `integer` has neither fraction nor
exponent. An answer cut by its token budget is the start of a document,
not a document, with `finish_reason: "length"`.

The mask reads each token's bytes from the model's tokenizer, which works
only when the decoder writes a token's text whatever its neighbours: a
`ByteLevel` decoder (Qwen3's, measured) or `Fuse`. Another decoder gets a
400 naming it, before the model runs. The table of the vocabulary's
bytes is read once per loaded model, at the first request that asks: 79 to
104 ms for Qwen3-0.6B's 151,669 ids (release build, Ryzen 9 7900X under
other builds, 2026-10-30), before the request waits for the engine. It
holds the vocabulary alone, nothing of a request: a schema and its automaton
live as long as their request. On 2026-11-10, same machine under other
builds: 88 to 92 ms a read (median of 20, three runs), 20 ns for a later
request, and 7.1 MB asked of the allocator for the life of the model.
A mask then took 144 µs on average and 343 µs at worst over 83 steps on the
same machine, on the CPU, between two tokens. The approach is the one of
llguidance (github.com/guidance-ai/llguidance) and XGrammar (arXiv
2411.15100), simplified: inside a string, a token without a quote, a
backslash or a control byte passes without a check; any other is fed to the
automaton byte by byte, past the first two bytes only when the automaton
takes them. Two effects known from that work hold here: the mask offers
tokenizations of a document that the tokenizer would not produce from its
text (arXiv 2403.06988), and sampling under a mask does not draw from the
distribution the model gives the documents of the schema (arXiv
2405.21047).

The receipt says what was asked of the decoding (since 2026-10-30): an
answer that samples signs `sampling` (`temperature`, `top_p`, `seed`: the
caller's, or the one the server drew, below 2^53 so that a JavaScript
client reads it exactly), and an answer under a schema signs
`json_schema_sha256_hex`, the SHA-256 of the schema serialized with sorted
keys and no whitespace (`json_schema::canonical`). A greedy answer without
a schema signs neither, and its receipt is the same bytes as before. The
server checks the text against the schema again before it signs: a
completion outside it gets a 500, or an error event in place of the final
chunk, and no receipt. The relay and x0ne-sdk (`Pending::open_verified`)
hold each receipt to the request they sent: the same sampling and seed,
the digest of the schema they sent, the text a document of it (or its
start, under `finish_reason: "length"`). Otherwise the relay stops the
session (65) and the SDK refuses the answer. `finish_reason`, `stop` and
`max_tokens` are not signed. A seed replays an answer on the same build
and device only.

### `x0ne.conversation`: a conversation's keys and values kept between turns

**Not served in this version.** x0ne Core, which serves every model of the
catalog, keeps no conversation: a request with `conversation` gets the 400
below, on both routes
([limitations.md](limitations.md#conversations-kept-between-turns)). A
conversation of several turns is served without it: the client sends every
message at each turn, and each turn is computed from token 0. The one
backend that keeps a conversation is candle, the engine before x0ne Core:
since 2026-11-04 it is the reference of the tests only (feature
`candle-reference`), which no served build links. It kept one on hardware on
2026-10-31 ([session-kv-cache.md](session-kv-cache.md)). The rest of this
section describes the protocol as the TD's routes, the relay and x0ne-sdk
implement it, for a backend that keeps a conversation.

Read since 2026-10-30, on the TD's two routes (`/v1/chat/completions` and
the sealed `/v2/e2e/chat`), whole and streamed. Without it, a request is
served as before: its cache is zeroed at its end and the next request
computes its prompt from token 0. With it, on a backend that keeps
conversations, the TD keeps the keys and values
of one conversation between its turns, and a turn computes only the part of
its prompt that the previous turn did not: the new message, as a rule.

- `"x0ne": {"conversation": "new"}` opens a conversation. The answer
  carries `"x0ne": {"conversation": {"handle": "<64 hex digits>"}}`, in a
  whole answer and in a stream's last chunk: 32 bytes the TD drew from
  `/dev/urandom`.
- The next turn sends that handle, `"x0ne": {"conversation": "<handle>"}`,
  and its whole conversation as usual: every message, the previous answers
  included. The TD tokenizes the prompt as any other, compares its token
  ids with the ones it kept, one by one, and reuses the longest common
  prefix, at most the prompt less its last token. Nothing is looked up by
  content: a different first token reuses nothing.
- A handle serves one turn. Each answer carries the next; a handle already
  presented, one the TD no longer holds (evicted, expired, the TD restarted)
  or one issued on the other route opens a new conversation: the turn is
  computed from token 0 and signs `turn: 1`.
- Two requests that present the same handle: the first spends it and
  continues the conversation; the second opens a new conversation, which
  evicts the first's, and signs `turn: 1`.
- `"end_conversation": true` beside the handle (or beside `"new"`) answers
  that turn and zeroes the cache after it. Its answer still carries a
  handle, which names nothing.
- One conversation is resident at a time. Any other request (another
  conversation, or a request without `conversation`) zeroes it before it
  runs; so do 300 seconds without a turn and a turn that fails or is
  cancelled. A process that ends does not zero it: its memory goes back to
  the TD's kernel.
- A malformed handle gets a 400 naming `x0ne.conversation` that quotes
  nothing of it. A model that keeps no conversation answers a 400 naming
  `x0ne.conversation`, rather than an answer whose receipt would sign no
  context.

A turn of a conversation signs `kv_cache_shared_between_requests: true`,
the first turn included (its keys and values stay for the next request),
and a `context` block:

```json
"context": {
  "scope": "session",
  "turn": 2,
  "reused_tokens": 489,
  "reused_prefix_commitment_hex": "…",
  "conversation_commitment_hex": "…"
}
```

`turn` is 1 on a turn computed from token 0, then one more per continued
turn. `reused_tokens` is the exact number of prompt tokens whose keys and
values an earlier turn of this conversation computed.
`reused_prefix_commitment_hex` is SHA-256(`x0ne-infer/commit/reused-prefix/v1\0`
‖ salt ‖ those token ids, u32 little-endian) and
`conversation_commitment_hex` is SHA-256(`x0ne-infer/commit/conversation/v1\0`
‖ salt ‖ `0x01` and the handle sent, or `0x00` and 32 zero bytes for
`"new"` ‖ the handle issued), under the receipt's salt (`opening.salt_hex`).
The handles stay out of the signed bytes: they are bearer secrets. The
relay and x0ne-sdk hold the receipt to the request they sent: no flag and
no `context` without a conversation; with one, a `context` in scope
`session`, the flag `true`, 0 tokens reused on turn 1, `"new"` answered as
turn 1, fewer tokens reused than the prompt has, and a conversation
commitment that opens to the handle sent and the one received. Otherwise
the relay stops the session (65) and the SDK refuses the answer. What the
host still learns from the timing of such turns is in
[limitations.md](limitations.md#conversations-kept-between-turns).

### Open WebUI

Open WebUI needs its Function Calling parameter set to Legacy (Settings >
General > Advanced Parameters, saved as `function_calling: "legacy"`). In its
default mode, Native, it adds its built-in tools to a plain chat as `tools`,
and that chat gets the 400 above: no chat is answered. Tool definitions are
refused rather than ignored, because a model that never saw them would answer
another request than the one the client sent. In Legacy mode Open WebUI sends
no `tools`, and its chats are answered. Tested with Open WebUI 0.12.3 against
the relay of `x0ne-engine cloud` and a simulated TD (loopback, 2026-10-22).
The setting is per user: Open WebUI 0.12.3 reads it from the parameters of
the user's chats (`backend/open_webui/main.py`), and the test set it through
`POST /api/v1/users/user/settings/update`.

## The bill has a ceiling

`--max-completion-tokens` (default 4096) is the most one request can generate.
A client asking for more is clamped, not refused — `max_tokens` means "at
most" everywhere — and an answer that reached the ceiling carries
`finish_reason: "length"`, so nothing is hidden.

Without it, one POST asking for a billion tokens holds the GPU for as long as
it takes. That is not a hypothetical: it is the shape of every unbounded-spend
incident, and the number that costs money should be one the operator chose,
not one the caller typed.
