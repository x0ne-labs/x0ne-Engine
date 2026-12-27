# The OpenAI-compatible API

## What the API honours, and what it refuses

`POST /v1/chat/completions` reads `model` (the id
`GET /v1/models` lists, or none; any other gets a 404 `model_not_found`
that quotes nothing of it, and every answer names the id served), `messages` (each
message is `role` and `content`, a string, which an assistant's message that
holds `tool_calls` may leave out; the content is text: a special
token's string typed in it, such as `<|im_end|>`, is tokenized as text and
never as that token, since 2026-10-26, `docs/models.md`), `max_completion_tokens` or its
deprecated alias `max_tokens` (two different values: 400; neither: 256
tokens, a default of this server, so an answer may end at 256 tokens with
`finish_reason: "length"`), `temperature` (0 to
2; 0 or absent decodes greedily, where OpenAI's default is 1), `top_p` (0 to 1),
`seed` (drawn from `/dev/urandom` when sampling without one), `stop` (a string
or up to 4, each at most 256 bytes: the answer ends before the first one met,
`finish_reason: "stop"`), `response_format` (`text` or `json_schema`, below),
`chat_template_kwargs` (`enable_thinking` alone, [below](#qwen3s-thinking-mode)),
`reasoning_effort` (`low`, `medium` or `high`, gpt-oss's alone,
[below](#gpt-oss-harmony-its-channels-and-its-reasoning-effort))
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
cancelled. The relay counts those 15 minutes from the instant the request
has its connection to the TD, not from its wait for one, which has its own
bound (since 2026-12-13, `remote_verify::TdStream::since`: until then a
request that had waited a refusal of the TD's quote limits out had that
much less, and the relay cut a stream the TD was sending as it should,
losing the session; tested over a scripted TD on both routes,
`local_api::tests::streams::a_streams_time_counts_from_its_connection_not_from_its_wait_for_one`). A whole answer is padded in size, not in time: its body ends in
spaces up to a Padme size of at least 16 KiB, and it leaves the TD as soon
as it is built (since 2026-12-04; until then it left once a Padme number of
100 ms ticks had passed since its turn began, at least 10, so never within
one second). An error or a refusal of a whole answer leaves the same way:
`{"error": ...}` padded to the same size, when it is decided, its head of
the same length whatever the status (an `x0ne-pad` header makes up the
reason phrase). So the time of a whole answer follows its prompt's length
and its own, and the time of an error tells where it happened
([limitations.md](limitations.md#a-whole-answers-time-is-not-padded)).
Without a batch, one answer runs at a time, in the model's turn; with one, up
to one per lane. A stream's turn ends at a Padme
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
2026-11-23), and holds each from its head to the end of its answer in a
place of its own (since 2026-12-13): a chat request, whole,
streamed or sealed, takes a place at its head, before a byte of its body
is read, and holds it while its body comes in, while it waits and in its
turn, until its local answer's body ends or its caller leaves. There are
as many places as the TD's lanes and four waiters a lane, 64 at least
(`local_api::line_places`, `local_api::waiters_at_most`: 65 behind a TD of
one lane, 80 behind 16, 160 behind 32, the most lanes the relay gives a
TD), and one request more is answered at once with
the busy 503 of the end of a wait (`Retry-After: 5`, `code: "busy"`), its
body unread. A request of the model owner's routes (`/v2/model-key`,
`/v2/model-key/recipient`) takes a place the same way and waits for its
connection to the TD as a chat request does: within 120 s of its arrival,
no longer than its caller waits, a refusal of the TD's quote limits waited
out in the line (since 2026-12-13, `remote_verify::TdClient::carry`: until
then these requests took their connection outside that wait, so that a
stop did not end the opening of one, a refusal of the quote limits was
their answer at once, `Retry-After: 1`, on a session that had lost its TD
too, and the recipient document's request joined the line for a
connection with no place taken and no end to its wait; tested over a
scripted TD,
`local_api::tests::streams::a_stop_ends_the_owners_wait_for_a_connection_at_once`,
`local_api::tests::streams::a_lost_session_never_tells_the_owner_to_come_back`,
`local_api::tests::streams::the_owners_document_request_takes_a_place_and_waits_within_its_time`,
`local_api::tests::streams::a_session_that_is_over_never_answers_busy_for_the_quote_limits`).
Every wait of a
request (for its body to come and to be
checked, for a lane, for a connection to the TD, between two sends) is in
its place and ends at its own deadline, at the instant its caller hangs
up, or at the instant the session stops or loses its TD, but for one: a
connection that a request is opening when the TD is lost is left to its
own outcome, 80 s at most, and the request is then told of the loss
(`remote_verify::TdClient::awaits`; for a body still coming,
`local_api::Received`, since 2026-12-13: until then a stop or a loss did
not end that one wait, and the request kept its buffer and its place until
its body's end or its 30 s, then answered 408 by a session that was over).
The wait for a lane ends too when the session comes within 60 s of its
expiry, and the request is then told that the session expires; and
wherever the relay would say busy, at the end of a wait or with its line
full, a session that stopped, lost its TD or comes near its expiry says
that instead (since 2026-12-14:
from 2026-12-13 to 2026-12-14 the wait for a lane went on to the request's
own 120 s, and ended on the busy 503 of a session that took no request any
more; before, it looked at the session every 100 ms;
`local_api::tests::streams::a_session_near_its_expiry_ends_the_wait_for_a_lane_with_its_expiry`,
`local_api::tests::streams::a_session_whose_expiry_is_near_never_answers_busy`).
The expiry is judged on the session's clock, the wall clock of the machine
the relay runs on, which that wait reads again twice a second
(`local_api::EXPIRY_LOOK_EVERY`, `local_api::LocalState::expiry_near`): the
wait ends within a second of the instant that clock comes within 60 s of
the expiry, a clock set forward or back meanwhile is followed within the
second, the request keeps its rank among those that wait for a lane, and
its own 120 s, counted on a clock that only goes forward, do not move
(since 2026-12-15: from 2026-12-14 to 2026-12-15 that instant was read
once, as the wait began, so that after a clock set back the wait ended
early, on the busy 503 of a session that still served, and after one set
forward it went on past the 60 s;
`local_api::tests::streams::a_wait_for_a_lane_follows_the_sessions_clock_set_back`,
`local_api::tests::streams::a_wait_for_a_lane_ends_within_a_second_of_a_clock_set_past_the_guard`,
`local_api::tests::streams::a_requests_own_time_does_not_follow_the_sessions_clock`,
`local_api::tests::streams::a_request_keeps_its_rank_for_a_lane_through_its_looks_at_the_clock`).
The SDK's two requests that take no place, for the TD's key document
(`/v2/e2e/key`) and for the session's collateral (`/v2/e2e/collateral`),
end what they wait for the same way: the opening of the key document's
connection, and the wait behind a request that fetches the collateral then
the fetch itself, end at the instant the session stops or loses its TD,
at the instant their caller hangs up, and 120 s after the request came,
which is then told busy; a fetch keeps what it got for the requests behind
it, and a fetch cut keeps nothing (since 2026-12-14,
`remote_verify::TdClient::e2e_key`: until then nothing ended those waits
but their own outcome and the network's time, and a request could wait
behind a slow fetch, then make its own, on a session that had stopped;
`local_api::tests::streams::the_sdks_key_request_ends_its_opening_at_the_stop_its_callers_leaving_and_its_time`,
`local_api::tests::streams::the_sdks_collateral_request_ends_its_wait_at_the_stop_and_at_its_time`,
`local_api::tests::streams::a_fetch_keeps_what_it_got_and_one_fetch_is_made_at_a_time`).
Collateral fetched less than ten minutes before is answered at once,
whatever the session's state and whatever another request is doing:
reading it waits neither for a request that fetches nor for anything a
stop ends, and a request whose wait behind a fetch is ended reads it once
more before the session answers for itself; with none that recent, a
session that stopped or lost its TD answers for itself (502 after an
attestation it refused, 503 otherwise) and fetches nothing
(`local_api::E2eCarrier::kept`; since 2026-12-15: from
2026-12-14 to 2026-12-15 the collateral kept was read under the lock that
puts the fetches one after the other, without waiting for it, so that
while another request held that lock a session that had stopped or lost
its TD answered for itself with a collateral in hand, and one that served
made the request wait behind the fetch;
`local_api::tests::streams::a_lost_session_serves_the_collateral_it_kept_whatever_another_request_does`,
`local_api::tests::streams::a_stopped_session_serves_the_collateral_it_kept_whatever_another_request_does`,
`local_api::tests::streams::collateral_kept_and_still_good_is_served_at_once_behind_a_fetch`,
`local_api::tests::streams::a_collateral_kept_while_a_request_waited_is_served_as_the_session_ends`,
`local_api::tests::streams::a_session_that_is_over_with_no_collateral_still_good_answers_for_itself`).
From
2026-12-11 to 2026-12-13 a request took its place once its body was
checked, and the bytes it announced were counted apart (256 MiB in all):
a body waited for its check outside the line, with no time limit; before
2026-12-11 every request waited with its body, up to 2 MiB each for up to
120 s, however many came. The lanes go to the requests in the order they
ask for one, which is once their body is checked: one whose body comes
slowly may see a later request go first, and its own wait still counts
from its head's arrival (below). Tested with the clock paused, one lane,
16 and 32: 64, 64 and 128 requests wait, the next is refused with no time
passed, and all who waited are answered
(`local_api::tests::streams::the_line_for_a_lane_takes_its_waiters_and_tells_the_next_busy_at_once`);
over drawn schedules of bursts, callers who leave and readers who stop
(`local_api::tests::streams::the_lanes_and_the_line_hold_over_drawn_schedules`);
and in the lab through the relay's endpoint, 84 callers behind a held
request: 20 told busy at once, 64 answered
(`cloud_e2e_tests::host_clock::a_flood_past_the_relays_line_is_told_busy_at_once_and_the_line_is_served`).
A body not whole 30 s after its head
(`local_api::BODY_WITHIN`, the TD's own bound for a body) is cut, answered
408 and its connection closed, and one still coming when the session stops
or loses its TD is answered as the session then answers any request, its
buffer let go; either answer holds the request's place until it is out,
as every local answer does (since 2026-12-13: until then the 408 gave the
place back while it was still being written); the relay looks at that
time before it
takes each part of the body, so a body whose last bytes come after it is
cut as one that never ends (since 2026-12-12; until then bytes that had
come by the time the relay looked were taken, late or not). A body is read
part by part into one buffer of its own, each part let go once it is
copied, and is answered 413 at the part that takes it past its route's
largest (`local_api::whole`, since 2026-12-13; until then
every part was kept until the body ended, with its descriptor and the read
buffer it came in, so that a body in HTTP chunks of one byte cost its
place 38 times its bytes and more); the post of a model owner's wrapped
key (`/v2/model-key`) is read the same way, in a place of the relay and
within the same 30 s, and on a session that takes no key from its client
it is answered 404 at its head, its body unread (since 2026-12-13: until
then nothing timed that body nor counted it, and the 404 waited for its
end). A sealed request is read up to the largest of the kind its media
type names (since 2026-12-13: until then a whole request was read up to a
chunked one's largest, and one past its own that did not end was held to
its 30 s and answered 408). A chat body is
decoded once, as it is checked, one body at a time for the whole relay
(`local_api::DECODED_AT_ONCE`), in a step that waits for nothing: what its
decoded form will take is counted first over the decoder's own tokens,
before anything is built, and a body past 64 MiB of it is answered 413
(`local_api::DECODED_AT_MOST`); the server's own rules then judge it, and
the bytes for the TD are written from that one decoded form, which is then
dropped (`local_api::ChatBody::read`). The request keeps those bytes, and
of a JSON schema it asks its canonical bytes, at most 16 KiB, compiled
again when the answer is verified (`local_api::HeldAsk`). Until 2026-12-13
the relay decoded a body whole before it judged it, whatever its shape,
then a second time in its turn, with no look at the session's stop after,
and kept the compiled schema through every wait. A key equal to
serde_json's raw-value marker is refused, 400: that decoder takes it for
a value of its own, so the body would decode to something else than its
text. What the relay holds is in
[limitations.md](limitations.md#what-a-local-caller-can-still-hold-at-the-relay).
Tested over the real endpoint, one lane, its clock paused once the heads
were in: 65 senders that announce 2 MiB each hold the 65 places, a chunked
sealed request and a request of one byte are told busy at once, the 65 are
answered 408 at 30 s and not before, and a whole body of 2 MiB is then
sent on
(`local_api::tests::streams::host_clock::a_request_takes_its_place_at_its_head_and_one_past_the_line_is_busy_at_once`);
one place a request, whatever it announces, and given back when its
sender hangs up
(`local_api::tests::streams::a_request_takes_one_place_whatever_it_announces`);
a place held while the request waits and while its answer is written
(`local_api::tests::streams::a_request_holds_its_place_until_its_answer_ends`);
a request past the line answered at once while a body is decoded, and one
that waits to be decoded answered at the end of its wait
(`local_api::tests::streams::a_request_past_the_line_is_busy_at_once_while_a_body_is_decoded`,
`local_api::tests::streams::a_request_waiting_to_be_decoded_is_busy_at_the_end_of_its_wait`);
a body whose one part comes 100 ms after its 30 s, or at them, the
relay's task not run in between, is answered 408 and not sent on
(`local_api::tests::streams::a_body_whose_last_bytes_come_after_its_time_is_cut`);
one decoding at a time, and none in a request's turn
(`local_api::tests::streams::a_chat_body_is_decoded_once_one_at_a_time_in_its_place`);
the bytes the TD gets are those the relay made of a body it held decoded,
over 300 drawn bodies
(`local_api::tests::streams::the_td_gets_of_a_chat_body_the_bytes_a_decoded_body_made`);
and, by the allocator's count, what a body holds while it is checked and
while it waits, the densest the rules take and shapes they refuse
(`x0ne-infer/tests/relay_body_memory.rs`, `x0ne-infer/tests/relay_decode_bound.rs`);
a body of 65 536 parts of one byte, on both chat routes, of which the
relay holds none once read
(`local_api::tests::streams::a_body_in_parts_of_one_byte_is_held_as_its_bytes`,
`local_api::tests::streams::the_owners_key_post_in_parts_of_one_byte_is_held_as_its_bytes`),
a body of twice its route's largest, read up to the part that passes it
(`local_api::tests::streams::a_body_past_its_routes_largest_is_refused_at_the_part_that_passes_it`),
and, over the endpoint and by the allocator's count, 1 MiB in HTTP chunks
of one byte held in about its bytes (`x0ne-infer/tests/relay_body_intake.rs`);
a body cut at its 30 s whose place is held until its 408 is out
(`local_api::tests::streams::a_body_cut_at_its_time_keeps_its_place_until_its_408_is_out`);
the owner's key post, 404 with its body unread where no key is taken, in
a place and cut at 30 s where one is
(`local_api::tests::streams::the_owners_key_post_is_answered_404_unread_when_no_key_is_taken`,
`local_api::tests::streams::the_owners_key_post_has_30_s_for_its_body_in_a_place`);
and a body of numbers that grow as they are written, not written for the
TD past its bytes and 16 448 more
(`local_api::tests::streams::what_is_written_for_the_td_is_within_the_body_and_a_schemas_bytes`);
a body at the route's largest that the relay's stream fields would take
past what the TD takes, answered 413 by the relay and not sent
(`local_api::tests::streams::a_body_that_grows_past_what_the_td_takes_is_refused_by_the_relay`);
and a whole sealed request past the largest of its kind, answered 413 at
the part that passes it, not at its end
(`local_api::tests::streams::a_whole_sealed_request_past_its_largest_is_refused_before_its_end`).
A caller that stops reading its answer and keeps its connection open
does not keep its turn (since 2026-12-11): once that connection has taken
no byte of the answer for 30 s while bytes waited on it
(`local_api::WRITE_STALL`, `server::StalledWrites`), the relay closes it,
the answer is cut short of its end, and the turn goes to the next request.
Until then the turn was held for as long
as the caller kept its socket: hyper, which serves the endpoint, has no
timer for a write and no longer looks at an answer whose socket is full.
What a reader that stops can still hold is in
[limitations.md](limitations.md#what-a-local-caller-can-still-hold-at-the-relay).
Tested over real
sockets with the clock paused: four readers that stop on four lanes, a
fifth caller answered 30 s after, the four connections closed
(`local_api::tests::streams::readers_that_stop_give_their_lanes_back_after_the_write_stall`);
an answer already queued whole, which no timer of the relay's own watched
(`local_api::tests::streams::an_answer_queued_for_a_reader_that_stops_gives_its_lane_back`);
and a stream of two minutes read as it comes, which is not cut
(`local_api::tests::streams::a_reader_that_reads_is_not_cut_however_long_its_stream`).
A request the TD
answers with this busy 503 is sent again, the same bytes, 100 ms after
each busy answer when its body is 64 KiB or less
(`local_api::TD_BUSY_RETRY_EVERY`, `local_api::TD_BUSY_LARGE_BODY`); a
larger one, which takes the user's uplink each time, 100 ms after the
first busy answer, then twice the wait before after each further one, at
most 1 s apart (`local_api::TD_BUSY_RETRY_AT_MOST`). A new connection to
the TD that its quote limits refuse for a request (429 "too many quotes",
or their 503) is not passed on, whenever it comes (since 2026-12-11; until
then only once the TD had answered that request busy): the relay opens no
new connection for its requests before the refusal's `Retry-After`, 1 s
when it names none and never less than 100 ms, and a connection given back
to its pool meanwhile serves one of them at once (since 2026-12-11,
round 4; until then the refused request slept the whole `Retry-After`,
or until its own wait ran out, beside it). When that time ends the relay
wakes the line itself, and the request that waited longest opens a
connection, whoever is left in the line (`remote_verify::Pool::refuses`,
since 2026-12-13: until then the time was kept by the requests, each for
itself and only by one that asked once the refusal was recorded, so that
a request that had waited from before it slept until its own deadline
when the refused one had gone on a connection given back).
Tested in the lab: a refusal
with `Retry-After: 120`, a connection given back a second later, the
refused request answered 200 on it within 2 s, no other session quote
asked (`cloud_e2e_tests::host_clock::a_connection_given_back_ends_the_wait_of_a_refused_quote`).
The requests that wait for a connection to the TD get one in the order
they came (since 2026-12-12), by one rule: every usable connection, and
the turn to open one, is at the request that waited longest. One lock
holds the line, and one function assigns under it after every change
(`remote_verify::Pool::hand_out`): what was handed to a request and not
taken yet comes back; a connection the TD closed is dropped, before any is
assigned; the connections there are go to the oldest requests that wait;
and, with none left, none being opened and no refusal of the quote limits
in force, the oldest request that has nothing is handed the turn to open
one. A connection that an opening yields is the line's, not its opener's:
it goes to the request that waited longest, as one given back does, and
the opener, when that is another, opens the next. A request that comes
takes a free connection only when none waits. A request that opens stays
at its place and is handed nothing while it does; when the TD's quote
limits refuse its connection it waits again, at its place, in the step
that records the refusal. One that ends without a connection gives back
what it was handed. Since 2026-12-13; until then a
connection just opened was its opener's, a connection handed to a request
and closed by the TD before it was taken was found closed only once the
turn to open had gone to a later request, and what was handed stayed where
it was handed: a request could lose its rank to one that came after it,
and wait to its own deadline behind it. Until 2026-12-12 a connection given back
woke every request that waited and went to whichever ran first, a request
that had just come included. Tested over in-memory pipes, the clock
paused: a caller that asks again six times, three requests that wait and
five that come later, which the TD reads in the order they came
(`remote_verify::tests::the_request_that_waited_longest_gets_the_connection_given_back`);
96 drawn schedules of one to three connections, callers who come, ask
again and give up, and answers in a drawn order, each step held against
a first-come-first-served line
(`remote_verify::tests::the_line_for_a_connection_is_first_come_first_served_over_drawn_schedules`);
requests that leave the line, one of them with a connection in hand
(`remote_verify::tests::a_request_that_leaves_the_line_passes_on_what_it_was_handed`);
a connection given back at the instant the first of two requests is
about to take its turn to open one: that request sends on it, before the
second, and opens nothing
(`remote_verify::tests::a_request_keeps_the_connection_handed_to_it_as_it_leaves_to_open`);
and 96 drawn schedules in which requests open their connections, some
handed one at that instant, each step held against a first-come-first-served
line and the session quotes it asks
(`remote_verify::tests::the_line_holds_through_openings_over_drawn_schedules`);
and a connection given back at the instant the first of two requests has
its quote refused: that request sends on it, before the second
(`remote_verify::tests::a_request_refused_a_quote_is_back_at_its_place_in_the_step_that_refuses_it`,
`remote_verify::tests::a_connection_given_back_as_a_quote_is_refused_goes_to_the_request_refused`);
and a quote refused for one second whose request goes on a connection
given back, held there by the TD: the request behind it opens its own
connection a second later
(`remote_verify::tests::the_line_goes_on_when_a_refusals_wait_ends_whoever_is_left_in_it`);
a connection closed by the TD in the hands of the first of two requests,
which keeps its rank, and an opening whose connection goes to an older
request
(`remote_verify::tests::a_connection_closed_in_a_requests_hands_does_not_cost_it_its_rank`);
and the rule itself over 240 drawn schedules on the pool, read under its
lock each time it has served: no connection the TD closed anywhere, none
at a request while an older one has nothing, none free while a request
waits, the turn to open at the oldest request that has nothing, and no
request with nothing while none is opened and no refusal is in force
(`remote_verify::tests::every_connection_and_turn_is_at_the_request_that_waited_longest`).
It opens its connections to the TD one at a time (since 2026-12-11), each
attested as the first was before anything is sent on it, and holds that
turn only while a connection is opened, never through a refusal's wait:
the requests a TD of several lanes is sent at once would otherwise ask for
as many session quotes at once, which the TD takes from a bucket of as many
as it has lanes and two more (10 at least, 34 at most; 10 whatever its
lanes until 2026-12-19), refilled at one a second. A new connection that
fails for another reason (the TD
not reached, a session quote that does not come or that the session does
not take) fails, in the same step, every request then waiting for a
connection, unsent, the session being lost with it; a request that asks
after that step is not touched, and keeps its rank
(`cloud_e2e_tests::host_clock::callers_behind_a_new_connection_that_fails_fail_with_it`,
`remote_verify::tests::the_requests_behind_a_failed_opening_fail_whatever_is_given_back_then`,
`remote_verify::tests::a_request_that_joins_the_line_as_an_opening_fails_keeps_its_rank`;
until 2026-12-13 the failures were a count looked at after a connection
was taken, and told by clearing the line: a request could take a
connection given back as an opening failed, or lose its rank to a later
one).
The session stops for every request, whatever stopped it and whatever the
request was waiting for (since 2026-12-12 for a session quote its check
refuses; since 2026-12-13, for a receipt or a stream the
relay refuses, for the relay's own stop, and for the loss of the TD, which
stops what has not been sent): one value says whether the session may
still send (`remote_verify::Halt`), every stop writes it, and the one call
that hands a request to a connection, and every hand-out of a connection
to a request, read it and hand out under that read, so from the instant it
is written nothing is handed out, on whatever thread. Every wait of a
request ends at a stop, the wait for a connection to be ready included,
and every connection to the TD is closed then, the free ones and the ones
in use: a request handed over just before the stop is cut with its
connection the next time that connection's task runs, and its answer,
which the relay would not return after the stop, is not read; no
connection is opened after it. What holds at the stop is that no request
is handed to a connection once it is recorded; a write already in the
connection's hands at that instant, a request or part of one, may still
complete (the connection's task is not held to the stop's lock).
A loss of the TD
cuts nothing under way: the waits at the relay and in the line for a
connection end, and so does the wait of a request that has its connection
for that connection to be ready, which is then closed (since 2026-12-13;
until then that request held its connection, its lane and
its place until the connection was ready or its own wait ran out, and was
then told busy); an opening under way ends with its own outcome, which
its caller gets, within the 20 s its handshake and the 60 s its session
quote may take at most [by reading `remote_verify::TdClient::open` and
`session_doc`]; a request whose own time runs out first is told of the
loss, as is any request whose wait ends on a session that stopped or lost
its TD, and never the busy 503 (since 2026-12-13: until then it was told
busy, `Retry-After: 5`, by a session that was over). Until 2026-12-13 the
relay's own stops were
not looked at where a request is handed to its connection (a request that
waited went out after a receipt failed), a wait for a connection to be
ready did not end at the stop, and a request handed over went on to its
end. Tested over in-memory pipes against a scripted TD whose session quotes
the real check reads, the clock paused: a request that waits to open a
connection at the instant of a refusal, 48 times
(`remote_verify::tests::a_request_that_waits_to_open_gets_the_refusal_not_a_connection_given_back`);
a request that has its connection, not yet ready, when the session stops,
for each of the relay's five sends
(`remote_verify::tests::nothing_is_handed_to_a_connection_once_the_session_has_stopped`),
and one whose connection stays not ready, told within the instant
(`remote_verify::tests::a_stop_reaches_at_once_a_request_whose_connection_is_not_ready`);
the same request when the TD is lost, and the write's own wait for its
connection, each ended within the instant, and an opening that a loss
leaves to its own outcome
(`remote_verify::tests::a_loss_of_the_td_reaches_at_once_a_request_whose_connection_is_not_ready`,
`remote_verify::tests::the_one_write_stops_waiting_for_its_connection_at_a_loss_of_the_td`,
`remote_verify::tests::a_loss_of_the_td_lets_an_opening_end_with_its_own_outcome`);
a request out of time in its opening on a lost session, answered with the
loss
(`remote_verify::tests::a_request_out_of_time_in_its_opening_after_a_loss_ends_with_the_loss`,
`local_api::tests::streams::a_request_out_of_time_after_the_loss_is_told_of_the_loss_not_busy`,
`local_api::tests::streams::a_send_out_of_time_on_a_lost_session_is_answered_with_the_loss`);
a body still coming at a stop and at a loss, on both chat routes
(`local_api::tests::streams::a_body_still_coming_ends_at_the_stop_and_at_the_loss`);
a connection handed to a request that waits, the instant before the stop
(`remote_verify::tests::a_connection_handed_over_before_the_stop_is_not_taken_after_it`);
the connections closed and none opened
(`remote_verify::tests::a_stopped_session_closes_its_connections_and_opens_no_other`);
the requests that wait told at once, the one at the TD cut
(`remote_verify::tests::the_requests_that_wait_are_told_of_the_stop_at_once`);
160 drawn schedules of callers, answers, openings whose quotes are
honest, refused by the TD's limits, failed, held back or replayed,
callers who give up and refusals recorded at drawn instants: nothing
handed out once the session stopped
(`remote_verify::tests::nothing_is_handed_out_after_the_stop_over_drawn_schedules`);
through the relay's handler, a request that waits for its connection's
session quote when another's receipt fails, never sent
(`local_api::tests::streams::a_request_that_waits_is_not_sent_once_a_receipt_failed`);
and drawn interleavings of the relay's whole path, behind its router: its
places, lanes, stop and turn to decode held against a model after every
step, bodies in parts of one byte, connections given back as a quote is
refused and a loss of the TD while a connection is not ready among the
draws (`local_api::tests::streams::the_four_invariants_hold_over_drawn_interleavings`).
A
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
503 is passed on after one attempt. A request whose caller the relay has
seen hang up is
not handed to a connection to the TD: the relay is told the instant its
caller hangs up, in every wait of the request (since 2026-12-13; until
then it looked every 100 ms, and not at all while a body waited to be
decoded), its turn and a connection to the TD being opened and attested
for a send included (since 2026-11-25), and looks once more, with the
clock, right before it hands the request over. Its place in line or its turn then goes to the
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
(`cloud_e2e_tests::host_clock::a_large_request_to_a_td_that_closes_on_busy_is_sent_again_slower_and_served`),
and a quote refused during the wait is waited out, the question answered
(`cloud_e2e_tests::host_clock::a_quote_refused_while_the_td_is_busy_is_waited_out`);
at T = 5 ms, the TD naming 16 lanes and its quote limits those of a TD
without lanes (10 quotes back to back), 16 first requests at once are all
answered, the TD never asked two session quotes at once
(`cloud_e2e_tests::host_clock::a_first_burst_wider_than_the_tds_quote_bucket_reaches_no_caller`),
and against a TD that refuses every session quote a caller whose wait is
2.5 s gets the relay's busy 503 at 2.5 s, a quote asked again each second
until then
(`cloud_e2e_tests::host_clock::a_td_that_refuses_every_session_quote_fails_a_caller_at_the_end_of_its_wait`);
with the clock paused, the sends of a 1 MiB body leave 0, 100, 300, 700
and 1500 ms after the first and none at the end of a wait of 2.5 s
(`local_api::tests::streams::a_busy_request_is_sent_again_at_its_pace_until_its_wait`);
at the production tick, the TD closing the connection after each busy
answer and its session quotes coming 1.5 s late, a question with a wait
of 1 s is sent once, its next connection cut at the end of the wait, the
question never reaching the TD again, and its caller gets the busy 503
within 250 ms of that end
(`cloud_e2e_tests::host_clock::a_send_whose_connection_is_ready_only_after_its_wait_never_reaches_the_td`);
with the clock paused, a send whose connection is not ready in time ends
the wait, the relay's busy 503 on a first send and the TD's last busy 503
after one, no send after it
(`local_api::tests::streams::a_send_too_late_to_be_handed_over_ends_the_wait`);
over an in-memory pipe, a connection not ready by a deadline 200 ms on
gives up at that deadline, and one ready at once, given a deadline
already reached, gives up on each of the relay's five sends, no byte
reaching the TD's end of the pipe
(`remote_verify::tests::host_clock::nothing_is_handed_to_a_connection_once_the_deadline_has_passed`);
at the production tick, the TD closing the connection after each busy
answer and its session quotes coming 1.5 s late, a whole question, and a
whole sealed request, whose caller closes its socket while the session
quote of the next connection is awaited reaches the TD's chat routes
once and no more, and within 500 ms of that close the relay asks the
session quote of a connection for the next caller, who is answered
(`cloud_e2e_tests::host_clock::a_caller_who_leaves_while_a_new_connection_is_attested_is_not_sent_again`,
`cloud_e2e_tests::host_clock::a_sealed_caller_who_leaves_while_a_new_connection_is_attested_is_not_sent_again`);
over an in-memory pipe, a connection not ready whose caller leaves
250 ms on gives up within 150 ms of that, and one ready at once, its
caller already gone, gives up on each of the relay's five sends, no byte
reaching the TD's end of the pipe
(`remote_verify::tests::host_clock::nothing_is_handed_to_a_connection_once_the_caller_has_left`),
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
(`cloud_e2e_tests::host_clock::callers_in_line_reach_the_td_in_the_order_they_came`),
and, the waits shortened to 500 ms for a sealed request and 3 s for the
others, a whole sealed request still in line behind a held stream gets
the busy 503 some 500 ms after it was asked and never reaches the TD
(`cloud_e2e_tests::host_clock::a_sealed_request_still_in_line_at_its_wait_is_told_busy_never_stale`),
and a whole sealed request whose body comes in two halves 800 ms apart,
its wait shortened to 500 ms, gets the busy 503 once its body is in and
never reaches the TD
(`cloud_e2e_tests::host_clock::a_sealed_request_whose_body_comes_slower_than_its_wait_is_told_busy_never_sent`). So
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
(`server::tests::host_clock::a_stream_queued_behind_a_stream_does_not_tell_how_long_it_ran`).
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
(`cloud_e2e_tests::host_clock::two_answers_of_different_lengths_leave_the_same_records_on_the_wire`);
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
comments, `cloud_e2e_tests::host_clock::a_cloud_streams_head_leaves_a_tick_after_admission`,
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
Tools are read for the
Qwen3 models alone ([below](#tool-calls)). With any other model, `tools`,
`tool_choice`, `functions`, `function_call`, `parallel_tool_calls`, a `tool`
message or `tool_calls` gets a 400 saying it is not supported yet. Any other
field (`logprobs`, penalties, `user`…) gets a 400 that names it. A message
whose `content` is an array of parts, not a string, gets a 422
(`api_contract_tests.rs`, "content in parts"), or a 400 when the request also
holds a field of tools and the model reads them. An ignored
parameter is an answer to a question the caller did not ask. The receipt
commits to the text returned, and names the sampling, its seed and the
digest of a `json_schema` ([below](#response_format-json-held-to-a-schema)).
The lists live in `HONOURED_FIELDS`, `PINNED_FIELDS`, `TOOL_FIELDS` and
`HARMONY_FIELDS`, read for a model that speaks harmony alone (`openai/request.rs`);
field names as in openai-python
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
An error repeats no
field name the caller made up: it names the object the field was in and what that
object takes. A field of OpenAI's that is not served (`logprobs`, `user`...) is named, and
so is a word of `response_format` where it does not belong. A body of the wrong shape is
refused without the value found.
Nor a property name of a `response_format` schema: an error gives the path of the
subschema it is about in JSON Schema's own words and positions, at most 96 bytes of it
(`schema.properties[2].items`: the items of the third property of the root). A property's
position counts from 0 among the properties of its object sorted by the bytes of their
names as JSON strings, which is not the order the schema wrote them in. Nor a role: a
`messages[].role` that Ministral 3's template refuses is answered by a fixed sentence that
names the roles the template takes there. Nor a `Host` the relay does not answer to. An error after a stream's 200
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
`server::tests::host_clock::a_lease_that_ends_as_the_receipt_is_built_signs_nothing`).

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

### Qwen3's thinking mode

Since 2026-12-18, `chat_template_kwargs: {"enable_thinking": true}` (the field vLLM
and SGLang read for Qwen3) turns Qwen3's thinking mode on for one request. It is off
when absent, `false` or `null`: the prompt then closes an empty `<think>` block, as
Qwen3's template does with `enable_thinking=False`. On, the block is left to the
model, and the block that opens the text leaves apart from the answer, up to its first
`</think>`: `message.reasoning_content` on a whole answer, `delta.reasoning_content`
chunks before the `content` ones on a stream. Each carries `reasoning` beside it, the
same text: vLLM's and OpenRouter's name for the field, for clients that read that one.
A text that does not open with `<think>` (a newline before it included) is all
`content`, and what follows the first `</think>` is `content`, a second block included.
Each of the two loses its leading newlines, and nothing else: `<think>R</think>\n\nX`
gives `reasoning_content: "R"` and `content: "X"`. The receipt commits to the texts so
shown. A block the budget cut is all reasoning, `content` empty, `finish_reason: "length"`.

- `max_completion_tokens` bounds reasoning and answer together, as on OpenAI's
  reasoning models; `usage.completion_tokens` counts both.
- The receipt commits to each apart: `output_commitment_hex` opens on `content`,
  `reasoning_commitment_hex` on `reasoning_content` under the label
  `x0ne-infer/commit/reasoning/v1\0`. Absent when thinking was not asked: such a
  receipt's signed bytes are unchanged. `reasoning` is not committed apart: it
  repeats `reasoning_content`. `x0ne-sdk` reads either one alone, refuses the two
  shown as different texts, a reasoning text that opens no commitment, and a
  commitment whose text is not shown. Its check of a stream, `check_text`, reads no
  reasoning delta: it refuses a receipt that commits to a reasoning.
- Refused with a 400 that names the field: on a model without the switch (any family
  but Qwen3 and gpt-oss, which reads it as an effort, below; `false` is accepted
  there), with a `response_format` schema, on the
  relay's `/v1` route (a sealed request crosses the relay unread), on the
  caller-sealed stream, and on the blind batch, until each checks or frames the split.
- A stream's frames keep their one size: the longer key and the alias take from the
  text's room, which the two copies of a reasoning delta share.

### gpt-oss: harmony, its channels and its reasoning effort

Since 2026-12-19 a TD whose model speaks harmony, gpt-oss's format
(`x0ne-infer/src/harmony.rs`, `LoadedModel::speaks_harmony`), writes its prompt itself, as
the checkpoint's template does: a system message that names the model's identity, its
knowledge cutoff, the current date and the reasoning effort. The date is the UTC day of
the answer's start, the receipt's signed `started_at_unix`: a client rebuilds the prompt
from its messages, that day and the signed effort, and opens `prompt_commitment_hex` on it.
x0ne Core runs gpt-oss one answer at a time, Engine's decode loop driving its gpt-oss
session (`core_backend::gpt_oss`), within 8192 tokens of context, the prompt and the
completion together (`core_backend::GPT_OSS_CONTEXT`): a prompt of 8192 tokens or more is
a 413. The server's side is tested on a scripted model that writes ids
(`harmony::scripted`, and gpt-oss-20b's greedy ids in `tests/harmony_tokens.rs`), and was
run with gpt-oss-20b on a local RTX 5090 on 2026-12-20, from the catalog's files to an
answer through the TD's server over HTTP on 127.0.0.1, each channel opened against its
commitment and the answer checked by x0ne-sdk (`x0ne-infer/src/gpt_oss_core_tests.rs`),
in no VM.

The effort is OpenAI's `reasoning_effort` (`low`, `medium` or `high`; any other value, a
400 that names the field) when the request names one; else
`chat_template_kwargs.enable_thinking`: `false` asks `low` rather than a 400, absent,
`null` or `true` `medium`, the template's default. Both given, `true` leaves the effort to
`reasoning_effort`, and `false` allows `low` alone: `medium` or `high` beside it is a 400
that names `reasoning_effort` (`harmony::asked_effort`); `null` is absent there. Every
other model refuses the field with a 400 that names it, whatever its value, `null`
included, before it runs, and so does the relay's `/v1` route on a session of such a
model: a request parses under what its model reads (`openai::request::Reads::of`). On a
session of gpt-oss that route refuses the family, not the field (below).

The decode loop hands the split the ids the model wrote, special tokens included, and the
end token that stopped it (`harmony::generate`): the `analysis` channel is
`message.reasoning_content`, with `reasoning` beside it, the same text, and the `final`
channel is `message.content`. Both are always shown, an empty reasoning as `""`, and the
receipt always commits to both, `reasoning_commitment_hex` on `reasoning_content` and
`output_commitment_hex` on `content`, beside the effort it signs as `reasoning_effort`
(`"low"`, `"medium"` or `"high"`); `x0ne-sdk` checks both commitments. A receipt that would
sign an effort without a reasoning commitment, a harmony answer without its effort, or an
effort beside one text, whatever the digest of its model, is not built, nor one that would
sign channels under a digest the catalog does not pin for gpt-oss or past the 8192 tokens
it is served in, or an effort other than
the one the committed prompt names (`harmony::effort_of`). The field is absent
on every other model, whose signed bytes are unchanged. The signer takes gpt-oss's channels
only as Engine's decode loop gave them at its end, on `<|return|>` or on the budget spent
(`harmony::Answer`, which nothing else builds), and signs them under that loop's token
counts alone: what was written of an answer that stopped short, or that was refused, cannot
be handed to it.
`<|return|>` ends an answer, `finish_reason: "stop"`, and is not counted in
`usage.completion_tokens`; the budget cuts one with `"length"`, each channel as far as it
went. An answer that ends on `<|call|>` (a tool call: no tools are offered), on
`<|endoftext|>` with budget left, or that is not harmony as served here (the `commentary`
channel, an unknown channel, a special token out of place, a second analysis or final
message, a final message closed by `<|end|>`) is not signed: a 500 whose message names
harmony and quotes nothing of the answer, without `choices` or a receipt. A marker's
string typed in a message, `<|channel|>` included, is text, and so is one the model
writes as text.

A receipt of `gpt-oss:120b`, known by its served digest, signs the catalog's `reservation`
on the model as `model_reservation` (since 2026-12-22): one line that names the quality
gate the model is served with red, the prompts, the values and their thresholds
([limitations.md](limitations.md#gpt-oss-120b-does-not-pass-its-quality-gate-on-the-h100)).
A receipt of that model without it, or with another text, is not signed
(`registry::catalog::reservation_of`). The field is absent on every other model, whose
signed bytes are unchanged. `x0ne-sdk` hands it out among the signed fields
(`receipt::Checked::signed`) and prints nothing: showing it to people is the client's part.
What the published 0.2.0-beta.9 does with it, from its source, not run: its `x0ne-sdk`
accepts the receipt and gives no warning of the field; its `receipt::verify_signed`
refuses the receipt, since it rebuilds the signed bytes without a field it does not know.

The reasoning is gpt-oss's analysis channel as the model wrote it, neither
filtered nor edited, and it may say what the answer does not. A client that
shows it to people keeps it apart from the answer: x0ne's chat shows it
folded, under a warning that it is the model's working, not its answer.

gpt-oss is served whole, on the TD's `/v1` route and on the caller-sealed whole path
(`/v2/e2e/chat`), the first path for clients: the relay carries it unread. Refused with a
400 that names the field, before the model runs: `stream: true`, on the TD's stream and on
the caller-sealed stream (`harmony::WHOLE_ONLY`), a `response_format` schema, `stop`, and
`x0ne.conversation`. The relay refuses the caller-sealed stream itself, before anything
leaves: a stream is a media type, which the relay reads. A whole caller-sealed request it
carries unread, so a `stop`, a schema or a conversation sealed in one leaves the relay, and
the TD refuses it before the model runs. `/v2/ready` says `"streaming": false`. gpt-oss is loaded only under a served
digest the catalog pins for it, whatever the start path, and a session of it with weights
sealed by their owner is refused (exit 96), at the relay before any VM and in the TD: its
receipt finds its reservation by that digest. A receipt over one text is never signed
under such a digest. The relay's `/v1` route refuses a session of the `gpt-oss` family,
known by its name or by the digest of its files (`harmony::is_gpt_oss_model`), before
anything leaves, whatever the request's fields hold: it has parsed them by
then, a schema compiled, and answers with the family's refusal, not with theirs
(`local_api::RELAY_NO_GPT_OSS`): it checks each answer's text as one content, and would
stop its session on a receipt that commits to a reasoning. A TD fails closed on a model
it would prompt or step otherwise than its format asks (`harmony::servable`): one served
under a name of the `gpt-oss` family, or under a digest the catalog pins for it, that does
not speak harmony, and one that speaks harmony under another digest, under a name that is
neither the catalog's for its files nor their digest, or that batches its
requests, of one client or of several. Every request to it gets a 500 that says why, before
the model runs, and the cloud TD refuses such a model at load.

### Tool calls

Since 2026-12-24 the five Qwen3 models of the catalog (`qwen3:0.6b`, `1.7b`,
`8b`, `14b` and `32b`) read OpenAI's `tools`: on the TD, through the relay and
through x0ne-proxy. The server runs no tool. It tells the model which tools
your program has, the model writes the calls it wants, and your program runs
them or not. Tested on a simulated TD with scripted answers
(`server/tests/tools_served.rs`). The reader of the calls is also tested on
answers that Qwen3-8B wrote, drawn with transformers and not with this engine
(`x0ne-sdk/tests/qwen3_answers.json`). This engine has not run tools with a
model's weights yet.

What a request may hold:

- `tools`, up to 128. Each is a `function` with a `name` of its own (1 to 128
  ASCII letters, digits, `_` or `-`). It may have a `description` and
  `parameters`, a JSON schema at most 64 levels deep. 64 KiB for one tool at
  most.
- `tool_choice`: `auto`, the default, or `none`, and then the model is told of
  no tool.
- `parallel_tool_calls`: `true` or `null`. The model may write several calls.
- In `messages`, an assistant's `tool_calls`, each followed by the `tool`
  message that holds its result.

Refused with a 400 that names the field: `tool_choice: "required"` or a named
function, `parallel_tool_calls: false`, `strict: true`, the older `functions`
and `function_call`, a call without its result, tools offered together with a
`json_schema`, and tools offered or past calls together with Qwen3's thinking
mode.

Through the relay and x0ne-proxy, an answer with calls has OpenAI's
`tool_calls` and `finish_reason: "tool_calls"`, or `"length"` when it was cut:
a call may then be missing. The `arguments` are the text the model wrote. It is
a JSON object, and nothing holds it to the tool's schema: check it before you
run anything. What is not a whole call of a tool you offered stays in
`content`, as the model wrote it. Qwen3-8B loses calls this way when the code it
writes holds an apostrophe
([limitations.md](limitations.md#qwen3-8b-often-breaks-an-apostrophe-in-code)).

The TD signs the text the model wrote, calls included. The relay and x0ne-proxy
read the calls in that text once its receipt verified. In a stream of the
relay, the text passes on as it comes and the calls come at its end, after the
receipt. An answer with calls also carries the signed text whole, in
`x0ne.signed_text` (the relay) or `x0ne_proxy.signed_text` (x0ne-proxy): the
receipt's output commitment opens to that text, not to `content`. A program
that asks the TD itself gets the text with its `<tool_call>` tags, and reads it
with `x0ne_sdk::tool_calls::read_answer`.

What a tool's result can do to the model is in
[limitations.md](limitations.md#a-tools-result-can-steer-the-model).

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
gives the path of its subschema, in JSON Schema's words and positions, and names it when it
is JSON Schema's own (every keyword of draft-07, 2019-09 and 2020-12, and OpenAPI's
`nullable`), before the model runs: a keyword the mask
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
a schema signs neither, and without thinking its receipt is the same bytes
as before. The
server checks the text against the schema again before it signs: a
completion outside it gets a 500, or an error event in place of the final
chunk, and no receipt. The relay and x0ne-sdk (`Pending::open_verified`)
hold each receipt to the request they sent: the same sampling and seed,
the digest of the schema they sent, the text a document of it (or its
start, under `finish_reason: "length"`). Otherwise the relay stops the
session (65) and the SDK refuses the answer. `finish_reason`, `stop` and
`max_tokens` are not signed. A seed replays an answer on the same build
and device only.

### A batch of one client

A TD whose session config names a `batch` (`scope` `"client"`;
`"sealed_caller"` below) serves the requests of the one client its
mutual TLS accepts together, up to `slots` of them in each step, never a
request of another client in the same step: a caller-sealed request shares
a step with none. Each receipt of such a TD signs
`isolation.requests_batched_within_client: true` ("batched within your
session"); a receipt of a TD that serves one request at a time leaves the
field out, and its signed bytes are those it had before the field.
`isolation.requests_batched_across_clients` stays `false`: the relay and
x0ne-sdk refuse an answer of such a TD whose receipt signs it `true`, as a
decoding that does not match the request (the relay stops the session, 65).
The TD's
`/v2/ready` names its `lanes` (the batch's slots, 1 for one at a time); the
relay sends that many requests at once, 32 at most (a TD that names more
gets 32, and the relay says so once as it starts serving), one at a time
to a TD that names none, and lets four times as many wait for a lane, 64
at least; the lanes are the relay's from the instant the TD says ready,
for the requests that already wait too (since 2026-12-13,
`local_api::LocalState::td_ready`: until then the next request to come
widened them, and with `--owner-key-from-client` requests that came before
the TD was ready went one at a time;
`local_api::tests::streams::the_tds_lanes_are_the_relays_from_the_instant_it_is_ready`)
([above](#what-the-api-honours-and-what-it-refuses)). What the host can
learn from a batch is in
[limitations.md](limitations.md#a-batch-tells-the-host-how-many-of-the-clients-requests-run).

The scope `"sealed_caller"` (off by default)
names x0ne Core's session batch and its shape (`lanes`, `max_ctx`,
`chunk`, `pages`): a step holds the caller-sealed requests of one
batch secret, 32 bytes a client session of x0ne-sdk draws and seals inside
each of its requests (`x0ne.batch_secret`), which the TD turns into a key
under a key of its boot; a `/v1` request, and a sealed request with no
valid secret, is a key of its own. It names no account: callers who share
a secret share steps. x0ne-sdk and x0ne-proxy take it, and no other batch
unless told to; x0ne-proxy draws one secret for each boot of a TD. The relay
writes it when it is asked (`x0ne-engine-proxy --session-batch
LANES,MAX_CTX,CHUNK[,PAGES]`), for a Qwen3 dense model only: for any other
it stops with 96 before the config, so before any VM. The CLI does not ask for
it. The cloud TD serves it on TLS connections whose write delay
is the batch's reader bound, 30 s: a connection that takes no byte of an
answer waiting on it for that long is closed, and the answer dropped with
it. A step that fails stops the batch: the requests in it get an error,
every other request a 503 with the code `out_of_service`, which a caller
may send to another node (a sealed request is sealed again for that
node). That 503 leaves in clear, with `Retry-After`, for a `/v1` request
and for a sealed request not yet opened; a sealed request that waited in
the batch's line gets it sealed, as its answer. The TD's `/v2/ready` says
`out_of_service`, and the relay holds its TD lost from the first such 503
it reads in clear: it sends that TD nothing more, and gives the same 503,
in clear, with `Retry-After`, to every request it has not handed over,
one that waits at the relay for a turn or a connection and one that comes
after (2026-12-18).

The scope `"across_callers"` (for Qwen3 32B only in this version)
names the same batch, of 4 lanes, with at most 8,192 positions a lane, read in
chunks of 512 tokens at most, and no weights sealed by their owner. A step may hold the
caller-sealed requests of different batch secrets, so of different callers.
The relay writes it when it is asked (`--session-batch` with
`--across-callers`), and refuses, before any VM, a model that is not listed for
it. `x0ne.batch_secret` is required: a request without it, `/v1`
included, gets a 400. One secret holds a quarter of the lanes at most, waiting
and served together: at 4 lanes, one request at a time. One more gets a 503
with the code `busy`, sealed as its answer: the relay cannot read it and does
not send the request again, and x0ne-proxy does not either. A secret is not an
account. Each receipt of such a TD signs
`isolation.requests_batched_across_clients: true` and
`isolation.requests_batched_within_client: true`. x0ne-sdk takes such a TD
only under a policy that says so (`Policy::across_callers`, `across_callers`
in the C ABI's policy), x0ne-proxy only with `--accept-across-callers`; each
then refuses an answer whose receipt does not sign both. What one caller can
learn of another is in
[limitations.md](limitations.md#a-step-may-hold-several-callers-requests).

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

With a model that reads no tools (any but Qwen3), Open WebUI needs its Function
Calling parameter set to Legacy (Settings >
General > Advanced Parameters, saved as `function_calling: "legacy"`). In its
default mode, Native, it adds its built-in tools to a plain chat as `tools`,
and that chat gets the 400 above: no chat is answered. Tool definitions are
refused rather than ignored, because a model that never saw them would answer
another request than the one the client sent. In Legacy mode Open WebUI sends
no `tools`, and its chats are answered (but for the `gpt-oss` models, which the
relay's `/v1` refuses whatever the mode). With Qwen3 the tools of Native mode are
read; that has not been tried with Open WebUI. Legacy mode was tested with Open WebUI 0.12.3 against
the relay of `x0ne cloud` and a simulated TD (loopback, 2026-10-22).
The setting is per user: Open WebUI 0.12.3 reads it from the parameters of
the user's chats (`backend/open_webui/main.py`), and the test set it through
`POST /api/v1/users/user/settings/update`. Open WebUI's server reaches the
relay; a connection made from the browser itself would carry `Origin`, which
the relay's local endpoint refuses with 403 (since 2026-12-11,
[attested-channel.md](attested-channel.md)).

## The bill has a ceiling

`--max-completion-tokens` (default 4096) is the most one request can generate.
A client asking for more is clamped, not refused — `max_tokens` means "at
most" everywhere — and an answer that reached the ceiling carries
`finish_reason: "length"`, so nothing is hidden.

Without it, one POST asking for a billion tokens holds the GPU for as long as
it takes. That is not a hypothetical: it is the shape of every unbounded-spend
incident, and the number that costs money should be one the operator chose,
not one the caller typed.
