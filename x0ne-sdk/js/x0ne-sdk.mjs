// x0ne-sdk in a browser or in Node 22: loads the wasm32 build of the crate and
// wraps its C ABI (src/abi.rs). Prototype. Every check runs in the wasm
// module; this file only moves JSON in and out, draws randomness with
// crypto.getRandomValues, reads the clock, and fetches.
//
//   const sdk = await load(wasmBytes);
//   const session = await connect(sdk, baseUrl, policy, { headers }); // verified, or throws
//   // the log's last checkpoint is kept in localStorage (options.tlog: another store),
//   // the newest of Intel's documents seen too (options.collateral: another store),
//   // and both in this page's memory between connect() calls
//   session.verified.session_config;  // the TD's model, expires_at_unix, relay key: read first
//   session.verified.evidence_until_unix;  // nothing is sealed from then on: connect again
//   session.persistence;  // null, or which memory localStorage refused, and why
//   const answer = await session.chat({ messages: [...] }); // receipt checked
//   const streamed = await session.chatStream({ stream: true, messages: [...] },
//     (delta) => show(delta));  // deltas as they come, NOT VERIFIED; the
//                               // result once the final receipt checked
//   const billed = await session.chatStream(body, show, { reference }); // through a
//                               // gateway that bills: `billed.usage`, the TD's signed counts
//   session.close();                                       // frees the key's slot
//
// A result holds `text` and `receipt`, and under `unverified` what the TD
// said that no receipt signs (`body`; a stream's `finish_reason`, `usage`).
// An answer with no checked receipt throws: `e.unverified` holds the TD's
// status and its body or error, unsigned. `usage`, on a stream asked with a
// reference alone, is checked: the counts of the TD's signed usage record.
//
// The page that serves this file and the wasm module can replace both: a
// browser checks nothing about the code it was handed (see LIMITATIONS).

const OP_VERIFY_KEY = 1;
const OP_SEAL_CHAT = 2;
const OP_OPEN = 3;
const OP_CLOSE = 4;
const OP_NRAS_REQUEST = 5;
const OP_SEAL_CHAT_STREAM = 6;
const OP_STREAM_PUSH = 7;
const OP_STREAM_FINISH = 8;
// The content type of a stream asked with a usage reference (src/metered.rs).
const METERED_STREAM = "application/vnd.x0ne.sealed-stream.v1";

const hex = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");

function random32() {
  return crypto.getRandomValues(new Uint8Array(32));
}

function toBase64(bytes) {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(s);
}

function fromBase64(text) {
  const s = atob(text);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

const nowSeconds = () => Math.floor(Date.now() / 1000);

const TLOG_KEY = "x0ne-sdk/tlog-checkpoint";
const COLLATERAL_KEY = "x0ne-sdk/collateral-memory";
// How many times connect() fetches a consistency proof again because the
// log's checkpoint moved under it, before it gives up.
const CONSISTENCY_ROUNDS = 8;

/**
 * The page's `localStorage`, or why it cannot be used: a page may have none
 * (Node, a worker), or refuse access to it (a SecurityError in a sandboxed
 * or third-party frame, storage disabled by the user).
 */
function pageStorage() {
  try {
    return { storage: typeof localStorage === "undefined" ? null : localStorage, failure: null };
  } catch (e) {
    return { storage: null, failure: e };
  }
}

/**
 * The loader's own store: `localStorage` under `key` when the page has it,
 * and this page's copy in memory either way. A failure of `localStorage`, to
 * reach it, read it or write it (SecurityError, QuotaExceededError), never
 * leaves the store: it goes on in memory, nothing kept past this page, and
 * `failure()` says why the value it holds now is not in `localStorage` (null
 * when it is, or when the page has none), which `connect` reports in its
 * result (`persistence`). When the last write was refused, `localStorage`
 * still holds what it held before: `load` then returns this page's copy,
 * the newer of the two, never that older value. What a read of
 * `localStorage` returned becomes this page's copy too: a later read that
 * fails falls back to the value last read, not to nothing nor to an older
 * copy. Whoever writes this storage can empty it or put an older genuine
 * value back; a forged one is refused by the module.
 */
function localStore(key, encode, decode) {
  const page = pageStorage();
  let memory = null;
  // The last write to localStorage was refused: `memory` is newer than it.
  let unsaved = false;
  let readFailure = null;
  let writeFailure = null;
  return {
    load: () => {
      if (page.storage && !unsaved) {
        try {
          const kept = page.storage.getItem(key);
          // Kept as this page's copy: should the next read fail, the page
          // falls back to what it read here, not to an empty memory.
          if (kept !== null) memory = kept;
        } catch (e) {
          readFailure = e;
        }
      }
      return memory === null ? null : decode(memory);
    },
    save: (value) => {
      const text = encode(value);
      memory = text;
      if (page.storage) {
        try {
          page.storage.setItem(key, text);
          unsaved = false;
          writeFailure = null;
          readFailure = null;
        } catch (e) {
          unsaved = true;
          writeFailure = e;
        }
      }
    },
    failure: () => page.failure || writeFailure || readFailure,
  };
}

/**
 * Where the loader keeps the log's last verified checkpoint between pages
 * (`localStore`, under one key). `options.tlog` replaces it with any
 * `{ load(), save(note) }`, whose errors are the integrator's: they leave
 * `connect`. The module itself keeps no memory: it returns `tlog_checkpoint`
 * with every verified key and takes it back on the next call. A store
 * emptied between two pages keeps the next checkpoint as the first.
 */
function defaultTlogStore() {
  return localStore(TLOG_KEY, (note) => note, (text) => text);
}

/**
 * The refusal of a stored memory of Intel's documents this loader cannot
 * read, as the module refuses one: code 76, step "collateral-memory".
 */
function unreadableMemory(why) {
  const e = new Error(
    `refused at collateral-memory: what "${COLLATERAL_KEY}" holds ${why}; ` +
      `it is left as it is, clear it to start over at the release's floor`,
  );
  e.code = 76;
  e.step = "collateral-memory";
  return e;
}

/**
 * Where the loader keeps the newest of Intel's documents the module saw
 * (`verified.collateral_memory`, JSON), as `defaultTlogStore` keeps the
 * log's checkpoint. `options.collateral` replaces it with any
 * `{ load(), save(memory) }`, whose `load` returns null when it holds
 * nothing. Text that is not JSON, or that is the JSON `null`, is not an
 * emptied store: it is a memory that cannot be read, refused as the module
 * refuses one (code 76, step "collateral-memory") and left as it is.
 * Clearing it (`localStorage.removeItem("x0ne-sdk/collateral-memory")`),
 * which starts over at the release's floor, is the integrator's decision.
 */
function defaultCollateralStore() {
  return localStore(COLLATERAL_KEY, JSON.stringify, (text) => {
    let memory;
    try {
      memory = JSON.parse(text);
    } catch (cause) {
      throw unreadableMemory(`is not JSON (${cause.message})`);
    }
    // Only a key that is not there is no memory: `null` stored under it is
    // text that says nothing, and reading it as nothing would write over it.
    if (memory === null) throw unreadableMemory("is the JSON null, not a memory");
    return memory;
  });
}

// The loader's own stores, made at the first connect() of the page and kept
// between calls: a page that renews its key hands the module what its last
// key kept, with or without a localStorage it can use.
let pageStores = null;

function defaultStores() {
  if (!pageStores) {
    pageStores = { tlog: defaultTlogStore(), collateral: defaultCollateralStore() };
  }
  return pageStores;
}

/** The signed checkpoint note at the end of a `c2sp.org/tlog-proof@v1`. */
function checkpointOf(tlogProof) {
  const at = tlogProof.indexOf("\n\n");
  return at < 0 ? null : tlogProof.slice(at + 2);
}

/** The size line of a checkpoint note, as a number; null when unreadable. */
function sizeOf(note) {
  const lines = String(note).split("\n");
  return lines.length > 2 && /^(0|[1-9][0-9]*)$/.test(lines[1]) ? Number(lines[1]) : null;
}

/**
 * Instantiates the module (no imports) and returns `call(op, object)`. A
 * panic in wasm32 is a trap that leaves the module's state half changed
 * (src/abi.rs): after one, every call throws; load the module again.
 */
export async function load(wasmBytes) {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const ex = instance.exports;
  const enc = new TextEncoder();
  const dec = new TextDecoder();
  let trapped = false;
  function call(op, input) {
    if (trapped) throw new Error("the module trapped earlier: load it again");
    // The encoded input holds a question, or a batch secret:
    // its bytes are zeroed once the call returns or throws, whatever it
    // returned. The JSON text it was encoded from is a string, which
    // JavaScript cannot zero.
    const bytes = enc.encode(JSON.stringify(input));
    let out;
    try {
      const ptr = ex.x0ne_alloc(bytes.length);
      // Null over the module's cap: writing there would overwrite its memory.
      if (ptr === 0) throw new Error(`input of ${bytes.length} bytes: over the module's cap`);
      new Uint8Array(ex.memory.buffer, ptr, bytes.length).set(bytes);
      try {
        const n = ex.x0ne_call(op, ptr, bytes.length);
        out = new Uint8Array(ex.memory.buffer, ex.x0ne_result_ptr(), n).slice();
      } catch (e) {
        if (e instanceof WebAssembly.RuntimeError) trapped = true;
        throw e;
      } finally {
        if (!trapped) ex.x0ne_free(ptr, bytes.length);
      }
    } finally {
      bytes.fill(0);
    }
    const v = JSON.parse(dec.decode(out));
    if (!v.ok) {
      // A refused key carries the relay's exit code for the same refusal;
      // an answer with no checked receipt, what the TD said, unsigned.
      const e = new Error(v.error);
      if (v.code !== undefined) e.code = v.code;
      if (v.step !== undefined) e.step = v.step;
      if (v.unverified !== undefined) e.unverified = v.unverified;
      if (v.usage !== undefined) e.usage = v.usage;
      throw e;
    }
    return v;
  }
  return { call };
}

/**
 * Fetches the TD's key document (quote, event log, and for a GPU TD the GPU
 * evidence with NVIDIA's verdict on it) for a fresh nonce and the relayed
 * collateral (Intel's two answers, Google's launch endorsement and the
 * firmware binary it names), and has the wasm module verify them under
 * `policy` ({reference_json, reference_sig_b64, reference_tlog_proof,
 * machine_type, model_digest_hex, attest: "cpu+gpu" ("cpu" is refused),
 * tcb?: "transparent" | "strict", nras_ocsp?: "transparent" | "required",
 * mrtd_hex?, rtmr0_hex?, rtmr1_hex?, rtmr2_hex?, rtmr3_hex?,
 * max_collateral_age_secs?}). The reference must
 * pin RTMR0 (`rtmr0.policy` `gce-endorsed`): one that reports it is
 * refused (code 104, as the relay refuses it).
 * `options.headers` go with every request: the relay's local endpoint wants
 * its bearer (`{ authorization: "Bearer ..." }`).
 *
 * A key document with GPU evidence and no verdict of its own (a TD before
 * 2026-10-28) gets NVIDIA's verdict through the carrier: the module builds
 * the request (`POST ${baseUrl}/v2/e2e/nras`, forwarded to NRAS), the answer
 * is checked with the rest. A carrier that fails it leaves it empty: refused.
 *
 * `reference_json`, with its signature and log proof, chooses the image the
 * TD must run, and `model_digest_hex` the model: take them from the
 * integrator's own build or a source it trusts, never from `baseUrl`. The
 * module admits the reference only signed by x0ne's archive key and shown in
 * x0ne's log. The collateral comes from `baseUrl`: its carrier can relay
 * genuine collateral up to a day old, and Intel's root CA CRL until it
 * expires (see LIMITATIONS); `max_collateral_age_secs` shortens the day.
 *
 * The log's last verified checkpoint is kept by this loader
 * (`options.tlog`, `localStorage` by default) and handed back to the module,
 * which holds the reference's checkpoint to it: the same size must show the
 * same root, a smaller one is refused, a larger one needs a consistency
 * proof from the remembered size (a tlog-witness `add-checkpoint` body).
 * `options.consistency(oldSize, remembered, checkpoint)` returns that body
 * (or null) when the reference's checkpoint is larger than the remembered
 * one: the integrator fetches it from the log or its own backend; the
 * loader does not read the log. Without it, a grown log is refused with
 * code 100 at `log-consistency` until the memory is cleared or the body
 * supplied.
 *
 * The newest of Intel's documents the module saw is kept the same way
 * (`options.collateral`, `localStorage` by default): an older one relayed
 * later is refused under `tcb: "strict"`, named under `transparent`
 * (`verified.collateral_rollback`). A memory that cannot be read (the JSON
 * `null` is one), or too full to keep the documents of this key, is refused
 * with `e.code` 76 (`e.step` "collateral-memory") and left as it is: nothing
 * is cleared behind the integrator's back. The loader's own copy of both
 * memories lasts the page, between `connect` calls, and never goes back
 * within it: each `connect` reads both memories after its last network
 * wait, hands them to the module and stores what the module returns with
 * nothing awaited in between, so of two calls made at once the later one is
 * held to what the earlier one kept. Two pages or tabs of one origin share
 * `localStorage` and not this ordering: one can still store over what the
 * other stored a moment before; a common order between contexts is not
 * built. A `localStorage` that refuses
 * access, a read or a write does not stop `connect`: what it refused then
 * lasts this page only, and the result names it (`persistence`: which
 * memory, and why; null when `localStorage` took both, or when the page has
 * none, as in Node, where nothing outlives the process without a store in
 * `options`). A store given in `options` that throws is the integrator's:
 * its error leaves `connect`, the key it verified closed first. The key
 * holds until `verified.evidence_until_unix`, the first second a proof it
 * was verified on no longer holds: `chat` and `chatStream` throw from then
 * on with `e.code` 110 (`e.step` "key-expired"), and the page calls
 * `connect` again before it. Match the code, never the message. A module
 * that returns a verified key without that field (one from before the
 * deadlines) is refused by `connect` (`e.step` "key-deadline"), the key
 * closed: the loader keeps no key its module would not end.
 */
export async function connect(sdk, baseUrl, policy, options = {}) {
  const headers = options.headers || {};
  const tlog = options.tlog || defaultStores().tlog;
  const collateralStore = options.collateral || defaultStores().collateral;
  // Read once before anything is fetched, for nothing but to stop here at a
  // memory that cannot be read: the copy the key is verified on is read
  // again below, after the last wait.
  collateralStore.load();
  const get = async (path) => {
    const resp = await fetch(`${baseUrl}${path}`, { headers });
    if (!resp.ok) throw new Error(`${path.split("?")[0]} ${resp.status}: ${await resp.text()}`);
    return resp.json();
  };
  const nonce = random32();
  const document = await get(`/v2/e2e/key?nonce=${hex(nonce)}`);
  const collateral = await get("/v2/e2e/collateral");
  if (document && document.gpu_evidence_list && document.nras_answer === undefined) {
    const { request } = sdk.call(OP_NRAS_REQUEST, { document, client_nonce_hex: hex(nonce) });
    const resp = await fetch(`${baseUrl}/v2/e2e/nras`, {
      method: "POST",
      headers: { ...headers, "content-type": "application/json" },
      body: JSON.stringify(request),
    });
    collateral.nras_answer = resp.ok ? await resp.text() : "";
  }
  // The log's checkpoint and the proof from it. The integrator's
  // `consistency` is awaited: another connect() of this page may store a
  // newer checkpoint meanwhile, so the checkpoint is read again after the
  // wait, and one that moved gets a proof of its own.
  let remembered;
  let consistency;
  for (let round = 0; ; round += 1) {
    if (round === CONSISTENCY_ROUNDS) {
      throw new Error("the log's checkpoint kept changing while its consistency proof was fetched");
    }
    remembered = tlog.load() || undefined;
    consistency = undefined;
    if (remembered && options.consistency) {
      const checkpoint = checkpointOf(policy.reference_tlog_proof);
      const oldSize = sizeOf(remembered);
      const newSize = checkpoint === null ? null : sizeOf(checkpoint);
      if (oldSize !== null && newSize !== null && newSize > oldSize) {
        consistency = (await options.consistency(oldSize, remembered, checkpoint)) || undefined;
      }
    }
    if ((tlog.load() || undefined) === remembered) break;
  }
  // Nothing is awaited from here to the last save below: the memories read
  // now are the ones the key is verified on, and what the module returns
  // (theirs, raised by this key's documents) is stored before any other
  // connect() of this page can run. A memory read before the waits above
  // could be older than what another call has kept since, and storing its
  // successor would take the page's memory back. A store that holds
  // nothing says null (or undefined).
  const keptCollateral = collateralStore.load() ?? null;
  // The batch secret of this session: 32 bytes drawn here, once per key,
  // handed to the module that keeps it with the key and seals it only in
  // requests to a TD whose session config names the scope `sealed_caller` or
  // `across_callers`. This file keeps none: its bytes are overwritten once
  // their text is handed over.
  const batchSecret = random32();
  let v;
  try {
    v = sdk.call(OP_VERIFY_KEY, {
      document,
      collateral,
      policy,
      client_nonce_hex: hex(nonce),
      now: nowSeconds(),
      tlog_checkpoint: remembered,
      tlog_consistency: consistency,
      // Whatever the store holds goes to the module, which refuses what it
      // cannot read (76): only a store that holds nothing hands nothing.
      collateral_memory: keptCollateral === null ? undefined : keptCollateral,
      batch_secret_hex: hex(batchSecret),
    });
  } finally {
    batchSecret.fill(0);
  }
  // The module now holds a key for this page: whatever fails from here on
  // closes it before the error leaves, so no failed connect holds a handle.
  let persistence = null;
  try {
    // Fail closed on a module that says no deadline: one from before
    // `evidence_until_unix` would seal past its evidence, unseen.
    const until = v.verified.evidence_until_unix;
    if (!Number.isSafeInteger(until) || until <= 0) {
      const e = new Error(
        `the module returned a verified key without a readable evidence_until_unix ` +
          `(${JSON.stringify(until)}): it is not the module this loader ships with and would ` +
          `not end the key with its evidence; load the x0ne_sdk.wasm of this loader's release`,
      );
      e.step = "key-deadline";
      throw e;
    }
    // The checkpoint to keep: the module verified it, this loader only stores it.
    if (typeof v.verified.tlog_checkpoint === "string") tlog.save(v.verified.tlog_checkpoint);
    // The same for Intel's documents.
    if (v.verified.collateral_memory) collateralStore.save(v.verified.collateral_memory);
    // Each memory localStorage did not take, by name, and why.
    const refused = [
      ["the log's checkpoint", tlog],
      ["Intel's documents", collateralStore],
    ]
      .map(([what, store]) => {
        const failure = typeof store.failure === "function" ? store.failure() : null;
        if (!failure) return null;
        const why = failure.name ? `${failure.name}: ${failure.message}` : String(failure);
        return `${what} (${why})`;
      })
      .filter((part) => part !== null);
    if (refused.length > 0) {
      persistence = `localStorage refused ${refused.join(" and ")}: kept for this page only`;
    }
  } catch (e) {
    try {
      sdk.call(OP_CLOSE, { handle: v.key });
    } catch {
      // A trapped module frees nothing more: it is loaded again.
    }
    throw e;
  }
  return {
    verified: v.verified,
    /**
     * Null when `localStorage` took both memories (or the page has none);
     * else which of them it refused, and why: that one lasts this page only.
     */
    persistence,
    /**
     * One chat completion, sealed to the verified key; its receipt checked
     * (`text`, `receipt`; the body, unsigned, under `unverified`). The TD's
     * refusal throws, its status and body in `e.unverified`.
     */
    async chat(body) {
      const s = sdk.call(OP_SEAL_CHAT, {
        key: v.key,
        body,
        ikm_hex: hex(random32()),
        now: nowSeconds(),
      });
      // OP_OPEN takes the pending handle, answer checked or not; until then
      // a failure here leaves it held, so it is closed.
      let taken = false;
      try {
        const request = fromBase64(s.request_b64);
        const resp = await fetch(`${baseUrl}/v2/e2e/chat`, {
          method: "POST",
          headers: { ...headers, "content-type": "message/ohttp-req" },
          body: request,
        });
        if (!resp.ok) throw new Error(`gateway ${resp.status}: ${await resp.text()}`);
        const sealed = new Uint8Array(await resp.arrayBuffer());
        taken = true;
        const opened = sdk.call(OP_OPEN, {
          pending: s.pending,
          response_b64: toBase64(sealed),
          now: nowSeconds(),
        });
        opened.request_len = request.length;
        opened.response_len = sealed.length;
        return opened;
      } finally {
        if (!taken) sdk.call(OP_CLOSE, { handle: s.pending });
      }
    },
    /**
     * One streamed chat completion (`body.stream` must be true), sealed to
     * the verified key as a chunked request. `onDelta(text)` gets each delta
     * as its frame comes off the wire, NOT VERIFIED: the stream may still be
     * refused. The result comes once the receipt of the final chunk checked
     * over the whole text (`text`, `receipt`, `final_deltas`, `chunks`;
     * `finish_reason` and `usage`, unsigned, under `unverified`); a frame the
     * relay altered, dropped or reordered throws here, as a stream the TD
     * refused or ended in an error event (`e.unverified`: its status and
     * error), and the deltas shown must be discarded.
     *
     * `options.reference` (64 lowercase hex digits, a fresh one for each
     * request) asks a stream the gateway bills: it is sealed inside the
     * question and sent as `x0ne-usage-reference`. The result then holds
     * `usage`: `prompt_tokens`, `completion_tokens`, `zero` and
     * `record_b64`, from the usage record the TD signed, checked against the
     * receipt. A stream of another kind, without its record or with one that
     * does not check throws, and the deltas shown must be discarded; a
     * stream the TD ended in an error throws with `e.usage`, a checked record
     * of no tokens.
     */
    async chatStream(body, onDelta, { reference } = {}) {
      const metered = reference !== undefined;
      const s = sdk.call(OP_SEAL_CHAT_STREAM, {
        key: v.key,
        body,
        ikm_hex: hex(random32()),
        now: nowSeconds(),
        reference_hex: reference,
      });
      // OP_STREAM_FINISH takes the stream handle; until then a failure
      // leaves it held, so it is closed.
      let taken = false;
      try {
        const request = fromBase64(s.request_b64);
        const resp = await fetch(`${baseUrl}/v2/e2e/chat`, {
          method: "POST",
          headers: {
            ...headers,
            "content-type": "message/ohttp-chunked-req",
            ...(metered ? { accept: METERED_STREAM, "x0ne-usage-reference": reference } : {}),
          },
          body: request,
        });
        if (!resp.ok) throw new Error(`gateway ${resp.status}: ${await resp.text()}`);
        // The type is held to what was sealed before a byte is read.
        if (metered) {
          const type = resp.headers.get("content-type") ?? "";
          sdk.call(OP_STREAM_PUSH, { stream: s.stream, bytes_b64: "", media_type: type });
        }
        const reader = resp.body.getReader();
        let frames = 0;
        let bytes = 0;
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          frames += 1;
          bytes += value.length;
          const pushed = sdk.call(OP_STREAM_PUSH, { stream: s.stream, bytes_b64: toBase64(value) });
          if (onDelta) for (const delta of pushed.unverified_deltas) onDelta(delta);
        }
        taken = true;
        const finished = sdk.call(OP_STREAM_FINISH, { stream: s.stream, now: nowSeconds() });
        finished.request_len = request.length;
        finished.response_len = bytes;
        finished.frames = frames;
        return finished;
      } finally {
        if (!taken) sdk.call(OP_CLOSE, { handle: s.stream });
      }
    },
    /** Drops the verified key: no question is sealed to it afterwards. */
    close() {
      sdk.call(OP_CLOSE, { handle: v.key });
    },
  };
}
