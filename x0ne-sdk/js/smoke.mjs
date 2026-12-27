// Node smoke test of the wasm32 build against the simulated TD or a carrier
// in front of the TD's routes (x0ne-infer src/e2e_sdk_tests.rs and
// src/e2e_td_tests.rs, wasm_* tests; scripts/sdk-wasm.sh, scripts/e2e-local.sh).
// Usage: node smoke.mjs <x0ne_sdk.wasm> <base url> <policy json> <question> [bearer file]
// The bearer file (the relay's local key file) is read, never passed in argv.
// Prints one JSON line: the verified key's summary and the opened answer,
// or {"error": ..., "code"?: ..., "unverified"?: ...} with exit code 1. With X0NE_SMOKE_STREAM=1
// the question goes as a sealed stream (`chatStream`): `streamed` counts the
// frames and the unverified deltas, and says whether they matched the
// verified text; X0NE_SMOKE_REFERENCE=<64 hex digits> asks that stream with
// a usage reference (`usage`: its checked counts). With
// X0NE_SMOKE_TLOG_FILE=<file>, the log's last verified
// checkpoint is kept in that file between runs, as a page keeps it in
// localStorage (x0ne-infer src/e2e_sdk_tests.rs, wasm_in_node_keeps_…).
// X0NE_SMOKE_STORAGE stands a page's localStorage in: "refused" throws a
// SecurityError on access, "full" a QuotaExceededError on every write,
// "full-collateral" on the write of Intel's documents alone, "stale-full" on
// every write over an older memory of Intel's documents already stored,
// "corrupt" holds a truncated memory of Intel's documents and "null" the
// JSON null in its place (`stored`: what the storage holds under that key
// afterwards), "working" is a storage that works, "read-once" holds a memory
// of Intel's documents whose root CA CRL is dated 2100 and lets each key be
// read once, every later read throwing a SecurityError, and "throwing-store" hands
// connect() a collateral store of the integrator's whose save throws; the
// output then says whether the key verified before it was closed
// (`key_closed`: the first handle of the instance is no more).
// X0NE_SMOKE_RECONNECT=1 calls connect() a second time on the same page, as a
// page renews its key: `reconnect` says what each call handed the module
// (`handed`) and the log size the second one remembered (`tlog_before`).
// X0NE_SMOKE_MODULE stands an older module in: "old" drops
// `evidence_until_unix` from what the module returns for a verified key,
// "odd" makes it a text.
// X0NE_SMOKE_INTERLEAVE=<file> makes two connect() calls at once and asks no
// question: the first to start is held at its collateral request until the
// other has verified and kept its documents, then answered with the
// collateral of <file>, an older genuine one. The one line printed is
// `interleaved`: the root CA CRL date the other kept (`kept_by_first`), the
// one the storage holds afterwards (`stored_after`), what became of the held
// call (`second`) and what each handed the module (`handed`).

import { readFile } from "node:fs/promises";
import { readFileSync, writeFileSync } from "node:fs";
import { load, connect } from "./x0ne-sdk.mjs";

// Every buffer TextEncoder hands out (the loader encodes each input to the
// module in one), kept to see whether the loader zeroed it after its call
// (an input to OP_VERIFY_KEY holds the batch secret).
const encoded = [];
const encode = TextEncoder.prototype.encode;
TextEncoder.prototype.encode = function (text) {
  const out = encode.call(this, text);
  encoded.push(out);
  return out;
};
/** Whether every buffer encoded so far, and at least one, is all zeros. */
const encodedWiped = () => encoded.length > 0 && encoded.every((b) => b.every((x) => x === 0));

/** A `{ load, save }` store over one file; nothing kept when it is unset. */
function fileStore(path) {
  if (!path) return undefined;
  return {
    load: () => {
      try {
        return readFileSync(path, "utf8");
      } catch (e) {
        if (e && e.code === "ENOENT") return null;
        throw e;
      }
    },
    save: (note) => writeFileSync(path, note),
  };
}

// The loader's key and schema for Intel's documents (x0ne-sdk.mjs, collateral_memory.rs).
const COLLATERAL_KEY = "x0ne-sdk/collateral-memory";
const COLLATERAL_SCHEMA = "x0ne-sdk/collateral-memory/v1";
// A memory cut short, as a write interrupted would leave it.
const CORRUPT = `{"schema":"${COLLATERAL_SCHEMA}","seen":{"tcb_info/ea`;

/** A page's localStorage, as X0NE_SMOKE_STORAGE asks it to fail. */
function standInStorage(mode) {
  if (mode === "refused") {
    Object.defineProperty(globalThis, "localStorage", {
      configurable: true,
      get() {
        throw new DOMException("access to localStorage is denied", "SecurityError");
      },
    });
  } else if (mode === "full" || mode === "full-collateral" || mode === "stale-full") {
    const kept = new Map();
    if (mode === "stale-full") {
      kept.set(COLLATERAL_KEY, JSON.stringify({ schema: COLLATERAL_SCHEMA, seen: {} }));
    }
    globalThis.localStorage = {
      getItem: (k) => (kept.has(k) ? kept.get(k) : null),
      setItem: (k, v) => {
        if (mode === "full-collateral" && k !== COLLATERAL_KEY) {
          kept.set(k, v);
          return;
        }
        throw new DOMException("the quota has been exceeded", "QuotaExceededError");
      },
    };
  } else if (mode === "corrupt" || mode === "null" || mode === "working") {
    const kept = new Map();
    if (mode === "corrupt") kept.set(COLLATERAL_KEY, CORRUPT);
    if (mode === "null") kept.set(COLLATERAL_KEY, "null");
    globalThis.localStorage = {
      getItem: (k) => (kept.has(k) ? kept.get(k) : null),
      setItem: (k, v) => kept.set(k, v),
    };
  } else if (mode === "read-once") {
    // 2100-01-01T00:00:00Z: later than any root CA CRL the bench relays.
    const seen = { root_crl: { crl_number_hex: "01", issued_unix: 4102444800 } };
    const kept = new Map([[COLLATERAL_KEY, JSON.stringify({ schema: COLLATERAL_SCHEMA, seen })]]);
    const read = new Set();
    globalThis.localStorage = {
      getItem: (k) => {
        if (read.has(k)) throw new DOMException("the storage is gone", "SecurityError");
        read.add(k);
        return kept.has(k) ? kept.get(k) : null;
      },
      setItem: (k, v) => kept.set(k, v),
    };
  }
}

/** What the stand-in storage holds for Intel's documents, when it can be read. */
function storedCollateral() {
  try {
    return typeof localStorage === "undefined" ? null : localStorage.getItem(COLLATERAL_KEY);
  } catch {
    return null;
  }
}

const [wasmPath, baseUrl, policyJson, question, bearerFile] = process.argv.slice(2);
const storageMode = process.env.X0NE_SMOKE_STORAGE || "";
standInStorage(storageMode);
let sdk;
try {
  const bytes = await readFile(wasmPath);
  const imports = WebAssembly.Module.imports(new WebAssembly.Module(bytes));
  sdk = await load(bytes);
  const headers = bearerFile
    ? { authorization: `Bearer ${(await readFile(bearerFile, "utf8")).trim()}` }
    : {};
  const tlog = fileStore(process.env.X0NE_SMOKE_TLOG_FILE);
  const collateral =
    storageMode === "throwing-store"
      ? {
          load: () => null,
          save: () => {
            throw new Error("the integrator's store failed");
          },
        }
      : undefined;
  // What each connect() hands the module for a key, and the module an older
  // loader's page could have loaded (X0NE_SMOKE_MODULE).
  const handed = [];
  // The batch secrets each connect() drew, kept here to
  // compare them and printed as nothing but their form and whether they
  // differ.
  const secrets = [];
  const moduleMode = process.env.X0NE_SMOKE_MODULE || "";
  const page = {
    call(op, input) {
      if (op === 1) {
        const secret = input.batch_secret_hex;
        const drawn = typeof secret === "string" && /^[0-9a-f]{64}$/.test(secret) && /[1-9a-f]/.test(secret);
        if (drawn) secrets.push(secret);
        handed.push({
          tlog: typeof input.tlog_checkpoint === "string",
          collateral_documents: input.collateral_memory
            ? Object.keys(input.collateral_memory.seen || {}).length
            : null,
          batch_secret: drawn,
          batch_secret_new: drawn && secrets.indexOf(secret) === secrets.length - 1,
        });
      }
      const v = sdk.call(op, input);
      if (op === 1 && moduleMode === "old") delete v.verified.evidence_until_unix;
      if (op === 1 && moduleMode === "odd") v.verified.evidence_until_unix = "soon";
      return v;
    },
  };
  const options = { headers, tlog, collateral };
  if (process.env.X0NE_SMOKE_INTERLEAVE) {
    const older = readFileSync(process.env.X0NE_SMOKE_INTERLEAVE, "utf8");
    const relayed = globalThis.fetch;
    let held = false;
    let release;
    const gate = new Promise((resolve) => {
      release = resolve;
    });
    let reached;
    const atGate = new Promise((resolve) => {
      reached = resolve;
    });
    globalThis.fetch = async (url, init) => {
      if (!held && String(url).endsWith("/v2/e2e/collateral")) {
        held = true;
        reached();
        await gate;
        return new Response(older, {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return relayed(url, init);
    };
    const rootCrlDate = (memory) => memory.seen.root_crl.issued_unix;
    const slow = connect(page, baseUrl, JSON.parse(policyJson), options).then(
      (kept) => ({ session: kept }),
      (error) => ({ error }),
    );
    await atGate;
    const fast = await connect(page, baseUrl, JSON.parse(policyJson), options);
    const keptByFirst = rootCrlDate(fast.verified.collateral_memory);
    fast.close();
    release();
    const late = await slow;
    globalThis.fetch = relayed;
    const stored = storedCollateral();
    const interleaved = {
      kept_by_first: keptByFirst,
      stored_after: stored === null ? null : rootCrlDate(JSON.parse(stored)),
      second: late.error
        ? {
            ok: false,
            code: late.error.code,
            step: late.error.step,
            error: String(late.error.message),
          }
        : {
            ok: true,
            rollback: late.session.verified.collateral_rollback,
            kept: rootCrlDate(late.session.verified.collateral_memory),
          },
      handed: handed.slice(),
    };
    if (late.session) late.session.close();
    // The two calls are what this run is for: it ends here, no question
    // asked (under `strict` the simulated TD's receipt would be refused
    // for a reason of its own, its missing TCB disclosure).
    console.log(JSON.stringify({ interleaved }));
    process.exit(0);
  }
  const session = await connect(page, baseUrl, JSON.parse(policyJson), options);
  const inputsWiped = [encodedWiped()];
  let reconnect;
  if (process.env.X0NE_SMOKE_RECONNECT === "1") {
    const second = await connect(page, baseUrl, JSON.parse(policyJson), options);
    inputsWiped.push(encodedWiped());
    reconnect = {
      tlog_before: second.verified.reference.log.memory.before,
      persistence: second.persistence,
      handed,
    };
    second.close();
  }
  // No `model`: the request is answered under the one model the TD serves.
  const messages = [{ role: "user", content: question }];
  let answer;
  if (process.env.X0NE_SMOKE_STREAM === "1") {
    const deltas = [];
    const reference = process.env.X0NE_SMOKE_REFERENCE || undefined;
    const show = (d) => deltas.push(d);
    answer = await session.chatStream({ stream: true, messages }, show, { reference });
    answer.streamed = {
      frames: answer.frames,
      deltas: deltas.length,
      unverified_matches: deltas.join("") + answer.final_deltas.join("") === answer.text,
    };
  } else {
    answer = await session.chat({ messages });
  }
  session.close();
  let closed = false;
  try {
    await session.chat({ messages: [{ role: "user", content: question }] });
  } catch (e) {
    closed = String(e.message).includes("no verified key");
  }
  console.log(
    JSON.stringify({
      wasm_bytes: bytes.length,
      wasm_imports: imports.length,
      verified: session.verified,
      persistence: session.persistence,
      reconnect,
      inputs_wiped: inputsWiped,
      closed,
      ...answer,
    }),
  );
} catch (e) {
  const out = { error: String(e && e.message ? e.message : e) };
  if (e && e.code !== undefined) out.code = e.code;
  if (e && e.step !== undefined) out.step = e.step;
  if (e && e.unverified !== undefined) out.unverified = e.unverified;
  if (e && e.usage !== undefined) out.usage = e.usage;
  out.stored = storedCollateral();
  if (sdk) {
    // The first handle of this instance is the key connect() verified.
    try {
      sdk.call(4, { handle: 1 });
      out.key_closed = false;
    } catch (closed) {
      out.key_closed = String(closed.message).includes("no handle 1");
    }
  }
  console.log(JSON.stringify(out));
  process.exit(1);
}
