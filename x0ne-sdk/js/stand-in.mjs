// The loader's own ordering around its two memories, against a stand-in
// for the module and for the network: no wasm, no socket (x0ne-infer
// src/e2e_sdk_tests.rs, wasm_loader_* tests; scripts/sdk-wasm.sh runs them
// where Node is). The page's storage holds a checkpoint of size 1 and the
// reference shows a larger log, so connect() asks the integrator's
// `consistency` for a proof from the remembered size.
// Usage: node stand-in.mjs <mode>, one JSON line out.
//   moved       while the first proof is fetched, another connect() of the
//               page stores a checkpoint of size 2
//   restless    the checkpoint moves at every fetch
//   read-fails  the storage also holds a memory of one of Intel's
//               documents; each key is read once, every later read throws
// `asked`: the sizes a proof was asked from; `handed`: for each key the
// module verified, the checkpoint size, the proof and the number of Intel's
// documents it was handed (null: no memory).

import { connect } from "./x0ne-sdk.mjs";

const TLOG_KEY = "x0ne-sdk/tlog-checkpoint";
const note = (size) => `stand-in.invalid/log\n${size}\nroot\n\nsignature\n`;
const sizeIn = (checkpoint) => Number(String(checkpoint).split("\n")[1]);

const COLLATERAL_KEY = "x0ne-sdk/collateral-memory";
const memoryOfOne = JSON.stringify({
  schema: "x0ne-sdk/collateral-memory/v1",
  seen: { root_crl: { crl_number_hex: "01", issued_unix: 4102444800 } },
});

const mode = process.argv[2] || "";
const kept = new Map([[TLOG_KEY, note(1)]]);
if (mode === "read-fails") kept.set(COLLATERAL_KEY, memoryOfOne);
const read = new Set();
globalThis.localStorage = {
  getItem: (k) => {
    if (mode === "read-fails") {
      if (read.has(k)) throw new DOMException("the storage is gone", "SecurityError");
      read.add(k);
    }
    return kept.has(k) ? kept.get(k) : null;
  },
  setItem: (k, v) => kept.set(k, v),
};
globalThis.fetch = async () => ({ ok: true, json: async () => ({}), text: async () => "" });

const handed = [];
const sdk = {
  call(op, input) {
    if (op !== 1) return { ok: true };
    handed.push({
      checkpoint_size: input.tlog_checkpoint === undefined ? null : sizeIn(input.tlog_checkpoint),
      consistency: input.tlog_consistency ?? null,
      memory_documents: input.collateral_memory
        ? Object.keys(input.collateral_memory.seen).length
        : null,
    });
    return {
      ok: true,
      key: handed.length,
      verified: { evidence_until_unix: 4102444800, tlog_checkpoint: note(3) },
    };
  },
};

const asked = [];
const consistency = async (oldSize) => {
  asked.push(oldSize);
  // What another connect() of the page does meanwhile: it stores a newer checkpoint.
  if (mode === "restless") kept.set(TLOG_KEY, note(oldSize + 1));
  if (mode === "moved" && asked.length === 1) kept.set(TLOG_KEY, note(2));
  return `proof from ${oldSize}`;
};

const out = { asked, handed };
try {
  const policy = { reference_tlog_proof: `proof\n\n${note(1000)}` };
  await connect(sdk, "http://stand-in.invalid", policy, { consistency });
} catch (e) {
  out.error = String(e && e.message ? e.message : e);
}
console.log(JSON.stringify(out));
