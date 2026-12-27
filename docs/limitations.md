# Limitations and scope

## Honesty section — stated limitations

The verdict's `verifier` string carries the verifier's own limitations,
verbatim, so a client reads them from the receipt rather than from
documentation that can drift. It does not carry all of the list below. Today:

- The TD attributes are judged by the groups of Intel's TDX Module ABI
  (348551-008, table 3.23), server and client side: a debug or profiling
  bit (15:0), MIGRATABLE, or a reserved bit Intel says must be 0 (26:23,
  55:32, 61:56) refuses; SEPT_VE_DISABLE, the SEC bits Intel marks positive
  (22:18 among them, which Intel lets a verifier accept) and the two defined
  OTHER bits, TPA and PERFMON, are accepted. A TDX module that defines one of
  the reserved bits is refused until a release accepts it. XFAM, the CPU
  features the host grants the TD, is neither parsed nor judged.
- Collateral is fetched at process start, then re-read every hour against the
  same quote (`tcb_standing`, since 2026-10-23): a verdict against the
  platform (a status Intel does not accept, no matching level, a TDX module
  version with no identity or no level in the tcbInfo, a revoked PCK or PCK
  CA, an evaluation below the floor) stops the answers for good, a 503
  naming it before the model runs, until a restart re-attests; collateral not
  fetched or not readable leaves the last verdict standing for at most the
  collateral age limit (24 hours), then the answers stop too. The statuses a
  receipt carries are as of the last verdict, not re-verified per request.
- PCK revocation: since 2026-10-18 the PCK certificate is checked against
  Intel's PCK CRL (PCS v4 `pckcrl`, fetched with the collateral, by the TD at
  start-up and by the client at each verdict). A listed PCK refuses (65); a
  CRL that is missing, outside its thisUpdate to nextUpdate window, or not
  signed by the PCK's own issuer refuses (76). `x0ne-infer` outside cloud
  mode exits 76 for both, with the rest of the live collateral. Since
  2026-10-23 the root CA CRL is read too (`tcb::verify_root_crl`, from the
  root certificate's own CRL distribution point,
  `certificates.trustedservices.intel.com/IntelSGXRootCA.der`; `--root-crl-url`
  in `x0ne-infer`): the PCK CA that issued the PCK and Intel's TCB signing
  certificate listed refuse (65); a root CRL missing, outside its window, not
  the root's or carrying a critical extension refuses (76). Measured on
  2026-10-23: CRL number 1, issued 2026-02-26 until 2027-02-26, no revoked
  certificate; PCS v4 `/rootcacrl` answered 404. Issued for a year, it is
  judged by its own window and not by the 24-hour age limit, so a cache can
  serve the root CRL of the day before a revocation for the rest of its year;
  Intel's root has revoked nothing since 2018 (`tests/root_crl_live.rs`).
  Intel's model here is the
  CRL, not OCSP: measured on 2026-08-22, the Intel SGX TCB Signing
  certificate carries a CRL distribution point and no OCSP responder at all.
  TCB recovery is carried by the live tcbInfo levels.
- The later quotes of a session are held to the document's verdict, not
  judged against Intel's collateral again. Each connection's session quote
  and the recipient quote of a model key's release are verified to the
  pinned Intel root (`pcs::verify_tdx_chain`), then must show the document's
  PCK, its TD report up to `report_data`, and its quoting enclave, read in
  the QE report the PCK signs: MRSIGNER, ISVPRODID, ATTRIBUTES and
  MISCSELECT equal to those of the document's QE report, which Intel's
  signed QE identity was judged on, and an ISVSVN that is not lower
  (`tcb::same_quoting_enclave`, in the relay and in x0ne-sdk; 88 otherwise).
  MRENCLAVE is not compared: Intel's QE identity names none, and an update
  of the QE on the host changes it. What that leaves: a status Intel gives
  the platform or the QE after the document's verdict, and a PCK revoked
  after it, are read at the next verdict on a document, not at a session
  quote; and ATTRIBUTES is compared whole, XFRM included, where Intel's
  identity masks XFRM, so a QE restarted with other XSAVE features is
  refused until a new document is verified.
- TCB policy (`tcb::TcbPolicy`: a floor since 2026-10-22, two modes since
  2026-10-28). Intel PCS publishes two tcbInfo answers for a platform:
  `standard`, its default, which follows a TCB recovery "commonly 12 months
  after public disclosure" (Intel PCS API), and `early` (`update=early`),
  Intel's latest. Measured on 2026-10-28 for FMSPC `00806f050000`, the GCE
  a3-highgpu hosts: `standard` was TCB evaluation 20 and rated the platform
  level of 2025-08-13 UpToDate; `early` was evaluation 22 and rated the
  level of 2026-02-11 OutOfDate under INTEL-DOC-10003, INTEL-SA-01439 and
  INTEL-SA-01442; the same SVNs match both levels (`tcb.rs`, on Intel's
  signed answers of that day).
  - `transparent`, the default of the TD and of the relay. The platform and
    the QE must be UpToDate or SWHardeningNeeded under Intel's `standard`
    tcbInfo and QE identity (evaluation 20 or later); any other status
    `standard` gives (OutOfDate, Revoked, a configuration-needed one)
    refuses (76), and so does any collateral issued more than 24 hours
    before the verdict. The TD and the relay also
    fetch `early` and rate the platform, its TDX module and its QE under it
    (evaluation 22 or later, the same age limit), without refusing on what
    it says. What it says (the platform's TCB date, its status under
    evaluation 22, the advisory IDs Intel lists against its level, its
    module and its QE) is written in the attestation document, the relay's
    verdict (its `tcb` field and the last line of its summary), every signed
    receipt (`tcb`, schema `x0ne-infer/tcb-disclosure/v1`), `/x0ne/v1/status`
    and the client's VERIFIED line: "VERIFIED. Platform TCB 2026-02-11,
    OutOfDate under Intel's TCB evaluation 22; Intel advisories not fixed:
    INTEL-DOC-10003, INTEL-SA-01439, INTEL-SA-01442 (transparent TCB
    policy)." This mode guarantees transparency, not protection: a platform
    Intel's latest collateral rates OutOfDate is served, and the advisories
    it names are not fixed on that platform. When `early` cannot be read, is
    below evaluation 22 or is older than 24 hours, the line says so, names
    no advisory, and does not say the platform is up to date. The TD
    re-reads both every hour; a re-check that cannot read `early` keeps the
    last view and says when it was read.
  - `strict`, the client's choice (`x0ne-engine-proxy --tcb-policy strict`,
    `x0ne cloud up` or `run --tcb-policy strict`;
    `--min-tcb-evaluation N` implies it, and with `--tcb-policy transparent`
    is a usage error, 2). The relay judges the TD on `early`, evaluation 22
    or later, as every verdict did from 2026-10-22 to 2026-10-28: a
    platform, module or QE that is not UpToDate or SWHardeningNeeded there
    is refused (76) and receives nothing. The TD itself serves under
    `transparent`, so a strict relay also reads each receipt's disclosure
    and ends the session (76) when the TD's latest view is missing, not
    accepted, below its floor or older than its age limit. The GCE hosts of
    2026-10-28 above are refused under `strict` and served, named, under
    `transparent`.
  - Neither mode is looser than the build. The relay refuses
    `--min-tcb-evaluation` below 22 and `--max-collateral-age` above 86400
    as a usage error (2), and names the policy it applies (mode, floor, age)
    in its `config` event and on the verdict's CPU line. `x0ne cloud
    up` and `run` take the same options, refuse a looser value before any
    quote, and refuse a relay whose config names a looser policy than asked
    or none (95, nothing created); a config without a mode is a relay from
    before 2026-10-28, which is strict. The other `cloud` commands, which
    start no relay, refuse the options (2). A looser floor takes a new
    build. The SDK's caller-sealed path (`docs/sdk-e2e.md`) applies the same
    two modes with the same function (`tcb::judge_live`), on both answers
    the caller fetched, `transparent` by default and `strict` on the
    caller's request, and returns the same disclosure with the verified key;
    under `strict` it holds every receipt to Intel's latest view, as the
    relay does. Its floor and age limit are this build's: a caller can
    shorten the age, neither lower the floor nor lengthen the age (since
    2026-10-28; until then the SDK judged `early` alone, as `strict`).
    Under `strict` it refuses a receipt whose view of Intel's latest
    collateral is dated more than 300 s after the caller's clock (since
    0.2.0-beta.9); within those 300 s the view counts as judged now.
  - The SDK keeps no key past its evidence (since 0.2.0-beta.9). A key it
    verified holds until `evidence_until_unix`, the first second at which
    one of its own checks would refuse the same bytes: the session's end
    less the relay's minute, a certificate past its notAfter (PCK chain,
    Intel's collateral signer, Google's endorsement signer, NRAS's `x5c`, a
    delegated OCSP responder, a pinned CA 001), Intel's TCB info, QE
    identity or PCK CRL past its nextUpdate or its age limit, the root CA
    CRL past its nextUpdate, an NRAS token at its `exp`, a GPU certificate
    chain past the date NRAS signed for it, a stapled OCSP `good` past its
    nextUpdate or its age limit under `required`, the reference's log
    admission past the age of its quorum, its signature at an OpenPGP
    expiration time (its own, the archive key's and its self-signature's,
    the subkey's, its binding's and its back-signature's). No clock skew
    extends any of these ends, and no caller moves the deadline: it is read,
    not written. It seals nothing from then on (the C ABI refuses with
    code 110, `key-expired`), and releases no model key to that TD. A chain
    NRAS does not date, or dates with a day the calendar does not have,
    refuses the GPU. The certificate chain inside the GPU's evidence is not
    read for an end of its own: NRAS's verdict on it holds until its token's
    `exp`, an hour on the runs measured. This holds on the
    caller's clock, and says nothing of what changed at the TD or at Intel
    before that second: a revocation published and not relayed is seen
    only by a new key.
  - The SDK holds Intel's documents to the caller's memory of the newest it
    saw (since 0.2.0-beta.9, on the model of The Update Framework's
    rollback protection, specification 1.0.37 sections 5.4.3 and 5.5.5):
    a TCB info of a lower evaluation or an older issueDate for its FMSPC
    and channel, a QE identity the same, a PCK CRL or the root CA CRL of a
    lower number or an older thisUpdate, is refused under `strict` and
    named under `transparent`; a CRL without a number is not taken where
    one is known. A memory that cannot be read (an explicit `null` is
    one), or too full (256 documents)
    to keep the documents of a key, refuses the key (76) and is never
    cleared or trimmed by the SDK or its JS loader. In a page the loader's
    memory never goes back, two `connect()` calls at once included; between
    two tabs of one origin nothing orders their writes to `localStorage`.
    A fresh memory starts at a floor compiled
    into the release from Intel's documents in the repository (0.2.0-beta.9:
    evaluation 22 `early`, 20 `standard`, root CA CRL number 1), which a
    test moves with each release. It does not make a document Intel's
    latest: a caller that never saw the newer one, on a release older than
    it, takes the older one; the memory is the caller's to keep, one lost
    starts over at the floor, and whoever writes it can put an older one
    back. The SDK opens no connection to Intel: a client fetching there
    would tell Intel when and where x0ne is used.
  - Neither mode sees a vulnerability Intel has not yet put in its
    collateral, or a recovery newer than the day's `early` answer.
    A PCS cache in front of the TD (a PCCS behind `x0ne-infer --pcs-url`)
    that keeps collateral longer than 24 hours is refused (76) at every
    verdict: availability, not a bypass. The GCE a3-highgpu-1g host of
    2026-10-18 is UpToDate under evaluation 22
  (`tests/tcb_policy_live.rs`). On 2026-10-25, four VMs of that type in
  us-central1-a, created between 15:20 and 18:12 UTC, landed once on a host
  rated UpToDate and three times on a host of FMSPC `00806f050000` rated
  OutOfDate (level dated 2026-02-11): the TD refused those three (76) and
  served nothing, under the policy of that day, which was `strict`'s. Four
  VMs on one day: no share of GCE hosts follows from them. The relay sees that refusal only as a TD that does not answer,
  until its boot deadline (39 minutes after
  creation for `qwen3:32b`). `x0ne cloud up` also reads the VM's
  serial console while it waits: a status block that shows a final refusal
  of x0ne-infer after two restarts ends the wait, and the VM is deleted
  (exit 97; the list of final refusals and why is in `docs/cloud.md`, step
  8). On the consoles of 2026-10-25, that block is the one at 61 s of
  uptime. On the two real `up` of that day that reached it (the client that
  reads the console, `docs/hardware-runs.md`), it ended the wait 95 s after
  the VM was RUNNING, and the VM
  was gone about 200 s after its creation (estimated 0.40 USD each, against
  0.82 USD for the VM deleted by hand seven minutes after its creation).
  The console is unverified text: it can end the wait, nothing else. A
  console that cannot be read leaves the wait to the boot deadline, and the
  VM is billed meanwhile.
- NRAS chain anchored at NVIDIA's intermediate CAs 004 and 005 (NVIDIA
  publishes no root for them). Their own signature by CA 001 cannot be
  checked, so each is pinned as its whole certificate, validity window
  included; one NVIDIA re-issues is refused until it is pinned. Revocation
  of that chain: NVIDIA publishes both a CRL and an OCSP responder. Since
  2026-10-31 the relay, the TD's own gate and the SDK judge OCSP responses
  stapled with the token (`nras_ocsp.rs`, RFC 6960: signed by the issuer or
  by a responder it issued and marked for it, `thisUpdate` not after now,
  `nextUpdate` required as RFC 5019 asks and not before now, issued at most
  a day ago as Intel's collateral, the nonce echoed when one was sent),
  under a policy every verdict names: `required`, the default of a policy
  written without one, refuses anything short of a verified `good`;
  `transparent`, what production verifies with, refuses a verified
  `revoked` and names the rest. No TD staples a response yet, so every
  verdict says "no response stapled"; the intermediate's own status cannot
  be verified without CA 001, which NVIDIA does not publish; the CRL is not
  read. Measured 2026-10-31 on the vendored certificates: the intermediates
  name the responder `ocsp.ndis.nvidia.com`, the leaf under 004 names none,
  the leaf under 005 names NVIDIA's Vault PKI without a responder URL.
- The attestation this process serves on has a lifetime: the key-release
  lease, 24 hours. Past it the server refuses new requests and says so —
  restart to re-attest. A generation still running then stops at its next
  step. A receipt leaves only if the lease is judged live immediately
  before its signature and again immediately after it; otherwise a whole
  answer gets that refusal, and a stream that has started ends with an
  error event after the text it already sent, which its caller keeps
  without a receipt. Nothing bounds the time between the two judgments:
  the thread that signs can be suspended there. The lease's end on the
  monotonic clock, and a standing lost to a verdict, do not come back once
  passed, so the second judgment still catches them: a receipt that leaves
  was signed before them. A standing that went past its age limit and was
  renewed between the two judgments is not seen: its receipt leaves,
  signed while the standing was stale. Past the second judgment nothing is
  judged again: a lease that ends while the signed answer is written out
  does not recall it. No request is admitted on a stale proof, but nothing
  re-attests by itself either.
- The key broker is v0: the key is `X0NE_INFER_KEY_HEX`, set by whoever
  starts the process. It sits in the process environment from launch, before
  any proof. The server removes it from its environment at start-up,
  zeroizes the hex string and the parsed 32 bytes, and overwrites the value
  with zeros in the exec-time block the kernel shows as `/proc/<pid>/environ`
  (measured 2026-10-22, `keys.rs` test). Until that first step of `main`,
  and in the environment of the launcher (a shell, a unit file), the value
  is readable. The release *decision* (proof,
  freshness, lease) runs before the broker decodes the key and releases it
  for the model's loading, but whoever sets the
  variable holds the key. In cloud mode no such variable exists: the session
  key comes from the relay, and a model owner's key comes from the owner's
  relay wrapped to the attested TD ([docs/model-key.md](model-key.md),
  simulated TD only, never run on hardware).
  Not in the verifier string.
- **The published measurements (`measurements/*.json`) are measured once
  and not signed** — see
  [Pinning an image](pinning.md). The published file is the default pin and a release
  refuses without one (exit 87). `measurements/0.2.0-beta.10.json` names the
  RTMR1 and RTMR2 of one GCE boot of x0ne-cvm 0.2.17 (2026-12-23), checked against
  the reference x0ne's archive key signed for that image. `measurements/0.2.0-beta.7.json`,
  `measurements/0.2.0-beta.8.json` and `measurements/0.2.0-beta.9.json` name the
  RTMR1 and RTMR2 of one GCE boot of x0ne-cvm 0.2.4 (2026-10-25), equal to
  what the same predictor computed for that image, with TEST provenance: a
  release build refuses them (exit 87). `measurements/0.2.0-beta.6.json` names
  no register; `measurements/0.2.0-beta.5.json` names the
  RTMR1 and RTMR2 of one GCE boot of x0ne-cvm 0.2 (2026-10-17), equal to what
  the x0ne OS measurement predictor computes for that image. Their `signature` is null, so a client
  trusts them as far as it trusts the binary it runs. A debug build
  whose file names no register serves anyway and says in its `verifier`
  string that nothing is pinned. An operator who
  controls the guest image controls what runs inside the enclave until a
  client pins it.
- The browser console (`GET /`) verifies receipts only — WebCrypto has
  no DCAP verifier. Its "verdict" pill and its environment label are the
  server's own statement, and the session key it checks signatures against
  is the one the server published, not one the page verified against a
  quote. The page itself is served by the server under test, so it cannot
  protect you from that server.
- The GPU half is bound to this machine by comparing each per-GPU token's
  `ueid` to the serial of the attestation certificate read from the local
  GPU over NVML. That derivation is taken from NVIDIA's nvtrust SDK
  (`cc_admin.py`). It has met production NRAS tokens in cloud mode on
  2026-10-14, 2026-10-17 and 2026-10-18: the TD (`attest_v2`) and the relay
  both apply it and refuse on a mismatch, and each time the TD served and the
  relay's verdict was VERIFIED. If
  NRAS derives `ueid` otherwise, the server refuses genuine hardware and prints
  both values — it fails closed, not open. The serial is read through the
  guest's NVIDIA driver, so this binds the token to what the driver reports,
  inside a guest the TDX half attests. In cloud mode the client pins that
  guest's image by its signed reference; outside it, the server pins by
  default the measurements of this tree, taken from one boot and not signed,
  and its operator can give others.
- Time comes from the host: every freshness window (collateral, token
  expiry, gate staleness) rests on a clock the operator can move. On the GPU
  path a rollback of more than five minutes is now refused, because the NRAS
  token answers our nonce and carries the time NVIDIA signed it — the one
  timestamp here the host does not choose. The 24 h key lease, since 2026-10-11, also
  runs on the guest's monotonic clock and ends if the wall clock goes back
  more than 60 s; a host that pauses the guest pauses that clock too. As of
  2026-12-04 the rate of that clock is not protected from the host either:
  the TD's kernel takes its clock calibration from the hypervisor, so the
  host can make it run fast or slow, and the 24 h are hours of that clock
  (deduced from the kernel's source, not measured on a TD). A model owner's
  grant ends on the guest's wall clock as well: held back, the TD serves
  past the grant's `not_after_unix` by as much, within that 24 h
  ([docs/model-key.md](model-key.md)).
- Outside cloud mode the transport is not attested. That server speaks
  plain HTTP; the scripts here reach it over ssh to the guest's `sshd`, which
  runs in a guest image that is not pinned. Cloud mode has an attested
  channel ([attested-channel.md](attested-channel.md)).
- The relay verifies each receipt's origin and output (signature, attested
  session key, model digest, output commitment), not its correspondence with
  the request it answers: no prompt commitment is recomputed from the sent
  request and no per-request nonce is checked (THREAT_MODEL, the row on a
  TD answering with another model or key).
- The PCK and collateral certificate chains are verified to the pinned root
  by signatures and validity dates. Since 2026-10-27 the PCK chain must be
  exactly the PCK, its CA and the root, each naming the next as issuer, the
  CA and the root marked CA by basicConstraints and the PCK not; each
  collateral chain exactly the TCB Signing certificate and the root, the same
  checks applied. The keyUsage of the PCK's CA is not checked, so this is not
  a full RFC 5280 path validation.
- CUDA inference is built with `--features cuda` (`--device cuda`), and
  since 2026-11-04 it is the only way the server serves: `--device cpu` and
  `--attest cpu` exit 90. In cloud mode, the engine before x0ne Core ran on
  an H100 in CC mode on 2026-10-17, 2026-10-18, 2026-10-22, 2026-10-25,
  2026-10-28, 2026-10-30, 2026-10-31 and 2026-11-01
  ([hardware runs](hardware-runs.md)); the speed rows of five of those
  runs are in this repository ([benchmarks](benchmarks.md)), the answers
  themselves are not published. x0ne Core alone, its own bench and not
  this Engine, ran on an H100 in CC mode in a TDX VM on 2026-11-03, from a
  bench image without NVIDIA attestation; its rows are in
  [`bench/results/2026-11-03-h100-tdx-cc-core/`](../bench/results/2026-11-03-h100-tdx-cc-core/).
  This Engine on x0ne Core ran there on 2026-11-04, a TEST measurement; its
  rows are in
  [`bench/results/2026-11-04-h100-tdx-cc-core-e2e/`](../bench/results/2026-11-04-h100-tdx-cc-core-e2e/).
  A run on an H100 in CC mode on 2026-08-21 is reported but not recorded
  here.
- The cloud VM's tcp:443 admits one source by default: this machine's public
  IPv4 address, as Google's name server answers it, as a /32 (since
  2026-10-30; before, `0.0.0.0/0`), or the ranges `--allow-from` names.
  Machines behind the same NAT share that address and reach the port, where
  mutual TLS refuses them. A machine whose address changes during the session
  loses the session: the local API answers 502, then 503, and the VM runs,
  billed, until `--max-run`, Ctrl-C or `down`
  ([cloud.md](cloud.md#the-firewall-rule)).
- NRAS is called without a key by default. `--nras-key-file` (cloud `up` and
  `run`) hands an NVIDIA API key to the VM in the metadata item
  `x0ne-nras-key`, and `x0ne-infer --nras-key-file` sends it as
  `Authorization: Bearer`, but the CVM image of x0ne-OS ignores that item
  for now: with it, NRAS is still called without the key. The key is readable
  by Google and by anyone with access to the project while the VM lives
  ([cloud.md](cloud.md#the-nras-key)). Since 2026-10-30.
- A streamed answer's text (`stream: true`) is passed on before its receipt
  is verified: only the final chunk and `[DONE]` wait for the receipt, and an
  error event in their place says the text above it is not verified. For
  text verified before it is shown, ask with `stream: false`
  ([attested-channel.md](attested-channel.md)).
- A caller-sealed stream ([sdk-e2e.md](sdk-e2e.md#streaming), since
  2026-10-30) hides its text from the carrier and the host, not its shape:
  when it was asked, its question's size bucket, its count of chunks (a
  power of two from 16, so the answer's duration to a factor of two, and
  its length to a factor of two when the text sets the count), a reader
  that leaves. The model's turn, and the place a host can probe (503 when
  taken), end on the stream's own clock at that same count of chunks, not
  a Padme size after the generation; sdk-e2e.md says where they tell more
  (a stream that ends before its generation, a stream not read while its
  generation outlasts its cap, a reader gone). The price is
  the model held up to twice a generation's time, and until its queued
  text has left. The cloud TD keeps no queue (since
  2026-11-23): a stream asked while another holds the model gets a 503 at
  once, `Retry-After: 5` and `code: "busy"`, and is sent again by its
  caller.
  Until then the TD queued it: of two short streams asked together, the
  second's generation started at 1.65 s instead of 1.05 s and its answer
  took 32 chunks (3.2 s) instead of 16 (1.6 s) (2026-10-30). Measured on
  2026-11-23 in the lab with a scripted model at T = 100 ms: of two sent
  together, one took 16 chunks and the other got the busy 503; a stream
  asked alone and the same stream with another sent 0, 50 or 100 ms after
  it took the model had the same head, end (within half a tick) and 16
  chunks. Another caller still reads, from the busy 503s, that a stream
  runs and when its turn ends. The deltas a caller shows
  before `finish` are not verified. Through the relay (since 2026-10-31;
  one stream on hardware on 2026-11-01, [hardware-runs.md](hardware-runs.md))
  the host also reads the frames' count, sizes and timing on the relay's
  loopback, the same as on the TD's TLS.
- On a Linux kernel without upstream commit
  543841d1806029889c2f69f040e88b247aba8e22 ("exec: fix up /proc/pid/comm in
  the execveat(AT_EMPTY_PATH) case"), the process name of a program `x0ne`
  starts (`/proc/<pid>/comm`, what `ps` and `top` show and `pgrep` matches)
  is the number of the descriptor `x0ne` ran it from; `/proc/<pid>/exe` and
  `/proc/<pid>/cmdline` stay right
  ([patch](https://lkml.iu.edu/hypermail/linux/kernel/2501.3/01619.html),
  [first proposal](https://lkml.indiana.edu/hypermail/linux/kernel/2409.3/00706.html)).
- `x0ne` runs a program only when the program's file and its directory
  belong to the account that runs `x0ne` or to root, and it has no option
  that lifts this. Three ordinary setups are closed by it:
  - root running the `x0ne` of a user's install is refused (exit 126): the
    binaries' directory belongs to the user, who is neither root nor the
    account running it. Measured on 2026-12-03 with a release build of this
    tree: as the user `x0ne catalog` prints the catalog, as root it prints
    "belongs to UID 1000, neither you nor root";
  - the `x0ne` of the `.deb`, root's in `/usr/bin`, is refused (exit 126)
    inside a user namespace that does not map root: there root's files
    show the overflow UID, 65534, which is neither. Measured the same day
    with root's `x0ne` and `x0ne-engine` in a root-owned directory, under
    `unshare -r` (the user seen as 0) and under `unshare --user --map-user`
    (the user seen as itself, the mapping bubblewrap makes; bubblewrap
    itself was not run): both print "belongs to UID 65534, neither you nor
    root", where the same command outside the namespace prints the
    catalog. `x0ne-engine catalog`, typed by its own name, printed the
    catalog in both namespaces, and as root from the user's install;
  - `install.sh` run as root with the user's `HOME` kept stops before it
    writes anything: that `HOME` belongs to another account than the one
    installing (`ci/tests/installer.sh`, case `home-foreign`, which runs as
    root).

### A whole answer's time is not padded

Since 2026-12-04 a whole answer leaves the TD as soon as it is built, and
its error or refusal as soon as it is decided. Until then both waited for a
Padme number of 100 ms ticks after the turn began, one second at least.
This is a known weakness, chosen and left open: the wait held every short
answer for a second. On an RTX 5090 with Qwen3-8B, one caller's answer of one
token left after 1.002 s with the wait and leaves after 0.015 s without
(2026-12-04, the TD's router over an in-memory connection, no TLS).

- **Who reads it.** Whoever sees the network between the caller and the
  TD; the VM's host; and, on a TD that serves several callers, another
  caller, who reads it in when its own answer starts behind that one or in
  when the busy 503s stop.
- **The prompt's length.** The time includes the prefill. Measured in the
  same run: with 16 tokens asked, the model ran 0.161 s on a prompt of 20
  tokens and 0.49 s on one of 3827 (the model's run, medians).
- **The answer's length.** Measured in the same run, a prompt of 20 tokens:
  0.015, 0.162, 0.630 and 2.512 s for answers of 1, 16, 64 and 256 tokens
  (medians of 20), where the wait gave 1.002, 1.001, 1.001 and 2.601 s.
- **Whether a turn continued a conversation.** A continued turn computes
  its new tokens only ("Conversations kept between turns", below). Deduced
  from the two items above, not measured on this change.
- **Where an error happened.** An error leaves when it is decided.
  Measured in the same setting: a model's name that is not served was
  refused in under 0.1 ms, and a prompt of 57237 tokens, past the context,
  in 0.051 and 0.067 s (medians of 20, two runs); each left after 1.00 s
  with the wait. A failure of the generation leaves when it happens
  (tested on a paused clock, not measured on a GPU).
- **With lanes** (a batch: `batch` in the session config, which no session
  config written by the CLI asks for yet),
  a whole answer's turn still begins
  on the 100 ms tick edge after the request arrived; the answer leaves when
  it is ready after that edge, or once its request is read when that is
  later, so on the caller-sealed route the time to open the request shows
  as well. Tested
  on a paused clock
  (`server::tests::with_lanes_a_turn_starts_on_the_edge_after_arrival`),
  not measured.

What stays: the bytes of a whole answer and of its error are padded as
before, and every 200 of that run was 16556 bytes with and without the
wait. A stream is unchanged: its frames, their count, its turn's size of
ticks, and the one-second floor of a refusal whose request says it is a
stream. Not measured: an H100, the route through TLS and the relay, and the
caller-sealed route. The
[threat model](../x0ne-infer/THREAT_MODEL.md) has the row "Network, host or
another caller of the same TD timing a whole answer", not countered.

### A batch tells the host how many of the client's requests run

A TD whose session config names a `batch` (scope `client`)
serves the requests of its one client in steps together: up to `slots` of
them share each forward pass, never two clients' (a step holds requests of
one batch key; a caller-sealed request is a key of its own). What the host
of the VM can learn of that client from it:

- **How many of its requests are in flight.** The relay sends the TD as
  many requests at once as the TD's lanes, 32 at most, each on a
  connection of its own:
  the host counts them on the network, as it counted them before the batch
  [deduced from the relay's code, `local_api::td_lanes`].
- **The same count from the GPU's time, with the session engine.** The
  engine of the scope `client` is x0ne Core's blind batch: every step does the
  same work whatever its slots hold, and the time of a decode step did not
  tell 1 live slot from 16 on an RTX 5090 (x0ne Core's README, "The blind
  batch's timing", measured there, not on an H100; the time of a prefill
  step still follows the position of its chunk). The engine of the scopes
  `sealed_caller` and `across_callers`, both off by default, is x0ne Core's
  session engine. It computes only the live requests: its steps take
  longer as more requests run, and the host, who sees each step's transfers
  and the GPU's power, can read how many run [deduced, not measured].
- **Which of its prompts is shorter, to a chunk.** Of the prompts a batch
  is reading, the one with the fewest chunks left goes first, the oldest one
  chunk in two: the order in which the answers start can tell the host the
  rank of the prompts' lengths, where the padding of the requests on the
  network gives a power of two [deduced from the code]. The time of each
  chunk told it already, whatever the order.
- **Not what a request says, nor another client's.** The count is of one
  client's requests; the frames of each stream stay on the 100 ms grid and
  padded, and the batch of one client never computes another client's
  requests in its steps. The scope `across_callers` does: see
  [the next section](#a-step-may-hold-several-callers-requests).

A request whose prompt and answer do not fit a slot (`class` tokens) is
refused (413) before the batch hears of it, where one request at a time
holds the model's whole context. x0ne-sdk refuses a TD whose session config
names a batch under the scope `client`. It takes one under `sealed_caller`,
which is off by default, and so does x0ne-proxy. There a step holds
the requests of one sealed secret. The people who share one x0ne-proxy share
its secret: each can tell from the time of an answer that the others' requests
run [deduced from the code, not measured], and none gets another's text.

### A step may hold several callers' requests

Under the session scope `across_callers`, one step of the GPU may compute the
requests of different callers. It is off by default, and this version allows it
for Qwen3 32B only, 4 callers at a time. x0ne-sdk and x0ne-proxy refuse such a
TD unless they are told to take it (`Policy::across_callers`,
`--accept-across-callers`).

What such a TD leaves open between its callers:

- **The separation between callers is software, not hardware.** TDX is
  there to keep the host out of the TD. It does nothing between two callers
  inside it, and the requests of several are in clear in one memory at once.
  Each caller has its own lane, its own pages of keys and values, zeroed when
  its request ends, and its own sealed answer. A flaw of the engine could
  expose every caller whose request is in memory at that moment, not one.
- **The pace of an answer tells of its neighbours.** The time of each turn of
  the batch is computed from lengths and counts alone. So a caller, and the
  host, can tell how many requests run beside its own and, in part, how long
  their prompts and answers are [deduced from the code; the pace with 1 to 4
  callers measured on 2026-12-26]. A step that runs over its time gives its
  results at least one whole turn later, and that can be seen.
- **A step that fails stops the whole batch.** Every caller in it gets an
  error, and the TD serves nothing more: a request that comes after gets a 503
  with the code `out_of_service`, and may go to another node.
- **One secret has a quarter of the lanes.** At 4 lanes, that is one request
  at a time. One more gets a 503 sealed as its answer: neither the relay nor
  x0ne-proxy sends it again, so its caller must ask again. A secret is not an account.
- **A quarter of the lanes is not a quarter of the TD.** A refused stream
  keeps its place at the TD until its padded turn ends. So a caller who keeps
  opening streams, refused or not, can leave no place to the others [measured
  on a simulated TD, 2026-12-26]. The TD sets no limit by caller: the gateway
  in front of it must.

### What a local caller can still hold at the relay

Since 2026-12-11 the relay bounds its line and takes back the lane of a
reader that stops ([api.md](api.md#what-the-api-honours-and-what-it-refuses)).
What stays:

- **A lane to the end of its padded turn.** A stream's turn at the TD ends
  a Padme size of ticks after it began, not with its last byte: the
  padding is a timing defence, and it is kept. A request the relay sends
  in a lane it has free can so meet a lane the TD still holds; it is
  answered busy and sent again 100 ms later. Measured on an RTX 5090 on
  2026-12-11, 16 callers on the 16 lanes of a batch for ten minutes:
  183 such answers for 488 answers, none lost.
- **A lane until the socket is full.** The relay closes the connection of a
  reader that stops 30 s after that connection last took a byte of the
  answer, and a loopback socket takes many before it is full: the relay
  had read 2.6 MB of each answer from the TD (43 chunks of 60 kB) when its
  writes stalled in the test (Linux 6.12, the reader's receive buffer set
  to 4 KiB; more with the default one). An answer shorter than that is
  written whole into the socket, and its lane is free when the TD's stream
  ends, read or not. On a longer one, a reader that stops holds its lane
  until the socket is full and 30 s more, or until the stream's own end.
  The 30 s run between two writes the connection takes, as the tests
  establish them: a write that takes any byte starts them again, so the
  time a whole answer takes to deliver is not bounded, and a reader that
  takes some bytes within each 30 s keeps its lane
  (`server::tests::a_stalled_writes_wait_is_between_two_bytes_taken`). How
  often a slow reader's socket takes a write is the kernel's, and is not
  measured.
- **What the places hold, and one decoding.** Every chat request the
  relay holds, and every request of a model owner's routes (the key's post
  and the recipient document), takes a place at its head, before a byte of
  its body is read (since 2026-12-13, the key's post and the
  recipient document that day too):
  `P = lanes + max(4 * lanes, 64)`
  places, 65 behind a TD of one lane, 80 behind 16, 160 behind 32, the
  most lanes the relay gives a TD whatever it names
  (`local_api::MAX_TD_LANES`: a TD that names more gets 32, and the relay
  says so once as it starts serving); a request past them is told busy at
  once,
  its body unread, and a body not whole 30 s after its head is cut, 408
  (`local_api::BODY_WITHIN`, the TD's own bound for a body). Through all
  its waits a place holds at most its route's body, `L`: 2 MiB on
  `/v1/chat/completions` (`local_api::MAX_CHAT_REQUEST`), 4 199 460 bytes
  sealed (`x0ne_sdk::e2e::MAX_SEALED_STREAM_REQUEST`), in one buffer of its
  own whatever the parts it comes in (below); a chat body as the
  bytes that go to the TD, written once from its decoded form, which differ
  from those that came by at most 40 bytes for a stream, whose usage the
  relay always asks, and the numbers of the request and of a
  `response_format` schema as the serialiser writes them, the schema's at
  most 16 KiB (its canonical form, which the relay compiles); with it, of a
  schema, its canonical bytes, at most 16 KiB (`local_api::HeldAsk`). One
  chat body is decoded at a time, for the whole relay
  (`local_api::DECODED_AT_ONCE`), in a step that waits for nothing: what its
  decoded form will take is counted before it is built, and a body past
  64 MiB of it is answered 413 (`local_api::DECODED_AT_MOST`). That step
  holds the body (`L`), the decoder's scratch for a string (`2 L` at most),
  the decoded form (64 MiB at most), the bytes for the TD (`L` at most)
  and the typed request the server's rules read from it. The bytes for the
  TD are written into room for the body and 16 448 bytes (a schema's
  16 KiB and 64), never more than the `L` the TD takes, and no further
  (`local_api::for_td_room`: a body that would pass it is answered 413 by
  the relay), and a schema's canonical form is built only
  once its size is counted within 16 KiB (`json_schema::compact_len`,
  since 2026-12-13): the serialiser writes a number its own way (`9e15`,
  four bytes, in eighteen), and until then a body of such numbers that the
  rules do not take was first written whole. By the allocator's count, the
  check of 2 MiB of them held at its most 5.6 MiB more than their decoding
  alone does, 17.6 MiB more when they were a schema; it now holds no more
  than that decoding (`x0ne-infer/tests/relay_decode_bound.rs`). So the
  requests
  hold at most `P × (L + 33 KiB)` and the one step beside them: 133 MiB
  for 65 chat requests and 263 MiB for 65 sealed ones behind a TD of one
  lane, 163 MiB and 323 MiB behind 16, 326 MiB and 646 MiB behind 32, the
  most whatever the TD names; before 2026-12-13 a budget
  of 256 MiB of announced bytes stood for this, and the decoded form of one
  body was not bounded (a first `messages` of 300 000 objects `{"":0}`,
  replaced by a second, took 194.6 MiB). A body is read part by part into
  one buffer, each part let go once it is copied (`local_api::whole`, since
  2026-12-13): the buffer's rooms are the halves, each
  rounded up, of the largest it may take (`L`, or the length the request
  announces), from the smallest of them that is at least 8 KiB and holds
  the body's first part on. So, that part small, it starts between 8 KiB
  and 16 KiB (8 192 bytes on the chat route, 8 203 on the sealed route,
  whose `L` is not a power of two, 9 375 for an announced length of
  300 000), or at the announced length when that is under 16 KiB; each
  next room is twice the last or one byte less; and it ends at `L` or at
  the announced length, never past either. A body that
  announces none is held in the last room its buffer took: at most twice
  its bytes, or the first room when that is more, and `L` at most
  (45 bytes: 8 192; 1 MiB and 45 bytes: 2 MiB).
  For the instant it is copied to its next size the old one and the new
  one are both held: half of `L` more at most for that body, for as many
  bodies at once as the relay has threads, one a processor [by reading
  `x0ne-infer/src/bin/proxy.rs`: tokio's default runtime]. Until then a
  body was kept as the list of its parts until it ended, each with a
  descriptor of 32 bytes and the read buffer it came in: a body of 1 MiB
  in HTTP chunks of one byte, not ended, held 38.5 MiB, and
  51.3 MiB at most, where a place was stated to hold `L`.
  Measured on 2026-12-13
  (`x0ne-infer/tests/relay_body_memory.rs`,
  `x0ne-infer/tests/relay_decode_bound.rs`, the allocator's count, which is
  what is asked of it, not the allocator's own overhead): the densest body
  the rules take, 2 MiB of messages `{"role":"","content":""}`, counted
  59.1 MiB and held 55.4 MiB beyond its bytes while checked; 2 MiB of
  one-character messages decoded in 23.6 times its bytes; 65 bodies of
  2 MiB at once, 134.0 MiB in all; a request asking a schema of 15.6 kB held
  in 15 586 bytes beyond its body as it waits (46 771 before); shapes the
  rules do not take, answered before they are built, nothing decoded; over
  400 drawn shapes, never more than what was counted and the decoder's
  scratch; a chat body of 1 MiB sent to the endpoint in HTTP chunks of one
  byte and not ended, held in 1 548 328 bytes with its connection's
  buffers, 2 072 616 at most while it came, and read apart from the
  HTTP stack in 1 048 576 bytes, 1 572 864 at most
  (`x0ne-infer/tests/relay_body_intake.rs`). One at a time costs a
  request the time the bodies before it
  take to decode: about 0.3 ms for the 22 kB body of a 3 604-token prompt,
  about 200 ms for the densest 2 MiB (that test, its debug build).
  What this does not count:
  - The part of a body that is being copied is held with the buffer for
    that instant: it is a piece of its connection's read buffer, counted
    with that connection's buffers, below, not with the place. A
    connection whose body came in chunks of one byte held 499 752 bytes
    beside the body (the measure above: 1 548 328 less the body).
  - The head of a request, the buffers of its connection and the answers
    are not counted: the TD's answer to a whole chat is read whole, 64 MiB
    at most (`remote_verify::MAX_BODY_BYTES`), and decoded, for each
    request in its turn, and a JSON schema is compiled again for its
    receipt's check [by reading `remote_verify::TdClient::chat_bytes` and
    `local_api::verify_answer`; not measured]. Nothing bounds how many
    connections are open on the endpoint.

  A request told busy at once while it still writes its body may see its
  connection closed before it reads the 503, as hyper closes a connection
  whose body is left unread [not measured]. A body whose last bytes reach
  the relay's socket within its 30 s is still cut if the relay reads them
  after: what counts is when the relay finds the body whole
  (`local_api::tests::streams::a_body_whose_last_bytes_come_after_its_time_is_cut`).
  The local endpoint is its user's own, loopback and behind its bearer.
- **A burst of new connections past the TD's quote bucket takes seconds.**
  The relay opens its connections to the TD one at a time, each with its
  session quote, and the TD takes them from a bucket of as many as it has
  lanes and two more (10 at least, 34 at most, since 2026-12-19), refilled
  at one a second.
  A first burst no wider than the TD's lanes fits: the first questions of
  16 callers of a session batch of 32 lanes, sent at once, had their 15
  new connections quoted back to back and their answers' heads 0.10 to
  0.26 s after the send (lab, at the TD's own tick, a synthetic TD whose
  quotes take no time; a real one adds each quote's own time, one after
  the other).
  Past the bucket each new connection waits for the refill: 16 first
  requests sent at once to a TD of 16 lanes that kept a bucket of 10, as
  every TD did until then, were all at the TD 5.1 s after the first (lab,
  T = 5 ms, the same synthetic TD).

### The prompt's content changes the GPU's speed

A known weakness, left open: it is not a line of code to fix. Measured on
an RTX 5090 on 2026-11-27, on a path this release does not serve (x0ne
Core's prefill of Qwen3-30B-A3B, a mixture of experts): a prompt of one
token repeated finished 3.4 to 4.6 ms earlier, out of 640 ms, than the
bench's text or random tokens of the same length, which did not differ.
Timed step by step, the gap fell on every step that runs on the tensor
cores, at the same rate, and on none of the light ones. With the clock
locked at 1,500 MHz it fell 10 to 40 times, to 0.1 to 0.4 ms, and changed
sign: the repeated prompt then finished slightly later. It did not close,
and the first token came 40 to 64 % later. So the gap follows the clock;
that the clock moved with a power draw that depends on the values computed
is deduced from that pattern, not measured. That would be the class of
[Hertzbleed](https://www.hertzbleed.com/) (USENIX Security 2022) and of
[Hot Pixels](https://www.usenix.org/conference/usenixsecurity23/presentation/taneja)
(USENIX Security 2023).

- **Not measured**: an H100, and the dense Qwen3 models this release
  serves. They run the same kind of tensor-core steps, so the same effect
  is expected there; deduced, not measured.
- **Who reads it**: whoever times a whole answer (above). A stream's frames
  leave on 100 ms ticks, which hide a gap smaller than a tick except when
  it moves the end across a tick's edge; deduced, not measured.
- **Next**: the next H100 run measures the gap with the default clocks and
  with locked clocks, and what locking costs.

gpt-oss, a mixture of experts this release does serve, was measured through
x0ne Core's engine, on 2026-12-20 on the RTX 5090 and on 2026-12-22 on the
H100, there with the copy of x0ne Core this release builds and the cuBLAS its
CVM image ships (13.4.0.1): the time from a prompt's ids to its
first row of logits, fed in passes of 128 positions, the default. Three prompts
of one length were compared, 20 passes each: one token repeated, random ids, and
real text. The time is the median, and the spread the interquartile range:

| Model, GPU | Prompt | One token repeated | Random ids | Real text |
|---|---|---|---|---|
| gpt-oss-20b, RTX 5090 | 2,047 ids | 1881.2 ms (14.1) | 1901.2 ms (17.5) | 1927.7 ms (19.4) |
| gpt-oss-20b, H100 in confidential computing mode | 2,047 ids | 2494.3 ms (0.17) | 2493.8 ms (0.14) | 2493.6 ms (0.20) |
| gpt-oss-120b, H100 in confidential computing mode | 1,000 ids | 1808.6 ms (0.95) | 1808.3 ms (0.10) | 1808.2 ms (0.20) |

On the RTX 5090 the three prompts are 1.1 to 2.5 % apart, more than the spread:
whoever reads the time to the first token, for prompts of a known length, can tell
these three kinds apart over repeated measures. x0ne Core's own gate on this time
(`go6.blind_time`: medians within 1 %, or within three times the spread) passes there
by its spread clause alone; the 1 % clause alone would fail. On the H100 the
repeated token took 0.5 to 0.6 ms more than the two others with the 20b, 0.03 %
at most but more than the spread, and 0.4 ms more with the 120b, 0.02 %: more
than the spread of the two others, less than its own. Random ids and real text
are 0.2 ms apart with the 20b and 0.1 ms with the 120b, within the spread. A
first run on an H100, on 2026-12-20, found the same 0.5 ms with the 20b and no gap
with the 120b, under a spread of 11 ms that would have hidden this one.

- **The cause**: each position reads the weights of the experts chosen for
  it through the GPU's L2 cache, so what is read again follows the routing,
  which follows the text. Deduced, not measured; the clock's part in it (above)
  was not separated.
- **Who reads it**: whoever times a whole answer (above), since gpt-oss is
  served whole and its answer's time holds the prompt's; and the host, which
  sees when the GPU's work starts and ends. Deduced, not measured.
- **Not measured**: whether more than these three kinds of prompt can be
  told apart; the same prompts fed one position per step
  (`--gpt-oss-prefill-chunk 1`); the time of a decode step against the
  experts chosen; the 120b between 1,000 and 8,191 ids; these prompts through
  the TD's server. At 8,191 ids, on 2026-12-25 on an H100 in confidential
  computing mode, the 120b's three medians were 1.0 ms apart at most, 0.006 %:
  more than their spread.

### Conversations kept between turns

Since 2026-10-30 a request may ask the TD to keep its conversation's keys
and values for the next turn (`x0ne.conversation`, [api.md](api.md),
[session-kv-cache.md](session-kv-cache.md)). What that leaves visible, and
accepted as such:

- **The host learns which turns continued a conversation.** A continued
  turn computes its new tokens only, a turn from token 0 its whole history;
  a stream's padding to a Padme number of 100 ms ticks rounds that
  difference, it does not hide it, and a whole answer's time shows it as
  it is (since 2026-12-04, above): on the CPU with Qwen3-0.6B, a second
  turn of 16 390 tokens took 9.9 to 16.0 s continued and 1 716 to 1 952 s
  from token 0 ([measurements](session-kv-cache.md#measurements)). From
  that the host also learns when a conversation was evicted, to within a
  size for a stream. Holding a continued turn to the time of a cold one
  would cancel what the cache saves; the Engine does not.
- **Callers of one TD learn of each other's activity.** One conversation is
  resident at a time: a request of another caller evicts it, and the next
  turn comes back as `turn: 1`, computed from token 0. That tells its caller
  that another request ran in between, not what it asked. No request can
  have the TD compare its tokens with another conversation's: the lookup is
  by handle, never by content.
- **The holder of a live handle can test a guess** about that
  conversation's history, once per turn, from the exact `reused_tokens`
  count. The handle is a bearer secret: on the relay route the relay sees
  it, on the sealed route only the caller does. A handle serves one turn and
  is bound to the route that issued it.
- **What zeroing covers**: every byte x0ne Core derives from a request in
  its GPU memory (KV cache, activations, logits, scratch, cuBLAS's
  workspace) and its host buffers, at the end of every request
  (`x0ne-core/runtime/src/arena.rs`, `Class::ClientData`;
  `x0ne-core/runtime/src/engine.rs`: a session is zeroed when it finishes
  and when it is dropped, on an error or a panic too, a panic inside
  x0ne Core's own prefill or step included), and the copies x0ne Core
  makes of them on the host's heap, before their memory is freed
  (`x0ne-core/runtime/src/wipe.rs`; not what is on the stack or in
  registers). x0ne Core keeps nothing of a request for the next one: no
  conversation, no cache. A failed zeroing, or a panic inside a request,
  poisons the engine, and no request is computed until a new zeroing
  succeeds; memory whose zeroing failed is kept, not freed, until one
  does. On the host, the Engine's own buffers of a request's text are
  zeroed when they are dropped and when they grow
  (`x0ne-infer/src/wiped.rs`): the rendered prompt and its token ids, a
  message of the request and of a whole answer, the rows of logits it
  copies to mask or to sample, the sampler's probabilities, the ids and the
  text generated, the text held back for stop sequences, the decoded
  answer, and a stream's text and frames before they are written
  (`x0ne-infer/tests/wipe_on_drop.rs` reads every block freed while they
  run, the prompt's, the generation loop's, harmony's split of a gpt-oss
  answer, a schema's check of the answer, the sampler's and the stream's).
  Not the copies made by the code the Engine calls: the tokenizer's (its
  encodings of the prompt, its decoding), serde's (the request as parsed,
  a whole answer's JSON body), the HTTP and TLS stacks', `rand`'s
  cumulative weights of a sampled row, the sealed stream's framer and
  seal; nor the request's stop sequences and schema. Nor what a buffer
  held before it was written over in place, a register, a stack, or what
  the kernel swaps out. A process that ends or is killed zeroes nothing;
  its memory goes back to the TD's kernel.
- **The receipt's flag on such a turn is a constant of that path**, as the
  other three are: `kv_cache_shared_between_requests: true` is signed on
  every turn of a conversation, and the `context` block says how many
  tokens were reused, not a measurement that no other request read them.
- **Conversations on x0ne Core: none in this version.** Its backend keeps
  the default of `generate_turn` (`x0ne-infer/src/backend.rs`): a request
  that asks for a conversation gets a 400 naming `x0ne.conversation`, rather
  than an answer without its context, and every turn is computed from token
  0. What this section describes ran on the engine before x0ne Core, which
  only the tests build now ([session-kv-cache.md](session-kv-cache.md)).

### A tool's result can steer the model

A model with tools reads what they return: a web page, a file, a mail. Whoever
wrote that text can write instructions in it, and the model may follow them.
Qwen3's chat template makes it easier: it marks a tool's result with
`<tool_response>` and a call with `<tool_call>`, which are ordinary text, so a
result that holds the same words looks like the template's own. The request's
text is passed to the model as it came, and those words are not removed.

No TEE protects against this, and no receipt shows it. A receipt says that the
attested model wrote this text, calls included, for this prompt. It does not
say that the call is one you want. So your program decides: check the arguments,
and ask a person before a tool that writes, pays, sends or deletes.

The receipt commits to the prompt, in which the tools and the results are
written, under a salt that you receive. Neither the relay, nor x0ne-proxy, nor
the SDK writes that prompt again to check it. `tool_call_id`, `tool_choice` and
the order in which you sent the results of one turn are not in it.

### Qwen3-8B often breaks an apostrophe in code

The arguments of a call are JSON. Qwen3-8B often writes an apostrophe there as
`\'`, which JSON does not allow: the call is then not read as a call, and its
text stays in `content`. When the JSON is right, the code inside may still be
wrong, such as `'Let's go!'` in JavaScript.

Measured on 2026-12-25 with transformers on a CPU, not with this engine (BF16,
thinking off). On 32 requests for SQL, shell, JavaScript or Python with an
apostrophe or a quote in it, one greedy answer each, 7 calls were right, 10
were lost, 13 held code that does not parse and 2 did something else than
asked. On 30 requests of all kinds, three answers each (one greedy, two drawn
at temperature 0.7), 80 answers of 90 were as wanted. Qwen3's other sizes were
not measured.

Nothing here repairs a call. Holding the model to valid JSON from the opening
tag on was tried on the same 32 requests: no call was lost, but only 10 were
right and 20 held code that does not parse. Your program should give the model
the error it gets, and expect some calls in `content`.

### gpt-oss-120b does not pass its quality gate on the H100

x0ne Core holds gpt-oss-120b to a quality gate whose values were written
before the model's first run through its engine (`go5` in x0ne Core's
`refs/thresholds.json`): on five prompts, the engine decoding step by step
is compared with x0ne Core's own f32 reference of the model, each layer's
output and the logits of the prompt's last four positions. A server feeds
the prompt in passes of 128 positions by default, which give each position
the bits one position per step gives (`x0ne-core/PROVENANCE.md`). Run on
2026-12-20 on one H100 80GB in confidential computing mode (a GCP
`a3-highgpu-1g` VM, an Intel TDX guest, not x0ne's image), the gate is red
on two values, each on one prompt:

- on `dev-multiturn`, the largest KL divergence from the reference over
  the last four positions is 0.391, above the gate's 0.2;
- on `en-capital`, the engine's top token is the reference's at 89.9 % of
  the 79 positions, under the gate's 90 %.

Every other value of the gate holds on the five prompts. The 16 greedy
tokens of each prompt, measured beside the gate and not held to it, are
the reference's on four prompts; on `dev-multiturn` the engine's part from
them at the eleventh. An earlier run the same day, with an earlier x0ne
Core, was over the gate on that prompt's KL too (0.243). The cause is not
established.

The gate ran again on 2026-12-22, on a VM of the same type, with the copy of
x0ne Core this release builds, under the cuBLAS x0ne's CVM image ships
(13.4.0.1) and under the one of the runs above (13.6.0.2): every value it
prints is the same under both, and those of the last positions and the top-1
agreement are the ones of 2026-12-20. It is red on the same two values. The
greedy tokens, run under the image's cuBLAS, part at the same place.

vLLM 0.35.0, serving the same release on a VM of the same type (H100 80GB,
Intel TDX, confidential computing on) on 2026-12-21, was compared with the
same reference on the same five prompts through the 20 most likely tokens
it gives at each position. On `dev-multiturn` its KL over the last four
positions is at least 0.251, a lower bound those 20 tokens prove: vLLM is
over the gate of 0.2 on that prompt too, so the excess there is shared with
vLLM; x0ne Core's is 0.391. On `en-capital` vLLM's top token is the
reference's at 92.4 % of the positions; x0ne Core's 89.9 % is 71 positions
of 79, one position under the gate's 90 %.

gpt-oss-120b is served with the gate red, its values unchanged: none was
moved to let the model pass. Every receipt of the model signs this in one
line, `model_reservation`: the gate, the two prompts, the values and their
thresholds. The text of an answer carries nothing of it, and a receipt
checked with 0.2.0-beta.9 is accepted by its `x0ne-sdk` without a warning and
refused by its `receipt::verify_signed` ([api.md](api.md#gpt-oss-harmony-its-channels-and-its-reasoning-effort)).
What ran on that H100 is in [models.md](models.md#gpt-oss-120b-on-an-h100).

The gate's five prompts hold 79 to 326 tokens. The model is served up to 8192
tokens, the prompt and the answer together. At that length it was compared with
the reference on 2026-12-25 on two texts only, of 8,000 tokens each, on one
H100: on neither does its top token equal the reference's at 90 % of the
positions, the gate's bound.

## What is left, in full

Today, this is **not end-to-end confidential**, and the cloud path
does not start from this source tree: its relay, built without debug
assertions and without `test-archive-key`, pins the x0ne archive key with
primary `4ABAB3DA15976EB6054D030B2467A45BD3127429` since 2026-12-02 and the
transparency log `x0ne.co/tlog/engine` since 2026-12-06, but no image is
published. A relay built from this tree takes only a reference signed by
the key and shown in the log that it pins, so no session starts from it
on a published image yet ([cloud.md](cloud.md)). A release build of the
SDK without `test-anchor` admits an image reference only signed by the key
and shown in the log it pins, and no image is published yet. What is
published of image x0ne-cvm 0.2.17: its recipe, since 2026-12-24
([x0ne OS](https://github.com/x0ne-labs/x0ne-OS)), and its signed reference,
in x0ne proxy's pins ([x0ne proxy](../x0ne-proxy/README.md)).

- On the relay path, your application speaks plain HTTP to the relay on
  your machine: the attested channel starts at the relay, not at the
  application ([cloud.md](cloud.md) says where the text is in clear,
  segment by segment).
- The client-sealed path ran on TDX hardware on 2026-10-28, 2026-10-30,
  2026-10-31, 2026-11-01 and 2026-11-04, the last on x0ne Core. On
  2026-10-30 the SDK verified a real TD's key document of schema v2, which carries the GPU's evidence and NVIDIA's
  verdict on it, and opened one sealed answer; on 2026-10-31 it pinned
  RTMR0 as well; on 2026-11-01 it opened the same answer as a sealed stream
  through the relay, the relay opening none of its frames; on 2026-11-04 it sealed one question and verified the answer's
  receipt. Five runs of one question each, under a TEST archive key and a
  TEST transparency log, through a relay built with debug assertions
  ([docs/hardware-runs.md](hardware-runs.md)); the SDK ran in Node,
  not in a browser tab, and no image is published for a release build of
  the SDK to admit, only the signed reference of x0ne-cvm 0.2.17. On
  2026-12-23 the path ran once under the release key and log: a release build
  of x0ne proxy, which verifies with this SDK,
  admitted the reference of x0ne-cvm 0.2.17 from its pins and sealed one
  question to a node of x0ne's hosted service
  ([docs/hardware-runs.md](hardware-runs.md)). Since 2026-10-31 the SDK keeps the log's
  last verified checkpoint, as the caller's memory, and refuses a log that
  forks, goes back, or grows without a consistency proof (tested on the
  TEST log, not on hardware; [docs/sdk-e2e.md](sdk-e2e.md), "The
  log's memory").
- The padding hides an answer's exact length from the network only within
  a size class, and not from the VM's host. The class shows: the bytes of a
  whole answer and a stream's count of frames are each rounded up to one of
  few sizes (`x0ne-infer/src/padding.rs`), so answers of nearby lengths
  look alike and answers of very different lengths do not. Between the
  relay and a simulated TD on loopback (2026-10-24,
  [docs/api.md](api.md)), whole answers of 1 byte to 8 KiB of content left
  as one trace of 16581 bytes, and 16 KiB of content left at a larger size,
  22725 bytes, its body the sixth size above 16 KiB: from 16 KiB to 32 KiB
  the sizes step by 1 KiB. They left 1.00 s after the request then. Since
  2026-12-04 the time a whole answer leaves is not rounded at all: it
  follows the prompt's length and the answer's ("A whole answer's time is
  not padded", above). As for the host: the computation stops when the
  generation ends, so the VM's CPU time and the GPU's work follow the
  length, and a host that reads them would count the tokens. Deduced, not
  measured in CC mode (the [threat model](../x0ne-infer/THREAT_MODEL.md),
  row "Host reading an answer's length from the computation").
- The VERIFIED runs from 2026-10-18 to 2026-11-04 used a relay built with
  debug assertions, pinning a TEST archive key (and, since 2026-10-25, a
  TEST transparency log); the relays of 2026-10-14 and 2026-10-17 predate
  the reference signature check and took their reference unsigned. A relay
  that pins the release archive key ran on real hardware on 2026-12-07: a
  release build, which pins the log `x0ne.co/tlog/engine` too, verified
  x0ne-cvm 0.2.13, an image that is not published
  ([hardware runs](hardware-runs.md)).
- RTMR0 (the host's TD HOB, Secure Boot variables, ACPI tables and boot
  variables, with the configuration volume of Google's firmware) is pinned
  by the image reference since 2026-10-31 (`rtmr0.policy` `gce-endorsed`,
  the only policy the relay and the SDK admit; a `report` reference is
  refused, 104), to the events of one boot, not audited; the reference of
  x0ne-cvm 0.2.17, published in x0ne proxy's pins, pins it; the
  revocation of NVIDIA's signing chain is judged from the OCSP responses the
  TD staples, and no TD staples them yet, so every verdict says so; a
  revocation of the archive key reaches you only with a new release.
- The two witnesses of the transparency log this tree pins are run by
  x0ne, until independent witnesses cosign the log and a later release
  pins them. A cosignature shows only that its own witness saw that
  history of the log. So the witnesses do not protect against x0ne itself:
  x0ne holds the log's key and both witnesses' keys, and can sign and
  cosign a view of the log that it shows to one user alone; the state of
  one machine catches that fork only once the machine has seen both heads
  ([docs/cloud.md](cloud.md#the-transparency-log)).

Not done today ([sdk-e2e.md](sdk-e2e.md#what-is-left) details each): the
sealed stream opened in a browser tab; the TD fetching the OCSP responses of
NVIDIA's signing chain; a third-party relay; for the cloud path, a published
image; signed distribution of the SDK (npm, crates.io) and an external
audit.

## What no TEE protects

As with any trusted execution environment:

- physical attacks on memory (TEE.fail, DDR5 interposers) and side channels
  (TDXRay reads the tokenizer's accesses);
- a compromise of Intel's, NVIDIA's or Google's roots;
- availability, and what the traffic shows: Google can stop the VM, and sees
  times, sizes, IP addresses and the bill;
- on Hopper, CPU and GPU evidence are tied by the TD's software, not by the
  hardware;
- the code of the image a verdict names, and the model's behaviour: a verdict
  says which image runs, not that it is free of flaws.

This page and the [threat model](../x0ne-infer/THREAT_MODEL.md) give the
whole list.

## AMD SEV-SNP

Since 2026-10-28 the relay verifies an AMD SEV-SNP guest when its
`--reference` is an SEV-SNP reference (`x0ne-engine/snp-reference/v1`,
signed by the x0ne archive key and shown in the transparency log, as the
TDX reference is). A session pins one TEE: a TDX reference refuses SEV-SNP
evidence and an SEV-SNP reference refuses TDX evidence (exit 88), with no
fallback either way. The threat model, "AMD SEV-SNP", gives the detail.

Verified, at each verdict:

- the report's signature under a VCEK chained to the AMD ARK and ASK pinned
  in this build, or under a VLEK chained to the pinned ASVK when the
  reference names that cloud provider's cspId (none by default);
- AMD's CRL for the product, fetched from AMD's KDS and signed by the pinned
  ARK, read inside its window; KDS's clock within 300 s of this machine's;
- every TCB of the report (reported, current, committed, launch), component
  by component, against the default compiled from AMD's bulletins, raised by
  the reference's `tcb_minimum`, never lowered. AMD publishes no second
  channel; each bulletin's date is a constant of `snp.rs` (AMD-SB-3015,
  BadRAM, 2024-12-10, a day not re-read on AMD's page; AMD-SB-3020,
  2025-10-13; AMD-SB-3027, 2026-01-15). Under `transparent`, the relay's
  default, a bulletin is imposed once it is a year old and only named
  before; under `strict`, every bulletin is imposed, as before 2026-10-28.
  On 2026-10-28, `transparent` imposes AMD-SB-3015 and AMD-SB-3020 and
  names AMD-SB-3027 until 2027-01-15. Where AMD-SB-3027's own microcode
  floor is not in hand, AMD-SB-3020's stands for both, imposed. The `tcb`
  disclosure names, for each bulletin, what it asks of the CPU line,
  whether it is imposed and what the report misses of it; the verdict's
  last summary line names the imposed ones and what the report misses of
  the others;
- DEBUG, a migration agent and a VMPL other than 0 refused, whatever the
  reference says; SMT refused unless the reference writes `allowed`; any
  policy or platform bit, or reserved byte, this verifier does not know,
  refused;
- `MEASUREMENT` among the reference's predicted launch digests, and
  `HOST_DATA` equal to the reference's when it pins one;
- `REPORT_DATA` bound to the session as on TDX, and each connection's
  report bound to that connection's TLS exporter, the rest of it identical
  to the document's;
- with `--attest cpu+gpu`, the GPUs through NVIDIA's NRAS as on TDX, each
  connection's nonce derived from its exporter and the signed bytes of its
  SEV-SNP report.

Not verified:

- how the predicted launch digests were computed: outside this verifier,
  from the firmware, kernel, initrd, command line and vCPUs; the
  reference's signer vouches for them;
- what the guest loads after launch beyond what its launch digest covers:
  an SEV-SNP guest has no event log;
- a single chip key's revocation: AMD's CRL lists intermediates only;
- the mitigation vectors of a v5 report, and the guest-policy bits for
  ciphertext hiding, page swap, single socket, AES-256-XTS, RAPL and CXL;
- physical attacks on memory, as on TDX.

Measured on the guest report of a Scaleway Elastic Metal host of 2026-10-28
(CPUID model 0xA0 stepping 2, Bergamo or Siena; SNP 0x17, microcode 0x15,
`PLATFORM_INFO` 0x4, guest `POLICY` 0x30000; `snp.rs`, on the report and
AMD's VCEK and CRL): AMD's chain and signature verify; it is refused under
both modes by the default policy, its guest accepting SMT; with SMT allowed,
it is refused under both, below AMD-SB-3020 (SNP 0x17 < 0x1b, microcode
0x15 < 0x1b), and the alias check of AMD-SB-3015 is not complete.

The guest side is a prototype: built and tested on a developer's machine,
and no SEV-SNP machine has run it. The GCP lifecycle
refuses an SEV-SNP session (its config event names no GCP image). Sealed
weights (`--model-key`, refused with an SEV-SNP reference) and the SDK's
caller-sealed path are TDX only. Azure's paravisor stays refused.

## Out of scope

Not in this version: an AMD SEV-SNP guest that has run on hardware (the
prototype is above), more than one GPU, NVSwitch and Blackwell attestation, an
attested transport outside cloud mode (the plain HTTP server, see the
threat model), a client-held key broker outside cloud mode (v0 reads an
environment variable) and a guest image rebuilt by a third party. The last
one is open in the threat model. `FEATURES.md` says what is planned.
