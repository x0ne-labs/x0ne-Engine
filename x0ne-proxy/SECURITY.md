# Security policy

x0ne proxy (`x0ne-proxy`) runs on the client's own machine. It verifies the node that will
read a question before the question leaves, and it checks the answer before it
shows it. The reports that matter most show a way to make it:

- send a question to a key it has not verified, or outside the sealed path;
- show an answer whose receipt or usage record does not verify;
- admit an image reference that the pinned release key and transparency log
  do not prove;
- give away the API key it holds, or serve a client that is not on the same
  machine.

## Supported versions

x0ne proxy is versioned and released with x0ne Engine, as a preview, since
0.2.0-beta.10. Security fixes go to the latest release only.

## Reporting

Please report vulnerabilities privately first: open a GitHub security advisory
(Security → Advisories → Report a vulnerability) on this repository. You
should hear back within 72 hours.

Please do not open public issues for exploitable findings before a fix ships.

## Scope

- The verification code is the `x0ne-sdk` crate of this repository, next to
  x0ne proxy's; this repository's own `SECURITY.md` covers it.
- `x0ne-proxy/README.md`, "What it does not do", lists the limits.
  x0ne-proxy does not make the service end-to-end confidential. Metadata is
  visible to the gateway. The machine it runs on is not protected. The
  transparency log's witnesses are run by x0ne. A report that restates one of
  them is welcome as a question, not as a vulnerability.
- A release comes with an SBOM (CycloneDX) of the crates the binary is built
  from.
