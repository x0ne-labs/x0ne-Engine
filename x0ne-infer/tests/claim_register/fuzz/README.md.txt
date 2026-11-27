== fuzz/README.md
-- none key key+log: the code it describes (x0ne-infer/src/hostile_bytes_tests.rs); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
| Suite | Formats | | x0ne-infer/src/hostile_bytes_tests.rs | TD quote layout, PCK chain, Intel collateral and CRLs, SNP report and evidence, CC event log, TDVF metadata, OVMF footer table and SEV metadata, Google's launch endorsement and its signer certificate, OpenPGP keys and signatures, OCSP responses and a delegated responder's certificate, NVIDIA's NRAS signing leaves, the bounds of an OVMF descriptor, sealed blobs, HPKE messages, the SNP certificate table |

-- none key key+log: the code it describes (x0ne-infer/src/hostile_text_tests.rs); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
| Suite | Formats | | x0ne-infer/src/hostile_text_tests.rs | signed notes, checkpoints, log proofs, Merkle proofs, NVIDIA's JWT, JWKS and claims, published JSON documents (references, measurements, model configurations, receipts), JSON schemas, chat requests, relay control lines, SSE streams |

-- none key key+log: the code it describes (x0ne-ohttp/tests/hostile_bytes.rs); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
| Suite | Formats | | x0ne-ohttp/tests/hostile_bytes.rs | application/ohttp-keys, pinned key configurations, node sets, inner messages |

-- none key key+log: the code it describes (x0ne-sdk/tests/support/hostile.rs, hostile_json.rs); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
The harness is x0ne-sdk/tests/support/hostile.rs (bytes and text) and hostile_json.rs (JSON values). Each case is held to: - a truncation is refused, for every prefix length where the format allows the statement, or what a cut input still yields is stated in the test;

-- none key key+log: the fuzz targets' invariant (fuzz/README.md): a changed signed object does not verify; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
The harness is x0ne-sdk/tests/support/hostile.rs (bytes and text) and hostile_json.rs (JSON values). Each case is held to: - a signed object whose signed bytes changed does not verify; a mutated input that does verify gives the verdict of the intact one, field for field;

-- none key key+log: the commands of the hostile tests (x0ne-infer/src/hostile_bytes_tests.rs, hostile_text_tests.rs read X0NE_FUZZ_ITERS and X0NE_FUZZ_SEED); no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
### Running deeper X0NE_FUZZ_ITERS=100 cargo test --workspace hostile -- --nocapture X0NE_FUZZ_SEED=12345 X0NE_FUZZ_ITERS=100 cargo test -p x0ne-infer --lib hostile

-- none key key+log: the commands of the hostile tests (x0ne-infer/src/hostile_bytes_tests.rs, hostile_text_tests.rs read X0NE_FUZZ_ITERS and X0NE_FUZZ_SEED); no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
X0NE_FUZZ_ITERS=100 cargo test --workspace hostile -- --nocapture X0NE_FUZZ_SEED=12345 X0NE_FUZZ_ITERS=100 cargo test -p x0ne-infer --lib hostile

-- none key key+log: the code it describes (fuzz/README.md); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
X0NE_FUZZ_ITERS multiplies every sampled count; from 10 the sampled exhaustive passes (one bit per signed byte, one length in N) become complete. X0NE_FUZZ_SEED changes the sequence; the default is fixed, so make ci runs the same cases every time. Each campaign prints its counts on standard error. make ci does not forward these variables: a deep run uses the test binaries directly, in a container without network.

-- none key key+log: the fuzz suites as fuzz/README.md describes them: they call inner parsers where reachable; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
### Limits Mutation without coverage feedback reaches the first refusal of a parser quickly and its deep branches slowly. A checksum or a signature in front of a parser stops nearly every mutant there: the suites call the inner parsers directly where they are reachable, and say where they are not. Nothing here measures which lines the mutants reached; make coverage does, per crate.

-- none key key+log: the fuzz suites as fuzz/README.md describes them: they call inner parsers where reachable; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
Mutation without coverage feedback reaches the first refusal of a parser quickly and its deep branches slowly. A checksum or a signature in front of a parser stops nearly every mutant there: the suites call the inner parsers directly where they are reachable, and say where they are not. Nothing here measures which lines the mutants reached; make coverage does, per crate.

-- none key key+log: rust-toolchain.toml pins a stable toolchain; sanitizer passes need nightly; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
cargo fuzz (libFuzzer, through the libfuzzer-sys crate) would drive the same entry points with coverage feedback. Not done here because it adds: - a nightly toolchain for -Z sanitizer and -C passes=sancov-module, next to the pinned stable one of rust-toolchain.toml;

-- none key key+log: the code it describes (x0ne_infer::openpgp::cert::parse); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
| Target | Entry point | Seeds | | openpgp_cert | x0ne_infer::openpgp::Cert::parse | tests/archive_key/.gpg |

-- none key key+log: the fuzz targets table: openpgp_sig drives cert::verify_detached under the test keyring; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
| Target | Entry point | Seeds | | openpgp_sig | Cert::verify_detached under the test keyring | tests/archive_key/.sig |

-- none key key+log: the code it describes (pcs::tests, nras::tests, nras_ocsp::tests); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
The oracles of the hostile-bytes suites carry over as assertions inside a target: the round trip of a parsed log, the equality of a stream read in one piece and in two, the verdict of a mutated signed object against the intact one. pcs::tests, nras::tests and nras_ocsp::tests build their signed fixtures inside the crate's test modules; a target outside the crate needs them written to the corpus once, by a test or an example.
