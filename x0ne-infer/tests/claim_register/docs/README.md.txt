== docs/README.md
-- none key key+log: the tests on synthetic evidence and the dated runs of docs/hardware-runs.md, under the TEST key and log (docs/sdk-e2e.md); no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
## The crates Five Rust crates. x0ne-infer is a confidential-native inference server that refuses by construction to serve outside a cryptographically verified trusted execution environment; x0ne-confidential is the attestation vocabulary it is built on (evidence, verdict, policy, key release, receipts); x0ne-engine-cloud quotes, creates, watches and deletes the one confidential GPU VM of a cloud session (docs/cloud.md); x0ne-ohttp is a prototype of an Oblivious HTTP layer that no x0ne binary uses (x0ne-ohttp/README.md); x0ne-sdk is a prototype of the caller's side, which checks a TD's attested key and seals a question to it, on the TD's /v2/e2e/ routes, tested on synthetic TDX evidence and run on an H100 TDX VM on 2026-10-28, 2026-10-30, 2026-10-31 and 2026-11-01, under the TEST archive key and log (docs/sdk-e2e.md). Written for operators, and for students and researchers who want to read how an attested server is made (related-work.md, CITATION.cff).

-- none key key+log: the tests on synthetic evidence and the dated runs of docs/hardware-runs.md, under the TEST key and log (docs/sdk-e2e.md); no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
Five Rust crates. x0ne-infer is a confidential-native inference server that refuses by construction to serve outside a cryptographically verified trusted execution environment; x0ne-confidential is the attestation vocabulary it is built on (evidence, verdict, policy, key release, receipts); x0ne-engine-cloud quotes, creates, watches and deletes the one confidential GPU VM of a cloud session (docs/cloud.md); x0ne-ohttp is a prototype of an Oblivious HTTP layer that no x0ne binary uses (x0ne-ohttp/README.md); x0ne-sdk is a prototype of the caller's side, which checks a TD's attested key and seals a question to it, on the TD's /v2/e2e/ routes, tested on synthetic TDX evidence and run on an H100 TDX VM on 2026-10-28, 2026-10-30, 2026-10-31 and 2026-11-01, under the TEST archive key and log (docs/sdk-e2e.md). Written for operators, and for students and researchers who want to read how an attested server is made (related-work.md, CITATION.cff).

-- none key key+log: the code it describes (session-kv-cache.md); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
How it works and what it proves: - session-kv-cache.md: a conversation's KV cache kept between its turns, on request: scope, lifetime, zeroing, what the receipt signs, what timing still shows, and the CPU measurements.

-- none key key+log: the code it describes (pinning.md); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
How it works and what it proves: - pinning.md: pinning an image, RTMR0 and Google's firmware.

-- none: archive_key::RELEASE is None in this state
The cloud path: - attested-channel.md: the attested channel between your machine and the TD, and every check the relay makes. Does not start from this source tree yet: no archive key is pinned, no image published.

-- none key key+log: the code it describes (api.md); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
Running and using it: - api.md: what the API honours and refuses, the token ceiling, Open WebUI.

-- none key key+log: the code it describes (models.md); the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
Running and using it: - models.md: open models, the families the engine implements and what it refuses.

-- key: transparency::RELEASE is None in this state
The cloud path: - attested-channel.md: the attested channel between your machine and the TD, and every check the relay makes. Does not start from this source tree yet: no transparency log is pinned, no image published.

-- key+log: the log pin's text: with both RELEASE constants set, the cloud path still lacks a published image (README, What is left; neither pin publishes one); attested-channel.md lists the relay's checks
The cloud path: - attested-channel.md: the attested channel between your machine and the TD, and every check the relay makes. Does not start from this source tree yet: no image published.
