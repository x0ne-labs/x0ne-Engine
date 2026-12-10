== docs/README.md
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

-- key+log: the log pin's text: with both RELEASE constants set, the cloud path still lacks a published image (docs/limitations.md, What is left, in full; neither pin publishes one); attested-channel.md lists the relay's checks
The cloud path: - attested-channel.md: the attested channel between your machine and the TD, and every check the relay makes. Does not start from this source tree yet: no image published.

-- none key key+log: the tests on synthetic evidence and the dated runs of docs/hardware-runs.md, under the TEST key and log (docs/sdk-e2e.md); no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
The SDK was tested on synthetic TDX evidence and ran on an H100 TDX VM on 2026-10-28, 2026-10-30, 2026-10-31, 2026-11-01 and, on x0ne Core, 2026-11-04, under the TEST archive key and log.

-- none key key+log: docs/running.md: x0ne-infer refuses to start outside a verified TEE and exits 87; Cargo.toml lists it as a member and builds x0ne-engine and x0ne-engine-proxy from it; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
| Crate | What it does | | x0ne-infer | The server, which refuses by construction to serve outside a cryptographically verified trusted execution environment; also the x0ne-engine command and its relay, x0ne-engine-proxy (running.md) |
