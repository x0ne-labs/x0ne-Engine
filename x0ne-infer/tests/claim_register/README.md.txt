== README.md
-- none: archive_key::RELEASE is None in this state, and no image is published
[!IMPORTANT] Preview. x0ne Engine is not end-to-end confidential yet, and the cloud path does not start from this source tree: no image is published and no release key is pinned. What is left lists what is missing, in order.

-- key: transparency::RELEASE is None in this state, and no image is published
[!IMPORTANT] Preview. x0ne Engine is not end-to-end confidential yet, and the cloud path does not start from this source tree: no image is published and no transparency log is pinned. What is left lists what is missing, in order.

-- key+log: the log pin's text: with both RELEASE constants set, no image is published (docs/limitations.md, What is left, in full; neither pin publishes one); "not end-to-end confidential" is the standing limit of docs/limitations.md, which no pin changes
[!IMPORTANT] Preview. x0ne Engine is not end-to-end confidential yet, and the cloud path does not start from this source tree: no image is published. What is left lists what is missing, in order.

== README.md

-- none key key+log: remote_verify.rs (verify_document) checks the quote, the event log against the image reference, NVIDIA's verdict and the model's digest before the relay sends the key (relay.rs); the channel is mutual TLS 1.3 bound to the quote; receipt.rs signs each answer in the TD; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
Before it sends the session key, the relay checks the TDX quote, the image the VM booted, NVIDIA's verdict on the GPU and the model's digest. Questions then travel over TLS bound to that proof, and each answer carries a receipt signed in the VM. A verdict names the image that runs; it does not prove that code free of flaws (what it proves, what it does not).

-- none key key+log: install.sh as it stands: it verifies SHA256SUMS.sig with ssh-keygen 8.1 or later before it downloads the archive; docs/install.md says the rest; no pin changes it: the pins write only archive_key::RELEASE, transparency::RELEASE, the keyring and the units listed for key or key+log
The script verifies the signature of the release's checksum list before it downloads the client (docs/install.md). Other platforms build from source.
