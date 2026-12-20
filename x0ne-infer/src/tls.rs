//! The attested channel: TLS 1.3, both ends pinned by SPKI.
//!
//! The TD generates a P-256 key at boot and folds `SHA-256(SPKI)` into the
//! quote (`binding::BindingV2`). The client pins the first server key it
//! shakes hands with and later compares it to the attested one; the TD
//! accepts exactly one client key, the one named in the config it was booted
//! with (`cloud_config`). No CA on either side: the quote is the CA.
//!
//! Key exchange (`KeyExchange`): the hybrid group X25519MLKEM768 of RFC
//! 10024 first, X25519 second, on rustls' aws-lc-rs provider. The host and
//! the network can record this channel today; whoever breaks X25519 later
//! reads a recording whose key exchange was X25519 alone, and not one whose
//! shared secret also holds the ML-KEM-768 secret. That is all the hybrid
//! group is for. Authentication is unchanged and classical: the two P-256
//! certificates, ECDSA signatures in the handshake, Intel's ECDSA quote.

use crate::harden::SecretBytes;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::aws_lc_rs as backend;
use rustls::crypto::{
    verify_tls12_signature, verify_tls13_signature, CryptoProvider, SupportedKxGroup,
    WebPkiSupportedAlgorithms,
};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::DistinguishedName;
use rustls::{CertificateError, DigitallySignedStruct, Error, SignatureScheme};
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use x509_parser::prelude::FromDer;
use zeroize::Zeroizing;

/// The v3 exporter of one finished TLS 1.3 connection (RFC 8446 §7.5),
/// `context` = the client's config nonce. Same value at both ends of one
/// connection; any other connection, relayed or not, gives another.
pub fn exporter<D>(
    conn: &rustls::ConnectionCommon<D>,
    client_nonce: &[u8; 32],
) -> Result<[u8; 32], Error> {
    conn.export_keying_material(
        [0u8; crate::binding::EXPORTER_LEN],
        crate::binding::EXPORTER_LABEL_V3,
        Some(client_nonce),
    )
}

/// HTTP/1.1 only on the attested channel: hyper serves http1 (`cloud_serve`).
pub const ALPN_HTTP1: &[u8] = b"http/1.1";

/// One ephemeral P-256 key with a self-signed certificate around it.
pub struct TlsIdentity {
    cert: CertificateDer<'static>,
    key_pkcs8: SecretBytes,
    spki_sha256: [u8; 32],
}

impl TlsIdentity {
    pub fn generate(common_name: &str) -> anyhow::Result<Self> {
        let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256)?;
        let mut params = rcgen::CertificateParams::new(vec![common_name.to_string()])?;
        params
            .distinguished_name
            .push(rcgen::DnType::CommonName, common_name);
        let cert = params.self_signed(&key)?;
        let spki_sha256 = spki_sha256_of_cert(cert.der()).map_err(|e| anyhow::anyhow!(e))?;
        let der = Zeroizing::new(key.serialize_der());
        Ok(Self {
            cert: cert.der().clone(),
            key_pkcs8: SecretBytes::from_slice(&der)?,
            spki_sha256,
        })
    }

    pub fn spki_sha256(&self) -> [u8; 32] {
        self.spki_sha256
    }
    pub fn cert_der(&self) -> &CertificateDer<'static> {
        &self.cert
    }
    fn private_key(&self) -> PrivateKeyDer<'static> {
        PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(self.key_pkcs8.expose().to_vec()))
    }
}

/// `SHA-256(SubjectPublicKeyInfo)` of a DER certificate — the pin on both sides.
pub fn spki_sha256_of_cert(der: &[u8]) -> Result<[u8; 32], String> {
    let (_, cert) = x509_parser::certificate::X509Certificate::from_der(der)
        .map_err(|e| format!("certificate: {e}"))?;
    Ok(Sha256::digest(cert.public_key().raw).into())
}

/// The two AES-GCM suites of TLS 1.3, nothing else: NIST SP 800-52r2
/// §3.3.1.2 approves GCM and CCM, not ChaCha20; no TLS 1.2 suite is offered
/// either. Both ends are ours, so a peer cannot pick another.
pub const CIPHER_SUITES: [rustls::SupportedCipherSuite; 2] = [
    backend::cipher_suite::TLS13_AES_256_GCM_SHA384,
    backend::cipher_suite::TLS13_AES_128_GCM_SHA256,
];

/// The hybrid group of the channel: X25519MLKEM768, 0x11EC (RFC 10024). Its
/// shared secret is the ML-KEM-768 secret followed by the X25519 one.
pub const HYBRID_GROUP: rustls::NamedGroup = rustls::NamedGroup::X25519MLKEM768;

/// The key exchange groups one end of the channel lists.
///
/// rustls' server takes the first group of the client's list that it has
/// itself (`server/hs.rs`, `choose_suite_and_kx_group`): its own order does
/// not count. So under [`Self::HybridFirst`] the group of a connection is the
/// client's choice: our client lists the hybrid group first and gets it from
/// a TD that has it; a client that lists X25519 first, or alone, gets X25519.
/// Only [`Self::HybridOnly`] at the TD makes every connection hybrid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeyExchange {
    /// X25519MLKEM768 then X25519. A peer on rustls' ring provider, which
    /// has no hybrid group, still shakes hands, with X25519: the relays and
    /// TDs built before this one.
    #[default]
    HybridFirst,
    /// X25519MLKEM768 alone: a peer that does not offer it gets no session.
    /// For the TD, once every relay that reaches it offers the group
    /// (`x0ne-infer --tls-key-exchange hybrid-only`); off by default.
    HybridOnly,
}

impl KeyExchange {
    /// The value of `--tls-key-exchange` that names each.
    pub const FLAG_VALUES: [(&'static str, Self); 2] = [
        ("hybrid+x25519", Self::HybridFirst),
        ("hybrid-only", Self::HybridOnly),
    ];

    /// The one `--tls-key-exchange <value>` names, if it names one.
    pub fn from_flag(value: &str) -> Option<Self> {
        Self::FLAG_VALUES
            .into_iter()
            .find_map(|(name, kx)| (name == value).then_some(kx))
    }

    /// The groups, in the order a client lists them.
    pub fn groups(self) -> Vec<&'static dyn SupportedKxGroup> {
        match self {
            Self::HybridFirst => vec![backend::kx_group::X25519MLKEM768, backend::kx_group::X25519],
            Self::HybridOnly => vec![backend::kx_group::X25519MLKEM768],
        }
    }

    /// The names of [`Self::groups`], as rustls prints them, for a log line.
    pub fn group_names(self) -> String {
        let names: Vec<String> = self
            .groups()
            .iter()
            .map(|g| format!("{:?}", g.name()))
            .collect();
        names.join(", ")
    }
}

/// The key exchange group a finished handshake negotiated: what this end
/// computed its keys with, not what the peer says.
pub fn negotiated_group(conn: &rustls::CommonState) -> Option<rustls::NamedGroup> {
    conn.negotiated_key_exchange_group().map(|g| g.name())
}

/// The handshake signature schemes either end verifies: the nine that rustls'
/// ring provider verified, in its order, which this channel offered before it
/// moved to aws-lc-rs. That provider's own list adds ECDSA P-521 and ML-DSA:
/// they would be announced in every ClientHello and CertificateRequest of a
/// channel whose two keys are P-256, and whose signatures stay classical.
pub const SIGNATURE_SCHEMES: [SignatureScheme; 9] = [
    SignatureScheme::ECDSA_NISTP384_SHA384,
    SignatureScheme::ECDSA_NISTP256_SHA256,
    SignatureScheme::ED25519,
    SignatureScheme::RSA_PSS_SHA512,
    SignatureScheme::RSA_PSS_SHA384,
    SignatureScheme::RSA_PSS_SHA256,
    SignatureScheme::RSA_PKCS1_SHA512,
    SignatureScheme::RSA_PKCS1_SHA384,
    SignatureScheme::RSA_PKCS1_SHA256,
];

/// aws-lc-rs' verification algorithms for [`SIGNATURE_SCHEMES`], in that
/// order. `all`, which only a WebPKI chain verifier reads, is the provider's:
/// neither end builds one (the pins are the verifiers).
fn signature_algorithms() -> WebPkiSupportedAlgorithms {
    static ALGORITHMS: OnceLock<WebPkiSupportedAlgorithms> = OnceLock::new();
    *ALGORITHMS.get_or_init(|| {
        let theirs = backend::default_provider().signature_verification_algorithms;
        let ours: Vec<_> = SIGNATURE_SCHEMES
            .iter()
            .filter_map(|scheme| theirs.mapping.iter().find(|(s, _)| s == scheme).copied())
            .collect();
        WebPkiSupportedAlgorithms {
            all: theirs.all,
            // Once per process: the struct wants a `'static` slice.
            mapping: Box::leak(ours.into_boxed_slice()),
        }
    })
}

/// The provider of both ends: [`provider_for`] the default key exchange.
pub fn provider() -> Arc<CryptoProvider> {
    provider_for(KeyExchange::default())
}

/// rustls' aws-lc-rs provider with [`CIPHER_SUITES`], the groups of
/// `key_exchange` and [`SIGNATURE_SCHEMES`]: every list a handshake offers is
/// written here, none is the provider's default. Random numbers and the
/// handshake's signing key are aws-lc-rs' too.
pub fn provider_for(key_exchange: KeyExchange) -> Arc<CryptoProvider> {
    let theirs = backend::default_provider();
    Arc::new(CryptoProvider {
        cipher_suites: CIPHER_SUITES.to_vec(),
        kx_groups: key_exchange.groups(),
        signature_verification_algorithms: signature_algorithms(),
        secure_random: theirs.secure_random,
        key_provider: theirs.key_provider,
    })
}

/// The TD side: TLS 1.3 only, client certificate mandatory, exactly one
/// client SPKI accepted — on every route, the attestation document included.
/// The key exchange is [`KeyExchange::HybridFirst`].
pub fn server_config(
    identity: &TlsIdentity,
    client_spki_sha256: [u8; 32],
) -> anyhow::Result<Arc<rustls::ServerConfig>> {
    server_config_with(identity, client_spki_sha256, KeyExchange::default())
}

/// [`server_config`] with the key exchange the operator chose.
pub fn server_config_with(
    identity: &TlsIdentity,
    client_spki_sha256: [u8; 32],
    key_exchange: KeyExchange,
) -> anyhow::Result<Arc<rustls::ServerConfig>> {
    server_config_on(provider_for(key_exchange), identity, client_spki_sha256)
}

/// [`server_config`] on `provider`: the tests build a TD of before with it.
fn server_config_on(
    provider: Arc<CryptoProvider>,
    identity: &TlsIdentity,
    client_spki_sha256: [u8; 32],
) -> anyhow::Result<Arc<rustls::ServerConfig>> {
    let verifier = Arc::new(PinnedClient {
        expected: client_spki_sha256,
        algs: provider.signature_verification_algorithms,
        hints: Vec::new(),
    });
    let mut config = rustls::ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_client_cert_verifier(verifier)
        .with_single_cert(vec![identity.cert.clone()], identity.private_key())?;
    config.alpn_protocols = vec![ALPN_HTTP1.to_vec()];
    // SECURITY: a resumed handshake skips the client-certificate check and
    // 0-RTT data is replayable; rustls 0.23 defaults keep a session cache
    // and send 2 tickets. One connection = one full handshake = one quote.
    config.session_storage = Arc::new(rustls::server::NoServerSessionStorage {});
    config.send_tls13_tickets = 0;
    config.max_early_data_size = 0;
    Ok(Arc::new(config))
}

/// What the client saw: the server SPKI of the first handshake, which every
/// later handshake on the same config must repeat. Compared to the quote
/// by the verifier (`remote_verify`), not here.
#[derive(Debug, Default)]
pub struct ServerPin {
    seen: Mutex<Option<[u8; 32]>>,
    checks: AtomicU64,
}

impl ServerPin {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
    pub fn pinned(&self) -> Option<[u8; 32]> {
        *self.seen.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Server certificates checked so far: one per full handshake.
    pub fn checks(&self) -> u64 {
        self.checks.load(Ordering::SeqCst)
    }
}

/// The client side: TLS 1.3 only, our certificate offered, the server pinned
/// on first use. The pin is NOT trust: nothing useful goes over the channel
/// until the verifier has matched it against the quote. The key exchange is
/// [`KeyExchange::HybridFirst`]: the hybrid group's share and, for a TD of
/// before, the X25519 share of the same key pair, in one ClientHello.
pub fn client_config(
    identity: &TlsIdentity,
    pin: Arc<ServerPin>,
) -> anyhow::Result<rustls::ClientConfig> {
    client_config_on(provider(), identity, pin)
}

/// [`client_config`] on `provider`: the tests build a relay of before with it.
fn client_config_on(
    provider: Arc<CryptoProvider>,
    identity: &TlsIdentity,
    pin: Arc<ServerPin>,
) -> anyhow::Result<rustls::ClientConfig> {
    let verifier = Arc::new(PinOnFirstUse {
        pin,
        algs: provider.signature_verification_algorithms,
    });
    let mut config = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_client_auth_cert(vec![identity.cert.clone()], identity.private_key())?;
    config.alpn_protocols = vec![ALPN_HTTP1.to_vec()];
    // SECURITY: rustls 0.23 resumes by default, and a resumption does not
    // call the server-certificate verifier. No tickets kept, no 0-RTT. The
    // same store holds the key exchange hints: with none kept, a server that
    // took X25519 once cannot make the next ClientHello leave the hybrid
    // share out (RUSTSEC-2026-0349 was that, through the hints).
    config.resumption = rustls::client::Resumption::disabled();
    config.enable_early_data = false;
    Ok(config)
}

struct PinnedClient {
    expected: [u8; 32],
    algs: WebPkiSupportedAlgorithms,
    hints: Vec<DistinguishedName>,
}

impl std::fmt::Debug for PinnedClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PinnedClient({})",
            crate::cloud_config::hex(&self.expected)
        )
    }
}

fn mismatch() -> Error {
    Error::InvalidCertificate(CertificateError::ApplicationVerificationFailure)
}

impl ClientCertVerifier for PinnedClient {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &self.hints
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _now: UnixTime,
    ) -> Result<ClientCertVerified, Error> {
        let spki = spki_sha256_of_cert(end_entity)
            .map_err(|_| Error::InvalidCertificate(CertificateError::BadEncoding))?;
        if spki != self.expected {
            return Err(mismatch());
        }
        Ok(ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        verify_tls12_signature(message, cert, dss, &self.algs)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        verify_tls13_signature(message, cert, dss, &self.algs)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algs.supported_schemes()
    }
}

struct PinOnFirstUse {
    pin: Arc<ServerPin>,
    algs: WebPkiSupportedAlgorithms,
}

impl std::fmt::Debug for PinOnFirstUse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PinOnFirstUse({:?})",
            self.pin.pinned().map(|p| crate::cloud_config::hex(&p))
        )
    }
}

impl ServerCertVerifier for PinOnFirstUse {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, Error> {
        self.pin.checks.fetch_add(1, Ordering::SeqCst);
        let spki = spki_sha256_of_cert(end_entity)
            .map_err(|_| Error::InvalidCertificate(CertificateError::BadEncoding))?;
        let mut seen = self.pin.seen.lock().unwrap_or_else(|e| e.into_inner());
        match *seen {
            None => {
                *seen = Some(spki);
                Ok(ServerCertVerified::assertion())
            }
            Some(pinned) if pinned == spki => Ok(ServerCertVerified::assertion()),
            // SECURITY: a second handshake with another key is a different
            // server, whatever it attests later.
            Some(_) => Err(mismatch()),
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        verify_tls12_signature(message, cert, dss, &self.algs)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        verify_tls13_signature(message, cert, dss, &self.algs)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algs.supported_schemes()
    }
}

/// The two ends as a build before the hybrid group made them, for the tests
/// of this crate: rustls' ring provider as the channel configured it, the two
/// AES-GCM suites and ring's own groups (X25519, P-256, P-384), signature
/// schemes, random numbers and signing. The relays and TDs that phase 1 must
/// still serve, and that a hybrid-only TD refuses.
#[cfg(test)]
pub(crate) mod before {
    use super::{CryptoProvider, ServerPin, TlsIdentity};
    use std::sync::Arc;

    pub(crate) fn provider() -> Arc<CryptoProvider> {
        Arc::new(CryptoProvider {
            cipher_suites: vec![
                rustls::crypto::ring::cipher_suite::TLS13_AES_256_GCM_SHA384,
                rustls::crypto::ring::cipher_suite::TLS13_AES_128_GCM_SHA256,
            ],
            ..rustls::crypto::ring::default_provider()
        })
    }

    /// The relay's config: `client_config` of this build on that provider.
    pub(crate) fn client_config(
        identity: &TlsIdentity,
        pin: Arc<ServerPin>,
    ) -> rustls::ClientConfig {
        super::client_config_on(provider(), identity, pin).expect("a client config")
    }

    /// The TD's config: `server_config` of this build on that provider.
    pub(crate) fn server_config(
        identity: &TlsIdentity,
        client_spki_sha256: [u8; 32],
    ) -> Arc<rustls::ServerConfig> {
        super::server_config_on(provider(), identity, client_spki_sha256).expect("a server config")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn echo_server(
        config: Arc<rustls::ServerConfig>,
    ) -> (
        std::net::SocketAddr,
        tokio::task::JoinHandle<Vec<Result<(), String>>>,
    ) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(config);
        let handle = tokio::spawn(async move {
            let mut outcomes = Vec::new();
            for _ in 0..3 {
                let Ok((tcp, _)) = listener.accept().await else {
                    break;
                };
                match acceptor.accept(tcp).await {
                    Ok(mut tls) => {
                        let mut buf = [0u8; 4];
                        let r = tls.read_exact(&mut buf).await;
                        if r.is_ok() {
                            let _ = tls.write_all(&buf).await;
                        }
                        outcomes.push(Ok(()));
                    }
                    Err(e) => outcomes.push(Err(e.to_string())),
                }
            }
            outcomes
        });
        (addr, handle)
    }

    async fn connect(
        addr: std::net::SocketAddr,
        config: rustls::ClientConfig,
    ) -> Result<(), String> {
        let connector = tokio_rustls::TlsConnector::from(Arc::new(config));
        let tcp = tokio::net::TcpStream::connect(addr)
            .await
            .map_err(|e| e.to_string())?;
        let name = ServerName::try_from("x0ne-infer").unwrap();
        let mut tls = connector
            .connect(name, tcp)
            .await
            .map_err(|e| e.to_string())?;
        tls.write_all(b"ping").await.map_err(|e| e.to_string())?;
        let mut buf = [0u8; 4];
        tls.read_exact(&mut buf).await.map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Both ends of one connection derive the same exporter; a second
    /// connection with the same keys and nonce derives another; another
    /// nonce (exporter context) another again.
    #[tokio::test]
    async fn the_exporter_is_shared_by_one_connection_and_by_no_other() {
        let server = TlsIdentity::generate("x0ne-infer").unwrap();
        let client = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let acceptor =
            tokio_rustls::TlsAcceptor::from(server_config(&server, client.spki_sha256()).unwrap());
        let nonce = [5u8; 32];
        let srv = tokio::spawn(async move {
            let mut out = Vec::new();
            for _ in 0..2 {
                let (tcp, _) = listener.accept().await.unwrap();
                let mut tls = acceptor.accept(tcp).await.unwrap();
                let mut buf = [0u8; 4];
                tls.read_exact(&mut buf).await.unwrap();
                out.push(exporter(tls.get_ref().1, &nonce).unwrap());
                tls.write_all(&buf).await.unwrap();
            }
            out
        });
        let connector = tokio_rustls::TlsConnector::from(Arc::new(
            client_config(&client, ServerPin::new()).unwrap(),
        ));
        let mut seen = Vec::new();
        for _ in 0..2 {
            let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
            let name = ServerName::try_from("x0ne-infer").unwrap();
            let mut tls = connector.connect(name, tcp).await.unwrap();
            tls.write_all(b"ping").await.unwrap();
            let mut buf = [0u8; 4];
            tls.read_exact(&mut buf).await.unwrap();
            let conn = tls.get_ref().1;
            seen.push(exporter(conn, &nonce).unwrap());
            assert_ne!(exporter(conn, &[6u8; 32]).unwrap(), seen[seen.len() - 1]);
        }
        let server_side = srv.await.unwrap();
        assert_eq!(
            server_side, seen,
            "one connection, one exporter at both ends"
        );
        assert_ne!(seen[0], seen[1], "two connections, two exporters");
    }

    /// The honest pair: the TD pins the client's SPKI, the client pins the
    /// server's on first use and sees exactly the server's SPKI.
    #[tokio::test]
    async fn the_pinned_pair_shakes_hands_and_the_client_reads_the_server_spki() {
        let server = TlsIdentity::generate("x0ne-infer").unwrap();
        let client = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
        let (addr, _h) = echo_server(server_config(&server, client.spki_sha256()).unwrap()).await;
        let pin = ServerPin::new();
        connect(addr, client_config(&client, pin.clone()).unwrap())
            .await
            .expect("handshake");
        assert_eq!(pin.pinned(), Some(server.spki_sha256()));
    }

    /// SECURITY: a client whose key is not the one in the config is refused
    /// at the handshake — it never reaches a route, attestation included.
    #[tokio::test]
    async fn a_client_with_another_key_is_refused_at_the_handshake() {
        let server = TlsIdentity::generate("x0ne-infer").unwrap();
        let client = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
        let other = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
        let (addr, h) = echo_server(server_config(&server, client.spki_sha256()).unwrap()).await;
        let err = connect(addr, client_config(&other, ServerPin::new()).unwrap())
            .await
            .expect_err("refused");
        assert!(!err.is_empty());
        // The server side logged a handshake failure, not a served request.
        drop(h);
    }

    /// SECURITY: without any client certificate there is no session at all.
    #[tokio::test]
    async fn no_client_certificate_means_no_session() {
        let server = TlsIdentity::generate("x0ne-infer").unwrap();
        let client = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
        let (addr, _h) = echo_server(server_config(&server, client.spki_sha256()).unwrap()).await;
        let provider = provider();
        let no_cert = rustls::ClientConfig::builder_with_provider(provider.clone())
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(PinOnFirstUse {
                pin: ServerPin::new(),
                algs: provider.signature_verification_algorithms,
            }))
            .with_no_client_auth();
        connect(addr, no_cert).await.expect_err("refused");
    }

    /// SECURITY: once pinned, a server presenting another key is refused,
    /// so a connection pool cannot drift to a second machine.
    #[tokio::test]
    async fn a_second_server_key_under_the_same_pin_is_refused() {
        let server_a = TlsIdentity::generate("a").unwrap();
        let server_b = TlsIdentity::generate("b").unwrap();
        let client = TlsIdentity::generate("c").unwrap();
        let (addr_a, _ha) =
            echo_server(server_config(&server_a, client.spki_sha256()).unwrap()).await;
        let (addr_b, _hb) =
            echo_server(server_config(&server_b, client.spki_sha256()).unwrap()).await;
        let pin = ServerPin::new();
        connect(addr_a, client_config(&client, pin.clone()).unwrap())
            .await
            .unwrap();
        connect(addr_b, client_config(&client, pin.clone()).unwrap())
            .await
            .expect_err("another key under the same pin");
        assert_eq!(pin.pinned(), Some(server_a.spki_sha256()));
    }

    // ── Possession: a certificate is public, its key is not ─────────────────

    /// A peer that shows the certificate of `cert_of` and signs the
    /// handshake with the key of `key_of`: `CertifiedKey::new` does not
    /// compare them, as someone who copied a certificate off the wire would not.
    #[derive(Debug)]
    struct Shows(Arc<rustls::sign::CertifiedKey>);

    impl Shows {
        fn new(cert_of: &TlsIdentity, key_of: &TlsIdentity) -> Arc<Self> {
            let key =
                backend::sign::any_supported_type(&key_of.private_key()).expect("a P-256 key");
            Arc::new(Self(Arc::new(rustls::sign::CertifiedKey::new(
                vec![cert_of.cert.clone()],
                key,
            ))))
        }
    }

    impl rustls::server::ResolvesServerCert for Shows {
        fn resolve(
            &self,
            _: rustls::server::ClientHello<'_>,
        ) -> Option<Arc<rustls::sign::CertifiedKey>> {
            Some(self.0.clone())
        }
    }

    impl rustls::client::ResolvesClientCert for Shows {
        fn resolve(
            &self,
            _: &[&[u8]],
            _: &[SignatureScheme],
        ) -> Option<Arc<rustls::sign::CertifiedKey>> {
            Some(self.0.clone())
        }
        fn has_certs(&self) -> bool {
            true
        }
    }

    /// One connection: the handshake, then four bytes echoed; or why not.
    async fn one_handshake(
        config: Arc<rustls::ServerConfig>,
    ) -> (
        std::net::SocketAddr,
        tokio::task::JoinHandle<Result<(), String>>,
    ) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(config);
        let handle = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.map_err(|e| e.to_string())?;
            let mut tls = acceptor.accept(tcp).await.map_err(|e| e.to_string())?;
            let mut buf = [0u8; 4];
            tls.read_exact(&mut buf).await.map_err(|e| e.to_string())?;
            tls.write_all(&buf).await.map_err(|e| e.to_string())?;
            Ok(())
        });
        (addr, handle)
    }

    /// A server that asks no client certificate and shows `cert_of`'s,
    /// signing with `key_of`'s key.
    fn server_showing(cert_of: &TlsIdentity, key_of: &TlsIdentity) -> Arc<rustls::ServerConfig> {
        let mut config = rustls::ServerConfig::builder_with_provider(provider())
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_no_client_auth()
            .with_cert_resolver(Shows::new(cert_of, key_of));
        config.alpn_protocols = vec![ALPN_HTTP1.to_vec()];
        Arc::new(config)
    }

    /// Our client's verifier, offering `cert_of`'s certificate and signing
    /// with `key_of`'s key.
    fn client_showing(
        cert_of: &TlsIdentity,
        key_of: &TlsIdentity,
        pin: Arc<ServerPin>,
    ) -> rustls::ClientConfig {
        let provider = provider();
        let mut config = rustls::ClientConfig::builder_with_provider(provider.clone())
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(PinOnFirstUse {
                pin,
                algs: provider.signature_verification_algorithms,
            }))
            .with_client_cert_resolver(Shows::new(cert_of, key_of));
        config.alpn_protocols = vec![ALPN_HTTP1.to_vec()];
        config.resumption = rustls::client::Resumption::disabled();
        config
    }

    /// SECURITY (possession, server side): a server that shows the TD's
    /// certificate, the one whose SPKI the quote names, and signs the
    /// handshake with another key gets no session from our client. The pin
    /// alone would pass it: the certificate is the attested one.
    #[tokio::test]
    async fn a_server_showing_the_td_certificate_without_its_key_is_refused() {
        let td = TlsIdentity::generate("x0ne-infer").unwrap();
        let thief = TlsIdentity::generate("x0ne-infer").unwrap();
        let client = TlsIdentity::generate("x0ne-engine-proxy").unwrap();

        // Control: the same server with the certificate's own key is served.
        let (addr, srv) = one_handshake(server_showing(&td, &td)).await;
        let pin = ServerPin::new();
        connect(addr, client_config(&client, pin.clone()).unwrap())
            .await
            .expect("the certificate with its key");
        assert_eq!(srv.await.unwrap(), Ok(()));
        assert_eq!(pin.pinned(), Some(td.spki_sha256()));

        let (addr, srv) = one_handshake(server_showing(&td, &thief)).await;
        let pin = ServerPin::new();
        let err = connect(addr, client_config(&client, pin.clone()).unwrap())
            .await
            .expect_err("a certificate without its key");
        assert!(err.contains("BadSignature"), "{err}");
        assert!(srv.await.unwrap().is_err(), "the thief got a session");
        // The certificate shown was the TD's: the pin is not what refused.
        assert_eq!(pin.pinned(), Some(td.spki_sha256()));
        assert_eq!(pin.checks(), 1);
    }

    /// SECURITY (possession, TD side): a client that shows the relay's
    /// certificate, the one the config names, and signs with another key is
    /// refused at the handshake by the TD.
    #[tokio::test]
    async fn a_client_showing_the_relays_certificate_without_its_key_is_refused() {
        let td = TlsIdentity::generate("x0ne-infer").unwrap();
        let relay = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
        let thief = TlsIdentity::generate("x0ne-engine-proxy").unwrap();

        // Control: the same client with the certificate's own key is served.
        let (addr, srv) = one_handshake(server_config(&td, relay.spki_sha256()).unwrap()).await;
        connect(addr, client_showing(&relay, &relay, ServerPin::new()))
            .await
            .expect("the certificate with its key");
        assert_eq!(srv.await.unwrap(), Ok(()));

        let (addr, srv) = one_handshake(server_config(&td, relay.spki_sha256()).unwrap()).await;
        connect(addr, client_showing(&relay, &thief, ServerPin::new()))
            .await
            .expect_err("a certificate without its key");
        let err = srv.await.unwrap().expect_err("the thief got a session");
        assert!(err.contains("BadSignature"), "{err}");
    }

    #[test]
    fn the_spki_pin_is_the_certificates_public_key_not_the_certificate() {
        let id = TlsIdentity::generate("x").unwrap();
        let cert_hash: [u8; 32] = Sha256::digest(id.cert_der().as_ref()).into();
        assert_ne!(id.spki_sha256(), cert_hash);
        assert_eq!(
            spki_sha256_of_cert(id.cert_der()).unwrap(),
            id.spki_sha256()
        );
        assert!(spki_sha256_of_cert(b"not a certificate").is_err());
        #[cfg(target_os = "linux")]
        assert_ne!(id.key_pkcs8.backing(), crate::harden::Backing::Heap);
    }

    // ── Resumption and 0-RTT: one connection, one full handshake ────────────

    use rustls::client::ClientSessionStore;
    use rustls::HandshakeKind;

    /// A client session store that counts the TLS 1.3 tickets it was given.
    #[derive(Debug)]
    struct CountingStore {
        inner: rustls::client::ClientSessionMemoryCache,
        tickets: AtomicU64,
    }

    impl CountingStore {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: rustls::client::ClientSessionMemoryCache::new(32),
                tickets: AtomicU64::new(0),
            })
        }
        fn tickets(&self) -> u64 {
            self.tickets.load(Ordering::SeqCst)
        }
    }

    impl ClientSessionStore for CountingStore {
        fn set_kx_hint(&self, n: ServerName<'static>, g: rustls::NamedGroup) {
            self.inner.set_kx_hint(n, g);
        }
        fn kx_hint(&self, n: &ServerName<'_>) -> Option<rustls::NamedGroup> {
            self.inner.kx_hint(n)
        }
        fn set_tls12_session(
            &self,
            n: ServerName<'static>,
            v: rustls::client::Tls12ClientSessionValue,
        ) {
            self.inner.set_tls12_session(n, v);
        }
        fn tls12_session(
            &self,
            n: &ServerName<'_>,
        ) -> Option<rustls::client::Tls12ClientSessionValue> {
            self.inner.tls12_session(n)
        }
        fn remove_tls12_session(&self, n: &ServerName<'static>) {
            self.inner.remove_tls12_session(n);
        }
        fn insert_tls13_ticket(
            &self,
            n: ServerName<'static>,
            v: rustls::client::Tls13ClientSessionValue,
        ) {
            self.tickets.fetch_add(1, Ordering::SeqCst);
            self.inner.insert_tls13_ticket(n, v);
        }
        fn take_tls13_ticket(
            &self,
            n: &ServerName<'static>,
        ) -> Option<rustls::client::Tls13ClientSessionValue> {
            self.inner.take_tls13_ticket(n)
        }
    }

    /// rustls' defaults around our verifier: a session cache, two tickets
    /// per handshake, and here 0-RTT on. What a careless TD would run.
    fn resuming_server(
        identity: &TlsIdentity,
        client_spki_sha256: [u8; 32],
    ) -> Arc<rustls::ServerConfig> {
        let provider = provider();
        let verifier = Arc::new(PinnedClient {
            expected: client_spki_sha256,
            algs: provider.signature_verification_algorithms,
            hints: Vec::new(),
        });
        let mut config = rustls::ServerConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_client_cert_verifier(verifier)
            .with_single_cert(vec![identity.cert.clone()], identity.private_key())
            .unwrap();
        config.max_early_data_size = 16 * 1024;
        Arc::new(config)
    }

    /// rustls' defaults around our pin, plus 0-RTT asked: a careless client.
    fn resuming_client(
        identity: &TlsIdentity,
        pin: Arc<ServerPin>,
        store: Arc<CountingStore>,
    ) -> rustls::ClientConfig {
        let provider = provider();
        let mut config = rustls::ClientConfig::builder_with_provider(provider.clone())
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(PinOnFirstUse {
                pin,
                algs: provider.signature_verification_algorithms,
            }))
            .with_client_auth_cert(vec![identity.cert.clone()], identity.private_key())
            .unwrap();
        config.resumption = rustls::client::Resumption::store(store);
        config.enable_early_data = true;
        config
    }

    #[derive(Debug)]
    struct Seen {
        kind: Option<HandshakeKind>,
        early_bytes: usize,
        client_cert: bool,
    }

    /// Accepts `n` connections; for each: how the handshake went, how many
    /// 0-RTT bytes were accepted, then the rest of "ping" and a "pong".
    async fn probe_server(
        config: Arc<rustls::ServerConfig>,
        n: usize,
    ) -> (std::net::SocketAddr, tokio::task::JoinHandle<Vec<Seen>>) {
        use std::io::Read as _;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(config);
        let handle = tokio::spawn(async move {
            let mut seen = Vec::new();
            for _ in 0..n {
                let (tcp, _) = listener.accept().await.unwrap();
                let mut tls = acceptor.accept(tcp).await.unwrap();
                let mut early = Vec::new();
                if let Some(mut ed) = tls.get_mut().1.early_data() {
                    ed.read_to_end(&mut early).unwrap();
                }
                let conn = tls.get_ref().1;
                seen.push(Seen {
                    kind: conn.handshake_kind(),
                    early_bytes: early.len(),
                    client_cert: conn.peer_certificates().is_some(),
                });
                let mut rest = vec![0u8; 4usize.saturating_sub(early.len())];
                tls.read_exact(&mut rest).await.unwrap();
                tls.write_all(b"pong").await.unwrap();
                tls.flush().await.unwrap();
            }
            seen
        });
        (addr, handle)
    }

    /// One connection: "ping" (as 0-RTT when the connector may), "pong" back.
    async fn probe(
        connector: &tokio_rustls::TlsConnector,
        addr: std::net::SocketAddr,
    ) -> (Option<HandshakeKind>, bool) {
        let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
        let name = ServerName::try_from("x0ne-infer").unwrap();
        let mut tls = connector.connect(name, tcp).await.unwrap();
        tls.write_all(b"ping").await.unwrap();
        tls.flush().await.unwrap();
        let mut buf = [0u8; 4];
        tls.read_exact(&mut buf).await.unwrap();
        assert_eq!(&buf, b"pong");
        let conn = tls.get_ref().1;
        (conn.handshake_kind(), conn.is_early_data_accepted())
    }

    /// Control: the probes do see resumption and 0-RTT when both ends allow
    /// them, so the refusals below are not an artefact of the harness.
    #[tokio::test]
    async fn control_a_careless_pair_resumes_and_sends_early_data() {
        let server = TlsIdentity::generate("x0ne-infer").unwrap();
        let client = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
        let (addr, srv) = probe_server(resuming_server(&server, client.spki_sha256()), 2).await;
        let pin = ServerPin::new();
        let store = CountingStore::new();
        let connector = tokio_rustls::TlsConnector::from(Arc::new(resuming_client(
            &client,
            pin.clone(),
            store.clone(),
        )))
        .early_data(true);
        assert_eq!(probe(&connector, addr).await.0, Some(HandshakeKind::Full));
        let (kind, early) = probe(&connector, addr).await;
        assert_eq!(kind, Some(HandshakeKind::Resumed));
        assert!(early, "0-RTT accepted");
        assert!(store.tickets() >= 1);
        assert_eq!(pin.checks(), 1, "a resumption skips the certificate check");
        let seen = srv.await.unwrap();
        assert_eq!(seen[1].kind, Some(HandshakeKind::Resumed), "{seen:?}");
        assert_eq!(seen[1].early_bytes, 4, "{seen:?}");
    }

    /// SECURITY (client side): against a TD that would resume, our client
    /// shakes hands in full every time and checks the certificate again.
    #[tokio::test]
    async fn our_client_never_resumes_and_rechecks_the_certificate() {
        let server = TlsIdentity::generate("x0ne-infer").unwrap();
        let client = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
        let (addr, srv) = probe_server(resuming_server(&server, client.spki_sha256()), 3).await;
        let pin = ServerPin::new();
        let config = client_config(&client, pin.clone()).unwrap();
        assert!(!config.enable_early_data);
        let connector = tokio_rustls::TlsConnector::from(Arc::new(config)).early_data(true);
        for _ in 0..3 {
            assert_eq!(
                probe(&connector, addr).await,
                (Some(HandshakeKind::Full), false)
            );
        }
        assert_eq!(pin.checks(), 3, "one certificate check per connection");
        for s in srv.await.unwrap() {
            assert_eq!(s.kind, Some(HandshakeKind::Full), "{s:?}");
            assert_eq!(s.early_bytes, 0, "{s:?}");
            assert!(s.client_cert, "{s:?}");
        }
    }

    /// SECURITY (TD side): a client that asks for tickets and 0-RTT gets
    /// neither; every connection is a full handshake with its certificate.
    #[tokio::test]
    async fn our_server_issues_no_ticket_and_takes_no_early_data() {
        let server = TlsIdentity::generate("x0ne-infer").unwrap();
        let client = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
        let config = server_config(&server, client.spki_sha256()).unwrap();
        assert_eq!(config.send_tls13_tickets, 0);
        assert_eq!(config.max_early_data_size, 0);
        assert!(!config.ticketer.enabled());
        let (addr, srv) = probe_server(config, 3).await;
        let pin = ServerPin::new();
        let store = CountingStore::new();
        let connector = tokio_rustls::TlsConnector::from(Arc::new(resuming_client(
            &client,
            pin.clone(),
            store.clone(),
        )))
        .early_data(true);
        for _ in 0..3 {
            assert_eq!(
                probe(&connector, addr).await,
                (Some(HandshakeKind::Full), false)
            );
        }
        assert_eq!(store.tickets(), 0, "the TD sent a ticket");
        assert_eq!(pin.checks(), 3);
        for s in srv.await.unwrap() {
            assert_eq!(s.kind, Some(HandshakeKind::Full), "{s:?}");
            assert_eq!(s.early_bytes, 0, "{s:?}");
            assert!(s.client_cert, "{s:?}");
        }
    }

    /// SECURITY (TD side): a genuine ticket for the same TD key, issued by a
    /// resuming twin, is not honoured: full handshake, no 0-RTT.
    #[tokio::test]
    async fn a_ticket_from_elsewhere_is_refused() {
        let server = TlsIdentity::generate("x0ne-infer").unwrap();
        let client = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
        let (twin, _t) = probe_server(resuming_server(&server, client.spki_sha256()), 1).await;
        let (ours, srv) =
            probe_server(server_config(&server, client.spki_sha256()).unwrap(), 1).await;
        let store = CountingStore::new();
        let connector = tokio_rustls::TlsConnector::from(Arc::new(resuming_client(
            &client,
            ServerPin::new(),
            store.clone(),
        )))
        .early_data(true);
        probe(&connector, twin).await;
        assert!(store.tickets() >= 1, "the twin issued a ticket");
        assert_eq!(
            probe(&connector, ours).await,
            (Some(HandshakeKind::Full), false)
        );
        let seen = srv.await.unwrap();
        assert_eq!(seen[0].kind, Some(HandshakeKind::Full), "{seen:?}");
        assert_eq!(seen[0].early_bytes, 0, "{seen:?}");
    }

    // ── Downgrade: protocol version and cipher suite ────────────────────────

    const AES_128_GCM: u16 = 0x1301;
    const AES_256_GCM: u16 = 0x1302;

    fn u24(n: usize) -> [u8; 3] {
        [(n >> 16) as u8, (n >> 8) as u8, n as u8]
    }

    fn record(content_type: u8, version: [u8; 2], handshake_type: u8, body: &[u8]) -> Vec<u8> {
        let mut hs = vec![handshake_type];
        hs.extend(u24(body.len()));
        hs.extend(body);
        let mut rec = vec![content_type, version[0], version[1]];
        rec.extend((hs.len() as u16).to_be_bytes());
        rec.extend(hs);
        rec
    }

    /// What a ClientHello offers: cipher suites, supported_versions, session
    /// id, supported_groups, each key share by its group, the signature
    /// schemes, and every extension by its type.
    #[derive(Debug)]
    struct Offer {
        suites: Vec<u16>,
        versions: Vec<u16>,
        session_id: Vec<u8>,
        groups: Vec<u16>,
        key_shares: Vec<(u16, Vec<u8>)>,
        signature_schemes: Vec<u16>,
        extensions: std::collections::BTreeMap<u16, Vec<u8>>,
    }

    fn u16s(list: &[u8]) -> Vec<u16> {
        list.chunks(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect()
    }

    fn parse_client_hello(rec: &[u8]) -> Offer {
        assert_eq!(rec[0], 0x16, "a handshake record");
        let hs = &rec[5..];
        assert_eq!(hs[0], 0x01, "a ClientHello");
        let mut at = 4 + 2 + 32;
        let sid_len = hs[at] as usize;
        let session_id = hs[at + 1..at + 1 + sid_len].to_vec();
        at += 1 + sid_len;
        let cs_len = u16::from_be_bytes([hs[at], hs[at + 1]]) as usize;
        let suites = hs[at + 2..at + 2 + cs_len]
            .chunks(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        at += 2 + cs_len;
        at += 1 + hs[at] as usize;
        let ext_end = at + 2 + u16::from_be_bytes([hs[at], hs[at + 1]]) as usize;
        at += 2;
        let (mut versions, mut groups, mut signature_schemes) =
            (Vec::new(), Vec::new(), Vec::new());
        let mut key_shares = Vec::new();
        let mut extensions = std::collections::BTreeMap::new();
        while at < ext_end {
            let ty = u16::from_be_bytes([hs[at], hs[at + 1]]);
            let len = u16::from_be_bytes([hs[at + 2], hs[at + 3]]) as usize;
            let data = &hs[at + 4..at + 4 + len];
            match ty {
                0x002b => versions = u16s(&data[1..]),
                0x000a => groups = u16s(&data[2..]),
                0x000d => signature_schemes = u16s(&data[2..]),
                0x0033 => {
                    let mut share = &data[2..];
                    while !share.is_empty() {
                        let group = u16::from_be_bytes([share[0], share[1]]);
                        let n = u16::from_be_bytes([share[2], share[3]]) as usize;
                        key_shares.push((group, share[4..4 + n].to_vec()));
                        share = &share[4 + n..];
                    }
                }
                _ => {}
            }
            assert!(
                extensions.insert(ty, data.to_vec()).is_none(),
                "extension {ty:#06x} twice"
            );
            at += 4 + len;
        }
        assert_eq!(at, hs.len(), "bytes after the extensions");
        Offer {
            suites,
            versions,
            session_id,
            groups,
            key_shares,
            signature_schemes,
            extensions,
        }
    }

    async fn read_record(tcp: &mut tokio::net::TcpStream) -> Vec<u8> {
        let mut head = [0u8; 5];
        tcp.read_exact(&mut head).await.unwrap();
        let mut rec = head.to_vec();
        rec.resize(5 + u16::from_be_bytes([head[3], head[4]]) as usize, 0);
        tcp.read_exact(&mut rec[5..]).await.unwrap();
        rec
    }

    /// The provider both ends build on: TLS 1.3 AES-GCM, nothing else.
    #[test]
    fn the_provider_offers_the_two_tls13_aes_gcm_suites_only() {
        let suites: Vec<u16> = provider()
            .cipher_suites
            .iter()
            .map(|s| u16::from(s.suite()))
            .collect();
        assert_eq!(suites, vec![AES_256_GCM, AES_128_GCM]);
    }

    /// SECURITY (downgrade): a server that answers a TLS 1.2 ServerHello gets
    /// no session, and our ClientHello offered TLS 1.3 and AES-GCM alone.
    #[tokio::test]
    async fn our_client_offers_tls13_aes_gcm_only_and_refuses_a_tls12_server() {
        let client = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut tcp, _) = listener.accept().await.unwrap();
            let offer = parse_client_hello(&read_record(&mut tcp).await);
            let mut sh = vec![0x03, 0x03];
            sh.extend([0x22; 32]);
            sh.push(offer.session_id.len() as u8);
            sh.extend(&offer.session_id);
            sh.extend([0xc0, 0x2b, 0x00]);
            tcp.write_all(&record(0x16, [0x03, 0x03], 0x02, &sh))
                .await
                .unwrap();
            let mut reply = Vec::new();
            let _ = tcp.read_to_end(&mut reply).await;
            (offer, reply)
        });
        let err = connect(addr, client_config(&client, ServerPin::new()).unwrap())
            .await
            .unwrap_err();
        let (offer, reply) = server.await.unwrap();
        assert_eq!(offer.versions, vec![0x0304], "{offer:?}");
        assert_eq!(offer.suites, vec![AES_256_GCM, AES_128_GCM], "{offer:?}");
        assert!(
            err.contains("ServerTlsVersionIsDisabledByOurConfig"),
            "{err}"
        );
        assert_eq!(
            reply.first(),
            Some(&0x15),
            "an alert, then nothing: {reply:?}"
        );
    }

    /// SECURITY (downgrade): a TLS 1.2 ClientHello, whatever its suites, gets
    /// a protocol_version alert and no ServerHello.
    #[tokio::test]
    async fn our_server_answers_a_tls12_client_hello_with_an_alert() {
        let server = TlsIdentity::generate("x0ne-infer").unwrap();
        let client = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
        let (addr, srv) = echo_server(server_config(&server, client.spki_sha256()).unwrap()).await;
        let mut ch = vec![0x03, 0x03];
        ch.extend([0x11; 32]);
        ch.push(0);
        ch.extend([0x00, 0x06, 0xc0, 0x2b, 0xc0, 0x2c, 0xcc, 0xa9, 0x01, 0x00]);
        let ext: &[u8] = &[
            0x00, 0x0a, 0x00, 0x04, 0x00, 0x02, 0x00, 0x17, // supported_groups: P-256
            0x00, 0x0b, 0x00, 0x02, 0x01, 0x00, // ec_point_formats
            0x00, 0x0d, 0x00, 0x04, 0x00, 0x02, 0x04, 0x03, // ecdsa_secp256r1_sha256
        ];
        ch.extend((ext.len() as u16).to_be_bytes());
        ch.extend(ext);
        let mut tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
        tcp.write_all(&record(0x16, [0x03, 0x01], 0x01, &ch))
            .await
            .unwrap();
        let reply = read_record(&mut tcp).await;
        // Alert record, fatal (2), protocol_version (70).
        assert_eq!(reply, vec![0x15, 0x03, 0x03, 0x00, 0x02, 0x02, 70]);
        drop(tcp);
        srv.abort();
    }

    /// The provider of the channel with ChaCha20 in place of its two suites:
    /// the groups and the rest are ours, so the suite alone is what differs.
    fn chacha_only() -> Arc<CryptoProvider> {
        Arc::new(CryptoProvider {
            cipher_suites: vec![backend::cipher_suite::TLS13_CHACHA20_POLY1305_SHA256],
            ..(*provider()).clone()
        })
    }

    /// SECURITY (downgrade): a TD that only speaks a suite off the list is
    /// refused by our client, whatever key it holds.
    #[tokio::test]
    async fn our_client_refuses_a_server_with_a_suite_off_the_list() {
        let server = TlsIdentity::generate("x0ne-infer").unwrap();
        let client = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
        let provider = chacha_only();
        let verifier = Arc::new(PinnedClient {
            expected: client.spki_sha256(),
            algs: provider.signature_verification_algorithms,
            hints: Vec::new(),
        });
        let config = rustls::ServerConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_client_cert_verifier(verifier)
            .with_single_cert(vec![server.cert.clone()], server.private_key())
            .unwrap();
        let (addr, srv) = echo_server(Arc::new(config)).await;
        let err = connect(addr, client_config(&client, ServerPin::new()).unwrap())
            .await
            .unwrap_err();
        assert!(err.contains("alert"), "{err}");
        srv.abort();
    }

    /// SECURITY (downgrade): a client that only offers a suite off the list
    /// gets no session from our TD, even with the pinned client key.
    #[tokio::test]
    async fn our_server_refuses_a_client_with_a_suite_off_the_list() {
        let server = TlsIdentity::generate("x0ne-infer").unwrap();
        let client = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
        let acceptor =
            tokio_rustls::TlsAcceptor::from(server_config(&server, client.spki_sha256()).unwrap());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.unwrap();
            acceptor
                .accept(tcp)
                .await
                .map(|_| ())
                .map_err(|e| e.to_string())
        });
        let provider = chacha_only();
        let config = rustls::ClientConfig::builder_with_provider(provider.clone())
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(PinOnFirstUse {
                pin: ServerPin::new(),
                algs: provider.signature_verification_algorithms,
            }))
            .with_client_auth_cert(vec![client.cert.clone()], client.private_key())
            .unwrap();
        assert!(connect(addr, config).await.is_err());
        let err = srv.await.unwrap().unwrap_err();
        assert!(err.contains("NoCipherSuitesInCommon"), "{err}");
    }

    // ── Key exchange: the hybrid group of RFC 10024 ─────────────────────────

    const HYBRID: rustls::NamedGroup = rustls::NamedGroup::X25519MLKEM768;
    const X25519: rustls::NamedGroup = rustls::NamedGroup::X25519;
    /// The groups as the wire names them.
    const HYBRID_ID: u16 = 0x11ec;
    const X25519_ID: u16 = 0x001d;
    const P256_ID: u16 = 0x0017;
    const P384_ID: u16 = 0x0018;
    /// RFC 10024: the client's share is the ML-KEM-768 encapsulation key
    /// (1184 bytes) then its X25519 share (32); the server's is the ML-KEM-768
    /// ciphertext (1088) then its X25519 share (32).
    const HYBRID_CLIENT_SHARE: usize = 1184 + 32;
    const HYBRID_SERVER_SHARE: usize = 1088 + 32;

    /// The provider of a build before the hybrid group ([`before`]).
    fn provider_of_before() -> Arc<CryptoProvider> {
        before::provider()
    }

    /// The relay as a build before the hybrid group made it.
    fn relay_of_before(identity: &TlsIdentity) -> Arc<rustls::ClientConfig> {
        Arc::new(before::client_config(identity, ServerPin::new()))
    }

    /// The TD as a build before the hybrid group made it.
    fn td_of_before(identity: &TlsIdentity, client_spki: [u8; 32]) -> Arc<rustls::ServerConfig> {
        before::server_config(identity, client_spki)
    }

    /// The relay of this build.
    fn relay(identity: &TlsIdentity) -> Arc<rustls::ClientConfig> {
        Arc::new(client_config(identity, ServerPin::new()).unwrap())
    }

    /// The provider of the channel with `groups` in place of its own.
    fn with_groups(groups: Vec<&'static dyn SupportedKxGroup>) -> Arc<CryptoProvider> {
        Arc::new(CryptoProvider {
            kx_groups: groups,
            ..(*provider()).clone()
        })
    }

    /// Our relay, but for the groups it lists.
    fn relay_listing(
        groups: Vec<&'static dyn SupportedKxGroup>,
        identity: &TlsIdentity,
    ) -> Arc<rustls::ClientConfig> {
        Arc::new(client_config_on(with_groups(groups), identity, ServerPin::new()).unwrap())
    }

    /// The identities of one TD and of the relay its config names.
    fn pair() -> (TlsIdentity, TlsIdentity) {
        (
            TlsIdentity::generate("x0ne-infer").unwrap(),
            TlsIdentity::generate("x0ne-engine-proxy").unwrap(),
        )
    }

    /// The TLS records of `bytes`, each with its header.
    fn records(mut bytes: &[u8]) -> Vec<&[u8]> {
        let mut out = Vec::new();
        while !bytes.is_empty() {
            let n = 5 + u16::from_be_bytes([bytes[3], bytes[4]]) as usize;
            out.push(&bytes[..n]);
            bytes = &bytes[n..];
        }
        out
    }

    /// What a ServerHello selects: its suite, the group and the length of its
    /// key share. A HelloRetryRequest (the random of RFC 8446, section 4.1.3)
    /// names a group and carries no share.
    #[derive(Debug, PartialEq, Eq)]
    struct Selected {
        retry: bool,
        suite: u16,
        group: u16,
        share: usize,
    }

    fn parse_server_hello(rec: &[u8]) -> Selected {
        assert_eq!(rec[0], 0x16, "a handshake record");
        let hs = &rec[5..];
        assert_eq!(hs[0], 0x02, "a ServerHello");
        let retry = hs[6..38] == Sha256::digest(b"HelloRetryRequest")[..];
        let mut at = 4 + 2 + 32;
        at += 1 + hs[at] as usize;
        let suite = u16::from_be_bytes([hs[at], hs[at + 1]]);
        at += 2 + 1;
        let ext_end = at + 2 + u16::from_be_bytes([hs[at], hs[at + 1]]) as usize;
        at += 2;
        let (mut group, mut share) = (0, 0);
        while at < ext_end {
            let ty = u16::from_be_bytes([hs[at], hs[at + 1]]);
            let len = u16::from_be_bytes([hs[at + 2], hs[at + 3]]) as usize;
            let data = &hs[at + 4..at + 4 + len];
            if ty == 0x0033 {
                group = u16::from_be_bytes([data[0], data[1]]);
                if !retry {
                    share = u16::from_be_bytes([data[2], data[3]]) as usize;
                    assert_eq!(data.len(), 4 + share, "one share");
                }
            }
            at += 4 + len;
        }
        assert_eq!(at, hs.len(), "bytes after the extensions");
        Selected {
            retry,
            suite,
            group,
            share,
        }
    }

    /// Gives `bytes` to `conn` as the network would: what it makes of them.
    fn feed<D>(conn: &mut rustls::ConnectionCommon<D>, mut bytes: &[u8]) -> Result<(), String> {
        while !bytes.is_empty() {
            conn.read_tls(&mut bytes).map_err(|e| format!("{e:?}"))?;
            conn.process_new_packets().map_err(|e| format!("{e:?}"))?;
        }
        Ok(())
    }

    /// What `conn` has to send now, if anything.
    fn flight<D>(conn: &mut rustls::ConnectionCommon<D>) -> Vec<u8> {
        let mut out = Vec::new();
        while conn.wants_write() {
            conn.write_tls(&mut out).unwrap();
        }
        out
    }

    /// One finished handshake in memory, no socket: both ends, and every
    /// flight in the order sent (`true`: the client's).
    struct Shaken {
        client: rustls::ClientConnection,
        server: rustls::ServerConnection,
        flights: Vec<(bool, Vec<u8>)>,
    }

    impl Shaken {
        /// The first record the client sent: its ClientHello.
        fn client_hello(&self) -> &[u8] {
            let (_, first) = self.flights.iter().find(|(c, _)| *c).unwrap();
            records(first)[0]
        }
        /// The first record the server sent: its ServerHello, or its
        /// HelloRetryRequest.
        fn server_hello(&self) -> &[u8] {
            let (_, first) = self.flights.iter().find(|(c, _)| !*c).unwrap();
            records(first)[0]
        }
        /// The group each end computed its keys with: client, server.
        fn groups(&self) -> (rustls::NamedGroup, rustls::NamedGroup) {
            (
                negotiated_group(&self.client).expect("the client's group"),
                negotiated_group(&self.server).expect("the server's group"),
            )
        }
        /// How each end shook hands: client, server.
        fn kinds(&self) -> (Option<HandshakeKind>, Option<HandshakeKind>) {
            (self.client.handshake_kind(), self.server.handshake_kind())
        }
    }

    /// Why a handshake in memory gave no session, as each end saw it.
    #[derive(Debug)]
    struct Refused {
        client: Option<String>,
        server: Option<String>,
    }

    /// A handshake between `client` and `server` in memory, then four bytes
    /// each way under the keys it made; or why there was no session.
    fn shake(
        client: Arc<rustls::ClientConfig>,
        server: Arc<rustls::ServerConfig>,
    ) -> Result<Shaken, Refused> {
        use std::io::{Read as _, Write as _};
        let name = ServerName::try_from("x0ne-infer").unwrap();
        let mut c = rustls::ClientConnection::new(client, name).expect("a client connection");
        let mut s = rustls::ServerConnection::new(server).expect("a server connection");
        let mut flights = Vec::new();
        let mut refused = Refused {
            client: None,
            server: None,
        };
        // A full handshake is three flights, one with a retry five: 16 ends a
        // pair that would talk for ever.
        for _ in 0..16 {
            let out = flight(&mut c);
            if !out.is_empty() {
                if refused.server.is_none() {
                    refused.server = feed(&mut s, &out).err();
                }
                flights.push((true, out));
            }
            let out = flight(&mut s);
            if !out.is_empty() {
                if refused.client.is_none() {
                    refused.client = feed(&mut c, &out).err();
                }
                flights.push((false, out));
            }
            if !c.wants_write() && !s.wants_write() {
                break;
            }
        }
        if refused.client.is_some() || refused.server.is_some() {
            return Err(refused);
        }
        assert!(
            !c.is_handshaking() && !s.is_handshaking(),
            "a handshake neither finished nor refused"
        );
        c.writer().write_all(b"ping").unwrap();
        feed(&mut s, &flight(&mut c)).expect("the server reads the client's record");
        let mut buf = [0u8; 4];
        s.reader().read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"ping");
        s.writer().write_all(b"pong").unwrap();
        feed(&mut c, &flight(&mut s)).expect("the client reads the server's record");
        c.reader().read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"pong");
        Ok(Shaken {
            client: c,
            server: s,
            flights,
        })
    }

    fn ids_of(groups: &[&'static dyn SupportedKxGroup]) -> Vec<u16> {
        groups.iter().map(|g| u16::from(g.name())).collect()
    }

    /// The lists both ends build on: the hybrid group then X25519, or the
    /// hybrid group alone, and nothing of the provider's defaults (which
    /// hold P-256 and P-384, and the hybrid group last).
    #[test]
    fn the_provider_lists_the_hybrid_group_then_x25519_and_no_other() {
        assert_eq!(u16::from(HYBRID_GROUP), HYBRID_ID);
        assert_eq!(KeyExchange::default(), KeyExchange::HybridFirst);
        assert_eq!(ids_of(&provider().kx_groups), [HYBRID_ID, X25519_ID]);
        assert_eq!(
            ids_of(&provider_for(KeyExchange::HybridFirst).kx_groups),
            [HYBRID_ID, X25519_ID]
        );
        assert_eq!(
            ids_of(&provider_for(KeyExchange::HybridOnly).kx_groups),
            [HYBRID_ID]
        );
        // The configs are built on them, not on another provider.
        let (td, relay_id) = pair();
        let spki = relay_id.spki_sha256();
        assert_eq!(
            ids_of(&relay(&relay_id).crypto_provider().kx_groups),
            [HYBRID_ID, X25519_ID]
        );
        assert_eq!(
            ids_of(
                &server_config(&td, spki)
                    .unwrap()
                    .crypto_provider()
                    .kx_groups
            ),
            [HYBRID_ID, X25519_ID]
        );
        let only = server_config_with(&td, spki, KeyExchange::HybridOnly).unwrap();
        assert_eq!(ids_of(&only.crypto_provider().kx_groups), [HYBRID_ID]);
        // Control: the defaults this must not fall back to are another list.
        let theirs = ids_of(&backend::default_provider().kx_groups);
        assert_ne!(theirs, [HYBRID_ID, X25519_ID], "{theirs:x?}");
        assert!(theirs.contains(&P256_ID), "{theirs:x?}");
    }

    /// `--tls-key-exchange` names the two lists by these words and no other,
    /// and a log line names their groups as rustls does.
    #[test]
    fn the_flag_names_the_two_key_exchanges_and_nothing_else() {
        assert_eq!(
            KeyExchange::from_flag("hybrid+x25519"),
            Some(KeyExchange::HybridFirst)
        );
        assert_eq!(
            KeyExchange::from_flag("hybrid-only"),
            Some(KeyExchange::HybridOnly)
        );
        for other in [
            "",
            "hybrid",
            "x25519",
            "hybrid-first",
            "hybrid-only ",
            "Hybrid-Only",
            "hybrid+x25519+p256",
            "x25519-only",
            "classical",
            "none",
        ] {
            assert_eq!(KeyExchange::from_flag(other), None, "{other:?}");
        }
        assert_eq!(
            KeyExchange::HybridFirst.group_names(),
            "X25519MLKEM768, X25519"
        );
        assert_eq!(KeyExchange::HybridOnly.group_names(), "X25519MLKEM768");
    }

    /// The TD and the relay of this build, over TCP as they run: each end
    /// computed its keys with the hybrid group, in one round trip, and the
    /// session carries data.
    #[tokio::test]
    async fn the_td_and_the_relay_negotiate_the_hybrid_group() {
        let (td, relay_id) = pair();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let acceptor =
            tokio_rustls::TlsAcceptor::from(server_config(&td, relay_id.spki_sha256()).unwrap());
        let srv = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.unwrap();
            let mut tls = acceptor.accept(tcp).await.unwrap();
            let mut buf = [0u8; 4];
            tls.read_exact(&mut buf).await.unwrap();
            tls.write_all(&buf).await.unwrap();
            let conn = tls.get_ref().1;
            (negotiated_group(conn), conn.handshake_kind())
        });
        let pin = ServerPin::new();
        let connector = tokio_rustls::TlsConnector::from(Arc::new(
            client_config(&relay_id, pin.clone()).unwrap(),
        ));
        let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
        let name = ServerName::try_from("x0ne-infer").unwrap();
        let mut tls = connector.connect(name, tcp).await.unwrap();
        tls.write_all(b"ping").await.unwrap();
        let mut buf = [0u8; 4];
        tls.read_exact(&mut buf).await.unwrap();
        assert_eq!(&buf, b"ping");
        let conn = tls.get_ref().1;
        assert_eq!(negotiated_group(conn), Some(HYBRID));
        assert_eq!(conn.handshake_kind(), Some(HandshakeKind::Full));
        assert_eq!(
            srv.await.unwrap(),
            (Some(HYBRID), Some(HandshakeKind::Full))
        );
        // The pin saw the TD's key, as before.
        assert_eq!(pin.pinned(), Some(td.spki_sha256()));
    }

    /// The same in memory, and what the two hellos carry: the client lists
    /// the hybrid group then X25519 and sends a share for each, the X25519
    /// one being the X25519 half of the hybrid one; the server answers with
    /// the hybrid group and a share of RFC 10024's length.
    #[test]
    fn the_hellos_carry_the_hybrid_shares_of_rfc_10024() {
        let (td, relay_id) = pair();
        let shaken = shake(
            relay(&relay_id),
            server_config(&td, relay_id.spki_sha256()).unwrap(),
        )
        .expect("a session");
        assert_eq!(shaken.groups(), (HYBRID, HYBRID));
        assert_eq!(
            shaken.kinds(),
            (Some(HandshakeKind::Full), Some(HandshakeKind::Full))
        );
        let offer = parse_client_hello(shaken.client_hello());
        assert_eq!(offer.groups, [HYBRID_ID, X25519_ID], "{offer:x?}");
        let shares: Vec<(u16, usize)> = offer
            .key_shares
            .iter()
            .map(|(g, k)| (*g, k.len()))
            .collect();
        assert_eq!(shares, [(HYBRID_ID, HYBRID_CLIENT_SHARE), (X25519_ID, 32)]);
        assert_eq!(
            offer.key_shares[0].1[1184..],
            offer.key_shares[1].1[..],
            "the X25519 share is the hybrid share's X25519 half"
        );
        assert_eq!(
            parse_server_hello(shaken.server_hello()),
            Selected {
                retry: false,
                suite: AES_256_GCM,
                group: HYBRID_ID,
                share: HYBRID_SERVER_SHARE,
            }
        );
    }

    /// Our ClientHello is the one of before but for its groups and its key
    /// shares: the same version, suites and extensions, byte for byte, the
    /// signature schemes among them. And the size the hybrid group costs:
    /// 1218 bytes on the ClientHello (a 1216-byte share and its 4-byte header,
    /// one group less in the list), 1088 on the ServerHello.
    #[test]
    fn our_client_hello_differs_from_the_one_of_before_by_its_groups_and_shares_alone() {
        let (td, relay_id) = pair();
        let spki = relay_id.spki_sha256();
        let ours = shake(relay(&relay_id), server_config(&td, spki).unwrap()).expect("ours");
        let before =
            shake(relay_of_before(&relay_id), td_of_before(&td, spki)).expect("the pair of before");
        assert_eq!(before.groups(), (X25519, X25519));
        let (new, old) = (
            parse_client_hello(ours.client_hello()),
            parse_client_hello(before.client_hello()),
        );
        assert_eq!(old.groups, [X25519_ID, P256_ID, P384_ID], "{old:x?}");
        let old_shares: Vec<(u16, usize)> =
            old.key_shares.iter().map(|(g, k)| (*g, k.len())).collect();
        assert_eq!(old_shares, [(X25519_ID, 32)]);
        assert_eq!(new.versions, old.versions);
        assert_eq!(new.versions, [0x0304]);
        assert_eq!(new.suites, old.suites);
        assert_eq!(new.suites, [AES_256_GCM, AES_128_GCM]);
        assert_eq!(new.signature_schemes, old.signature_schemes);
        assert_eq!(
            new.signature_schemes,
            [0x0503, 0x0403, 0x0807, 0x0806, 0x0805, 0x0804, 0x0601, 0x0501, 0x0401]
        );
        let types = |o: &Offer| o.extensions.keys().copied().collect::<Vec<u16>>();
        assert_eq!(types(&new), types(&old), "the same extensions");
        for (ty, data) in &new.extensions {
            if ![0x000a, 0x0033].contains(ty) {
                assert_eq!(data, &old.extensions[ty], "extension {ty:#06x}");
            }
        }
        assert_eq!(
            ours.client_hello().len() - before.client_hello().len(),
            1218,
            "the ClientHello's growth"
        );
        assert_eq!(
            ours.server_hello().len() - before.server_hello().len(),
            1088,
            "the ServerHello's growth"
        );
        assert_eq!(
            parse_server_hello(before.server_hello()),
            Selected {
                retry: false,
                suite: AES_256_GCM,
                group: X25519_ID,
                share: 32,
            }
        );
    }

    /// The signature schemes a handshake offers and verifies are the nine of
    /// before, in their order, in both modes: not aws-lc-rs' own list, which
    /// is longer.
    #[test]
    fn the_signature_schemes_are_the_nine_of_before_and_no_other() {
        let nine = [
            0x0503u16, 0x0403, 0x0807, 0x0806, 0x0805, 0x0804, 0x0601, 0x0501, 0x0401,
        ];
        let schemes = |p: &CryptoProvider| -> Vec<u16> {
            p.signature_verification_algorithms
                .supported_schemes()
                .into_iter()
                .map(u16::from)
                .collect()
        };
        assert_eq!(SIGNATURE_SCHEMES.map(u16::from), nine);
        assert_eq!(schemes(&provider()), nine);
        assert_eq!(schemes(&provider_for(KeyExchange::HybridOnly)), nine);
        assert_eq!(schemes(&provider_of_before()), nine, "what ring verified");
        // Control: left to the provider, the list would have grown.
        let theirs = schemes(&backend::default_provider());
        assert!(theirs.len() > nine.len(), "{theirs:x?}");
        // Each of the nine has its algorithms: none was lost in the copy.
        for (_, algorithms) in provider().signature_verification_algorithms.mapping {
            assert!(!algorithms.is_empty());
        }
    }

    /// Phase 1, a relay built before the hybrid group: it lists ring's three
    /// groups and one X25519 share, and the TD of this build still serves it,
    /// with X25519, in one round trip.
    #[test]
    fn a_relay_of_before_still_gets_its_session_with_x25519() {
        let (td, relay_id) = pair();
        let shaken = shake(
            relay_of_before(&relay_id),
            server_config(&td, relay_id.spki_sha256()).unwrap(),
        )
        .expect("a session");
        assert_eq!(shaken.groups(), (X25519, X25519));
        assert_eq!(
            shaken.kinds(),
            (Some(HandshakeKind::Full), Some(HandshakeKind::Full))
        );
        let offer = parse_client_hello(shaken.client_hello());
        assert_eq!(offer.groups, [X25519_ID, P256_ID, P384_ID]);
        assert_eq!(parse_server_hello(shaken.server_hello()).group, X25519_ID);
    }

    /// Phase 1, the other way: the relay of this build reaches a TD built
    /// before, with X25519 and no second round trip, its ClientHello carrying
    /// the X25519 share beside the hybrid one.
    #[test]
    fn a_td_of_before_still_serves_our_relay_with_x25519_in_one_round_trip() {
        let (td, relay_id) = pair();
        let shaken =
            shake(relay(&relay_id), td_of_before(&td, relay_id.spki_sha256())).expect("a session");
        assert_eq!(shaken.groups(), (X25519, X25519));
        assert_eq!(
            shaken.kinds(),
            (Some(HandshakeKind::Full), Some(HandshakeKind::Full)),
            "no HelloRetryRequest"
        );
        assert_eq!(
            parse_server_hello(shaken.server_hello()),
            Selected {
                retry: false,
                suite: AES_256_GCM,
                group: X25519_ID,
                share: 32,
            }
        );
    }

    /// SECURITY (hybrid-only): a TD told to take the hybrid group alone
    /// refuses a relay of before at the handshake, with an alert and no
    /// ServerHello, and serves the relay of this build with the hybrid group.
    #[test]
    fn a_hybrid_only_td_refuses_a_relay_of_before_and_serves_ours() {
        let (td, relay_id) = pair();
        let spki = relay_id.spki_sha256();
        let only = server_config_with(&td, spki, KeyExchange::HybridOnly).unwrap();
        // Control: the default TD serves that relay.
        shake(
            relay_of_before(&relay_id),
            server_config(&td, spki).unwrap(),
        )
        .expect("the default TD serves a relay of before");

        let refused = shake(relay_of_before(&relay_id), only.clone())
            .err()
            .expect("a session without the hybrid group");
        let server = refused.server.expect("the TD refuses");
        assert!(server.contains("NoKxGroupsInCommon"), "{server}");
        let client = refused.client.expect("the relay is told");
        assert!(client.contains("HandshakeFailure"), "{client}");

        let shaken = shake(relay(&relay_id), only).expect("the relay of this build");
        assert_eq!(shaken.groups(), (HYBRID, HYBRID));
        assert_eq!(
            shaken.kinds(),
            (Some(HandshakeKind::Full), Some(HandshakeKind::Full))
        );
    }

    /// SECURITY (hybrid-only): what the refused relay received is one alert
    /// record, fatal, handshake_failure: no ServerHello, no key share.
    #[test]
    fn a_hybrid_only_td_answers_a_relay_of_before_with_an_alert_alone() {
        let (td, relay_id) = pair();
        let only =
            server_config_with(&td, relay_id.spki_sha256(), KeyExchange::HybridOnly).unwrap();
        let mut c = rustls::ClientConnection::new(
            relay_of_before(&relay_id),
            ServerName::try_from("x0ne-infer").unwrap(),
        )
        .unwrap();
        let mut s = rustls::ServerConnection::new(only).unwrap();
        let hello = flight(&mut c);
        let err = feed(&mut s, &hello).expect_err("refused");
        assert!(err.contains("NoKxGroupsInCommon"), "{err}");
        // Alert record: fatal (2), handshake_failure (40).
        assert_eq!(flight(&mut s), [0x15, 0x03, 0x03, 0x00, 0x02, 0x02, 40]);
        assert!(negotiated_group(&s).is_none());
    }

    /// SECURITY: a peer that has no group of the list gets no session in
    /// either mode, as a client or as a TD: P-256 and P-384, which the
    /// channel took before, ML-KEM-768 alone and the P-256 hybrid, which
    /// aws-lc-rs has and the list leaves out.
    #[test]
    fn a_peer_with_no_group_of_the_list_gets_no_session_in_either_mode() {
        let (td, relay_id) = pair();
        let spki = relay_id.spki_sha256();
        let off_the_list: [(&str, &'static dyn SupportedKxGroup); 4] = [
            ("secp256r1", backend::kx_group::SECP256R1),
            ("secp384r1", backend::kx_group::SECP384R1),
            ("MLKEM768", backend::kx_group::MLKEM768),
            ("secp256r1MLKEM768", backend::kx_group::SECP256R1MLKEM768),
        ];
        for (name, group) in off_the_list {
            for mode in [KeyExchange::HybridFirst, KeyExchange::HybridOnly] {
                let refused = shake(
                    relay_listing(vec![group], &relay_id),
                    server_config_with(&td, spki, mode).unwrap(),
                )
                .err()
                .unwrap_or_else(|| panic!("{mode:?} served a client with {name} alone"));
                let server = refused.server.expect("the TD refuses");
                assert!(
                    server.contains("NoKxGroupsInCommon"),
                    "{name} {mode:?}: {server}"
                );
            }
            // A TD with that group alone: our relay's list has nothing for it.
            let alone = server_config_on(with_groups(vec![group]), &td, spki).unwrap();
            let refused = shake(relay(&relay_id), alone)
                .err()
                .unwrap_or_else(|| panic!("our relay took {name}"));
            assert!(refused.client.is_some(), "{name}: {refused:?}");
            // Control: two such peers do shake hands, so the group works and
            // the refusals above are the list's.
            let both = shake(
                relay_listing(vec![group], &relay_id),
                server_config_on(with_groups(vec![group]), &td, spki).unwrap(),
            )
            .unwrap_or_else(|r| panic!("{name} with itself: {r:?}"));
            assert_eq!(both.groups().0, group.name());
        }
    }

    /// A ServerHello for `offer`'s session that selects `group` with a share
    /// of `share` bytes, as a record.
    fn server_hello_selecting(offer: &Offer, group: u16, share: usize) -> Vec<u8> {
        let mut sh = vec![0x03, 0x03];
        sh.extend([0x5a; 32]);
        sh.push(offer.session_id.len() as u8);
        sh.extend(&offer.session_id);
        sh.extend(AES_256_GCM.to_be_bytes());
        sh.push(0);
        let mut ext = vec![0x00, 0x2b, 0x00, 0x02, 0x03, 0x04];
        ext.extend([0x00, 0x33]);
        ext.extend(((4 + share) as u16).to_be_bytes());
        ext.extend(group.to_be_bytes());
        ext.extend((share as u16).to_be_bytes());
        // An uncompressed point for the curves; any bytes for the others.
        ext.push(0x04);
        ext.extend(std::iter::repeat_n(0x07, share - 1));
        sh.extend((ext.len() as u16).to_be_bytes());
        sh.extend(ext);
        record(0x16, [0x03, 0x03], 0x02, &sh)
    }

    /// SECURITY: our relay's own refusal, whatever the server is: a
    /// ServerHello that selects a group it did not offer ends the handshake
    /// with illegal_parameter. P-256 and P-384, which it offered before, are
    /// such groups now.
    #[test]
    fn our_relay_refuses_a_server_hello_that_selects_a_group_it_did_not_offer() {
        let (_, relay_id) = pair();
        let fresh = || {
            let mut c = rustls::ClientConnection::new(
                relay(&relay_id),
                ServerName::try_from("x0ne-infer").unwrap(),
            )
            .unwrap();
            let hello = flight(&mut c);
            let offer = parse_client_hello(records(&hello)[0]);
            (c, offer)
        };
        for (group, share) in [(P256_ID, 65), (P384_ID, 97), (0x0201, 1088), (0x11eb, 1153)] {
            let (mut c, offer) = fresh();
            let err = feed(&mut c, &server_hello_selecting(&offer, group, share))
                .expect_err("a group off the list");
            assert!(err.contains("WrongGroupForKeyShare"), "{group:#06x}: {err}");
            // Alert record: fatal (2), illegal_parameter (47).
            assert_eq!(
                flight(&mut c),
                [0x15, 0x03, 0x03, 0x00, 0x02, 0x02, 47],
                "{group:#06x}"
            );
        }
        // Control: the same ServerHello with a group it offered is read, and
        // the relay waits for the rest of the server's flight.
        let (mut c, offer) = fresh();
        feed(&mut c, &server_hello_selecting(&offer, X25519_ID, 32)).expect("a group it offered");
        assert!(c.is_handshaking());
        assert_eq!(negotiated_group(&c), Some(X25519));
    }

    /// rustls' server takes the first group of its client's list that it
    /// has: a client that lists X25519 first gets X25519 from the default TD.
    /// The hybrid-only TD asks the same client again (HelloRetryRequest
    /// naming the hybrid group) and the session is hybrid.
    #[test]
    fn the_td_follows_its_clients_order_unless_it_is_hybrid_only() {
        let (td, relay_id) = pair();
        let spki = relay_id.spki_sha256();
        let prefers_x25519 = || {
            relay_listing(
                vec![backend::kx_group::X25519, backend::kx_group::X25519MLKEM768],
                &relay_id,
            )
        };
        let shaken = shake(prefers_x25519(), server_config(&td, spki).unwrap()).expect("default");
        assert_eq!(shaken.groups(), (X25519, X25519));

        let only = server_config_with(&td, spki, KeyExchange::HybridOnly).unwrap();
        let shaken = shake(prefers_x25519(), only).expect("hybrid-only");
        assert_eq!(shaken.groups(), (HYBRID, HYBRID));
        let retried = Some(HandshakeKind::FullWithHelloRetryRequest);
        assert_eq!(shaken.kinds(), (retried, retried));
        let first = parse_server_hello(shaken.server_hello());
        assert!(first.retry, "{first:?}");
        assert_eq!(first.group, HYBRID_ID);
    }

    /// SECURITY: a server that took X25519 once does not make the relay's
    /// next ClientHello leave the hybrid share out. rustls kept such a hint
    /// per server name with its session store until 0.23.46
    /// (RUSTSEC-2026-0349); this client keeps no store at all.
    #[test]
    fn a_session_that_fell_back_to_x25519_leaves_the_next_one_hybrid() {
        let (td, relay_id) = pair();
        let spki = relay_id.spki_sha256();
        // One client config, as one relay holds: a TD of before, then ours.
        // The pin is on the first key seen: the two TDs share one key.
        let config = Arc::new(client_config(&relay_id, ServerPin::new()).unwrap());
        let first = shake(config.clone(), td_of_before(&td, spki)).expect("a TD of before");
        assert_eq!(first.groups(), (X25519, X25519));
        let second = shake(config, server_config(&td, spki).unwrap()).expect("ours");
        assert_eq!(second.groups(), (HYBRID, HYBRID));
        assert_eq!(
            second.kinds(),
            (Some(HandshakeKind::Full), Some(HandshakeKind::Full)),
            "the hybrid share was in the first ClientHello"
        );
        let shares = parse_client_hello(second.client_hello()).key_shares;
        assert_eq!(shares[0].0, HYBRID_ID);
        assert_eq!(shares[0].1.len(), HYBRID_CLIENT_SHARE);
    }

    /// Two sessions of one pair share no key share and no hybrid secret:
    /// each handshake makes its own ML-KEM-768 and X25519 key pairs.
    #[test]
    fn every_handshake_makes_its_own_key_shares() {
        let (td, relay_id) = pair();
        let spki = relay_id.spki_sha256();
        let config = relay(&relay_id);
        let server = server_config(&td, spki).unwrap();
        let a = shake(config.clone(), server.clone()).unwrap();
        let b = shake(config, server).unwrap();
        let shares = |s: &Shaken| parse_client_hello(s.client_hello()).key_shares;
        let (sa, sb) = (shares(&a), shares(&b));
        assert_ne!(sa[0].1, sb[0].1, "the hybrid share");
        assert_ne!(sa[0].1[..1184], sb[0].1[..1184], "its ML-KEM-768 key");
        assert_ne!(sa[1].1, sb[1].1, "the X25519 share");
        assert_ne!(a.server_hello(), b.server_hello());
        let nonce = [5u8; 32];
        assert_eq!(
            exporter(&a.client, &nonce).unwrap(),
            exporter(&a.server, &nonce).unwrap(),
            "one session, one exporter at both ends"
        );
        assert_ne!(
            exporter(&a.client, &nonce).unwrap(),
            exporter(&b.client, &nonce).unwrap(),
            "two sessions, two exporters"
        );
    }

    /// SECURITY: the hybrid share is checked as RFC 10024 lays it out. A
    /// client share one byte short or long, or with the X25519 half of
    /// another length, is refused by the TD; so is a ServerHello whose
    /// hybrid share has another length, by the relay.
    #[test]
    fn a_hybrid_share_of_another_length_is_refused_at_both_ends() {
        let (td, relay_id) = pair();
        let spki = relay_id.spki_sha256();
        // The relay's side: ServerHellos selecting the hybrid group.
        for share in [HYBRID_SERVER_SHARE - 1, HYBRID_SERVER_SHARE + 1, 32, 1088] {
            let mut c = rustls::ClientConnection::new(
                relay(&relay_id),
                ServerName::try_from("x0ne-infer").unwrap(),
            )
            .unwrap();
            let hello = flight(&mut c);
            let offer = parse_client_hello(records(&hello)[0]);
            let err = feed(&mut c, &server_hello_selecting(&offer, HYBRID_ID, share))
                .expect_err("a hybrid share of another length");
            assert!(err.contains("InvalidKeyShare"), "{share}: {err}");
        }
        // The TD's side: a real ClientHello whose hybrid share is cut or
        // grown by one byte, its lengths fixed up.
        for delta in [-1isize, 1] {
            let mut c = rustls::ClientConnection::new(
                relay(&relay_id),
                ServerName::try_from("x0ne-infer").unwrap(),
            )
            .unwrap();
            let hello = flight(&mut c);
            let bent = with_hybrid_share_resized(records(&hello)[0], delta);
            let mut s = rustls::ServerConnection::new(server_config(&td, spki).unwrap()).unwrap();
            let err = feed(&mut s, &bent).expect_err("a hybrid share of another length");
            assert!(err.contains("InvalidKeyShare"), "{delta}: {err}");
        }
    }

    /// `rec`, a ClientHello record, with the data of each extension replaced
    /// by what `edit` returns for it (`None`: left as it is), and every
    /// length above it recomputed: what a machine between the two ends can
    /// write in place of the relay's ClientHello.
    fn with_extensions(rec: &[u8], edit: impl Fn(u16, &[u8]) -> Option<Vec<u8>>) -> Vec<u8> {
        let hs = &rec[5..];
        let mut at = 4 + 2 + 32;
        at += 1 + hs[at] as usize;
        at += 2 + u16::from_be_bytes([hs[at], hs[at + 1]]) as usize;
        at += 1 + hs[at] as usize;
        let mut body = hs[4..at].to_vec();
        at += 2;
        let mut extensions = Vec::new();
        while at < hs.len() {
            let ty = u16::from_be_bytes([hs[at], hs[at + 1]]);
            let len = u16::from_be_bytes([hs[at + 2], hs[at + 3]]) as usize;
            let data = &hs[at + 4..at + 4 + len];
            let data = edit(ty, data).unwrap_or_else(|| data.to_vec());
            extensions.extend(ty.to_be_bytes());
            extensions.extend((data.len() as u16).to_be_bytes());
            extensions.extend(data);
            at += 4 + len;
        }
        body.extend((extensions.len() as u16).to_be_bytes());
        body.extend(extensions);
        record(rec[0], [rec[1], rec[2]], hs[0], &body)
    }

    /// The key shares of a `key_share` extension's data, as (group, share).
    fn shares_of(data: &[u8]) -> Vec<(u16, Vec<u8>)> {
        let mut out = Vec::new();
        let mut rest = &data[2..];
        while !rest.is_empty() {
            let n = u16::from_be_bytes([rest[2], rest[3]]) as usize;
            out.push((
                u16::from_be_bytes([rest[0], rest[1]]),
                rest[4..4 + n].to_vec(),
            ));
            rest = &rest[4 + n..];
        }
        out
    }

    /// A `key_share` extension's data for `shares`.
    fn key_share_data(shares: &[(u16, Vec<u8>)]) -> Vec<u8> {
        let mut list = Vec::new();
        for (group, share) in shares {
            list.extend(group.to_be_bytes());
            list.extend((share.len() as u16).to_be_bytes());
            list.extend(share);
        }
        let mut data = (list.len() as u16).to_be_bytes().to_vec();
        data.extend(list);
        data
    }

    /// `rec`, a ClientHello record, with its hybrid key share `delta` bytes
    /// longer or shorter.
    fn with_hybrid_share_resized(rec: &[u8], delta: isize) -> Vec<u8> {
        with_extensions(rec, |ty, data| {
            (ty == 0x0033).then(|| {
                let mut shares = shares_of(data);
                assert_eq!(shares[0].0, HYBRID_ID, "the hybrid share first");
                let len = shares[0].1.len().checked_add_signed(delta).unwrap();
                shares[0].1.resize(len, 0);
                key_share_data(&shares)
            })
        })
    }

    /// `rec`, a ClientHello record, without the hybrid group: neither in its
    /// list of groups nor among its key shares. X25519 is left, as a relay
    /// of before would have sent it.
    fn without_the_hybrid_group(rec: &[u8]) -> Vec<u8> {
        with_extensions(rec, |ty, data| match ty {
            0x000a => {
                let kept: Vec<u8> = u16s(&data[2..])
                    .into_iter()
                    .filter(|g| *g != HYBRID_ID)
                    .flat_map(u16::to_be_bytes)
                    .collect();
                let mut out = (kept.len() as u16).to_be_bytes().to_vec();
                out.extend(kept);
                Some(out)
            }
            0x0033 => {
                let mut shares = shares_of(data);
                shares.retain(|(group, _)| *group != HYBRID_ID);
                Some(key_share_data(&shares))
            }
            _ => None,
        })
    }

    /// Control of the helper above: an edit that changes nothing gives the
    /// record back, byte for byte.
    #[test]
    fn a_client_hello_rewritten_without_a_change_is_the_same_record() {
        let (_, relay_id) = pair();
        let mut c = rustls::ClientConnection::new(
            relay(&relay_id),
            ServerName::try_from("x0ne-infer").unwrap(),
        )
        .unwrap();
        let hello = flight(&mut c);
        let rec = records(&hello)[0];
        assert_eq!(with_extensions(rec, |_, _| None), rec);
        assert_eq!(
            with_extensions(rec, |ty, data| (ty == 0x0033)
                .then(|| key_share_data(&shares_of(data)))),
            rec
        );
    }

    /// SECURITY (downgrade on the wire): a machine between the relay and the
    /// TD that takes the hybrid group out of the ClientHello, so that the TD
    /// answers with X25519, gets no session. The TD does answer with X25519,
    /// as to a relay of before; the relay then fails to read the TD's next
    /// record, whose keys cover the ClientHello each end saw (RFC 8446,
    /// section 7.1), and neither end has a session. Holds as long as the
    /// handshake's own cryptography does: this is today's network, not the
    /// reader of a recording.
    #[test]
    fn a_network_that_takes_the_hybrid_group_out_of_the_hello_gets_no_session() {
        let (td, relay_id) = pair();
        let spki = relay_id.spki_sha256();
        for mode in [KeyExchange::HybridFirst, KeyExchange::HybridOnly] {
            let mut c = rustls::ClientConnection::new(
                relay(&relay_id),
                ServerName::try_from("x0ne-infer").unwrap(),
            )
            .unwrap();
            let mut s = rustls::ServerConnection::new(server_config_with(&td, spki, mode).unwrap())
                .unwrap();
            let hello = flight(&mut c);
            let stripped = without_the_hybrid_group(records(&hello)[0]);
            let seen = parse_client_hello(&stripped);
            assert_eq!(seen.groups, [X25519_ID]);
            assert_eq!(seen.key_shares.len(), 1);
            if mode == KeyExchange::HybridOnly {
                // The hybrid-only TD refuses the stripped hello outright.
                let err = feed(&mut s, &stripped).expect_err("no group in common");
                assert!(err.contains("NoKxGroupsInCommon"), "{err}");
                continue;
            }
            feed(&mut s, &stripped).expect("a ClientHello the default TD takes");
            let answer = flight(&mut s);
            assert_eq!(
                parse_server_hello(records(&answer)[0]),
                Selected {
                    retry: false,
                    suite: AES_256_GCM,
                    group: X25519_ID,
                    share: 32,
                }
            );
            let err = feed(&mut c, &answer).expect_err("a session after a stripped hello");
            assert!(err.contains("DecryptError"), "{err}");
            assert!(c.is_handshaking() && s.is_handshaking());
            // The relay says so to the TD, which gives up too.
            let alert = flight(&mut c);
            assert!(feed(&mut s, &alert).is_err(), "the TD went on");
        }
    }
}
