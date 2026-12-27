//! The metered sealed stream: the framing of a caller-sealed stream whose
//! carrier bills. A carrier that holds no key cannot read the receipt in the
//! stream's final chunk, and a chunked OHTTP body ends with that chunk
//! (draft-ietf-ohai-chunked-ohttp-08 §4): nothing follows it. The usage
//! record ([`crate::usage`]) goes before it, in a sequence of frames around
//! the same chunked OHTTP bytes, [`MEDIA_TYPE_METERED`]: a TD's answer to a
//! chunked request sent with [`crate::usage::REFERENCE_HEADER`]. The relay
//! carries both as they come; [`crate::sealed_stream::PendingStream`] reads
//! them, when the question was sealed for a metered stream.
//!
//! ```text
//! frame = type (1 byte) ‖ length (4 bytes, big-endian) ‖ payload
//! 0x00    opaque chunked OHTTP bytes, one chunk of the stream per frame
//! 0x01    the usage record: the value of `x0ne-usage-record`, 268 characters
//! ```
//!
//! in one order: n − 1 frames `0x00`, one frame `0x01`, one frame `0x00` (the
//! final chunk), the end of the body; n a power of two,
//! [`crate::sealed_stream::MIN_CHUNKS`] at least. The payloads `0x00`, joined,
//! are byte for byte the unmetered body.
//!
//! Neither the frame heads nor their order are signed: [`Demux`] holds a
//! body to that order, for the carrier and for the caller, and refuses
//! anything else. The record is signed ([`crate::usage`]); the chunks are
//! sealed, their order and their end with them.
//!
//! What the framing shows: five bytes more a chunk and 273 at the end,
//! whatever the stream carries, zero record or not.

use crate::attest::E2eStream;
use crate::ohttp;
use crate::sealed_stream::{max_chunks, max_wire_bytes, MIN_CHUNKS};
use crate::usage;

/// The content type of a metered sealed stream.
pub const MEDIA_TYPE_METERED: &str = "application/vnd.x0ne.sealed-stream.v1";
/// A frame of chunked OHTTP bytes.
pub const FRAME_OHTTP: u8 = 0x00;
/// The frame of the usage record.
pub const FRAME_RECORD: u8 = 0x01;
/// A frame's head: its type, then its payload's length.
pub const FRAME_HEAD: usize = 5;
/// The largest payload of a [`FRAME_OHTTP`]: the response nonce, a length,
/// the data every chunked OHTTP receiver takes in one chunk, its tag.
pub const MAX_FRAME_PAYLOAD: usize =
    ohttp::RESPONSE_NONCE_LEN + 4 + ohttp::MAX_CHUNK_DATA + ohttp::CHUNK_TAG;
/// The record's frame, head included: one size, zero record or not.
pub const RECORD_FRAME_LEN: usize = FRAME_HEAD + usage::HEADER_VALUE_LEN;

/// One frame of a metered stream, read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Frame {
    /// Chunked OHTTP bytes, as the TD wrote them: opaque to a carrier.
    Ohttp(Vec<u8>),
    /// The usage record, as [`crate::usage::check`] takes it.
    Record(String),
}

const REFUSED: &str = "frame: the stream was refused already";

fn framed(kind: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(FRAME_HEAD + payload.len());
    out.push(kind);
    out.extend_from_slice(
        &u32::try_from(payload.len())
            .unwrap_or(u32::MAX)
            .to_be_bytes(),
    );
    out.extend_from_slice(payload);
    out
}

fn chunk_size(len: usize) -> String {
    format!("frame: a chunk of {len} bytes, not 1 to {MAX_FRAME_PAYLOAD}")
}

/// One chunk of the stream, `chunk` as the chunked OHTTP writer gave it, in
/// its frame. Refused empty or over [`MAX_FRAME_PAYLOAD`].
pub fn ohttp_frame(chunk: &[u8]) -> Result<Vec<u8>, String> {
    if chunk.is_empty() || chunk.len() > MAX_FRAME_PAYLOAD {
        return Err(chunk_size(chunk.len()));
    }
    Ok(framed(FRAME_OHTTP, chunk))
}

/// The usage record `record` ([`crate::usage::header_value`]) in its frame,
/// [`RECORD_FRAME_LEN`] bytes. Refused at any other size.
pub fn record_frame(record: &str) -> Result<Vec<u8>, String> {
    if record.len() != usage::HEADER_VALUE_LEN {
        return Err(format!(
            "frame: a record of {} bytes, not {}",
            record.len(),
            usage::HEADER_VALUE_LEN
        ));
    }
    Ok(framed(FRAME_RECORD, record.as_bytes()))
}

/// The most bytes a metered stream of cadence `c` puts on the wire: the
/// unmetered stream's, a head per chunk, the record's frame. A carrier that
/// opens nothing still holds a stream to it.
pub fn max_metered_wire_bytes(c: &E2eStream) -> usize {
    let chunks = usize::try_from(max_chunks(c)).unwrap_or(usize::MAX);
    max_wire_bytes(c)
        .saturating_add(chunks.saturating_mul(FRAME_HEAD))
        .saturating_add(RECORD_FRAME_LEN)
}

/// Reads a metered body as its bytes come, and holds it to its one order.
///
/// SECURITY: the order is what a carrier bills on and what a caller reads a
/// whole stream by. Refused, each by name: a type that is neither frame; a
/// chunk's frame empty or over [`MAX_FRAME_PAYLOAD`], and a record's of
/// another size than [`crate::usage::HEADER_VALUE_LEN`], both at the head,
/// before the payload is read; a record that is not the last chunk but one
/// of a count of chunks that is a power of two, [`MIN_CHUNKS`] at least; a
/// second record; a frame after the chunk that follows the record; and, at
/// [`Demux::end`], a body that ends inside a frame, without its record, or
/// without the chunk after it. Once refused, it stays refused.
#[derive(Debug, Default)]
pub struct Demux {
    buf: Vec<u8>,
    /// Chunk frames read before the record.
    chunks: u64,
    record: bool,
    last: bool,
    broken: bool,
}

impl Demux {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Chunk frames read so far, the one after the record included.
    #[must_use]
    pub fn chunks(&self) -> u64 {
        self.chunks + u64::from(self.last)
    }

    /// Whether the record and the chunk after it are both in, and no byte
    /// more: the body may end here, and nowhere else.
    #[must_use]
    pub fn complete(&self) -> bool {
        !self.broken && self.record && self.last && self.buf.is_empty()
    }

    /// `bytes` as they came off the transport: every frame they complete,
    /// in order.
    pub fn push(&mut self, bytes: &[u8]) -> Result<Vec<Frame>, String> {
        if self.broken {
            return Err(REFUSED.into());
        }
        self.buf.extend_from_slice(bytes);
        let read = self.read();
        self.broken = read.is_err();
        read
    }

    fn read(&mut self) -> Result<Vec<Frame>, String> {
        let mut out = Vec::new();
        let mut at = 0;
        while let Some(head) = self.buf.get(at..at + FRAME_HEAD) {
            let kind = head[0];
            let len = u32::from_be_bytes([head[1], head[2], head[3], head[4]]);
            let len = usize::try_from(len).unwrap_or(usize::MAX);
            self.head(kind, len)?;
            let from = at + FRAME_HEAD;
            let Some(payload) = self.buf.get(from..from + len) else {
                break;
            };
            if kind == FRAME_RECORD {
                let record = std::str::from_utf8(payload)
                    .ok()
                    .filter(|r| r.is_ascii())
                    .ok_or("frame: a record that is not ASCII")?;
                out.push(Frame::Record(record.to_string()));
                self.record = true;
            } else {
                out.push(Frame::Ohttp(payload.to_vec()));
                if self.record {
                    self.last = true;
                } else {
                    self.chunks += 1;
                }
            }
            at = from + len;
        }
        self.buf.drain(..at);
        Ok(out)
    }

    /// A frame's head, judged before its payload is in.
    fn head(&self, kind: u8, len: usize) -> Result<(), String> {
        if self.last {
            return Err("frame: a frame after the final chunk".into());
        }
        match kind {
            FRAME_OHTTP if len == 0 || len > MAX_FRAME_PAYLOAD => Err(chunk_size(len)),
            FRAME_OHTTP => Ok(()),
            FRAME_RECORD if self.record => Err("frame: a second record".into()),
            FRAME_RECORD if len != usage::HEADER_VALUE_LEN => Err(format!(
                "frame: a record of {len} bytes, not {}",
                usage::HEADER_VALUE_LEN
            )),
            FRAME_RECORD => {
                let total = self.chunks + 1;
                if total < MIN_CHUNKS || !total.is_power_of_two() {
                    return Err(format!(
                        "frame: a record after {} chunks: the final one is not at a power of \
                         two, {MIN_CHUNKS} at least",
                        self.chunks
                    ));
                }
                Ok(())
            }
            other => Err(format!("frame: an unknown type {other:#04x}")),
        }
    }

    /// The body ended: whole only with its record and the chunk after it,
    /// and no byte more.
    pub fn end(&self) -> Result<(), String> {
        if self.broken {
            return Err(REFUSED.into());
        }
        if !self.buf.is_empty() {
            return Err("frame: the body ended inside a frame".into());
        }
        if !self.record {
            return Err("frame: the body ended without its usage record".into());
        }
        if !self.last {
            return Err("frame: the body ended without the final chunk after its record".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
