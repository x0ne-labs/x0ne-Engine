use super::*;
use crate::sealed_stream::max_wire_bytes;
use ed25519_dalek::Signer as _;

// A record as the TD signs it: `tokens` of each count, the zero record
// when none.
fn record(tokens: u32) -> String {
    let key = ed25519_dalek::SigningKey::from_bytes(&[7; 32]);
    let pk = key.verifying_key().to_bytes();
    let r = if tokens == 0 {
        usage::UsageRecord::zero([0xab; 32], pk, [0x11; 32])
    } else {
        usage::UsageRecord {
            prompt_tokens: tokens,
            completion_tokens: tokens,
            model_digest: [0xab; 32],
            session_pubkey: pk,
            reference: [0x11; 32],
            receipt_sha256: [0x22; 32],
        }
    };
    let body = r.body();
    usage::header_value(&body, &key.sign(&usage::message(&body)).to_bytes())
}

/// A stream of `n` chunks as a chunked OHTTP writer seals it under fixed
/// keys: chunks of 256 bytes, a final one of 16384.
fn chunks(n: usize) -> Vec<Vec<u8>> {
    let g = crate::e2e::Gateway::from_seed(&[7; 32]);
    let config = ohttp::KeyConfig::parse(&g.key_config()).unwrap();
    let body = br#"{"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let inner = crate::e2e::chat_request(body, 1_800_000_000).unwrap();
    let (request, _) =
        ohttp::encapsulate_chunked_request(&config, &[&inner[..]], &[1; 32]).unwrap();
    let (_, responder) = g.open_stream(&request).unwrap();
    let mut w = responder.writer(&[3; 16]).unwrap();
    let mut out: Vec<Vec<u8>> = (1..n)
        .map(|i| w.chunk(&[u8::try_from(i % 251).unwrap(); 256]).unwrap())
        .collect();
    out.push(w.last(&[0x5a; 16_384]).unwrap());
    out
}

fn framed(chunks: &[Vec<u8>]) -> Vec<u8> {
    chunks
        .iter()
        .flat_map(|c| ohttp_frame(c).unwrap())
        .collect()
}

/// The metered body of `chunks` with `record`, as the TD writes it.
fn metered(chunks: &[Vec<u8>], record: &str) -> Vec<u8> {
    let (last, rest) = chunks.split_last().unwrap();
    let mut out = framed(rest);
    out.extend(record_frame(record).unwrap());
    out.extend(ohttp_frame(last).unwrap());
    out
}

fn read(body: &[u8]) -> Result<Vec<Frame>, String> {
    let mut d = Demux::new();
    let frames = d.push(body)?;
    d.end()?;
    Ok(frames)
}

// The refusal of `body`, read whole then ended; and, once refused, the
// reader stays refused whatever comes.
fn refusal(body: &[u8]) -> String {
    let mut d = Demux::new();
    let pushed = d.push(body);
    let refused = pushed.and_then(|_| d.end()).unwrap_err();
    if !refused.contains("ended") {
        assert_eq!(
            d.push(&[]).unwrap_err(),
            "frame: the stream was refused already"
        );
        assert_eq!(
            d.end().unwrap_err(),
            "frame: the stream was refused already"
        );
    }
    assert!(!d.complete());
    refused
}

fn head(kind: u8, len: u32) -> Vec<u8> {
    let mut h = vec![kind];
    h.extend_from_slice(&len.to_be_bytes());
    h
}

/// The sizes are the wire's, pinned here and not derived: a carrier written
/// against other numbers reads another format.
#[test]
fn the_frames_sizes_are_the_ones_the_wire_was_agreed_on() {
    assert_eq!(MEDIA_TYPE_METERED, "application/vnd.x0ne.sealed-stream.v1");
    assert_eq!((FRAME_OHTTP, FRAME_RECORD, FRAME_HEAD), (0, 1, 5));
    assert_eq!(MAX_FRAME_PAYLOAD, 16_420);
    assert_eq!(usage::HEADER_VALUE_LEN, 268);
    assert_eq!(RECORD_FRAME_LEN, 273);
}

/// SECURITY: the framing adds nothing to what is sealed and takes nothing
/// from it. The payloads of the chunk frames, joined, are byte for byte the
/// body an unmetered stream has today, and a metered body is that body, five
/// bytes a chunk and the record's 273. A failure is a caller's OHTTP reader
/// given other bytes than the TD sealed.
#[test]
fn ohttp_frames_concatenate_to_the_chunked_body_of_today() {
    let today = chunks(16);
    let body = metered(&today, &record(4));
    let plain: Vec<u8> = today.concat();
    assert_eq!(plain.len(), 20_527, "the shortest stream of today");
    assert_eq!(body.len(), 20_527 + 16 * 5 + 273);
    let frames = read(&body).unwrap();
    assert_eq!(frames.len(), 17);
    assert_eq!(frames[15], Frame::Record(record(4)));
    let joined: Vec<u8> = frames
        .iter()
        .filter_map(|f| match f {
            Frame::Ohttp(b) => Some(b.clone()),
            Frame::Record(_) => None,
        })
        .flatten()
        .collect();
    assert_eq!(joined, plain);
}

/// SECURITY: the record's frame has one size whatever it bills, so its size
/// tells a carrier's link nothing of the outcome. A failure is a refused or
/// failed stream told from a served one by a length.
#[test]
fn the_record_frame_is_273_bytes_zero_or_not() {
    let (zero, billed) = (record(0), record(u32::MAX));
    assert_ne!(zero, billed);
    assert_eq!(record_frame(&zero).unwrap().len(), 273);
    assert_eq!(record_frame(&billed).unwrap().len(), 273);
    assert_eq!(record_frame(&zero).unwrap()[..5], [1, 0, 0, 1, 12]);
    assert!(record_frame(&zero[..267]).is_err());
    assert!(record_frame(&format!("{zero}=")).is_err());
    assert!(ohttp_frame(&[]).is_err());
    assert!(ohttp_frame(&vec![0; 16_421]).is_err());
    assert_eq!(ohttp_frame(&[9, 8]).unwrap(), [0, 0, 0, 0, 2, 9, 8]);
}

/// The reader gives the same frames however the transport cuts the body:
/// whole, byte by byte, or in two pieces. A failure is a stream read or
/// refused by where a TCP segment ended.
#[test]
fn demux_reads_frames_split_at_every_byte() {
    let body = metered(&chunks(16), &record(4));
    let whole = read(&body).unwrap();
    let mut d = Demux::new();
    let mut by_byte = Vec::new();
    for b in &body {
        assert!(!d.complete());
        by_byte.extend(d.push(std::slice::from_ref(b)).unwrap());
    }
    assert!(d.complete());
    d.end().unwrap();
    assert_eq!(d.chunks(), 16);
    assert_eq!(by_byte, whole);
    for cut in (0..body.len()).step_by(97) {
        let mut d = Demux::new();
        let mut two = d.push(&body[..cut]).unwrap();
        two.extend(d.push(&body[cut..]).unwrap());
        d.end().unwrap();
        assert_eq!(two, whole, "cut at {cut}");
    }
}

/// SECURITY: a body cut before its record, right after it, or inside any
/// frame is never whole: a carrier bills nothing on it and a caller shows
/// nothing as complete. A failure is a truncated stream billed, or read as
/// the TD's whole answer.
#[test]
fn demux_refuses_a_body_that_ends_anywhere_but_after_its_final_chunk() {
    let today = chunks(16);
    let body = metered(&today, &record(4));
    // Where a frame ends before the record: 295, then every 279 bytes.
    let mut edges = vec![0usize];
    for c in &today[..15] {
        edges.push(edges[edges.len() - 1] + 5 + c.len());
    }
    assert_eq!(edges[1..3], [295, 574]);
    let before_record = edges[15];
    assert_eq!(before_record, 4201);
    let cuts = (0..before_record + 300).chain((before_record + 300..body.len()).step_by(211));
    for cut in cuts.chain([body.len() - 1]) {
        let mut d = Demux::new();
        d.push(&body[..cut]).unwrap();
        let want = if edges.contains(&cut) {
            "frame: the body ended without its usage record"
        } else if cut == before_record + 273 {
            "frame: the body ended without the final chunk after its record"
        } else {
            "frame: the body ended inside a frame"
        };
        assert_eq!(d.end().unwrap_err(), want, "cut at {cut}");
        assert!(!d.complete());
    }
}

/// SECURITY: every frame out of the one order is refused by name, and a
/// length is judged at the head, before its payload is held: an unknown
/// type, an empty or oversized chunk, a record of another size, a second
/// record, a frame after the final chunk, a record that is not ASCII. A
/// failure is a carrier that bills on, or a caller that reads, a body the TD
/// never wrote.
#[test]
fn demux_refuses_every_frame_out_of_its_order() {
    let today = chunks(16);
    let r = record(4);
    let lead = framed(&today[..15]);
    let with = |tail: Vec<u8>| [lead.clone(), tail].concat();
    assert_eq!(refusal(&head(2, 1)), "frame: an unknown type 0x02");
    assert_eq!(refusal(&head(0xff, 0)), "frame: an unknown type 0xff");
    assert_eq!(
        refusal(&head(0, 0)),
        "frame: a chunk of 0 bytes, not 1 to 16420"
    );
    // At the head: not one byte of the 16421 has come.
    assert_eq!(
        refusal(&head(0, 16_421)),
        "frame: a chunk of 16421 bytes, not 1 to 16420"
    );
    assert_eq!(
        refusal(&head(0, u32::MAX)),
        "frame: a chunk of 4294967295 bytes, not 1 to 16420"
    );
    for len in [0, 267, 269, 16_384] {
        assert_eq!(
            refusal(&with(head(1, len))),
            format!("frame: a record of {len} bytes, not 268")
        );
    }
    let two = with([record_frame(&r).unwrap(), head(1, 268)].concat());
    assert_eq!(refusal(&two), "frame: a second record");
    let after = [metered(&today, &r), head(0, 1)].concat();
    assert_eq!(refusal(&after), "frame: a frame after the final chunk");
    let again = [metered(&today, &r), head(1, 268)].concat();
    assert_eq!(refusal(&again), "frame: a frame after the final chunk");
    let mut bent = record_frame(&r).unwrap();
    bent[10] = 0xff;
    assert_eq!(refusal(&with(bent)), "frame: a record that is not ASCII");
}

/// SECURITY: the record sits before the final chunk of a stream of 16, 32,
/// 64… chunks, as the TD ends every stream: at any other count the body is
/// not one the TD wrote. A failure is a record taken at a place a stream
/// never ends at, a short body billed as a whole one.
#[test]
fn demux_refuses_a_record_off_the_counts_a_stream_ends_at() {
    let today = chunks(64);
    let r = record_frame(&record(4)).unwrap();
    for before in [0usize, 1, 14, 16, 30, 32, 62] {
        let body = [framed(&today[..before]), r.clone()].concat();
        assert_eq!(
            refusal(&body),
            format!(
                "frame: a record after {before} chunks: the final one is not at a power of two, \
                 16 at least"
            )
        );
    }
    for n in [16usize, 32, 64] {
        let mut body = framed(&today[..n - 1]);
        body.extend(&r);
        body.extend(ohttp_frame(&today[63]).unwrap());
        let mut d = Demux::new();
        d.push(&body).unwrap();
        d.end().unwrap();
        assert!(d.complete());
        assert_eq!(d.chunks(), u64::try_from(n).unwrap());
    }
}

/// The bound a carrier holds a metered stream to covers the longest one:
/// 8192 chunks at 256 bytes every 100 ms, a head each, the record. A failure
/// is a full stream cut by its carrier, or a bound that lets an endless body
/// through.
#[test]
fn max_metered_wire_bytes_bounds_a_full_stream() {
    let c = E2eStream::DEFAULT;
    assert_eq!((c.chunk_bytes, c.tick_ms), (256, 100));
    assert_eq!(max_wire_bytes(&c), 2_260_751);
    assert_eq!(max_metered_wire_bytes(&c), 2_260_751 + 8192 * 5 + 273);
    // A stream of 16 chunks, measured: within the bound, to the byte.
    let short = metered(&chunks(16), &record(4)).len();
    assert_eq!(short, 20_880);
    assert!(short <= max_metered_wire_bytes(&c));
}
