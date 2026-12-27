// SPDX-License-Identifier: Apache-2.0
//! A transparency log read whole, a part at a time. Of the entries it read, a reader keeps the
//! roots of the perfect subtrees they fill (`Range`, at most 64 hashes). Given every entry added
//! since, it computes the root of the log it is shown. The root a checkpoint signs then says
//! three things at once: nothing read before changed, nothing was left out, and the last entry
//! of a kind that was read is the last one there is.
//!
//! Entries are read from tlog-tiles entry bundles (c2sp.org/tlog-tiles): up to 256 entries, each
//! after its length in two bytes, big-endian. No policy, no file and no network here.

use crate::tlog::{self, Hash};

/// The longest entry a log takes (`tlog_ops::Log::append`) and a reader reads.
pub const MAX_ENTRY_BYTES: usize = 1024;
/// The longest entry bundle: a full one, every entry at its longest.
pub const MAX_BUNDLE_BYTES: usize = tlog::TILE_WIDTH as usize * (2 + MAX_ENTRY_BYTES);

/// The entries of a log read so far: how many, and the root of each perfect subtree they fill,
/// the largest first, one for each bit set in their number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Range {
    size: u64,
    roots: Vec<Hash>,
}

impl Range {
    /// Nothing read.
    pub fn empty() -> Self {
        Range {
            size: 0,
            roots: Vec::new(),
        }
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    /// The RFC 6962 root of the log that holds the entries read and no other.
    pub fn root(&self) -> Hash {
        let mut smallest_first = self.roots.iter().rev();
        match smallest_first.next() {
            None => tlog::empty_root(),
            Some(last) => smallest_first.fold(*last, |right, left| tlog::node_hash(left, &right)),
        }
    }

    /// One entry more, the next of the log.
    pub fn append(&mut self, entry: &[u8]) -> Result<(), String> {
        let size = self.size.checked_add(1).ok_or("the log is full")?;
        // The subtrees the entry completes: one for each bit set at the end of the size.
        let kept = self.roots.len() - self.size.trailing_ones() as usize;
        let filled = self.roots.drain(kept..).rev();
        let root = filled.fold(tlog::leaf_hash(entry), |right, left| {
            tlog::node_hash(&left, &right)
        });
        self.roots.push(root);
        self.size = size;
        Ok(())
    }

    /// The range as a reader keeps it: its size, then a root a line, in base64.
    pub fn to_text(&self) -> String {
        let mut out = format!("{}\n", self.size);
        for root in &self.roots {
            out.push_str(&tlog::b64(root));
            out.push('\n');
        }
        out
    }

    /// What [`Self::to_text`] wrote, to the byte. Anything else is refused.
    pub fn from_text(text: &str) -> Result<Self, String> {
        let lines = text.strip_suffix('\n').ok_or("no line end at its end")?;
        let mut lines = lines.split('\n');
        let size = tlog::decimal(lines.next().unwrap_or_default())?;
        // One more than its size has is enough to refuse it.
        let count = size.count_ones() as usize;
        let roots = lines.take(count + 1).map(tlog::hash_of);
        let roots = roots.collect::<Result<Vec<Hash>, String>>()?;
        if roots.len() != count {
            return Err(format!("a range of {size} entries has {count} roots"));
        }
        Ok(Range { size, roots })
    }
}

/// The path of an entry bundle under its log, as tlog-tiles names it: `tile/entries/<N>`, and
/// `.p/<W>` when it holds `width` entries, fewer than a full one.
pub fn bundle_path(index: u64, width: u64) -> String {
    let base = format!("tile/entries/{}", tlog::tile_index_path(index));
    if width == tlog::TILE_WIDTH {
        base
    } else {
        format!("{base}.p/{width}")
    }
}

/// The bundles that hold the entries from `from` to the end of a log of `size`: each one's index
/// and the entries it holds there. The first is read whole, from an entry at `from` or before.
/// The size is the log's word: a reader bounds how many it takes.
pub fn bundles(from: u64, size: u64) -> impl Iterator<Item = (u64, u64)> {
    let end = size.div_ceil(tlog::TILE_WIDTH);
    let first = if from < size {
        from / tlog::TILE_WIDTH
    } else {
        end
    };
    (first..end).map(move |index| {
        (
            index,
            (size - index * tlog::TILE_WIDTH).min(tlog::TILE_WIDTH),
        )
    })
}

/// The entries of one bundle, exactly `width` of them.
pub fn entries_of(bundle: &[u8], width: u64) -> Result<Vec<&[u8]>, String> {
    if width > tlog::TILE_WIDTH {
        return Err(format!("a bundle of {width} entries"));
    }
    let mut rest = bundle;
    let mut entries = Vec::with_capacity(width as usize);
    for n in 0..width {
        let cut = || format!("the bundle ends within entry {n} of {width}");
        let (len, tail) = rest.split_first_chunk::<2>().ok_or_else(cut)?;
        let len = usize::from(u16::from_be_bytes(*len));
        if len > MAX_ENTRY_BYTES {
            return Err(format!(
                "entry {n} has {len} bytes, more than {MAX_ENTRY_BYTES}"
            ));
        }
        let (entry, tail) = tail.split_at_checked(len).ok_or_else(cut)?;
        entries.push(entry);
        rest = tail;
    }
    if !rest.is_empty() {
        return Err(format!(
            "{} bytes after the bundle's {width} entries",
            rest.len()
        ));
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Entries of different lengths, an empty one among them.
    fn entries(n: usize) -> Vec<Vec<u8>> {
        (0..n).map(|i| vec![i as u8; (i * 7) % 90]).collect()
    }

    fn root_of(entries: &[Vec<u8>]) -> Hash {
        let leaves: Vec<Hash> = entries.iter().map(|e| tlog::leaf_hash(e)).collect();
        tlog::mth_of(&leaves)
    }

    fn range_of(entries: &[Vec<u8>]) -> Range {
        let mut r = Range::empty();
        for e in entries {
            r.append(e).unwrap();
        }
        r
    }

    fn bundle_of(entries: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Vec::new();
        for e in entries {
            out.extend((e.len() as u16).to_be_bytes());
            out.extend(e);
        }
        out
    }

    /// Kept at every size up to 130 and read on to every larger one, the range gives the root
    /// the whole tree has, as `tlog::mth_of` computes it from the leaves.
    #[test]
    fn a_range_kept_at_any_size_and_read_on_gives_the_root_of_the_whole_log() {
        let all = entries(130);
        for k in 0..=all.len() {
            let kept = range_of(&all[..k]).to_text();
            let mut r = Range::from_text(&kept).unwrap();
            assert_eq!((r.size(), r.root()), (k as u64, root_of(&all[..k])), "{k}");
            for n in k..all.len() {
                r.append(&all[n]).unwrap();
                let whole = &all[..=n];
                assert_eq!((r.size(), r.root()), (n as u64 + 1, root_of(whole)));
                assert_eq!(r, range_of(whole), "{k} to {n}");
            }
        }
    }

    /// Any entry added since that is changed, left out, doubled or in another place gives
    /// another root, and so does any root kept that is not the log's.
    #[test]
    fn an_entry_changed_left_out_or_moved_gives_another_root() {
        let all = entries(40);
        let root = root_of(&all);
        for k in [0, 1, 7, 8, 31, 32, 33] {
            let kept = range_of(&all[..k]);
            let then = |new: &[Vec<u8>]| {
                let mut r = kept.clone();
                for e in new {
                    r.append(e).unwrap();
                }
                r.root()
            };
            assert_eq!(then(&all[k..]), root);
            for i in k..all.len() {
                let mut new = all[k..].to_vec();
                new[i - k].push(0);
                assert_ne!(then(&new), root, "{i} changed");
                new = all[k..].to_vec();
                new.remove(i - k);
                assert_ne!(then(&new), root, "{i} left out");
                new = all[k..].to_vec();
                new.insert(i - k, all[i].clone());
                assert_ne!(then(&new), root, "{i} doubled");
                if i + 1 < all.len() {
                    new = all[k..].to_vec();
                    new.swap(i - k, i - k + 1);
                    assert_ne!(then(&new), root, "{i} moved");
                }
            }
            for at in 0..kept.roots.len() {
                let mut other = kept.clone();
                other.roots[at][0] ^= 1;
                for e in &all[k..] {
                    other.append(e).unwrap();
                }
                assert_ne!(other.root(), root, "root {at} at {k}");
            }
        }
    }

    /// The text of a range is the only one that reads as it: a root more or less than its size
    /// has, another way to write the size or a root, a byte before, after or within.
    #[test]
    fn a_text_that_is_not_a_range_to_the_byte_is_refused() {
        let text = range_of(&entries(6)).to_text();
        assert_eq!(text.lines().count(), 3);
        assert!(text.starts_with("6\n") && text.ends_with('\n'));
        assert_eq!(Range::empty().to_text(), "0\n");
        let line = text.lines().nth(1).unwrap();
        let others = [
            String::new(),
            "0".into(),
            "0\n\n".into(),
            "1\n".into(),
            format!("0\n{line}\n"),
            format!("{text}{line}\n"),
            format!("{text}\n"),
            format!(" {text}"),
            text.replacen('6', "7", 1),
            text.replacen('6', "06", 1),
            text.replacen('6', "+6", 1),
            text.replace('\n', "\r\n"),
            text.trim_end().into(),
            text.replacen(line, &line[..40], 1),
            text.replacen(line, "", 1),
            "18446744073709551616\n".into(),
        ];
        for other in others {
            assert!(Range::from_text(&other).is_err(), "{other:?}");
        }
    }

    /// A log of 2^64 - 1 entries takes no other: refused, the range as it was.
    #[test]
    fn a_full_log_takes_no_entry() {
        let line = range_of(&entries(1))
            .to_text()
            .lines()
            .nth(1)
            .unwrap()
            .to_string();
        let full = format!("{}\n{}", u64::MAX, format!("{line}\n").repeat(64));
        let mut r = Range::from_text(&full).unwrap();
        assert!(r.append(b"e").is_err());
        assert_eq!(r.to_text(), full);
    }

    /// The bundles from a size to a larger one: those that hold an entry added since, the first
    /// from its first entry (a bundle is read whole), the last at the width the log has.
    #[test]
    fn the_bundles_read_are_those_that_hold_a_new_entry() {
        let of = |from, size| {
            let named = |(index, width)| (bundle_path(index, width), width);
            bundles(from, size).map(named).collect::<Vec<_>>()
        };
        let b = |path: &str, width| (path.to_string(), width);
        for (from, size) in [
            (0, 0),
            (5, 5),
            (6, 5),
            (256, 256),
            (300, 256),
            (u64::MAX, 5),
        ] {
            assert_eq!(of(from, size), [], "{from} to {size}");
        }
        assert_eq!(of(0, 5), [b("tile/entries/000.p/5", 5)]);
        assert_eq!(of(3, 5), [b("tile/entries/000.p/5", 5)]);
        assert_eq!(of(3, 256), [b("tile/entries/000", 256)]);
        assert_eq!(
            of(255, 600),
            [
                b("tile/entries/000", 256),
                b("tile/entries/001", 256),
                b("tile/entries/002.p/88", 88)
            ]
        );
        assert_eq!(of(256_000, 256_001), [b("tile/entries/x001/000.p/1", 1)]);
        // The largest size a checkpoint can name: the last bundle, and no overflow.
        assert_eq!(
            bundles(u64::MAX - 1, u64::MAX).collect::<Vec<_>>(),
            [(u64::MAX / 256, 255)]
        );
        assert_eq!(bundles(u64::MAX, u64::MAX).count(), 0);
        assert!(bundles(0, u64::MAX)
            .take(3)
            .eq([(0, 256), (1, 256), (2, 256)]));
    }

    /// A bundle reads as its entries when it holds as many as its width, each within its bound,
    /// and nothing after; cut anywhere, it does not read.
    #[test]
    fn a_bundle_holds_its_width_of_entries_and_nothing_more() {
        let all = entries(20);
        let bytes = bundle_of(&all);
        let read = entries_of(&bytes, 20).unwrap();
        assert!(read.iter().zip(&all).all(|(a, b)| *a == &b[..]) && read.len() == 20);
        for cut in 0..bytes.len() {
            assert!(entries_of(&bytes[..cut], 20).is_err(), "cut at {cut}");
        }
        for width in [0, 1, 19, 21, 257] {
            assert!(entries_of(&bytes, width).is_err(), "{width}");
        }
        assert_eq!(entries_of(&[], 0), Ok(vec![]));
        let long = |n| bundle_of(&[vec![1; n]]);
        assert!(entries_of(&long(MAX_ENTRY_BYTES), 1).is_ok());
        assert!(entries_of(&long(MAX_ENTRY_BYTES + 1), 1).is_err());
        let full = bundle_of(&vec![vec![2; MAX_ENTRY_BYTES]; 256]);
        assert_eq!(full.len(), MAX_BUNDLE_BYTES);
        assert_eq!(entries_of(&full, 256).map(|e| e.len()), Ok(256));
        // As many empty entries as it says, and more than a bundle holds.
        assert!(entries_of(&[0; 2 * 257], 257).is_err());
    }
}
