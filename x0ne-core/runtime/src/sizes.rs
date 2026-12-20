//! Checked sizes of the public entry points: every product of sizes,
//! every conversion of a count of values into bytes, every narrowing of a usize into the u32 or i32
//! a kernel or cuBLAS takes, every launch grid and every host buffer a caller sizes goes through
//! these functions, before anything is allocated, cleared, copied, launched or asked of the
//! driver. A size that does not fit is an error that names the size and each of its factors, the
//! caller's parameter among them; nothing wraps, and no host allocation aborts.
//!
//! These are the only functions of the entry points (`ops::Kernels`, their shapes in
//! `ops::shapes`, the launch, read and argument helpers of `ops`, `Gpu::host_words` and
//! `Gpu::host_floats`) that multiply, add or cast sizes: `tests/e0_sizes.rs` reads those sources
//! as syntax trees and refuses a product, a sum or a cast written anywhere else, a launch grid
//! that is not a `Grid`, and a size validated after the device work began.

use crate::error::{Error, Result};

/// A factor of a size: its name, as the caller's parameter or a constant, and its value.
pub(crate) type Factor<'a> = (&'a str, usize);

/// `name = value`, or the value alone for a constant whose name is its value.
fn show(factors: &[Factor], sep: &str) -> String {
    factors
        .iter()
        .map(|&(name, v)| {
            if name == v.to_string() {
                name.to_string()
            } else {
                format!("{name} = {v}")
            }
        })
        .collect::<Vec<_>>()
        .join(sep)
}

fn fold(factors: &[Factor]) -> Option<usize> {
    factors
        .iter()
        .try_fold(1usize, |n, &(_, f)| n.checked_mul(f))
}

/// The product of `factors`, a count of values: refused when it does not fit a usize.
pub(crate) fn product(what: &str, size: &str, factors: &[Factor]) -> Result<usize> {
    fold(factors).ok_or_else(|| {
        Error::Format(format!(
            "{what}: {size}: {} exceeds usize",
            show(factors, " x ")
        ))
    })
}

/// The bytes of the product of `factors` values of `elem` bytes each, as the u64 an arena takes:
/// refused when they exceed `isize::MAX`, the largest buffer the host can hold (the result is
/// read back into one).
pub(crate) fn bytes(what: &str, size: &str, factors: &[Factor], elem: usize) -> Result<u64> {
    fold(factors)
        .and_then(|n| n.checked_mul(elem))
        .filter(|&b| isize::try_from(b).is_ok())
        .and_then(|b| u64::try_from(b).ok())
        .ok_or_else(|| {
            Error::Format(format!(
                "{what}: {size}: {} values of {elem} bytes exceed isize::MAX bytes",
                show(factors, " x ")
            ))
        })
}

/// The sum of `terms`: refused when it does not fit a usize.
pub(crate) fn sum(what: &str, size: &str, terms: &[Factor]) -> Result<usize> {
    terms
        .iter()
        .try_fold(0usize, |n, &(_, t)| n.checked_add(t))
        .ok_or_else(|| {
            Error::Format(format!(
                "{what}: {size}: {} exceeds usize",
                show(terms, " + ")
            ))
        })
}

/// The most blocks a launch grid holds along x: 2^31 - 1, CUDA's limit on every compute
/// capability the kernels are built for.
pub(crate) const GRID_X: usize = 2_147_483_647;

/// The most blocks a launch grid holds along y: 65 535.
pub(crate) const GRID_Y: usize = 65_535;

/// A launch grid inside the device's limits, at least one block along each axis. Its fields are
/// private: `grid` is the only way to build one, so a launch that takes a `Grid` takes a grid that
/// was checked, by a shape or an `*_args` function, before anything was allocated (a grid
/// of 524 288 blocks along y was refused by the driver only after 16 GiB were allocated
/// and cleared).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Grid {
    x: u32,
    y: u32,
}

impl Grid {
    /// The blocks along x and along y, as `Gpu::launch` takes them.
    pub(crate) fn dims(self) -> (u32, u32) {
        (self.x, self.y)
    }
}

/// The grid of `x` by `y` blocks, each the product of its factors: refused, every factor named,
/// when an axis holds no block or more than the device's limit (`GRID_X`, `GRID_Y`).
pub(crate) fn grid(what: &str, x: &[Factor], y: &[Factor]) -> Result<Grid> {
    let axis = |name: &str, f: &[Factor], most: usize| -> Result<u32> {
        match fold(f) {
            Some(n) if (1..=most).contains(&n) => to_u32(name, n),
            _ => Err(Error::Format(format!(
                "{what}: grid {name}: {} is not 1 to {most} blocks",
                show(f, " x ")
            ))),
        }
    };
    Ok(Grid {
        x: axis("x", x, GRID_X)?,
        y: axis("y", y, GRID_Y)?,
    })
}

/// An empty host vector with room for `n` values of `T`, for a buffer whose size a caller gives:
/// refused, named, when their bytes exceed `isize::MAX` or the host cannot reserve them (an
/// error, where `vec!` or `collect` would panic on the capacity or abort on the allocation).
pub(crate) fn host_vec<T>(what: &str, size: &str, n: usize) -> Result<Vec<T>> {
    let elem = std::mem::size_of::<T>();
    bytes(what, size, &[(size, n)], elem)?;
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|e| {
        Error::Format(format!(
            "{what}: {size}: {n} values of {elem} bytes not reserved on the host: {e}"
        ))
    })?;
    Ok(v)
}

/// `len` bytes from byte `at` lie inside a region of `total` bytes: refused when they end past it
/// or past u64. The text is the arena's for a read or a write outside its slice.
pub(crate) fn within(at: u64, len: u64, total: u64) -> Result<()> {
    match at.checked_add(len) {
        Some(end) if end <= total => Ok(()),
        _ => Err(Error::Arena(format!(
            "{len} bytes at {at} exceed a {total}-byte slice"
        ))),
    }
}

/// A count of values and its bytes, from the same checked product.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Buf {
    /// The values.
    pub n: usize,
    /// Their bytes, as the u64 an arena takes.
    pub bytes: u64,
    /// Their bytes, as the usize of a host buffer.
    pub len: usize,
}

/// `product` of `factors` values of `elem` bytes each, and its `bytes`.
pub(crate) fn buf(what: &str, size: &str, factors: &[Factor], elem: usize) -> Result<Buf> {
    let n = product(what, size, factors)?;
    let bytes = bytes(what, size, factors, elem)?;
    let len = usize::try_from(bytes)
        .map_err(|_| Error::Format(format!("{what}: {size}: {bytes} bytes exceed usize")))?;
    Ok(Buf { n, bytes, len })
}

/// `v` as the u32 a kernel takes: refused, named, when it does not fit. The text is the one the
/// entry points gave before these checks (`ops::u32_of`), which tests print.
pub(crate) fn to_u32(name: &str, v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Format(format!("{name} {v} exceeds u32")))
}

/// The product of `factors` as the u32 a kernel takes: refused, every factor named, when the
/// product does not fit a u32 (or a usize).
pub(crate) fn product_u32(what: &str, size: &str, factors: &[Factor]) -> Result<u32> {
    fold(factors)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| {
            Error::Format(format!(
                "{what}: {size}: {} exceeds u32",
                show(factors, " x ")
            ))
        })
}

/// `v` as the i32 cuBLAS takes: refused, named, when it does not fit.
pub(crate) fn to_i32(what: &str, name: &str, v: usize) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::Format(format!("{what}: {name} {v} exceeds i32")))
}

/// A u32 the device wrote or a caller gave, as a usize: lossless (the build fails on a target
/// whose usize is narrower than a u32).
pub(crate) fn widen(v: u32) -> usize {
    const _: () = assert!(usize::BITS >= u32::BITS);
    v as usize
}

/// `count` regions of `step` bytes from byte `base`: the byte where region `i` starts, by
/// checked arithmetic (the regions were sized, and their product checked, before the arena was
/// planned, so a refusal here is an index past them).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Strided {
    base: u64,
    step: u64,
    count: usize,
}

impl Strided {
    /// Regions of `step` bytes from byte `base`; their end, `base + count * step`, must fit a u64.
    pub(crate) fn new(what: &str, base: u64, step: u64, count: usize) -> Result<Self> {
        u64::try_from(count)
            .ok()
            .and_then(|n| n.checked_mul(step))
            .and_then(|n| n.checked_add(base))
            .ok_or_else(|| {
                Error::Format(format!(
                    "{what}: {count} regions of {step} bytes from {base} exceed u64"
                ))
            })?;
        Ok(Strided { base, step, count })
    }

    /// The byte where region `i` starts; refused past the last region.
    pub(crate) fn at(&self, i: usize) -> Result<u64> {
        if i >= self.count {
            return Err(Error::Arena(format!(
                "region {i} of {} regions",
                self.count
            )));
        }
        // i < count and base + count * step fits a u64 (checked in `new`).
        Ok(self.base + i as u64 * self.step)
    }

    /// `origin` plus the byte where region `i` starts: region `i` of a set of regions inside
    /// another region at `origin`; refused past the last region or past u64.
    pub(crate) fn at_from(&self, origin: u64, i: usize) -> Result<u64> {
        self.at(i)?
            .checked_add(origin)
            .ok_or_else(|| Error::Arena(format!("region {i} from byte {origin} exceeds u64")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_product_past_usize_is_refused_and_named() {
        assert_eq!(product("w", "n", &[("a", 3), ("4", 4)]).unwrap(), 12);
        assert_eq!(product("w", "n", &[]).unwrap(), 1);
        let e = product("w", "cache", &[("layers", 1 << 62), ("8", 8)])
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("w: cache: layers = 4611686018427387904 x 8 exceeds usize"),
            "{e}"
        );
    }

    #[test]
    fn bytes_past_isize_are_refused_and_named() {
        assert_eq!(bytes("w", "x", &[("n", 3)], 2).unwrap(), 6);
        let edge = isize::MAX as usize;
        assert_eq!(bytes("w", "x", &[("n", edge)], 1).unwrap(), edge as u64);
        for (n, elem) in [
            (edge / 2 + 1, 2),
            (1 << 63, 2),
            (usize::MAX, 1),
            (1 << 62, 4),
        ] {
            let e = bytes("w", "out", &[("rows", n)], elem)
                .unwrap_err()
                .to_string();
            assert!(
                e.contains(&format!("w: out: rows = {n} values of {elem} bytes")),
                "{e}"
            );
        }
        // The audit's case: 2^63 bf16 are 2^64 bytes, 0 modulo 2^64.
        let e = bytes("w", "cache", &[("layers", 1 << 54), ("kv", 1 << 9)], 2)
            .unwrap_err()
            .to_string();
        assert!(e.contains("layers = 18014398509481984"), "{e}");
    }

    #[test]
    fn a_narrowing_past_its_type_is_refused_and_named() {
        assert_eq!(to_u32("n", u32::MAX as usize).unwrap(), u32::MAX);
        let e = to_u32("slot_stride", 1 << 32).unwrap_err().to_string();
        assert_eq!(e, "format: slot_stride 4294967296 exceeds u32");
        assert_eq!(to_i32("w", "n", i32::MAX as usize).unwrap(), i32::MAX);
        let e = to_i32("w", "rows", 1 << 31).unwrap_err().to_string();
        assert!(e.contains("w: rows 2147483648 exceeds i32"), "{e}");
        assert_eq!(
            product_u32("w", "g", &[("a", 1 << 16), ("b", 1 << 15)]).unwrap(),
            1 << 31
        );
        for f in [
            [("a", 1 << 16), ("b", 1 << 16)],
            [("a", 1 << 40), ("b", 1 << 40)],
        ] {
            let e = product_u32("w", "grid", &f).unwrap_err().to_string();
            assert!(
                e.contains("w: grid: a = ") && e.contains("exceeds u32"),
                "{e}"
            );
        }
    }

    #[test]
    fn a_sum_past_usize_is_refused_and_named() {
        assert_eq!(sum("w", "s", &[("a", 1), ("b", 2)]).unwrap(), 3);
        let e = sum("w", "rows", &[("rows", usize::MAX), ("64", 64)])
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("w: rows: rows = 18446744073709551615 + 64 exceeds usize"),
            "{e}"
        );
    }

    #[test]
    fn strided_regions_stay_inside_their_checked_end() {
        let s = Strided::new("w", 16, 1 << 20, 4).unwrap();
        assert_eq!(s.at(0).unwrap(), 16);
        assert_eq!(s.at(3).unwrap(), 16 + 3 * (1 << 20));
        assert!(s.at(4).is_err());
        assert!(Strided::new("w", 0, 1 << 40, 1 << 24).is_err());
        assert!(Strided::new("w", u64::MAX, 1, 1).is_err());
        assert!(Strided::new("w", 0, u64::MAX, 1).is_ok());
        assert_eq!(s.at_from(100, 1).unwrap(), 100 + 16 + (1 << 20));
        assert!(Strided::new("w", 0, 1, 2)
            .unwrap()
            .at_from(u64::MAX, 1)
            .is_err());
    }

    #[test]
    fn a_grid_past_the_devices_limits_is_refused_and_named() {
        let g = grid("w", &[("q_heads", 3)], &[("chunk / 64", GRID_Y)]).unwrap();
        assert_eq!(g.dims(), (3, 65_535));
        let g = grid("w", &[("merge", GRID_X)], &[("1", 1)]).unwrap();
        assert_eq!(g.dims(), (2_147_483_647, 1));
        for (x, y, name) in [
            (
                vec![("q_heads", 1)],
                vec![("chunk / 64", GRID_Y + 1)],
                "grid y: chunk / 64 = 65536 is not 1 to 65535",
            ),
            (vec![("q_heads", 1)], vec![("P", 0)], "grid y: P = 0 is not"),
            (vec![("rows", 0)], vec![("1", 1)], "grid x: rows = 0 is not"),
            (
                vec![("slots", 1 << 16), ("q_heads", 1 << 15)],
                vec![("1", 1)],
                "grid x: slots = 65536 x q_heads = 32768 is not 1 to 2147483647",
            ),
            (
                vec![("a", 1 << 40), ("b", 1 << 40)],
                vec![("1", 1)],
                "grid x: a = 1099511627776 x b = 1099511627776",
            ),
        ] {
            let e = grid("w", &x, &y).unwrap_err().to_string();
            assert!(e.contains(&format!("w: {name}")), "{e}");
        }
    }

    #[test]
    fn a_host_buffer_past_its_bytes_or_the_host_is_refused() {
        let v = host_vec::<u32>("w", "n", 5).unwrap();
        assert!(v.is_empty() && v.capacity() >= 5);
        let e = host_vec::<u64>("w", "chunks", 1 << 61)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("w: chunks: chunks = 2305843009213693952 values of 8 bytes"),
            "{e}"
        );
        // Within isize::MAX but more than any host holds: an error, not an abort.
        let e = host_vec::<u8>("w", "n", 1 << 62).unwrap_err().to_string();
        assert!(e.contains("not reserved on the host"), "{e}");
        assert!(within(0, 16, 16).is_ok());
        assert!(within(1, 16, 16).is_err());
        assert!(within(u64::MAX, 1, u64::MAX).is_err());
    }

    #[test]
    fn a_buffer_has_its_values_and_bytes_from_one_product() {
        let b = buf("w", "q", &[("rows", 3), ("q_dim", 128)], 2).unwrap();
        assert_eq!((b.n, b.bytes, b.len), (384, 768, 768));
        assert!(buf("w", "q", &[("rows", 1 << 62)], 4).is_err());
        assert!(buf("w", "q", &[("rows", 1 << 62), ("q_dim", 8)], 1).is_err());
    }
}
