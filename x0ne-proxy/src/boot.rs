//! The bound both ends put on the boot of a node, in one place: the gateway's timeout for a node
//! it starts, and the wait of a client that follows the start (x0ne-run).
//!
//! It is Engine's (`x0ne-engine-cloud`, `model_boot_allowance`, read on 2026-12-06): 12
//! minutes, and the model's catalogue bytes taken in at 40 MB a second, a rate Engine assumes
//! and has not measured on a TD. So it is a timeout and nothing else: no boot time, no promise,
//! and no route, page or message gives it or a figure made from it.

/// Engine's `BOOT_TIMEOUT` without a model.
pub const BOOT_BASE_SECS: u64 = 720;
/// Engine's `MODEL_INTAKE_BYTES_PER_SEC`: assumed, not measured on a TD.
pub const MODEL_INTAKE_BYTES_PER_SEC: u64 = 40_000_000;

/// The files of the catalogue's models, in bytes (Engine on 2026-12-06, `x0ne-infer`
/// `catalog/models.toml`): what a client knows of a model's size before any answer.
pub const CATALOGUE_BYTES: [(&str, u64); 5] = [
    ("qwen3:0.6b", 1_514_735_051),
    ("qwen3:1.7b", 4_074_975_920),
    ("qwen3:8b", 16_392_984_379),
    ("qwen3:14b", 29_548_136_879),
    ("qwen3:32b", 65_535_821_615),
];

/// The longest a node serving a model of `model_bytes` is waited for, in seconds.
pub fn model_boot_secs(model_bytes: u64) -> u64 {
    BOOT_BASE_SECS + model_bytes.div_ceil(MODEL_INTAKE_BYTES_PER_SEC)
}

/// The bytes of a catalogue model's files; `None` for a model this build does not know.
pub fn catalogue_bytes(model: &str) -> Option<u64> {
    CATALOGUE_BYTES
        .iter()
        .find(|(id, _)| *id == model)
        .map(|(_, bytes)| *bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bound_is_engines_on_its_catalogues_bytes_and_at_its_edges() {
        let secs: Vec<u64> = CATALOGUE_BYTES
            .iter()
            .map(|(_, bytes)| model_boot_secs(*bytes))
            .collect();
        assert_eq!(secs, [758, 822, 1130, 1459, 2359]);
        assert_eq!(model_boot_secs(1), 721);
        assert_eq!(model_boot_secs(MODEL_INTAKE_BYTES_PER_SEC), 721);
        assert_eq!(model_boot_secs(MODEL_INTAKE_BYTES_PER_SEC + 1), 722);
        assert_eq!(catalogue_bytes("qwen3:32b"), Some(65_535_821_615));
        assert_eq!(catalogue_bytes("qwen3:32B"), None);
        assert_eq!(catalogue_bytes(""), None);
    }
}
