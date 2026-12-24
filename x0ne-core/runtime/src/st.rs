//! Safetensors sources: a size-capped, read-only mmap of one file or of the shards
//! named by `model.safetensors.index.json`. Headers are validated by the
//! `safetensors` crate (contiguous offsets, exact sizes, file length).

use crate::error::{format_err, Error, Result};
use safetensors::{Dtype, SafeTensors};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

/// Refuse anything larger: 64 GiB per file, far above any Qwen3 shard.
pub const DEFAULT_FILE_CAP: u64 = 64 << 30;

#[derive(Debug, Clone)]
pub struct TensorView<'a> {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: &'a [u8],
}

/// Anything that can hand out named tensors: mapped files, or bytes built by a test.
pub trait TensorSource {
    fn names(&self) -> Vec<String>;
    fn tensor(&self, name: &str) -> Result<TensorView<'_>>;
}

struct Info {
    file: usize,
    dtype: Dtype,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// One buffer per file plus a name index. Buffers are mmaps, or owned bytes in tests.
pub struct Safetensors {
    buffers: Vec<Buffer>,
    index: BTreeMap<String, Info>,
}

enum Buffer {
    // The caller must keep the file unchanged while it is mapped: nothing here can. Truncated,
    // a read past its new end kills the process (SIGBUS); rewritten, a view gives other bytes
    // than those checked, and a Rust reference to memory another process writes is undefined.
    Mapped(memmap2::Mmap),
    Owned(Vec<u8>),
}

impl Buffer {
    fn bytes(&self) -> &[u8] {
        match self {
            Buffer::Mapped(m) => m,
            Buffer::Owned(v) => v,
        }
    }
}

fn map_capped(path: &Path, cap: u64) -> Result<memmap2::Mmap> {
    let file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    if len > cap {
        return format_err(format!(
            "{}: {len} bytes exceeds the {cap}-byte cap",
            path.display()
        ));
    }
    // SAFETY: this process maps the file read-only and never writes it. That no other process
    // changes it is assumed, not checked: the caller owes it (`Buffer::Mapped`, `open_dir`).
    let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
    Ok(map)
}

/// The member of an index that names the shard of each tensor.
const WEIGHT_MAP: &str = "weight_map";

/// `weight_map` if the index `text`, valid JSON, holds it twice, or the first name twice in it: a
/// map would keep one of the two in silence. The other members are not read, and not judged. In
/// valid JSON a string is a name exactly when a colon follows it.
fn name_twice(text: &[u8]) -> Option<String> {
    // The names met in each open object, and the last one: the member whose value is read.
    let mut open: Vec<(HashSet<String>, String)> = Vec::new();
    let mut i = 0;
    while i < text.len() {
        match text[i] {
            b'{' | b'[' => open.push(Default::default()),
            b'}' | b']' => drop(open.pop()),
            b'"' => {
                let start = i;
                i += 1;
                while *text.get(i)? != b'"' {
                    i += if text[i] == b'\\' { 2 } else { 1 };
                }
                let after = text[i + 1..].iter().find(|b| !b.is_ascii_whitespace());
                if after == Some(&b':') {
                    // Decoded: an escaped spelling is the same name.
                    let name: String = serde_json::from_slice(&text[start..=i]).ok()?;
                    let read = match open.as_slice() {
                        [_] => name == WEIGHT_MAP,
                        [(_, member), _] => member == WEIGHT_MAP,
                        _ => false,
                    };
                    let (names, last) = open.last_mut()?;
                    if !names.insert(name.clone()) && read {
                        return Some(name);
                    }
                    *last = name;
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// The shard file names of an index, in first-seen order, and the shard of each tensor.
fn parse_index(text: &[u8]) -> Result<(Vec<String>, HashMap<String, usize>)> {
    let v: serde_json::Value =
        serde_json::from_slice(text).map_err(|e| Error::Format(format!("index: {e}")))?;
    if let Some(name) = name_twice(text) {
        return format_err(format!("index: {name:?} is there twice"));
    }
    let map = v
        .get(WEIGHT_MAP)
        .and_then(|m| m.as_object())
        .ok_or_else(|| Error::Format("index: no weight_map".into()))?;
    let mut files: Vec<String> = Vec::new();
    let mut owner: HashMap<String, usize> = HashMap::new();
    for (name, file) in map {
        let file = file
            .as_str()
            .ok_or_else(|| Error::Format("index: file is not a string".into()))?;
        if file.contains('/') || file.contains('\\') || file.starts_with('.') {
            return format_err(format!(
                "index: shard name {file:?} is not a plain file name"
            ));
        }
        let i = match files.iter().position(|f| f == file) {
            Some(i) => i,
            None => {
                files.push(file.to_owned());
                files.len() - 1
            }
        };
        owner.insert(name.clone(), i);
    }
    Ok((files, owner))
}

/// The tensors of every file, each in exactly one file, and in the one the index names.
fn index_of(
    files: &[&[u8]],
    owner: Option<&HashMap<String, usize>>,
) -> Result<BTreeMap<String, Info>> {
    let mut index = BTreeMap::new();
    for (fi, bytes) in files.iter().enumerate() {
        let (n, meta) = SafeTensors::read_metadata(bytes)
            .map_err(|e| Error::Format(format!("safetensors: {e}")))?;
        let base = 8 + n;
        for (name, info) in meta.tensors() {
            if let Some(owner) = owner {
                if owner.get(&name) != Some(&fi) {
                    return format_err(format!("{name}: not listed for this shard in the index"));
                }
            }
            let (s, e) = info.data_offsets;
            let entry = Info {
                file: fi,
                dtype: info.dtype,
                shape: info.shape.clone(),
                start: base + s,
                end: base + e,
            };
            if index.insert(name.clone(), entry).is_some() {
                return format_err(format!("{name}: present in two shards"));
            }
        }
    }
    if let Some(owner) = owner {
        if let Some(missing) = owner.keys().find(|k| !index.contains_key(*k)) {
            return format_err(format!(
                "{missing}: listed in the index, absent from its shard"
            ));
        }
    }
    Ok(index)
}

fn view<'b>(
    index: &BTreeMap<String, Info>,
    files: &[&'b [u8]],
    name: &str,
) -> Result<TensorView<'b>> {
    let i = index
        .get(name)
        .ok_or_else(|| Error::Format(format!("{name}: missing tensor")))?;
    let file: &'b [u8] = files[i.file];
    Ok(TensorView {
        dtype: i.dtype,
        shape: i.shape.clone(),
        data: &file[i.start..i.end],
    })
}

impl Safetensors {
    /// Opens `dir/model.safetensors`, or the shards listed by `dir/model.safetensors.index.json`.
    /// Both present is ambiguous and refused. The files are mapped, not copied: nothing may write
    /// or truncate them while this value lives, which only the caller can ensure.
    pub fn open_dir(dir: &Path, cap: u64) -> Result<Self> {
        let single = dir.join("model.safetensors");
        let index = dir.join("model.safetensors.index.json");
        match (single.exists(), index.exists()) {
            (true, true) => format_err(format!(
                "{}: both model.safetensors and its index",
                dir.display()
            )),
            (true, false) => {
                Self::from_buffers(vec![Buffer::Mapped(map_capped(&single, cap)?)], None)
            }
            (false, true) => {
                let (files, owner) = parse_index(&std::fs::read(&index)?)?;
                let mut buffers = Vec::with_capacity(files.len());
                for f in &files {
                    buffers.push(Buffer::Mapped(map_capped(&dir.join(f), cap)?));
                }
                Self::from_buffers(buffers, Some(owner))
            }
            (false, false) => format_err(format!("{}: no safetensors file", dir.display())),
        }
    }

    /// Opens the shards of Mistral's native format: those `dir/consolidated.safetensors.index.json`
    /// lists, each named `consolidated*.safetensors`, under the checks of `open_dir`. The
    /// transformers files a directory may also hold (`model*.safetensors`) are never read here,
    /// and `open_dir` never reads these: the caller chooses the format by the call.
    pub fn open_dir_consolidated(dir: &Path, cap: u64) -> Result<Self> {
        let index = dir.join("consolidated.safetensors.index.json");
        if !index.exists() {
            return format_err(format!(
                "{}: no consolidated.safetensors.index.json",
                dir.display()
            ));
        }
        let (files, owner) = parse_index(&std::fs::read(&index)?)?;
        if let Some(f) = files
            .iter()
            .find(|f| !(f.starts_with("consolidated") && f.ends_with(".safetensors")))
        {
            return format_err(format!(
                "index: shard name {f:?} is not consolidated*.safetensors"
            ));
        }
        let mut buffers = Vec::with_capacity(files.len());
        for f in &files {
            buffers.push(Buffer::Mapped(map_capped(&dir.join(f), cap)?));
        }
        Self::from_buffers(buffers, Some(owner))
    }

    /// One in-memory file. Used by tests that build their own tensors.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_buffers(vec![Buffer::Owned(bytes)], None)
    }

    fn from_buffers(buffers: Vec<Buffer>, owner: Option<HashMap<String, usize>>) -> Result<Self> {
        let index = index_of(
            &buffers.iter().map(Buffer::bytes).collect::<Vec<_>>(),
            owner.as_ref(),
        )?;
        Ok(Safetensors { buffers, index })
    }

    pub fn files(&self) -> usize {
        self.buffers.len()
    }
}

impl TensorSource for Safetensors {
    fn names(&self) -> Vec<String> {
        self.index.keys().cloned().collect()
    }

    fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        view(
            &self.index,
            &self.buffers.iter().map(Buffer::bytes).collect::<Vec<_>>(),
            name,
        )
    }
}

/// Tensors from bytes the caller already holds (mapped by another loader): one file, or
/// the shards named by an index, with the checks of `Safetensors::open_dir`. Every shard the
/// index names must be given exactly once, and nothing else.
pub struct SliceSource<'a> {
    files: Vec<&'a [u8]>,
    index: BTreeMap<String, Info>,
}

impl<'a> SliceSource<'a> {
    /// `files` are (file name, bytes). Without an index there must be exactly one file.
    pub fn new(index_json: Option<&[u8]>, files: &[(&str, &'a [u8])]) -> Result<Self> {
        match index_json {
            None => {
                let [(_, bytes)] = files else {
                    return format_err(format!(
                        "{} files and no index: one file expected",
                        files.len()
                    ));
                };
                let files = vec![*bytes];
                let index = index_of(&files, None)?;
                Ok(SliceSource { files, index })
            }
            Some(text) => {
                let (names, owner) = parse_index(text)?;
                if files.len() != names.len() {
                    return format_err(format!(
                        "{} files given for the {} shards of the index",
                        files.len(),
                        names.len()
                    ));
                }
                let mut ordered = Vec::with_capacity(names.len());
                for n in &names {
                    let given: Vec<&[u8]> = files
                        .iter()
                        .filter(|(f, _)| *f == n.as_str())
                        .map(|(_, b)| *b)
                        .collect();
                    match given[..] {
                        [bytes] => ordered.push(bytes),
                        _ => {
                            return format_err(format!("shard {n:?}: given {} times", given.len()))
                        }
                    }
                }
                let index = index_of(&ordered, Some(&owner))?;
                Ok(SliceSource {
                    files: ordered,
                    index,
                })
            }
        }
    }
}

impl TensorSource for SliceSource<'_> {
    fn names(&self) -> Vec<String> {
        self.index.keys().cloned().collect()
    }

    fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        view(&self.index, &self.files, name)
    }
}

/// Serializes named bf16 tensors to the safetensors byte format (tests and fixtures).
pub fn serialize_bf16(tensors: &[(&str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, shape, data) in tensors {
        let entry = serde_json::json!({ "dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + data.len()] });
        header.insert((*name).to_owned(), entry);
        offset += data.len();
    }
    let mut text = serde_json::Value::Object(header).to_string().into_bytes();
    while !text.len().is_multiple_of(8) {
        text.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + text.len() + offset);
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(&text);
    for (_, _, data) in tensors {
        out.extend_from_slice(data);
    }
    out
}
