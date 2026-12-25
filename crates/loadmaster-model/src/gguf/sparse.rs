//! A GGUF header without its vocabulary, from a few small reads.
//!
//! The vocabulary and the merge table are 95% or more of a header (5 to 16 MB), and nothing in
//! loadmaster reads them. They lie between the settings of the model and the tensor table, and
//! their length is not written down. So this module reads the start of the file, looks for the
//! tensor table by the shape of its bytes, and reads around it.
//!
//! Nothing is guessed: the table must have as many tensors as the header says, its tensors must
//! end where the file ends, and each metadata key that is left out must be one of
//! [`VOCABULARY`]. When a check fails, the answer is `None` and the caller reads the whole
//! header.

use super::{Gguf, MAGIC, MAX_MATERIALISED_ARRAY, MAX_TENSORS, RawError, Reader, tensor_info};

/// The keys that may be left out.
const VOCABULARY: [&str; 4] = [
    TOKENS,
    "tokenizer.ggml.scores",
    "tokenizer.ggml.token_type",
    MERGES,
];
const TOKENS: &str = "tokenizer.ggml.tokens";
const MERGES: &str = "tokenizer.ggml.merges";
/// Files of Mistral have the merges first, and these between them and the tokens. Nothing in
/// loadmaster reads them.
const IDS: [&str; 4] = [
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.padding_token_id",
];

/// The first read: the settings of a model take 1 to 5 KB.
const HEAD: u64 = 16 << 10;
/// One look at a place in the file.
const PROBE: u64 = 16 << 10;
/// Places to look at in one round.
const PROBES: u64 = 3;
/// Read in front of the tensor table: the chat template and other settings are there.
const TAIL: u64 = 48 << 10;
/// No vocabulary is larger.
const LIMIT: u64 = 64 << 20;
/// Rounds before the search gives up.
const ROUNDS: usize = 12;

/// What the vocabulary of a file starts with: its key and its number of entries. Files with the
/// same tokenizer have their tensor table at almost the same place.
pub type Vocabulary = (String, u64);

/// A header without its vocabulary.
#[derive(Debug)]
pub struct Sparse {
    /// A valid GGUF header. The tokens are an array of the same length, with nothing in it.
    pub bytes: Vec<u8>,
    pub vocabulary: Option<Vocabulary>,
    /// Where the tensor table starts in the real file.
    pub table: u64,
}

/// The header of a file of `size` bytes, or `None` when it must be read as a whole.
/// `read` gets ranges (start, length) inside the file, all at once, and returns the bytes of
/// each. `hint` knows where the table was in a file with the same vocabulary.
pub fn read<E>(
    size: u64,
    read: impl Fn(&[(u64, u64)]) -> Result<Vec<Vec<u8>>, E>,
    hint: impl Fn(&Vocabulary) -> Option<u64>,
) -> Result<Option<Sparse>, E> {
    let one = |from: u64, to: u64| -> Result<Vec<u8>, E> {
        let to = to.min(size);
        let from = from.min(to);
        Ok(read(&[(from, to - from)])?.pop().unwrap_or_default())
    };
    let mut head = one(0, HEAD)?;
    let mut start = Start::of(&head);
    // A projector or a part of a split file has no vocabulary: its table comes early.
    if matches!(start, Some(Start::NoVocabulary)) {
        head = one(0, HEAD * 16)?;
        start = Start::of(&head);
    }
    let start = match start {
        Some(Start::Whole(end)) => {
            head.truncate(end);
            return Ok(Some(Sparse {
                bytes: head,
                vocabulary: None,
                table: 0,
            }));
        }
        Some(Start::Until(s)) => s,
        _ => return Ok(None),
    };
    let done = |from: u64, bytes: &[u8]| {
        start.join(&head, from, bytes, size).map(|(bytes, table)| {
            let vocabulary = (start.n_tensors > 0).then(|| start.vocabulary.clone());
            Sparse {
                bytes,
                vocabulary,
                table,
            }
        })
    };
    // The first part of a split file can have no tensor: it ends with the settings.
    if start.n_tensors == 0 {
        let from = size.saturating_sub(TAIL).max(head.len() as u64);
        return Ok(done(from, &one(from, size)?));
    }
    // A tensor takes 40 to 90 bytes in the table.
    let room = start.n_tensors * 90 + PROBE;

    if let Some(at) = hint(&start.vocabulary) {
        for before in [TAIL, 256 << 10] {
            let from = at.saturating_sub(before);
            if let Some(s) = done(from, &one(from, at + room)?) {
                return Ok(Some(s));
            }
        }
    }

    // `lo` is before the table and `hi` is after its start.
    let mut lo = head.len() as u64;
    let mut hi = size.min(LIMIT);
    let mut found = None;
    for _ in 0..ROUNDS {
        if hi.saturating_sub(lo) <= PROBE * 4 {
            break;
        }
        // Most tables are in the first 16 MB.
        let top = if hi == size.min(LIMIT) {
            hi.min((lo * 2).max(16 << 20))
        } else {
            hi
        };
        let step = (top - lo) / (PROBES + 1);
        let at: Vec<u64> = (1..=PROBES).map(|i| lo + i * step).collect();
        let ranges: Vec<(u64, u64)> = at.iter().map(|&a| (a, PROBE.min(size - a))).collect();
        for (&a, bytes) in at.iter().zip(read(&ranges)?) {
            match place(&bytes) {
                Place::Before => lo = a + bytes.len() as u64,
                Place::Table => {
                    found = Some(a);
                    break;
                }
                Place::After => {
                    hi = a;
                    break;
                }
            }
        }
        if found.is_some() || hi <= lo {
            break;
        }
        // Everything up to `top` was vocabulary.
        if hi > top && lo >= top {
            continue;
        }
    }
    let (from, to) = match found {
        Some(a) => (a.saturating_sub(room + TAIL), a + room),
        None => (lo.saturating_sub(TAIL), hi.max(lo) + room),
    };
    // `lo` can be in a long chat template: then the settings start before it. `hi` can be in
    // the map of characters of an XLM-RoBERTa vocabulary (240 KB of any bytes): then the table
    // is after it.
    for (before, after) in [(0, 0), (256 << 10, 0), (0, 320 << 10)] {
        let from = from.saturating_sub(before).max(head.len() as u64);
        if let Some(s) = done(from, &one(from, to + after)?) {
            return Ok(Some(s));
        }
    }
    Ok(None)
}

/// What the first bytes of a file are.
enum Start {
    /// The whole header, of this many bytes.
    Whole(usize),
    /// The header goes on, and no long array was seen.
    NoVocabulary,
    Until(Known),
}

/// The start of a header, up to its first long array.
struct Known {
    n_tensors: u64,
    n_kv: u64,
    /// The keys before the long array, and where the last one ends.
    keys: Vec<String>,
    end: usize,
    vocabulary: Vocabulary,
}

fn reader(bytes: &[u8]) -> Reader<&[u8]> {
    Reader {
        inner: bytes,
        pos: 0,
    }
}

impl Start {
    fn of(head: &[u8]) -> Option<Start> {
        if let Ok(g) = Gguf::parse_bytes(head)
            && g.data_offset as usize <= head.len()
        {
            return Some(Start::Whole(g.data_offset as usize));
        }
        let mut r = reader(head);
        if r.u32().ok()? != MAGIC || !(2..=3).contains(&r.u32().ok()?) {
            return None;
        }
        let (n_tensors, n_kv) = (r.u64().ok()?, r.u64().ok()?);
        if n_tensors > MAX_TENSORS {
            return None;
        }
        let mut keys = Vec::new();
        for _ in 0..n_kv {
            let end = r.pos as usize;
            // The head can end inside any part of an entry.
            let entry = (|| {
                let key = r.string()?;
                let ty = r.u32()?;
                if ty != 9 {
                    return r.value(ty).map(|_| (key, None));
                }
                let (elem, len) = (r.u32()?, r.u64()?);
                if len > MAX_MATERIALISED_ARRAY {
                    return Ok((key, Some(len)));
                }
                for _ in 0..len {
                    r.value(elem)?;
                }
                Ok((key, None))
            })();
            match entry {
                Ok((key, Some(len))) => {
                    return VOCABULARY.contains(&key.as_str()).then_some({
                        Start::Until(Known {
                            n_tensors,
                            n_kv,
                            keys,
                            end,
                            vocabulary: (key, len),
                        })
                    });
                }
                Ok((key, None)) => keys.push(key),
                Err(RawError::Truncated(_)) => return Some(Start::NoVocabulary),
                Err(_) => return None,
            }
        }
        Some(Start::NoVocabulary)
    }
}

impl Known {
    /// The header from its `head` and from `bytes`, which start at `from` in the file, and the
    /// place of the tensor table.
    fn join(&self, head: &[u8], from: u64, bytes: &[u8], size: u64) -> Option<(Vec<u8>, u64)> {
        let (table, table_end) = if self.n_tensors == 0 {
            // Zeros can follow, up to the alignment.
            let zeros = bytes.iter().rev().take_while(|b| **b == 0).count();
            let ends = (bytes.len() - zeros.min(bytes.len())..=bytes.len()).rev();
            let last = |end: &usize| {
                let mut from = (0..*end).filter(|&p| name_at(bytes, p));
                from.any(|p| keys_until(bytes, p, *end).is_some())
            };
            let end = ends.take(64).find(last)?;
            (end, end)
        } else {
            (0..bytes.len())
                .filter(|&p| name_at(bytes, p))
                .find_map(|p| Some((p, self.table_at(bytes, p)?)))?
        };
        // The settings behind the vocabulary end where the table starts. The first place that
        // leads there has all of them.
        let keys = (0..table)
            .filter(|&p| name_at(bytes, p))
            .find_map(|p| keys_until(bytes, p, table).map(|k| (p, k)));
        let (tail, keys) = keys.unwrap_or((table, Vec::new()));
        // Or a key that starts before these bytes would be lost.
        if !vocabulary_ends(bytes, tail) {
            return None;
        }
        let missing = self
            .n_kv
            .checked_sub((self.keys.len() + keys.len()) as u64)?;
        let seen = |k: &&str| self.keys.iter().chain(&keys).any(|s| s == k);
        let ids = if self.vocabulary.0 == MERGES {
            &IDS[..]
        } else {
            &[]
        };
        let may_miss = VOCABULARY.iter().chain(ids);
        let unseen = may_miss.filter(|k| !seen(k)).count() as u64;
        if missing == 0 || missing > unseen {
            return None;
        }

        let tokens = (self.vocabulary.0 == TOKENS).then_some(self.vocabulary.1);
        let mut out = head[..self.end].to_vec();
        let n_kv = (self.keys.len() + keys.len()) as u64 + u64::from(tokens.is_some());
        out[16..24].copy_from_slice(&n_kv.to_le_bytes());
        if let Some(n) = tokens {
            out.extend((TOKENS.len() as u64).to_le_bytes());
            out.extend(TOKENS.as_bytes());
            // An array of bytes: the length is all that is known of it.
            out.extend(9u32.to_le_bytes());
            out.extend(0u32.to_le_bytes());
            out.extend(n.to_le_bytes());
            out.resize(out.len() + usize::try_from(n).ok()?, 0);
        }
        out.extend(&bytes[tail..table_end]);

        let g = Gguf::parse_bytes(&out).ok()?;
        out.resize(g.data_offset as usize, 0);
        // The vocabulary size of a model can come from the tokens only.
        let is_part = self.n_tensors == 0;
        if tokens.is_none() && !is_part && !g.tensors.iter().any(|t| t.name == "token_embd.weight")
        {
            return None;
        }
        // The tensors end where the file ends, up to the padding.
        let data = (from + table_end as u64).next_multiple_of(g.alignment);
        if self.n_tensors == 0 {
            return Some((out, from + table as u64));
        }
        let end = g.tensors.iter().map(|t| t.offset + t.n_bytes).max()?;
        let end = data.checked_add(end)?;
        (end <= size && size - end < g.alignment.max(4096)).then_some((out, from + table as u64))
    }

    /// The end of the tensor table that starts at `p`, when there is a whole one.
    fn table_at(&self, bytes: &[u8], p: usize) -> Option<usize> {
        let mut r = reader(&bytes[p..]);
        for _ in 0..self.n_tensors {
            tensor_info(&mut r).ok()?;
        }
        Some(p + r.pos as usize)
    }
}

/// A key or the name of a tensor can start at `p`: a length and plain characters.
fn name_at(bytes: &[u8], p: usize) -> bool {
    let Some(len) = length_at(bytes, p).filter(|n| (3..=128).contains(n)) else {
        return false;
    };
    bytes.get(p + 8..p + 8 + len).is_some_and(|name| {
        name.contains(&b'.')
            && name
                .iter()
                .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(c))
    })
}

fn length_at(bytes: &[u8], p: usize) -> Option<usize> {
    let n = bytes.get(p..p + 8)?;
    usize::try_from(u64::from_le_bytes(n.try_into().ok()?)).ok()
}

/// The keys from `p` when their entries end exactly at `end`.
fn keys_until(bytes: &[u8], p: usize, end: usize) -> Option<Vec<String>> {
    let mut r = reader(&bytes[p..end]);
    let mut keys = Vec::new();
    while p + (r.pos as usize) < end {
        if !name_at(bytes, p + r.pos as usize) {
            return None;
        }
        keys.push(r.string().ok()?);
        let ty = r.u32().ok()?;
        r.value(ty).ok()?;
    }
    Some(keys)
}

/// Whether these are the types of tokens, which are small numbers, or their scores. A score is
/// a whole number, or the logarithm of a probability; no part of the weights has negative
/// numbers only.
fn token_numbers(part: &[u8]) -> bool {
    let words = part.as_chunks::<4>().0;
    let float = |w: &[u8; 4]| f32::from_le_bytes(*w);
    let kind = |w: &[u8; 4]| (0..=10).contains(&i32::from_le_bytes(*w));
    let score = |w: &[u8; 4]| float(w).abs() < 1e7 && float(w) == float(w).trunc();
    let log = |w: &[u8; 4]| float(w) == 0.0 || (-1e4..-1e-4).contains(&float(w));
    words.iter().any(|w| *w != [0; 4])
        && (words.iter().all(kind) || words.iter().all(score) || words.iter().all(log))
}

/// Whether a long array of the vocabulary ends at `p`: its last numbers or its last strings
/// are there.
fn vocabulary_ends(bytes: &[u8], p: usize) -> bool {
    let strings = |mut q: usize| {
        let mut n = 0;
        while q < p {
            match length_at(bytes, q) {
                Some(len @ 0..=1024) => q += 8 + len,
                _ => return false,
            }
            n += 1;
        }
        q == p && n >= 4
    };
    p >= 256 && (token_numbers(&bytes[p - 256..p]) || (p.saturating_sub(4096)..p - 32).any(strings))
}

#[derive(Debug, PartialEq)]
enum Place {
    /// In the vocabulary, or in the text of the settings behind it.
    Before,
    Table,
    /// In the weights. Also what is not known: then the checks fail later.
    After,
}

/// Where a file was read, from the shape of the bytes.
fn place(bytes: &[u8]) -> Place {
    let tensors = |p: usize| {
        let mut r = reader(&bytes[p..]);
        (0..3).all(|_| tensor_info(&mut r).is_ok())
    };
    if (0..bytes.len()).any(|p| name_at(bytes, p) && tensors(p)) {
        return Place::Table;
    }
    // Strings, one after another.
    let strings = |mut p: usize| {
        (0..8).all(|_| match length_at(bytes, p) {
            Some(n @ 1..=1024) => {
                p += 8 + n;
                p <= bytes.len()
            }
            _ => false,
        })
    };
    let text = |part: &[u8]| {
        let plain = |c: &&u8| c.is_ascii_graphic() || c.is_ascii_whitespace();
        part.iter().filter(plain).count() * 10 > part.len() * 9
    };
    // In parts, because one array can end and the next one start here.
    let known = |part: &[u8]| {
        let aligned = |a: usize| {
            let part = &part[a..];
            part.len() > 1000 && token_numbers(part)
        };
        text(part) || (0..4.min(part.len())).any(aligned)
    };
    if (0..bytes.len()).any(strings) || bytes.chunks(PROBE as usize / 4).any(known) {
        return Place::Before;
    }
    Place::After
}

#[cfg(test)]
mod tests {
    use super::super::writer::GgufWriter;
    use super::super::{GgmlType, Value};
    use super::*;
    use std::cell::Cell;

    /// A file with a vocabulary of `n` tokens, with its weights: bytes that look like nothing.
    fn file(n: usize, order: &[&str], template: usize) -> Vec<u8> {
        let mut w = GgufWriter::new();
        w.kv("general.architecture", Value::String("llama".into()));
        w.kv("llama.block_count", Value::U32(40));
        let text = |i: usize| Value::String(format!("token {i} é"));
        for key in order {
            let entry = |i| match *key {
                "logs" => Value::F32(-3.3 - i as f32 / 9e3),
                "scores" => Value::F32(-(i as f32)),
                "token_type" => Value::I32(1 + (i % 3) as i32),
                _ => text(i),
            };
            // Between the merges and the tokens, as in the files of Mistral.
            if order[0] == "merges" && *key == "tokens" {
                for id in IDS {
                    w.kv(id, Value::U32(7));
                }
            }
            let name = key.replace("logs", "scores");
            w.kv(
                &format!("tokenizer.ggml.{name}"),
                Value::Array((0..n).map(entry).collect()),
            );
        }
        if order.contains(&"logs") {
            let map = noise(240_000).into_iter().map(Value::U8).collect();
            w.kv("tokenizer.ggml.precompiled_charsmap", Value::Array(map));
        }
        if order[0] != "merges" {
            w.kv("tokenizer.ggml.bos_token_id", Value::U32(7));
        }
        w.kv(
            "tokenizer.chat_template",
            Value::String("{% if tools %} ".repeat(template / 15)),
        );
        w.kv("general.file_type", Value::U32(15));
        w.tensor("token_embd.weight", &[256, 64], GgmlType::F16);
        for i in 0..40 {
            for t in ["attn_q", "attn_k", "ffn_up"] {
                w.tensor(&format!("blk.{i}.{t}.weight"), &[256, 256], GgmlType::Q4_K);
            }
        }
        let head = w.finish_header_only().len();
        let mut all = w.finish_with_data();
        let weights = noise(all.len() - head);
        all[head..].copy_from_slice(&weights);
        all
    }

    fn noise(n: usize) -> Vec<u8> {
        let mut x = 88172645463325252u64;
        let next = |_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        };
        (0..n).map(next).collect()
    }

    /// The header without its vocabulary, and how many bytes were read for it.
    fn sparse(file: &[u8], hint: Option<u64>) -> (Option<Sparse>, usize) {
        let n = Cell::new(0);
        let get = |ranges: &[(u64, u64)]| -> Result<Vec<Vec<u8>>, ()> {
            Ok(ranges
                .iter()
                .map(|&(at, len)| {
                    n.set(n.get() + len as usize);
                    file[at as usize..(at + len) as usize].to_vec()
                })
                .collect())
        };
        let s = read(file.len() as u64, get, |_| hint).unwrap();
        (s, n.get())
    }

    const ORDERS: [&[&str]; 4] = [
        &["tokens", "token_type", "merges"],
        &["tokens", "scores", "token_type", "merges"],
        &["merges", "tokens", "scores", "token_type"],
        &["tokens", "logs", "token_type"],
    ];

    #[test]
    fn it_is_the_whole_header_without_the_vocabulary() {
        for order in ORDERS {
            for (n, template) in [(60_000, 4_000), (150_000, 40_000)] {
                let file = file(n, order, template);
                let whole = Gguf::parse_bytes(&file).unwrap();
                let (s, read) = sparse(&file, None);
                let s = s.unwrap_or_else(|| panic!("{order:?} {n}"));
                let g = Gguf::parse_bytes(&s.bytes).unwrap();
                assert_eq!(g.tensors, whole.tensors);
                let rest = |g: &Gguf| {
                    let mut m = g.metadata.clone();
                    m.retain(|k, _| {
                        !VOCABULARY.contains(&k.as_str()) && !IDS.contains(&k.as_str())
                    });
                    m
                };
                assert_eq!(rest(&g), rest(&whole), "{order:?}");
                if order[0] == "tokens" {
                    let len = |g: &Gguf| g.get(TOKENS).and_then(Value::array_len);
                    assert_eq!(len(&g), len(&whole));
                }
                assert!(read < 3 << 19, "{order:?} {n}: read {read}");
                // The next file with this vocabulary takes two reads.
                let (again, read) = sparse(&file, Some(s.table + 900));
                assert_eq!(again.unwrap().bytes, s.bytes);
                assert!(read < 160 << 10 || order.contains(&"logs"), "read {read}");
                // A wrong hint costs one read more.
                assert_eq!(sparse(&file, Some(500_000)).0.unwrap().bytes, s.bytes);
            }
        }
    }

    #[test]
    fn a_header_with_no_vocabulary_is_read_as_it_is() {
        let mut w = GgufWriter::new();
        w.kv("general.architecture", Value::String("clip".into()));
        for i in 0..600 {
            w.tensor(
                &format!("v.blk.{i}.attn_q.weight"),
                &[64, 64],
                GgmlType::F16,
            );
        }
        let head = w.finish_header_only();
        let (s, read) = sparse(&w.finish_with_data(), None);
        let bytes = s.unwrap().bytes;
        let g = Gguf::parse_bytes(&bytes).unwrap();
        assert_eq!(g.tensors, Gguf::parse_bytes(&head).unwrap().tensors);
        assert!(read < 300 << 10);
    }

    #[test]
    fn a_first_part_without_tensors_ends_with_the_settings() {
        let mut w = GgufWriter::new();
        w.kv("general.architecture", Value::String("llama".into()));
        let tokens = (0..200_000).map(|i| Value::String(format!("t{i}")));
        w.kv(TOKENS, Value::Array(tokens.collect()));
        w.kv("split.count", Value::U32(3));
        w.kv("general.file_type", Value::U32(15));
        let (s, read) = sparse(&w.finish_with_data(), None);
        let g = Gguf::parse_bytes(&s.unwrap().bytes).unwrap();
        assert_eq!(g.get_u32("split.count"), Some(3));
        assert_eq!(g.get(TOKENS).and_then(Value::array_len), Some(200_000));
        assert!(read < 80 << 10);
    }

    #[test]
    fn what_cannot_be_checked_is_not_answered() {
        let good = file(60_000, ORDERS[0], 4_000);
        // The file is not as long as its tensors say.
        let mut long = good.clone();
        long.extend(vec![1; 10_000]);
        assert!(sparse(&long, None).0.is_none());
        // A key that is no vocabulary lies between the arrays.
        let mut w = GgufWriter::new();
        w.kv("general.architecture", Value::String("llama".into()));
        let tokens = || {
            Value::Array(
                (0..60_000)
                    .map(|i| Value::String(format!("t{i}")))
                    .collect(),
            )
        };
        w.kv(TOKENS, tokens());
        w.kv("llama.block_count", Value::U32(2));
        for key in &VOCABULARY[1..] {
            w.kv(key, tokens());
        }
        w.tensor("token_embd.weight", &[256, 64], GgmlType::F16);
        assert!(sparse(&w.finish_with_data(), None).0.is_none());
        assert!(sparse(b"not a model", None).0.is_none());
    }
}
