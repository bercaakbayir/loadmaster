//! Read-only scanners for local model stores: the Hugging Face hub cache, Ollama's
//! manifests and blobs, LM Studio's models directory, and loose directories.
//!
//! The scanners write nothing and follow nothing outside the roots they are given.
//! Environment variables are read by the caller and passed in as [`Roots`]. [`remote`]
//! fetches headers from the Hugging Face Hub and writes only into the cache it is given.
//! [`remote_ollama`] does the same for the Ollama registry.
//! [`pull`] is the one part that writes model files: it downloads into the store the caller
//! names. [`gc`] finds duplicate files, and changes them only through [`gc::reclaim`].
//! [`disk`] tells how much space is free where the stores are, and [`usage`] how much the
//! models take. [`remove`] deletes a model, only through [`remove::apply`].

pub mod disk;
pub mod gc;
mod hf;
mod lmstudio;
mod loose;
mod ollama;
pub mod pull;
pub mod quants;
pub mod remote;
pub mod remote_ollama;
pub mod remove;
pub mod upstream;
pub mod usage;

use std::path::{Path, PathBuf};

use loadmaster_model::{ModelInfo, Source};
use serde::Serialize;

/// Where to look.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Roots {
    pub hf_hub: Option<PathBuf>,
    pub ollama: Option<PathBuf>,
    pub lmstudio: Vec<PathBuf>,
    pub extra: Vec<PathBuf>,
}

impl Roots {
    /// Default locations, given `$HOME` and an environment lookup (`HF_HUB_CACHE`,
    /// `HF_HOME`, `OLLAMA_MODELS`).
    pub fn defaults(home: &Path, env: impl Fn(&str) -> Option<String>) -> Self {
        let hf_hub = env("HF_HUB_CACHE")
            .map(PathBuf::from)
            .or_else(|| env("HF_HOME").map(|h| PathBuf::from(h).join("hub")))
            .unwrap_or_else(|| home.join(".cache/huggingface/hub"));
        let ollama = env("OLLAMA_MODELS")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".ollama/models"));
        Roots {
            hf_hub: Some(hf_hub),
            ollama: Some(ollama),
            lmstudio: vec![
                home.join(".lmstudio/models"),
                home.join(".cache/lm-studio/models"),
            ],
            extra: Vec::new(),
        }
    }
}

/// One model found in a store.
#[derive(Debug, Clone, Serialize)]
pub struct Entry {
    /// What to pass to `loadmaster plan`: `llama3.2:1b`, `org/repo`, `org/repo/file.gguf`.
    pub name: String,
    pub path: PathBuf,
    pub source: Source,
    /// Bytes on disk (all parts of a split model), counted once per blob: 0 when
    /// `same_file_as` names the entry that counts them.
    pub size_bytes: u64,
    /// Another Ollama tag on the same model file, listed before this one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub same_file_as: Option<String>,
    /// Vision projector next to the model, when the store records one separately.
    #[serde(skip)]
    pub mmproj: Option<PathBuf>,
    /// The model's header, or why it could not be read.
    #[serde(skip)]
    pub info: Result<Box<ModelInfo>, String>,
    /// `info` failed because the model is a kind loadmaster does not plan (image
    /// generation, speech-to-text), not because the file is broken.
    #[serde(skip)]
    pub unsupported: bool,
}

impl Entry {
    fn new(name: String, path: PathBuf, source: Source, mmproj: Option<PathBuf>) -> Self {
        let info = ModelInfo::open(&path)
            .map(|mut m| {
                m.source = source.clone();
                if let Some(p) = &mmproj
                    && let Ok(mm) = loadmaster_model::Mmproj::open(p)
                {
                    m.mmproj = Some(mm);
                }
                Box::new(m)
            })
            .map_err(|e| (e.is_unsupported(), e.to_string()));
        let unsupported = info.as_ref().is_err_and(|(u, _)| *u);
        let info = info.map_err(|(_, e)| e);
        let size_bytes = match &info {
            Ok(m) => m
                .files
                .iter()
                .filter_map(|f| f.metadata().ok())
                .map(|md| md.len())
                .sum(),
            Err(_) => path.metadata().map_or(0, |m| m.len()),
        };
        Entry {
            name,
            path,
            source,
            size_bytes,
            same_file_as: None,
            mmproj,
            info,
            unsupported,
        }
    }
}

/// A store problem worth telling the user about (broken symlink, unreadable manifest).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Issue {
    pub path: PathBuf,
    pub problem: String,
}

#[derive(Debug, Default)]
pub struct Scan {
    pub entries: Vec<Entry>,
    pub issues: Vec<Issue>,
    /// Paths that lead to a file of an entry and are not listed as one: another revision in
    /// the HF cache, or a symlink in a loose directory.
    pub aliases: Vec<PathBuf>,
}

/// Scan every root. Entries are sorted by size (largest first), then name; the same file
/// reached twice (a blob shared by two revisions) is listed once. Ollama tags are names
/// people type, so each tag on a shared blob is listed, and only the first counts its bytes.
pub fn scan(roots: &Roots) -> Scan {
    let mut out = Scan::default();
    if let Some(r) = &roots.hf_hub {
        hf::scan(r, &mut out);
    }
    if let Some(r) = &roots.ollama {
        ollama::scan(r, &mut out);
    }
    for r in &roots.lmstudio {
        lmstudio::scan(r, &mut out);
    }
    for r in &roots.extra {
        loose::scan(r, &mut out);
    }
    let real = |e: &Entry| std::fs::canonicalize(&e.path).unwrap_or_else(|_| e.path.clone());
    let mut seen = std::collections::HashSet::new();
    let aliases = &mut out.aliases;
    out.entries.retain(|e| {
        let listed = seen.insert(real(e)) || matches!(e.source, Source::Ollama { .. });
        if !listed {
            aliases.push(e.path.clone());
        }
        listed
    });
    out.entries.sort_by(|a, b| {
        b.size_bytes
            .cmp(&a.size_bytes)
            .then_with(|| a.name.cmp(&b.name))
    });
    let mut first: std::collections::HashMap<PathBuf, String> = Default::default();
    for e in &mut out.entries {
        match first.entry(real(e)) {
            std::collections::hash_map::Entry::Occupied(o) => {
                e.same_file_as = Some(o.get().clone());
                e.size_bytes = 0;
            }
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(e.name.clone());
            }
        }
    }
    out.issues.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

/// Find an entry by `name`, `hf://name`, or a unique file-stem match.
pub fn resolve<'a>(entries: &'a [Entry], query: &str) -> Result<&'a Entry, String> {
    let q = query.strip_prefix("hf://").unwrap_or(query);
    if let Some(e) = entries.iter().find(|e| e.name == q) {
        return Ok(e);
    }
    let stem = |e: &Entry| {
        e.path
            .file_stem()
            .map(|s| s.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default()
    };
    let ql = q.to_ascii_lowercase();
    let matches: Vec<&Entry> = entries
        .iter()
        .filter(|e| stem(e) == ql || e.name.to_ascii_lowercase().ends_with(&format!("/{ql}")))
        .collect();
    match matches.as_slice() {
        [one] => Ok(one),
        [] => Err(format!(
            "no model named `{query}` in the scanned stores; run `loadmaster scan` to list them, or pass a path"
        )),
        // Several tags on one model file: any of them is the model asked for.
        [one, rest @ ..] if rest.iter().all(|e| e.path == one.path) => Ok(one),
        many => Err(format!(
            "`{query}` matches {} models ({}); use the full name",
            many.len(),
            many.iter()
                .map(|e| e.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

/// Directory entries sorted by name; unreadable directories are empty.
fn sorted_dir(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    v.sort();
    v
}

fn is_gguf(p: &Path) -> bool {
    p.extension()
        .is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
}

fn is_mmproj(p: &Path) -> bool {
    p.file_name()
        .is_some_and(|n| n.to_string_lossy().to_ascii_lowercase().contains("mmproj"))
}

/// Skip non-first parts of split GGUFs; the first part stands for the model.
fn is_later_split_part(p: &Path) -> bool {
    let name = p
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    match name.find("-of-") {
        Some(i) if i >= 5 => {
            let part = &name[i - 5..i];
            part.bytes().all(|b| b.is_ascii_digit()) && part != "00001"
        }
        _ => false,
    }
}

/// A directory holding an HF model: `config.json` plus at least one `.safetensors`, or a
/// diffusers pipeline (`model_index.json`), listed so the scan can say it is unsupported.
fn is_hf_model_dir(dir: &Path) -> bool {
    if !dir.join("config.json").exists() && dir.join("model_index.json").exists() {
        return true;
    }
    dir.join("config.json").exists()
        && sorted_dir(dir)
            .iter()
            .any(|p| p.extension().is_some_and(|x| x == "safetensors"))
}

/// The declared architecture when `config.json` names one that does not generate text
/// (encoders, embedding and classification models).
fn non_generative(dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let archs: Vec<&str> = v["architectures"]
        .as_array()?
        .iter()
        .filter_map(|a| a.as_str())
        .collect();
    let generative = archs.iter().any(|a| {
        a.ends_with("ForCausalLM")
            || a.ends_with("ForConditionalGeneration")
            || a.ends_with("LMHeadModel")
    });
    (!archs.is_empty() && !generative).then(|| archs.join(", "))
}

/// GGUF models in `dir` (not projectors, not later split parts) and an HF model if the
/// directory is one. `name_of` builds the entry name from a file name.
fn models_in_dir(
    dir: &Path,
    source: &Source,
    out: &mut Scan,
    hf_name: Option<String>,
    name_of: impl Fn(&str) -> String,
) {
    for p in sorted_dir(dir) {
        if !is_gguf(&p) || is_mmproj(&p) || is_later_split_part(&p) {
            continue;
        }
        if !p.exists() {
            out.issues.push(Issue {
                path: p.clone(),
                problem: "broken symlink (partial or deleted download)".into(),
            });
            continue;
        }
        let file = p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        out.entries
            .push(Entry::new(name_of(&file), p, source.clone(), None));
    }
    if let Some(name) = hf_name
        && is_hf_model_dir(dir)
    {
        // Sentence-transformers directories are embedding models: kept, whatever the
        // architecture; other non-generative ones (classifiers, bare encoders) are skipped.
        let embedding = loadmaster_model::safetensors::SENTENCE_TRANSFORMERS_MARKERS
            .iter()
            .any(|m| dir.join(m).exists());
        match non_generative(dir).filter(|_| !embedding) {
            Some(arch) => out.issues.push(Issue {
                path: dir.to_path_buf(),
                problem: format!(
                    "{arch} is neither a text-generation nor a sentence-transformers embedding model; skipped"
                ),
            }),
            None => out
                .entries
                .push(Entry::new(name, dir.to_path_buf(), source.clone(), None)),
        }
    }
}
