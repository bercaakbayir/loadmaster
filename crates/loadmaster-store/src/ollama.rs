//! Ollama store: `manifests/<host>/<namespace>/<model>/<tag>` JSON manifests naming
//! `blobs/sha256-<hex>` layers. The model layer is a GGUF; a projector layer, if present,
//! is the vision projector.

use std::path::{Path, PathBuf};

use loadmaster_model::Source;
use serde_json::Value;

use crate::{Entry, Issue, Scan, sorted_dir};

const MODEL: &str = "application/vnd.ollama.image.model";
const PROJECTOR: &str = "application/vnd.ollama.image.projector";

/// One manifest: a tag that Ollama lists.
pub(crate) struct Tag {
    /// As [`crate::Entry::name`]: `llama3.2:1b`, `user/model:tag`.
    pub(crate) name: String,
    pub(crate) manifest: PathBuf,
}

/// Every tag of the store, in the order of the directories. Hidden files are no tags: a
/// manifest that `pull` still writes, or what a file manager leaves.
pub(crate) fn tags(root: &Path) -> Vec<Tag> {
    let name_of = |p: &Path| {
        p.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    let mut out = Vec::new();
    for host in sorted_dir(&root.join("manifests")) {
        for ns in sorted_dir(&host) {
            for model in sorted_dir(&ns) {
                for manifest in sorted_dir(&model) {
                    let tag = name_of(&manifest);
                    if tag.starts_with('.') {
                        continue;
                    }
                    let model = name_of(&model);
                    let name = match (name_of(&host).as_str(), name_of(&ns).as_str()) {
                        ("registry.ollama.ai", "library") => format!("{model}:{tag}"),
                        ("registry.ollama.ai", ns) => format!("{ns}/{model}:{tag}"),
                        (host, ns) => format!("{host}/{ns}/{model}:{tag}"),
                    };
                    out.push(Tag { name, manifest });
                }
            }
        }
    }
    out
}

/// The blobs on disk that a manifest names: every layer and the config. An error when the
/// manifest cannot be read, because then nobody knows which blobs it needs.
pub(crate) fn blobs(root: &Path, manifest: &Path) -> Result<Vec<PathBuf>, String> {
    let text = std::fs::read_to_string(manifest).map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let layers = v["layers"].as_array().into_iter().flatten();
    let old = v["fsLayers"].as_array().into_iter().flatten();
    let digests: Vec<&str> = layers
        .chain([&v["config"]])
        .filter_map(|l| l["digest"].as_str())
        .chain(old.filter_map(|l| l["blobSum"].as_str()))
        .collect();
    if digests.is_empty() {
        return Err("it names no blobs".into());
    }
    let mut out: Vec<PathBuf> = digests.iter().filter_map(|d| blob(root, d)).collect();
    out.sort();
    out.dedup();
    Ok(out)
}

pub fn scan(root: &Path, out: &mut Scan) {
    for tag in tags(root) {
        manifest(root, &tag.manifest, tag.name, out);
    }
}

/// Blob path for a digest. Current Ollama writes `sha256-<hex>`; old versions `sha256:<hex>`.
fn blob(root: &Path, digest: &str) -> Option<PathBuf> {
    let dash = root.join("blobs").join(digest.replacen(':', "-", 1));
    if dash.exists() {
        return Some(dash);
    }
    let colon = root.join("blobs").join(digest);
    colon.exists().then_some(colon)
}

fn manifest(root: &Path, path: &Path, name: String, out: &mut Scan) {
    let issue = |problem: String| Issue {
        path: path.to_path_buf(),
        problem,
    };
    let v: Value = match std::fs::read_to_string(path).map(|t| serde_json::from_str(&t)) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return out.issues.push(issue(format!("manifest is not JSON: {e}"))),
        Err(e) => return out.issues.push(issue(format!("unreadable manifest: {e}"))),
    };
    // Schema 2 (current): `layers[].mediaType/digest`. Schema 1 (early Ollama) used
    // `fsLayers[].blobSum` without media types; the first GGUF blob is the model.
    let layers: Vec<(String, String)> = if let Some(layers) = v["layers"].as_array() {
        layers
            .iter()
            .filter_map(|l| {
                Some((
                    l["mediaType"].as_str()?.to_owned(),
                    l["digest"].as_str()?.to_owned(),
                ))
            })
            .collect()
    } else if let Some(fs) = v["fsLayers"].as_array() {
        fs.iter()
            .filter_map(|l| l["blobSum"].as_str())
            .filter(|d| blob(root, d).is_some_and(|p| is_gguf_blob(&p)))
            .take(1)
            .map(|d| (MODEL.to_owned(), d.to_owned()))
            .collect()
    } else {
        return out.issues.push(issue("manifest has no layers".into()));
    };
    let Some((_, digest)) = layers.iter().find(|(t, _)| t == MODEL) else {
        return; // embedding-only or adapter manifests have no model layer
    };
    let Some(model_blob) = blob(root, digest) else {
        return out.issues.push(issue(format!(
            "model blob {digest} is missing (partial pull?)"
        )));
    };
    let projector = layers
        .iter()
        .find(|(t, _)| t == PROJECTOR)
        .and_then(|(_, d)| blob(root, d));
    let source = Source::Ollama {
        name: name.clone(),
        digest: digest.clone(),
    };
    out.entries
        .push(Entry::new(name, model_blob, source, projector));
}

fn is_gguf_blob(p: &Path) -> bool {
    use std::io::Read;
    let mut magic = [0u8; 4];
    std::fs::File::open(p)
        .and_then(|mut f| f.read_exact(&mut magic))
        .is_ok()
        && &magic == b"GGUF"
}
