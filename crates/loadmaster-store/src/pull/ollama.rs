//! Pull a model from the Ollama registry into Ollama's own store, in the layout the Ollama
//! daemon writes and `loadmaster scan` reads: `blobs/sha256-<hex>` for every layer and the
//! config, then `manifests/registry.ollama.ai/<namespace>/<model>/<tag>` with the manifest
//! as the registry sent it. The manifest is written last, so a model is listed only when
//! all of it is there.

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use serde::Serialize;

use super::{Blob, Body, Error, Status, fetch_blob};
use crate::remote_ollama::{Manifest, Registry, Spec};

/// One blob after a pull.
#[derive(Debug, Clone, Serialize)]
pub struct Pulled {
    pub digest: String,
    pub media_type: String,
    pub size_bytes: u64,
    pub status: Status,
    pub path: PathBuf,
}

/// A layer's kind for messages: `model`, `template`, `projector`; the config is `config`.
pub fn layer_kind(media_type: &str) -> &str {
    media_type
        .strip_prefix("application/vnd.ollama.image.")
        .unwrap_or("config")
}

/// Where a blob is in the store, whether or not it is there.
pub fn blob_path(root: &Path, hex: &str) -> PathBuf {
    root.join("blobs").join(format!("sha256-{hex}"))
}

/// Where a tag's manifest is in the store.
pub fn manifest_path(root: &Path, spec: &Spec) -> Result<PathBuf, Error> {
    Ok(root
        .join("manifests/registry.ollama.ai")
        .join(spec.repository()?)
        .join(&spec.tag))
}

/// Download every blob of `manifest` into the store at `root`, then write the manifest.
/// A blob that is already there is not downloaded again. `progress(index, bytes_on_disk)`
/// reports the blob being written, in the order of [`Manifest::blobs`], and can stop the pull.
pub fn pull(
    registry: &Registry,
    root: &Path,
    spec: &Spec,
    manifest: &Manifest,
    progress: &mut dyn FnMut(usize, u64) -> ControlFlow<()>,
) -> Result<Vec<Pulled>, Error> {
    let mut out = Vec::new();
    for (i, layer) in manifest.blobs().into_iter().enumerate() {
        let dest = blob_path(root, layer.hex());
        let kind = layer_kind(&layer.media_type);
        let name = format!("{} {kind} layer {}", spec.display(), &layer.hex()[..12]);
        let status = fetch_blob(
            &Blob {
                name: &name,
                dest: &dest,
                size: layer.size,
                sha256: Some(layer.hex()),
            },
            &mut |from| {
                let (resp, partial) = registry.stream(spec, &layer.digest, from)?;
                Ok(Body {
                    reader: Box::new(resp),
                    partial,
                })
            },
            &mut |done| progress(i, done),
        )?;
        out.push(Pulled {
            digest: layer.digest.clone(),
            media_type: layer.media_type.clone(),
            size_bytes: layer.size,
            status,
            path: dest,
        });
    }
    let path = manifest_path(root, spec)?;
    let io = |p: &Path| {
        let p = p.to_owned();
        move |e: std::io::Error| Error::Io {
            path: p,
            reason: e.to_string(),
        }
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(io(dir))?;
    }
    // Write then rename: Ollama never reads half a manifest.
    let tmp = path.with_file_name(format!(".{}.partial", spec.tag));
    std::fs::write(&tmp, &manifest.raw).map_err(io(&tmp))?;
    std::fs::rename(&tmp, &path).map_err(io(&path))?;
    Ok(out)
}
