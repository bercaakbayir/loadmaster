//! Models in the Ollama registry, named `ollama://name[:tag]`, without the Ollama daemon:
//! the manifest (`/v2/<namespace>/<model>/manifests/<tag>`), the GGUF header of the model
//! layer by range request, and the small template and parameter layers whole. The
//! protocol is the OCI distribution one as Ollama's own client uses it; it is not a
//! documented public API (ADR 0023). Everything fetched is cached under the directory the
//! caller gives.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use loadmaster_model::gguf::Gguf;
use loadmaster_model::{Mmproj, ModelInfo, Source};
use serde::Serialize;

use crate::remote;

pub const DEFAULT_REGISTRY: &str = "https://registry.ollama.ai";
/// The website. The registry has no tag list (`/v2/.../tags/list` answers 404, checked
/// 2026-12-22); the site's tags page is the only place the tags of a model are listed.
const DEFAULT_SITE: &str = "https://ollama.com";
/// The only manifest shape this client reads.
const MANIFEST_TYPE: &str = "application/vnd.docker.distribution.manifest.v2+json";
pub const MODEL: &str = "application/vnd.ollama.image.model";
pub const PROJECTOR: &str = "application/vnd.ollama.image.projector";
pub const TEMPLATE: &str = "application/vnd.ollama.image.template";
pub const PARAMS: &str = "application/vnd.ollama.image.params";
const ADAPTER: &str = "application/vnd.ollama.image.adapter";
/// Layers of models in Ollama's own (safetensors) format, one per tensor.
const TENSOR: &str = "application/vnd.ollama.image.tensor";
/// How long a tag's manifest is trusted; a tag can be pushed again.
const MANIFEST_TTL: Duration = Duration::from_secs(24 * 3600);
/// A template or parameter layer larger than this is not one.
const SMALL_LIMIT: u64 = 4 << 20;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(
        "ollama://{0}: not in the Ollama registry; check the name and the tag on ollama.com/library"
    )]
    NotFound(String),
    #[error(
        "ollama://{0}: the registry asks for a login; private models are not supported, pull it with `ollama pull`"
    )]
    Private(String),
    #[error("{url}: the Ollama registry answered HTTP {status}")]
    Status { url: String, status: u16 },
    #[error("{url}: {reason}")]
    Http { url: String, reason: String },
    #[error(
        "ollama://{name}: a manifest this version of loadmaster does not understand ({reason}); the registry protocol is not a documented API and may have changed"
    )]
    Manifest { name: String, reason: String },
    #[error(
        "ollama://{name}: stock llama-server cannot load this model: {reason}. Run it with Ollama itself"
    )]
    NotGguf { name: String, reason: String },
    #[error(
        "ollama://{0}: only registry.ollama.ai models are supported (`name:tag` or `user/name:tag`)"
    )]
    OtherRegistry(String),
    #[error(
        "{url}: could not read the tag list ({reason}). ollama.com has no API for tags, and the page may have changed; look at {url} and name a tag: ollama://{name}:<tag>"
    )]
    Tags {
        name: String,
        url: String,
        reason: String,
    },
    #[error("ollama://{0}: not in the local cache and --offline was given")]
    Offline(String),
    #[error("cache {}: {reason}", path.display())]
    Cache { path: PathBuf, reason: String },
    #[error(transparent)]
    Model(#[from] loadmaster_model::Error),
}

/// `ollama://name[:tag]`, where the name can carry a namespace (`user/model`). The tag is
/// `latest` when none is given, as in Ollama.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spec {
    pub name: String,
    pub tag: String,
}

impl Spec {
    pub fn parse(s: &str) -> Option<Spec> {
        let rest = s.strip_prefix("ollama://")?;
        let (name, tag) = match rest.rsplit_once(':') {
            Some((n, t)) if !t.is_empty() && !t.contains('/') => (n, t),
            Some(_) => return None,
            None => (rest, "latest"),
        };
        // The parts become directories in the cache and in Ollama's store: no `..`.
        let part = |p: &str| {
            !p.is_empty()
                && !p.starts_with('.')
                && p.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        };
        if !part(tag) || !name.split('/').all(part) {
            return None;
        }
        // `library/llama3.2` is `llama3.2`, as `ollama list` shows it.
        let name = match name.strip_prefix("library/") {
            Some(n) if !n.contains('/') => n,
            _ => name,
        };
        Some(Spec {
            name: name.to_owned(),
            tag: tag.to_owned(),
        })
    }

    /// `name:tag`, as `ollama list` and `loadmaster scan` show it.
    pub fn display(&self) -> String {
        format!("{}:{}", self.name, self.tag)
    }

    /// `<namespace>/<model>` in the registry: library models live under `library`.
    pub fn repository(&self) -> Result<String, Error> {
        match self.name.split('/').count() {
            1 => Ok(format!("library/{}", self.name)),
            2 => Ok(self.name.clone()),
            _ => Err(Error::OtherRegistry(self.display())),
        }
    }
}

/// One layer of a manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Layer {
    pub media_type: String,
    /// `sha256:<hex>`.
    pub digest: String,
    pub size: u64,
}

impl Layer {
    /// The hex part of the digest.
    pub fn hex(&self) -> &str {
        self.digest.strip_prefix("sha256:").unwrap_or(&self.digest)
    }
}

/// A model manifest: the layers, the config blob, and the bytes as the registry sent them
/// (a pull writes those to the store unchanged).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    pub layers: Vec<Layer>,
    pub config: Option<Layer>,
    pub raw: Vec<u8>,
}

impl Manifest {
    /// Parse a schema 2 manifest. Anything else is an error: a guess could plan the wrong
    /// file.
    pub fn parse(name: &str, raw: &[u8]) -> Result<Manifest, Error> {
        let bad = |reason: String| Error::Manifest {
            name: name.to_owned(),
            reason,
        };
        let v: serde_json::Value =
            serde_json::from_slice(raw).map_err(|e| bad(format!("not JSON: {e}")))?;
        if v["schemaVersion"].as_u64() != Some(2) {
            return Err(bad(format!("schemaVersion is {}", v["schemaVersion"])));
        }
        if let Some(t) = v["mediaType"].as_str()
            && t != MANIFEST_TYPE
        {
            return Err(bad(format!("mediaType is `{t}`")));
        }
        let layer = |l: &serde_json::Value, what: &str| -> Result<Layer, Error> {
            let field = |k: &str| {
                l[k].as_str()
                    .ok_or_else(|| bad(format!("{what} has no `{k}`")))
            };
            let digest = field("digest")?;
            let hex = digest.strip_prefix("sha256:").unwrap_or_default();
            if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(bad(format!("{what} digest `{digest}` is not a sha256")));
            }
            Ok(Layer {
                media_type: field("mediaType")?.to_owned(),
                digest: digest.to_owned(),
                size: l["size"]
                    .as_u64()
                    .ok_or_else(|| bad(format!("{what} has no `size`")))?,
            })
        };
        let layers = v["layers"]
            .as_array()
            .ok_or_else(|| bad("no `layers` list".into()))?
            .iter()
            .map(|l| layer(l, "a layer"))
            .collect::<Result<Vec<_>, _>>()?;
        if layers.iter().filter(|l| l.media_type == MODEL).count() > 1 {
            return Err(bad("more than one model layer".into()));
        }
        let config = match &v["config"] {
            serde_json::Value::Null => None,
            c => Some(layer(c, "the config")?),
        };
        Ok(Manifest {
            layers,
            config,
            raw: raw.to_vec(),
        })
    }

    pub fn layer(&self, media_type: &str) -> Option<&Layer> {
        self.layers.iter().find(|l| l.media_type == media_type)
    }

    /// Every blob a pull downloads: the layers, then the config. A digest is listed once.
    pub fn blobs(&self) -> Vec<&Layer> {
        let mut out: Vec<&Layer> = Vec::new();
        for l in self.layers.iter().chain(&self.config) {
            if !out.iter().any(|o| o.digest == l.digest) {
                out.push(l);
            }
        }
        out
    }

    pub fn total_bytes(&self) -> u64 {
        self.blobs().iter().map(|l| l.size).sum()
    }
}

/// What the registry says about a model, read without downloading its weights.
#[derive(Debug)]
pub struct Remote {
    /// The model as `plan` sees it, with the projector layer when the manifest has one.
    pub info: ModelInfo,
    pub manifest: Manifest,
    /// The template layer: a Go template that Ollama renders prompts with.
    pub template: Option<String>,
    /// The parameter layer (`stop`, `num_ctx`, `temperature`, ...).
    pub params: Option<serde_json::Value>,
    /// Why stock `llama-server` cannot load the model, when it cannot. The plan is still the
    /// memory estimate, but only Ollama runs the file.
    pub unloadable: Option<String>,
    /// Things `llama-server` will do differently from Ollama with this model.
    pub notes: Vec<String>,
}

pub struct Registry {
    http: reqwest::blocking::Client,
    /// For model blobs: no total timeout.
    download: reqwest::blocking::Client,
    endpoint: String,
    /// Where the tags page is: ollama.com for the real registry, else the endpoint itself.
    site: String,
    cache: PathBuf,
    offline: bool,
    /// Ollama's models directory. When given, a planned model's path is where a pull puts
    /// its blob, so the printed launch command works after `loadmaster pull`.
    store: Option<PathBuf>,
}

impl Registry {
    /// `endpoint` is [`DEFAULT_REGISTRY`] unless the caller overrides it; `cache` is where
    /// manifests and headers go.
    pub fn new(endpoint: &str, cache: PathBuf, offline: bool) -> Self {
        let client = |timeout: Option<Duration>| {
            reqwest::blocking::Client::builder()
                .timeout(timeout)
                .connect_timeout(Duration::from_secs(30))
                .user_agent(concat!("loadmaster/", env!("CARGO_PKG_VERSION")))
                .build()
                .expect("default client")
        };
        Registry {
            http: client(Some(Duration::from_secs(60))),
            download: client(None),
            site: if endpoint.trim_end_matches('/') == DEFAULT_REGISTRY {
                DEFAULT_SITE.to_owned()
            } else {
                endpoint.trim_end_matches('/').to_owned()
            },
            endpoint: endpoint.trim_end_matches('/').to_owned(),
            cache,
            offline,
            store: None,
        }
    }

    pub fn with_store(mut self, root: Option<PathBuf>) -> Self {
        self.store = root;
        self
    }

    fn send(
        &self,
        client: &reqwest::blocking::Client,
        spec: &Spec,
        url: &str,
        range: Option<String>,
    ) -> Result<reqwest::blocking::Response, Error> {
        let mut req = client
            .get(url)
            .header(reqwest::header::ACCEPT, MANIFEST_TYPE);
        if let Some(r) = range {
            req = req.header(reqwest::header::RANGE, r);
        }
        let resp = req.send().map_err(|e| Error::Http {
            url: url.to_owned(),
            reason: e.to_string(),
        })?;
        match resp.status().as_u16() {
            200..=299 => Ok(resp),
            401 | 403 => Err(Error::Private(spec.display())),
            404 => Err(Error::NotFound(spec.display())),
            status => Err(Error::Status {
                url: url.to_owned(),
                status,
            }),
        }
    }

    fn blob_url(&self, spec: &Spec, digest: &str) -> Result<String, Error> {
        Ok(format!(
            "{}/v2/{}/blobs/{digest}",
            self.endpoint,
            spec.repository()?
        ))
    }

    fn read_cache(path: &Path, ttl: Option<Duration>) -> Option<Vec<u8>> {
        let meta = std::fs::metadata(path).ok()?;
        if let Some(ttl) = ttl {
            let age = SystemTime::now()
                .duration_since(meta.modified().ok()?)
                .unwrap_or_default();
            if age > ttl {
                return None;
            }
        }
        std::fs::read(path).ok()
    }

    fn write_cache(path: &Path, bytes: &[u8]) -> Result<(), Error> {
        let err = |e: std::io::Error| Error::Cache {
            path: path.to_owned(),
            reason: e.to_string(),
        };
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(err)?;
        }
        let tmp = path.with_extension("partial");
        std::fs::write(&tmp, bytes).map_err(err)?;
        std::fs::rename(&tmp, path).map_err(err)
    }

    /// The manifest of a tag. Cached for a day; with `fresh`, asked again (a pull must see
    /// the tag as it is now).
    pub fn manifest(&self, spec: &Spec, fresh: bool) -> Result<Manifest, Error> {
        let repo = spec.repository()?;
        let cached = self
            .cache
            .join("manifests")
            .join(&repo)
            .join(format!("{}.json", spec.tag));
        let ttl = if self.offline {
            None
        } else {
            Some(MANIFEST_TTL)
        };
        if (self.offline || !fresh)
            && let Some(raw) = Self::read_cache(&cached, ttl)
            && let Ok(m) = Manifest::parse(&spec.display(), &raw)
        {
            return Ok(m);
        }
        if self.offline {
            return Err(Error::Offline(spec.display()));
        }
        let url = format!("{}/v2/{repo}/manifests/{}", self.endpoint, spec.tag);
        let raw = self
            .send(&self.http, spec, &url, None)?
            .bytes()
            .map_err(|e| Error::Http {
                url: url.clone(),
                reason: e.to_string(),
            })?;
        let manifest = Manifest::parse(&spec.display(), &raw)?;
        Self::write_cache(&cached, &raw)?;
        Ok(manifest)
    }

    /// The tags of a model, in the order the site lists them, read from the links of its
    /// tags page (`href="/library/<model>:<tag>"`). Cached for a day.
    pub fn tags(&self, name: &str) -> Result<Vec<String>, Error> {
        let spec = Spec {
            name: name.to_owned(),
            tag: "latest".into(),
        };
        let repo = spec.repository()?;
        let cached = self.cache.join("tags").join(format!("{repo}.json"));
        let ttl = if self.offline {
            None
        } else {
            Some(MANIFEST_TTL)
        };
        if let Some(raw) = Self::read_cache(&cached, ttl)
            && let Ok(tags) = serde_json::from_slice::<Vec<String>>(&raw)
        {
            return Ok(tags);
        }
        if self.offline {
            return Err(Error::Offline(name.to_owned()));
        }
        let url = format!("{}/{repo}/tags", self.site);
        let bad = |reason: String| Error::Tags {
            name: name.to_owned(),
            url: url.clone(),
            reason,
        };
        let page = self
            .send(&self.http, &spec, &url, None)
            .map_err(|e| match e {
                Error::NotFound(n) => Error::NotFound(n.trim_end_matches(":latest").to_owned()),
                Error::Status { status, .. } => bad(format!("HTTP {status}")),
                e => e,
            })?
            .text()
            .map_err(|e| bad(e.to_string()))?;
        let tags = tags_in_page(&page, &repo);
        if tags.is_empty() {
            return Err(bad("the page lists no tags".into()));
        }
        Self::write_cache(&cached, &serde_json::to_vec(&tags).expect("serialisable"))?;
        Ok(tags)
    }

    /// Whether a tag is in the local Ollama store (its manifest is there).
    pub fn in_store(&self, spec: &Spec) -> bool {
        match (&self.store, spec.repository()) {
            (Some(root), Ok(repo)) => root
                .join("manifests/registry.ollama.ai")
                .join(repo)
                .join(&spec.tag)
                .is_file(),
            _ => false,
        }
    }

    /// The first `n` bytes of a blob (fewer if it is shorter).
    fn prefix(&self, spec: &Spec, url: &str, n: u64) -> Result<Vec<u8>, Error> {
        let resp = self.send(&self.http, spec, url, Some(format!("bytes=0-{}", n - 1)))?;
        let mut out = Vec::new();
        resp.take(n)
            .read_to_end(&mut out)
            .map_err(|e| Error::Http {
                url: url.to_owned(),
                reason: e.to_string(),
            })?;
        Ok(out)
    }

    /// The GGUF header of a layer, by growing range requests. Cached by digest, which never
    /// changes. `Ok(None)` when the blob is not a GGUF file.
    fn gguf_header(&self, spec: &Spec, layer: &Layer) -> Result<Option<Gguf>, Error> {
        let cached = self
            .cache
            .join("blobs")
            .join(format!("{}.header", layer.hex()));
        let bytes = match Self::read_cache(&cached, None) {
            Some(b) => b,
            None if self.offline => return Err(Error::Offline(spec.display())),
            None => {
                let url = self.blob_url(spec, &layer.digest)?;
                // The shared fetcher speaks the Hub's error type: carry ours through it.
                let mut failed = None;
                let fetched = remote::fetch_gguf_header(&url, |u, n| {
                    self.prefix(spec, u, n).map_err(|e| {
                        failed = Some(e);
                        remote::Error::Offline(String::new())
                    })
                });
                match (fetched, failed) {
                    (_, Some(e)) => return Err(e),
                    (Ok(b), None) => {
                        Self::write_cache(&cached, &b)?;
                        b
                    }
                    // Not a GGUF header, or one that never ends.
                    (Err(_), None) => return Ok(None),
                }
            }
        };
        let Ok(mut g) = Gguf::parse_bytes(&bytes) else {
            return Ok(None);
        };
        g.file_size = layer.size;
        Ok(Some(g))
    }

    /// A small layer whole (template, parameters). Cached by digest.
    fn small_blob(&self, spec: &Spec, layer: &Layer) -> Result<Vec<u8>, Error> {
        let cached = self.cache.join("blobs").join(layer.hex());
        if let Some(b) = Self::read_cache(&cached, None) {
            return Ok(b);
        }
        if self.offline {
            return Err(Error::Offline(spec.display()));
        }
        if layer.size > SMALL_LIMIT {
            return Err(Error::Manifest {
                name: spec.display(),
                reason: format!("a {} layer of {} bytes", layer.media_type, layer.size),
            });
        }
        let url = self.blob_url(spec, &layer.digest)?;
        let mut bytes = Vec::new();
        self.send(&self.http, spec, &url, None)?
            .take(SMALL_LIMIT)
            .read_to_end(&mut bytes)
            .map_err(|e| Error::Http {
                url,
                reason: e.to_string(),
            })?;
        Self::write_cache(&cached, &bytes)?;
        Ok(bytes)
    }

    /// A blob's bytes from `from` to its end, for a download, and whether the server
    /// honoured the range.
    pub fn stream(
        &self,
        spec: &Spec,
        digest: &str,
        from: u64,
    ) -> Result<(reqwest::blocking::Response, bool), Error> {
        let url = self.blob_url(spec, digest)?;
        let range = (from > 0).then(|| format!("bytes={from}-"));
        let resp = self.send(&self.download, spec, &url, range)?;
        let partial = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
        Ok((resp, partial))
    }

    /// Where a pull puts a blob in Ollama's store.
    fn blob_path(&self, layer: &Layer) -> Option<PathBuf> {
        self.store
            .as_ref()
            .map(|root| root.join("blobs").join(format!("sha256-{}", layer.hex())))
    }

    /// The model behind a tag, from its manifest and headers. `fresh` asks the registry for
    /// the manifest even when a cached one is young enough.
    pub fn open(&self, spec: &Spec, fresh: bool) -> Result<Remote, Error> {
        let name = spec.display();
        let manifest = self.manifest(spec, fresh)?;
        let Some(model) = manifest.layer(MODEL) else {
            let tensors = manifest
                .layers
                .iter()
                .filter(|l| l.media_type == TENSOR)
                .count();
            return Err(Error::NotGguf {
                name,
                reason: if tensors > 0 {
                    format!(
                        "it is stored as {tensors} tensor layers (Ollama's own format), not as a GGUF file"
                    )
                } else {
                    "its manifest has no model layer".into()
                },
            });
        };
        let Some(mut gguf) = self.gguf_header(spec, model)? else {
            return Err(Error::NotGguf {
                name,
                reason: "its model layer is not a GGUF file".into(),
            });
        };
        let display = PathBuf::from(format!("ollama://{name}"));
        gguf.path = self.blob_path(model).unwrap_or_else(|| display.clone());
        let mut info = ModelInfo::from_gguf_parts(&gguf.path, std::slice::from_ref(&gguf))?;
        info.source = Source::Ollama {
            name: name.clone(),
            digest: model.digest.clone(),
        };
        if info.name.is_none() {
            info.name = Some(name.clone());
        }

        let mut unloadable = embedded_encoder(&gguf);
        let mut notes = Vec::new();
        if let Some(layer) = manifest.layer(PROJECTOR) {
            let path = self.blob_path(layer).unwrap_or_else(|| display.clone());
            match self.gguf_header(spec, layer)? {
                Some(g) => match Mmproj::from_gguf(&g, &path) {
                    Ok(m) => info.mmproj = Some(m),
                    Err(e) => notes.push(format!(
                        "the projector layer is not one loadmaster can size ({e}); the plan leaves it out"
                    )),
                },
                None => {
                    unloadable.get_or_insert_with(|| "its projector layer is not a GGUF file".into());
                }
            }
        }
        if manifest.layer(ADAPTER).is_some() {
            notes.push(
                "the manifest has a LoRA adapter layer: Ollama applies it, the plan and the launch command cover the base model only".into(),
            );
        }

        let text = |media: &str| -> Result<Option<String>, Error> {
            manifest
                .layer(media)
                .map(|l| {
                    self.small_blob(spec, l)
                        .map(|b| String::from_utf8_lossy(&b).into_owned())
                })
                .transpose()
        };
        let template = text(TEMPLATE)?;
        let params = match text(PARAMS)? {
            Some(p) => Some(serde_json::from_str(&p).map_err(|e| Error::Manifest {
                name: name.clone(),
                reason: format!("the parameter layer is not JSON: {e}"),
            })?),
            None => None,
        };
        if let Some(t) = &template
            && let Some(note) =
                template_difference(t, info.chat_template.as_ref().map(|c| c.source.as_str()))
        {
            notes.push(note);
        }
        if let Some(note) = params.as_ref().and_then(params_note) {
            notes.push(note);
        }
        Ok(Remote {
            info,
            manifest,
            template,
            params,
            unloadable,
            notes,
        })
    }
}

/// The tags linked from a tags page: `href="/<repository>:<tag>"`, each once, in page order.
fn tags_in_page(page: &str, repo: &str) -> Vec<String> {
    let needle = format!("href=\"/{repo}:");
    let mut out: Vec<String> = Vec::new();
    for (i, _) in page.match_indices(&needle) {
        let rest = &page[i + needle.len()..];
        let Some(end) = rest.find('"') else { continue };
        let tag = &rest[..end];
        let ok = !tag.is_empty()
            && tag.len() <= 128
            && tag
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
        if ok && !out.iter().any(|t| t == tag) {
            out.push(tag.to_owned());
        }
    }
    out
}

/// Models built for Ollama's own engine keep the vision or audio encoder inside the model
/// file (`v.*`, `mm.*` or `a.*` tensors next to the language model's). llama.cpp reads the
/// encoder from a separate projector file and rejects the extra tensors.
fn embedded_encoder(g: &Gguf) -> Option<String> {
    let n = g
        .tensors
        .iter()
        .filter(|t| ["v.", "mm.", "a."].iter().any(|p| t.name.starts_with(p)))
        .count();
    (n > 0).then(|| {
        format!(
            "the vision or audio encoder is inside the model file ({n} encoder tensors), which is Ollama's own layout; llama.cpp needs the encoder as a separate projector file"
        )
    })
}

/// Begin and end of text. A Go template writes them out; a Jinja template says `bos_token`,
/// so they would always look like a difference.
const BOS_EOS: [&str; 7] = [
    "<s>",
    "</s>",
    "<bos>",
    "<eos>",
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|endoftext|>",
];

/// The special tokens a prompt template writes: `<|im_start|>`, `<start_of_turn>`,
/// `[INST]`. A Go template has them in its text and a Jinja template in string literals,
/// so both are scanned whole; a Go and a Jinja template for the same prompt format give
/// the same set.
fn markers(template: &str) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    let text = template;
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        let close = match b {
            b'<' => b'>',
            b'[' => b']',
            _ => continue,
        };
        let Some(len) = bytes[i + 1..].iter().take(40).position(|&c| c == close) else {
            continue;
        };
        let inner = &text[i + 1..i + 1 + len];
        let body = inner.trim_matches('|').trim_start_matches('/');
        let word = !body.is_empty()
            && body
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-');
        // `[INST]` is upper case; `[0]` or `[tool]` in running text is not a marker.
        let upper = body.bytes().all(|c| c.is_ascii_uppercase() || c == b'_');
        let marker = format!("{}{inner}{}", b as char, close as char);
        if word && (b == b'<' || upper) && !BOS_EOS.contains(&marker.as_str()) {
            out.insert(marker);
        }
    }
    out
}

/// Ollama renders prompts with the template layer (a Go template); `llama-server` uses the
/// Jinja template in the GGUF. The two are different languages, so they are compared by
/// the special tokens they write. `Some` when Ollama's template writes a token the GGUF's
/// does not, or when one side has no chat format at all.
fn template_difference(ollama: &str, gguf: Option<&str>) -> Option<String> {
    let theirs = markers(ollama);
    let Some(gguf) = gguf else {
        return (!theirs.is_empty()).then(|| {
            "the GGUF has no chat template, and Ollama's template layer does not reach llama-server: pass `--chat-template` or `--chat-template-file` to llama-server".to_owned()
        });
    };
    let ours = markers(gguf);
    let only_theirs: Vec<&str> = theirs.difference(&ours).map(String::as_str).collect();
    if theirs.is_empty() && !ours.is_empty() {
        return Some(
            "Ollama's template layer passes the prompt through with no chat format, but the GGUF has a chat template that llama-server will apply".into(),
        );
    }
    (!only_theirs.is_empty()).then(|| {
        format!(
            "Ollama's template layer differs from the chat template in the GGUF: it writes {} and the GGUF's template does not. llama-server uses the GGUF's template, so prompts will not look as they do in Ollama",
            only_theirs.join(", ")
        )
    })
}

/// The parameters Ollama sends with every request, which the launch command does not carry.
fn params_note(params: &serde_json::Value) -> Option<String> {
    let map = params.as_object()?;
    let shown: Vec<String> = [
        "num_ctx",
        "stop",
        "temperature",
        "top_p",
        "top_k",
        "repeat_penalty",
    ]
    .iter()
    .filter_map(|k| map.get(*k).map(|v| format!("{k}={v}")))
    .collect();
    (!shown.is_empty()).then(|| {
        format!(
            "Ollama's parameter layer sets {}; llama-server does not read it, so set these in the request or on the command line",
            shown.join(", ")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_name_and_tag() {
        let spec = |name: &str, tag: &str| {
            Some(Spec {
                name: name.into(),
                tag: tag.into(),
            })
        };
        assert_eq!(Spec::parse("ollama://llama3.2:1b"), spec("llama3.2", "1b"));
        assert_eq!(Spec::parse("ollama://llama3.2"), spec("llama3.2", "latest"));
        assert_eq!(
            Spec::parse("ollama://user/model:q4_k_m"),
            spec("user/model", "q4_k_m")
        );
        for bad in ["llama3.2:1b", "hf://org/repo", "ollama://", "ollama://:1b"] {
            assert_eq!(Spec::parse(bad), None, "{bad}");
        }
        assert_eq!(Spec::parse("ollama://name:"), None);
        assert_eq!(Spec::parse("ollama://user//model"), None);
        assert_eq!(
            Spec::parse("ollama://library/llama3.2:1b"),
            spec("llama3.2", "1b")
        );
        for bad in ["ollama://m:..", "ollama://../m:1b", "ollama://m:a b"] {
            assert_eq!(Spec::parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn library_and_namespaced_names_map_to_repositories() {
        let repo = |s: &str| Spec::parse(s).unwrap().repository();
        assert_eq!(repo("ollama://llama3.2:3b").unwrap(), "library/llama3.2");
        assert_eq!(repo("ollama://user/model:tag").unwrap(), "user/model");
        let err = repo("ollama://host.example/user/model:tag").unwrap_err();
        assert!(matches!(err, Error::OtherRegistry(_)), "{err}");
    }

    #[test]
    fn only_schema_2_manifests_with_sha256_layers_parse() {
        let digest = format!("sha256:{}", "ab".repeat(32));
        let good = serde_json::json!({
            "schemaVersion": 2,
            "mediaType": MANIFEST_TYPE,
            "config": {"mediaType": "application/vnd.docker.container.image.v1+json",
                       "digest": digest, "size": 10},
            "layers": [{"mediaType": MODEL, "digest": digest, "size": 100},
                       {"mediaType": TEMPLATE, "digest": format!("sha256:{}", "cd".repeat(32)), "size": 5}],
        });
        let m = Manifest::parse("m:1", good.to_string().as_bytes()).unwrap();
        assert_eq!(m.layer(MODEL).unwrap().size, 100);
        // The config shares the model's digest here: one blob, not two.
        assert_eq!(m.blobs().len(), 2);
        assert_eq!(m.total_bytes(), 105);

        let broken = |edit: &dyn Fn(&mut serde_json::Value)| {
            let mut v = good.clone();
            edit(&mut v);
            Manifest::parse("m:1", v.to_string().as_bytes())
                .unwrap_err()
                .to_string()
        };
        assert!(broken(&|v| v["schemaVersion"] = 1.into()).contains("schemaVersion is 1"));
        assert!(
            broken(&|v| v["mediaType"] = "application/vnd.oci.image.index.v1+json".into())
                .contains("mediaType")
        );
        assert!(broken(&|v| v["layers"] = serde_json::Value::Null).contains("no `layers`"));
        assert!(broken(&|v| v["layers"][0]["digest"] = "md5:abc".into()).contains("not a sha256"));
        assert!(
            broken(&|v| {
                v["layers"][0].as_object_mut().unwrap().remove("size");
            })
            .contains("no `size`")
        );
        assert!(
            broken(&|v| v["layers"][1]["mediaType"] = MODEL.into())
                .contains("more than one model layer")
        );
        let err = Manifest::parse("m:1", b"<html>").unwrap_err().to_string();
        assert!(
            err.contains("not JSON") && err.contains("may have changed"),
            "{err}"
        );
    }

    #[test]
    fn templates_are_compared_by_the_tokens_they_write() {
        let go = "{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n<|im_start|>assistant\n";
        let jinja = "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>' + '\n' }}{% endfor %}<|im_start|>assistant\n";
        // The Jinja template writes its tokens inside `{{ }}`; they are still found.
        assert_eq!(markers(jinja), markers(go));
        assert!(markers("<s>[INST] {{ .Prompt }} [/INST]</s>").len() == 2);
        assert_eq!(
            markers(go),
            ["<|im_end|>", "<|im_start|>"].map(String::from).into()
        );
        assert!(markers("{{ a[0] }} [tool] x < y > z").is_empty());
        assert_eq!(template_difference(go, Some(jinja)), None);

        let llama = "[INST] {{ .Prompt }} [/INST]";
        let note = template_difference(llama, Some(jinja)).unwrap();
        assert!(
            note.contains("[/INST], [INST]") && note.contains("differs"),
            "{note}"
        );
        let note = template_difference(go, None).unwrap();
        assert!(note.contains("no chat template"), "{note}");
        let note = template_difference("{{ .Prompt }}", Some(jinja)).unwrap();
        assert!(note.contains("no chat format"), "{note}");
        assert_eq!(template_difference("{{ .Prompt }}", None), None);
    }

    #[test]
    fn tags_come_from_the_links_of_the_tags_page() {
        let page = r#"<a href="/library/llama3.2:1b" class="x">1b</a>
            <a href="/library/llama3.2:1b">again</a>
            <a href="/library/llama3.2:3b-instruct-q4_K_M">..</a>
            <a href="/library/llama3.2">no tag</a>
            <a href="/library/llama3.2:bad tag">..</a>
            <a href="/library/other:7b">another model</a>"#;
        assert_eq!(
            tags_in_page(page, "library/llama3.2"),
            ["1b", "3b-instruct-q4_K_M"]
        );
        assert!(tags_in_page("<html></html>", "library/llama3.2").is_empty());
    }

    #[test]
    fn parameters_are_named_when_the_layer_sets_some() {
        let p = serde_json::json!({"stop": ["<|im_end|>"], "num_ctx": 8192, "other": 1});
        let note = params_note(&p).unwrap();
        assert!(
            note.contains("num_ctx=8192, stop=[\"<|im_end|>\"]"),
            "{note}"
        );
        assert_eq!(params_note(&serde_json::json!({"other": 1})), None);
    }
}
