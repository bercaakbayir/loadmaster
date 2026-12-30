//! A fake Ollama registry for tests: manifests and blobs over HTTP on a free local port,
//! with `Range`, a redirect to "storage" as the real registry does, and a request log.
//! Shared by the store's tests and the CLI's (`#[path]`), so no test touches the network.
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::{Arc, Mutex};

use loadmaster_model::gguf::writer::GgufWriter;
use loadmaster_model::gguf::{GgmlType, Value};
use sha2::{Digest, Sha256};

pub const MODEL: &str = "application/vnd.ollama.image.model";
pub const PROJECTOR: &str = "application/vnd.ollama.image.projector";
pub const TEMPLATE: &str = "application/vnd.ollama.image.template";
pub const PARAMS: &str = "application/vnd.ollama.image.params";
pub const LICENSE: &str = "application/vnd.ollama.image.license";
pub const TENSOR: &str = "application/vnd.ollama.image.tensor";

pub const CHATML: &str = "{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n<|im_start|>assistant\n";

pub fn fixture(rel: &str) -> Vec<u8> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/gguf");
    std::fs::read(root.join(rel)).unwrap()
}

pub fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

pub fn digest(bytes: &[u8]) -> String {
    format!("sha256:{}", sha(bytes))
}

/// What a tag answers with.
pub enum Tag {
    /// Layers as `(media type, bytes)`; the manifest is built from them.
    Layers(Vec<(&'static str, Vec<u8>)>),
    /// These bytes as the manifest, whatever they are.
    Raw(Vec<u8>),
    /// An HTTP status and nothing else.
    Status(&'static str),
}

#[derive(Default)]
pub struct Registry {
    /// `<namespace>/<model>:<tag>`.
    pub tags: HashMap<String, Tag>,
    /// Every request: `<target> <range or ->`.
    pub log: Mutex<Vec<String>>,
    /// Digests (hex) whose next whole download is cut off half way.
    pub cut: Mutex<HashSet<String>>,
}

impl Registry {
    pub fn add(&mut self, name: &str, layers: Vec<(&'static str, Vec<u8>)>) {
        self.tags.insert(name.to_owned(), Tag::Layers(layers));
    }

    /// The config blob of a tag built from layers: small JSON, as in the real registry.
    pub fn config(name: &str) -> Vec<u8> {
        format!(r#"{{"model_format":"gguf","name":"{name}"}}"#).into_bytes()
    }

    pub fn manifest(name: &str, layers: &[(&'static str, Vec<u8>)]) -> Vec<u8> {
        let config = Self::config(name);
        let layers: Vec<_> = layers
            .iter()
            .map(|(media, bytes)| {
                serde_json::json!({"mediaType": media, "digest": digest(bytes), "size": bytes.len()})
            })
            .collect();
        serde_json::to_vec(&serde_json::json!({
            "schemaVersion": 2,
            "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
            "config": {"mediaType": "application/vnd.docker.container.image.v1+json",
                       "digest": digest(&config), "size": config.len()},
            "layers": layers,
        }))
        .unwrap()
    }

    fn blob(&self, hex: &str) -> Option<Vec<u8>> {
        self.tags.iter().find_map(|(name, tag)| {
            let Tag::Layers(layers) = tag else {
                return None;
            };
            let config = Self::config(name);
            layers
                .iter()
                .map(|(_, b)| b)
                .chain(std::iter::once(&config))
                .find(|b| sha(b) == hex)
                .cloned()
        })
    }

    /// Requests for a blob, by the hex of its digest.
    pub fn requests_for(&self, hex: &str) -> Vec<String> {
        self.log
            .lock()
            .unwrap()
            .iter()
            .filter(|l| l.starts_with("/storage/") && l.contains(hex))
            .cloned()
            .collect()
    }

    /// Whole-blob downloads (an open-ended range, or none) of a digest.
    pub fn downloads_of(&self, hex: &str) -> Vec<String> {
        self.requests_for(hex)
            .into_iter()
            .filter(|l| l.ends_with('-'))
            .collect()
    }
}

/// A tiny model with a vision encoder inside the model file, the way Ollama's own engine
/// stores it.
pub fn embedded_vision_model() -> Vec<u8> {
    let mut w = GgufWriter::new();
    w.kv("general.architecture", Value::String("llama".into()));
    w.kv("llama.block_count", Value::U32(2));
    w.kv("llama.context_length", Value::U32(4096));
    w.kv("llama.embedding_length", Value::U32(256));
    w.kv("llama.attention.head_count", Value::U32(4));
    for (name, dims) in [
        ("token_embd.weight", [256u64, 1000]),
        ("blk.0.attn_q.weight", [256, 256]),
        ("blk.1.attn_q.weight", [256, 256]),
        ("output.weight", [256, 1000]),
        ("v.patch_embd.weight", [256, 196]),
        ("mm.input_projection.weight", [256, 256]),
    ] {
        w.tensor(name, &dims, GgmlType::F16);
    }
    w.finish_with_data()
}

/// The models every test file gets: a library model, a namespaced one, a vision model with
/// a projector layer, and the ones that must be refused or reported.
pub fn registry() -> Registry {
    let mut r = Registry::default();
    let qwen = fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
    let params = br#"{"stop":["<|im_end|>"],"num_ctx":8192}"#.to_vec();
    r.add(
        "library/qwen3:8b",
        vec![
            (MODEL, qwen.clone()),
            (TEMPLATE, CHATML.as_bytes().to_vec()),
            (LICENSE, b"Apache 2.0".to_vec()),
            (PARAMS, params),
        ],
    );
    // The same model under a user's namespace, with a template for another prompt format.
    r.add(
        "someone/qwen3-inst:latest",
        vec![
            (MODEL, qwen.clone()),
            (TEMPLATE, b"[INST] {{ .Prompt }} [/INST]".to_vec()),
        ],
    );
    r.add(
        "library/gemma3:12b",
        vec![
            (MODEL, fixture("gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf")),
            (
                PROJECTOR,
                fixture("gemma-3-12b/mmproj-gemma-3-12b-it-F16.gguf"),
            ),
        ],
    );
    r.add(
        "library/newvision:latest",
        vec![(MODEL, embedded_vision_model())],
    );
    r.add(
        "library/tensors:latest",
        vec![(TENSOR, vec![1; 64]), (TENSOR, vec![2; 64])],
    );
    r.add("library/notgguf:latest", vec![(MODEL, vec![9; 4096])]);
    r.tags.insert(
        "library/schema1:latest".into(),
        Tag::Raw(br#"{"schemaVersion":1,"fsLayers":[]}"#.to_vec()),
    );
    r.tags.insert(
        "library/html:latest".into(),
        Tag::Raw(b"<html>maintenance</html>".to_vec()),
    );
    r.tags.insert(
        "library/down:latest".into(),
        Tag::Status("503 Service Unavailable"),
    );
    r.tags.insert(
        "library/private:latest".into(),
        Tag::Status("401 Unauthorized"),
    );
    r
}

fn respond(mut stream: std::net::TcpStream, reg: &Registry, base: &str) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let target = line.split_whitespace().nth(1).unwrap_or("/").to_owned();
    let mut range = None;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap() == 0 || h == "\r\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':')
            && k.eq_ignore_ascii_case("range")
        {
            range = Some(v.trim().to_owned());
        }
    }
    reg.log
        .lock()
        .unwrap()
        .push(format!("{target} {}", range.as_deref().unwrap_or("-")));
    // `sent` bytes of a body that claims to be `body.len()` long: a cut connection.
    let mut send = |status: &str, extra: &str, body: &[u8], sent: usize| {
        let _ = write!(
            stream,
            "HTTP/1.1 {status}\r\n{extra}content-length: {}\r\nconnection: close\r\n\r\n",
            body.len()
        );
        let _ = stream.write_all(&body[..sent]);
    };
    if let Some(hex) = target.strip_prefix("/storage/") {
        let Some(bytes) = reg.blob(hex) else {
            return send("404 Not Found", "", b"", 0);
        };
        let parsed = range
            .as_deref()
            .and_then(|r| r.strip_prefix("bytes="))
            .and_then(|r| r.split_once('-'))
            .map(|(a, b)| {
                let a: usize = a.parse().unwrap();
                let b = b.parse::<usize>().map_or(bytes.len(), |b| b + 1);
                (a.min(bytes.len()), b.min(bytes.len()))
            });
        let (a, b) = parsed.unwrap_or((0, bytes.len()));
        let body = &bytes[a..b];
        let whole = range.as_deref().is_none_or(|r| r.ends_with('-'));
        let cut = whole && reg.cut.lock().unwrap().remove(hex);
        let sent = if cut { body.len() / 2 } else { body.len() };
        let status = if parsed.is_some() {
            "206 Partial Content"
        } else {
            "200 OK"
        };
        return send(status, "", body, sent);
    }
    // The site's tags page: `/<namespace>/<model>/tags`, with a link per tag.
    if let Some(repo) = target
        .strip_suffix("/tags")
        .map(|t| t.trim_start_matches('/'))
    {
        let mut tags: Vec<&String> = reg
            .tags
            .keys()
            .filter(|t| t.rsplit_once(':').is_some_and(|(r, _)| r == repo))
            .collect();
        tags.sort();
        if tags.is_empty() {
            return send("404 Not Found", "", b"", 0);
        }
        let page: String = tags
            .iter()
            .map(|t| format!("<a href=\"/{t}\">x</a>\n"))
            .collect();
        return send("200 OK", "", page.as_bytes(), page.len());
    }
    // `/v2/<namespace>/<model>/<manifests|blobs>/<tag or digest>`.
    let parts: Vec<&str> = target.trim_start_matches("/v2/").split('/').collect();
    let [ns, model, kind, last] = parts[..] else {
        return send("404 Not Found", "", b"", 0);
    };
    match kind {
        "manifests" => match reg.tags.get(&format!("{ns}/{model}:{last}")) {
            Some(Tag::Layers(layers)) => {
                let body = Registry::manifest(&format!("{ns}/{model}:{last}"), layers);
                send("200 OK", "", &body, body.len());
            }
            Some(Tag::Raw(body)) => send("200 OK", "", body, body.len()),
            Some(Tag::Status(status)) => send(status, "", b"", 0),
            None => send("404 Not Found", "", b"", 0),
        },
        // The real registry redirects a blob to its storage; the range must survive that.
        "blobs" => {
            let hex = last.trim_start_matches("sha256:");
            let to = format!("location: {base}/storage/{hex}\r\n");
            send("307 Temporary Redirect", &to, b"", 0);
        }
        _ => send("404 Not Found", "", b"", 0),
    }
}

/// Serve `reg` on a free port for the life of the test process.
pub fn serve(reg: Registry) -> (String, Arc<Registry>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let reg = Arc::new(reg);
    let (shared, base) = (reg.clone(), url.clone());
    std::thread::spawn(move || {
        for s in listener.incoming().flatten() {
            let (reg, base) = (shared.clone(), base.clone());
            std::thread::spawn(move || respond(s, &reg, &base));
        }
    });
    (url, reg)
}
