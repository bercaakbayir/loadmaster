//! A fake Hugging Face Hub for tests: the model info, tree and search APIs and `resolve`
//! downloads with `Range`, on a free local port, with a request log.
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

pub const COMMIT: &str = "c0ffee00c0ffee00c0ffee00c0ffee00c0ffee00";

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

#[derive(Default)]
pub struct Repo {
    pub files: Vec<(String, Vec<u8>)>,
    pub tags: Vec<String>,
    pub private: bool,
    /// The tree lists this sha256 for every file instead of the real one.
    pub wrong_sha: bool,
}

#[derive(Default)]
pub struct Hub {
    pub repos: HashMap<String, Repo>,
    /// Every request: `<target> <range>`.
    pub log: Mutex<Vec<String>>,
    /// Paths whose next download is cut off half way.
    pub cut: Mutex<HashSet<String>>,
    /// Every download stops half way, and its connection stays open.
    pub stall: bool,
    /// After this many searches, every other one gets a 503.
    pub searches: Option<usize>,
    /// Models on one page of a search, with a link to the next page. `None`: all on one.
    pub page: Option<usize>,
}

impl Hub {
    /// How many searches came in.
    pub fn searched(&self) -> usize {
        let log = self.log.lock().unwrap();
        log.iter().filter(|l| l.starts_with("/api/models?")).count()
    }
}

fn respond(mut stream: std::net::TcpStream, hub: &Hub) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let target = line.split_whitespace().nth(1).unwrap_or("/").to_owned();
    let (mut range, mut auth, mut host) = (None, None, String::new());
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap() == 0 || h == "\r\n" {
            break;
        }
        let (k, v) = h.split_once(':').unwrap_or((&h, ""));
        match k.to_ascii_lowercase().as_str() {
            "range" => range = Some(v.trim().to_owned()),
            "host" => host = v.trim().to_owned(),
            "authorization" => auth = Some(v.trim().to_owned()),
            _ => {}
        }
    }
    hub.log
        .lock()
        .unwrap()
        .push(format!("{target} {}", range.as_deref().unwrap_or("-")));
    let link = std::cell::RefCell::new(String::new());
    // `sent` bytes of a body that claims to be `body.len()` long: a cut connection.
    let mut send = |status: &str, body: &[u8], sent: usize| {
        let _ = write!(
            stream,
            "HTTP/1.1 {status}\r\n{}content-length: {}\r\nconnection: close\r\n\r\n",
            link.borrow(),
            body.len()
        );
        let _ = stream.write_all(&body[..sent]);
    };
    let (path, query) = target.split_once('?').unwrap_or((&target, ""));
    if path == "/api/models" {
        if hub.searches.is_some_and(|n| hub.searched() > n) {
            return send("503 Service Unavailable", b"", 0);
        }
        let filters: Vec<String> = query
            .split('&')
            .filter_map(|p| p.strip_prefix("filter="))
            .map(|v| v.replace("%3A", ":").replace("%2F", "/"))
            .collect();
        let mut hits: Vec<_> = hub
            .repos
            .iter()
            .filter(|(_, r)| filters.iter().all(|f| r.tags.contains(f)))
            .map(|(id, r)| serde_json::json!({"id": id, "tags": r.tags}))
            .collect();
        hits.sort_by_key(|h| h["id"].as_str().map(str::to_owned));
        if let Some(page) = hub.page {
            let from = query.split_once("&cursor=");
            let from: usize = from.map_or(0, |(_, n)| n.parse().unwrap());
            let rest = hits.split_off(from.min(hits.len()));
            if rest.len() > page {
                let query = query.split("&cursor=").next().unwrap();
                let next = from + page;
                let url = format!("http://{host}/api/models?{query}&cursor={next}");
                link.replace(format!("link: <{url}>; rel=\"next\"\r\n"));
            }
            hits = rest.into_iter().take(page).collect();
        }
        let body = serde_json::to_vec(&hits).unwrap();
        return send("200 OK", &body, body.len());
    }
    // `/api/models/<org>/<name>/<tree|revision>/<rev>` or `/<org>/<name>/resolve/<rev>/<path>`.
    let api = path.strip_prefix("/api/models/");
    let mut it = api.unwrap_or(path.trim_start_matches('/')).splitn(5, '/');
    let repo = format!("{}/{}", it.next().unwrap(), it.next().unwrap_or(""));
    let (kind, _rev, file) = (it.next().unwrap_or(""), it.next(), it.next());
    let Some(r) = hub.repos.get(&repo) else {
        return send("401 Unauthorized", b"", 0);
    };
    if r.private && auth.as_deref() != Some("Bearer secret") {
        return send("401 Unauthorized", b"", 0);
    }
    let json = |v: serde_json::Value| serde_json::to_vec(&v).unwrap();
    match (api.is_some(), kind, file) {
        (true, "revision", _) => {
            let body = json(serde_json::json!({"id": repo, "sha": COMMIT, "tags": r.tags}));
            send("200 OK", &body, body.len());
        }
        (true, "tree", _) => {
            let tree: Vec<_> = r
                .files
                .iter()
                .map(|(p, bytes)| {
                    let oid = if r.wrong_sha {
                        sha(b"other")
                    } else {
                        sha(bytes)
                    };
                    if p.ends_with(".gguf") {
                        serde_json::json!({"type": "file", "path": p, "size": bytes.len(),
                            "oid": "0123456789abcdef0123456789abcdef01234567",
                            "lfs": {"oid": oid, "size": bytes.len(), "pointerSize": 135}})
                    } else {
                        serde_json::json!({"type": "file", "path": p, "size": bytes.len(),
                            "oid": "89abcdef0123456789abcdef0123456789abcdef"})
                    }
                })
                .collect();
            let body = json(serde_json::Value::Array(tree));
            send("200 OK", &body, body.len());
        }
        (false, "resolve", Some(file)) => {
            let Some((_, bytes)) = r.files.iter().find(|(p, _)| p == file) else {
                return send("404 Not Found", b"", 0);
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
            // Only a whole-file download is cut; header reads ask for a closed range.
            let whole = range.as_deref().is_none_or(|r| r.ends_with('-'));
            let cut = whole && hub.cut.lock().unwrap().remove(&format!("{repo}/{file}"));
            let stall = whole && hub.stall;
            let sent = if cut || stall {
                body.len() / 2
            } else {
                body.len()
            };
            let status = if parsed.is_some() {
                "206 Partial Content"
            } else {
                "200 OK"
            };
            send(status, body, sent);
            if stall {
                std::thread::sleep(std::time::Duration::from_secs(60));
            }
        }
        _ => send("404 Not Found", b"", 0),
    }
}

/// Serve `hub` on a free port for the life of the test process.
pub fn serve(hub: Hub) -> (String, Arc<Hub>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let hub = Arc::new(hub);
    let shared = hub.clone();
    std::thread::spawn(move || {
        for s in listener.incoming().flatten() {
            let hub = shared.clone();
            std::thread::spawn(move || respond(s, &hub));
        }
    });
    (url, hub)
}
