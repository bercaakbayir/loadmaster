//! `plan hf://...` against a fake Hugging Face Hub (tree API and `Range` downloads served
//! from the fixtures), so no test touches the network.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;

use loadmaster_model::gguf::writer::GgufWriter;
use loadmaster_model::gguf::{GgmlType, Gguf, Value};

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A file in a fake repo: the bytes served, and the full size the tree API reports.
#[derive(Clone)]
struct File {
    bytes: Vec<u8>,
    size: u64,
}

fn gguf(rel: &str) -> File {
    let bytes = std::fs::read(workspace().join("fixtures/gguf").join(rel)).unwrap();
    let g = Gguf::parse_bytes(&bytes).unwrap();
    let end = g
        .tensors
        .iter()
        .map(|t| t.offset + t.n_bytes)
        .max()
        .unwrap();
    File {
        size: g.data_offset + end,
        bytes,
    }
}

/// A file from `fixtures/hf/<dir>`; safetensors shards report their full size.
fn hf_file(dir: &str, name: &str) -> File {
    let bytes = std::fs::read(workspace().join("fixtures/hf").join(dir).join(name)).unwrap();
    let size = if name.ends_with(".safetensors") {
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n as usize]).unwrap();
        let end = header
            .as_object()
            .unwrap()
            .values()
            .filter_map(|t| t["data_offsets"][1].as_u64())
            .max()
            .unwrap();
        8 + n + end
    } else {
        bytes.len() as u64
    };
    File { bytes, size }
}

/// A file that the Hub lists with its sha256.
const MEASURED: (&str, &str) = (
    "gemma-3-12b-it-Q4_K_M.gguf",
    "abababababababababababababababababababababababababababababababab",
);

/// Repos keyed by `org/name`, then by path in the repo. `private` repos need the token.
struct Hub {
    repos: HashMap<String, Vec<(String, File)>>,
    private: Vec<String>,
    /// What `GET /api/models` lists, in the Hub's (trending) order.
    listing: Vec<serde_json::Value>,
}

fn hub() -> Hub {
    let mut repos = HashMap::new();
    let q8 = gguf("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
    let size = q8.size;
    repos.insert(
        "fx/qwen3-8b-GGUF".into(),
        vec![
            ("Qwen3-8B-Q4_K_M.gguf".into(), q8),
            // Listed only: a bare-repo plan estimates it from the size.
            (
                "Qwen3-8B-Q8_0.gguf".into(),
                File {
                    bytes: Vec::new(),
                    size: size * 17 / 10,
                },
            ),
        ],
    );
    // A hybrid-attention model (full_attention_interval and ssm.* keys): one real header, the
    // other quants listed only and scaled from it.
    let q35 = gguf("qwen3.5-0.8b/Qwen3.5-0.8B-Q4_K_M.gguf");
    let size = q35.size;
    let listed = |name: &str, tenths: u64| {
        (
            name.to_string(),
            File {
                bytes: Vec::new(),
                size: size * tenths / 10,
            },
        )
    };
    repos.insert(
        "fx/qwen3.5-0.8b-GGUF".into(),
        vec![
            ("Qwen3.5-0.8B-Q4_K_M.gguf".into(), q35),
            listed("Qwen3.5-0.8B-Q3_K_M.gguf", 8),
            listed("Qwen3.5-0.8B-Q8_0.gguf", 17),
            listed("Qwen3.5-0.8B-BF16.gguf", 32),
        ],
    );
    repos.insert(
        "fx/gemma-3-12b-GGUF".into(),
        vec![
            (
                "gemma-3-12b-it-Q4_K_M.gguf".into(),
                gguf("gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf"),
            ),
            (
                "mmproj-gemma-3-12b-it-F16.gguf".into(),
                gguf("gemma-3-12b/mmproj-gemma-3-12b-it-F16.gguf"),
            ),
        ],
    );
    repos.insert(
        "ggml-org/ultravox-8b-GGUF".into(),
        vec![
            (
                "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf".into(),
                gguf("ultravox-llama-3.1-8b/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"),
            ),
            (
                "mmproj-ultravox-v0_5-llama-3_1-8b-f16.gguf".into(),
                gguf("ultravox-llama-3.1-8b/mmproj-ultravox-v0_5-llama-3_1-8b-f16.gguf"),
            ),
        ],
    );
    let awq = "Qwen3-8B-AWQ";
    repos.insert(
        "fx/Qwen3-8B-AWQ".into(),
        std::fs::read_dir(workspace().join("fixtures/hf").join(awq))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .map(|n| {
                let f = hf_file(awq, &n);
                (n, f)
            })
            .collect(),
    );
    repos.insert(
        "someone/qwen3-8b-finetune-GGUF".into(),
        vec![(
            "Qwen3-8B-Q4_K_M.gguf".into(),
            gguf("qwen3-8b/Qwen3-8B-Q4_K_M.gguf"),
        )],
    );
    repos.insert(
        "fx/private".into(),
        vec![(
            "Qwen3-8B-Q4_K_M.gguf".into(),
            gguf("qwen3-8b/Qwen3-8B-Q4_K_M.gguf"),
        )],
    );
    // Listed only, and far too big: suggest must rule it out from its size, never
    // fetching the (empty, unparseable) header.
    repos.insert(
        "fx/huge-GGUF".into(),
        vec![(
            "huge-Q4_K_M.gguf".into(),
            File {
                bytes: Vec::new(),
                size: 500 << 30,
            },
        )],
    );
    // An architecture loadmaster's table does not know, as when Qwen3.5 first shipped (qwen35 is
    // known now, so a made-up name stands in).
    let mut w = GgufWriter::new();
    w.kv("general.architecture", Value::String("qwen9".into()));
    w.kv("qwen9.block_count", Value::U32(2));
    w.kv("qwen9.context_length", Value::U32(4096));
    w.kv("qwen9.embedding_length", Value::U32(256));
    w.kv("qwen9.attention.head_count", Value::U32(4));
    for (name, dims) in [
        ("token_embd.weight", [256u64, 1000]),
        ("blk.0.attn_q.weight", [256, 256]),
        ("blk.1.attn_q.weight", [256, 256]),
        ("output.weight", [256, 1000]),
    ] {
        w.tensor(name, &dims, GgmlType::F16);
    }
    let bytes = w.finish_with_data();
    let size = bytes.len() as u64;
    repos.insert(
        "fx/qwen9-GGUF".into(),
        vec![
            ("Qwen9-Q4_K_M.gguf".into(), File { bytes, size }),
            (
                "Qwen9-Q8_0.gguf".into(),
                File {
                    bytes: Vec::new(),
                    size: size * 17 / 10,
                },
            ),
        ],
    );
    // A mixture-of-experts model whose name has no `A3B` style tag.
    let oss = gguf("gpt-oss-20b/gpt-oss-20b-mxfp4.gguf");
    let small = File {
        bytes: Vec::new(),
        size: oss.size / 2,
    };
    repos.insert(
        "openai/gpt-oss-20b-GGUF".into(),
        vec![
            ("gpt-oss-20b-Q4_K_M.gguf".into(), oss),
            ("gpt-oss-20b-Q2_K.gguf".into(), small),
        ],
    );
    // Image generation: a diffusion GGUF repo and a diffusers repo.
    let mut w = GgufWriter::new();
    w.kv("general.architecture", Value::String("flux".into()));
    w.tensor(
        "double_blocks.0.img_attn.qkv.weight",
        &[256, 768],
        GgmlType::F16,
    );
    let bytes = w.finish_with_data();
    let size = bytes.len() as u64;
    repos.insert(
        "fx/FLUX.2-dev-GGUF".into(),
        vec![("flux2-dev-Q4_K_M.gguf".into(), File { bytes, size })],
    );
    let index = br#"{"_class_name":"Flux2Pipeline"}"#.to_vec();
    repos.insert(
        "fx/FLUX.2-dev".into(),
        vec![
            (
                "model_index.json".into(),
                File {
                    size: index.len() as u64,
                    bytes: index,
                },
            ),
            (
                "flux2-dev.safetensors".into(),
                File {
                    bytes: Vec::new(),
                    size: 64 << 30,
                },
            ),
        ],
    );
    // `suggest` lists known publishers only: the same fixtures under their names.
    for (alias, repo) in [
        ("ggml-org/qwen3-8b-GGUF", "fx/qwen3-8b-GGUF"),
        ("google/gemma-3-12b-GGUF", "fx/gemma-3-12b-GGUF"),
        ("Qwen/huge-GGUF", "fx/huge-GGUF"),
        ("Qwen/Qwen3-8B-AWQ", "fx/Qwen3-8B-AWQ"),
    ] {
        let files = repos[repo].clone();
        repos.insert(alias.into(), files);
    }
    let listing = vec![
        serde_json::json!({"id": "ggml-org/qwen3-8b-GGUF", "tags": ["gguf", "text-generation"],
            "baseModels": {"relation": "quantized", "models": [{"id": "fx/Qwen3-8B"}]},
            "gguf": {"total": 8_190_735_360u64, "architecture": "qwen3"}, "downloads": 900}),
        serde_json::json!({"id": "unsloth/qwen3-8b-GGUF", "tags": ["gguf", "base_model:quantized:fx/Qwen3-8B"],
            "downloads": 800}),
        // A community fine-tune: shown only with --any-publisher.
        serde_json::json!({"id": "someone/qwen3-8b-finetune-GGUF", "tags": ["gguf", "base_model:finetune:fx/Qwen3-8B-Chat"],
            "gguf": {"total": 8_190_735_360u64}}),
        serde_json::json!({"id": "google/gemma-3-12b-GGUF", "tags": ["gguf", "image-text-to-text"],
            "baseModels": {"relation": "quantized", "models": [{"id": "fx/gemma-3-12b-it"}]},
            "gguf": {"total": 12_187_000_000u64, "architecture": "gemma3"}}),
        serde_json::json!({"id": "ggml-org/ultravox-8b-GGUF", "tags": ["gguf", "audio-text-to-text"],
            "baseModels": {"relation": "quantized", "models": [{"id": "fx/ultravox-8b"}]},
            "gguf": {"total": 8_030_261_248u64, "architecture": "llama"}}),
        // Found only by its name, see `search`.
        serde_json::json!({"id": "openai/gpt-oss-20b-GGUF", "tags": ["gguf", "text-generation"],
            "gguf": {"total": 20_914_757_184u64, "architecture": "gpt-oss"}}),
        serde_json::json!({"id": "Qwen/huge-GGUF", "tags": ["gguf"], "gguf": {"total": 1_000_000_000_000u64}}),
        serde_json::json!({"id": "fx/private", "tags": ["gguf"], "gated": "manual"}),
        serde_json::json!({"id": "Qwen/Qwen3-8B-AWQ", "tags": ["safetensors", "text-generation"],
            "safetensors": {"parameters": {"I32": 1_000_000_000u64, "F16": 800_000_000u64}, "total": 1_800_000_000u64}}),
    ];
    Hub {
        repos,
        private: vec!["fx/private".into()],
        listing,
    }
}

/// `GET /api/models?filter=..&search=..`: listing entries carrying every filter tag whose
/// id contains the search text. Searching `ratelimit` answers 429.
fn search(hub: &Hub, query: &str) -> (&'static str, Vec<u8>) {
    let mut filters = Vec::new();
    let mut text = None;
    for pair in query.split('&') {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        let v = v.replace("%20", " ").replace('+', " ");
        match k {
            "filter" => filters.push(v),
            "search" => text = Some(v.to_lowercase()),
            _ => {}
        }
    }
    if text.as_deref() == Some("ratelimit") {
        return ("429 Too Many Requests", Vec::new());
    }
    let hits: Vec<&serde_json::Value> = hub
        .listing
        .iter()
        .filter(|m| {
            let tags: Vec<&str> = m["tags"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| t.as_str().unwrap())
                .collect();
            let id = m["id"].as_str().unwrap().to_lowercase();
            filters.iter().all(|f| tags.contains(&f.as_str()))
                && text
                    .as_deref()
                    .map_or(!id.contains("gpt-oss"), |t| id.contains(t))
        })
        .collect();
    ("200 OK", serde_json::to_vec(&hits).unwrap())
}

fn respond(mut stream: std::net::TcpStream, hub: &Hub) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let target = line.split_whitespace().nth(1).unwrap_or("/").to_owned();
    let (mut range, mut auth) = (None, None);
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap() == 0 || h == "\r\n" {
            break;
        }
        let (k, v) = h.split_once(':').unwrap_or((&h, ""));
        match k.to_ascii_lowercase().as_str() {
            "range" => range = Some(v.trim().to_owned()),
            "authorization" => auth = Some(v.trim().to_owned()),
            _ => {}
        }
    }
    let mut send = |status: &str, body: &[u8]| {
        let _ = write!(
            stream,
            "HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
            body.len()
        );
        let _ = stream.write_all(body);
    };
    let path = target.split('?').next().unwrap();
    if path == "/api/models" {
        let (status, body) = search(hub, target.split_once('?').map_or("", |(_, q)| q));
        return send(status, &body);
    }
    let (repo, rest) = if let Some(p) = path.strip_prefix("/api/models/") {
        let mut it = p.splitn(3, '/');
        let repo = format!("{}/{}", it.next().unwrap(), it.next().unwrap_or(""));
        (repo, None)
    } else {
        let p = path.trim_start_matches('/');
        let mut it = p.splitn(5, '/');
        let repo = format!("{}/{}", it.next().unwrap(), it.next().unwrap_or(""));
        let _resolve = it.next();
        let _rev = it.next();
        (repo, it.next().map(str::to_owned))
    };
    let Some(files) = hub.repos.get(&repo) else {
        return send("401 Unauthorized", b"");
    };
    if hub.private.contains(&repo) && auth.as_deref() != Some("Bearer secret") {
        return send("401 Unauthorized", b"");
    }
    match rest {
        None => {
            let tree: Vec<_> = files
                .iter()
                .map(|(p, f)| {
                    let mut v = serde_json::json!({"type": "file", "path": p, "size": f.size});
                    if p == MEASURED.0 {
                        v["lfs"] = serde_json::json!({"oid": MEASURED.1, "size": f.size});
                    }
                    v
                })
                .collect();
            send("200 OK", serde_json::to_string(&tree).unwrap().as_bytes());
        }
        Some(file) => {
            let Some((_, f)) = files.iter().find(|(p, _)| *p == file) else {
                return send("404 Not Found", b"");
            };
            let (a, b) = range
                .as_deref()
                .and_then(|r| r.strip_prefix("bytes="))
                .and_then(|r| r.split_once('-'))
                .map(|(a, b)| (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap()))
                .unwrap_or((0, f.bytes.len().saturating_sub(1)));
            let end = (b + 1).min(f.bytes.len());
            send("206 Partial Content", &f.bytes[a.min(end)..end]);
        }
    }
}

/// Serve the fake hub on a free port for the life of the test process.
fn serve() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let hub = Arc::new(hub());
    std::thread::spawn(move || {
        for s in listener.incoming().flatten() {
            let hub = hub.clone();
            std::thread::spawn(move || respond(s, &hub));
        }
    });
    url
}

/// The free disk space that the command sees: what the test wrote in `<home>/disk-free`, else
/// 1 TiB.
fn free(home: &Path) -> String {
    std::fs::read_to_string(home.join("disk-free")).unwrap_or_else(|_| (1u64 << 40).to_string())
}

fn run(endpoint: &str, home: &Path, token: Option<&str>, args: &[&str]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_loadmaster"));
    c.args(args)
        .env("HF_ENDPOINT", endpoint)
        .env("LOADMASTER_HOME", home.join("state"))
        .env("LOADMASTER_TEST_DISK_FREE", free(home))
        .env("HOME", home)
        .env_remove("HF_HOME")
        .env_remove("HF_HUB_CACHE")
        .env_remove("OLLAMA_MODELS")
        .env_remove("HF_TOKEN");
    if let Some(t) = token {
        c.env("HF_TOKEN", t);
    }
    c.output().unwrap()
}

fn text(o: &Output) -> (String, String) {
    (
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

const PLAN: [&str; 5] = ["plan", "--pretend", "rtx 4090", "--ctx", "8192"];

#[test]
fn plans_a_hub_gguf_from_its_header() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    let spec = "hf://fx/qwen3-8b-GGUF/Qwen3-8B-Q4_K_M.gguf";
    let o = run(&url, home.path(), None, &[&PLAN[..], &[spec]].concat());
    let (out, err) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{out}{err}");
    assert!(
        out.contains("--hf-repo fx/qwen3-8b-GGUF --hf-file Qwen3-8B-Q4_K_M.gguf"),
        "{out}"
    );
    assert!(!out.contains("incomplete download"), "{out}");

    // Cached: the same plan offline, with the server unreachable.
    let o = run(
        "http://127.0.0.1:9",
        home.path(),
        None,
        &[&PLAN[..], &[spec, "--offline"]].concat(),
    );
    assert_eq!(text(&o).0, out);
}

#[test]
fn picks_up_the_projector_next_to_the_model() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    let o = run(
        &url,
        home.path(),
        None,
        &[
            &PLAN[..],
            &["hf://fx/gemma-3-12b-GGUF/gemma-3-12b-it-Q4_K_M.gguf"],
        ]
        .concat(),
    );
    let (out, err) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{out}{err}");
    assert!(
        out.contains(&format!(
            "--mmproj-url {url}/fx/gemma-3-12b-GGUF/resolve/main/mmproj-gemma-3-12b-it-F16.gguf"
        )),
        "{out}"
    );
    assert!(out.contains("on GPU, one image"), "{out}");

    // An audio projector the same way, sized for one 30 s clip.
    let o = run(
        &url,
        home.path(),
        None,
        &[
            &PLAN[..],
            &["hf://ggml-org/ultravox-8b-GGUF/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"],
        ]
        .concat(),
    );
    let (out, err) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{out}{err}");
    assert!(
        out.contains("resolve/main/mmproj-ultravox-v0_5-llama-3_1-8b-f16.gguf"),
        "{out}"
    );
    assert!(out.contains("on GPU, one 30 s clip"), "{out}");
}

#[test]
fn gated_repos_need_the_token() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    let args = [&PLAN[..], &["hf://fx/private/Qwen3-8B-Q4_K_M.gguf"]].concat();
    let o = run(&url, home.path(), None, &args);
    assert_eq!(o.status.code(), Some(3));
    assert!(text(&o).1.contains("HF_TOKEN"), "{}", text(&o).1);
    let o = run(&url, home.path(), Some("secret"), &args);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
}

#[test]
fn missing_files_and_offline_misses_are_errors() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    let o = run(
        &url,
        home.path(),
        None,
        &[&PLAN[..], &["hf://fx/qwen3-8b-GGUF/nope.gguf"]].concat(),
    );
    assert_eq!(o.status.code(), Some(3));
    assert!(text(&o).1.contains("no file `nope.gguf`"), "{}", text(&o).1);
    let o = run(
        &url,
        home.path(),
        None,
        &[
            &PLAN[..],
            &["hf://fx/qwen3-8b-GGUF/Qwen3-8B-Q4_K_M.gguf", "--offline"],
        ]
        .concat(),
    );
    assert_eq!(o.status.code(), Some(3));
    assert!(text(&o).1.contains("--offline"), "{}", text(&o).1);
}

#[test]
fn a_bare_repo_compares_its_quants() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    let o = run(
        &url,
        home.path(),
        None,
        &[&PLAN[..], &["hf://fx/qwen3-8b-GGUF", "--json"]].concat(),
    );
    let (out, err) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{out}{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let q = v["quants"].as_array().unwrap();
    assert_eq!(q.len(), 2);
    assert_eq!(
        (q[0]["quant"].as_str(), q[0]["exact"].as_bool()),
        (Some("Q4_K_M"), Some(true))
    );
    assert_eq!(
        (q[1]["quant"].as_str(), q[1]["exact"].as_bool()),
        (Some("Q8_0"), Some(false))
    );
    // The Q8_0 file is 1.7x the size, so its estimate is about 1.7x the weights.
    assert!(q[1]["gpu_bytes"].as_u64() > q[0]["gpu_bytes"].as_u64());

    let o = run(
        &url,
        home.path(),
        None,
        &[&PLAN[..], &["hf://fx/qwen3-8b-GGUF"]].concat(),
    );
    let out = text(&o).0;
    let q8 = out.lines().find(|l| l.starts_with("Q8_0")).unwrap();
    assert!(q8.contains("~"), "an estimated row: {out}");
    assert_eq!(out.matches("← best fit").count(), 1, "{out}");
    assert!(out.contains("~ = planned from the Q4_K_M header"), "{out}");
    assert!(
        out.contains("loadmaster plan hf://fx/qwen3-8b-GGUF/"),
        "{out}"
    );
}

#[test]
fn plans_a_safetensors_repo_for_vllm() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    let args = [
        "plan",
        "hf://fx/Qwen3-8B-AWQ",
        "--runtime",
        "vllm",
        "--pretend",
        "rtx 3060",
        "--ctx",
        "8192",
    ];
    let o = run(&url, home.path(), None, &args);
    let (out, err) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{out}{err}");
    assert!(out.contains("AWQ-4bit"), "{out}");
    assert!(out.contains("vllm serve fx/Qwen3-8B-AWQ "), "{out}");
    assert!(!out.contains("incomplete download"), "{out}");

    // A GGUF repo cannot be planned for vLLM.
    let o = run(
        &url,
        home.path(),
        None,
        &[
            "plan",
            "hf://fx/qwen3-8b-GGUF",
            "--runtime",
            "vllm",
            "--pretend",
            "4090",
        ],
    );
    assert_eq!(o.status.code(), Some(3));
    assert!(text(&o).1.contains("a GGUF repo"), "{}", text(&o).1);
}

const SUGGEST: [&str; 4] = ["suggest", "--pretend", "rtx 4090", "--ctx"];

fn suggest(url: &str, home: &Path, extra: &[&str]) -> (Option<i32>, String, String) {
    let args = [&SUGGEST[..], &["8192"], extra].concat();
    let o = run(url, home, None, &args);
    let (out, err) = text(&o);
    (o.status.code(), out, err)
}

/// The result rows of `suggest`'s table: the lines that name a repo.
fn table_rows(out: &str) -> Vec<&str> {
    out.lines()
        .filter(|l| l.split_whitespace().next().is_some_and(|w| w.contains('/')))
        .collect()
}

#[test]
fn suggest_ranks_what_fits_and_explains_what_it_skipped() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    let (code, out, err) = suggest(&url, home.path(), &[]);
    assert_eq!(code, Some(0), "{out}{err}");
    let rows = table_rows(&out);
    assert_eq!(rows.len(), 3, "{out}");
    // By score: gemma 12B, qwen3 8B, then the 8.0B audio model (the duplicate and the
    // 500 GB repo gone).
    assert!(
        rows[0].starts_with("google/gemma-3-12b-GGUF") && rows[0].contains("11.8B"),
        "{out}"
    );
    assert!(
        rows[1].starts_with("ggml-org/qwen3-8b-GGUF") && rows[1].contains("gpu"),
        "{out}"
    );
    assert!(rows[2].starts_with("ggml-org/ultravox-8b-GGUF"), "{out}");
    assert!(
        out.contains(
            "searched 7 repos · 1 too large · 1 duplicates · 1 by other publishers (--any-publisher) · 1 gated (set HF_TOKEN)"
        ),
        "{out}"
    );
    assert!(
        out.contains(
            "exact plan: loadmaster plan hf://google/gemma-3-12b-GGUF/gemma-3-12b-it-Q4_K_M.gguf"
        ),
        "{out}"
    );

    // The one row of a list of one is the best of the long list.
    let (_, one, _) = suggest(&url, home.path(), &["--limit", "1"]);
    let one_row = table_rows(&one);
    assert_eq!(one_row.len(), 1, "{one}");
    assert!(one_row[0].starts_with("google/gemma-3-12b-GGUF"), "{one}");

    // The score, its parts, and with --explain every input.
    assert!(
        out.contains("SCORE") && out.contains("FIT/SPEED/CTX/CAP"),
        "{out}"
    );
    let (_, why, _) = suggest(&url, home.path(), &["--explain"]);
    for part in ["fit ", "speed ", "context ", "capability ", "score "] {
        let lines = why.lines().filter(|l| l.trim_start().starts_with(part));
        assert_eq!(lines.count(), 3, "{part}: {why}");
    }
    assert!(
        why.contains("bits per weight") && why.contains("--for balanced"),
        "{why}"
    );

    // Anyone's repos on request: the fine-tune joins (a different base model, so no dup).
    let (_, any, _) = suggest(&url, home.path(), &["--any-publisher"]);
    assert!(any.contains("someone/qwen3-8b-finetune-GGUF"), "{any}");

    // The same answer offline, from the cached search, trees and headers.
    let (code, offline, err) = suggest("http://127.0.0.1:9", home.path(), &["--offline"]);
    assert_eq!(code, Some(0), "{offline}{err}");
    assert_eq!(offline, out);
}

#[test]
fn suggest_filters_by_kind_and_runtime() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    let (_, out, _) = suggest(&url, home.path(), &["--kind", "vision"]);
    let rows = table_rows(&out);
    assert_eq!(rows.len(), 1, "{out}");
    assert!(rows[0].starts_with("google/gemma-3-12b-GGUF"), "{out}");

    // Speech input: the audio projector decides, and speech-to-text is named as out of scope.
    let (code, out, err) = suggest(&url, home.path(), &["--kind", "audio"]);
    assert_eq!(code, Some(0), "{out}{err}");
    let rows = table_rows(&out);
    assert_eq!(rows.len(), 1, "{out}");
    assert!(rows[0].starts_with("ggml-org/ultravox-8b-GGUF"), "{out}");
    assert!(out.contains("Whisper and Parakeet"), "{out}");
    let (code, _, err) = suggest(&url, home.path(), &["--kind", "audio", "--runtime", "vllm"]);
    assert_ne!(code, Some(0));
    assert!(
        err.contains("--kind audio searches llama.cpp (GGUF) models only"),
        "{err}"
    );

    let (code, out, err) = suggest(&url, home.path(), &["--runtime", "vllm"]);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("Qwen/Qwen3-8B-AWQ"), "{out}");
    assert!(
        out.contains("exact plan: loadmaster plan hf://Qwen/Qwen3-8B-AWQ --runtime vllm"),
        "{out}"
    );

    let (_, json, _) = suggest(&url, home.path(), &["--json"]);
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["results"][0]["repo"], "google/gemma-3-12b-GGUF");
    assert_eq!(v["results"][0]["kind"], "vision");
    assert_eq!(v["for"], "balanced");
    let mut last = 100;
    for r in v["results"].as_array().unwrap() {
        let score = r["score"].as_u64().unwrap();
        assert!(score <= last, "best first: {json}");
        last = score;
        for part in ["fit", "speed", "context", "capability"] {
            assert!(r["score_parts"][part].as_u64().unwrap() <= 100, "{json}");
        }
        assert!(r["score_inputs"]["params"].as_u64().unwrap() > 0, "{json}");
    }
    // The same inputs, the same bytes.
    assert_eq!(suggest(&url, home.path(), &["--json"]).1, json);
    assert_eq!(v["skipped"]["duplicates"], 1);
    assert_eq!(v["skipped"]["too_large"], 1);
}

/// The filters of the Find screen, on the command line.
#[test]
fn suggest_filters_by_size_fit_speed_and_quant() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    let rows = |args: &[&str]| -> (Vec<String>, String) {
        let (_, out, err) = suggest(&url, home.path(), args);
        let rows = table_rows(&out).iter().map(|r| (*r).to_owned()).collect();
        (rows, out + &err)
    };
    // Every type, with a column for it.
    let (all, out) = rows(&["--kind", "all"]);
    assert_eq!(all.len(), 3, "{out}");
    assert!(out.contains("KIND"), "{out}");
    for kind in [" vision ", " chat ", " audio "] {
        assert!(all.iter().any(|r| r.contains(kind)), "{kind}: {out}");
    }
    assert!(!rows(&[]).1.contains("KIND"));

    let (medium, out) = rows(&["--size", "4-12b"]);
    assert_eq!(medium.len(), 3, "{out}");
    let (small, out) = rows(&["--size", "4b"]);
    assert!(small.is_empty(), "{out}");
    assert!(out.contains("3 hidden by the filters"), "{out}");

    // About 100 tok/s for 8B, and less for 12B.
    let (fast, out) = rows(&["--min-tok-s", "90"]);
    assert_eq!(fast.len(), 2, "{out}");
    assert!(fast.iter().all(|r| r.contains("8b-GGUF")), "{out}");

    let (gpu, _) = rows(&["--fit", "gpu"]);
    let (offload, _) = rows(&["--fit", "offload"]);
    assert_eq!((gpu.len(), offload.len()), (3, 0));

    // One row for each quant, and the best one is what stands for the model without it.
    let (quants, out) = rows(&["qwen3-8b", "--quants", "--limit", "1"]);
    assert!(quants.len() > 1, "{out}");
    let (best, _) = rows(&["qwen3-8b"]);
    let quant = |r: &String| r.split_whitespace().nth(3).unwrap().to_owned();
    assert!(quants.iter().any(|q| quant(q) == quant(&best[0])), "{out}");
    let mut names: Vec<_> = quants.iter().map(quant).collect();
    names.dedup();
    assert_eq!(names.len(), quants.len(), "{out}");

    let moe = |text| rows(&[text, "--moe"]).0.len();
    assert_eq!((moe("gpt-oss"), moe("qwen3-8b")), (1, 0));
}

#[test]
fn suggest_names_the_rate_limit() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    let (code, out, err) = suggest(&url, home.path(), &["ratelimit"]);
    assert_eq!(code, Some(3), "{out}{err}");
    assert!(
        err.contains("rate limit") && err.contains("HF_TOKEN"),
        "{err}"
    );
}

#[test]
fn the_quant_table_shows_the_header_quants_warnings() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    let o = run(
        &url,
        home.path(),
        None,
        &[&PLAN[..], &["hf://fx/qwen9-GGUF"]].concat(),
    );
    let (out, err) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{out}{err}");
    assert_eq!(
        out.matches("! architecture `qwen9` unknown").count(),
        1,
        "once, below the legend: {out}"
    );
    let legend = out.find("~ = planned from").unwrap();
    assert!(out.find("! architecture").unwrap() > legend, "{out}");

    let o = run(
        &url,
        home.path(),
        None,
        &[&PLAN[..], &["hf://fx/qwen9-GGUF", "--json"]].concat(),
    );
    let v: serde_json::Value = serde_json::from_str(&text(&o).0).unwrap();
    let w = v["warnings"].as_array().unwrap();
    assert!(
        w.iter().any(|w| w
            .as_str()
            .unwrap()
            .starts_with("architecture `qwen9` unknown")),
        "{v}"
    );

    // A known architecture has none.
    let o = run(
        &url,
        home.path(),
        None,
        &[&PLAN[..], &["hf://fx/qwen3-8b-GGUF", "--json"]].concat(),
    );
    let v: serde_json::Value = serde_json::from_str(&text(&o).0).unwrap();
    assert_eq!(v["warnings"], serde_json::json!([]));
}

#[test]
fn image_generation_repos_are_not_supported() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    for spec in [
        "hf://fx/FLUX.2-dev-GGUF",
        "hf://fx/FLUX.2-dev-GGUF/flux2-dev-Q4_K_M.gguf",
        "hf://fx/FLUX.2-dev",
    ] {
        let o = run(&url, home.path(), None, &[&PLAN[..], &[spec]].concat());
        let err = text(&o).1;
        assert_ne!(o.status.code(), Some(0), "{spec}");
        assert!(
            err.contains("image generation model (flux") && err.contains("not supported"),
            "{spec}: {err}"
        );
        assert!(!err.contains("converter"), "{spec}: {err}");
    }
}

#[test]
fn best_fit_skips_a_quant_that_fits_but_crawls() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    // 40 GB/s: Q8_0 fits but runs under 5 tok/s; Q4_K_M is the best fit.
    let args = ["plan", "--pretend", "24GB-unified@40", "--ctx", "8192"];
    let o = run(
        &url,
        home.path(),
        None,
        &[&args[..], &["hf://fx/qwen3-8b-GGUF"]].concat(),
    );
    let (out, err) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{out}{err}");
    insta::assert_snapshot!(out);

    // No bandwidth, no speed: the largest that fits, as before.
    let args = ["plan", "--pretend", "24GB-unified", "--ctx", "8192"];
    let o = run(
        &url,
        home.path(),
        None,
        &[&args[..], &["hf://fx/qwen3-8b-GGUF"]].concat(),
    );
    let out = text(&o).0;
    let q8 = out.lines().find(|l| l.starts_with("Q8_0")).unwrap();
    assert!(q8.ends_with("← best fit"), "{out}");
}

#[test]
fn the_quant_table_plans_a_hybrid_model_from_its_full_attention_layers() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    // 3 GB: with KV on all 24 layers (~1.5 GiB at f16) not even Q4_K_M would keep f16 KV; with
    // KV only on the 6 full-attention layers (384 MiB) everything up to Q8_0 does.
    let args = ["plan", "--pretend", "3GB", "--ctx", "32768"];
    let repo = "hf://fx/qwen3.5-0.8b-GGUF";
    let o = run(&url, home.path(), None, &[&args[..], &[repo]].concat());
    let (out, err) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{out}{err}");
    assert!(
        !out.contains("unknown") && !err.contains("unknown"),
        "{out}{err}"
    );
    insta::assert_snapshot!(out);

    let o = run(
        &url,
        home.path(),
        None,
        &[&args[..], &[repo, "--json"]].concat(),
    );
    let v: serde_json::Value = serde_json::from_str(&text(&o).0).unwrap();
    assert_eq!(v["warnings"], serde_json::json!([]));
    let q4 = v["quants"]
        .as_array()
        .unwrap()
        .iter()
        .find(|q| q["quant"] == "Q4_K_M")
        .unwrap();
    assert_eq!(q4["kv"], "f16", "{v}");

    // The table's exact row is the single-file plan: KV for 6 of 24 layers plus the
    // recurrent state, as measured in validation/observed.toml.
    let file = format!("{repo}/Qwen3.5-0.8B-Q4_K_M.gguf");
    let o = run(
        &url,
        home.path(),
        None,
        &[&args[..], &[&file, "--json"]].concat(),
    );
    let p: serde_json::Value = serde_json::from_str(&text(&o).0).unwrap();
    let terms = p["plan"]["footprint"]["gpu"].as_array().unwrap();
    let term = |key: &str| {
        terms
            .iter()
            .find(|t| t["key"] == key)
            .map(|t| t["bytes"].as_u64().unwrap())
    };
    assert_eq!(term("kv"), Some(384 << 20), "{p}");
    assert!(term("recurrent").unwrap() > 0, "{p}");
    let gpu: u64 = terms.iter().map(|t| t["bytes"].as_u64().unwrap()).sum();
    assert_eq!(q4["gpu_bytes"].as_u64(), Some(gpu), "{p}");
}

/// A file that `bench` measured is recognized on the Hub by its sha256 (ADR 0036).
#[test]
fn suggest_and_the_quant_table_show_the_measured_speed() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    let mut card = loadmaster_hw::FakeHw::rtx_4090().0;
    card.gpus[0].bandwidth_bytes_s = Some(1_008_000_000_000);
    let hw = home.path().join("hw.json");
    std::fs::write(&hw, serde_json::to_string(&card).unwrap()).unwrap();
    // The file is on disk as a blob of a store, named by its hash.
    let blob = home.path().join(MEASURED.1);
    let fixture = "fixtures/gguf/gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf";
    std::fs::copy(workspace().join(fixture), &blob).unwrap();
    let mut db = loadmaster_state::Db::open(&home.path().join("state/state.db")).unwrap();
    let row = loadmaster_state::bench::Row {
        ctx: 4096,
        prompt: "short".into(),
        load_ms: 1,
        planned_gpu_bytes: 12 << 30,
        estimate_x10: None,
        ttft_ms: 1.0,
        prompt_tokens: Some(24),
        gen_tokens: Some(128),
        prompt_tok_s: None,
        gen_tok_s: Some(83.0),
        source: "backend".into(),
    };
    let run_row = loadmaster_state::bench::Run {
        at: 1,
        model: "Gemma 3 12B".into(),
        quant: "Q4_K_M".into(),
        path: blob.display().to_string(),
        gpu: loadmaster_plan::explain::hw_label(&[&card.gpus[0]]),
        runtime: "llama.cpp".into(),
        runtime_build: None,
        prompt_set: 1,
        prompt_digest: String::new(),
        repeat: 1,
        rows: vec![row],
    };
    loadmaster_state::bench::insert(&mut db, &run_row).unwrap();
    drop(db);

    let hw = hw.to_str().unwrap();
    let ask = |args: &[&str]| {
        let args = [args, &["--ctx", "8192", "--hw-file", hw]].concat();
        let o = run(&url, home.path(), None, &args);
        let (out, err) = text(&o);
        assert_eq!(o.status.code(), Some(0), "{out}{err}");
        out
    };
    let out = ask(&["suggest", "gemma"]);
    assert!(
        out.contains("83*") && out.contains("* = tok/s measured"),
        "{out}"
    );
    let json = ask(&["suggest", "gemma", "--json"]);
    assert!(json.contains("\"speed_source\": \"measured\""), "{json}");
    let out = ask(&["plan", "hf://fx/gemma-3-12b-GGUF"]);
    assert!(out.contains("83*"), "{out}");
    let out = ask(&[
        "plan",
        "hf://fx/gemma-3-12b-GGUF/gemma-3-12b-it-Q4_K_M.gguf",
    ]);
    assert!(out.contains("83 tok/s (measured"), "{out}");
}

/// A mixture-of-experts model shows its active parameters. On a GPU that holds it only as a
/// poor quant, the better quant with its experts on the CPU is a row of its own.
#[test]
fn a_mixture_of_experts_model_shows_what_it_uses() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    let ask = |args: &[&str]| {
        let args = [args, &["--ctx", "8192", "--pretend", "rtx 3060"]].concat();
        let o = run(&url, home.path(), None, &args);
        let (out, err) = text(&o);
        assert_eq!(o.status.code(), Some(0), "{out}{err}");
        out
    };
    let out = ask(&["suggest", "gpt-oss"]);
    let rows = table_rows(&out);
    assert_eq!(rows.len(), 2, "{out}");
    for (quant, fit) in [("Q2_K", "~gpu "), ("Q4_K_M", "experts on CPU")] {
        let row = rows.iter().find(|r| r.contains(quant)).expect(quant);
        assert!(
            row.contains(fit) && row.contains("20.9B, 4.2B active") && row.contains('~'),
            "{out}"
        );
    }
    assert!(
        out.contains("experts on CPU = every layer runs on the GPU"),
        "{out}"
    );
    let v: serde_json::Value =
        serde_json::from_str(&ask(&["suggest", "gpt-oss", "--json"])).unwrap();
    for r in v["results"].as_array().unwrap() {
        assert_eq!(r["params_active"], r["score_inputs"]["params_active"]);
        assert!(r["params_active"].as_u64().unwrap() < 5_000_000_000);
        assert_eq!(r["n_cpu_moe"].is_u64(), r["quant"] == "Q4_K_M");
    }
    let out = ask(&["plan", "hf://openai/gpt-oss-20b-GGUF"]);
    assert!(
        out.contains("20.9B parameters, 4.2B active") && out.contains("experts on CPU"),
        "{out}"
    );
}

/// Suggest marks what is larger than the free disk space, and `--fits-disk` hides it.
#[test]
fn suggest_respects_the_free_disk_space() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    // Gemma 12B needs 6.9 GiB. Qwen3 8B needs 4.7 GiB as Q4_K_M and more as Q8_0.
    std::fs::write(home.path().join("disk-free"), (5u64 << 30).to_string()).unwrap();
    let (code, out, err) = suggest(&url, home.path(), &[]);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("disk: 5.0 GiB free in "), "{out}");
    let rows = table_rows(&out);
    assert_eq!(rows.len(), 3, "{out}");
    assert!(
        rows.iter()
            .any(|r| r.starts_with("ggml-org/qwen3-8b") && r.contains("Q4_K_M")),
        "{out}"
    );
    // Its score is the best, but it cannot be downloaded. Its projector counts too: 6.9 GiB
    // is the model alone.
    assert!(
        rows[1].starts_with("google/gemma-3-12b") && rows[1].contains("✗ disk: needs 7.7 GiB"),
        "{out}"
    );

    let (_, out, _) = suggest(&url, home.path(), &["--fits-disk"]);
    assert_eq!(table_rows(&out).len(), 1, "{out}");
    assert!(out.contains("2 larger than the free disk space"), "{out}");
    let (_, out, _) = suggest(&url, home.path(), &["--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    for r in v["results"].as_array().unwrap() {
        assert_eq!(r["disk_free_bytes"], 5u64 << 30);
        assert_eq!(r["fits_disk"], r["repo"] == "ggml-org/qwen3-8b-GGUF");
    }
}

/// `--instead-of`: lighter and stronger models, each with its difference to the given one.
#[test]
fn suggest_instead_of_compares_with_the_given_model() {
    let url = serve();
    let home = tempfile::tempdir().unwrap();
    // An `hf://` repo gives its recommended quant: Qwen3 8B Q8_0. Gemma 12B at Q4 is more
    // capable in the same memory; the 8B audio model at Q4 needs less.
    let given = ["--instead-of", "hf://fx/qwen3-8b-GGUF"];
    let (code, out, err) = suggest(&url, home.path(), &given);
    assert_eq!(code, Some(0), "{out}{err}");
    let at = |what: &str| out.find(what).unwrap_or_else(|| panic!("no {what}: {out}"));
    assert!(out.starts_with("Instead of hf://fx/qwen3-8b-GGUF"), "{out}");
    let order = [
        at("Q8_0: 8.2B parameters"),
        at("Lighter or faster:"),
        at("ggml-org/ultravox-8b-GGUF"),
        at("Stronger:"),
        at("google/gemma-3-12b-GGUF"),
    ];
    assert!(order.is_sorted(), "{out}");
    assert!(out.contains("Capability is an estimate"), "{out}");
    assert!(
        out.contains(
            "loadmaster compare hf://fx/qwen3-8b-GGUF/Qwen3-8B-Q8_0.gguf ggml-org/ultravox-8b-GGUF/"
        ),
        "{out}"
    );
    // The given model itself, from another publisher, is not an answer.
    assert!(!out.contains("ggml-org/qwen3-8b"), "{out}");

    let (code, out, err) = suggest(&url, home.path(), &[&given[..], &["--json"]].concat());
    assert_eq!(code, Some(0), "{out}{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let of = &v["instead_of"];
    assert_eq!((&of["quant"], &of["ctx"]), (&"Q8_0".into(), &8192.into()));
    for (group, repo) in [
        ("lighter", "ggml-org/ultravox-8b-GGUF"),
        ("stronger", "google/gemma-3-12b-GGUF"),
    ] {
        let rows = v[group].as_array().unwrap();
        assert_eq!(rows.len(), 1, "{out}");
        assert_eq!(rows[0]["repo"], repo);
        for n in ["memory_bytes", "capability"] {
            let diff = rows[0][n].as_i64().unwrap() - of[n].as_i64().unwrap();
            assert_eq!(rows[0]["difference"][n], diff, "{group} {n}");
        }
        // Lighter needs less memory; stronger may need up to 5% more, which is the same memory.
        let memory = rows[0]["difference"]["memory_bytes"].as_i64().unwrap();
        let most = of["memory_bytes"].as_i64().unwrap() * 5 / 100;
        assert!(memory <= if group == "lighter" { 0 } else { most }, "{out}");
        assert!(rows[0]["difference"]["tok_s_x10"].is_i64());
    }
    assert_eq!(v["capability_is_estimate"], true);

    // A local file works the same.
    let local = workspace().join("fixtures/gguf/gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf");
    let given = ["--instead-of", local.to_str().unwrap()];
    let (code, out, err) = suggest(&url, home.path(), &given);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(
        out.contains("ggml-org/qwen3-8b-GGUF") && out.contains("no stronger model"),
        "{out}"
    );

    // What does not fit cannot be compared.
    let args = [&SUGGEST[..], &["100000000"], &given[..]].concat();
    let o = run(&url, home.path(), None, &args);
    let (_, err) = text(&o);
    assert_eq!(o.status.code(), Some(3), "{err}");
    assert!(err.contains("nothing to compare with"), "{err}");
}
