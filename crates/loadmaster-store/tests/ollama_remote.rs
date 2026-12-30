//! The Ollama registry client against a fake registry: no test touches the network.

#[path = "support/registry.rs"]
mod registry;

use std::path::PathBuf;

use loadmaster_store::remote_ollama::{Error, Registry, Spec};
use registry::{fixture, serve, sha};

fn spec(s: &str) -> Spec {
    Spec::parse(s).unwrap()
}

fn client(url: &str, dir: &tempfile::TempDir) -> Registry {
    Registry::new(url, dir.path().join("cache"), false)
}

#[test]
fn a_library_model_is_planned_from_its_manifest_and_header_alone() {
    let (url, reg) = serve(registry::registry());
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("models");
    let r = client(&url, &dir).with_store(Some(store.clone()));
    let got = r.open(&spec("ollama://qwen3:8b"), false).unwrap();

    // The same model as the file on disk gives.
    let bytes = fixture("qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/gguf");
    let local =
        loadmaster_model::ModelInfo::open(root.join("qwen3-8b/Qwen3-8B-Q4_K_M.gguf")).unwrap();
    assert_eq!(got.info.arch, local.arch);
    assert_eq!(got.info.n_layer, local.n_layer);
    assert_eq!(got.info.weight_bytes, local.weight_bytes);
    assert_eq!(got.info.chat_template, local.chat_template);
    assert_eq!(
        got.info.source,
        loadmaster_model::Source::Ollama {
            name: "qwen3:8b".into(),
            digest: format!("sha256:{}", sha(&bytes)),
        }
    );
    // The path is where a pull puts the blob in Ollama's store.
    assert_eq!(
        got.info.path,
        store.join("blobs").join(format!("sha256-{}", sha(&bytes)))
    );
    assert!(got.unloadable.is_none(), "{:?}", got.unloadable);

    // The template and the parameters are read; a ChatML template matches the GGUF's.
    assert!(got.template.as_deref().unwrap().contains("<|im_start|>"));
    assert_eq!(got.params.as_ref().unwrap()["num_ctx"], 8192);
    assert_eq!(got.notes.len(), 1, "{:?}", got.notes);
    assert!(got.notes[0].contains("num_ctx=8192"), "{:?}", got.notes);

    // The model layer is only ever asked for by a closed range: the header, not the file.
    let asked = reg.requests_for(&sha(&bytes));
    assert!(!asked.is_empty());
    assert!(asked.iter().all(|l| l.contains(" bytes=0-")), "{asked:?}");
    assert!(reg.downloads_of(&sha(&bytes)).is_empty());
    let log = reg.log.lock().unwrap().clone();
    assert!(
        log[0].starts_with("/v2/library/qwen3/manifests/8b "),
        "{log:?}"
    );

    // Cached: the same answer with the registry unreachable and --offline.
    let offline = Registry::new("http://127.0.0.1:9", dir.path().join("cache"), true);
    let again = offline.open(&spec("ollama://qwen3:8b"), false).unwrap();
    assert_eq!(again.info.weight_bytes, got.info.weight_bytes);
    assert_eq!(again.notes, got.notes);
    let err = offline
        .open(&spec("ollama://gemma3:12b"), false)
        .unwrap_err();
    assert!(matches!(err, Error::Offline(_)), "{err}");
}

#[test]
fn a_namespaced_model_resolves_and_a_different_template_is_reported() {
    let (url, reg) = serve(registry::registry());
    let dir = tempfile::tempdir().unwrap();
    let got = client(&url, &dir)
        .open(&spec("ollama://someone/qwen3-inst"), false)
        .unwrap();
    let log = reg.log.lock().unwrap().clone();
    assert!(
        log[0].starts_with("/v2/someone/qwen3-inst/manifests/latest "),
        "{log:?}"
    );
    // With no store given, the path is the spec.
    assert_eq!(
        got.info.path,
        PathBuf::from("ollama://someone/qwen3-inst:latest")
    );
    let note = got
        .notes
        .iter()
        .find(|n| n.contains("differs from the chat template in the GGUF"))
        .unwrap_or_else(|| panic!("{:?}", got.notes));
    assert!(note.contains("[INST]"), "{note}");
}

#[test]
fn the_projector_layer_is_part_of_the_plan() {
    let (url, reg) = serve(registry::registry());
    let dir = tempfile::tempdir().unwrap();
    let got = client(&url, &dir)
        .open(&spec("ollama://gemma3:12b"), false)
        .unwrap();
    let mm = got.info.mmproj.expect("the projector layer");
    assert!(mm.vision.is_some() && mm.weight_bytes > 0);
    assert!(got.unloadable.is_none());
    let projector = fixture("gemma-3-12b/mmproj-gemma-3-12b-it-F16.gguf");
    assert!(reg.downloads_of(&sha(&projector)).is_empty());
}

#[test]
fn models_llama_server_cannot_load_are_reported() {
    let (url, _reg) = serve(registry::registry());
    let dir = tempfile::tempdir().unwrap();
    let r = client(&url, &dir);

    // Ollama's own engine layout: planned, but flagged.
    let got = r.open(&spec("ollama://newvision"), false).unwrap();
    let why = got.unloadable.expect("flagged");
    assert!(why.contains("encoder is inside the model file"), "{why}");

    // No GGUF at all: an error, never a plan.
    for (name, says) in [
        ("ollama://tensors", "stored as 2 tensor layers"),
        ("ollama://notgguf", "model layer is not a GGUF file"),
    ] {
        let err = r.open(&spec(name), false).unwrap_err();
        assert!(matches!(err, Error::NotGguf { .. }), "{name}: {err}");
        let text = err.to_string();
        assert!(
            text.contains(says) && text.contains("stock llama-server cannot load this model"),
            "{text}"
        );
    }
}

#[test]
fn registry_errors_and_unknown_manifests_are_errors() {
    let (url, _reg) = serve(registry::registry());
    let dir = tempfile::tempdir().unwrap();
    let r = client(&url, &dir);
    for (name, says) in [
        ("ollama://nope:1b", "not in the Ollama registry"),
        ("ollama://schema1", "schemaVersion is 1"),
        ("ollama://html", "not JSON"),
        ("ollama://down", "HTTP 503"),
        ("ollama://private", "private models are not supported"),
        (
            "ollama://host.example/a/b",
            "only registry.ollama.ai models",
        ),
    ] {
        let err = r.open(&spec(name), false).unwrap_err().to_string();
        assert!(err.contains(says), "{name}: {err}");
    }
    // Nothing unparseable was cached as a manifest.
    let offline = Registry::new(&url, dir.path().join("cache"), true);
    let err = offline.open(&spec("ollama://schema1"), false).unwrap_err();
    assert!(matches!(err, Error::Offline(_)), "{err}");
    // An unreachable registry names the URL.
    let dead = Registry::new("http://127.0.0.1:9", dir.path().join("other"), false);
    let err = dead.open(&spec("ollama://qwen3:8b"), false).unwrap_err();
    assert!(matches!(err, Error::Http { .. }), "{err}");
}
