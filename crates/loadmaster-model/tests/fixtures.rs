use std::fmt::Write;
use std::path::PathBuf;

use loadmaster_model::gguf::writer::GgufWriter;
use loadmaster_model::gguf::{GgmlType, Value};
use loadmaster_model::{Error, ModelInfo};

fn fixture(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/gguf")
        .join(rel)
}

fn summary(info: &ModelInfo) -> String {
    let gib = |b: u64| format!("{:.3} GiB", b as f64 / (1u64 << 30) as f64);
    let mut s = String::new();
    let l0 = &info.layers[0];
    let last = info.layers.last().unwrap();
    writeln!(s, "name: {:?}", info.name).unwrap();
    writeln!(
        s,
        "arch: {} (known: {}) kv: {:?}",
        info.arch, info.arch_known, info.kv_layout
    )
    .unwrap();
    writeln!(s, "quant: {}  params: {:.2}B", info.quant, info.params_b()).unwrap();
    writeln!(
        s,
        "layers: {}  embd: {}  vocab: {}  heads: {}/{} x {}  ctx_train: {}",
        info.n_layer,
        info.n_embd,
        info.n_vocab,
        info.n_head,
        info.n_head_kv,
        info.head_dim,
        info.n_ctx_train
    )
    .unwrap();
    writeln!(
        s,
        "experts: {:?} used {:?}",
        info.n_expert, info.n_expert_used
    )
    .unwrap();
    writeln!(
        s,
        "swa: window {:?}, {} of {} layers",
        info.swa_window,
        info.layers.iter().filter(|l| l.swa).count(),
        info.n_layer
    )
    .unwrap();
    writeln!(
        s,
        "weights: {}  ({} bytes)",
        gib(info.weight_bytes),
        info.weight_bytes
    )
    .unwrap();
    writeln!(
        s,
        "embd: {}  output: {} (tied: {})  other: {}",
        gib(info.embd_bytes),
        gib(info.output_bytes),
        info.output_tied,
        info.other_bytes
    )
    .unwrap();
    writeln!(
        s,
        "layer 0: {} bytes ({} expert) k_dim {} v_dim {}",
        l0.bytes, l0.expert_bytes, l0.k_dim, l0.v_dim
    )
    .unwrap();
    writeln!(
        s,
        "layer {}: {} bytes ({} expert)",
        info.n_layer - 1,
        last.bytes,
        last.expert_bytes
    )
    .unwrap();
    writeln!(
        s,
        "template blake3: {}",
        info.chat_template
            .as_ref()
            .map_or("-", |t| t.blake3.as_str())
    )
    .unwrap();
    match &info.mmproj {
        Some(m) => {
            let encoders: Vec<String> = m
                .encoders()
                .map(|e| format!(" {} tokens ({})", e.n_tokens, e.tokens_basis))
                .collect();
            writeln!(s, "mmproj: {}{}", gib(m.weight_bytes), encoders.join(";")).unwrap()
        }
        None => writeln!(s, "mmproj: none").unwrap(),
    }
    writeln!(s, "complete: {}", info.complete).unwrap();
    s
}

macro_rules! fixture_test {
    ($name:ident, $rel:literal) => {
        #[test]
        fn $name() {
            let info = ModelInfo::from_gguf(fixture($rel)).unwrap();
            assert_eq!(info.layers.len(), info.n_layer as usize);
            assert_eq!(
                info.weight_bytes,
                info.layers.iter().map(|l| l.bytes).sum::<u64>()
                    + info.embd_bytes
                    + info.lookup_bytes
                    + info.other_bytes
                    + if info.output_tied {
                        info.output_bytes - info.embd_bytes
                    } else {
                        info.output_bytes
                    },
            );
            insta::assert_snapshot!(summary(&info));
        }
    };
}

fixture_test!(qwen3_8b, "qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
fixture_test!(
    llama_3_1_8b,
    "llama-3.1-8b/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
);
fixture_test!(qwen3_30b_a3b, "qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf");
fixture_test!(gemma_3_12b, "gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf");
fixture_test!(
    deepseek_v2_lite,
    "deepseek-v2-lite/DeepSeek-V2-Lite-Chat-Q4_K_M.gguf"
);
fixture_test!(gpt_oss_20b, "gpt-oss-20b/gpt-oss-20b-mxfp4.gguf");
fixture_test!(gemma_4_e2b, "gemma-4-e2b/gemma-4-E2B-it-Q8_0.gguf");
fixture_test!(
    ultravox_llama_3_1_8b,
    "ultravox-llama-3.1-8b/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
);

#[test]
fn mmproj_is_not_a_model() {
    let err =
        ModelInfo::from_gguf(fixture("gemma-3-12b/mmproj-gemma-3-12b-it-F16.gguf")).unwrap_err();
    assert!(matches!(err, Error::IsProjector { .. }), "{err}");
}

fn split_part(no: u16, count: u16, tensors: &[&str]) -> Vec<u8> {
    let mut w = GgufWriter::new();
    w.kv("general.architecture", Value::String("llama".into()));
    w.kv("llama.block_count", Value::U32(2));
    w.kv("llama.context_length", Value::U32(4096));
    w.kv("llama.embedding_length", Value::U32(256));
    w.kv("llama.attention.head_count", Value::U32(4));
    w.kv("split.no", Value::U16(no));
    w.kv("split.count", Value::U16(count));
    for name in tensors {
        let dims: &[u64] = if name.starts_with("token_embd") || name.starts_with("output.") {
            &[256, 1000]
        } else {
            &[256, 256]
        };
        w.tensor(name, dims, GgmlType::F16);
    }
    w.finish_with_data()
}

#[test]
fn split_gguf_loads_all_parts_from_any_part() {
    let dir = tempfile::tempdir().unwrap();
    let parts = [
        split_part(0, 3, &["token_embd.weight", "blk.0.attn_q.weight"]),
        split_part(1, 3, &["blk.1.attn_q.weight"]),
        split_part(2, 3, &["output.weight"]),
    ];
    for (i, bytes) in parts.iter().enumerate() {
        std::fs::write(
            dir.path().join(format!("m-{:05}-of-00003.gguf", i + 1)),
            bytes,
        )
        .unwrap();
    }
    let info = ModelInfo::from_gguf(dir.path().join("m-00002-of-00003.gguf")).unwrap();
    assert_eq!(info.files.len(), 3);
    assert_eq!(info.n_vocab, 1000);
    assert_eq!(info.layers[1].bytes, 256 * 256 * 2);
    assert!(!info.output_tied);
    assert!(info.complete);

    std::fs::remove_file(dir.path().join("m-00003-of-00003.gguf")).unwrap();
    let err = ModelInfo::from_gguf(dir.path().join("m-00001-of-00003.gguf")).unwrap_err();
    assert!(err.to_string().contains("part 3 of 3 is missing"), "{err}");
}

fn hf(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/hf")
        .join(name)
}

macro_rules! hf_test {
    ($name:ident, $dir:literal) => {
        #[test]
        fn $name() {
            let info = ModelInfo::open(hf($dir)).unwrap();
            assert_eq!(info.format, loadmaster_model::Format::Safetensors);
            assert!(!info.complete, "header-only fixtures are incomplete");
            insta::assert_snapshot!(summary(&info));
        }
    };
}

hf_test!(hf_llama_3_1_8b_bf16_sharded, "Meta-Llama-3.1-8B-Instruct");
hf_test!(hf_qwen3_8b_awq, "Qwen3-8B-AWQ");
hf_test!(hf_gemma3_12b_multimodal, "gemma-3-12b-it");
hf_test!(hf_gemma4_e2b, "gemma-4-E2B-it");

/// The same model as GGUF and as safetensors has the same KV on every layer.
#[test]
fn gemma4_safetensors_match_the_gguf() {
    let st = ModelInfo::open(hf("gemma-4-E2B-it")).unwrap();
    let gg = ModelInfo::from_gguf(fixture("gemma-4-e2b/gemma-4-E2B-it-Q8_0.gguf")).unwrap();
    let kv = |m: &ModelInfo| -> Vec<_> {
        let layers = m.layers.iter();
        layers
            .map(|l| (l.k_dim, l.v_dim, l.swa, l.kv_shared))
            .collect()
    };
    assert!(st.arch_known);
    assert_eq!(st.arch, "gemma4");
    assert_eq!(kv(&st), kv(&gg));
    assert_eq!(st.lookup_bytes, 262_144 * 8960 * 2);
    // The rope factors are only in the GGUF; the layer scalars only in the safetensors.
    assert!(st.params_total().abs_diff(gg.params_total()) < 1000);
}

/// The other names of the Gemma 4 config: `gemma4_unified_text`, fewer KV heads on global
/// layers, experts, and the values of global layers inside `per_layer_config`.
#[test]
fn gemma4_config_variants() {
    let open = |extra: serde_json::Value| {
        let mut text = serde_json::json!({
            "model_type": "gemma4_unified_text", "hidden_size": 256, "num_hidden_layers": 2,
            "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 256,
            "num_kv_shared_layers": 0, "num_experts": 128, "top_k_experts": 8,
            "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 1024,
            "max_position_embeddings": 4096, "vocab_size": 1000
        });
        let extra = extra.as_object().unwrap().clone();
        text.as_object_mut().unwrap().extend(extra);
        ModelInfo::from_hf_parts(loadmaster_model::safetensors::HfParts {
            path: "m".into(),
            name: None,
            config: serde_json::json!({ "model_type": "gemma4_unified", "text_config": text }),
            config_path: "m/config.json".into(),
            headers: vec![],
            chat_template: None,
            pooling: None,
        })
    };
    let flat = serde_json::json!({ "global_head_dim": 512, "num_global_key_value_heads": 2 });
    let nested = serde_json::json!({
        "per_layer_config": { "1": { "head_dim": 512, "num_key_value_heads": 2 } }
    });
    for extra in [flat, nested] {
        let m = open(extra).unwrap();
        let k: Vec<u32> = m.layers.iter().map(|l| l.k_dim).collect();
        assert_eq!(k, [8 * 256, 2 * 512]);
        assert_eq!((m.arch.as_str(), m.arch_known), ("gemma4", true));
        assert_eq!((m.n_head_kv, m.n_head_kv_min), (8, 2));
        assert_eq!(m.n_expert_used, Some(8));
    }
    let err = open(serde_json::json!({ "num_kv_shared_layers": 1 })).unwrap_err();
    assert!(err.to_string().contains("num_kv_shared_layers"), "{err}");
}

#[test]
fn hf_config_json_path_works_too() {
    let a = ModelInfo::open(hf("Qwen3-8B-AWQ")).unwrap();
    let b = ModelInfo::open(hf("Qwen3-8B-AWQ").join("config.json")).unwrap();
    assert_eq!(a.weight_bytes, b.weight_bytes);
}

#[test]
fn hf_missing_shard_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    for f in [
        "config.json",
        "model.safetensors.index.json",
        "model-00001-of-00002.safetensors",
    ] {
        std::fs::copy(hf("Qwen3-8B-AWQ").join(f), dir.path().join(f)).unwrap();
    }
    let err = ModelInfo::open(dir.path()).unwrap_err();
    assert!(
        err.to_string().contains("missing; download all shards"),
        "{err}"
    );
}

/// A diffusion GGUF as city96 / unsloth convert them: `general.architecture = flux` and no
/// `flux.block_count`.
fn flux_gguf() -> Vec<u8> {
    let mut w = GgufWriter::new();
    w.kv("general.architecture", Value::String("flux".into()));
    w.tensor(
        "double_blocks.0.img_attn.qkv.weight",
        &[256, 768],
        GgmlType::F16,
    );
    w.finish_with_data()
}

#[test]
fn flux_gguf_is_unsupported_not_a_converter_problem() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("flux2-dev-Q4_K_M.gguf");
    std::fs::write(&path, flux_gguf()).unwrap();
    let err = ModelInfo::open(&path).unwrap_err();
    assert!(err.is_unsupported(), "{err}");
    let msg = err.to_string();
    assert!(
        msg.ends_with("image generation model (flux): not supported, see docs/known-issues.md"),
        "{msg}"
    );
    assert!(!msg.contains("converter"), "{msg}");
}

#[test]
fn diffusers_dir_is_unsupported() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("model_index.json"),
        r#"{"_class_name":"Flux2Pipeline","_diffusers_version":"0.36.0"}"#,
    )
    .unwrap();
    std::fs::write(dir.path().join("flux2-dev.safetensors"), b"").unwrap();
    let err = ModelInfo::open(dir.path()).unwrap_err();
    assert!(err.is_unsupported(), "{err}");
    assert!(
        err.to_string()
            .contains("image generation model (flux2): not supported"),
        "{err}"
    );
}

#[test]
fn t5_config_is_unsupported() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures":["T5EncoderModel"],"model_type":"t5","num_layers":12}"#,
    )
    .unwrap();
    // An empty safetensors header: 8-byte length, then `{}`.
    let mut st = 2u64.to_le_bytes().to_vec();
    st.extend_from_slice(b"{}");
    std::fs::write(dir.path().join("model.safetensors"), st).unwrap();
    let err = ModelInfo::open(dir.path()).unwrap_err();
    assert!(
        err.to_string()
            .contains("encoder-decoder model (t5): not supported"),
        "{err}"
    );
}

/// The parameters in use come from the header's expert counts. `gpt-oss-20b` has no `A3B`
/// style tag in its name.
#[test]
fn active_parameters_come_from_the_header() {
    let open = |rel: &str| ModelInfo::open(fixture(rel)).unwrap();
    let m = open("gpt-oss-20b/gpt-oss-20b-mxfp4.gguf");
    assert_eq!((m.n_expert, m.n_expert_used), (Some(32), Some(4)));
    let active = m.params_active().unwrap();
    // OpenAI's model card says 21B parameters, 3.6B active. It leaves out the token embeddings
    // (0.58B). They count here, as in Qwen's 3.3B for Qwen3 30B A3B.
    assert_eq!((m.n_params / 10_000_000, active / 10_000_000), (2091, 418));
    assert_eq!(
        active,
        m.n_params - m.n_params_expert + m.n_params_expert / 8
    );
    assert_eq!(open("qwen3-8b/Qwen3-8B-Q4_K_M.gguf").params_active(), None);
}

/// A per-layer embedding table is a lookup, not a part of the model's size.
#[test]
fn per_layer_embedding_tables_are_not_counted_in_the_size() {
    let mut w = GgufWriter::new();
    w.kv("general.architecture", Value::String("llama".into()));
    w.kv("llama.block_count", Value::U32(1));
    w.kv("llama.context_length", Value::U32(4096));
    w.kv("llama.embedding_length", Value::U32(256));
    w.kv("llama.attention.head_count", Value::U32(4));
    w.kv("llama.expert_count", Value::U32(8));
    w.kv("llama.expert_used_count", Value::U32(2));
    w.tensor("token_embd.weight", &[256, 1000], GgmlType::F16);
    w.tensor("per_layer_token_embd.weight", &[256, 5000], GgmlType::F16);
    w.tensor("blk.0.ffn_up_exps.weight", &[256, 256, 8], GgmlType::F16);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    std::fs::write(&path, w.finish_with_data()).unwrap();
    let m = ModelInfo::open(&path).unwrap();
    assert_eq!(m.n_params, 256 * (1000 + 5000 + 2048));
    assert_eq!(m.params_total(), 256 * (1000 + 2048));
    assert_eq!(m.params_active(), Some(256 * (1000 + 512)));
}

/// Gemma 4 E2B: smaller heads on sliding layers, and 20 of 35 layers that read the KV cache
/// of layer 13 (sliding) or 14 (global).
#[test]
fn gemma4_shares_the_kv_of_its_last_layers() {
    let m = ModelInfo::from_gguf(fixture("gemma-4-e2b/gemma-4-E2B-it-Q8_0.gguf")).unwrap();
    assert!(m.arch_known);
    assert_eq!(m.swa_window, Some(512));
    for (il, l) in m.layers.iter().enumerate() {
        let swa = (il + 1) % 5 != 0;
        let dim = if swa { 256 } else { 512 };
        let got = (l.swa, l.kv_shared, l.k_dim, l.v_dim);
        assert_eq!(got, (swa, il >= 15, dim, dim), "layer {il}");
    }
    // 8960 x 262144 at Q8_0 (34 bytes per 32), beside the token embeddings, not in "other".
    assert_eq!(m.lookup_bytes, 8960 * 262_144 / 32 * 34);
    assert!(m.other_bytes < 32 << 20, "{}", m.other_bytes);
}

#[test]
fn shared_kv_needs_two_layers_with_a_cache() {
    let open = |shared: u32| {
        let mut w = GgufWriter::new();
        w.kv("general.architecture", Value::String("gemma4".into()));
        for (k, v) in [
            ("block_count", 4),
            ("context_length", 4096),
            ("embedding_length", 256),
            ("attention.head_count", 4),
            ("attention.shared_kv_layers", shared),
        ] {
            w.kv(&format!("gemma4.{k}"), Value::U32(v));
        }
        w.tensor("token_embd.weight", &[256, 1000], GgmlType::F16);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        std::fs::write(&path, w.finish_with_data()).unwrap();
        ModelInfo::open(&path)
    };
    let shared = |m: ModelInfo| m.layers.iter().filter(|l| l.kv_shared).count();
    assert_eq!(shared(open(0).unwrap()), 0);
    assert_eq!(shared(open(2).unwrap()), 2);
    for bad in [3, 4, 9] {
        let err = open(bad).unwrap_err();
        assert!(matches!(err, Error::Inconsistent { .. }), "{err}");
    }
}
