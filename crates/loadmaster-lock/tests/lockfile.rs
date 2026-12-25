use std::path::Path;

use loadmaster_lock::import::llama_swap;
use loadmaster_lock::{Change, Host, Lockfile, Model, Verify, diff};
use proptest::prelude::*;

fn sample() -> Lockfile {
    let mut l = Lockfile::new(Host {
        gpu: "NVIDIA GeForce RTX 4090".into(),
        vram_gb: 24.0,
        headroom_gb: 0.78,
    });
    l.models.push(Model {
        name: "qwen3-coder".into(),
        source: "hf://unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf".into(),
        sha256: Some("ab".repeat(32)),
        runtime: "llama.cpp".into(),
        runtime_bin: "llama-server".into(),
        ctx: 65536,
        parallel: None,
        footprint_gb: Some(21.4),
        flags: ["-ngl", "49", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1", "--jinja"].map(String::from).to_vec(),
        mmproj: None,
        env: vec![],
        keep_warm: true,
        aliases: vec!["gpt-4o".into(), "coder".into()],
        idle_unload_s: None,
        verify: Some(Verify {
            probe_version: "0.3.0".into(),
            verdict: "partial".into(),
            failures: vec!["parallel_in_content".into()],
            runtime_version: Some("llama.cpp b6700".into()),
            checked_at: "2026-12-01T10:00:00Z".into(),
        }),
    });
    l
}

fn parse(s: &str) -> Result<Lockfile, loadmaster_lock::Error> {
    Lockfile::parse(s, Path::new("models.lock"))
}

#[test]
fn canonical_form_is_stable() {
    let text = sample().to_toml();
    insta::assert_snapshot!(text);
    let back = parse(&text).unwrap();
    assert_eq!(back, sample());
    assert_eq!(back.to_toml(), text, "byte-identical round trip");
}

#[test]
fn the_queue_limit_is_written_only_when_set() {
    let mut l = sample();
    let before = l.to_toml();
    assert!(!before.contains("queue_timeout_s"), "{before}");
    assert_eq!(parse(&before).unwrap().proxy.queue_timeout_s, None);
    l.proxy.queue_timeout_s = Some(45);
    let text = l.to_toml();
    assert!(
        text.contains("load_timeout_s = 300\nqueue_timeout_s = 45\n"),
        "{text}"
    );
    let back = parse(&text).unwrap();
    assert_eq!(back.proxy.queue_timeout_s, Some(45));
    assert_eq!(back.to_toml(), text);
}

#[test]
fn the_context_rule_is_written_only_when_it_is_not_the_default() {
    use loadmaster_lock::ContextFit;
    let mut l = sample();
    assert_eq!(l.proxy.context_fit, ContextFit::Route);
    assert!(!l.to_toml().contains("context_fit"));
    for (rule, name) in [(ContextFit::Reject, "reject"), (ContextFit::Off, "off")] {
        l.proxy.context_fit = rule;
        let text = l.to_toml();
        assert!(
            text.contains(&format!("context_fit = \"{name}\"\n")),
            "{text}"
        );
        assert_eq!(parse(&text).unwrap().proxy.context_fit, rule);
    }
    let bad = sample()
        .to_toml()
        .replace("[proxy]", "[proxy]\ncontext_fit = \"truncate\"");
    assert!(parse(&bad).is_err());

    // The context of one request: `ctx`, or a share of it for slots given only as a flag.
    let mut m = sample().models[0].clone();
    assert_eq!((m.ctx, m.slot_ctx()), (65536, 65536));
    m.flags = vec!["-np".into(), "4".into()];
    assert_eq!(m.slot_ctx(), 16384);
    m.flags.clear();
    m.parallel = Some(4);
    assert_eq!((m.slot_ctx(), m.launch_ctx()), (65536, 262144));
}

#[test]
fn the_spec_example_parses() {
    let spec = r#"
version = 1

[host]
gpu = "NVIDIA GeForce RTX 4090"
vram_gb = 24.0
headroom_gb = 0.8

[proxy]
listen = "127.0.0.1:8080"
idle_unload_s = 600

[[model]]
name = "qwen3-coder"
source = "hf://unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"
sha256 = "..."
runtime = "llama.cpp"
runtime_bin = "llama-server"
ctx = 65536
footprint_gb = 21.4
flags = ["-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--jinja"]
keep_warm = true
aliases = ["gpt-4o", "coder"]

[model.verify]
probe_version = "0.3.0"
verdict = "partial"
failures = ["parallel_calls_in_content"]
checked_at = "2026-12-01T10:00:00Z"
"#;
    let l = parse(spec).unwrap();
    assert_eq!(
        l.proxy.load_timeout_s,
        loadmaster_lock::DEFAULT_LOAD_TIMEOUT_S
    );
    assert_eq!(l.route("coder").unwrap().name, "qwen3-coder");
}

#[test]
fn unknown_keys_are_errors() {
    let text = sample()
        .to_toml()
        .replace("keep_warm = true", "keep_warm = true\nkeepwarm = true");
    let err = parse(&text).unwrap_err().to_string();
    assert!(err.contains("keepwarm"), "{err}");
}

#[test]
fn versions_are_checked() {
    let newer = sample().to_toml().replace("version = 1", "version = 2");
    assert!(
        parse(&newer)
            .unwrap_err()
            .to_string()
            .contains("upgrade loadmaster")
    );
}

#[test]
fn validation_reports_every_problem() {
    let mut l = sample();
    let mut dup = l.models[0].clone();
    dup.aliases = vec!["qwen3-coder".into()];
    dup.runtime = "ollama".into();
    dup.flags.push("--port".into());
    l.models.push(dup);
    l.proxy.listen = "localhost".into();
    let problems = l.problems();
    for want in [
        "duplicate name",
        "runtime `ollama`",
        "must not contain `--port`",
        "collides",
        "proxy.listen",
    ] {
        assert!(
            problems.iter().any(|p| p.contains(want)),
            "{want}: {problems:?}"
        );
    }
}

#[test]
fn diff_names_fields() {
    let a = sample();
    let mut b = sample();
    b.models[0].ctx = 32768;
    b.models.push(Model {
        name: "embed".into(),
        aliases: vec![],
        ..a.models[0].clone()
    });
    let d = diff(&a, &b);
    assert!(d.contains(&Change::Field {
        model: "qwen3-coder".into(),
        field: "ctx",
        from: "65536".into(),
        to: "32768".into()
    }));
    assert!(d.contains(&Change::Added("embed".into())));
}

fn word() -> impl Strategy<Value = String> {
    "[a-zA-Z0-9_./:\"\\\\ -]{1,12}"
}

proptest! {
    /// Any valid lockfile we write parses back to itself and re-serialises identically.
    #[test]
    fn round_trip(names in prop::collection::btree_set("[a-z][a-z0-9-]{0,8}", 1..4), flags in prop::collection::vec(word(), 0..6), ctx in 1u32..1_000_000, fp in 0.01f64..200.0, keep in any::<bool>()) {
        let mut l = sample();
        l.models = names.iter().map(|n| Model {
            name: n.clone(),
            flags: flags.iter().filter(|f| !["--port", "--host", "-m", "--model"].contains(&f.as_str())).cloned().collect(),
            ctx,
            footprint_gb: Some((fp * 100.0).round() / 100.0),
            keep_warm: keep,
            aliases: vec![],
            ..sample().models[0].clone()
        }).collect();
        let text = l.to_toml();
        let back = parse(&text).unwrap();
        prop_assert_eq!(&back, &l);
        prop_assert_eq!(back.to_toml(), text);
    }
}

fn import(name: &str) -> llama_swap::Imported {
    let text = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name),
    )
    .unwrap();
    llama_swap::parse(&text, |k| (k == "HOME").then(|| "/home/me".to_owned())).unwrap()
}

/// The imported entries as a valid lockfile (footprints left for planning).
fn as_lockfile(i: &llama_swap::Imported) -> Lockfile {
    let mut l = sample();
    l.models = i.models.iter().map(|m| m.model.clone()).collect();
    assert!(l.problems().is_empty(), "{:?}", l.problems());
    parse(&l.to_toml()).unwrap()
}

#[test]
fn imports_readme_minimal() {
    let i = import("llama-swap-readme.yaml");
    assert_eq!(i.models.len(), 1);
    let m = &i.models[0].model;
    assert_eq!(
        (m.name.as_str(), m.source.as_str(), m.runtime.as_str()),
        ("model1", "/path/to/model.gguf", "llama.cpp")
    );
    assert!(m.flags.is_empty() && !i.models[0].ctx_given);
    as_lockfile(&i);
}

#[test]
fn imports_example_config() {
    let i = import("llama-swap-example.yaml");
    let names: Vec<&str> = i.models.iter().map(|m| m.model.name.as_str()).collect();
    assert_eq!(names, ["gpt-oss-120b"]);
    let m = &i.models[0].model;
    assert_eq!(m.runtime_bin, "/path/to/llama-server/llama-server-ec9e0301");
    assert_eq!(m.ctx, 16384, "per-model macro overrides the global one");
    assert_eq!(m.flags, ["--temperature", "0.7"]);
    assert_eq!(m.env, ["CUDA_VISIBLE_DEVICES=0,1,2"]);
    assert_eq!(m.aliases, ["gpt-4o-mini"]);
    assert_eq!(m.idle_unload_s, Some(60));
    let skipped: Vec<&str> = i.skipped.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(skipped, ["unlisted-model", "docker-llama"]);
    assert!(
        i.warnings
            .iter()
            .any(|w| w.contains("gpt-oss-120b: `filters`"))
    );
    assert!(i.warnings.iter().any(|w| w.contains("`apiKeys`")));
    as_lockfile(&i);
}

#[test]
fn imports_homelab_config() {
    let i = import("llama-swap-homelab.yaml");
    let get = |n: &str| &i.models.iter().find(|m| m.model.name == n).unwrap().model;
    let coder = get("qwen3-coder");
    assert_eq!(
        coder.source,
        "/srv/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"
    );
    assert_eq!(coder.ctx, 65536);
    assert_eq!(coder.idle_unload_s, Some(0));
    assert_eq!(
        coder.flags,
        [
            "-fa",
            "on",
            "--jinja",
            "-np",
            "1",
            "-ngl",
            "99",
            "--n-cpu-moe",
            "12",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--temp",
            "0.7",
            "--top-p",
            "0.8"
        ]
    );
    let vision = get("gemma3-vision");
    assert_eq!(
        vision.mmproj.as_deref(),
        Some("/srv/models/mmproj-gemma-3-12b-it-F16.gguf")
    );
    assert_eq!(vision.ctx, 32768, "--ctx-size=32768 form");
    let vllm = get("qwen3-awq");
    assert_eq!(
        (vllm.runtime.as_str(), vllm.source.as_str(), vllm.ctx),
        ("vllm", "Qwen/Qwen3-8B-AWQ", 32768)
    );
    assert_eq!(vllm.flags, ["--gpu-memory-utilization", "0.85"]);
    assert_eq!(i.global_ttl_s, Some(900));
    assert!(i.skipped.is_empty());
    assert!(i.warnings.iter().any(|w| w.contains("`groups`")));
    as_lockfile(&i);
}

#[test]
fn entry_from_plan_strips_machine_specific_args() {
    use loadmaster_hw::FakeHw;
    use loadmaster_plan::{PlanRequest, plan};
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/gguf/gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf");
    let info = loadmaster_model::ModelInfo::open(&root).unwrap();
    let hw = FakeHw::rtx_3060_12g();
    let p = plan(
        &info,
        &hw.0,
        &hw.0.gpus[0],
        &PlanRequest {
            ctx: Some(16384),
            ..Default::default()
        },
    )
    .unwrap();
    let m = Model::from_plan("gemma3", "gemma.gguf".into(), None, &p);
    assert_eq!(m.runtime_bin, "llama-server");
    assert_eq!(m.ctx, 16384);
    assert!(
        m.mmproj
            .as_deref()
            .unwrap()
            .ends_with("mmproj-gemma-3-12b-it-F16.gguf")
    );
    for banned in ["-m", "-c", "--mmproj", "--port"] {
        assert!(
            !m.flags.iter().any(|f| f == banned),
            "{banned} in {:?}",
            m.flags
        );
    }
    assert!(m.flags.contains(&"--jinja".to_owned()));
    assert!(m.footprint_gb.unwrap() > 1.0);
}

#[test]
fn a_plan_with_slots_records_them_beside_the_context_of_one_slot() {
    use loadmaster_hw::FakeHw;
    use loadmaster_plan::{Parallel, PlanRequest, plan};
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/gguf/qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
    let info = loadmaster_model::ModelInfo::open(&root).unwrap();
    let hw = FakeHw::rtx_4090();
    let at = |parallel| {
        let req = PlanRequest {
            ctx: Some(8192),
            parallel,
            ..Default::default()
        };
        let p = plan(&info, &hw.0, &hw.0.gpus[0], &req).unwrap();
        Model::from_plan("qwen", "qwen.gguf".into(), None, &p)
    };

    // Without slots the entry is what it always was: `-np 1` among the flags, no key.
    let plain = at(Parallel::Unset);
    assert_eq!(plain.parallel, None);
    assert!(plain.flags.windows(2).any(|w| w == ["-np", "1"]));
    assert_eq!((plain.slots(), plain.launch_ctx()), (Some(1), 8192));

    let m = at(Parallel::Slots(4));
    assert_eq!((m.ctx, m.parallel), (8192, Some(4)));
    assert!(!m.flags.iter().any(|f| f == "-np"), "{:?}", m.flags);
    assert_eq!((m.slots(), m.launch_ctx()), (Some(4), 32768));
    assert!(m.footprint_gb.unwrap() > plain.footprint_gb.unwrap());

    let mut l = sample();
    l.models.push(m);
    let text = l.to_toml();
    assert!(
        text.contains("ctx = 8192\nparallel = 4\nfootprint_gb"),
        "{text}"
    );
    let back = parse(&text).unwrap();
    assert_eq!(back.models[1].parallel, Some(4));
    assert_eq!(back.to_toml(), text);

    // The count has one home.
    l.models[1].flags.extend(["-np".into(), "2".into()]);
    l.models[1].parallel = Some(0);
    let problems = l.problems().join("; ");
    assert!(
        problems.contains("parallel must be at least 1"),
        "{problems}"
    );
    assert!(
        problems.contains("flags must not contain `-np` beside `parallel`"),
        "{problems}"
    );
}

/// ADR 0029: a set that only just fits its plan also fits the server, which adds up the
/// rounded footprints of the lockfile.
#[test]
fn a_tight_planned_set_fits_the_rounded_server_budget() {
    use loadmaster_hw::FakeHw;
    use loadmaster_lock::{gb, gb_to_bytes};
    use loadmaster_plan::set::{Input, SetOutcome, SetRequest, plan_set};
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/gguf/qwen3.5-0.8b/Qwen3.5-0.8B-Q4_K_M.gguf");
    let info = loadmaster_model::ModelInfo::open(&root).unwrap();
    let names = ["a", "b", "c", "d", "e", "f"];
    let inputs = names.map(|name| Input { name, model: &info });
    let mut hw = FakeHw::rtx_4090().0;
    let mut plan = |usable: Option<u64>| {
        if let Some(b) = usable {
            hw.gpus[0].usable_bytes = b;
        }
        let req = SetRequest {
            ctx: Some(8192),
            ..Default::default()
        };
        match plan_set(&inputs, &hw, &hw.gpus, &req).unwrap() {
            SetOutcome::Fits { set } => *set,
            SetOutcome::CannotFit { .. } => panic!("does not fit"),
        }
    };
    let bytes = plan(None).gpu_bytes;
    let set = plan(Some(bytes));
    assert_eq!(set.gpu_bytes, bytes, "not one byte to spare");

    let mut l = sample();
    let members = set
        .members
        .iter()
        .map(|m| Model::from_plan(&m.name, "m.gguf".into(), None, &m.plan))
        .collect();
    l.set_group("all", members);
    let headroom = gb_to_bytes(gb(set.gpus[0].headroom));
    let sum: u64 = l
        .group("all")
        .unwrap()
        .models
        .iter()
        .map(|m| gb_to_bytes(l.model(m).unwrap().footprint_gb.unwrap()) - headroom)
        .sum();
    assert!(sum <= bytes - headroom, "{sum} > {}", bytes - headroom);

    // The group survives a round trip, and its mistakes are named.
    let text = l.to_toml();
    let back = parse(&text).unwrap();
    assert_eq!(
        (back.groups.clone(), back.to_toml()),
        (l.groups.clone(), text)
    );
    assert!(!sample().to_toml().contains("group"));
    l.groups[0].models = vec!["a".into(), "a".into(), "nope".into()];
    let problems = l.problems().join("; ");
    assert!(problems.contains("no model named `nope`"), "{problems}");
    assert!(problems.contains("`a` is listed twice"), "{problems}");
}
