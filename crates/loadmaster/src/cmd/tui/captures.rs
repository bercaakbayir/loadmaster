//! Every screen and dialog as text at three terminal sizes, as snapshots (ADR 0042). A
//! change of a screen is a diff of its snapshot.

use loadmaster_store::gc;

use super::tests::{at_home, fake_hub, keys, press, screen_at, wait_for};
use super::*;

/// The smallest terminal that must read well, a common one, and a large one.
pub(super) const SIZES: [(u16, u16); 3] = [(80, 24), (100, 30), (140, 40)];

/// What differs between two runs, as fixed text of the same width: the version, the time of
/// day, the spinner, and the home directory of the user who runs the tests.
fn fixed(text: &str) -> String {
    const SPIN: &str = "⣾⣽⣻⢿⡿⣟⣯⣷";
    let version = format!("v{}", env!("CARGO_PKG_VERSION"));
    let same = |c: char, n: usize| std::iter::repeat_n(c, n).collect::<String>();
    let text = text.replace(&version, &same('v', version.len()));
    let mut out: Vec<char> = text
        .chars()
        .map(|c| if SPIN.contains(c) { '⣾' } else { c })
        .collect();
    let digit = |c: char| c.is_ascii_digit();
    for i in 0..out.len().saturating_sub(7) {
        let at = &out[i..i + 8];
        if at.iter().enumerate().all(|(k, &c)| match k {
            2 | 5 => c == ':',
            _ => digit(c),
        }) {
            out.splice(i..i + 8, "12:00:00".chars());
        }
    }
    out.into_iter().collect()
}

/// Draw the app at each size and compare with the snapshot `name`.
#[track_caller]
fn capture_with(name: &str, a: &mut App, clean: impl Fn(String) -> String) {
    let mut all = String::new();
    for (w, h) in SIZES {
        let text = clean(fixed(&screen_at(a, w, h)));
        all.push_str(&format!("{w}x{h}\n{text}\n\n"));
    }
    insta::assert_snapshot!(name, all);
    super::cuts::check(name, a);
}

#[track_caller]
fn capture(name: &str, a: &mut App) {
    capture_with(name, a, |s| s);
}

/// The app of the other tests, with its models under a path that is the same everywhere.
fn app_in(pretend: &str, lock: PathBuf) -> App {
    let mut a = super::tests::app_in(pretend, lock);
    for m in &mut a.models.models {
        let file = m.info.path.file_name().unwrap();
        m.info.path = Path::new("/home/ana/models").join(file);
    }
    a.replan();
    a
}

fn app(pretend: &str) -> App {
    app_in(pretend, "/home/ana/desk/models.lock".into())
}

/// A lockfile with one model, open on the screen that serves it, under a fixed path.
fn serving(dir: &Path) -> (App, String) {
    let mut a = app_in("rtx 3090", dir.join("models.lock"));
    press(&mut a, KeyCode::Char('a'));
    press(&mut a, KeyCode::Char('3'));
    a.toast = None;
    let name = a.served_names()[0].clone();
    a.lock_path = "/home/ana/desk/models.lock".into();
    (a, name)
}

/// A check of two models against their source: one has another template now.
pub(super) fn changed(a: &mut App) {
    use crate::cmd::outdated::{Row, Status};
    let row = |name: &str, status, template_diff: &[&str]| Row {
        name: name.into(),
        source: format!("hf://bartowski/{name}-GGUF/{name}-Q4_K_M.gguf"),
        status,
        reason: None,
        locked_sha256: vec!["a".repeat(64)],
        upstream_sha256: vec!["b".repeat(64)],
        revision: Some("0123456789abcdef".into()),
        template_diff: template_diff.iter().map(|s| (*s).to_owned()).collect(),
    };
    a.upkeep_outdated(vec![
        row(
            "qwen3-8b",
            Status::TemplateChanged,
            &["- {% if tools %}", "+ {% if tools is defined %}"],
        ),
        row("qwen3-30b-a3b", Status::Unchanged, &[]),
    ]);
}

/// One model file that is on disk twice.
pub(super) fn identical(a: &mut App) {
    let copy = |path: &str, store, keep| gc::Copy {
        path: path.into(),
        real: path.into(),
        store,
        model: "qwen3-8b".into(),
        keep,
    };
    a.upkeep_duplicates(gc::Report {
        duplicates: vec![gc::Group {
            sha256: "c".repeat(64),
            size_bytes: 5 << 30,
            wasted_bytes: 5 << 30,
            copies: vec![
                copy(
                    "/home/ana/.cache/huggingface/hub/models--bartowski--Qwen3-8B-GGUF/snapshots/0123456789abcdef0123456789abcdef01234567/Qwen3-8B-Q4_K_M.gguf",
                    gc::Store::Hf,
                    true,
                ),
                copy(
                    "/home/ana/.lmstudio/models/bartowski/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf",
                    gc::Store::LmStudio,
                    false,
                ),
            ],
        }],
        wasted_bytes: 5 << 30,
        unreadable: Vec::new(),
    });
}

/// What a search found: a mixture of experts, one that was measured, one that the disk has no
/// room for and that is partly on the CPU, and one that hears.
pub(super) fn found() -> Vec<crate::cmd::suggest::Repo> {
    use crate::cmd::disk_fit::DiskFit;
    use crate::cmd::plan::RepoRow;
    use crate::cmd::suggest::{Quant, Repo};
    use loadmaster_plan::score::Inputs;
    use loadmaster_plan::speed::Source;
    let hit = |id: &str, kind, fit, gib: u64| {
        let params = gib * 1_700_000_000;
        let active = (gib > 10).then_some(params / 9);
        let measured = gib == 5;
        let speed_source = if measured {
            Source::Measured
        } else {
            Source::Estimated
        };
        let tok_s_x10 = Some(if measured { (612, 612) } else { (410, 580) });
        let quant = |name: &str, bits_x100: u32, size_bytes: u64| Quant {
            row: RepoRow {
                quant: name.into(),
                file: format!("model-{name}.gguf"),
                size_bytes,
                fit,
                ctx: 32768,
                kv: None,
                gpu_bytes: size_bytes + (2 << 30),
                short_by: None,
                exact: gib > 10,
                tok_s_x10,
                short_tok_s_x10: tok_s_x10,
                speed_source,
                limit: None,
                params_active: active,
                n_cpu_moe: None,
                memory_bytes: size_bytes,
                files: Vec::new(),
                rated: Some(Inputs {
                    full_gpu: fit == "gpu",
                    gpu_share_pct: if fit == "gpu" { 100 } else { 35 },
                    needed_bytes: size_bytes + (2 << 30),
                    budget_bytes: if fit == "gpu" { 24 << 30 } else { 90 << 30 },
                    fills_budget: false,
                    tok_s_x10,
                    speed_at: Some(4096),
                    speed_source,
                    ctx: 32768,
                    embedding: false,
                    params,
                    params_active: active,
                    bits_x100,
                }),
            },
            disk: DiskFit {
                need: size_bytes,
                free: Some(40 << 30),
                fits: Some(size_bytes <= 40 << 30),
            },
            change: None,
        };
        Repo {
            id: id.into(),
            params: Some(params),
            kind,
            gguf: true,
            rank: 0,
            quants: vec![
                quant("Q2_K", 250, (gib << 30) * 6 / 10),
                quant("Q4_K_M", 468, gib << 30),
            ],
        }
    };
    vec![
        hit("bartowski/Qwen3-30B-A3B-GGUF", "chat", "gpu", 17),
        hit(
            "unsloth/Qwen3-Coder-30B-A3B-Instruct-1M-GGUF",
            "chat",
            "gpu",
            18,
        ),
        hit("Qwen/Qwen3-8B-GGUF", "chat", "gpu", 5),
        hit("ggml-org/gpt-oss-120b-GGUF", "chat", "offload", 70),
        hit("ggml-org/ultravox-4b-GGUF", "audio", "gpu", 2),
    ]
}

pub(super) fn results(a: &mut App) {
    let mut answer = hub::tests::answer(found(), 40);
    answer.rate_limited = true;
    hub::tests::ended(a, answer);
}

#[test]
fn local_models() {
    let mut a = app("rtx 3090");
    capture("library", &mut a);
    press(&mut a, KeyCode::Enter);
    capture("library_open", &mut a);
    press(&mut a, KeyCode::Esc);
    press(&mut a, KeyCode::Char('e'));
    capture("library_explain", &mut a);
    press(&mut a, KeyCode::Esc);
    press(&mut a, KeyCode::Char('/'));
    keys(&mut a, "8b");
    capture("library_filter", &mut a);
    press(&mut a, KeyCode::Esc);
    press(&mut a, KeyCode::Char(' '));
    press(&mut a, KeyCode::Char(' '));
    capture("library_marked", &mut a);
    press(&mut a, KeyCode::Char('P'));
    capture("library_set", &mut a);

    // What the history, the disk and the last test say.
    let mut a = app("rtx 3090");
    usage::tests::sample(&mut a);
    capture("library_used", &mut a);
    press(&mut a, KeyCode::Char('e'));
    for _ in 0..3 {
        press(&mut a, KeyCode::Char('v'));
    }
    capture("library_test", &mut a);
    press(&mut a, KeyCode::Esc);
    for _ in 0..3 {
        press(&mut a, KeyCode::Char('f'));
    }
    a.toast = None;
    capture("library_unused", &mut a);

    // A context that the models are not trained for, a model that is too large, and a
    // machine with two GPUs.
    let mut a = app("rtx 3090");
    a.settings.ctx = CTXS.len() - 2;
    a.replan();
    capture("library_no_plan", &mut a);
    capture("library_no_fit", &mut app("m1 8gb"));
    capture("library_two_gpus", &mut app("2x rtx 3090"));

    let mut a = app("rtx 3090");
    a.models_replace(Vec::new(), Vec::new(), None);
    capture("library_empty", &mut a);
}

/// Models side by side: only the first is tested.
#[test]
fn the_comparison() {
    at_home(
        "captures::the_comparison",
        |_| Vec::new(),
        |home| {
            let files = [
                "qwen3-8b/Qwen3-8B-Q4_K_M.gguf",
                "gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf",
                "qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf",
                "llama-3.1-8b/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
            ];
            let of = |files: &[&str]| {
                let mut a = super::tests::real_app(home);
                let models = files.iter().map(|f| super::tests::model(f)).collect();
                a.models_replace(models, Vec::new(), None);
                a
            };
            let mut a = of(&files[..2]);
            compare::tests::measured(&a, 0);
            press(&mut a, KeyCode::Char('C'));
            assert!(super::tests::last_said(&a).contains("mark two to four models"));
            a.toast = None;
            for (n, name) in [(2, "compare"), (4, "compare_four")] {
                let mut a = of(&files[..n]);
                press(&mut a, KeyCode::Home);
                keys(&mut a, &" ".repeat(n));
                press(&mut a, KeyCode::Char('C'));
                wait_for(&mut a, "structured");
                capture(name, &mut a);
            }
        },
    );
}

#[test]
fn the_layer_map() {
    let mut a = app("rtx 3090");
    press(&mut a, KeyCode::Char('p'));
    capture("layers", &mut a);
    for _ in 0..10 {
        press(&mut a, KeyCode::Char('-'));
    }
    press(&mut a, KeyCode::Char(']'));
    a.toast = None;
    capture("layers_by_hand", &mut a);
    let mut two = app("2x rtx 3090");
    press(&mut two, KeyCode::Char('p'));
    capture("layers_two_gpus", &mut two);
    press(&mut a, KeyCode::Char('v'));
    capture("library_speed", &mut a);
}

#[test]
fn the_clean_up() {
    let mut a = app("rtx 3090");
    press(&mut a, KeyCode::Char('U'));
    capture("cleanup_empty", &mut a);
    changed(&mut a);
    identical(&mut a);
    press(&mut a, KeyCode::Down);
    press(&mut a, KeyCode::Char(' '));
    a.toast = None;
    capture("cleanup", &mut a);
    press(&mut a, KeyCode::Char('D'));
    capture("cleanup_question", &mut a);
}

#[test]
fn the_search() {
    let mut a = app("rtx 3090");
    press(&mut a, KeyCode::Char('1'));
    capture("find_empty", &mut a);
    press(&mut a, KeyCode::Char('/'));
    keys(&mut a, "qwen coder");
    capture("find_typing", &mut a);
    press(&mut a, KeyCode::Esc);
    results(&mut a);
    capture("find_results", &mut a);
    press(&mut a, KeyCode::Down);
    press(&mut a, KeyCode::Down);
    capture("find_measured", &mut a);
    press(&mut a, KeyCode::Down);
    capture("find_no_disk", &mut a);

    // Another type, the panel, some filters, and each quant.
    press(&mut a, KeyCode::Char('v'));
    capture("find_chat", &mut a);
    press(&mut a, KeyCode::Char('f'));
    press(&mut a, KeyCode::Down);
    capture("find_panel", &mut a);
    press(&mut a, KeyCode::Esc);
    press(&mut a, KeyCode::Char('0'));
    hub::tests::set(&mut a, "quants", 1);
    hub::tests::set(&mut a, "arch", 1);
    capture("find_every_quant", &mut a);
    hub::tests::set(&mut a, "size", 1);
    capture("find_all_hidden", &mut a);
    press(&mut a, KeyCode::Char('0'));
    a.hub.running = None;
    // A list from the cache, and a Hub that does not answer.
    a.hub.list.as_mut().unwrap().cached = Some(Duration::from_secs(3 * 3600));
    a.hub.running = Some((8, Instant::now()));
    a.hub_done(
        8,
        Err("https://huggingface.co/api/models: timed out".into()),
    );
    capture("find_cached", &mut a);
    let mut a = app("rtx 3090");
    press(&mut a, KeyCode::Char('1'));
    a.hub.running = Some((8, Instant::now()));
    a.hub_done(
        8,
        Err("https://huggingface.co/api/models: timed out".into()),
    );
    capture("find_failed", &mut a);
}

/// What a user sees who opens Find and presses nothing else.
#[test]
fn find_when_it_opens() {
    let hub = |_: &Path| {
        vec![
            ("HF_ENDPOINT", fake_hub::serve(hub::tests::popular()).0),
            ("LOADMASTER_TEST_DISK_FREE", (120u64 << 30).to_string()),
        ]
    };
    at_home("captures::find_when_it_opens", hub, |_| {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Char('1'));
        super::hub::tests::loaded(&mut a);
        capture("find_opens", &mut a);
        press(&mut a, KeyCode::Char('s'));
        capture("find_speed", &mut a);
    });
}

#[test]
fn the_quants_and_the_question_before_a_download() {
    let hub = |_: &Path| {
        let file = |f: &str| fake_hub::fixture(f);
        let mut hub = fake_hub::Hub::default();
        hub.repos.insert(
            "fx/qwen3-8b-GGUF".into(),
            fake_hub::Repo {
                files: vec![(
                    "Qwen3-8B-Q4_K_M.gguf".into(),
                    file("qwen3-8b/Qwen3-8B-Q4_K_M.gguf"),
                )],
                ..Default::default()
            },
        );
        vec![
            ("HF_ENDPOINT", fake_hub::serve(hub).0),
            ("LOADMASTER_TEST_DISK_FREE", (120u64 << 30).to_string()),
        ]
    };
    at_home(
        "captures::the_quants_and_the_question_before_a_download",
        hub,
        |home| {
            let mut a = app("rtx 3090");
            a.get_open("hf://fx/qwen3-8b-GGUF".into());
            wait_for(&mut a, "← recommended");
            // Until the second list, which the first plan asked for.
            capture("find_quants", &mut a);
            press(&mut a, KeyCode::Enter);
            wait_for(&mut a, "download it?");
            let home = home.display().to_string();
            capture_with("find_question", &mut a, |s| {
                // The home and the free space are of this machine.
                let cut = |l: &str| match (l.find("to  "), l.find("disk  ")) {
                    (Some(i), _) | (_, Some(i)) if l.contains(&home) || l.contains(" free, ") => {
                        format!("{}<of this machine>", &l[..i + 9])
                    }
                    _ => l.to_owned(),
                };
                s.lines().map(cut).collect::<Vec<_>>().join("\n")
            });
        },
    );
}

#[test]
fn the_server() {
    let dir = tempfile::tempdir().unwrap();
    let mut a = app_in("rtx 3090", dir.path().join("none"));
    a.lock_path = "/home/ana/desk/models.lock".into();
    press(&mut a, KeyCode::Char('3'));
    capture("serve_no_lockfile", &mut a);

    let (mut a, name) = serving(dir.path());
    a.served_status(Err("refused".into()));
    capture("serve_stopped", &mut a);
    served::tests::answered(&mut a, &name);
    capture("serve", &mut a);
    press(&mut a, KeyCode::Char('v'));
    capture("serve_memory", &mut a);
    press(&mut a, KeyCode::Char('v'));
    capture("serve_entry", &mut a);
    press(&mut a, KeyCode::Char('v'));
    capture("serve_projects", &mut a);
    press(&mut a, KeyCode::Char('d'));
    capture("serve_question", &mut a);
}

#[test]
fn the_history() {
    let mut a = app("rtx 3090");
    press(&mut a, KeyCode::Char('4'));
    history::tests::nothing(&mut a, false);
    capture("history_no_database", &mut a);
    history::tests::nothing(&mut a, true);
    capture("history_unused", &mut a);
    press(&mut a, KeyCode::Char('p'));
    capture("history_no_project", &mut a);
    press(&mut a, KeyCode::Esc);
    let names = ["qwen3-30b-a3b", "qwen3-8b"];
    history::tests::sample(&mut a, names, None);
    press(&mut a, KeyCode::Down);
    capture("history", &mut a);
    for view in ["tokens", "memory", "fingerprint"] {
        press(&mut a, KeyCode::Char('v'));
        capture(&format!("history_{view}"), &mut a);
    }
    press(&mut a, KeyCode::Char('p'));
    capture("history_projects", &mut a);
    press(&mut a, KeyCode::Char('p'));
    history::tests::sample(&mut a, names, Some("qwen3-8b"));
    capture("history_model", &mut a);
}

#[test]
fn what_opens_over_a_screen() {
    let mut a = app("rtx 3090");
    press(&mut a, KeyCode::Char('?'));
    capture("keys", &mut a);
    press(&mut a, KeyCode::Esc);
    a.say("added to models.lock; press 3 to serve it: qwen3-8b (ctx 40960, 9.2 GiB)");
    a.warn("the server did not start (exit status: 3); its log is /home/ana/.loadmaster/logs/up.log, and it says that another program has the port");
    capture("message", &mut a);
    press(&mut a, KeyCode::Char('m'));
    capture("messages", &mut a);
    press(&mut a, KeyCode::Esc);
    a.toast = None;
    a.dialog = Some(Dialog::GroupName {
        text: "desk".into(),
    });
    a.lock_path = "/home/ana/desk/models.lock".into();
    capture("group_name", &mut a);
    a.dialog = Some(Dialog::pick(
        "start the server with",
        vec![
            ("every model on its first request".into(), Act::Start(None)),
            (
                "group desk: load qwen3-30b-a3b, qwen3-8b together".into(),
                Act::Start(Some("desk".into())),
            ),
        ],
    ));
    capture("pick", &mut a);
}
