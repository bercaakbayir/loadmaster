//! Find against a Hub of this process.

use super::super::tests::fake_hub::{self, Hub, Repo as Stored, fixture};
use super::super::tests::{app, at_home, last_said, model, press, screen, shows, wait};
use super::*;

/// `i` on a model of the Library: lighter and stronger ones, and Esc goes back to it.
#[test]
fn a_model_of_the_library_finds_its_alternatives() {
    let test = "hub::tests::a_model_of_the_library_finds_its_alternatives";
    let hub = |_: &std::path::Path| {
        let mut hub = Hub::default();
        for (repo, file) in [
            (
                "google/gemma-3-12b-GGUF",
                "gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf",
            ),
            ("Qwen/Qwen3-8B-GGUF", "qwen3-8b/Qwen3-8B-Q4_K_M.gguf"),
            (
                "Qwen/Qwen3.5-0.8B-GGUF",
                "qwen3.5-0.8b/Qwen3.5-0.8B-Q4_K_M.gguf",
            ),
        ] {
            let name = file.split_once('/').unwrap().1;
            hub.repos.insert(
                repo.into(),
                Stored {
                    files: vec![(name.into(), fixture(file))],
                    tags: vec!["gguf".into()],
                    ..Stored::default()
                },
            );
        }
        vec![("HF_ENDPOINT", fake_hub::serve(hub).0)]
    };
    at_home(test, hub, |_| {
        let mut a = app("rtx 3090");
        let gemma = model("gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf");
        a.models_replace(vec![gemma], Vec::new(), None);
        press(&mut a, KeyCode::Char('i'));
        assert_eq!(a.screen, Screen::Find);
        shows(&mut a, &["lighter and stronger models than", "gemma-3-12b"]);
        // The first model shows before the search ends, and the given one is known at its end.
        loaded(&mut a);
        shows(
            &mut a,
            &[
                "GiB of memory,",
                "11.8B parameters",
                "Qwen/Qwen3-8B-GGUF",
                "lighter",
                "capability",
            ],
        );
        assert!(!screen(&mut a).contains("google/gemma"));
        press(&mut a, KeyCode::Esc);
        assert_eq!(a.screen, Screen::Library);
        // The popular models come now, without the first one of the Library.
        press(&mut a, KeyCode::Char('1'));
        a.tick();
        loaded(&mut a);
        shows(&mut a, &["3 shown · 3 read"]);
        // They are still there after the alternatives to a model.
        press(&mut a, KeyCode::Char('2'));
        press(&mut a, KeyCode::Char('i'));
        assert!(!screen(&mut a).contains("3 shown · 3 read"));
        press(&mut a, KeyCode::Esc);
        press(&mut a, KeyCode::Char('1'));
        a.tick();
        assert!(a.hub.running.is_none());
        shows(&mut a, &["3 shown · 3 read"]);
    });
}

/// What a search found: a mixture of experts, one that was measured, one that the disk has no
/// room for and that is partly on the CPU, and one that hears.
fn found() -> Vec<crate::cmd::suggest::Repo> {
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

/// The answer to a search, with the models of [`found`].
pub(in super::super) fn results(a: &mut App) {
    let mut answer = answer(found(), 40);
    answer.rate_limited = true;
    ended(a, answer);
}

/// Three models of known publishers.
pub(in super::super) fn popular() -> Hub {
    let mut hub = Hub::default();
    for (repo, file) in [
        (
            "unsloth/Qwen3-30B-A3B-GGUF",
            "qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf",
        ),
        (
            "google/gemma-3-12b-GGUF",
            "gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf",
        ),
        (
            "Qwen/Qwen3.5-0.8B-GGUF",
            "qwen3.5-0.8b/Qwen3.5-0.8B-Q4_K_M.gguf",
        ),
    ] {
        let name = file.split_once('/').unwrap().1;
        let repo_of = Stored {
            files: vec![(name.into(), fixture(file))],
            tags: vec!["gguf".into()],
            ..Stored::default()
        };
        hub.repos.insert(repo.into(), repo_of);
    }
    hub
}

/// The listings of the Hub that one search for all types reads.
const LISTINGS: usize = 7;

/// The models on the screen, from the top.
fn repos(a: &App) -> Vec<String> {
    a.hub.rows().iter().map(|s| s.repo.clone()).collect()
}

pub(in super::super) fn loaded(a: &mut App) {
    wait(a, "end of the search", |a| {
        let h = &a.hub;
        h.running.is_none() && h.settles.is_none() && (h.list.is_some() || h.failed())
    });
}

/// What a search gives that looked at `read` repos and found these models.
pub(in super::super) fn answer(repos: Vec<Repo>, read: usize) -> Answer {
    let others = (repos.len()..read).map(|i| format!("other/{i}"));
    Answer {
        read: repos.iter().map(|r| r.id.clone()).chain(others).collect(),
        repos,
        more: false,
        rate_limited: false,
        given: None,
        cached: None,
    }
}

/// A search runs that has not read anything.
fn begins(a: &mut App, id: u64, mode: Mode) {
    a.hub.running = Some((id, Instant::now()));
    a.hub.settles = None;
    a.hub.search = Some(Search {
        scope: a.hub.scope(),
        candidates: PAGE,
        key: Key {
            query: String::new(),
            runtime: crate::Runtime::LlamaCpp,
            ctx: a.settings.ctx(),
            gpu: "auto".into(),
            sort: a.hub.sort,
        },
        mode,
        began: false,
    });
}

/// A search has ended with this answer.
pub(in super::super) fn ended(a: &mut App, answer: Answer) {
    begins(a, 7, Mode::Add);
    a.hub_done(7, Ok(answer));
}

/// Open the panel, go to a filter by its name, and press `→` this many times.
pub(in super::super) fn set(a: &mut App, filter: &str, times: usize) {
    press(a, KeyCode::Char('f'));
    let row = filters::ROWS.iter().position(|(name, ..)| *name == filter);
    for _ in 0..row.unwrap() {
        press(a, KeyCode::Down);
    }
    for _ in 0..times {
        press(a, KeyCode::Right);
    }
    press(a, KeyCode::Esc);
    assert!(a.hub.panel.is_none() && a.screen == Screen::Find);
}

#[test]
fn find_opens_with_models_and_keeps_them_for_the_session() {
    let test = "hub::tests::find_opens_with_models_and_keeps_them_for_the_session";
    // The Hub runs in the process that starts the test again, and is counted there.
    let mut served = None;
    let hub = |_: &std::path::Path| {
        let (url, hub) = fake_hub::serve(popular());
        served = Some(hub);
        vec![("HF_ENDPOINT", url)]
    };
    at_home(test, hub, |home| {
        let mut a = app("rtx 3090");
        a.tick();
        assert!(a.hub.running.is_none(), "Library searches nothing");
        press(&mut a, KeyCode::Char('1'));
        a.tick();
        assert!(a.hub.running.is_some());
        shows(
            &mut a,
            &["searching and reading headers", "K stops", "K stop"],
        );
        loaded(&mut a);
        shows(
            &mut a,
            &["SCORE", "3 shown · 3 read", "score", "best for: balanced"],
        );

        // Without the cache on disk another search would go to the Hub.
        let forget = || std::fs::remove_dir_all(home.join("state/hf")).unwrap();
        forget();
        press(&mut a, KeyCode::Down);
        for key in ['2', '1', '4', '1'] {
            press(&mut a, KeyCode::Char(key));
            a.tick();
            assert!(a.hub.running.is_none());
        }
        assert_eq!(a.hub.table.selected(), Some(1));
        shows(&mut a, &["3 shown · 3 read"]);
        // A new context does not change the list, `R` does. The list stays until then.
        let ctx = |a: &App| a.hub.rows()[1].ctx;
        let was = ctx(&a);
        press(&mut a, KeyCode::Right);
        a.tick();
        assert!(a.hub.running.is_none() && ctx(&a) == was);
        press(&mut a, KeyCode::Char('R'));
        assert!(a.hub.running.is_some());
        shows(&mut a, &["searching again", "SCORE"]);
        loaded(&mut a);
        assert_eq!((ctx(&a), a.hub.table.selected()), (4096, Some(1)));
        // So does an empty search.
        forget();
        press(&mut a, KeyCode::Char('/'));
        press(&mut a, KeyCode::Enter);
        shows(&mut a, &["searching again", "SCORE"]);
        loaded(&mut a);
    });
    if let Some(hub) = served {
        assert_eq!(
            hub.searched(),
            3 * LISTINGS,
            "the first one, R, and the empty search"
        );
    }
}

#[test]
fn s_ranks_the_list_for_another_goal_as_suggest_does() {
    let test = "hub::tests::s_ranks_the_list_for_another_goal_as_suggest_does";
    let mut served = None;
    let hub = |_: &std::path::Path| {
        let (url, hub) = fake_hub::serve(popular());
        served = Some(hub);
        vec![("HF_ENDPOINT", url)]
    };
    at_home(test, hub, |_| {
        use clap::Parser;
        let mut a = app("m4 pro 48gb");
        press(&mut a, KeyCode::Char('1'));
        a.tick();
        loaded(&mut a);
        let mut orders = Vec::new();
        for goal in ["balanced", "speed", "capability"] {
            shows(&mut a, &[&format!("best for: {goal}")]);
            let cli = [
                "loadmaster",
                "suggest",
                "--offline",
                "--all",
                "--kind",
                "all",
                "--for",
                goal,
                "--pretend",
                "m4 pro 48gb",
            ];
            let crate::Command::Suggest(args) = crate::Cli::parse_from(cli).command else {
                panic!("not suggest")
            };
            let of = suggest::find(&args).unwrap();
            let row = |s: &Suggestion| {
                let score = s.score.as_ref().unwrap();
                (s.repo.clone(), s.quant.clone(), score.total, score.goal)
            };
            let want: Vec<_> = of.results.iter().map(row).collect();
            assert_eq!(a.hub.rows().iter().map(row).collect::<Vec<_>>(), want);
            assert_eq!(want.len(), 3);
            orders.push(repos(&a));
            press(&mut a, KeyCode::Down);
            press(&mut a, KeyCode::Char('s'));
            assert!(a.hub.running.is_none());
            assert_eq!(a.hub.table.selected(), Some(0), "the best one");
        }
        assert_ne!(orders[1], orders[2], "{orders:?}");
        assert_eq!(repos(&a), orders[0], "round again");
    });
    if let Some(hub) = served {
        assert_eq!(hub.searched(), LISTINGS);
    }
}

/// A list from the cache shows with its age, and stays when the Hub does not answer.
#[test]
fn an_old_list_shows_from_the_cache_until_the_hub_answers() {
    let test = "hub::tests::an_old_list_shows_from_the_cache_until_the_hub_answers";
    let hub = |_: &std::path::Path| {
        let hub = Hub {
            searches: Some(2 * LISTINGS),
            ..popular()
        };
        vec![("HF_ENDPOINT", fake_hub::serve(hub).0)]
    };
    at_home(test, hub, |home| {
        let open = || {
            let mut a = app("rtx 3090");
            press(&mut a, KeyCode::Char('1'));
            a.tick();
            loaded(&mut a);
            a
        };
        let three_hours_later = || {
            for f in std::fs::read_dir(home.join("state/hf/.search")).unwrap() {
                let f = std::fs::File::options()
                    .write(true)
                    .open(f.unwrap().path())
                    .unwrap();
                let then = std::time::SystemTime::now() - Duration::from_secs(3 * 3600 + 60);
                f.set_modified(then).unwrap();
            }
        };
        let first = repos(&open());
        three_hours_later();
        // The answer of the Hub replaced the one of the cache.
        let mut a = open();
        assert!(!screen(&mut a).contains("from the cache"));
        three_hours_later();
        let mut a = open();
        assert_eq!(repos(&a), first);
        shows(
            &mut a,
            &["from the cache, 3 h old", "the last search failed"],
        );
        assert!(last_said(&a).contains("R tries it again") && last_said(&a).contains("503"));
    });
}

#[test]
fn a_failed_search_says_why_and_does_not_start_again_by_itself() {
    let test = "hub::tests::a_failed_search_says_why_and_does_not_start_again_by_itself";
    // Nobody listens at the address of the Hub.
    at_home(
        test,
        |_| Vec::new(),
        |_| {
            let mut a = app("rtx 3090");
            press(&mut a, KeyCode::Char('1'));
            a.tick();
            loaded(&mut a);
            shows(
                &mut a,
                &["The search failed.", "Enter tries it again", "127.0.0.1:9"],
            );
            for key in ['2', '1'] {
                press(&mut a, KeyCode::Char(key));
                a.tick();
                assert!(a.hub.running.is_none());
            }
            press(&mut a, KeyCode::Enter);
            assert!(a.hub.running.is_some());
        },
    );
}

#[test]
fn k_stops_the_search_and_exl3_starts_none() {
    let test = "hub::tests::k_stops_the_search_and_exl3_starts_none";
    // It takes the connection and never answers.
    let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", silent.local_addr().unwrap());
    at_home(
        test,
        |_| vec![("HF_ENDPOINT", url)],
        |_| {
            let mut a = app("rtx 3090");
            press(&mut a, KeyCode::Char('1'));
            a.tick();
            press(&mut a, KeyCode::Char('K'));
            a.tick();
            assert!(a.hub.running.is_none() && a.dialog.is_none());
            shows(
                &mut a,
                &[
                    "No model is listed yet",
                    "the search was stopped",
                    "Enter lists",
                ],
            );
            press(&mut a, KeyCode::Enter);
            assert!(a.hub.running.is_some());

            let mut a = app("rtx 3090");
            a.settings.runtime = Some(2);
            press(&mut a, KeyCode::Char('1'));
            a.tick();
            assert!(a.hub.running.is_none() && a.said.is_empty());
            shows(&mut a, &["r changes the runtime"]);
            press(&mut a, KeyCode::Char('r'));
            a.tick();
            assert!(a.hub.running.is_some());
        },
    );
}

/// The models show one by one, before the search ends.
#[test]
fn each_model_shows_when_its_header_is_read() {
    let mut a = app("rtx 3090");
    let of = found();
    let add = |a: &mut App, id: u64, i: usize| {
        a.hub_repo(id, &of[i].id, Some(of[i].clone()));
        a.tick();
    };
    press(&mut a, KeyCode::Char('1'));
    begins(&mut a, 9, Mode::Add);
    add(&mut a, 8, 0);
    assert!(!a.hub.has_results(), "an older search");
    add(&mut a, 9, 2);
    shows(&mut a, &["Qwen3-8B", "searching ·", "1 shown", "K stop"]);
    // Nothing of this one runs here.
    a.hub_repo(9, "Qwen/huge-GGUF", None);
    shows(&mut a, &["1 shown · 2 read"]);
    // A better one goes above it, and the best one is selected.
    add(&mut a, 9, 0);
    assert_eq!(a.hub.table.selected(), Some(0));
    assert_eq!(a.hub.rows()[0].repo, of[0].id);
    // The selection of the user stays on its model.
    press(&mut a, KeyCode::Down);
    add(&mut a, 9, 1);
    add(&mut a, 9, 1);
    assert_eq!((a.hub.table.selected(), a.hub.rows().len()), (Some(2), 3));
    assert_eq!(a.hub_selected().unwrap().repo, "Qwen/Qwen3-8B-GGUF");
    press(&mut a, KeyCode::Char('K'));
    shows(&mut a, &["stopped, R searches again", "3 shown"]);
    a.tick();
    assert!(a.hub.running.is_none());

    // `R` changes no row before its end: another context would be next to the old one.
    a.settings.ctx = 1;
    begins(&mut a, 10, Mode::Again);
    add(&mut a, 10, 3);
    assert_eq!(a.hub.rows().len(), 3);
    a.hub_done(10, Ok(answer(vec![of[3].clone()], 1)));
    assert_eq!(repos(&a), [of[3].id.clone()]);
    // Rows of another order of the Hub replace the list when the first one comes.
    begins(&mut a, 11, Mode::Replace);
    a.hub_repo(11, "Qwen/huge-GGUF", None);
    assert_eq!(repos(&a), [of[3].id.clone()]);
    add(&mut a, 11, 0);
    add(&mut a, 11, 1);
    a.hub_done(11, Ok(answer(of[..2].to_vec(), 2)));
    assert_eq!(a.hub.rows().len(), 2);
}

/// Each filter shows the models that it says, at once, and `0` shows all again.
#[test]
fn the_filters_that_hide_models_search_nothing() {
    let mut a = app("rtx 3090");
    press(&mut a, KeyCode::Char('1'));
    results(&mut a);
    a.tick();
    let short = |a: &App| -> Vec<String> {
        let mut names: Vec<String> = a
            .hub
            .rows()
            .iter()
            .map(|s| s.repo.split('/').nth(1).unwrap()[..8].to_owned())
            .collect();
        names.sort();
        names
    };
    let all = ["Qwen3-30", "Qwen3-8B", "Qwen3-Co", "gpt-oss-", "ultravox"];
    assert_eq!(short(&a), all);
    for (filter, times, left, says) in [
        ("size", 1, &all[4..], "up to 4B"),
        ("size", 2, &all[1..2], "4-12B"),
        ("size", 3, &["Qwen3-30", "Qwen3-Co"][..], "12-30B"),
        ("size", 4, &all[3..4], "over 30B"),
        ("fit", 1, &all[..], "runs here"),
        (
            "fit",
            2,
            &["Qwen3-30", "Qwen3-8B", "Qwen3-Co", "ultravox"],
            "all on the GPU",
        ),
        ("fit", 3, &all[3..4], "with offload"),
        // Its best quant is too large, and a smaller one is not.
        (
            "disk",
            1,
            &["Qwen3-30", "Qwen3-8B", "Qwen3-Co", "ultravox"],
            "has room",
        ),
        ("arch", 1, &["Qwen3-30", "Qwen3-Co", "gpt-oss-"], "MoE only"),
        ("speed", 3, &all[..], "40+ tok/s"),
        ("speed", 4, &[], "80+ tok/s"),
    ] {
        set(&mut a, filter, times);
        assert_eq!(short(&a), left, "{filter} {says}");
        let line = screen(&mut a);
        assert!(line.contains(says), "{line}");
        a.tick();
        assert!(a.hub.running.is_none() && a.hub.settles.is_none());
        press(&mut a, KeyCode::Char('0'));
        assert_eq!(short(&a), all);
    }
    // Every quant of a model is a row, next to the others of the model.
    set(&mut a, "quants", 1);
    let rows = a.hub.rows();
    assert_eq!(rows.len(), 10);
    for pair in rows.chunks(2) {
        assert_eq!(pair[0].repo, pair[1].repo);
        assert_ne!(pair[0].quant, pair[1].quant);
        assert_ne!(pair[0].size_bytes, pair[1].size_bytes);
        let score = |s: &Suggestion| s.score.as_ref().unwrap().total;
        assert!(score(&pair[0]) >= score(&pair[1]));
    }
    // All of them: the panel does not take the keys of the list.
    set(&mut a, "size", 1);
    set(&mut a, "arch", 1);
    assert!(a.hub.rows().is_empty());
    shows(&mut a, &["The filters hide the 5 models", "0 clears all"]);
    press(&mut a, KeyCode::Char('0'));
    assert_eq!(short(&a), all);
    a.tick();
    assert!(a.hub.running.is_none());
}

/// A header of a small embedding model.
fn embedding() -> Vec<u8> {
    use loadmaster_model::gguf::writer::GgufWriter;
    use loadmaster_model::gguf::{GgmlType, Value};
    let mut w = GgufWriter::new();
    w.kv("general.architecture", Value::String("bert".into()));
    for (key, n) in [
        ("block_count", 2),
        ("context_length", 512),
        ("embedding_length", 64),
        ("feed_forward_length", 128),
        ("attention.head_count", 4),
    ] {
        w.kv(&format!("bert.{key}"), Value::U32(n));
    }
    w.kv("bert.pooling_type", Value::I32(2));
    for (name, dims) in [
        ("token_embd.weight", [64u64, 100]),
        ("blk.0.attn_q.weight", [64, 64]),
        ("blk.1.attn_q.weight", [64, 64]),
    ] {
        w.tensor(name, &dims, GgmlType::F16);
    }
    w.finish_with_data()
}

/// Models of four types: the Hub lists them with the tags of real ones.
fn types() -> Hub {
    let mut hub = popular();
    let ultravox = "ultravox-llama-3.1-8b";
    let file = |name: &str, bytes| (name.to_owned(), bytes);
    let of = |dir: &str, name: &str| file(name, fixture(&format!("{dir}/{name}")));
    for (repo, tag, files) in [
        (
            "ggml-org/ultravox-8b-GGUF",
            "audio-text-to-text",
            vec![
                of(ultravox, "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"),
                of(ultravox, "mmproj-ultravox-v0_5-llama-3_1-8b-f16.gguf"),
            ],
        ),
        (
            "google/gemma-3-12b-GGUF",
            "image-text-to-text",
            vec![
                of("gemma-3-12b", "gemma-3-12b-it-Q4_K_M.gguf"),
                of("gemma-3-12b", "mmproj-gemma-3-12b-it-F16.gguf"),
            ],
        ),
        (
            "BAAI/bge-tiny-GGUF",
            "feature-extraction",
            vec![file("bge-tiny-F16.gguf", embedding())],
        ),
        (
            "someone/bge-tuned-GGUF",
            "feature-extraction",
            vec![file("bge-tuned-F16.gguf", embedding())],
        ),
    ] {
        let repo_of = Stored {
            files,
            tags: vec!["gguf".into(), tag.into()],
            ..Stored::default()
        };
        hub.repos.insert(repo.into(), repo_of);
    }
    hub
}

fn kinds(a: &App) -> Vec<&'static str> {
    let mut kinds: Vec<_> = a.hub.rows().iter().map(|s| s.kind).collect();
    kinds.sort_unstable();
    kinds
}

#[test]
fn all_types_are_in_the_first_list_and_v_shows_one() {
    let test = "hub::tests::all_types_are_in_the_first_list_and_v_shows_one";
    let mut served = None;
    let hub = |_: &std::path::Path| {
        let (url, hub) = fake_hub::serve(types());
        served = Some(hub);
        vec![("HF_ENDPOINT", url)]
    };
    at_home(test, hub, |home| {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Char('1'));
        a.tick();
        loaded(&mut a);
        assert_eq!(kinds(&a), ["audio", "chat", "chat", "embed", "vision"]);
        shows(&mut a, &["KIND", "[all]", "vision", "audio", "embed"]);
        // Without the cache on disk each search goes to the Hub.
        let forget = || std::fs::remove_dir_all(home.join("state/hf")).unwrap();
        // `chat` is what `--kind chat` is: every model that answers with text.
        for (name, of) in [
            ("[chat]", &["audio", "chat", "chat", "vision"][..]),
            ("[vision]", &["vision"]),
            ("[audio]", &["audio"]),
            ("[embed]", &["embed"]),
        ] {
            forget();
            press(&mut a, KeyCode::Char('v'));
            // The models that are there show at once.
            assert_eq!(kinds(&a), of);
            assert!(a.hub.running.is_none());
            shows(&mut a, &[name]);
            loaded(&mut a);
            assert_eq!(kinds(&a), of);
        }
        // Each type was read before.
        for _ in 0..5 {
            press(&mut a, KeyCode::Char('v'));
            loaded(&mut a);
        }
        // The models by anyone come next to the others.
        forget();
        set(&mut a, "by", 1);
        loaded(&mut a);
        assert_eq!(kinds(&a), ["embed", "embed"]);
        set(&mut a, "by", 1);
        loaded(&mut a);
        assert_eq!(kinds(&a), ["embed"]);
        // The list stays until the Hub has answered in another order.
        forget();
        set(&mut a, "order", 1);
        assert_eq!(kinds(&a), ["embed"]);
        loaded(&mut a);
        assert_eq!(kinds(&a), ["embed"]);
        assert_eq!(a.hub.list.as_ref().unwrap().repos.len(), 1);
    });
    if let Some(hub) = served {
        // All types; chat, vision, audio (3), embed (2); embed by anyone, and by downloads.
        assert_eq!(hub.searched(), LISTINGS + 7 + 2 + 2);
        let log = hub.log.lock().unwrap();
        assert!(log.iter().any(|l| l.contains("sort=downloads")));
    }
}

/// The end of the list reads the next models.
#[test]
fn the_end_of_the_list_loads_more() {
    let test = "hub::tests::the_end_of_the_list_loads_more";
    let mut served = None;
    let hub = |_: &std::path::Path| {
        // Each page has one model that others published, and the third page has ours.
        let mut hub = Hub {
            page: Some(1),
            ..Hub::default()
        };
        for repo in [
            "Qwen/a-GGUF",
            "a/b-GGUF",
            "b/c-GGUF",
            "b/d-GGUF",
            "unsloth/e-GGUF",
        ] {
            let file = "qwen3-8b/Qwen3-8B-Q4_K_M.gguf";
            let repo_of = Stored {
                files: vec![("Qwen3-8B-Q4_K_M.gguf".into(), fixture(file))],
                tags: vec!["gguf".into()],
                ..Stored::default()
            };
            hub.repos.insert(repo.into(), repo_of);
        }
        let (url, hub) = fake_hub::serve(hub);
        served = Some(hub);
        vec![("HF_ENDPOINT", url)]
    };
    at_home(test, hub, |_| {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Char('1'));
        // A filter that is on: the first list does not go on by itself.
        set(&mut a, "size", 2);
        loaded(&mut a);
        assert_eq!(repos(&a), ["Qwen/a-GGUF"]);
        assert!(a.hub.has_more());
        shows(&mut a, &["1 shown · 1 read"]);
        assert!(screen(&mut a).contains("↓ at the end reads more"));
        press(&mut a, KeyCode::Down);
        assert!(a.hub.running.is_some());
        shows(&mut a, &["reading more models", "Qwen/a-GGUF"]);
        loaded(&mut a);
        press(&mut a, KeyCode::End);
        loaded(&mut a);
        assert_eq!(repos(&a), ["Qwen/a-GGUF", "unsloth/e-GGUF"]);
        // Nothing is left.
        assert!(!a.hub.has_more());
        press(&mut a, KeyCode::End);
        press(&mut a, KeyCode::End);
        assert!(a.hub.running.is_none());
    });
    if let Some(hub) = served {
        // The page of each type and four more of the first one: no page twice.
        assert_eq!(hub.searched(), LISTINGS + 4);
    }
}

/// A small machine: the first list goes on without a key.
#[test]
fn a_short_first_list_reads_more_by_itself() {
    // The search that starts ends at once: nobody listens at the address of the Hub.
    let name = "hub::tests::a_short_first_list_reads_more_by_itself";
    at_home(
        name,
        |_| Vec::new(),
        |_| {
            let mut a = app("rtx 3090");
            press(&mut a, KeyCode::Char('1'));
            let mut few = answer(found(), 80);
            few.more = true;
            ended(&mut a, few);
            let search = a.hub.search.as_ref().unwrap();
            assert_eq!((search.candidates, search.mode), (2 * PAGE, Mode::Add));
            a.hub.end_search();
        },
    );
}

#[test]
fn ages() {
    let text = |m: u64| age_text(Duration::from_secs(m * 60));
    assert_eq!(
        [0, 1, 59, 60, 2879, 2880].map(text),
        [
            "less than 1 min",
            "1 min",
            "59 min",
            "1 h",
            "47 h",
            "2 days"
        ]
    );
}

#[test]
fn typing_a_query_and_stale_results_are_dropped() {
    let mut a = app("rtx 3090");
    press(&mut a, KeyCode::Char('1'));
    assert!(screen(&mut a).contains("No model is listed yet"));
    press(&mut a, KeyCode::Char('/'));
    for c in "qwen".chars() {
        press(&mut a, KeyCode::Char(c));
    }
    // Typing `q` while editing does not quit.
    assert!(a.exit.is_none());
    assert!(screen(&mut a).contains("qwen"));
    // A result for a search that is no longer running is ignored.
    a.hub.running = Some((7, Instant::now()));
    a.hub_done(6, Err("old".into()));
    assert!(a.hub.error.is_none());
    a.hub_done(7, Err("offline".into()));
    assert_eq!(a.hub.error.as_deref(), Some("offline"));
}
