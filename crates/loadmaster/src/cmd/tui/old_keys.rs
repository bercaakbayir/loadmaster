//! Every feature of the TUI before ADR 0042 is still there. The table of the ADR says where
//! each went; this test presses the key that the table has for it, and checks what it does.

use super::captures::{changed, identical};
use super::hub::tests::results;
use super::tests::{app, app_in, at_home, last_said, press, screen, shows};
use super::*;

const ADR: &str = include_str!("../../../../../docs/decisions/0042-tui-layout.md");

struct Row {
    /// `Models: Sort`
    feature: String,
    place: String,
    keys: Vec<KeyCode>,
}

fn key(name: &str) -> KeyCode {
    match name {
        "Tab" => KeyCode::Tab,
        "Shift-Tab" => KeyCode::BackTab,
        "Esc" => KeyCode::Esc,
        "Enter" => KeyCode::Enter,
        "Space" => KeyCode::Char(' '),
        "Home" => KeyCode::Home,
        "End" => KeyCode::End,
        "PgUp" => KeyCode::PageUp,
        "PgDn" => KeyCode::PageDown,
        "↑" => KeyCode::Up,
        "↓" => KeyCode::Down,
        "←" => KeyCode::Left,
        "→" => KeyCode::Right,
        "−" => KeyCode::Char('-'),
        "Ctrl-C" => KeyCode::Null,
        one if one.chars().count() == 1 => KeyCode::Char(one.chars().next().unwrap()),
        other => panic!("what is the key `{other}`?"),
    }
}

/// The rows of the table with the keys.
fn table() -> Vec<Row> {
    let start = ADR.find("| Old screen |").unwrap();
    ADR[start..]
        .lines()
        .take_while(|l| l.starts_with('|'))
        .skip(2)
        .map(|l| {
            let cells: Vec<&str> = l.trim_matches('|').split(" | ").map(str::trim).collect();
            let [screen, old, feature, place, new] = cells[..] else {
                panic!("not five cells: {l}");
            };
            let new = if new == "same" { old } else { new };
            Row {
                feature: format!("{screen}: {feature}"),
                place: place.to_owned(),
                keys: new.split('`').skip(1).step_by(2).map(key).collect(),
            }
        })
        .collect()
}

/// An app where the table says that the key works.
fn at(place: &str, dir: &Path) -> App {
    let mut a = app_in("2x rtx 3090", dir.join("models.lock"));
    let to = |a: &mut App, keys: &str| super::tests::keys(a, keys);
    match place {
        "All" | "Find, Library" | "Library" | "Library, list and detail" => {}
        "Library, Explain view" | "Library, Plan view" | "Library, Speed view" => {}
        "Library, Layers view" => to(&mut a, "p"),
        "Library, detail" => to(&mut a, "p-"),
        "Library, set" => to(&mut a, "  P"),
        "Library, clean-up" => {}
        "Find" => {
            to(&mut a, "1");
            results(&mut a);
        }
        _ if place.starts_with("Serve") => {
            to(&mut a, "a3");
            let name = a.served_names()[0].clone();
            served::tests::answered(&mut a, &name);
        }
        _ if place.starts_with("History") => {
            to(&mut a, "4");
            history::tests::sample(&mut a, ["qwen3-30b-a3b", "qwen3-8b"], None);
        }
        other => panic!("where is `{other}`?"),
    }
    a.toast = None;
    a
}

/// Press the key of the row until the screen has `words`: `v` goes from view to view.
fn until(a: &mut App, key: KeyCode, words: &[&str]) {
    for _ in 0..4 {
        press(a, key);
        let s = super::tests::small(a);
        if words.iter().all(|w| s.contains(w)) {
            return;
        }
    }
    panic!("{key:?} never shows {words:?}:\n{}", screen(a));
}

fn layers_on_gpu(a: &App) -> (u32, u32) {
    let i = a.models.selected().unwrap();
    let p = a.models.plans[i].as_ref().unwrap().placement;
    (p.n_gpu_layers, p.n_cpu_moe)
}

fn check(row: &Row, dir: &Path) {
    let mut a = at(&row.place, dir);
    let a = &mut a;
    let k = &row.keys;
    let said = |a: &App, words: &str| assert!(last_said(a).contains(words), "{}", last_said(a));
    match row.feature.as_str() {
        "All: Go to a screen" => {
            assert_eq!(k[..], [KeyCode::Char('1'), KeyCode::Char('4')]);
            for (i, (screen, _)) in SCREENS.iter().enumerate() {
                press(a, KeyCode::Char(char::from(b'1' + i as u8)));
                assert_eq!(a.screen, *screen);
            }
        }
        "All: Next, previous screen" => {
            press(a, k[0]);
            assert_eq!(a.screen, Screen::Serve);
            press(a, k[1]);
            assert_eq!(a.screen, Screen::Library);
        }
        "All: Context length" => {
            press(a, k[1]);
            press(a, k[1]);
            press(a, k[0]);
            shows(a, &["ctx 4k"]);
        }
        "All: Runtime" => {
            press(a, k[0]);
            shows(a, &["runtime llama.cpp"]);
        }
        "All: GPU" => {
            shows(a, &["2x RTX 3090"]);
            press(a, k[0]);
            assert!(!screen(a).contains("2x RTX 3090"));
        }
        "All: Read the folders and the hardware again" => {
            press(a, k[0]);
            assert!(a.scanning.is_some());
        }
        "All: Stop work in the background" => {
            a.start_job(jobs::Kind::Download, "x", |cx| {
                while !cx.cancelled() {
                    std::thread::sleep(Duration::from_millis(5));
                }
                anyhow::bail!("cancelled")
            });
            press(a, k[0]);
            shows(a, &["stop the download?"]);
            a.cancel_all();
        }
        "All: Messages" => {
            a.say("something");
            press(a, k[0]);
            shows(a, &["messages", "✓ something"]);
        }
        "All: Keys" => {
            press(a, k[0]);
            assert!(a.overlay.as_ref().is_some_and(|o| o.title == "keys"));
        }
        "All: Back" => {
            press(a, KeyCode::Enter);
            press(a, k[0]);
            assert!(a.models.open.is_none() && a.exit.is_none());
        }
        "All: Quit" => {
            press(a, k[0]);
            assert_eq!(a.exit.take(), Some(None));
            a.key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
            assert_eq!(a.exit, Some(None));
        }
        "All: Memory of the GPUs and the RAM" => {
            a.served_status(Err("refused".into()));
            until(a, k[0], &["GPU0", "usable of", "free of"]);
        }

        "Models: Select" => {
            let at = |a: &App| {
                let i = a.models.selected();
                a.models
                    .visible()
                    .iter()
                    .position(|x| Some(*x) == i)
                    .unwrap()
            };
            for (key, want) in k.iter().zip([0, 1, 0, 1, 0, 1]) {
                press(a, *key);
                assert_eq!(at(a), want, "{key:?}");
            }
        }
        "Models: Sort" => {
            press(a, k[0]);
            shows(a, &["sort name"]);
        }
        "Models: Show all, runnable, on GPU" => {
            press(a, k[0]);
            shows(a, &["show runnable"]);
        }
        "Models: Filter by name" => {
            press(a, k[0]);
            super::tests::keys(a, "8b");
            shows(a, &["/8b"]);
            assert_eq!(a.models.visible().len(), 1);
        }
        "Models: The full plan" => {
            press(a, k[0]);
            shows(a, &["[explain]", "WEIGHT"]);
        }
        "Models: Add to `models.lock`" => {
            press(a, k[0]);
            said(a, "3");
            press(a, KeyCode::Enter);
            press(a, KeyCode::Down);
            press(a, k[0]);
            a.served_reload();
            assert_eq!(a.served_names().len(), 2);
        }
        "Models: Copy the launch command" => {
            press(a, k[0]);
            said(a, "command");
            a.said.clear();
            press(a, KeyCode::Enter);
            press(a, k[0]);
            said(a, "command");
        }
        "Models: Layer map" => {
            press(a, k[0]);
            shows(a, &["[layers]", "layer map"]);
        }
        "Models: Bench" => {
            press(a, k[0]);
            // Not under --pretend; `bench.rs` tests the rest.
            said(a, "a bench");
            a.said.clear();
            press(a, KeyCode::Enter);
            press(a, k[0]);
            said(a, "a bench");
        }
        "Models: Mark a model" => {
            press(a, k[0]);
            shows(a, &["1 marked"]);
        }
        "Models: Plan the marked models together" => {
            super::tests::keys(a, "  ");
            press(a, k[0]);
            shows(a, &["a set of 2 models"]);
        }
        "Models: Quit and print the launch command" => {
            press(a, k[0]);
            let printed = a.exit.take().flatten().unwrap();
            assert!(printed.starts_with("llama-server"), "{printed}");
        }
        "Models: Verdict, memory, facts, launch command, warnings" => {
            press(a, k[0]);
            let mut all = super::tests::small(a);
            press(a, KeyCode::End);
            all.push_str(&super::tests::small(a));
            for want in [
                "[plan]",
                "✓ Fits on",
                "GPU memory",
                "KV cache",
                "context",
                "launch command",
                "! ",
            ] {
                assert!(all.contains(want), "no {want} in\n{all}");
            }
        }
        "Models: The measured speed next to the estimate" => {
            press(a, KeyCode::Enter);
            until(a, k[0], &["[speed]", "estimated", "Not measured"]);
        }

        "Set: CPU offload" => {
            press(a, k[0]);
            shows(a, &["CPU offload allowed"]);
        }
        "Set: Write a group" => {
            press(a, k[0]);
            // Not under --pretend; `set.rs` tests the rest.
            said(a, "a group");
        }

        "Layers: Move one layer" => {
            let all = layers_on_gpu(a).0;
            press(a, k[1]);
            press(a, k[1]);
            press(a, k[0]);
            assert_eq!(layers_on_gpu(a).0, all - 1);
        }
        "Layers: Move experts" => {
            press(a, k[1]);
            press(a, k[1]);
            press(a, k[0]);
            assert_eq!(layers_on_gpu(a).1, 1);
        }
        "Layers: Everything on the CPU" => {
            press(a, k[0]);
            assert_eq!(layers_on_gpu(a).0, 0);
        }
        "Layers: Everything on the GPU" | "Layers: The split of the planner" => {
            let all = layers_on_gpu(a);
            press(a, KeyCode::Char('-'));
            assert_ne!(layers_on_gpu(a), all);
            press(a, k[0]);
            assert_eq!(layers_on_gpu(a), all);
        }
        "Layers: Add, copy, explain, with this split" => {
            press(a, k[0]);
            let lock = std::fs::read_to_string(&a.lock_path).unwrap();
            let split = format!("\"{}\"", layers_on_gpu(a).0);
            assert!(lock.contains(&split), "no {split} in {lock}");
            press(a, k[1]);
            said(a, "command");
            press(a, k[2]);
            a.toast = None;
            shows(a, &["[explain]"]);
        }

        "Upkeep: Open the clean-up" => {
            press(a, k[0]);
            shows(a, &["newer files", "identical files"]);
        }
        "Upkeep: Look for newer files" => {
            press(a, KeyCode::Char('U'));
            press(a, k[0]);
            said(a, "no models.lock yet");
        }
        "Upkeep: Look for identical files" => {
            press(a, KeyCode::Char('U'));
            press(a, k[0]);
            assert!(a.job_runs(jobs::Kind::Duplicates));
            a.cancel_all();
        }
        "Upkeep: Choose copies" => {
            press(a, KeyCode::Char('U'));
            identical(a);
            a.toast = None;
            press(a, KeyCode::Down);
            press(a, k[0]);
            shows(a, &["1 chosen"]);
            press(a, k[1]);
            assert!(!screen(a).contains("chosen"));
        }
        "Upkeep: Replace by hard links" | "Upkeep: Delete copies" => {
            press(a, KeyCode::Char('U'));
            identical(a);
            press(a, KeyCode::Char('A'));
            press(a, k[0]);
            let links = row.feature.contains("links");
            shows(a, &[if links { "hard links?" } else { "delete these" }]);
        }
        "Upkeep: The quants of a changed model" => {
            press(a, KeyCode::Char('U'));
            changed(a);
            press(a, k[0]);
            assert!(a.screen == Screen::Find && a.get.is_some());
        }
        "Upkeep: The details of a changed model" => {
            press(a, KeyCode::Char('U'));
            changed(a);
            press(a, k[0]);
            assert!(a.overlay.is_some());
        }

        "Hub: Search, or a `hf://` or `ollama://` name" => {
            press(a, k[0]);
            super::tests::keys(a, "ollama://qwen3");
            press(a, KeyCode::Enter);
            assert!(a.get.is_some());
        }
        "Hub: Popular models, quants, download" => {
            press(a, k[0]);
            assert!(a.get.is_some());
            // `get.rs` tests the download.
            let mut a = app("rtx 3090");
            press(&mut a, KeyCode::Char('1'));
            press(&mut a, k[0]);
            assert!(a.hub.running.is_some());
        }
        "Hub: Copy the pull command" => {
            press(a, k[0]);
            said(a, "pull");
        }
        "Hub: Copy the plan command" => {
            press(a, k[0]);
            said(a, "loadmaster plan");
        }

        "Served: Start the server, with a group" => {
            a.served_status(Err("refused".into()));
            press(a, k[0]);
            // Not under --pretend; `served/tests.rs` tests the rest.
            said(a, "the server");
        }
        "Served: Load the model" => {
            press(a, k[0]);
            said(a, "is loaded already");
        }
        "Served: Unload the model" => {
            press(a, k[0]);
            shows(a, &["unload", "answering 2 requests"]);
        }
        "Served: Stop the server; again: at once" => {
            press(a, k[0]);
            shows(a, &["stop the server?"]);
        }
        "Served: Next panel" => {
            for view in ["[memory]", "[entry]", "[projects]", "[activity]"] {
                press(a, k[0]);
                assert!(super::tests::small(a).contains(view));
            }
        }
        "Served: Older and newer activity" => {
            press(a, k[0]);
            shows(a, &["newer · PgDn, End"]);
            press(a, k[1]);
            assert!(!screen(a).contains("newer · PgDn"));
            press(a, k[0]);
            press(a, k[2]);
            assert!(!screen(a).contains("newer · PgDn"));
        }
        "Served: The log of the model" => {
            press(a, k[0]);
            shows(a, &["has no log yet"]);
        }
        "Served: Remove from `models.lock`" => {
            press(a, k[0]);
            press(a, k[1]);
            assert!(a.served_names().is_empty());
        }
        "Served: State, speed, first token, requests, queue, CPU, GPU" => {
            shows(
                a,
                &["● ready", "▶41.5", "312 ms", "REQ", "WAIT", "87%", "64%"],
            );
        }
        "Served: Memory measured and planned" => {
            until(a, k[0], &["measured 5.0 GiB", "planned "]);
        }
        "Served: Runtime, context, port, restarts, warm, verify" => {
            until(a, k[0], &["llama.cpp", "context", "41001", "restarts"]);
        }
        "Served: Copy a curl line for the model" => {
            press(a, k[0]);
            said(a, "curl http://127.0.0.1:8080/v1/chat/completions");
        }

        "History: Range" => {
            press(a, k[1]);
            shows(a, &["last 30 days"]);
            press(a, k[0]);
            shows(a, &["last 7 days"]);
        }
        "History: One model by hour or day, and its loads" => {
            press(a, KeyCode::Down);
            press(a, k[0]);
            assert!(a.history_open().is_some());
        }
        "History: Memory, CPU, GPU, load time against the plan" => {
            press(a, KeyCode::Down);
            until(a, k[0], &["fingerprint", "planned", "load time", "CPU"]);
        }
        other => panic!("no check for `{other}`: add one"),
    }
}

#[test]
fn every_feature_of_the_old_screens_is_where_the_table_says() {
    // A home of its own: some keys read the stores or ask the network, which is not there.
    at_home(
        "old_keys::every_feature_of_the_old_screens_is_where_the_table_says",
        |_| Vec::new(),
        |home| {
            let rows = table();
            assert!(rows.len() > 50, "only {} rows", rows.len());
            for (i, row) in rows.iter().enumerate() {
                println!("{} → {} {:?}", row.feature, row.place, row.keys);
                let dir = home.join(format!("row-{i}"));
                std::fs::create_dir(&dir).unwrap();
                check(row, &dir);
            }
        },
    );
}
