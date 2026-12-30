//! What the tests of the screens share: an app on pretend hardware, the screen as text,
//! keys, and a private home with fakes for what is outside this program.

use std::path::PathBuf;

use ratatui::Terminal;
use ratatui::backend::TestBackend;

use super::*;

#[path = "../../../tests/support/hub.rs"]
pub(super) mod fake_hub;
#[path = "../../../../loadmaster-store/tests/support/registry.rs"]
pub(super) mod fake_registry;

pub(super) fn workspace() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

pub(super) fn model(file: &str) -> Model {
    let path = workspace().join("fixtures/gguf").join(file);
    Model {
        name: file.split('/').next().unwrap().to_owned(),
        source: "path",
        info: Box::new(ModelInfo::open(&path).unwrap()),
    }
}

pub(crate) fn app_in(pretend: &str, lock: PathBuf) -> App {
    let models = [
        "qwen3-8b/Qwen3-8B-Q4_K_M.gguf",
        "qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf",
    ]
    .map(model)
    .into_iter()
    .collect();
    let hw = crate::HwArgs {
        pretend: Some(pretend.to_owned()),
        hw_file: None,
    };
    App::new(models, loadmaster_hw::pretend(pretend).unwrap(), lock, hw)
}

pub(crate) fn app(pretend: &str) -> App {
    app_in(pretend, PathBuf::from("/nonexistent/models.lock"))
}

pub(super) fn buffer(app: &mut App, width: u16, height: u16) -> ratatui::buffer::Buffer {
    let mut t = Terminal::new(TestBackend::new(width, height)).unwrap();
    t.draw(|f| app.draw(f)).unwrap();
    t.backend().buffer().clone()
}

pub(super) fn screen_at(app: &mut App, width: u16, height: u16) -> String {
    let buf = buffer(app, width, height);
    (0..height)
        .map(|y| {
            (0..width)
                .map(|x| buf[(x, y)].symbol())
                .collect::<String>()
                .trim_end()
                .to_owned()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub(crate) fn screen(app: &mut App) -> String {
    screen_at(app, 150, 44)
}

/// The smallest terminal that must read well.
pub(super) fn small(app: &mut App) -> String {
    screen_at(app, 80, 24)
}

/// Every one of `words` is on both a small and a wide screen.
#[track_caller]
pub(super) fn shows(app: &mut App, words: &[&str]) {
    for s in [small(app), screen(app)] {
        for w in words {
            assert!(s.contains(w), "no `{w}` in:\n{s}");
        }
    }
}

pub(crate) fn press(app: &mut App, code: KeyCode) {
    app.key(KeyEvent::new(code, KeyModifiers::NONE));
}

pub(super) fn keys(app: &mut App, text: &str) {
    for c in text.chars() {
        press(app, KeyCode::Char(c));
    }
}

/// Run the app until `done`, as its loop does.
#[track_caller]
pub(super) fn wait(app: &mut App, what: &str, done: impl Fn(&mut App) -> bool) {
    let start = Instant::now();
    loop {
        app.tick();
        if done(app) {
            return;
        }
        if start.elapsed() > Duration::from_secs(60) {
            let said: Vec<String> = app.said.iter().map(|s| s.text.clone()).collect();
            panic!("no {what} after a minute; {said:?}\n{}", screen(app));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Wait until the screen has `text`.
#[track_caller]
pub(super) fn wait_for(app: &mut App, text: &str) {
    wait(app, text, |a| screen(a).contains(text));
}

pub(super) fn last_said(app: &App) -> &str {
    app.said.last().map_or("", |s| s.text.as_str())
}

const HOME: &str = "LM_TUI_TEST_HOME";

/// Run `body` with a home of its own, where the stores, the state and the network addresses
/// are private. Environment variables are for a whole process, so this runs the test
/// `name` again in a new one, with the variables of `vars` too.
#[track_caller]
pub(super) fn at_home(
    name: &str,
    vars: impl FnOnce(&Path) -> Vec<(&'static str, String)>,
    body: impl FnOnce(&Path),
) {
    if let Some(home) = std::env::var_os(HOME) {
        return body(Path::new(&home));
    }
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path();
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args([&format!("cmd::tui::{name}"), "--exact", "--nocapture"])
        .env(HOME, home)
        .env("LM_TUI_TEST_EXE", std::env::current_exe().unwrap())
        .env("HOME", home)
        .env("LOADMASTER_HOME", home.join("state"))
        .env("HF_HUB_CACHE", home.join("hub"))
        .env("OLLAMA_MODELS", home.join("ollama"))
        // Nobody listens there: a test that forgets its fake fails at once.
        .env("HF_ENDPOINT", "http://127.0.0.1:9")
        .env("LOADMASTER_OLLAMA_REGISTRY", "http://127.0.0.1:9")
        .env_remove("LOADMASTER_STATE_DB")
        .env_remove("HF_HOME")
        .env_remove("HF_TOKEN");
    cmd.envs(vars(home));
    let out = cmd.output().unwrap();
    if !out.status.success() {
        // What a server or a runtime wrote, before the directory goes.
        for log in std::fs::read_dir(home.join("state/logs"))
            .into_iter()
            .flatten()
        {
            let path = log.unwrap().path();
            eprintln!(
                "{}:\n{}",
                path.display(),
                std::fs::read_to_string(&path).unwrap()
            );
        }
    }
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "{text}");
    assert!(text.contains("1 passed"), "no test {name}: {text}");
}

const ARGS: &str = "LM_TUI_TEST_ARGS";

/// This test binary as the `loadmaster` program: a server or a runtime that a test starts.
#[test]
fn stand_in() {
    use clap::Parser;
    let Ok(args) = std::env::var(ARGS) else {
        return;
    };
    let args = args.split('\x1f').filter(|a| !a.is_empty());
    let code = match crate::run(crate::Cli::parse_from(
        ["loadmaster"].into_iter().chain(args),
    )) {
        Ok(code) if code == ExitCode::SUCCESS => 0,
        Ok(_) => 1,
        Err(e) => {
            eprintln!("error: {e:#}");
            3
        }
    };
    std::process::exit(code);
}

/// An app for actions that refuse pretend hardware: the hardware comes from a file.
#[cfg(unix)]
pub(super) fn real_app(home: &Path) -> App {
    let mut hw = loadmaster_hw::FakeHw::rtx_4090();
    hw.0.gpus[0].bandwidth_bytes_s = Some(1_008_000_000_000);
    let file = home.join("hw.json");
    std::fs::write(&file, serde_json::to_string(&hw.0).unwrap()).unwrap();
    let args = crate::HwArgs {
        pretend: None,
        hw_file: Some(file),
    };
    let models = [
        "qwen3-8b/Qwen3-8B-Q4_K_M.gguf",
        "qwen3.5-0.8b/Qwen3.5-0.8B-Q4_K_M.gguf",
    ]
    .map(model)
    .into_iter()
    .collect();
    let mut app = App::new(models, hw.0, home.join("models.lock"), args);
    let program = workspace().join("crates/loadmaster/tests/support/stand-in.sh");
    app.runtime_bin = program.display().to_string();
    app.program = program;
    app
}

#[test]
fn header_shows_hardware_and_settings() {
    let mut a = app("rtx 3090");
    let all = ["RTX 3090", "1 Find", "[2 Library]", "3 Serve", "4 History"];
    shows(&mut a, &all);
    shows(&mut a, &["ctx auto", "○ stopped"]);
    press(&mut a, KeyCode::Right);
    press(&mut a, KeyCode::Char('r'));
    shows(&mut a, &["ctx 4k", "runtime llama.cpp"]);
}

#[test]
fn tabs_switch_screens_and_escape_goes_back_without_quitting() {
    let mut a = app("rtx 3090");
    press(&mut a, KeyCode::Tab);
    assert_eq!(a.screen, Screen::Serve);
    press(&mut a, KeyCode::BackTab);
    for (key, want) in [
        ('1', Screen::Find),
        ('3', Screen::Serve),
        ('4', Screen::History),
        ('2', Screen::Library),
    ] {
        press(&mut a, KeyCode::Char(key));
        assert_eq!(a.screen, want);
    }
    press(&mut a, KeyCode::Esc);
    assert_eq!(a.exit, None);
    press(&mut a, KeyCode::Char('q'));
    assert_eq!(a.exit, Some(None));
}

#[test]
fn help_has_the_keys_of_the_open_screen_first() {
    let help = |a: &mut App| {
        press(a, KeyCode::Char('?'));
        let mut all = String::new();
        for _ in 0..12 {
            all.push_str(&small(a));
            for _ in 0..4 {
                press(a, KeyCode::Down);
            }
        }
        press(a, KeyCode::Esc);
        assert!(a.overlay.is_none());
        all
    };
    let mut a = app("rtx 3090");
    let of = |a: &mut App, words: &[&str]| {
        let all = help(a);
        for want in words.iter().chain(&[
            "stop a download",
            "lm import",
            "lm probe",
            "lm report",
            "Every screen",
        ]) {
            assert!(all.contains(want), "no `{want}`");
        }
    };
    of(&mut a, &["clean up", "filter by name"]);
    press(&mut a, KeyCode::Char('U'));
    of(&mut a, &["delete the chosen copies"]);
    press(&mut a, KeyCode::Char('3'));
    of(&mut a, &["remove from models.lock", "unload the model"]);
}

#[test]
fn a_small_terminal_says_what_it_needs() {
    let mut a = app("rtx 3090");
    assert!(screen_at(&mut a, 40, 10).contains("This terminal is 40x10"));
    // Eight GPUs take one line.
    let mut a = app("8x rtx 3090");
    shows(&mut a, &["8x RTX 3090", "qwen3-8b"]);
}

#[test]
fn a_job_shows_its_progress_and_stops_when_the_user_says_so() {
    let mut a = app("rtx 3090");
    let run = |a: &mut App| {
        a.start_job(jobs::Kind::Download, "hf://a/b.gguf", |cx| {
            cx.say("file 1 of 2");
            while cx.at(3 << 20, 12 << 20).is_continue() {
                std::thread::sleep(Duration::from_millis(5));
            }
            anyhow::bail!("cancelled")
        })
    };
    assert!(run(&mut a));
    wait_for(&mut a, "25% of 12.0 MiB");
    shows(&mut a, &["download b.gguf", "file 1 of 2"]);
    // One download at a time.
    assert!(!run(&mut a));
    press(&mut a, KeyCode::Char('K'));
    shows(&mut a, &["stop the download?", "the part on disk stays"]);
    // Enter is no answer to such a question.
    press(&mut a, KeyCode::Enter);
    assert!(a.dialog.is_some());
    press(&mut a, KeyCode::Char('n'));
    assert!(a.job_runs(jobs::Kind::Download));
    press(&mut a, KeyCode::Char('K'));
    press(&mut a, KeyCode::Char('y'));
    wait(&mut a, "end", |a| a.jobs.is_empty());
    assert!(last_said(&a).contains("download stopped: the part on disk stays"));
}

#[test]
fn quitting_asks_first_while_a_job_runs() {
    let mut a = app("rtx 3090");
    a.start_job(jobs::Kind::Bench, "m", |cx| {
        while !cx.cancelled() {
            std::thread::sleep(Duration::from_millis(5));
        }
        anyhow::bail!("cancelled")
    });
    press(&mut a, KeyCode::Char('q'));
    assert_eq!(a.exit, None);
    shows(
        &mut a,
        &["quit while work is running?", "Quitting stops it"],
    );
    press(&mut a, KeyCode::Esc);
    assert_eq!(a.exit, None);
    // Printing the launch command quits too, so it asks too, and then still prints it.
    press(&mut a, KeyCode::Char('Q'));
    press(&mut a, KeyCode::Char('y'));
    let printed = a.exit.take().flatten().unwrap();
    assert!(printed.starts_with("llama-server"), "{printed}");
    a.end_jobs();
    assert!(a.jobs.is_empty());

    // Ctrl-C twice also quits.
    a.start_job(jobs::Kind::Group, "g", |_| {
        std::thread::sleep(Duration::from_millis(100));
        Ok(jobs::Outcome::Group("done".into()))
    });
    let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
    a.key(ctrl_c);
    shows(&mut a, &["Quitting waits until it is done"]);
    a.key(ctrl_c);
    assert_eq!(a.exit, Some(None));
    a.end_jobs();
    assert!(a.jobs.is_empty());
}

#[test]
fn a_job_that_fails_or_panics_says_so_until_the_user_has_seen_it() {
    let mut a = app("rtx 3090");
    a.start_job(jobs::Kind::Outdated, "x", |_| panic!("boom"));
    wait(&mut a, "end", |a| a.jobs.is_empty());
    a.toast = None;
    shows(&mut a, &["update check x failed", "m shows why"]);
    press(&mut a, KeyCode::Char('m'));
    shows(&mut a, &["messages", "an internal error"]);
    press(&mut a, KeyCode::Esc);
    assert!(!small(&mut a).contains("m shows why"));
}

#[test]
fn without_colour_the_selection_and_the_open_tab_still_show() {
    use ratatui::style::{Color, Modifier};
    let mut a = app("rtx 3090");
    a.colors = Colors::None;
    let buf = buffer(&mut a, 80, 24);
    assert!(
        buf.content
            .iter()
            .all(|c| c.fg == Color::Reset && c.bg == Color::Reset)
    );
    let reversed: String = buf
        .content
        .iter()
        .filter(|c| c.modifier.contains(Modifier::REVERSED))
        .map(|c| c.symbol())
        .collect();
    assert!(reversed.contains("2 Library") && reversed.contains("▌"));
    a.colors = Colors::Indexed;
    let buf = buffer(&mut a, 80, 24);
    assert!(
        buf.content
            .iter()
            .all(|c| !matches!(c.fg, Color::Rgb(..)) && !matches!(c.bg, Color::Rgb(..)))
    );
}

#[test]
fn a_scan_keeps_marks_and_the_selection_on_their_models() {
    let mut a = app("rtx 3090");
    a.scanning = Some(Instant::now());
    let before = a.models.selected().unwrap();
    let name = a.models.models[before].name.clone();
    press(&mut a, KeyCode::Char(' '));
    assert_eq!(a.models.marked(), [before]);
    press(&mut a, KeyCode::Up);
    let mut models: Vec<Model> = std::mem::take(&mut a.models.models);
    // `take` leaves the marks; put the same models back in another order, and one more.
    a.models.models = models
        .iter()
        .map(|m| Model {
            name: m.name.clone(),
            source: m.source,
            info: m.info.clone(),
        })
        .collect();
    models.reverse();
    models.push(model("gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf"));
    a.scanned(Scanned {
        models,
        unreadable: vec!["x.gguf: truncated".into()],
        snap: None,
        select: None,
    });
    let now = a.models.selected().unwrap();
    assert_eq!(a.models.models[now].name, name);
    assert_eq!(a.models.marked(), [now]);
    assert!(small(&mut a).contains("1 not readable"));
    // A download selects its model.
    let models = ["gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf"].map(model);
    a.scanned(Scanned {
        models: models.into_iter().collect(),
        unreadable: Vec::new(),
        snap: None,
        select: Some("gemma-3-12b".into()),
    });
    assert_eq!(a.models.selected(), Some(0));
}

#[test]
fn the_first_scan_says_what_it_does() {
    let mut a = app("rtx 3090");
    a.models_replace(Vec::new(), Vec::new(), None);
    a.scanning = Some(Instant::now());
    shows(&mut a, &["reading the model folders", "Ollama"]);
    a.scanning = None;
    shows(&mut a, &["No model on this machine yet", "Press 1"]);
}
