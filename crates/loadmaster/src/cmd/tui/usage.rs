//! What the disk and the history know about each model of the Library: its bytes, its last
//! use, how often, by which projects, and its last test. It is what `disk`, `history` and
//! `test --last` print (ADR 0037, 0038, 0040).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use loadmaster_state::tests::Record;
use loadmaster_state::{clients, history as store};
use loadmaster_store::disk::Volume;
use loadmaster_store::{Roots, Scan, usage};
use ratatui::style::Style;
use ratatui::text::{Line, Span};

use super::widgets::{bold, fg, pal};
use super::{App, Model, Msg, Screen};
use crate::cmd::StateArgs;
use crate::cmd::gc::size;
use crate::cmd::history::{DAY, Frequency, minute};
use crate::cmd::local;

/// How far back the use of a model is counted. A model with no request in it is unused.
pub(super) const DAYS: u32 = 30;
/// The server writes every 10 seconds.
const REFRESH: Duration = Duration::from_secs(10);

/// A model is its name and its file: a name can be in two stores, and a file have two names.
type Key = (String, PathBuf);

/// The stores at the last scan, with the sizes of the models.
pub(super) struct Disk {
    roots: Roots,
    scan: Scan,
    sizes: HashMap<Key, u64>,
    volumes: Vec<Volume>,
}

impl Disk {
    pub(super) fn new(roots: Roots, scan: Scan) -> Self {
        let all = usage::usage(&roots, &scan);
        Disk {
            sizes: all
                .models
                .into_iter()
                .map(|m| ((m.name, m.path), m.size_bytes))
                .collect(),
            volumes: all.volumes.into_iter().map(|v| v.volume).collect(),
            roots,
            scan,
        }
    }

    /// What can still be written where `path` is.
    fn free(&self, path: &Path) -> Option<u64> {
        let real = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_owned());
        self.volumes
            .iter()
            .filter(|v| real.starts_with(&v.mount))
            .max_by_key(|v| v.mount.as_os_str().len())?
            .free_bytes
    }
}

/// One model.
#[derive(Debug, Clone, Default)]
pub(super) struct Use {
    /// The last request, in Unix seconds.
    pub(super) last_used: Option<i64>,
    pub(super) per_day: f64,
    /// The projects that used it, the one with the most requests first.
    pub(super) projects: Vec<String>,
    /// No request in the last [`DAYS`] days.
    pub(super) unused: bool,
    pub(super) size_bytes: u64,
    /// What can still be written on its disk.
    pub(super) free_bytes: Option<u64>,
}

#[derive(Default)]
pub(super) struct Data {
    /// When this was read, in Unix seconds.
    at: i64,
    pub(super) uses: HashMap<Key, Use>,
    /// The last test of each model file, by its path.
    pub(super) tests: HashMap<String, Record>,
    /// What is free again when no unused model is left.
    pub(super) unused_bytes: u64,
    /// Why a model that shows as unused can have been used.
    pub(super) warning: Option<String>,
}

#[derive(Default)]
pub(super) struct State {
    disk: Option<Arc<Disk>>,
    pub(super) data: Option<Result<Data, String>>,
    reading: bool,
    read_at: Option<Instant>,
}

impl State {
    fn known(&self) -> Option<&Data> {
        self.data.as_ref()?.as_ref().ok()
    }

    pub(super) fn of(&self, m: &Model) -> Option<&Use> {
        self.known()?
            .uses
            .get(&(m.name.clone(), m.info.path.clone()))
    }

    /// How long ago the last use was, for a narrow column.
    pub(super) fn ago(&self, m: &Model) -> String {
        let (Some(d), Some(u)) = (self.known(), self.of(m)) else {
            return String::new();
        };
        match u.last_used.map(|t| (d.at - t).max(0) / DAY) {
            None => "never".to_owned(),
            Some(0) => "today".to_owned(),
            Some(days) => format!("{} d", days.min(999)),
        }
    }

    pub(super) fn test_of(&self, m: &Model) -> Option<&Record> {
        self.known()?
            .tests
            .get(&crate::cmd::model_key(&m.info.path))
    }

    /// Read the history again at the next tick.
    pub(super) fn again(&mut self) {
        self.read_at = None;
    }
}

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

/// The day of a time, as the other screens write it.
pub(super) fn date(at: i64) -> String {
    minute(at)[..10].to_owned()
}

fn read(disk: &Disk, lock: &Path) -> anyhow::Result<Data> {
    let until = now();
    let since = until - i64::from(DAYS) * DAY;
    let lock = local::lockfile(lock)?;
    let db = (StateArgs { state_db: None }).open_existing()?;
    let known = local::known(&disk.scan, lock.as_ref(), &local::last_used(db.as_ref())?);
    let mut requests: HashMap<String, u64> = HashMap::new();
    let mut projects = Vec::new();
    let mut first = None;
    let mut out = Data {
        at: until,
        ..Data::default()
    };
    if let Some(db) = &db {
        first = store::known_since(db)?;
        let sums = store::summaries(db, since, until)?;
        requests = sums.into_iter().map(|s| (s.model, s.requests)).collect();
        projects = clients::usage(db, since, until)?;
        for e in disk.scan.entries.iter().filter(|e| e.info.is_ok()) {
            let path = crate::cmd::model_key(&e.path);
            if let Some(r) = loadmaster_state::tests::latest(db, &path)? {
                out.tests.insert(path, r);
            }
        }
    }
    let often = Frequency::new(since, until, first, HashMap::new());
    let mut unused = HashSet::new();
    for (i, (e, k)) in disk.scan.entries.iter().zip(&known).enumerate() {
        if e.info.is_err() {
            continue;
        }
        let mut by: BTreeMap<&str, u64> = BTreeMap::new();
        for p in projects.iter().filter(|p| k.names.contains(&p.model)) {
            *by.entry(&p.project).or_default() += p.requests;
        }
        let mut by: Vec<(&str, u64)> = by.into_iter().collect();
        by.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        let sum = k.names.iter().filter_map(|n| requests.get(n)).sum();
        let is_unused = k.unused(DAYS, until);
        if is_unused {
            unused.insert(i);
        }
        let key = (e.name.clone(), e.path.clone());
        let one = Use {
            last_used: k.last_used,
            per_day: often.per_day(sum),
            projects: by.into_iter().map(|(p, _)| p.to_owned()).collect(),
            unused: is_unused,
            size_bytes: disk.sizes.get(&key).copied().unwrap_or(e.size_bytes),
            free_bytes: disk.free(&e.path),
        };
        out.uses.insert(key, one);
    }
    out.unused_bytes = usage::bytes_only_in(&disk.roots, &disk.scan, &unused);
    out.warning = local::too_short(first, DAYS, until);
    Ok(out)
}

/// The colour of a test's verdict.
pub(super) fn verdict_style(verdict: &str) -> Style {
    bold(match verdict {
        "pass" => pal::OK,
        "partial" => pal::WARN,
        _ => pal::BAD,
    })
}

impl App {
    pub(super) fn usage_disk(&mut self, disk: Disk) {
        self.models.usage.disk = Some(Arc::new(disk));
        self.models.usage.again();
    }

    pub(super) fn usage_read(&mut self, r: Result<Data, String>) {
        let u = &mut self.models.usage;
        u.reading = false;
        u.data = Some(r);
    }

    pub(super) fn usage_tick(&mut self) {
        let here = self.screen == Screen::Library;
        let u = &mut self.models.usage;
        let due = u
            .read_at
            .is_none_or(|t| here && t.elapsed() > REFRESH && !u.reading);
        let Some(disk) = u.disk.clone().filter(|_| due && !u.reading) else {
            return;
        };
        u.reading = true;
        u.read_at = Some(Instant::now());
        let (tx, lock) = (self.tx.clone(), self.lock_path.clone());
        std::thread::spawn(move || {
            let r = read(&disk, &lock).map_err(|e| format!("{e:#}"));
            let _ = tx.send(Msg::Usage(r));
        });
    }

    /// The use, the disk and the last test of model `i`, a line each. Nothing before they
    /// are read.
    pub(super) fn usage_lines(&self, i: usize) -> Vec<Line<'static>> {
        let m = &self.models.models[i];
        let fact = |k: &str, spans: Vec<Span<'static>>| {
            let mut all = vec![Span::styled(format!("{k:<11} "), fg(pal::MUTED))];
            all.extend(spans);
            Line::from(all)
        };
        let text = |t: String| Span::styled(t, fg(pal::TEXT));
        if let Some(Err(e)) = &self.models.usage.data {
            let why = Span::styled(format!("cannot be read: {e}"), fg(pal::WARN));
            return vec![fact("used", vec![why])];
        }
        let Some(u) = self.models.usage.of(m) else {
            return Vec::new();
        };
        let used = match u.last_used {
            None => "never through loadmaster".to_owned(),
            Some(t) if u.unused => format!("{}, not in the last {DAYS} days", date(t)),
            Some(t) => {
                let by = match u.projects.as_slice() {
                    [] => String::new(),
                    all => format!(" · by {}", all.join(", ")),
                };
                format!("{} · {:.1} requests a day{by}", date(t), u.per_day)
            }
        };
        let mut disk = size(u.size_bytes);
        if let Some(free) = u.free_bytes {
            disk.push_str(&format!(" · {} free", size(free)));
        }
        let test = match self.models.usage.test_of(m) {
            Some(r) => vec![
                Span::styled(r.verdict.clone(), verdict_style(&r.verdict)),
                text(format!(" on {}", date(r.at))),
            ],
            None => vec![text("not yet · t tests it".to_owned())],
        };
        vec![
            fact("used", vec![text(used)]),
            fact("on disk", vec![text(disk)]),
            fact("tested", test),
        ]
    }

    /// What the user must know about the list of unused models.
    pub(super) fn usage_say_unused(&mut self) {
        match self.models.usage.data.as_ref() {
            Some(Ok(d)) => match d.warning.clone() {
                Some(w) => self.warn(w),
                None => self.say(local::NOT_SEEN),
            },
            Some(Err(e)) => {
                let e = format!("the use of the models cannot be read: {e}");
                self.warn(e);
            }
            None => self.say("the use of the models is not read yet"),
        }
    }

    /// The line below the list of unused models.
    pub(super) fn usage_unused_foot(&self) -> String {
        let bytes = self.models.usage.known().map_or(0, |d| d.unused_bytes);
        format!("no request in {DAYS} days · {}", size(bytes))
    }
}

#[cfg(all(test, unix))]
pub(super) mod tests {
    use loadmaster_state::history::{Batch, Usage, record};
    use loadmaster_state::tests::{Check, Part};
    use ratatui::crossterm::event::KeyCode;

    use super::super::tests::{at_home, last_said, model, press, real_app, screen, shows, wait};
    use super::super::tests::{small, wait_for};
    use super::*;

    /// A stored test with one part that is not perfect.
    pub(in crate::cmd::tui) fn tested(path: &str, at: i64) -> Record {
        let part = |name: &str, verdict: &str, numbers: &[(&str, f64)]| Part {
            part: name.into(),
            verdict: verdict.into(),
            reason: None,
            numbers: numbers.iter().map(|(k, v)| ((*k).into(), *v)).collect(),
            checks: Vec::new(),
        };
        let mut tools = part("tools", "partial", &[("passed", 5.0), ("checks", 6.0)]);
        tools.reason = Some("tool.parallel: call_in_content".into());
        tools.checks = vec![Check {
            id: "tool.parallel".into(),
            core: false,
            outcome: "fail".into(),
            detail: Some("call_in_content".into()),
        }];
        Record {
            at,
            model: "Qwen3-30B-A3B".into(),
            quant: "Q4_K_M".into(),
            path: path.into(),
            gpu: "RTX 3090 24GB".into(),
            runtime: "llama.cpp".into(),
            runtime_build: Some("b6000".into()),
            ctx: 40960,
            verdict: "partial".into(),
            parts: vec![
                part("load", "pass", &[("seconds", 3.2)]),
                part(
                    "speed",
                    "pass",
                    &[
                        ("gen_tok_s", 41.2),
                        ("prompt_tok_s", 1830.0),
                        ("ttft_ms", 312.0),
                    ],
                ),
                tools,
                part("output", "pass", &[("passed", 3.0), ("checks", 3.0)]),
            ],
        }
    }

    /// Two projects use the first model of the list, and nobody the other one.
    pub(in crate::cmd::tui) fn sample(a: &mut App) {
        // 2026-12-22 12:00 UTC.
        const NOW: i64 = 1_797_940_800;
        let mut d = Data {
            at: NOW,
            unused_bytes: 5 << 30,
            ..Data::default()
        };
        for (i, m) in a.models.models.iter().enumerate() {
            let used = i == 1;
            let one = Use {
                last_used: used.then_some(NOW - 2 * DAY),
                per_day: 4.2,
                projects: vec!["shop".into(), "blog".into()],
                unused: !used,
                size_bytes: m.info.weight_bytes,
                free_bytes: Some(120 << 30),
            };
            d.uses.insert((m.name.clone(), m.info.path.clone()), one);
            if used {
                let path = crate::cmd::model_key(&m.info.path);
                d.tests.insert(path.clone(), tested(&path, NOW - DAY));
            }
        }
        a.usage_read(Ok(d));
    }

    /// A directory with two model files, which the app scans.
    fn with_files(home: &Path) -> App {
        let mut a = real_app(home);
        let dir = home.join("models");
        std::fs::create_dir(&dir).unwrap();
        for m in &a.models.models {
            let file = m.info.path.file_name().unwrap();
            std::fs::copy(&m.info.path, dir.join(file)).unwrap();
        }
        a.path = vec![dir];
        a.rescan(None);
        wait(&mut a, "use", |a| a.models.usage.data.is_some());
        a
    }

    /// Count `n` requests of `project` at `model`, `days` ago.
    fn requests(model: &str, project: &str, n: u64, days: i64) {
        let mut db = StateArgs { state_db: None }.open().unwrap();
        let at = now() - days * DAY;
        let usage = vec![Usage {
            model: model.into(),
            requests: n,
            ..Usage::default()
        }];
        let batch = Batch {
            at,
            usage,
            ..Batch::default()
        };
        record(&mut db, &batch).unwrap();
        let one = clients::ProjectUsage {
            model: model.into(),
            project: project.into(),
            requests: n,
            errors: 0,
            prompt_tokens: 0,
            gen_tokens: 0,
            gen_seconds: 0.0,
            last_at: at,
        };
        clients::record(&mut db, at, &[one]).unwrap();
    }

    #[test]
    fn the_library_says_who_used_a_model_and_shows_only_the_unused_ones() {
        at_home(
            "usage::tests::the_library_says_who_used_a_model_and_shows_only_the_unused_ones",
            |_| Vec::new(),
            |home| {
                let mut a = with_files(home);
                shows(&mut a, &["never through loadmaster", "on disk", " free"]);
                let i = a.models.selected().unwrap();
                let used = crate::cmd::lock::default_name(&a.models.models[i].info);
                requests(&used, "shop", 30, 2);
                requests(&used, "blog", 60, 40);
                a.models.usage.again();
                wait_for(&mut a, "by shop");
                shows(&mut a, &["1.0 requests a day"]);
                // The 60 requests are older than the range.
                assert!(!screen(&mut a).contains("blog"));
                assert_eq!(a.models.visible().len(), 2);
                for _ in 0..3 {
                    press(&mut a, KeyCode::Char('f'));
                }
                a.toast = None;
                shows(&mut a, &["show unused", "no request in 30 days", "USED"]);
                assert!(a.models.visible().len() == 1 && !a.models.visible().contains(&i));
                assert!(last_said(&a).contains("only requests through"));
            },
        );
    }

    #[test]
    fn a_removal_shows_the_files_asks_and_spares_a_model_of_the_lockfile() {
        at_home(
            "usage::tests::a_removal_shows_the_files_asks_and_spares_a_model_of_the_lockfile",
            |_| Vec::new(),
            |home| {
                let mut a = with_files(home);
                let files = || std::fs::read_dir(home.join("models")).unwrap().count();
                press(&mut a, KeyCode::Char('a'));
                press(&mut a, KeyCode::Char('D'));
                wait(&mut a, "answer", |a| a.jobs.is_empty());
                assert!(a.dialog.is_none());
                let why = last_said(&a);
                assert!(
                    why.contains("is in models.lock as") && why.contains("then x twice"),
                    "{why}"
                );

                press(&mut a, KeyCode::Down);
                let i = a.models.selected().unwrap();
                let file = a.models.models[i].info.path.clone();
                let ask = |a: &mut App| {
                    press(a, KeyCode::Char('D'));
                    wait(a, "question", |a| a.dialog.is_some());
                };
                ask(&mut a);
                let name = file.file_name().unwrap().to_str().unwrap();
                shows(&mut a, &["remove these files?", name, "frees", "no undo"]);
                // Enter is not a yes.
                press(&mut a, KeyCode::Enter);
                press(&mut a, KeyCode::Char('n'));
                assert!(a.jobs.is_empty() && files() == 2);

                // The file is another one than in the question.
                ask(&mut a);
                let bytes = std::fs::read(&file).unwrap();
                std::fs::write(&file, [&bytes[..], b"more"].concat()).unwrap();
                press(&mut a, KeyCode::Char('y'));
                wait(&mut a, "end", |a| a.jobs.is_empty());
                assert!(
                    last_said(&a).contains("the files changed"),
                    "{}",
                    last_said(&a)
                );
                assert_eq!(files(), 2);

                ask(&mut a);
                press(&mut a, KeyCode::Char('y'));
                wait(&mut a, "removal", |a| a.models.models.len() == 1);
                assert!(!file.exists() && files() == 1);
                assert!(last_said(&a).contains("freed"), "{}", last_said(&a));
            },
        );
    }

    #[test]
    fn a_test_runs_in_the_background_and_its_sheet_stays() {
        at_home(
            "usage::tests::a_test_runs_in_the_background_and_its_sheet_stays",
            |_| Vec::new(),
            |home| {
                let mut a = with_files(home);
                press(&mut a, KeyCode::Char('t'));
                shows(&mut a, &["test the model?", "takes some minutes"]);
                press(&mut a, KeyCode::Char('y'));
                assert!(a.job_runs(super::super::jobs::Kind::Test));
                // Its file is in use.
                press(&mut a, KeyCode::Char('D'));
                assert!(last_said(&a).contains("runs in the background"));
                wait(&mut a, "sheet", |a| a.overlay.is_some());
                shows(&mut a, &["load", "speed", "tools", "output", "verdict:"]);
                press(&mut a, KeyCode::Esc);
                wait_for(&mut a, "tested ");
                wait(&mut a, "stored test", |a| {
                    !a.models
                        .usage
                        .data
                        .as_ref()
                        .unwrap()
                        .as_ref()
                        .unwrap()
                        .tests
                        .is_empty()
                });
                press(&mut a, KeyCode::Char('e'));
                for _ in 0..3 {
                    press(&mut a, KeyCode::Char('v'));
                }
                let today = date(now());
                shows(&mut a, &["[test]", "41.2 tok/s", "verdict:", &today]);
                // The speed of the test is a measured speed.
                wait(&mut a, "bench", |a| !a.benches.is_empty());
            },
        );
    }

    #[test]
    fn a_history_that_cannot_be_read_says_so() {
        let mut a = super::super::tests::app("rtx 3090");
        a.models
            .models
            .push(model("gemma-3-12b/gemma-3-12b-it-Q4_K_M.gguf"));
        a.replan();
        a.usage_read(Err("disk error".into()));
        assert!(small(&mut a).contains("cannot be read: disk error"));
        for _ in 0..3 {
            press(&mut a, KeyCode::Char('f'));
        }
        assert!(last_said(&a).contains("disk error"));
        press(&mut a, KeyCode::Char('t'));
        assert!(last_said(&a).contains("real hardware"));
    }
}
