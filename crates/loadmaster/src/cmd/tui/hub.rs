//! The Find screen: `suggest` in the background.

mod filters;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, TableState};

use loadmaster_plan::alternatives::Instead;
use loadmaster_plan::explain;
use loadmaster_plan::score::Goal;
use loadmaster_plan::speed::Source;

use super::super::suggest::{self, Filters, Fit, Repo, Suggestion};
use super::widgets::{self, Col, bold, ctx_label, fg, g1, pal};
use super::{App, Msg, Screen, charts};
use crate::cmd::measured::speed_cell;
use crate::cmd::pull::size;
use crate::{SuggestKind, SuggestSort};

/// What the score favours, in the order of `s`: the weights of `suggest --for` (ADR 0035).
/// One search ranks the models for each of them.
pub(super) const GOALS: [Goal; 3] = [Goal::Balanced, Goal::Speed, Goal::Capability];

/// Repos that the first search reads, and each time that the user asks for more.
const PAGE: u32 = 80;
/// A first list goes on by itself until this many models run here, but not past [`ENOUGH`]
/// repos.
const FIRST_ROWS: usize = 40;
const ENOUGH: u32 = 240;
/// A search waits this long after a filter changed: the user may press the key again.
const SETTLE: Duration = Duration::from_millis(400);

/// Which repos a search asks the Hub for: the filters that need it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Scope {
    kind: SuggestKind,
    anyone: bool,
}

/// What a list was planned with. Rows of two of these do not go into one list.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Key {
    query: String,
    runtime: crate::Runtime,
    ctx: Option<u32>,
    gpu: String,
    sort: SuggestSort,
}

/// One search that has ended.
struct Read {
    scope: Scope,
    candidates: u32,
    /// The Hub has others.
    more: bool,
}

/// How the rows of a search go into the list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Next to the ones that are there.
    Add,
    /// They replace a list with other settings, as soon as there is one.
    Replace,
    /// They replace the list at the end: `R`.
    Again,
}

/// The search that runs now.
struct Search {
    scope: Scope,
    candidates: u32,
    key: Key,
    mode: Mode,
    /// It has replaced the list.
    began: bool,
}

/// The models that the searches found.
#[derive(Default)]
pub(super) struct List {
    repos: Vec<Repo>,
    /// The name of each repo that was looked at.
    read: BTreeSet<String>,
    done: Vec<Read>,
    key: Option<Key>,
    rate_limited: bool,
    /// What the model costs that the results are to replace.
    given: Option<String>,
    /// These are from the cache, and the Hub gave them this long ago.
    pub(super) cached: Option<Duration>,
}

impl List {
    fn done(&self, scope: Scope) -> Option<&Read> {
        self.done.iter().find(|r| r.scope == scope)
    }

    fn add(&mut self, name: &str, repo: Option<Repo>) {
        self.read.insert(name.to_owned());
        let Some(repo) = repo else { return };
        match self.repos.iter_mut().find(|r| r.id == repo.id) {
            Some(r) => *r = repo,
            None => self.repos.push(repo),
        }
    }
}

/// What a search gives at its end, or first from the cache.
pub(super) struct Answer {
    pub(super) repos: Vec<Repo>,
    read: Vec<String>,
    pub(super) more: bool,
    pub(super) rate_limited: bool,
    given: Option<String>,
    cached: Option<Duration>,
}

impl From<suggest::Loaded> for Answer {
    fn from(l: suggest::Loaded) -> Self {
        Answer {
            given: l.given_line(),
            repos: l.repos,
            read: l.read,
            more: l.more,
            rate_limited: l.rate_limited,
            cached: l.age,
        }
    }
}

pub(super) struct State {
    /// The text in the search box.
    query: String,
    /// The text of the last search: what the list is for. Empty: the popular models.
    asked: String,
    pub(super) editing: bool,
    /// The row of the open filter panel.
    pub(super) panel: Option<usize>,
    filters: Filters,
    sort: SuggestSort,
    /// Look for lighter and stronger models than this one: its name and its file.
    pub(super) instead: Option<(String, String)>,
    /// The search running now: its id (older results are dropped) and start.
    pub(super) running: Option<(u64, Instant)>,
    search: Option<Search>,
    /// Ends the thread of that search.
    stop: Arc<AtomicBool>,
    /// The user stopped the search, so it does not start again by itself.
    stopped: bool,
    /// No search starts before this.
    settles: Option<Instant>,
    pub(super) list: Option<List>,
    /// The list that the alternatives to one model replaced: `Esc` shows it again.
    before: Option<List>,
    error: Option<String>,
    /// Index into [`GOALS`].
    goal: usize,
    /// The rows of `list` that pass the filters, and whether they are of an older list.
    rows: Vec<Suggestion>,
    stale: bool,
    table: TableState,
}

impl Default for State {
    fn default() -> Self {
        State {
            query: String::new(),
            asked: String::new(),
            editing: false,
            panel: None,
            filters: filters::NONE,
            sort: SuggestSort::Trending,
            instead: None,
            running: None,
            search: None,
            stop: Arc::default(),
            stopped: false,
            settles: None,
            list: None,
            before: None,
            error: None,
            goal: 0,
            rows: Vec::new(),
            stale: false,
            table: TableState::default(),
        }
    }
}

impl State {
    fn rows(&self) -> &[Suggestion] {
        &self.rows
    }

    pub(super) fn has_results(&self) -> bool {
        !self.rows().is_empty()
    }

    pub(super) fn failed(&self) -> bool {
        self.error.is_some()
    }

    /// The Hub has more models for this list.
    pub(super) fn has_more(&self) -> bool {
        let done = self.list.as_ref().and_then(|l| l.done(self.scope()));
        done.is_some_and(|r| r.more)
    }

    pub(super) fn filtered(&self) -> bool {
        self.filters != filters::NONE || self.sort != SuggestSort::Trending
    }

    fn scope(&self) -> Scope {
        Scope {
            // The model to replace says which type.
            kind: match self.instead {
                Some(_) => SuggestKind::Chat,
                None => self.filters.kind,
            },
            anyone: self.filters.anyone,
        }
    }

    fn select_first(&mut self) {
        let first = self.has_results().then_some(0);
        self.table = TableState::default().with_selected(first);
    }

    /// The model that the user has gone down to: its repo and quant.
    fn on(&self) -> Option<(String, String)> {
        let at = self.table.selected().filter(|&i| i > 0);
        let s = self.rows().get(at?)?;
        Some((s.repo.clone(), s.quant.clone()))
    }

    /// The rows for the list, the filters and the goal as they are now. The selection stays
    /// on its model, or else goes to the best one.
    fn refresh(&mut self) {
        self.stale = false;
        let on = self.on();
        let filters = Filters {
            kind: match self.instead {
                Some(_) => SuggestKind::All,
                None => self.filters.kind,
            },
            ..self.filters.clone()
        };
        let goal = GOALS[self.goal];
        self.rows = self.list.as_ref().map_or(Vec::new(), |l| {
            suggest::view(&l.repos, goal, &filters, self.instead.is_some(), usize::MAX)
        });
        let Some((repo, quant)) = on else {
            return self.select_first();
        };
        let rows = self.rows();
        let same = rows.iter().position(|s| s.repo == repo && s.quant == quant);
        match same.or_else(|| rows.iter().position(|s| s.repo == repo)) {
            Some(i) => self.table.select(Some(i)),
            None => self.select_first(),
        }
    }

    /// Drop the search that runs. Its thread ends after the headers that it reads now.
    fn end_search(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.running = None;
        self.search = None;
    }

    /// A filter that needs the Hub has changed. The list stays until there is another one.
    fn ask_again(&mut self) {
        self.end_search();
        self.error = None;
        self.stopped = false;
        self.settles = Some(Instant::now() + SETTLE);
    }
}

/// `5 min`, `3 h`, `2 days`.
fn age_text(age: Duration) -> String {
    match age.as_secs() / 60 {
        0 => "less than 1 min".to_owned(),
        m @ 1..60 => format!("{m} min"),
        m @ 60..2880 => format!("{} h", m / 60),
        m => format!("{} days", m / 1440),
    }
}

/// The model that a typed name means: `hf://org/repo` (a file in it does not matter: the
/// list shows each one) or `ollama://name`.
pub(super) fn named(query: &str) -> Option<String> {
    use loadmaster_store::{remote, remote_ollama};
    let q = query.trim();
    if remote_ollama::Spec::parse(q).is_some() {
        return Some(q.to_owned());
    }
    remote::Spec::parse(q).map(|s| match s.rev.as_str() {
        "main" => format!("hf://{}", s.repo),
        rev => format!("hf://{}@{rev}", s.repo),
    })
}

impl App {
    /// The runtime to search models for: none for exl3.
    fn hub_runtime(&self) -> Option<crate::Runtime> {
        match self.settings.runtime.map(|i| super::RUNTIMES[i]) {
            Some(loadmaster_plan::Runtime::Vllm) => Some(crate::Runtime::Vllm),
            Some(loadmaster_plan::Runtime::Exl3) => None,
            _ => Some(crate::Runtime::LlamaCpp),
        }
    }

    /// Find opens with the popular models that fit: the user presses nothing for them. The
    /// same search starts when a filter needs models that no search has read.
    pub(super) fn hub_tick(&mut self) {
        let h = &mut self.hub;
        if h.stale {
            h.refresh();
        }
        let list = h.list.as_ref();
        let nothing_new = list.is_some_and(|l| {
            let sort = l.key.as_ref().is_none_or(|k| k.sort == h.sort);
            sort && l.done(h.scope()).is_some()
        });
        h.settles = h.settles.filter(|t| Instant::now() < *t);
        let waits = h.settles.is_some();
        let idle = h.running.is_none() && h.error.is_none() && !h.stopped && !waits;
        if self.screen == Screen::Find
            && self.get.is_none()
            && idle
            && !nothing_new
            && self.hub_runtime().is_some()
        {
            self.hub_search(Mode::Add, PAGE);
        }
    }

    /// `R`: the same search again. What is on the screen stays until the answer.
    pub(super) fn hub_refresh(&mut self) {
        if self.hub.running.is_none() {
            let done = self.hub.list.as_ref();
            let done = done.and_then(|l| l.done(self.hub.scope()));
            let candidates = done.map_or(PAGE, |r| r.candidates);
            self.hub_search(Mode::Again, candidates);
        }
    }

    /// `K`: nothing is lost, so there is no question. False when no search runs.
    pub(super) fn hub_stop(&mut self) -> bool {
        let runs = self.hub.running.is_some();
        if runs {
            self.hub.end_search();
            self.hub.stopped = true;
            self.say("the search was stopped");
        }
        runs
    }

    /// The end of the list: read the next repos of the Hub.
    fn hub_more(&mut self) {
        let h = &self.hub;
        if h.running.is_some() || !h.has_more() {
            return;
        }
        let done = h.list.as_ref().and_then(|l| l.done(h.scope()));
        let candidates = done.map_or(0, |r| r.candidates) + PAGE;
        self.hub_search(Mode::Add, candidates.min(crate::MAX_CANDIDATES));
    }

    fn hub_search(&mut self, mode: Mode, candidates: u32) {
        let Some(runtime) = self.hub_runtime() else {
            self.warn("the Hub search covers llama.cpp and vLLM; press r to change runtime");
            return;
        };
        let instead_of = self.hub.instead.as_ref().map(|(_, file)| file.clone());
        let q = match instead_of {
            Some(_) => "",
            None => self.hub.asked.as_str(),
        };
        let scope = self.hub.scope();
        let key = Key {
            query: q.to_owned(),
            runtime,
            ctx: self.settings.ctx(),
            gpu: self.settings.gpu().to_owned(),
            sort: self.hub.sort,
        };
        // Models with other settings do not go into the same list.
        let same = |l: &List| l.key.as_ref() == Some(&key) && l.cached.is_none();
        let mode = match (&self.hub.list, mode) {
            (Some(l), Mode::Add) if !same(l) => Mode::Replace,
            (_, mode) => mode,
        };
        let mut args = crate::SuggestArgs {
            query: (!q.is_empty()).then(|| q.to_owned()),
            kind: scope.kind,
            runtime,
            ctx: key.ctx,
            gpu: key.gpu.clone(),
            sort: key.sort,
            goal: crate::For::Balanced,
            explain: false,
            limit: usize::MAX,
            candidates,
            all: true,
            any_publisher: scope.anyone,
            offline: false,
            json: false,
            speed: Default::default(),
            fits_disk: false,
            size: None,
            fit: None,
            moe: false,
            min_tok_s: None,
            quants: false,
            instead_of,
            hw: self.hw.clone(),
        };
        // On this thread, so that the test fails and says where.
        #[cfg(test)]
        crate::cmd::only_a_fake_hub();
        let id = self.id();
        self.hub.end_search();
        self.hub.running = Some((id, Instant::now()));
        self.hub.search = Some(Search {
            scope,
            candidates,
            key,
            mode,
            began: false,
        });
        self.hub.error = None;
        self.hub.stopped = false;
        self.hub.settles = None;
        let stop = Arc::new(AtomicBool::new(false));
        self.hub.stop = Arc::clone(&stop);
        let nothing_shown = self.hub.list.is_none();
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            if nothing_shown {
                // What an earlier search left on disk shows at once.
                args.offline = true;
                if let Ok(l) = suggest::load(&args, &stop, &|_, _| ())
                    && !l.repos.is_empty()
                {
                    let _ = tx.send(Msg::Hub(id, Ok(l.into())));
                }
                args.offline = false;
            }
            let seen = |name: &str, repo: Option<&Repo>| {
                let repo = repo.cloned().map(Box::new);
                let _ = tx.send(Msg::HubRepo(id, name.to_owned(), repo));
            };
            let r = suggest::load(&args, &stop, &seen)
                .map(Answer::from)
                .map_err(|e| format!("{e:#}"));
            let _ = tx.send(Msg::Hub(id, r));
        });
    }

    /// Look for lighter and stronger models than model `i` of the Library.
    pub(super) fn hub_instead(&mut self, i: usize) {
        let m = &self.models.models[i];
        if m.info.format != loadmaster_model::Format::Gguf {
            let text = format!("{}: only GGUF models are compared with others", m.name);
            return self.warn(text);
        }
        let of = (m.name.clone(), m.info.path.display().to_string());
        self.get = None;
        let shown = self.hub.list.take();
        if self.hub.instead.replace(of).is_none() {
            self.hub.before = shown;
        }
        self.hub.refresh();
        self.screen = Screen::Find;
        self.hub_search(Mode::Add, PAGE);
    }

    /// The list of before the alternatives to a model.
    fn hub_end_instead(&mut self) -> bool {
        let any = self.hub.instead.take().is_some();
        if any {
            self.hub.end_search();
            self.hub.list = self.hub.before.take();
            self.hub.error = None;
            self.hub.stopped = false;
            self.hub.table = TableState::default();
            self.hub.refresh();
        }
        any
    }

    /// Back to the model in the Library, when the results are for one.
    pub(super) fn hub_leave_instead(&mut self) -> bool {
        let any = self.hub_end_instead();
        if any {
            self.screen = Screen::Library;
        }
        any
    }

    /// The search has read one more repo.
    pub(super) fn hub_repo(&mut self, id: u64, name: &str, repo: Option<Repo>) {
        let h = &mut self.hub;
        let Some(search) = h.search.as_mut().filter(|_| {
            // Not a result of an older search.
            h.running.is_some_and(|(i, _)| i == id)
        }) else {
            return;
        };
        match search.mode {
            Mode::Again => return,
            // The old list stays until there is a row for the new one.
            Mode::Replace if !search.began => {
                if repo.is_none() {
                    return;
                }
                search.began = true;
                h.list = None;
            }
            _ => {}
        }
        let list = h.list.get_or_insert_default();
        list.key.get_or_insert_with(|| search.key.clone());
        list.add(name, repo);
        h.stale = true;
    }

    pub(super) fn hub_done(&mut self, id: u64, r: Result<Answer, String>) {
        let h = &mut self.hub;
        if h.running.map(|(i, _)| i) != Some(id) {
            return;
        }
        // After results from the cache the search goes on.
        let cached = matches!(&r, Ok(a) if a.cached.is_some());
        let search = if cached { None } else { h.search.take() };
        if !cached {
            h.running = None;
        }
        match r {
            Ok(a) => {
                let fresh = |l: &List| {
                    l.cached.is_some()
                        || search
                            .as_ref()
                            .is_some_and(|s| s.mode != Mode::Add && !s.began)
                };
                let mut list = match h.list.take() {
                    Some(l) if !fresh(&l) => l,
                    _ => List::default(),
                };
                for name in &a.read {
                    list.add(name, None);
                }
                for repo in a.repos {
                    let name = repo.id.clone();
                    list.add(&name, Some(repo));
                }
                list.given = a.given;
                list.cached = a.cached;
                list.rate_limited = a.rate_limited;
                if let Some(s) = &search {
                    list.done.retain(|r| r.scope != s.scope);
                    list.done.push(Read {
                        scope: s.scope,
                        candidates: s.candidates,
                        more: a.more,
                    });
                    list.key = Some(s.key.clone());
                }
                h.list = Some(list);
                h.refresh();
                self.hub_first_rows();
            }
            Err(e) => {
                if h.list.is_some() {
                    self.warn(format!("the search failed, R tries it again: {e}"));
                }
                self.hub.error = Some(e);
            }
        }
    }

    /// Few of the popular models run on a small machine: read more of them for the first list.
    fn hub_first_rows(&mut self) {
        let h = &self.hub;
        let Some(list) = h.list.as_ref().filter(|l| !l.rate_limited) else {
            return;
        };
        let run = |r: &&Repo| r.quants.iter().any(|q| q.row.fit != "no");
        let few = list.repos.iter().filter(run).count() < FIRST_ROWS;
        let read = list.done(h.scope()).map_or(ENOUGH, |r| r.candidates);
        if few && read < ENOUGH && h.instead.is_none() && !h.filtered() && h.asked.is_empty() {
            self.hub_more();
        }
    }

    fn hub_selected(&self) -> Option<&Suggestion> {
        self.hub.rows().get(self.hub.table.selected()?)
    }

    pub(super) fn hub_key(&mut self, key: KeyEvent) {
        if self.hub.editing {
            match key.code {
                KeyCode::Esc => {
                    self.hub.editing = false;
                    // The box says what the list is for.
                    self.hub.query = self.hub.asked.clone();
                }
                KeyCode::Enter => {
                    self.hub.editing = false;
                    self.hub_end_instead();
                    let query = self.hub.query.trim().to_owned();
                    if let Some(model) = named(&query) {
                        self.hub.query = self.hub.asked.clone();
                        return self.get_open(model);
                    }
                    if query == self.hub.asked && self.hub.list.is_some() {
                        self.hub.end_search();
                        return self.hub_refresh();
                    }
                    self.hub.asked = query;
                    self.hub.list = None;
                    self.hub.refresh();
                    self.hub_search(Mode::Add, PAGE);
                }
                KeyCode::Backspace => {
                    self.hub.query.pop();
                }
                KeyCode::Char(c) => self.hub.query.push(c),
                _ => {}
            }
            return;
        }
        if let Some(row) = self.hub.panel {
            return self.hub_panel_key(row, key.code);
        }
        if let Some(by) = widgets::steps(key.code) {
            let n = self.hub.rows().len();
            if by > 0 && self.hub.table.selected().is_none_or(|i| i + 1 == n) {
                self.hub_more();
            }
            return widgets::step(&mut self.hub.table, n, by);
        }
        match key.code {
            KeyCode::Char('v') if self.hub.instead.is_none() => {
                self.hub.next_kind(true);
                self.hub.changed(true);
            }
            KeyCode::Char('f') => self.hub.panel = Some(0),
            KeyCode::Char('0') => self.hub.clear(),
            KeyCode::Char('s') => {
                self.hub.goal = (self.hub.goal + 1) % GOALS.len();
                self.hub.table = TableState::default();
                self.hub.refresh();
            }
            KeyCode::Char('/') => self.hub.editing = true,
            KeyCode::Enter => match self.hub_selected() {
                Some(s) if s.file.is_some() => {
                    let model = format!("hf://{}", s.repo);
                    self.get_open(model);
                }
                Some(s) => {
                    let text = format!(
                        "{} has no GGUF file, and loadmaster downloads those only: `hf download {}` gets it",
                        s.repo, s.repo
                    );
                    self.warn(text);
                }
                None if self.hub.running.is_none() => self.hub_search(Mode::Add, PAGE),
                None => {}
            },
            KeyCode::Char('c') => {
                let Some(s) = self.hub_selected() else { return };
                let cmd = match &s.file {
                    Some(file) => format!("loadmaster pull hf://{}/{file}", s.repo),
                    None => format!("hf download {}", s.repo),
                };
                let how = widgets::copy(&cmd);
                self.say(format!("`{cmd}` {how}"));
            }
            KeyCode::Char('C') => {
                let Some(s) = self.hub_selected() else { return };
                let cmd = s.plan.clone();
                let how = widgets::copy(&cmd);
                self.say(format!("`{cmd}` {how}"));
            }
            _ => {}
        }
    }

    pub(super) fn hub_draw(&mut self, f: &mut Frame, area: Rect) {
        if self.hub.stale {
            self.hub.refresh();
        }
        let line = self
            .hub
            .filter_line(usize::from(area.width).saturating_sub(2));
        let [search, active, body] = Layout::vertical([
            Constraint::Length(3),
            Constraint::Length(line.len() as u16),
            Constraint::Min(5),
        ])
        .areas(area);
        f.render_widget(Paragraph::new(line), active);
        self.hub_draw_list(f, search, body);
        self.hub.panel_draw(f, body);
    }

    fn hub_draw_list(&mut self, f: &mut Frame, search: Rect, body: Rect) {
        let h = &self.hub;
        let mut spans = vec![Span::styled("/ ", fg(pal::ACCENT))];
        let mut title = "search the Hub";
        if let Some((name, _)) = h.instead.as_ref().filter(|_| !h.editing) {
            title = "lighter and stronger models than";
            let given = h.list.as_ref().and_then(|f| f.given.clone());
            spans = vec![Span::styled(
                given.unwrap_or_else(|| name.clone()),
                bold(pal::TEXT),
            )];
        } else if h.query.is_empty() && !h.editing {
            spans.push(Span::styled(
                "press / and type a name, hf://org/repo or ollama://name",
                fg(pal::MUTED),
            ));
        } else {
            spans.push(Span::styled(h.query.clone(), bold(pal::TEXT)));
        }
        if h.editing {
            spans.push(Span::styled("▏", fg(pal::ACCENT)));
        }
        let border = if h.editing { pal::ACCENT } else { pal::FAINT };
        let line = widgets::cut_line(Line::from(spans), widgets::inside(search));
        f.render_widget(
            Paragraph::new(line).block(widgets::panel(title).border_style(fg(border))),
            search,
        );

        let title = match h.instead {
            Some(_) => Line::from(Span::styled(" models in its place ", bold(pal::ACCENT))),
            None => {
                let mut title =
                    widgets::views(&filters::KINDS.map(|(_, name)| name), h.kind_name());
                title.push_span(Span::styled("v", bold(pal::ACCENT)));
                title.push_span(Span::styled(" type ", fg(pal::MUTED)));
                title
            }
        };
        let read = h.list.as_ref().map_or(0, |l| l.read.len());
        let mut count = Line::from(Span::styled(
            format!(" {} shown ", h.rows().len()),
            bold(pal::TEXT),
        ));
        let of = format!("· {read} read ");
        if title.width() + count.width() + of.len() + 3 < usize::from(body.width) {
            count.push_span(Span::styled(of, fg(pal::MUTED)));
        }
        let block = widgets::titled(title).title(count.right_aligned());
        let w = widgets::inside(body);
        let say = |lines: Vec<Line<'static>>| Paragraph::new(widgets::wrap_all(&lines, w, 0));
        if let Some((_, t)) = h.running
            && h.rows().is_empty()
        {
            let lines = widgets::hint_lines(
                &format!(
                    "{} searching and reading headers · {:.0} s",
                    widgets::spinner(t),
                    t.elapsed().as_secs_f64()
                ),
                &[
                    "The models that fit this machine show here, the best score first.",
                    "It reads a small part of one file of each repo. The next search is faster.",
                    "K stops the search.",
                ],
            );
            return f.render_widget(say(lines).block(block), body);
        }
        if let Some(e) = &h.error
            && h.rows().is_empty()
        {
            let mut lines = widgets::hint_lines(
                "The search failed.",
                &["Enter tries it again. / searches by name."],
            );
            lines.push(Line::from(Span::styled(e.clone(), fg(pal::BAD))));
            return f.render_widget(say(lines).block(block), body);
        }
        let Some(list_of) = &h.list else {
            let first = match self.hub_runtime() {
                Some(_) => "Enter lists the models that fit this machine, the best score first.",
                None => "The search covers llama.cpp and vLLM. r changes the runtime.",
            };
            let lines = widgets::hint_lines(
                "No model is listed yet.",
                &[
                    first,
                    "/ searches by name. A name like ollama://llama3.2 opens an Ollama model.",
                    "Then Enter on a model shows its quants, and Enter on a quant downloads it.",
                ],
            );
            return f.render_widget(say(lines).block(block), body);
        };
        let results = h.rows();
        if results.is_empty() {
            let lines = if !list_of.repos.is_empty() && h.filtered() {
                let hidden = match list_of.repos.len() {
                    1 => "The filters hide the 1 model that was read.".to_owned(),
                    n => format!("The filters hide the {n} models that were read."),
                };
                let mut rest = vec!["0 clears all filters. f changes them."];
                if h.has_more() {
                    rest.push("↓ reads more models from the Hub.");
                }
                widgets::hint_lines(&hidden, &rest)
            } else if h.instead.is_some() {
                widgets::hint_lines(
                    "No lighter or stronger model among the popular ones.",
                    &["Esc goes back to the Library. / searches by name."],
                )
            } else {
                widgets::hint_lines(
                    if h.asked.is_empty() {
                        "No popular model runs on this machine."
                    } else {
                        "No model for this name runs on this machine."
                    },
                    &[
                        "/ changes the search. ← plans with a shorter context, then Enter searches again.",
                    ],
                )
            };
            return f.render_widget(say(lines).block(block), body);
        }

        let selected = h.table.selected().and_then(|i| results.get(i));
        let wide = body.width >= 130;
        let (list, detail) = if wide {
            let [a, b] =
                Layout::horizontal([Constraint::Percentage(62), Constraint::Percentage(38)])
                    .areas(body);
            (a, Some(b))
        } else {
            // The list comes first in a low terminal. The name and why a model does not run
            // keep their place.
            let lines = selected.map_or(0, |s| detail_lines(s, w).len()) as u16 + 2;
            let room = body.height.saturating_sub(13);
            let height = match body.height {
                14.. => lines.min(room.max(4)),
                _ => 0,
            };
            let [a, b] =
                Layout::vertical([Constraint::Min(5), Constraint::Length(height)]).areas(body);
            (a, (height > 3).then_some(b))
        };
        if let (Some(s), Some(area)) = (selected, detail) {
            let title = match &s.score {
                Some(score) => format!("score {} of 100", score.total),
                None => "no score".to_owned(),
            };
            let room = usize::from(area.height.saturating_sub(2));
            let mut lines = detail_lines(s, widgets::inside(area));
            if room < 6 && s.change.is_none() && !s.fit_cell().starts_with('✗') {
                // No room for the parts of the score.
                lines.truncate(1);
                lines.extend(widgets::wrap(&facts(s), widgets::inside(area), 2));
            }
            lines.truncate(room);
            f.render_widget(Paragraph::new(lines).block(widgets::panel(title)), area);
        }

        let instead = h.instead.is_some();
        let rows = results
            .iter()
            .map(|s| {
                let text = |t: String| Line::from(Span::styled(t, fg(pal::TEXT)));
                // The panel next to it has the publisher.
                let name = s.repo.split_once('/').map_or(s.repo.as_str(), |(_, n)| n);
                let name = name.trim_end_matches("-GGUF").to_owned();
                let score = s.score.as_ref().map_or("-".into(), |s| s.total.to_string());
                let short = |p: u64| match p {
                    100_000_000_000.. => format!("{:.0}B", p as f64 / 1e9),
                    _ => suggest::params_text(Some(p)),
                };
                let params = s.params.map_or("-".into(), short)
                    + &s.params_active
                        .map_or(String::new(), |a| format!("/{}", short(a)));
                let mut cells = vec![
                    Line::from(badge(s)),
                    Line::from(Span::styled(score, bold(pal::ACCENT))),
                    Line::from(Span::styled(name, bold(pal::TEXT))),
                    text(format!("{}{}", s.quant, if s.exact { "" } else { "~" })),
                    text(params),
                    text(s.kind.to_owned()),
                    if instead {
                        Line::from(match s.change.map(|c| c.why) {
                            Some(Instead::Stronger) => Span::styled("stronger", fg(pal::KV)),
                            _ => Span::styled("lighter", fg(pal::OK)),
                        })
                    } else {
                        text(g1(s.size_bytes))
                    },
                    Line::from(Span::styled(
                        speed_cell(s.tok_s_x10, s.speed_source),
                        fg(pal::OK),
                    )),
                ];
                if list.width >= 100 {
                    cells.insert(7, text(ctx_label(s.ctx)));
                }
                if list.width < 74 {
                    cells.remove(5);
                }
                cells
            })
            .collect();
        let mut note = Vec::new();
        if let Some((_, t)) = h.running {
            let mode = h.search.as_ref().map(|s| s.mode);
            let what = match mode {
                Some(Mode::Again) => "searching again",
                Some(Mode::Add) if !list_of.done.is_empty() => "reading more models",
                _ => "searching",
            };
            let text = format!(" {} {what} ·", widgets::spinner(t));
            note.push(Span::styled(text, bold(pal::ACCENT)));
        } else if h.error.is_some() {
            note.push(Span::styled(" the last search failed ·", fg(pal::WARN)));
        } else if h.stopped {
            let text = " stopped, R searches again ·";
            note.push(Span::styled(text, fg(pal::WARN)));
        }
        if let Some(age) = list_of.cached {
            let text = format!(" from the cache, {} old ·", age_text(age));
            note.push(Span::styled(text, fg(pal::WARN)));
        }
        let mut foot = String::new();
        if h.running.is_none() && h.has_more() {
            foot.push_str(" ↓ at the end reads more ·");
        }
        if let Some(free) = results.iter().find_map(|r| r.disk.free) {
            foot.push_str(&format!(" disk: {} free ·", size(free)));
        }
        note.push(Span::styled(foot, fg(pal::MUTED)));
        if list_of.rate_limited {
            note.push(Span::styled(
                " rate limited: HF_TOKEN gives more ·",
                fg(pal::WARN),
            ));
        }
        note.push(Span::styled(" sizes in GiB ", fg(pal::MUTED)));
        let mut cols = vec![
            Col::left("FIT", 9),
            Col::right("SCORE", 5),
            Col::rest("MODEL", 16),
            Col::left("QUANT", if list.width < 100 { 8 } else { 12 }),
            Col::right("PARAMS", if list.width < 100 { 10 } else { 12 }),
            Col::left("KIND", 6),
            if instead {
                Col::left("IS", 8)
            } else {
                Col::right("SIZE", 5)
            },
            Col::right("TOK/S", 9),
        ];
        if list.width >= 100 {
            cols.insert(7, Col::right("CTX", 5));
        }
        if list.width < 74 {
            cols.remove(5);
        }
        let block = block.title_bottom(widgets::note(note, list));
        widgets::table(f, list, block, &cols, rows, &mut self.hub.table);
    }
}

fn badge(s: &Suggestion) -> Span<'static> {
    use super::models::Fit;
    match s.fit {
        "gpu" | "offload" if s.disk.too_large() => Span::styled("✗ DISK   ", bold(pal::BAD)),
        "gpu" => Fit::Gpu.badge(),
        "offload" => Fit::Offload.badge(),
        _ => Fit::No.badge(),
    }
}

/// What the model takes: disk, memory, context.
fn facts(s: &Suggestion) -> Line<'static> {
    let mut facts = format!(
        "{} to download · {} of GPU memory · ctx {}",
        size(s.size_bytes),
        explain::gib1(s.gpu_bytes),
        ctx_label(s.ctx)
    );
    if let Some(n) = s.n_cpu_moe {
        facts.push_str(&format!(" · experts of {n} layers on the CPU"));
    }
    Line::from(Span::styled(facts, fg(pal::MUTED)))
}

/// The selected result: why it has its score, and what the table has no room for.
fn detail_lines(s: &Suggestion, w: usize) -> Vec<Line<'static>> {
    let mut lines = vec![Line::from(Span::styled(s.repo.clone(), bold(pal::TEXT)))];
    let fit = s.fit_cell();
    if fit.starts_with('✗') {
        lines.push(Line::from(Span::styled(fit, fg(pal::BAD))));
    }
    if let Some(c) = &s.change {
        lines.push(Line::from(Span::styled(c.line(), fg(pal::TEXT))));
    }
    if let Some(score) = &s.score {
        lines.extend(charts::score_lines(score, w));
    }
    let params = explain::params(s.params_active.and(s.params), s.params_active);
    let params = params.map_or_else(
        || format!("{} parameters", s.params_cell()),
        |p| format!("mixture of experts: {p}"),
    );
    lines.push(Line::from(Span::styled(params, fg(pal::TEXT))));
    if s.tok_s_x10.is_some() {
        let cell = speed_cell(s.tok_s_x10, s.speed_source);
        let (c, from) = match s.speed_source {
            Source::Measured => (pal::OK, "measured on this machine"),
            Source::Calibrated => (pal::TEXT, "estimated, corrected by the benches here"),
            Source::Estimated => (pal::TEXT, "estimated"),
        };
        lines.push(Line::from(vec![
            Span::styled(format!("{cell} tok/s "), bold(c)),
            Span::styled(from, fg(pal::MUTED)),
        ]));
    }
    lines.push(facts(s));
    widgets::wrap_all(&lines, w, 2)
}

#[cfg(test)]
pub(super) mod tests;
