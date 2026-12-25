//! The filters of Find: the types in the title of the list, the line that says which filters
//! are on, and the panel that changes them.

use ratatui::Frame;
use ratatui::crossterm::event::KeyCode;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph};

use super::super::widgets::{self, bold, fg, pal};
use super::super::{App, Screen};
use super::{Filters, Fit, GOALS, State};
use crate::{SizeClass, SuggestKind, SuggestSort};

/// The types of `suggest --kind`, in the order of `v`.
pub(super) const KINDS: [(SuggestKind, &str); 5] = [
    (SuggestKind::All, "all"),
    (SuggestKind::Chat, "chat"),
    (SuggestKind::Vision, "vision"),
    (SuggestKind::Audio, "audio"),
    (SuggestKind::Embed, "embed"),
];

/// Every type, and each model with its best quant. A model that does not fit shows why.
pub(super) const NONE: Filters = Filters {
    kind: SuggestKind::All,
    size: None,
    fit: Fit::Any,
    disk: false,
    quants: false,
    moe: false,
    min_tok_s: None,
    anyone: false,
};

const SIZES: [(Option<SizeClass>, &str); 5] = [
    (None, "any"),
    (Some(SizeClass::Small), "up to 4B"),
    (Some(SizeClass::Medium), "4-12B"),
    (Some(SizeClass::Large), "12-30B"),
    (Some(SizeClass::Huge), "over 30B"),
];
const FITS: [(Fit, &str); 4] = [
    (Fit::Any, "all"),
    (Fit::Runs, "runs here"),
    (Fit::Gpu, "all on the GPU"),
    (Fit::Offload, "with offload"),
];
const DISKS: [(bool, &str); 2] = [(false, "all"), (true, "has room")];
const QUANTS: [(bool, &str); 2] = [(false, "best"), (true, "every one")];
const ARCHS: [(bool, &str); 2] = [(false, "any"), (true, "MoE only")];
const SPEEDS: [(Option<u32>, &str); 5] = [
    (None, "any"),
    (Some(10), "10+ tok/s"),
    (Some(20), "20+ tok/s"),
    (Some(40), "40+ tok/s"),
    (Some(80), "80+ tok/s"),
];
const PUBLISHERS: [(bool, &str); 2] = [(false, "known"), (true, "anyone")];
const ORDERS: [(SuggestSort, &str); 3] = [
    (SuggestSort::Trending, "trending"),
    (SuggestSort::Downloads, "downloads"),
    (SuggestSort::New, "newest"),
];

/// The filters of the panel: the name in the line, the name in the panel, and whether a
/// change searches the Hub.
pub(super) const ROWS: [(&str, &str, bool); 9] = [
    ("type", "type", true),
    ("size", "size in parameters", false),
    ("fit", "fit", false),
    ("disk", "disk", false),
    ("quants", "quants of a model", false),
    ("arch", "architecture", false),
    ("speed", "speed", false),
    ("by", "publisher", true),
    ("order", "order of the Hub", true),
];

fn name<T: PartialEq>(of: &[(T, &'static str)], now: &T) -> &'static str {
    let at = of.iter().find(|(v, _)| v == now);
    at.map_or("", |(_, name)| name)
}

/// Go to the next value, or to the one before; after the last comes the first.
fn turn<T: PartialEq + Copy>(of: &[(T, &str)], now: &mut T, next: bool) {
    let at = of.iter().position(|(v, _)| v == now).unwrap_or(0);
    let by = if next { 1 } else { of.len() - 1 };
    *now = of[(at + by) % of.len()].0;
}

impl State {
    /// The keys go to the search box or to the filter panel.
    pub(in super::super) fn owns_keys(&self, screen: Screen) -> bool {
        self.editing || (self.panel.is_some() && screen == Screen::Find)
    }

    pub(super) fn kind_name(&self) -> &'static str {
        name(&KINDS, &self.filters.kind)
    }

    pub(super) fn next_kind(&mut self, next: bool) {
        turn(&KINDS, &mut self.filters.kind, next);
    }

    fn value(&self, row: usize) -> &'static str {
        let f = &self.filters;
        match row {
            0 => self.kind_name(),
            1 => name(&SIZES, &f.size),
            2 => name(&FITS, &f.fit),
            3 => name(&DISKS, &f.disk),
            4 => name(&QUANTS, &f.quants),
            5 => name(&ARCHS, &f.moe),
            6 => name(&SPEEDS, &f.min_tok_s),
            7 => name(&PUBLISHERS, &f.anyone),
            _ => name(&ORDERS, &self.sort),
        }
    }

    fn is_on(&self, row: usize) -> bool {
        let f = &self.filters;
        match row {
            0 => f.kind != NONE.kind,
            1 => f.size.is_some(),
            2 => f.fit != NONE.fit,
            3 => f.disk,
            4 => f.quants,
            5 => f.moe,
            6 => f.min_tok_s.is_some(),
            7 => f.anyone,
            _ => self.sort != SuggestSort::Trending,
        }
    }

    fn set(&mut self, row: usize, next: bool) {
        let f = &mut self.filters;
        match row {
            // The model to replace says which type.
            0 if self.instead.is_some() => return,
            0 => self.next_kind(next),
            1 => turn(&SIZES, &mut f.size, next),
            2 => turn(&FITS, &mut f.fit, next),
            3 => f.disk = !f.disk,
            4 => f.quants = !f.quants,
            5 => f.moe = !f.moe,
            6 => turn(&SPEEDS, &mut f.min_tok_s, next),
            7 => f.anyone = !f.anyone,
            _ => turn(&ORDERS, &mut self.sort, next),
        }
        self.changed(ROWS[row].2);
    }

    /// Show the list with the filters as they are now. The ones that only hide models need
    /// no search, and end none that runs.
    pub(super) fn changed(&mut self, searches: bool) {
        self.refresh();
        if searches {
            self.ask_again();
        }
    }

    pub(super) fn clear(&mut self) {
        let searches = ROWS.iter().enumerate();
        let searches = searches.into_iter().any(|(i, r)| r.2 && self.is_on(i));
        self.filters = NONE;
        self.sort = SuggestSort::Trending;
        self.changed(searches);
    }

    /// `f filters  size any · fit all · … s best for balanced`, the ones that are on in
    /// another colour. The type is in the title of the list.
    pub(super) fn filter_line(&self, width: usize) -> Vec<Line<'static>> {
        let mut spans = vec![Span::styled(" f", bold(pal::ACCENT))];
        for (i, (short, ..)) in ROWS.iter().enumerate().skip(1) {
            let c = if self.is_on(i) { pal::WARN } else { pal::TEXT };
            spans.push(Span::styled(format!(" {short}\u{a0}"), fg(pal::MUTED)));
            // One word, so that a line does not break in it.
            let value = self.value(i).replace(' ', "\u{a0}");
            spans.push(Span::styled(value, bold(c)));
            if i + 1 < ROWS.len() {
                spans.push(Span::styled("\u{a0}·", fg(pal::FAINT)));
            }
        }
        spans.push(Span::styled("  s", bold(pal::ACCENT)));
        spans.push(Span::styled("\u{a0}best\u{a0}for:\u{a0}", fg(pal::MUTED)));
        spans.push(Span::styled(GOALS[self.goal].name(), bold(pal::TEXT)));
        // The no-break spaces keep a name and its value on one line.
        let mut lines = widgets::wrap(&Line::from(spans), width, 3);
        for span in lines.iter_mut().flat_map(|l| &mut l.spans) {
            span.content = span.content.replace('\u{a0}', " ").into();
        }
        lines
    }

    /// The panel, over the list: the rows behind it change at once.
    pub(super) fn panel_draw(&self, f: &mut Frame, body: Rect) {
        let Some(at) = self.panel else { return };
        let width = 54.min(body.width);
        let area = Rect {
            // The names of the models stay in sight.
            x: body.x + body.width - width,
            y: body.y,
            width,
            height: (ROWS.len() as u16 + 3).min(body.height),
        };
        let mut lines: Vec<Line> = ROWS
            .iter()
            .enumerate()
            .map(|(i, (_, label, searches))| {
                let c = if self.is_on(i) { pal::WARN } else { pal::TEXT };
                let on = i == at;
                let value = if on {
                    format!("‹ {} ›", self.value(i))
                } else {
                    format!("  {}", self.value(i))
                };
                let mark = if *searches { "searches" } else { "" };
                let bg = if on {
                    Style::default().bg(pal::SEL_BG)
                } else {
                    Style::default()
                };
                Line::from(vec![
                    Span::styled(if on { "▌" } else { " " }, fg(pal::ACCENT)),
                    Span::styled(format!("{label:<20}"), fg(pal::MUTED)),
                    Span::styled(format!("{value:<19}"), bold(c)),
                    Span::styled(format!("{mark:<9}"), fg(pal::MUTED)),
                ])
                .style(bg)
            })
            .collect();
        lines.push(Line::from(Span::styled(
            " The others only hide rows, and search nothing.",
            fg(pal::MUTED),
        )));
        // The selected one stays in sight in a low terminal.
        let room = usize::from(area.height.saturating_sub(2));
        let from = (at + 1).saturating_sub(room);
        let shown: Vec<Line> = lines.into_iter().skip(from).take(room).collect();
        let keys = [("←→", "change"), ("0", "clear all"), ("Esc", "close")];
        let block = widgets::panel("filters")
            .border_style(fg(pal::ACCENT))
            .title_bottom(widgets::keys_line(&keys, widgets::inside(area)));
        f.render_widget(Clear, area);
        f.render_widget(Paragraph::new(shown).block(block), area);
    }
}

impl App {
    pub(super) fn hub_panel_key(&mut self, row: usize, key: KeyCode) {
        let h = &mut self.hub;
        match key {
            KeyCode::Esc | KeyCode::Char('f' | 'q') => h.panel = None,
            KeyCode::Down | KeyCode::Char('j') => h.panel = Some((row + 1).min(ROWS.len() - 1)),
            KeyCode::Up | KeyCode::Char('k') => h.panel = Some(row.saturating_sub(1)),
            KeyCode::Right | KeyCode::Char('l' | ' ') | KeyCode::Enter => h.set(row, true),
            KeyCode::Left | KeyCode::Char('h') => h.set(row, false),
            KeyCode::Char('0') => h.clear(),
            _ => {}
        }
    }
}
