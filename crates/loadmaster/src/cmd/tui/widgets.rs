//! Drawing helpers shared by the screens: the palette, meters, the memory bar, ANSI text
//! from the plan crate, and the clipboard.

use loadmaster_plan::Plan;
use loadmaster_plan::explain::gib1;
use ratatui::layout::{Constraint, Flex, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, BorderType, Borders};

/// The palette. Named by role so the screens agree.
pub(super) mod pal {
    use ratatui::style::Color;
    pub const ACCENT: Color = Color::Rgb(94, 196, 255);
    pub const OK: Color = Color::Rgb(110, 214, 140);
    pub const WARN: Color = Color::Rgb(242, 193, 78);
    pub const BAD: Color = Color::Rgb(240, 98, 98);
    pub const MUTED: Color = Color::Rgb(120, 128, 140);
    pub const FAINT: Color = Color::Rgb(58, 62, 72);
    pub const TEXT: Color = Color::Rgb(220, 224, 230);
    pub const SEL_BG: Color = Color::Rgb(36, 44, 58);
    /// Footprint terms, in the order the bar draws them.
    pub const WEIGHTS: Color = Color::Rgb(94, 156, 255);
    pub const KV: Color = Color::Rgb(190, 132, 255);
    pub const COMPUTE: Color = Color::Rgb(242, 193, 78);
    pub const MMPROJ: Color = Color::Rgb(80, 210, 200);
    pub const OTHER: Color = Color::Rgb(150, 150, 160);
}

pub(super) fn fg(c: Color) -> Style {
    Style::default().fg(c)
}

pub(super) fn bold(c: Color) -> Style {
    Style::default().fg(c).add_modifier(Modifier::BOLD)
}

/// A rounded panel with a title in the accent colour.
pub(super) fn panel(title: impl Into<String>) -> Block<'static> {
    Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(fg(pal::FAINT))
        .title(Span::styled(
            format!(" {} ", title.into()),
            bold(pal::ACCENT),
        ))
}

/// A meter `width` cells wide, `ratio` full, coloured by how full it is.
pub(super) fn meter(width: u16, ratio: f64) -> Vec<Span<'static>> {
    let ratio = ratio.clamp(0.0, 1.0);
    let full = ((f64::from(width) * ratio).round() as u16).min(width);
    let c = if ratio > 0.9 {
        pal::BAD
    } else if ratio > 0.7 {
        pal::WARN
    } else {
        pal::OK
    };
    vec![
        Span::styled("━".repeat(full.into()), fg(c)),
        // Another character, so the meter reads without colour.
        Span::styled("─".repeat((width - full).into()), fg(pal::FAINT)),
    ]
}

fn term_color(key: &str) -> Color {
    match key {
        "weights" => pal::WEIGHTS,
        "kv" => pal::KV,
        "compute" => pal::COMPUTE,
        "mmproj" => pal::MMPROJ,
        _ => pal::OTHER,
    }
}

/// The memory that the plan may use, over all its GPUs.
pub(super) fn gpu_budget(p: &Plan) -> u64 {
    if p.gpus.len() > 1 {
        p.gpus.iter().map(|g| g.usable_bytes).sum()
    } else {
        p.budget
    }
}

/// Each term has its own character, so the bar reads without colour.
fn term_glyph(key: &str) -> &'static str {
    match key {
        "weights" => "█",
        "kv" => "▓",
        "compute" => "▒",
        "mmproj" => "#",
        _ => "+",
    }
}

fn term_label(key: &str) -> &str {
    match key {
        "weights" => "weights",
        "kv" => "KV cache",
        "compute" => "compute",
        "mmproj" => "projector",
        k => k,
    }
}

/// The GPU side of a plan as a stacked bar against its budget, then a legend.
pub(super) fn memory_bar(p: &Plan, width: u16) -> Vec<Line<'static>> {
    let budget = gpu_budget(p).max(p.footprint.gpu_bytes).max(1);
    let w = f64::from(width);
    let mut spans = Vec::new();
    let mut used_cells = 0u16;
    for t in &p.footprint.gpu {
        let cells = ((t.bytes as f64 / budget as f64) * w).round() as u16;
        let cells = cells.min(width - used_cells).max(u16::from(t.bytes > 0));
        let cells = cells.min(width - used_cells);
        used_cells += cells;
        spans.push(Span::styled(
            term_glyph(t.key).repeat(cells.into()),
            fg(term_color(t.key)),
        ));
    }
    spans.push(Span::styled(
        "░".repeat((width - used_cells).into()),
        fg(pal::FAINT),
    ));
    // The legend, wrapped to the bar's width between items.
    let mut items: Vec<(Color, &str, String)> = p
        .footprint
        .gpu
        .iter()
        .map(|t| {
            (
                term_color(t.key),
                term_glyph(t.key),
                format!("{} {}", term_label(t.key), gib1(t.bytes)),
            )
        })
        .collect();
    items.push((
        pal::FAINT,
        "░",
        format!(
            "free {}",
            gib1(gpu_budget(p).saturating_sub(p.footprint.gpu_bytes))
        ),
    ));
    let mut lines = vec![Line::from(spans)];
    let mut cur: Vec<Span<'static>> = Vec::new();
    let mut cur_w = 0usize;
    for (c, glyph, text) in items {
        let w = text.chars().count() + 4;
        if cur_w > 0 && cur_w + w > usize::from(width) {
            lines.push(Line::from(std::mem::take(&mut cur)));
            cur_w = 0;
        }
        cur.push(Span::styled(format!("{glyph} "), fg(c)));
        cur.push(Span::styled(
            format!("{text}  "),
            fg(if c == pal::FAINT {
                pal::MUTED
            } else {
                pal::TEXT
            }),
        ));
        cur_w += w;
    }
    if !cur.is_empty() {
        lines.push(Line::from(cur));
    }
    lines
}

/// GiB with one decimal, without the unit: table cells.
pub(super) fn g1(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / f64::from(1u32 << 30))
}

/// `8k`, `128k`, `1M`.
pub(super) fn ctx_label(c: u32) -> String {
    if c >= 1 << 20 && c.is_multiple_of(1 << 20) {
        format!("{}M", c >> 20)
    } else if c >= 1024 {
        format!("{}k", c / 1024)
    } else {
        c.to_string()
    }
}

/// A centred rectangle for overlays.
pub(super) fn centered(area: Rect, w_pct: u16, h_pct: u16) -> Rect {
    let [v] = Layout::vertical([Constraint::Percentage(h_pct)])
        .flex(Flex::Center)
        .areas(area);
    let [h] = Layout::horizontal([Constraint::Percentage(w_pct)])
        .flex(Flex::Center)
        .areas(v);
    h
}

/// The spinner's character for work that began at `since`.
pub(super) fn spinner(since: std::time::Instant) -> &'static str {
    const FRAMES: [&str; 8] = ["⣾", "⣽", "⣻", "⢿", "⡿", "⣟", "⣯", "⣷"];
    FRAMES[(since.elapsed().as_millis() / 120) as usize % FRAMES.len()]
}

/// Keys and what they do, as many as fit in `width` columns. Put the important ones first;
/// the last one always stays.
pub(super) fn keys_line(keys: &[(&str, &str)], width: usize) -> Line<'static> {
    let cost = |(k, w): &(&str, &str)| k.chars().count() + w.chars().count() + 3;
    let last = keys.last().map_or(0, cost);
    let mut used = last;
    let mut spans = Vec::new();
    for (i, key) in keys.iter().enumerate() {
        if i + 1 < keys.len() {
            if used + cost(key) > width {
                continue;
            }
            used += cost(key);
        }
        spans.push(Span::styled(format!(" {} ", key.0), bold(pal::ACCENT)));
        spans.push(Span::styled(format!("{} ", key.1), fg(pal::MUTED)));
    }
    Line::from(spans)
}

/// `line` in lines of at most `width` columns, broken at spaces where there are some. The
/// lines after the first start `indent` columns in.
pub(super) fn wrap(line: &Line<'static>, width: usize, indent: usize) -> Vec<Line<'static>> {
    let width = width.max(indent + 8);
    if line.width() <= width {
        return vec![line.clone()];
    }
    let chars: Vec<(char, Style)> = line
        .spans
        .iter()
        .flat_map(|s| s.content.chars().map(|c| (c, s.style)).collect::<Vec<_>>())
        .collect();
    let mut out = Vec::new();
    let mut rest = &chars[..];
    while !rest.is_empty() {
        let pad = if out.is_empty() { 0 } else { indent };
        let room = width - pad;
        let (now, next) = if rest.len() <= room {
            (rest.len(), rest.len())
        } else {
            // A break in the first third would leave a ragged line: cut the word instead.
            match rest[..=room].iter().rposition(|(c, _)| *c == ' ') {
                Some(i) if i > room / 3 => (i, i + 1),
                _ => (room, room),
            }
        };
        let mut spans: Vec<Span<'static>> = Vec::new();
        if pad > 0 {
            spans.push(Span::raw(" ".repeat(pad)));
        }
        for &(c, style) in &rest[..now] {
            match spans.last_mut() {
                Some(s) if s.style == style => s.content.to_mut().push(c),
                _ => spans.push(Span::styled(c.to_string(), style)),
            }
        }
        out.push(Line::from(spans).style(line.style));
        rest = &rest[next..];
    }
    out
}

/// A panel's text for a state with nothing to show: what it is, then what to do.
pub(super) fn hint_lines(head: &str, rest: &[&str]) -> Vec<Line<'static>> {
    let mut out = vec![
        Line::raw(""),
        Line::from(Span::styled(format!("  {head}"), bold(pal::TEXT))),
    ];
    let rest = rest.iter();
    out.extend(rest.map(|l| Line::from(Span::styled(format!("  {l}"), fg(pal::MUTED)))));
    out
}

/// How much colour the terminal shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Colors {
    /// `NO_COLOR`, `--color never`, or a terminal without colour.
    None,
    /// The 256 colours that most terminals know.
    Indexed,
    Rgb,
}

impl Colors {
    pub(super) fn of_terminal() -> Self {
        if anstream::AutoStream::choice(&std::io::stdout()) == anstream::ColorChoice::Never {
            return Colors::None;
        }
        let rgb = std::env::var("COLORTERM").is_ok_and(|v| v == "truecolor" || v == "24bit");
        if rgb || cfg!(windows) {
            Colors::Rgb
        } else {
            Colors::Indexed
        }
    }

    /// Change a drawn screen to these colours. Without colour a background becomes reversed
    /// text, so the selected row and the open tab still show.
    pub(super) fn apply(self, buf: &mut ratatui::buffer::Buffer) {
        // xterm's colour cube.
        let index = |c| match c {
            Color::Rgb(r, g, b) => {
                let level = |v: u8| match v {
                    0..=47 => 0,
                    48..=114 => 1,
                    v => (v - 35) / 40,
                };
                if r.abs_diff(g) < 24 && g.abs_diff(b) < 24 && r > 8 && r < 238 {
                    return Color::Indexed(232 + (r - 8) / 10);
                }
                Color::Indexed(16 + 36 * level(r) + 6 * level(g) + level(b))
            }
            c => c,
        };
        for cell in &mut buf.content {
            match self {
                Colors::Rgb => return,
                Colors::Indexed => {
                    cell.fg = index(cell.fg);
                    cell.bg = index(cell.bg);
                }
                Colors::None => {
                    if cell.bg != Color::Reset {
                        cell.modifier |= Modifier::REVERSED;
                    }
                    cell.fg = Color::Reset;
                    cell.bg = Color::Reset;
                }
            }
        }
    }
}

/// The plan crate's ANSI styles (`explain::Style`: bold, dim, bold green, yellow, red, and
/// the colours of the memory bar) as ratatui text.
pub(super) fn ansi_text(s: &str) -> Text<'static> {
    let lines = s.lines().map(|line| {
        let mut spans = Vec::new();
        let mut style = fg(pal::TEXT);
        let mut rest = line;
        while let Some(start) = rest.find("\x1b[") {
            if start > 0 {
                spans.push(Span::styled(rest[..start].to_owned(), style));
            }
            let after = &rest[start + 2..];
            let Some(end) = after.find('m') else {
                rest = after;
                break;
            };
            style = fg(pal::TEXT);
            for code in after[..end].split(';') {
                style = match code {
                    "1" => style.add_modifier(Modifier::BOLD),
                    "2" => style.fg(pal::MUTED),
                    "31" => style.fg(pal::BAD),
                    "32" => style.fg(pal::OK),
                    "33" => style.fg(pal::WARN),
                    "34" => style.fg(pal::WEIGHTS),
                    "35" => style.fg(pal::KV),
                    "36" => style.fg(pal::ACCENT),
                    _ => style,
                };
            }
            rest = &after[end + 1..];
        }
        if !rest.is_empty() {
            spans.push(Span::styled(rest.to_owned(), style));
        }
        Line::from(spans)
    });
    Text::from(lines.collect::<Vec<_>>())
}

/// Copy text to the system clipboard: `pbcopy`, `wl-copy`, `xclip` or `clip.exe` when one
/// is installed, else the OSC 52 escape most terminals honour. Returns how it was copied.
pub(super) fn copy(text: &str) -> &'static str {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let tools: &[(&str, &[&str])] = &[
        ("pbcopy", &[]),
        ("wl-copy", &[]),
        ("xclip", &["-selection", "clipboard"]),
        ("clip.exe", &[]),
    ];
    for (bin, args) in tools {
        let Ok(mut child) = Command::new(bin)
            .args(*args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        else {
            continue;
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(text.as_bytes());
        }
        if child.wait().is_ok_and(|s| s.success()) {
            return "copied";
        }
    }
    let mut out = std::io::stdout();
    let _ = write!(out, "\x1b]52;c;{}\x07", base64(text.as_bytes()));
    let _ = out.flush();
    "sent to the terminal clipboard (OSC 52)"
}

fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(T[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_rfc4648() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn ansi_styles_become_spans() {
        let t = ansi_text("\x1b[1;32m✓ Fits\x1b[0m on GPU");
        let spans = &t.lines[0].spans;
        assert_eq!(spans[0].content, "✓ Fits");
        assert_eq!(spans[0].style.fg, Some(pal::OK));
        assert_eq!(spans[1].content, " on GPU");
        assert_eq!(spans[1].style.fg, Some(pal::TEXT));
    }

    #[test]
    fn long_lines_break_at_spaces_and_indent() {
        let line = Line::from(vec![Span::raw("one two "), Span::raw("three four five")]);
        let text = |ls: Vec<Line>| ls.iter().map(|l| l.to_string()).collect::<Vec<_>>();
        assert_eq!(text(wrap(&line, 80, 2)), ["one two three four five"]);
        assert_eq!(text(wrap(&line, 14, 2)), ["one two three", "  four five"]);
        let word = Line::raw("a".repeat(25));
        assert_eq!(text(wrap(&word, 12, 2))[1], format!("  {}", "a".repeat(10)));
    }

    #[test]
    fn the_last_key_is_always_shown() {
        let keys = [("a", "first"), ("b", "second"), ("?", "keys")];
        assert_eq!(
            keys_line(&keys, 80).to_string(),
            " a first  b second  ? keys "
        );
        assert_eq!(keys_line(&keys, 20).to_string(), " a first  ? keys ");
    }

    #[test]
    fn ctx_labels() {
        assert_eq!(ctx_label(4096), "4k");
        assert_eq!(ctx_label(40960), "40k");
        assert_eq!(ctx_label(1 << 20), "1M");
    }
}
