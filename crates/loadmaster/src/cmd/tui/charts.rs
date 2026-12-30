//! The two drawings of the TUI (ADR 0042): a bar for memory, and columns over time. Each
//! has a scale with units, and each part has its own character, so it reads without colour.

use loadmaster_plan::Plan;
use loadmaster_plan::footprint::Term;
use loadmaster_plan::score::Score;
use ratatui::style::Color;
use ratatui::text::{Line, Span};

use super::widgets::{fg, g1, pal};

const GIB: f64 = (1u64 << 30) as f64;

/// One part of a bar.
pub(super) struct Part {
    pub(super) glyph: char,
    pub(super) color: Color,
    pub(super) label: String,
    pub(super) bytes: u64,
    /// More about it, for the legend.
    pub(super) note: String,
}

impl Part {
    pub(super) fn new(glyph: char, color: Color, label: impl Into<String>, bytes: u64) -> Self {
        Part {
            glyph,
            color,
            label: label.into(),
            bytes,
            note: String::new(),
        }
    }

    /// Memory that other programs hold.
    pub(super) fn other(bytes: u64) -> Self {
        Part::new(':', pal::OTHER, "other programs", bytes)
    }

    /// A loaded model, by its place in the lockfile: `A`, `B`, `C`.
    pub(super) fn model(i: usize, name: &str, bytes: u64) -> Self {
        const COLORS: [Color; 5] = [pal::ACCENT, pal::OK, pal::KV, pal::MMPROJ, pal::WARN];
        let glyph = char::from(b'A' + (i % 26) as u8);
        Part::new(glyph, COLORS[i % COLORS.len()], name, bytes)
    }

    fn free(bytes: u64) -> Self {
        Part::new('░', pal::FAINT, "free", bytes)
    }
}

/// The parts of one side of a plan.
pub(super) fn terms(terms: &[Term]) -> Vec<Part> {
    let part = |t: &Term| {
        // The side is clear from the bar: `weights_cpu` is the weights in the host's.
        let key = t.key.trim_end_matches("_cpu");
        let (glyph, color, label) = match key {
            "weights" => ('█', pal::WEIGHTS, "weights"),
            "kv" => ('▓', pal::KV, "KV"),
            "compute" => ('▒', pal::COMPUTE, "compute"),
            "mmproj" => ('#', pal::MMPROJ, "projector"),
            other => ('+', pal::OTHER, other),
        };
        Part::new(glyph, color, label, t.bytes)
    };
    let mut out: Vec<Part> = Vec::new();
    for mut p in terms.iter().map(part) {
        if let Some(o) = out.iter_mut().find(|o| o.label == p.label) {
            o.bytes += p.bytes;
            continue;
        }
        // Two parts never have the same character, also the rare ones.
        let taken = |c: char| out.iter().any(|o| o.glyph == c);
        if taken(p.glyph) {
            p.glyph = "=~%*&@".chars().find(|c| !taken(*c)).unwrap_or(p.glyph);
        }
        out.push(p);
    }
    out
}

/// `whole` cells in proportion to `parts`: their sum is exactly `whole`, and a part that is
/// not 0 has one at least while there is room.
fn cells(parts: &[u64], whole: usize) -> Vec<usize> {
    let sum: f64 = parts.iter().map(|&p| p as f64).sum();
    if sum <= 0.0 {
        return vec![0; parts.len()];
    }
    let exact: Vec<f64> = parts
        .iter()
        .map(|&p| p as f64 / sum * whole as f64)
        .collect();
    let mut out: Vec<usize> = exact
        .iter()
        .zip(parts)
        .map(|(e, &p)| (*e as usize).max(usize::from(p > 0)))
        .collect();
    loop {
        let now: usize = out.iter().sum();
        if now == whole {
            return out;
        }
        // The part that is furthest from its size gives or takes a cell.
        let off = |i: &usize| exact[*i] - out[*i] as f64;
        let all = (0..out.len()).filter(|&i| parts[i] > 0);
        if now < whole {
            let i = all.max_by(|a, b| off(a).total_cmp(&off(b))).unwrap_or(0);
            out[i] += 1;
        } else {
            let i = all
                .filter(|&i| out[i] > 1 || (whole < parts.len() && out[i] > 0))
                .min_by(|a, b| off(a).total_cmp(&off(b)))
                .unwrap_or(0);
            out[i] -= 1;
        }
    }
}

/// The smallest of `of` times a power of ten that is `least` or more.
fn nice(least: f64, of: &[f64]) -> f64 {
    let ten = 10f64.powf(least.max(1e-9).log10().floor());
    of.iter()
        .map(|k| k * ten)
        .find(|s| *s >= least * (1.0 - 1e-9))
        .unwrap_or(10.0 * ten)
}

/// A number with no more decimals than it needs.
fn short(x: f64) -> String {
    let s = format!("{x:.2}");
    s.trim_end_matches('0').trim_end_matches('.').to_owned()
}

/// `0      5      10      15      23.5 GiB`, each number at its place on the bar above it.
fn scale(total: u64, width: usize) -> Line<'static> {
    let end = format!("{} GiB", g1(total));
    let total = total.max(1) as f64 / GIB;
    let mut out = String::new();
    let mut len = 0;
    let step = nice(total * 10.0 / width.max(1) as f64, &[1.0, 2.0, 5.0]);
    let mut at = 0.0;
    while at < total {
        let column = (at / total * width as f64).round() as usize;
        let tick = short(at);
        if column + tick.len() + 2 + end.len() > width {
            break;
        }
        out.push_str(&" ".repeat(column.saturating_sub(len)));
        out.push_str(&tick);
        len = column.max(len) + tick.len();
        at += step;
    }
    out.push_str(&" ".repeat(width.saturating_sub(len + end.len())));
    out.push_str(&end);
    Line::from(Span::styled(out, fg(pal::MUTED)))
}

/// The parts with their characters and sizes, the last with the unit of all, on lines of at most `width` columns.
fn legend(parts: &[&Part], width: usize) -> Vec<Line<'static>> {
    let mut lines: Vec<Line> = Vec::new();
    for (i, p) in parts.iter().enumerate() {
        let unit = if i + 1 == parts.len() { " GiB" } else { "" };
        let text = format!("{} {}{unit}{}", p.label, g1(p.bytes), p.note);
        let muted = p.color == pal::FAINT || p.color == pal::OTHER;
        let gap = 2 * usize::from(lines.last().is_some_and(|l| l.width() > 0));
        let wide = text.chars().count() + 2;
        if lines.last().is_none_or(|l| l.width() + gap + wide > width) {
            lines.push(Line::default());
        } else if let Some(l) = lines.last_mut() {
            l.push_span(Span::raw("  "));
        }
        if let Some(l) = lines.last_mut() {
            l.push_span(Span::styled(format!("{} ", p.glyph), fg(p.color)));
            l.push_span(Span::styled(
                text,
                fg(if muted { pal::MUTED } else { pal::TEXT }),
            ));
        }
    }
    lines
        .into_iter()
        .map(|l| super::widgets::cut_line(l, width))
        .collect()
}

/// A bar of `total` bytes, a scale in GiB below it, and a legend. What the parts do not
/// take is free.
pub(super) fn bar(mut parts: Vec<Part>, total: u64, width: usize) -> Vec<Line<'static>> {
    let used: u64 = parts.iter().map(|p| p.bytes).sum();
    let total = total.max(used);
    parts.push(Part::free(total - used));
    let sizes: Vec<u64> = parts.iter().map(|p| p.bytes).collect();
    let spans: Vec<Span> = parts
        .iter()
        .zip(cells(&sizes, width))
        .map(|(p, n)| Span::styled(p.glyph.to_string().repeat(n), fg(p.color)))
        .collect();
    let mut lines = vec![Line::from(spans), scale(total, width)];
    let shown: Vec<&Part> = parts.iter().filter(|p| p.bytes > 0).collect();
    lines.extend(legend(&shown, width));
    lines
}

/// The GPU side of a plan against its budget.
pub(super) fn plan_bar(p: &Plan, width: usize) -> Vec<Line<'static>> {
    bar(
        terms(&p.footprint.gpu),
        super::widgets::gpu_budget(p),
        width,
    )
}

/// The parts of a score, each as a bar from 0 to 100, with how much it weighs in the total.
pub(super) fn score_lines(s: &Score, width: usize) -> Vec<Line<'static>> {
    let (p, w) = (s.parts, s.goal.weights());
    // The weight of an unknown speed goes to the other parts.
    let of = 100 - if p.speed.is_none() { w.speed } else { 0 };
    let parts = [
        ("fit", Some(p.fit), w.fit),
        ("speed", p.speed, w.speed),
        ("context", Some(p.context), w.context),
        ("capability", Some(p.capability), w.capability),
    ];
    const HEAD: usize = 15;
    const TAIL: usize = 17;
    let room = width.saturating_sub(HEAD + TAIL).clamp(10, 50);
    parts
        .into_iter()
        .map(|(name, value, weight)| {
            let mut spans = vec![Span::styled(format!("{name:<10} "), fg(pal::MUTED))];
            match value {
                Some(v) => {
                    let n = cells(&[v.into(), (100 - v.min(100)).into()], room)[0];
                    spans.extend([
                        Span::styled(format!("{v:>3} "), super::widgets::bold(pal::TEXT)),
                        Span::styled("█".repeat(n), fg(pal::ACCENT)),
                        Span::styled("░".repeat(room - n), fg(pal::FAINT)),
                        Span::styled(
                            format!(" {:>2}% of score", (weight * 100 + of / 2) / of),
                            fg(pal::MUTED),
                        ),
                    ]);
                }
                None => spans.push(Span::styled("  - not known", fg(pal::MUTED))),
            }
            Line::from(spans)
        })
        .collect()
}

/// One step of time in a chart.
#[derive(Clone, Default, Debug)]
pub(super) struct Bucket {
    /// `12-22`, `14:00`.
    pub(super) label: String,
    /// The parts of its column, the lowest first.
    pub(super) values: Vec<f64>,
}

/// Fewer buckets, when each would be less than one column wide.
pub(super) fn squeeze(
    buckets: Vec<Bucket>,
    width: usize,
    join: fn(f64, f64) -> f64,
) -> (Vec<Bucket>, usize) {
    let k = buckets.len().div_ceil(width.max(1)).max(1);
    let out = buckets
        .chunks(k)
        .map(|c| Bucket {
            label: c[0].label.clone(),
            values: (0..c[0].values.len())
                .map(|i| c.iter().map(|b| b.values[i]).reduce(join).unwrap_or(0.0))
                .collect(),
        })
        .collect();
    (out, k)
}

/// The columns that the chart has for its buckets, besides its axis.
pub(super) const AXIS: usize = 8;

/// `1500` is `1.5k`.
fn compact(x: f64) -> String {
    match x {
        x if x >= 1e6 => format!("{}M", short(x / 1e6)),
        x if x >= 1e4 => format!("{}k", short(x / 1e3)),
        x => short(x),
    }
}

/// Columns over time: `height` lines with a value axis on the left and the times below.
/// `glyphs` are the characters of the parts of a column.
pub(super) fn columns(
    buckets: &[Bucket],
    glyphs: &[(char, Color)],
    width: usize,
    height: usize,
) -> Vec<Line<'static>> {
    // An even number, so the middle of the axis is at the end of a line.
    let rows = (height.saturating_sub(2) & !1).clamp(2, 16);
    let room = width.saturating_sub(AXIS);
    let each = (room / buckets.len().max(1)).clamp(1, 12);
    let gap = usize::from(each > 2);
    let max = buckets
        .iter()
        .map(|b| b.values.iter().sum::<f64>())
        .fold(0.0, f64::max);
    // The axis ends at two steps, so its middle is a round number too.
    let half = nice(max / 2.0, &[1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]);
    let top = if max > 0.0 { half * 2.0 } else { 1.0 };
    // There is no half request.
    let middle = (rows > 2 && (half.fract() == 0.0 || top < 1.0)).then_some(rows / 2);

    // The cells of each part of each bucket, and the eighths that are left on top.
    let per_row = top / rows as f64;
    let heights: Vec<Vec<f64>> = buckets
        .iter()
        .map(|b| {
            let mut sum = 0.0;
            b.values
                .iter()
                .map(|v| {
                    sum += v;
                    sum / per_row
                })
                .collect()
        })
        .collect();
    let mut lines = Vec::new();
    for row in (0..rows).rev() {
        let (label, tick) = if row + 1 == rows {
            (compact(top), '┤')
        } else if Some(row + 1) == middle {
            (compact(top / 2.0), '┤')
        } else {
            (String::new(), '│')
        };
        let mut spans = vec![Span::styled(
            format!("{label:>w$} {tick}", w = AXIS - 2),
            fg(pal::MUTED),
        )];
        for parts in &heights {
            let whole = parts.last().copied().unwrap_or(0.0);
            let at = row as f64;
            // The part that this cell is in the middle of.
            let i = parts.iter().position(|h| *h >= at + 0.5);
            let i = i.unwrap_or(parts.len().saturating_sub(1));
            let (glyph, color) = glyphs.get(i).copied().unwrap_or(('█', pal::ACCENT));
            let cell = if whole >= at + 1.0 - 1e-9 {
                glyph
            } else if whole > at {
                const EIGHTHS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
                if glyph == '█' {
                    EIGHTHS[(((whole - at) * 8.0).ceil() as usize).clamp(1, 8) - 1]
                } else {
                    glyph
                }
            } else {
                ' '
            };
            spans.push(Span::styled(cell.to_string().repeat(each - gap), fg(color)));
            spans.push(Span::raw(" ".repeat(gap)));
        }
        lines.push(Line::from(spans));
    }
    lines.push(Line::from(Span::styled(
        format!(
            "{:>w$} └{}",
            "0",
            "─".repeat((each * buckets.len()).min(room)),
            w = AXIS - 2
        ),
        fg(pal::MUTED),
    )));
    // The first and the last time always, and what fits between them.
    let mut text = vec![' '; width];
    let mut put = |i: usize, last: bool| {
        let label: Vec<char> = buckets[i].label.chars().collect();
        let from = AXIS + i * each;
        let from = from.min(width.saturating_sub(label.len()));
        // An empty column on both sides.
        let clear = from.saturating_sub(1)..(from + label.len() + 1).min(width);
        if last || text[clear].iter().all(|c| *c == ' ') {
            for (k, c) in label.into_iter().enumerate() {
                text[from + k] = c;
            }
        }
    };
    if let Some(last) = buckets.len().checked_sub(1) {
        put(last, true);
        for i in 0..last {
            put(i, false);
        }
    }
    let times: String = text.into_iter().collect();
    lines.push(Line::from(Span::styled(
        times.trim_end().to_owned(),
        fg(pal::MUTED),
    )));
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 1 << 30;

    fn text(lines: &[Line]) -> String {
        lines
            .iter()
            .map(|l| l.to_string().trim_end().to_owned())
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn a_bar_has_a_scale_and_a_legend_with_units() {
        let parts = vec![
            Part::new('█', pal::WEIGHTS, "weights", 16 * G),
            Part::new('▒', pal::COMPUTE, "compute", G / 8),
        ];
        let lines = bar(parts, 24 * G, 48);
        insta::assert_snapshot!(text(&lines), @r"
        ████████████████████████████████▒░░░░░░░░░░░░░░░
        0         5         10        15        24.0 GiB
        █ weights 16.0  ▒ compute 0.1  ░ free 7.9 GiB
        ");
    }

    /// With `NO_COLOR` the characters alone tell the parts apart.
    #[test]
    fn without_colour_the_parts_of_a_bar_differ() {
        use super::super::tests::{app, buffer};
        use super::super::widgets::Colors;
        let term = |key| Term {
            key,
            bytes: G,
            detail: String::new(),
        };
        let keys = [
            "weights_cpu",
            "kv_cpu",
            "recurrent_cpu",
            "compute_cpu",
            "mmproj_cpu",
            "audio_compute_cpu",
            "vision_compute_cpu",
            "headroom",
        ];
        let mut parts = terms(&keys.map(term));
        parts.push(Part::other(G));
        parts.push(Part::free(G));
        parts.extend((0..3).map(|i| Part::model(i, "m", G)));
        let mut glyphs: Vec<char> = parts.iter().map(|p| p.glyph).collect();
        glyphs.sort_unstable();
        glyphs.dedup();
        assert_eq!(glyphs.len(), parts.len());

        let mut a = app("rtx 3090");
        a.colors = Colors::None;
        let buf = buffer(&mut a, 140, 40);
        let text: String = buf.content().iter().map(|c| c.symbol()).collect();
        assert!(text.contains("█▓") && text.contains("▓▒+"));
        assert!(text.contains("█ weights") && text.contains("▓ KV"));
        assert!(buf.content().iter().all(|c| c.fg == Color::Reset));
    }

    #[test]
    fn a_bar_is_exactly_as_wide_as_asked_and_no_part_is_lost() {
        for width in 10..90 {
            for sizes in [[1, 1, 1], [1, 1000, 1], [500, 3, 9], [7, 0, 0]] {
                let n = cells(&sizes, width);
                assert_eq!(n.iter().sum::<usize>(), width);
                assert!(n.iter().zip(sizes).all(|(n, s)| (*n > 0) == (s > 0)));
            }
            assert!(scale(24 * G, width).width() <= width.max(8));
        }
    }

    #[test]
    fn columns_have_a_value_axis_and_two_times_at_least() {
        let buckets: Vec<Bucket> = [0.0, 14.0, 28.0, 42.0, 56.0]
            .into_iter()
            .enumerate()
            .map(|(i, v)| Bucket {
                label: format!("12-1{i}"),
                values: vec![v],
            })
            .collect();
        let lines = columns(&buckets, &[('█', pal::ACCENT)], 38, 8);
        insta::assert_snapshot!(text(&lines), @r"
            60 ┤                        ▅▅▅▅▅
               │                  ▂▂▂▂▂ █████
               │                  █████ █████
            30 ┤            ▇▇▇▇▇ █████ █████
               │      ▄▄▄▄▄ █████ █████ █████
               │      █████ █████ █████ █████
             0 └──────────────────────────────
                12-10 12-11 12-12 12-13 12-14
        ");
        // Ninety days in forty columns: more days in one column, and the same total.
        let days = vec![
            Bucket {
                label: "x".into(),
                values: vec![1.0]
            };
            90
        ];
        let (some, k) = squeeze(days, 40, |a, b| a + b);
        assert_eq!((some.len(), k), (30, 3));
        assert_eq!(some.iter().map(|b| b.values[0]).sum::<f64>(), 90.0);
        assert_eq!(columns(&[], &[], 40, 8).len(), 8);
    }
}
