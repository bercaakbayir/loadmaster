//! How memory is shared out: for each memory (the machine's, or each GPU's) one bar, and
//! one row per part. Sizes are measured (ADR 0020); the budget is planned (ADR 0030). The
//! bar and its rows are pure functions of the server's answer.
//!
//! Each part has its own character, so the bar reads without colour. A bar is drawn only
//! when every part of it is known.

use std::fmt::Write;

use loadmaster_plan::gib;
use loadmaster_serve::State;
use loadmaster_serve::memory::{Memory, Pool, Share};

use super::Context;
use crate::cmd::console::text::budget_words;
use crate::ui::Style;

/// The bar with its brackets and indent stays within this many columns.
const MAX_WIDTH: usize = 80;
const INDENT: &str = "  ";
/// The models, in lockfile order; it starts again after the last one.
const MODELS: &str = "#=+*%@&$ABCDEFGHIJKLMNOPQRSTUVWXYZ";
/// Cyan, magenta, yellow, green, blue.
const COLORS: [&str; 5] = ["36", "35", "33", "32", "34"];
const DIM: &str = "2";
const OTHER: char = ':';
const FREE: char = '.';
/// The rest, when nobody can say what is in use and what is free.
const REST: char = '?';

/// One part of a bar.
struct Part {
    glyph: char,
    color: &'static str,
    label: String,
    bytes: Option<u64>,
    note: String,
}

/// `whole` in proportion to `parts`, as whole numbers whose sum is exactly `whole` (the
/// largest remainder method). A part that is not 0 gets at least `least`.
fn share_out(parts: &[u64], whole: u64, least: u64) -> Vec<u64> {
    let sum: u128 = parts.iter().map(|p| u128::from(*p)).sum();
    if sum == 0 {
        return vec![0; parts.len()];
    }
    let scaled = |p: u64| u128::from(p) * u128::from(whole);
    let mut out: Vec<u64> = parts
        .iter()
        .map(|&p| ((scaled(p) / sum) as u64).max(if p > 0 { least } else { 0 }))
        .collect();
    let mut order: Vec<usize> = (0..parts.len()).filter(|&i| parts[i] > 0).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(scaled(parts[i]) % sum));
    let mut next = order.iter().cycle();
    while out.iter().sum::<u64>() < whole {
        out[*next.next().expect("a part is not 0")] += 1;
    }
    // The small parts were rounded up: the largest one pays.
    while out.iter().sum::<u64>() > whole {
        let Some(i) = (0..out.len())
            .filter(|&i| out[i] > least)
            .max_by_key(|&i| out[i])
        else {
            break;
        };
        out[i] -= 1;
    }
    out
}

/// The bar, exactly `width` columns with its brackets. `None` when that is too narrow to
/// give each part a cell.
fn bar(parts: &[(char, &str, u64)], width: usize, style: Style) -> Option<String> {
    let cells = width.checked_sub(2)?;
    let sizes: Vec<u64> = parts.iter().map(|p| p.2).collect();
    if cells < sizes.iter().filter(|s| **s > 0).count().max(1) {
        return None;
    }
    let mut out = String::from("[");
    for ((glyph, color, _), n) in parts.iter().zip(share_out(&sizes, cells as u64, 1)) {
        if n > 0 {
            out.push_str(&style.paint(color, &glyph.to_string().repeat(n as usize)));
        }
    }
    out.push(']');
    Some(out)
}

/// The parts of `pool`: the models, then what is in use besides them, then what is free.
fn parts(pool: &Pool, names: &[&str], planned: bool) -> Vec<Part> {
    let several_gpus = pool.gpu.is_some() && !planned;
    let mut out: Vec<Part> = pool
        .models
        .iter()
        // With several GPUs, only the models that are on this one.
        .filter(|m| !(several_gpus && m.bytes == Some(0)))
        .map(|m| {
            // The same model has the same character in every bar.
            let i = names.iter().position(|n| *n == m.name).unwrap_or(0);
            Part {
                glyph: MODELS.chars().nth(i % MODELS.len()).unwrap_or('#'),
                color: COLORS[i % COLORS.len()],
                label: m.name.clone(),
                bytes: m.bytes,
                note: note(m, planned),
            }
        })
        .collect();
    let mut rest = |glyph, label: &str, bytes| {
        out.push(Part {
            glyph,
            color: DIM,
            label: label.to_owned(),
            bytes,
            note: String::new(),
        });
    };
    match (pool.other_bytes, pool.free_bytes, pool.models_bytes()) {
        // More in the models than in use at all: mapped files count as both.
        (None, None, Some(models)) => {
            rest(REST, "other and free", pool.total_bytes.checked_sub(models))
        }
        (other, free, _) => {
            rest(OTHER, "other", other);
            rest(FREE, "free", free);
        }
    }
    out
}

fn note(m: &Share, planned: bool) -> String {
    let mut out = String::new();
    if planned {
        write!(out, "   planned {}", gib(m.planned_bytes)).unwrap();
    }
    match m.state {
        State::Loading => out.push_str(" · loading"),
        State::Stopping => out.push_str(" · unloading"),
        _ => {}
    }
    out
}

/// Hundredths of a GiB as text, rounded so that the rows add up to the total above them.
fn size(bytes: u64, hundredths: u64) -> String {
    if hundredths == 0 && bytes > 0 {
        "<0.01 GiB".to_owned()
    } else {
        format!("{}.{:02} GiB", hundredths / 100, hundredths % 100)
    }
}

fn percent(bytes: u64, percent: u64) -> String {
    if percent == 0 && bytes > 0 {
        "<1%".to_owned()
    } else {
        format!("{percent}%")
    }
}

/// The bar and the rows of one memory.
fn draw(pool: &Pool, names: &[&str], planned: bool, width: usize, style: Style) -> String {
    let parts = parts(pool, names, planned);
    let known: Option<Vec<u64>> = parts.iter().map(|p| p.bytes).collect();
    let mut out = String::new();
    // The numbers of each row: size and percent.
    let numbers: Vec<(String, String)> = match &known {
        Some(sizes) => {
            let cells: Vec<(char, &str, u64)> = parts
                .iter()
                .zip(sizes)
                .map(|(p, bytes)| (p.glyph, p.color, *bytes))
                .collect();
            let room = width.min(MAX_WIDTH).saturating_sub(INDENT.len());
            if let Some(bar) = bar(&cells, room, style) {
                writeln!(out, "{INDENT}{bar}").unwrap();
            }
            // As `gib` prints the total.
            let total = (pool.total_bytes as f64 / (1u64 << 30) as f64 * 100.0).round() as u64;
            let hundredths = share_out(sizes, total, 0);
            let percents = share_out(sizes, 100, 0);
            sizes
                .iter()
                .zip(hundredths)
                .zip(percents)
                .map(|((&b, h), p)| (size(b, h), percent(b, p)))
                .collect()
        }
        None => {
            let missing: Vec<&Share> = pool.models.iter().filter(|m| m.bytes.is_none()).collect();
            let list: Vec<&str> = missing.iter().map(|m| m.name.as_str()).collect();
            let why = match missing.iter().all(|m| !m.sampled) {
                true => "is not measured yet",
                false => "is unknown",
            };
            match list.is_empty() {
                true => writeln!(out, "{INDENT}no bar: the parts are more than the total"),
                false => writeln!(
                    out,
                    "{INDENT}no bar: the memory of {} {why}",
                    list.join(", ")
                ),
            }
            .unwrap();
            let share = |b: u64| (b as f64 / pool.total_bytes.max(1) as f64 * 100.0).round() as u64;
            parts
                .iter()
                .map(|p| match p.bytes {
                    Some(b) => (gib(b), percent(b, share(b))),
                    None => ("unknown".to_owned(), String::new()),
                })
                .collect()
        }
    };
    let label = names
        .iter()
        .map(|n| n.chars().count())
        .max()
        .unwrap_or(0)
        .clamp("other and free".len(), 28);
    for (p, (size, percent)) in parts.iter().zip(numbers) {
        let row = format!("{:<label$} {size:>10} {percent:>5}{}", p.label, p.note);
        let glyph = style.paint(p.color, &p.glyph.to_string());
        writeln!(out, "{INDENT}{glyph} {}", row.trim_end()).unwrap();
    }
    out
}

/// The section, for a terminal of `width` columns.
pub(crate) fn section(m: &Memory, names: &[&str], width: usize, style: Style) -> String {
    let head = style.bold("MEMORY");
    let budget = budget_words(&m.budget);
    let gpus = m.pools.iter().filter(|p| p.gpu.is_some()).count();
    match m.pools.as_slice() {
        [] => {
            let why = match m.budget.planned_bytes {
                0 => "while no model is loaded",
                _ => "yet",
            };
            format!("\n{head}  {budget} · not measured {why}\n")
        }
        [one] => format!(
            "\n{head}  {} measured · {budget}\n{}",
            gib(one.total_bytes),
            draw(one, names, true, width, style)
        ),
        several => {
            let mut out = format!("\n{head}  {budget}\n");
            for p in several {
                let title = match p.gpu {
                    Some(i) => format!("gpu {i} · {}", p.name),
                    None => "system memory".to_owned(),
                };
                writeln!(out, "{title} · {} measured", gib(p.total_bytes)).unwrap();
                // The plan is for the GPUs, all together.
                let planned = p.gpu.is_some() && gpus == 1;
                out.push_str(&draw(p, names, planned, width, style));
            }
            if gpus > 1 {
                let each: Vec<String> = m
                    .models()
                    .iter()
                    .map(|s| format!("{} {}", s.name, gib(s.planned_bytes)))
                    .collect();
                writeln!(out, "planned, over all GPUs · {}", each.join(" · ")).unwrap();
            }
            out
        }
    }
}

pub(super) fn render(cx: &Context) -> String {
    // A server from before this section sends no `memory`.
    let Some(m) = cx
        .models
        .first()
        .and_then(|first| serde_json::from_value::<Memory>(first["memory"].clone()).ok())
    else {
        return String::new();
    };
    let names: Vec<&str> = cx
        .models
        .iter()
        .filter_map(|m| m["name"].as_str())
        .collect();
    section(&m, &names, cx.columns.unwrap_or(MAX_WIDTH), cx.style)
}

#[cfg(test)]
mod tests {
    use loadmaster_serve::memory::Budget;

    use super::*;

    const GIB: u64 = 1 << 30;

    fn share(name: &str, bytes: Option<u64>) -> Share {
        Share {
            name: name.into(),
            state: State::Ready,
            bytes,
            sampled: true,
            planned_bytes: GIB * 3 / 2,
        }
    }

    /// `total` GiB with `used` GiB in use.
    fn pool(gpu: Option<u32>, total: u64, used: u64, models: Vec<Share>) -> Pool {
        let sum: Option<u64> = models.iter().map(|m| m.bytes).sum();
        Pool {
            gpu,
            name: "RTX 4090".into(),
            total_bytes: total * GIB,
            used_bytes: used * GIB,
            other_bytes: sum.map(|s| used * GIB - s),
            free_bytes: Some((total - used) * GIB),
            models,
        }
    }

    fn text(pools: Vec<Pool>, width: usize) -> String {
        let m = Memory {
            budget: Budget {
                bytes: 14 * GIB,
                planned_bytes: 3 * GIB,
                left_bytes: 11 * GIB,
            },
            pools,
        };
        section(&m, &["a", "b"], width, Style::PLAIN)
    }

    #[test]
    fn several_models_on_one_memory() {
        let models = vec![
            share("a", Some(3 * GIB)),
            Share {
                state: State::Loading,
                ..share("b", Some(GIB))
            },
        ];
        insta::assert_snapshot!(text(vec![pool(None, 24, 12, models)], 80), @r"

        MEMORY  24.00 GiB measured · budget 14.00 GiB, 11.00 GiB left by plan
          [##########===:::::::::::::::::::::::::......................................]
          # a                3.00 GiB   13%   planned 1.50 GiB
          = b                1.00 GiB    4%   planned 1.50 GiB · loading
          : other            8.00 GiB   33%
          . free            12.00 GiB   50%
        ");
    }

    #[test]
    fn no_model_and_one_model() {
        assert_eq!(
            text(Vec::new(), 80),
            "\nMEMORY  budget 14.00 GiB, 11.00 GiB left by plan · not measured yet\n"
        );
        let idle = section(&Memory::default(), &["a"], 80, Style::PLAIN);
        assert!(
            idle.ends_with(" · not measured while no model is loaded\n"),
            "{idle}"
        );
        insta::assert_snapshot!(text(vec![pool(None, 24, 12, Vec::new())], 80), @r"

        MEMORY  24.00 GiB measured · budget 14.00 GiB, 11.00 GiB left by plan
          [::::::::::::::::::::::::::::::::::::::......................................]
          : other           12.00 GiB   50%
          . free            12.00 GiB   50%
        ");
        insta::assert_snapshot!(text(vec![pool(None, 24, 12, vec![share("a", Some(GIB))])], 80), @r"

        MEMORY  24.00 GiB measured · budget 14.00 GiB, 11.00 GiB left by plan
          [###:::::::::::::::::::::::::::::::::::......................................]
          # a                1.00 GiB    4%   planned 1.50 GiB
          : other           11.00 GiB   46%
          . free            12.00 GiB   50%
        ");
    }

    #[test]
    fn a_model_of_unknown_size_is_said_not_drawn() {
        let models = vec![share("a", Some(3 * GIB)), share("b", None)];
        insta::assert_snapshot!(text(vec![pool(None, 24, 12, models)], 80), @r"

        MEMORY  24.00 GiB measured · budget 14.00 GiB, 11.00 GiB left by plan
          no bar: the memory of b is unknown
          # a                3.00 GiB   13%   planned 1.50 GiB
          = b                 unknown         planned 1.50 GiB
          : other             unknown
          . free            12.00 GiB   50%
        ");
        let later = Share {
            sampled: false,
            ..share("b", None)
        };
        assert!(
            text(vec![pool(None, 24, 12, vec![later])], 80)
                .contains("no bar: the memory of b is not measured yet\n")
        );
    }

    #[test]
    fn two_gpus_have_a_bar_each_and_the_machine_has_one() {
        let on = |a, b| vec![share("a", Some(a * GIB)), share("b", Some(b * GIB))];
        let pools = vec![
            pool(Some(0), 24, 20, on(12, 6)),
            pool(Some(1), 24, 13, on(12, 0)),
            pool(None, 64, 20, on(2, 1)),
        ];
        insta::assert_snapshot!(text(pools, 80), @r"

        MEMORY  budget 14.00 GiB, 11.00 GiB left by plan
        gpu 0 · RTX 4090 · 24.00 GiB measured
          [######################################===================::::::.............]
          # a               12.00 GiB   50%
          = b                6.00 GiB   25%
          : other            2.00 GiB    8%
          . free             4.00 GiB   17%
        gpu 1 · RTX 4090 · 24.00 GiB measured
          [######################################:::...................................]
          # a               12.00 GiB   50%
          : other            1.00 GiB    4%
          . free            11.00 GiB   46%
        system memory · 64.00 GiB measured
          [###=::::::::::::::::::::....................................................]
          # a                2.00 GiB    3%
          = b                1.00 GiB    2%
          : other           17.00 GiB   26%
          . free            44.00 GiB   69%
        planned, over all GPUs · a 1.50 GiB · b 1.50 GiB
        ");
    }

    #[test]
    fn models_that_hold_more_than_is_in_use_leave_the_rest_open() {
        let p = Pool {
            other_bytes: None,
            free_bytes: None,
            ..pool(None, 24, 12, vec![share("a", Some(6 * GIB))])
        };
        insta::assert_snapshot!(text(vec![p], 80), @r"

        MEMORY  24.00 GiB measured · budget 14.00 GiB, 11.00 GiB left by plan
          [###################?????????????????????????????????????????????????????????]
          # a                6.00 GiB   25%   planned 1.50 GiB
          ? other and free  18.00 GiB   75%
        ");
    }

    #[test]
    fn a_bar_has_its_exact_width_and_a_cell_for_the_smallest_part() {
        let cells = |sizes: &[u64], width| {
            let parts: Vec<(char, &str, u64)> = "#=:."
                .chars()
                .zip(sizes)
                .map(|(c, s)| (c, "", *s))
                .collect();
            bar(&parts, width, Style::PLAIN)
        };
        // Tiny: 10 MiB of 1 TiB. Full: nothing is free.
        assert_eq!(cells(&[10, 0, 500, 1 << 20], 12).unwrap(), "[#:........]");
        assert_eq!(cells(&[1, 1, 1 << 40, 0], 12).unwrap(), "[#=::::::::]");
        for width in 6..90 {
            for sizes in [
                [1, 1, 1, 1],
                [1, 2, 3, u64::MAX / 200],
                [7, 0, 0, 5],
                [9, 9, 1, 0],
            ] {
                let b = cells(&sizes, width).unwrap();
                assert_eq!(b.chars().count(), width, "{b}");
                for (c, s) in "#=:.".chars().zip(sizes) {
                    assert_eq!(b.contains(c), s > 0, "{b} {sizes:?}");
                }
            }
        }
        // Too narrow for a cell each: no bar, not a wrong one.
        assert_eq!(cells(&[1, 1, 1, 1], 5), None);
        assert_eq!(cells(&[1, 1, 1, 1], 0), None);
    }

    #[test]
    fn rows_add_up_and_a_narrow_terminal_gets_a_narrow_bar() {
        // Three equal thirds: 33% each would add up to 99%.
        let models = vec![share("a", Some(GIB)), share("b", Some(GIB))];
        let t = text(vec![pool(None, 3, 2, models)], 30);
        assert!(t.contains("34%") && t.matches("33%").count() == 2, "{t}");
        assert_eq!(t.lines().nth(2).unwrap().chars().count(), 30, "{t}");
        // A model under half a percent is there, and not as 0.
        let t = text(
            vec![pool(None, 24, 12, vec![share("a", Some(1 << 20))])],
            80,
        );
        assert!(t.contains("<0.01 GiB   <1%") && t.contains("[#:"), "{t}");
        assert!(!t.contains('\x1b'));
    }
}
