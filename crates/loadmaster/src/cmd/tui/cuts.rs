//! No text is cut at a border without a sign: a property of every screen and dialog that
//! `captures.rs` draws, at any size.

use std::cell::RefCell;
use std::collections::HashSet;

use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

use super::App;
use super::tests::buffer;

const BORDER: &str = "╭╮╰╯│─┤└";

struct Panel {
    left: usize,
    right: usize,
    top: usize,
    bottom: usize,
}

fn grid(a: &mut App, w: u16, h: u16) -> Vec<Vec<char>> {
    let buf = buffer(a, w, h);
    let at = |x, y| buf[(x, y)].symbol().chars().next().unwrap_or(' ');
    (0..h).map(|y| (0..w).map(|x| at(x, y)).collect()).collect()
}

/// The panels with all of their corners in sight.
fn panels(g: &[Vec<char>]) -> Vec<Panel> {
    let mut out = Vec::new();
    for top in 0..g.len() {
        for left in 0..g[top].len() {
            if g[top][left] != '╭' {
                continue;
            }
            let right = (left + 1..g[top].len()).find(|&x| "╭╮".contains(g[top][x]));
            let bottom = (top + 1..g.len()).find(|&y| "╭╰".contains(g[y][left]));
            if let (Some(right), Some(bottom)) = (right, bottom)
                && g[bottom][right] == '╯'
                && g[top][right] == '╮'
            {
                out.push(Panel {
                    left,
                    right,
                    top,
                    bottom,
                });
            }
        }
    }
    out
}

/// The words of a line with their first and last column.
fn words(line: &[char]) -> Vec<(usize, usize, String)> {
    // The dots of a chart come next to a name.
    let dots = |c: char| ('\u{2800}'..='\u{28ff}').contains(&c);
    let gap = |c: char| c.is_whitespace() || BORDER.contains(c) || dots(c);
    let mut out: Vec<(usize, usize, String)> = Vec::new();
    for (x, &c) in line.iter().enumerate().filter(|(_, c)| !gap(**c)) {
        match out.last_mut() {
            Some((_, end, word)) if *end + 1 == x => {
                *end = x;
                word.push(c);
            }
            _ => out.push((x, x, c.to_string())),
        }
    }
    out
}

/// Without its size: a bar and a row of layers have another length at each width. The
/// brackets of the open view are not a part of its name.
fn plain(word: &str) -> String {
    let word = word.trim_matches(['[', ']']);
    let mut out: Vec<char> = word.chars().collect();
    out.dedup();
    out.into_iter().collect()
}

/// The first text that is cut without `…`, or that is on the empty column at a border.
/// `known` are the words of the same screen with room for all of it.
fn cut(g: &[Vec<char>], known: &HashSet<String>) -> Option<String> {
    let panels = panels(g);
    for p in &panels {
        for (y, line) in g.iter().enumerate().take(p.bottom).skip(p.top + 1) {
            if line[p.left + 1] != ' ' || line[p.right - 1] != ' ' {
                return Some(format!("line {y} touches a border"));
            }
        }
    }
    let lines: Vec<_> = g.iter().map(|l| words(l)).collect();
    for (y, line) in lines.iter().enumerate() {
        for (from, to, word) in line {
            // The letters of the models on the lines of the spider chart are no word.
            let letters = word.chars().all(|c| ('A'..='D').contains(&c));
            let text = word.chars().filter(|c| c.is_alphabetic()).count() > 1 && !letters;
            if !text || word.contains('…') || known.contains(&plain(word)) {
                continue;
            }
            // A word that is longer than its line goes on in the next one.
            let goes_on = |a: &str, b: &str| {
                let both = plain(&format!("{a}{b}"));
                known.iter().any(|k| k.contains(&both))
            };
            let near = |y: Option<usize>| y.and_then(|y| lines.get(y)).into_iter().flatten();
            if near(Some(y + 1)).any(|(.., next)| goes_on(word, next))
                || near(y.checked_sub(1)).any(|(.., last)| goes_on(last, word))
            {
                continue;
            }
            // The line that it goes on in can be the next one to scroll to.
            let last = panels
                .iter()
                .any(|p| p.bottom == y + 1 && to + 2 == p.right && p.left + 2 <= *from);
            if last && word.len() > 20 && known.iter().any(|k| k.contains(&plain(word))) {
                continue;
            }
            return Some(format!("`{word}` in line {y} is not a whole word"));
        }
    }
    None
}

/// Draw the app at many sizes, and find no text that is cut without a sign.
#[track_caller]
pub(super) fn check(name: &str, a: &mut App) {
    // The notes that are only where there is little room.
    let mut known: HashSet<String> = "more lines Enter opens it see it all m shows"
        .split(' ')
        .map(plain)
        .collect();
    // Low ones too: what does not fit has notes on how to see the rest.
    for (w, h) in [(400, 150), (400, 24), (400, 16), (400, 10)] {
        for line in grid(a, w, h) {
            known.extend(words(&line).into_iter().map(|(.., word)| plain(&word)));
        }
    }
    // A short view needs them only when its lines are wrapped.
    known.extend(["PgUp", "PgDn", "scroll", "of", "lines"].map(plain));
    let cases = Config::default().cases.min(1000) / 4;
    let mut runner = TestRunner::new(Config {
        cases,
        failure_persistence: None,
        ..Config::default()
    });
    let over = a.dialog.is_some() || a.overlay.is_some();
    let filters = !over && a.hub.panel.is_some();
    let a = RefCell::new(a);
    let sizes = (60u16..=200, 16u16..=50);
    let result = runner.run(&sizes, |(w, h)| {
        let mut g = grid(&mut a.borrow_mut(), w, h);
        if over || filters {
            // Only the panel in the middle: it cuts what is behind it.
            let (x, y) = (usize::from(w / 2), usize::from(h / 2));
            let titled = |p: &Panel| {
                let title: String = g[p.top][p.left..p.right].iter().collect();
                title.contains(" filters ")
            };
            let panel = panels(&g)
                .into_iter()
                .filter(|p| match filters {
                    true => titled(p),
                    false => (p.left..=p.right).contains(&x) && (p.top..=p.bottom).contains(&y),
                })
                .find(|p| {
                    let line = |y: usize| &g[y][p.left + 1..p.right];
                    let whole = !line(p.top).contains(&'│') && !line(p.bottom).contains(&'│');
                    whole
                        && (p.top + 1..p.bottom)
                            .all(|y| !line(y).iter().any(|c| "╭╮╰╯".contains(*c)))
                });
            let Some(p) = panel else {
                return Err(TestCaseError::fail("no dialog in the middle"));
            };
            g = g[p.top..=p.bottom]
                .iter()
                .map(|l| l[p.left..=p.right].to_vec())
                .collect();
        }
        let problem = cut(&g, &known);
        let text = || {
            let lines: Vec<String> = g.iter().map(|l| l.iter().collect()).collect();
            lines.join("\n")
        };
        prop_assert!(
            problem.is_none(),
            "{name} at {w}x{h}: {}\n{}",
            problem.unwrap_or_default(),
            text()
        );
        Ok(())
    });
    if let Err(e) = result {
        panic!("{e}");
    }
}

#[test]
fn a_cut_is_found() {
    let grid = |lines: &[&str]| {
        lines
            .iter()
            .map(|l| l.chars().collect())
            .collect::<Vec<_>>()
    };
    let known: HashSet<String> = ["command", "is", "here", "/a/long/path/of/a/file"]
        .map(plain)
        .into();
    let good = [
        "╭ command ─────╮",
        "│ command is … │",
        "│ here         │",
        "│ /a/long/path │",
        "│ /of/a/file   │",
        "╰──────────────╯",
    ];
    assert_eq!(cut(&grid(&good), &known), None);
    for (line, bad) in [
        (0, "╭ command ─ com╮"),
        (1, "│ is here comm │"),
        (1, "│ is command he│"),
        (3, "│ /a/long/pat  │"),
    ] {
        let mut lines = good;
        lines[line] = bad;
        assert!(cut(&grid(&lines), &known).is_some(), "{bad}");
    }
}
