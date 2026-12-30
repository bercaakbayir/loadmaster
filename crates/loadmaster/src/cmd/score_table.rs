//! The tables of `suggest` and `pull --list`, which show the score and its parts (ADR 0035).

use loadmaster_plan::score::Score;

/// The heading of the parts, in the order that [`parts_cell`] shows them.
pub(crate) const PARTS: &str = "FIT/SPEED/CTX/CAP";

/// One column: its heading, its cells, and the side they align to.
pub(crate) struct Column {
    head: String,
    right: bool,
    cells: Vec<String>,
    width: usize,
}

impl Column {
    pub(crate) fn new(head: &str, right: bool, cells: Vec<String>) -> Self {
        let width = cells
            .iter()
            .map(|c| c.chars().count())
            .max()
            .unwrap_or(0)
            .max(head.chars().count());
        Column {
            head: head.to_owned(),
            right,
            cells,
            width,
        }
    }

    /// Row `i` of the table, or the headings for `None`.
    pub(crate) fn line(cols: &[Column], i: Option<usize>) -> String {
        let mut out = String::new();
        for c in cols {
            let text = i.map_or(&c.head, |i| &c.cells[i]);
            let w = c.width;
            out.push_str(&if c.right {
                format!("{text:>w$}  ")
            } else {
                format!("{text:<w$}  ")
            });
        }
        out.trim_end().to_owned()
    }
}

/// Take the parts out when the widest line does not fit in `width` columns, and say so.
pub(crate) fn drop_parts(cols: &mut Vec<Column>, width: Option<usize>) -> Option<String> {
    let width = width?;
    let widest = (0..cols.first()?.cells.len())
        .map(Some)
        .chain([None])
        .map(|i| Column::line(cols, i).chars().count())
        .max()?;
    if widest <= width {
        return None;
    }
    cols.retain(|c| c.head != PARTS);
    Some(format!(
        "the score parts (fit, speed, context, capability) need {widest} columns and the terminal has {width}: --explain shows them"
    ))
}

pub(crate) fn score_cell(s: Option<&Score>) -> String {
    s.map_or("-".to_owned(), |s| s.total.to_string())
}

pub(crate) fn parts_cell(s: Option<&Score>) -> String {
    s.map_or("-".to_owned(), |s| s.parts.text())
}

/// `--explain`: every input of one row's score.
pub(crate) fn explain(name: &str, s: Option<&Score>) -> String {
    let mut out = format!("\n{name}\n");
    match s {
        Some(s) => {
            for l in s.explain() {
                out.push_str(&format!("  {l}\n"));
            }
        }
        None => out.push_str("  no score: it does not fit\n"),
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_narrow_terminal_loses_the_parts_and_says_so() {
        let cols = || {
            vec![
                Column::new("SCORE", true, vec!["71".into(), "-".into()]),
                Column::new("FILE", false, vec!["a.gguf".into(), "b.gguf".into()]),
                Column::new(PARTS, true, vec!["100/71/80/56".into(), "-".into()]),
            ]
        };
        for wide in [None, Some(32)] {
            let mut c = cols();
            assert_eq!(drop_parts(&mut c, wide), None);
            assert_eq!(Column::line(&c, None), "SCORE  FILE    FIT/SPEED/CTX/CAP");
            assert_eq!(
                Column::line(&c, Some(0)),
                "   71  a.gguf       100/71/80/56"
            );
        }
        let mut c = cols();
        let note = drop_parts(&mut c, Some(31)).unwrap();
        assert!(note.contains("need 32 columns") && note.contains("--explain"));
        assert_eq!(Column::line(&c, Some(0)), "   71  a.gguf");
    }
}
