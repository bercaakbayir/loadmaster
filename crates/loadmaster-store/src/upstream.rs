//! What a model's files are upstream right now, to compare with what is on disk: the
//! Hub's commit and sha256 per file (from the file list, no download), the chat template
//! from the remote header, and a short diff of two templates.

use std::path::Path;

use crate::quants::repo_quants;
use crate::remote::{self, Hub, RemoteFile, Spec};

/// The files of one model on the Hub at the commit its branch points to now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubFiles {
    pub commit: String,
    /// The whole repo listing at that commit, for a header read.
    pub listing: Vec<RemoteFile>,
    /// The model's files with their sha256: every part of a split GGUF, or the shards of a
    /// safetensors repo. Empty when the file is no longer in the repo.
    pub files: Vec<RemoteFile>,
}

/// Ask the Hub what `spec` is now. The commit is asked fresh; the listing of a commit never
/// changes, so it is cached.
pub fn hub_files(hub: &Hub, spec: &Spec) -> Result<HubFiles, remote::Error> {
    let info = hub.repo_info(&spec.repo, &spec.rev)?;
    let listing = hub.list(&spec.repo, &info.commit)?;
    let files = match &spec.file {
        Some(file) => {
            let quants = repo_quants(&listing);
            let parts = quants
                .iter()
                .find(|q| q.parts.iter().any(|p| p == file))
                .map_or_else(|| vec![file.clone()], |q| q.parts.clone());
            parts
                .iter()
                .filter_map(|p| listing.iter().find(|f| f.path == *p).cloned())
                .collect()
        }
        None => listing
            .iter()
            .filter(|f| !f.path.contains('/') && f.path.ends_with(".safetensors"))
            .cloned()
            .collect(),
    };
    Ok(HubFiles {
        commit: info.commit,
        listing,
        files,
    })
}

/// The chat template of the model upstream, from headers alone.
pub fn hub_template(
    hub: &Hub,
    spec: &Spec,
    upstream: &HubFiles,
) -> Result<Option<String>, remote::Error> {
    let info = match &spec.file {
        Some(_) => {
            let Some(first) = upstream.files.first() else {
                return Ok(None);
            };
            hub.open_gguf(&spec.repo, &upstream.commit, &first.path, &upstream.listing)?
        }
        None => hub.open_safetensors(&spec.repo, &upstream.commit, &upstream.listing)?,
    };
    Ok(info.chat_template.map(|t| t.source))
}

/// The sha256 of a file on disk when its store names it by that hash: an HF cache blob of
/// an LFS file (`<64 hex>`), an Ollama blob (`sha256-<64 hex>`). Symlinks are followed.
pub fn named_sha256(path: &Path) -> Option<String> {
    let real = std::fs::canonicalize(path).ok()?;
    let name = real.file_name()?.to_str()?;
    let hex = name.strip_prefix("sha256-").unwrap_or(name);
    (hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| hex.to_ascii_lowercase())
}

/// Lines of a diff shown before the rest is counted.
const DIFF_LINES: usize = 12;
/// Characters of one diff line; a longer line is cut around what changed.
const DIFF_WIDTH: usize = 160;
/// Unchanged characters kept on each side of a change in a long line.
const DIFF_CONTEXT: usize = 24;

/// A short line diff of two templates: `- ` lines only in `old`, `+ ` lines only in `new`,
/// at most [`DIFF_LINES`] of them. Many templates are one very long line, so a changed pair
/// of long lines is cut to the part that differs. Empty when the texts are equal.
pub fn template_diff(old: &str, new: &str) -> Vec<String> {
    if old == new {
        return Vec::new();
    }
    let (a, b): (Vec<&str>, Vec<&str>) = (old.lines().collect(), new.lines().collect());
    // Longest common subsequence of lines; templates are a few hundred lines at most.
    let mut lcs = vec![vec![0u32; b.len() + 1]; a.len() + 1];
    for i in (0..a.len()).rev() {
        for j in (0..b.len()).rev() {
            lcs[i][j] = if a[i] == b[j] {
                lcs[i + 1][j + 1] + 1
            } else {
                lcs[i + 1][j].max(lcs[i][j + 1])
            };
        }
    }
    // Hunks: runs of removed and added lines between common lines.
    let mut hunks: Vec<(Vec<&str>, Vec<&str>)> = Vec::new();
    let (mut i, mut j) = (0, 0);
    let mut open = false;
    while i < a.len() || j < b.len() {
        if i < a.len() && j < b.len() && a[i] == b[j] {
            (i, j, open) = (i + 1, j + 1, false);
            continue;
        }
        if !open {
            hunks.push((Vec::new(), Vec::new()));
            open = true;
        }
        let hunk = hunks.last_mut().expect("just pushed");
        if j >= b.len() || (i < a.len() && lcs[i + 1][j] >= lcs[i][j + 1]) {
            hunk.0.push(a[i]);
            i += 1;
        } else {
            hunk.1.push(b[j]);
            j += 1;
        }
    }
    let mut out = Vec::new();
    for (removed, added) in &hunks {
        if removed.len() == added.len() {
            // Line for line: show each pair cut to what differs.
            for (r, a) in removed.iter().zip(added) {
                let (r, a) = clip_pair(r, a);
                out.push(format!("- {r}"));
                out.push(format!("+ {a}"));
            }
        } else {
            out.extend(removed.iter().map(|l| format!("- {}", clip(l))));
            out.extend(added.iter().map(|l| format!("+ {}", clip(l))));
        }
    }
    if out.is_empty() {
        // Only line endings differ.
        out.push("  (the templates differ only in line endings or a final newline)".into());
    }
    if out.len() > DIFF_LINES {
        let more = out.len() - DIFF_LINES;
        out.truncate(DIFF_LINES);
        out.push(format!("  … {more} more changed lines"));
    }
    out
}

fn clip(line: &str) -> String {
    if line.chars().count() <= DIFF_WIDTH {
        return line.to_owned();
    }
    let head: String = line.chars().take(DIFF_WIDTH).collect();
    format!("{head}…")
}

/// Two long lines that differ: keep what differs and a little around it.
fn clip_pair(a: &str, b: &str) -> (String, String) {
    let (ac, bc): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    if ac.len().max(bc.len()) <= DIFF_WIDTH {
        return (a.to_owned(), b.to_owned());
    }
    let prefix = ac.iter().zip(&bc).take_while(|(x, y)| x == y).count();
    let max_suffix = ac.len().min(bc.len()) - prefix;
    let suffix = ac
        .iter()
        .rev()
        .zip(bc.iter().rev())
        .take(max_suffix)
        .take_while(|(x, y)| x == y)
        .count();
    let cut = |c: &[char]| {
        let from = prefix.saturating_sub(DIFF_CONTEXT);
        let to = (c.len() - suffix + DIFF_CONTEXT).min(c.len());
        let mut s: String = c[from..to].iter().take(DIFF_WIDTH).collect();
        if to - from > DIFF_WIDTH || to < c.len() {
            s.push('…');
        }
        if from > 0 {
            s.insert(0, '…');
        }
        s
    };
    (cut(&ac), cut(&bc))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_diff_shows_only_the_lines_that_changed() {
        let old = "{% for m in messages %}\n<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";
        let new = "{% for m in messages %}\n<|im_start|>{{ m.role }}\n{{ m.content | trim }}<|im_end|>\n{% endfor %}\n{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        assert_eq!(
            template_diff(old, new),
            [
                "- {{ m.content }}<|im_end|>",
                "+ {{ m.content | trim }}<|im_end|>",
                "+ {% if add_generation_prompt %}<|im_start|>assistant",
                "+ {% endif %}",
            ]
        );
        assert!(template_diff(old, old).is_empty());
        assert_eq!(template_diff("a\n", "a").len(), 1);
    }

    #[test]
    fn a_long_single_line_template_is_cut_to_what_differs() {
        let pad = "x".repeat(400);
        let old = format!("{pad}{{{{ '<think>' }}}}{pad}");
        let new = format!("{pad}{{{{ '<think>\\n' }}}}{pad}");
        let d = template_diff(&old, &new);
        assert_eq!(d.len(), 2, "{d:?}");
        assert!(d[0].starts_with("- …") && d[0].ends_with('…'), "{d:?}");
        assert!(
            d[0].contains("'<think>' }}") && d[1].contains("'<think>\\n' }}"),
            "{d:?}"
        );
        assert!(d.iter().all(|l| l.chars().count() < 200), "{d:?}");
    }

    #[test]
    fn a_long_diff_is_capped() {
        let old: String = (0..40).map(|i| format!("old {i}\n")).collect();
        let new: String = (0..40).map(|i| format!("new {i}\n")).collect();
        let d = template_diff(&old, &new);
        assert_eq!(d.len(), DIFF_LINES + 1);
        assert_eq!(d.last().unwrap(), "  … 68 more changed lines");
    }

    #[test]
    fn a_blob_named_by_its_hash_gives_the_hash() {
        let dir = tempfile::tempdir().unwrap();
        let hex = "ab".repeat(32);
        for name in [hex.clone(), format!("sha256-{hex}")] {
            let p = dir.path().join(&name);
            std::fs::write(&p, b"x").unwrap();
            assert_eq!(named_sha256(&p), Some(hex.clone()), "{name}");
        }
        let plain = dir.path().join("model.gguf");
        std::fs::write(&plain, b"x").unwrap();
        assert_eq!(named_sha256(&plain), None);
        assert_eq!(named_sha256(&dir.path().join("missing")), None);
    }
}
