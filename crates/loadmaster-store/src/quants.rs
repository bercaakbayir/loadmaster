//! The quants in a Hub repo's file list: which GGUF files are models, which files belong
//! to one quant (every part of a split model), and the quant's label from its file name.

use crate::remote::RemoteFile;

/// One quant in a Hub repo: its file (first part if split), label and total size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoQuant {
    pub file: String,
    pub label: String,
    /// Bytes of every part together.
    pub size: u64,
    /// Every file of the quant in order; just `file` when the model is not split.
    pub parts: Vec<String>,
}

/// The quant in a GGUF file name: `Qwen3-30B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` is
/// `UD-Q4_K_XL`. Falls back to the file stem.
pub fn quant_label(file: &str) -> String {
    let name = file.rsplit('/').next().unwrap_or(file);
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    quant_in(stem).unwrap_or_else(|| stem.to_owned())
}

/// The quant in a file stem or an Ollama tag (`3b-instruct-q4_K_M` is `q4_K_M`), when it
/// names one.
pub fn quant_in(stem: &str) -> Option<String> {
    let tokens: Vec<&str> = stem.split(['-', '.']).collect();
    let is_quant = |t: &str| {
        let u = t.to_ascii_uppercase();
        let digit_after = |p: &str| {
            u.strip_prefix(p)
                .is_some_and(|r| r.starts_with(|c: char| c.is_ascii_digit()))
        };
        digit_after("Q")
            || digit_after("IQ")
            || digit_after("TQ")
            || ["BF16", "F16", "F32", "FP16", "FP32", "MXFP4"].contains(&u.as_str())
    };
    tokens.iter().position(|t| is_quant(t)).map(|i| {
        let start = if i > 0 && tokens[i - 1].eq_ignore_ascii_case("ud") {
            i - 1
        } else {
            i
        };
        let end = tokens[i..]
            .iter()
            .position(|t| t.len() == 5 && t.bytes().all(|b| b.is_ascii_digit()))
            .map_or(tokens.len(), |j| i + j);
        tokens[start..end].join("-")
    })
}

/// GGUF files in model repos that are not the model: importance matrices
/// (`imatrix_unsloth.gguf`) and multi-token-prediction draft heads (`MTP/mtp-*.gguf`).
fn is_auxiliary(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let name = lower.rsplit('/').next().unwrap_or(&lower);
    name.contains("imatrix") || name.starts_with("mtp-") || lower.starts_with("mtp/")
}

/// The first part of the split model `path` belongs to (`name-00002-of-00003.gguf` belongs
/// to `name-00001-of-00003.gguf`); `path` itself when it is not a split part.
fn first_part(path: &str) -> String {
    match path
        .strip_suffix(".gguf")
        .and_then(|s| s.rsplit_once("-of-"))
    {
        Some((head, count))
            if count.len() == 5 && head.len() > 6 && head.as_bytes()[head.len() - 6] == b'-' =>
        {
            format!("{}00001-of-{count}.gguf", &head[..head.len() - 5])
        }
        _ => path.to_owned(),
    }
}

/// The GGUF quants in a repo listing, smallest first; split parts are summed into their
/// first part, projectors and non-GGUF files skipped.
pub fn repo_quants(files: &[RemoteFile]) -> Vec<RepoQuant> {
    let mut quants: Vec<RepoQuant> = Vec::new();
    let projectors = loadmaster_model::mmproj_candidates(files.iter().map(|f| f.path.as_str()));
    for f in files {
        if !f.path.ends_with(".gguf")
            || projectors.contains(&f.path.as_str())
            || is_auxiliary(&f.path)
        {
            continue;
        }
        let first = first_part(&f.path);
        match quants.iter_mut().find(|q| q.file == first) {
            Some(q) => {
                q.size += f.size;
                q.parts.push(f.path.clone());
            }
            None => quants.push(RepoQuant {
                label: quant_label(&first),
                file: first,
                size: f.size,
                parts: vec![f.path.clone()],
            }),
        }
    }
    for q in &mut quants {
        q.parts.sort();
    }
    quants.sort_by_key(|q| (q.size, q.file.clone()));
    quants
}

/// The quant a user named: a path in the repo (any part of a split model), a file name, or
/// a label (`Q4_K_M`, any case). `Err` lists what the repo has.
pub fn find_quant<'a>(quants: &'a [RepoQuant], want: &str) -> Result<&'a RepoQuant, String> {
    let by_file = quants.iter().find(|q| {
        q.parts
            .iter()
            .any(|p| p == want || p.rsplit('/').next() == Some(want))
    });
    if let Some(q) = by_file {
        return Ok(q);
    }
    let by_label: Vec<&RepoQuant> = quants
        .iter()
        .filter(|q| q.label.eq_ignore_ascii_case(want))
        .collect();
    match by_label.as_slice() {
        [one] => Ok(one),
        [] => Err(format!(
            "no quant `{want}`; the repo has {}",
            quants
                .iter()
                .map(|q| q.label.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )),
        many => Err(format!(
            "`{want}` matches {} files ({}); name the file",
            many.len(),
            many.iter()
                .map(|q| q.file.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_labels_from_file_names() {
        for (file, label) in [
            ("Llama-3.2-1B-Instruct-Q4_K_M.gguf", "Q4_K_M"),
            ("Qwen3-30B-A3B-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"),
            (
                "Q4_K_M/Qwen3-235B-A22B-Q4_K_M-00001-of-00003.gguf",
                "Q4_K_M",
            ),
            ("gpt-oss-20b-mxfp4.gguf", "mxfp4"),
            ("BF16/Qwen3-30B-A3B-BF16-00001-of-00002.gguf", "BF16"),
            ("Llama-3.2-1B-Instruct-IQ4_XS.gguf", "IQ4_XS"),
            // Qwen's own naming: lower case, `fp16`.
            ("qwen2.5-coder-7b-instruct-q4_k_m.gguf", "q4_k_m"),
            ("qwen2.5-coder-7b-instruct-fp16-00001-of-00004.gguf", "fp16"),
            ("model.gguf", "model"),
        ] {
            assert_eq!(quant_label(file), label, "{file}");
        }
    }

    fn listing() -> Vec<RemoteFile> {
        [
            ("BF16/M-BF16-00001-of-00002.gguf", 30),
            ("BF16/M-BF16-00002-of-00002.gguf", 20),
            ("M-Q4_K_M.gguf", 10),
            ("mmproj-F16.gguf", 1),
            ("README.md", 1),
            // Not models: an importance matrix and multi-token-prediction heads.
            ("imatrix_unsloth.gguf", 1),
            ("MTP/mtp-M-Q4_K_M.gguf", 2),
            ("mtp-M-BF16.gguf", 3),
        ]
        .into_iter()
        .map(|(path, size)| RemoteFile::new(path, size))
        .collect()
    }

    #[test]
    fn split_parts_are_summed_and_projectors_skipped() {
        assert_eq!(
            repo_quants(&listing()),
            [
                RepoQuant {
                    file: "M-Q4_K_M.gguf".into(),
                    label: "Q4_K_M".into(),
                    size: 10,
                    parts: vec!["M-Q4_K_M.gguf".into()],
                },
                RepoQuant {
                    file: "BF16/M-BF16-00001-of-00002.gguf".into(),
                    label: "BF16".into(),
                    size: 50,
                    parts: vec![
                        "BF16/M-BF16-00001-of-00002.gguf".into(),
                        "BF16/M-BF16-00002-of-00002.gguf".into()
                    ],
                },
            ]
        );
    }

    #[test]
    fn a_quant_is_found_by_label_file_or_any_part() {
        let quants = repo_quants(&listing());
        for want in [
            "bf16",
            "M-BF16-00002-of-00002.gguf",
            "BF16/M-BF16-00001-of-00002.gguf",
        ] {
            assert_eq!(find_quant(&quants, want).unwrap().label, "BF16", "{want}");
        }
        let err = find_quant(&quants, "Q9").unwrap_err();
        assert!(err.contains("Q4_K_M, BF16"), "{err}");
    }
}
