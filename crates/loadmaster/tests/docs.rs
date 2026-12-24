//! The README, the guides, the launch posts and the packaging notes against the CLI's own
//! help text: every `loadmaster ...` or `lm ...` command they show names a command that
//! exists, with flags that command has. A flag named alone in inline code (`--explain`) must
//! be a flag of some command, or one of the other programs' flags listed below.
//!
//! The packaging files are checked here too: they must keep the state database on a path
//! that survives a restart.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_loadmaster");

/// Flags of the CLI that its help does not list (hidden: for tests and bug reports).
const HIDDEN: &[&str] = &["--hw-file"];

/// Flags of other programs that the docs name alone in inline code. A flag that is not ours
/// and not here fails the test.
const FOREIGN: &[&str] = &[
    // llama-server
    "--n-cpu-moe",
    "--jinja",
    "--fit",
    "--chat-template-file",
    // vLLM
    "--gpu-memory-utilization",
    "--max-model-len",
    // cargo xtask
    "--check",
    "--add-speed",
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn documents() -> Vec<PathBuf> {
    let mut out = vec![root().join("README.md"), root().join("packaging/README.md")];
    for dir in ["docs", "docs/launch"] {
        let mut files: Vec<PathBuf> = std::fs::read_dir(root().join(dir))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "md"))
            .collect();
        files.sort();
        out.extend(files);
    }
    out
}

/// The help text of each command, by its path (`["probe", "eval"]`), read from the binary.
struct Cli {
    help: HashMap<Vec<String>, String>,
}

impl Cli {
    fn read() -> Self {
        let mut cli = Cli {
            help: HashMap::new(),
        };
        cli.visit(vec![]);
        cli
    }

    fn visit(&mut self, path: Vec<String>) {
        let o = Command::new(BIN)
            .args(&path)
            .arg("--help")
            .env("NO_COLOR", "1")
            .output()
            .unwrap();
        assert!(o.status.success(), "{path:?} --help");
        let text = String::from_utf8_lossy(&o.stdout).into_owned();
        // The names under `Commands:`, up to the next blank line.
        let children: Vec<String> = text
            .lines()
            .skip_while(|l| l.trim() != "Commands:")
            .skip(1)
            .take_while(|l| !l.trim().is_empty())
            .filter(|l| l.starts_with("  ") && !l.starts_with("   "))
            .filter_map(|l| l.split_whitespace().next())
            .filter(|name| *name != "help")
            .map(str::to_owned)
            .collect();
        self.help.insert(path.clone(), text);
        for child in children {
            let mut next = path.clone();
            next.push(child);
            self.visit(next);
        }
    }

    /// Whether `flag` is in the help of the command at `path`.
    fn has(&self, path: &[String], flag: &str) -> bool {
        HIDDEN.contains(&flag)
            || self.help[path].match_indices(flag).any(|(i, _)| {
                let after = self.help[path][i + flag.len()..].chars().next();
                !after.is_some_and(|c| c.is_ascii_alphanumeric() || c == '-')
            })
    }

    fn has_anywhere(&self, flag: &str) -> bool {
        self.help.keys().any(|path| self.has(path, flag))
    }
}

/// A `--flag` out of a word of documentation: `[--link\|--delete]` gives two, `--ctx=N` and
/// `--yes.` give one each.
fn flags(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find("--") {
        let before = rest[..i].chars().next_back();
        let tail = &rest[i..];
        let len = tail
            .char_indices()
            .skip(2)
            .find(|(_, c)| !(c.is_ascii_alphanumeric() || *c == '-'))
            .map_or(tail.len(), |(n, _)| n);
        // `--` alone, a table rule (`|---|`) or the middle of a word is not a flag.
        let word = &tail[..len];
        let starts_word = !before.is_some_and(|c| c.is_ascii_alphanumeric() || c == '-');
        if starts_word && len > 2 && tail[2..].starts_with(|c: char| c.is_ascii_lowercase()) {
            out.push(word.trim_end_matches('-').to_owned());
        }
        rest = &tail[len.max(2)..];
    }
    out
}

/// What the docs show of the CLI.
#[derive(Default)]
struct Shown {
    /// `loadmaster ...` and `lm ...` command lines, each with where it is.
    invocations: Vec<(String, String)>,
    /// Inline code that is one flag and nothing else.
    lone_flags: Vec<(String, String)>,
}

fn is_invocation(code: &str) -> Option<&str> {
    code.strip_prefix("loadmaster ")
        .or_else(|| code.strip_prefix("lm "))
}

fn read(doc: &Path, shown: &mut Shown) {
    let text = std::fs::read_to_string(doc).unwrap();
    let name = doc
        .strip_prefix(root())
        .unwrap_or(doc)
        .display()
        .to_string();
    let mut fenced = false;
    let mut pending: Option<String> = None;
    for (no, line) in text.lines().enumerate() {
        let at = format!("{name}:{}", no + 1);
        if line.trim_start().starts_with("```") {
            fenced = !fenced;
            pending = None;
            continue;
        }
        if fenced {
            // A command line of a console block, with its `\` continuation lines.
            let part = match pending.take() {
                Some(start) => format!("{start} {}", line.trim()),
                None => match line.trim_start().strip_prefix("$ ") {
                    Some(cmd) => cmd.to_owned(),
                    None => continue,
                },
            };
            match part.strip_suffix('\\') {
                Some(more) => pending = Some(more.to_owned()),
                None => shown.invocations.push((part, at)),
            }
            continue;
        }
        // Inline code: the odd pieces between backticks. A table writes `|` as `\|`.
        for code in line.replace("\\|", "|").split('`').skip(1).step_by(2) {
            if is_invocation(code).is_some() {
                shown.invocations.push((code.to_owned(), at.clone()));
            } else if code.starts_with("--") && flags(code).len() == 1 && !code.contains(' ') {
                shown.lone_flags.push((flags(code).remove(0), at.clone()));
            }
        }
    }
}

#[test]
fn every_command_and_flag_in_the_docs_is_in_the_help() {
    let cli = Cli::read();
    let mut shown = Shown::default();
    for doc in documents() {
        read(&doc, &mut shown);
    }
    assert!(shown.invocations.len() > 100, "the docs were not read");

    let mut wrong = BTreeSet::new();
    for (line, at) in &shown.invocations {
        // One command: up to a pipe, a comment, a second command or a redirect.
        let mut cmd = line.as_str();
        for stop in [" | ", " # ", " && ", " > ", "; "] {
            cmd = cmd.split(stop).next().unwrap();
        }
        let Some(args) = is_invocation(cmd) else {
            continue; // another program's command in a console block
        };
        let words: Vec<&str> = args
            .split(|c: char| c.is_whitespace() || "[]()".contains(c))
            .filter(|w| !w.is_empty())
            .collect();
        // The command: the leading words that are subcommands.
        let mut path: Vec<String> = Vec::new();
        for w in &words {
            let mut next = path.clone();
            next.push((*w).to_owned());
            if !cli.help.contains_key(&next) {
                break;
            }
            path = next;
        }
        if path.is_empty() {
            // `loadmaster --version`, a hidden command, or a placeholder (`lm <command>`).
            let first = words.first().copied().unwrap_or("");
            let fine = first.starts_with('-') || first.starts_with("__") || first.starts_with('<');
            if !fine {
                wrong.insert(format!("{at}: no command `{first}` in `{line}`"));
                continue;
            }
        }
        for flag in flags(cmd) {
            if !cli.has(&path, &flag) {
                let name = if path.is_empty() {
                    "loadmaster".to_owned()
                } else {
                    path.join(" ")
                };
                wrong.insert(format!("{at}: `{name}` has no `{flag}` (in `{line}`)"));
            }
        }
    }
    for (flag, at) in &shown.lone_flags {
        if !cli.has_anywhere(flag) && !FOREIGN.contains(&flag.as_str()) {
            wrong.insert(format!("{at}: no command has `{flag}`"));
        }
    }
    assert!(
        wrong.is_empty(),
        "the docs name what the CLI does not have:\n{}",
        wrong.into_iter().collect::<Vec<_>>().join("\n")
    );
}

/// The commands that are new since 0.4.0 are in the README's command table and have a guide.
#[test]
fn the_readme_shows_every_new_command() {
    let readme = std::fs::read_to_string(root().join("README.md")).unwrap();
    for cmd in [
        "pull", "gc", "outdated", "bench", "history", "status", "test", "compare", "connect",
        "disk", "rm",
    ] {
        assert!(
            readme.contains(&format!("| `loadmaster {cmd} ")),
            "no row for `{cmd}` in the README's command table"
        );
        assert!(
            readme.contains(&format!("$ lm {cmd}")),
            "no example of `lm {cmd}` in the README"
        );
    }
    for guide in [
        "pull",
        "lifecycle",
        "co-residency",
        "bench",
        "history",
        "suggest",
        "test",
        "compare",
        "tui",
    ] {
        assert!(
            readme.contains(&format!("(docs/{guide}.md)")),
            "no link to docs/{guide}.md"
        );
        assert!(root().join(format!("docs/{guide}.md")).exists());
    }
}

/// The documents, with every run of white space as one space.
fn words(file: &str) -> String {
    let text = std::fs::read_to_string(root().join(file)).unwrap();
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// What `up` shows, how it stops, the split of memory and hard links in `gc`: in the help, the
/// README, the guides and the changelog of the version that brought them.
#[test]
fn the_docs_cover_what_up_shows_and_how_it_stops() {
    let cli = Cli::read();
    let up = &["up".to_owned()][..];
    assert!(cli.has(up, "--quiet"));
    let help = &cli.help[up];
    assert!(help.contains("no line per event, no live status"), "{help}");

    let changelog = words("CHANGELOG.md");
    let release = changelog
        .split(" ## [")
        .find(|r| r.starts_with("0.4.0]"))
        .unwrap();
    for (file, text, wanted) in [
        (
            "README.md",
            words("README.md"),
            &[
                "`--quiet` keeps only the address, warnings and errors",
                "now no model is loaded yet; a model loads on its first request",
                "ready · loaded in ",
                "running responses get 5 s to finish",
                "second Ctrl-C stops everything at once",
                "(docs/stop.md)",
                "MEMORY 24.00 GiB measured · budget ",
                "Hard links to one file count as one file",
            ][..],
        ),
        (
            "docs/stop.md",
            words("docs/stop.md"),
            &["5 seconds", "a second Ctrl-C stops at once", "`kill -9`"],
        ),
        (
            "docs/lifecycle.md",
            words("docs/lifecycle.md"),
            &["Two hard links to one file are one file"],
        ),
        (
            "CHANGELOG.md",
            release.to_owned(),
            &[
                "`up` says what it is doing",
                "`--quiet` keeps the address, warnings and errors",
                "a `MEMORY` section with a bar",
                "a second Ctrl-C kills them at once",
                "`grace_s`",
                "On Windows, `gc` counts two hard links to one file as one file",
            ],
        ),
    ] {
        for want in wanted {
            assert!(text.contains(want), "{file} does not say `{want}`");
        }
    }
    // The time in the docs is the time in the code.
    assert_eq!(loadmaster_serve::RESPONSE_GRACE.as_secs(), 5);
    assert_eq!(loadmaster_serve::RUNTIME_GRACE.as_secs(), 3);
}

/// The path of 0.5.0 in the README, its commands in the changelog, and every ADR in the index.
#[test]
fn the_docs_cover_the_path_from_find_to_clean() {
    let readme = words("README.md");
    for step in ["Find", "Get", "Test", "Serve", "Watch", "Clean"] {
        assert!(readme.contains(&format!("| {step} | `lm ")), "no {step}");
    }
    let changelog = words("CHANGELOG.md");
    let release = changelog
        .split(" ## [")
        .find(|r| r.starts_with("0.5.0]"))
        .unwrap();
    for want in [
        "A score from 0 to 100",
        "`suggest --instead-of MODEL`",
        "active parameters",
        "`loadmaster test <model>`",
        "`loadmaster compare <model>",
        "`X-Loadmaster-Project`",
        "`loadmaster connect ",
        "`loadmaster history --by project`",
        "`loadmaster disk`",
        "`loadmaster rm MODEL...`",
        "a spider chart",
        "`gemma4`",
    ] {
        assert!(release.contains(want), "0.5.0 does not say `{want}`");
    }
    let dir = root().join("docs/decisions");
    let index = std::fs::read_to_string(dir.join("README.md")).unwrap();
    for file in std::fs::read_dir(dir).unwrap() {
        let file = file.unwrap().file_name().into_string().unwrap();
        if file != "README.md" {
            assert!(index.contains(&format!("]({file})")), "{file} has no row");
        }
    }
}

/// `up` writes the history to `$LOADMASTER_HOME/state.db`. Under systemd and in the Docker
/// image that directory must outlive the process and the container.
#[test]
fn the_packaged_service_keeps_the_state_database() {
    let unit =
        std::fs::read_to_string(root().join("packaging/systemd/loadmaster.service")).unwrap();
    assert!(unit.contains("Environment=LOADMASTER_HOME=/var/lib/loadmaster\n"));
    // systemd creates /var/lib/loadmaster, owned by the service user, and keeps it.
    assert!(unit.contains("\nStateDirectory=loadmaster\n"), "{unit}");

    let docker = std::fs::read_to_string(root().join("packaging/docker/Dockerfile")).unwrap();
    assert!(docker.contains("LOADMASTER_HOME=/var/lib/loadmaster"));
    let volume = docker
        .lines()
        .find(|l| l.starts_with("VOLUME "))
        .expect("a VOLUME line");
    assert!(volume.contains("\"/var/lib/loadmaster\""), "{volume}");
    // The run command in its header mounts a named volume there.
    assert!(
        docker.contains("-v loadmaster-state:/var/lib/loadmaster"),
        "{docker}"
    );
}

/// What a release needs to agree with the version in `Cargo.toml`: a changelog section and
/// the AUR package version.
#[test]
fn the_changelog_and_the_packages_are_at_this_version() {
    let version = env!("CARGO_PKG_VERSION");
    let changelog = std::fs::read_to_string(root().join("CHANGELOG.md")).unwrap();
    let first = changelog
        .lines()
        .find(|l| l.starts_with("## ["))
        .expect("a release section");
    assert!(
        first.starts_with(&format!("## [{version}] - ")),
        "the newest section of CHANGELOG.md is `{first}`, the version is {version}"
    );
    let pkgbuild = std::fs::read_to_string(root().join("packaging/aur/PKGBUILD")).unwrap();
    assert!(
        pkgbuild.contains(&format!("\npkgver={version}\n")),
        "packaging/aur/PKGBUILD is not at {version}"
    );
}
