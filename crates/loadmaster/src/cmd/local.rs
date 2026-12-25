//! What loadmaster knows about a local model beyond its files: the `models.lock` entries
//! that use it, and its last request. `disk`, `history --unused` and `rm` share it, so the
//! three agree on what is unused and on what is locked (ADR 0038).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::Context;
use loadmaster_lock::{Lockfile, source_string};
use loadmaster_state::history;
use loadmaster_store::Scan;

/// About one entry of a scan.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Known {
    /// The names of the lockfile entries that use the model.
    pub(crate) lock: Vec<String>,
    /// The last request through loadmaster, in Unix seconds.
    pub(crate) last_used: Option<i64>,
    /// The names that the history has for the model.
    pub(crate) names: Vec<String>,
}

impl Known {
    /// No request in the last `days` days.
    pub(crate) fn unused(&self, days: u32, now: i64) -> bool {
        self.last_used.is_none_or(|t| t < from(days, now))
    }
}

fn from(days: u32, now: i64) -> i64 {
    now - i64::from(days) * super::history::DAY
}

/// Why a model that shows as unused can have been used: the history is too short.
pub(crate) fn too_short(since: Option<i64>, days: u32, now: i64) -> Option<String> {
    match since {
        None => Some("nothing is recorded yet, so each model shows as unused".to_owned()),
        Some(t) if t > from(days, now) => Some(format!(
            "the history starts on {}, less than {days} days ago: a model that was used before that shows as unused",
            &loadmaster_probe::time::rfc3339(t as u64)[..10]
        )),
        Some(_) => None,
    }
}

/// The lockfile, when there is one. A lockfile that cannot be read is an error: it may
/// protect a model.
pub(crate) fn lockfile(path: &Path) -> anyhow::Result<Option<Lockfile>> {
    match path.try_exists() {
        Ok(false) => Ok(None),
        _ => Ok(Some(Lockfile::load(path)?)),
    }
}

/// The times of the last requests by history name. Empty when nothing was recorded.
pub(crate) fn last_used(db: Option<&loadmaster_state::Db>) -> anyhow::Result<HashMap<String, i64>> {
    db.map_or(Ok(HashMap::new()), |db| {
        history::last_used(db).context("reading the history")
    })
}

fn real(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_owned())
}

/// One [`Known`] per entry of `scan`, in its order.
///
/// The history knows a model by its name in `models.lock`. A model that is not in the
/// lockfile now can have been in it, so its default name there counts too.
pub(crate) fn known(
    scan: &Scan,
    lock: Option<&Lockfile>,
    last: &HashMap<String, i64>,
) -> Vec<Known> {
    let mut out = vec![Known::default(); scan.entries.len()];
    let mut taken: HashSet<&str> = HashSet::new();
    for m in lock.iter().flat_map(|l| &l.models) {
        taken.insert(&m.name);
        let path = Path::new(&m.source);
        let file = path.exists().then(|| real(path));
        let name = ["hf://", "ollama://"]
            .iter()
            .find_map(|s| m.source.strip_prefix(s))
            .unwrap_or(&m.source);
        // The same lookup as `up`, so a short name locks what `up` would load.
        let found = loadmaster_store::resolve(&scan.entries, name).ok();
        for (e, k) in scan.entries.iter().zip(&mut out) {
            let same = match &file {
                Some(f) => real(&e.path) == *f || e.path.is_dir() && f.starts_with(real(&e.path)),
                None => {
                    source_string(&e.source, &e.path) == m.source
                        || found.is_some_and(|f| f.name == e.name && f.source == e.source)
                }
            };
            if same {
                k.lock.push(m.name.clone());
                k.names.push(m.name.clone());
                k.last_used = k.last_used.max(last.get(&m.name).copied());
            }
        }
    }
    for (e, k) in scan.entries.iter().zip(&mut out) {
        if let Ok(info) = &e.info {
            let name = super::lock::default_name(info);
            if !taken.contains(name.as_str()) {
                k.last_used = k.last_used.max(last.get(&name).copied());
                k.names.push(name);
            }
        }
    }
    out
}

/// The local models with no request in the last `days` days.
pub(crate) struct Unused {
    /// Index into the scan's entries and size, the largest model first.
    pub(crate) models: Vec<(usize, u64)>,
    /// What is free again when all of them are gone.
    pub(crate) total_bytes: u64,
    /// What the user must know before trusting the list.
    pub(crate) warning: Option<String>,
}

/// Which models of `scan` nobody used in the last `days` days, as the history says.
/// `known` is from [`known`], `since` the oldest thing the history knows.
///
/// Only models that loadmaster can run are in it. It could never see the use of another
/// one (speech-to-text, say), so it does not call it unused.
pub(crate) fn unused(
    roots: &loadmaster_store::Roots,
    scan: &Scan,
    known: &[Known],
    since: Option<i64>,
    days: u32,
    now: i64,
) -> Unused {
    let sizes = loadmaster_store::usage::usage(roots, scan);
    let size = |e: &loadmaster_store::Entry| {
        let mut all = sizes.models.iter();
        all.find(|m| m.name == e.name && m.path == e.path)
            .map_or(0, |m| m.size_bytes)
    };
    let mut models: Vec<(std::cmp::Reverse<u64>, &str, usize)> = scan
        .entries
        .iter()
        .zip(known)
        .enumerate()
        .filter(|(_, (e, k))| e.info.is_ok() && k.unused(days, now))
        .map(|(i, (e, _))| (std::cmp::Reverse(size(e)), e.name.as_str(), i))
        .collect();
    models.sort();
    let models: Vec<(usize, u64)> = models.into_iter().map(|(b, _, i)| (i, b.0)).collect();
    Unused {
        total_bytes: loadmaster_store::usage::bytes_only_in(
            roots,
            scan,
            &models.iter().map(|(i, _)| *i).collect(),
        ),
        models,
        warning: too_short(since, days, now),
    }
}

/// What `unused` cannot know.
pub(crate) const NOT_SEEN: &str = "only requests through `loadmaster up` are seen; use by Ollama, LM Studio or another program is not";
