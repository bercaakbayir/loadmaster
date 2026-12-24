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
                k.last_used = k.last_used.max(last.get(&m.name).copied());
            }
        }
    }
    for (e, k) in scan.entries.iter().zip(&mut out) {
        if let Ok(info) = &e.info {
            let name = super::lock::default_name(info);
            if !taken.contains(name.as_str()) {
                k.last_used = k.last_used.max(last.get(&name).copied());
            }
        }
    }
    out
}
