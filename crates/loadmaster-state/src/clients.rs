//! Clients: which project sent the requests that the server answered (ADR 0037).
//!
//! One table, `client_hours`: one row per hour, model and project, with counts and times.
//! The running server writes it in [`record`]. [`crate::history::prune`] deletes its old
//! rows with those of the history.
//!
//! The only text is the model's name and the project's label. [`label`] and [`key_label`]
//! make a label from what a client sent, so an API key never gets here.

use std::collections::HashSet;

use rusqlite::{Connection, params};

use crate::history::hour_of;
use crate::{Db, Error, Group};

/// The label of a request that says nothing about its sender.
pub const UNKNOWN: &str = "unknown";
/// The label of the requests after the first [`LABELS_PER_DAY`] labels of a day.
pub const OTHER: &str = "other";
/// The distinct labels that are kept per day (UTC), so that a wrong client, which sends a
/// new label each time, cannot fill the database. [`UNKNOWN`] and [`OTHER`] do not count.
pub const LABELS_PER_DAY: usize = 200;
/// A label is cut to this many characters.
pub const LABEL_MAX: usize = 64;
/// An API key that starts with this carries a project label and is not a secret.
pub const KEY_PREFIX: &str = "lm-";

const DAY: i64 = 24 * 3600;

pub(crate) const GROUP: Group = Group {
    name: "clients",
    migrations: &["
        CREATE TABLE client_hours (
            hour INTEGER NOT NULL,
            model TEXT NOT NULL,
            project TEXT NOT NULL,
            requests INTEGER NOT NULL DEFAULT 0,
            errors INTEGER NOT NULL DEFAULT 0,
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            gen_tokens INTEGER NOT NULL DEFAULT 0,
            gen_seconds REAL NOT NULL DEFAULT 0,
            last_at INTEGER NOT NULL,
            PRIMARY KEY (hour, model, project)
        ) WITHOUT ROWID;
    "],
};

fn allowed(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')
}

/// The label in a text that a client sent: lower case, at most [`LABEL_MAX`] characters,
/// and `-` for each character that is not a letter, a digit, `-`, `_` or `.` (ASCII).
/// `None` when no letter or digit is left.
pub fn label(text: &str) -> Option<String> {
    let label: String = text
        .trim()
        .chars()
        .take(LABEL_MAX)
        .map(|c| {
            if allowed(c) {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    label
        .contains(|c: char| c.is_ascii_alphanumeric())
        .then_some(label)
}

/// The label in an API key of the form `lm-<project>`. Any other key may be a secret and
/// gives `None`, and so does one whose rest is not a clean label already: it is never cut
/// or repaired, because then it is not a label that somebody wrote.
pub fn key_label(key: &str) -> Option<String> {
    let rest = key.strip_prefix(KEY_PREFIX)?;
    (rest.len() <= LABEL_MAX && rest.chars().all(allowed))
        .then(|| label(rest))
        .flatten()
}

/// What one project used of one model: since the batch before, or over a time range.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProjectUsage {
    pub model: String,
    pub project: String,
    pub requests: u64,
    /// The requests among them that failed.
    pub errors: u64,
    pub prompt_tokens: u64,
    pub gen_tokens: u64,
    /// Seconds of generation, for the requests whose speed is known.
    pub gen_seconds: f64,
    /// The last request, in Unix seconds. [`record`] stores its own `at` here.
    pub last_at: i64,
}

fn sqlite(db: &Db) -> impl Fn(rusqlite::Error) -> Error + 'static {
    let path = db.path().to_owned();
    move |source| Error::Sqlite {
        path: path.clone(),
        source,
    }
}

fn write(tx: &Connection, at: i64, usage: &[ProjectUsage]) -> rusqlite::Result<()> {
    let day = at.div_euclid(DAY) * DAY;
    let mut labels: HashSet<String> = tx
        .prepare("SELECT DISTINCT project FROM client_hours WHERE hour >= ?1 AND hour < ?2")?
        .query_map([day, day + DAY], |r| r.get(0))?
        .collect::<Result<_, _>>()?;
    labels.remove(UNKNOWN);
    labels.remove(OTHER);
    for u in usage {
        let mut project = u.project.as_str();
        if project != UNKNOWN && project != OTHER && !labels.contains(project) {
            if labels.len() < LABELS_PER_DAY {
                labels.insert(project.to_owned());
            } else {
                project = OTHER;
            }
        }
        tx.execute(
            "INSERT INTO client_hours (hour, model, project, requests, errors, prompt_tokens,
                gen_tokens, gen_seconds, last_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT (hour, model, project) DO UPDATE SET
                requests = requests + excluded.requests,
                errors = errors + excluded.errors,
                prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                gen_tokens = gen_tokens + excluded.gen_tokens,
                gen_seconds = gen_seconds + excluded.gen_seconds,
                last_at = MAX(last_at, excluded.last_at)",
            params![
                hour_of(at),
                u.model,
                project,
                u.requests as i64,
                u.errors as i64,
                u.prompt_tokens as i64,
                u.gen_tokens as i64,
                u.gen_seconds,
                at
            ],
        )?;
    }
    Ok(())
}

/// Add what was used up to `at` (Unix seconds), in one transaction. Label number
/// [`LABELS_PER_DAY`] + 1 of a day, and each new one after it, goes to [`OTHER`].
pub fn record(db: &mut Db, at: i64, usage: &[ProjectUsage]) -> Result<(), Error> {
    let sqlite = sqlite(db);
    // The write lock first: the labels that are read must still be all of them at the write.
    let tx = db
        .conn_mut()
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(&sqlite)?;
    write(&tx, at, usage).map_err(&sqlite)?;
    tx.commit().map_err(&sqlite)
}

/// Delete the rows of hours before `before`. Gives the rows deleted.
pub(crate) fn prune(db: &Db, before: i64) -> Result<usize, Error> {
    db.conn()
        .execute("DELETE FROM client_hours WHERE hour < ?1", [before])
        .map_err(sqlite(db))
}

/// Who used what from `since` to `until` (Unix seconds; the range is widened to whole
/// hours): one entry per project and model, in name order.
pub fn usage(db: &Db, since: i64, until: i64) -> Result<Vec<ProjectUsage>, Error> {
    let u = |r: &rusqlite::Row, i: usize| r.get::<_, i64>(i).map(|v| v.max(0) as u64);
    db.conn()
        .prepare(
            "SELECT project, model, SUM(requests), SUM(errors), SUM(prompt_tokens),
                SUM(gen_tokens), SUM(gen_seconds), MAX(last_at)
             FROM client_hours WHERE hour >= ?1 AND hour <= ?2
             GROUP BY project, model ORDER BY project, model",
        )
        .and_then(|mut s| {
            s.query_map([hour_of(since), until], |r| {
                Ok(ProjectUsage {
                    project: r.get(0)?,
                    model: r.get(1)?,
                    requests: u(r, 2)?,
                    errors: u(r, 3)?,
                    prompt_tokens: u(r, 4)?,
                    gen_tokens: u(r, 5)?,
                    gen_seconds: r.get(6)?,
                    last_at: r.get(7)?,
                })
            })?
            .collect()
        })
        .map_err(sqlite(db))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{HOURS_KEEP, prune};

    /// 2026-12-22 10:00:00 UTC.
    const T0: i64 = 1_797_933_600;

    fn db() -> (tempfile::TempDir, Db) {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("state.db")).unwrap();
        (dir, db)
    }

    fn one(project: &str) -> ProjectUsage {
        ProjectUsage {
            model: "alpha".into(),
            project: project.into(),
            requests: 1,
            errors: 0,
            prompt_tokens: 10,
            gen_tokens: 100,
            gen_seconds: 2.0,
            last_at: 0,
        }
    }

    #[test]
    fn a_label_is_short_and_clean() {
        for (text, want) in [
            ("shop", Some("shop")),
            ("  Shop ", Some("shop")),
            ("my shop/v2", Some("my-shop-v2")),
            ("a_b-c.d", Some("a_b-c.d")),
            ("x\"\n{y}", Some("x---y-")),
            ("", None),
            (" -- ", None),
        ] {
            assert_eq!(label(text).as_deref(), want, "{text:?}");
        }
        assert_eq!(label(&"x".repeat(500)).unwrap().len(), LABEL_MAX);
    }

    #[test]
    fn only_a_clean_lm_key_is_a_label() {
        assert_eq!(key_label("lm-shop").as_deref(), Some("shop"));
        assert_eq!(key_label("lm-Shop").as_deref(), Some("shop"));
        for key in ["sk-lm-abc", "shop", "lm-", "lm-a b", "LM-shop", ""] {
            assert_eq!(key_label(key), None, "{key}");
        }
        assert_eq!(key_label(&format!("lm-{}", "x".repeat(65))), None);
    }

    #[test]
    fn usage_adds_up_per_project_and_model() {
        let (_dir, mut db) = db();
        let beta = ProjectUsage {
            model: "beta".into(),
            errors: 1,
            ..one("shop")
        };
        record(&mut db, T0, &[one("shop"), one("blog"), beta]).unwrap();
        record(&mut db, T0 + 10, &[one("shop")]).unwrap();
        record(&mut db, T0 + 3700, &[one("shop")]).unwrap();
        let all = usage(&db, T0, T0 + 7200).unwrap();
        let names: Vec<_> = all
            .iter()
            .map(|u| (u.project.as_str(), u.model.as_str(), u.requests, u.errors))
            .collect();
        assert_eq!(
            names,
            [
                ("blog", "alpha", 1, 0),
                ("shop", "alpha", 3, 0),
                ("shop", "beta", 1, 1)
            ]
        );
        let shop = &all[1];
        assert_eq!((shop.prompt_tokens, shop.gen_tokens), (30, 300));
        assert_eq!((shop.gen_seconds, shop.last_at), (6.0, T0 + 3700));
        // Only the hours in the range.
        assert_eq!(usage(&db, T0 + 3600, T0 + 7200).unwrap().len(), 1);
    }

    #[test]
    fn label_number_201_of_a_day_is_stored_as_other() {
        let (_dir, mut db) = db();
        for i in 0..LABELS_PER_DAY {
            // `unknown` does not use up a place, and the count holds over several writes.
            record(&mut db, T0, &[one(&format!("p{i:03}")), one(UNKNOWN)]).unwrap();
        }
        record(
            &mut db,
            T0 + 3600,
            &[one("late"), one("later"), one("p007")],
        )
        .unwrap();
        let all = usage(&db, T0, T0 + 3600).unwrap();
        assert_eq!(all.len(), LABELS_PER_DAY + 2);
        let requests = |p: &str| all.iter().find(|u| u.project == p).map(|u| u.requests);
        assert_eq!(requests("p199"), Some(1));
        assert_eq!(requests("late"), None);
        assert_eq!(requests(OTHER), Some(2));
        assert_eq!(requests("p007"), Some(2), "a known label keeps its name");
        // The next day has its own count.
        record(&mut db, T0 + DAY, &[one("late")]).unwrap();
        let next = usage(&db, T0 + DAY, T0 + DAY).unwrap();
        assert_eq!(next[0].project, "late");
    }

    #[test]
    fn the_history_retention_removes_old_project_rows() {
        let (_dir, mut db) = db();
        record(&mut db, T0, &[one("old")]).unwrap();
        record(&mut db, T0 + 3600, &[one("new")]).unwrap();
        assert_eq!(prune(&mut db, T0 + HOURS_KEEP).unwrap(), 0);
        assert_eq!(prune(&mut db, T0 + 3600 + HOURS_KEEP).unwrap(), 1);
        let left = usage(&db, 0, i64::MAX / 2).unwrap();
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].project, "new");
    }
}
