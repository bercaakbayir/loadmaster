//! Numbered schema migrations, one list per table group.
//!
//! The rule: a group's migration `n` is entry `n - 1` of its list. A released migration is
//! never edited, removed or moved; a change to the schema is a new entry at the end. Each
//! migration runs once, in order, and `schema_migrations` records it.

use std::collections::HashMap;
use std::path::Path;

use rusqlite::{Connection, TransactionBehavior};

use crate::Error;

/// The tables that one feature owns, and how they got to their current shape.
#[derive(Debug, Clone, Copy)]
pub struct Group {
    /// The group's name in `schema_migrations`. Never change it.
    pub name: &'static str,
    /// SQL scripts. Entry 0 is version 1. Only add at the end.
    pub migrations: &'static [&'static str],
}

/// The version of each group in the file. No table yet means no group has one.
fn versions(conn: &Connection) -> rusqlite::Result<HashMap<String, u32>> {
    let exists: bool = conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations')",
        [],
        |r| r.get(0),
    )?;
    if !exists {
        return Ok(HashMap::new());
    }
    conn.prepare("SELECT table_group, MAX(version) FROM schema_migrations GROUP BY table_group")?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect()
}

/// Bring every group in `groups` to its newest version.
pub(crate) fn run(conn: &Connection, path: &Path, groups: &[Group]) -> Result<(), Error> {
    let sqlite = |source| Error::Sqlite {
        path: path.to_owned(),
        source,
    };
    let known = |g: &Group| g.migrations.len() as u32;
    let check = |have: &HashMap<String, u32>| -> Result<bool, Error> {
        let mut behind = false;
        for g in groups {
            let found = have.get(g.name).copied().unwrap_or(0);
            if found > known(g) {
                return Err(Error::Newer {
                    path: path.to_owned(),
                    group: g.name.to_owned(),
                    found,
                    known: known(g),
                });
            }
            behind |= found < known(g);
        }
        Ok(behind)
    };
    // The usual case: nothing to do, and no write lock taken.
    if !check(&versions(conn).map_err(sqlite)?)? {
        return Ok(());
    }
    // Take the write lock first, then look again: another process can have migrated the
    // file while this one waited.
    let tx = rusqlite::Transaction::new_unchecked(conn, TransactionBehavior::Immediate)
        .map_err(sqlite)?;
    tx.execute_batch(
        "CREATE TABLE IF NOT EXISTS schema_migrations (
            table_group TEXT NOT NULL,
            version INTEGER NOT NULL,
            applied_at INTEGER NOT NULL,
            PRIMARY KEY (table_group, version)
        )",
    )
    .map_err(sqlite)?;
    let have = versions(&tx).map_err(sqlite)?;
    check(&have)?;
    for g in groups {
        let found = have.get(g.name).copied().unwrap_or(0);
        for (i, sql) in g.migrations.iter().enumerate().skip(found as usize) {
            let version = i as u32 + 1;
            tx.execute_batch(sql)
                .and_then(|()| {
                    tx.execute(
                        "INSERT INTO schema_migrations (table_group, version, applied_at)
                         VALUES (?1, ?2, CAST(strftime('%s', 'now') AS INTEGER))",
                        rusqlite::params![g.name, version],
                    )
                })
                .map_err(|source| Error::Migration {
                    path: path.to_owned(),
                    group: g.name,
                    version,
                    source,
                })?;
        }
    }
    tx.commit().map_err(sqlite)
}

#[cfg(test)]
mod tests {
    use super::Group;
    use crate::{Db, GROUPS, bench, clients, history, samples, tests as test_records};

    /// A database that 0.4.0 wrote opens with this build: its rows stay, and the `tests`
    /// and `clients` groups can add their tables to it.
    #[test]
    fn a_0_4_0_database_takes_the_new_table_groups() {
        // What 0.4.0 released: one migration of `bench` and of `history`, none of `samples`.
        let released = |g: Group, n: usize| Group {
            migrations: &g.migrations[..n],
            ..g
        };
        let old = [
            released(bench::GROUP, 1),
            released(samples::GROUP, 0),
            released(history::GROUP, 1),
        ];
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state.db");
        let db = Db::open_with(&path, &old).unwrap();
        db.conn()
            .execute(
                "INSERT INTO history_hours (hour, model, requests) VALUES (1, 'a', 7)",
                [],
            )
            .unwrap();
        drop(db);

        let db = Db::open(&path).unwrap();
        let kept = "SELECT requests FROM history_hours WHERE model = 'a'";
        let requests = |db: &Db| -> i64 { db.conn().query_row(kept, [], |r| r.get(0)).unwrap() };
        assert_eq!(requests(&db), 7);
        drop(db);

        for new in [test_records::GROUP, clients::GROUP] {
            assert!(GROUPS.iter().any(|g| g.name == new.name), "{}", new.name);
            // The next migration of the group applies to this file.
            let mut migrations = new.migrations.to_vec();
            migrations.push("CREATE TABLE seam (n INTEGER); DROP TABLE seam");
            let next = Group {
                migrations: migrations.leak(),
                ..new
            };
            let db = Db::open_with(&path, &[next]).unwrap();
            let have = super::versions(db.conn()).unwrap();
            assert_eq!(have[new.name] as usize, next.migrations.len());
            assert_eq!(requests(&db), 7);
        }
    }
}
