//! The state database: one SQLite file on this machine for the numbers loadmaster measures
//! (bench results, resource samples, history). See ADR 0017.
//!
//! Measurements are different on each machine and each run, so they live here and never in
//! `models.lock`, which must stay deterministic.
//!
//! # Where the file is
//!
//! [`locate`] gives the path: the `--state-db` flag, else `$LOADMASTER_STATE_DB`, else
//! `state.db` in loadmaster's state directory (`$LOADMASTER_HOME`, else `~/.loadmaster`).
//! This crate reads no environment variable itself; the caller passes the lookup in.
//!
//! # How to add tables
//!
//! Tables are in groups. Each group has one module file ([`bench`], [`samples`],
//! [`history`], [`tests`], [`clients`]) with its own numbered migrations and the functions that read and write its
//! tables. To add or change a table, add a migration at the end of your group's list, in
//! your group's file. Do not edit a migration that was released, and do not edit another
//! group's file or this one. Groups do not share version numbers, so two groups can add
//! migrations at the same time.
//!
//! # More than one process
//!
//! The file is in WAL mode: a `loadmaster up` that writes samples and a `loadmaster bench`
//! that writes results can use it at the same time. A writer waits up to
//! [`BUSY_TIMEOUT`] for another writer.

pub mod bench;
pub mod clients;
pub mod clock;
pub mod history;
mod locate;
mod migrate;
pub mod samples;
pub mod tests;

use std::path::{Path, PathBuf};
use std::time::Duration;

pub use locate::{ENV, FILE_NAME, locate};
pub use migrate::Group;
pub use rusqlite;
use rusqlite::Connection;

/// How long a write waits for another process's write before it fails.
pub const BUSY_TIMEOUT: Duration = Duration::from_secs(5);

/// Every table group. A new group is one module file and one line here.
const GROUPS: &[Group] = &[
    bench::GROUP,
    samples::GROUP,
    history::GROUP,
    tests::GROUP,
    clients::GROUP,
];

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(
        "cannot tell where the state database is: set $LOADMASTER_STATE_DB or $LOADMASTER_HOME, or pass --state-db"
    )]
    NoHome,
    #[error("state database {}: {source}", path.display())]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("state database {}: {source}", path.display())]
    Sqlite {
        path: PathBuf,
        source: rusqlite::Error,
    },
    #[error(
        "state database {}: its `{group}` tables are at version {found}, but this loadmaster knows only version {known}; a newer loadmaster wrote the file, so update loadmaster or point --state-db at another file",
        path.display()
    )]
    Newer {
        path: PathBuf,
        group: String,
        found: u32,
        known: u32,
    },
    #[error(
        "state database {}: migration {version} of `{group}` failed: {source}",
        path.display()
    )]
    Migration {
        path: PathBuf,
        group: &'static str,
        version: u32,
        source: rusqlite::Error,
    },
}

/// An open state database, with every group's tables at the version this build knows.
pub struct Db {
    conn: Connection,
    path: PathBuf,
}

impl Db {
    /// Open the file at `path` (see [`locate`]), creating it and its directory if needed,
    /// and apply the migrations it does not have yet.
    pub fn open(path: &Path) -> Result<Db, Error> {
        Self::open_with(path, GROUPS)
    }

    /// [`Db::open`] with the caller's table groups. For tests of this crate.
    #[doc(hidden)]
    pub fn open_with(path: &Path, groups: &[Group]) -> Result<Db, Error> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|source| Error::Io {
                path: path.to_owned(),
                source,
            })?;
        }
        let sqlite = |source| Error::Sqlite {
            path: path.to_owned(),
            source,
        };
        let conn = Connection::open(path).map_err(sqlite)?;
        // The timeout comes first: the statements after it can meet another process.
        conn.busy_timeout(BUSY_TIMEOUT).map_err(sqlite)?;
        // WAL: readers do not block the writer, and the writer does not block readers.
        // NORMAL is the usual pair for WAL: safe against a crash of loadmaster, and a power
        // cut can lose only the last transactions, never corrupt the file.
        // SQLite does not wait on the busy timeout when two processes switch a new file to
        // WAL at once: the loser gets SQLITE_BUSY at once. So wait here.
        let start = std::time::Instant::now();
        loop {
            match conn.pragma_update(None, "journal_mode", "WAL") {
                Err(e)
                    if e.sqlite_error_code() == Some(rusqlite::ErrorCode::DatabaseBusy)
                        && start.elapsed() < BUSY_TIMEOUT =>
                {
                    std::thread::sleep(Duration::from_millis(10));
                }
                r => break r.map_err(sqlite)?,
            }
        }
        conn.pragma_update(None, "synchronous", "NORMAL")
            .map_err(sqlite)?;
        conn.pragma_update(None, "foreign_keys", true)
            .map_err(sqlite)?;
        migrate::run(&conn, path, groups)?;
        Ok(Db {
            conn,
            path: path.to_owned(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The connection, for a group's own queries.
    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    /// The connection, for a group's own transactions.
    pub fn conn_mut(&mut self) -> &mut Connection {
        &mut self.conn
    }
}
