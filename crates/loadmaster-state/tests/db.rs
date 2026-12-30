//! The state database on a temporary directory: migrations, and two processes at once.

use std::process::{Command, Stdio};

use loadmaster_state::{Db, Error, Group};

const V1: &str =
    "CREATE TABLE runs (id INTEGER PRIMARY KEY, writer TEXT NOT NULL, n INTEGER NOT NULL)";
const RUNS_V1: Group = Group {
    name: "runs",
    migrations: &[V1],
};
const RUNS_V2: Group = Group {
    name: "runs",
    migrations: &[V1, "ALTER TABLE runs ADD COLUMN tok_s REAL"],
};
const NOTES_V1: Group = Group {
    name: "notes",
    migrations: &["CREATE TABLE notes (id INTEGER PRIMARY KEY, text TEXT NOT NULL)"],
};

fn applied(db: &Db) -> Vec<(String, u32)> {
    db.conn()
        .prepare("SELECT table_group, version FROM schema_migrations ORDER BY 1, 2")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap()
}

#[test]
fn open_creates_the_file_in_wal_mode_with_the_built_in_groups() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nested/dir/state.db");
    let db = Db::open(&path).unwrap();
    assert_eq!(db.path(), path);
    assert!(path.is_file());
    let mode: String = db
        .conn()
        .query_row("PRAGMA journal_mode", [], |r| r.get(0))
        .unwrap();
    assert_eq!(mode, "wal");
    // Open again: nothing to migrate, and no error.
    drop(db);
    Db::open(&path).unwrap();
}

#[test]
fn migrations_run_once_in_order_and_each_group_has_its_own_numbers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("state.db");
    let db = Db::open_with(&path, &[RUNS_V1]).unwrap();
    db.conn()
        .execute("INSERT INTO runs (writer, n) VALUES ('a', 1)", [])
        .unwrap();
    assert_eq!(applied(&db), [("runs".to_owned(), 1)]);
    drop(db);

    // A newer build: one more migration for `runs`, and a new group. Version 1 of `runs`
    // does not run again (it would fail: the table exists), and the row is kept.
    let db = Db::open_with(&path, &[RUNS_V2, NOTES_V1]).unwrap();
    assert_eq!(
        applied(&db),
        [
            ("notes".to_owned(), 1),
            ("runs".to_owned(), 1),
            ("runs".to_owned(), 2)
        ]
    );
    let row: (String, Option<f64>) = db
        .conn()
        .query_row("SELECT writer, tok_s FROM runs", [], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .unwrap();
    assert_eq!(row, ("a".to_owned(), None));
    drop(db);

    // An older build must not use a file that a newer one changed.
    let err = Db::open_with(&path, &[RUNS_V1]).err().unwrap();
    assert!(
        matches!(&err, Error::Newer { group, found: 2, known: 1, .. } if group == "runs"),
        "{err}"
    );
    assert!(err.to_string().contains("newer loadmaster"), "{err}");
}

#[test]
fn a_failed_migration_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("state.db");
    let broken = Group {
        name: "runs",
        migrations: &[V1, "ALTER TABLE no_such_table ADD COLUMN x"],
    };
    let err = Db::open_with(&path, &[broken]).err().unwrap();
    assert!(
        matches!(
            err,
            Error::Migration {
                group: "runs",
                version: 2,
                ..
            }
        ),
        "{err}"
    );
    // Version 1 was rolled back with it: the good list applies from the start.
    let db = Db::open_with(&path, &[RUNS_V2]).unwrap();
    assert_eq!(applied(&db).len(), 2);
}

const CHILD_DB: &str = "LOADMASTER_STATE_TEST_CHILD_DB";
const CHILD_NAME: &str = "LOADMASTER_STATE_TEST_CHILD_NAME";
const ROWS: i64 = 200;

/// Not a test of its own: the body of each child process of
/// `two_processes_use_the_database_at_once`, which runs this test binary again with the
/// variables set. Without them it does nothing.
#[test]
fn child_writer() {
    let (Ok(path), Ok(name)) = (std::env::var(CHILD_DB), std::env::var(CHILD_NAME)) else {
        return;
    };
    // Both children open a file that does not exist yet, so they also migrate at once.
    let db = Db::open_with(path.as_ref(), &[RUNS_V2]).unwrap();
    for n in 0..ROWS {
        // One transaction per row, so the two writers take turns many times.
        db.conn()
            .execute("INSERT INTO runs (writer, n) VALUES (?1, ?2)", (&name, n))
            .unwrap();
        let _seen: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM runs", [], |r| r.get(0))
            .unwrap();
    }
}

#[test]
fn two_processes_use_the_database_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("state.db");
    let children: Vec<_> = ["first", "second"]
        .into_iter()
        .map(|name| {
            Command::new(std::env::current_exe().unwrap())
                .args(["child_writer", "--exact", "--nocapture"])
                .env(CHILD_DB, &path)
                .env(CHILD_NAME, name)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    for child in children {
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "a writer failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let db = Db::open_with(&path, &[RUNS_V2]).unwrap();
    let per_writer: Vec<(String, i64)> = db
        .conn()
        .prepare("SELECT writer, COUNT(*) FROM runs GROUP BY writer ORDER BY writer")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(
        per_writer,
        [("first".to_owned(), ROWS), ("second".to_owned(), ROWS)]
    );
    // Each migration ran once, though both processes started on an empty file.
    assert_eq!(applied(&db).len(), 2);
}
