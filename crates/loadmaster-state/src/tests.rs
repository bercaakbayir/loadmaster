//! Tests: what `loadmaster test` found out about a model (ADR 0040).
//!
//! One [`Record`] is one `loadmaster test` of one model. It has one [`Part`] per thing that
//! was tested (`load`, `speed`, `tools`, `output`), each with a verdict, its numbers and its
//! checks. No prompt text and no model output is stored: a check keeps its id and, when it
//! failed, the name of the failure class.

use rusqlite::{OptionalExtension, params};

use crate::{Db, Error, Group};

pub(crate) const GROUP: Group = Group {
    name: "tests",
    migrations: &["
        CREATE TABLE test_runs (
            id INTEGER PRIMARY KEY,
            at INTEGER NOT NULL,
            model TEXT NOT NULL,
            quant TEXT NOT NULL,
            path TEXT NOT NULL,
            gpu TEXT NOT NULL,
            runtime TEXT NOT NULL,
            runtime_build TEXT,
            ctx INTEGER NOT NULL,
            verdict TEXT NOT NULL
        );
        CREATE INDEX test_runs_path ON test_runs (path, at);
        CREATE TABLE test_parts (
            run_id INTEGER NOT NULL REFERENCES test_runs (id) ON DELETE CASCADE,
            part TEXT NOT NULL,
            verdict TEXT NOT NULL,
            reason TEXT,
            PRIMARY KEY (run_id, part)
        );
        CREATE TABLE test_numbers (
            run_id INTEGER NOT NULL REFERENCES test_runs (id) ON DELETE CASCADE,
            part TEXT NOT NULL,
            name TEXT NOT NULL,
            value REAL NOT NULL,
            PRIMARY KEY (run_id, part, name)
        );
        CREATE TABLE test_checks (
            run_id INTEGER NOT NULL REFERENCES test_runs (id) ON DELETE CASCADE,
            part TEXT NOT NULL,
            id TEXT NOT NULL,
            core INTEGER NOT NULL,
            outcome TEXT NOT NULL,
            detail TEXT,
            PRIMARY KEY (run_id, part, id)
        );
    "],
};

/// One `loadmaster test` of one model.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    /// When it ran, in seconds since the Unix epoch.
    pub at: i64,
    /// The model's name and quant, as `plan` prints them.
    pub model: String,
    pub quant: String,
    /// The model file, absolute. Other commands find a model's tests by it.
    pub path: String,
    pub gpu: String,
    pub runtime: String,
    pub runtime_build: Option<String>,
    /// The context size the model was started with.
    pub ctx: u32,
    /// `pass`, `partial` or `fail`: the worst of the parts.
    pub verdict: String,
    /// The parts that ran, in the order they ran.
    pub parts: Vec<Part>,
}

/// One tested part of a model.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    /// `load`, `speed`, `tools` or `output`.
    pub part: String,
    /// `pass`, `partial` or `fail`.
    pub verdict: String,
    /// Why the verdict is not `pass`.
    pub reason: Option<String>,
    /// Name and value, in the order they were given.
    pub numbers: Vec<(String, f64)>,
    pub checks: Vec<Check>,
}

/// One probe fixture.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    pub id: String,
    pub core: bool,
    /// `pass`, `fail` or `skip`.
    pub outcome: String,
    /// The failure class, or why it was skipped.
    pub detail: Option<String>,
}

impl Record {
    pub fn part(&self, name: &str) -> Option<&Part> {
        self.parts.iter().find(|p| p.part == name)
    }
}

impl Part {
    pub fn number(&self, name: &str) -> Option<f64> {
        self.numbers.iter().find(|n| n.0 == name).map(|n| n.1)
    }
}

fn sqlite(db: &Db) -> impl Fn(rusqlite::Error) -> Error + '_ {
    |source| Error::Sqlite {
        path: db.path().to_owned(),
        source,
    }
}

/// Store a record and its parts. Gives the record's id.
pub fn insert(db: &mut Db, r: &Record) -> Result<i64, Error> {
    let path = db.path().to_owned();
    let write = |db: &mut Db| -> rusqlite::Result<i64> {
        let tx = db.conn_mut().transaction()?;
        tx.execute(
            "INSERT INTO test_runs (at, model, quant, path, gpu, runtime, runtime_build, ctx,
                verdict)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                r.at,
                r.model,
                r.quant,
                r.path,
                r.gpu,
                r.runtime,
                r.runtime_build,
                r.ctx,
                r.verdict
            ],
        )?;
        let id = tx.last_insert_rowid();
        for p in &r.parts {
            tx.execute(
                "INSERT INTO test_parts (run_id, part, verdict, reason) VALUES (?1, ?2, ?3, ?4)",
                params![id, p.part, p.verdict, p.reason],
            )?;
            for (name, value) in &p.numbers {
                tx.execute(
                    "INSERT INTO test_numbers (run_id, part, name, value) VALUES (?1, ?2, ?3, ?4)",
                    params![id, p.part, name, value],
                )?;
            }
            for c in &p.checks {
                tx.execute(
                    "INSERT INTO test_checks (run_id, part, id, core, outcome, detail)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![id, p.part, c.id, c.core, c.outcome, c.detail],
                )?;
            }
        }
        tx.commit()?;
        Ok(id)
    };
    write(db).map_err(|source| Error::Sqlite { path, source })
}

fn load(db: &Db, id: i64) -> rusqlite::Result<Record> {
    let conn = db.conn();
    let mut record = conn.query_row(
        "SELECT at, model, quant, path, gpu, runtime, runtime_build, ctx, verdict
         FROM test_runs WHERE id = ?1",
        [id],
        |r| {
            Ok(Record {
                at: r.get(0)?,
                model: r.get(1)?,
                quant: r.get(2)?,
                path: r.get(3)?,
                gpu: r.get(4)?,
                runtime: r.get(5)?,
                runtime_build: r.get(6)?,
                ctx: r.get(7)?,
                verdict: r.get(8)?,
                parts: Vec::new(),
            })
        },
    )?;
    record.parts = conn
        .prepare("SELECT part, verdict, reason FROM test_parts WHERE run_id = ?1 ORDER BY rowid")?
        .query_map([id], |r| {
            Ok(Part {
                part: r.get(0)?,
                verdict: r.get(1)?,
                reason: r.get(2)?,
                numbers: Vec::new(),
                checks: Vec::new(),
            })
        })?
        .collect::<rusqlite::Result<_>>()?;
    for p in &mut record.parts {
        p.numbers = conn
            .prepare(
                "SELECT name, value FROM test_numbers WHERE run_id = ?1 AND part = ?2
                 ORDER BY rowid",
            )?
            .query_map(params![id, p.part], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        p.checks = conn
            .prepare(
                "SELECT id, core, outcome, detail FROM test_checks
                 WHERE run_id = ?1 AND part = ?2 ORDER BY rowid",
            )?
            .query_map(params![id, p.part], |r| {
                Ok(Check {
                    id: r.get(0)?,
                    core: r.get(1)?,
                    outcome: r.get(2)?,
                    detail: r.get(3)?,
                })
            })?
            .collect::<rusqlite::Result<_>>()?;
    }
    Ok(record)
}

/// The newest record of the model file at `path`.
pub fn latest(db: &Db, path: &str) -> Result<Option<Record>, Error> {
    let id: Option<i64> = db
        .conn()
        .query_row(
            "SELECT id FROM test_runs WHERE path = ?1 ORDER BY at DESC, id DESC LIMIT 1",
            [path],
            |r| r.get(0),
        )
        .optional()
        .map_err(sqlite(db))?;
    id.map(|id| load(db, id)).transpose().map_err(sqlite(db))
}

/// The newest record of the model file at `path` in which `part` ran. A later test of other
/// parts only (`--only`) does not hide it.
pub fn latest_with(db: &Db, path: &str, part: &str) -> Result<Option<Record>, Error> {
    let id: Option<i64> = db
        .conn()
        .query_row(
            "SELECT r.id FROM test_runs r JOIN test_parts p ON p.run_id = r.id
             WHERE r.path = ?1 AND p.part = ?2 ORDER BY r.at DESC, r.id DESC LIMIT 1",
            [path, part],
            |r| r.get(0),
        )
        .optional()
        .map_err(sqlite(db))?;
    id.map(|id| load(db, id)).transpose().map_err(sqlite(db))
}

#[cfg(test)]
mod stored {
    use super::*;

    fn record(at: i64, path: &str, parts: &[&str]) -> Record {
        Record {
            at,
            model: "Qwen3 8B".into(),
            quant: "Q4_K_M".into(),
            path: path.into(),
            gpu: "RTX 4090".into(),
            runtime: "llama.cpp".into(),
            runtime_build: None,
            ctx: 32768,
            verdict: "partial".into(),
            parts: parts
                .iter()
                .map(|p| Part {
                    part: (*p).into(),
                    verdict: "partial".into(),
                    reason: Some("tool_no_call".into()),
                    // Not in alphabetical order: the order is kept.
                    numbers: vec![("passed".into(), 1.0), ("checks".into(), 2.0)],
                    checks: vec![Check {
                        id: "tool.single".into(),
                        core: true,
                        outcome: "fail".into(),
                        detail: Some("tool_no_call".into()),
                    }],
                })
                .collect(),
        }
    }

    #[test]
    fn a_stored_record_reads_back_and_the_newest_wins() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("state.db");
        let old = record(100, "/m/a.gguf", &["load", "speed", "tools"]);
        let new = record(200, "/m/a.gguf", &["speed"]);
        {
            let mut db = Db::open(&file).unwrap();
            for r in [&new, &old, &record(300, "/m/b.gguf", &["load"])] {
                insert(&mut db, r).unwrap();
            }
        }
        let db = Db::open(&file).unwrap();
        assert_eq!(latest(&db, "/m/a.gguf").unwrap(), Some(new.clone()));
        assert_eq!(latest(&db, "/m/none.gguf").unwrap(), None);
        // A later `--only speed` does not hide the older tools part.
        let with = |part| latest_with(&db, "/m/a.gguf", part).unwrap();
        assert_eq!(with("tools"), Some(old));
        assert_eq!(with("speed"), Some(new));
        assert_eq!(with("output"), None);
    }
}
