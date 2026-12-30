//! Bench results: what `loadmaster bench` measured for a model on this machine (ADR 0018).
//!
//! One [`Run`] is one `loadmaster bench` of one model. It has one [`Row`] per context size
//! and prompt. A row names its prompt by id (`short`, `long`); no prompt text and no model
//! output is stored.

use rusqlite::{OptionalExtension, params};

use crate::{Db, Error, Group};

pub(crate) const GROUP: Group = Group {
    name: "bench",
    migrations: &["
        CREATE TABLE bench_runs (
            id INTEGER PRIMARY KEY,
            at INTEGER NOT NULL,
            model TEXT NOT NULL,
            quant TEXT NOT NULL,
            path TEXT NOT NULL,
            gpu TEXT NOT NULL,
            runtime TEXT NOT NULL,
            runtime_build TEXT,
            prompt_set INTEGER NOT NULL,
            prompt_digest TEXT NOT NULL,
            repeat INTEGER NOT NULL
        );
        CREATE INDEX bench_runs_path ON bench_runs (path, at);
        CREATE TABLE bench_results (
            run_id INTEGER NOT NULL REFERENCES bench_runs (id) ON DELETE CASCADE,
            ctx INTEGER NOT NULL,
            prompt TEXT NOT NULL,
            load_ms INTEGER NOT NULL,
            planned_gpu_bytes INTEGER NOT NULL,
            estimate_lo_x10 INTEGER,
            estimate_hi_x10 INTEGER,
            ttft_ms REAL NOT NULL,
            prompt_tokens INTEGER,
            gen_tokens INTEGER,
            prompt_tok_s REAL,
            gen_tok_s REAL,
            source TEXT NOT NULL,
            PRIMARY KEY (run_id, ctx, prompt)
        );
    "],
};

/// One `loadmaster bench` of one model.
#[derive(Debug, Clone, PartialEq)]
pub struct Run {
    /// When it ran, in seconds since the Unix epoch.
    pub at: i64,
    /// The model's name and quant, as `plan` prints them.
    pub model: String,
    pub quant: String,
    /// The model file. Other commands find a model's results by it.
    pub path: String,
    pub gpu: String,
    pub runtime: String,
    pub runtime_build: Option<String>,
    /// The version and the BLAKE3 digest of the prompt set that was measured.
    pub prompt_set: u32,
    pub prompt_digest: String,
    /// Timed requests per prompt; each number is their median.
    pub repeat: u32,
    pub rows: Vec<Row>,
}

/// One prompt at one context size.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub ctx: u32,
    /// The prompt's id in the prompt set, never its text.
    pub prompt: String,
    /// From the start of the runtime to ready, at this context size.
    pub load_ms: u64,
    /// The planner's GPU footprint at this context size.
    pub planned_gpu_bytes: u64,
    /// The planner's speed estimate in tok/s x10, low and high; `None` when it had none.
    pub estimate_x10: Option<(u32, u32)>,
    pub ttft_ms: f64,
    pub prompt_tokens: Option<u64>,
    pub gen_tokens: Option<u64>,
    pub prompt_tok_s: Option<f64>,
    pub gen_tok_s: Option<f64>,
    /// How the speeds were measured: `backend`, `wall_clock` or `chunks`.
    pub source: String,
}

fn sqlite(db: &Db) -> impl Fn(rusqlite::Error) -> Error + '_ {
    |source| Error::Sqlite {
        path: db.path().to_owned(),
        source,
    }
}

/// Store a run and its rows. Gives the run's id.
pub fn insert(db: &mut Db, run: &Run) -> Result<i64, Error> {
    let path = db.path().to_owned();
    let sqlite = |source| Error::Sqlite {
        path: path.clone(),
        source,
    };
    let tx = db.conn_mut().transaction().map_err(sqlite)?;
    tx.execute(
        "INSERT INTO bench_runs (at, model, quant, path, gpu, runtime, runtime_build,
            prompt_set, prompt_digest, repeat)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
        params![
            run.at,
            run.model,
            run.quant,
            run.path,
            run.gpu,
            run.runtime,
            run.runtime_build,
            run.prompt_set,
            run.prompt_digest,
            run.repeat
        ],
    )
    .map_err(sqlite)?;
    let id = tx.last_insert_rowid();
    for r in &run.rows {
        tx.execute(
            "INSERT INTO bench_results (run_id, ctx, prompt, load_ms, planned_gpu_bytes,
                estimate_lo_x10, estimate_hi_x10, ttft_ms, prompt_tokens, gen_tokens,
                prompt_tok_s, gen_tok_s, source)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                id,
                r.ctx,
                r.prompt,
                r.load_ms as i64,
                r.planned_gpu_bytes as i64,
                r.estimate_x10.map(|e| e.0),
                r.estimate_x10.map(|e| e.1),
                r.ttft_ms,
                r.prompt_tokens.map(|n| n as i64),
                r.gen_tokens.map(|n| n as i64),
                r.prompt_tok_s,
                r.gen_tok_s,
                r.source
            ],
        )
        .map_err(sqlite)?;
    }
    tx.commit().map_err(sqlite)?;
    Ok(id)
}

fn load(db: &Db, id: i64) -> Result<Option<Run>, Error> {
    let conn = db.conn();
    let run = conn
        .query_row(
            "SELECT at, model, quant, path, gpu, runtime, runtime_build, prompt_set,
                prompt_digest, repeat
             FROM bench_runs WHERE id = ?1",
            [id],
            |r| {
                Ok(Run {
                    at: r.get(0)?,
                    model: r.get(1)?,
                    quant: r.get(2)?,
                    path: r.get(3)?,
                    gpu: r.get(4)?,
                    runtime: r.get(5)?,
                    runtime_build: r.get(6)?,
                    prompt_set: r.get(7)?,
                    prompt_digest: r.get(8)?,
                    repeat: r.get(9)?,
                    rows: Vec::new(),
                })
            },
        )
        .optional()
        .map_err(sqlite(db))?;
    let Some(mut run) = run else {
        return Ok(None);
    };
    // Rows in the order they were measured.
    run.rows = conn
        .prepare(
            "SELECT ctx, prompt, load_ms, planned_gpu_bytes, estimate_lo_x10,
                estimate_hi_x10, ttft_ms, prompt_tokens, gen_tokens, prompt_tok_s,
                gen_tok_s, source
             FROM bench_results WHERE run_id = ?1 ORDER BY rowid",
        )
        .and_then(|mut s| {
            s.query_map([id], |r| {
                let u = |i| r.get::<_, Option<i64>>(i).map(|n| n.map(|n| n as u64));
                Ok(Row {
                    ctx: r.get(0)?,
                    prompt: r.get(1)?,
                    load_ms: r.get::<_, i64>(2)? as u64,
                    planned_gpu_bytes: r.get::<_, i64>(3)? as u64,
                    estimate_x10: r.get::<_, Option<u32>>(4)?.zip(r.get::<_, Option<u32>>(5)?),
                    ttft_ms: r.get(6)?,
                    prompt_tokens: u(7)?,
                    gen_tokens: u(8)?,
                    prompt_tok_s: r.get(9)?,
                    gen_tok_s: r.get(10)?,
                    source: r.get(11)?,
                })
            })?
            .collect()
        })
        .map_err(sqlite(db))?;
    Ok(Some(run))
}

/// The newest run of the model file at `path`.
pub fn latest(db: &Db, path: &str) -> Result<Option<Run>, Error> {
    let id: Option<i64> = db
        .conn()
        .query_row(
            "SELECT id FROM bench_runs WHERE path = ?1 ORDER BY at DESC, id DESC LIMIT 1",
            [path],
            |r| r.get(0),
        )
        .optional()
        .map_err(sqlite(db))?;
    match id {
        Some(id) => load(db, id),
        None => Ok(None),
    }
}

/// Every run, newest first, at most `limit`.
pub fn runs(db: &Db, limit: u32) -> Result<Vec<Run>, Error> {
    let ids: Vec<i64> = db
        .conn()
        .prepare("SELECT id FROM bench_runs ORDER BY at DESC, id DESC LIMIT ?1")
        .and_then(|mut s| s.query_map([limit], |r| r.get(0))?.collect())
        .map_err(sqlite(db))?;
    let mut out = Vec::new();
    for id in ids {
        out.extend(load(db, id)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(at: i64, path: &str, tg: f64) -> Run {
        let row = |ctx, prompt: &str| Row {
            ctx,
            prompt: prompt.into(),
            load_ms: 1200,
            planned_gpu_bytes: 6 << 30,
            estimate_x10: Some((950, 1500)),
            ttft_ms: 35.5,
            prompt_tokens: Some(24),
            gen_tokens: Some(128),
            prompt_tok_s: None,
            gen_tok_s: Some(tg),
            source: "backend".into(),
        };
        Run {
            at,
            model: "Qwen3 8B".into(),
            quant: "Q4_K_M".into(),
            path: path.into(),
            gpu: "RTX 4090".into(),
            runtime: "llama.cpp".into(),
            runtime_build: Some("b6700".into()),
            prompt_set: 1,
            prompt_digest: "abc".into(),
            repeat: 3,
            rows: vec![row(4096, "short"), row(4096, "long"), row(8192, "short")],
        }
    }

    #[test]
    fn a_stored_run_reads_back_and_survives_a_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("state.db");
        let (old, new, other) = (
            run(100, "/m/a.gguf", 40.0),
            run(200, "/m/a.gguf", 41.2),
            run(300, "/m/b.gguf", 9.0),
        );
        {
            let mut db = Db::open(&file).unwrap();
            for r in [&old, &new, &other] {
                insert(&mut db, r).unwrap();
            }
        }
        let db = Db::open(&file).unwrap();
        assert_eq!(latest(&db, "/m/a.gguf").unwrap(), Some(new.clone()));
        assert_eq!(latest(&db, "/m/none.gguf").unwrap(), None);
        assert_eq!(runs(&db, 2).unwrap(), vec![other, new]);
    }

    #[test]
    fn the_tables_have_no_column_for_text() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("state.db")).unwrap();
        let columns: Vec<String> = db
            .conn()
            .prepare(
                "SELECT m.name || '.' || p.name FROM sqlite_master m, pragma_table_info(m.name) p
                 WHERE m.type = 'table' AND m.name LIKE 'bench_%' AND p.type = 'TEXT'
                 ORDER BY 1",
            )
            .and_then(|mut s| s.query_map([], |r| r.get(0))?.collect())
            .unwrap();
        // `prompt` is the prompt's id. Nothing holds a prompt's text or a response.
        assert_eq!(
            columns,
            [
                "bench_results.prompt",
                "bench_results.source",
                "bench_runs.gpu",
                "bench_runs.model",
                "bench_runs.path",
                "bench_runs.prompt_digest",
                "bench_runs.quant",
                "bench_runs.runtime",
                "bench_runs.runtime_build",
            ]
        );
    }
}
