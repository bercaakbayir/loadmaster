//! History: what each model was used for and what it cost the machine over time, which
//! `loadmaster history` shows (ADR 0021).
//!
//! Four tables, all written by the running server in [`record`]:
//!
//! - `history_samples`: raw resource samples, one per model about every 10 seconds while
//!   it is loaded. Kept for [`RAW_KEEP`].
//! - `history_hours`: one row per model and hour, kept up to date with every batch: time
//!   loaded, requests, tokens, and the sum, maximum and count of each resource number.
//!   Kept for [`HOURS_KEEP`]. This is the roll-up; a raw sample is in it from the moment it
//!   is stored.
//! - `history_events`: loads, unloads and evictions with their time. Kept for
//!   [`HOURS_KEEP`].
//!
//! - `history_last_used`: the time of each model's last request. One row per model, and
//!   never deleted, so a model that was used before the hour rows begin is not "never
//!   used".
//!
//! The model named [`TOTAL`] holds the resource numbers of all loaded models together.
//!
//! No table has a column for a prompt or a response. The only text is a model's name and
//! an event's kind.

use std::collections::HashMap;

use rusqlite::{Connection, params};

use crate::{Db, Error, Group};

/// The pseudo model whose samples are the sum over all loaded models. Not a name a
/// lockfile entry can have.
pub const TOTAL: &str = "";
/// Raw samples older than this are deleted. Their hour rows stay.
pub const RAW_KEEP: i64 = 24 * 3600;
/// Hour rows and events older than this are deleted.
pub const HOURS_KEEP: i64 = 90 * 24 * 3600;

pub(crate) const GROUP: Group = Group {
    name: "history",
    migrations: &[
        "
        CREATE TABLE history_samples (
            at INTEGER NOT NULL,
            model TEXT NOT NULL,
            memory_bytes INTEGER,
            gpu_memory_bytes INTEGER,
            cpu_percent REAL,
            gpu_percent REAL,
            planned_bytes INTEGER NOT NULL,
            tok_s REAL,
            PRIMARY KEY (model, at)
        ) WITHOUT ROWID;
        CREATE INDEX history_samples_at ON history_samples (at);
        CREATE TABLE history_hours (
            hour INTEGER NOT NULL,
            model TEXT NOT NULL,
            loaded_seconds REAL NOT NULL DEFAULT 0,
            requests INTEGER NOT NULL DEFAULT 0,
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            gen_tokens INTEGER NOT NULL DEFAULT 0,
            gen_seconds REAL NOT NULL DEFAULT 0,
            timed_tokens INTEGER NOT NULL DEFAULT 0,
            ttft_seconds REAL NOT NULL DEFAULT 0,
            ttft_count INTEGER NOT NULL DEFAULT 0,
            samples INTEGER NOT NULL DEFAULT 0,
            planned_bytes INTEGER NOT NULL DEFAULT 0,
            memory_sum REAL NOT NULL DEFAULT 0,
            memory_max REAL,
            memory_n INTEGER NOT NULL DEFAULT 0,
            gpu_memory_sum REAL NOT NULL DEFAULT 0,
            gpu_memory_max REAL,
            gpu_memory_n INTEGER NOT NULL DEFAULT 0,
            cpu_sum REAL NOT NULL DEFAULT 0,
            cpu_max REAL,
            cpu_n INTEGER NOT NULL DEFAULT 0,
            gpu_sum REAL NOT NULL DEFAULT 0,
            gpu_max REAL,
            gpu_n INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (model, hour)
        ) WITHOUT ROWID;
        CREATE INDEX history_hours_hour ON history_hours (hour);
        CREATE TABLE history_events (
            id INTEGER PRIMARY KEY,
            at INTEGER NOT NULL,
            model TEXT NOT NULL,
            kind TEXT NOT NULL,
            load_ms INTEGER,
            planned_bytes INTEGER
        );
        CREATE INDEX history_events_at ON history_events (at);
    ",
        "
        CREATE TABLE history_last_used (
            model TEXT PRIMARY KEY,
            at INTEGER NOT NULL
        ) WITHOUT ROWID;
        INSERT INTO history_last_used (model, at)
            SELECT model, MAX(hour) FROM history_hours
            WHERE requests > 0 AND model != '' GROUP BY model;
    ",
    ],
};

/// What one model's processes used at one moment. `None` is unknown.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub model: String,
    pub memory_bytes: Option<u64>,
    pub gpu_memory_bytes: Option<u64>,
    pub cpu_percent: Option<f64>,
    pub gpu_percent: Option<f64>,
    /// The planner's footprint for the model.
    pub planned_bytes: u64,
    /// The live generation speed at that moment, when it was generating.
    pub tok_s: Option<f64>,
}

/// What one model served since the batch before.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Usage {
    pub model: String,
    pub loaded_seconds: f64,
    pub requests: u64,
    pub prompt_tokens: u64,
    pub gen_tokens: u64,
    /// Seconds of generation, and the tokens generated in them (their ratio is tok/s).
    pub gen_seconds: f64,
    pub timed_tokens: u64,
    /// Total time to the first token, and how many responses it is the total of.
    pub ttft_seconds: f64,
    pub ttft_count: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    Load,
    Unload,
    Evict,
}

impl EventKind {
    pub fn as_str(self) -> &'static str {
        match self {
            EventKind::Load => "load",
            EventKind::Unload => "unload",
            EventKind::Evict => "evict",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "load" => EventKind::Load,
            "unload" => EventKind::Unload,
            "evict" => EventKind::Evict,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    /// Seconds since the Unix epoch.
    pub at: i64,
    pub model: String,
    pub kind: EventKind,
    /// For a load: how long it took.
    pub load_ms: Option<u64>,
    /// For a load: the planner's footprint.
    pub planned_bytes: Option<u64>,
}

/// What the server stores in one write.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Batch {
    /// When the samples were taken, in seconds since the Unix epoch.
    pub at: i64,
    pub samples: Vec<Sample>,
    pub usage: Vec<Usage>,
    pub events: Vec<Event>,
}

impl Batch {
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty() && self.usage.is_empty() && self.events.is_empty()
    }
}

/// The sum, the maximum and the count of one resource number.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Stat {
    sum: f64,
    pub max: Option<f64>,
    pub n: u64,
}

impl Stat {
    /// The mean of the samples; `None` when the number was never known.
    pub fn mean(&self) -> Option<f64> {
        (self.n > 0).then_some(self.sum / self.n as f64)
    }
}

/// One model over a time range, or one hour of it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Summary {
    pub model: String,
    /// The first and the last hour with data, as the hour's start in Unix seconds.
    pub first_hour: i64,
    pub last_hour: i64,
    pub loaded_seconds: f64,
    pub requests: u64,
    pub prompt_tokens: u64,
    pub gen_tokens: u64,
    pub gen_seconds: f64,
    pub timed_tokens: u64,
    pub ttft_seconds: f64,
    pub ttft_count: u64,
    pub loads: u64,
    pub unloads: u64,
    pub evictions: u64,
    /// The total load time, and how many loads it is the total of.
    pub load_ms: u64,
    pub timed_loads: u64,
    /// Resource samples in the range, and the largest planned footprint in it.
    pub samples: u64,
    pub planned_bytes: u64,
    pub memory: Stat,
    pub gpu_memory: Stat,
    pub cpu: Stat,
    pub gpu: Stat,
}

impl Summary {
    /// Mean generation speed: tokens over seconds of generation.
    pub fn tok_s(&self) -> Option<f64> {
        (self.gen_seconds > 0.0).then_some(self.timed_tokens as f64 / self.gen_seconds)
    }

    pub fn ttft_ms(&self) -> Option<f64> {
        (self.ttft_count > 0).then_some(self.ttft_seconds / self.ttft_count as f64 * 1000.0)
    }

    pub fn load_seconds(&self) -> Option<f64> {
        (self.timed_loads > 0).then_some(self.load_ms as f64 / self.timed_loads as f64 / 1000.0)
    }
}

/// The start of the hour that `at` is in.
pub fn hour_of(at: i64) -> i64 {
    at.div_euclid(3600) * 3600
}

fn sqlite(db: &Db) -> impl Fn(rusqlite::Error) -> Error + '_ {
    |source| Error::Sqlite {
        path: db.path().to_owned(),
        source,
    }
}

fn write(tx: &Connection, batch: &Batch) -> rusqlite::Result<()> {
    let hour = hour_of(batch.at);
    for s in &batch.samples {
        if s.model != TOTAL {
            tx.execute(
                "INSERT OR REPLACE INTO history_samples (at, model, memory_bytes,
                    gpu_memory_bytes, cpu_percent, gpu_percent, planned_bytes, tok_s)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    batch.at,
                    s.model,
                    s.memory_bytes.map(|v| v as i64),
                    s.gpu_memory_bytes.map(|v| v as i64),
                    s.cpu_percent,
                    s.gpu_percent,
                    s.planned_bytes as i64,
                    s.tok_s
                ],
            )?;
        }
        // The roll-up: each number adds to its sum and count, and raises its maximum.
        // `MAX(a, b)` is NULL when either is, so the known one is kept.
        let n = |v: Option<f64>| i64::from(v.is_some());
        let (memory, gpu_memory) = (
            s.memory_bytes.map(|v| v as f64),
            s.gpu_memory_bytes.map(|v| v as f64),
        );
        tx.execute(
            "INSERT INTO history_hours (hour, model, samples, planned_bytes,
                memory_sum, memory_max, memory_n, gpu_memory_sum, gpu_memory_max, gpu_memory_n,
                cpu_sum, cpu_max, cpu_n, gpu_sum, gpu_max, gpu_n)
             VALUES (?1, ?2, 1, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
             ON CONFLICT (model, hour) DO UPDATE SET
                samples = samples + 1,
                planned_bytes = MAX(planned_bytes, excluded.planned_bytes),
                memory_sum = memory_sum + excluded.memory_sum,
                memory_max = COALESCE(MAX(memory_max, excluded.memory_max), memory_max, excluded.memory_max),
                memory_n = memory_n + excluded.memory_n,
                gpu_memory_sum = gpu_memory_sum + excluded.gpu_memory_sum,
                gpu_memory_max = COALESCE(MAX(gpu_memory_max, excluded.gpu_memory_max), gpu_memory_max, excluded.gpu_memory_max),
                gpu_memory_n = gpu_memory_n + excluded.gpu_memory_n,
                cpu_sum = cpu_sum + excluded.cpu_sum,
                cpu_max = COALESCE(MAX(cpu_max, excluded.cpu_max), cpu_max, excluded.cpu_max),
                cpu_n = cpu_n + excluded.cpu_n,
                gpu_sum = gpu_sum + excluded.gpu_sum,
                gpu_max = COALESCE(MAX(gpu_max, excluded.gpu_max), gpu_max, excluded.gpu_max),
                gpu_n = gpu_n + excluded.gpu_n",
            params![
                hour,
                s.model,
                s.planned_bytes as i64,
                memory.unwrap_or(0.0),
                memory,
                n(memory),
                gpu_memory.unwrap_or(0.0),
                gpu_memory,
                n(gpu_memory),
                s.cpu_percent.unwrap_or(0.0),
                s.cpu_percent,
                n(s.cpu_percent),
                s.gpu_percent.unwrap_or(0.0),
                s.gpu_percent,
                n(s.gpu_percent),
            ],
        )?;
    }
    for u in &batch.usage {
        tx.execute(
            "INSERT INTO history_hours (hour, model, loaded_seconds, requests, prompt_tokens,
                gen_tokens, gen_seconds, timed_tokens, ttft_seconds, ttft_count)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT (model, hour) DO UPDATE SET
                loaded_seconds = loaded_seconds + excluded.loaded_seconds,
                requests = requests + excluded.requests,
                prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                gen_tokens = gen_tokens + excluded.gen_tokens,
                gen_seconds = gen_seconds + excluded.gen_seconds,
                timed_tokens = timed_tokens + excluded.timed_tokens,
                ttft_seconds = ttft_seconds + excluded.ttft_seconds,
                ttft_count = ttft_count + excluded.ttft_count",
            params![
                hour,
                u.model,
                u.loaded_seconds,
                u.requests as i64,
                u.prompt_tokens as i64,
                u.gen_tokens as i64,
                u.gen_seconds,
                u.timed_tokens as i64,
                u.ttft_seconds,
                u.ttft_count as i64
            ],
        )?;
        if u.requests > 0 {
            tx.execute(
                "INSERT INTO history_last_used (model, at) VALUES (?1, ?2)
                 ON CONFLICT (model) DO UPDATE SET at = MAX(at, excluded.at)",
                params![u.model, batch.at],
            )?;
        }
    }
    for e in &batch.events {
        tx.execute(
            "INSERT INTO history_events (at, model, kind, load_ms, planned_bytes)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                e.at,
                e.model,
                e.kind.as_str(),
                e.load_ms.map(|v| v as i64),
                e.planned_bytes.map(|v| v as i64)
            ],
        )?;
    }
    Ok(())
}

/// Store one batch, in one transaction.
pub fn record(db: &mut Db, batch: &Batch) -> Result<(), Error> {
    let path = db.path().to_owned();
    let sqlite = |source| Error::Sqlite {
        path: path.clone(),
        source,
    };
    let tx = db.conn_mut().transaction().map_err(sqlite)?;
    write(&tx, batch).map_err(sqlite)?;
    tx.commit().map_err(sqlite)
}

/// The retention rule: delete raw samples older than [`RAW_KEEP`], and hour rows, those
/// per project (ADR 0037) and events older than [`HOURS_KEEP`], counted back from `now`. Gives the rows deleted.
pub fn prune(db: &mut Db, now: i64) -> Result<usize, Error> {
    let conn = db.conn();
    let mut deleted = crate::clients::prune(db, hour_of(now - HOURS_KEEP))?;
    for (sql, before) in [
        ("DELETE FROM history_samples WHERE at < ?1", now - RAW_KEEP),
        (
            "DELETE FROM history_hours WHERE hour < ?1",
            hour_of(now - HOURS_KEEP),
        ),
        ("DELETE FROM history_events WHERE at < ?1", now - HOURS_KEEP),
    ] {
        deleted += conn.execute(sql, [before]).map_err(sqlite(db))?;
    }
    Ok(deleted)
}

/// When each model served its last request, in Unix seconds. A model that is not in it
/// never served one while a server recorded.
pub fn last_used(db: &Db) -> Result<HashMap<String, i64>, Error> {
    db.conn()
        .prepare("SELECT model, at FROM history_last_used")
        .and_then(|mut s| s.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect())
        .map_err(sqlite(db))
}

/// The oldest thing that the history still knows, in Unix seconds. `None`: nothing recorded.
pub fn known_since(db: &Db) -> Result<Option<i64>, Error> {
    db.conn()
        .query_row(
            "SELECT MIN(at) FROM (SELECT MIN(hour) AS at FROM history_hours
             UNION ALL SELECT MIN(at) FROM history_last_used)",
            [],
            |r| r.get(0),
        )
        .map_err(sqlite(db))
}

const HOUR_COLUMNS: &str = "SUM(loaded_seconds), SUM(requests), SUM(prompt_tokens),
    SUM(gen_tokens), SUM(gen_seconds), SUM(timed_tokens), SUM(ttft_seconds), SUM(ttft_count),
    SUM(samples), MAX(planned_bytes),
    SUM(memory_sum), MAX(memory_max), SUM(memory_n),
    SUM(gpu_memory_sum), MAX(gpu_memory_max), SUM(gpu_memory_n),
    SUM(cpu_sum), MAX(cpu_max), SUM(cpu_n),
    SUM(gpu_sum), MAX(gpu_max), SUM(gpu_n),
    MIN(hour), MAX(hour)";

/// A [`Summary`] from a row of `model` then [`HOUR_COLUMNS`].
fn summary_of(r: &rusqlite::Row) -> rusqlite::Result<Summary> {
    let u = |i: usize| r.get::<_, i64>(i).map(|v| v.max(0) as u64);
    let stat = |i: usize| -> rusqlite::Result<Stat> {
        Ok(Stat {
            sum: r.get(i)?,
            max: r.get(i + 1)?,
            n: u(i + 2)?,
        })
    };
    Ok(Summary {
        model: r.get(0)?,
        loaded_seconds: r.get(1)?,
        requests: u(2)?,
        prompt_tokens: u(3)?,
        gen_tokens: u(4)?,
        gen_seconds: r.get(5)?,
        timed_tokens: u(6)?,
        ttft_seconds: r.get(7)?,
        ttft_count: u(8)?,
        samples: u(9)?,
        planned_bytes: u(10)?,
        memory: stat(11)?,
        gpu_memory: stat(14)?,
        cpu: stat(17)?,
        gpu: stat(20)?,
        first_hour: r.get(23)?,
        last_hour: r.get(24)?,
        ..Summary::default()
    })
}

/// One [`Summary`] per model with data from `since` to `until` (Unix seconds; the range
/// is widened to whole hours), in name order, [`TOTAL`] first. The total's usage is the
/// sum over the models, and its resource numbers are those of all loaded models together.
pub fn summaries(db: &Db, since: i64, until: i64) -> Result<Vec<Summary>, Error> {
    let conn = db.conn();
    let mut out: Vec<Summary> = conn
        .prepare(&format!(
            "SELECT model, {HOUR_COLUMNS} FROM history_hours
             WHERE hour >= ?1 AND hour <= ?2 GROUP BY model ORDER BY model"
        ))
        .and_then(|mut s| s.query_map([hour_of(since), until], summary_of)?.collect())
        .map_err(sqlite(db))?;
    // Events have exact times; count them in the same whole hours.
    let events: Vec<(String, String, i64, i64, i64)> = conn
        .prepare(
            "SELECT model, kind, COUNT(*), COALESCE(SUM(load_ms), 0), COUNT(load_ms)
             FROM history_events WHERE at >= ?1 AND at < ?2 GROUP BY model, kind",
        )
        .and_then(|mut s| {
            s.query_map([hour_of(since), hour_of(until) + 3600], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
            })?
            .collect()
        })
        .map_err(sqlite(db))?;
    for (model, kind, count, load_ms, timed) in events {
        let Some(s) = out.iter_mut().find(|s| s.model == model) else {
            continue;
        };
        match EventKind::parse(&kind) {
            Some(EventKind::Load) => {
                s.loads = count as u64;
                s.load_ms = load_ms as u64;
                s.timed_loads = timed as u64;
            }
            Some(EventKind::Unload) => s.unloads = count as u64,
            Some(EventKind::Evict) => s.evictions = count as u64,
            None => {}
        }
    }
    if out.iter().any(|s| s.model != TOTAL) {
        let mut total = match out.iter().position(|s| s.model == TOTAL) {
            Some(i) => out.remove(i),
            None => Summary::default(),
        };
        for s in &out {
            total.loaded_seconds += s.loaded_seconds;
            total.requests += s.requests;
            total.prompt_tokens += s.prompt_tokens;
            total.gen_tokens += s.gen_tokens;
            total.gen_seconds += s.gen_seconds;
            total.timed_tokens += s.timed_tokens;
            total.ttft_seconds += s.ttft_seconds;
            total.ttft_count += s.ttft_count;
            total.loads += s.loads;
            total.unloads += s.unloads;
            total.evictions += s.evictions;
            total.load_ms += s.load_ms;
            total.timed_loads += s.timed_loads;
        }
        total.first_hour = out.iter().map(|s| s.first_hour).min().unwrap_or(0);
        total.last_hour = out.iter().map(|s| s.last_hour).max().unwrap_or(0);
        out.insert(0, total);
    }
    Ok(out)
}

/// One model from `since` to `until` in steps of `step` seconds (3600 or a multiple of
/// it), oldest first: the same numbers as a [`Summary`], one per step that has data, with
/// no event counts.
pub fn periods(
    db: &Db,
    model: &str,
    since: i64,
    until: i64,
    step: i64,
) -> Result<Vec<Summary>, Error> {
    db.conn()
        .prepare(&format!(
            "SELECT model, {HOUR_COLUMNS} FROM history_hours
             WHERE model = ?1 AND hour >= ?2 AND hour <= ?3 GROUP BY hour / ?4 ORDER BY hour"
        ))
        .and_then(|mut s| {
            s.query_map(params![model, hour_of(since), until, step], summary_of)?
                .collect()
        })
        .map_err(sqlite(db))
}

/// One model's raw samples from `since` to `until` with their times, oldest first. They
/// go back at most [`RAW_KEEP`].
pub fn samples(db: &Db, model: &str, since: i64, until: i64) -> Result<Vec<(i64, Sample)>, Error> {
    db.conn()
        .prepare(
            "SELECT at, model, memory_bytes, gpu_memory_bytes, cpu_percent, gpu_percent,
                planned_bytes, tok_s
             FROM history_samples WHERE model = ?1 AND at >= ?2 AND at <= ?3 ORDER BY at",
        )
        .and_then(|mut s| {
            s.query_map(params![model, since, until], |r| {
                let u = |i| r.get::<_, Option<i64>>(i).map(|v| v.map(|v| v as u64));
                Ok((
                    r.get(0)?,
                    Sample {
                        model: r.get(1)?,
                        memory_bytes: u(2)?,
                        gpu_memory_bytes: u(3)?,
                        cpu_percent: r.get(4)?,
                        gpu_percent: r.get(5)?,
                        planned_bytes: r.get::<_, i64>(6)? as u64,
                        tok_s: r.get(7)?,
                    },
                ))
            })?
            .collect()
        })
        .map_err(sqlite(db))
}

/// One model's events from `since` to `until`, oldest first.
pub fn events(db: &Db, model: &str, since: i64, until: i64) -> Result<Vec<Event>, Error> {
    db.conn()
        .prepare(
            "SELECT at, model, kind, load_ms, planned_bytes FROM history_events
             WHERE model = ?1 AND at >= ?2 AND at <= ?3 ORDER BY at, id",
        )
        .and_then(|mut s| {
            s.query_map(params![model, since, until], |r| {
                Ok(Event {
                    at: r.get(0)?,
                    model: r.get(1)?,
                    kind: EventKind::parse(&r.get::<_, String>(2)?).unwrap_or(EventKind::Unload),
                    load_ms: r.get::<_, Option<i64>>(3)?.map(|v| v as u64),
                    planned_bytes: r.get::<_, Option<i64>>(4)?.map(|v| v as u64),
                })
            })?
            .collect()
        })
        .map_err(sqlite(db))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    /// 2026-12-22 10:00:00 UTC, the start of an hour.
    const T0: i64 = 1_797_933_600;

    fn db() -> (tempfile::TempDir, Db) {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("state.db")).unwrap();
        (dir, db)
    }

    fn sample(model: &str, memory_gib: u64, cpu: Option<f64>) -> Sample {
        Sample {
            model: model.into(),
            memory_bytes: Some(memory_gib * GIB),
            gpu_memory_bytes: None,
            cpu_percent: cpu,
            gpu_percent: None,
            planned_bytes: 6 * GIB,
            tok_s: None,
        }
    }

    fn usage(model: &str, requests: u64, gen_tokens: u64, gen_seconds: f64) -> Usage {
        Usage {
            model: model.into(),
            loaded_seconds: 10.0,
            requests,
            prompt_tokens: requests * 100,
            gen_tokens,
            gen_seconds,
            timed_tokens: gen_tokens,
            ttft_seconds: 0.04 * requests as f64,
            ttft_count: requests,
        }
    }

    #[test]
    fn batches_add_up_per_model_and_in_total() {
        let (_dir, mut db) = db();
        let load = |at, model: &str, load_ms| Event {
            at,
            model: model.into(),
            kind: EventKind::Load,
            load_ms: Some(load_ms),
            planned_bytes: Some(6 * GIB),
        };
        record(
            &mut db,
            &Batch {
                at: T0 + 10,
                samples: vec![
                    sample("alpha", 4, None),
                    sample("beta", 1, Some(10.0)),
                    sample(TOTAL, 5, None),
                ],
                usage: vec![usage("alpha", 2, 200, 4.0), usage("beta", 0, 0, 0.0)],
                events: vec![load(T0 + 1, "alpha", 1000), load(T0 + 2, "beta", 500)],
            },
        )
        .unwrap();
        // The next hour: alpha grew, beta was evicted.
        record(
            &mut db,
            &Batch {
                at: T0 + 3600 + 20,
                samples: vec![
                    sample("alpha", 6, Some(300.0)),
                    sample(TOTAL, 6, Some(300.0)),
                ],
                usage: vec![usage("alpha", 1, 300, 12.0)],
                events: vec![
                    Event {
                        at: T0 + 3600 + 5,
                        model: "beta".into(),
                        kind: EventKind::Evict,
                        load_ms: None,
                        planned_bytes: None,
                    },
                    Event {
                        at: T0 + 3600 + 6,
                        model: "beta".into(),
                        kind: EventKind::Unload,
                        load_ms: None,
                        planned_bytes: None,
                    },
                    load(T0 + 3600 + 7, "alpha", 3000),
                ],
            },
        )
        .unwrap();

        let all = summaries(&db, T0, T0 + 7200).unwrap();
        let names: Vec<&str> = all.iter().map(|s| s.model.as_str()).collect();
        assert_eq!(names, [TOTAL, "alpha", "beta"]);
        let (total, alpha, beta) = (&all[0], &all[1], &all[2]);

        assert_eq!(
            (alpha.requests, alpha.gen_tokens, alpha.prompt_tokens),
            (3, 500, 300)
        );
        assert_eq!(alpha.loaded_seconds, 20.0);
        // 500 tokens in 16 s of generation.
        assert_eq!(alpha.tok_s(), Some(31.25));
        assert!((alpha.ttft_ms().unwrap() - 40.0).abs() < 1e-9);
        assert_eq!((alpha.loads, alpha.unloads, alpha.evictions), (2, 0, 0));
        assert_eq!(alpha.load_seconds(), Some(2.0));
        // The fingerprint: peak 6 GiB, steady (mean) 5 GiB, planned 6 GiB.
        assert_eq!(alpha.samples, 2);
        assert_eq!(alpha.memory.max, Some((6 * GIB) as f64));
        assert_eq!(alpha.memory.mean(), Some((5 * GIB) as f64));
        assert_eq!(alpha.planned_bytes, 6 * GIB);
        // CPU was unknown in the first sample: the mean is over the known one.
        assert_eq!(
            (alpha.cpu.mean(), alpha.cpu.max, alpha.cpu.n),
            (Some(300.0), Some(300.0), 1)
        );
        // Never known: no mean, no maximum.
        assert_eq!(
            (alpha.gpu_memory.mean(), alpha.gpu_memory.max),
            (None, None)
        );
        assert_eq!((alpha.first_hour, alpha.last_hour), (T0, T0 + 3600));

        assert_eq!((beta.loads, beta.unloads, beta.evictions), (1, 1, 1));
        assert_eq!((beta.requests, beta.tok_s()), (0, None));

        // The total: usage summed over the models, resources of all models together.
        assert_eq!((total.requests, total.gen_tokens, total.loads), (3, 500, 3));
        assert_eq!(total.loaded_seconds, 30.0);
        assert_eq!(total.memory.max, Some((6 * GIB) as f64));
        assert_eq!(total.memory.mean(), Some(5.5 * GIB as f64));

        // A range of one hour, and one model hour by hour.
        let first = summaries(&db, T0, T0 + 3599).unwrap();
        assert_eq!(first[1].requests, 2);
        assert_eq!(first[1].loads, 1);
        let by_hour = periods(&db, "alpha", T0, T0 + 7200, 3600).unwrap();
        assert_eq!(by_hour.len(), 2);
        assert_eq!((by_hour[0].requests, by_hour[1].requests), (2, 1));
        assert_eq!(by_hour[1].memory.max, Some((6 * GIB) as f64));
        // The same as one step of a day.
        let by_day = periods(&db, "alpha", T0, T0 + 7200, 86400).unwrap();
        assert_eq!((by_day.len(), by_day[0].requests), (1, 3));
        let raw = samples(&db, "alpha", T0, T0 + 3600).unwrap();
        assert_eq!(raw, [(T0 + 10, sample("alpha", 4, None))]);
        let ev = events(&db, "beta", T0, T0 + 7200).unwrap();
        let kinds: Vec<&str> = ev.iter().map(|e| e.kind.as_str()).collect();
        assert_eq!(kinds, ["load", "evict", "unload"]);
        assert_eq!(summaries(&db, T0 + 86400, T0 + 90000).unwrap(), []);
    }

    #[test]
    fn history_survives_a_reopen_and_old_rows_are_pruned_by_the_rule() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("state.db");
        let now = T0 + 100 * 86400;
        {
            let mut db = Db::open(&file).unwrap();
            // 100 days old, 2 days old, and now.
            for at in [T0, now - 2 * 86400, now - 60] {
                record(
                    &mut db,
                    &Batch {
                        at,
                        samples: vec![sample("alpha", 4, None)],
                        usage: vec![usage("alpha", 1, 100, 2.0)],
                        events: vec![Event {
                            at,
                            model: "alpha".into(),
                            kind: EventKind::Load,
                            load_ms: Some(1000),
                            planned_bytes: None,
                        }],
                    },
                )
                .unwrap();
            }
        }
        let mut db = Db::open(&file).unwrap();
        let all = |db: &Db| summaries(db, 0, now).unwrap();
        let raw = |db: &Db| samples(db, "alpha", 0, now).unwrap().len();
        assert_eq!((all(&db)[1].requests, all(&db)[1].loads), (3, 3));
        assert_eq!(raw(&db), 3);

        // Raw samples: 24 hours. Hours and events: 90 days.
        assert_eq!(prune(&mut db, now).unwrap(), 2 + 1 + 1);
        assert_eq!(raw(&db), 1);
        assert_eq!((all(&db)[1].requests, all(&db)[1].loads), (2, 2));
        // The hour row of the pruned raw sample still has its numbers.
        assert_eq!(all(&db)[1].samples, 2);
        assert_eq!(prune(&mut db, now).unwrap(), 0);
    }

    #[test]
    fn the_last_use_stays_after_the_hour_rows_are_gone() {
        let (_dir, mut db) = db();
        assert_eq!(known_since(&db).unwrap(), None);
        let batch = |at, requests| Batch {
            at,
            usage: vec![usage("alpha", requests, 0, 0.0)],
            ..Batch::default()
        };
        record(&mut db, &batch(T0 + 5, 1)).unwrap();
        // Loaded and not used: no use.
        record(&mut db, &batch(T0 + 900, 0)).unwrap();
        assert_eq!(known_since(&db).unwrap(), Some(hour_of(T0)));
        prune(&mut db, T0 + 2 * HOURS_KEEP).unwrap();
        assert_eq!(known_since(&db).unwrap(), Some(T0 + 5));
        assert_eq!(last_used(&db).unwrap(), [("alpha".into(), T0 + 5)].into());
    }

    #[test]
    fn the_tables_have_no_column_for_text() {
        let (_dir, db) = db();
        let columns: Vec<String> = db
            .conn()
            .prepare(
                "SELECT m.name || '.' || p.name FROM sqlite_master m, pragma_table_info(m.name) p
                 WHERE m.type = 'table' AND m.name LIKE 'history_%' AND p.type = 'TEXT'
                 ORDER BY 1",
            )
            .and_then(|mut s| s.query_map([], |r| r.get(0))?.collect())
            .unwrap();
        // A model's name and an event's kind. No prompt, no response.
        assert_eq!(
            columns,
            [
                "history_events.kind",
                "history_events.model",
                "history_hours.model",
                "history_last_used.model",
                "history_samples.model"
            ]
        );
    }
}
