//! `loadmaster history`: how each model was used and what it cost the machine over time,
//! from the state database that `loadmaster up` records into (ADR 0021). It works while
//! `up` runs and when it does not.

use std::fmt::Write;
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, bail};
use loadmaster_plan::explain::gib1;
use loadmaster_probe::time::rfc3339;
use loadmaster_state::history::{self as store, Event, Stat, Summary, TOTAL};
use serde_json::{Value, json};

/// The version of the `--json` shape.
const FORMAT: u32 = 1;
pub(crate) const HOUR: i64 = 3600;
pub(crate) const DAY: i64 = 24 * HOUR;

/// Show how each model was used over time, and its resource fingerprint: memory, CPU, GPU,
/// load time and speed, as `loadmaster up` measured them. Per model and in total.
#[derive(clap::Args)]
pub struct Args {
    /// Show one model, by its name in models.lock: also its use by hour or day and its
    /// loads (default: every model).
    model: Option<String>,
    /// The start of the range: a time ago (`90m`, `24h`, `7d`, `4w`) or a UTC date
    /// (`2026-12-01`, `2026-12-01T14:00`). Ranges cover whole hours.
    #[arg(long, default_value = "7d", value_name = "WHEN")]
    since: String,
    /// The end of the range, in the same forms (default: now).
    #[arg(long, value_name = "WHEN")]
    until: Option<String>,
    /// Print the history as JSON.
    #[arg(long)]
    json: bool,
    /// With --json and a model: add the raw samples (kept for 24 hours).
    #[arg(long, requires = "json", requires = "model")]
    samples: bool,
    #[command(flatten)]
    state: super::StateArgs,
}

/// Unix seconds of a UTC date (H. Hinnant, "chrono-Compatible Low-Level Date Algorithms").
fn date(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    (era * 146_097 + doe - 719_468) * DAY
}

/// `24h` ago, or a UTC date with an optional time, as Unix seconds.
fn parse_when(text: &str, now: i64) -> Option<i64> {
    let text = text.trim();
    if let Some((unit, len)) = text.chars().last().and_then(|c| {
        Some(match c {
            'm' => (60, 1),
            'h' => (HOUR, 1),
            'd' => (DAY, 1),
            'w' => (7 * DAY, 1),
            _ => return None,
        })
    }) {
        let n: u32 = text[..text.len() - len].parse().ok()?;
        return now.checked_sub(i64::from(n) * unit);
    }
    let (day, clock) = match text.trim_end_matches('Z').split_once(['T', ' ']) {
        Some((d, c)) => (d, Some(c)),
        None => (text, None),
    };
    let mut parts = day.split('-').map(|p| p.parse::<u32>().ok());
    let (y, m, d) = (parts.next()??, parts.next()??, parts.next()??);
    if parts.next().is_some() || !(1970..=9999).contains(&y) {
        return None;
    }
    let at = date(y.into(), m.into(), d.into());
    // A date that does not exist (02-30) comes out as another one.
    if !rfc3339(at as u64).starts_with(&format!("{y:04}-{m:02}-{d:02}T")) {
        return None;
    }
    let mut seconds = 0;
    if let Some(clock) = clock {
        let mut parts = clock.split(':').map(|p| p.parse::<u32>().ok());
        let (h, min) = (parts.next()??, parts.next()??);
        let s = parts.next().unwrap_or(Some(0))?;
        if parts.next().is_some() || h > 23 || min > 59 || s > 59 {
            return None;
        }
        seconds = i64::from(h * 3600 + min * 60 + s);
    }
    Some(at + seconds)
}

pub(crate) fn label(s: &Summary) -> &str {
    if s.model == TOTAL { "total" } else { &s.model }
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// The measured peak that compares with the planned footprint: GPU memory where the
/// platform gives it, else system memory (on unified memory the model is in RAM).
fn measured_peak(s: &Summary) -> Option<(f64, &'static str)> {
    s.gpu_memory
        .max
        .map(|v| (v, "gpu_memory"))
        .or(s.memory.max.map(|v| (v, "memory")))
}

/// The measured peak in percent of the planned footprint.
pub(crate) fn of_plan(s: &Summary) -> Option<f64> {
    let (peak, _) = measured_peak(s)?;
    (s.planned_bytes > 0).then(|| peak / s.planned_bytes as f64 * 100.0)
}

fn usage_json(s: &Summary) -> Value {
    json!({
        "loaded_seconds": round1(s.loaded_seconds),
        "requests": s.requests,
        "prompt_tokens": s.prompt_tokens,
        "gen_tokens": s.gen_tokens,
        "tok_s": s.tok_s().map(round1),
        "ttft_ms": s.ttft_ms().map(round1),
    })
}

/// Peak and steady (mean) values. `null` is a number the platform never gave.
fn fingerprint_json(s: &Summary) -> Value {
    let bytes = |x: &Stat| json!({ "peak_bytes": x.max.map(|v| v as u64), "steady_bytes": x.mean().map(|v| v as u64) });
    let percent = |x: &Stat| json!({ "peak_percent": x.max.map(round1), "typical_percent": x.mean().map(round1) });
    json!({
        "samples": s.samples,
        "memory": bytes(&s.memory),
        "gpu_memory": bytes(&s.gpu_memory),
        "cpu": percent(&s.cpu),
        "gpu": percent(&s.gpu),
        "planned_bytes": (s.planned_bytes > 0).then_some(s.planned_bytes),
        "peak_of_planned_percent": of_plan(s).map(round1),
        "peak_basis": of_plan(s).and(measured_peak(s)).map(|(_, basis)| basis),
        "load_seconds": s.load_seconds().map(|v| (v * 1000.0).round() / 1000.0),
        "tok_s": s.tok_s().map(round1),
        "ttft_ms": s.ttft_ms().map(round1),
    })
}

fn summary_json(s: &Summary) -> Value {
    let mut usage = usage_json(s);
    usage["loads"] = json!(s.loads);
    usage["unloads"] = json!(s.unloads);
    usage["evictions"] = json!(s.evictions);
    json!({
        "first_hour": rfc3339(s.first_hour as u64),
        "last_hour": rfc3339(s.last_hour as u64),
        "usage": usage,
        "fingerprint": fingerprint_json(s),
    })
}

/// `45s`, `12m`, `3h 20m`, `2d 4h`.
pub(crate) fn duration(seconds: f64) -> String {
    let s = seconds.round() as u64;
    match s {
        0..=59 => format!("{s}s"),
        60..=3599 => format!("{}m", s / 60),
        3600..=86399 => format!("{}h {}m", s / 3600, s / 60 % 60),
        _ => format!("{}d {}h", s / 86400, s / 3600 % 24),
    }
}

/// A table: the first column on the left, the others on the right.
pub(crate) fn table(
    out: &mut String,
    style: crate::ui::Style,
    head: &[&str],
    rows: &[Vec<String>],
) {
    let width = |i: usize| {
        rows.iter()
            .map(|r| r[i].chars().count())
            .chain([head[i].len()])
            .max()
            .unwrap_or(0)
    };
    let line = |cells: &[String]| {
        let mut l = format!("{:<w$}", cells[0], w = width(0));
        for (i, c) in cells.iter().enumerate().skip(1) {
            let _ = write!(l, "  {c:>w$}", w = width(i));
        }
        l
    };
    let head: Vec<String> = head.iter().map(|h| (*h).to_owned()).collect();
    let _ = writeln!(out, "{}", style.dim(&line(&head)));
    for r in rows {
        let _ = writeln!(out, "{}", line(r));
    }
}

/// `2026-12-22 10:00`.
pub(crate) fn minute(at: i64) -> String {
    rfc3339(at as u64)[..16].replace('T', " ")
}

pub(crate) fn speed(s: &Summary) -> String {
    s.tok_s().map_or("-".into(), |v| format!("{v:.1}"))
}

pub(crate) fn first_token(s: &Summary) -> String {
    s.ttft_ms().map_or("-".into(), |v| format!("{v:.0} ms"))
}

fn render(
    all: &[&Summary],
    detail: Option<(&[Summary], i64, &[Event])>,
    since: i64,
    until: i64,
    style: crate::ui::Style,
) -> String {
    let mut o = String::new();
    let _ = writeln!(
        o,
        "loadmaster history · {} to {} UTC\n",
        minute(since),
        minute(until)
    );
    let rows: Vec<Vec<String>> = all
        .iter()
        .map(|s| {
            vec![
                label(s).to_owned(),
                duration(s.loaded_seconds),
                s.loads.to_string(),
                s.evictions.to_string(),
                s.requests.to_string(),
                s.prompt_tokens.to_string(),
                s.gen_tokens.to_string(),
                rfc3339(s.last_hour as u64)[..13].replace('T', " ") + "h",
            ]
        })
        .collect();
    table(
        &mut o,
        style,
        &[
            "USAGE",
            "LOADED",
            "LOADS",
            "EVICTED",
            "REQUESTS",
            "TOKENS IN",
            "TOKENS OUT",
            "LAST ACTIVE",
        ],
        &rows,
    );
    o.push('\n');
    let (gib, percent) = (gib_text, percent_text);
    let rows: Vec<Vec<String>> = all
        .iter()
        .map(|s| {
            vec![
                label(s).to_owned(),
                pair(&s.memory, &gib),
                pair(&s.gpu_memory, &gib),
                if s.planned_bytes > 0 {
                    gib1(s.planned_bytes)
                } else {
                    "-".into()
                },
                of_plan(s).map_or("-".into(), |p| format!("{p:.0}%")),
                pair(&s.cpu, &percent),
                pair(&s.gpu, &percent),
                s.load_seconds().map_or("-".into(), |t| format!("{t:.1} s")),
                speed(s),
                first_token(s),
            ]
        })
        .collect();
    table(
        &mut o,
        style,
        &[
            "FINGERPRINT",
            "MEMORY",
            "GPU MEM",
            "PLANNED",
            "OF PLAN",
            "CPU",
            "GPU",
            "LOAD",
            "TOK/S",
            "FIRST TOKEN",
        ],
        &rows,
    );
    let _ = writeln!(
        o,
        "{}",
        style.dim(
            "memory, CPU and GPU: peak / mean while loaded. OF PLAN: peak GPU memory (else memory) against the planned footprint"
        )
    );
    if let Some((periods, step, events)) = detail {
        o.push('\n');
        let rows: Vec<Vec<String>> = periods
            .iter()
            .map(|s| {
                let start = s.first_hour.div_euclid(step) * step;
                vec![
                    if step == DAY {
                        minute(start)[..10].to_owned()
                    } else {
                        minute(start)
                    },
                    duration(s.loaded_seconds),
                    s.requests.to_string(),
                    s.prompt_tokens.to_string(),
                    s.gen_tokens.to_string(),
                    speed(s),
                    first_token(s),
                    pair(&s.memory, &gib),
                    pair(&s.gpu_memory, &gib),
                    pair(&s.cpu, &percent),
                    pair(&s.gpu, &percent),
                ]
            })
            .collect();
        table(
            &mut o,
            style,
            &[
                if step == DAY { "DAY" } else { "HOUR" },
                "LOADED",
                "REQUESTS",
                "TOKENS IN",
                "TOKENS OUT",
                "TOK/S",
                "FIRST TOKEN",
                "MEMORY",
                "GPU MEM",
                "CPU",
                "GPU",
            ],
            &rows,
        );
        const LAST: usize = 10;
        if !events.is_empty() {
            o.push('\n');
            let rows: Vec<Vec<String>> = events[events.len().saturating_sub(LAST)..]
                .iter()
                .map(|e| {
                    vec![
                        minute(e.at),
                        e.kind.as_str().to_owned(),
                        e.load_ms.map_or(String::new(), |ms| {
                            format!("took {:.1} s", ms as f64 / 1000.0)
                        }),
                    ]
                })
                .collect();
            table(&mut o, style, &["EVENT", "", ""], &rows);
            if events.len() > LAST {
                let _ = writeln!(
                    o,
                    "{}",
                    style.dim(&format!(
                        "the last {LAST} of {}; --json has all",
                        events.len()
                    ))
                );
            }
        }
    }
    // No spaces at the end of a line.
    o.lines().map(|l| format!("{}\n", l.trim_end())).collect()
}

/// The length of a period in the detail of a model: by hour for a range of two days or less,
/// else by day.
pub(crate) fn step(since: i64, until: i64) -> i64 {
    if until - since <= 2 * DAY { HOUR } else { DAY }
}

/// The peak and the mean of a measured number, or `unknown` when the platform never gave it.
pub(crate) fn pair(x: &Stat, f: &dyn Fn(f64) -> String) -> String {
    match (x.max, x.mean()) {
        (Some(max), Some(mean)) if x.n > 0 => format!("{} / {}", f(max), f(mean)),
        _ => "unknown".to_owned(),
    }
}

pub(crate) fn gib_text(bytes: f64) -> String {
    gib1(bytes as u64)
}

pub(crate) fn percent_text(p: f64) -> String {
    format!("{p:.0}%")
}

pub fn run(a: Args) -> anyhow::Result<ExitCode> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let when = |flag: &str, text: &str| {
        parse_when(text, now).with_context(|| {
            format!("--{flag} `{text}`: give a time ago (90m, 24h, 7d, 4w) or a UTC date (2026-12-01, 2026-12-01T14:00)")
        })
    };
    let since = when("since", &a.since)?.max(0);
    let until = a.until.as_deref().map_or(Ok(now), |t| when("until", t))?;
    if since >= until {
        bail!("the range is empty: --since is not before --until");
    }
    let path = a.state.path()?;
    let db = a.state.open_existing()?;
    let all = match &db {
        Some(db) => store::summaries(db, since, until)?,
        None => Vec::new(),
    };
    let one = match &a.model {
        None => None,
        Some(name) => {
            let found = all.iter().find(|s| s.model == *name && s.model != TOTAL);
            if found.is_none() && !all.is_empty() {
                let known: Vec<&str> = all.iter().skip(1).map(label).collect();
                bail!(
                    "no history for `{name}` in this range; there is some for: {}",
                    known.join(", ")
                );
            }
            found
        }
    };
    let step = step(since, until);
    let detail = match (&db, one) {
        (Some(db), Some(s)) => Some((
            store::periods(db, &s.model, since, until, step)?,
            store::events(db, &s.model, since, until)?,
        )),
        _ => None,
    };
    if a.json {
        let models: Vec<Value> = all
            .iter()
            .filter(|s| s.model != TOTAL)
            .filter(|s| one.is_none_or(|o| o.model == s.model))
            .map(|s| {
                let mut v = summary_json(s);
                v["name"] = json!(s.model);
                v
            })
            .collect();
        let mut v = json!({
            "history": FORMAT,
            "since": rfc3339(since as u64),
            "until": rfc3339(until as u64),
            "models": models,
        });
        if a.model.is_none() {
            v["total"] = all
                .iter()
                .find(|s| s.model == TOTAL)
                .map_or(Value::Null, summary_json);
        }
        if let (Some((periods, events)), Some(db), Some(s)) = (&detail, &db, one) {
            let m = &mut v["models"][0];
            m["period_seconds"] = json!(step);
            m["periods"] = periods
                .iter()
                .map(|p| {
                    json!({
                        "start": rfc3339((p.first_hour.div_euclid(step) * step) as u64),
                        "usage": usage_json(p),
                        "fingerprint": fingerprint_json(p),
                    })
                })
                .collect();
            m["events"] = events
                .iter()
                .map(|e| {
                    json!({
                        "at": rfc3339(e.at as u64),
                        "kind": e.kind.as_str(),
                        "load_seconds": e.load_ms.map(|ms| ms as f64 / 1000.0),
                        "planned_bytes": e.planned_bytes,
                    })
                })
                .collect();
            if a.samples {
                m["samples"] = store::samples(db, &s.model, since, until)?
                    .iter()
                    .map(|(at, x)| {
                        json!({
                            "at": rfc3339(*at as u64),
                            "memory_bytes": x.memory_bytes,
                            "gpu_memory_bytes": x.gpu_memory_bytes,
                            "cpu_percent": x.cpu_percent,
                            "gpu_percent": x.gpu_percent,
                            "tok_s": x.tok_s,
                        })
                    })
                    .collect();
            }
        }
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(ExitCode::SUCCESS);
    }
    if all.is_empty() {
        println!(
            "no history from {} to {} UTC; `loadmaster up` records it while it runs ({})",
            minute(since),
            minute(until),
            path.display()
        );
        return Ok(ExitCode::SUCCESS);
    }
    // The models in name order, then the total.
    let shown: Vec<&Summary> = match one {
        Some(s) => vec![s],
        None => all.iter().skip(1).chain(all.first()).collect(),
    };
    let detail = detail
        .as_ref()
        .map(|(periods, events)| (periods.as_slice(), step, events.as_slice()));
    crate::ui::print(&render(&shown, detail, since, until, crate::ui::style()));
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use loadmaster_state::Db;
    use loadmaster_state::history::{Batch, EventKind, Sample, Usage, record};

    use super::*;

    /// 2026-12-22 10:00:00 UTC.
    const T0: i64 = 1_797_933_600;

    #[test]
    fn ranges_parse_as_a_time_ago_or_a_utc_date() {
        let p = |t| parse_when(t, T0);
        assert_eq!(p("90m"), Some(T0 - 5400));
        assert_eq!(p("24h"), Some(T0 - DAY));
        assert_eq!(p("7d"), Some(T0 - 7 * DAY));
        assert_eq!(p("2w"), Some(T0 - 14 * DAY));
        assert_eq!(p("2026-12-22T10:00"), Some(T0));
        assert_eq!(p("2026-12-22 10:00:05Z"), Some(T0 + 5));
        assert_eq!(p("2026-12-22"), Some(T0 - 10 * HOUR));
        assert_eq!(p("2028-02-29"), Some(date(2028, 2, 29)));
        for bad in [
            "",
            "d",
            "-1d",
            "7",
            "7y",
            "é",
            "2026-02-30",
            "2026-13-01",
            "2026-12",
            "2026-12-22T25:00",
            "2026-12-22T10",
        ] {
            assert_eq!(p(bad), None, "{bad}");
        }
    }

    #[test]
    fn the_tables_show_usage_and_a_fingerprint_per_model_and_in_total() {
        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir().unwrap();
        let mut db = Db::open(&dir.path().join("state.db")).unwrap();
        let sample = |model: &str, mem: u64, gpu: Option<u64>, planned: u64| Sample {
            model: model.into(),
            memory_bytes: Some(mem * GIB),
            gpu_memory_bytes: gpu.map(|g| g * GIB),
            cpu_percent: Some(120.0),
            gpu_percent: gpu.map(|_| 80.0),
            planned_bytes: planned * GIB,
            tok_s: None,
        };
        for (i, gpu) in [(0, 8), (1, 10)] {
            record(
                &mut db,
                &Batch {
                    at: T0 + i * HOUR + 10,
                    samples: vec![
                        sample("alpha", 2, Some(gpu), 10),
                        // beta runs where the GPU memory of a process is unknown.
                        sample("beta", 3, None, 4),
                        sample(TOTAL, 5, None, 14),
                    ],
                    usage: vec![Usage {
                        model: "alpha".into(),
                        loaded_seconds: 3000.0,
                        requests: 4,
                        prompt_tokens: 900,
                        gen_tokens: 512,
                        gen_seconds: 12.8,
                        timed_tokens: 512,
                        ttft_seconds: 0.2,
                        ttft_count: 4,
                    }],
                    events: vec![Event {
                        at: T0 + i * HOUR,
                        model: "alpha".into(),
                        kind: EventKind::Load,
                        load_ms: Some(2500),
                        planned_bytes: Some(10 * GIB),
                    }],
                },
            )
            .unwrap();
        }
        let all = store::summaries(&db, T0, T0 + 2 * HOUR).unwrap();
        let shown: Vec<&Summary> = all.iter().skip(1).chain(all.first()).collect();
        let plain = crate::ui::Style {
            color: false,
            wrap: false,
        };
        insta::assert_snapshot!("all_models", render(&shown, None, T0, T0 + 2 * HOUR, plain));
        let periods = store::periods(&db, "alpha", T0, T0 + 2 * HOUR, HOUR).unwrap();
        let events = store::events(&db, "alpha", T0, T0 + 2 * HOUR).unwrap();
        insta::assert_snapshot!(
            "one_model",
            render(
                &[&all[1]],
                Some((&periods, HOUR, &events)),
                T0,
                T0 + 2 * HOUR,
                plain
            )
        );
        let f = fingerprint_json(&all[1]);
        assert_eq!(f["gpu_memory"]["peak_bytes"], 10 * GIB);
        assert_eq!(f["gpu_memory"]["steady_bytes"], 9 * GIB);
        assert_eq!(f["peak_of_planned_percent"], 100.0);
        assert_eq!(f["peak_basis"], "gpu_memory");
        let f = fingerprint_json(&all[2]);
        assert_eq!(f["gpu_memory"]["peak_bytes"], Value::Null);
        assert_eq!(
            (&f["peak_basis"], &f["peak_of_planned_percent"]),
            (&json!("memory"), &json!(75.0))
        );
    }
}
