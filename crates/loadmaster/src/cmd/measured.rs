//! What `loadmaster bench` measured on this machine, for the commands that show speeds (ADR
//! 0036). The planner reads no database, so this reads the state database and hands the
//! planner numbers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use loadmaster_hw::Gpu;
use loadmaster_model::ModelInfo;
use loadmaster_plan::PlanRequest;
use loadmaster_plan::speed::{self, Benched, Calibration, Measured, Source};
use loadmaster_state::bench::Run;

/// The newest runs that are read. More would say little and cost a header each.
const MAX_RUNS: u32 = 200;

/// Speed options of the commands that print estimates.
#[derive(clap::Args, Clone, Default)]
pub struct SpeedArgs {
    /// Do not correct the speed estimates with this machine's own bench results.
    #[arg(long)]
    pub no_calibration: bool,
    #[command(flatten)]
    pub state: super::StateArgs,
}

/// The bench results of this machine, newest first.
#[derive(Default)]
pub(crate) struct Known {
    files: Vec<File>,
    pub(crate) calibration: Option<Calibration>,
}

/// One model file that was measured: its newest run.
struct File {
    path: PathBuf,
    /// The sha256 that the store names the file by.
    sha256: Option<String>,
    rows: Vec<Measured>,
}

/// The sha256 in a blob's name: `sha256-<hex>` in Ollama's store, `<hex>` in the hub cache.
fn sha_in_name(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let hex = name.strip_prefix("sha256-").unwrap_or(name);
    (hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| hex.to_ascii_lowercase())
}

/// The real file behind a path (a snapshot in the hub cache is a link to its blob).
fn real(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_owned())
}

/// The file did not change after `at` (Unix seconds). A blob that is named by its hash never
/// does.
fn unchanged(path: &Path, at: i64) -> bool {
    let modified = path.metadata().and_then(|m| m.modified()).ok();
    let secs = modified.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
    secs.is_some_and(|s| s.as_secs() as i64 <= at)
}

/// The slowest and the fastest prompt at each context size.
fn rows(run: &Run) -> Vec<Measured> {
    let mut by_ctx: BTreeMap<u32, Measured> = BTreeMap::new();
    for r in &run.rows {
        let Some(t) = r.gen_tok_s.filter(|t| *t > 0.0) else {
            continue;
        };
        let t = (t * 10.0).round() as u32;
        by_ctx
            .entry(r.ctx)
            .and_modify(|m| m.tok_s_x10 = (m.tok_s_x10.0.min(t), m.tok_s_x10.1.max(t)))
            .or_insert(Measured {
                ctx: r.ctx,
                tok_s_x10: (t, t),
                planned_gpu_bytes: r.planned_gpu_bytes,
            });
    }
    by_ctx.into_values().collect()
}

impl Known {
    /// What was measured on `gpus`. Empty when nothing was, on `--pretend` hardware, and when
    /// the database cannot be read (with a warning: an estimate still answers).
    pub(crate) fn load(args: &SpeedArgs, gpus: &[&Gpu]) -> Self {
        let Some(gpu) = gpus.first().filter(|_| gpus.len() == 1) else {
            // `bench` measures one GPU.
            return Known::default();
        };
        if gpu.name.contains("(pretend)") {
            return Known::default();
        }
        match Self::read(args, gpu) {
            Ok(k) => k,
            Err(e) => {
                tracing::warn!("measured speeds not used: {e:#}");
                Known::default()
            }
        }
    }

    fn read(args: &SpeedArgs, gpu: &Gpu) -> anyhow::Result<Self> {
        let Some(db) = args.state.open_existing()? else {
            return Ok(Known::default());
        };
        let label = loadmaster_plan::explain::hw_label(&[gpu]);
        let runs: Vec<Run> = loadmaster_state::bench::runs(&db, MAX_RUNS)?
            .into_iter()
            .filter(|r| r.gpu == label)
            .collect();
        let mut files: Vec<File> = Vec::new();
        // Every run of a file, for the correction.
        let mut by_file: BTreeMap<PathBuf, Vec<&Run>> = BTreeMap::new();
        for r in &runs {
            let path = real(Path::new(&r.path));
            let sha256 = sha_in_name(&path);
            if sha256.is_none() && !unchanged(&path, r.at) {
                continue;
            }
            by_file.entry(path.clone()).or_default().push(r);
            if !files.iter().any(|f| f.path == path) {
                files.push(File {
                    rows: rows(r),
                    path,
                    sha256,
                });
            }
        }
        let calibration = if args.no_calibration {
            None
        } else {
            let models: Vec<Benched> = by_file
                .iter()
                .filter_map(|(path, runs)| Some(benched(&ModelInfo::open(path).ok()?, gpu, runs)))
                .collect();
            Calibration::from_benches(&models)
        };
        Ok(Known { files, calibration })
    }

    fn rows(&self, same: impl Fn(&File) -> bool) -> Vec<Measured> {
        self.files
            .iter()
            .find(|f| same(f))
            .map_or(Vec::new(), |f| f.rows.clone())
    }

    /// The measurements of the model file at `path`.
    pub(crate) fn of_path(&self, path: &Path) -> Vec<Measured> {
        if self.files.is_empty() {
            return Vec::new();
        }
        let path = real(path);
        let sha = sha_in_name(&path);
        self.rows(|f| f.path == path || (sha.is_some() && f.sha256 == sha))
    }

    /// The measurements of the file with this sha256, wherever it is on disk.
    pub(crate) fn of_sha(&self, sha: Option<&str>) -> Vec<Measured> {
        self.rows(|f| sha.is_some() && f.sha256.as_deref() == sha)
    }

    /// `req` with the correction and the `measured` rows of one file.
    pub(crate) fn request(&self, req: &PlanRequest, measured: Vec<Measured>) -> PlanRequest {
        PlanRequest {
            measured,
            calibration: self.calibration,
            ..req.clone()
        }
    }

    /// What the marks in a TOK/S column mean, one line each.
    pub(crate) fn notes(&self, sources: impl Iterator<Item = Source>) -> String {
        let sources: Vec<Source> = sources.collect();
        let mut out = String::new();
        if sources.contains(&Source::Measured) {
            out.push_str("* = tok/s measured on this machine with `loadmaster bench`\n");
        }
        if let Some(c) = &self.calibration
            && sources.contains(&Source::Calibrated)
        {
            out.push_str(&format!(
                "tok/s estimates corrected {} on this machine (--no-calibration: off)\n",
                c.basis()
            ));
        }
        out
    }
}

/// The estimates for what the runs of one model did, next to what they measured.
fn benched(model: &ModelInfo, gpu: &Gpu, runs: &[&Run]) -> Benched {
    let mut out = Benched::default();
    for run in runs {
        let before = out.rows.len();
        for r in &run.rows {
            let Some(seen) = r.gen_tok_s.filter(|t| *t > 0.0) else {
                continue;
            };
            let seen = (seen * 10.0).round() as u32;
            let row = Measured {
                ctx: r.ctx,
                tok_s_x10: (seen, seen),
                planned_gpu_bytes: r.planned_gpu_bytes,
            };
            // The context fills while the model generates: half of it on average.
            let fill = r.prompt_tokens.unwrap_or(0) + r.gen_tokens.unwrap_or(0) / 2;
            if let Some(est) = speed::for_bench(model, gpu, &row, fill.min(4096) as u32) {
                out.rows.push((est, seen));
            }
        }
        out.runs += u32::from(out.rows.len() > before);
    }
    out
}

/// A TOK/S cell: `~95-150` for an estimate, `41*` for a measurement.
pub(crate) fn speed_cell(tok_s_x10: Option<(u32, u32)>, source: Source) -> String {
    let Some(t) = tok_s_x10 else {
        return "-".to_owned();
    };
    let text = speed::band_text(t);
    let text = text.trim_end_matches(" tok/s");
    match source {
        Source::Measured => format!("{text}*"),
        Source::Estimated | Source::Calibrated => format!("~{text}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blobs_carry_their_hash_in_the_name() {
        let hex = "ab".repeat(32);
        let sha = |p: String| sha_in_name(Path::new(&p));
        assert_eq!(sha(format!("/o/blobs/sha256-{hex}")), Some(hex.clone()));
        assert_eq!(sha(format!("/hub/blobs/{hex}")), Some(hex));
        assert_eq!(sha("/m/model-Q4_K_M.gguf".into()), None);
    }

    #[test]
    fn a_measured_cell_has_its_own_mark() {
        assert_eq!(speed_cell(Some((950, 1500)), Source::Estimated), "~95-150");
        assert_eq!(speed_cell(Some((412, 412)), Source::Measured), "41*");
        assert_eq!(speed_cell(None, Source::Estimated), "-");
    }
}
