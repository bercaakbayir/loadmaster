//! The Ollama half of `pull`: list the tags of a model with size and fit, and download one
//! into Ollama's own store without the daemon.

use std::collections::BTreeMap;
use std::io::Write;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::process::ExitCode;

use loadmaster_store::pull::{self, ollama as store};
use loadmaster_store::quants::quant_in;
use loadmaster_store::remote_ollama::{Error, MODEL, Manifest, Registry, Remote, Spec};

use super::{
    Args, Hardware, Listing, Meter, QuantRow, check_fit, hardware, how, pick, reason, show, size,
    warn_fit,
};
use crate::cmd::disk_fit::Disk;
use crate::cmd::plan::{RepoRow, best_fit, plan_row};

/// Manifests asked for at the same time; a model can have a hundred tags.
const PARALLEL: usize = 8;

pub(super) fn run(args: &Args, spec: &Spec) -> anyhow::Result<ExitCode> {
    if args.all_repos {
        anyhow::bail!("--all-repos is for hf:// repos; an Ollama model lists all its tags");
    }
    // The name's own `:tag`, not the `latest` the parser fills in.
    let tagged = args.model["ollama://".len()..].contains(':');
    if tagged && args.quant.is_some() {
        anyhow::bail!("name the tag once: in the ollama:// name or with --quant, not both");
    }
    let registry = crate::cmd::ollama_registry(false);
    if !args.list {
        if tagged {
            return download(args, registry, spec);
        }
        if let Some(tag) = &args.quant {
            let Some(spec) = Spec::parse(&format!("ollama://{}:{tag}", spec.name)) else {
                anyhow::bail!("`{tag}` is not an Ollama tag");
            };
            return download(args, registry, &spec);
        }
    }
    let hw = hardware(args)?;
    let listing = list(&registry, spec, &hw)?;
    if args.list {
        if args.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "repo": format!("ollama://{}", spec.name),
                    "hardware": hw.label,
                    "for": hw.goal,
                    "quants": listing.rows,
                    "warnings": listing.warnings,
                    "skipped": listing
                        .skipped
                        .iter()
                        .map(|(tag, why)| serde_json::json!({"repo": tag, "reason": why}))
                        .collect::<Vec<_>>(),
                }))?
            );
        } else {
            show(args, &listing);
        }
        return Ok(ExitCode::SUCCESS);
    }
    let row = &listing.rows[pick(args, &listing, &format!("ollama://{}", spec.name))?];
    let spec = Spec {
        name: spec.name.clone(),
        tag: row.file.clone(),
    };
    download(args, registry, &spec)
}

/// One model file and the tags that name it.
struct Model {
    tags: Vec<String>,
    manifest: Manifest,
    quant: Option<String>,
    /// The tag without its quant (`3b-instruct`): the same model in other quants.
    family: String,
}

/// The manifest of every tag, a few at a time.
fn manifests(
    registry: &Registry,
    name: &str,
    tags: &[String],
) -> Vec<(String, Result<Manifest, Error>)> {
    let mut out = Vec::with_capacity(tags.len());
    for chunk in tags.chunks(PARALLEL) {
        std::thread::scope(|s| {
            let running: Vec<_> = chunk
                .iter()
                .map(|tag| {
                    let spec = Spec {
                        name: name.to_owned(),
                        tag: tag.clone(),
                    };
                    s.spawn(move || registry.manifest(&spec, false))
                })
                .collect();
            for (tag, r) in chunk.iter().zip(running) {
                out.push((tag.clone(), r.join().expect("no panic in a request")));
            }
        });
    }
    out
}

/// Every tag of the model planned on this hardware, smallest first. Tags on the same model
/// file are one row. One header is read per family of tags; the family's other quants are
/// scaled to their size, as in the Hub quant table.
pub(super) fn list(registry: &Registry, spec: &Spec, hw: &Hardware) -> anyhow::Result<Listing> {
    let tags = registry.tags(&spec.name)?;
    let mut skipped = Vec::new();
    let mut models: Vec<Model> = Vec::new();
    let mut first_error = None;
    for (tag, manifest) in manifests(registry, &spec.name, &tags) {
        let manifest = match manifest {
            Ok(m) => m,
            Err(e) => {
                skipped.push((tag, e.to_string()));
                first_error.get_or_insert(e);
                continue;
            }
        };
        let Some(digest) = manifest.layer(MODEL).map(|l| l.digest.clone()) else {
            skipped.push((tag, "no GGUF model layer; only Ollama runs it".into()));
            continue;
        };
        let same = |m: &&mut Model| m.manifest.layer(MODEL).is_some_and(|l| l.digest == digest);
        match models.iter_mut().find(same) {
            Some(m) => m.tags.push(tag),
            None => models.push(Model {
                tags: vec![tag],
                manifest,
                quant: None,
                family: String::new(),
            }),
        }
    }
    if models.is_empty() {
        match first_error {
            Some(e) => return Err(e.into()),
            None => anyhow::bail!(
                "ollama://{}: no tag has a GGUF model; run it with Ollama itself",
                spec.name
            ),
        }
    }
    let mut families: BTreeMap<String, Vec<Model>> = BTreeMap::new();
    for mut m in models {
        // The short name (`3b`) first, then the full one (`3b-instruct-q4_K_M`).
        m.tags.sort_by_key(|t| (t.len(), t.clone()));
        m.family = m.tags[0].clone();
        if let Some((tag, q)) = m.tags.iter().find_map(|t| Some((t, quant_in(t)?))) {
            m.family = tag
                .strip_suffix(q.as_str())
                .unwrap_or(tag)
                .trim_end_matches('-')
                .to_owned();
            m.quant = Some(q);
        }
        families.entry(m.family.clone()).or_default().push(m);
    }

    let store_root = store_root();
    let disk = Disk::at(store_root.clone());
    let mut rows: Vec<(RepoRow, QuantRow, bool)> = Vec::new();
    let mut warnings = Vec::new();
    let mut scaled = false;
    for (family, mut models) in families {
        let bytes = |m: &Model| m.manifest.layer(MODEL).map_or(0, |l| l.size);
        models.sort_by_key(|m| (bytes(m), m.tags[0].clone()));
        let base = models
            .iter()
            .position(|m| {
                m.quant
                    .as_deref()
                    .is_some_and(|q| q.eq_ignore_ascii_case("Q4_K_M"))
            })
            .unwrap_or(models.len() / 2);
        let remote = match registry.open(
            &Spec {
                name: spec.name.clone(),
                tag: models[base].tags[0].clone(),
            },
            false,
        ) {
            Ok(r) => r,
            Err(e) => {
                skipped.extend(models.iter().map(|m| (m.tags.join(", "), e.to_string())));
                continue;
            }
        };
        if let Some(why) = &remote.unloadable {
            let names: Vec<&str> = models.iter().map(|m| m.tags[0].as_str()).collect();
            warnings.push(format!(
                "stock llama-server cannot load {}: {why}",
                names.join(", ")
            ));
        }
        // Header bytes are in the layer but not in the weights.
        let header = bytes(&models[base]).saturating_sub(remote.info.weight_bytes);
        let base_weights = bytes(&models[base]).saturating_sub(header).max(1) as f64;
        // A base model that only completes text is never the one to recommend.
        let completes = family.split('-').any(|t| t == "text" || t == "base");
        for (i, m) in models.iter().enumerate() {
            let exact = i == base;
            scaled |= !exact;
            let quant = m.quant.clone().unwrap_or_else(|| m.tags[0].clone());
            let ratio = bytes(m).saturating_sub(header) as f64 / base_weights;
            let info = if exact {
                remote.info.clone()
            } else {
                loadmaster_plan::alternatives::requantized(&remote.info, &quant, ratio)
            };
            let total = m.manifest.total_bytes();
            let sha = m.manifest.layer(MODEL).map(|l| l.hex().to_owned());
            let req = hw.known.request(&hw.req, hw.known.of_sha(sha.as_deref()));
            let (row, _) = plan_row(
                &info, &quant, &m.tags[0], total, exact, &hw.snap, &hw.gpu, &req,
            )?;
            let on_disk = m.tags.iter().any(|tag| {
                registry.in_store(&Spec {
                    name: spec.name.clone(),
                    tag: tag.clone(),
                })
            });
            let score = row.score(hw.goal);
            let shown = QuantRow {
                repo: spec.name.clone(),
                revision: m
                    .manifest
                    .layer(MODEL)
                    .map(|l| l.digest.clone())
                    .unwrap_or_default(),
                file: m.tags[0].clone(),
                quant,
                size_bytes: total,
                fit: row.fit,
                reason: reason(&row),
                exact,
                tok_s_x10: row.tok_s_x10,
                speed_source: row.speed_source,
                params_active: row.params_active,
                n_cpu_moe: row.n_cpu_moe,
                recommended: false,
                on_disk,
                disk: disk.check(missing(&store_root, &m.manifest)),
                tags: m.tags.clone(),
                fields: score.as_ref().into(),
                score,
            };
            let fits = !shown.disk.too_large();
            rows.push((
                row,
                shown,
                fits && !completes && remote.unloadable.is_none(),
            ));
        }
    }
    rows.sort_by(|(_, a, _), (_, b, _)| (a.size_bytes, &a.file).cmp(&(b.size_bytes, &b.file)));
    let (index, candidates): (Vec<usize>, Vec<RepoRow>) = rows
        .iter()
        .enumerate()
        .filter(|(_, (_, _, eligible))| *eligible)
        .map(|(i, (r, _, _))| (i, r.clone()))
        .unzip();
    if let Some(best) = best_fit(&candidates, hw.goal) {
        rows[index[best]].1.recommended = true;
    }
    let rows: Vec<QuantRow> = rows.into_iter().map(|(_, r, _)| r).collect();
    if rows.is_empty() {
        let (tag, why) = &skipped[0];
        anyhow::bail!(
            "ollama://{}: no tag could be read ({tag}: {why})",
            spec.name
        );
    }
    Ok(Listing {
        title: spec.name.clone(),
        count: format!("{} tags, {} models", tags.len(), rows.len()),
        column: "TAG",
        names: rows.iter().map(|r| r.tags.join(", ")).collect(),
        hw: hw.label.clone(),
        disk: disk.line(),
        warnings,
        speed_notes: hw.known.notes(rows.iter().map(|r| r.speed_source)),
        rows,
        estimated_from: scaled.then(|| "Q4_K_M (or middle) quant's".to_owned()),
        skipped,
    })
}

/// Ollama's store, where the downloads go.
fn store_root() -> PathBuf {
    crate::cmd::roots(Vec::new())
        .ollama
        .expect("the default roots name an Ollama store")
}

/// The bytes of a model's layers that are not in the store at `root` yet.
fn missing(root: &std::path::Path, manifest: &Manifest) -> u64 {
    let blobs = manifest.blobs();
    let need = |l: &loadmaster_store::remote_ollama::Layer| {
        pull::missing(&store::blob_path(root, l.hex()), l.size)
    };
    blobs.into_iter().map(need).sum()
}

/// One tag, ready to download: only headers were read.
pub(super) struct OllamaPull {
    registry: Registry,
    pub(super) root: PathBuf,
    pub(super) spec: Spec,
    pub(super) remote: Remote,
}

impl OllamaPull {
    pub(super) fn open(registry: Registry, spec: Spec) -> anyhow::Result<Self> {
        let root = store_root();
        // Asked fresh: a tag can point at another model than it did yesterday.
        let remote = registry.open(&spec, true)?;
        Ok(OllamaPull {
            registry,
            root,
            spec,
            remote,
        })
    }

    /// Each layer's kind and size.
    pub(super) fn files(&self) -> Vec<(String, u64)> {
        let blobs = self.remote.manifest.blobs();
        let file = |l: &loadmaster_store::remote_ollama::Layer| {
            (store::layer_kind(&l.media_type).to_owned(), l.size)
        };
        blobs.into_iter().map(file).collect()
    }

    pub(super) fn blobs(&self) -> Vec<PathBuf> {
        let blobs = self.remote.manifest.blobs();
        let path =
            |l: &loadmaster_store::remote_ollama::Layer| store::blob_path(&self.root, l.hex());
        blobs.into_iter().map(path).collect()
    }

    pub(super) fn fetch(
        &self,
        progress: &mut dyn FnMut(usize, u64) -> ControlFlow<()>,
    ) -> Result<Vec<store::Pulled>, pull::Error> {
        let manifest = &self.remote.manifest;
        store::pull(&self.registry, &self.root, &self.spec, manifest, progress)
    }
}

/// Report what stock `llama-server` cannot do with the model and whether it fits, then
/// download every layer into Ollama's store.
fn download(args: &Args, registry: Registry, spec: &Spec) -> anyhow::Result<ExitCode> {
    let name = spec.display();
    let p = OllamaPull::open(registry, spec.clone())?;
    let (remote, root) = (&p.remote, &p.root);
    let style = crate::ui::style();
    let (fit, warning) = check_fit(args, &remote.info)?;
    warn_fit(fit, warning.as_ref());
    if !args.force {
        Disk::at(root.clone()).refuse(missing(root, &remote.manifest))?;
    }
    let total = remote.manifest.total_bytes();
    if let Some(why) = &remote.unloadable {
        anstream::eprintln!(
            "{} stock llama-server cannot load this model: {why}. After the download, only Ollama can run it",
            style.yellow("warning:")
        );
        if !args.yes && !confirm(args, total)? {
            anyhow::bail!("nothing downloaded; pass --yes to download it for Ollama");
        }
    }
    for note in &remote.notes {
        anstream::eprintln!("{} {note}", style.yellow("note:"));
    }
    let blobs = remote.manifest.blobs();
    eprintln!(
        "pulling ollama://{name}: {} layers, {} into {}",
        blobs.len(),
        size(total),
        root.display()
    );
    let mut meter = Meter::new(blobs.iter().map(|l| l.size).collect());
    let pulled = p.fetch(&mut |i, done| {
        meter.update(i, done);
        ControlFlow::Continue(())
    });
    meter.finish();
    let pulled = pulled?;
    let model = pulled
        .iter()
        .find(|p| p.media_type == MODEL)
        .expect("`open` found a model layer");
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "result": "pulled",
                "source": "ollama",
                "repo": spec.name,
                "revision": model.digest,
                "name": name,
                "path": model.path,
                "fit": fit,
                "size_bytes": total,
                "llama_server_loads": remote.unloadable.is_none(),
                "notes": remote.notes,
                "files": pulled,
            }))?
        );
        return Ok(ExitCode::SUCCESS);
    }
    let mut out = String::new();
    for p in &pulled {
        let check = if p.status == pull::Status::AlreadyOnDisk {
            ""
        } else {
            ", sha256 ok"
        };
        out.push_str(&format!(
            "{} {:<9}  {}  {}{check}\n",
            style.bold("✓"),
            store::layer_kind(&p.media_type),
            size(p.size_bytes),
            how(p.status)
        ));
    }
    out.push_str(&if remote.unloadable.is_some() {
        format!("next: ollama run {name}\n")
    } else {
        format!("next: loadmaster plan {name}\n      (or `ollama run {name}`: Ollama has it too)\n")
    });
    crate::ui::print(&out);
    Ok(ExitCode::SUCCESS)
}

/// Ask whether to download a model that only Ollama can run. No answer is a no.
fn confirm(args: &Args, bytes: u64) -> anyhow::Result<bool> {
    if args.json {
        return Ok(false);
    }
    eprint!("Download {} anyway? [y/N]: ", size(bytes));
    let _ = std::io::stderr().flush();
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    Ok(matches!(line.trim(), "y" | "Y" | "yes"))
}
