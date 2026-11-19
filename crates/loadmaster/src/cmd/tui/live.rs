//! What a running model really uses: its process (`ps`; `footprint` on macOS; `nvidia-smi`
//! on NVIDIA), and what llama-server logged about its buffers. Read-only.

use std::collections::HashMap;
use std::process::Command;

use loadmaster_plan::Placement;

#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Live {
    /// Percent of one core, as `ps` reports it (400% = four cores busy).
    pub(super) cpu_pct: f64,
    pub(super) rss: u64,
    /// macOS `phys_footprint`: memory the process owns, Metal buffers included.
    pub(super) footprint: Option<u64>,
    /// GPU memory the process holds (`nvidia-smi`).
    pub(super) gpu: Option<u64>,
}

fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Sample every process in `pids`. Missing tools leave their fields empty.
pub(super) fn sample(pids: &[u32]) -> HashMap<u32, Live> {
    let mut out: HashMap<u32, Live> = HashMap::new();
    if pids.is_empty() {
        return out;
    }
    let list = pids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    if let Some(text) = run("ps", &["-o", "pid=,%cpu=,rss=", "-p", &list]) {
        out.extend(parse_ps(&text));
    }
    if let Some(text) = run(
        "nvidia-smi",
        &[
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
    ) {
        for (pid, mib) in parse_nvidia(&text) {
            if let Some(l) = out.get_mut(&pid) {
                *l.gpu.get_or_insert(0) += mib << 20;
            }
        }
    }
    if cfg!(target_os = "macos") {
        for pid in pids {
            if let Some(l) = out.get_mut(pid)
                && let Some(text) = run("footprint", &["-p", &pid.to_string()])
            {
                l.footprint = parse_footprint(&text);
            }
        }
    }
    out
}

fn parse_ps(text: &str) -> HashMap<u32, Live> {
    text.lines()
        .filter_map(|l| {
            let mut w = l.split_whitespace();
            let pid = w.next()?.parse().ok()?;
            let cpu_pct = w.next()?.parse().ok()?;
            let rss_kib: u64 = w.next()?.parse().ok()?;
            Some((
                pid,
                Live {
                    cpu_pct,
                    rss: rss_kib << 10,
                    ..Live::default()
                },
            ))
        })
        .collect()
}

fn parse_nvidia(text: &str) -> Vec<(u32, u64)> {
    text.lines()
        .filter_map(|l| {
            let (pid, mib) = l.split_once(',')?;
            Some((pid.trim().parse().ok()?, mib.trim().parse().ok()?))
        })
        .collect()
}

/// `phys_footprint: 212 MB` (KB, MB or GB, decimal or not).
fn parse_footprint(text: &str) -> Option<u64> {
    let line = text
        .lines()
        .find_map(|l| l.trim().strip_prefix("phys_footprint:"))?;
    let mut w = line.split_whitespace();
    let n: f64 = w.next()?.parse().ok()?;
    let unit = match w.next()? {
        "B" => 1.0,
        "KB" => 1024.0,
        "MB" => 1024.0 * 1024.0,
        "GB" => 1024.0 * 1024.0 * 1024.0,
        _ => return None,
    };
    Some((n * unit) as u64)
}

/// The split a llama-server command line asks for: `-ngl`, `--n-cpu-moe` and
/// `--tensor-split`. Without `-ngl`, llama.cpp's default offloads everything.
pub(super) fn flags_placement(flags: &[String], n_layer: u32) -> (Placement, Vec<u32>) {
    let mut pl = Placement::full(n_layer);
    let mut split = Vec::new();
    let mut it = flags.iter();
    while let Some(f) = it.next() {
        let (name, inline) = match f.split_once('=') {
            Some((n, v)) => (n, Some(v.to_owned())),
            None => (f.as_str(), None),
        };
        let mut value = || inline.clone().or_else(|| it.next().cloned());
        match name {
            "-ngl" | "--n-gpu-layers" | "--gpu-layers" => {
                if let Some(v) = value() {
                    pl.n_gpu_layers = match v.as_str() {
                        "all" | "auto" => n_layer + 1,
                        v => v.parse::<u32>().map_or(n_layer + 1, |n| n.min(n_layer + 1)),
                    };
                }
            }
            "--n-cpu-moe" | "-ncmoe" => {
                if let Some(v) = value() {
                    pl.n_cpu_moe = v.parse::<u32>().unwrap_or(0).min(n_layer);
                }
            }
            "--cpu-moe" | "-cmoe" => pl.n_cpu_moe = n_layer,
            "--tensor-split" | "-ts" => {
                if let Some(v) = value() {
                    split = v
                        .split([',', '/'])
                        .filter_map(|x| x.trim().parse().ok())
                        .collect();
                }
            }
            _ => {}
        }
    }
    (pl, split)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ps_nvidia_and_footprint() {
        let ps = parse_ps("28755 233.9 625776\n  301   0.0  1024\n");
        assert_eq!(ps[&28755].cpu_pct, 233.9);
        assert_eq!(ps[&28755].rss, 625776 << 10);
        assert_eq!(ps[&301].rss, 1 << 20);
        assert_eq!(
            parse_nvidia("1234, 20480\n99, 10\n"),
            vec![(1234, 20480), (99, 10)]
        );
        let fp = "llama-server [28755]: 64-bit    Footprint: 212 MB\n    phys_footprint: 212 MB\n    phys_footprint_peak: 300 MB\n";
        assert_eq!(parse_footprint(fp), Some(212 << 20));
        assert_eq!(parse_footprint("phys_footprint: 1.5 GB"), Some(3 << 29));
    }

    #[test]
    fn reads_the_split_from_flags() {
        let f = |s: &str| s.split(' ').map(str::to_owned).collect::<Vec<_>>();
        let (pl, split) = flags_placement(&f("-ngl 49 --n-cpu-moe 10 -ts 30,19 -fa on"), 48);
        assert_eq!(pl.n_gpu_layers, 49);
        assert_eq!(pl.n_cpu_moe, 10);
        assert_eq!(split, vec![30, 19]);
        let (pl, _) = flags_placement(&f("--n-gpu-layers=12"), 24);
        assert_eq!(pl.n_gpu_layers, 12);
        let (pl, _) = flags_placement(&f("-fa on"), 24);
        assert!(pl.is_full(24));
        let (pl, _) = flags_placement(&f("-ngl 999"), 24);
        assert_eq!(pl.n_gpu_layers, 25);
    }
}
