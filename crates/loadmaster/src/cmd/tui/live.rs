//! The CPU/GPU split a launch command asks for, to draw it before and while it runs. What a
//! model really uses comes from the supervisor's `/loadmaster/status` (ADR 0020).

use loadmaster_plan::Placement;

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
