use std::process::ExitCode;

use loadmaster_hw::MemoryKind;
use loadmaster_hw::catalog::{APUS, CARDS, CHIPS};
use loadmaster_plan::gib;

pub fn run(
    json: bool,
    speed: &super::measured::SpeedArgs,
    hw: &crate::HwArgs,
) -> anyhow::Result<ExitCode> {
    if hw.pretend.as_deref() == Some("list") {
        print_catalog();
        return Ok(ExitCode::SUCCESS);
    }
    let snap = super::snapshot(hw)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&snap)?);
        return Ok(ExitCode::SUCCESS);
    }
    if snap.gpus.is_empty() {
        println!("no GPU detected (NVIDIA needs a driver with NVML; Apple needs Apple Silicon)");
    }
    for g in &snap.gpus {
        let kind = match g.memory {
            MemoryKind::Dedicated => "dedicated",
            MemoryKind::Unified => "unified",
        };
        println!(
            "gpu {}  {}  {} {}, {} usable ({})",
            g.index,
            g.name,
            gib(g.total_bytes),
            kind,
            gib(g.usable_bytes),
            g.usable_basis
        );
        if g.bandwidth_bytes_s.is_some() {
            println!("       memory bandwidth {}", g.bandwidth_basis);
        }
        if let Some(c) = super::measured::Known::load(speed, &[g]).calibration {
            println!(
                "       speed estimates corrected {} (--no-calibration: off)",
                c.basis()
            );
        }
    }
    println!(
        "host   {} RAM, {} available",
        gib(snap.host.total_bytes),
        gib(snap.host.available_bytes)
    );
    Ok(ExitCode::SUCCESS)
}

fn print_catalog() {
    println!("--pretend accepts any of these cards (VRAM as nvidia-smi or rocm-smi reports it):");
    for c in CARDS {
        println!(
            "  {:<36} {:>10}  {:>7} GB/s",
            c.name,
            gib(c.vram_mib << 20),
            c.bandwidth_gbs
        );
    }
    println!("a Mac with its RAM, e.g. `m4 pro 48gb`:");
    for c in CHIPS {
        println!("  {:<36} {:>10}  {:>7} GB/s", c.name, "", c.bandwidth_gbs);
    }
    println!(
        "an APU with its RAM, e.g. `ryzen ai max 128gb` (GPU share 3/4; `gpu 110gb` to change):"
    );
    for a in APUS {
        println!("  {:<36} {:>10}  {:>7} GB/s", a.name, "", a.bandwidth_gbs);
    }
    println!(
        "or a size: `24GB` (dedicated), `48GB-unified` (Apple-like), with bandwidth `24GB@936`; add `+64GB` for host RAM"
    );
}
