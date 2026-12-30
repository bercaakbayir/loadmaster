//! Text output for a set of models planned together (ADR 0029).

use std::fmt::Write;

use loadmaster_hw::{Gpu, MemoryKind};

use super::{Style, command_lines, fact, gib_f, gib1, hw_label, kv_label, layers_line, terms};
use crate::set::{Member, SetAlternative, SetNoFit, SetPlan, SetTrial};
use crate::{WarningKind, gib};

fn title(names: &[&str], ctx: u32, style: Style) -> String {
    format!("{}  ·  ctx {ctx}", style.bold(&names.join(" + ")))
}

/// `GPU0`, `GPU0+1`; positions count in the order of `loadmaster gpu`.
fn on(m: &Member, gpus: &[u32]) -> String {
    let ids: Vec<String> = m.on.iter().map(|&g| gpus[g].to_string()).collect();
    format!("GPU{}", ids.join("+"))
}

fn is_encoder(m: &Member) -> bool {
    matches!(
        m.plan.model.kind,
        loadmaster_model::ModelKind::Embedding { encoder: true, .. }
    )
}

fn kv(m: &Member) -> &'static str {
    if is_encoder(m) {
        "none"
    } else {
        kv_label(&m.plan)
    }
}

fn ram_line(need: u64, budget: u64) -> String {
    format!("{:.1} of {} free now", gib_f(need), gib1(budget))
}

/// Default output: the verdict, one row per model, and the commands.
pub fn set_summary(p: &SetPlan, style: Style) -> String {
    let mut out = String::new();
    let names: Vec<&str> = p.members.iter().map(|m| m.name.as_str()).collect();
    writeln!(out, "{}\n", title(&names, p.ctx, style)).unwrap();
    let gpus: Vec<&Gpu> = p.gpus.iter().map(|g| &g.gpu).collect();
    let hw = hw_label(&gpus);
    let verdict = if p.warnings.iter().any(|w| w.is(WarningKind::TightRam)) {
        style.yellow(&format!("! Fit together on {hw}, tight on RAM"))
    } else if p
        .members
        .iter()
        .any(|m| !m.plan.placement.is_full(m.plan.model.n_layer))
    {
        style.yellow(&format!("✓ Fit together on {hw} with CPU offload"))
    } else {
        style.green(&format!("✓ Fit together on {hw}"))
    };
    writeln!(out, "{verdict}").unwrap();
    let mut memory = format!("{:.1} of {}", gib_f(p.gpu_bytes), gib1(p.budget));
    if p.gpus.len() > 1 {
        let shares: Vec<String> = p
            .gpus
            .iter()
            .map(|g| {
                format!(
                    "GPU{} {:.1}/{:.1}",
                    g.gpu.index,
                    gib_f(g.bytes),
                    gib_f(g.gpu.usable_bytes)
                )
            })
            .collect();
        memory = format!("{memory}   {}", shares.join(" · "));
    }
    fact(&mut out, "memory", &memory);
    if p.gpus[0].gpu.memory == MemoryKind::Unified {
        fact(&mut out, "RAM", &ram_line(p.host_need, p.host_budget));
    }
    writeln!(out).unwrap();
    members_table(&mut out, p);
    if !p.warnings.is_empty() {
        writeln!(out).unwrap();
        for w in &p.warnings {
            writeln!(out, "{} {}", style.yellow("!"), w.short).unwrap();
        }
    }
    commands(&mut out, p, style);
    out
}

fn members_table(out: &mut String, p: &SetPlan) {
    let index: Vec<u32> = p.gpus.iter().map(|g| g.gpu.index).collect();
    let width = p
        .members
        .iter()
        .map(|m| m.name.chars().count())
        .max()
        .unwrap_or(0)
        .max(5);
    writeln!(
        out,
        "  {:<width$}  {:<8} {:>7}  {:<4}  {:>10}  {:<8} LAYERS",
        "MODEL", "QUANT", "CTX", "KV", "MEMORY", "ON"
    )
    .unwrap();
    for m in &p.members {
        writeln!(
            out,
            "  {:<width$}  {:<8} {:>7}  {:<4}  {:>10}  {:<8} {}",
            m.name,
            m.plan.model.quant,
            m.plan.ctx,
            kv(m),
            gib(m.added_bytes),
            on(m, &index),
            layers_line(&m.plan)
        )
        .unwrap();
    }
}

fn commands(out: &mut String, p: &SetPlan, style: Style) {
    writeln!(
        out,
        "\n{}",
        style.bold("Run (each on its own --port, or all behind `loadmaster up`):")
    )
    .unwrap();
    for m in &p.members {
        for line in command_lines(&m.plan, style) {
            writeln!(out, "  {line}").unwrap();
        }
    }
}

fn trials(out: &mut String, trials: &[SetTrial]) {
    writeln!(out, "  tried, every layer on GPU:").unwrap();
    for t in trials {
        writeln!(
            out,
            "    {} GPU {:>11}  host {:>11}  {}",
            if t.fits { "fits" } else { "over" },
            gib(t.gpu_bytes),
            gib(t.host_bytes),
            t.label
        )
        .unwrap();
    }
}

/// Every number: each model's terms, then the combined budget of each GPU.
pub fn set_explain(p: &SetPlan, style: Style) -> String {
    let mut out = String::new();
    let index: Vec<u32> = p.gpus.iter().map(|g| g.gpu.index).collect();
    for m in &p.members {
        let pl = &m.plan;
        writeln!(
            out,
            "WEIGHT   {}: {} · {} · {} layers",
            m.name, pl.model.arch, pl.model.quant, pl.model.n_layer
        )
        .unwrap();
        let own: Vec<_> = pl
            .footprint
            .gpu
            .iter()
            .filter(|t| t.key != "headroom")
            .cloned()
            .collect();
        terms(&mut out, &own);
        writeln!(out, "  {}", "-".repeat(30)).unwrap();
        writeln!(
            out,
            "  {:<18}{:>11}   on {}, without the shared headroom",
            "adds",
            gib(m.added_bytes),
            on(m, &index)
        )
        .unwrap();
        terms(&mut out, &pl.footprint.host);
        writeln!(
            out,
            "  ctx {}: {}; KV cache {}; layers {}\n",
            pl.ctx,
            pl.ctx_reason,
            kv(m),
            layers_line(pl)
        )
        .unwrap();
    }
    writeln!(out, "BUDGET   {} models together", p.members.len()).unwrap();
    for g in &p.gpus {
        writeln!(out, "  GPU{} {}", g.gpu.index, g.gpu.name).unwrap();
        for (i, bytes) in &g.models {
            writeln!(out, "    {:>11}   {}", gib(*bytes), p.members[*i].name).unwrap();
        }
        writeln!(
            out,
            "    {:>11}   headroom, once per GPU: {}",
            gib(g.headroom),
            g.headroom_basis
        )
        .unwrap();
        writeln!(
            out,
            "    {:>11}   rounding: models.lock keeps footprints in steps of 0.01 GiB, one step per model",
            gib(g.rounding)
        )
        .unwrap();
        writeln!(
            out,
            "    {:>11}   total, of {} usable ({})",
            gib(g.bytes),
            gib(g.gpu.usable_bytes),
            g.gpu.usable_basis
        )
        .unwrap();
    }
    if p.gpus.len() > 1 {
        writeln!(
            out,
            "  all GPUs {:>11}   of {} usable",
            gib(p.gpu_bytes),
            gib(p.budget)
        )
        .unwrap();
    }
    if p.gpus[0].gpu.memory == MemoryKind::Unified {
        writeln!(
            out,
            "  RAM needed {:>11}   of {} available now ({}; unified memory: GPU side + host side, without headroom)",
            gib(p.host_need),
            gib(p.host_budget),
            p.host_basis
        )
        .unwrap();
    } else {
        writeln!(
            out,
            "  host total {:>11}   of {} available host memory",
            gib(p.host_need),
            gib(p.host_budget)
        )
        .unwrap();
    }
    writeln!(out, "\nBALANCE  ctx {}: {}", p.ctx, p.ctx_reason).unwrap();
    trials(&mut out, &p.trials);
    for w in &p.warnings {
        writeln!(out, "  {} {w}", style.yellow("!")).unwrap();
    }
    commands(&mut out, p, style);
    out
}

fn alternatives(out: &mut String, alternatives: &[SetAlternative], style: Style) {
    if alternatives.is_empty() {
        writeln!(
            out,
            "\nNo shorter context, smaller quant or CPU offload makes this set fit: take a model out."
        )
        .unwrap();
        return;
    }
    writeln!(out, "\n{}", style.bold("These fit:")).unwrap();
    for a in alternatives {
        writeln!(
            out,
            "  {}   {}{}   {}",
            style.bold(&a.label),
            if a.estimated { "~" } else { "" },
            gib1(a.gpu_bytes),
            style.dim(&format!("({})", a.how))
        )
        .unwrap();
        for m in &a.members {
            writeln!(
                out,
                "    {}: {}, ctx {}, {}, {}",
                m.name,
                m.quant,
                m.ctx,
                m.placement,
                gib(m.added_bytes)
            )
            .unwrap();
        }
    }
}

pub fn set_no_fit(n: &SetNoFit, explain: bool, style: Style) -> String {
    let mut out = String::new();
    let names: Vec<&str> = n.needs.iter().map(|m| m.name.as_str()).collect();
    writeln!(out, "{}\n", title(&names, n.ctx, style)).unwrap();
    let hw = hw_label(&n.gpus.iter().collect::<Vec<_>>());
    let why = match n.limit {
        "gpu" => format!(
            "{} short on {hw} ({} usable)",
            gib1(n.short_by),
            gib1(n.budget)
        ),
        "host" => format!(
            "{} short on RAM ({} available)",
            gib1(n.short_by),
            gib1(n.host_budget)
        ),
        _ => format!(
            "the memory of {hw} is enough in total, but no placement of the models on the GPUs holds them all"
        ),
    };
    writeln!(
        out,
        "{}\n",
        style.red(&format!("✗ Don't fit together: {why}"))
    )
    .unwrap();
    writeln!(out, "  with every layer on GPU, smallest KV cache:").unwrap();
    for m in &n.needs {
        writeln!(
            out,
            "    {:>11}   {}: {}, ctx {}, all {} layers{}",
            gib(m.added_bytes),
            m.name,
            m.quant,
            m.ctx,
            m.n_layer,
            if m.footprint.term("kv").is_some_and(|t| t.bytes > 0) {
                format!(", {} KV", m.kv.flag())
            } else {
                String::new()
            }
        )
        .unwrap();
        if explain {
            for t in m.footprint.gpu.iter().filter(|t| t.key != "headroom") {
                writeln!(
                    out,
                    "      {:<16}{:>11}   {}",
                    super::label(t.key),
                    gib(t.bytes),
                    t.detail
                )
                .unwrap();
            }
        }
    }
    writeln!(
        out,
        "    {:>11}   headroom, once per GPU, and rounding",
        gib(n.headroom + n.rounding)
    )
    .unwrap();
    writeln!(
        out,
        "    {:>11}   total, of {} usable",
        gib(n.gpu_bytes),
        gib(n.budget)
    )
    .unwrap();
    if explain {
        writeln!(
            out,
            "    {:>11}   host RAM, of {} available",
            gib(n.host_need),
            gib(n.host_budget)
        )
        .unwrap();
        writeln!(out, "\nBALANCE  ctx {}: {}", n.ctx, n.ctx_reason).unwrap();
        trials(&mut out, &n.trials);
    }
    alternatives(&mut out, &n.alternatives, style);
    out
}
