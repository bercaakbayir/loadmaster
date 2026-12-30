//! The layers view of a model: where each layer lives (each GPU or the CPU), and keys to move layers and MoE experts by hand. Each change is re-planned with the
//! planner's footprint and speed rules (`PlanRequest::placement`).

use loadmaster_plan::{Placement, Plan, Runtime};
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::style::Color;
use ratatui::text::{Line, Span};

use super::App;
use super::charts::{self, Part};
use super::widgets::{self, bold, fg, pal};

/// Where one layer slot lives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Dev {
    Gpu(usize),
    Cpu,
}

const CPU: Color = Color::Rgb(240, 146, 72);
const GPUS: [Color; 4] = [
    pal::WEIGHTS,
    pal::MMPROJ,
    pal::KV,
    Color::Rgb(232, 120, 180),
];

pub(super) fn dev_color(d: Dev) -> Color {
    match d {
        Dev::Gpu(i) => GPUS[i % GPUS.len()],
        Dev::Cpu => CPU,
    }
}

/// The device of each repeating layer, then of the output head (the last entry), and
/// whether each layer's routed experts stay on the CPU. llama.cpp offloads the output head
/// first, then the *last* `ngl - 1` layers (ADR 0004); `--n-cpu-moe k` keeps the experts of
/// the first `k` layers on the CPU; `--tensor-split` hands the GPU slots to each GPU in
/// order, the output head counting as one on the last.
pub(super) fn layer_map(pl: Placement, n_layer: u32, split: &[u32]) -> (Vec<Dev>, Vec<bool>) {
    let mut devs = vec![Dev::Cpu; n_layer as usize + 1];
    let slots: Vec<usize> = (0..n_layer as usize)
        .filter(|&il| pl.layer_on_gpu(il as u32, n_layer))
        .chain(pl.output_on_gpu(n_layer).then_some(n_layer as usize))
        .collect();
    let mut gpu = 0;
    let mut used = 0;
    for slot in slots {
        while split.get(gpu).is_some_and(|&n| used >= n) && gpu + 1 < split.len() {
            gpu += 1;
            used = 0;
        }
        devs[slot] = Dev::Gpu(gpu);
        used += 1;
    }
    let experts_cpu = (0..n_layer).map(|il| il < pl.n_cpu_moe).collect();
    (devs, experts_cpu)
}

/// One layer in the map. The letters say the same as the colours: `G0` is the first GPU,
/// `g0` the same with the experts of the layer on the CPU, `cp` the CPU.
fn cell(d: Dev, experts_cpu: bool) -> Span<'static> {
    let text = match (d, experts_cpu) {
        (Dev::Gpu(i), false) => format!("G{}", i % 10),
        (Dev::Gpu(i), true) => format!("g{}", i % 10),
        (Dev::Cpu, _) => "cp".to_owned(),
    };
    Span::styled(text, fg(Color::Black).bg(dev_color(d)))
}

/// The heading of a device's bar.
fn device(name: String, layers: &str) -> Line<'static> {
    Line::from(vec![
        Span::styled(name, bold(pal::TEXT)),
        Span::styled(format!(" · {layers}"), fg(pal::MUTED)),
    ])
}

impl App {
    fn layers_placement(&self, i: usize) -> Placement {
        let n = self.models.models[i].info.n_layer;
        self.models
            .placements
            .get(&i)
            .copied()
            .or_else(|| self.models.plans[i].as_ref().ok().map(|p| p.placement))
            .unwrap_or_else(|| Placement::full(n))
    }

    fn layers_set(&mut self, i: usize, pl: Option<Placement>) {
        match pl {
            Some(pl) => self.models.placements.insert(i, pl),
            None => self.models.placements.remove(&i),
        };
        self.models_replan_one(i);
        // Its fit may have changed and the table re-sorted: stay on the same model.
        self.models_select_model(i);
    }

    /// Whether the key was one of this view.
    pub(super) fn layers_key(&mut self, key: KeyEvent) -> bool {
        let Some(i) = self.models.selected() else {
            return false;
        };
        let m = &self.models.models[i].info;
        let (n, moe) = (m.n_layer, m.is_moe());
        let mut pl = self.layers_placement(i);
        match key.code {
            KeyCode::Char('+') | KeyCode::Char('=') => {
                pl.n_gpu_layers = (pl.n_gpu_layers + 1).min(n + 1);
            }
            KeyCode::Char('-') | KeyCode::Char('_') => {
                pl.n_gpu_layers = pl.n_gpu_layers.saturating_sub(1);
            }
            KeyCode::Char(']') if moe => pl.n_cpu_moe = (pl.n_cpu_moe + 1).min(n),
            KeyCode::Char('[') if moe => pl.n_cpu_moe = pl.n_cpu_moe.saturating_sub(1),
            KeyCode::Char('[') | KeyCode::Char(']') => {
                self.warn("not a mixture-of-experts model: there are no experts to move");
                return true;
            }
            KeyCode::Char('>') => pl = Placement::full(n),
            KeyCode::Char('<') => {
                pl = Placement {
                    n_gpu_layers: 0,
                    n_cpu_moe: 0,
                }
            }
            KeyCode::Char('0') => {
                self.layers_set(i, None);
                self.say("back to the planner's split");
                return true;
            }
            _ => return false,
        }
        self.layers_set(i, Some(pl));
        true
    }

    /// The view of model `i`, for a panel with room for `width` columns.
    pub(super) fn layers_lines(&self, i: usize, width: usize) -> Vec<Line<'static>> {
        let model = &self.models.models[i];
        let m = &model.info;
        let manual = self.models.placements.contains_key(&i);
        let mut lines: Vec<Line> = Vec::new();
        if self.settings.runtime_for(m) == Runtime::Vllm {
            lines.push(Line::from(Span::styled(
                "vLLM keeps every layer on the GPU (tensor parallel across GPUs); the split here is for llama.cpp. Press r for llama.cpp.",
                fg(pal::MUTED),
            )));
            return lines;
        }

        let pl = self.layers_placement(i);
        let plan = self.models.plans[i].as_ref();
        let auto = if manual {
            self.plan_at(model, None).ok()
        } else {
            None
        };
        let speed = |p: &Plan| p.speed.as_ref().map(|s| s.at[0].tok_s_x10);

        // The verdict and speed, against the planner's own split.
        match plan {
            Ok(p) => {
                let (txt, c) = if p.placement.is_full(m.n_layer) {
                    ("✓ everything on the GPU", pal::OK)
                } else if p.placement.gpu_layer_count(m.n_layer) == 0
                    && p.placement.n_gpu_layers == 0
                {
                    ("◐ everything on the CPU", pal::WARN)
                } else {
                    ("◐ split between GPU and CPU", pal::WARN)
                };
                let mut spans = vec![Span::styled(txt.to_owned(), bold(c))];
                if let Some(s) = &p.speed {
                    spans.push(Span::styled("   speed ", fg(pal::MUTED)));
                    spans.push(Span::styled(s.headline(), bold(pal::OK)));
                    if let (Some(now), Some(a)) = (speed(p), auto.as_ref().and_then(speed)) {
                        let pct = (f64::from(now.0 + now.1) / f64::from((a.0 + a.1).max(1)) - 1.0)
                            * 100.0;
                        spans.push(Span::styled(
                            format!(
                                "  ({:+.0}% vs the planner's {})",
                                pct,
                                loadmaster_plan::speed::band_text(a)
                            ),
                            fg(if pct < -1.0 { pal::BAD } else { pal::MUTED }),
                        ));
                    }
                }
                spans.push(Span::styled(
                    format!("   ctx {}  KV {}", p.ctx, p.kv.flag()),
                    fg(pal::MUTED),
                ));
                lines.push(Line::from(spans));
            }
            Err(e) => {
                lines.extend(widgets::ansi_text(&e.text).lines.into_iter().take(3));
            }
        }
        lines.push(Line::from(if manual {
            Span::styled("split set by hand · 0 resets it", bold(pal::WARN))
        } else {
            Span::styled("split chosen by the planner", fg(pal::MUTED))
        }));
        lines.push(Line::raw(""));

        // One memory bar per GPU, then host RAM.
        let gpus: Vec<&loadmaster_hw::Gpu> = match plan {
            Ok(p) if !p.gpus.is_empty() => p.gpus.iter().collect(),
            Ok(p) => vec![&p.gpu],
            Err(_) => self.snap.best_gpu().into_iter().collect(),
        };
        let split: Vec<u32> = plan
            .map(|p| p.footprint.per_device.iter().map(|d| d.layers).collect())
            .unwrap_or_default();
        let (devs, experts_cpu) = layer_map(pl, m.n_layer, &split);
        let count = |d: Dev| {
            devs[..m.n_layer as usize]
                .iter()
                .filter(|&&x| x == d)
                .count()
        };
        for (gi, g) in gpus.iter().enumerate() {
            let head = devs[m.n_layer as usize] == Dev::Gpu(gi);
            let layers = format!(
                "{} layers{}",
                count(Dev::Gpu(gi)),
                if head { " + output head" } else { "" }
            );
            let name = format!("GPU{} {}", g.index, g.name.trim_start_matches("NVIDIA "));
            let (parts, cap) = match plan {
                // A split over GPUs is planned as one size for each of them.
                Ok(p) if !p.footprint.per_device.is_empty() => {
                    let bytes = p.footprint.per_device.get(gi).map_or(0, |d| d.bytes);
                    let all = Part::new('=', pal::ACCENT, "weights, KV and buffers", bytes);
                    (vec![all], g.usable_bytes)
                }
                Ok(p) => (charts::terms(&p.footprint.gpu), p.budget),
                Err(_) => (Vec::new(), g.usable_bytes),
            };
            lines.push(device(name, &layers));
            lines.extend(charts::bar(parts, cap, width));
        }
        let (parts, cap) = match plan {
            Ok(p) => (charts::terms(&p.footprint.host), p.host_budget),
            Err(_) => (Vec::new(), self.snap.host.available_bytes),
        };
        let experts = experts_cpu.iter().filter(|&&e| e).count();
        let mut layers = format!("{} layers", count(Dev::Cpu));
        if experts > 0 {
            layers.push_str(&format!(" + the experts of {experts}"));
        }
        lines.push(device("CPU, host RAM".to_owned(), &layers));
        lines.extend(charts::bar(parts, cap, width));
        lines.push(Line::raw(""));

        // The layer map.
        let mut legend = vec![Span::styled("layer map  ", bold(pal::TEXT))];
        for (gi, g) in gpus.iter().enumerate() {
            legend.push(cell(Dev::Gpu(gi), false));
            legend.push(Span::styled(format!(" GPU{}  ", g.index), fg(pal::TEXT)));
        }
        legend.push(cell(Dev::Cpu, false));
        legend.push(Span::styled(" CPU  ", fg(pal::TEXT)));
        if m.is_moe() {
            legend.push(cell(Dev::Gpu(0), true));
            legend.push(Span::styled(" its experts on the CPU", fg(pal::TEXT)));
        }
        lines.push(Line::from(legend));
        let per_row = (width.saturating_sub(5) / 3).clamp(8, 32);
        for start in (0..m.n_layer as usize).step_by(per_row) {
            let mut spans = vec![Span::styled(format!("{start:>4} "), fg(pal::MUTED))];
            for il in start..(start + per_row).min(m.n_layer as usize) {
                spans.push(cell(devs[il], experts_cpu[il]));
                spans.push(Span::raw(" "));
            }
            lines.push(Line::from(spans));
        }
        let head = devs[m.n_layer as usize];
        lines.push(Line::from(vec![
            Span::styled(" out ", fg(pal::MUTED)),
            cell(head, false),
            Span::styled(" output head", fg(pal::MUTED)),
        ]));
        lines.push(Line::raw(""));

        // The command for this split.
        lines.push(Line::from(vec![
            Span::styled("-ngl ", fg(pal::MUTED)),
            Span::styled(
                pl.n_gpu_layers.min(m.n_layer + 1).to_string(),
                bold(pal::TEXT),
            ),
            Span::styled(
                format!(
                    "  ({} of {} layers + output head)",
                    pl.gpu_layer_count(m.n_layer),
                    m.n_layer
                ),
                fg(pal::MUTED),
            ),
            if m.is_moe() {
                Span::styled(format!("   --n-cpu-moe {}", pl.n_cpu_moe), bold(pal::TEXT))
            } else {
                Span::raw("")
            },
        ]));
        if let Ok(p) = plan {
            lines.push(Line::from(Span::styled(
                loadmaster_plan::emit::command(p),
                fg(pal::ACCENT),
            )));
        }
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{app, press, screen};
    use super::*;

    #[test]
    fn map_puts_the_last_layers_and_the_head_on_the_gpu() {
        let pl = Placement {
            n_gpu_layers: 3,
            n_cpu_moe: 0,
        };
        let (devs, experts) = layer_map(pl, 4, &[]);
        assert_eq!(
            devs,
            vec![Dev::Cpu, Dev::Cpu, Dev::Gpu(0), Dev::Gpu(0), Dev::Gpu(0)]
        );
        assert!(experts.iter().all(|e| !e));
        // Two GPUs, 3 + 2 slots: the head counts as one on the last.
        let (devs, _) = layer_map(Placement::full(4), 4, &[3, 2]);
        assert_eq!(
            devs,
            vec![
                Dev::Gpu(0),
                Dev::Gpu(0),
                Dev::Gpu(0),
                Dev::Gpu(1),
                Dev::Gpu(1)
            ]
        );
        let (_, experts) = layer_map(
            Placement {
                n_gpu_layers: 5,
                n_cpu_moe: 2,
            },
            4,
            &[],
        );
        assert_eq!(experts, vec![true, true, false, false]);
    }

    #[test]
    fn moving_layers_replans_memory_speed_and_command() {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Char('p'));
        let s = screen(&mut a);
        assert!(
            s.contains("layer map") && s.contains("chosen by the planner"),
            "{s}"
        );
        let i = a.models.selected().unwrap();
        let n = a.models.models[i].info.n_layer;
        let before = a.models.plans[i].as_ref().unwrap().footprint.gpu_bytes;
        for _ in 0..10 {
            press(&mut a, KeyCode::Char('-'));
        }
        let p = a.models.plans[i].as_ref().unwrap();
        assert_eq!(p.placement.n_gpu_layers, n + 1 - 10);
        assert!(p.footprint.gpu_bytes < before);
        assert!(p.argv.contains(&(n + 1 - 10).to_string()));
        let s = screen(&mut a);
        assert!(
            s.contains("set by hand") && s.contains("vs the planner"),
            "{s}"
        );
        // The table follows.
        assert_eq!(a.models.fits[i], super::super::models::Fit::Offload);
        press(&mut a, KeyCode::Char('0'));
        assert!(a.models.plans[i].as_ref().unwrap().placement.is_full(n));
        press(&mut a, KeyCode::Char('<'));
        assert_eq!(
            a.models.plans[i].as_ref().unwrap().placement.n_gpu_layers,
            0
        );
        press(&mut a, KeyCode::Char('>'));
        assert!(a.models.plans[i].as_ref().unwrap().placement.is_full(n));
    }

    #[test]
    fn experts_move_only_on_moe_models() {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Char('p'));
        let i = a.models.selected().unwrap();
        assert!(
            a.models.models[i].info.is_moe(),
            "fit sort puts the 30B-A3B first"
        );
        press(&mut a, KeyCode::Char(']'));
        press(&mut a, KeyCode::Char(']'));
        assert_eq!(a.models.plans[i].as_ref().unwrap().placement.n_cpu_moe, 2);
        assert!(screen(&mut a).contains("experts on the CPU"));
        let dense = (0..a.models.models.len())
            .find(|&j| !a.models.models[j].info.is_moe())
            .unwrap();
        a.models_select_model(dense);
        press(&mut a, KeyCode::Char(']'));
        assert!(a.toast.as_ref().is_some_and(|t| t.bad));
    }
}
