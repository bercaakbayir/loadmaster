//! The Layers screen: where each layer of the selected model lives (each GPU or the CPU),
//! and keys to move layers and MoE experts by hand. Each change is re-planned with the
//! planner's footprint and speed rules (`PlanRequest::placement`).

use loadmaster_plan::explain::gib1;
use loadmaster_plan::{Placement, Plan, Runtime};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use super::App;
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

    pub(super) fn layers_key(&mut self, key: KeyEvent) {
        let Some(i) = self.models.selected() else {
            return;
        };
        let m = &self.models.models[i].info;
        let (n, moe) = (m.n_layer, m.is_moe());
        let mut pl = self.layers_placement(i);
        match key.code {
            KeyCode::Up | KeyCode::Char('k') | KeyCode::Down | KeyCode::Char('j') => {
                return self.models_key(key);
            }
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
                return;
            }
            KeyCode::Char('G') => pl = Placement::full(n),
            KeyCode::Char('C') => {
                pl = Placement {
                    n_gpu_layers: 0,
                    n_cpu_moe: 0,
                }
            }
            KeyCode::Char('0') => {
                self.layers_set(i, None);
                self.say("back to the planner's split");
                return;
            }
            KeyCode::Char('a') | KeyCode::Char('c') | KeyCode::Enter | KeyCode::Char('e') => {
                return self.models_key(key);
            }
            _ => return,
        }
        self.layers_set(i, Some(pl));
    }

    pub(super) fn layers_draw(&self, f: &mut Frame, area: Rect) {
        let Some(i) = self.models.selected() else {
            f.render_widget(
                Paragraph::new(Span::styled(
                    "  pick a model on the Models screen (1)",
                    fg(pal::MUTED),
                ))
                .block(widgets::panel("layers")),
                area,
            );
            return;
        };
        let model = &self.models.models[i];
        let m = &model.info;
        let manual = self.models.placements.contains_key(&i);
        let block = widgets::panel(format!("layers · {}", model.name)).title_top(
            Line::from(if manual {
                Span::styled(" split set by hand · 0 resets ", bold(pal::WARN))
            } else {
                Span::styled(" split chosen by the planner ", fg(pal::MUTED))
            })
            .right_aligned(),
        );
        let inner = block.inner(area);
        f.render_widget(block, area);

        let runtime = self.settings.runtime_for(m);
        let mut lines: Vec<Line> = Vec::new();
        if runtime == Runtime::Vllm {
            lines.push(Line::from(Span::styled(
                " vLLM keeps every layer on the GPU (tensor parallel across GPUs); the split here is for llama.cpp. Press r for llama.cpp.",
                fg(pal::MUTED),
            )));
            f.render_widget(
                Paragraph::new(lines).wrap(ratatui::widgets::Wrap { trim: false }),
                inner,
            );
            return;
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
                let mut spans = vec![Span::styled(format!(" {txt}"), bold(c))];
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
                for l in widgets::ansi_text(&e.text).lines.into_iter().take(3) {
                    let mut spans = vec![Span::raw(" ")];
                    spans.extend(l.spans);
                    lines.push(Line::from(spans));
                }
            }
        }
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
        let bar_w = inner.width.saturating_sub(76).clamp(8, 50);
        let name_w = if inner.width < 96 { 18 } else { 24 };
        for (gi, g) in gpus.iter().enumerate() {
            let (used, cap) = match plan {
                Ok(p) if !p.footprint.per_device.is_empty() => (
                    p.footprint.per_device.get(gi).map_or(0, |d| d.bytes),
                    g.usable_bytes,
                ),
                Ok(p) => (p.footprint.gpu_bytes, p.budget),
                Err(_) => (0, g.usable_bytes),
            };
            let head = devs[m.n_layer as usize] == Dev::Gpu(gi);
            let mut spans = vec![
                Span::styled(" ■ ", bold(dev_color(Dev::Gpu(gi)))),
                Span::styled(
                    format!(
                        "GPU{} {:<name_w$}",
                        g.index,
                        super::truncate(g.name.trim_start_matches("NVIDIA "), name_w)
                    ),
                    bold(pal::TEXT),
                ),
            ];
            spans.extend(widgets::meter(bar_w, used as f64 / cap.max(1) as f64));
            spans.push(Span::styled(
                format!(
                    "  {} of {}  · {} layers{}",
                    gib1(used),
                    gib1(cap),
                    count(Dev::Gpu(gi)),
                    if head { " + out" } else { "" }
                ),
                fg(pal::TEXT),
            ));
            lines.push(Line::from(spans));
        }
        let (host_used, host_cap) = match plan {
            Ok(p) => (p.footprint.host_bytes, p.host_budget),
            Err(_) => (0, self.snap.host.available_bytes),
        };
        let experts = experts_cpu.iter().filter(|&&e| e).count();
        let mut spans = vec![
            Span::styled(" ■ ", bold(CPU)),
            Span::styled(format!("CPU  {:<name_w$}", "host RAM"), bold(pal::TEXT)),
        ];
        spans.extend(widgets::meter(
            bar_w,
            host_used as f64 / host_cap.max(1) as f64,
        ));
        spans.push(Span::styled(
            format!(
                "  {} of {}  · {} layers{}",
                gib1(host_used),
                gib1(host_cap),
                count(Dev::Cpu),
                if experts > 0 {
                    format!(" + experts of {experts}")
                } else {
                    String::new()
                }
            ),
            fg(pal::TEXT),
        ));
        lines.push(Line::from(spans));
        lines.push(Line::raw(""));

        // The layer map.
        lines.push(Line::from(vec![
            Span::styled(" layer map ", bold(pal::TEXT)),
            Span::styled(
                "first layer top-left · the last layers go to the GPU first",
                fg(pal::MUTED),
            ),
        ]));
        let per_row = ((inner.width.saturating_sub(8)) / 3).clamp(8, 32) as usize;
        for start in (0..m.n_layer as usize).step_by(per_row) {
            let mut spans = vec![Span::styled(format!(" {start:>4} "), fg(pal::MUTED))];
            for il in start..(start + per_row).min(m.n_layer as usize) {
                let c = dev_color(devs[il]);
                if experts_cpu[il] && devs[il] != Dev::Cpu {
                    // Attention on the GPU (top), routed experts on the CPU (bottom).
                    spans.push(Span::styled("▀▀", Style::default().fg(c).bg(CPU)));
                } else if devs[il] == Dev::Cpu {
                    // Another character, so the map reads without colour.
                    spans.push(Span::styled("░░", fg(c)));
                } else {
                    spans.push(Span::styled("██", fg(c)));
                }
                spans.push(Span::raw(" "));
            }
            lines.push(Line::from(spans));
        }
        let head = devs[m.n_layer as usize];
        lines.push(Line::from(vec![
            Span::styled("  out ", fg(pal::MUTED)),
            Span::styled(
                if head == Dev::Cpu { "░░" } else { "██" },
                fg(dev_color(head)),
            ),
            Span::styled(" output head", fg(pal::MUTED)),
        ]));
        let mut legend = vec![Span::raw("      ")];
        for gi in 0..gpus.len() {
            legend.push(Span::styled("■ ", fg(dev_color(Dev::Gpu(gi)))));
            legend.push(Span::styled(format!("GPU{gi}  "), fg(pal::TEXT)));
        }
        legend.push(Span::styled("░ ", fg(CPU)));
        legend.push(Span::styled("CPU  ", fg(pal::TEXT)));
        if m.is_moe() {
            legend.push(Span::styled("▀▀", Style::default().fg(GPUS[0]).bg(CPU)));
            legend.push(Span::styled(
                " attention on GPU, experts on CPU",
                fg(pal::TEXT),
            ));
        }
        lines.push(Line::from(legend));
        lines.push(Line::raw(""));

        // The command for this split.
        lines.push(Line::from(vec![
            Span::styled(" -ngl ", fg(pal::MUTED)),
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
            lines.push(Line::from(vec![
                Span::raw(" "),
                Span::styled(loadmaster_plan::emit::command(p), fg(pal::ACCENT)),
            ]));
        }

        let [body, keys] =
            Layout::vertical([Constraint::Min(4), Constraint::Length(2)]).areas(inner);
        let lines: Vec<Line> = lines
            .iter()
            .flat_map(|l| widgets::wrap(l, body.width.into(), 3))
            .collect();
        f.render_widget(Paragraph::new(lines), body);
        let mut k = vec![
            ("+ −", "layer to GPU / CPU"),
            ("G", "all on GPU"),
            ("C", "all on CPU"),
        ];
        if m.is_moe() {
            k.push(("[ ]", "experts back to GPU / to CPU"));
        }
        k.extend([
            ("0", "planner's split"),
            ("a", "add to models.lock"),
            ("c", "copy"),
        ]);
        // On as many lines as they need, the last lines of the panel.
        let mut rows = vec![Line::raw("")];
        for (key, what) in k {
            let wide = key.chars().count() + what.chars().count() + 4;
            if rows
                .last()
                .is_some_and(|r| r.width() + wide > keys.width.into())
            {
                rows.push(Line::raw(""));
            }
            let Some(row) = rows.last_mut() else { continue };
            row.push_span(Span::styled(format!(" {key} "), bold(pal::ACCENT)));
            row.push_span(Span::styled(format!("{what}  "), fg(pal::MUTED)));
        }
        f.render_widget(Paragraph::new(rows), keys);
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
        press(&mut a, KeyCode::Char('4'));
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
        // The Models table follows.
        assert_eq!(a.models.fits[i], super::super::models::Fit::Offload);
        press(&mut a, KeyCode::Char('0'));
        assert!(a.models.plans[i].as_ref().unwrap().placement.is_full(n));
    }

    #[test]
    fn experts_move_only_on_moe_models() {
        let mut a = app("rtx 3090");
        press(&mut a, KeyCode::Char('4'));
        let i = a.models.selected().unwrap();
        assert!(
            a.models.models[i].info.is_moe(),
            "fit sort puts the 30B-A3B first"
        );
        press(&mut a, KeyCode::Char(']'));
        press(&mut a, KeyCode::Char(']'));
        assert_eq!(a.models.plans[i].as_ref().unwrap().placement.n_cpu_moe, 2);
        assert!(screen(&mut a).contains("experts on CPU"));
        let dense = (0..a.models.models.len())
            .find(|&j| !a.models.models[j].info.is_moe())
            .unwrap();
        a.models_select_model(dense);
        press(&mut a, KeyCode::Char(']'));
        assert!(a.toast.as_ref().is_some_and(|t| t.bad));
    }
}
