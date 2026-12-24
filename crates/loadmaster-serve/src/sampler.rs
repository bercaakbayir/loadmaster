//! The resource sampler: every [`INTERVAL`], read what each loaded model's process tree
//! uses and put it in the `resources` metric source (ADR 0020).
//!
//! The reading runs on a blocking thread, off the threads that proxy requests, and only
//! while a model has a process. So it takes nothing from the proxy.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use loadmaster_hw::sample::{Reading, Sampler};

use crate::metrics::resources::Usage;
use crate::supervisor::Supervisor;

/// How often the sampler reads.
pub const INTERVAL: Duration = Duration::from_secs(2);

/// What the sampler remembers of a model between two samples, for the CPU percent.
struct Before {
    pid: u32,
    cpu_seconds: f64,
    at: Instant,
}

/// The sampler's memory between samples.
#[derive(Default)]
pub struct Sampling {
    before: HashMap<String, Before>,
}

/// The models that have a process now, with its pid.
fn targets(sup: &Supervisor) -> Vec<(String, u32)> {
    sup.status()
        .into_iter()
        .filter_map(|s| Some((s.name, s.pid?)))
        .collect()
}

impl Sampling {
    /// Put `reading`, taken at `at` for `targets`, into the metric source. A model that is
    /// not in `targets` has no numbers any more.
    fn apply(
        &mut self,
        sup: &Supervisor,
        targets: &[(String, u32)],
        reading: Reading,
        at: Instant,
    ) {
        let resources = &sup.metrics.resources;
        for name in sup.names() {
            let Some((_, pid)) = targets.iter().find(|(n, _)| n == name) else {
                resources.set(name, None);
                self.before.remove(name);
                continue;
            };
            let Some(now) = reading.processes.get(pid) else {
                // The process is there but could not be read: every number is unknown.
                resources.set(name, Some(Usage::default()));
                self.before.remove(name);
                continue;
            };
            // CPU percent: the CPU time since the last sample of the same process, over
            // the time between the two samples.
            let cpu_percent = match (self.before.get(name), now.cpu_seconds) {
                (Some(b), Some(cpu)) if b.pid == *pid && at > b.at => {
                    let span = at.duration_since(b.at).as_secs_f64();
                    // A child that exited takes its CPU time with it: never below 0.
                    Some(((cpu - b.cpu_seconds) / span * 100.0).max(0.0))
                }
                _ => None,
            };
            match now.cpu_seconds {
                Some(cpu_seconds) => {
                    self.before.insert(
                        name.to_owned(),
                        Before {
                            pid: *pid,
                            cpu_seconds,
                            at,
                        },
                    );
                }
                None => {
                    self.before.remove(name);
                }
            }
            resources.set(
                name,
                Some(Usage {
                    memory_bytes: now.memory_bytes,
                    gpu_memory_bytes: now.gpu_memory_bytes,
                    gpu_memory: now.gpu_memory.clone(),
                    cpu_percent: cpu_percent.map(|p| (p * 10.0).round() / 10.0),
                    gpu_percent: now.gpu_percent,
                    processes: now.processes,
                }),
            );
        }
        resources.set_machine(reading.machine);
    }

    /// Take one sample now.
    pub async fn tick(&mut self, sup: &Supervisor, sampler: &Arc<dyn Sampler>) {
        let targets = targets(sup);
        if targets.is_empty() {
            // Nothing is loaded: clear the numbers and read nothing.
            self.apply(sup, &targets, Reading::default(), Instant::now());
            return;
        }
        let pids: Vec<u32> = targets.iter().map(|(_, pid)| *pid).collect();
        let reader = Arc::clone(sampler);
        let Ok(reading) = tokio::task::spawn_blocking(move || reader.sample(&pids)).await else {
            return;
        };
        self.apply(sup, &targets, reading, Instant::now());
    }
}

/// Sample every [`INTERVAL`], for as long as the server runs.
pub async fn run(sup: Arc<Supervisor>, sampler: Arc<dyn Sampler>) {
    let mut sampling = Sampling::default();
    loop {
        tokio::time::sleep(INTERVAL).await;
        // The split is reported from the sample that is due anyway: a load or an unload
        // never causes a reading of its own.
        let changed = sup.take_memory_changed();
        sampling.tick(&sup, &sampler).await;
        if changed {
            sup.report_memory();
        }
    }
}

#[cfg(test)]
mod tests {
    use loadmaster_hw::sample::{FakeSampler, MachineUse, ProcessUse};

    use super::*;
    use crate::process::LaunchSpec;
    use crate::supervisor::{ModelSpec, Options};

    fn supervisor() -> Arc<Supervisor> {
        let opts = Options {
            budget: 0,
            load_timeout: Duration::ZERO,
            idle_unload: Duration::ZERO,
            max_restarts: 0,
            backoff: Duration::ZERO,
            stop_grace: Duration::ZERO,
        };
        let spec = |name: &str| ModelSpec {
            name: name.into(),
            launch: LaunchSpec {
                argv: Vec::new(),
                env: Vec::new(),
                log: format!("{name}.log").into(),
                ready_path: "/health".into(),
            },
            bytes: 0,
            keep_warm: false,
            idle_unload: None,
        };
        Supervisor::new(opts, vec![spec("alpha"), spec("beta")])
    }

    fn reading(cpu_seconds: f64) -> Reading {
        Reading {
            processes: HashMap::from([(
                100,
                ProcessUse {
                    processes: 2,
                    memory_bytes: Some(5 << 30),
                    cpu_seconds: Some(cpu_seconds),
                    gpu_memory_bytes: Some(9 << 30),
                    gpu_memory: None,
                    gpu_percent: None,
                },
            )]),
            machine: Some(MachineUse {
                memory_total_bytes: 64 << 30,
                memory_used_bytes: 20 << 30,
                cpus: 16,
                gpus: Vec::new(),
            }),
        }
    }

    #[test]
    fn a_sample_becomes_the_models_numbers() {
        let sup = supervisor();
        let mut s = Sampling::default();
        let alpha = [("alpha".to_owned(), 100)];
        let t0 = Instant::now();

        // The first sample has no CPU percent: there is nothing to compare with.
        s.apply(&sup, &alpha, reading(10.0), t0);
        let u = sup.metrics.resources.usage("alpha").unwrap();
        assert_eq!(
            u,
            Usage {
                memory_bytes: Some(5 << 30),
                gpu_memory_bytes: Some(9 << 30),
                gpu_memory: None,
                cpu_percent: None,
                // The fake platform gives no GPU use: unknown, not 0.
                gpu_percent: None,
                processes: 2,
            }
        );
        assert_eq!(sup.metrics.resources.usage("beta"), None);
        assert_eq!(sup.metrics.resources.machine().unwrap().cpus, 16);

        // 7 CPU seconds in 2 seconds: 350 percent.
        s.apply(&sup, &alpha, reading(17.0), t0 + Duration::from_secs(2));
        let u = sup.metrics.resources.usage("alpha").unwrap();
        assert_eq!(u.cpu_percent, Some(350.0));

        // A restart gives a new pid: its CPU time does not compare with the old one's.
        let restarted = [("alpha".to_owned(), 200)];
        let mut r = reading(1.0);
        r.processes = HashMap::from([(200, r.processes.remove(&100).unwrap())]);
        s.apply(&sup, &restarted, r, t0 + Duration::from_secs(4));
        assert_eq!(
            sup.metrics.resources.usage("alpha").unwrap().cpu_percent,
            None
        );

        // A process that cannot be read: sampled, and every number unknown.
        s.apply(
            &sup,
            &restarted,
            Reading::default(),
            t0 + Duration::from_secs(6),
        );
        assert_eq!(sup.metrics.resources.usage("alpha"), Some(Usage::default()));

        // Unloaded: no numbers.
        s.apply(&sup, &[], Reading::default(), t0 + Duration::from_secs(8));
        assert_eq!(sup.metrics.resources.usage("alpha"), None);
        assert_eq!(sup.metrics.resources.machine(), None);
    }

    #[tokio::test]
    async fn nothing_is_read_while_no_model_has_a_process() {
        /// A sampler that fails the test if it is asked.
        struct Never;
        impl Sampler for Never {
            fn sample(&self, _roots: &[u32]) -> Reading {
                panic!("sampled with nothing loaded");
            }
        }
        let sup = supervisor();
        let never: Arc<dyn Sampler> = Arc::new(Never);
        Sampling::default().tick(&sup, &never).await;
        assert_eq!(sup.metrics.resources.usage("alpha"), None);
        // A fake sampler is a `Sampler` too.
        let fake: Arc<dyn Sampler> = Arc::new(FakeSampler::default());
        Sampling::default().tick(&sup, &fake).await;
    }
}
