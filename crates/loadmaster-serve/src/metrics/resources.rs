//! What each model's process uses now: memory, CPU, GPU memory and GPU use, and what the
//! whole machine uses (ADR 0020). The sampler task ([`crate::sampler`]) writes the numbers
//! here every few seconds; `/metrics` and `/loadmaster/status` read them.
//!
//! A number that the platform cannot give is `None`: `null` in the status JSON, and no
//! sample line in `/metrics`. It is never a guess.

use std::fmt::Write;
use std::sync::Mutex;

use loadmaster_hw::sample::{GpuMemory, MachineUse};
use serde::Serialize;
use serde_json::{Value, json};

use super::{Source, escape};

/// What one loaded model's process tree uses.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Usage {
    /// Resident system memory.
    pub memory_bytes: Option<u64>,
    pub gpu_memory_bytes: Option<u64>,
    /// The same per GPU; `None` when the platform does not say.
    pub gpu_memory: Option<Vec<GpuMemory>>,
    /// Percent of one CPU since the sample before: 400 is four busy CPUs. `None` in the
    /// first sample of a process.
    pub cpu_percent: Option<f64>,
    /// Percent of one GPU.
    pub gpu_percent: Option<f64>,
    /// Processes in the tree: the backend and its children.
    pub processes: usize,
}

#[derive(Default)]
struct Inner {
    /// `None` for a model that is not loaded, or not sampled yet.
    models: Vec<(String, Option<Usage>)>,
    machine: Option<MachineUse>,
}

pub struct Resources {
    inner: Mutex<Inner>,
}

impl Resources {
    /// `names` are the models, in lockfile order.
    pub fn new(names: &[String]) -> Self {
        Resources {
            inner: Mutex::new(Inner {
                models: names.iter().map(|n| (n.clone(), None)).collect(),
                machine: None,
            }),
        }
    }

    /// The newest sample of `name`, or `None` when it has no process.
    pub fn set(&self, name: &str, usage: Option<Usage>) {
        if let Some((_, u)) = self
            .inner
            .lock()
            .unwrap()
            .models
            .iter_mut()
            .find(|(n, _)| n == name)
        {
            *u = usage;
        }
    }

    pub fn set_machine(&self, machine: Option<MachineUse>) {
        self.inner.lock().unwrap().machine = machine;
    }

    pub fn usage(&self, name: &str) -> Option<Usage> {
        self.inner
            .lock()
            .unwrap()
            .models
            .iter()
            .find(|(n, _)| n == name)
            .and_then(|(_, u)| u.clone())
    }

    pub fn machine(&self) -> Option<MachineUse> {
        self.inner.lock().unwrap().machine.clone()
    }
}

impl Source for Resources {
    fn render(&self, o: &mut String) {
        let inner = self.inner.lock().unwrap();
        // A family has a sample only for a model with a known number.
        let mut family = |name: &str, help: &str, value: &dyn Fn(&Usage) -> Option<String>| {
            writeln!(o, "# HELP {name} {help}").unwrap();
            writeln!(o, "# TYPE {name} gauge").unwrap();
            for (m, u) in &inner.models {
                if let Some(v) = u.as_ref().and_then(value) {
                    writeln!(o, "{name}{{model=\"{}\"}} {v}", escape(m)).unwrap();
                }
            }
        };
        family(
            "loadmaster_model_memory_bytes",
            "Measured resident system memory of the model's processes.",
            &|u| u.memory_bytes.map(|v| v.to_string()),
        );
        family(
            "loadmaster_model_gpu_memory_bytes",
            "Measured GPU memory of the model's processes.",
            &|u| u.gpu_memory_bytes.map(|v| v.to_string()),
        );
        family(
            "loadmaster_model_cpu_percent",
            "CPU use of the model's processes, in percent of one CPU.",
            &|u| u.cpu_percent.map(|v| format!("{v:.1}")),
        );
        family(
            "loadmaster_model_gpu_percent",
            "GPU use of the model's processes, in percent of one GPU.",
            &|u| u.gpu_percent.map(|v| format!("{v:.1}")),
        );
        let Some(machine) = &inner.machine else {
            return;
        };
        let mut one = |name: &str, help: &str, value: String| {
            writeln!(o, "# HELP {name} {help}").unwrap();
            writeln!(o, "# TYPE {name} gauge").unwrap();
            writeln!(o, "{name} {value}").unwrap();
        };
        one(
            "loadmaster_host_memory_total_bytes",
            "System memory of the machine.",
            machine.memory_total_bytes.to_string(),
        );
        one(
            "loadmaster_host_memory_used_bytes",
            "System memory in use, by all processes.",
            machine.memory_used_bytes.to_string(),
        );
        one(
            "loadmaster_host_cpus",
            "Logical CPUs of the machine.",
            machine.cpus.to_string(),
        );
        let mut per_gpu =
            |name: &str,
             help: &str,
             value: &dyn Fn(&loadmaster_hw::sample::GpuUse) -> Option<String>| {
                writeln!(o, "# HELP {name} {help}").unwrap();
                writeln!(o, "# TYPE {name} gauge").unwrap();
                for g in &machine.gpus {
                    if let Some(v) = value(g) {
                        writeln!(o, "{name}{{gpu=\"{}\"}} {v}", g.index).unwrap();
                    }
                }
            };
        per_gpu(
            "loadmaster_gpu_memory_total_bytes",
            "Memory of the GPU.",
            &|g| Some(g.total_bytes.to_string()),
        );
        per_gpu(
            "loadmaster_gpu_memory_used_bytes",
            "GPU memory in use, by all processes.",
            &|g| g.used_bytes.map(|v| v.to_string()),
        );
        per_gpu(
            "loadmaster_gpu_percent",
            "GPU use, by all processes.",
            &|g| g.percent.map(|v| format!("{v:.1}")),
        );
    }

    /// `{"sampled": false}` for a model with no sample. Else the model's numbers, and the
    /// machine's under `machine`: the status answer is a list of models, so the machine's
    /// numbers repeat in each sampled model.
    fn status(&self, model: &str) -> Option<(&'static str, Value)> {
        let inner = self.inner.lock().unwrap();
        let (_, usage) = inner.models.iter().find(|(n, _)| n == model)?;
        let value = match usage {
            None => json!({ "sampled": false }),
            Some(u) => {
                let mut v = serde_json::to_value(u).expect("a usage is JSON");
                v["sampled"] = json!(true);
                v["machine"] = serde_json::to_value(&inner.machine).expect("a machine is JSON");
                v
            }
        };
        Some(("resources", value))
    }
}

#[cfg(test)]
mod tests {
    use loadmaster_hw::sample::GpuUse;

    use super::*;

    fn resources() -> Resources {
        let r = Resources::new(&["alpha".to_owned(), "beta".to_owned(), "off".to_owned()]);
        r.set(
            "alpha",
            Some(Usage {
                memory_bytes: Some(5 << 30),
                gpu_memory_bytes: Some(9 << 30),
                gpu_memory: None,
                cpu_percent: Some(312.5),
                gpu_percent: Some(87.0),
                processes: 2,
            }),
        );
        // A platform that gives memory only.
        r.set(
            "beta",
            Some(Usage {
                memory_bytes: Some(1 << 30),
                processes: 1,
                ..Usage::default()
            }),
        );
        r.set("nope", Some(Usage::default()));
        r.set_machine(Some(MachineUse {
            memory_total_bytes: 64 << 30,
            memory_used_bytes: 20 << 30,
            cpus: 16,
            gpus: vec![GpuUse {
                index: 0,
                name: "RTX 4090".into(),
                total_bytes: 24 << 30,
                used_bytes: Some(10 << 30),
                percent: None,
            }],
        }));
        r
    }

    #[test]
    fn status_has_the_numbers_and_null_for_what_is_unknown() {
        let r = resources();
        let (key, v) = r.status("alpha").unwrap();
        assert_eq!(key, "resources");
        assert_eq!(v["sampled"], true);
        assert_eq!(v["memory_bytes"], 5u64 << 30);
        assert_eq!(v["gpu_memory_bytes"], 9u64 << 30);
        assert_eq!(v["cpu_percent"], 312.5);
        assert_eq!(v["processes"], 2);
        assert_eq!(v["machine"]["memory_total_bytes"], 64u64 << 30);
        assert_eq!(v["machine"]["gpus"][0]["used_bytes"], 10u64 << 30);
        assert_eq!(v["machine"]["gpus"][0]["percent"], Value::Null);

        let (_, v) = r.status("beta").unwrap();
        assert_eq!(v["gpu_memory_bytes"], Value::Null);
        assert_eq!(v["cpu_percent"], Value::Null);
        assert_eq!(v["gpu_percent"], Value::Null);

        assert_eq!(r.status("off").unwrap().1, json!({ "sampled": false }));
        assert!(r.status("nope").is_none());
        // A model that unloads has no numbers left.
        r.set("alpha", None);
        assert_eq!(r.status("alpha").unwrap().1, json!({ "sampled": false }));
        assert_eq!(r.usage("alpha"), None);
    }

    #[test]
    fn metrics_text_has_no_sample_for_an_unknown_number() {
        let mut text = String::new();
        resources().render(&mut text);
        let has = |line: &str| text.lines().any(|l| l == line);
        for line in [
            "# TYPE loadmaster_model_gpu_memory_bytes gauge",
            "loadmaster_model_memory_bytes{model=\"alpha\"} 5368709120",
            "loadmaster_model_memory_bytes{model=\"beta\"} 1073741824",
            "loadmaster_model_gpu_memory_bytes{model=\"alpha\"} 9663676416",
            "loadmaster_model_cpu_percent{model=\"alpha\"} 312.5",
            "loadmaster_model_gpu_percent{model=\"alpha\"} 87.0",
            "loadmaster_host_memory_total_bytes 68719476736",
            "loadmaster_host_memory_used_bytes 21474836480",
            "loadmaster_host_cpus 16",
            "loadmaster_gpu_memory_total_bytes{gpu=\"0\"} 25769803776",
            "loadmaster_gpu_memory_used_bytes{gpu=\"0\"} 10737418240",
            "# TYPE loadmaster_gpu_percent gauge",
        ] {
            assert!(has(line), "no `{line}` in:\n{text}");
        }
        // Unknown is no sample, not 0.
        for absent in [
            "loadmaster_model_gpu_memory_bytes{model=\"beta\"}",
            "loadmaster_model_cpu_percent{model=\"beta\"}",
            "loadmaster_model_memory_bytes{model=\"off\"}",
            "loadmaster_gpu_percent{gpu=\"0\"}",
        ] {
            assert!(!text.contains(absent), "`{absent}` in:\n{text}");
        }
    }
}
