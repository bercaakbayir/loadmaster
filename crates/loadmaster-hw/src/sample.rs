//! What processes use right now: memory, CPU time, GPU memory and GPU use (ADR 0020).
//!
//! A [`Sampler`] reads, for each root pid it is given, the process and all its children.
//! A number the platform cannot give for a process is `None`. It is never estimated.
//!
//! | | Linux | macOS | Windows |
//! |---|---|---|---|
//! | memory, CPU time | `/proc` | `ps` | unknown |
//! | GPU memory, GPU use (NVIDIA) | NVML | - | NVML (memory unknown under WDDM) |
//! | GPU memory, GPU use (Apple) | - | unknown | - |

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

use serde::Serialize;

use crate::{HwProvider, MemoryKind, SystemHw};

/// One process tree: a root pid and every process below it.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ProcessUse {
    /// How many processes are in the tree; 0 when the root is gone.
    pub processes: usize,
    /// Resident memory of the tree. Pages shared between its processes count once each.
    pub memory_bytes: Option<u64>,
    /// CPU time the tree's live processes have used since each started, user and system.
    pub cpu_seconds: Option<f64>,
    /// GPU memory of the tree, over all GPUs.
    pub gpu_memory_bytes: Option<u64>,
    /// The same, for each GPU that can say it; `None` without an NVIDIA driver.
    pub gpu_memory: Option<Vec<GpuMemory>>,
    /// GPU use of the tree in percent of one GPU, over all GPUs.
    pub gpu_percent: Option<f64>,
}

/// What one process tree has on one GPU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GpuMemory {
    pub index: u32,
    pub used_bytes: Option<u64>,
}

/// One GPU, whoever uses it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GpuUse {
    pub index: u32,
    pub name: String,
    pub total_bytes: u64,
    /// `None` on unified memory: the GPU has no memory of its own to count.
    pub used_bytes: Option<u64>,
    pub percent: Option<f64>,
}

/// The whole machine, whoever uses it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MachineUse {
    pub memory_total_bytes: u64,
    pub memory_used_bytes: u64,
    /// Logical CPUs. A process that keeps all of them busy shows `cpus x 100` percent.
    pub cpus: u32,
    pub gpus: Vec<GpuUse>,
}

/// One reading.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Reading {
    /// By root pid. A root that no longer runs has no entry.
    pub processes: HashMap<u32, ProcessUse>,
    /// `None` when the machine could not be read.
    pub machine: Option<MachineUse>,
}

pub trait Sampler: Send + Sync {
    /// Read the process trees under `roots`, and the machine.
    fn sample(&self, roots: &[u32]) -> Reading;
}

/// A fixed reading, for tests. Roots that are not in it have no entry in the answer.
#[derive(Debug, Default)]
pub struct FakeSampler(pub Mutex<Reading>);

impl FakeSampler {
    pub fn set(&self, reading: Reading) {
        *self.0.lock().unwrap() = reading;
    }
}

impl Sampler for FakeSampler {
    fn sample(&self, roots: &[u32]) -> Reading {
        let all = self.0.lock().unwrap().clone();
        Reading {
            processes: all
                .processes
                .into_iter()
                .filter(|(pid, _)| roots.contains(pid))
                .collect(),
            machine: all.machine,
        }
    }
}

/// One row of the process table.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Proc {
    pid: u32,
    ppid: u32,
    rss_bytes: u64,
    cpu_seconds: f64,
}

/// `root` and every process below it.
fn tree(table: &[Proc], root: u32) -> Vec<Proc> {
    let Some(first) = table.iter().find(|p| p.pid == root) else {
        return Vec::new();
    };
    let mut out = vec![*first];
    let mut next = 0;
    while next < out.len() {
        let parent = out[next].pid;
        next += 1;
        for p in table {
            if p.ppid == parent && !out.iter().any(|o| o.pid == p.pid) {
                out.push(*p);
            }
        }
    }
    out
}

/// A `ps` CPU time: `M:SS.ss` (macOS), `HH:MM:SS` or `D-HH:MM:SS` (Linux, BSD).
#[cfg_attr(not(all(unix, not(target_os = "linux"))), allow(dead_code))]
fn parse_cputime(s: &str) -> Option<f64> {
    let (days, rest) = match s.split_once('-') {
        Some((d, rest)) => (d.parse::<f64>().ok()?, rest),
        None => (0.0, s),
    };
    let mut seconds = 0.0;
    for part in rest.split(':') {
        seconds = seconds * 60.0 + part.parse::<f64>().ok()?;
    }
    Some(days * 86400.0 + seconds)
}

/// The output of `ps -axo pid=,ppid=,rss=,time=` (`rss` is in KiB).
#[cfg_attr(not(all(unix, not(target_os = "linux"))), allow(dead_code))]
fn parse_ps(text: &str) -> Vec<Proc> {
    text.lines()
        .filter_map(|line| {
            let mut f = line.split_whitespace();
            Some(Proc {
                pid: f.next()?.parse().ok()?,
                ppid: f.next()?.parse().ok()?,
                rss_bytes: f.next()?.parse::<u64>().ok()? * 1024,
                cpu_seconds: parse_cputime(f.next()?)?,
            })
        })
        .collect()
}

/// One `/proc/<pid>/stat` line. The command name is in brackets and can hold spaces and
/// brackets, so the fields are counted from the last `)`. `tick` is seconds per clock tick
/// and `page` is bytes per page.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_stat(line: &str, tick: f64, page: u64) -> Option<Proc> {
    let pid = line.split_whitespace().next()?.parse().ok()?;
    let rest = &line[line.rfind(')')? + 1..];
    // After the name: state(0) ppid(1) ... utime(11) stime(12) ... rss(21).
    let f: Vec<&str> = rest.split_whitespace().collect();
    let n = |i: usize| f.get(i)?.parse::<u64>().ok();
    Some(Proc {
        pid,
        ppid: n(1)? as u32,
        rss_bytes: n(21)? * page,
        cpu_seconds: (n(11)? + n(12)?) as f64 * tick,
    })
}

/// Every process on the machine; `None` where there is no way to list them.
#[cfg(target_os = "linux")]
fn table() -> Option<Vec<Proc>> {
    // USER_HZ, the unit of utime and stime in /proc, is 100 on every Linux architecture.
    const TICK: f64 = 0.01;
    // The page size, from this process: its own `stat` and `status` give the same
    // resident memory in pages and in kB.
    let page = (|| {
        let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
        let pages = parse_stat(&stat, TICK, 1)?.rss_bytes;
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let kb: u64 = status
            .lines()
            .find_map(|l| l.strip_prefix("VmRSS:"))?
            .split_whitespace()
            .next()?
            .parse()
            .ok()?;
        // The two reads are moments apart, so round to a power of two.
        (pages > 0).then(|| (kb * 1024 / pages).next_power_of_two())
    })()
    .filter(|p| (4096..=65536).contains(p))
    .unwrap_or(4096);
    let dir = std::fs::read_dir("/proc").ok()?;
    Some(
        dir.filter_map(|e| {
            let name = e.ok()?.file_name();
            let pid: u32 = name.to_str()?.parse().ok()?;
            let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
            parse_stat(&stat, TICK, page)
        })
        .collect(),
    )
}

#[cfg(all(unix, not(target_os = "linux")))]
fn table() -> Option<Vec<Proc>> {
    let out = std::process::Command::new("ps")
        .args(["-axo", "pid=,ppid=,rss=,time="])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| parse_ps(&String::from_utf8_lossy(&out.stdout)))
}

#[cfg(not(unix))]
fn table() -> Option<Vec<Proc>> {
    None
}

/// Why this platform gives no per-process numbers, for a command to say at run time.
/// `None` where the sampler works (Linux and macOS).
pub fn unsupported() -> Option<&'static str> {
    (!cfg!(unix)).then_some(
        "the memory and CPU of each model are not measured on this platform (it needs Linux \
         or macOS): `status` has no resource numbers and `history` has no resource fingerprint",
    )
}

/// What NVML says: GPU memory and GPU use by pid, and use by GPU index.
#[derive(Default)]
struct Nvidia {
    /// By GPU index, then by pid. `None` for a GPU that would not list its processes.
    memory: BTreeMap<u32, Option<HashMap<u32, Option<u64>>>>,
    /// `None` when NVML has no per-process use to give (an old driver, no samples yet).
    percent: Option<HashMap<u32, f64>>,
    gpu_percent: HashMap<u32, f64>,
}

/// The GPU side of the live sampler.
pub struct SystemSampler {
    #[cfg(feature = "cuda")]
    nvml: Option<nvml_wrapper::Nvml>,
}

impl Default for SystemSampler {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemSampler {
    pub fn new() -> Self {
        SystemSampler {
            #[cfg(feature = "cuda")]
            nvml: nvml_wrapper::Nvml::init().ok(),
        }
    }

    /// `None` when there is no NVIDIA driver.
    #[cfg(feature = "cuda")]
    fn nvidia(&self) -> Option<Nvidia> {
        use nvml_wrapper::enums::device::UsedGpuMemory;
        let nvml = self.nvml.as_ref()?;
        let mut out = Nvidia {
            percent: Some(HashMap::new()),
            ..Nvidia::default()
        };
        for i in 0..nvml.device_count().ok()? {
            let Ok(dev) = nvml.device_by_index(i) else {
                out.memory.insert(i, None);
                continue;
            };
            if let Ok(u) = dev.utilization_rates() {
                out.gpu_percent.insert(i, f64::from(u.gpu));
            }
            let listed = dev.running_compute_processes().ok().map(|all| {
                all.into_iter()
                    .map(|p| match p.used_gpu_memory {
                        UsedGpuMemory::Used(b) => (p.pid, Some(b)),
                        UsedGpuMemory::Unavailable => (p.pid, None),
                    })
                    .collect()
            });
            out.memory.insert(i, listed);
            // The newest sample of each process, from NVML's own buffer.
            match dev.process_utilization_stats(None) {
                Ok(samples) => {
                    let mut newest: HashMap<u32, (u64, u32)> = HashMap::new();
                    for s in samples {
                        let e = newest.entry(s.pid).or_insert((s.timestamp, s.sm_util));
                        if s.timestamp >= e.0 {
                            *e = (s.timestamp, s.sm_util);
                        }
                    }
                    if let Some(all) = out.percent.as_mut() {
                        for (pid, (_, util)) in newest {
                            *all.entry(pid).or_insert(0.0) += f64::from(util);
                        }
                    }
                }
                // No samples in the buffer is not an error: nothing ran on this GPU.
                Err(nvml_wrapper::error::NvmlError::NotFound) => {}
                Err(_) => out.percent = None,
            }
        }
        Some(out)
    }

    #[cfg(not(feature = "cuda"))]
    fn nvidia(&self) -> Option<Nvidia> {
        None
    }
}

fn process_use(table: Option<&[Proc]>, nvidia: Option<&Nvidia>, root: u32) -> Option<ProcessUse> {
    let procs = tree(table?, root);
    if procs.is_empty() {
        return None;
    }
    let (gpu_memory, gpu_percent) = match nvidia {
        // No NVIDIA driver: nothing here can say what a process has on a GPU.
        None => (None, None),
        Some(nv) => (
            // A process that NVML does not list has nothing on a GPU.
            Some(
                nv.memory
                    .iter()
                    .map(|(index, by_pid)| GpuMemory {
                        index: *index,
                        used_bytes: by_pid.as_ref().and_then(|by_pid| {
                            procs
                                .iter()
                                .map(|p| by_pid.get(&p.pid).copied().unwrap_or(Some(0)))
                                .sum()
                        }),
                    })
                    .collect::<Vec<_>>(),
            ),
            nv.percent.as_ref().map(|by_pid| {
                procs
                    .iter()
                    .map(|p| by_pid.get(&p.pid).copied().unwrap_or(0.0))
                    .sum()
            }),
        ),
    };
    Some(ProcessUse {
        processes: procs.len(),
        memory_bytes: Some(procs.iter().map(|p| p.rss_bytes).sum()),
        cpu_seconds: Some(procs.iter().map(|p| p.cpu_seconds).sum()),
        // Over all GPUs, and unknown if one of them is unknown.
        gpu_memory_bytes: gpu_memory
            .as_ref()
            .and_then(|all| all.iter().map(|g| g.used_bytes).sum()),
        gpu_memory,
        gpu_percent,
    })
}

impl Sampler for SystemSampler {
    fn sample(&self, roots: &[u32]) -> Reading {
        let table = table();
        let nvidia = self.nvidia();
        let processes = roots
            .iter()
            .filter_map(|root| {
                Some((
                    *root,
                    process_use(table.as_deref(), nvidia.as_ref(), *root)?,
                ))
            })
            .collect();
        let machine = SystemHw.snapshot().ok().map(|snap| MachineUse {
            memory_total_bytes: snap.host.total_bytes,
            memory_used_bytes: snap
                .host
                .total_bytes
                .saturating_sub(snap.host.available_bytes),
            cpus: std::thread::available_parallelism().map_or(1, |n| n.get() as u32),
            gpus: snap
                .gpus
                .iter()
                .map(|g| GpuUse {
                    index: g.index,
                    name: g.name.clone(),
                    total_bytes: g.total_bytes,
                    used_bytes: (g.memory == MemoryKind::Dedicated).then(|| g.in_use_bytes()),
                    percent: nvidia
                        .as_ref()
                        .filter(|_| g.vendor == crate::Vendor::Nvidia)
                        .and_then(|nv| nv.gpu_percent.get(&g.index).copied()),
                })
                .collect(),
        });
        Reading { processes, machine }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(pid: u32, ppid: u32, rss_kib: u64, cpu_seconds: f64) -> Proc {
        Proc {
            pid,
            ppid,
            rss_bytes: rss_kib * 1024,
            cpu_seconds,
        }
    }

    #[test]
    fn ps_output_parses() {
        // macOS, then the Linux forms of `time`.
        let text = "    1     0   15024   8:38.67\n  714     1    4512   0:00.03\n 9001   714 5242880 123:45.50\n   12     1     100 01:02:03\n   13     1     100 2-01:02:03\n garbage line\n";
        assert_eq!(
            parse_ps(text),
            [
                p(1, 0, 15024, 518.67),
                p(714, 1, 4512, 0.03),
                p(9001, 714, 5242880, 7425.5),
                p(12, 1, 100, 3723.0),
                p(13, 1, 100, 176523.0),
            ]
        );
    }

    #[test]
    fn proc_stat_parses_with_any_command_name() {
        let line = "4242 (llama server) (x)) S 714 4242 4242 0 -1 4194304 100 0 0 0 250 50 0 0 20 0 8 0 12345 1000000 2560 18446744073709551615 1 1 0 0 0 0 0 0 0 0 0 0 17 3 0 0 0 0 0";
        assert_eq!(
            parse_stat(line, 0.01, 4096),
            Some(Proc {
                pid: 4242,
                ppid: 714,
                rss_bytes: 2560 * 4096,
                cpu_seconds: 3.0,
            })
        );
        assert_eq!(parse_stat("not a stat line", 0.01, 4096), None);
    }

    #[test]
    fn a_tree_is_the_root_and_everything_below_it() {
        let table = [
            p(1, 0, 10, 1.0),
            p(100, 1, 1000, 2.0),
            p(101, 100, 2000, 3.0),
            p(102, 101, 4000, 4.0),
            p(200, 1, 8000, 5.0),
        ];
        let pids = |root| tree(&table, root).iter().map(|p| p.pid).collect::<Vec<_>>();
        assert_eq!(pids(100), [100, 101, 102]);
        assert_eq!(pids(200), [200]);
        assert_eq!(pids(999), [] as [u32; 0]);

        // No NVIDIA driver: memory and CPU are known, the GPU numbers are unknown.
        let u = process_use(Some(&table), None, 100).unwrap();
        assert_eq!(
            u,
            ProcessUse {
                processes: 3,
                memory_bytes: Some(7000 * 1024),
                cpu_seconds: Some(9.0),
                gpu_memory_bytes: None,
                gpu_memory: None,
                gpu_percent: None,
            }
        );
        // A root that is gone, or no process table at all: no entry.
        assert_eq!(process_use(Some(&table), None, 999), None);
        assert_eq!(process_use(None, None, 100), None);
    }

    #[test]
    fn gpu_numbers_come_from_nvml_per_pid_and_include_children() {
        let table = [
            p(100, 1, 1000, 2.0),
            p(101, 100, 2000, 3.0),
            p(200, 1, 1, 0.0),
        ];
        let mut nv = Nvidia {
            percent: Some(HashMap::from([(101, 80.0)])),
            ..Nvidia::default()
        };
        // The root is on both GPUs, its child on the second one.
        nv.memory
            .insert(0, Some(HashMap::from([(100, Some(1 << 29))])));
        nv.memory.insert(
            1,
            Some(HashMap::from([(100, Some(1 << 29)), (101, Some(2 << 30))])),
        );
        let u = process_use(Some(&table), Some(&nv), 100).unwrap();
        assert_eq!(u.gpu_memory_bytes, Some(3 << 30));
        let on = |index, used_bytes| GpuMemory { index, used_bytes };
        assert_eq!(
            u.gpu_memory,
            Some(vec![on(0, Some(1 << 29)), on(1, Some(5 << 29))])
        );
        assert_eq!(u.gpu_percent, Some(80.0));
        // A process NVML does not list uses no GPU: that is known, and it is 0.
        let u = process_use(Some(&table), Some(&nv), 200).unwrap();
        assert_eq!((u.gpu_memory_bytes, u.gpu_percent), (Some(0), Some(0.0)));
        // Windows under WDDM: the memory of one process is unknown, so the sum is unknown.
        nv.memory.insert(1, Some(HashMap::from([(101, None)])));
        nv.percent = None;
        let u = process_use(Some(&table), Some(&nv), 100).unwrap();
        assert_eq!((u.gpu_memory_bytes, u.gpu_percent), (None, None));
        // The other GPU is still known.
        assert_eq!(u.gpu_memory, Some(vec![on(0, Some(1 << 29)), on(1, None)]));
        // A GPU that lists no processes at all: unknown, not 0.
        nv.memory.insert(1, None);
        let u = process_use(Some(&table), Some(&nv), 200).unwrap();
        assert_eq!(u.gpu_memory_bytes, None);
    }

    #[cfg(unix)]
    #[test]
    fn the_system_sampler_reads_this_process() {
        let me = std::process::id();
        let reading = SystemSampler::new().sample(&[me, 0xFFFF_FFF0]);
        let u = &reading.processes[&me];
        assert!(u.processes >= 1);
        assert!(u.memory_bytes.unwrap() > 1 << 20, "{u:?}");
        assert!(u.cpu_seconds.unwrap() >= 0.0);
        // A pid that does not exist has no entry.
        assert_eq!(reading.processes.len(), 1);
        let m = reading.machine.unwrap();
        assert!(m.memory_total_bytes >= m.memory_used_bytes && m.cpus >= 1);
    }

    #[test]
    fn the_fake_sampler_answers_for_the_roots_it_knows() {
        let fake = FakeSampler::default();
        fake.set(Reading {
            processes: HashMap::from([(7, ProcessUse::default()), (8, ProcessUse::default())]),
            machine: None,
        });
        let r = fake.sample(&[7, 9]);
        assert_eq!(r.processes.keys().copied().collect::<Vec<_>>(), [7]);
    }
}
