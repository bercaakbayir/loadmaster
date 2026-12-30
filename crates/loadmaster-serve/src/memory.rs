//! How memory is shared out between the loaded models, other processes and free memory.
//!
//! The sizes are the sampler's newest measurement (ADR 0020). The [`Budget`] is planned: it
//! is the number that the queue decides with, from the footprints in the lockfile. Nothing
//! here measures anything. A size that is not known is `None`, and so is each number that
//! would need it.

use loadmaster_hw::sample::MachineUse;
use serde::{Deserialize, Serialize};

use crate::metrics::resources::Usage;
use crate::supervisor::State;

/// The memory that loadmaster may give to models, by plan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budget {
    /// Fixed when `up` starts.
    pub bytes: u64,
    /// The planned footprints of the models that hold memory now.
    pub planned_bytes: u64,
    /// What another model may take before one must go.
    pub left_bytes: u64,
}

/// One memory with a size of its own: the machine's, or one GPU's.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pool {
    /// The GPU's index; `None` for the memory of the machine.
    pub gpu: Option<u32>,
    pub name: String,
    pub total_bytes: u64,
    /// In use by every process, the models too.
    pub used_bytes: u64,
    /// In use, and not by a model. `None` when a model's share is unknown, or when the
    /// models hold more than the system counts as used (see [`split`]).
    pub other_bytes: Option<u64>,
    /// What the system can still give. `None` when it counts memory of the models as free.
    pub free_bytes: Option<u64>,
    /// In lockfile order.
    pub models: Vec<Share>,
}

/// One model's part of a [`Pool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Share {
    pub name: String,
    pub state: State,
    /// Measured. `None` is unknown.
    pub bytes: Option<u64>,
    /// `false`: the sampler did not get to it yet, so `bytes` will come.
    pub sampled: bool,
    /// The planned footprint, over all GPUs.
    pub planned_bytes: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Memory {
    pub budget: Budget,
    /// Each GPU with memory of its own, then the machine. Empty while nothing is measured,
    /// which is so while no model is loaded.
    pub pools: Vec<Pool>,
}

/// A model that has a process now.
pub(crate) struct Loaded {
    pub name: String,
    pub state: State,
    pub planned_bytes: u64,
    /// `None`: not sampled yet.
    pub usage: Option<Usage>,
}

impl Pool {
    /// The models' measured memory; `None` when one is unknown.
    pub fn models_bytes(&self) -> Option<u64> {
        self.models.iter().map(|m| m.bytes).sum()
    }
}

impl Memory {
    /// The model's measured memory where models live: on the GPUs that have memory of their
    /// own, all together, else in the machine's memory.
    pub fn of(&self, model: &str) -> Option<u64> {
        let gpus = self.pools.iter().any(|p| p.gpu.is_some());
        let mut shares = self
            .pools
            .iter()
            .filter(|p| p.gpu.is_some() == gpus)
            .filter_map(|p| p.models.iter().find(|m| m.name == model))
            .peekable();
        shares.peek()?;
        shares.map(|m| m.bytes).sum()
    }

    /// The models that hold memory now.
    pub fn models(&self) -> &[Share] {
        self.pools.first().map_or(&[], |p| &p.models)
    }
}

fn pool(gpu: Option<u32>, name: &str, total: u64, used: u64, models: Vec<Share>) -> Pool {
    let mut p = Pool {
        gpu,
        name: name.to_owned(),
        total_bytes: total,
        used_bytes: used,
        other_bytes: None,
        free_bytes: Some(total.saturating_sub(used)),
        models,
    };
    if let Some(sum) = p.models_bytes() {
        p.other_bytes = used.checked_sub(sum);
        if p.other_bytes.is_none() {
            // A mapped model file can count as the model's memory and as free memory, since
            // the system may drop its pages. Then nobody knows how the rest divides.
            p.free_bytes = None;
        }
    }
    p
}

/// Share out what was measured.
pub(crate) fn split(budget: Budget, machine: Option<&MachineUse>, loaded: &[Loaded]) -> Memory {
    let Some(machine) = machine else {
        return Memory {
            budget,
            pools: Vec::new(),
        };
    };
    let shares = |bytes: &dyn Fn(&Usage) -> Option<u64>| -> Vec<Share> {
        loaded
            .iter()
            .map(|l| Share {
                name: l.name.clone(),
                state: l.state,
                bytes: l.usage.as_ref().and_then(bytes),
                sampled: l.usage.is_some(),
                planned_bytes: l.planned_bytes,
            })
            .collect()
    };
    let mut pools: Vec<Pool> = machine
        .gpus
        .iter()
        .filter_map(|g| {
            // Unified memory: the GPU has none of its own.
            let used = g.used_bytes?;
            let on_it = |u: &Usage| {
                let known = u.gpu_memory.as_ref()?;
                known.iter().find(|m| m.index == g.index)?.used_bytes
            };
            let models = shares(&on_it);
            Some(pool(Some(g.index), &g.name, g.total_bytes, used, models))
        })
        .collect();
    pools.push(pool(
        None,
        "system",
        machine.memory_total_bytes,
        machine.memory_used_bytes,
        shares(&|u| u.memory_bytes),
    ));
    Memory { budget, pools }
}

#[cfg(test)]
mod tests {
    use loadmaster_hw::sample::{GpuMemory, GpuUse};

    use super::*;

    fn loaded(name: &str, ram: Option<u64>, gpus: Option<&[Option<u64>]>) -> Loaded {
        Loaded {
            name: name.into(),
            state: State::Ready,
            planned_bytes: 7,
            usage: Some(Usage {
                memory_bytes: ram,
                gpu_memory: gpus.map(|g| {
                    (0..)
                        .zip(g)
                        .map(|(index, used_bytes)| GpuMemory {
                            index,
                            used_bytes: *used_bytes,
                        })
                        .collect()
                }),
                ..Usage::default()
            }),
        }
    }

    fn machine(used: u64, gpus: &[Option<u64>]) -> MachineUse {
        MachineUse {
            memory_total_bytes: 100,
            memory_used_bytes: used,
            cpus: 8,
            gpus: (0..)
                .zip(gpus)
                .map(|(index, used)| GpuUse {
                    index,
                    name: "g".into(),
                    total_bytes: 50,
                    used_bytes: *used,
                    percent: None,
                })
                .collect(),
        }
    }

    #[test]
    fn unified_memory_is_one_pool_whose_parts_add_up() {
        let m = split(
            Budget::default(),
            Some(&machine(60, &[None])),
            &[loaded("a", Some(20), None), loaded("b", Some(5), None)],
        );
        assert_eq!(m.pools.len(), 1);
        let p = &m.pools[0];
        assert_eq!((p.other_bytes, p.free_bytes), (Some(35), Some(40)));
        assert_eq!((m.of("a"), m.of("b"), m.of("c")), (Some(20), Some(5), None));
    }

    #[test]
    fn each_gpu_is_a_pool_and_a_model_can_be_on_two() {
        let m = split(
            Budget::default(),
            Some(&machine(60, &[Some(30), Some(12)])),
            &[
                loaded("a", Some(1), Some(&[Some(20), Some(10)])),
                loaded("b", Some(1), Some(&[Some(5), Some(0)])),
            ],
        );
        let parts: Vec<_> = m.pools.iter().map(|p| (p.gpu, p.other_bytes)).collect();
        assert_eq!(
            parts,
            [(Some(0), Some(5)), (Some(1), Some(2)), (None, Some(58))]
        );
        assert_eq!((m.of("a"), m.of("b")), (Some(30), Some(5)));
    }

    #[test]
    fn an_unknown_part_makes_what_depends_on_it_unknown() {
        let m = split(
            Budget::default(),
            Some(&machine(60, &[Some(30)])),
            &[
                loaded("a", Some(20), Some(&[None])),
                loaded("b", Some(5), Some(&[Some(5)])),
            ],
        );
        assert_eq!(m.pools[0].other_bytes, None);
        assert_eq!(m.pools[0].free_bytes, Some(20));
        assert_eq!((m.of("a"), m.of("b")), (None, Some(5)));
        // The models hold more than the system says is used at all.
        let m = split(
            Budget::default(),
            Some(&machine(10, &[])),
            &[loaded("a", Some(20), None)],
        );
        assert_eq!(
            (m.pools[0].other_bytes, m.pools[0].free_bytes),
            (None, None)
        );
        assert!(split(Budget::default(), None, &[]).pools.is_empty());
    }
}
