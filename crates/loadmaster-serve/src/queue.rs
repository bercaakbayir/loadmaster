//! The request queue (ADR 0026), as a pure state machine.
//!
//! Every request waits here, in arrival order, until its model can serve it. [`Queue::step`]
//! looks at the models and says what to do next: grant a request, launch a model, or stop
//! one to make room. The supervisor carries the actions out; nothing here touches a process
//! or a clock.
//!
//! The rules:
//!
//! 1. Requests are looked at in arrival order. A request that cannot go yet does not block
//!    requests for other models.
//! 2. A ready model takes a request when it has a free parallel slot.
//! 3. A stopped model is launched when it fits beside the models that hold memory.
//! 4. When it does not fit, [`evict::schedule`] picks the models that must go. They are
//!    stopped only when none of them is busy: a swap never starts while an outgoing model
//!    has requests in flight or is still loading.
//! 5. A model that must go gets a barrier at the newest request in the queue. It finishes
//!    the requests that were already waiting, and takes no newer ones. This bounds the wait
//!    of the request that needs the swap, and still serves a burst in one batch.

use std::collections::VecDeque;

use crate::evict::{self, Decision, Resident};
use crate::supervisor::State;

/// Seconds a client is told to wait before it tries again (the `Retry-After` header).
pub const RETRY_AFTER_S: u64 = 5;

/// What the queue needs to know about one model. [`Queue::step`] updates it as it decides,
/// so that one pass sees its own grants, launches and stops.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelView {
    pub state: State,
    pub in_flight: u32,
    /// Requests the backend serves at once; `None` is no limit.
    pub slots: Option<u32>,
    pub bytes: u64,
    /// Larger is more recent.
    pub last_used: u64,
    pub keep_warm: bool,
    /// In the group that `up --group` keeps resident (ADR 0029).
    pub group: bool,
}

impl ModelView {
    fn resident(&self) -> bool {
        matches!(self.state, State::Ready | State::Loading | State::Stopping)
    }
}

/// One thing for the supervisor to do. `seq` names a waiting request, `model` an index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// The model is ready and has a free slot: hand the request a lease.
    Grant { seq: u64, model: usize },
    /// The model failed to start: answer with its error.
    Fail { seq: u64, model: usize },
    /// The model does not fit this machine, even alone.
    Refuse {
        seq: u64,
        model: usize,
        need: u64,
        available: u64,
    },
    /// Start the model's process.
    Launch { model: usize },
    /// Stop an idle model to make room for `to_load`.
    Stop { model: usize, to_load: usize },
}

/// Why a request is still waiting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Blocked {
    /// The model is starting.
    Loading,
    /// The model is ready, but every parallel slot is in use.
    Slots,
    /// These models must finish their requests and unload first.
    Swap(Vec<usize>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Waiter {
    seq: u64,
    model: usize,
}

#[derive(Debug)]
pub struct Queue {
    waiters: VecDeque<Waiter>,
    /// Per model: it takes no request newer than this one, because it has to make room.
    barrier: Vec<Option<u64>>,
    last_seq: u64,
}

impl Queue {
    pub fn new(models: usize) -> Self {
        Queue {
            waiters: VecDeque::new(),
            barrier: vec![None; models],
            last_seq: 0,
        }
    }

    /// Add a request for `model` at the back. Returns its sequence number.
    pub fn push(&mut self, model: usize) -> u64 {
        self.last_seq += 1;
        self.waiters.push_back(Waiter {
            seq: self.last_seq,
            model,
        });
        self.last_seq
    }

    /// Take a request out (it timed out, or its client went away). False if it already left.
    pub fn remove(&mut self, seq: u64) -> bool {
        let before = self.waiters.len();
        self.waiters.retain(|w| w.seq != seq);
        self.waiters.len() != before
    }

    /// Empty the queue; the sequence numbers that were waiting, in order.
    pub fn drain(&mut self) -> Vec<u64> {
        self.barrier.iter_mut().for_each(|b| *b = None);
        self.waiters.drain(..).map(|w| w.seq).collect()
    }

    /// Requests waiting for any model.
    pub fn waiting(&self) -> usize {
        self.waiters.len()
    }

    /// Requests waiting for `model`.
    pub fn depth(&self, model: usize) -> usize {
        self.waiters.iter().filter(|w| w.model == model).count()
    }

    /// Requests that arrived before `seq` and still wait.
    pub fn ahead(&self, seq: u64) -> usize {
        self.waiters.iter().filter(|w| w.seq < seq).count()
    }

    /// Why a request for `model` waits, given the models as they are now.
    pub fn blocked(&self, model: usize, models: &[ModelView], budget: u64) -> Blocked {
        match models[model].state {
            State::Ready => Blocked::Slots,
            State::Loading => Blocked::Loading,
            _ => Blocked::Swap(match room(model, models, budget) {
                Room::After(evict) => evict,
                _ => Vec::new(),
            }),
        }
    }

    /// Decide everything that can be decided now. Call it after each event: a new request,
    /// a request that left, a finished response, a model that changed state.
    pub fn step(&mut self, models: &mut [ModelView], budget: u64) -> Vec<Action> {
        let mut actions = Vec::new();
        // A pass can lift a barrier, which lets earlier-skipped requests go: pass again.
        // Each extra pass follows a lifted barrier, and a pass never lifts one it raised.
        for _ in 0..models.len() + 2 {
            let claimed = self.pass(models, budget, &mut actions);
            let mut lifted = false;
            for (barrier, claimed) in self.barrier.iter_mut().zip(claimed) {
                if barrier.is_some() && !claimed {
                    *barrier = None;
                    lifted = true;
                }
            }
            if !lifted {
                break;
            }
        }
        actions
    }

    /// One walk over the queue in arrival order. Returns which models some request still
    /// needs out of the way.
    fn pass(
        &mut self,
        models: &mut [ModelView],
        budget: u64,
        actions: &mut Vec<Action>,
    ) -> Vec<bool> {
        let mut claimed = vec![false; models.len()];
        let waiters: Vec<Waiter> = self.waiters.iter().copied().collect();
        let mut gone = vec![false; waiters.len()];
        for (i, w) in waiters.iter().enumerate() {
            let m = w.model;
            if self.barrier[m].is_some_and(|b| w.seq > b) {
                continue;
            }
            match models[m].state {
                State::Ready => {
                    if models[m].slots.is_none_or(|n| models[m].in_flight < n) {
                        models[m].in_flight += 1;
                        gone[i] = true;
                        actions.push(Action::Grant {
                            seq: w.seq,
                            model: m,
                        });
                    }
                }
                State::Failed => {
                    gone[i] = true;
                    actions.push(Action::Fail {
                        seq: w.seq,
                        model: m,
                    });
                }
                State::Loading | State::Stopping => {}
                State::Stopped => match room(m, models, budget) {
                    Room::Fits => {
                        models[m].state = State::Loading;
                        actions.push(Action::Launch { model: m });
                    }
                    Room::Never { need, available } => {
                        gone[i] = true;
                        actions.push(Action::Refuse {
                            seq: w.seq,
                            model: m,
                            need,
                            available,
                        });
                    }
                    Room::After(evict) => {
                        for &v in &evict {
                            claimed[v] = true;
                            self.barrier[v].get_or_insert(self.last_seq);
                        }
                        let busy = evict.iter().any(|&v| {
                            models[v].in_flight > 0
                                || models[v].state == State::Loading
                                || waiters.iter().zip(&gone).any(|(x, gone)| {
                                    !gone
                                        && x.model == v
                                        && self.barrier[v].is_some_and(|b| x.seq <= b)
                                })
                        });
                        if !busy {
                            for &v in &evict {
                                models[v].state = State::Stopping;
                                actions.push(Action::Stop {
                                    model: v,
                                    to_load: m,
                                });
                            }
                        }
                    }
                },
            }
        }
        let mut gone = gone.into_iter();
        self.waiters.retain(|_| !gone.next().unwrap_or(false));
        claimed
    }
}

/// What must happen before a stopped model can launch.
enum Room {
    /// It fits beside the models that hold memory now.
    Fits,
    /// These models must go first. An empty list: only models that are already stopping.
    After(Vec<usize>),
    /// It does not fit, even alone.
    Never { need: u64, available: u64 },
}

/// The room for stopped model `m`. The busy state of a model is not looked at here: the
/// caller waits for busy models.
///
/// Models of the active group fit together, so one never goes to make room for another.
/// For a model outside the group they rank with `keep_warm`: they go last.
fn room(m: usize, models: &[ModelView], budget: u64) -> Room {
    let need = models[m].bytes;
    let others = || models.iter().enumerate().filter(move |(i, _)| *i != m);
    let held: u64 = others()
        .filter(|(_, v)| v.resident())
        .map(|(_, v)| v.bytes)
        .sum();
    if held + need <= budget {
        return Room::Fits;
    }
    // A stopping model frees its memory soon: plan as if it were gone.
    let staying: Vec<Resident> = others()
        .filter(|(_, v)| matches!(v.state, State::Ready | State::Loading))
        .map(|(i, v)| Resident {
            // `schedule` breaks ties by name: the padded index gives lockfile order.
            name: format!("{i:08}"),
            bytes: v.bytes,
            last_used: v.last_used,
            keep_warm: v.keep_warm || v.group,
            // `schedule` never picks a busy model.
            busy: v.group && models[m].group,
        })
        .collect();
    match evict::schedule(&staying, need, budget) {
        Decision::Load { evict } => Room::After(
            evict
                .iter()
                .map(|name| name.parse().expect("names are indexes"))
                .collect(),
        ),
        Decision::CannotFit { need, available } => Room::Never { need, available },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn model(state: State, bytes: u64) -> ModelView {
        ModelView {
            state,
            in_flight: 0,
            slots: None,
            bytes,
            last_used: 0,
            keep_warm: false,
            group: false,
        }
    }

    /// Carry out the actions as the supervisor would. Returns the granted requests.
    fn apply(actions: &[Action], models: &mut [ModelView]) -> Vec<u64> {
        let mut granted = Vec::new();
        for a in actions {
            match *a {
                Action::Grant { seq, .. } => granted.push(seq),
                Action::Stop { model, .. } => {
                    // `step` already marked it; a swap never starts on a busy model.
                    assert_eq!(models[model].state, State::Stopping);
                    assert_eq!(models[model].in_flight, 0, "stopped a model in use");
                }
                Action::Launch { model } => assert_eq!(models[model].state, State::Loading),
                Action::Fail { .. } | Action::Refuse { .. } => {}
            }
        }
        granted
    }

    #[test]
    fn a_loading_model_serves_its_requests_in_arrival_order() {
        let mut models = [model(State::Stopped, 10)];
        models[0].slots = Some(1);
        let mut q = Queue::new(1);
        let (a, b, c) = (q.push(0), q.push(0), q.push(0));
        assert_eq!(
            q.step(&mut models, 10),
            [Action::Launch { model: 0 }],
            "one launch for three requests"
        );
        assert_eq!(q.step(&mut models, 10), [], "all wait while it loads");
        assert_eq!(q.blocked(0, &models, 10), Blocked::Loading);
        models[0].state = State::Ready;
        for seq in [a, b, c] {
            assert_eq!(apply(&q.step(&mut models, 10), &mut models), [seq]);
            assert_eq!(q.step(&mut models, 10), [], "the one slot is in use");
            models[0].in_flight -= 1;
        }
        assert_eq!(q.depth(0), 0);
    }

    #[test]
    fn a_swap_waits_for_requests_in_flight_and_newer_requests_wait_for_the_swap() {
        // The budget holds one of the two models.
        let mut models = [model(State::Ready, 10), model(State::Stopped, 10)];
        let mut q = Queue::new(2);
        let a1 = q.push(0);
        assert_eq!(apply(&q.step(&mut models, 10), &mut models), [a1]);

        let b1 = q.push(1);
        assert_eq!(q.step(&mut models, 10), [], "model 0 is in use: no swap");
        assert_eq!(q.blocked(1, &models, 10), Blocked::Swap(vec![0]));

        // A newer request for the outgoing model does not jump ahead of the swap.
        let a2 = q.push(0);
        assert_eq!(q.step(&mut models, 10), []);
        assert_eq!(q.ahead(a2), 1);

        models[0].in_flight = 0;
        assert_eq!(
            q.step(&mut models, 10),
            [Action::Stop {
                model: 0,
                to_load: 1
            }]
        );
        assert_eq!(q.step(&mut models, 10), [], "wait for the memory");
        models[0].state = State::Stopped;
        assert_eq!(q.step(&mut models, 10), [Action::Launch { model: 1 }]);
        models[1].state = State::Ready;
        assert_eq!(apply(&q.step(&mut models, 10), &mut models), [b1]);

        // Now the newer request is the one that needs a swap, the other way.
        assert_eq!(q.blocked(0, &models, 10), Blocked::Swap(vec![1]));
        models[1].in_flight = 0;
        assert_eq!(
            q.step(&mut models, 10),
            [Action::Stop {
                model: 1,
                to_load: 0
            }]
        );
        models[1].state = State::Stopped;
        assert_eq!(q.step(&mut models, 10), [Action::Launch { model: 0 }]);
        models[0].state = State::Ready;
        assert_eq!(apply(&q.step(&mut models, 10), &mut models), [a2]);
    }

    #[test]
    fn the_outgoing_model_finishes_the_requests_that_already_waited() {
        let mut models = [model(State::Ready, 10), model(State::Stopped, 10)];
        models[0].slots = Some(1);
        let mut q = Queue::new(2);
        let a1 = q.push(0);
        assert_eq!(apply(&q.step(&mut models, 10), &mut models), [a1]);
        let a2 = q.push(0); // waits for the slot
        let _b1 = q.push(1); // needs the swap
        assert_eq!(q.step(&mut models, 10), []);
        let a3 = q.push(0); // arrived after the swap was needed
        assert_eq!(q.step(&mut models, 10), []);

        models[0].in_flight = 0;
        assert_eq!(
            apply(&q.step(&mut models, 10), &mut models),
            [a2],
            "a2 waited before the swap was needed, so it goes first"
        );
        models[0].in_flight = 0;
        assert_eq!(
            q.step(&mut models, 10),
            [Action::Stop {
                model: 0,
                to_load: 1
            }],
            "a3 does not hold the swap up"
        );
        assert_eq!(q.ahead(a3), 1);
    }

    #[test]
    fn a_request_that_leaves_takes_its_barrier_with_it() {
        let mut models = [model(State::Ready, 10), model(State::Stopped, 10)];
        let mut q = Queue::new(2);
        let a1 = q.push(0);
        apply(&q.step(&mut models, 10), &mut models);
        let b1 = q.push(1);
        assert_eq!(q.step(&mut models, 10), []);
        let a2 = q.push(0);
        assert_eq!(q.step(&mut models, 10), [], "a2 waits behind the swap");
        assert!(q.remove(b1), "b1 timed out");
        assert!(!q.remove(b1));
        assert_eq!(apply(&q.step(&mut models, 10), &mut models), [a2]);
        let _ = a1;
    }

    #[test]
    fn models_that_fit_together_load_side_by_side_and_too_big_is_refused() {
        let mut models = [
            model(State::Ready, 10),
            model(State::Stopped, 10),
            model(State::Stopped, 30),
            model(State::Failed, 1),
        ];
        models[0].in_flight = 1;
        let mut q = Queue::new(4);
        q.push(1);
        let big = q.push(2);
        let failed = q.push(3);
        assert_eq!(
            q.step(&mut models, 20),
            [
                Action::Launch { model: 1 },
                Action::Refuse {
                    seq: big,
                    model: 2,
                    need: 30,
                    available: 20
                },
                Action::Fail {
                    seq: failed,
                    model: 3
                },
            ]
        );
    }

    #[test]
    fn a_swap_takes_the_least_recently_used_idle_model() {
        let mut models = [
            model(State::Ready, 10),
            model(State::Ready, 10),
            model(State::Stopped, 10),
        ];
        models[0].last_used = 7;
        models[1].last_used = 3;
        let mut q = Queue::new(3);
        q.push(2);
        assert_eq!(
            q.step(&mut models, 20),
            [Action::Stop {
                model: 1,
                to_load: 2
            }]
        );
    }

    #[test]
    fn group_models_never_go_for_each_other_and_go_last_for_an_outsider() {
        let member = |state, bytes, last_used| ModelView {
            group: true,
            last_used,
            ..model(state, bytes)
        };
        // Budget 20. The group is 0 and 1; 2 and 3 are outside it.
        let mut models = [
            member(State::Ready, 10, 1),
            member(State::Stopped, 10, 0),
            ModelView {
                last_used: 9,
                keep_warm: true,
                ..model(State::Ready, 10)
            },
            model(State::Stopped, 10),
        ];
        let mut q = Queue::new(4);
        // 1 comes back: the outsider goes, though it was used last and is keep_warm.
        q.push(1);
        assert_eq!(
            q.step(&mut models, 20),
            [Action::Stop {
                model: 2,
                to_load: 1
            }]
        );
        models[2].state = State::Stopped;
        assert_eq!(q.step(&mut models, 20), [Action::Launch { model: 1 }]);
        models[1].state = State::Ready;
        apply(&q.step(&mut models, 20), &mut models);
        models[1].in_flight = 0;
        models[1].last_used = 2;

        // An outsider takes the place of the least recently used member.
        q.push(3);
        assert_eq!(
            q.step(&mut models, 20),
            [Action::Stop {
                model: 0,
                to_load: 3
            }]
        );
        models[0].state = State::Stopped;
        q.step(&mut models, 20);
        models[3].state = State::Ready;
        q.step(&mut models, 20);
        models[3].in_flight = 0;
        models[3].last_used = 3;
        // Another outsider replaces the first one, not the other member.
        q.push(2);
        assert_eq!(
            q.step(&mut models, 20),
            [Action::Stop {
                model: 3,
                to_load: 2
            }]
        );
    }

    proptest! {
        /// Any mix of requests for models that do not all fit: every request is served, in
        /// arrival order per model, no busy model is stopped, and memory stays in budget.
        #[test]
        fn every_request_is_served_and_no_busy_model_is_stopped(
            sizes in prop::collection::vec((1u64..=20, prop::option::of(1u32..=3)), 1..5),
            arrivals in prop::collection::vec((0usize..5, 0usize..4), 1..40),
        ) {
            let budget = 20;
            let mut models: Vec<ModelView> = sizes
                .iter()
                .map(|&(bytes, slots)| ModelView { slots, ..model(State::Stopped, bytes) })
                .collect();
            let n = models.len();
            let mut q = Queue::new(n);
            let mut arrivals = arrivals.into_iter().map(|(m, gap)| (m % n, gap)).peekable();
            let mut pushed: Vec<Vec<u64>> = vec![Vec::new(); n];
            let mut served: Vec<Vec<u64>> = vec![Vec::new(); n];
            let mut tick = 0;
            for round in 0..2000 {
                // Some requests arrive.
                while let Some(&(m, gap)) = arrivals.peek() {
                    if round % 4 < gap { break; }
                    pushed[m].push(q.push(m));
                    arrivals.next();
                }
                for a in q.step(&mut models, budget) {
                    match a {
                        Action::Grant { seq, model } => {
                            tick += 1;
                            models[model].last_used = tick;
                            served[model].push(seq);
                        }
                        Action::Stop { model, .. } => prop_assert_eq!(models[model].in_flight, 0),
                        Action::Launch { .. } => {}
                        other => prop_assert!(false, "unexpected {:?}", other),
                    }
                }
                let held: u64 = models.iter().filter(|v| v.resident()).map(|v| v.bytes).sum();
                prop_assert!(held <= budget, "{} bytes held", held);
                for v in &models {
                    prop_assert!(v.slots.is_none_or(|s| v.in_flight <= s));
                }
                // Time passes: loads and stops finish, and each model finishes one request.
                for v in &mut models {
                    match v.state {
                        State::Loading => v.state = State::Ready,
                        State::Stopping => v.state = State::Stopped,
                        _ => v.in_flight = v.in_flight.saturating_sub(1),
                    }
                }
                if arrivals.peek().is_none() && served == pushed {
                    return Ok(());
                }
            }
            prop_assert_eq!(served, pushed, "requests were left waiting");
        }
    }
}
