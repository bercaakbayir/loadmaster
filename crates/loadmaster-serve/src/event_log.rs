//! The newest [`Event`]s, kept in memory for a client that shows what the server does: the
//! `/loadmaster/events` endpoint (ADR 0034). Events hold names, counts, sizes, times and
//! error reasons, never prompt or response text.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::sync::watch;

use crate::events::Event;

/// Events that are kept; older ones are dropped.
const KEPT: usize = 500;
/// The longest text that a client gave (a model name that is not in the lockfile).
const CLIENT_TEXT: usize = 61;

/// One event, with its place in the order and its time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Logged {
    /// Counts from 1 when the server starts.
    pub seq: u64,
    /// Milliseconds since the Unix epoch.
    pub at_ms: u64,
    #[serde(flatten)]
    pub event: Event,
}

pub(crate) struct EventLog {
    kept: Mutex<VecDeque<Logged>>,
    /// The number of the newest event, and whether no more will come.
    newest: watch::Sender<(u64, bool)>,
}

impl EventLog {
    pub(crate) fn new() -> Self {
        EventLog {
            kept: Mutex::default(),
            newest: watch::Sender::new((0, false)),
        }
    }

    /// Never waits for a reader: it is called from the code that serves requests.
    pub(crate) fn push(&self, event: &Event) {
        let mut event = event.clone();
        if let Event::UnknownModel { requested } = &mut event {
            *requested = requested.chars().take(CLIENT_TEXT).collect();
        }
        let at_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        let mut kept = self.kept.lock().unwrap();
        let seq = kept.back().map_or(1, |l| l.seq + 1);
        if kept.len() == KEPT {
            kept.pop_front();
        }
        kept.push_back(Logged { seq, at_ms, event });
        self.newest.send_modify(|n| n.0 = seq);
    }

    /// The kept events after number `seq`, oldest first.
    pub(crate) fn after(&self, seq: u64) -> Vec<Logged> {
        let kept = self.kept.lock().unwrap();
        kept.iter().filter(|l| l.seq > seq).cloned().collect()
    }

    /// No more events come: readers that follow the log end.
    pub(crate) fn close(&self) {
        self.newest.send_modify(|n| n.1 = true);
    }

    pub(crate) fn follow(&self) -> watch::Receiver<(u64, bool)> {
        self.newest.subscribe()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::events::{Cause, Cut, End, StopReason, Unload, Wait};
    use crate::metrics::traffic::Finished;
    use crate::supervisor::Error;

    #[test]
    fn it_keeps_the_newest_events_in_order() {
        let log = EventLog::new();
        for i in 0..KEPT + 3 {
            log.push(&Event::Rerouted {
                model: i.to_string(),
                to: "b".into(),
            });
        }
        let all = log.after(0);
        assert_eq!((all.len(), all[0].seq), (KEPT, 4));
        let newest = KEPT as u64 + 3;
        assert_eq!(log.after(newest - 1).len(), 1);
        assert_eq!(*log.follow().borrow(), (newest, false));
        log.close();
        assert_eq!(*log.follow().borrow(), (newest, true));
    }

    #[test]
    fn a_name_from_a_client_is_cut() {
        let log = EventLog::new();
        log.push(&Event::UnknownModel {
            requested: "x".repeat(5000),
        });
        let Event::UnknownModel { requested } = &log.after(0)[0].event else {
            panic!()
        };
        assert_eq!(requested.len(), CLIENT_TEXT);
    }

    #[test]
    fn events_survive_json() {
        let model = "a".to_owned();
        let secs = Duration::from_millis(1500);
        for event in [
            Event::Loading {
                model: model.clone(),
                cause: Cause::Group("desk".into()),
                bytes: 7,
            },
            Event::Waiting {
                model: model.clone(),
                cause: Cause::Request,
                wait: Wait::Slots(Some(2)),
                ahead: 1,
            },
            Event::Finished {
                model: model.clone(),
                project: "shop".into(),
                end: End::Complete(200),
                measured: Finished {
                    gen_tokens: Some(12),
                    gen_tok_s: Some(41.5),
                    ttft: Some(secs),
                    ..Finished::default()
                },
                took: secs,
            },
            Event::Refused {
                model: model.clone(),
                cause: Cause::Swap,
                error: Error::Timeout {
                    name: model.clone(),
                    limit: secs,
                    why: "w".into(),
                    loading: true,
                },
            },
            Event::Unloading {
                model,
                why: Unload::Evicted("b".into()),
            },
            Event::Memory(crate::memory::Memory::default()),
            Event::Cutting {
                why: Cut::AtOnce(StopReason::Interrupt),
                in_flight: 1,
            },
        ] {
            let logged = Logged {
                seq: 3,
                at_ms: 5,
                event,
            };
            let text = serde_json::to_string(&logged).unwrap();
            assert_eq!(serde_json::from_str::<Logged>(&text).unwrap(), logged);
        }
    }
}
