//! What the server is doing, as typed events (ADR 0030).
//!
//! The supervisor and the proxy tell one [`Sink`] about each step: a load and its reason, a
//! request that waits, a finished response. The program around the server decides how to
//! show them. Nothing here formats text for a terminal, and no event holds prompt or
//! response text, nor an API key: only names, counts, sizes, times and error reasons.

use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::memory::Memory;
use crate::metrics::traffic::Finished;
use crate::supervisor::{Error, State};

/// Receives every event. It is called from the code that serves requests, sometimes under
/// the queue lock, so it must return at once: hand the event to another thread, never write
/// to a terminal or a file here, and never call back into the supervisor.
pub type Sink = Box<dyn Fn(Event) + Send + Sync>;

/// Who asked for a model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cause {
    /// A client's request.
    Request,
    /// The active group keeps its models loaded.
    Group(String),
    /// `keep_warm = true`: loaded at the start.
    KeepWarm,
    /// `swap <name>`.
    Swap,
    /// `up --verify` probes each model.
    Verify,
}

/// A model that must unload before another one can load.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct Blocker {
    pub model: String,
    /// Requests it must finish first.
    pub in_flight: u32,
    pub state: State,
}

/// What a request waits for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Wait {
    /// Its model is starting.
    Loading,
    /// Every parallel slot of its model is in use; the slot count.
    Slots(Option<u32>),
    /// These models must finish and unload first.
    Room(Vec<Blocker>),
}

/// Why a model is unloaded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Unload {
    /// Another model needs the memory; its name.
    Evicted(String),
    /// Nobody used it for this long.
    Idle(Duration),
    /// The user asked for it.
    Asked,
    /// The server stops.
    Shutdown,
}

/// How a response ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum End {
    /// The backend's whole answer went to the client; the HTTP status.
    Complete(u16),
    /// The client went away first.
    ClientLeft,
    /// The server stopped before the response was complete.
    ServerStopped,
    /// The backend did not answer, or its answer broke off.
    Broken,
}

impl End {
    /// The client got an error or half an answer, and did not choose that.
    pub fn failed(self) -> bool {
        match self {
            End::Complete(status) => status >= 400,
            End::ServerStopped | End::Broken => true,
            End::ClientLeft => false,
        }
    }
}

/// Why the server stops.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// Ctrl-C.
    Interrupt,
    /// SIGTERM.
    Terminate,
    /// `down`.
    Down,
    /// SIGHUP: the terminal was closed.
    Hangup,
    /// SIGQUIT (Ctrl-\): it stops everything at once.
    Quit,
}

/// Why running responses are cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cut {
    /// They took longer than this.
    Limit(Duration),
    /// A second signal: stop everything at once.
    AtOnce(StopReason),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event {
    /// A model's process starts.
    Loading {
        model: String,
        cause: Cause,
        /// The memory planned for it.
        bytes: u64,
    },
    Ready {
        model: String,
        took: Duration,
    },
    /// A request, or a `swap`, could not go to its model at once.
    Waiting {
        model: String,
        cause: Cause,
        wait: Wait,
        /// Requests that arrived before it and still wait.
        ahead: usize,
    },
    Finished {
        model: String,
        /// Who sent the request (ADR 0037). Empty from a server that does not say.
        #[serde(default)]
        project: String,
        end: End,
        /// The numbers that the traffic metrics count.
        measured: Finished,
        /// From sending the request to the backend until the end of its response.
        took: Duration,
    },
    /// The queue gave a request an error: the model failed or does not fit, or the request
    /// waited too long ([`Error::Timeout`]).
    Refused {
        model: String,
        cause: Cause,
        error: Error,
    },
    /// A request named a model that is not in the lockfile. The name is the client's own
    /// text: show it with care.
    UnknownModel {
        requested: String,
    },
    /// The prompt does not fit the model's context, nor another entry's.
    TooLong {
        model: String,
        prompt_tokens: u64,
        ctx: u32,
    },
    /// The prompt does not fit `model`, and went to the entry `to`.
    Rerouted {
        model: String,
        to: String,
    },
    Unloading {
        model: String,
        why: Unload,
    },
    /// A model's process ended or never got ready; it starts again after `delay`.
    Restarting {
        model: String,
        reason: String,
        attempt: u32,
        max: u32,
        delay: Duration,
        log: String,
    },
    /// A model's process could not be started, or crashed too often.
    Failed {
        model: String,
        reason: String,
        log: String,
    },
    /// A model got ready or was unloaded: how memory is shared out in the sample after it.
    Memory(Memory),
    /// The server takes no new requests. Responses that still run may finish.
    Stopping {
        why: StopReason,
        /// Responses that still run.
        in_flight: u32,
        /// Requests that waited in the queue, and got an error now.
        refused: usize,
        /// How long the running responses may take.
        grace: Duration,
    },
    /// The server does not wait any longer: it cuts the responses that still run.
    Cutting {
        why: Cut,
        in_flight: u32,
    },
}

/// One model at one moment, for a live display.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelActivity {
    pub name: String,
    pub state: State,
    /// How long the current load attempt runs.
    pub loading_for: Option<Duration>,
    /// Requests in the queue for it.
    pub waiting: usize,
    /// Requests at its backend.
    pub requests: usize,
    /// The live speed, when a response streams.
    pub tok_s: Option<f64>,
    /// The memory planned for it.
    pub bytes: u64,
    /// The memory it was measured with; `None` when that is not known.
    pub measured: Option<u64>,
}

/// What the server does at one moment.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Activity {
    pub stopping: bool,
    /// While the server stops and responses still run: the time they have left.
    pub grace_left: Option<Duration>,
    /// In lockfile order.
    pub models: Vec<ModelActivity>,
}
