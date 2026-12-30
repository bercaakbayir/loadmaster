//! Supervisor: process manager, footprint-based eviction, OpenAI-compatible proxy,
//! health checks and `/metrics`.

pub mod context;
pub mod event_log;
pub mod events;
pub mod evict;
pub mod memory;
pub mod metrics;
pub mod process;
pub mod proxy;
pub mod queue;
pub mod recorder;
pub mod sampler;
mod signals;
pub mod supervisor;

use std::sync::Arc;
use std::time::Duration;

use events::{Cut, StopReason};
pub use proxy::Routes;
pub use supervisor::{
    Group, ModelSpec, Options, QueueOptions, RESPONSE_GRACE, RUNTIME_GRACE, State, Status,
    Supervisor,
};
use tokio::sync::Notify;

/// How long the end of a finished response may take to reach a slow client.
const LAST_BYTES: Duration = Duration::from_secs(1);
/// How long to wait for the end of processes that were killed.
const KILLED: Duration = Duration::from_secs(2);

/// Serve until `/loadmaster/shutdown`, Ctrl-C, SIGTERM or SIGHUP, then stop every model.
/// Running responses get [`RESPONSE_GRACE`] to finish; a second signal stops all at once.
pub async fn serve(
    listener: tokio::net::TcpListener,
    sup: Arc<Supervisor>,
    routes: Routes,
    preload: Vec<String>,
) -> std::io::Result<()> {
    serve_recording(listener, sup, routes, preload, None).await
}

/// [`serve`], and with a state database, record the history of the models in it.
pub async fn serve_recording(
    listener: tokio::net::TcpListener,
    sup: Arc<Supervisor>,
    routes: Routes,
    preload: Vec<String>,
    history: Option<loadmaster_state::Db>,
) -> std::io::Result<()> {
    // First: from the first runtime on, a signal must stop it.
    let mut signals = signals::Signals::install()?;
    let shutdown = Arc::new(Notify::new());
    let app = proxy::router(Arc::clone(&sup), routes, Arc::clone(&shutdown));

    let reaper = {
        let sup = Arc::clone(&sup);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(1)).await;
                sup.reap_idle().await;
                sup.restore_group();
            }
        })
    };
    let sampler = tokio::spawn(sampler::run(
        Arc::clone(&sup),
        Arc::new(loadmaster_hw::sample::SystemSampler::new()),
    ));
    let recorder = history.map(|db| {
        Arc::new(tokio::sync::Mutex::new(recorder::Recorder::start(
            Arc::clone(&sup),
            db,
        )))
    });
    let recording = recorder.clone().map(|recorder| {
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(recorder::RECORD_EVERY).await;
                recorder.lock().await.tick();
            }
        })
    });
    for name in preload {
        let sup = Arc::clone(&sup);
        tokio::spawn(async move {
            if let Err(e) = sup.preload(&name).await {
                tracing::info!("preloading {name}: {e}");
            }
        });
    }

    // From here on the server serves until something tells it to stop (ADR 0031).
    let close = Arc::new(Notify::new());
    let mut server = tokio::spawn({
        let close = Arc::clone(&close);
        async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async move { close.notified().await })
                .await
        }
    });
    let mut result = Ok(());
    let why = tokio::select! {
        _ = shutdown.notified() => StopReason::Down,
        why = signals.next() => why,
        // It never ends by itself, but if it does, the models must not stay.
        ended = &mut server => {
            result = ended.unwrap_or_else(|e| Err(std::io::Error::other(e)));
            StopReason::Down
        }
    };
    reaper.abort();
    sampler.abort();
    if let Some(recording) = recording {
        recording.abort();
    }
    // Once while the models are still loaded, for their last numbers.
    if let Some(recorder) = &recorder {
        recorder.lock().await.tick();
    }
    sup.begin_shutdown(why);
    close.notify_one();
    let mut at_once = why == StopReason::Quit;
    if at_once {
        sup.cut(Cut::AtOnce(why));
    } else {
        tokio::select! {
            _ = sup.drained() => {}
            again = signals.again() => {
                at_once = true;
                sup.cut(Cut::AtOnce(again));
            }
            _ = tokio::time::sleep(RESPONSE_GRACE) => sup.cut(Cut::Limit(RESPONSE_GRACE)),
        }
    }
    let stopped = async {
        let last_bytes = async {
            if !server.is_finished() {
                let _ = tokio::time::timeout(LAST_BYTES, &mut server).await;
            }
        };
        let runtimes = async {
            sup.shutdown().await;
            // Whoever follows the events has them all now; an open answer would hold the
            // server up.
            sup.log.close();
        };
        tokio::join!(runtimes, last_bytes);
    };
    // A process that was killed is gone at once, unless a driver holds it.
    let killed = async {
        let _ = tokio::time::timeout(KILLED, sup.shutdown()).await;
    };
    if at_once {
        killed.await;
    } else {
        tokio::select! {
            _ = stopped => {}
            again = signals.again() => {
                sup.cut(Cut::AtOnce(again));
                killed.await;
            }
        }
    }
    // And once after, for the last responses and the unloads. Then wait for the database.
    if let Some(recorder) = recorder {
        let mut recorder = recorder.lock().await;
        recorder.tick();
        recorder.finish().await;
    }
    result
}
