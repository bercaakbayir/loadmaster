//! Supervisor: process manager, footprint-based eviction, OpenAI-compatible proxy,
//! health checks and `/metrics`.

pub mod context;
pub mod events;
pub mod evict;
pub mod memory;
pub mod metrics;
pub mod process;
pub mod proxy;
pub mod queue;
pub mod recorder;
pub mod sampler;
pub mod supervisor;

use std::sync::Arc;
use std::time::Duration;

use events::StopReason;
pub use proxy::Routes;
pub use supervisor::{Group, ModelSpec, Options, QueueOptions, State, Status, Supervisor};
use tokio::sync::Notify;

/// Serve until `/loadmaster/shutdown`, Ctrl-C or SIGTERM, then stop every model.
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

    let signal = {
        let shutdown = Arc::clone(&shutdown);
        let sup = Arc::clone(&sup);
        async move {
            let why = tokio::select! {
                _ = shutdown.notified() => StopReason::Down,
                _ = tokio::signal::ctrl_c() => StopReason::Interrupt,
                _ = terminate() => StopReason::Terminate,
            };
            sup.stopping(why);
        }
    };
    let result = axum::serve(listener, app)
        .with_graceful_shutdown(signal)
        .await;
    reaper.abort();
    sampler.abort();
    if let Some(recording) = recording {
        recording.abort();
    }
    // Once while the models are still loaded, for their last numbers.
    if let Some(recorder) = &recorder {
        recorder.lock().await.tick();
    }
    sup.shutdown().await;
    // And once after, for the unloads. Then wait for the database.
    if let Some(recorder) = recorder {
        let mut recorder = recorder.lock().await;
        recorder.tick();
        recorder.finish().await;
    }
    result
}

#[cfg(unix)]
async fn terminate() {
    match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
        Ok(mut term) => {
            term.recv().await;
        }
        Err(_) => std::future::pending().await,
    }
}

#[cfg(not(unix))]
async fn terminate() {
    std::future::pending::<()>().await
}
