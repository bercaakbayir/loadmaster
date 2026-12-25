//! Runtime processes: spawn with logs, wait for readiness, stop gracefully.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use tokio::process::{Child, Command};

/// A runtime that was started. It leads a process group of its own, so Ctrl-C in the
/// terminal does not reach it: only the supervisor stops it, and it can finish a response
/// first (ADR 0031). A signal goes to the whole group, so a wrapper script does not leave its
/// children behind. When this is dropped, what is left of the group is killed.
pub struct Runtime {
    child: Child,
    /// `None` when the group is gone.
    #[cfg(unix)]
    group: Option<nix::unistd::Pid>,
}

impl Runtime {
    pub fn id(&self) -> Option<u32> {
        self.child.id()
    }

    /// Wait for the process to end by itself. What it left behind is killed.
    pub async fn wait(&mut self) -> std::io::Result<std::process::ExitStatus> {
        let status = self.child.wait().await;
        self.kill_group();
        status
    }

    fn try_wait(&mut self) -> Option<std::process::ExitStatus> {
        let status = self.child.try_wait().ok().flatten();
        if status.is_some() {
            self.kill_group();
        }
        status
    }

    /// SIGTERM, then SIGKILL when `patience` is over. On Windows there is no graceful signal
    /// for a console child, so it is terminated directly.
    pub async fn stop(&mut self, patience: impl Future<Output = ()>) {
        #[cfg(unix)]
        if let Some(group) = self.group {
            use nix::sys::signal::{Signal, killpg};
            let _ = killpg(group, Signal::SIGTERM);
            let gone = async {
                let _ = self.child.wait().await;
                while killpg(group, None).is_ok() {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            };
            tokio::select! {
                _ = gone => {}
                _ = patience => {}
            }
        }
        #[cfg(not(unix))]
        drop(patience);
        self.kill_group();
        let _ = self.child.kill().await;
    }

    #[cfg(unix)]
    fn kill_group(&mut self) {
        if let Some(group) = self.group.take() {
            let _ = nix::sys::signal::killpg(group, nix::sys::signal::Signal::SIGKILL);
        }
    }

    #[cfg(not(unix))]
    fn kill_group(&mut self) {}
}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.kill_group();
    }
}

/// How to start one model's runtime. The supervisor appends `--host 127.0.0.1 --port N`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchSpec {
    pub argv: Vec<String>,
    pub env: Vec<(String, String)>,
    pub log: PathBuf,
    /// Polled until it answers 200.
    pub ready_path: String,
}

/// A free loopback port (bound and released; the runtime binds it right after).
pub fn free_port() -> std::io::Result<u16> {
    let l = std::net::TcpListener::bind(("127.0.0.1", 0))?;
    Ok(l.local_addr()?.port())
}

pub fn spawn(spec: &LaunchSpec, port: u16) -> std::io::Result<Runtime> {
    if let Some(dir) = spec.log.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&spec.log)?;
    let mut argv = spec.argv.clone();
    argv.extend([
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
    ]);
    {
        use std::io::Write;
        let mut l = &log;
        writeln!(l, "--- loadmaster: starting {}", argv.join(" "))?;
    }
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..])
        .envs(spec.env.iter().cloned())
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log)
        .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);
    // CREATE_NEW_PROCESS_GROUP: the same, for a Windows console.
    #[cfg(windows)]
    cmd.creation_flags(0x0000_0200);
    let child = cmd.spawn()?;
    Ok(Runtime {
        #[cfg(unix)]
        group: child.id().map(|pid| nix::unistd::Pid::from_raw(pid as i32)),
        child,
    })
}

#[derive(Debug, PartialEq, Eq)]
pub enum NotReady {
    Exited(Option<i32>),
    Timeout,
}

/// Poll `http://127.0.0.1:port{path}` until 200, the child exits, or `timeout`.
pub async fn wait_ready(
    http: &reqwest::Client,
    child: &mut Runtime,
    port: u16,
    path: &str,
    timeout: Duration,
) -> Result<(), NotReady> {
    let url = format!("http://127.0.0.1:{port}{path}");
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait() {
            return Err(NotReady::Exited(status.code()));
        }
        if let Ok(r) = http.get(&url).timeout(Duration::from_secs(2)).send().await
            && r.status().is_success()
        {
            return Ok(());
        }
        if tokio::time::Instant::now() >= deadline {
            return Err(NotReady::Timeout);
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// The default log location for a model.
pub fn log_path(logs_dir: &Path, name: &str) -> PathBuf {
    logs_dir.join(format!("{name}.log"))
}
