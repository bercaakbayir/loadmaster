#![cfg(unix)]
//! A co-residency group in the server (ADR 0029): two models that stay loaded together,
//! and a third outside the group that takes a place for a while.

use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use loadmaster_hw::{FakeHw, GIB};
use loadmaster_serve::process::LaunchSpec;
use loadmaster_serve::{Group, ModelSpec, Options, QueueOptions, State, Supervisor};

const BIN: &str = env!("CARGO_BIN_EXE_loadmaster");

fn wait(what: &str, mut ok: impl FnMut() -> bool) {
    let start = Instant::now();
    while !ok() {
        assert!(start.elapsed() < Duration::from_secs(20), "never: {what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// `a` and `b` are the group; the budget of 20 holds two of the three models.
fn supervisor(dir: &Path, return_after: Duration) -> Arc<Supervisor> {
    let opts = Options {
        budget: 20,
        load_timeout: Duration::from_secs(20),
        idle_unload: Duration::from_millis(1),
        max_restarts: 0,
        backoff: Duration::from_millis(10),
        stop_grace: Duration::from_secs(5),
    };
    let specs = ["a", "b", "out"].map(|name| ModelSpec {
        name: name.into(),
        launch: LaunchSpec {
            argv: [BIN, "__fake-runtime", "--name", name]
                .map(String::from)
                .to_vec(),
            env: vec![],
            log: dir.join(format!("{name}.log")),
            ready_path: "/health".into(),
        },
        bytes: 10,
        keep_warm: false,
        // Only the group is meant to stay without this.
        idle_unload: (name == "out").then_some(Duration::ZERO),
    });
    let queue = QueueOptions {
        group: Some(Group {
            name: "desk".into(),
            models: vec!["a".into(), "b".into()],
            return_after,
        }),
        ..QueueOptions::default()
    };
    Supervisor::with_queue(opts, queue, specs.into())
}

fn states(sup: &Supervisor) -> [State; 3] {
    let s = sup.status();
    [s[0].state, s[1].state, s[2].state]
}

fn evictions(sup: &Supervisor, model: &str) -> u32 {
    let line = format!("loadmaster_model_evictions_total{{model=\"{model}\"}} ");
    let text = sup.metrics.render();
    let n = text.lines().find_map(|l| l.strip_prefix(&line)).unwrap();
    n.parse().unwrap()
}

/// Call the periodic work, as `serve` does, until `ok`.
async fn tick_until(sup: &Arc<Supervisor>, what: &str, ok: impl Fn() -> bool) {
    let start = Instant::now();
    while !ok() {
        assert!(start.elapsed() < Duration::from_secs(20), "never: {what}");
        sup.reap_idle().await;
        sup.restore_group();
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_group_stays_together_and_returns_after_an_outside_model() {
    use State::{Ready, Stopped};
    let dir = tempfile::tempdir().unwrap();
    let sup = supervisor(dir.path(), Duration::from_millis(300));

    // Loads by itself, and is never evicted or idle-unloaded, whichever member is used.
    tick_until(&sup, "group loaded", || {
        states(&sup) == [Ready, Ready, Stopped]
    })
    .await;
    for name in ["a", "b", "b", "a"] {
        drop(sup.acquire(name).await.unwrap());
        sup.reap_idle().await;
    }
    assert_eq!(states(&sup), [Ready, Ready, Stopped]);
    assert_eq!((evictions(&sup, "a"), evictions(&sup, "b")), (0, 0));

    // A model outside it: the least recently used member makes room, the other stays.
    let lease = sup.acquire("out").await.unwrap();
    assert_eq!(states(&sup), [Ready, Stopped, Ready]);
    // The group does not return while the outside model is in use.
    let busy_until = Instant::now() + Duration::from_millis(600);
    tick_until(&sup, "time passes", || Instant::now() > busy_until).await;
    assert_eq!(states(&sup), [Ready, Stopped, Ready]);
    drop(lease);
    // Then it does, and only the outside model goes.
    tick_until(&sup, "group returned", || {
        states(&sup) == [Ready, Ready, Stopped]
    })
    .await;
    assert_eq!(
        (
            evictions(&sup, "a"),
            evictions(&sup, "b"),
            evictions(&sup, "out")
        ),
        (0, 1, 1)
    );

    // A request for the absent member does not wait for that, and spares the other member,
    // though that one was used longer ago than the outside model.
    drop(sup.acquire("out").await.unwrap());
    let gone = if states(&sup)[0] == Stopped { "a" } else { "b" };
    drop(sup.acquire(gone).await.unwrap());
    assert_eq!(states(&sup), [Ready, Ready, Stopped]);

    // `unload` is the user's word: the group does not undo it, a request does.
    sup.unload("a").await.unwrap();
    let later = Instant::now() + Duration::from_millis(500);
    tick_until(&sup, "time passes", || Instant::now() > later).await;
    assert_eq!(states(&sup), [Stopped, Ready, Stopped]);
    drop(sup.acquire("a").await.unwrap());
    assert_eq!(states(&sup), [Ready, Ready, Stopped]);
    sup.shutdown().await;
}

/// `up --group`: the group loads with its lockfile settings, serves, and shows in `status`.
#[test]
fn up_loads_a_lockfile_group_and_status_shows_it() {
    let dir = tempfile::tempdir().unwrap();
    let fake = dir.path().join("fake.sh");
    std::fs::write(
        &fake,
        format!("#!/bin/sh\nexec {BIN} __fake-runtime \"$@\"\n"),
    )
    .unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let model = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/gguf/qwen3-8b/Qwen3-8B-Q4_K_M.gguf");
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let hw = dir.path().join("hw.json");
    let mut snap = FakeHw::rtx_4090().0;
    snap.gpus[0].usable_bytes = 21 * GIB; // two of the 10 GiB models, not three
    std::fs::write(&hw, serde_json::to_string(&snap).unwrap()).unwrap();
    let mut text = format!(
        "version = 1\n\n[host]\ngpu = \"NVIDIA GeForce RTX 4090\"\nvram_gb = 24.0\nheadroom_gb = 1.0\n\n[proxy]\nlisten = \"127.0.0.1:{port}\"\nidle_unload_s = 0\nload_timeout_s = 20\n\n"
    );
    for (name, ctx) in [("out", 1024), ("a", 4096), ("b", 8192)] {
        text += &format!(
            "[[model]]\nname = \"{name}\"\nsource = \"{}\"\nruntime = \"llama.cpp\"\nruntime_bin = \"{}\"\nctx = {ctx}\nfootprint_gb = 10.0\nflags = [\"--name\", \"{name}\"]\nkeep_warm = {}\naliases = []\n\n",
            model.display(),
            fake.display(),
            name == "out"
        );
    }
    text += "[[group]]\nname = \"desk\"\nmodels = [\"a\", \"b\"]\n\n[[group]]\nname = \"all\"\nmodels = [\"a\", \"b\", \"out\"]\n";
    let lock = dir.path().join("models.lock");
    std::fs::write(&lock, text).unwrap();
    let cli = |args: &[&str]| {
        let mut c = Command::new(BIN);
        c.args(args)
            .args(["--lock", lock.to_str().unwrap()])
            .env("LOADMASTER_HOME", dir.path());
        c
    };
    let hw_args = ["--hw-file", hw.to_str().unwrap()];

    // A group that is not there, or does not fit, is an error before anything starts.
    for (name, says) in [("nope", "it has desk, all"), ("all", "plan it again")] {
        let o = cli(&["up", "--group", name])
            .args(hw_args)
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success() && err.contains(says), "{err}");
    }

    let up = cli(&["up", "--group", "desk"])
        .args(hw_args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    struct Guard(std::process::Child);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = Command::new("kill").arg(self.0.id().to_string()).status();
            let _ = self.0.wait();
        }
    }
    let _up = Guard(up);
    let status = || {
        let o = cli(&["status"]).output().unwrap();
        String::from_utf8_lossy(&o.stdout).into_owned()
    };
    let ready = "\nGROUP desk is active, 2 of 2 ready: a, b\n";
    wait("the group is ready", || status().contains(ready));
    // The keep_warm model outside the group did not take a member's place.
    let v: serde_json::Value =
        serde_json::from_slice(&cli(&["status", "--json"]).output().unwrap().stdout).unwrap();
    assert_eq!(v[0]["state"], "stopped", "{v}");
    assert_eq!(
        (&v[0]["group"], &v[1]["group"]),
        (&serde_json::Value::Null, &"desk".into())
    );
    // Each backend got its entry's settings.
    for (name, ctx) in [("a", "-c 4096 "), ("b", "-c 8192 ")] {
        let log = std::fs::read_to_string(dir.path().join(format!("logs/{name}.log"))).unwrap();
        assert!(log.contains(ctx), "{log}");
    }

    // An outside model is served, and `status` shows who made room.
    let o = cli(&["swap", "out"]).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let text = status();
    assert!(
        text.contains("GROUP desk is active, 1 of 2 ready: "),
        "{text}"
    );
    assert!(text.contains("(stopped)"), "{text}");
}
