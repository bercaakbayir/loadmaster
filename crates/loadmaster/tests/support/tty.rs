//! A pseudo-terminal that a program has as its controlling terminal, and the text on its
//! screen: enough of a terminal for what the TUI writes.
#![allow(dead_code)]

use std::io::{Read, Write};
use std::os::fd::OwnedFd;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{Child, Command, ExitStatus, Output, Stdio};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rustix::pty::{OpenptFlags, grantpt, openpt, ptsname, unlockpt};

const PROGRAM: &str = "LM_TTY_PROGRAM";
/// Set: the terminal is not the controlling one, so its end is not told with a SIGHUP.
pub const NO_HANGUP: &str = "LM_TTY_NO_HANGUP";

/// The body of a test `on_a_terminal` in each test file that uses this: it makes its stdin
/// the controlling terminal of a new session and becomes the program. Only this process can
/// do that for itself.
pub fn become_program() {
    let Ok(program) = std::env::var(PROGRAM) else {
        return;
    };
    let program: Vec<String> = serde_json::from_str(&program).unwrap();
    rustix::process::setsid().unwrap();
    if std::env::var_os(NO_HANGUP).is_none() {
        rustix::process::ioctl_tiocsctty(std::io::stdin()).unwrap();
    }
    let e = Command::new(&program[0])
        .args(&program[1..])
        .env_remove(PROGRAM)
        .exec();
    panic!("{}: {e}", program[0]);
}

/// Held to open a terminal and to start a process: a process that starts between the two steps
/// of the first would keep the terminal open for ever.
static ONE: Mutex<()> = Mutex::new(());

pub fn spawn(cmd: &mut Command) -> Child {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    cmd.spawn().unwrap()
}

/// As `Command::output`.
pub fn output(cmd: &mut Command) -> Output {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    spawn(cmd).wait_with_output().unwrap()
}

fn open() -> OwnedFd {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    // macOS refuses one now and then, when many programs open terminals.
    let new = || openpt(OpenptFlags::RDWR | OpenptFlags::NOCTTY);
    let pty = (0..50).find_map(|_| {
        new()
            .inspect_err(|_| std::thread::sleep(Duration::from_millis(20)))
            .ok()
    });
    let pty = pty.expect("a pseudo-terminal");
    rustix::io::fcntl_setfd(&pty, rustix::io::FdFlags::CLOEXEC).unwrap();
    pty
}

/// The cells of the screen.
struct Screen {
    cells: Vec<Vec<char>>,
    at: (usize, usize),
    /// The other screen, that a full-screen program gives back at its end, is not shown.
    full: bool,
    cursor: bool,
    /// The start of a sequence whose end has not come yet.
    rest: Vec<u8>,
}

impl Screen {
    fn new(columns: usize, rows: usize) -> Self {
        Screen {
            cells: vec![vec![' '; columns]; rows],
            at: (0, 0),
            full: false,
            cursor: true,
            rest: Vec::new(),
        }
    }

    fn put(&mut self, c: char) {
        let (y, x) = self.at;
        match c {
            '\r' => self.at.1 = 0,
            '\n' => self.at.0 = (y + 1).min(self.cells.len() - 1),
            c if c.is_control() => {}
            c => {
                if let Some(cell) = self.cells[y].get_mut(x) {
                    *cell = c;
                }
                self.at.1 += 1;
            }
        }
    }

    fn sequence(&mut self, params: &str, end: char) {
        let number = |i: usize| {
            let n = params.split(';').nth(i).and_then(|p| p.parse().ok());
            n.unwrap_or(1usize).max(1)
        };
        let (rows, columns) = (self.cells.len(), self.cells[0].len());
        match (end, params) {
            ('H', _) => self.at = ((number(0) - 1).min(rows - 1), number(1) - 1),
            ('J', "2") => self.cells = vec![vec![' '; columns]; rows],
            ('J', _) => {
                self.cells[self.at.0][self.at.1.min(columns)..].fill(' ');
                for line in &mut self.cells[self.at.0 + 1..] {
                    line.fill(' ');
                }
            }
            ('K', _) => self.cells[self.at.0][self.at.1.min(columns)..].fill(' '),
            ('h' | 'l', "?1049") => {
                self.full = end == 'h';
                self.cells = vec![vec![' '; columns]; rows];
            }
            ('h' | 'l', "?25") => self.cursor = end == 'h',
            _ => {}
        }
    }

    fn write(&mut self, bytes: &[u8]) {
        self.rest.extend_from_slice(bytes);
        let all = std::mem::take(&mut self.rest);
        // A character may have come in half.
        let text = match std::str::from_utf8(&all) {
            Ok(t) => t,
            Err(e) => std::str::from_utf8(&all[..e.valid_up_to()]).unwrap(),
        };
        let mut left = text;
        while let Some(c) = left.chars().next() {
            let seq = left.as_bytes();
            let used = match (c, seq.get(1)) {
                ('\x1b', None) => break,
                ('\x1b', Some(b'[')) => {
                    let Some(end) = left[2..].find(|c: char| ('@'..='~').contains(&c)) else {
                        break;
                    };
                    let last = left[2 + end..].chars().next().unwrap();
                    self.sequence(&left[2..2 + end], last);
                    end + 3
                }
                // The clipboard and titles: up to BEL or ESC \.
                ('\x1b', Some(b']')) => {
                    let ends = [("\x07", 1), ("\x1b\\", 2)];
                    let end = ends.map(|(e, n)| left[2..].find(e).map(|i| 2 + i + n));
                    match end.into_iter().flatten().min() {
                        Some(n) => n,
                        None => break,
                    }
                }
                ('\x1b', Some(_)) => 2,
                _ => {
                    self.put(c);
                    c.len_utf8()
                }
            };
            left = &left[used..];
        }
        self.rest = all[text.len() - left.len()..].to_vec();
    }

    fn text(&self) -> String {
        let lines = self.cells.iter();
        let lines = lines.map(|l| l.iter().collect::<String>().trim_end().to_owned());
        lines.collect::<Vec<_>>().join("\n")
    }
}

/// A program on its terminal.
pub struct Tty {
    pub child: Child,
    /// The terminal's end of the line. Without it, the terminal has closed.
    pty: Option<std::fs::File>,
    screen: Arc<Mutex<Screen>>,
    reads: Reads,
    reader: Option<std::thread::JoinHandle<()>>,
}

/// What the reader of the terminal does.
type Reads = Arc<AtomicU8>;
const READS: u8 = 0;
const WAITS: u8 = 1;
const ENDS: u8 = 2;

impl Tty {
    /// Start `program` with `args` on a new terminal. `set` changes the command: its
    /// environment and directory.
    pub fn start(
        program: &str,
        args: &[&str],
        size: (u16, u16),
        set: impl FnOnce(&mut Command),
    ) -> Self {
        let pty = open();
        grantpt(&pty).unwrap();
        unlockpt(&pty).unwrap();
        let name = ptsname(&pty, Vec::new()).unwrap().into_string().unwrap();
        let tty = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(name)
            .unwrap();
        let mut window = rustix::termios::tcgetwinsize(&tty).unwrap();
        (window.ws_col, window.ws_row) = size;
        rustix::termios::tcsetwinsize(&tty, window).unwrap();

        let all: Vec<&str> = std::iter::once(program)
            .chain(args.iter().copied())
            .collect();
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["on_a_terminal", "--exact", "--nocapture", "--quiet"])
            .env(PROGRAM, serde_json::to_string(&all).unwrap())
            .env("TERM", "xterm-256color")
            .env("COLORTERM", "truecolor")
            .stdin(tty.try_clone().unwrap())
            .stdout(tty.try_clone().unwrap())
            .stderr(tty);
        set(&mut cmd);
        let child = spawn(&mut cmd);
        // The command still has its ends of the terminal.
        drop(cmd);

        let screen = Arc::new(Mutex::new(Screen::new(size.0.into(), size.1.into())));
        let mut from = std::fs::File::from(pty.try_clone().unwrap());
        // The reader has an end of the terminal too, and must be able to let it go.
        let flags = rustix::fs::fcntl_getfl(&from).unwrap();
        rustix::fs::fcntl_setfl(&from, flags | rustix::fs::OFlags::NONBLOCK).unwrap();
        let shown = Arc::clone(&screen);
        let reads = Reads::default();
        let now = Arc::clone(&reads);
        let reader = std::thread::spawn(move || {
            let mut buf = [0; 8192];
            loop {
                match now.load(Ordering::SeqCst) {
                    ENDS => return,
                    READS => match from.read(&mut buf) {
                        Ok(n @ 1..) => {
                            shown.lock().unwrap().write(&buf[..n]);
                            continue;
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                        // Nobody has the other end: at the start, or at the end.
                        _ => {}
                    },
                    _ => {}
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        });
        Tty {
            child,
            pty: Some(pty.into()),
            screen,
            reads,
            reader: Some(reader),
        }
    }

    /// The terminal's window closes.
    pub fn close(&mut self) {
        self.reads.store(ENDS, Ordering::SeqCst);
        if let Some(r) = self.reader.take() {
            r.join().unwrap();
        }
        self.pty = None;
    }

    /// The terminal is there and takes no more text, as one that is stopped.
    pub fn stop_reading(&self) {
        self.reads.store(WAITS, Ordering::SeqCst);
    }

    pub fn screen(&self) -> String {
        self.screen.lock().unwrap().text()
    }

    /// Whether a full-screen program still has the terminal: its other screen, a hidden
    /// cursor, or keys that come without Enter.
    pub fn is_taken(&self) -> bool {
        let raw = self.is_raw();
        let s = self.screen.lock().unwrap();
        s.full || !s.cursor || raw
    }

    /// Keys come without Enter, and do not show.
    pub fn is_raw(&self) -> bool {
        let modes = rustix::termios::tcgetattr(self.pty.as_ref().unwrap()).unwrap();
        !modes
            .local_modes
            .contains(rustix::termios::LocalModes::ICANON | rustix::termios::LocalModes::ECHO)
    }

    pub fn send(&mut self, keys: &str) {
        let pty = self.pty.as_mut().expect("the terminal is open");
        pty.write_all(keys.as_bytes()).unwrap();
    }

    /// Wait until the screen has `text`.
    #[track_caller]
    pub fn wait_for(&mut self, text: &str) -> String {
        self.wait_until(text, |s| s.contains(text))
    }

    /// Wait until the screen has each of `words`. The program draws in parts, so the first word
    /// can be there before the others.
    #[track_caller]
    pub fn wait_for_all(&mut self, words: &[&str]) -> String {
        let text = words.join("`, `");
        self.wait_until(&text, |s| words.iter().all(|w| s.contains(w)))
    }

    #[track_caller]
    pub fn wait_until(&mut self, text: &str, done: impl Fn(&str) -> bool) -> String {
        let start = Instant::now();
        loop {
            let s = self.screen();
            if done(&s) {
                return s;
            }
            if let Some(status) = self.child.try_wait().unwrap() {
                panic!("it ended ({status}) without `{text}`:\n{s}");
            }
            assert!(
                start.elapsed() < Duration::from_secs(30),
                "no `{text}` in:\n{s}"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    pub fn signal(&self, name: &str) {
        let pid = self.child.id().to_string();
        let kill = output(Command::new("kill").args([name, &pid]));
        assert!(kill.status.success());
    }

    /// The program ends within `limit`; its status and the time that it took.
    #[track_caller]
    pub fn ends_within(&mut self, limit: Duration) -> (ExitStatus, Duration) {
        let start = Instant::now();
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return (status, start.elapsed());
            }
            assert!(
                start.elapsed() < limit,
                "still there after {limit:?}:\n{}",
                self.screen()
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

impl Drop for Tty {
    fn drop(&mut self) {
        let _ = self.child.kill();
        // First: a process that ends waits until the terminal took its text.
        self.close();
        let _ = self.child.wait().map(|s| s.signal());
    }
}
