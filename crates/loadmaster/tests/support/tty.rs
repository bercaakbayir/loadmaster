//! A pseudo-terminal that a program has as its controlling terminal, and the text on its
//! screen: enough of a terminal for what the TUI writes.
#![allow(dead_code)]

use std::io::{Read, Write};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{Child, Command, ExitStatus};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rustix::pty::{OpenptFlags, grantpt, openpt, ptsname, unlockpt};

const PROGRAM: &str = "LM_TTY_PROGRAM";

/// The body of a test `on_a_terminal` in each test file that uses this: it makes its stdin
/// the controlling terminal of a new session and becomes the program. Only this process can
/// do that for itself.
pub fn become_program() {
    let Ok(program) = std::env::var(PROGRAM) else {
        return;
    };
    let program: Vec<String> = serde_json::from_str(&program).unwrap();
    rustix::process::setsid().unwrap();
    rustix::process::ioctl_tiocsctty(std::io::stdin()).unwrap();
    let e = Command::new(&program[0])
        .args(&program[1..])
        .env_remove(PROGRAM)
        .exec();
    panic!("{}: {e}", program[0]);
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
}

impl Tty {
    /// Start `program` with `args` on a new terminal. `set` changes the command: its
    /// environment and directory.
    pub fn start(
        program: &str,
        args: &[&str],
        size: (u16, u16),
        set: impl FnOnce(&mut Command),
    ) -> Self {
        let pty = openpt(OpenptFlags::RDWR | OpenptFlags::NOCTTY).unwrap();
        grantpt(&pty).unwrap();
        unlockpt(&pty).unwrap();
        // No child may keep the terminal open after this end closes.
        rustix::io::fcntl_setfd(&pty, rustix::io::FdFlags::CLOEXEC).unwrap();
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
        let child = cmd.spawn().unwrap();
        // The command still has its ends of the terminal.
        drop(cmd);

        let screen = Arc::new(Mutex::new(Screen::new(size.0.into(), size.1.into())));
        let mut from = std::fs::File::from(pty.try_clone().unwrap());
        let shown = Arc::downgrade(&screen);
        std::thread::spawn(move || {
            let mut buf = [0; 8192];
            while let Ok(n @ 1..) = from.read(&mut buf) {
                match shown.upgrade() {
                    Some(s) => s.lock().unwrap().write(&buf[..n]),
                    None => return,
                }
            }
        });
        Tty {
            child,
            pty: Some(pty.into()),
            screen,
        }
    }

    pub fn screen(&self) -> String {
        self.screen.lock().unwrap().text()
    }

    /// Whether a full-screen program still has the terminal: its other screen, a hidden
    /// cursor, or keys that come without Enter.
    pub fn is_taken(&self) -> bool {
        let s = self.screen.lock().unwrap();
        let modes = rustix::termios::tcgetattr(self.pty.as_ref().unwrap()).unwrap();
        let raw = !modes
            .local_modes
            .contains(rustix::termios::LocalModes::ICANON | rustix::termios::LocalModes::ECHO);
        s.full || !s.cursor || raw
    }

    pub fn send(&mut self, keys: &str) {
        let pty = self.pty.as_mut().expect("the terminal is open");
        pty.write_all(keys.as_bytes()).unwrap();
    }

    /// Wait until the screen has `text`.
    #[track_caller]
    pub fn wait_for(&mut self, text: &str) -> String {
        let start = Instant::now();
        loop {
            let s = self.screen();
            if s.contains(text) {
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
        assert!(
            Command::new("kill")
                .args([name, &pid])
                .status()
                .unwrap()
                .success()
        );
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
        let _ = self.child.wait().map(|s| s.signal());
    }
}
