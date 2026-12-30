//! The local time of day. The standard library knows only UTC, and SQLite, which is already
//! in the binary, asks the operating system for the time zone on every platform (ADR 0030).

use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::Connection;

/// Formats times in this machine's time zone. It opens no file.
pub struct LocalClock(Option<Connection>);

impl LocalClock {
    pub fn new() -> Self {
        LocalClock(Connection::open_in_memory().ok())
    }

    /// `HH:MM:SS`, local time. When the time zone cannot be read: UTC, with a `Z`.
    pub fn hms(&self, at: SystemTime) -> String {
        let secs = at.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let local = self.0.as_ref().and_then(|c| {
            c.prepare_cached("SELECT strftime('%H:%M:%S', ?1, 'unixepoch', 'localtime')")
                .ok()?
                .query_row([secs as i64], |r| r.get::<_, String>(0))
                .ok()
        });
        local.unwrap_or_else(|| {
            let s = secs % 86_400;
            format!("{:02}:{:02}:{:02}Z", s / 3600, s / 60 % 60, s % 60)
        })
    }
}

impl Default for LocalClock {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn a_time_of_day_has_minutes_and_seconds_in_any_zone() {
        // Every zone in use now is a whole number of quarter hours from UTC.
        let t = LocalClock::new().hms(UNIX_EPOCH + Duration::from_secs(1_790_000_000));
        assert_eq!(t.len(), 8, "{t}");
        assert_eq!(&t[6..], "20", "{t}");
        let minutes: u32 = t[3..5].parse().unwrap();
        assert_eq!(minutes % 15, 13, "{t}");
        assert_eq!(LocalClock(None).hms(UNIX_EPOCH), "00:00:00Z");
    }
}
