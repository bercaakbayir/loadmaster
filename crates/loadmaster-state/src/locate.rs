//! Where the state database is.

use std::path::{Path, PathBuf};

use crate::Error;

/// The environment variable that moves the database file.
pub const ENV: &str = "LOADMASTER_STATE_DB";
/// The file's name in loadmaster's state directory.
pub const FILE_NAME: &str = "state.db";

/// The path of the state database. In order: `flag` (the `--state-db` option),
/// `$LOADMASTER_STATE_DB`, then `state.db` in loadmaster's state directory, which is
/// `$LOADMASTER_HOME`, else `.loadmaster` in the home directory (`$HOME`, or
/// `%USERPROFILE%` on Windows). `env` looks up an environment variable; an empty value
/// counts as not set.
pub fn locate(flag: Option<&Path>, env: impl Fn(&str) -> Option<String>) -> Result<PathBuf, Error> {
    let var = |k: &str| env(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(path) = flag {
        return Ok(path.to_owned());
    }
    if let Some(path) = var(ENV) {
        return Ok(path);
    }
    if let Some(dir) = var("LOADMASTER_HOME") {
        return Ok(dir.join(FILE_NAME));
    }
    var("HOME")
        .or_else(|| var("USERPROFILE"))
        .map(|home| home.join(".loadmaster").join(FILE_NAME))
        .ok_or(Error::NoHome)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| {
            vars.iter()
                .find(|(name, _)| *name == k)
                .map(|(_, v)| (*v).to_owned())
        }
    }

    #[test]
    fn flag_then_variable_then_state_directory() {
        let all = [
            ("LOADMASTER_STATE_DB", "/var/db/lm.db"),
            ("LOADMASTER_HOME", "/srv/lm"),
            ("HOME", "/home/u"),
        ];
        let at = |flag: Option<&str>, vars: &[(&str, &str)]| {
            locate(flag.map(Path::new), env(vars)).map_err(|e| e.to_string())
        };
        assert_eq!(at(Some("/tmp/x.db"), &all), Ok("/tmp/x.db".into()));
        assert_eq!(at(None, &all), Ok("/var/db/lm.db".into()));
        assert_eq!(at(None, &all[1..]), Ok("/srv/lm/state.db".into()));
        assert_eq!(
            at(None, &all[2..]),
            Ok("/home/u/.loadmaster/state.db".into())
        );
        // An empty variable is not set.
        assert_eq!(
            at(None, &[("LOADMASTER_STATE_DB", ""), ("USERPROFILE", "/u")]),
            Ok("/u/.loadmaster/state.db".into())
        );
        assert!(at(None, &[]).unwrap_err().contains("--state-db"));
    }
}
