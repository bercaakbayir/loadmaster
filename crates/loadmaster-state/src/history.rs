//! History: the record of past runs that `loadmaster history` shows (ADR 0021).
//!
//! No tables yet. The task that builds this adds its migrations to [`GROUP`] and its
//! read and write functions to this file, and edits no other file of this crate.

use crate::Group;

pub(crate) const GROUP: Group = Group {
    name: "history",
    migrations: &[],
};
