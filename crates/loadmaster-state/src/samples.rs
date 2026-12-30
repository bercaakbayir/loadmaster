//! Samples: what the running server measured over time, such as traffic and resource use (ADR 0019 and 0020).
//!
//! No tables yet. The task that builds this adds its migrations to [`GROUP`] and its
//! read and write functions to this file, and edits no other file of this crate.

use crate::Group;

pub(crate) const GROUP: Group = Group {
    name: "samples",
    migrations: &[],
};
