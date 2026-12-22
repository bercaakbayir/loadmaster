//! Co-residency groups (ADR 0029): models of the lockfile that stay in memory together.
//!
//! A group names entries; the settings that let them fit are the entries' own frozen
//! fields. `loadmaster plan A B --group NAME` writes both.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::{Lockfile, Model};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub name: String,
    /// Names of `[[model]]` entries, two or more.
    pub models: Vec<String>,
}

impl Lockfile {
    pub fn group(&self, name: &str) -> Option<&Group> {
        self.groups.iter().find(|g| g.name == name)
    }

    /// Write planned entries and the group that holds them. An entry replaces the derived
    /// fields (context, slots, footprint, flags, projector) of the entry with its name and
    /// keeps what the user chose; a new name is added.
    pub fn set_group(&mut self, name: &str, members: Vec<Model>) {
        let models = members.iter().map(|m| m.name.clone()).collect();
        for m in members {
            match self.models.iter_mut().find(|x| x.name == m.name) {
                Some(old) => {
                    old.ctx = m.ctx;
                    old.parallel = m.parallel;
                    old.footprint_gb = m.footprint_gb;
                    old.flags = m.flags;
                    old.mmproj = m.mmproj.or(old.mmproj.take());
                }
                None => self.models.push(m),
            }
        }
        let group = Group {
            name: name.to_owned(),
            models,
        };
        match self.groups.iter_mut().find(|g| g.name == name) {
            Some(old) => *old = group,
            None => self.groups.push(group),
        }
    }

    pub(crate) fn group_problems(&self, out: &mut Vec<String>) {
        let mut names = HashSet::new();
        for g in &self.groups {
            let id = format!("group `{}`", g.name);
            if g.name.is_empty() {
                out.push("a group has an empty name".into());
            }
            if !names.insert(g.name.as_str()) {
                out.push(format!("{id}: duplicate name"));
            }
            if g.models.len() < 2 {
                out.push(format!("{id}: needs two or more models"));
            }
            let mut seen = HashSet::new();
            for m in &g.models {
                if self.model(m).is_none() {
                    out.push(format!("{id}: no model named `{m}`"));
                }
                if !seen.insert(m) {
                    out.push(format!("{id}: `{m}` is listed twice"));
                }
            }
        }
    }
}
