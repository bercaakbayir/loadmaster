//! Requests per project and model (ADR 0037).
//!
//! The proxy's client stage asks [`Clients::admit`] for the label to use, and the end of a
//! request goes to [`Clients::finish`]. This keeps two sets of numbers: the totals since
//! `up` started, for `/metrics` and `/loadmaster/status`, and what the history recorder did
//! not store yet. Only labels, counts and times are kept.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use loadmaster_state::clients::{LABELS_PER_DAY, OTHER, ProjectUsage, UNKNOWN};
use serde_json::{Value, json};

use super::traffic::Finished;
use super::{Source, escape};

/// By model, then project.
type Usage = BTreeMap<(String, String), ProjectUsage>;

#[derive(Default)]
struct Inner {
    /// The day (UTC, since the epoch) that `labels` is for.
    day: u64,
    labels: HashSet<String>,
    totals: Usage,
    /// The labels in `totals`: at most [`LABELS_PER_DAY`] for the whole run, or the
    /// `/metrics` text would grow by as many each day.
    total_labels: HashSet<String>,
    /// Since the last [`Clients::take`]; `None` when nobody records.
    pending: Option<Usage>,
}

#[derive(Default)]
pub struct Clients(Mutex<Inner>);

/// `label` if `known` has it or has room for it, else [`OTHER`].
fn within(known: &mut HashSet<String>, label: String) -> String {
    if label == UNKNOWN || label == OTHER || known.contains(&label) {
        return label;
    }
    if known.len() >= LABELS_PER_DAY {
        return OTHER.to_owned();
    }
    known.insert(label.clone());
    label
}

fn add(to: &mut Usage, model: &str, project: String, fin: &Finished, failed: bool) {
    let u = to
        .entry((model.to_owned(), project.clone()))
        .or_insert_with(|| ProjectUsage {
            model: model.to_owned(),
            project,
            ..ProjectUsage::default()
        });
    u.requests += 1;
    u.errors += u64::from(failed);
    u.prompt_tokens += fin.prompt_tokens.unwrap_or(0);
    u.gen_tokens += fin.gen_tokens.unwrap_or(0);
    if let (Some(tokens), Some(rate)) = (fin.gen_tokens, fin.gen_tok_s)
        && rate > 0.0
    {
        u.gen_seconds += tokens as f64 / rate;
    }
}

impl Clients {
    /// The label that a request with `label` is counted under: itself, or [`OTHER`] when
    /// the day has its [`LABELS_PER_DAY`] labels already.
    pub fn admit(&self, label: String, now: SystemTime) -> String {
        let day = now
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() / 86_400);
        let mut inner = self.0.lock().unwrap();
        if inner.day != day {
            inner.day = day;
            inner.labels.clear();
        }
        within(&mut inner.labels, label)
    }

    /// A request ended: `failed` when the client got an error or half an answer.
    pub fn finish(&self, model: &str, project: &str, fin: &Finished, failed: bool) {
        let mut inner = self.0.lock().unwrap();
        let inner = &mut *inner;
        let shown = within(&mut inner.total_labels, project.to_owned());
        add(&mut inner.totals, model, shown, fin, failed);
        if let Some(pending) = &mut inner.pending {
            add(pending, model, project.to_owned(), fin, failed);
        }
    }

    /// Keep the numbers for [`Self::take`] from now on.
    pub fn start_recording(&self) {
        self.0.lock().unwrap().pending.get_or_insert_default();
    }

    /// What happened since the last call.
    pub fn take(&self) -> Vec<ProjectUsage> {
        let mut inner = self.0.lock().unwrap();
        inner
            .pending
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
            .into_values()
            .collect()
    }
}

impl Source for Clients {
    fn render(&self, o: &mut String) {
        let inner = self.0.lock().unwrap();
        let mut family = |name: &str, help: &str, value: &dyn Fn(&ProjectUsage) -> u64| {
            writeln!(o, "# HELP {name} {help}").unwrap();
            writeln!(o, "# TYPE {name} counter").unwrap();
            for u in inner.totals.values() {
                writeln!(
                    o,
                    "{name}{{model=\"{}\",project=\"{}\"}} {}",
                    escape(&u.model),
                    escape(&u.project),
                    value(u)
                )
                .unwrap();
            }
        };
        family(
            "loadmaster_project_requests_total",
            "Requests per project and model.",
            &|u| u.requests,
        );
        family(
            "loadmaster_project_errors_total",
            "Requests per project and model that failed.",
            &|u| u.errors,
        );
        family(
            "loadmaster_project_prompt_tokens_total",
            "Prompt tokens per project and model.",
            &|u| u.prompt_tokens,
        );
        family(
            "loadmaster_project_generated_tokens_total",
            "Generated tokens per project and model.",
            &|u| u.gen_tokens,
        );
    }

    fn status(&self, model: &str) -> Option<(&'static str, Value)> {
        let inner = self.0.lock().unwrap();
        let projects: Vec<Value> = inner
            .totals
            .values()
            .filter(|u| u.model == model)
            .map(|u| {
                json!({
                    "project": u.project,
                    "requests": u.requests,
                    "errors": u.errors,
                    "prompt_tokens": u.prompt_tokens,
                    "gen_tokens": u.gen_tokens,
                })
            })
            .collect();
        Some(("projects", projects.into()))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn fin() -> Finished {
        Finished {
            gen_tokens: Some(100),
            prompt_tokens: Some(20),
            gen_tok_s: Some(50.0),
            ttft: None,
        }
    }

    #[test]
    fn requests_are_counted_per_project_and_model() {
        let c = Clients::default();
        c.finish("alpha", "early", &fin(), false);
        assert!(c.take().is_empty(), "nobody records yet");
        c.start_recording();
        c.finish("alpha", "shop", &fin(), false);
        c.finish("alpha", "shop", &Finished::default(), true);
        c.finish("beta", "blog", &fin(), false);
        let new = c.take();
        assert_eq!(new.len(), 2);
        assert_eq!((new[0].project.as_str(), new[0].requests), ("shop", 2));
        assert_eq!((new[0].errors, new[0].gen_seconds), (1, 2.0));
        assert!(c.take().is_empty(), "each request is taken once");

        let (key, v) = c.status("alpha").unwrap();
        assert_eq!(key, "projects");
        assert_eq!(v.as_array().unwrap().len(), 2);
        assert_eq!(
            v[1],
            json!({"project": "shop", "requests": 2, "errors": 1,
                   "prompt_tokens": 20, "gen_tokens": 100})
        );
        let mut text = String::new();
        c.render(&mut text);
        for line in [
            "loadmaster_project_requests_total{model=\"alpha\",project=\"shop\"} 2",
            "loadmaster_project_errors_total{model=\"alpha\",project=\"shop\"} 1",
            "loadmaster_project_generated_tokens_total{model=\"beta\",project=\"blog\"} 100",
        ] {
            assert!(text.lines().any(|l| l == line), "no `{line}` in:\n{text}");
        }
    }

    #[test]
    fn labels_after_the_limit_are_other_until_the_next_day() {
        let c = Clients::default();
        let now = UNIX_EPOCH + Duration::from_secs(1_797_933_600);
        for i in 0..LABELS_PER_DAY {
            let l = format!("p{i}");
            assert_eq!(c.admit(l.clone(), now), l);
            c.finish("alpha", &l, &fin(), false);
        }
        assert_eq!(c.admit("late".into(), now), OTHER);
        assert_eq!(c.admit("p7".into(), now), "p7");
        assert_eq!(c.admit(UNKNOWN.into(), now), UNKNOWN);
        let tomorrow = now + Duration::from_secs(86_400);
        assert_eq!(c.admit("late".into(), tomorrow), "late");
        // The totals of a long run stay small.
        c.finish("alpha", "late", &fin(), false);
        let (_, v) = c.status("alpha").unwrap();
        let v = v.as_array().unwrap();
        assert_eq!(v.len(), LABELS_PER_DAY + 1);
        assert!(v.iter().any(|p| p["project"] == OTHER));
    }
}
