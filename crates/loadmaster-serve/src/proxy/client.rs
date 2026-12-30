//! Stage 2, before the wait for a model: which project sent the request (ADR 0037).
//!
//! The first of these that gives a label counts: the header `X-Loadmaster-Project`, an API
//! key of the form `lm-<project>`, the product name in `User-Agent`. An API key of any
//! other form may be a secret: it is not stored, shown or logged, and no part of it is.

use std::time::SystemTime;

use axum::http::{HeaderMap, header};
use loadmaster_state::clients::{UNKNOWN, key_label, label};

use super::{App, Request};

/// The header that names the project.
pub const PROJECT_HEADER: &str = "x-loadmaster-project";

fn project(headers: &HeaderMap) -> String {
    let text = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
    let bearer = || {
        let (scheme, key) = text(header::AUTHORIZATION.as_str())?.split_once(' ')?;
        scheme.eq_ignore_ascii_case("bearer").then(|| key.trim())
    };
    // `curl/8.7.1`, `OpenAI/Python 1.40.0`, `python-requests/2.32`: up to the version.
    let product = || text(header::USER_AGENT.as_str())?.split(['/', ' ']).next();
    text(PROJECT_HEADER)
        .and_then(label)
        .or_else(|| key_label(bearer()?))
        // Anthropic-style clients send the key here.
        .or_else(|| key_label(text("x-api-key")?))
        .or_else(|| label(product()?))
        .unwrap_or_else(|| UNKNOWN.to_owned())
}

/// Look at who sent the request. It never refuses one and changes nothing in the answer.
pub(super) fn run(app: &App, req: &mut Request, headers: &HeaderMap) {
    req.project = app
        .sup
        .metrics
        .clients
        .admit(project(headers), SystemTime::now());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(pairs: &[(&'static str, &str)]) -> String {
        let headers = pairs
            .iter()
            .map(|(k, v)| (k.parse().unwrap(), v.parse().unwrap()))
            .collect();
        project(&headers)
    }

    #[test]
    fn the_header_then_the_key_then_the_user_agent() {
        let ua = ("user-agent", "python-requests/2.32");
        let key = ("authorization", "Bearer lm-blog");
        assert_eq!(of(&[("x-loadmaster-project", "shop"), key, ua]), "shop");
        assert_eq!(of(&[key, ua]), "blog");
        assert_eq!(of(&[("authorization", "bearer lm-shop")]), "shop");
        assert_eq!(of(&[("x-api-key", "lm-shop"), ua]), "shop");
        assert_eq!(of(&[ua]), "python-requests");
        assert_eq!(of(&[("user-agent", "OpenAI/Python 1.40.0")]), "openai");
        assert_eq!(of(&[]), "unknown");
        // An empty header does not hide the next one.
        assert_eq!(of(&[("x-loadmaster-project", " "), key]), "blog");
    }

    #[test]
    fn another_key_gives_no_label() {
        for key in [
            "Bearer sk-secret",
            "Basic bG0tc2hvcA==",
            "lm-shop",
            "Bearer",
        ] {
            assert_eq!(of(&[("authorization", key)]), "unknown", "{key}");
        }
        assert_eq!(
            of(&[("authorization", "Bearer sk-x"), ("user-agent", "curl/8")]),
            "curl"
        );
    }
}
