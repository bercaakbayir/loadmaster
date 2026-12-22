//! Models in the Ollama registry, named `ollama://name[:tag]`. A stub: the spec is parsed
//! here and [`open`] is the one function the CLI calls. The task that builds the registry
//! client fills in [`open`].

use loadmaster_model::ModelInfo;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(
        "ollama://{name}:{tag}: models from the Ollama registry are not built yet; for a model that `ollama pull` already downloaded, use its name from `loadmaster scan`"
    )]
    NotBuilt { name: String, tag: String },
}

/// `ollama://name[:tag]`, where the name can carry a namespace (`user/model`). The tag is
/// `latest` when none is given, as in Ollama.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spec {
    pub name: String,
    pub tag: String,
}

impl Spec {
    pub fn parse(s: &str) -> Option<Spec> {
        let rest = s.strip_prefix("ollama://")?;
        let (name, tag) = match rest.rsplit_once(':') {
            Some((n, t)) if !t.is_empty() && !t.contains('/') => (n, t),
            Some(_) => return None,
            None => (rest, "latest"),
        };
        if name.is_empty() || name.split('/').any(str::is_empty) {
            return None;
        }
        Some(Spec {
            name: name.to_owned(),
            tag: tag.to_owned(),
        })
    }
}

/// The model's header from the registry. Not built yet: always an error.
pub fn open(spec: &Spec) -> Result<ModelInfo, Error> {
    Err(Error::NotBuilt {
        name: spec.name.clone(),
        tag: spec.tag.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_name_and_tag() {
        let spec = |name: &str, tag: &str| {
            Some(Spec {
                name: name.into(),
                tag: tag.into(),
            })
        };
        assert_eq!(Spec::parse("ollama://llama3.2:1b"), spec("llama3.2", "1b"));
        assert_eq!(Spec::parse("ollama://llama3.2"), spec("llama3.2", "latest"));
        assert_eq!(
            Spec::parse("ollama://user/model:q4_k_m"),
            spec("user/model", "q4_k_m")
        );
        for bad in ["llama3.2:1b", "hf://org/repo", "ollama://", "ollama://:1b"] {
            assert_eq!(Spec::parse(bad), None, "{bad}");
        }
        assert_eq!(Spec::parse("ollama://name:"), None);
        assert_eq!(Spec::parse("ollama://user//model"), None);
    }

    #[test]
    fn open_says_it_is_not_built() {
        let err = open(&Spec::parse("ollama://llama3.2:1b").unwrap()).unwrap_err();
        let text = err.to_string();
        assert!(
            text.starts_with("ollama://llama3.2:1b") && text.contains("not built yet"),
            "{text}"
        );
    }
}
