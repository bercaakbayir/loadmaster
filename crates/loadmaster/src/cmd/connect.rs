//! `connect`: what a project needs to use the models that loadmaster serves (ADR 0039).
//!
//! It reads the running server, else `models.lock`. It changes nothing: it makes no access
//! key and opens no port.

use std::fmt::Write;
use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use anyhow::Context;
use loadmaster_lock::{DEFAULT_LISTEN, FILE_NAME};
use loadmaster_state::clients::{KEY_PREFIX, label};
use serde_json::{Value, json};

use super::console::text::{curl, url};
use super::history::table;
use super::local;
use super::lock::Stores;
use crate::ui::Style;

/// The label in the examples when no project is named: the reader sees what to change.
const PLACEHOLDER: &str = "my-project";
/// A server on this machine answers at once, or it is not there.
const ANSWERS_IN: Duration = Duration::from_secs(2);

/// Show how a project connects to the models that loadmaster serves.
///
/// It prints the base URL, the model names, and ready lines for environment variables, curl
/// and Python. They carry the name of the project, so `loadmaster history --by project` can
/// show which project uses which model.
#[derive(clap::Args)]
pub struct Args {
    /// The name of your project, for the examples.
    #[arg(long, value_name = "NAME")]
    project: Option<String>,
    /// Print the details as JSON.
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    lock: crate::LockArgs,
}

struct Model {
    name: String,
    /// `chat`, `embed`, ... as `scan` says; `None` when the model file is not found.
    kind: Option<&'static str>,
    /// `None` without a server.
    state: Option<String>,
    aliases: Vec<String>,
}

struct Connection {
    /// `http://host:port`, without `/v1`.
    server: String,
    running: bool,
    /// The address in the lockfile is open to other computers.
    open: bool,
    /// The command that starts the server.
    start: String,
    project: String,
    named: bool,
    models: Vec<Model>,
}

/// The models of the server at `server`, or `None` when no loadmaster answers there.
pub(crate) fn ask(server: &str) -> Option<Vec<Value>> {
    let rt = super::serve::runtime().ok()?;
    rt.block_on(async {
        let client = reqwest::Client::builder()
            .timeout(ANSWERS_IN)
            .build()
            .ok()?;
        let answer = client.get(format!("{server}/loadmaster/status")).send();
        match answer.await.ok()?.json::<Value>().await.ok()? {
            Value::Array(models) => Some(models),
            _ => None,
        }
    })
}

impl Connection {
    fn base_url(&self) -> String {
        format!("{}/v1", self.server)
    }

    fn key(&self) -> String {
        format!("{KEY_PREFIX}{}", self.project)
    }

    /// The model of the examples: the first that can chat, else the first.
    fn example(&self) -> Option<(&Model, bool)> {
        let embeds = |m: &Model| m.kind == Some("embed");
        let chat = self.models.iter().find(|m| !embeds(m));
        let m = chat.or(self.models.first())?;
        Some((m, embeds(m)))
    }

    fn curl(&self) -> Option<String> {
        let (m, embedding) = self.example()?;
        let header = format!("Authorization: Bearer {}", self.key());
        Some(curl(&self.server, &m.name, embedding, &header))
    }

    fn python(&self) -> Option<String> {
        let (m, embedding) = self.example()?;
        // A JSON string is a Python string too.
        let name = Value::from(m.name.as_str());
        let request = if embedding {
            format!(
                "answer = client.embeddings.create(model={name}, input=\"Hello\")\nprint(len(answer.data[0].embedding))"
            )
        } else {
            format!(
                "answer = client.chat.completions.create(\n    model={name},\n    messages=[{{\"role\": \"user\", \"content\": \"Hello\"}}],\n)\nprint(answer.choices[0].message.content)"
            )
        };
        Some(format!(
            "from openai import OpenAI\n\nclient = OpenAI(base_url=\"{}\", api_key=\"{}\")\n{request}",
            self.base_url(),
            self.key()
        ))
    }

    fn env(&self) -> [(&'static str, String); 2] {
        [
            ("OPENAI_BASE_URL", self.base_url()),
            ("OPENAI_API_KEY", self.key()),
        ]
    }

    fn json(&self) -> Value {
        let models: Vec<Value> = self
            .models
            .iter()
            .map(|m| {
                json!({
                    "name": m.name,
                    "kind": m.kind,
                    "state": m.state,
                    "aliases": m.aliases,
                })
            })
            .collect();
        json!({
            "connect": 1,
            "base_url": self.base_url(),
            "running": self.running,
            "start": (!self.running).then_some(&self.start),
            "project": self.project,
            "api_key": self.key(),
            "models": models,
            "env": self.env().into_iter().map(|(k, v)| (k.to_owned(), v.into())).collect::<serde_json::Map<_, Value>>(),
            "curl": self.curl(),
            "python": self.python(),
        })
    }

    fn text(&self, style: Style) -> String {
        let mut o = String::new();
        let _ = writeln!(o, "{}  {}", style.bold("base URL"), self.base_url());
        if !self.running {
            let _ = writeln!(
                o,
                "{} the server is not running; start it with `{}`",
                style.yellow("note:"),
                self.start
            );
        }
        o.push('\n');
        let aliases = self.models.iter().any(|m| !m.aliases.is_empty());
        let rows: Vec<Vec<String>> = self
            .models
            .iter()
            .map(|m| {
                let mut row = vec![
                    m.name.clone(),
                    m.kind.unwrap_or("unknown").into(),
                    m.state.clone().unwrap_or("not running".into()),
                ];
                if aliases {
                    row.push(m.aliases.join(", "));
                }
                row
            })
            .collect();
        let head = ["MODEL", "KIND", "STATE", "ALSO CALLED"];
        table(&mut o, style, &head[..3 + usize::from(aliases)], &rows);
        let mut part = |title: &str, body: String| {
            // Not indented: pasted Python would not run.
            let _ = writeln!(o, "\n{}\n\n{}", style.bold(title), body.trim_end());
        };
        let env = self.env().map(|(k, v)| format!("export {k}={v}\n"));
        part("Environment variables", env.concat());
        if let Some(curl) = self.curl() {
            part("curl", curl);
        }
        if let Some(python) = self.python() {
            part("Python (pip install openai)", python);
        }
        o.push('\n');
        if !self.named {
            let _ = writeln!(
                o,
                "`{PLACEHOLDER}` is a placeholder: `loadmaster connect --project NAME` puts your project in"
            );
        }
        let _ = writeln!(
            o,
            "the key is no password. It names the project, so `loadmaster history --by project` can count its requests"
        );
        if self.open {
            let _ = writeln!(
                o,
                "from another computer, use this computer's address in place of the one above"
            );
        }
        // No spaces at the end of a line.
        o.lines().map(|l| format!("{}\n", l.trim_end())).collect()
    }
}

fn find(project: Option<&str>, lock_path: &Path) -> anyhow::Result<Connection> {
    let label = match project {
        Some(p) => {
            label(p).with_context(|| format!("--project `{p}`: it has no letter and no digit"))?
        }
        None => PLACEHOLDER.to_owned(),
    };
    let lock = local::lockfile(lock_path)?;
    let listen = lock
        .as_ref()
        .map_or(DEFAULT_LISTEN, |l| l.proxy.listen.as_str());
    let server = url(listen);
    let live = ask(&server);
    let mut stores = Stores::default();
    let mut entry = |name: &str| {
        let m = lock.iter().flat_map(|l| &l.models).find(|m| m.name == name);
        let kind = m.and_then(|m| Some(stores.resolve(&m.source).ok()?.kind_label()));
        (kind, m.map(|m| m.aliases.clone()).unwrap_or_default())
    };
    let mut model = |name: &str, state: Option<String>| {
        let (kind, aliases) = entry(name);
        Model {
            name: name.to_owned(),
            kind,
            state,
            aliases,
        }
    };
    let models = match (&live, &lock) {
        (Some(models), _) => models
            .iter()
            .filter_map(|m| {
                let state = m["state"].as_str().map(str::to_owned);
                Some(model(m["name"].as_str()?, state))
            })
            .collect(),
        (None, Some(lock)) => lock.models.iter().map(|m| model(&m.name, None)).collect(),
        (None, None) => anyhow::bail!(
            "no server answers at {server} and there is no {}; `loadmaster init` writes one, `loadmaster up` serves its models",
            lock_path.display()
        ),
    };
    let mut start = "loadmaster up".to_owned();
    if lock_path != Path::new(FILE_NAME) {
        let file = lock_path.display().to_string();
        let _ = write!(
            start,
            " --lock {}",
            loadmaster_plan::emit::shell_join(&[file])
        );
    }
    Ok(Connection {
        server,
        running: live.is_some(),
        open: listen.starts_with("0.0.0.0:") || listen.starts_with("[::]:"),
        start,
        project: label,
        named: project.is_some(),
        models,
    })
}

pub fn run(a: Args) -> anyhow::Result<ExitCode> {
    let c = find(a.project.as_deref(), &a.lock.lock)?;
    if a.json {
        println!("{}", serde_json::to_string_pretty(&c.json())?);
    } else {
        crate::ui::print(&c.text(crate::ui::style()));
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn connection() -> Connection {
        let model = |name: &str, kind| Model {
            name: name.into(),
            kind: Some(kind),
            state: Some("ready".into()),
            aliases: Vec::new(),
        };
        Connection {
            server: "http://127.0.0.1:8080".into(),
            running: true,
            open: false,
            start: "loadmaster up".into(),
            project: "shop".into(),
            named: true,
            models: vec![model("bge", "embed"), model("llama3.2:1b", "chat")],
        }
    }

    #[test]
    fn the_text_has_all_that_a_project_needs() {
        insta::assert_snapshot!(connection().text(Style::PLAIN), @r#"
        base URL  http://127.0.0.1:8080/v1

        MODEL         KIND  STATE
        bge          embed  ready
        llama3.2:1b   chat  ready

        Environment variables

        export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
        export OPENAI_API_KEY=lm-shop

        curl

        curl http://127.0.0.1:8080/v1/chat/completions -H 'Authorization: Bearer lm-shop' -H 'Content-Type: application/json' -d '{"model":"llama3.2:1b","messages":[{"role":"user","content":"Hello"}]}'

        Python (pip install openai)

        from openai import OpenAI

        client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="lm-shop")
        answer = client.chat.completions.create(
            model="llama3.2:1b",
            messages=[{"role": "user", "content": "Hello"}],
        )
        print(answer.choices[0].message.content)

        the key is no password. It names the project, so `loadmaster history --by project` can count its requests
        "#);
    }

    #[test]
    fn an_embedding_model_gets_an_embedding_example() {
        let mut c = connection();
        c.models.pop();
        assert!(c.curl().unwrap().contains("/v1/embeddings"));
        assert!(c.python().unwrap().contains("client.embeddings.create"));
    }
}
