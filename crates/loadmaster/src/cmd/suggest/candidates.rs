//! Which repos `suggest` reads: the Hub's listings for the wanted type, page by page, by
//! known publishers, and one repo for each base model.

use std::collections::{HashSet, VecDeque};
use std::time::Duration;

use loadmaster_store::remote::{Error as HubError, Hub, HubModel, Page, Search};

use super::Skipped;
use crate::{SuggestArgs, SuggestKind, SuggestSort};

/// Known publishers, the only hand-kept data in `suggest` (it changes rarely; add an
/// organisation with a one-line PR). Quantizers that publish GGUFs of many models:
const QUANTIZERS: [&str; 4] = ["ggml-org", "unsloth", "bartowski", "lmstudio-community"];
/// Organisations that publish their own models (and often their own GGUF or AWQ builds).
const MAKERS: [&str; 36] = [
    "Qwen",
    "google",
    "meta-llama",
    "mistralai",
    "microsoft",
    "nvidia",
    "deepseek-ai",
    "openai",
    "LiquidAI",
    "openbmb",
    "ibm-granite",
    "JetBrains",
    "allenai",
    "HuggingFaceTB",
    "zai-org",
    "THUDM",
    "moonshotai",
    "MiniMaxAI",
    "tencent",
    "baidu",
    "XiaomiMiMo",
    "CohereLabs",
    "ByteDance-Seed",
    "inclusionAI",
    "stepfun-ai",
    "internlm",
    "OpenGVLab",
    "apple",
    "nomic-ai",
    "BAAI",
    "sentence-transformers",
    "intfloat",
    "mixedbread-ai",
    "Snowflake",
    "jinaai",
    "Alibaba-NLP",
];

/// Types of the Hub that no runtime here can plan. A listing says it, so their files are not
/// read (a text-to-speech file can have 40 MB of voices in its header).
const OTHER_TYPES: [&str; 11] = [
    "text-to-speech",
    "text-to-audio",
    "audio-to-audio",
    "text-to-image",
    "image-to-image",
    "image-text-to-image",
    "text-to-video",
    "image-to-video",
    "image-text-to-video",
    "video-to-video",
    "image-to-3d",
];

/// Repos on one page of a listing. Of the popular ones about one in six is by a known
/// publisher (measured 2026-12-24).
const PAGE: u32 = 300;
/// A listing gives one more page for each of these candidates.
const PER_PAGE: usize = 40;

/// A known publisher: a quantizer or a model maker from the lists above. (Being the base
/// model's own organisation is not enough: fine-tuners publish GGUFs of their own
/// fine-tunes.)
pub(crate) fn publisher_is_known(repo: &str) -> bool {
    let by = repo.split('/').next().unwrap_or(repo);
    QUANTIZERS.contains(&by) || MAKERS.iter().any(|o| o.eq_ignore_ascii_case(by))
}

fn is_other_type(pipeline: &str) -> bool {
    OTHER_TYPES.contains(&pipeline)
}

/// One listing of the Hub, as far as it is read.
#[derive(Default)]
struct Listing {
    models: VecDeque<HubModel>,
    next: Option<String>,
    pages: usize,
}

impl Listing {
    fn add(&mut self, page: Page) {
        self.models.extend(page.models);
        self.next = page.next;
        self.pages += 1;
    }
}

/// The listings for one type of model, read in turns.
struct Group(VecDeque<Listing>);

impl Group {
    /// The next repo of these listings, with at most `pages` of each.
    fn next(&mut self, hub: &Hub, pages: usize) -> Result<Option<HubModel>, HubError> {
        for _ in 0..self.0.len() {
            let Some(mut l) = self.0.pop_front() else {
                break;
            };
            while l.models.is_empty()
                && l.pages < pages
                && let Some(url) = l.next.take()
            {
                match hub.search_page(&url) {
                    Ok(page) => l.add(page),
                    // The cache ends here.
                    Err(HubError::Offline(_)) => {}
                    Err(e) => return Err(e),
                }
            }
            let m = l.models.pop_front();
            self.0.push_back(l);
            if m.is_some() {
                return Ok(m);
            }
        }
        Ok(None)
    }

    fn has_more(&self) -> bool {
        self.0
            .iter()
            .any(|l| !l.models.is_empty() || l.next.is_some())
    }
}

/// The repos to read, in the Hub's order.
pub(super) struct Candidates {
    pub(super) repos: Vec<HubModel>,
    /// Entries of the listings that were looked at.
    pub(super) searched: usize,
    /// The Hub has others.
    pub(super) more: bool,
    /// How long ago the Hub gave the oldest listing.
    pub(super) age: Duration,
}

/// The repos that are kept until now.
#[derive(Default)]
struct Selection {
    kept: Vec<HubModel>,
    seen: HashSet<String>,
}

impl Selection {
    /// Whether `m` is one more to read. Gated ones need a token, only known publishers unless
    /// `anyone`, and one repo per base model (a later repo by a known publisher replaces an
    /// earlier one that is not). Each skip is counted in `skipped`.
    fn take(&mut self, m: HubModel, anyone: bool, token: bool, skipped: &mut Skipped) -> bool {
        let key = |m: &HubModel| m.base.clone().unwrap_or_else(|| m.id.clone());
        let known = publisher_is_known(&m.id);
        // Two listings can have the same repo.
        if !self.seen.insert(m.id.clone()) {
            return false;
        }
        if m.gated && !token {
            skipped.gated += 1;
        } else if !anyone && !known {
            skipped.other_publishers += 1;
        } else if m.pipeline.as_deref().is_some_and(is_other_type) {
            skipped.wrong_kind += 1;
        } else if let Some(k) = self.kept.iter_mut().find(|k| key(k) == key(&m)) {
            skipped.duplicates += 1;
            if known && !publisher_is_known(&k.id) {
                *k = m;
            }
        } else {
            self.kept.push(m);
            return true;
        }
        false
    }
}

/// The tag of a listing for each type. `chat` adds none for GGUF (many GGUF repos state none;
/// the header decides), `text-generation` for safetensors.
fn pipelines(kind: SuggestKind, gguf: bool) -> Vec<Vec<Option<&'static str>>> {
    let chat = vec![if gguf { None } else { Some("text-generation") }];
    let vision = vec![Some("image-text-to-text")];
    // Speech-input chat models, omni models (Gemma 4, MiniCPM-o) and ASR ports; the projector
    // header decides.
    let audio = vec![
        Some("audio-text-to-text"),
        Some("any-to-any"),
        Some("automatic-speech-recognition"),
    ];
    let embed = vec![Some("feature-extraction"), Some("sentence-similarity")];
    match kind {
        SuggestKind::All if gguf => vec![chat, vision, audio, embed],
        SuggestKind::All => vec![chat, vision, embed],
        SuggestKind::Chat => vec![chat],
        SuggestKind::Vision => vec![vision],
        SuggestKind::Audio => vec![audio],
        SuggestKind::Embed => vec![embed],
    }
}

/// Search the Hub for the repos to read: `--candidates` of them. For all types, every second
/// one is from the listing of all models, and the others are from each type in turn.
pub(super) fn find(
    hub: &Hub,
    a: &SuggestArgs,
    kind: SuggestKind,
    gguf: bool,
    skipped: &mut Skipped,
) -> Result<Candidates, HubError> {
    let format = if gguf { "gguf" } else { "safetensors" };
    let sort = match a.sort {
        SuggestSort::Trending => "trendingScore",
        SuggestSort::Downloads => "downloads",
        SuggestSort::New => "createdAt",
    };
    let of = pipelines(kind, gguf);
    // The first page of each listing, at the same time.
    let first = |pipeline: Option<&str>| {
        hub.search(&Search {
            filters: std::iter::once(format)
                .chain(pipeline)
                .map(str::to_owned)
                .collect(),
            text: a.query.clone(),
            sort,
            limit: PAGE,
        })
    };
    let pages: Vec<Vec<Result<Page, HubError>>> = std::thread::scope(|s| {
        let running: Vec<Vec<_>> = of
            .iter()
            .map(|g| g.iter().map(|&p| s.spawn(move || first(p))).collect())
            .collect();
        let end = |r: std::thread::ScopedJoinHandle<_>| r.join().expect("no panic in a search");
        running
            .into_iter()
            .map(|g| g.into_iter().map(end).collect())
            .collect()
    });
    let mut age = Duration::ZERO;
    let mut not_cached = None;
    let mut groups = Vec::new();
    for group in pages {
        let mut listings = VecDeque::new();
        for page in group {
            match page {
                Ok(page) => {
                    age = age.max(page.age);
                    let mut l = Listing::default();
                    l.add(page);
                    listings.push_back(l);
                }
                // The cache can have the listings of some types only.
                Err(e @ HubError::Offline(_)) => not_cached = Some(e),
                Err(e) => return Err(e),
            }
        }
        if !listings.is_empty() {
            groups.push(Group(listings));
        }
    }
    if let Some(e) = not_cached.filter(|_| groups.is_empty()) {
        return Err(e);
    }

    let limit = a.candidates as usize;
    let turns: Vec<usize> = match groups.len() {
        0 | 1 => vec![0],
        n => (1..n).flat_map(|i| [0, i]).collect(),
    };
    let mut selection = Selection::default();
    let mut ended = vec![false; groups.len()];
    let pages = limit.div_ceil(PER_PAGE);
    'full: loop {
        for &g in &turns {
            if selection.kept.len() >= limit || ended.iter().all(|&e| e) {
                break 'full;
            }
            while !ended[g] {
                match groups[g].next(hub, pages)? {
                    Some(m) => {
                        if selection.take(m, a.any_publisher, hub.has_token(), skipped) {
                            break;
                        }
                    }
                    None => ended[g] = true,
                }
            }
        }
    }
    Ok(Candidates {
        repos: selection.kept,
        searched: selection.seen.len(),
        more: groups.iter().any(Group::has_more),
        age,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hub_model(id: &str, base: Option<&str>) -> HubModel {
        let mut m = HubModel::from_json(&serde_json::json!({ "id": id })).unwrap();
        m.base = base.map(str::to_owned);
        m
    }

    #[test]
    fn select_keeps_known_publishers_once_per_base_model() {
        let select = |anyone| {
            let (mut s, mut skipped) = (Selection::default(), Skipped::default());
            for (id, base) in [
                ("someone/Qwen3-8B-GGUF", Some("Qwen/Qwen3-8B")),
                ("bartowski/Qwen3-8B-GGUF", Some("Qwen/Qwen3-8B")),
                ("unsloth/Qwen3-8B-GGUF", Some("Qwen/Qwen3-8B")),
                (
                    "google/gemma-3-4b-it-qat-q4_0-gguf",
                    Some("google/gemma-3-4b-it"),
                ),
                ("x/standalone-GGUF", None),
                ("bartowski/Qwen3-8B-GGUF", Some("Qwen/Qwen3-8B")),
            ] {
                s.take(hub_model(id, base), anyone, false, &mut skipped);
            }
            let ids: Vec<String> = s.kept.into_iter().map(|m| m.id).collect();
            (ids, s.seen.len(), skipped)
        };
        let (ids, seen, skipped) = select(false);
        assert_eq!(
            ids,
            [
                "bartowski/Qwen3-8B-GGUF",
                "google/gemma-3-4b-it-qat-q4_0-gguf"
            ],
            "a model maker counts as a known publisher; an unknown original upload does not"
        );
        assert_eq!(
            (seen, skipped.other_publishers, skipped.duplicates),
            (5, 2, 1)
        );

        // --any-publisher: the first per base, replaced by a known quantizer's.
        let (ids, _, skipped) = select(true);
        assert_eq!(
            ids,
            [
                "bartowski/Qwen3-8B-GGUF",
                "google/gemma-3-4b-it-qat-q4_0-gguf",
                "x/standalone-GGUF"
            ]
        );
        assert_eq!(skipped.duplicates, 2);

        // The listing says that nothing here runs it.
        let (mut s, mut skipped) = (Selection::default(), Skipped::default());
        let mut voices = hub_model("ggml-org/Kokoro-82M-GGUF", None);
        voices.pipeline = Some("text-to-speech".into());
        assert!(!s.take(voices, false, false, &mut skipped));
        assert_eq!(skipped.wrong_kind, 1);
    }
}
