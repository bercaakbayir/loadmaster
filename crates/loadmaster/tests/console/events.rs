//! `/loadmaster/events` (ADR 0034): the events that `up` prints, for a client that follows.

use super::*;

fn parse(text: &str) -> Vec<serde_json::Value> {
    text.lines()
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn a_client_follows_the_events_until_the_server_ends() {
    let env = Env::new();
    let mut up = env.up(&[], env.log().into());
    let url = format!("{}/loadmaster/events", env.base);
    let follower = {
        let url = format!("{url}?follow=true");
        std::thread::spawn(move || client().get(url).send().unwrap().text().unwrap())
    };
    env.ask("alpha", 5, PROMPT).bytes().unwrap();
    assert_eq!(env.ask("nope", 1, PROMPT).status(), 404);
    // Without `follow` the answer ends at once, and `after` leaves out what is known.
    let now = parse(&client().get(&url).send().unwrap().text().unwrap());
    let last = now.last().unwrap()["seq"].as_u64().unwrap();
    let rest = client().get(format!("{url}?after={last}")).send().unwrap();
    assert!(parse(&rest.text().unwrap()).len() < now.len());

    // The follower does not hold the stop up, and gets the last events too.
    let start = Instant::now();
    env.down();
    up.ends_well();
    assert!(start.elapsed() < Duration::from_secs(3));
    let text = follower.join().unwrap();
    let all = parse(&text);
    let names: Vec<&str> = all.iter().filter_map(|e| e["event"].as_str()).collect();
    let mut it = names.iter();
    for want in [
        "loading",
        "waiting",
        "ready",
        "finished",
        "unknown_model",
        "stopping",
        "unloading",
    ] {
        assert!(it.any(|n| *n == want), "no {want} in order in {names:?}");
    }
    let seqs: Vec<u64> = all.iter().map(|e| e["seq"].as_u64().unwrap()).collect();
    assert!(seqs.iter().copied().eq(1..=seqs.len() as u64), "{seqs:?}");
    // Never a word of a prompt or an answer.
    assert!(!text.contains("zebracorn") && !text.contains("tok tok"));
}
