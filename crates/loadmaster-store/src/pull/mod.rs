//! Downloads of model files. [`fetch_blob`] is the engine both sources use: it writes one
//! content-addressed blob, resumes a partial file, retries a broken stream and checks the
//! size and the sha256 before the blob gets its final name. [`hf`] lays blobs out as the
//! Hugging Face hub cache does, [`ollama`] as Ollama's store does.

pub mod hf;
pub mod ollama;

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::remote;

/// Times a broken stream is picked up again before the download gives up. The partial
/// file stays, so the next run goes on from there.
const RETRIES: u32 = 4;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Remote(#[from] remote::Error),
    #[error(transparent)]
    Ollama(#[from] crate::remote_ollama::Error),
    #[error("{}: {reason}", path.display())]
    Io { path: PathBuf, reason: String },
    #[error(
        "{name}: the download stopped at {have} of {size} bytes ({reason}); run the same command again to resume"
    )]
    Interrupted {
        name: String,
        have: u64,
        size: u64,
        reason: String,
    },
    #[error(
        "{name}: sha256 is {got}, expected {want}; the partial file was deleted, run the command again"
    )]
    Hash {
        name: String,
        got: String,
        want: String,
    },
    /// `progress` said stop. The partial file stays, as for [`Error::Interrupted`].
    #[error("{name}: the download was cancelled at {have} of {size} bytes; it resumes from there")]
    Cancelled { name: String, have: u64, size: u64 },
    #[error("{name}: the server sent more than the {size} bytes the listing gives")]
    TooLong { name: String, size: u64 },
    #[error(
        "{name}: the listing gives neither a sha256 nor a git blob id, so there is no name to store it under"
    )]
    NoDigest { name: String },
}

/// How one file ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Downloaded,
    /// Part of the file was on disk from an earlier run.
    Resumed,
    AlreadyOnDisk,
}

/// A response body, and whether it starts at the offset asked for (`false`: at byte 0).
pub struct Body {
    pub reader: Box<dyn Read>,
    pub partial: bool,
}

/// One blob to download.
pub struct Blob<'a> {
    /// For messages: the file's name in its repo.
    pub name: &'a str,
    /// The final path. The partial download is `<dest>.incomplete`, the name
    /// `huggingface_hub` uses, so either tool resumes the other's download.
    pub dest: &'a Path,
    pub size: u64,
    /// Checked when given; a file with none is checked by size alone.
    pub sha256: Option<&'a str>,
}

/// The partial-download path of a blob.
pub fn incomplete(dest: &Path) -> PathBuf {
    let mut name = dest.file_name().unwrap_or_default().to_os_string();
    name.push(".incomplete");
    dest.with_file_name(name)
}

/// The bytes of the blob at `dest` that a download still has to write.
pub fn missing(dest: &Path, size: u64) -> u64 {
    let len = |p: &Path| p.metadata().map_or(0, |m| m.len());
    if len(dest) == size {
        return 0;
    }
    size.saturating_sub(len(&incomplete(dest)))
}

/// Download `blob`, calling `open(offset)` for its bytes from `offset` on and
/// `progress(bytes_on_disk)` as they arrive, and while the bytes of an earlier run are read
/// back; it can stop the download. A blob already at `dest` with the right size
/// is left alone: both stores name a blob by its content hash.
pub fn fetch_blob(
    blob: &Blob,
    open: &mut dyn FnMut(u64) -> Result<Body, Error>,
    progress: &mut dyn FnMut(u64) -> ControlFlow<()>,
) -> Result<Status, Error> {
    let Blob {
        name,
        dest,
        size,
        sha256,
    } = *blob;
    if dest.metadata().is_ok_and(|m| m.len() == size) {
        let _ = progress(size);
        return Ok(Status::AlreadyOnDisk);
    }
    let part = incomplete(dest);
    let io = |path: &Path| {
        let path = path.to_owned();
        move |e: std::io::Error| Error::Io {
            path,
            reason: e.to_string(),
        }
    };
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir).map_err(io(dir))?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&part)
        .map_err(io(&part))?;
    let mut have = file.metadata().map_err(io(&part))?.len();
    if have > size {
        file.set_len(0).map_err(io(&part))?;
        have = 0;
    }
    let status = if have > 0 {
        Status::Resumed
    } else {
        Status::Downloaded
    };
    // The hash covers the whole file, so the bytes from the earlier run are read back once.
    let mut hasher = Sha256::new();
    let cancelled = |have| Error::Cancelled {
        name: name.to_owned(),
        have,
        size,
    };
    if hash_into(&mut file, &mut hasher, &mut || progress(have))
        .map_err(io(&part))?
        .is_break()
    {
        return Err(cancelled(have));
    }

    let mut tries = 0;
    let mut buf = vec![0u8; 1 << 16];
    while have < size {
        let broken = match open(have) {
            Ok(body) => {
                if have > 0 && !body.partial {
                    // The server ignored the range: start over.
                    file.set_len(0).map_err(io(&part))?;
                    hasher = Sha256::new();
                    have = 0;
                }
                file.seek(SeekFrom::Start(have)).map_err(io(&part))?;
                let mut reader = body.reader;
                loop {
                    match reader.read(&mut buf) {
                        Ok(0) => break "the connection closed early".to_owned(),
                        Ok(n) => {
                            if have + n as u64 > size {
                                return Err(Error::TooLong {
                                    name: name.to_owned(),
                                    size,
                                });
                            }
                            file.write_all(&buf[..n]).map_err(io(&part))?;
                            hasher.update(&buf[..n]);
                            have += n as u64;
                            let go_on = progress(have);
                            if have == size {
                                break String::new();
                            }
                            if go_on.is_break() {
                                return Err(cancelled(have));
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(e) => break e.to_string(),
                    }
                }
            }
            // A refused connection can pass; a 401 or a 404 will not.
            Err(Error::Remote(remote::Error::Http { reason, .. }))
            | Err(Error::Ollama(crate::remote_ollama::Error::Http { reason, .. })) => reason,
            Err(e) => return Err(e),
        };
        if have < size {
            tries += 1;
            if tries > RETRIES {
                return Err(Error::Interrupted {
                    name: name.to_owned(),
                    have,
                    size,
                    reason: broken,
                });
            }
            tracing::debug!(name, have, size, "stream broke ({broken}); resuming");
            std::thread::sleep(std::time::Duration::from_millis(200 * u64::from(tries)));
            if progress(have).is_break() {
                return Err(cancelled(have));
            }
        }
    }
    file.flush().map_err(io(&part))?;
    drop(file);
    if let Some(want) = sha256 {
        let got = hex(&hasher.finalize());
        if !got.eq_ignore_ascii_case(want) {
            let _ = std::fs::remove_file(&part);
            return Err(Error::Hash {
                name: name.to_owned(),
                got,
                want: want.to_owned(),
            });
        }
    }
    std::fs::rename(&part, dest).map_err(io(dest))?;
    Ok(status)
}

/// Hash the whole file, and ask `go_on` before each part of it.
fn hash_into(
    file: &mut File,
    hasher: &mut Sha256,
    go_on: &mut dyn FnMut() -> ControlFlow<()>,
) -> std::io::Result<ControlFlow<()>> {
    file.seek(SeekFrom::Start(0))?;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        if go_on().is_break() {
            return Ok(ControlFlow::Break(()));
        }
        match file.read(&mut buf)? {
            0 => return Ok(ControlFlow::Continue(())),
            n => hasher.update(&buf[..n]),
        }
    }
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha(data: &[u8]) -> String {
        hex(&Sha256::digest(data))
    }

    /// A source that serves `data` and cuts each response after `cut` bytes.
    fn source(
        data: &[u8],
        cut: usize,
        ranges: bool,
        asked: &mut Vec<u64>,
    ) -> impl FnMut(u64) -> Result<Body, Error> {
        move |from| {
            asked.push(from);
            let start = if ranges { from as usize } else { 0 };
            let end = (start + cut).min(data.len());
            Ok(Body {
                reader: Box::new(std::io::Cursor::new(data[start..end].to_vec())),
                partial: ranges && from > 0,
            })
        }
    }

    #[test]
    fn a_broken_stream_is_resumed_and_the_hash_checked() {
        let dir = tempfile::tempdir().unwrap();
        let data: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        let want = sha(&data);
        let dest = dir.path().join("blobs").join(&want);
        let blob = Blob {
            name: "m.gguf",
            dest: &dest,
            size: data.len() as u64,
            sha256: Some(&want),
        };
        let mut asked = Vec::new();
        let mut seen = Vec::new();
        let status = fetch_blob(
            &blob,
            &mut source(&data, 4000, true, &mut asked),
            &mut |n| {
                seen.push(n);
                ControlFlow::Continue(())
            },
        )
        .unwrap();
        assert_eq!(status, Status::Downloaded);
        assert_eq!(asked, [0, 4000, 8000]);
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert!(!incomplete(&dest).exists());
        assert_eq!(seen.last(), Some(&10_000));

        // Already there: nothing is asked for.
        let mut asked = Vec::new();
        let status = fetch_blob(
            &blob,
            &mut source(&data, 4000, true, &mut asked),
            &mut |_| ControlFlow::Continue(()),
        )
        .unwrap();
        assert_eq!(status, Status::AlreadyOnDisk);
        assert!(asked.is_empty());
    }

    #[test]
    fn a_partial_file_from_an_earlier_run_is_continued() {
        let dir = tempfile::tempdir().unwrap();
        let data: Vec<u8> = (0..10_000u32).map(|i| (i % 241) as u8).collect();
        let want = sha(&data);
        let dest = dir.path().join(&want);
        std::fs::write(incomplete(&dest), &data[..2500]).unwrap();
        let blob = Blob {
            name: "m.gguf",
            dest: &dest,
            size: data.len() as u64,
            sha256: Some(&want),
        };
        let mut asked = Vec::new();
        let status = fetch_blob(
            &blob,
            &mut source(&data, usize::MAX >> 1, true, &mut asked),
            &mut |_| ControlFlow::Continue(()),
        )
        .unwrap();
        assert_eq!(status, Status::Resumed);
        assert_eq!(asked, [2500]);
        assert_eq!(std::fs::read(&dest).unwrap(), data);

        // A server that ignores `Range` sends the file from byte 0: the partial is dropped.
        let dest = dir.path().join("again");
        std::fs::write(incomplete(&dest), &data[..2500]).unwrap();
        let blob = Blob {
            dest: &dest,
            ..blob
        };
        let mut asked = Vec::new();
        fetch_blob(
            &blob,
            &mut source(&data, usize::MAX >> 1, false, &mut asked),
            &mut |_| ControlFlow::Continue(()),
        )
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
    }

    #[test]
    fn a_wrong_hash_deletes_the_partial_and_a_dead_source_keeps_it() {
        let dir = tempfile::tempdir().unwrap();
        let data = vec![7u8; 5000];
        let dest = dir.path().join("blob");
        let wrong = sha(b"something else");
        let blob = Blob {
            name: "m.gguf",
            dest: &dest,
            size: 5000,
            sha256: Some(&wrong),
        };
        let mut asked = Vec::new();
        let err = fetch_blob(
            &blob,
            &mut source(&data, 5000, true, &mut asked),
            &mut |_| ControlFlow::Continue(()),
        )
        .unwrap_err();
        assert!(matches!(err, Error::Hash { .. }), "{err}");
        assert!(!dest.exists() && !incomplete(&dest).exists());

        // A source that never gets further than 1000 bytes: the partial stays for next time.
        let mut first = true;
        let err = fetch_blob(
            &blob,
            &mut |_| {
                let n = if std::mem::take(&mut first) { 1000 } else { 0 };
                Ok(Body {
                    reader: Box::new(std::io::Cursor::new(vec![7u8; n])),
                    partial: true,
                })
            },
            &mut |_| ControlFlow::Continue(()),
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::Interrupted { have: 1000, .. }),
            "{err}"
        );
        assert!(err.to_string().contains("run the same command again"));
        assert_eq!(incomplete(&dest).metadata().unwrap().len(), 1000);
    }

    #[test]
    fn a_cancelled_download_keeps_its_part_and_resumes() {
        let dir = tempfile::tempdir().unwrap();
        let data: Vec<u8> = (0..300_000u32).map(|i| (i % 239) as u8).collect();
        let want = sha(&data);
        let dest = dir.path().join(&want);
        let blob = Blob {
            name: "m.gguf",
            dest: &dest,
            size: data.len() as u64,
            sha256: Some(&want),
        };
        let mut asked = Vec::new();
        let err = fetch_blob(
            &blob,
            &mut source(&data, usize::MAX >> 1, true, &mut asked),
            &mut |n| {
                if n > 100_000 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            },
        )
        .unwrap_err();
        let Error::Cancelled { have, .. } = err else {
            panic!("{err}");
        };
        assert!(have > 100_000 && have < 300_000);
        assert_eq!(incomplete(&dest).metadata().unwrap().len(), have);
        let mut asked = Vec::new();
        let status = fetch_blob(
            &blob,
            &mut source(&data, usize::MAX >> 1, true, &mut asked),
            &mut |_| ControlFlow::Continue(()),
        )
        .unwrap();
        assert_eq!((status, asked), (Status::Resumed, vec![have]));
        assert_eq!(std::fs::read(&dest).unwrap(), data);
    }
}
