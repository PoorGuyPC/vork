//! Metal takes binary archives as files. None may outlive the hand-over: not in an open
//! session, which can be killed at any time, nor after an exit that skips GPU drops.
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

/// Archive files in `folder` or below: a supervised worker may have a folder of its own.
fn archive_files(folder: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    // Folders and files come and go while a session runs.
    for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            found.extend(archive_files(&path));
        } else if entry.file_name().to_string_lossy().starts_with("wgpu-metal-archive-") {
            found.push(path);
        }
    }
    found
}

#[test]
#[ignore = "requires a Metal GPU with binary archives and pinned Slang"]
fn no_metal_archive_file_outlives_its_hand_over() {
    use std::{fs, io::{BufRead, BufReader, Write}, process::{Command, Stdio}, time::{Duration, Instant}};
    let root = std::env::temp_dir().join(format!("vork-archive-exit-{}", std::process::id()));
    let temporary = root.join("temporary");
    fs::create_dir_all(&temporary).unwrap();
    let scene = root.join("scene.json");
    fs::write(&scene, r#"{"version":2,"render":{"resolution":[8,8]},"nodes":[{"type":"camera"}]}"#).unwrap();
    // A successful setup persists an archive. The render must then stage its
    // input even if background compilation prevents a new serialization.
    let setup = Command::new(env!("CARGO_BIN_EXE_vork"))
        .arg("setup")
        .env("WGPU_BACKEND", "metal")
        .env("VORK_CACHE_DIR", root.join("cache"))
        .env("TMPDIR", &temporary)
        .output().unwrap();
    assert!(setup.status.success(), "{}", String::from_utf8_lossy(&setup.stderr));
    assert!(String::from_utf8_lossy(&setup.stdout).contains("Pipeline cache: empty"),
        "a fresh Metal binary archive is required: {}", String::from_utf8_lossy(&setup.stdout));
    let render = || Command::new(env!("CARGO_BIN_EXE_vork"))
        .arg("render").arg(&scene).arg("--out").arg(root.join("frame.png"))
        .args(["--profile", "std/draft", "--set", "samples=1", "--set", "denoise=false"])
        .env("WGPU_BACKEND", "metal")
        .env("VORK_CACHE_DIR", root.join("cache"))
        .env("TMPDIR", &temporary)
        .output().unwrap();
    let output = render();
    let leftovers = archive_files(&temporary);
    let delivered = root.join("frame.png").is_file();

    let mut session = Command::new(env!("CARGO_BIN_EXE_vork"))
        .arg("session")
        .env("WGPU_BACKEND", "metal")
        .env("VORK_CACHE_DIR", root.join("cache"))
        .env("TMPDIR", &temporary)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null())
        .spawn().unwrap();
    let mut requests = session.stdin.take().unwrap();
    let mut replies = BufReader::new(session.stdout.take().unwrap()).lines();
    let mut ask = |request: serde_json::Value| {
        writeln!(requests, "{request}").unwrap();
        let reply: serde_json::Value = serde_json::from_str(&replies.next().unwrap().unwrap()).unwrap();
        assert_eq!(reply["ok"], true, "{reply}");
    };
    ask(serde_json::json!({"id": 1, "op": "open", "scene": scene}));
    ask(serde_json::json!({"id": 2, "op": "render", "out": root.join("session.png"), "at": 0, "profile": "std/draft"}));
    // A background save may be handing one over right now.
    let deadline = Instant::now() + Duration::from_secs(20);
    while !archive_files(&temporary).is_empty() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    let open = archive_files(&temporary);

    // A kill during a hand-over leaves a file with the worker's journal. The next start
    // removes it once the worker is gone.
    let journals = fs::read_dir(&temporary).unwrap().map(|entry| entry.unwrap().path())
        .find(|path| path.file_name().unwrap().to_string_lossy().starts_with("vork-metal-journals-")).unwrap();
    let journal = fs::read_dir(&journals).unwrap().map(|entry| entry.unwrap().path())
        .find(|path| path.file_name().unwrap().to_string_lossy().starts_with(&format!("{}-", session.id()))).unwrap();
    fs::write(journal.join("wgpu-metal-archive-interrupted.bin"), b"handing over").unwrap();
    session.kill().unwrap();
    session.wait().unwrap();
    let worker = fs::File::open(&journal).unwrap();
    worker.lock().unwrap();
    drop(worker);
    let after_kill = archive_files(&temporary);
    let next = render();
    let recovered = archive_files(&temporary);
    fs::remove_dir_all(&root).unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(delivered, "successful process produced no frame");
    assert!(leftovers.is_empty(), "successful CLI exit left archive files: {leftovers:?}");
    assert!(open.is_empty(), "an open session keeps archive files: {open:?}");
    assert_eq!(after_kill.len(), 1, "{after_kill:?}");
    assert!(next.status.success(), "{}", String::from_utf8_lossy(&next.stderr));
    assert!(recovered.is_empty(), "the next start left a killed session's files: {recovered:?}");
}
