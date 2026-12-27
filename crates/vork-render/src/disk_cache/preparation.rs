//! The store that release preparations on one machine share (`scripts/prepare-shaders` names it).
//!
//! A finished entry is published here at once, so a cancelled preparation leaves its work behind. A claim on
//! each entry lets preparations that run side by side split the work instead of compiling the same code twice.
use std::{
    fs,
    path::{Path, PathBuf},
};

/// Claims share this many lock files, so the store does not collect one for every entry it ever held.
const CLAIM_FILES: u32 = 4096;

fn root() -> Option<&'static Path> {
    static ROOT: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    ROOT.get_or_init(|| {
        let root = PathBuf::from(std::env::var_os("VORK_PREPARE_STORE").filter(|root| !root.is_empty())?);
        // A cancelled preparation can leave half-written entries, which count against the store's free space.
        if let Ok(_lock) = super::acquire_store_lock(&root) {
            super::recover_staged_entries(&root);
        }
        Some(root)
    })
    .as_deref()
}

/// Program receipts are left out: a hit on one skips the input proofs that the package must also hold.
fn shared(root: &Path, path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_str()?;
    let kept = super::portable_name(name)
        && !name.ends_with(".slang-program-v2.entry")
        && !name.ends_with(".slang-closed-input-v1.entry");
    kept.then(|| root.join(name))
}

pub(super) fn read(path: &Path) -> Option<Vec<u8>> {
    read_from(root()?, path)
}

fn read_from(root: &Path, path: &Path) -> Option<Vec<u8>> {
    lz4_flex::decompress_size_prepended(&super::read_bounded(&shared(root, path)?, usize::MAX as u64)?).ok()
}

pub(super) fn publish(path: &Path, payload: &[u8]) {
    if let Some(root) = root() {
        publish_to(root, path, payload);
    }
}

fn publish_to(root: &Path, path: &Path, payload: &[u8]) {
    if let Some(entry) = shared(root, path)
        && let Err(error) = super::write_parts(&entry, &[&lz4_flex::compress_prepend_size(payload)])
    {
        vork_slang::progress::line(format!("shared shader store: {}: {error}", entry.display()));
    }
}

/// Wait until no other preparation is compiling this entry, then hold it until the result is dropped. The caller
/// must look for the entry again before compiling, and must hold one claim at a time: entries can share a lock file.
/// The system releases the claim of a preparation that dies. None outside a preparation with a shared store.
pub(crate) fn claim(path: &Path) -> Option<fs::File> {
    claim_in(root()?, path)
}

fn claim_in(root: &Path, path: &Path) -> Option<fs::File> {
    let entry = shared(root, path)?;
    let slot = u32::from_str_radix(entry.file_name()?.to_str()?.get(..8)?, 16).ok()? % CLAIM_FILES;
    let directory = root.join("claims");
    let claimed = fs::create_dir_all(&directory).and_then(|()| {
        let file = fs::OpenOptions::new().create(true).truncate(false).write(true).open(directory.join(slot.to_string()))?;
        file.lock()?;
        Ok(file)
    });
    match claimed {
        Ok(file) => Some(file),
        Err(error) => {
            vork_slang::progress::line(format!("shared shader store: {}: {error}", directory.display()));
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn engine(digit: char) -> PathBuf {
        Path::new("cache").join(format!("{}.path-engine-v1.entry", digit.to_string().repeat(64)))
    }

    #[test]
    fn finished_entries_are_shared_and_damaged_ones_are_replaced() {
        let root = tempfile::tempdir().unwrap();
        let code: Vec<u8> = (0..100_000u32).flat_map(|word| (word % 50).to_le_bytes()).collect();
        assert_eq!(read_from(root.path(), &engine('a')), None);
        publish_to(root.path(), &engine('a'), &code);
        assert_eq!(read_from(root.path(), &engine('a')), Some(code.clone()));
        let stored = root.path().join(engine('a').file_name().unwrap());
        assert!(fs::metadata(&stored).unwrap().len() < code.len() as u64 / 4);

        // An entry stored under another name, or cut short, is a miss, and the next compile replaces it.
        fs::copy(&stored, root.path().join(engine('b').file_name().unwrap())).unwrap();
        assert_eq!(read_from(root.path(), &engine('b')), None);
        fs::write(&stored, &fs::read(&stored).unwrap()[..100]).unwrap();
        assert_eq!(read_from(root.path(), &engine('a')), None);
        publish_to(root.path(), &engine('a'), &code);
        assert_eq!(read_from(root.path(), &engine('a')), Some(code));
    }

    #[test]
    fn program_receipts_and_device_entries_stay_private() {
        let root = tempfile::tempdir().unwrap();
        for kind in ["slang-program-v2", "slang-closed-input-v1", "pipeline-v3", "metal-library-v1"] {
            let path = PathBuf::from(format!("{}.{kind}.entry", "a".repeat(64)));
            publish_to(root.path(), &path, b"private");
            assert!(claim_in(root.path(), &path).is_none(), "{kind}");
        }
        assert_eq!(fs::read_dir(root.path()).unwrap().count(), 0);
    }

    #[test]
    fn preparations_side_by_side_compile_each_entry_once() {
        let root = tempfile::tempdir().unwrap();
        let compiled = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for digit in "0123456789abcdef".chars() {
                        let path = engine(digit);
                        let _claim = claim_in(root.path(), &path).unwrap();
                        if read_from(root.path(), &path).is_none() {
                            std::thread::sleep(std::time::Duration::from_millis(5));
                            compiled.fetch_add(1, Ordering::Relaxed);
                            publish_to(root.path(), &path, b"code");
                        }
                    }
                });
            }
        });
        assert_eq!(compiled.into_inner(), 16);
    }

    #[test]
    fn preparation_killed_while_compiling_worker() {
        let Some(root) = std::env::var_os("VORK_PREPARATION_TEST_ROOT") else { return };
        let _claim = claim_in(Path::new(&root), &engine('a')).unwrap();
        publish_to(Path::new(&root), &engine('b'), b"finished");
        std::thread::sleep(std::time::Duration::from_secs(60));
    }

    #[test]
    fn a_killed_preparation_keeps_its_finished_entries_and_frees_its_claim() {
        let root = tempfile::tempdir().unwrap();
        let worker = concat!(module_path!(), "::preparation_killed_while_compiling_worker");
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", worker.split_once("::").unwrap().1])
            .env("VORK_PREPARATION_TEST_ROOT", root.path())
            .spawn()
            .unwrap();
        let started = std::time::Instant::now();
        while read_from(root.path(), &engine('b')).is_none() {
            assert!(started.elapsed().as_secs() < 30 && child.try_wait().unwrap().is_none());
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let held = fs::File::open(fs::read_dir(root.path().join("claims")).unwrap().next().unwrap().unwrap().path()).unwrap();
        assert!(held.try_lock().is_err());
        child.kill().unwrap();
        child.wait().unwrap();
        assert!(claim_in(root.path(), &engine('a')).is_some());
        assert_eq!(read_from(root.path(), &engine('b')).as_deref(), Some(&b"finished"[..]));
    }
}
