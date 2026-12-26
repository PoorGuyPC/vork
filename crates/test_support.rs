//! Helpers shared by executable-fixture tests.
#![allow(dead_code)] // Each test binary includes only the helpers it needs.

use std::{io, path::Path};
#[cfg(unix)]
use std::{
    io::Write,
    os::unix::fs::PermissionsExt,
    process::{Command, Stdio},
};

/// Stage an unchanged binary, copying when the fixture is on another volume.
pub fn link_executable(source: impl AsRef<Path>, destination: impl AsRef<Path>) -> io::Result<()> {
    std::fs::hard_link(&source, &destination).or_else(|_| copy_executable(source, destination))
}

/// Only the copier may hold a writable descriptor (see write_executable below).
pub fn copy_executable(source: impl AsRef<Path>, destination: impl AsRef<Path>) -> io::Result<()> {
    #[cfg(unix)]
    {
        let status = Command::new("/bin/cp")
            .arg(source.as_ref())
            .arg(destination.as_ref())
            .status()?;
        if !status.success() {
            return Err(io::Error::other(format!(
                "copy {} to {}: {status}",
                source.as_ref().display(),
                destination.as_ref().display()
            )));
        }
    }
    #[cfg(not(unix))]
    std::fs::copy(source, destination)?;
    Ok(())
}

/// Write in a separate process, then wait until all its write descriptors close.
/// CLOEXEC alone is insufficient: another test can fork while fs::write has the
/// executable open and keep the inode busy until that child execs. Renaming the
/// inode does not help. The test process must never open it for writing.
#[cfg(unix)]
pub fn write_executable(path: &Path, contents: impl AsRef<[u8]>) -> io::Result<()> {
    let mut child = Command::new("/bin/sh")
        .args(["-c", "exec /bin/cat > \"$1\"", "write-executable"])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()?;
    let written = child.stdin.take().unwrap().write_all(contents.as_ref());
    // Reap even on a broken pipe; taking stdin closes it before waiting.
    let status = child.wait()?;
    written?;
    if !status.success() {
        return Err(io::Error::other(format!(
            "write executable {}: {status}",
            path.display()
        )));
    }
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))
}
