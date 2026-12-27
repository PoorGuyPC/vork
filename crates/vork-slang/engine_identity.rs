//! What every compiled engine depends on besides its own request (`src/engine.rs`).
use std::{fs, path::Path};

/// The code that runs Slang for an engine and edits what comes out, relative to `src`.
pub const FILES: &[&str] = &[
    "engine.rs",
    "metal_source.rs",
    "native_blend.rs",
    "spirv.rs",
    "identity.rs",
    "filesystem.rs",
    "filesystem.cpp",
    "inproc.rs",
    "inproc_session.cpp",
    "slang_bridge.hpp",
    "checked_imports.hpp",
];

pub fn engine_identity(source: &Path, toolchain: &str) -> blake3::Hash {
    let mut hash = blake3::Hasher::new();
    let mut part = |bytes: &[u8]| {
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    };
    part(toolchain.as_bytes());
    for file in FILES {
        part(file.as_bytes());
        part(&fs::read(source.join(file)).unwrap());
    }
    hash.finalize()
}
