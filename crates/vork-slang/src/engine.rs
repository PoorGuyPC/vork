//! Fixed path stages ("engines"): one request both names the code and compiles it.
//!
//! A finished engine is reused for as long as its name stays the same, so the name must change with everything
//! that can change its code. The name covers the request below, `VORK_ENGINE_ID` covers the Slang toolchain and
//! the files listed in `engine_identity.rs`. Code that edits an engine must run inside `compile_engine`, from one
//! of those files.
use super::*;
use std::{borrow::Cow, collections::HashMap};

// WGSL and native code must agree on implicit locals and declared field defaults.
pub(super) const INITIALIZATION: &str = "-zero-initialize";

/// The bundled modules, read once: a process names many engines from the same text.
pub struct Library(HashMap<&'static str, (&'static str, Module)>);

impl Library {
    pub fn new(modules: &[(&'static str, &'static str)]) -> Self {
        Self(modules.iter().map(|&(name, source)| (name, (source, Module::read(source)))).collect())
    }

    /// The library keeps its text for the whole process, so the same address is the same text.
    fn module(&self, name: &str, source: &str) -> Cow<'_, Module> {
        match self.0.get(name) {
            Some((bundled, module)) if std::ptr::eq(*bundled, source) => Cow::Borrowed(module),
            _ => Cow::Owned(Module::read(source)),
        }
    }
}

#[derive(Clone)]
struct Module {
    digest: blake3::Hash,
    imports: Vec<String>,
}

impl Module {
    fn read(source: &str) -> Self {
        Self { digest: blake3::hash(source.as_bytes()), imports: imports(source).collect() }
    }
}

pub struct Engine<'a> {
    /// `(name, source)` of every module the entry point can import. Slang sees no others, so an import this
    /// list misses fails to compile instead of leaving the name unchanged.
    modules: Vec<(&'a str, &'a str)>,
    digests: Vec<blake3::Hash>,
    main: &'a str,
    entry: (&'a str, &'a str),
    args: &'a [&'a str],
    localize_blends: bool,
    driver_inline: bool,
}

impl<'a> Engine<'a> {
    pub fn new(
        library: &Library,
        modules: &[(&'a str, &'a str)],
        main: &'a str,
        entry: (&'a str, &'a str),
        args: &'a [&'a str],
        localize_blends: bool,
        driver_inline: bool,
    ) -> Self {
        let (modules, digests) = reachable(library, modules, main, args).into_iter().unzip();
        Self { modules, digests, main, entry, args, localize_blends, driver_inline }
    }

    pub fn identity(&self) -> blake3::Hash {
        // Every field is named here, so a new one cannot be left out.
        let Self { modules, digests, main, entry, args, localize_blends, driver_inline } = self;
        let mut hash = blake3::Hasher::new();
        let mut part = |bytes: &[u8]| {
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        };
        part(b"engine-v2");
        part(&[u8::from(*localize_blends), u8::from(*driver_inline)]);
        for text in [main, entry.0, entry.1] {
            part(text.as_bytes());
        }
        part(&(args.len() as u64).to_le_bytes());
        for arg in *args {
            part(arg.as_bytes());
        }
        for ((name, _), digest) in modules.iter().zip(digests) {
            part(name.as_bytes());
            part(digest.as_bytes());
        }
        hash.finalize()
    }
}

/// The modules that `main` can import, in name order. This follows every import in the text, including those a
/// define switches off.
fn reachable<'a>(
    library: &Library,
    modules: &[(&'a str, &'a str)],
    main: &str,
    args: &[&str],
) -> Vec<((&'a str, &'a str), blake3::Hash)> {
    let by_name: HashMap<&str, &'a str> = modules.iter().copied().collect();
    let mut found = std::collections::BTreeMap::<&str, (&str, blake3::Hash)>::new();
    let mut pending: Vec<String> = vec![main.to_owned()];
    // A define can hold the name of an imported module.
    pending.extend(args.iter().filter_map(|arg| arg.strip_prefix("-D")?.split_once('=')).map(|(_, value)| value.to_owned()));
    while let Some(name) = pending.pop() {
        let Some((&name, &source)) = by_name.get_key_value(name.as_str()) else { continue };
        if found.contains_key(name) {
            continue;
        }
        let module = library.module(name, source);
        found.insert(name, (source, module.digest));
        for import in &module.imports {
            // Slang looks beside the importing module first.
            if let Some((directory, _)) = name.rsplit_once('/') {
                pending.push(format!("{directory}/{import}"));
            }
            pending.push(import.clone());
        }
    }
    found.into_iter().map(|(name, (source, digest))| ((name, source), digest)).collect()
}

/// Every module name after `import`, `implementing`, `__include` or `#include`.
fn imports(source: &str) -> impl Iterator<Item = String> + '_ {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    ["import", "implementing", "include"].into_iter().flat_map(move |keyword| {
        source.match_indices(keyword).filter_map(move |(at, _)| {
            let rest = &source[at + keyword.len()..];
            let name = rest.trim_start();
            let quoted = name.starts_with(['"', '<']);
            if !quoted && name.len() == rest.len() {
                return None;
            }
            let name = name.trim_start_matches(['"', '<']);
            let name = &name[..name.find(|c| !word(c) && !matches!(c, '.' | '/' | '-')).unwrap_or(name.len())];
            let name = name.strip_suffix(".slang").unwrap_or(name);
            (!name.is_empty()).then(|| if quoted { name.to_owned() } else { name.replace('.', "/") })
        })
    })
}

/// An engine's name covers `modules`. Reusing it is only safe when Slang read nothing else.
fn check_named(work: &Path, modules: &[(&str, &str)], read: &[PathBuf]) -> Result<()> {
    let root = work.canonicalize()?;
    for path in read {
        let named = path.strip_prefix(work).or_else(|_| path.strip_prefix(&root)).is_ok_and(|file| {
            modules.iter().any(|(name, _)| file == Path::new(&format!("{name}.slang")))
        });
        ensure!(named, "Slang read {}, which is not part of the engine's name", path.display());
    }
    Ok(())
}

impl Compiler {
    /// Compile an engine and finish its code. Nothing may change the returned bytes afterwards.
    pub fn compile_engine(&self, engine: &Engine) -> Result<Vec<u8>> {
        let mut code = self.compile_modules_with_work(
            &engine.modules, engine.main, &[engine.entry], engine.args, compile_memory::SlangStage::Path, true,
        )?;
        if engine.localize_blends {
            code = self.localize_native_blends(&code)?;
        }
        if engine.driver_inline {
            spirv::allow_driver_inlining(&mut code)?;
        }
        Ok(code)
    }

    /// Compile renderer shader modules to one native shader module. `modules` are
    /// `(name, source)` pairs written as `<name>.slang` into a fresh workspace; `main`
    /// names the module declaring `entries`, `(entry, stage)`. `args` carry the
    /// target and its flags; the output file's bytes are returned.
    pub fn compile_modules(
        &self,
        modules: &[(&str, &str)],
        main: &str,
        entries: &[(&str, &str)],
        args: &[&str],
    ) -> Result<Vec<u8>> {
        self.compile_modules_with_work(
            modules,
            main,
            entries,
            args,
            compile_memory::SlangStage::Default,
            false,
        )
    }

    /// With `closed`, Slang may read nothing but `modules`.
    fn compile_modules_with_work(
        &self,
        modules: &[(&str, &str)],
        main: &str,
        entries: &[(&str, &str)],
        args: &[&str],
        stage: compile_memory::SlangStage,
        closed: bool,
    ) -> Result<Vec<u8>> {
        self.version()?;
        let work = Workspace::new()?;
        for (name, source) in modules {
            let path = work.0.join(format!("{name}.slang"));
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(path, source)?;
        }
        let output = work.0.join("out");
        let _progress = progress::Job::start(false).named(main);
        let mut command = Command::new(&self.executable);
        command
            .arg(work.0.join(format!("{main}.slang")))
            .arg(INITIALIZATION)
            .current_dir(&work.0)
            .arg("-I")
            .arg(&work.0)
            .args(args);
        for (entry, stage) in entries {
            command.args(["-entry", entry, "-stage", stage]);
        }
        let metal = args.windows(2).any(|pair| pair == ["-target", "metal"]);
        // Metal's system shader cache keys compiled libraries by source text.
        // `#line` directives would embed this per-process workspace path and
        // miss that cache in every new process.
        if metal && !args.contains(&"-line-directive-mode") {
            command.args(["-line-directive-mode", "none"]);
        }
        let depfile = work.0.join("out.d");
        command.arg("-depfile").arg(&depfile).arg("-o").arg(&output);
        let slang_work = compile_memory::SlangWork::Codegen(stage);
        let (result, snapshot) = if main == "path_raygen" && entries == [("path_raygen", "raygeneration")] {
            let (output, snapshot) = identity::capture_unit_command(
                &work, &mut command, &depfile, Some(filesystem::CheckedImport::Engine), slang_work,
            )?;
            (output, Some(snapshot))
        } else if self.expected.is_some() || self.captured.is_some() {
            let (output, snapshot) = identity::capture_command(&work, &mut command, &depfile, slang_work)?;
            (output, Some(snapshot))
        } else { (filesystem::compile(&command, None, slang_work)?.0, None) };
        ensure!(
            result.status.success(),
            "slangc {}: {}",
            result.status,
            String::from_utf8_lossy(&result.stderr)
        );
        // Native-only branches (e.g. VORK_NATIVE_MEDIUM) may import authored modules the WGSL probe never saw.
        let dependencies = snapshot.as_ref().map(|s| s.dependencies())
            .unwrap_or(depfile_paths(&read_compiler_text(&depfile)?));
        reject_reserved_dependencies(&work, &dependencies)?;
        if closed {
            check_named(&work.0, modules, &dependencies)?;
        }
        if let Some(snapshot) = &snapshot {
            identity::check_imports(self, &work, snapshot)?;
        }
        let code=fs::read(output)?;
        if metal {metal_source::validate(std::str::from_utf8(&code)?)?;}
        metal_source::finalize(args, code)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODULES: &[(&str, &str)] = &[
        ("main", "import used;\n#include \"text.slang\"\n#ifdef LAMPS\nimport LAMPS;\n#endif\nvoid main() {}"),
        ("used", "__exported import std.deep;"),
        ("text", "static const uint text = 1;"),
        ("std/deep", "import beside;"),
        ("std/beside", "__include part;"),
        ("std/part", "implementing beside;"),
        ("lamps", "static const uint lamps = 1;"),
        ("unused", "import used; static const uint unused = 1;"),
    ];
    const ARGS: &[&str] = &["-target", "spirv", "-DWIDTH=8"];

    fn name(modules: &[(&str, &str)], main: &str, entry: (&str, &str), args: &[&str], blends: bool, inline: bool) -> blake3::Hash {
        let engine = Engine::new(&Library::new(MODULES), modules, main, entry, args, blends, inline);
        // Reading the bundled modules ahead gives the same name as reading them now.
        assert_eq!(engine.identity(), Engine::new(&Library::new(&[]), modules, main, entry, args, blends, inline).identity());
        engine.identity()
    }

    #[test]
    fn every_input_of_an_engine_renames_it() {
        let modules = [MODULES, &[("other", MODULES[0].1)]].concat();
        let entry = ("main", "compute");
        let base = name(&modules, "main", entry, ARGS, false, false);
        let mut names = vec![
            base,
            name(&modules, "other", entry, ARGS, false, false),
            name(&modules, "main", ("other", "compute"), ARGS, false, false),
            name(&modules, "main", ("main", "callable"), ARGS, false, false),
            name(&modules, "main", entry, ARGS, true, false),
            name(&modules, "main", entry, ARGS, false, true),
            name(&modules, "main", entry, &["-target", "spirv", "-DWIDTH=9"], false, false),
            name(&modules, "main", entry, &["-target", "spirv", "-DWIDTH", "=8"], false, false),
            name(&modules, "main", entry, &["-DWIDTH=8", "-target", "spirv"], false, false),
            name(&modules, "main", entry, &["-target", "spirv"], false, false),
            // The define names a module, which joins the engine.
            name(&modules, "main", entry, &["-target", "spirv", "-DWIDTH=8", "-DLAMPS=lamps"], false, false),
        ];
        for reached in ["main", "used", "text", "std/deep", "std/beside", "std/part"] {
            let edited: Vec<_> = modules.iter()
                .map(|&(name, source)| (name, if name == reached { format!("{source} ") } else { source.to_owned() }))
                .collect();
            let edited: Vec<_> = edited.iter().map(|(name, source)| (*name, source.as_str())).collect();
            names.push(name(&edited, "main", entry, ARGS, false, false));
        }
        let count = names.len();
        names.sort_by_key(|name| *name.as_bytes());
        names.dedup();
        assert_eq!(names.len(), count);

        for unrelated in ["lamps", "unused"] {
            let edited: Vec<_> = modules.iter().map(|&(name, source)| (name, if name == unrelated { "" } else { source })).collect();
            assert_eq!(name(&edited, "main", entry, ARGS, false, false), base, "{unrelated}");
        }
    }

    #[test]
    fn an_engine_may_read_only_the_modules_in_its_name() {
        let work = Workspace::new().unwrap();
        let root = work.0.canonicalize().unwrap();
        let check = |path: PathBuf| check_named(&work.0, MODULES, &[root.join("main.slang"), path]);
        check(work.0.join("std/deep.slang")).unwrap();
        check(root.join("used.slang")).unwrap();
        for unnamed in [root.join("deep.slang"), root.join("std/other.slang"), "/elsewhere/used.slang".into()] {
            assert!(check(unnamed).unwrap_err().to_string().contains("not part of the engine's name"));
        }
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn a_file_beside_the_name_fails_the_compile() {
        let outside = Workspace::new().unwrap();
        std::fs::write(outside.0.join("outside.slang"), "public static const uint VALUE = 3;").unwrap();
        let main = "import outside; RWStructuredBuffer<uint> o; [shader(\"compute\")] [numthreads(1,1,1)] void run() { o[0] = VALUE; }";
        let directory = outside.0.to_str().unwrap();
        let args = ["-target", "spirv", "-I", directory];
        let modules = [("main", main)];
        let library = Library::new(&[]);
        let engine = Engine::new(&library, &modules, "main", ("run", "compute"), &args, false, false);
        let error = Compiler::discover().compile_engine(&engine).unwrap_err();
        assert!(error.to_string().contains("not part of the engine's name"), "{error:#}");
    }

    #[test]
    fn every_listed_file_and_the_toolchain_rename_all_engines() {
        let copy = Workspace::new().unwrap();
        for file in engine_identity::FILES {
            std::fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(file), copy.0.join(file)).unwrap();
        }
        let id = |toolchain| engine_identity::engine_identity(&copy.0, toolchain);
        let base = id("toolchain");
        assert_eq!(id("toolchain"), base);
        assert_ne!(id("another"), base);
        for file in engine_identity::FILES {
            let path = copy.0.join(file);
            let source = std::fs::read(&path).unwrap();
            std::fs::write(&path, [source.as_slice(), b"\n"].concat()).unwrap();
            assert_ne!(id("toolchain"), base, "{file}");
            std::fs::write(&path, source).unwrap();
        }
    }

    #[test]
    fn code_that_edits_engines_calls_only_listed_files() {
        // These report progress, limit memory or only read. None of them can change an engine's code.
        const HARMLESS: &[&str] = &["compile_memory", "progress", "VERSION", "Compiler", "SpecConstant"];
        for file in ["engine.rs", "metal_source.rs", "native_blend.rs", "spirv.rs"] {
            let source = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(file)).unwrap();
            let code = source.split("#[cfg(test)]\nmod tests").next().unwrap();
            for (at, _) in code.match_indices("crate::") {
                let module: String = code[at + 7..].chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
                assert!(HARMLESS.contains(&module.as_str()) || engine_identity::FILES.contains(&format!("{module}.rs").as_str()),
                    "{file} uses {module}: list its file in engine_identity.rs");
            }
        }
    }
}
