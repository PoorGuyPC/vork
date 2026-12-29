#!/usr/bin/env python3
"""Exercise release archive contents with local fixture toolchains; no downloads."""
from contextlib import redirect_stderr
import gzip
import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import subprocess
import shutil
import tarfile
import tempfile
import tomllib
import unittest
import sys
from shader_bundle import (BLOB_SUFFIX, LEDGER_SUFFIX, export, pack_native_seed_archive, package,
                           package_pipeline_seeds, package_release_shaders, portable_catalogue, seal_cache_entry, validate_seed, verify_native_seed_asset, write_pipeline_seeds)
from release_inventory import LINUX_MEDIA, registry_runtime
from runtime_platform import check_runtime_platform, macos_manifest, verify_macos_manifest
import struct

from test_support import write_executable
from vdb_dist import check_take_io_asset

CATALOGUE = b'vork-portable-catalogue-v1/' + b'a' * 64 + b'/'
PAYLOAD = b"compiled shader fixture"
def envelope(name, payload=PAYLOAD):
    return seal_cache_entry(name, payload)


def stamp_build_receipt(binary, catalogue=CATALOGUE.decode(), *, protocol='v2', reader=None):
    receipt = {
        'binary_sha256': hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
        'native_footage_reader': reader,
        'portable_catalogue': catalogue,
        'native_catalogue_protocol': protocol,
    }
    Path(binary).with_name('vork-build.json').write_text(json.dumps(receipt, sort_keys=True) + '\n')

ROOT = Path(__file__).resolve().parents[1]


def run_release_fixture(script, *arguments, **options):
    """Execute the release script with its fixture programs under Python."""
    launcher = """
import runpy
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

popen = subprocess.Popen

def launch(command, *args, **kwargs):
    if Path(command[0]).name == 'slangc':
        version = Path(command[0]).read_bytes()[4:].decode()
        command = [sys.executable, '-c', 'import sys; print(sys.argv[1], file=sys.stderr)', version]
    # Release preparation runs vork behind the command that mounts its checkout.
    program = command.index('--') + 1 if command[0] == 'bwrap' else 0
    if Path(command[program]).name == 'vork':
        command = [*command[:program], sys.executable, *command[program:]]
    return popen(command, *args, **kwargs)

sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
with patch.object(subprocess, 'Popen', launch):
    runpy.run_path(sys.argv[0], run_name='__main__')
"""
    return subprocess.run([sys.executable, '-c', launcher, str(ROOT / 'scripts' / script), *arguments], **options)


def take_io_fixture(path, version, *, alembic_notices=None, executable=b'take I/O executable fixture'):
    names = ('openvdb', 'boost', 'tbb', 'imath', 'blosc', 'zlib', 'LZ4', 'Zstandard', 'alembic')
    components = [dict(name=name, license='BSD-3-Clause', notices=[f'{name}.txt']) for name in names]
    components[0]['notices'].append('OpenVDB-NOTICE.txt')
    manifest = dict(platform='linux-x64', version=version, executable='vork-take-io',
                    executable_sha256=hashlib.sha256(executable).hexdigest(),
                    native_imports=['libc.so.6'], components=components)
    if alembic_notices is not None:
        components[-1]['notices'] = ['A', 'B']
    files = {f'licenses/{notice}': b'fixture notice' for row in components for notice in row['notices']}
    if alembic_notices is not None:
        components[-1]['notices'] = alembic_notices
    files.update({'vork-take-io': executable, 'dependencies.json': json.dumps(manifest).encode()})
    with tarfile.open(path, 'w:gz') as archive:
        for filename, data in files.items():
            entry = tarfile.TarInfo(filename)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    return executable


class BinstoreInstallTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform == 'linux' and os.environ.get('VORK_BIN_LEASE'),
                         'run with vork-bin --run SHA to test the real Linux package')
    def test_real_development_package_exports_take(self):
        package = Path(os.environ['VORK_BIN_LEASE'])
        version = subprocess.check_output([package / 'vork', '--version'], text=True).split()[1]
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / f'vork-{version}-linux-x64.tar.gz'
            with tarfile.open(archive, 'w:gz', compresslevel=1) as bundle:
                bundle.add(package, arcname='.')
            subprocess.run([sys.executable, ROOT / 'scripts/check-release', archive,
                            '--skip-setup', '--skip-render'], check=True)


def seed_bytes(manifest, payload=b''):
    body = len(manifest).to_bytes(4, 'little') + manifest + payload
    return hashlib.sha256(body).digest() + body


class NativeAttributionTests(unittest.TestCase):
    def test_rejects_malformed_component_notices_even_with_the_files_present(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        asset = root / 'vork-take-io.tar.gz'
        for notices in ('AB', ['A', 2]):
            with self.subTest(notices=notices):
                take_io_fixture(asset, '0.5.0', alembic_notices=notices)
                with self.assertRaisesRegex(ValueError, 'alembic.*notices.*array of strings'):
                    check_take_io_asset(asset, '0.5.0', 'linux-x64')


class SeedManifestTests(unittest.TestCase):
    def setUp(self):
        key = 'a' * 64
        self.name = key + '.pipeline-v3.vorkseed'
        self.binary = b'binary' + CATALOGUE
        blob = key + '.pipeline-v3.entry'
        ledger = key + '.pipeline-keys-v3.entry'
        portable = 'F' * 64 + '.slang-variant-v1.entry'
        native = envelope(blob)
        entries = [envelope(portable), envelope(ledger, native[:32] + bytes(32)), native]
        self.payload = b''.join(entries)
        self.manifest = dict(version=3, portable_catalogue=CATALOGUE.decode(),
                             entries=[[name, len(data)] for name, data in zip(
                                 (portable, ledger, blob), entries, strict=True)])

    def test_manifest_schema(self):
        manifest = self.manifest
        entries = manifest['entries']
        cases = [
            ([], 'JSON object'),
            (None, 'JSON object'),
            ([2, entries], 'JSON object'),
            ({**manifest, 'version': '2'}, 'integer 3'),
            ({**manifest, 'version': 2.0}, 'integer 3'),
            ({**manifest, 'version': True}, 'integer 3'),
            ({**manifest, 'version': 2}, 'integer 3'),
            ({**manifest, 'extra': 0}, 'unknown pipeline seed manifest fields'),
            ({**manifest, 'entries': {}}, 'invalid pipeline seed inventory'),
            ({**manifest, 'entries': []}, 'name and inventory disagree'),
            ({**manifest, 'entries': [*entries, entries[-1]]}, 'name and inventory disagree'),
            ({**manifest, 'entries': [entries[0], entries[2], entries[1]]}, 'name and inventory disagree'),
        ]
        cases.extend(({k: v for k, v in manifest.items() if k != key}, f'missing {key}') for key in manifest)
        for row in (None, {}, [], [entries[0][0]], [1, 64], [*entries[0], 64]):
            cases.append(({**manifest, 'entries': [row, *entries[1:]]}, 'inventory row 1'))
        for size in (None, '64', True, 64.0, 32, -1, 2**64):
            cases.append(({**manifest, 'entries': [[entries[0][0], size], *entries[1:]]}, 'entry size'))
        encoded = json.dumps(manifest).encode()
        raw_cases = [
            (b'{"version": 2, ' + encoded[1:], 'duplicate manifest field'),
            (encoded.decode().encode('utf-16'), 'invalid UTF-8'),
            (encoded.replace(b'"entries": [', b'"entries": [[[', 1), 'invalid pipeline seed manifest'),
        ]
        raw_cases.extend((json.dumps(value).encode(), error) for value, error in cases)
        for raw, error in raw_cases:
            with self.subTest(manifest=raw), self.assertRaisesRegex(ValueError, error) as caught:
                validate_seed(io.BytesIO(seed_bytes(raw, self.payload)), self.name)
            self.assertIn(self.name, str(caught.exception))
        # Valid JSON escapes in filenames or catalogue decode and validate on their decoded values.
        for valid_raw in (
            encoded,
            encoded.replace(b'F' * 64, b'\\u0046' + b'F' * 63),
            encoded.replace(b'vork-portable-catalogue-v1/', b'vork-portable-catalogue-v1\\/'),
        ):
            with self.subTest(valid_manifest=valid_raw):
                validate_seed(io.BytesIO(seed_bytes(valid_raw, self.payload)), self.name)

    def test_shared_manifest_contract_fixtures(self):
        corpus = json.loads(
            (ROOT / 'crates/vork-render/tests/fixtures/pipeline-seed-manifest-cases.json').read_text()
        )
        self.assertEqual(corpus['version'], 3)
        f = corpus['fixture']
        default_seed_name = f"{f['identity']}.pipeline-v3.vorkseed"
        blob_name = f"{f['identity']}{BLOB_SUFFIX}"
        ledger_name = f"{f['identity']}{LEDGER_SUFFIX}"
        portable_name = f"{f['portable_hex']}.slang-variant-v1.entry"
        metal_name = f"{f['metal_hex']}.metal-library-v1.entry"

        portable_escaped = f"\\u0046{f['portable_hex'][1:]}.slang-variant-v1.entry"
        ledger_escaped = f"\\u0061{f['identity'][1:]}{LEDGER_SUFFIX}"
        blob_escaped = f"\\u0061{f['identity'][1:]}{BLOB_SUFFIX}"

        blob_entry = envelope(blob_name, f['blob_payload'].encode())
        ledger_entry = envelope(ledger_name, blob_entry[:32] + bytes(32))
        ledger_empty_entry = envelope(ledger_name, blob_entry[:32])
        portable_entry = envelope(portable_name, f['portable_payload'].encode())
        metal_entry = envelope(metal_name, f['metal_payload'].encode())

        all_portable_payload = bytearray()
        all_portable_rows = []
        for index, kind in enumerate(f['portable_kinds'], start=1):
            name = f'{index:064x}.{kind}.entry'
            entry = envelope(name, f['portable_payload'].encode())
            all_portable_rows.append([name, len(entry)])
            all_portable_payload.extend(entry)
        all_portable_rows.extend([[ledger_name, len(ledger_entry)], [blob_name, len(blob_entry)]])
        all_portable_payload.extend(ledger_entry)
        all_portable_payload.extend(blob_entry)
        all_portable_entries_json = json.dumps(all_portable_rows, separators=(',', ':'))

        replacements = {
            '{{CATALOGUE}}': f['catalogue'],
            '{{CATALOGUE_ESCAPED}}': f['catalogue_escaped'],
            '{{PORTABLE}}': portable_name,
            '{{PORTABLE_ESCAPED}}': portable_escaped,
            '{{PORTABLE_LEN}}': str(len(portable_entry)),
            '{{LEDGER}}': ledger_name,
            '{{LEDGER_ESCAPED}}': ledger_escaped,
            '{{LEDGER_LEN}}': str(len(ledger_entry)),
            '{{LEDGER_EMPTY_LEN}}': str(len(ledger_empty_entry)),
            '{{BLOB}}': blob_name,
            '{{BLOB_ESCAPED}}': blob_escaped,
            '{{BLOB_LEN}}': str(len(blob_entry)),
            '{{METAL}}': metal_name,
            '{{METAL_LEN}}': str(len(metal_entry)),
            '{{ALL_PORTABLE_ENTRIES}}': all_portable_entries_json,
        }
        payloads = {
            'standard': portable_entry + ledger_entry + blob_entry,
            'native_only': ledger_entry + blob_entry,
            'zero_key_ledger': ledger_empty_entry + blob_entry,
            'duplicate_portable': portable_entry + portable_entry + ledger_entry + blob_entry,
            'metal_prefix': metal_entry + portable_entry + ledger_entry + blob_entry,
            'all_portable_kinds': bytes(all_portable_payload),
            'empty': b'',
        }

        for case in corpus['cases']:
            with self.subTest(case=case['id']):
                if 'manifest_hex' in case:
                    manifest_bytes = bytes.fromhex(case['manifest_hex'])
                elif 'deep_nesting' in case:
                    depth = case['deep_nesting']
                    manifest_bytes = b'{"entries":' + b'[' * depth + b'0' + b']' * depth + b'}'
                else:
                    text = case['manifest']
                    for token, value in replacements.items():
                        text = text.replace(token, value)
                    if case.get('utf16'):
                        manifest_bytes = text.encode('utf-16')
                    else:
                        prefix = bytes.fromhex(case['prefix_hex']) if 'prefix_hex' in case else b''
                        manifest_bytes = prefix + text.encode('utf-8')
                data = seed_bytes(manifest_bytes, payloads[case['payload']])
                seed_name = case.get('seed_name', default_seed_name)
                require_keys = case.get('require_keys', False)
                if case['valid']:
                    self.assertEqual(
                        validate_seed(io.BytesIO(data), seed_name, require_keys=require_keys),
                        hashlib.sha256(data).hexdigest(),
                    )
                else:
                    with self.assertRaises(ValueError) as caught:
                        validate_seed(io.BytesIO(data), seed_name, require_keys=require_keys)
                    expected_subject = ledger_name if case['id'] == 'reject_empty_ledger_keys_when_required' else seed_name
                    self.assertIn(expected_subject, str(caught.exception))

    def test_pack_native_seed_archive_rejects_donor_with_package_metal_library(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        donors = root / 'donors'
        donors.mkdir()
        metal_name = 'c' * 64 + '.metal-library-v1.entry'
        metal = envelope(metal_name, b'MTLB fixture')
        manifest = {**self.manifest, 'entries': [[metal_name, len(metal)], *self.manifest['entries']]}
        (donors / self.name).write_bytes(seed_bytes(json.dumps(manifest).encode(), metal + self.payload))
        output = root / 'packed'
        output.mkdir()
        with self.assertRaisesRegex(ValueError, 'pipeline seed name and inventory disagree'):
            pack_native_seed_archive([donors / self.name], output, 'darwin-arm64')
        self.assertEqual(list(output.iterdir()), [])

    def test_release_packaging_skips_optional_seed_and_required_validation_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / 'vork'
            binary.write_bytes(self.binary)
            stamp_build_receipt(binary)
            source = root / 'bundle'
            cache = root / 'cache'
            cache.mkdir()
            portable = 'b' * 64 + '.slang-variant-v1.entry'
            (cache / portable).write_bytes(envelope(portable))
            export(binary, [cache], source)
            seeds = source / 'pipeline-seeds'
            seeds.mkdir()
            for header in (b'null', b'[]', json.dumps({**self.manifest, 'version': 2.0}).encode()):
                with self.subTest(manifest=header):
                    (seeds / self.name).write_bytes(seed_bytes(header, self.payload))
                    # Required checks report the same validation failure.
                    with self.assertRaisesRegex(ValueError, self.name):
                        package(binary, source, root / 'required')
                    shutil.rmtree(root / 'required')
                    with redirect_stderr(io.StringIO()) as log:
                        package_release_shaders(binary, source, root / 'optional')
                    self.assertEqual(len(log.getvalue().splitlines()), 1)
                    self.assertIn(f'warning: skipping optional pipeline seed {self.name}', log.getvalue())
                    self.assertFalse((root / 'optional/pipeline-seeds').exists())
                    self.assertTrue((root / 'optional' / (portable + '.xz')).is_file())
                    shutil.rmtree(root / 'optional')


class SlangPayloadTests(unittest.TestCase):
    def test_wrapper_requires_matching_native_compiler_and_codegen(self):
        from release_inventory import copy_slang, verify_slang
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tool = root / 'slang/bin'
            tool.mkdir(parents=True)
            (tool / 'slangc').write_text('#!/bin/sh\nexit 0\n')
            with self.assertRaisesRegex(ValueError, 'native'):
                verify_slang(root, 'linux-x64')
            for codegen in (None, b'mismatch', b'#!/bin/sh'):
                if codegen:
                    (tool / 'slangc.real').write_bytes(b'#!/bin/sh')
                    (tool / 'slang-codegen').write_bytes(codegen)
                with self.subTest(codegen=codegen), self.assertRaises(ValueError):
                    copy_slang(root / 'slang', root / 'stage', 'linux-x64')


class PackageReleaseTests(unittest.TestCase):
    def test_complete_runtime_must_fit_advertised_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine = root / 'vork'; companion = root / 'compiler'
            engine.write_bytes(b'\x7fELF GLIBC_2.34')
            companion.write_bytes(b'\x7fELF GLIBC_2.35')
            self.assertEqual(check_runtime_platform([engine, companion], 'linux-x64'), (2, 35))
            companion.write_bytes(b'\x7fELF GLIBC_2.39')
            with self.assertRaisesRegex(ValueError, 'compiler requires glibc 2.39'):
                check_runtime_platform([engine, companion], 'linux-x64')
            def macho(major):
                header = bytearray(32)
                struct.pack_into('<I', header, 0, 0xfeedfacf)
                struct.pack_into('<I', header, 16, 1)
                return header + struct.pack('<IIIIII', 0x32, 24, 1, major << 16, 0, 0)
            engine.write_bytes(macho(11)); companion.write_bytes(macho(15))
            self.assertEqual(check_runtime_platform([engine, companion], 'darwin-arm64'), (15, 0, 0))
            companion.write_bytes(macho(26))
            with self.assertRaisesRegex(ValueError, 'compiler requires macOS 26.0'):
                check_runtime_platform([engine, companion], 'darwin-arm64')

    def test_universal_runtime_checks_every_slice(self):
        def macho(major, cpu):
            return struct.pack('<IIIIIIII', 0xfeedfacf, cpu, 0, 6, 1, 24, 0, 0) + struct.pack('<IIIIII', 0x32, 24, 1, major << 16, 0, 0)

        with tempfile.TemporaryDirectory() as tmp:
            companion = Path(tmp) / 'universal.dylib'
            for endian in ('>', '<'):
                for wide in (False, True):
                    fields = 'IIQQII' if wide else 'IIIII'
                    magic = 0xcafebabf if wide else 0xcafebabe
                    for floor in (15, 26):
                        # Put the arm64 slice second, after a valid x86_64 slice.
                        slices = [(0x1000007, macho(11, 0x1000007)), (0x100000c, macho(floor, 0x100000c))]
                        offset = 4096
                        directory = bytearray(struct.pack(endian + 'II', magic, 2))
                        payload = bytearray()
                        for cpu, data in slices:
                            entry = (cpu, 0, offset, len(data), 12) + ((0,) if wide else ())
                            directory.extend(struct.pack(endian + fields, *entry))
                            payload.extend(data.ljust(4096, b'\0'))
                            offset += 4096
                        data = directory.ljust(4096, b'\0') + payload
                        companion.write_bytes(data)
                        with self.subTest(endian=endian, wide=wide, floor=floor):
                            if floor == 15:
                                self.assertEqual(check_runtime_platform([companion], 'darwin-arm64'), (15, 0, 0))
                            else:
                                with self.assertRaisesRegex(ValueError, 'requires macOS 26.0'):
                                    check_runtime_platform([companion], 'darwin-arm64')
                        # Truncating the file inside the second slice must not
                        # let a valid first slice qualify the package.
                        companion.write_bytes(data[:8193])
                        with self.assertRaisesRegex(ValueError, 'invalid universal Mach-O slice'):
                            check_runtime_platform([companion], 'darwin-arm64')
            for data in (b'\xca\xfe\xba\xbe', struct.pack('>II', 0xcafebabe, 0),
                         struct.pack('>II', 0xcafebabe, 0xffffffff), b'\xfe\xed\xfa\xcf'):
                companion.write_bytes(data)
                with self.assertRaisesRegex(ValueError, 'Mach-O'):
                    check_runtime_platform([companion], 'darwin-arm64')

    def test_macos_inventory_binds_all_companions_and_patch_versions(self):
        def macho(version, command=0x32, platform=1):
            return struct.pack('<IIIIIIII', 0xfeedfacf, 0x100000c, 0, 6, 1, 24, 0, 0) + struct.pack('<IIIIII', command, 24, platform, version, 0, 0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'vork').write_bytes(macho(11 << 16))
            (root / 'vork-slang-filesystem').write_bytes(macho(15 << 16))
            library = root / 'lib.dylib'
            library.write_bytes(macho(15 << 16))
            (root / 'alias.dylib').symlink_to('lib.dylib')
            (root / 'resource').write_text('not a binary')
            manifest = macos_manifest(root)
            self.assertEqual(len(manifest['files']), 4)
            self.assertEqual(manifest['minimum_macos'], '15.0.0')
            self.assertEqual(manifest['maximum_minos'], '15.0.0')
            (root / 'macos-runtime.json').write_text(json.dumps(manifest))
            verify_macos_manifest(root)
            library.write_bytes(macho(14 << 16))
            with self.assertRaisesRegex(ValueError, 'does not match'):
                verify_macos_manifest(root)
            library.write_bytes(macho((15 << 16) + 1))
            with self.assertRaisesRegex(ValueError, 'requires macOS 15.0.1'):
                macos_manifest(root)
            library.write_bytes(macho(15 << 16, platform=2))
            with self.assertRaisesRegex(ValueError, 'non-macOS'):
                macos_manifest(root)
            library.write_bytes(macho(15 << 16, command=0x1b))
            with self.assertRaisesRegex(ValueError, 'no deployment target'):
                macos_manifest(root)

    def test_shader_bundle_excludes_device_artifacts_and_checks_binary(self):
        with tempfile.TemporaryDirectory(prefix='vork-shader-package-') as tmp:
            root = Path(tmp)
            binary = root / 'vork'
            # Include unrelated retained strings matching the portable catalogue regex;
            # portable_catalogue() must trust the SHA-256-bound vork-build.json, not scan bytes.
            noise = b'vork-portable-catalogue-v1/' + b'f' * 64 + b'/'
            binary.write_bytes(b'binary' + CATALOGUE + noise)
            stamp_build_receipt(binary)
            cache = root / 'cache'
            cache.mkdir()
            shader = 'a' * 64 + '.slang-variant-v1.entry'
            (cache / shader).write_bytes(envelope(shader))
            (cache / ('b' * 64 + '.pipeline-v1.entry')).write_bytes(b'driver')
            (cache / ('c' * 64 + '.slang-input-v1.entry')).write_bytes(b'host paths')
            closed = 'd' * 64 + '.slang-closed-input-v1.entry'
            (cache / closed).write_bytes(envelope(closed))
            stages = [str(i) * 64 + f'.path-stage-v{i}.entry' for i in (1, 2)]
            for stage in stages:
                (cache / stage).write_bytes(envelope(stage))
            export(binary, [cache], root / 'bundle')
            package(binary, root / 'bundle', root / 'shaders')
            self.assertEqual(sorted(p.name for p in (root / 'shaders').iterdir()), sorted([name + '.xz' for name in [shader, closed, *stages]] + ['manifest.json']))
            self.assertEqual(lzma.decompress((root / 'shaders' / (shader + '.xz')).read_bytes()), envelope(shader))
            # A bundle beside a packaged binary is read back as a store is.
            export(binary, [root / 'shaders'], root / 'again')
            self.assertEqual((root / 'again' / (shader + '.xz')).read_bytes(), (root / 'shaders' / (shader + '.xz')).read_bytes())
            # Modifying the binary without updating vork-build.json must be rejected.
            binary.write_bytes(b'other binary' + CATALOGUE)
            with self.assertRaisesRegex(ValueError, 'does not match'):
                package(binary, root / 'bundle', root / 'stale-receipt')
            stamp_build_receipt(binary)
            package(binary, root / 'bundle', root / 'relinked')
            binary.write_bytes(b'other binary' + CATALOGUE.replace(b'a' * 64, b'b' * 64))
            stamp_build_receipt(binary, CATALOGUE.replace(b'a' * 64, b'b' * 64).decode())
            with self.assertRaisesRegex(ValueError, 'different portable catalogue'):
                package(binary, root / 'bundle', root / 'wrong')
            binary.write_bytes(b'binary' + CATALOGUE)
            stamp_build_receipt(binary)
            (root / 'bundle' / (shader + '.xz')).write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'invalid shader bundle entry'):
                package(binary, root / 'bundle', root / 'corrupt')
            # Without vork-build.json, portable_catalogue() queries `release-cache-inputs --portable`.
            if os.name != 'nt':
                cli_dir = root / 'cli-only'
                cli_dir.mkdir()
                cli_bin = cli_dir / 'vork'
                cli_bin.write_text(
                    f'#!{sys.executable}\n'
                    f'# {CATALOGUE.decode()} {noise.decode()}\n'
                    'import json, sys\n'
                    'assert sys.argv[1:] == ["release-cache-inputs", "--portable"]\n'
                    f'print(json.dumps({{"portable": {CATALOGUE.decode()!r}, "native_protocol": "v2"}}))\n'
                )
                cli_bin.chmod(0o755)
                self.assertEqual(portable_catalogue(cli_bin), CATALOGUE.decode())
                # Pre-#5276 binaries lack `--portable` and exit 2; fall back to unique embedded literal.
                legacy_bin = cli_dir / 'vork-legacy'
                legacy_bin.write_text(
                    f'#!{sys.executable}\n'
                    f'# {CATALOGUE.decode()}\n'
                    'import sys\n'
                    'sys.stderr.write("error: unexpected argument \'--portable\' found\\n")\n'
                    'sys.exit(2)\n'
                )
                legacy_bin.chmod(0o755)
                self.assertEqual(portable_catalogue(legacy_bin), CATALOGUE.decode())
                # Non-usage failures must still fail loudly instead of scanning.
                broken_bin = cli_dir / 'vork-broken'
                broken_bin.write_text(
                    f'#!{sys.executable}\n'
                    f'# {CATALOGUE.decode()}\n'
                    'import sys\n'
                    'sys.exit(1)\n'
                )
                broken_bin.chmod(0o755)
                with self.assertRaisesRegex(ValueError, 'expected portable_catalogue'):
                    portable_catalogue(broken_bin)


    def test_corrupt_cache_envelopes_fail_before_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); binary=root/'vork'; binary.write_bytes(b'binary' + CATALOGUE)
            cache=root/'cache'; cache.mkdir()
            name='a'*64+'.slang-variant-v1.entry'
            for index,data in enumerate((b'x'*64, envelope(name)[:-1]+b'!', b'x'*32, b'')):
                (cache/name).write_bytes(data)
                output=root/str(index)
                with self.assertRaisesRegex(ValueError,'corrupt shader artifact'):
                    export(binary,[cache],output)
                self.assertFalse(output.exists())


    def test_operator_finalization_and_notary_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / 'vork'
            binary.write_bytes(b'signed fixture' + CATALOGUE)
            stamp_build_receipt(binary)
            payload = root / 'data'
            payload.write_bytes(b'original resource')
            archive = root / 'vork-test-darwin-arm64.tar.gz'
            with tarfile.open(archive, 'w:gz') as tar:
                for path in (binary, payload):
                    tar.add(path, arcname=path.name)
            original = archive.read_bytes()
            (root / 'package-build.json').write_text(json.dumps({
                'run_id': 'fixture', 'archive_sha256': hashlib.sha256(original).hexdigest()}))
            cache = root / 'cache'
            cache.mkdir()
            blob = 'a' * 64 + '.pipeline-v3.entry'
            ledger = 'a' * 64 + '.pipeline-keys-v3.entry'
            portable = 'b' * 64 + '.slang-variant-v1.entry'
            (cache / blob).write_bytes(envelope(blob))
            (cache / ledger).write_bytes(envelope(ledger, (cache / blob).read_bytes()[:32] + bytes(32)))
            (cache / portable).write_bytes(envelope(portable))
            seed, = write_pipeline_seeds(binary, cache, root / 'seeds')
            output = root / 'output'
            key, asset, sha, expanded = pack_native_seed_archive([seed], output, 'darwin-arm64')
            self.assertEqual(key, 'a' * 64)
            self.assertEqual(asset.name, f'vork-native-{sha}.tar.gz')
            self.assertEqual(expanded, seed.stat().st_size)
            self.assertEqual(list(verify_native_seed_asset(asset, key, 'darwin-arm64')), [seed.name])

            queued_blob = blob.replace('.pipeline-v3.', '.queued-path.pipeline-v3.')
            queued_ledger = ledger.replace('.pipeline-keys-v3.', '.queued-path.pipeline-keys-v3.')
            (cache / queued_blob).write_bytes(envelope(queued_blob))
            (cache / queued_ledger).write_bytes(
                envelope(queued_ledger, (cache / queued_blob).read_bytes()[:32]))
            pair = write_pipeline_seeds(binary, cache, root / 'paired-seeds')
            pair_output = root / 'paired-output'
            key, pair_asset, pair_sha, pair_expanded = pack_native_seed_archive(pair, pair_output, 'darwin-arm64')
            self.assertEqual(pair_asset.name, f'vork-native-{pair_sha}.tar.gz')
            self.assertEqual(pair_expanded, sum(p.stat().st_size for p in pair))
            self.assertEqual(verify_native_seed_asset(pair_asset, key, 'darwin-arm64'),
                             {donor.name: hashlib.sha256(donor.read_bytes()).hexdigest() for donor in pair})
            bad_member = pair[-1]
            contents = bad_member.read_bytes()
            header_end = 36 + int.from_bytes(contents[32:36], 'little')
            manifest = contents[36:header_end].replace(b'"version":3', b'"version":3.0')
            bad_pair = root / 'bad-pair'
            shutil.copytree(pair[0].parent, bad_pair)
            bad = bad_pair / Path(bad_member.name).name
            bad.write_bytes(seed_bytes(manifest, contents[header_end:]))
            with self.assertRaisesRegex(ValueError, 'integer 3: ' + bad.name):
                pack_native_seed_archive(list(bad_pair.iterdir()), pair_output, 'darwin-arm64')

    def test_release_rejects_short_and_wrong_source_commits(self):
        version = tomllib.loads((ROOT / 'Cargo.toml').read_text())['workspace']['package']['version']
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        for identity in (commit[:12], commit[:12] + ('0' if commit[12] != '0' else '1') + commit[13:]):
            with self.subTest(identity=identity), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); binary = root / 'vork'
                write_executable(binary, f"print('vork {version} (commit {identity}; API v2)')\n")
                result = run_release_fixture('package-release',
                    '--binary', str(binary), '--platform', 'linux-x64', '--output', str(root / 'out'),
                    '--slang-toolchain', str(root / 'slang'), '--oidn-toolchain', str(root / 'oidn'), '--take-io', str(root / 'take-io'),
                    capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('does not match full source commit', result.stderr)
                self.assertFalse((root / 'out').exists())


    def test_notice_matches_shipped_dependencies(self):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/generate-notice'), '--check'],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_filmic_ships_beside_executable(self):
        with tempfile.TemporaryDirectory(prefix='vork-package-test-') as tmp:
            root = Path(tmp)

            def write(path, text='fixture', executable=False):
                path.parent.mkdir(parents=True, exist_ok=True)
                if executable:
                    write_executable(path, text)
                else:
                    path.write_text(text)

            version = tomllib.loads((ROOT / 'Cargo.toml').read_text())['workspace']['package']['version']
            commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
            library_files = [
                'libraries/blender/filmic.exr',
                'libraries/std/delivery/previs.json',
                'libraries/std/fragments/studio.json',
                'libraries/std/profiles/final.json',
                'libraries/std/profiles/path.json',
                'libraries/std/profiles/previs.json',
            ]
            write(root / 'vork', '# ' + CATALOGUE.decode() + '\nimport sys\nif sys.argv[1:] == ["release-library-inputs"]:\n'
                  f'    print({json.dumps(library_files)!r})\nelse:\n'
                  f"    print('vork {version} (commit {commit}; API v2)')\n", True)
            write(root / 'vork-slang-filesystem', 'raise SystemExit(0)\n', True)
            for name in LINUX_MEDIA:
                write(root / 'vork-media' / name)
            messages = root / 'cargo.jsonl'
            write(messages, json.dumps({
                'reason': 'build-script-executed',
                'package_id': 'path+file:///src/crates/vork-render#0.6.2',
                'env': [
                    ['VORK_NATIVE_FOOTAGE_READER', 'nvdec:63'],
                    ['VORK_PORTABLE_CATALOGUE', 'a' * 64],
                    ['VORK_NATIVE_CATALOGUE_PROTOCOL', 'v2'],
                ],
            }) + '\n')
            build_receipt = root / 'vork-build.json'
            subprocess.run([sys.executable, str(ROOT / 'scripts/linux-build-receipt.py'),
                            '--requirements', str(ROOT / 'dist/linux-build.json'),
                            str(messages), str(root / 'vork'), str(build_receipt)], check=True)
            self.assertEqual(json.loads(build_receipt.read_text()), {
                'binary_sha256': hashlib.sha256((root / 'vork').read_bytes()).hexdigest(),
                'native_catalogue_protocol': 'v2',
                'native_footage_reader': 'nvdec:63',
                'portable_catalogue': CATALOGUE.decode(),
            })
            slang = root / 'slang'
            pin = json.loads((ROOT / 'dist/slang.json').read_text())['version']
            write(slang / 'bin/slangc', '#!/usr/bin/env python3\nimport slang_admission\n', True)
            native = b'\x7fELF' + pin.encode()
            write_executable(slang / 'bin/slangc.real', native)
            write_executable(slang / 'bin/slang-codegen', native)
            for name in ['LICENSE', 'LICENSES/fixture', 'third-party-notices/fixture',
                         'lib/libslang-compiler.so.fixture', 'lib/libslang-glsl-module-fixture.so',
                         'lib/libslang-glslang-fixture.so', 'lib/slang-standard-module-fixture']:
                write(slang / name)
            oidn = root / 'oidn'
            pin = json.loads((ROOT / 'dist/oidn.json').read_text())
            write(oidn / 'vork-oidn.json', json.dumps({'version': pin['version'], 'platform': 'linux-x64',
                  'sha256': pin['archives']['linux-x64']['sha256']}))
            for name in ['doc/LICENSE.txt', 'doc/third-party-programs.txt', 'lib/libOpenImageDenoise.so.2', 'bin/fixture']:
                write(oidn / name)
            cache = root / 'cache'
            cache.mkdir()
            shader = 'a' * 64 + '.slang-variant-v1.entry'
            (cache / shader).write_bytes(envelope(shader))
            export(root / 'vork', [cache], root / 'shaders')
            blob = 'b' * 64 + '.pipeline-v3.entry'
            ledger = 'b' * 64 + '.pipeline-keys-v3.entry'
            (cache / blob).write_bytes(envelope(blob, b'native fixture'))
            (cache / ledger).write_bytes(envelope(ledger, (cache / blob).read_bytes()[:32] + bytes(range(32))))
            path_blob = 'b' * 64 + '.queued-path.pipeline-v3.entry'
            path_ledger = 'b' * 64 + '.queued-path.pipeline-keys-v3.entry'
            (cache / path_blob).write_bytes(envelope(path_blob, b'path fixture'))
            (cache / path_ledger).write_bytes(envelope(path_ledger, (cache / path_blob).read_bytes()[:32] + bytes(32)))
            seed, path_seed = write_pipeline_seeds(root / 'vork', cache, root / 'shaders/pipeline-seeds')
            packed = root / 'packed'
            key, asset, sha, _ = pack_native_seed_archive([seed, path_seed], packed, 'linux-x64')
            self.assertEqual(key, 'b' * 64)
            self.assertEqual(asset.name, f'vork-native-{sha}.tar.gz')
            expected = {snapshot.name: hashlib.sha256(snapshot.read_bytes()).hexdigest()
                        for snapshot in (seed, path_seed)}
            self.assertEqual(verify_native_seed_asset(asset, key, 'linux-x64'), expected)
            # Recreate sidecars with different filesystem metadata; archive digest stays reproducible.
            contents = seed.read_bytes()
            seed.unlink()
            seed.write_bytes(contents)
            seed.chmod(0o600)
            _, asset_again, sha_again, _ = pack_native_seed_archive([seed, path_seed], packed, 'linux-x64')
            self.assertEqual((asset_again.name, sha_again), (asset.name, sha))
            with self.assertRaisesRegex(ValueError, 'missing queued-path'):
                pack_native_seed_archive([seed], packed, 'linux-x64')
            duplicate = seed.with_name('d' * 64 + '.pipeline-v3.vorkseed')
            shutil.copyfile(seed, duplicate)
            second_path = path_seed.with_name('d' * 64 + '.queued-path.pipeline-v3.vorkseed')
            shutil.copyfile(path_seed, second_path)
            with self.assertRaisesRegex(ValueError, 'name and inventory disagree'):
                pack_native_seed_archive([duplicate, second_path], packed, 'linux-x64')
            duplicate.unlink()
            second_path.unlink()
            data = path_seed.read_bytes()
            header_size = int.from_bytes(data[32:36], 'little')
            manifest = json.loads(data[36:36 + header_size])
            self.assertEqual([name for name, _ in manifest['entries']], [path_ledger, path_blob])
            wrong = seed.with_name('d' * 64 + '.pipeline-v3.vorkseed')
            seed.rename(wrong)
            with self.assertRaisesRegex(ValueError, 'name and inventory disagree'):
                package_pipeline_seeds(root / 'shaders', root)
            wrong.rename(seed)
            take_io = root / f'vork-take-io-{version}-linux-x64.tar.gz'
            helper_bytes = take_io_fixture(take_io, version)
            arguments = ['--binary', str(root / 'vork'),
                       '--platform', 'linux-x64', '--output', str(root / 'out'),
                       '--slang-toolchain', str(slang), '--oidn-toolchain', str(oidn), '--take-io', str(take_io)]
            saved_receipt = build_receipt.rename(root / 'receipt.saved')
            missing_receipt = run_release_fixture('package-release', *arguments, capture_output=True, text=True)
            self.assertNotEqual(missing_receipt.returncode, 0)
            self.assertIn('requires a build receipt', missing_receipt.stderr)
            saved_receipt.rename(build_receipt)
            # A malformed optional member cannot produce a partial Linux download.
            optional_arguments = arguments.copy()
            optional_output = root / 'optional-out'
            optional_arguments[optional_arguments.index('--output') + 1] = str(optional_output)
            try:
                path_seed.write_bytes(seed_bytes(b'null', data[36 + header_size:]))
                optional = run_release_fixture('package-release', *optional_arguments,
                                               capture_output=True, text=True, check=True)
            finally:
                path_seed.write_bytes(data)
            warnings = [line for line in optional.stderr.splitlines() if line.startswith('warning: skipping optional')]
            self.assertEqual(len(warnings), 1)
            self.assertIn(path_seed.name, warnings[0])
            self.assertEqual(list(optional_output.glob('vork-seed-*')), [])
            with tarfile.open(next(optional_output.glob('*-linux-x64.tar.gz'))) as seedless:
                self.assertFalse(any(name.endswith('.vorkseed') for name in seedless.getnames()))
            reader = root / f'vork-usd-{version}-linux-x64.tar.gz'
            reader.write_bytes(b'USD component fixture')
            run_release_fixture('package-release', *arguments, '--usd', str(reader), check=True)
            packaged_reader = root / 'out/usd' / reader.name
            self.assertEqual(packaged_reader.read_bytes(), reader.read_bytes())
            checksum = hashlib.sha256(reader.read_bytes()).hexdigest()
            self.assertEqual((packaged_reader.parent / 'SHA256SUMS').read_text(), f'{checksum}  {reader.name}\n')
            archive = next((root / 'out').glob('*-linux-x64.tar.gz'))
            # The .tar.xz is the same tar stream, and both are in SHA256SUMS.
            compact = archive.with_name(archive.name.removesuffix('.gz') + '.xz')
            self.assertEqual(lzma.decompress(compact.read_bytes()), gzip.decompress(archive.read_bytes()))
            self.assertEqual({row.split('  ')[1]: row.split('  ')[0] for row in (root / 'out/SHA256SUMS').read_text().splitlines()},
                             {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / 'out').glob('*.tar.*')})
            with tarfile.open(archive) as package:
                for comparison in ('birds', 'vs-eevee'):
                    directory = ROOT / 'benchmarks' / comparison
                    paths = [directory / 'README.md', *sorted((directory / 'measurements').glob('*.json'))]
                    for path in paths:
                        self.assertEqual(package.extractfile(path.relative_to(ROOT).as_posix()).read(), path.read_bytes())
                self.assertIn('vork', package.getnames())
                self.assertEqual(package.extractfile('vork-build.json').read(), build_receipt.read_bytes())
                for name in ('SKILL.md', 'references/shot.md', 'references/assets.md'):
                    skill = 'skills/vork/' + name
                    self.assertEqual(package.extractfile(skill).read(), (ROOT / skill).read_bytes())
                for snapshot in (seed, path_seed):
                    self.assertEqual(package.extractfile('shaders/pipeline-seeds/' + snapshot.name).read(),
                                     snapshot.read_bytes())
                self.assertIn('vork-slang-filesystem', package.getnames())
                self.assertEqual(package.extractfile('slang/bin/slangc').read(), native)
                self.assertNotIn('slang/bin/slangc.real', package.getnames())
                self.assertEqual(package.extractfile('vork-take-io').read(), helper_bytes)
                self.assertEqual(package.getmember('vork-take-io').mode, 0o755)
                self.assertIn('take-io/licenses/alembic.txt', package.getnames())
                sdk_metadata = json.loads(package.extractfile('sdk/package.json').read())
                self.assertEqual(sdk_metadata['exports'], {
                    '.': {'types': './index.d.ts', 'import': './index.js'},
                    './scene.schema.json': './scene.schema.json',
                })
                self.assertEqual(sdk_metadata['engines'],
                                 json.loads((ROOT / 'packages/ts/package.json').read_text())['engines'])
                builder = package.extractfile('python/vork/fluid.py').read()
                self.assertEqual(builder, (ROOT / 'packages/python/vork/fluid.py').read_bytes())
                namespace = {}
                exec(compile(builder, 'fluid.py', 'exec'), namespace)
                self.assertTrue(callable(namespace['build']))
                for path in ('sdk/index.js', 'sdk/index.d.ts', 'sdk/scene.schema.json'):
                    self.assertIn(path, package.getnames())
                expected = {line for line in (ROOT / 'dist/example-payload.txt').read_text().splitlines()
                            if line and not line.startswith('#')}
                actual = {entry.name for entry in package.getmembers()
                          if entry.isfile() and entry.name.startswith(('examples/', 'skills/'))}
                self.assertEqual(actual, expected)
                self.assertNotIn('examples/murmuration/scene.json', actual) # export-example-absent: asserts private scene is excluded
                for shot in json.loads((ROOT / 'dist/example-shots.json').read_text()):
                    self.assertIn(shot['path'], actual)
                    if 'external_source' not in shot and shot['profile'] is not None:
                        self.assertIn(shot['profile'], actual)
                for path in ('LICENSE', 'sdk/LICENSE', 'python/LICENSE'):
                    self.assertEqual(package.extractfile(path).read(), (ROOT / 'LICENSE').read_bytes())
                self.assertNotIn('LICENSE-MIT', package.getnames())
                self.assertNotIn('LICENSE-APACHE', package.getnames())
                self.assertFalse(any(p.startswith('integrations/') for p in package.getnames()))
                self.assertEqual(lzma.decompress(package.extractfile('shaders/' + shader + '.xz').read()), envelope(shader))
                path = 'libraries/blender/filmic.exr'
                self.assertEqual(package.extractfile(path).read(), (ROOT / path).read_bytes())
                self.assertNotIn('libraries/std/agx.exr', package.getnames())
                tree = root / 'tree'
                package.extractall(tree, filter='data')
            self.assertEqual(json.loads((tree / 'vork-release.json').read_text())['library_inputs'], library_files)
            # The continuous build gate and archive preflight pack the same staged inputs.
            shutil.copy2(tree / 'vork-take-io', root / 'vork-take-io')
            shutil.copytree(tree / 'take-io', root / 'take-io')
            binary_report = root / 'binary-size.json'
            archive_report = root / 'archive-size.json'
            run_release_fixture('check-package-sizes', '--binary', root / 'vork', '--shaders', root / 'shaders',
                                '--slang-toolchain', slang, '--oidn-toolchain', oidn, '--json', binary_report,
                                check=True)
            run_release_fixture('check-package-sizes', '--archive', archive, '--json', archive_report, check=True)
            binary_size = json.loads(binary_report.read_text())
            archive_size = json.loads(archive_report.read_text())
            for key in ('engine_bytes', 'runtime_bytes', 'uncompressed_breakdown'):
                self.assertEqual(binary_size[key], archive_size[key])
            # An extracted target need not be runnable on the registry assembler's host.
            (tree / 'vork').chmod(0o644)
            runtime = registry_runtime(tree, 'linux-x64')
            self.assertIn('vork-release.json', runtime)
            for name in LINUX_MEDIA:
                self.assertIn('vork-media/' + name, runtime)
            for relative in library_files:
                self.assertEqual(runtime[relative].read_bytes(), (ROOT / relative).read_bytes())
            self.assertNotIn('libraries/std/profiles/realtime.json', runtime)
            self.assertTrue({'vork', 'vork-slang-filesystem', 'vork-take-io', 'take-io/dependencies.json',
                             'vork-build.json', 'LICENSE', 'NOTICE', path,
                             'shaders/' + shader + '.xz'}.issubset(runtime))
            self.assertFalse(any(name == 'README.md' or name.startswith(
                ('benchmarks/', 'examples/', 'skills/', 'sdk/', 'python/')) for name in runtime))
            lut = tree / path
            lut_bytes = lut.read_bytes()
            lut.unlink()
            try:
                with self.assertRaisesRegex(ValueError, r'missing regular file libraries/blender/filmic\.exr'):
                    registry_runtime(tree, 'linux-x64')
            finally:
                lut.write_bytes(lut_bytes)
            undeclared = lut.with_name('undeclared.exr')
            undeclared.touch()
            try:
                with self.assertRaisesRegex(ValueError, r'unexpected release content: libraries/blender/undeclared\.exr'):
                    registry_runtime(tree, 'linux-x64')
            finally:
                undeclared.unlink()
            (tree / 'benchmarks/undeclared.md').touch()
            with self.assertRaisesRegex(ValueError, 'unexpected release content: benchmarks/undeclared.md'):
                registry_runtime(tree, 'linux-x64')
            # A hosted job must never silently produce a cold archive.
            shutil.rmtree(root / 'shaders')
            missing = run_release_fixture('package-release',
                '--binary', str(root / 'vork'), '--platform', 'linux-x64', '--output', str(root / 'missing'),
                '--slang-toolchain', str(slang), '--oidn-toolchain', str(oidn), '--take-io', str(take_io), capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn('portable shaders are required', missing.stderr)
            self.assertIn(hashlib.sha256(archive.read_bytes()).hexdigest(),
                          (root / 'out/SHA256SUMS').read_text())


if __name__ == '__main__':
    unittest.main()
