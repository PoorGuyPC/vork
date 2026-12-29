"""Cache integrity tests; real compiler checks opt in with VORK_SLANGC."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import subprocess
import unittest
import zipfile

spec = importlib.util.spec_from_file_location('slang_cache', Path(__file__).with_name('slang-cache.py'))
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)


class CacheTests(unittest.TestCase):
    def test_restore_validates_all_outputs_before_publishing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); entry = root / 'entry.zip'
            outputs = [root / 'code', root / 'reflection']
            manifest = dict(key='request', files=[cache.digest(b'code'), cache.digest(b'layout')])
            def write_entry(layout):
                with zipfile.ZipFile(entry, 'w') as archive:
                    archive.writestr('0', b'code')
                    archive.writestr('1', layout)
                    archive.writestr('manifest.json', json.dumps(manifest))
            write_entry(b'layout')
            self.assertTrue(cache.restore(entry, outputs, 'request'))
            self.assertEqual([p.read_bytes() for p in outputs], [b'code', b'layout'])
            outputs[0].write_bytes(b'previous')
            write_entry(b'corrupt')
            self.assertFalse(cache.restore(entry, outputs, 'request'))
            self.assertEqual(outputs[0].read_bytes(), b'previous')
            self.assertFalse(cache.restore(entry, outputs, 'different-request'))

    def test_prune_counts_legacy_entries_and_preserves_unrecognized_directories(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            legacy = root / ('a' * 64)
            legacy.mkdir()
            payloads = [b'shader', b'reflection']
            for index, payload in enumerate(payloads):
                (legacy / str(index)).write_bytes(payload)
            manifest = legacy / 'manifest.json'
            manifest.write_text(json.dumps(dict(key=legacy.name, files=list(map(cache.digest, payloads)))))
            os.utime(manifest, (1, 1))
            zipped = root / ('b' * 64 + '.zip')
            zipped.write_bytes(b'newer archive')
            os.utime(zipped, (2, 2))
            unrelated = root / ('c' * 64)
            unrelated.mkdir()
            for name in ('0', '1', 'manifest.json'):
                (unrelated / name).write_bytes((legacy / name).read_bytes())

            budget = manifest.stat().st_size + sum(map(len, payloads))
            cache.prune(root, limit=budget)
            self.assertFalse(legacy.exists())
            self.assertTrue((root / (legacy.name + '.lock')).is_file())
            self.assertTrue(zipped.is_file())
            self.assertTrue(unrelated.is_dir())


    @unittest.skipUnless(os.environ.get('VORK_SLANGC'), 'requires pinned Slang')
    def test_real_capture_shadowing_relocation_flags_and_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(); store = root / 'store'; compiler = Path(os.environ['VORK_SLANGC'])
            roots = [root / name for name in ('one', 'two spaces')]
            for work in roots:
                work.mkdir(); (work / 'include').mkdir(); (work / 'src').mkdir()
                (work / 'src/main.slang').write_text('import value;\nRWStructuredBuffer<uint> result;\n[numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID) { result[id.x]=answer(); }\n')
                (work / 'include/value.slang').write_text('uint answer() { return 7; }\n')
            def args(work, optimize='-O2'):
                return [str(work/'src/main.slang'), '-I', str(work/'src'), '-I', str(work/'include'), '-target', 'spirv', '-entry', 'main', '-stage', 'compute', optimize, '-o', str(work/'code.spv'), '-reflection-json', str(work/'layout.json'), '-depfile', str(work/'code.d')]
            one, two = roots
            self.assertEqual(cache.run(store, compiler, args(one)), 0)
            clean = (one/'code.spv').read_bytes()
            self.assertEqual(cache.run(store, compiler, args(two)), 0)
            events = lambda: [json.loads(line) for line in (store/'events.jsonl').read_text().splitlines()]
            self.assertEqual([e['event'] for e in events()], ['miss', 'hit'])
            self.assertEqual(clean, (two/'code.spv').read_bytes())
            deps = (two/'code.d').read_text().replace('\\ ', ' ')
            self.assertIn(str(two/'include/value.slang'), deps)
            self.assertNotIn(str(one), deps)
            cached_reflection = (two/'layout.json').read_bytes()
            subprocess.run([str(compiler), *args(two)], check=True)
            self.assertEqual(clean, (two/'code.spv').read_bytes())
            self.assertEqual(cached_reflection, (two/'layout.json').read_bytes())
            (store / (events()[-1]['key'] + '.zip')).write_bytes(b'bad')
            self.assertEqual(cache.run(store, compiler, args(two)), 0)
            self.assertEqual(events()[-1]['event'], 'miss')
            self.assertEqual(clean, (two/'code.spv').read_bytes())
            (two/'src/value.slang').write_text('uint answer() { return 9; }\n')
            self.assertEqual(cache.run(store, compiler, args(two)), 0)
            self.assertEqual(events()[-1]['event'], 'miss')
            self.assertNotEqual(clean, (two/'code.spv').read_bytes())
            self.assertEqual(cache.run(store, compiler, args(two, '-O0')), 0)
            self.assertEqual(events()[-1]['event'], 'miss')
            metal = args(two)
            metal[metal.index('spirv')] = 'metal'
            metal += ['-line-directive-mode', 'none']
            self.assertEqual(cache.run(store, compiler, metal), 0)
            expected = [(two/name).read_bytes() for name in ('code.spv','layout.json')]
            self.assertEqual(cache.run(store, compiler, metal), 0)
            self.assertEqual(events()[-1]['event'], 'hit')
            subprocess.run([str(compiler), *metal], check=True)
            self.assertEqual(expected, [(two/name).read_bytes() for name in ('code.spv','layout.json')])


if __name__ == '__main__':
    unittest.main()
