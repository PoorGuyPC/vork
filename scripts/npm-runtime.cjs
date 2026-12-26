// The native package and its exact-version engine dependency may be hoisted
// independently. Place the signed executable beside its runtime libraries.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const meta = require('./package.json');
const file = process.platform === 'win32' ? 'vork.exe' : 'vork';
const target = path.join(__dirname, 'runtime', file);
function install() {
  const engine = meta.name + '-engine';
  const fail = reason => {
    throw new Error(reason + '. Reinstall ' + meta.name + '@' + meta.version +
      ' with its matching ' + engine + ' dependency.');
  };
  let root;
  try {
    root = path.dirname(require.resolve(engine + '/package.json'));
  } catch {
    fail('Missing ' + engine);
  }
  const version = require(path.join(root, 'package.json')).version;
  if (version !== meta.version) fail('Expected ' + engine + '@' + meta.version + ', found ' + version);
  const source = path.join(root, file);
  if (!fs.statSync(source, {throwIfNoEntry: false})?.isFile()) fail('Missing ' + source);
  if (meta.vorkMedia) {
    const media = path.join(path.dirname(target), 'vork-media');
    const validate = dir => {
      for (const [name, bytes] of Object.entries(meta.vorkMedia)) {
        const entry = path.join(dir, name);
        const stat = fs.statSync(entry, {throwIfNoEntry: false});
        if (!stat?.isFile() || stat.size !== bytes) fail('Missing or incomplete media file ' + entry);
      }
    };
    // Publish a complete directory before the executable, even on concurrent
    // first launches with lifecycle scripts disabled.
    if (!fs.existsSync(media)) {
      const from = path.join(root, 'vork-media');
      validate(from);
      const scratch = fs.mkdtempSync(media + '-');
      try {
        fs.cpSync(from, scratch, {recursive: true});
        try {
          fs.renameSync(scratch, media);
        } catch (error) {
          if (!fs.existsSync(media)) throw error;
        }
      } finally {
        fs.rmSync(scratch, {recursive: true, force: true});
      }
    }
    validate(media);
  }
  if (fs.existsSync(target)) return target;
  const windows = process.platform === 'win32';
  const installer = path.join(__dirname, windows ? 'install.ps1' : 'install.sh');
  const args = windows
    ? ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', installer, '-NpmEngine', source, '-RuntimeDirectory', path.dirname(target)]
    : [installer, '--npm-engine', source, path.dirname(target)];
  require('node:child_process').execFileSync(windows ? 'powershell.exe' : 'sh', args, {stdio: ['inherit', 'inherit', 'pipe']});
  return target;
}
module.exports = install;
if (require.main === module) install();
