import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, symlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { createRequire } from 'node:module';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const temp = mkdtempSync(join(tmpdir(), 'web-mrz-package-'));
const require = createRequire(import.meta.url);
function run(command, args, cwd = root) {
  const result = spawnSync(command, args, { cwd, encoding: 'utf8' });
  if (result.status !== 0) throw new Error(result.error?.message ?? result.stderr + result.stdout);
  return result.stdout;
}

try {
  // Runs prepack, including tests and a clean build, then checks the actual artifact.
  run('npm', ['run', 'prepack']);
  const [pack] = JSON.parse(run('npm', ['pack', '--ignore-scripts', '--json', '--pack-destination', temp]));
  const paths = new Set(pack.files.map(({ path }) => path));
  for (const path of ['dist/index.d.ts', 'dist/main.d.ts', 'dist/parsers.d.ts', 'dist/parsers.js', 'dist/web-mrz-reader.js',
    'public/model/mrz.traineddata.gz', 'public/tesseract/worker.min.js', 'LICENSE']) assert.ok(paths.has(path), path);
  for (const name of ['tesseract-core-simd-lstm.wasm.js', 'tesseract-core-simd.wasm.js', 'tesseract-core-lstm.wasm.js', 'tesseract-core.wasm.js']) {
    assert.ok(paths.has(`public/tesseract/${name}`), name);
  }
  assert.ok(![...paths].some((path) => path.startsWith('dist/model/') || path.startsWith('dist/tesseract/')));
  assert.ok(pack.unpackedSize < 20_000_000, 'runtime assets must not be duplicated');
  run('tar', ['-xzf', join(temp, pack.filename), '-C', temp]);
  const pkg = join(temp, 'package');
  // No dependencies installed here: parsing must not load Tesseract or browser APIs.
  run(process.execPath, ['--input-type=module', '-e', `
    import assert from 'node:assert/strict';
    const { parseMrz } = await import('web-mrz-reader/parsers');
    const result = parseMrz('P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<\\nL898902C36UTO7408122F1204159ZE184226B<<<<<10');
    assert.equal(result.Validation.isValid, true);
    assert.equal(result['Personal Number'], 'ZE184226B');
  `], pkg);
  // Provide the installed peer to check the main export as a real package consumer.
  mkdirSync(join(pkg, 'node_modules'));
  symlinkSync(dirname(require.resolve('tesseract.js/package.json')), join(pkg, 'node_modules/tesseract.js'), 'dir');
  run(process.execPath, ['--input-type=module', '-e', `
    import assert from 'node:assert/strict';
    const lib = await import('web-mrz-reader');
    assert.equal(typeof lib.initMRZReader, 'function');
    assert.equal(typeof lib.parseMrz, 'function');
  `], pkg);
  const manifest = JSON.parse(readFileSync(join(pkg, 'package.json'), 'utf8'));
  const lock = JSON.parse(readFileSync(join(root, 'package-lock.json'), 'utf8'));
  assert.equal(lock.version, manifest.version);
  assert.deepEqual(lock.packages[''].peerDependencies, manifest.peerDependencies);
  console.log(`Package verified: ${pack.name}@${pack.version}, ${pack.size} bytes packed, ${pack.unpackedSize} bytes unpacked.`);
} finally {
  // Only the unique temporary directory created by this check is removed.
  rmSync(temp, { recursive: true, force: true });
}
