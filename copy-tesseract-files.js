import fs from 'fs';
import { fileURLToPath } from 'url';
import path from 'path';
import { createRequire } from 'module';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const packageRoot = __dirname;

// Resolve the core from Tesseract's dependency tree, including nested/pnpm layouts.
const require = createRequire(import.meta.url);
const tesseractManifest = require.resolve('tesseract.js/package.json');
const tesseractJsPath = path.dirname(tesseractManifest);
const tesseractRequire = createRequire(tesseractManifest);
const tesseractCorePath = path.dirname(tesseractRequire.resolve('tesseract.js-core/package.json'));
fs.accessSync(path.join(packageRoot, 'public', 'model', 'mrz.traineddata.gz'));

const dest = path.join(packageRoot, 'public', 'tesseract');
fs.mkdirSync(dest, { recursive: true });

const files = [
  [path.join(tesseractJsPath, 'dist', 'worker.min.js'), 'worker.min.js'],
];

for (const name of ['tesseract-core-simd-lstm.wasm.js', 'tesseract-core-simd.wasm.js', 'tesseract-core-lstm.wasm.js', 'tesseract-core.wasm.js']) {
  files.push([path.join(tesseractCorePath, name), name]);
}

// Fail before copying if any runtime file is missing; never ship a partial set.
for (const [src] of files) fs.accessSync(src);
for (const [src, name] of files) {
  const destPath = path.join(dest, name);
  fs.copyFileSync(src, destPath);
  console.log(`Copied ${name}`);
}
