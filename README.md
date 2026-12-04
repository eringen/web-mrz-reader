# MRZ Reader

A browser-based MRZ (Machine Readable Zone) reader that uses webcam capture and OCR to extract document data. Supports passports, ID cards, and travel documents. All processing happens client-side for privacy.

## Doc - Story
https://eringen.com/blog/browser-based-passport-mrz-reader-with-tesseract-js

## Try it
https://eringen.com/workbench/web-mrz-reader/

## npm
https://www.npmjs.com/package/web-mrz-reader

## React Wrapper
https://www.npmjs.com/package/web-mrz-reader-react

For React projects, use the official wrapper:
```bash
npm install web-mrz-reader-react
```
See [web-mrz-reader-react](https://github.com/eringen/web-mrz-reader-react) for docs.

## NPM User Guide

### 1. Install

```bash
npm install web-mrz-reader tesseract.js
```

### 2. Copy Static Assets

Copy the trained model and Tesseract runtime files into your project's public directory:

```bash
mkdir -p public/model public/tesseract

# MRZ-trained OCR model
cp node_modules/web-mrz-reader/public/model/mrz.traineddata.gz public/model/

# Tesseract.js worker and WASM cores
cp node_modules/web-mrz-reader/public/tesseract/* public/tesseract/
```

### 3. Add HTML

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>MRZ Reader</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: system-ui, -apple-system, sans-serif; background: #0a0a0a; color: #e0e0e0; min-height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 2rem 1rem; }
    h1 { font-size: 1.5rem; font-weight: 600; margin-bottom: 1.5rem; }
    #mrz-reader { width: 100%; max-width: 888px; }
    button { margin-top: 1.25rem; padding: 0.75rem 1.5rem; font-size: 0.95rem; font-weight: 500; color: #fff; background: #1a73e8; border: none; border-radius: 6px; cursor: pointer; }
    button:hover { background: #1557b0; }
    button:disabled { background: #333; color: #666; cursor: not-allowed; }
    #mrzOutput { margin-top: 1.25rem; font-family: monospace; font-size: 0.85rem; line-height: 1.6; white-space: pre-wrap; color: #4ade80; max-width: 888px; width: 100%; }
    #output { margin-top: 0.75rem; font-family: monospace; font-size: 0.8rem; line-height: 1.5; white-space: pre-wrap; color: #94a3b8; max-width: 888px; width: 100%; }
  </style>
</head>
<body>
  <h1>MRZ Reader</h1>
  <div id="mrz-reader"></div>
  <button id="cbutton">Capture &amp; Read MRZ</button>
  <p id="mrzOutput"></p>
  <p id="output"></p>
  <script type="module" src="./main.js"></script>
</body>
</html>
```

### 4. Add JavaScript

```js
import { initMRZReader } from 'web-mrz-reader';

const mrzReader = initMRZReader({
  container: '#mrz-reader',
  workerPath: '/tesseract/worker.min.js',
  corePath: '/tesseract/',
  langPath: '/model/',
  onResult: (result) => {
    if (!result) return;
    document.getElementById('mrzOutput').innerText = result.raw;
    document.getElementById('output').innerText = JSON.stringify(result.parsed, null, 2);
  },
  onError: (error) => {
    document.getElementById('output').innerText = error;
  },
});

document.getElementById('cbutton').addEventListener('click', async () => {
  const btn = document.getElementById('cbutton');
  btn.disabled = true;
  try {
    await mrzReader.capture();
  } finally {
    btn.disabled = false;
  }
});
```

### 5. Serve with a dev server

Using Vite:

```bash
npm install -D vite
npx vite
```

Open the URL, allow camera access, and click the capture button. A bundler such
as Vite resolves the npm imports in this example; a plain static server needs
bundled JavaScript or an import map.

### API Reference

```js
const mrzReader = initMRZReader({
  container: '#mrz-reader',       // CSS selector or HTMLElement (required)
  workerPath: '/tesseract/worker.min.js',  // path to tesseract worker
  corePath: '/tesseract/',        // path to tesseract WASM cores
  langPath: '/model/',            // path to mrz.traineddata.gz
  onResult: (result) => {},       // called when MRZ is detected
  onError: (error) => {},         // called on camera or OCR errors
});

await mrzReader.capture(); // capture frame and wait for OCR
mrzReader.reset();     // clear canvas
mrzReader.stop();      // stop camera stream
```

### Continuous scanning

For automatic reading, enable `autoScan`. A cropped scan region reduces the work
per frame; place all two or three MRZ lines inside the green guide:

```js
const reader = initMRZReader({
  container: '#mrz-reader',
  autoScan: true,
  scanIntervalMs: 100, // at most 10 automatic reads per second; use 0 for maximum throughput
  timeoutMs: 30000,   // stop and report an error if initialization or a capture stalls
  scanRegion: { left: 0.05, top: 0.55, width: 0.9, height: 0.35 },
  onResult: ({ parsed }) => console.log(parsed),
  onError: (message) => console.error(message),
});

reader.pauseScanning(); // keep the camera and warm OCR worker ready
reader.startScanning(); // resume on the next available frame
reader.reset();         // clear feedback and allow the same document to emit again
reader.stop();          // final cleanup: release camera/worker and remove reader UI
```

The dotted guide includes a green sweep while continuous scanning is ready and
active. It hides when paused, stopped, or the page is hidden, and uses a static
line when the browser requests reduced motion. The overlay is not included in
the OCR image.

`scanRegion` uses fractions of the visible preview (0–1); omit it to scan the
whole preview. The example processes 799 × 175 pixels instead of 888 × 500,
about 69% fewer pixels, without reducing the character scale. Portrait and
landscape cameras use the same crop shown in the preview.

Continuous scanning keeps one OCR job in flight, takes a fresh frame after it
finishes, and pauses while the tab is hidden. It emits results only when every
check digit passes and suppresses repeated identical results until `reset()` or
a different valid MRZ is read. Check digits detect some errors in protected fields;
they do not authenticate a document. **Names are not covered by check digits in
TD1, TD2, or TD3**, including the composite check. `Validation.isValid: true`
therefore does not verify the surname or given names. An OCR letter substitution
in a name can pass every check; the parser preserves the recognized spelling and
does not guess corrections. Verify names against the printed document before
using them. See [ICAO Doc 9303 Part 5, section 4.2.4](https://www.icao.int/sites/default/files/publications/DocSeries/9303_p5_cons_en.pdf#page=27)
for the TD1 fields included in each check. Manual captures retain the existing
validation diagnostics.

Live scanning defaults to text-only OCR for speed. Set `drawBoundingBoxes: true`
to request word geometry and draw boxes; manual captures still enable them by
default. The preview stays live while OCR runs. Actual throughput depends on
the device, lighting, focus, and MRZ size. Reinitializing the same container
cleans up its previous reader. After `stop()`, create a new instance to restart.
Timeouts also release the camera and any initialized worker. Late camera and
worker startup completions are cleaned up instead of restarting a stopped reader.

### Standalone Parsing (no camera)

If you already have MRZ text and just want to parse it:

```js
import { isMRZ, extractMRZData, parseMrz } from 'web-mrz-reader/parsers';

const text = 'P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<\nL898902C36UTO7408122F1204159ZE184226B<<<<<10';

if (isMRZ(text)) {
  const result = extractMRZData(text);
  console.log(result);
}

// Or parse directly if you know the format
const parsed = parseMrz(text);
console.log(parsed);
```

The `/parsers` entry point loads no camera or Tesseract code and also works in
Node.js. The original root exports remain available.

Parsing accepts compact input or the exact TD1/TD2/TD3 line layout, normalizes
case and horizontal whitespace, and preserves compound names. `isMRZ()` tests
the structure; inspect `parsed.Validation.isValid` for check-digit validity.
OCR extraction searches complete line groups among surrounding text and prefers
a candidate whose checks pass. It does not silently truncate oversized input.
`calculateCheckDigit()` returns `NaN` for characters outside `A-Z`, `0-9`, and `<`.
TD3 field positions and empty personal-number checks follow
[ICAO Doc 9303 Part 4](https://www.icao.int/publications/documents/9303_p4_cons_en.pdf).

---------------------

## Features

- Real-time webcam capture
- Custom-trained Tesseract model optimized for MRZ recognition
- Supports TD1 (ID cards), TD2 (travel documents), and TD3 (passports)
- Check digit validation for all formats
- Structured data extraction (name, document number, dates, etc.)
- Visual bounding box feedback on recognized text
- Fully client-side processing (no data leaves the browser)

## Tech Stack

- **TypeScript** - Strict mode, modular architecture
- **Vite** - Dev server and production bundler (handles TS natively)
- **Tesseract.js v5** - JavaScript OCR engine with WebAssembly (installed via npm)
- **Custom MRZ Model** - Trained specifically for MRZ text recognition
- **Web APIs** - MediaDevices, Canvas, Blob

## Project Structure

```
web-mrz-reader/
├── index.html              # Main HTML page
├── src/
│   ├── index.ts            # Package entry point
│   ├── main.ts             # initMRZReader function
│   ├── main.demo.ts        # Demo app entry point
│   ├── types.ts            # Interfaces: TD1/TD2/TD3 results, validation
│   ├── checkdigit.ts       # Check digit calculation and validation
│   └── parsers.ts          # MRZ parsing, extraction, format detection
├── tsconfig.json           # TypeScript configuration (strict mode)
├── vite.config.ts          # Vite library build config
├── package.json            # Dependencies and scripts
├── public/
│   ├── model/
│   │   └── mrz.traineddata.gz  # Custom Tesseract model for MRZ
│   └── tesseract/              # Tesseract.js runtime files (auto-copied)
└── model_training.md       # Guide for training an improved model
```

## Supported Formats

| Format | Document Type    | Structure              |
|--------|------------------|------------------------|
| TD1    | ID cards         | 3 lines x 30 chars     |
| TD2    | Travel documents | 2 lines x 36 chars     |
| TD3    | Passports        | 2 lines x 44 chars     |

## Extracted Data Fields

**All formats:** Nationality, Surname, Given Names, Document Number, Issuing Country, Date of Birth, Gender, Expiration Date, Validation (check digits)

**TD1 additionally:** Document Type, Optional Data 1, Optional Data 2

**TD2 additionally:** Document Type, Optional Data

**TD3 additionally:** Passport Number, Personal Number

## Local Development

```bash
nvm use
npm install
npm run dev
```

1. Open the local URL shown by Vite
2. Allow camera access when prompted
3. Position MRZ area within camera view
4. Fit all MRZ lines inside the green guide; reading starts automatically
5. View extracted data in JSON format

### Type Check

```bash
npm run typecheck
```

### Regression tests

```bash
npm test
```

The tests simulate camera frames and delayed worker operations to cover live
scanning, cancellation, initialization failures, duplicate results, and cropping.

### Production Build

```bash
npm run build
```

`dist/` contains the ES module library and TypeScript declarations, not a
standalone HTML application. `public/` is the single published location for the
model and OCR runtime assets; the copy commands above remain the same. Each
build clears the generated `dist/` directory before writing fresh artifacts.

### Static demo

```bash
npm run build:demo
npm run preview:demo
```

`demo-dist/` contains the standalone demo, bundled Tesseract, and all OCR assets.
Deploy its contents to `/workbench/web-mrz-reader/`. The demo resolves worker,
core, and model URLs under that folder and scans continuously with pause/resume
controls. The library build in `dist/` is kept separate. The production demo
build preserves eringen.com's existing analytics tags and Nanolytica site ID;
these are not added to the library or development server.

### Verify the npm package

```bash
npm run check:package
```

This runs the release checks, packs into a temporary directory, verifies required
assets and package size, and imports both entry points from the extracted package.
`npm pack` and `npm publish` also run `prepack` automatically: typecheck, tests,
asset copying, and a fresh build. No publication occurs during `check:package`.

## Requirements

- Node.js 20.19+ in the 20.x line, or 22.12+ (Node 24 recommended via `.nvmrc`)
- Modern browser with WebAssembly support
- Camera access permission
- HTTPS or localhost (required for camera API)

## License

This library is licensed under ISC; see `LICENSE`.

Tesseract.js is licensed under Apache-2.0.
