# Building a Browser-Based MRZ Reader with Tesseract.js

This guide describes core 2.0.6. See the [README](README.md) for installation,
API options, and development commands, or [try the demo](https://eringen.com/workbench/web-mrz-reader/).

## Why

The project began with a need to capture passport details at a point of sale
without typing each field. It grew to support the TD1, TD2, and TD3 layouts used
by ID cards, travel documents, and passports. Camera capture, OCR, parsing, and
check-digit validation run in the browser.

## Supported layouts

| Format | Typical document | Lines × characters | Name location |
|--------|------------------|--------------------|---------------|
| TD1 | ID card | 3 × 30 | Line 3 |
| TD2 | Travel document | 2 × 36 | Line 1 |
| TD3 | Passport | 2 × 44 | Line 1 |

These synthetic specimen strings are accepted by the current parser and pass
its check-digit validation.

### TD1

```text
I<UTOD231458907<<<<<<<<<<<<<<<
7408122F1204159UTO<<<<<<<<<<<6
ERIKSSON<<ANNA<MARIA<<<<<<<<<<
```

### TD2

```text
I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<
D231458907UTO7408122F1204159<<<<<<<6
```

### TD3

```text
P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<
L898902C36UTO7408122F1204159ZE184226B<<<<<10
```

## Capture and OCR

`initMRZReader()` in `src/main.ts` starts the camera and a Tesseract.js v5
worker. The worker loads the `mrz` model with the LSTM-only engine, uses
`PSM.SINGLE_BLOCK`, and restricts recognition to `A–Z`, `0–9`, and `<`.
The assets live in `public/model/` and `public/tesseract/` and are copied into
the consuming application's public directory. The library supplies local asset
paths explicitly; a CDN is not required.

`src/capture.ts` maps the camera's dimensions to the preview's `object-fit: cover`
crop. A `scanRegion` selects fractions of that visible area. The snapshot uses
the same crop, without stretching the document or including the guide. The
default preview is 888 × 500; the README's region produces a 799 × 175 snapshot.

The video stays live while a separate canvas supplies the OCR image. Manual
captures request word boxes by default. Continuous reads use text-only output
unless `drawBoundingBoxes` is enabled. Box coordinates are mapped back from the
cropped image to the preview overlay.

## Detection and parsing

The parser validates each format's complete line layout and character positions.
A prefix or matching total length alone is insufficient. It normalizes case and
horizontal whitespace, accepts exact compact input, and preserves compound names.
It does not silently truncate extra characters or merge unrelated OCR lines.

The three public parsing functions serve different purposes:

| Function | Behavior |
|----------|----------|
| `isMRZ(text)` | Detects a structurally matching candidate; does not check digits |
| `parseMrz(text)` | Parses one complete MRZ; returns an error string for invalid input |
| `extractMRZData(text)` | Searches complete candidates in OCR text, prefers one with passing checks, or returns `undefined` |

Use `web-mrz-reader/parsers` for parsing without camera, React, or Tesseract code:

```js
import { parseMrz } from 'web-mrz-reader/parsers';

const text = [
  'P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<',
  'L898902C36UTO7408122F1204159ZE184226B<<<<<10',
].join('\n');
const parsed = parseMrz(text);
if (typeof parsed === 'string') {
  console.error(parsed);
} else {
  console.log(parsed.Surname, parsed.Validation.isValid); // ERIKSSON, true
}
```

Field names follow `src/types.ts`: TD1 and TD2 expose `Document Number`, while
TD3 exposes `Passport Number`. Dates remain MRZ strings, usually `YYMMDD`, with
no century inference or expiry decision. `extractMRZData()` wraps the fields in
`{ raw, parsed }`; `raw` may include a warning when checks fail.

## Check digits and their limits

`src/checkdigit.ts` uses repeating weights 7, 3, 1, then takes the sum modulo 10.
Digits map to 0–9, uppercase letters to 10–35, and `<` to zero. Unsupported
characters produce `NaN` from `calculateCheckDigit()`.

The following positions are zero-based indexes into the MRZ lines:

| Check | TD1 | TD2 | TD3 |
|-------|-----|-----|-----|
| Document/passport number | `line1[14]` | `line2[9]` | `line2[9]` |
| Date of birth | `line2[6]` | `line2[19]` | `line2[19]` |
| Expiration date | `line2[14]` | `line2[27]` | `line2[27]` |
| Personal number | — | — | `line2[42]` |
| Composite | `line2[29]` | `line2[35]` | `line2[43]` |

The composite check covers selected protected fields, not the entire document.
For TD3, an empty personal-number field can use a filler check digit.

**Names are not protected by these checks.** `Validation.isValid` does not
verify spelling, authenticate a document, or establish that it is unexpired.
The parser preserves recognized names rather than guessing OCR corrections;
compare them with the printed document before use.

## Continuous scanning and lifecycle

With `autoScan: true`, the reader processes fresh video frames with at most one
OCR job in flight. `scanIntervalMs` bounds the automatic read rate; actual speed
depends on OCR time, image quality, and the device. Hidden tabs pause automatic
reads and discard stale results.

Continuous mode emits only candidates whose supported check digits all pass.
It suppresses repeated identical results until `reset()` or a different valid
MRZ. Manual mode can emit a candidate with failed checks for diagnostics.
`capture()` resolves without returning a result; callbacks deliver results/errors.

The guide in `src/guide.ts` animates when continuous scanning is initialized and
active. It pauses when scanning pauses or the page is hidden. Reduced-motion
preferences replace the moving sweep with a stationary line.

- `pauseScanning()` keeps the camera and worker available.
- `startScanning()` resumes an existing, unstopped core reader.
- `reset()` clears overlays, invalidates pending feedback, and clears duplicates.
- `stop()` releases the camera/worker and removes the UI. Create a new core
  instance to restart. Reinitializing the same container cleans up its old reader.

Initialization and capture timeouts clean up resources. Late startup completions
cannot revive a stopped reader. The separate React wrapper owns this lifecycle,
supports Strict Mode, and exposes a `start()` handle; see its
[README](https://github.com/eringen/web-mrz-reader-react#readme).

## Library, demo, and privacy

`npm run build` creates the ES module library and declarations in `dist/`.
It does not create a deployable HTML app. `npm run build:demo` creates the
standalone site in `demo-dist/` with a base of `/workbench/web-mrz-reader/`;
`npm run preview:demo` serves that build locally. Change the demo base in
`vite.config.ts` if hosting under a different path.

The library does not upload camera images or extracted MRZ data. Applications
control what they do with callback results. The production repository demo also
includes eringen.com's analytics tags; those are separate from the library and
are absent from the development server. Local OCR does not mean that a hosting
page makes no network requests.

## Verification and further work

`npm run check:package` runs type checks, regression tests, a clean build, and
checks the packed exports/assets. Tests cover format parsing, checksum limits,
cropping, cancellation, worker errors, duplicate suppression, and scan guides.
They use simulated camera/worker behavior and do not establish OCR accuracy on
physical documents. Evaluate camera quality and recognition separately before
claiming speed or accuracy improvements.

For model experiments, use the [training and integration guide](model_training.md).
