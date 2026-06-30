import type { TD1Result, TD2Result, TD3Result, MRZResult } from './types.js';
import { validateTD1CheckDigits, validateTD2CheckDigits, validateTD3CheckDigits } from './checkdigit.js';

function parseGender(code: string): string {
  return code === 'M' ? 'Male' : code === 'F' ? 'Female' : 'Unspecified';
}

const layouts = [
  { width: 30, patterns: [/^[IAC][A-Z<][A-Z<]{3}[A-Z0-9<]{9}[0-9<][A-Z0-9<]{15}$/, /^[0-9<]{6}[0-9][MF<][0-9<]{6}[0-9][A-Z<]{3}[A-Z0-9<]{11}[0-9]$/, /^[A-Z<]{30}$/] },
  { width: 36, patterns: [/^[IAC][A-Z<][A-Z<]{3}[A-Z<]{31}$/, /^[A-Z0-9<]{9}[0-9<][A-Z<]{3}[0-9<]{6}[0-9][MF<][0-9<]{6}[0-9][A-Z0-9<]{7}[0-9]$/] },
  { width: 44, patterns: [/^P[A-Z<][A-Z<]{3}[A-Z<]{39}$/, /^[A-Z0-9<]{9}[0-9<][A-Z<]{3}[0-9<]{6}[0-9][MF<][0-9<]{6}[0-9][A-Z0-9<]{14}[0-9<][0-9]$/] },
];

function normalizedLines(text: string): string[] {
  return text.toUpperCase().split(/\r\n|[\r\n]/).map((line) => line.replace(/[ \t]/g, '').trim()).filter(Boolean);
}

function matchesLayout(lines: string[]): boolean {
  return layouts.some(({ patterns }) => lines.length === patterns.length
    && patterns.every((pattern, index) => pattern.test(lines[index])));
}

function* candidates(text: string): Generator<string> {
  const lines = normalizedLines(text);
  for (let index = 0; index < lines.length; index++) {
    for (const { width, patterns } of layouts) {
      // Accept exact concatenated input, or a complete group of OCR lines.
      // Never truncate a longer match or join unrelated OCR text into the MRZ.
      const parts = lines[index].length === width * patterns.length
        ? Array.from({ length: patterns.length }, (_, n) => lines[index].slice(n * width, (n + 1) * width))
        : lines.slice(index, index + patterns.length);
      if (parts.length === patterns.length && patterns.every((pattern, n) => pattern.test(parts[n]))) {
        yield parts.join('');
      }
    }
  }
}

export function isMRZ(text: string): boolean {
  return !candidates(text).next().done;
}

function parseNames(field: string): { surname: string; givenNames: string } {
  const separator = field.indexOf('<<');
  const clean = (name: string) => name.replace(/<+/g, ' ').trim();
  return {
    surname: clean(separator < 0 ? field : field.slice(0, separator)),
    givenNames: separator < 0 ? '' : clean(field.slice(separator + 2)),
  };
}

export function splitIntoLines(mrzStr: string): string {
  if (mrzStr.length === 90) {
    return mrzStr.substr(0, 30) + '\n' + mrzStr.substr(30, 30) + '\n' + mrzStr.substr(60);
  } else if (mrzStr.length === 88) {
    return mrzStr.substr(0, 44) + '\n' + mrzStr.substr(44);
  } else if (mrzStr.length === 72) {
    return mrzStr.substr(0, 36) + '\n' + mrzStr.substr(36);
  } else {
    return 'Unrecognized MRZ length: ' + mrzStr.length;
  }
}

function parseTD1(mrz: string): TD1Result {
  const line1 = mrz.slice(0, 30);
  const line2 = mrz.slice(30, 60);
  const line3 = mrz.slice(60, 90);

  const docType = line1.substring(0, 2).replace(/</g, '').trim();
  const issuingCountry = line1.substring(2, 5).replace(/</g, '').trim();
  const documentNumber = line1.substring(5, 14).replace(/</g, '').trim();
  const optionalData1 = line1.substring(15, 30).replace(/</g, '').trim();

  const dateOfBirth = line2.substring(0, 6);
  const sex = line2[7];
  const expirationDate = line2.substring(8, 14);
  const nationality = line2.substring(15, 18).replace(/</g, '').trim();
  const optionalData2 = line2.substring(18, 29).replace(/</g, '').trim();

  const { surname, givenNames } = parseNames(line3);

  const validation = validateTD1CheckDigits(line1, line2);

  return {
    "Document Type": docType,
    Nationality: nationality,
    Surname: surname,
    "Given Names": givenNames,
    "Document Number": documentNumber,
    "Issuing Country": issuingCountry,
    "Date of Birth": dateOfBirth,
    Gender: parseGender(sex),
    "Expiration Date": expirationDate,
    "Optional Data 1": optionalData1,
    "Optional Data 2": optionalData2,
    Validation: validation,
  };
}

function parseTD2(mrz: string): TD2Result {
  const firstLine = mrz.slice(0, 36);
  const secondLine = mrz.slice(36, 72);

  const docType = firstLine.substring(0, 2).replace(/</g, '').trim();
  const issuingCountry = firstLine.substring(2, 5).replace(/</g, '').trim();

  const nameField = firstLine.substring(5, 36);
  const { surname, givenNames } = parseNames(nameField);

  const documentNumber = secondLine.substring(0, 9).replace(/</g, '').trim();
  const nationality = secondLine.substring(10, 13).replace(/</g, '').trim();
  const dateOfBirth = secondLine.substring(13, 19);
  const sex = secondLine[20];
  const expirationDate = secondLine.substring(21, 27);
  const optionalData = secondLine.substring(28, 35).replace(/</g, '').trim();

  const validation = validateTD2CheckDigits(secondLine);

  return {
    "Document Type": docType,
    Nationality: nationality,
    Surname: surname,
    "Given Names": givenNames,
    "Document Number": documentNumber,
    "Issuing Country": issuingCountry,
    "Date of Birth": dateOfBirth,
    Gender: parseGender(sex),
    "Expiration Date": expirationDate,
    "Optional Data": optionalData,
    Validation: validation,
  };
}

export function parseMrz(mrz: string): MRZResult | string {
  const lines = normalizedLines(mrz);
  if (lines.length === 1) {
    const layout = layouts.find(({ width, patterns }) => lines[0].length === width * patterns.length);
    if (!layout) return 'Invalid MRZ length. Expected 88 (TD3), 72 (TD2), or 90 (TD1) characters.';
    const compact = lines[0];
    lines.splice(0, 1, ...Array.from({ length: layout.patterns.length }, (_, n) => compact.slice(n * layout.width, (n + 1) * layout.width)));
  }
  if (!matchesLayout(lines)) return 'Invalid MRZ structure or characters.';
  mrz = lines.join('');
  if (mrz.length === 90) {
    return parseTD1(mrz);
  } else if (mrz.length === 72) {
    return parseTD2(mrz);
  } else if (mrz.length === 88) {
    // TD3 (passport) parsing
    const firstLine = mrz.slice(0, 44);
    const issuingCountry = firstLine.slice(2, 5).replace(/</g, '');
    const { surname, givenNames } = parseNames(firstLine.slice(5));
    const secondLine = mrz.slice(44);
    const passportNumber = secondLine.slice(0, 9).replace(/</g, '');
    const nationality = secondLine.slice(10, 13).replace(/</g, '');
    const dateOfBirth = secondLine.slice(13, 19);
    const gender = secondLine[20];
    const expirationDate = secondLine.slice(21, 27);
    const personalNumber = secondLine.slice(28, 42).replace(/</g, '');
    const validation = validateTD3CheckDigits(secondLine);

    return {
      Nationality: nationality,
      Surname: surname,
      "Given Names": givenNames,
      "Passport Number": passportNumber,
      "Issuing Country": issuingCountry,
      "Date of Birth": dateOfBirth,
      Gender: parseGender(gender),
      "Expiration Date": expirationDate,
      "Personal Number": personalNumber,
      Validation: validation,
    } satisfies TD3Result;
  } else {
    return "Invalid MRZ length. Expected 88 (TD3), 72 (TD2), or 90 (TD1) characters, got " + mrz.length + ".";
  }
}

export function extractMRZData(text: string): { raw: string; parsed: MRZResult | string } | undefined {
  let selected: { raw: string; parsed: MRZResult } | undefined;
  for (const raw of candidates(text)) {
    const parsed = parseMrz(raw);
    if (typeof parsed === 'string') continue;
    if (!selected || parsed.Validation.isValid) selected = { raw, parsed };
    if (parsed.Validation.isValid) break;
  }
  if (!selected) return;
  const { raw: mrzRaw, parsed: parsedMrz } = selected;

  let result = splitIntoLines(mrzRaw);

  if ('Validation' in parsedMrz && !parsedMrz.Validation.isValid) {
    const failed: string[] = [];
    const validation = parsedMrz.Validation;
    if ('passportNumber' in validation && validation.passportNumber === false) failed.push('Passport Number');
    if ('documentNumber' in validation && validation.documentNumber === false) failed.push('Document Number');
    if (!validation.dateOfBirth) failed.push('Date of Birth');
    if (!validation.expirationDate) failed.push('Expiration Date');
    if ('personalNumber' in validation && validation.personalNumber === false) failed.push('Personal Number');
    if (!validation.composite) failed.push('Composite');
    result += '\n\nWarning: Check digit validation failed for: ' + failed.join(', ');
  }
  return { raw: result, parsed: parsedMrz };
}
