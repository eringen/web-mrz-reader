import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { test } from 'node:test';
import vm from 'node:vm';
import ts from 'typescript';

const modules = new Map();
function load(path) {
  if (modules.has(path)) return modules.get(path).exports;
  const module = { exports: {} };
  modules.set(path, module);
  const { outputText } = ts.transpileModule(readFileSync(path, 'utf8'), {
    compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.CommonJS },
  });
  vm.runInThisContext(`(function(require, module, exports) { ${outputText}\n})`)(
    (name) => load(resolve(dirname(path), name.replace(/\.js$/, '.ts'))), module, module.exports);
  return module.exports;
}
const { parseMrz, extractMRZData, isMRZ } = load(resolve('src/parsers.ts'));
const { calculateCheckDigit, validateTD3CheckDigits } = load(resolve('src/checkdigit.ts'));
const td3 = ['P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<', 'L898902C36UTO7408122F1204159ZE184226B<<<<<10'];
const td2 = ['I<UTOERIKSSON<<ANNA<MARIA'.padEnd(36, '<'), 'D231458907UTO7408122F1204159<<<<<<<6'];
const td1 = ['I<UTOD231458907<<<<<<<<<<<<<<<', '7408122F1204159UTO<<<<<<<<<<<6', 'ERIKSSON<<ANNA<MARIA'.padEnd(30, '<')];

for (const [format, lines] of [['TD1', td1], ['TD2', td2], ['TD3', td3]]) {
  test(`${format} check digits cannot validate or repair OCR names`, () => {
    const changed = lines.map(line => line.replace('ERIKSSON', 'FRIKSSON').replace('ANNA', 'ANMA'));
    const result = parseMrz(changed.join('\n'));
    assert.equal(result.Surname, 'FRIKSSON');
    assert.equal(result['Given Names'], 'ANMA MARIA');
    assert.deepEqual(result.Validation, parseMrz(lines.join('\n')).Validation);
    assert.equal(result.Validation.isValid, true);
    assert.equal(extractMRZData(changed.join('\n')).parsed.Validation.isValid, true);
  });

  test(`${format} parses compact, CRLF and OCR-spaced input consistently`, () => {
    const expected = parseMrz(lines.join(''));
    assert.equal(typeof expected, 'object');
    assert.equal(expected.Validation.isValid, true);
    assert.equal(expected.Surname, 'ERIKSSON');
    assert.equal(expected['Given Names'], 'ANNA MARIA');
    for (const separator of ['\n', '\r\n', '\r']) {
      assert.deepEqual(parseMrz(lines.join(separator)), expected);
    }
    assert.deepEqual(parseMrz(lines.map((line) => line.toLowerCase().split('').join(' ')).join('\n')), expected);
    assert.equal(isMRZ(lines.join('\n')), true);
    assert.deepEqual(extractMRZData(lines.join('\n')).parsed, expected);
  });
}

test('TD1 protected fields and both optional regions participate in the composite check', () => {
  // ICAO specimen only: never use real document details as regression fixtures.
  const cases = [
    [0, 5, 'E', 'documentNumber'],
    [0, 15, '1', null],
    [1, 0, '8', 'dateOfBirth'],
    [1, 8, '2', 'expirationDate'],
    [1, 18, '1', null],
    [1, 29, '7', null],
  ];
  for (const [line, column, value, field] of cases) {
    const changed = [...td1];
    changed[line] = changed[line].slice(0, column) + value + changed[line].slice(column + 1);
    const validation = parseMrz(changed.join('\n')).Validation;
    assert.equal(validation.composite, false, `line ${line + 1}, position ${column + 1}`);
    assert.equal(validation.isValid, false);
    for (const protectedField of ['documentNumber', 'dateOfBirth', 'expirationDate']) {
      assert.equal(validation[protectedField], protectedField !== field);
    }
  }
});

test('TD3 maps countries and personal number to the correct fields', () => {
  const result = parseMrz(td3[0].replace('UTO', 'GBR') + td3[1]);
  assert.equal(result['Issuing Country'], 'GBR');
  assert.equal(result.Nationality, 'UTO');
  assert.equal(result['Personal Number'], 'ZE184226B');
});

test('names preserve compound surnames and surname-only documents', () => {
  const header = (name) => 'P<UTO' + name.padEnd(39, '<');
  const compound = parseMrz(header('DE<LA<CRUZ<<ANA<MARIA') + td3[1]);
  assert.equal(compound.Surname, 'DE LA CRUZ');
  assert.equal(compound['Given Names'], 'ANA MARIA');
  const sole = parseMrz(header('DE<LA<CRUZ') + td3[1]);
  assert.equal(sole.Surname, 'DE LA CRUZ');
  assert.equal(sole['Given Names'], '');
  assert.equal(typeof parseMrz(header('ERIKSSON<<ANNA').replace('P<UTO', 'PBD<<') + td3[1]), 'object');
});

test('OCR extraction skips labels and prefers a valid candidate over a damaged one', () => {
  const invalid = td3.join('\n').slice(0, -1) + '1';
  const text = 'PASSPORT\nHOLDER\n' + invalid + '\nOTHER TEXT\n' + td3.join('\n') + '\nEND';
  const result = extractMRZData(text);
  assert.equal(result.raw, td3.join('\n'));
  assert.equal(result.parsed.Validation.isValid, true);
  assert.match(extractMRZData(invalid).raw, /Warning/);
});

test('rejects false positives, arbitrary truncation and invalid line boundaries', () => {
  for (const input of ['PASSPORT', 'P<UTOFAKE', td3.join('') + 'AA', td3[0] + 'A\n' + td3[1].slice(1), '0'.repeat(90)]) {
    assert.equal(isMRZ(input), false);
    assert.equal(extractMRZData(input), undefined);
    assert.equal(typeof parseMrz(input), 'string');
  }
});

test('empty personal number accepts filler check digit but populated fields do not', () => {
  const prefix = td3[1].slice(0, 28) + '<'.repeat(15);
  const composite = calculateCheckDigit(prefix.slice(0, 10) + prefix.slice(13, 20) + prefix.slice(21));
  const line = prefix + composite;
  assert.equal(validateTD3CheckDigits(line).isValid, true);
  assert.equal(parseMrz(td3[0] + line)['Personal Number'], '');
  assert.equal(validateTD3CheckDigits(td3[1].slice(0, 42) + '<0').personalNumber, false);
});

test('checksums reject unsupported characters and whitespace masquerading as zero', () => {
  assert.equal(calculateCheckDigit('L898902C3'), 6);
  assert.equal(calculateCheckDigit('<<<<<<<<<<<<<<'), 0);
  for (const value of ['abc', ' ', '!']) assert.ok(Number.isNaN(calculateCheckDigit(value)));
  assert.equal(validateTD3CheckDigits(td3[1] + '0').isValid, false);
  assert.equal(validateTD3CheckDigits(' '.repeat(44)).isValid, false);
});
