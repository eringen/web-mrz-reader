import type { ValidationResult, TD3ValidationResult } from './types.js';

export function calculateCheckDigit(input: string): number {
  const weights = [7, 3, 1];
  let sum = 0;
  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    let value: number;
    if (ch >= '0' && ch <= '9') {
      value = ch.charCodeAt(0) - '0'.charCodeAt(0);
    } else if (ch >= 'A' && ch <= 'Z') {
      value = ch.charCodeAt(0) - 'A'.charCodeAt(0) + 10;
    } else if (ch === '<') {
      value = 0;
    } else {
      return NaN; // Unsupported characters must never pass a checksum.
    }
    sum += value * weights[i % 3];
  }
  return sum % 10;
}

function matchesCheckDigit(data: string, digit: string): boolean {
  return /^[0-9]$/.test(digit) && calculateCheckDigit(data) === Number(digit);
}

export function validateTD1CheckDigits(line1: string, line2: string): ValidationResult {
  const documentNumber = matchesCheckDigit(line1.substring(5, 14), line1[14]);
  const dateOfBirth = matchesCheckDigit(line2.substring(0, 6), line2[6]);
  const expirationDate = matchesCheckDigit(line2.substring(8, 14), line2[14]);
  const compositeData = line1.substring(5, 30) + line2.substring(0, 7) + line2.substring(8, 15) + line2.substring(18, 29);
  const composite = line1.length === 30 && line2.length === 30 && matchesCheckDigit(compositeData, line2[29]);

  return {
    documentNumber,
    dateOfBirth,
    expirationDate,
    composite,
    isValid: documentNumber && dateOfBirth && expirationDate && composite,
  };
}

export function validateTD2CheckDigits(secondLine: string): ValidationResult {
  const documentNumber = matchesCheckDigit(secondLine.substring(0, 9), secondLine[9]);
  const dateOfBirth = matchesCheckDigit(secondLine.substring(13, 19), secondLine[19]);
  const expirationDate = matchesCheckDigit(secondLine.substring(21, 27), secondLine[27]);
  const compositeData = secondLine.substring(0, 10) + secondLine.substring(13, 20) + secondLine.substring(21, 28) + secondLine.substring(28, 35);
  const composite = secondLine.length === 36 && matchesCheckDigit(compositeData, secondLine[35]);

  return {
    documentNumber,
    dateOfBirth,
    expirationDate,
    composite,
    isValid: documentNumber && dateOfBirth && expirationDate && composite,
  };
}

export function validateTD3CheckDigits(secondLine: string): TD3ValidationResult {
  const passportNumber = matchesCheckDigit(secondLine.substring(0, 9), secondLine[9]);
  const dateOfBirth = matchesCheckDigit(secondLine.substring(13, 19), secondLine[19]);
  const expirationDate = matchesCheckDigit(secondLine.substring(21, 27), secondLine[27]);
  const personalNumber = matchesCheckDigit(secondLine.substring(28, 42), secondLine[42])
    || (secondLine.substring(28, 43) === '<'.repeat(15));
  const compositeData = secondLine.substring(0, 10) + secondLine.substring(13, 20) + secondLine.substring(21, 43);
  const composite = secondLine.length === 44 && matchesCheckDigit(compositeData, secondLine[43]);

  return {
    passportNumber,
    dateOfBirth,
    expirationDate,
    personalNumber,
    composite,
    isValid: passportNumber && dateOfBirth && expirationDate && personalNumber && composite,
  };
}
