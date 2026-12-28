// CSV cells for every export the server writes.

// Neutralize CSV/formula injection: a field starting with =, +, -, @, tab, or
// CR gets interpreted as a formula by Excel/Sheets when the export is opened
// there. Applied to every string cell, not a list of "free text" columns: an
// export can span every tenant, and a column that looks enumerated (cache
// types, backend, ...) can hold whatever an old row or a modified worker wrote.
// Leading whitespace and the full-width forms are covered because spreadsheets
// trim or fold them. A plain number stays as is.
export function neutralizeFormula(value: string): string {
  if (/^-?\d+(\.\d+)?$/.test(value)) return value;
  return /^[\s\u0000-\u001f]*[=+\-@\uFF1D\uFF0B\uFF0D\uFF20]/.test(value) || /^[\t\r\n]/.test(value)
    ? `'${value}`
    : value;
}

// One RFC 4180 cell: always quoted, so a comma, quote or line break in the
// value stays inside it; strings are formula-neutralized first.
export function csvCell(value: unknown): string {
  const text = typeof value === "string" ? neutralizeFormula(value) : String(value);
  return `"${text.replace(/"/g, '""')}"`;
}
