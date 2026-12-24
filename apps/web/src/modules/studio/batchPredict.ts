import { fmtNum } from '@/lib/format'

type Row = Record<string, string | number | null>
const MAX_LISTED = 10

/** Dataset rows reduced to the model's input columns. Throws when the dataset does not fit the model. */
export function batchRecords(rows: Row[], columns: string[]): Row[] {
  const missing = columns.filter((c) => rows.length > 0 && !rows.some((r) => c in r))
  if (missing.length) throw new Error(`Ce dataset ne convient pas à ce modèle : colonne(s) absente(s) ${missing.join(', ')}.`)
  return rows.map((r) => Object.fromEntries(columns.map((c) => [c, r[c] ?? null])))
}

/** « 12 × oui, 13 × non » for classes, or the range for numeric predictions. */
export function summarizePredictions(predictions: unknown[]): string {
  const counts = new Map<string, number>()
  predictions.forEach((p) => counts.set(String(p), (counts.get(String(p)) ?? 0) + 1))
  const numbers = predictions.map(Number)
  if (counts.size > MAX_LISTED && !numbers.some(Number.isNaN)) return `de ${fmtNum(Math.min(...numbers))} à ${fmtNum(Math.max(...numbers))}`
  return [...counts].map(([label, n]) => `${n} × ${label}`).join(', ')
}
