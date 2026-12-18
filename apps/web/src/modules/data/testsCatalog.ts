import type { AdminTest } from '@contracts/src'

/** Cas de test de la base de connaissances E1 (table test_cases). "NaN" attendu = chaîne JSON "NaN". */
export interface KbTestCase { id: number; test_name: string; test_category: string; input_data: unknown; expected_result: unknown; tolerance_absolute: number; tolerance_relative: number; reference_source: string; difficulty: string; enabled: boolean }
/** Algorithme de la base de connaissances E1 (table algorithms, GET /knowledge/algorithms). */
export interface KbAlgorithm { id: number; name: string; category: string; description: string; formula: string; assumptions: string; limitations: string; implementation_status: string; python_module?: string | null; python_function?: string | null; test_cases: KbTestCase[] }

export type TestEntry =
  | { source: 'admin'; key: string; name: string; category?: string; formula: string; description?: string }
  | { source: 'kb'; key: string; name: string; category?: string; formula: string; description?: string; assumptions: string; limitations: string; status: string; test_cases: KbTestCase[] }

const norm = (s: string) => s.normalize('NFD').replace(/\p{Diacritic}/gu, '').trim().toLowerCase()

/** Une seule liste : tests déclarés dans l'admin d'abord, puis la base de connaissances ; doublon par nom → l'admin gagne. */
export function mergeTests(admin: AdminTest[], kb: KbAlgorithm[]): TestEntry[] {
  const out: TestEntry[] = admin.map((t) => ({ source: 'admin', key: `admin:${t.id}`, name: t.name, category: t.category, formula: t.formula, description: t.description }))
  const seen = new Set(admin.map((t) => norm(t.name)))
  for (const a of kb) {
    if (seen.has(norm(a.name))) continue
    seen.add(norm(a.name))
    out.push({ source: 'kb', key: `kb:${a.id}`, name: a.name, category: a.category, formula: a.formula, description: a.description, assumptions: a.assumptions, limitations: a.limitations, status: a.implementation_status, test_cases: a.test_cases })
  }
  return out
}

/** Affichage d'une valeur attendue : la chaîne "NaN" se lit NaN, le reste en JSON compact. */
export const showValue = (v: unknown) => (v === 'NaN' ? 'NaN' : JSON.stringify(v))
