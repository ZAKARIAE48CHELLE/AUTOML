import { describe, expect, it } from 'vitest'
import { mergeTests, showValue, type KbAlgorithm } from './testsCatalog'

const kb = (id: number, name: string, cases: KbAlgorithm['test_cases'] = []): KbAlgorithm => ({ id, name, category: 'Corrélation', description: 'd', formula: 'r = …', assumptions: 'h', limitations: 'l', implementation_status: 'IMPLEMENTED', test_cases: cases })

describe('mergeTests', () => {
  it('lists admin entries first, then the knowledge base, with the source marked', () => {
    const r = mergeTests([{ id: 'chi2', name: 'Khi-deux', formula: '\\chi^2' }], [kb(1, 'Corrélation de Pearson')])
    expect(r.map((e) => [e.source, e.name])).toEqual([['admin', 'Khi-deux'], ['kb', 'Corrélation de Pearson']])
    expect(r[1]).toMatchObject({ assumptions: 'h', limitations: 'l', status: 'IMPLEMENTED' })
  })
  it('drops duplicates by name (case and accents ignored), the admin entry winning', () => {
    const r = mergeTests([{ id: 'p', name: 'Correlation de pearson ', formula: 'r' }], [kb(1, 'Corrélation de Pearson'), kb(2, 'Kendall'), kb(3, 'kendall')])
    expect(r.map((e) => `${e.source}:${e.name}`)).toEqual(['admin:Correlation de pearson ', 'kb:Kendall'])
  })
  it('is empty only when both sources are empty', () => {
    expect(mergeTests([], [])).toEqual([])
    expect(mergeTests([], [kb(1, 'A')])).toHaveLength(1)
  })
  it('keeps test cases and shows the stored "NaN" string as NaN', () => {
    const c = { id: 9, test_name: 'série constante', test_category: 'edge', input_data: { x: [1, 1] }, expected_result: 'NaN', tolerance_absolute: 1e-9, tolerance_relative: 1e-6, reference_source: '', difficulty: 'normal', enabled: true }
    const e = mergeTests([], [kb(1, 'Pearson', [c])])[0]
    expect(e.source === 'kb' && e.test_cases[0].expected_result).toBe('NaN')
    expect(showValue('NaN')).toBe('NaN')
    expect(showValue({ r: 0.5 })).toBe('{"r":0.5}')
  })
})
