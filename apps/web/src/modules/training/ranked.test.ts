import { describe, expect, it } from 'vitest'
import { ranked } from './Experiments'

describe('classement des runs', () => {
  const board = (...metrics: Record<string, unknown>[]) => ({ primary_metric: 'average_precision', entries: metrics.map((m) => ({ metrics: m })) })
  it('sans valeur pour la métrique principale, pas de classement', () => {
    expect(ranked(board({ outlier_rate: 0.1 }, { outlier_rate: 0.2 }))).toBe(false)
  })
  it('un zéro est une valeur', () => {
    expect(ranked(board({ average_precision: 0 }, { outlier_rate: 0.2 }))).toBe(true)
  })
})
