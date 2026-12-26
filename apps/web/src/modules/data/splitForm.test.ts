import { describe, expect, it } from 'vitest'
import { validateSchema } from '@contracts/src'
import { splitFormSchema } from './splitForm'

const base = { test_ratio: 0.2, cv_folds: 5, seed: 42, target: 'price' }

describe('formulaire de split', () => {
  it('ne propose pas « stratifié » en régression', () => {
    expect(splitFormSchema('regression', 'random').properties!.strategy.enum).not.toContain('stratified')
    expect(splitFormSchema('classification', 'stratified').properties!.strategy.enum).toContain('stratified')
  })
  it('demande la colonne de groupe ou de temps avant l\'envoi', () => {
    for (const [strategy, column] of [['group', 'group_column'], ['time', 'time_column']] as const) {
      const schema = splitFormSchema('regression', strategy)
      expect(validateSchema({ ...base, strategy }, schema)).not.toHaveLength(0)
      expect(validateSchema({ ...base, strategy, [column]: 'c' }, schema)).toHaveLength(0)
    }
  })
})
