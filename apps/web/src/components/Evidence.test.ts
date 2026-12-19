import { describe, expect, it } from 'vitest'
import { uniqueEvidence } from './Evidence'

describe('uniqueEvidence', () => {
  it('shows each source once, even when only the #node suffix differs', () => {
    const run = { source_type: 'run', source_id: 'run_1', summary: 'random_forest : f1 1.0' }
    const ex = { source_type: 'execution', source_id: 'exec_1#n4', summary: 'Exécution exec_1 : succeeded' }
    const items = [run, run, ex, { ...ex, source_id: 'exec_1#n5' }, run, { ...run, source_id: 'run_2', summary: 'xgboost : f1 0.9' }]
    expect(uniqueEvidence(items as never).map((e) => e.source_id)).toEqual(['run_1', 'exec_1#n4', 'run_2'])
  })
  it('live Dec 19: the same model trained by 4 executions shows one chip', () => {
    const items = ['run_a', 'run_b', 'run_c', 'run_d'].map((id) => ({ source_type: 'run', source_id: id, summary: "random_forest : {'f1': 1.0}" }))
    expect(uniqueEvidence(items as never)).toHaveLength(1)
  })
})
