import { expect, it } from 'vitest'
import type { WorkflowSpec } from '@contracts/src'
import { addBlock } from './blocks'

it('a new tuning block starts with the budget of the contract', () => {
  const spec: WorkflowSpec = { schema_version: '1.0', catalog_version: '1', nodes: [], edges: [], metadata: { task: 'classification', origin: 'human' } }
  const r = addBlock(spec, { kind: 'node', type: 'train.tune' }, { columns: [], wire: false })
  expect(r.spec.nodes[0].params.budget).toEqual({ trials: 20, max_minutes: 10 })
})
