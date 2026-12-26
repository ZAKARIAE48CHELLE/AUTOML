import { expect, it } from 'vitest'
import type { WorkflowSpec } from '@contracts/src'
import { checklist } from './blocks'

const spec = (dataset: string, target?: string): WorkflowSpec => ({ schema_version: '1.0', catalog_version: '1', edges: [], metadata: { task: 'classification', origin: 'human' }, nodes: [
  { id: 'n1', type: 'data.dataset', type_version: '1.0', params: { dataset_version_id: dataset } },
  { id: 'n2', type: 'data.split', type_version: '1.0', params: { strategy: 'stratified', test_ratio: 0.2, cv_folds: 5, seed: 42, target } }] })
const empty = (s: WorkflowSpec) => checklist(s).filter((x) => x.empty).map((x) => x.type)

it('blocks that are there but miss a required field are not complete', () => {
  expect(empty(spec(''))).toEqual(['data.dataset', 'data.split'])
  expect(empty(spec('dsv_1', 'churn'))).toEqual([])
})
it('the next block to add is still the first one that is absent', () => {
  expect(checklist(spec('')).find((s) => !s.done)?.type).toBe('data.preprocess')
})
