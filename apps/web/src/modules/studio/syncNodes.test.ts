import { expect, it } from 'vitest'
import type { WorkflowSpec } from '@contracts/src'
import { syncNodes } from './WorkflowCanvas'

const spec = (type: string): WorkflowSpec => ({ schema_version: '1.0', catalog_version: '1', edges: [], metadata: { task: 'classification', origin: 'human' }, nodes: [{ id: 'n5', type, type_version: '1.0', params: {}, ui: { x: 10, y: 20 } }] })
const measured = (type: string) => syncNodes([], { spec: spec(type) }).map((n) => ({ ...n, measured: { width: 180, height: 90 } }))

it('keeps the measures of a block that is still the same', () => {
  expect(syncNodes(measured('train.model'), { spec: spec('train.model') })[0].measured).toEqual({ width: 180, height: 90 })
})
it('measures again when the same id is now another type of block (its ports are different)', () => {
  const [n] = syncNodes(measured('train.model'), { spec: spec('eval.compare') })
  expect(n.measured).toBeUndefined(); expect(n.data.type).toBe('eval.compare'); expect(n.position).toEqual({ x: 10, y: 20 })
})
