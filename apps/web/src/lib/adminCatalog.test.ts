import { describe, expect, it } from 'vitest'
import { ADMIN, METRIC_BY_ID, MODEL_CATALOG, NODE_TYPES, NODE_TYPE_BY_ID, applyAdminCatalog, pipelineType, type AdminCatalog } from '@contracts/src'

const EMPTY: AdminCatalog = { tests: [], models: [], metrics: [], components: [], llm_providers: [] }
const BASE_MODEL = MODEL_CATALOG[0]
const FULL: AdminCatalog = {
  ...EMPTY,
  tests: [{ id: 'chi2', name: 'χ²', formula: '\\chi^2' }],
  metrics: [{ id: 'my_score', label: 'Mon score', task: ['classification'], direction: 'minimize' }],
  models: [{ ...BASE_MODEL, id: 'my_gbm', label: 'Mon GBM', task: ['classification'], custom: true }],
  components: [{ ...NODE_TYPE_BY_ID['model.register'], type: 'custom.echo', label: 'Echo', custom: true, code: 'def run(i, p):\n    return {}' }],
}
const trainEnum = (): unknown[] => (NODE_TYPE_BY_ID['train.model'].params_schema as any).properties.primary_metric.enum

describe('applyAdminCatalog', () => {
  it('merges admin declarations into the shared catalogs idempotently, then removes them', () => {
    const before = { nodes: NODE_TYPES.length, models: MODEL_CATALOG.length, metrics: pipelineType('classification').metrics.length }

    applyAdminCatalog(FULL)
    applyAdminCatalog(FULL) // a second sync must not duplicate anything
    expect(NODE_TYPE_BY_ID['custom.echo']?.label).toBe('Echo')
    expect(NODE_TYPES.length).toBe(before.nodes + 1)
    expect(MODEL_CATALOG.filter((m) => m.id === 'my_gbm')).toHaveLength(1)
    expect(METRIC_BY_ID.my_score?.direction).toBe('minimize')
    expect(pipelineType('classification').metrics.filter((m) => m === 'my_score')).toHaveLength(1)
    expect(trainEnum().filter((m) => m === 'my_score')).toHaveLength(1)
    expect(ADMIN.tests[0].id).toBe('chi2')

    applyAdminCatalog(EMPTY)
    expect(NODE_TYPE_BY_ID['custom.echo']).toBeUndefined()
    expect({ nodes: NODE_TYPES.length, models: MODEL_CATALOG.length, metrics: pipelineType('classification').metrics.length }).toEqual(before)
    expect(trainEnum()).not.toContain('my_score')
  })

  it('never replaces a built-in model or metric', () => {
    const builtin = MODEL_CATALOG[0]
    const metricId = pipelineType('classification').metrics[0]
    const metricLabel = METRIC_BY_ID[metricId].label
    applyAdminCatalog({ ...EMPTY, models: [{ ...builtin, label: 'Hijack', custom: true }], metrics: [{ id: metricId, label: 'Hijack', task: ['classification'], direction: 'minimize' }] })
    expect(MODEL_CATALOG.find((m) => m.id === builtin.id)).toBe(builtin)
    expect(METRIC_BY_ID[metricId].label).toBe(metricLabel)
    applyAdminCatalog(EMPTY)
  })
})
