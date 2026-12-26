import { afterEach, describe, expect, it, vi } from 'vitest'
import { trainingApi } from './training'

afterEach(() => vi.unstubAllGlobals())

describe('catalogue des modèles', () => {
  it('une tâche donne tous ses modèles, quelle que soit la modalité', async () => {
    const urls: string[] = []
    vi.stubGlobal('fetch', vi.fn(async (url: string) => { urls.push(url); return new Response('[]') }))
    await trainingApi.models('text_classification'); await trainingApi.models(undefined, 'text'); await trainingApi.models()
    expect(urls.map((u) => u.split('?')[1])).toEqual(['task=text_classification', 'modality=text', 'modality=tabular'])
  })
})
