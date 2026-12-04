// Mock du service admin (mode démo sans backend) : mêmes routes et formes que services/admin-service.
import type { AdminCatalog, JsonSchema } from '@contracts/src'
import { MODEL_CATALOG, METRIC_BY_ID } from '@contracts/src'
import { route } from '../router'
import { ApiErr, notFound } from '../util'

type Doc = Record<string, any>
const KINDS = ['tests', 'models', 'metrics', 'llm-providers', 'components'] as const
const store: Record<string, Doc[]> = Object.fromEntries(KINDS.map((k) => [k, []]))
const SLUG = /^[a-z][a-z0-9_]{1,39}$/

function kindOf(k: string): Doc[] {
  if (!(k in store)) throw new ApiErr(404, 'UNKNOWN_KIND', `Type de déclaration inconnu : ${k}`)
  return store[k]
}
function check(kind: string, d: Doc) {
  if (!SLUG.test(d.id ?? '')) throw new ApiErr(422, 'VALIDATION_ERROR', 'Identifiant invalide (minuscules, chiffres, _ ; 2 à 40 caractères).')
  if (kind === 'components' && !/^def run\s*\(\s*\w+\s*,\s*\w+\s*\)/m.test(d.code ?? '')) throw new ApiErr(422, 'VALIDATION_ERROR', 'Le code doit définir run(inputs, params).')
  if (kind === 'models' && MODEL_CATALOG.some((m) => m.id === d.id && !(m as Doc).custom)) throw new ApiErr(409, 'BUILTIN_ID', `« ${d.id} » existe déjà dans le catalogue de base.`)
  if (kind === 'metrics' && METRIC_BY_ID[d.id] && !store.metrics.some((m) => m.id === d.id)) throw new ApiErr(409, 'BUILTIN_ID', `« ${d.id} » existe déjà dans le catalogue de base.`)
}
const pub = (kind: string, d: Doc): Doc => {
  if (kind !== 'llm-providers') return d
  const { api_key: key, ...rest } = d
  return { ...rest, has_api_key: !!key, api_key_hint: key ? `••••${String(key).slice(-4)}` : null }
}
const schema = (params: Doc[] = []): JsonSchema => ({
  type: 'object',
  properties: Object.fromEntries(params.map((p) => [p.name, { type: p.type, title: p.title || p.name, ...(p.default !== undefined ? { default: p.default } : {}),
    ...(p.minimum !== undefined ? { minimum: p.minimum } : {}), ...(p.maximum !== undefined ? { maximum: p.maximum } : {}), ...(p.choices?.length ? { enum: p.choices } : {}) }])),
})

export function adminCatalog(): AdminCatalog {
  return {
    tests: store.tests as AdminCatalog['tests'],
    models: store.models.map((d) => ({ id: d.id, version: '1.0', family: d.family || 'Personnalisé', label: d.label, task: d.task, modality: 'tabular', params_schema: schema(d.hyperparameters), dependencies: d.dependencies ?? [], determinism: 'tolerance', custom: true as const })),
    metrics: store.metrics as AdminCatalog['metrics'],
    components: store.components.map((d) => ({ type: `custom.${d.id}`, version: '1.0', label: d.label, owner: 'E4', operation_class: 'L2' as const, adapter: 'POST sandbox-runner /run',
      input_ports: d.input_ports ?? [], output_ports: d.output_ports, params_schema: schema(d.params), params_doc: d.description ?? '', custom: true as const, description: d.description, code: d.code })),
    llm_providers: store['llm-providers'].map((d) => pub('llm-providers', d)) as AdminCatalog['llm_providers'],
  }
}

export function registerAdmin() {
  route('GET', '/admin/catalog', () => adminCatalog())
  route('GET', '/admin/{kind}', ({ params }) => kindOf(params.kind).map((d) => pub(params.kind, d)))
  route('POST', '/admin/{kind}', ({ params, body }) => {
    const list = kindOf(params.kind); check(params.kind, body)
    if (list.some((d) => d.id === body.id)) throw new ApiErr(409, 'ALREADY_EXISTS', `« ${body.id} » est déjà déclaré.`)
    const doc = { ...body }; if (doc.api_key === '' || doc.api_key == null) delete doc.api_key
    list.push(doc); return pub(params.kind, doc)
  }, { status: 201 })
  route('GET', '/admin/{kind}/{id}', ({ params }) => { const d = kindOf(params.kind).find((x) => x.id === params.id); if (!d) throw notFound('Déclaration', params.id); return pub(params.kind, d) })
  route('PUT', '/admin/{kind}/{id}', ({ params, body }) => {
    const list = kindOf(params.kind); const i = list.findIndex((x) => x.id === params.id)
    if (i < 0) throw notFound('Déclaration', params.id)
    const next: Doc = { ...body, id: params.id }; check(params.kind, next)
    if (params.kind === 'llm-providers') { if (body.api_key == null) next.api_key = list[i].api_key; else if (body.api_key === '') delete next.api_key }
    list[i] = next; return pub(params.kind, next)
  })
  route('DELETE', '/admin/{kind}/{id}', ({ params }) => {
    const list = kindOf(params.kind); const i = list.findIndex((x) => x.id === params.id)
    if (i < 0) throw notFound('Déclaration', params.id)
    list.splice(i, 1); return undefined
  }, { status: 204 })
  route('POST', '/admin/components/{id}/test', () => ({ status: 'failed', outputs: null, error: 'Bac à sable indisponible en mode démo : lancez le service admin et sandbox-runner (docker compose).', duration_ms: 0, stdout: '', stderr: '' }))
}
