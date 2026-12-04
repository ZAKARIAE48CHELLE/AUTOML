import catalogJson from '../catalog.json'
import policyJson from '../policy.json'
import validationJson from '../validation.json'
import endpointsJson from '../endpoints.json'
import modelsJson from '../models.json'
import type { NodeType, OpClass, PipelineTypeDef, MetricDef, PreprocessTransform, ModelSpec, Task } from './types'

export const CATALOG_VERSION: string = catalogJson.catalog_version
export const NODE_TYPES = catalogJson.node_types as unknown as NodeType[]
export const NODE_TYPE_BY_ID: Record<string, NodeType> = Object.fromEntries(NODE_TYPES.map((n) => [n.type, n]))
/** Compatibilité : même version majeure de catalogue (les ajouts mineurs restent rétrocompatibles). */
export const isCompatibleCatalog = (v: string) => v.split('.')[0] === CATALOG_VERSION.split('.')[0]

/* ---------- Types de pipeline, métriques, étapes, modèles ---------- */
export const PIPELINE_TYPES = catalogJson.pipeline_types as unknown as PipelineTypeDef[]
export const PIPELINE_TYPE_BY_ID = Object.fromEntries(PIPELINE_TYPES.map((p) => [p.id, p])) as Record<Task, PipelineTypeDef>
export const METRIC_DEFS = catalogJson.metrics as unknown as MetricDef[]
export const METRIC_BY_ID: Record<string, MetricDef> = Object.fromEntries(METRIC_DEFS.map((m) => [m.id, m]))
export const MINIMIZE_METRICS = new Set(METRIC_DEFS.filter((m) => m.direction === 'minimize').map((m) => m.id))
export const metricDirection = (id: string): 'maximize' | 'minimize' => (MINIMIZE_METRICS.has(id) ? 'minimize' : 'maximize')
export const PREPROCESS_STEPS = catalogJson.preprocess_steps as unknown as PreprocessTransform[]
export const PREPROCESS_STEP_BY_TYPE: Record<string, PreprocessTransform> = Object.fromEntries(PREPROCESS_STEPS.map((s) => [s.type, s]))
/** Catalogue de modèles partagé (propriété E2) : mêmes identifiants côté serveur et mock. */
export const MODEL_CATALOG = modelsJson.models as unknown as ModelSpec[]
export const METRICS_BY_TASK = Object.fromEntries(PIPELINE_TYPES.map((p) => [p.id, p.metrics])) as Record<Task, string[]>
export const pipelineType = (task: Task | string | undefined): PipelineTypeDef => PIPELINE_TYPE_BY_ID[(task ?? 'classification') as Task] ?? PIPELINE_TYPE_BY_ID.classification
export const POLICY = policyJson as { classes: { id: OpClass; label: string; examples: string }[]; modes: string[]; matrix: { cls: OpClass; auto: string; guided: string; expert: string }[] }
export const VALIDATION = validationJson as { rules: { id: string; text: string }[]; layers: { layer: string; owner: string; text: string }[] }
export type EndpointDef = { index: number; owner: 'E1' | 'E2' | 'E3' | 'E4'; method: string; path: string; purpose: string; inp: string; out: string; access: 'public' | 'internal'; consumers: string[] }
export const ENDPOINTS = endpointsJson as EndpointDef[]
// Limites MVP (V10)
export const MAX_NODES = 40

/* ---------- Déclarations du service admin (GET /admin/catalog), fusionnées au démarrage ---------- */
export interface AdminTest { id: string; name: string; formula: string; description?: string; category?: string }
export interface AdminMetric { id: string; label: string; task: Task[]; direction: 'maximize' | 'minimize'; formula?: string }
export type AdminComponent = NodeType & { custom: true; description?: string; code: string }
export interface AdminLlmProvider { id: string; name: string; kind: string; base_url?: string; model: string; has_api_key: boolean; api_key_hint?: string | null }
export interface AdminCatalog { tests: AdminTest[]; models: (ModelSpec & { custom?: true })[]; metrics: AdminMetric[]; components: AdminComponent[]; llm_providers: AdminLlmProvider[] }

export const ADMIN: AdminCatalog = { tests: [], models: [], metrics: [], components: [], llm_providers: [] }
const added = { nodes: [] as string[], models: [] as string[], metrics: [] as string[] }
const removeFrom = <T,>(arr: T[], drop: (x: T) => boolean) => { for (let i = arr.length - 1; i >= 0; i--) if (drop(arr[i])) arr.splice(i, 1) }
const metricEnums = (): unknown[][] => NODE_TYPES.map((n) => n.params_schema?.properties?.primary_metric?.enum).filter(Array.isArray) as unknown[][]

/**
 * Fusionne les déclarations admin dans les catalogues partagés. Ces registres sont importés partout
 * (palette, canevas, validateur, sélecteurs de métriques) : on les met à jour sur place plutôt que de
 * changer chaque consommateur. Idempotent : les ajouts précédents sont retirés avant d'appliquer les nouveaux.
 * Les entrées de base ne sont jamais remplacées.
 */
export function applyAdminCatalog(c: AdminCatalog): void {
  // retire l'état précédent
  for (const t of added.nodes) delete NODE_TYPE_BY_ID[t]
  removeFrom(NODE_TYPES, (n) => added.nodes.includes(n.type))
  removeFrom(MODEL_CATALOG, (m) => added.models.includes(m.id))
  for (const id of added.metrics) { delete METRIC_BY_ID[id]; MINIMIZE_METRICS.delete(id) }
  removeFrom(METRIC_DEFS, (m) => added.metrics.includes(m.id))
  for (const p of PIPELINE_TYPES) removeFrom(p.metrics, (id) => added.metrics.includes(id))
  for (const e of metricEnums()) removeFrom(e, (id) => added.metrics.includes(id as string))
  // applique le nouveau
  const nodes = c.components.filter((n) => n.type.startsWith('custom.') && !NODE_TYPE_BY_ID[n.type])
  const models = c.models.filter((m) => !MODEL_CATALOG.some((b) => b.id === m.id))
  const metrics = c.metrics.filter((m) => !METRIC_BY_ID[m.id])
  for (const n of nodes) { NODE_TYPES.push(n); NODE_TYPE_BY_ID[n.type] = n }
  MODEL_CATALOG.push(...models)
  for (const m of metrics) {
    const def: MetricDef = { id: m.id, label: m.label, direction: m.direction }
    METRIC_DEFS.push(def); METRIC_BY_ID[m.id] = def
    if (m.direction === 'minimize') MINIMIZE_METRICS.add(m.id)
    for (const t of m.task) PIPELINE_TYPE_BY_ID[t]?.metrics.push(m.id)
    for (const e of metricEnums()) e.push(m.id)
  }
  added.nodes = nodes.map((n) => n.type); added.models = models.map((m) => m.id); added.metrics = metrics.map((m) => m.id)
  Object.assign(ADMIN, c)
}
