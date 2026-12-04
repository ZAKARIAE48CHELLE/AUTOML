// Service admin : déclarations partagées par E1–E4 (tests, modèles, métriques, fournisseurs LLM, composants studio).
import type { AdminCatalog, AdminLlmProvider, AdminMetric, AdminTest } from '@contracts/src'
import { del, get, post, put } from './client'

export type DeclKind = 'tests' | 'models' | 'metrics' | 'llm-providers' | 'components'
export interface ParamDecl { name: string; type: 'integer' | 'number' | 'string' | 'boolean'; title?: string; default?: string | number | boolean; minimum?: number; maximum?: number; choices?: (string | number)[] }
export interface PortDecl { name: string; type: string; multiple?: boolean }
export interface ModelDecl { id: string; label: string; family?: string; task: string[]; hyperparameters: ParamDecl[]; dependencies: string[] }
export interface ComponentDecl { id: string; label: string; description?: string; input_ports: PortDecl[]; output_ports: PortDecl[]; params: ParamDecl[]; code: string }
/** api_key : écrite seulement (absente = conservée, "" = supprimée) ; jamais renvoyée. */
export type LlmProviderInput = Omit<AdminLlmProvider, 'has_api_key' | 'api_key_hint'> & { api_key?: string | null }
export interface SandboxResult { status: 'succeeded' | 'failed' | 'timeout'; outputs: Record<string, unknown> | null; error: string | null; duration_ms: number; stdout: string; stderr: string }

export interface DeclTypes { tests: AdminTest; models: ModelDecl; metrics: AdminMetric; 'llm-providers': AdminLlmProvider; components: ComponentDecl }
export interface DeclInputs { tests: AdminTest; models: ModelDecl; metrics: AdminMetric; 'llm-providers': LlmProviderInput; components: ComponentDecl }

export const adminApi = {
  catalog: () => get<AdminCatalog>('/admin/catalog'),
  list: <K extends DeclKind>(kind: K) => get<DeclTypes[K][]>(`/admin/${kind}`),
  create: <K extends DeclKind>(kind: K, body: DeclInputs[K]) => post<DeclTypes[K]>(`/admin/${kind}`, body),
  update: <K extends DeclKind>(kind: K, id: string, body: DeclInputs[K]) => put<DeclTypes[K]>(`/admin/${kind}/${encodeURIComponent(id)}`, body),
  remove: (kind: DeclKind, id: string) => del<void>(`/admin/${kind}/${encodeURIComponent(id)}`),
  testComponent: (id: string, inputs: Record<string, unknown>, params: Record<string, unknown>) =>
    post<SandboxResult>(`/admin/components/${encodeURIComponent(id)}/test`, { inputs, params }),
}
