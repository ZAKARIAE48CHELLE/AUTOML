// Contrat E1 — Data Intelligence + socle (auth, projets). Le backend E1 implémente exactement ces appels.
import type * as C from '@contracts/src'
import { api, get, post } from './client'

export interface DatasetRow { id: string; project_id: string; name: string; latest_version_id?: string; rows?: number; columns?: number; status?: C.DatasetVersion['status']; created_at?: string }
export interface Preview { dataset_version_id: string; columns: C.DatasetColumn[]; rows: Record<string, string | number | null>[]; total: number; limit: number; offset: number }
export type ProfileResult = C.DataProfile | (C.Job & { kind?: string })
export const isProfile = (p: ProfileResult): p is C.DataProfile => 'columns' in p

export interface SpecPreviewResult {
  split_id?: string | null
  columns_before: number
  columns_after: number
  missing_before: { column: string; pct: number }[]
  missing_after: { column: string; pct: number }[]
  sample: string
  preview_columns?: { name: string; dtype: string }[]
  preview_rows_before?: Record<string, string | number | null>[]
  preview_rows_after?: Record<string, string | number | null>[]
}

export interface KbSummary {
  documents: number
  algorithms: number
  test_cases: number
  algorithm_categories: { category: string; count: number }[]
  document_categories: { category: string; count: number }[]
}

export interface KbDocument {
  id: number
  title: string
  category: string
  source_file: string
  content: string
  created_at?: string | null
}

export interface KbTestCase {
  id: number
  algorithm_id: number
  algorithm_name?: string
  algorithm_category?: string
  test_name: string
  test_category: string
  input_data: unknown
  expected_result: unknown
  tolerance_absolute: number
  tolerance_relative: number
  reference_source: string
  difficulty: string
  enabled: boolean
}

export interface KbAlgorithm {
  id: number
  name: string
  category: string
  description: string
  formula: string
  assumptions: string
  limitations: string
  implementation_status: 'IMPLEMENTED' | 'THEORETICAL_REFERENCE' | 'EXTENSION'
  python_module?: string | null
  python_function?: string | null
  reference_source_file?: string | null
  reference_document_id?: number | null
  test_case_count?: number
  test_cases?: KbTestCase[]
  document?: KbDocument | null
}

export interface StatTestParamDef {
  name: string
  type: 'enum' | 'boolean'
  options?: string[]
  default: string | boolean
  description?: string
}

export interface StatTestDef {
  id: string
  name: string
  category: string
  description: string
  input_types: string[]
  input_labels?: string[]
  paired?: boolean
  parameters: StatTestParamDef[]
  executable: boolean
}

export interface StatTestCatalogResponse {
  success: boolean
  total: number
  tests: StatTestDef[]
}

export interface StatTestRunPayload {
  test_id: string
  x?: number[]
  y?: number[]
  dataset_version_id?: string
  column_x?: string
  column_y?: string
  params?: Record<string, unknown>
  alpha?: number
}

export interface StatTestRunResponse {
  success: boolean
  test_id: string
  name: string
  category: string
  statistic: number
  p_value: number
  alpha: number
  decision: string
  interpretation: string
  sample_sizes: Record<string, number>
  warnings: string[]
}

export interface SplitCreateResponse {
  success: boolean
  already_exists: boolean
  split_id: string
  checksum: string
  message: string
}

export const dataApi = {
  login: (email: string, password: string) => post<{ access_token: string; refresh_token: string; user: { id: string; name: string; email: string } }>('/auth/login', { email, password }),
  projects: () => get<C.Project[]>('/projects'),
  createProject: (name: string) => post<C.Project & { project_id: string }>('/projects', { name }),
  datasets: (project_id: string) => get<DatasetRow[]>('/datasets', { project_id }),
  dataset: (id: string) => get<{ id: string; name: string; project_id: string; versions: C.DatasetVersion[] }>(`/datasets/${id}`),
  importDataset: (project_id: string, file: File) => { const f = new FormData(); f.append('file', file); f.append('project_id', project_id); return api<{ dataset_id: string; version_id: string; job_id: string }>('POST', '/datasets', { form: f }) },
  preview: (id: string, dataset_version_id?: string, limit = 25, offset = 0) => get<Preview>(`/datasets/${id}/preview`, { dataset_version_id, limit, offset }),
  startProfile: (id: string, dataset_version_id: string) => post<{ job_id: string }>(`/datasets/${id}/profile`, { dataset_version_id }),
  profile: (id: string, dataset_version_id: string) => get<ProfileResult>(`/datasets/${id}/profile`, { dataset_version_id }),
  transforms: () => get<C.PreprocessTransform[]>('/preprocessing/catalog'),
  recommend: (dataset_version_id: string, target: string, task: C.Task) => post<{ spec: { dataset_version_id: string; steps: C.PreprocessStep[] }; rule_ids: string[]; evidence_refs: C.EvidenceRef[] }>('/preprocessing/recommendations', { dataset_version_id, target, task }),
  validatePreprocess: (dataset_version_id: string, steps: C.PreprocessStep[], target?: string, split_id?: string) => post<C.ValidationReport>('/preprocessing/validate', { dataset_version_id, spec: { steps }, target, split_id }),
  saveSpec: (dataset_version_id: string, steps: C.PreprocessStep[]) => post<{ spec_id: string; version: number; content_hash: string }>('/preprocessing/specs', { dataset_version_id, spec: { steps } }),
  specs: (dataset_version_id: string) => get<C.PreprocessSpec[]>('/preprocessing/specs', { dataset_version_id }),
  specPreview: (spec_id: string, split_id?: string) => post<SpecPreviewResult>(`/preprocessing/specs/${spec_id}/preview`, split_id ? { split_id } : {}),
  createSplit: (dataset_version_id: string, split_spec: C.SplitSpec) => post<SplitCreateResponse>('/splits', { dataset_version_id, split_spec }),
  splits: (dataset_version_id: string) => get<C.SplitVersion[]>('/splits', { dataset_version_id }),
  split: (id: string) => get<C.SplitVersion>(`/splits/${id}`),
  statTests: () => get<StatTestCatalogResponse>('/stat-tests'),
  runStatTest: (payload: StatTestRunPayload) => post<StatTestRunResponse>('/stat-tests/run', payload),
  kbSummary: () => get<KbSummary>('/preprocessing/knowledge-base/summary'),
  kbDocuments: (params?: { category?: string; q?: string }) => get<KbDocument[]>('/preprocessing/knowledge-base/documents', params),
  kbAlgorithms: (params?: { category?: string; status?: string; q?: string }) => get<KbAlgorithm[]>('/preprocessing/knowledge-base/algorithms', params),
  kbAlgorithmDetail: (id: number) => get<KbAlgorithm>(`/preprocessing/knowledge-base/algorithms/${id}`),
  kbTestCases: (params?: { algorithm_id?: number; test_category?: string; difficulty?: string }) => get<KbTestCase[]>('/preprocessing/knowledge-base/test-cases', params),
}
