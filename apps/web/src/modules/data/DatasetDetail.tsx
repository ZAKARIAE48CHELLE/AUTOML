import { useState } from 'react'
import { validationToast } from '@/components/Feedback'
import { useParams, Link } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import type { PreprocessStep, SplitSpec, ValidationReport, Task } from '@contracts/src'
import { ADMIN, NODE_TYPE_BY_ID } from '@contracts/src'
import { Formula } from '@/components/Formula'
import { dataApi, isProfile, type StatTestRunResponse } from '@/api/data'
import { Button, Card, EmptyState, ErrorBanner, JobProgress, Metric, Note, PageHeader, Spinner, StatusBadge, Table, Tabs } from '@/components/ui'
import { SchemaForm } from '@/components/SchemaForm'
import { StepsEditor } from '@/components/StepsEditor'
import { ValidationReportView } from '@/components/ValidationReportView'
import { Histogram } from '@/components/charts'
import { EvidenceList } from '@/components/Evidence'
import { fmtDate, fmtNum, pct, shortId } from '@/lib/format'
import { KnowledgeBasePanel } from './KnowledgeBasePage'

type Tab = 'preview' | 'profile' | 'splits' | 'prep' | 'tests'
export function DatasetDetail() {
  const { datasetId } = useParams(); const [tab, setTab] = useState<Tab>('preview')
  const dq = useQuery({ queryKey: ['dataset', datasetId], queryFn: () => dataApi.dataset(datasetId!), refetchInterval: (s) => (s.state.data?.versions.some((v) => v.status === 'importing') ? 800 : false) })
  if (dq.isLoading) return <Spinner shape="detail" />
  if (dq.error) return <ErrorBanner error={dq.error} />
  const d = dq.data!; const v = d.versions[d.versions.length - 1]
  return (
    <>
      <PageHeader title={d.name} subtitle={<>Version {v.version} · {fmtNum(v.rows)} lignes · {v.schema.length} colonnes · checksum {v.checksum}</>} actions={<StatusBadge status={v.status ?? 'ready'} />} />
      <div className="mb-4 grid grid-cols-2 gap-3 md:grid-cols-4"><Metric label="Lignes" value={fmtNum(v.rows)} /><Metric label="Colonnes" value={v.schema.length} /><Metric label="Version" value={shortId(v.id)} /><Metric label="Créé le" value={fmtDate(v.created_at)} /></div>
      {v.status === 'importing' ? <Note>Import en cours : l'aperçu et le profilage seront disponibles à la fin.</Note> : <>
        <Tabs value={tab} onChange={setTab} tabs={[{ id: 'preview', label: 'Aperçu' }, { id: 'profile', label: 'Profil' }, { id: 'splits', label: 'Splits' }, { id: 'prep', label: 'Prétraitement' }, { id: 'tests', label: 'Tests statistiques' }]} />
        {tab === 'preview' && <PreviewTab datasetId={d.id} versionId={v.id} />}
        {tab === 'profile' && <ProfileTab datasetId={d.id} versionId={v.id} />}
        {tab === 'splits' && <SplitsTab versionId={v.id} schema={v.schema} />}
        {tab === 'prep' && <PrepTab versionId={v.id} schema={v.schema} />}
        {tab === 'tests' && <TestsTab versionId={v.id} schema={v.schema} />}
      </>}
    </>)
}

/** Tests statistiques exécutables (endpoint /stat-tests) et base de connaissances E1. */
function TestsTab({ versionId, schema }: { versionId: string; schema: { name: string; dtype: string; nullable: boolean }[] }) {
  const numericCols = schema.filter((c) => c.dtype === 'int' || c.dtype === 'float')
  const catalog = useQuery({ queryKey: ['stat-tests-catalog'], queryFn: dataApi.statTests })
  const [testId, setTestId] = useState<string>('')
  const [mode, setMode] = useState<'dataset' | 'manual'>('dataset')
  const [colX, setColX] = useState<string>(numericCols[0]?.name ?? '')
  const [colY, setColY] = useState<string>(numericCols[1]?.name ?? numericCols[0]?.name ?? '')
  const [rawX, setRawX] = useState<string>('10, 12, 14, 15, 18, 20')
  const [rawY, setRawY] = useState<string>('8, 9, 11, 13, 14, 16')
  const [alpha, setAlpha] = useState<number>(0.05)
  const [params, setParams] = useState<Record<string, unknown>>({})
  const [history, setHistory] = useState<{ at: string; test: string; source: string; res: StatTestRunResponse }[]>([])

  const tests = catalog.data?.tests ?? []
  const selected = tests.find((t) => t.id === testId) ?? tests[0]
  const activeId = selected?.id ?? ''

  const parseNums = (s: string) =>
    s.split(/[\s,;]+/).map((v) => v.trim()).filter(Boolean).map(Number).filter((n) => !Number.isNaN(n))

  const run = useMutation({
    mutationFn: () => {
      const effectiveParams: Record<string, unknown> = {}
      for (const p of selected?.parameters ?? []) {
        effectiveParams[p.name] = params[p.name] !== undefined ? params[p.name] : p.default
      }
      if (mode === 'dataset') {
        return dataApi.runStatTest({
          test_id: activeId,
          dataset_version_id: versionId,
          column_x: colX,
          column_y: colY,
          params: effectiveParams,
          alpha,
        })
      }
      return dataApi.runStatTest({
        test_id: activeId,
        x: parseNums(rawX),
        y: parseNums(rawY),
        params: effectiveParams,
        alpha,
      })
    },
    onSuccess: (res) => {
      const source = mode === 'dataset' ? `${colX} vs ${colY}` : 'Saisie manuelle'
      setHistory((prev) => [{ at: new Date().toLocaleTimeString(), test: res.name, source, res }, ...prev.slice(0, 9)])
    },
  })

  return (
    <div className="space-y-6">
      <Card title="Exécuter un test statistique">
        {catalog.isLoading ? <Spinner /> : catalog.error ? <ErrorBanner error={catalog.error} /> : (
          <div className="space-y-4">
            <div className="grid gap-3 md:grid-cols-3">
              <div className="md:col-span-2">
                <label className="label" htmlFor="stat-test-select">Test statistique (source : API E1)</label>
                <select
                  id="stat-test-select"
                  className="input"
                  value={activeId}
                  onChange={(e) => { setTestId(e.target.value); setParams({}); run.reset() }}
                >
                  {tests.map((t) => (
                    <option key={t.id} value={t.id}>{t.name} ({t.category})</option>
                  ))}
                </select>
                {selected && <p className="mt-1 text-xs text-slate-500">{selected.description}</p>}
              </div>
              <div>
                <label className="label" htmlFor="stat-alpha">Seuil α (alpha)</label>
                <input
                  id="stat-alpha"
                  className="input"
                  type="number"
                  step="0.01"
                  min="0.001"
                  max="0.5"
                  value={alpha}
                  onChange={(e) => setAlpha(Number(e.target.value) || 0.05)}
                />
              </div>
            </div>

            {selected && selected.parameters.length > 0 && (
              <div className="grid gap-3 md:grid-cols-3">
                {selected.parameters.map((p) => (
                  <div key={p.name}>
                    <label className="label" htmlFor={`sp-${p.name}`}>{p.name}</label>
                    {p.type === 'enum' && p.options ? (
                      <select
                        id={`sp-${p.name}`}
                        className="input"
                        value={String(params[p.name] ?? p.default)}
                        onChange={(e) => setParams({ ...params, [p.name]: e.target.value })}
                      >
                        {p.options.map((o) => <option key={o} value={o}>{o}</option>)}
                      </select>
                    ) : (
                      <label className="flex items-center gap-2 text-sm text-slate-700">
                        <input
                          id={`sp-${p.name}`}
                          type="checkbox"
                          checked={Boolean(params[p.name] ?? p.default)}
                          onChange={(e) => setParams({ ...params, [p.name]: e.target.checked })}
                        />
                        {p.description ?? p.name}
                      </label>
                    )}
                  </div>
                ))}
              </div>
            )}

            <div className="flex gap-2">
              <Button variant={mode === 'dataset' ? 'primary' : 'secondary'} size="sm" onClick={() => setMode('dataset')}>Colonnes du dataset</Button>
              <Button variant={mode === 'manual' ? 'primary' : 'secondary'} size="sm" onClick={() => setMode('manual')}>Saisie manuelle</Button>
            </div>

            {mode === 'dataset' ? (
              numericCols.length === 0 ? (
                <p className="text-xs text-amber-700">Aucune colonne numérique disponible dans ce dataset. Utilisez la saisie manuelle.</p>
              ) : (
                <div className="grid gap-3 md:grid-cols-2">
                  <div>
                    <label className="label" htmlFor="stat-col-x">{selected?.input_labels?.[0] ?? 'Variable X'}</label>
                    <select id="stat-col-x" className="input" value={colX} onChange={(e) => setColX(e.target.value)}>
                      {numericCols.map((c) => <option key={c.name} value={c.name}>{c.name} ({c.dtype})</option>)}
                    </select>
                  </div>
                  <div>
                    <label className="label" htmlFor="stat-col-y">{selected?.input_labels?.[1] ?? 'Variable Y'}</label>
                    <select id="stat-col-y" className="input" value={colY} onChange={(e) => setColY(e.target.value)}>
                      {numericCols.map((c) => <option key={c.name} value={c.name}>{c.name} ({c.dtype})</option>)}
                    </select>
                  </div>
                </div>
              )
            ) : (
              <div className="grid gap-3 md:grid-cols-2">
                <div>
                  <label className="label" htmlFor="stat-raw-x">{selected?.input_labels?.[0] ?? 'Variable X'}</label>
                  <input id="stat-raw-x" className="input font-mono text-xs" value={rawX} onChange={(e) => setRawX(e.target.value)} />
                </div>
                <div>
                  <label className="label" htmlFor="stat-raw-y">{selected?.input_labels?.[1] ?? 'Variable Y'}</label>
                  <input id="stat-raw-y" className="input font-mono text-xs" value={rawY} onChange={(e) => setRawY(e.target.value)} />
                </div>
              </div>
            )}

            <ErrorBanner error={run.error} />
            <Button onClick={() => run.mutate()} loading={run.isPending} disabled={!activeId || (mode === 'dataset' && numericCols.length === 0)}>
              Exécuter le test
            </Button>

            {run.data && (
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-sm space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-slate-800">{run.data.name}</span>
                  <span className={`rounded px-2 py-0.5 text-xs font-medium ${run.data.decision === 'Reject H0' ? 'bg-emerald-100 text-emerald-800' : 'bg-slate-200 text-slate-700'}`}>
                    {run.data.decision}
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-3 text-xs">
                  <div><span className="text-slate-500">Statistique</span><div className="font-mono text-sm font-semibold">{run.data.statistic}</div></div>
                  <div><span className="text-slate-500">p-value</span><div className="font-mono text-sm font-semibold">{run.data.p_value.toExponential(4)}</div></div>
                  <div><span className="text-slate-500">Alpha</span><div className="font-mono text-sm font-semibold">{run.data.alpha}</div></div>
                </div>
                <p className="text-slate-700">{run.data.interpretation}</p>
                <p className="text-xs text-slate-500">Tailles : {JSON.stringify(run.data.sample_sizes)}</p>
                {run.data.warnings.length > 0 && (
                  <ul className="list-disc pl-5 text-xs text-amber-700">
                    {run.data.warnings.map((w, i) => <li key={i}>{w}</li>)}
                  </ul>
                )}
              </div>
            )}

            {history.length > 0 && (
              <div className="pt-2">
                <h4 className="mb-1 text-xs font-semibold text-slate-600">Historique des exécutions</h4>
                <Table head={['Heure', 'Test', 'Données', 'Statistique', 'p-value', 'Décision']}>
                  {history.map((h, i) => (
                    <tr key={i}>
                      <td className="td text-xs">{h.at}</td>
                      <td className="td text-xs">{h.test}</td>
                      <td className="td text-xs">{h.source}</td>
                      <td className="td font-mono text-xs">{h.res.statistic}</td>
                      <td className="td font-mono text-xs">{h.res.p_value.toExponential(3)}</td>
                      <td className="td text-xs">{h.res.decision}</td>
                    </tr>
                  ))}
                </Table>
              </div>
            )}
          </div>
        )}
      </Card>

      <KnowledgeBasePanel embedded />
      {ADMIN.tests.length > 0 && (
        <div className="space-y-2">
          <h3 className="text-sm font-semibold text-slate-700">Tests déclarés dans Admin</h3>
          <div className="grid gap-3 md:grid-cols-2">{ADMIN.tests.map((t) => (
            <Card key={t.id} title={<span>{t.name}{t.category && <span className="ml-2 rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-500">{t.category}</span>}</span>}>
              <Formula tex={t.formula} block />
              {t.description && <p className="mt-2 text-sm text-slate-600">{t.description}</p>}
            </Card>))}
          </div>
        </div>
      )}
    </div>
  )
}

function PreviewTab({ datasetId, versionId }: { datasetId: string; versionId: string }) {
  const [page, setPage] = useState(0); const size = 15
  const q = useQuery({ queryKey: ['preview', datasetId, versionId, page], queryFn: () => dataApi.preview(datasetId, versionId, size, page * size), placeholderData: (p) => p })
  if (q.isLoading) return <Spinner shape="table" />
  if (q.error) return <ErrorBanner error={q.error} />
  const p = q.data!
  return (
    <div><div className="card overflow-x-auto"><table className="w-full"><thead className="border-b bg-slate-50"><tr>{p.columns.map((c) => <th key={c.name} className="th whitespace-nowrap">{c.name}<div className="font-normal normal-case text-slate-400">{c.dtype}</div></th>)}</tr></thead>
      <tbody className="divide-y">{p.rows.map((r, i) => <tr key={i}>{p.columns.map((c) => <td key={c.name} className={`td whitespace-nowrap ${r[c.name] === null ? 'text-slate-300' : ''}`}>{r[c.name] === null ? 'null' : String(r[c.name])}</td>)}</tr>)}</tbody></table></div>
      <div className="mt-3 flex items-center justify-between text-sm text-slate-500"><span>Lignes {page * size + 1}–{Math.min((page + 1) * size, p.total)} sur {fmtNum(p.total)} (échantillon d'aperçu)</span>
        <div className="flex gap-2"><Button variant="secondary" size="sm" disabled={page === 0} onClick={() => setPage(page - 1)}>Précédent</Button><Button variant="secondary" size="sm" disabled={(page + 1) * size >= Math.min(p.total, 400)} onClick={() => setPage(page + 1)}>Suivant</Button></div></div></div>)
}

function ProfileTab({ datasetId, versionId }: { datasetId: string; versionId: string }) {
  const qc = useQueryClient(); const [started, setStarted] = useState(false)
  const q = useQuery({ queryKey: ['profile', versionId], queryFn: () => dataApi.profile(datasetId, versionId), retry: false, refetchInterval: (s) => (s.state.data && !isProfile(s.state.data) ? 700 : false) })
  const start = useMutation({ meta: { toast: 'Profilage lancé' }, mutationFn: () => dataApi.startProfile(datasetId, versionId), onSuccess: () => { setStarted(true); qc.invalidateQueries({ queryKey: ['profile', versionId] }) } })
  const r = q.data
  if (r && isProfile(r)) return (
    <div className="space-y-4">
      <p className="text-xs text-slate-500">Calculé par {r.computed_by} · {fmtNum(r.rows)} lignes</p>
      {r.alerts.length > 0 && <Card title="Alertes">{<ul className="space-y-1">{r.alerts.map((a, i) => <li key={i} className="flex items-center gap-2 text-sm"><StatusBadge status={a.severity === 'info' ? 'queued' : a.severity} />{a.column && <code className="rounded bg-slate-100 px-1 text-xs">{a.column}</code>}{a.message}</li>)}</ul>}</Card>}
      <div className="grid gap-3 md:grid-cols-2">{r.columns.map((c) => (
        <Card key={c.name} title={<span>{c.name} <span className="font-normal text-slate-400">· {c.dtype}</span></span>}>
          <div className="mb-2 flex gap-4 text-xs text-slate-500"><span>manquants : <b className={c.missing_pct > 0 ? 'text-amber-700' : ''}>{c.missing_pct} %</b></span><span>valeurs uniques : <b>{fmtNum(c.unique)}</b></span>{c.mean !== undefined && <span>moy. {c.mean} · σ {c.std} · [{c.min}, {c.max}]</span>}</div>
          {c.histogram && <Histogram data={c.histogram} />}
          {c.top && <ul className="space-y-1">{c.top.map((t) => <li key={t.value} className="flex items-center gap-2 text-xs"><span className="w-28 truncate">{t.value}</span><div className="h-2 flex-1 rounded bg-slate-100"><div className="h-full rounded bg-brand-500" style={{ width: `${Math.round((t.count / r.rows) * 100)}%` }} /></div><span className="w-12 text-right text-slate-500">{pct(t.count / r.rows)}</span></li>)}</ul>}
        </Card>))}</div></div>)
  if (r && !isProfile(r)) return <Card><div className="flex items-center gap-3"><StatusBadge status={r.status} /><JobProgress value={r.progress} status={r.status} /><span className="text-sm text-slate-500">Profilage en cours…</span></div></Card>
  return (
    <>{q.error && !started && !(q.error as any).status?.toString().startsWith('4') ? <ErrorBanner error={q.error} /> : null}
      <EmptyState title="Ce dataset n'a pas encore de profil" hint="Le profilage calcule types, valeurs manquantes, distributions et alertes. Il alimente les recommandations de prétraitement et l'assistant." action={<Button onClick={() => start.mutate()} loading={start.isPending}>Lancer le profilage</Button>} />
      <ErrorBanner error={start.error} /></>)
}

const SPLIT_TASK_OPTIONS = [
  { value: 'classification', label: 'Classification tabulaire' },
  { value: 'regression', label: 'Régression tabulaire' },
  { value: 'text_classification', label: 'Classification de texte' },
  { value: 'image_classification', label: 'Classification d\'images' },
  { value: 'recommendation', label: 'Recommandation' },
] as const

function SplitsTab({ versionId, schema }: { versionId: string; schema: { name: string; dtype: string; nullable: boolean }[] }) {
  const qc = useQueryClient(); const nt = NODE_TYPE_BY_ID['data.split']
  const [taskType, setTaskType] = useState<string>('classification')
  const [spec, setSpec] = useState<Record<string, any>>({ strategy: 'stratified', test_ratio: 0.2, cv_folds: 5, seed: 42, target: schema[schema.length - 1].name })
  const q = useQuery({ queryKey: ['splits', versionId], queryFn: () => dataApi.splits(versionId) })

  const hiddenFields = [
    ...(spec.strategy === 'group' ? [] : ['group_column']),
    ...(spec.strategy === 'time' ? [] : ['time_column']),
    ...(spec.cv_folds === 1 ? [] : ['val_ratio']),
    ...(taskType === 'text_classification' ? [] : ['text_column']),
    ...(taskType === 'image_classification' ? [] : ['image_column']),
    ...(taskType === 'recommendation' ? [] : ['user_column', 'item_column']),
  ]

  const buildPayload = (): SplitSpec => {
    const clean: Record<string, any> = { ...spec }
    for (const f of hiddenFields) delete clean[f]
    return clean as SplitSpec
  }

  const create = useMutation({
    meta: {
      toast: (res: { already_exists?: boolean } | undefined) =>
        res?.already_exists
          ? { title: 'Ce découpage existe déjà. L\'ancien découpage a été réutilisé.', tone: 'info' as const }
          : { title: 'Nouveau découpage créé avec succès.', tone: 'success' as const },
    },
    mutationFn: () => dataApi.createSplit(versionId, buildPayload()),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['splits', versionId] }),
  })
  const cols = schema.map((c) => ({ value: c.name, label: `${c.name} (${c.dtype})` }))
  return (
    <div className="grid gap-4 lg:grid-cols-3">
      <div className="lg:col-span-2">{q.isLoading ? <Spinner shape="table" /> : !q.data?.length ? <EmptyState title="Aucun split" hint="Un split fige les indices train / validation / test de façon déterministe. Le jeu de test reste réservé à l'évaluation finale." /> : (
        <Table head={['Split', 'Stratégie', 'Train', 'Validation', 'Test', 'Plis', 'Checksum']}>{q.data.map((s) => <tr key={s.id}><td className="td font-mono text-xs">{shortId(s.id)}</td><td className="td">{s.split_spec.strategy}</td><td className="td">{fmtNum(s.counts.train)}</td><td className="td">{fmtNum(s.counts.validation)}</td><td className="td">{fmtNum(s.counts.test)}</td><td className="td">{s.split_spec.cv_folds}</td><td className="td font-mono text-xs text-slate-500">{s.checksum}</td></tr>)}</Table>)}
        <p className="mt-2 text-xs text-slate-500">Les indices du jeu de test ne sont jamais exposés ici (accès réservé à l'évaluation finale).</p></div>
      <Card title="Nouveau split">
        <ErrorBanner error={create.error} />
        <div className="mb-3">
          <label className="label" htmlFor="split-task-type">Type de tâche</label>
          <select id="split-task-type" className="input" value={taskType} onChange={(e) => setTaskType(e.target.value)}>
            {SPLIT_TASK_OPTIONS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
          </select>
        </div>
        <SchemaForm schema={nt.params_schema} value={spec} onChange={setSpec} options={{ columns: cols }} hide={hiddenFields} />
        <Button className="mt-4 w-full" onClick={() => create.mutate()} loading={create.isPending}>Créer le split</Button>
        {create.data && (
          <p className={`mt-2 text-xs ${create.data.already_exists ? 'text-blue-700' : 'text-green-700'}`}>
            {create.data.already_exists
              ? `Ce découpage existe déjà. L'ancien découpage (${shortId(create.data.split_id)}) a été réutilisé.`
              : `Nouveau découpage créé avec succès (${shortId(create.data.split_id)}).`}
          </p>
        )}
      </Card>
    </div>)
}

function PrepTab({ versionId, schema }: { versionId: string; schema: { name: string; dtype: any; nullable: boolean }[] }) {
  const qc = useQueryClient()
  const [steps, setSteps] = useState<PreprocessStep[]>([]); const [target, setTarget] = useState(schema[schema.length - 1].name)
  const [report, setReport] = useState<ValidationReport>(); const [splitId, setSplitId] = useState('')
  const task: Task = ['float'].includes(schema.find((c) => c.name === target)?.dtype ?? '') ? 'regression' : 'classification'
  const specs = useQuery({ queryKey: ['specs', versionId], queryFn: () => dataApi.specs(versionId) })
  const splits = useQuery({ queryKey: ['splits', versionId], queryFn: () => dataApi.splits(versionId) })
  const rec = useMutation({ meta: { toast: 'Recommandation appliquée' }, mutationFn: () => dataApi.recommend(versionId, target, task), onSuccess: (r) => { setSteps(r.spec.steps); setReport(undefined) } })
  const val = useMutation({ meta: { toast: validationToast }, mutationFn: () => dataApi.validatePreprocess(versionId, steps, target, splitId || undefined), onSuccess: setReport })
  const save = useMutation({ meta: { toast: 'Spécification enregistrée' }, mutationFn: () => dataApi.saveSpec(versionId, steps), onSuccess: (r) => { setPrevSpec(r.spec_id); qc.invalidateQueries({ queryKey: ['specs', versionId] }) } })
  const [prevSpec, setPrevSpec] = useState('')
  const [showBefore, setShowBefore] = useState(false)
  const prev = useQuery({ queryKey: ['specprev', prevSpec, splitId], queryFn: () => dataApi.specPreview(prevSpec, splitId || undefined), enabled: !!prevSpec })
  return (
    <div className="grid gap-4 lg:grid-cols-5">
      <div className="space-y-4 lg:col-span-3">
        <Card title="Étapes ordonnées" actions={<div className="flex items-center gap-2"><select className="input w-40" aria-label="Colonne cible" value={target} onChange={(e) => setTarget(e.target.value)}>{schema.map((c) => <option key={c.name}>{c.name}</option>)}</select><Button variant="secondary" size="sm" onClick={() => rec.mutate()} loading={rec.isPending}>Recommander</Button></div>}>
          <ErrorBanner error={rec.error ?? val.error ?? save.error} />
          {rec.data && <div className="mb-3 rounded-md bg-blue-50 p-2 text-xs text-blue-800">Recommandations par règles déterministes : {rec.data.rule_ids.join(', ')}.<EvidenceList items={rec.data.evidence_refs} /></div>}
          <StepsEditor value={steps} onChange={(s) => { setSteps(s); setReport(undefined) }} columns={schema} />
          <div className="mt-4 flex gap-2"><Button variant="secondary" onClick={() => val.mutate()} loading={val.isPending}>Valider</Button><Button onClick={() => save.mutate()} loading={save.isPending} disabled={report?.status === 'error'}>Enregistrer une version</Button></div>
          {save.data && <p className="mt-2 text-xs text-green-700">Version {save.data.version} enregistrée ({save.data.content_hash}).</p>}
        </Card>
        {report && <Card title="Validation (couche données)"><ValidationReportView report={report} /></Card>}
      </div>
      <div className="space-y-4 lg:col-span-2">
        <Card title="Versions enregistrées">{!specs.data?.length ? <p className="text-sm text-slate-500">Aucune version.</p> : <ul className="space-y-1.5">{specs.data.map((s) => <li key={s.id} className="flex items-center justify-between text-sm"><button className="text-brand-700 hover:underline" onClick={() => { setSteps(s.steps); setPrevSpec(s.id) }}>v{s.version} · {s.steps.length} étape(s)</button><code className="text-xs text-slate-400">{s.content_hash}</code></li>)}</ul>}</Card>
        <Card title="Effet sur l'échantillon d'apprentissage">
          <select className="input mb-3" aria-label="Split" value={splitId} onChange={(e) => setSplitId(e.target.value)}><option value="">— split optionnel —</option>{splits.data?.map((s) => <option key={s.id} value={s.id}>{shortId(s.id)} ({s.split_spec.strategy})</option>)}</select>
          {!prevSpec ? <p className="text-xs text-slate-500">Enregistrez une version ou cliquez sur une version enregistrée pour voir le résultat du prétraitement.</p> : prev.isLoading ? <Spinner /> : prev.data && (
            <div className="space-y-3 text-sm">
              <div className="space-y-1">
                <p>Colonnes : {prev.data.columns_before} → <b>{prev.data.columns_after}</b></p>
                <p>Manquants avant : {prev.data.missing_before.map((m) => `${m.column} ${m.pct} %`).join(', ') || '—'}</p>
                <p>Manquants après : {prev.data.missing_after.map((m) => `${m.column} ${m.pct} %`).join(', ') || <b className="text-green-700">aucun</b>}</p>
                <p className="text-xs text-slate-400">Calculé sur : {prev.data.sample}</p>
              </div>
              {prev.data.preview_rows_after && prev.data.preview_rows_after.length > 0 && (
                <div>
                  <div className="mb-1.5 flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-700">{showBefore ? 'Avant prétraitement' : 'Après prétraitement'} (10 premières lignes)</span>
                    <button type="button" className="text-xs font-medium text-brand-700 hover:underline" onClick={() => setShowBefore(!showBefore)}>
                      {showBefore ? 'Voir après' : 'Comparer avant'}
                    </button>
                  </div>
                  <div className="max-h-64 overflow-auto rounded border border-slate-200">
                    <table className="w-full text-xs">
                      <thead className="border-b bg-slate-50">
                        <tr>
                          {(showBefore ? schema : (prev.data.preview_columns ?? schema)).map((c) => (
                            <th key={c.name} className="th whitespace-nowrap px-2 py-1 text-[11px]">{c.name}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y">
                        {(showBefore ? (prev.data.preview_rows_before ?? []) : prev.data.preview_rows_after).map((r, i) => (
                          <tr key={i}>
                            {(showBefore ? schema : (prev.data.preview_columns ?? schema)).map((c) => (
                              <td key={c.name} className={`td whitespace-nowrap px-2 py-1 ${r[c.name] === null || r[c.name] === undefined ? 'text-slate-300' : ''}`}>
                                {r[c.name] === null || r[c.name] === undefined ? 'null' : String(r[c.name])}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
          <ErrorBanner error={prev.error} />
        </Card>
        <Note>Le préprocesseur n'est jamais ajusté ici : E2 l'ajuste sur chaque pli d'apprentissage pour éviter toute fuite.</Note>
      </div>
    </div>)
}
void Link
