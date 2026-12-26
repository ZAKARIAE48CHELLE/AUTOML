import { useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { dataApi, type StatTestRunResponse } from '@/api/data'
import { Button, Card, ErrorBanner, Spinner, Table } from '@/components/ui'
import { parseNums } from './parseNums'

/** Exécute un test statistique E1 (/stat-tests) sur deux colonnes du dataset ou sur des valeurs saisies. */
export function StatTestRunner({ versionId, schema }: { versionId: string; schema: { name: string; dtype: string; nullable: boolean }[] }) {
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

  const x = parseNums(rawX), y = parseNums(rawY)
  const invalid = mode === 'manual' && x.invalid.length + y.invalid.length + x.ambiguous.length + y.ambiguous.length > 0
  const inputError = ({ invalid: words, ambiguous }: ReturnType<typeof parseNums>) => (<>
    {words.length > 0 && <p className="mt-1 text-xs text-red-600">Pas un nombre : {words.slice(0, 5).join(', ')}{words.length > 5 && '…'}. Corrigez la saisie pour lancer le test.</p>}
    {ambiguous.length > 0 && <p className="mt-1 text-xs text-red-600">{ambiguous.slice(0, 5).join(' et ')}{ambiguous.length > 5 && '…'} : nombre décimal ou deux valeurs ? Écrivez {ambiguous[0].replace(',', '.')} pour un décimal, ou {ambiguous[0].replace(',', ', ')} pour deux valeurs.</p>}
  </>)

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
        x: x.values,
        y: y.values,
        params: effectiveParams,
        alpha,
      })
    },
    onSuccess: (res) => {
      const source = mode === 'dataset' ? `${colX} vs ${colY}` : 'Saisie manuelle'
      setHistory((prev) => [{ at: new Date().toLocaleTimeString(), test: res.name, source, res }, ...prev.slice(0, 9)])
    },
  })

  if (catalog.data && !tests.length) return null
  return (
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
                  {inputError(x)}
                </div>
                <div>
                  <label className="label" htmlFor="stat-raw-y">{selected?.input_labels?.[1] ?? 'Variable Y'}</label>
                  <input id="stat-raw-y" className="input font-mono text-xs" value={rawY} onChange={(e) => setRawY(e.target.value)} />
                  {inputError(y)}
                </div>
              </div>
            )}

            <ErrorBanner error={run.error} />
            <Button onClick={() => run.mutate()} loading={run.isPending} disabled={!activeId || invalid || (mode === 'dataset' && numericCols.length === 0)}>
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
  )
}
