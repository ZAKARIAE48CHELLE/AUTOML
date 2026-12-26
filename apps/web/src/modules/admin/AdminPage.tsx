// Admin : déclarations partagées par E1–E4. Chaque enregistrement recharge le catalogue admin du client
// (palette du studio, catalogue de modèles, métriques, tests de la page dataset) sans recharger la page.
import { useState, type ReactNode } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { FlaskConical, Pencil, Plus, Trash2 } from 'lucide-react'
import type { AdminLlmProvider } from '@contracts/src'
import { adminApi, type DeclInputs, type DeclKind, type DeclTypes, type SandboxResult } from '@/api/admin'
import { Button, Card, EmptyState, ErrorBanner, Modal, Note, PageHeader, Spinner, Tabs } from '@/components/ui'
import { Formula } from '@/components/Formula'
import { adminCatalogError, loadAdminCatalog } from '@/lib/adminCatalog'
import { COMPONENT_TEMPLATE, ComponentForm, LlmForm, MetricForm, ModelForm, TestForm } from './forms'

type TabId = 'tests' | 'models' | 'metrics' | 'llm-providers' | 'components'
const TABS: { id: TabId; label: string }[] = [
  { id: 'tests', label: 'E1 · Tests' }, { id: 'models', label: 'E2 · Modèles' }, { id: 'metrics', label: 'E2 · Métriques' },
  { id: 'llm-providers', label: 'E3 · LLM' }, { id: 'components', label: 'E4 · Composants' },
]

export function AdminPage() {
  const [tab, setTab] = useState<TabId>('tests')
  return (
    <>
      <PageHeader title="Administration" subtitle="Déclarations partagées par E1–E4 : elles apparaissent aussitôt dans les écrans concernés et sont lues par les services via GET /admin/catalog." />
      {adminCatalogError && <div className="mb-4"><Note tone="warn">Catalogue admin indisponible au démarrage ({adminCatalogError}) : l'application utilise les catalogues de base.</Note></div>}
      <Tabs value={tab} onChange={setTab} tabs={TABS} />
      {tab === 'tests' && <DeclTab kind="tests" noun="test" blank={() => ({ id: '', name: '', formula: '' })} Form={TestForm}
        row={(t) => <><div className="font-medium">{t.name}{t.category && <span className="ml-2 text-xs text-slate-400">{t.category}</span>}</div><Formula tex={t.formula} className="mt-1 text-sm" /></>} />}
      {tab === 'models' && <DeclTab kind="models" noun="modèle" blank={() => ({ id: '', label: '', task: ['classification'], hyperparameters: [], dependencies: [] })} Form={ModelForm}
        row={(m) => <><div className="font-medium">{m.label} <span className="text-xs text-slate-400">{m.family ?? 'Personnalisé'}</span></div><div className="text-xs text-slate-500">{m.task.join(', ')} · {m.hyperparameters.length} hyperparamètre(s){m.dependencies.length ? ` · ${m.dependencies.join(', ')}` : ''}</div></>} />}
      {tab === 'metrics' && <DeclTab kind="metrics" noun="métrique" blank={() => ({ id: '', label: '', task: ['classification'], direction: 'maximize' })} Form={MetricForm}
        row={(m) => <><div className="font-medium">{m.label} <span className="text-xs text-slate-400">{m.direction === 'maximize' ? '↑ maximiser' : '↓ minimiser'}</span></div><div className="text-xs text-slate-500">{m.task.join(', ')}</div>{m.formula && <Formula tex={m.formula} className="mt-1 text-sm" />}</>} />}
      {tab === 'llm-providers' && <DeclTab kind="llm-providers" noun="fournisseur" blank={() => ({ id: '', name: '', kind: 'ollama', model: '', base_url: 'http://ollama:11434' })}
        toInput={(p: AdminLlmProvider) => ({ id: p.id, name: p.name, kind: p.kind, model: p.model, base_url: p.base_url, api_key: null })}
        Form={LlmForm}
        row={(p) => <><div className="font-medium">{p.name} <span className="text-xs text-slate-400">{p.kind} · {p.model}</span></div><div className="text-xs text-slate-500">{p.base_url ?? 'URL par défaut du fournisseur'} · {p.has_api_key ? `clé ${p.api_key_hint ?? 'enregistrée'}` : 'sans clé'}</div></>} />}
      {tab === 'components' && <DeclTab kind="components" noun="composant" Form={ComponentForm} extra={(c) => <TestButton id={c.id} />}
        blank={() => ({ id: '', label: '', input_ports: [{ name: 'split', type: 'Split' }], output_ports: [{ name: 'out', type: 'Split' }], params: [], code: COMPONENT_TEMPLATE })}
        row={(c) => <><div className="font-medium">{c.label} <code className="text-xs text-slate-400">custom.{c.id}</code></div><div className="text-xs text-slate-500">entrées : {c.input_ports.map((p) => `${p.name}:${p.type}`).join(', ') || '—'} · sorties : {c.output_ports.map((p) => `${p.name}:${p.type}`).join(', ')} · {c.params.length} paramètre(s)</div></>} />}
    </>)
}

interface DeclTabProps<K extends DeclKind> {
  kind: K; noun: string
  blank: () => DeclInputs[K]
  toInput?: (d: DeclTypes[K]) => DeclInputs[K]
  Form: (p: { value: DeclInputs[K]; onChange: (v: DeclInputs[K]) => void; editing: boolean }) => ReactNode
  row: (d: DeclTypes[K]) => ReactNode
  extra?: (d: DeclTypes[K]) => ReactNode
}

/** Accord : « métrique » est le seul nom féminin de la page. */
const fem = (noun: string) => (noun === 'métrique' ? 'e' : '')
const article = (noun: string) => `un${fem(noun)} ${noun}`

function DeclTab<K extends DeclKind>({ kind, noun, blank, toInput, Form, row, extra }: DeclTabProps<K>) {
  const qc = useQueryClient()
  const list = useQuery({ queryKey: ['admin', kind], queryFn: () => adminApi.list(kind) })
  const [draft, setDraft] = useState<{ value: DeclInputs[K]; editing: boolean } | null>(null)
  const refresh = async () => { await loadAdminCatalog(); await qc.invalidateQueries({ queryKey: ['admin'] }); await qc.invalidateQueries({ queryKey: ['models'] }) }
  const save = useMutation({
    meta: { toast: (_d: unknown, v: { editing: boolean }) => (v.editing ? `${noun} mis${fem(noun)} à jour` : `${noun} déclaré${fem(noun)}`) },
    mutationFn: (d: { value: DeclInputs[K]; editing: boolean }) => (d.editing ? adminApi.update(kind, d.value.id, d.value) : adminApi.create(kind, d.value)),
    onSuccess: async () => { setDraft(null); await refresh() },
  })
  const remove = useMutation({ meta: { toast: `${noun} supprimé${fem(noun)}` }, mutationFn: (id: string) => adminApi.remove(kind, id), onSuccess: refresh })
  const open = (value: DeclInputs[K], editing: boolean) => { save.reset(); setDraft({ value, editing }) }

  if (list.isLoading) return <Spinner shape="table" />
  if (list.error) return <ErrorBanner error={list.error} />
  const items = list.data ?? []
  return (
    <Card title={`${items.length} ${noun}(s) déclaré${fem(noun)}(s)`} actions={<Button size="sm" onClick={() => open(blank(), false)}><Plus className="h-3.5 w-3.5" />Déclarer {article(noun)}</Button>}>
      {remove.error && <div className="mb-3"><ErrorBanner error={remove.error} onClose={() => remove.reset()} /></div>}
      {!items.length ? <EmptyState title={`Auc${article(noun)} déclaré${fem(noun)}`} hint="Les déclarations s'ajoutent au catalogue de base, sans le remplacer." /> : (
        <ul className="divide-y divide-slate-100">{items.map((d) => (
          <li key={d.id} className="flex items-start justify-between gap-3 py-2.5">
            <div className="min-w-0"><code className="text-[11px] text-slate-400">{d.id}</code>{row(d)}</div>
            <div className="flex shrink-0 gap-1">{extra?.(d)}
              <Button variant="ghost" size="sm" aria-label={`Modifier ${d.id}`} onClick={() => open(toInput ? toInput(d) : (d as unknown as DeclInputs[K]), true)}><Pencil className="h-3.5 w-3.5" /></Button>
              <Button variant="ghost" size="sm" aria-label={`Supprimer ${d.id}`} loading={remove.isPending && remove.variables === d.id}
                onClick={() => { if (window.confirm(`Supprimer « ${d.id} » ? Les workflows qui l'utilisent ne seront plus valides.`)) remove.mutate(d.id) }}><Trash2 className="h-3.5 w-3.5" /></Button>
            </div>
          </li>))}
        </ul>)}
      <Modal open={!!draft} onClose={() => setDraft(null)} title={draft?.editing ? `Modifier « ${draft.value.id} »` : `Déclarer ${article(noun)}`}
        footer={<><Button variant="secondary" onClick={() => setDraft(null)}>Annuler</Button><Button loading={save.isPending} onClick={() => draft && save.mutate(draft)}>Enregistrer</Button></>}>
        {save.error && <div className="mb-3"><ErrorBanner error={save.error} /></div>}
        {draft && <Form value={draft.value} editing={draft.editing} onChange={(value) => setDraft({ ...draft, value })} />}
      </Modal>
    </Card>)
}

/** Exécute le composant une fois dans le bac à sable avec des entrées d'essai. */
function TestButton({ id }: { id: string }) {
  const [open, setOpen] = useState(false); const [inputs, setInputs] = useState('{\n  "split": ["split_demo"]\n}'); const [params, setParams] = useState('{}')
  const [parseError, setParseError] = useState<string | null>(null)
  const run = useMutation({ mutationFn: (v: { inputs: Record<string, unknown>; params: Record<string, unknown> }) => adminApi.testComponent(id, v.inputs, v.params) })
  const submit = () => {
    try { setParseError(null); run.mutate({ inputs: JSON.parse(inputs), params: JSON.parse(params) }) } catch (e) { setParseError(`JSON invalide : ${e instanceof Error ? e.message : String(e)}`) }
  }
  const r: SandboxResult | undefined = run.data
  return (
    <>
      <Button variant="ghost" size="sm" aria-label={`Tester ${id} dans le bac à sable`} onClick={() => { run.reset(); setOpen(true) }}><FlaskConical className="h-3.5 w-3.5" /></Button>
      <Modal open={open} onClose={() => setOpen(false)} title={`Tester custom.${id}`} footer={<Button loading={run.isPending} onClick={submit}>Exécuter</Button>}>
        <div className="space-y-3">
          <div><label className="label" htmlFor={`ti-${id}`}>inputs (JSON)</label><textarea id={`ti-${id}`} className="input min-h-[80px] font-mono text-xs" value={inputs} onChange={(e) => setInputs(e.target.value)} /></div>
          <div><label className="label" htmlFor={`tp-${id}`}>params (JSON)</label><textarea id={`tp-${id}`} className="input min-h-[50px] font-mono text-xs" value={params} onChange={(e) => setParams(e.target.value)} /></div>
          {parseError && <Note tone="warn">{parseError}</Note>}
          {run.error && <ErrorBanner error={run.error} />}
          {r && <div className="space-y-2 text-xs">
            <div className={r.status === 'succeeded' ? 'font-medium text-emerald-700' : 'font-medium text-red-700'}>{r.status} · {r.duration_ms} ms{r.error ? ` · ${r.error}` : ''}</div>
            {r.outputs && <pre className="overflow-x-auto rounded-lg bg-slate-900 p-2 text-slate-100">{JSON.stringify(r.outputs, null, 2)}</pre>}
            {(r.stdout || r.stderr) && <pre className="max-h-40 overflow-auto rounded-lg bg-slate-100 p-2 text-slate-700">{r.stdout}{r.stderr}</pre>}
          </div>}
        </div>
      </Modal>
    </>)
}
