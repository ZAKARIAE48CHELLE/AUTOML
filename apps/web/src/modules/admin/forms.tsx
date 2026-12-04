// Formulaires de déclaration, un par E. Chacun édite un brouillon contrôlé ; la validation fait foi côté serveur.
import type { AdminMetric, AdminTest, Task } from '@contracts/src'
import { PIPELINE_TYPES } from '@contracts/src'
import type { ComponentDecl, LlmProviderInput, ModelDecl } from '@/api/admin'
import { Formula } from '@/components/Formula'
import { Field, ParamsEditor, PortsEditor } from './editors'

export interface FormProps<T> { value: T; onChange: (v: T) => void; editing: boolean }
const ID_HINT = 'Minuscules, chiffres et _ (2 à 40 caractères). Non modifiable ensuite.'

function IdField({ value, onChange, editing }: { value: string; onChange: (v: string) => void; editing: boolean }) {
  return <Field label="Identifiant" hint={editing ? undefined : ID_HINT}>{(id) => <input id={id} className="input font-mono" value={value} disabled={editing} onChange={(e) => onChange(e.target.value.trim())} />}</Field>
}

function TasksField({ value, onChange }: { value: string[]; onChange: (v: Task[]) => void }) {
  const toggle = (t: Task) => onChange((value.includes(t) ? value.filter((x) => x !== t) : [...value, t]) as Task[])
  return (
    <fieldset><legend className="label">Types de pipeline</legend>
      <div className="flex flex-wrap gap-1.5">{PIPELINE_TYPES.map((p) => (
        <label key={p.id} className={`cursor-pointer rounded-full border px-2.5 py-1 text-xs ${value.includes(p.id) ? 'border-brand-500 bg-brand-50 text-brand-700' : 'border-slate-200 text-slate-600'}`}>
          <input type="checkbox" className="sr-only" checked={value.includes(p.id)} onChange={() => toggle(p.id)} />{p.short_label ?? p.label}
        </label>))}
      </div>
    </fieldset>)
}

function FormulaField({ value, onChange, required }: { value: string; onChange: (v: string) => void; required?: boolean }) {
  return (
    <Field label={`Formule (LaTeX)${required ? '' : ' — optionnelle'}`} hint="Ex. \chi^2 = \sum_i \frac{(O_i - E_i)^2}{E_i}">
      {(id) => <><textarea id={id} className="input min-h-[70px] font-mono text-xs" value={value} onChange={(e) => onChange(e.target.value)} />
        {value.trim() && <div className="mt-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2"><Formula tex={value} block /></div>}</>}
    </Field>)
}

/* ---------- E1 · tests statistiques ---------- */
export function TestForm({ value, onChange, editing }: FormProps<AdminTest>) {
  return (
    <div className="space-y-3">
      <IdField value={value.id} editing={editing} onChange={(id) => onChange({ ...value, id })} />
      <Field label="Nom">{(id) => <input id={id} className="input" value={value.name} onChange={(e) => onChange({ ...value, name: e.target.value })} />}</Field>
      <Field label="Catégorie" hint="Ex. normalité, indépendance, comparaison de moyennes">{(id) => <input id={id} className="input" value={value.category ?? ''} onChange={(e) => onChange({ ...value, category: e.target.value || undefined })} />}</Field>
      <FormulaField required value={value.formula} onChange={(formula) => onChange({ ...value, formula })} />
      <Field label="Description">{(id) => <textarea id={id} className="input min-h-[60px]" value={value.description ?? ''} onChange={(e) => onChange({ ...value, description: e.target.value || undefined })} />}</Field>
    </div>)
}

/* ---------- E2 · modèles et métriques ---------- */
export function ModelForm({ value, onChange, editing }: FormProps<ModelDecl>) {
  return (
    <div className="space-y-3">
      <IdField value={value.id} editing={editing} onChange={(id) => onChange({ ...value, id })} />
      <div className="grid grid-cols-2 gap-3">
        <Field label="Libellé">{(id) => <input id={id} className="input" value={value.label} onChange={(e) => onChange({ ...value, label: e.target.value })} />}</Field>
        <Field label="Famille">{(id) => <input id={id} className="input" value={value.family ?? ''} placeholder="Personnalisé" onChange={(e) => onChange({ ...value, family: e.target.value || undefined })} />}</Field>
      </div>
      <TasksField value={value.task} onChange={(task) => onChange({ ...value, task })} />
      <ParamsEditor label="Hyperparamètres" value={value.hyperparameters} onChange={(hyperparameters) => onChange({ ...value, hyperparameters })} />
      <Field label="Dépendances pip" hint="Séparées par des virgules, ex. lightgbm>=4.0">
        {(id) => <input id={id} className="input font-mono text-xs" value={value.dependencies.join(', ')} onChange={(e) => onChange({ ...value, dependencies: e.target.value.split(',').map((s) => s.trim()).filter(Boolean) })} />}
      </Field>
    </div>)
}

export function MetricForm({ value, onChange, editing }: FormProps<AdminMetric>) {
  return (
    <div className="space-y-3">
      <IdField value={value.id} editing={editing} onChange={(id) => onChange({ ...value, id })} />
      <Field label="Libellé">{(id) => <input id={id} className="input" value={value.label} onChange={(e) => onChange({ ...value, label: e.target.value })} />}</Field>
      <Field label="Sens">{(id) => <select id={id} className="input" value={value.direction} onChange={(e) => onChange({ ...value, direction: e.target.value as AdminMetric['direction'] })}><option value="maximize">À maximiser</option><option value="minimize">À minimiser</option></select>}</Field>
      <TasksField value={value.task} onChange={(task) => onChange({ ...value, task })} />
      <FormulaField value={value.formula ?? ''} onChange={(formula) => onChange({ ...value, formula: formula || undefined })} />
    </div>)
}

/* ---------- E3 · fournisseurs LLM ---------- */
export function LlmForm({ value, onChange, editing }: FormProps<LlmProviderInput>) {
  const local = value.kind === 'ollama' || value.kind === 'other'
  return (
    <div className="space-y-3">
      <IdField value={value.id} editing={editing} onChange={(id) => onChange({ ...value, id })} />
      <div className="grid grid-cols-2 gap-3">
        <Field label="Nom">{(id) => <input id={id} className="input" value={value.name} onChange={(e) => onChange({ ...value, name: e.target.value })} />}</Field>
        <Field label="Fournisseur">{(id) => <select id={id} className="input" value={value.kind} onChange={(e) => onChange({ ...value, kind: e.target.value })}>
          <option value="openai">OpenAI</option><option value="anthropic">Anthropic</option><option value="mistral">Mistral</option><option value="ollama">Ollama (local)</option><option value="other">Autre (compatible OpenAI)</option></select>}</Field>
      </div>
      <Field label="Modèle" hint="Ex. llama3.1 pour Ollama">{(id) => <input id={id} className="input font-mono" value={value.model} onChange={(e) => onChange({ ...value, model: e.target.value })} />}</Field>
      <Field label={`URL de base${local ? '' : ' — optionnelle'}`} hint={local ? 'Ex. http://ollama:11434 (réseau docker) ou http://host.docker.internal:11434' : undefined}>
        {(id) => <input id={id} className="input font-mono text-xs" value={value.base_url ?? ''} onChange={(e) => onChange({ ...value, base_url: e.target.value || undefined })} />}
      </Field>
      <Field label="Clé API" hint={editing ? "Laisser vide pour garder la clé actuelle. Elle est chiffrée côté serveur et n'est jamais réaffichée." : 'Chiffrée côté serveur, jamais réaffichée. Inutile pour Ollama.'}>
        {(id) => <input id={id} type="password" autoComplete="off" className="input font-mono" value={value.api_key ?? ''} onChange={(e) => onChange({ ...value, api_key: e.target.value || null })} />}
      </Field>
    </div>)
}

/* ---------- E4 · composants du studio ---------- */
export const COMPONENT_TEMPLATE = `def run(inputs, params):
    """inputs : {port_d_entree: [références]} ; params : valeurs saisies dans le studio.
    Renvoie {port_de_sortie: valeur}. S'exécute dans le bac à sable (sans réseau, temps et mémoire limités)."""
    split = inputs["split"][0]
    return {"out": split}
`
export function ComponentForm({ value, onChange, editing }: FormProps<ComponentDecl>) {
  return (
    <div className="space-y-3">
      <IdField value={value.id} editing={editing} onChange={(id) => onChange({ ...value, id })} />
      <Field label="Nom affiché dans la palette">{(id) => <input id={id} className="input" value={value.label} onChange={(e) => onChange({ ...value, label: e.target.value })} />}</Field>
      <Field label="Description">{(id) => <input id={id} className="input" value={value.description ?? ''} onChange={(e) => onChange({ ...value, description: e.target.value || undefined })} />}</Field>
      <div className="grid grid-cols-2 gap-3">
        <PortsEditor label="Ports d'entrée" value={value.input_ports} onChange={(input_ports) => onChange({ ...value, input_ports })} />
        <PortsEditor label="Ports de sortie" min={1} value={value.output_ports} onChange={(output_ports) => onChange({ ...value, output_ports })} />
      </div>
      <ParamsEditor label="Paramètres (formulaire du nœud)" value={value.params} onChange={(params) => onChange({ ...value, params })} />
      <Field label="Code Python" hint="Doit définir run(inputs, params) au premier niveau. Bibliothèques disponibles : stdlib, numpy, pandas.">
        {(id) => <textarea id={id} spellCheck={false} className="input min-h-[220px] font-mono text-xs leading-relaxed" value={value.code}
          onKeyDown={(e) => { if (e.key === 'Tab') { e.preventDefault(); const t = e.currentTarget; const s = t.selectionStart; onChange({ ...value, code: value.code.slice(0, s) + '    ' + value.code.slice(t.selectionEnd) }); requestAnimationFrame(() => { t.selectionStart = t.selectionEnd = s + 4 }) } }}
          onChange={(e) => onChange({ ...value, code: e.target.value })} />}
      </Field>
    </div>)
}
