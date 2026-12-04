// Petits éditeurs réutilisés par les formulaires admin : champ libellé, liste de paramètres, liste de ports.
import { useId, type ReactNode } from 'react'
import { Plus, Trash2 } from 'lucide-react'
import { NODE_TYPES } from '@contracts/src'
import type { ParamDecl, PortDecl } from '@/api/admin'
import { Button } from '@/components/ui'

export const PORT_TYPES = [...new Set(NODE_TYPES.filter((n) => !n.type.startsWith('custom.')).flatMap((n) => [...n.input_ports, ...n.output_ports].map((p) => p.type)))].sort()

export function Field({ label, hint, children }: { label: string; hint?: string; children: (id: string) => ReactNode }) {
  const id = useId()
  return <div><label className="label" htmlFor={id}>{label}</label>{children(id)}{hint && <p className="mt-1 text-[11px] text-slate-400">{hint}</p>}</div>
}

const num = (v: string): number | undefined => (v.trim() === '' || Number.isNaN(Number(v)) ? undefined : Number(v))
const setAt = <T,>(list: T[], i: number, patch: Partial<T>): T[] => list.map((x, j) => (j === i ? { ...x, ...patch } : x))

function parseDefault(p: ParamDecl, raw: string): ParamDecl['default'] {
  if (raw.trim() === '') return undefined
  if (p.type === 'boolean') return raw === 'true'
  if (p.type === 'integer' || p.type === 'number') return num(raw)
  return raw
}

/** Hyperparamètres (E2) ou paramètres de composant (E4) → propriétés JSON Schema côté serveur. */
export function ParamsEditor({ value, onChange, label }: { value: ParamDecl[]; onChange: (v: ParamDecl[]) => void; label: string }) {
  return (
    <div>
      <div className="label">{label}</div>
      <div className="space-y-2">{value.map((p, i) => (
        <div key={i} className="grid grid-cols-12 gap-1.5 rounded-lg border border-slate-200 p-2">
          <input className="input col-span-3 font-mono" aria-label="Nom" placeholder="nom" value={p.name} onChange={(e) => onChange(setAt(value, i, { name: e.target.value }))} />
          <select className="input col-span-2" aria-label="Type" value={p.type} onChange={(e) => onChange(setAt(value, i, { type: e.target.value as ParamDecl['type'], default: undefined }))}>
            <option value="integer">entier</option><option value="number">réel</option><option value="string">texte</option><option value="boolean">booléen</option>
          </select>
          <input className="input col-span-3" aria-label="Libellé" placeholder="libellé" value={p.title ?? ''} onChange={(e) => onChange(setAt(value, i, { title: e.target.value || undefined }))} />
          <input className="input col-span-2" aria-label="Défaut" placeholder="défaut" value={p.default === undefined ? '' : String(p.default)} onChange={(e) => onChange(setAt(value, i, { default: parseDefault(p, e.target.value) }))} />
          <Button type="button" variant="ghost" size="sm" className="col-span-2" aria-label={`Supprimer ${p.name || 'le paramètre'}`} onClick={() => onChange(value.filter((_, j) => j !== i))}><Trash2 className="h-3.5 w-3.5" /></Button>
          {(p.type === 'integer' || p.type === 'number') && <>
            <input className="input col-span-3" aria-label="Minimum" placeholder="min" value={p.minimum ?? ''} onChange={(e) => onChange(setAt(value, i, { minimum: num(e.target.value) }))} />
            <input className="input col-span-3" aria-label="Maximum" placeholder="max" value={p.maximum ?? ''} onChange={(e) => onChange(setAt(value, i, { maximum: num(e.target.value) }))} />
          </>}
          {p.type === 'string' && <input className="input col-span-6" aria-label="Choix" placeholder="choix séparés par des virgules (optionnel)" value={(p.choices ?? []).join(', ')}
            onChange={(e) => onChange(setAt(value, i, { choices: e.target.value.split(',').map((s) => s.trim()).filter(Boolean) }))} />}
        </div>))}
      </div>
      <Button type="button" variant="secondary" size="sm" className="mt-2" onClick={() => onChange([...value, { name: '', type: 'number' }])}><Plus className="h-3.5 w-3.5" />Ajouter</Button>
    </div>)
}

export function PortsEditor({ value, onChange, label, min = 0 }: { value: PortDecl[]; onChange: (v: PortDecl[]) => void; label: string; min?: number }) {
  return (
    <div>
      <div className="label">{label}</div>
      <div className="space-y-1.5">{value.map((p, i) => (
        <div key={i} className="flex gap-1.5">
          <input className="input font-mono" aria-label="Nom du port" placeholder="nom" value={p.name} onChange={(e) => onChange(setAt(value, i, { name: e.target.value }))} />
          <select className="input" aria-label="Type du port" value={p.type} onChange={(e) => onChange(setAt(value, i, { type: e.target.value }))}>{PORT_TYPES.map((t) => <option key={t}>{t}</option>)}</select>
          <Button type="button" variant="ghost" size="sm" disabled={value.length <= min} aria-label={`Supprimer le port ${p.name}`} onClick={() => onChange(value.filter((_, j) => j !== i))}><Trash2 className="h-3.5 w-3.5" /></Button>
        </div>))}
      </div>
      <Button type="button" variant="secondary" size="sm" className="mt-2" onClick={() => onChange([...value, { name: '', type: PORT_TYPES[0] }])}><Plus className="h-3.5 w-3.5" />Ajouter un port</Button>
    </div>)
}
