import { useState, type MouseEvent, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { useMutation } from '@tanstack/react-query'
import { Pencil, Trash2 } from 'lucide-react'
import { Button, ErrorBanner, Modal } from './ui'

/** Actions column of a table row: optional rename (edit) and delete, each behind a modal.
 *  The backend refuses (409) a delete something still depends on; its message is shown in the modal. */
export function RowActions({ label, name, onRename, onDelete, editTitle = 'Renommer', deleteHint, editLabel, extra }: {
  label: string                      // what the row is, e.g. « le dataset churn.csv »
  name?: string                      // current name, prefilled in the rename field
  onRename?: (name: string) => Promise<unknown>
  onDelete?: () => Promise<unknown>
  editTitle?: string
  editLabel?: string                 // replaces the rename field by a plain confirm (e.g. « Repasser en candidate »)
  deleteHint?: ReactNode
  extra?: ReactNode
}) {
  const [mode, setMode] = useState<'edit' | 'delete' | null>(null)
  const [value, setValue] = useState(name ?? '')
  const close = () => { setMode(null); edit.reset(); del.reset() }
  const edit = useMutation({ meta: { toast: 'Modification enregistrée' }, mutationFn: () => onRename!(value.trim()), onSuccess: close })
  const del = useMutation({ meta: { toast: 'Supprimé' }, mutationFn: () => onDelete!(), onSuccess: close })
  const stop = (f: () => void) => (e: MouseEvent) => { e.stopPropagation(); e.preventDefault(); f() }
  return (
    <div className="flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
      {extra}
      {onRename && <button type="button" title={editTitle} aria-label={`${editTitle} ${label}`} className="rounded p-1 text-slate-500 hover:bg-slate-100 hover:text-brand-700" onClick={stop(() => { setValue(name ?? ''); setMode('edit') })}><Pencil className="h-4 w-4" /></button>}
      {onDelete && <button type="button" title="Supprimer" aria-label={`Supprimer ${label}`} className="rounded p-1 text-slate-500 hover:bg-red-50 hover:text-red-600" onClick={stop(() => setMode('delete'))}><Trash2 className="h-4 w-4" /></button>}
      {mode && createPortal(<>  {/* rendered in <body>: the table card clips (overflow) anything inside it */}
      <Modal open={mode === 'edit'} onClose={close} title={editTitle}
        footer={<><Button variant="secondary" onClick={close}>Annuler</Button><Button loading={edit.isPending} disabled={!editLabel && !value.trim()} onClick={() => edit.mutate()}>{editLabel ?? 'Enregistrer'}</Button></>}>
        <ErrorBanner error={edit.error} />
        {editLabel ? <p className="text-sm text-slate-700">{editTitle} : {label} ?</p>
          : <label className="block text-sm"><span className="text-slate-600">Nom</span>
            <input autoFocus className="input mt-1 w-full" value={value} onChange={(e) => setValue(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter' && value.trim()) edit.mutate() }} /></label>}
      </Modal>
      <Modal open={mode === 'delete'} onClose={close} title="Confirmer la suppression"
        footer={<><Button variant="secondary" onClick={close}>Annuler</Button><Button variant="danger" loading={del.isPending} onClick={() => del.mutate()}>Supprimer</Button></>}>
        <ErrorBanner error={del.error} />
        <p className="text-sm text-slate-700">Supprimer {label} ? Cette action est définitive.</p>
        {deleteHint && <p className="mt-2 text-xs text-slate-500">{deleteHint}</p>}
      </Modal></>, document.body)}
    </div>)
}
