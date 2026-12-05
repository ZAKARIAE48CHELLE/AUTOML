import { useEffect, useRef, useState } from 'react'
import { MessageSquare, Pencil, Plus, Search, Trash2, X } from 'lucide-react'
import type { ConversationSummary } from '@contracts/src'
import { groupConversations, lastActivity, relativeTime } from './conversationGroups'

interface Props {
  conversations: ConversationSummary[]
  activeId: string | null
  isNew: boolean
  search: string
  searching?: boolean
  onSearch: (q: string) => void
  onSelect: (id: string) => void
  onNew: () => void
  onRename?: (id: string, title: string) => void
  onDelete?: (id: string) => void
}

/** Conversation history, grouped by recency (Antigravity-style side list), with search and rename. */
export function ConversationSidebar({ conversations, activeId, isNew, search, searching, onSearch, onSelect, onNew, onRename, onDelete }: Props) {
  return (
    <nav aria-label="Conversations" className="flex h-full w-full flex-col bg-slate-50">
      <div className="space-y-2 p-2">
        <button type="button" onClick={onNew} disabled={isNew}
          className="flex w-full items-center gap-2 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 shadow-sm hover:bg-slate-100 disabled:opacity-50">
          <Plus className="h-3.5 w-3.5" /> Nouvelle conversation
        </button>
        <div className="relative">
          <Search className="pointer-events-none absolute left-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
          <input type="search" value={search} onChange={(e) => onSearch(e.target.value)} onKeyDown={(e) => { if (e.key === 'Escape' && search) { e.stopPropagation(); onSearch('') } }}
            placeholder="Rechercher…" aria-label="Rechercher dans les conversations"
            className="w-full rounded-lg border border-slate-200 bg-white py-1.5 pl-7 pr-7 text-xs text-slate-700 outline-none placeholder:text-slate-400 focus:border-brand-500 focus:ring-1 focus:ring-brand-500 [&::-webkit-search-cancel-button]:hidden" />
          {search && (
            <button type="button" onClick={() => onSearch('')} aria-label="Effacer la recherche" title="Effacer"
              className="absolute right-1.5 top-1/2 -translate-y-1/2 rounded p-0.5 text-slate-400 hover:text-slate-700"><X className="h-3.5 w-3.5" /></button>
          )}
        </div>
      </div>
      <div className={`flex-1 overflow-y-auto px-2 pb-2 transition-opacity ${searching ? 'opacity-60' : ''}`}>
        {isNew && !search && <Item title="Nouvelle conversation" meta="brouillon" active onClick={() => undefined} />}
        {!conversations.length && !isNew && !search && <p className="px-2 py-4 text-center text-xs text-slate-400">Aucune conversation pour l'instant.</p>}
        {!conversations.length && !!search && !searching && <p className="px-2 py-4 text-center text-xs text-slate-400">Aucun résultat pour « {search} ».</p>}
        {groupConversations(conversations).map((g) => (
          <section key={g.label} className="mt-2">
            <h3 className="px-2 pb-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">{g.label}</h3>
            {g.items.map((c) => (
              <Item key={c.id} title={c.title} meta={relativeTime(lastActivity(c))} active={!isNew && c.id === activeId}
                onClick={() => onSelect(c.id)} onRename={onRename && ((t) => onRename(c.id, t))} onDelete={onDelete && (() => onDelete(c.id))} />
            ))}
          </section>
        ))}
      </div>
    </nav>
  )
}

function Item({ title, meta, active, onClick, onRename, onDelete }: {
  title: string; meta: string; active: boolean; onClick: () => void; onRename?: (title: string) => void; onDelete?: () => void
}) {
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(title)
  const input = useRef<HTMLInputElement>(null)
  useEffect(() => { if (editing) { setDraft(title); input.current?.select() } }, [editing, title])
  const commit = () => {
    const t = draft.split(/\s+/).filter(Boolean).join(' ')
    setEditing(false)
    if (t && t !== title) onRename?.(t)
  }

  if (editing) {
    return (
      <div className="flex items-center gap-2 rounded-md bg-white px-2 py-1 ring-1 ring-brand-500">
        <MessageSquare className="h-3.5 w-3.5 shrink-0 text-slate-400" />
        <input ref={input} autoFocus value={draft} maxLength={120} aria-label="Nouveau nom de la conversation"
          onChange={(e) => setDraft(e.target.value)} onBlur={commit}
          onKeyDown={(e) => { if (e.key === 'Enter') commit(); if (e.key === 'Escape') { e.stopPropagation(); setEditing(false) } }}
          className="min-w-0 flex-1 bg-transparent text-xs text-slate-800 outline-none" />
      </div>
    )
  }

  const actionColor = active ? 'text-white/80 hover:bg-white/20 hover:text-white' : 'text-slate-400 hover:bg-white hover:text-slate-700'
  return (
    <div className={`group relative flex items-center rounded-md ${active ? 'bg-gradient-to-r from-brand-600 to-brand-500 text-white shadow-sm' : 'text-slate-700 hover:bg-slate-200/70'}`}>
      <button type="button" onClick={onClick} onDoubleClick={() => onRename && setEditing(true)} aria-current={active ? 'true' : undefined} title={title}
        className={`flex min-w-0 flex-1 items-center gap-2 px-2 py-1.5 text-left text-xs ${active ? 'font-medium' : ''}`}>
        <MessageSquare className={`h-3.5 w-3.5 shrink-0 ${active ? '' : 'opacity-60'}`} />
        <span className="min-w-0 flex-1 truncate">{title}</span>
        <span className={`shrink-0 text-[10px] ${active ? 'text-white/75' : 'text-slate-400'} ${onRename || onDelete ? 'group-focus-within:invisible group-hover:invisible' : ''}`}>{meta}</span>
      </button>
      {(onRename || onDelete) && (
        <div className="absolute right-1 hidden items-center gap-0.5 group-focus-within:flex group-hover:flex">
          {onRename && (
            <button type="button" aria-label={`Renommer « ${title} »`} title="Renommer" onClick={() => setEditing(true)} className={`rounded p-1 ${actionColor}`}>
              <Pencil className="h-3.5 w-3.5" />
            </button>
          )}
          {onDelete && (
            <button type="button" aria-label={`Supprimer « ${title} »`} title="Supprimer"
              onClick={() => { if (window.confirm(`Supprimer « ${title} » ?`)) onDelete() }}
              className={`rounded p-1 ${active ? 'text-white/80 hover:bg-white/20' : 'text-slate-400 hover:bg-white'} hover:text-red-600`}>
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      )}
    </div>
  )
}
