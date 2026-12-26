import { useEffect, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { PanelLeft, PanelLeftClose, Plus, Send, Square } from 'lucide-react'
import { AnimatePresence, motion } from 'framer-motion'
import { ConversationSidebar } from './ConversationSidebar'
import { useLocation } from 'react-router-dom'
import { Markdown } from './AssistantMarkdown'
import type { ChatMessage, PlanProposal, ProposedAction } from '@contracts/src'
import { autoBus } from '@/modules/auto/autoBus'
import { locateRequest } from '@/modules/auto/resolver'
import { assistantApi } from '@/api/assistant'
import { isMocked } from '@/api/client'
import { dataApi } from '@/api/data'
import { useSession } from '@/lib/session'
import { Button, ErrorBanner, SimBadge, Spinner } from '@/components/ui'
import { EvidenceList } from '@/components/Evidence'
import { PlanProposalCard } from './PlanProposalCard'
import { answersQuestion } from './pendingQuestion'

const SUGGESTIONS = ['Quelle est la qualité de mes données ?', 'Je veux prédire churn avec un budget de 10 min', 'Lance le test final maintenant']

/** Ce que l'utilisateur regarde (workflow, exécution) : envoyé à l'assistant pour que « ce pipeline » soit sans ambiguïté. */
export function pageRefs(pathname: string): string[] {
  const wf = pathname.match(/^\/studio\/workflows\/(wf_[\w-]+)/)?.[1]
  const exec = pathname.match(/^\/studio\/executions\/(exec_[\w-]+)/)?.[1]
  return [wf, exec].filter((x): x is string => !!x)
}

/** Une réponse arrêtée par l'utilisateur n'est pas une erreur à afficher. */
export const realError = (e: unknown) => ((e as Error | null)?.name === 'AbortError' ? null : e)

export function ChatPanel({ compact }: { compact?: boolean }) {
  const { projectId, user } = useSession(); const qc = useQueryClient(); const end = useRef<HTMLDivElement>(null)
  const email = user?.email
  const [text, setText] = useState(''); const [proposals, setProposals] = useState<Record<string, PlanProposal>>({})
  // null = the latest conversation, 'new' = a blank one created on the first message, otherwise a conversation id
  const [conv, setConv] = useState<string | null>(null)
  useEffect(() => setConv(null), [projectId, email])
  const convs = useQuery({ queryKey: ['conversations', projectId, email], queryFn: () => assistantApi.conversations(email!, projectId!), enabled: !!email && !!projectId })
  // Sidebar search (titles + message text, server side), debounced so typing doesn't fire a request per key.
  const [search, setSearch] = useState('')
  const [q, setQ] = useState('')
  useEffect(() => { const t = window.setTimeout(() => setQ(search.trim()), 250); return () => clearTimeout(t) }, [search])
  useEffect(() => setSearch(''), [projectId, email])
  const found = useQuery({ queryKey: ['conversations', projectId, email, 'search', q], queryFn: () => assistantApi.conversations(email!, projectId!, q), enabled: !!email && !!projectId && !!q, placeholderData: (prev) => prev })
  const active = conv === 'new' ? null : conv ?? convs.data?.[0]?.id ?? null
  const msgs = useQuery({ queryKey: ['chat', projectId, email, conv], queryFn: () => conv === 'new' ? Promise.resolve([]) : assistantApi.messages(projectId!, email, conv ?? undefined) })
  const ds = useQuery({ queryKey: ['datasets', projectId], queryFn: () => dataApi.datasets(projectId!) })
  const dsv = ds.data?.find((d) => d.status === 'ready')?.latest_version_id
  const { pathname } = useLocation()
  const refresh = () => { qc.invalidateQueries({ queryKey: ['chat', projectId] }); qc.invalidateQueries({ queryKey: ['conversations', projectId] }) }
  // Stop: the server interrupts generation and saves nothing; the typed message stays in the input.
  const turn = useRef<{ id: string; ctrl: AbortController } | null>(null)
  const [stopped, setStopped] = useState(false)
  const send = useMutation({
    mutationFn: (m: string) => {
      const t = { id: `turn_${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`, ctrl: new AbortController() }
      turn.current = t; setStopped(false)
      const target = { ...(conv === 'new' ? { new_conversation: true } : conv ? { conversation_id: conv } : {}), client_turn_id: t.id }
      const req = assistantApi.send(projectId!, m, [...(dsv ? [dsv] : []), ...pageRefs(pathname)], email, target, t.ctrl.signal)
      return new Promise<Awaited<typeof req>>((resolve, reject) => {   // also settles when the backend ignores the signal (mocks)
        t.ctrl.signal.addEventListener('abort', () => reject(new DOMException('Réponse arrêtée', 'AbortError')))
        req.then(resolve, reject)
      })
    },
    onSuccess: (r) => { setText(''); if (r.conversation_id) setConv(r.conversation_id); refresh(); qc.invalidateQueries({ queryKey: ['audit'] }) },
    onSettled: () => { turn.current = null },
  })
  const stop = () => {
    const t = turn.current; if (!t) return
    assistantApi.cancelTurn(t.id).catch(() => undefined)
    t.ctrl.abort(); setStopped(true)
  }
  const sendError = realError(send.error)
  // Autre conversation : le message arrêté (gardé dans le champ), son avis et l'erreur d'envoi restent avec l'ancienne.
  useEffect(() => { if (stopped) { setStopped(false); setText('') } if (!send.isPending) send.reset() }, [projectId, conv]) // eslint-disable-line react-hooks/exhaustive-deps
  const rename = useMutation({ mutationFn: ({ id, title }: { id: string; title: string }) => assistantApi.renameConversation(id, email!, title), onSuccess: () => refresh() })
  const remove = useMutation({ mutationFn: (id: string) => assistantApi.deleteConversation(id, email!), onSuccess: (_, id) => { if (id === active) setConv(null); refresh() } })
  const sidebarKey = `ais.chat.sidebar.${compact ? 'compact' : 'page'}`
  const [sidebar, setSidebarState] = useState(() => { try { return (localStorage.getItem(sidebarKey) ?? (compact ? '0' : '1')) === '1' } catch { return !compact } })
  const setSidebar = (open: boolean) => { setSidebarState(open); try { localStorage.setItem(sidebarKey, open ? '1' : '0') } catch { /* stockage indisponible */ } }
  const propose = useMutation({ meta: { toast: 'Plan proposé par l’IA' }, mutationFn: ({ a }: { a: ProposedAction; id: string }) => assistantApi.propose(a.ref, dsv!), onSuccess: (p, v) => { setProposals((s) => ({ ...s, [v.id]: p })); qc.invalidateQueries({ queryKey: ['audit'] }); qc.invalidateQueries({ queryKey: ['workflows'] }) } })
  // Demandes « où est… ? » : Auto montre l'élément et répond lui-même (lignes locales, non envoyées au serveur).
  const [local, setLocal] = useState<ChatMessage[]>([])
  useEffect(() => setLocal([]), [projectId, conv])
  const ask = (t: string) => {
    // a reply to the assistant's own question ("churn", "oui") always goes to the assistant, never to the page helper
    const hit = autoBus.listening() && !answersQuestion([...(msgs.data ?? []), ...local]) ? locateRequest(t) : null
    if (!hit) { send.mutate(t); return }
    const um: ChatMessage = { id: `local-${Date.now()}`, role: 'user', text: t, ts: new Date().toISOString() }
    setLocal((l) => [...l, um]); setText(''); setStopped(false)
    let done = false
    const fallback = (line: string | null) => {
      if (done) return; done = true; clearTimeout(timer)
      if (line) setLocal((l) => [...l, { id: `${um.id}-auto`, role: 'assistant', text: line, ts: new Date().toISOString() }])
      else { setLocal((l) => l.filter((m) => m.id !== um.id)); send.mutate(t) } // rien trouvé : réponse normale
    }
    const timer = window.setTimeout(() => fallback(null), 8000) // navigation + défilement possibles avant la réponse
    autoBus.emit({ type: 'point', ...hit, reply: fallback })
  }
  const all = [...(msgs.data ?? []), ...local].sort((a, b) => a.ts.localeCompare(b.ts))
  useEffect(() => { end.current?.scrollIntoView?.({ behavior: 'smooth' }) }, [all.length, send.isPending, Object.keys(proposals).length])
  const activeTitle = conv === 'new' ? 'Nouvelle conversation' : convs.data?.find((c) => c.id === active)?.title
  // In the narrow side panel the history slides over the messages; on the full page it sits beside them.
  const pick = (id: string | null) => { setConv(id); if (compact) setSidebar(false) }
  const sidebarPanel = (
    <ConversationSidebar conversations={(search.trim() ? found.data : convs.data) ?? []} activeId={active} isNew={conv === 'new'}
      search={search} searching={!!search.trim() && (search.trim() !== q || found.isFetching)} onSearch={setSearch}
      onSelect={pick} onNew={() => pick('new')}
      onRename={email ? (id, title) => rename.mutate({ id, title }) : undefined}
      onDelete={email ? (id) => remove.mutate(id) : undefined} />
  )
  return (
    <div className="relative flex h-full min-h-0" onKeyDown={(e) => { if (e.key === 'Escape' && compact && sidebar) setSidebar(false) }}>
      <AnimatePresence initial={false}>
        {sidebar && (compact ? (
          <>
            <motion.button key="backdrop" type="button" aria-label="Fermer l'historique" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="absolute inset-0 z-10 bg-slate-900/10" onClick={() => setSidebar(false)} />
            <motion.aside key="overlay" initial={{ x: -260 }} animate={{ x: 0 }} exit={{ x: -260 }} transition={{ type: 'spring', stiffness: 380, damping: 36 }}
              className="absolute inset-y-0 left-0 z-20 w-64 border-r border-slate-200 shadow-xl">{sidebarPanel}</motion.aside>
          </>
        ) : (
          <motion.aside key="inline" initial={{ width: 0 }} animate={{ width: 208 }} exit={{ width: 0 }} transition={{ type: 'spring', stiffness: 380, damping: 36 }}
            className="shrink-0 overflow-hidden border-r border-slate-200"><div className="h-full w-52">{sidebarPanel}</div></motion.aside>
        ))}
      </AnimatePresence>
      <div className="flex min-w-0 flex-1 flex-col">
      <div className="flex items-center gap-2 border-b px-3 py-2 text-sm font-semibold">
        <button type="button" onClick={() => setSidebar(!sidebar)} aria-expanded={sidebar} aria-label={sidebar ? "Masquer l'historique" : "Afficher l'historique"} title={sidebar ? "Masquer l'historique" : "Afficher l'historique"}
          className="rounded p-1 text-slate-500 hover:bg-slate-100">
          {sidebar ? <PanelLeftClose className="h-4 w-4" /> : <PanelLeft className="h-4 w-4" />}
        </button>
        <span>Assistant</span> {isMocked('assistant') && <SimBadge />}
        {activeTitle && <span className="min-w-0 truncate text-xs font-normal text-slate-500" title={activeTitle}>· {activeTitle}</span>}
        <button type="button" title="Nouvelle conversation" aria-label="Nouvelle conversation" disabled={conv === 'new'} onClick={() => pick('new')}
          className="ml-auto shrink-0 rounded p-1 text-slate-500 hover:bg-slate-100 disabled:opacity-40"><Plus className="h-4 w-4" /></button>
      </div>
      <div className="flex-1 space-y-3 overflow-auto p-4" aria-live="polite">
        {msgs.isLoading && <Spinner shape="chat" />}
        {!msgs.isLoading && !all.length &&<div className="space-y-2 text-sm text-slate-500"><p>Je peux décrire vos données, structurer un objectif et préparer un plan de workflow à relire. Je n'exécute jamais rien moi-même.</p>{SUGGESTIONS.map((s) => <button key={s} className="block w-full rounded-md border border-slate-200 p-2 text-left text-xs hover:bg-slate-50" onClick={() => send.mutate(s)}>{s}</button>)}</div>}
        {all.map((m) => (
          <motion.div key={m.id} initial={{ opacity: 0, y: 14, scale: 0.97 }} animate={{ opacity: 1, y: 0, scale: 1 }} transition={{ type: 'spring', stiffness: 380, damping: 26 }} className={m.role === 'user' ? 'flex justify-end' : ''}>
            <div className={`max-w-[92%] rounded-2xl px-3 py-2 text-sm shadow-sm ${m.role === 'user' ? 'bg-gradient-to-br from-brand-600 to-brand-500 text-white' : 'bg-slate-100 text-slate-800'}`}>
              <Markdown text={m.text} />
              {m.role === 'assistant' && <EvidenceList items={m.evidence_refs} />}
              {m.proposed_actions?.map((a) => a.kind === 'create_proposal' && !proposals[m.id] && <Button key={a.ref} data-auto-target="chat.plan" size="sm" className="mt-2" disabled={!dsv} loading={propose.isPending && propose.variables?.id === m.id} onClick={() => propose.mutate({ a, id: m.id })}>{a.label}</Button>)}
            </div>
            {proposals[m.id] && <div className="mt-2"><PlanProposalCard proposal={proposals[m.id]} /></div>}
          </motion.div>))}
        {send.isPending && <div className="flex w-16 items-center justify-center gap-1 rounded-lg bg-slate-100 px-3 py-3" aria-label="L'assistant écrit">{[0, 1, 2].map((i) => <span key={i} className="h-1.5 w-1.5 rounded-full bg-brand-500" style={{ animation: `bounceDot 1s ease-in-out ${i * 0.15}s infinite` }} />)}</div>}
        <div ref={end} />
      </div>
      <div className="border-t p-3"><ErrorBanner error={sendError ?? propose.error ?? remove.error ?? rename.error} />
        {stopped && <p className="mb-2 text-xs text-slate-500" role="status">Réponse arrêtée. Votre message est resté dans le champ.</p>}
        <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); if (text.trim()) ask(text.trim()) }}>
          <input className="input" placeholder={compact ? 'Message…' : 'Décrivez votre objectif ou posez une question…'} value={text} onChange={(e) => setText(e.target.value)} aria-label="Message" />
          {send.isPending
            ? <Button type="button" variant="secondary" onClick={stop} aria-label="Arrêter la réponse" title="Arrêter la réponse"><Square className="h-3.5 w-3.5 fill-current" /></Button>
            : <Button type="submit" disabled={!text.trim()} aria-label="Envoyer"><Send className="h-4 w-4" /></Button>}</form></div>
      </div>
    </div>)
}
