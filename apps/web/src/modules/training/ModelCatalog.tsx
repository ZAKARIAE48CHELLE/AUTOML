import { useState, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Lock, Search, Filter, X, SlidersHorizontal } from 'lucide-react'
import { trainingApi } from '@/api/training'
import { Card, ErrorBanner, PageHeader, Spinner, Note, Button } from '@/components/ui'
import { closedReason } from './closedModel'

export function ModelCatalog() {
  const [modality, setModality] = useState<'tabular' | 'all'>('tabular')
  const [search, setSearch] = useState('')
  const [selectedFamily, setSelectedFamily] = useState<string>('all')
  const [selectedTask, setSelectedTask] = useState<string>('all')

  const q = useQuery({
    queryKey: ['models', modality],
    queryFn: () => trainingApi.models(undefined, modality),
  })
  const res = useQuery({ queryKey: ['resources'], queryFn: trainingApi.resources })

  const families = useMemo(() => {
    if (!q.data) return []
    return Array.from(new Set(q.data.map((m) => m.family))).sort()
  }, [q.data])

  const tasks = useMemo(() => {
    if (!q.data) return []
    const all = new Set<string>()
    q.data.forEach((m) => m.task.forEach((t) => all.add(t)))
    return Array.from(all).sort()
  }, [q.data])

  const filtered = useMemo(() => {
    if (!q.data) return []
    return q.data.filter((m) => {
      if (selectedFamily !== 'all' && m.family !== selectedFamily) return false
      if (selectedTask !== 'all' && !m.task.includes(selectedTask as any)) return false
      if (search.trim()) {
        const term = search.toLowerCase().trim()
        const matchName = m.label.toLowerCase().includes(term) || m.id.toLowerCase().includes(term)
        const matchFamily = m.family.toLowerCase().includes(term)
        const matchDeps = m.dependencies.some((d) => d.toLowerCase().includes(term))
        if (!matchName && !matchFamily && !matchDeps) return false
      }
      return true
    })
  }, [q.data, selectedFamily, selectedTask, search])

  const hasActiveFilters = search.trim() !== '' || selectedFamily !== 'all' || selectedTask !== 'all'

  const resetFilters = () => {
    setSearch('')
    setSelectedFamily('all')
    setSelectedTask('all')
  }

  if (q.isLoading) return <Spinner shape="cards" />

  return (
    <>
      <PageHeader
        title="Catalogue des modèles"
        subtitle="Modèles disponibles, paramètres, prérequis et déterminisme. Utilisez les filtres pour affiner par famille d'algorithmes ou par tâche."
      />
      <ErrorBanner error={q.error} />
      {res.data && (
        <Note>
          Ressources : {res.data.cpu} CPU, {res.data.gpu} GPU · durée max {res.data.max_minutes} min · concurrence {res.data.concurrency} · plafonds de budget : {res.data.budget_caps.trials} essais, {res.data.budget_caps.max_minutes} min, {res.data.budget_caps.models} modèles.
        </Note>
      )}

      {/* Filter and Search Panel */}
      <div className="mt-4 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          {/* Search Bar */}
          <div className="relative flex-1">
            <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input
              type="text"
              placeholder="Rechercher par nom, famille ou dépendance (ex: XGBoost, LightGBM, Arbres)..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="input pl-9 text-sm"
            />
            {search && (
              <button
                onClick={() => setSearch('')}
                className="absolute right-2.5 top-2.5 text-slate-400 hover:text-slate-600"
                title="Effacer la recherche"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>

          {/* Scope Toggle (Tabulaire vs Tous) */}
          <div className="flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 p-1 text-xs">
            <button
              onClick={() => setModality('tabular')}
              className={`rounded-md px-3 py-1 font-medium transition-colors ${
                modality === 'tabular'
                  ? 'bg-white text-brand-700 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Données Tabulaires
            </button>
            <button
              onClick={() => setModality('all')}
              className={`rounded-md px-3 py-1 font-medium transition-colors ${
                modality === 'all'
                  ? 'bg-white text-brand-700 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Toutes les modalités
            </button>
          </div>
        </div>

        {/* Filter Dropdowns and Pills */}
        <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3 text-xs">
          <div className="flex items-center gap-1 font-medium text-slate-500">
            <SlidersHorizontal className="h-3.5 w-3.5" />
            <span>Filtres :</span>
          </div>

          {/* Family Filter */}
          <select
            value={selectedFamily}
            onChange={(e) => setSelectedFamily(e.target.value)}
            className="rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-slate-300 focus:outline-none focus:ring-1 focus:ring-brand-500"
          >
            <option value="all">Toutes les familles ({q.data?.length ?? 0})</option>
            {families.map((fam) => (
              <option key={fam} value={fam}>
                Famille : {fam} ({q.data?.filter((m) => m.family === fam).length})
              </option>
            ))}
          </select>

          {/* Task Filter */}
          <select
            value={selectedTask}
            onChange={(e) => setSelectedTask(e.target.value)}
            className="rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-slate-300 focus:outline-none focus:ring-1 focus:ring-brand-500"
          >
            <option value="all">Toutes les tâches</option>
            {tasks.map((tsk) => (
              <option key={tsk} value={tsk}>
                Tâche : {tsk}
              </option>
            ))}
          </select>

          {/* Quick family pills */}
          <div className="hidden lg:flex items-center gap-1 pl-2 border-l border-slate-200">
            {['Boosting', 'Arbres', 'Deep learning', 'Linéaire'].map((fam) => (
              <button
                key={fam}
                onClick={() => setSelectedFamily(selectedFamily === fam ? 'all' : fam)}
                className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                  selectedFamily === fam
                    ? 'bg-brand-600 text-white'
                    : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                }`}
              >
                {fam}
              </button>
            ))}
          </div>

          {/* Filter Status & Reset */}
          <div className="ml-auto flex items-center gap-2">
            <span className="text-slate-500">
              <b>{filtered.length}</b> modèle{filtered.length > 1 ? 's' : ''} trouvé{filtered.length > 1 ? 's' : ''}
            </span>
            {hasActiveFilters && (
              <button
                onClick={resetFilters}
                className="flex items-center gap-1 rounded bg-slate-100 px-2 py-0.5 text-xs text-slate-600 hover:bg-slate-200"
                title="Réinitialiser tous les filtres"
              >
                <X className="h-3 w-3" />
                Effacer
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Models Grid */}
      {filtered.length === 0 ? (
        <div className="mt-8 rounded-xl border border-dashed border-slate-300 p-8 text-center">
          <p className="text-sm font-medium text-slate-600">Aucun modèle ne correspond à vos critères de recherche.</p>
          <p className="mt-1 text-xs text-slate-400">Essayez de modifier votre mot-clé ou de réinitialiser les filtres.</p>
          <Button variant="secondary" className="mt-4 text-xs" onClick={resetFilters}>
            Réinitialiser les filtres
          </Button>
        </div>
      ) : (
        <div className="mt-4 grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          {filtered.map((m) => (
            <Card
              key={m.id}
              className={m.disabled ? 'opacity-60' : ''}
              title={
                <span className="flex items-center gap-2 font-semibold">
                  {m.label}
                  {m.disabled && <Lock className="h-3.5 w-3.5 text-amber-600" />}
                </span>
              }
            >
              <div className="mb-2 flex flex-wrap gap-1 text-[11px]">
                <span className="rounded bg-brand-50 px-1.5 py-0.5 font-medium text-brand-700">{m.family}</span>
                {m.task.map((t) => (
                  <span key={t} className="rounded bg-slate-100 px-1.5 py-0.5 text-slate-600">
                    {t}
                  </span>
                ))}
                <span
                  className={`rounded px-1.5 py-0.5 font-medium ${
                    m.determinism === 'exact' ? 'bg-green-100 text-green-800' : 'bg-amber-100 text-amber-800'
                  }`}
                >
                  déterminisme : {m.determinism}
                </span>
              </div>

              <table className="w-full text-xs">
                <tbody>
                  {Object.entries(m.params_schema.properties ?? {}).map(([k, s]) => (
                    <tr key={k} className="border-t border-slate-100">
                      <td className="py-1 font-mono text-slate-700">{k}</td>
                      <td className="py-1 text-slate-500">{s.title}</td>
                      <td className="py-1 text-right text-slate-500">
                        {s.minimum !== undefined && s.maximum !== undefined
                          ? `${s.minimum}–${s.maximum}`
                          : ''}{' '}
                        (déf. {String(s.default)})
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>

              <div className="mt-2.5 rounded bg-slate-50 p-1.5 text-[11px] text-slate-600 border border-slate-100">
                <span className="font-semibold text-slate-700">Prérequis d'installation : </span>
                {m.dependencies.join(', ')}
              </div>
              {m.disabled && <p className="mt-1 text-xs text-amber-700">{closedReason(m).long}</p>}
            </Card>
          ))}
        </div>
      )}
    </>
  )
}
