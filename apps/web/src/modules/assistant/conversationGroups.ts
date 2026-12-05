import type { ConversationSummary } from '@contracts/src'

export const lastActivity = (c: ConversationSummary) => c.last_message?.ts ?? c.created_at

const dayStart = (d: Date) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime()

/** History grouped by recency: today, yesterday, last 7 days, older (input order kept inside a group). */
export function groupConversations(convs: ConversationSummary[], now = new Date()) {
  const today = dayStart(now), day = 86_400_000
  const labelOf = (c: ConversationSummary) => {
    const t = new Date(lastActivity(c)).getTime()
    if (t >= today) return "Aujourd'hui"
    if (t >= today - day) return 'Hier'
    if (t >= today - 7 * day) return '7 derniers jours'
    return 'Plus ancien'
  }
  const groups: { label: string; items: ConversationSummary[] }[] = []
  for (const c of convs) {
    const label = labelOf(c)
    const g = groups.find((x) => x.label === label)
    if (g) g.items.push(c); else groups.push({ label, items: [c] })
  }
  return groups
}

/** "à l'instant", "5 min", "3 h", "2 j", then a short date. */
export function relativeTime(iso: string, now = new Date()) {
  const s = Math.max(0, (now.getTime() - new Date(iso).getTime()) / 1000)
  if (s < 60) return "à l'instant"
  if (s < 3600) return `${Math.floor(s / 60)} min`
  if (s < 86_400) return `${Math.floor(s / 3600)} h`
  if (s < 7 * 86_400) return `${Math.floor(s / 86_400)} j`
  return new Date(iso).toLocaleDateString('fr-FR', { day: 'numeric', month: 'short' })
}
