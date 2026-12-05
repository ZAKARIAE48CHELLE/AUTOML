import { describe, expect, it } from 'vitest'
import type { ConversationSummary } from '@contracts/src'
import { groupConversations, relativeTime } from './conversationGroups'

const now = new Date('2026-12-04T15:00:00')
const conv = (id: string, ts: string): ConversationSummary => ({ id, project_id: 'p', title: id, created_at: ts, message_count: 0 })

describe('groupConversations', () => {
  it('groups by recency and keeps the order inside each group', () => {
    const groups = groupConversations([
      conv('a', '2026-12-04T14:00:00'), conv('b', '2026-12-04T08:00:00'),
      conv('c', '2026-12-03T22:00:00'), conv('d', '2026-11-30T10:00:00'), conv('e', '2026-10-01T10:00:00'),
    ], now)
    expect(groups.map((g) => [g.label, g.items.map((c) => c.id)])).toEqual([
      ["Aujourd'hui", ['a', 'b']], ['Hier', ['c']], ['7 derniers jours', ['d']], ['Plus ancien', ['e']],
    ])
  })

  it('uses the last message time when there is one', () => {
    const c = { ...conv('x', '2026-10-01T10:00:00'), last_message: { id: 'm', role: 'user' as const, text: 'hi', ts: '2026-12-04T14:59:00' } }
    expect(groupConversations([c], now)[0].label).toBe("Aujourd'hui")
  })
})

describe('relativeTime', () => {
  it('formats short and long delays', () => {
    expect(relativeTime('2026-12-04T14:59:30', now)).toBe("à l'instant")
    expect(relativeTime('2026-12-04T14:45:00', now)).toBe('15 min')
    expect(relativeTime('2026-12-04T12:00:00', now)).toBe('3 h')
    expect(relativeTime('2026-12-02T15:00:00', now)).toBe('2 j')
    expect(relativeTime('2026-10-01T10:00:00', now)).toBe('1 oct.')
  })
})
