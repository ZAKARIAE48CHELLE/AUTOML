import { expect, it } from 'vitest'
import { newestFirst } from './AuditPage'

it('le journal montre le plus récent en premier, sans modifier les données en cache', () => {
  const events = [{ ts: '2026-12-26T10:00' }, { ts: '2026-12-26T11:00' }]
  expect(newestFirst(events).map((e) => e.ts)).toEqual(['2026-12-26T11:00', '2026-12-26T10:00'])
  expect(events[0].ts).toBe('2026-12-26T10:00')
})
