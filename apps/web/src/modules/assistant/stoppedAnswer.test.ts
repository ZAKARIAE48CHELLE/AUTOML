import { expect, it } from 'vitest'
import { realError } from './ChatPanel'

it('une réponse arrêtée ne s’affiche jamais comme une erreur', () => {
  expect(realError(new DOMException('Réponse arrêtée', 'AbortError'))).toBeNull()
  const refused = new Error('Assistant injoignable')
  expect(realError(refused)).toBe(refused)
  expect(realError(null)).toBeNull()
})
