import { describe, expect, it } from 'vitest'
import { answersQuestion } from './pendingQuestion'

const m = (role: 'user' | 'assistant', text: string, ts: string) => ({ id: ts, role, text, ts }) as never

describe('answersQuestion', () => {
  it('a short reply after the assistant asked for the target is an answer (live Dec 19: "churn")', () => {
    expect(answersQuestion([m('user', 'Améliore le meilleur modèle.', '1'),
      m('assistant', 'Les colonnes sont : customer_id, age, churn. Quelle colonne souhaitez-vous utiliser comme cible ?', '2')])).toBe(true)
  })
  it('no pending question: short requests may still go to the page helper', () => {
    expect(answersQuestion([m('assistant', 'Le workflow a été créé.', '2')])).toBe(false)
    expect(answersQuestion([])).toBe(false)
  })
})
