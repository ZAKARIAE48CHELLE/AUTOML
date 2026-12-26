import { afterEach, expect, it } from 'vitest'
import { ADMIN } from '@contracts/src'
import { closedReason } from './closedModel'

afterEach(() => { ADMIN.models = [] })

it('la porte G-DL n’est donnée que pour le deep learning', () => {
  ADMIN.models = [{ id: 'mon_modele' } as (typeof ADMIN.models)[number]]
  expect(closedReason({ id: 'tabnet', deep_learning: true }).short).toBe('fermé (G-DL)')
  expect(closedReason({ id: 'mon_modele' }).long).toContain('sans code')
  expect(closedReason({ id: 'arima' }).short).toBe('pas encore disponible')
})
