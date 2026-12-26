import { describe, expect, it } from 'vitest'
import { placeAbove } from './AutoMenu'

describe('panneau au-dessus d’Auto', () => {
  it('reste entier dans la fenêtre près du bord droit et sur un écran étroit', () => {
    expect(placeAbove({ x: 1190, y: 600 }, 320, 150, 1200)).toEqual({ left: 872, top: 440 })
    expect(placeAbove({ x: 20, y: 60 }, 320, 150, 1200)).toEqual({ left: 8, top: 8 })
    expect(placeAbove({ x: 280, y: 600 }, 320, 150, 300).left).toBe(8)
  })
})
