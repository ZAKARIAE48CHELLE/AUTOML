import { expect, it } from 'vitest'
import { parseNums } from './parseNums'

it('reads numbers separated by commas, semicolons or spaces', () => {
  expect(parseNums(' 1, 2.5;-3  4e2 ')).toEqual({ values: [1, 2.5, -3, 400], invalid: [] })
  expect(parseNums('')).toEqual({ values: [], invalid: [] })
})
it('reports what is not a number instead of dropping it', () => {
  expect(parseNums('1, a, 3, 4, 7').invalid).toEqual(['a'])
  expect(parseNums('2, 5, NaN, x, Infinity').invalid).toEqual(['NaN', 'x', 'Infinity'])
})
