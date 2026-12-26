import { expect, it } from 'vitest'
import { parseNums } from './parseNums'

it('reads numbers separated by commas, semicolons or spaces', () => {
  expect(parseNums(' 1, 2.5;-3  4e2 ')).toEqual({ values: [1, 2.5, -3, 400], invalid: [], ambiguous: [] })
  expect(parseNums('')).toEqual({ values: [], invalid: [], ambiguous: [] })
})
it('reports what is not a number instead of dropping it', () => {
  expect(parseNums('1, a, 3, 4, 7').invalid).toEqual(['a'])
  expect(parseNums('2, 5, NaN, x, Infinity').invalid).toEqual(['NaN', 'x', 'Infinity'])
})
it('never guesses whether 2,5 is one number or two', () => {
  expect(parseNums('2,5 3,1').ambiguous).toEqual(['2,5', '3,1'])
  expect(parseNums('2,5; -3,1; 4').ambiguous).toEqual(['2,5', '-3,1'])
  expect(parseNums('10, 12, 14,').ambiguous).toEqual([])
  expect(parseNums('1,2,3')).toEqual({ values: [1, 2, 3], invalid: [], ambiguous: [] })
  expect(parseNums('1.5,2.5')).toEqual({ values: [1.5, 2.5], invalid: [], ambiguous: [] })
})
