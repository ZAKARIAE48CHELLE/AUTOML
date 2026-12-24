import { expect, test } from 'vitest'
import { batchRecords, summarizePredictions } from './batchPredict'

test('keeps only the columns the model expects', () => {
  expect(batchRecords([{ age: 30, churn: 'yes' }], ['age'])).toEqual([{ age: 30 }])
})

test('refuses a dataset without the expected columns', () => {
  expect(() => batchRecords([{ price: 3 }], ['age'])).toThrow('age')
})

test('counts classes and gives the range of numeric predictions', () => {
  expect(summarizePredictions(['oui', 'non', 'oui'])).toBe('2 × oui, 1 × non')
  expect(summarizePredictions(Array.from({ length: 12 }, (_, i) => i))).toBe('de 0 à 11')
})
