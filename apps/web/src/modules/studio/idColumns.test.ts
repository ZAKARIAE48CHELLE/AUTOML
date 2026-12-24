import { idColumns } from '@contracts/src/pipelines'
import { expect, test } from 'vitest'

test('finds id columns in snake and camel case, not words ending in "id"', () => {
  const names = ['id', 'customer_id', 'customerID', 'userId', 'paid', 'valid', 'PAID']
  expect(idColumns(names.map((name) => ({ name, dtype: 'string', nullable: false })))).toEqual(['id', 'customer_id', 'customerID', 'userId'])
})
