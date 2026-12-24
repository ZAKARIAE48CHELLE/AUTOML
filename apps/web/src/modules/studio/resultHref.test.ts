import { expect, test } from 'vitest'
import { resultHref } from './resultHref'

test('links the outputs E4 returns (port/ref) to their page', () => {
  expect(resultHref({ port: 'run', ref: 'run_1' })).toBe('/training/experiments/run_1')
  expect(resultHref({ port: 'best', ref: 'run_1' })).toBe('/training/experiments/run_1')
  expect(resultHref({ port: 'version', ref: 'mv_1' })).toBe('/studio/registry')
})

test('returns null for outputs without a page', () => {
  expect(resultHref({ port: 'board', ref: 'sha256:abc' })).toBeNull()
})
