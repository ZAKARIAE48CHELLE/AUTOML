import type { ResultRef } from '@contracts/src'

const PAGES: Record<string, (ref: string) => string> = {
  run: (ref) => `/training/experiments/${ref}`,
  best: (ref) => `/training/experiments/${ref}`,
  version: () => '/studio/registry',
  dataset: () => '/data',
  split: () => '/data',
}
/** Page that shows a node's output, or null when it has none. */
export const resultHref = ({ port, ref }: ResultRef): string | null => PAGES[port]?.(ref) ?? null
