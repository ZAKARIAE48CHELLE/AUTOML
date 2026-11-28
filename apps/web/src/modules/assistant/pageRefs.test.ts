import { describe, expect, it } from 'vitest'
import { pageRefs } from './ChatPanel'

describe('pageRefs', () => {
  it('sends the workflow or execution on screen to the assistant', () => {
    expect(pageRefs('/studio/workflows/wf_73b6207e')).toEqual(['wf_73b6207e'])
    expect(pageRefs('/studio/workflows/wf_73b6207e/review/wfv_13ad42ce')).toEqual(['wf_73b6207e'])
    expect(pageRefs('/studio/executions/exec_03214890')).toEqual(['exec_03214890'])
    expect(pageRefs('/data')).toEqual([])
  })
})
