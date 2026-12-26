import { afterEach, describe, expect, it, vi } from 'vitest'
import { studioApi } from './studio'

afterEach(() => vi.unstubAllGlobals())

describe('bundle d\'export', () => {
  it('est rendu tel quel, sans lecture JSON', async () => {
    const bytes = new Uint8Array([0x50, 0x4b, 3, 4])
    vi.stubGlobal('fetch', vi.fn(async (url: string) => { expect(url).toMatch(/\/exports\/exp_1\/bundle$/); return new Response(bytes) }))
    expect(new Uint8Array(await (await studioApi.exportBundle('exp_1')).arrayBuffer())).toEqual(bytes)
  })
  it('une erreur garde le message du service', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ code: 'EXPORT_INTEGRITY', message: 'Bundle différent.' }), { status: 500 })))
    await expect(studioApi.exportBundle('exp_1')).rejects.toMatchObject({ code: 'EXPORT_INTEGRITY', message: 'Bundle différent.' })
  })
})
