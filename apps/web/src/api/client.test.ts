import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { isExpired } from '@/lib/jwt'
import { api, getToken, onUnauthorized, setToken } from './client'

/** Backend qui n'accepte que « good », comme E4 avec JWT_SECRET. Note le jeton de chaque requête. */
const seen: (string | undefined)[] = []
const backend = async (_url: string, init: RequestInit) => {
  const auth = (init.headers as Record<string, string>).Authorization
  seen.push(auth)
  return auth === 'Bearer good'
    ? new Response(JSON.stringify({ ok: true }), { status: 200 })
    : new Response(JSON.stringify({ code: 'UNAUTHORIZED', message: 'Jeton expiré.' }), { status: 401 })
}
const renewTo = (t: string | null) => vi.fn(async () => { await new Promise((r) => setTimeout(r, 5)); setToken(t); return t !== null })

beforeEach(() => { seen.length = 0; setToken('old'); vi.stubGlobal('fetch', vi.fn(backend)) })
afterEach(() => { onUnauthorized(null); setToken(null); vi.unstubAllGlobals() })

describe('session expirée', () => {
  it('jeton refusé : renouvelé une seule fois pour plusieurs requêtes, puis chacune est rejouée', async () => {
    const renew = renewTo('good'); onUnauthorized(renew)
    const r = await Promise.all([api('GET', '/workflows/a'), api('GET', '/executions'), api('POST', '/approvals', { body: { x: 1 } })])
    expect(r).toEqual([{ ok: true }, { ok: true }, { ok: true }])
    expect(renew).toHaveBeenCalledTimes(1)
    expect(seen.filter((a) => a === 'Bearer good')).toHaveLength(3)
  })

  it('renouvellement refusé : la session est fermée et l\'erreur 401 remonte, sans boucle', async () => {
    const renew = renewTo(null); onUnauthorized(renew)
    await expect(api('GET', '/workflows/a')).rejects.toMatchObject({ status: 401, code: 'UNAUTHORIZED' })
    expect(renew).toHaveBeenCalledTimes(1); expect(seen).toHaveLength(1); expect(getToken()).toBeNull()
  })

  it('toujours refusé après renouvellement : une seule relance', async () => {
    onUnauthorized(renewTo('other'))
    await expect(api('GET', '/workflows/a')).rejects.toMatchObject({ status: 401 })
    expect(seen).toEqual(['Bearer old', 'Bearer other'])
  })

  it('mot de passe incorrect à la connexion : pas une session expirée', async () => {
    const renew = renewTo('good'); onUnauthorized(renew)
    await expect(api('POST', '/auth/login', { body: {} })).rejects.toMatchObject({ status: 401 })
    expect(renew).not.toHaveBeenCalled()
  })

  it('lit la date d\'expiration du jeton', () => {
    const jwt = (exp: number) => `h.${btoa(JSON.stringify({ sub: 'u_é', exp })).replace(/=+$/, '').replace(/\+/g, '-').replace(/\//g, '_')}.s`
    expect(isExpired(jwt(1000), 1_000_001)).toBe(true)
    expect(isExpired(jwt(1000), 999_000)).toBe(false)
    expect(isExpired('dev_token')).toBe(false); expect(isExpired('mock.access.t1')).toBe(false)
  })
})
