import { beforeEach, describe, expect, it } from 'vitest'
import { dispatch, registerAll, resetDb, speed } from './index'

const call = async (m: string, p: string, body?: unknown, q: Record<string, string> = {}) => (await dispatch(m, p, q, body)).data as any

beforeEach(() => { registerAll(); resetDb(); speed.factor = 0 })

describe('mock : plusieurs conversations par projet', () => {
  it('crée, reprend, liste et supprime des conversations', async () => {
    const a = await call('POST', '/assistant/messages', { project_id: 'p1', message: 'Bonjour' })
    const b = await call('POST', '/assistant/messages', { project_id: 'p1', message: 'Autre sujet', new_conversation: true })
    expect(a.conversation_id).not.toBe(b.conversation_id)
    await call('POST', '/assistant/messages', { project_id: 'p1', message: 'Merci', conversation_id: a.conversation_id })

    const convs = await call('GET', '/assistant/conversations', undefined, { project_id: 'p1' })
    expect(convs.map((c: any) => c.id)).toEqual([a.conversation_id, b.conversation_id])
    const texts = async (id: string) => (await call('GET', '/assistant/messages', undefined, { project_id: 'p1', conversation_id: id })).filter((m: any) => m.role === 'user').map((m: any) => m.text)
    expect(await texts(a.conversation_id)).toEqual(['Bonjour', 'Merci'])
    expect(await texts(b.conversation_id)).toEqual(['Autre sujet'])

    await call('DELETE', `/assistant/conversations/${b.conversation_id}`)
    expect((await call('GET', '/assistant/conversations', undefined, { project_id: 'p1' })).map((c: any) => c.id)).toEqual([a.conversation_id])
  })

  it('un tour arrêté répond 409 et n’enregistre rien', async () => {
    await call('POST', '/assistant/turns/t1/cancel')
    await expect(call('POST', '/assistant/messages', { project_id: 'p1', message: 'Bonjour', client_turn_id: 't1' })).rejects.toMatchObject({ status: 409, code: 'LLM_CANCELLED' })
    expect(await call('GET', '/assistant/conversations', undefined, { project_id: 'p1' })).toEqual([])
  })

  it('renomme et recherche (titre ou contenu, sans accents)', async () => {
    const a = (await call('POST', '/assistant/messages', { project_id: 'p1', message: 'Bonjour' })).conversation_id
    const b = (await call('POST', '/assistant/messages', { project_id: 'p1', message: 'Une question sur la fiabilité', new_conversation: true })).conversation_id
    expect((await call('PUT', `/assistant/conversations/${a}/title`, { title: '  Mon   plan ' })).title).toBe('Mon plan')
    await expect(call('PUT', `/assistant/conversations/${a}/title`, { title: '  ' })).rejects.toMatchObject({ code: 'VALIDATION' })
    const search = async (q: string) => (await call('GET', '/assistant/conversations', undefined, { project_id: 'p1', q })).map((c: any) => c.id)
    expect(await search('MON PLAN')).toEqual([a])
    expect(await search('FIABILITE')).toEqual([b])
    expect(await search('introuvable')).toEqual([])
  })
})
