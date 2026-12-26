import { describe, expect, it } from 'vitest'
import type { DatasetColumn, WorkflowSpec } from '@contracts/src'
import { buildTemplateSpec, validateStructure } from '@contracts/src'
import { addBlock } from './blocks'

const COLS: DatasetColumn[] = [{ name: 'age', dtype: 'int', nullable: false }, { name: 'churn', dtype: 'category', nullable: false }]
const add = (s: WorkflowSpec, type: string, wire = true) => addBlock(s, { kind: 'node', type }, { columns: COLS, wire }).spec
const id = (s: WorkflowSpec, type: string) => s.nodes.find((n) => n.type === type)!.id
const into = (s: WorkflowSpec, type: string) => s.edges.filter((e) => e.to.node === id(s, type)).map((e) => `${s.nodes.find((n) => n.id === e.from.node)!.type}.${e.from.port}`)
/** dataset → split → prétraitement → modèle(s) → comparer, sans test final ni enregistrement. */
const quick = () => buildTemplateSpec('classification', 'dsv_1', COLS, { target: 'churn', full: false })

describe('câblage de « Test final » et « Enregistrer le modèle »', () => {
  it('Enregistrer ajouté avant Test final : Test final s\'intercale, plus d\'erreur V8', () => {
    const first = add(quick(), 'model.register')
    expect(into(first, 'model.register')).toEqual(['eval.compare.best'])
    const s = add(first, 'eval.final_test')
    expect(into(s, 'eval.final_test')).toEqual(['eval.compare.best'])
    expect(into(s, 'model.register')).toEqual(['eval.final_test.run'])
    expect(validateStructure(s)).toEqual([])
    // L'ancien lien disparaît et le nouveau a son propre identifiant : visible dans « Différences ».
    const before = first.edges.find((e) => e.to.node === id(first, 'model.register'))!
    expect(s.edges.some((e) => e.id === before.id)).toBe(false)
    expect(new Set(s.edges.map((e) => e.id)).size).toBe(s.edges.length)
  })

  it('dans l\'ordre habituel : même câblage', () => {
    const s = add(add(quick(), 'eval.final_test'), 'model.register')
    expect(into(s, 'model.register')).toEqual(['eval.final_test.run'])
    expect(validateStructure(s)).toEqual([])
  })

  it('un modèle ajouté ensuite rejoint la comparaison sans toucher à la suite', () => {
    const s = add(add(add(quick(), 'eval.final_test'), 'model.register'), 'train.model')
    expect(into(s, 'eval.final_test')).toEqual(['eval.compare.best'])
    expect(into(s, 'model.register')).toEqual(['eval.final_test.run'])
  })

  it('mode Expert (sans câblage automatique) : aucun lien modifié', () => {
    const first = add(quick(), 'model.register')
    expect(add(first, 'eval.final_test', false).edges).toEqual(first.edges)
  })
})
