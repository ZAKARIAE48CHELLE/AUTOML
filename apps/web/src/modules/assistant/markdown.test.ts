import { describe, expect, it } from 'vitest'
import { normalizeMarkdown, replaceBr } from './markdown'

describe('normalizeMarkdown', () => {
  it('rebuilds a nested list from a one-line answer', () => {
    const s = "Voici l'analyse du dataset **dsv_churn_v1** : * **Taille** : 200 lignes, 5 colonnes. * **Statistiques clés** : * `tenure_months` : Moyenne 38,875 mois. * `churn` : 66 contre 134. * **Alertes** : * La colonne `customer_id` doit être exclue."
    expect(normalizeMarkdown(s)).toBe([
      "Voici l'analyse du dataset **dsv_churn_v1** :",
      '',
      '- **Taille** : 200 lignes, 5 colonnes.',
      '- **Statistiques clés** :',
      '  - `tenure_months` : Moyenne 38,875 mois.',
      '  - `churn` : 66 contre 134.',
      '- **Alertes** :',
      '  - La colonne `customer_id` doit être exclue.',
    ].join('\n'))
  })

  it('splits inline bold headings into their own paragraphs', () => {
    const s = 'Le dataset contient 200 lignes. **Valeurs manquantes :** * `monthly_charges` : 5,0 %. * Les autres sont complètes. **Alertes :** * `customer_id` à exclure.'
    expect(normalizeMarkdown(s)).toBe([
      'Le dataset contient 200 lignes.',
      '',
      '**Valeurs manquantes :**',
      '',
      '- `monthly_charges` : 5,0 %.',
      '- Les autres sont complètes.',
      '',
      '**Alertes :**',
      '',
      '- `customer_id` à exclure.',
    ].join('\n'))
  })

  it('leaves text that already has line breaks or no bullets untouched', () => {
    expect(normalizeMarkdown('a\n- b')).toBe('a\n- b')
    expect(normalizeMarkdown('2 fois 3 est **6**.')).toBe('2 fois 3 est **6**.')
  })
})

describe('replaceBr', () => {
  it('turns a raw <br> into a line break, or a space inside a table row, and leaves code alone', () => {
    expect(replaceBr('Cible : churn<br>Métrique : f1')).toBe('Cible : churn\nMétrique : f1')
    expect(replaceBr('| a | x<br/>y |\n|---|---|')).toBe('| a | x y |\n|---|---|')
    expect(replaceBr('voir `a<br>b` puis\n```\n<br>\n```')).toBe('voir `a<br>b` puis\n```\n<br>\n```')
  })
  it('is applied by normalizeMarkdown', () => {
    expect(normalizeMarkdown('Cible proposée : **churn**<BR>Confirmez-vous ?')).toBe('Cible proposée : **churn**\nConfirmez-vous ?')
  })
})
