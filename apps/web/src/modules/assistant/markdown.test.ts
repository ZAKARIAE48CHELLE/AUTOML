import { describe, expect, it } from 'vitest'
import { normalizeMarkdown } from './markdown'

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
