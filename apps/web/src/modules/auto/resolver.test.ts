import { describe, expect, it } from 'vitest'
import { levenshtein, locateRequest, matchText, resolveTargets } from './resolver'
import { bestPage } from './pages'
import { screenWins } from './guide'
import { TARGET_BY_ID } from './targets'

const ids = (text: string) => resolveTargets(text)?.targets.map((t) => t.id) ?? null

describe('résolution des demandes « où est… »', () => {
  it('comprend l’anglais approximatif', () => {
    expect(ids('whos me where the split is')).toEqual(['studio.block.data.split'])
  })
  it('anglais correct', () => {
    expect(ids('where is the split')).toEqual(['studio.block.data.split'])
  })
  it('français avec accents et ponctuation', () => {
    expect(ids('où est le bloc split ?')).toEqual(['studio.block.data.split'])
  })
  it('plusieurs blocs à égalité : tous renvoyés', () => {
    expect(ids('montre moi imputation')?.sort()).toEqual(['studio.block.impute_mean', 'studio.block.impute_median', 'studio.block.impute_most_frequent'])
  })
  it('libellé de plusieurs mots', () => {
    expect(ids('où est le bloc Exclure des colonnes ?')).toEqual(['studio.block.drop_columns'])
  })
  it('tolère les fautes de frappe', () => {
    expect(ids('where is the splt')).toEqual(['studio.block.data.split'])
  })
  it('un nom exact l’emporte sur un nom qui le contient', () => {
    expect(ids('montre régression')).toEqual(['studio.type.regression'])
  })
  it('un message très court qui n’est qu’un nom d’élément', () => {
    expect(ids('split')).toEqual(['studio.block.data.split'])
  })
  it('pas une demande d’emplacement : null', () => {
    expect(ids('explique moi le split')).toBeNull()
    expect(ids('Je veux prédire churn avec un budget de 10 min')).toBeNull()
  })
  it('questions pour l’assistant : null (un identifiant de colonne n’est pas un mot « montre »)', () => {
    for (const t of ['Fais un test ANOVA de tenure_months selon contract_type et interprète le résultat.',
      'Comment fonctionne onehot ?', 'Crée un composant et ajoute-le au workflow tiwtiwa',
      'Quel prétraitement recommandes-tu pour prédire churn ? Valide-le, enregistre-le et montre l’aperçu.'])
      expect(locateRequest(t)).toBeNull()
    for (const t of ['cree le workflow', 'Crée le workflow', 'lance l’entraînement', 'valide le workflow', 'oui'])
      expect(locateRequest(t)).toBeNull()
    expect(locateRequest('montre moi le split')).not.toBeNull()
    expect(locateRequest('split')).not.toBeNull()
  })
  it('charabia : null', () => {
    expect(ids('qsdkjh zzzz wxcv')).toBeNull()
    expect(ids('')).toBeNull()
  })
  it('toute l’application, en français comme en anglais', () => {
    expect(ids('show me where i can personalize the app')).toEqual(['nav.settings'])
    expect(ids('where do i customize the app')).toEqual(['nav.settings'])
    expect(ids('où je change le thème')).toEqual(['header.theme'])
    expect(ids('how do i log out')).toEqual(['nav.logout'])
    expect(ids('take me to the registry')).toEqual(['nav.registry'])
    expect(ids('where can i change project')).toEqual(['header.project'])
    expect(ids('où sont les expériences')).toEqual(['training.experiments'])
    expect(ids('where are the executions')).toEqual(['studio.executions'])
    expect(ids('where do i upload a csv')).toEqual(['data.import'])
    expect(ids('montre moi le journal des décisions')).toEqual(['assistant.audit'])
    expect(ids('where are my models')).toContain('nav.registry')
  })
  it('hors registre : une vraie demande d’emplacement part en recherche libre', () => {
    expect(locateRequest('where is the confusion matrix')).toEqual({ targets: [], words: ['confusion', 'matrix'], strength: 0 })
    expect(locateRequest('où est le bouton annuler')).toEqual({ targets: [], words: ['annuler'], strength: 0 })
    expect(locateRequest('where is the save button')?.words).toEqual(['save']) // « save » n'est pas « take »
    expect(locateRequest('where is the fullscreen button')?.words).toEqual(['fullscreen'])
    expect(locateRequest('explique moi le split')).toBeNull()
    expect(locateRequest('qsdkjh zzzz wxcv')).toBeNull()
    expect(locateRequest('where is the split')?.targets).toEqual(['studio.block.data.split'])
  })
  it('un vague texte à l’écran ne passe pas avant le bouton d’une autre page', () => {
    const r = locateRequest('where do i upload a csv')!
    expect(r.targets).toEqual(['data.import'])
    expect(TARGET_BY_ID['data.import'].route).toBe('/data')
    expect(screenWins(1 / r.words.length, r.strength, true)).toBe(false) // « run2_churn.csv » : un seul mot sur deux
    expect(screenWins(1, 0.5, true)).toBe(true)                          // le nom exact d'un jeu de données
    expect(screenWins(0.4, 1, false)).toBe(true)                         // rien ailleurs : la recherche à l'écran reste
  })
  it('« trouve le meilleur modèle » va à l’assistant, « où est le meilleur modèle » reste une recherche', () => {
    for (const t of ['Trouve le meilleur modèle pour prédire churn', 'find the best model', 'Trouve un modèle pour prédire le prix']) expect(locateRequest(t)).toBeNull()
    for (const t of ['où est le meilleur modèle', 'montre moi le meilleur run', 'trouve le bouton annuler']) expect(locateRequest(t)).not.toBeNull()
  })
  it('page la plus probable', () => {
    expect(bestPage(['experiments'])?.path).toBe('/training/experiments')
    expect(bestPage(['predire'])?.path).toBe('/studio/registry')
    expect(bestPage(['hyperparametres'])?.path).toBe('/training/models')
    expect(bestPage(['banane'])).toBeNull()
  })
  it('correspondance avec un texte quelconque de l’interface', () => {
    expect(matchText(['annuler'], 'Annuler').score).toBe(1)
    expect(matchText(['enregistrer'], 'Enregistrer la version').hits).toBe(1)
    expect(matchText(['matrix'], 'Matrice de confusion').score).toBeGreaterThan(0.5)
  })
  it('distance de Levenshtein', () => {
    expect(levenshtein('whos', 'show')).toBe(2)
    expect(levenshtein('split', 'split')).toBe(0)
  })
})
