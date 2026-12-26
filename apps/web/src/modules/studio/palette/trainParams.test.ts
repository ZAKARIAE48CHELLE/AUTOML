import { describe, expect, it } from 'vitest'
import { trainParams } from './blocks'

const LR = { model_id: 'logistic_regression', params: { C: 1, max_iter: 200 }, primary_metric: 'f1', seed: 42 }

describe('paramètres d\'un nœud d\'entraînement', () => {
  it('changer de modèle repart des valeurs par défaut du nouveau modèle', () => {
    expect(trainParams(LR, { ...LR, model_id: 'adaboost' })).toEqual({ ...LR, model_id: 'adaboost', params: { n_estimators: 50, learning_rate: 1 } })
  })

  it('un nœud déjà enregistré avec les restes d\'un ancien modèle se répare à la première saisie', () => {
    const stuck = { ...LR, model_id: 'adaboost' } // AdaBoost avec C et max_iter : refusé par T_PARAM
    const typed = trainParams(stuck, { ...stuck, params: { ...stuck.params, n_estimators: 80 } })
    expect(typed.params).toEqual({ n_estimators: 80 })
    expect(trainParams(stuck, { ...stuck, seed: 7 })).toEqual({ ...stuck, seed: 7, params: {} })
  })

  it('même modèle : les valeurs saisies, cv_folds et les autres champs sont conservés', () => {
    const next = { ...LR, params: { C: 0.5, max_iter: 300, cv_folds: 5 }, primary_metric: 'f1_macro' }
    expect(trainParams(LR, next)).toEqual(next)
  })

  it('tuning : l\'espace de recherche de l\'ancien modèle est vidé, le budget reste', () => {
    const tune = { model_id: 'logistic_regression', search_space: { C: [0.1, 10] }, budget: { trials: 20, max_minutes: 10 } }
    expect(trainParams(tune, { ...tune, model_id: 'random_forest' })).toEqual({ ...tune, model_id: 'random_forest', search_space: {} })
  })

  it('modèle absent des catalogues (admin non chargé) : rien n\'est retiré', () => {
    const custom = { model_id: 'mon_modele', params: { alpha: 1 } }
    expect(trainParams(custom, { ...custom, seed: 1 })).toEqual({ ...custom, seed: 1 })
  })
})
