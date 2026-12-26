import { describe, it, expect } from 'vitest'
import type { Task } from '@contracts/src'
import { validateStructure } from '@contracts/src'
import { db } from '@/mock/db'
import { buildFromCode, nothingRecognised, parseCode, sourceOf, syntaxError } from './parse'
import { CODE_SAMPLES } from './samples'

const DSV: Record<Task, string> = {
  classification: 'dsv_telecom_1', regression: 'dsv_housing_1', clustering: 'dsv_segmentation_1', anomaly_detection: 'dsv_transactions_1',
  forecasting: 'dsv_sales_1', text_classification: 'dsv_reviews_1', image_classification: 'dsv_images_1', recommendation: 'dsv_ratings_1',
}

describe('code → pipeline', () => {
  for (const [task, code] of Object.entries(CODE_SAMPLES) as [Task, string][]) {
    it(`${task} : type détecté, pipeline valide`, () => {
      const r = parseCode(code)
      expect(r.task).toBe(task)
      const v = db.versions.find((x) => x.id === DSV[task])!
      const { spec, findings } = buildFromCode(r, { dsvId: v.id, columns: v.schema })
      expect(spec.metadata.task).toBe(task)
      expect(validateStructure(spec).filter((i) => i.severity === 'error')).toEqual([])
      expect(findings.some((f) => f.kind === 'model' && f.node)).toBe(true) // chaque modèle reconnu est relié à son nœud
    })
  }

  it('classification : split, étapes avec colonnes, modèle et hyperparamètres, enregistrement', () => {
    const r = parseCode(CODE_SAMPLES.classification)
    const v = db.versions.find((x) => x.id === 'dsv_telecom_1')!
    const { spec } = buildFromCode(r, { dsvId: v.id, columns: v.schema })
    const split = spec.nodes.find((n) => n.type === 'data.split')!.params
    expect(split).toMatchObject({ strategy: 'stratified', test_ratio: 0.2, cv_folds: 5, seed: 42, target: 'churn' })
    const steps = spec.nodes.find((n) => n.type === 'data.preprocess')!.params.steps
    expect(steps).toEqual(expect.arrayContaining([expect.objectContaining({ type: 'impute_median', columns: ['age', 'data_gb'] }), expect.objectContaining({ type: 'onehot', columns: ['plan', 'contract', 'payment_method'] })]))
    expect(spec.nodes.find((n) => n.type === 'train.model')!.params).toMatchObject({ model_id: 'random_forest', params: { n_estimators: 300, max_depth: 12 }, primary_metric: 'f1' })
    expect(spec.nodes.find((n) => n.type === 'model.register')!.params.name).toBe('churn-model')
  })

  it('XGBoost, LightGBM, CatBoost : leur modèle du catalogue ; classe inconnue signalée', () => {
    for (const [cls, id] of [['LGBMClassifier', 'lightgbm'], ['CatBoostRegressor', 'catboost']])
      expect(parseCode(`m = ${cls}()`).findings.find((f) => f.kind === 'model')).toMatchObject({ status: 'ok', data: { model_id: id } })
    const r = parseCode('from xgboost import XGBClassifier\nm = XGBClassifier(n_estimators=200)\nnet = MyCustomNet()')
    expect(r.findings.find((f) => f.kind === 'model')).toMatchObject({ status: 'ok', data: { model_id: 'xgboost' } })
    expect(r.findings.some((f) => f.kind === 'unsupported')).toBe(true)
  })

  it('la cible retirée de X n’est pas une colonne à exclure', () => {
    const dropped = (code: string) => parseCode(code).findings.filter((f) => f.data.type === 'drop_columns').map((f) => f.data.columns)
    expect(dropped('X = df.drop(columns=["churn"])\ny = df["churn"]')).toEqual([])
    expect(dropped('y = df["churn"]\nX = df.drop(columns=["id", "churn"])')).toEqual([['id']])
    expect(dropped('TARGET = "churn"\nX = df.drop(columns=[TARGET])')).toEqual([])
    expect(dropped('df = df.drop(columns=["id"])')).toEqual([['id']])
  })

  it('notebook .ipynb : seules les cellules de code sont lues', () => {
    const nb = JSON.stringify({ cells: [{ cell_type: 'markdown', source: ['# titre'] }, { cell_type: 'code', source: ['from sklearn.cluster import KMeans\n', 'km = KMeans(n_clusters=3)'] }] })
    expect(sourceOf(nb)).toContain('KMeans(n_clusters=3)')
    expect(parseCode(nb).task).toBe('clustering')
  })

  it('code cassé : erreur affichée avec sa ligne, rien n\'est reconnu', () => {
    const r = parseCode('def train(:\n    x = [1, 2\nreturn x')
    expect(r.findings).toMatchObject([{ kind: 'unsupported', status: 'unsupported', line: 1 }])
    expect(nothingRecognised(r)).toBe(true)
    expect(nothingRecognised(parseCode('bonjour, ceci n est pas du Python'))).toBe(true)
  })

  it('erreurs de syntaxe : crochets, guillemets, textes et commentaires', () => {
    expect(syntaxError('a = 1\nb = f(2')).toEqual({ line: 2, message: '« ( » jamais fermée' })
    expect(syntaxError('a = [1, 2)\n')).toEqual({ line: 1, message: '« ) » en trop' })
    expect(syntaxError('a = "oups\nb = 1')).toEqual({ line: 1, message: 'guillemet jamais fermé' })
    expect(syntaxError('"""doc (sans\nfin [\n"""\n# commentaire (\nx = \'il a dit \\\'(\\\'\'')).toBeNull()
    for (const code of Object.values(CODE_SAMPLES)) expect(syntaxError(code)).toBeNull()
  })
})
