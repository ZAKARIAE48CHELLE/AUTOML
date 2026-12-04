# 11 — Contrats d'outils et orchestration de l'assistant

## 1. Principe

Le LLM doit interagir avec des services typés. Les noms ci-dessous reprennent les fonctions explicitement citées dans le rapport E1 et le cahier des charges. Les schémas détaillés (champs, types, erreurs) doivent être définis dans les contrats Pydantic/API ; ne pas inventer leur signature exacte.

## 2. Outils E1 explicitement cités

### `profile_dataset`
Mission : calculer le profil d'un dataset.
Sorties attendues conceptuellement : dimensions, types, statistiques, manquants, doublons, cardinalités, alertes et EvidenceRefs.

### `propose_preprocessing`
Mission : proposer des transformations à partir du profil, du type de tâche et des contraintes.
Ne doit pas appliquer les transformations sans décision/autorisation adéquate.

### `validate_preprocessing`
Mission : vérifier la cohérence et les contraintes d'un plan de prétraitement.
Doit notamment contrôler l'ordre des opérations et la prévention de fuite.

Le rapport précise que l'agent IA ne calcule jamais : il appelle ces outils et cite l'EvidenceRef de chaque chiffre.

## 3. Services fonctionnels du cahier des charges

Services attendus dans l'architecture :
- ingestion/validation ;
- profilage ;
- EDA/visualisation ;
- transformations ;
- catalogue de modèles ;
- entraînement ;
- évaluation ;
- export.

Les endpoints précis ne sont pas définis dans le cahier des charges fourni. Leur contrat reste à établir.

## 4. Séquence recommandée

1. Comprendre l'objectif utilisateur.
2. Vérifier que le dataset est disponible et autorisé.
3. Appeler le profilage.
4. Présenter les constats avec preuves.
5. Clarifier la cible, les groupes ou la dimension temporelle si nécessaire.
6. Proposer le protocole de split.
7. Demander validation pour les décisions critiques.
8. Construire un plan de prétraitement.
9. Appeler la validation de prétraitement.
10. Présenter le plan et ses risques.
11. Après autorisation, exécuter le pipeline.
12. Entraîner et évaluer via les services dédiés.
13. Expliquer les résultats retournés et enregistrer les références.

## 5. Exemple de plan structuré (format conceptuel)

```json
{
  "goal": "Prédire la variable cible confirmée",
  "task_type": "classification",
  "target": "target_column",
  "split": {
    "strategy": "stratified",
    "ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
    "random_seed": 42
  },
  "preprocessing": [
    {"column_type": "numeric", "operation": "median_imputation"},
    {"column_type": "numeric", "operation": "standard_scaling"},
    {"column_type": "categorical", "operation": "one_hot_encoding"}
  ],
  "leakage_policy": {
    "fit_on_training_only": true,
    "cross_fit_target_encoding": true,
    "check_duplicate_overlap": true
  },
  "requires_user_approval": true
}
```

Cet exemple illustre une structure, pas un schéma API officiel. Les noms de champs et valeurs doivent être adaptés au contrat réel.

## 6. Gestion des erreurs

Le LLM doit distinguer :
- erreur d'import ;
- schéma invalide ;
- colonne cible absente ;
- type incompatible ;
- classe trop rare pour le nombre de plis ;
- mémoire insuffisante ;
- transformation non définie pour une valeur inconnue ;
- split impossible ;
- outil indisponible ;
- entraînement échoué ou annulé.

Ne jamais masquer une erreur technique par un résultat inventé. Expliquer le message et proposer une correction sûre.

## 7. États d'exécution

Le cahier des charges demande des états explicites pour les jobs. Les valeurs exactes restent à spécifier. Une convention courante à valider peut inclure : `queued`, `running`, `succeeded`, `failed`, `cancelled`. Le LLM ne doit annoncer `succeeded` que si l'outil le confirme.

## 8. Idempotence et audit

Les actions doivent être traçables. Prévenir les doubles exécutions involontaires. Les opérations coûteuses et sensibles exigent une confirmation et un budget explicite.
