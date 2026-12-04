# Métadonnées recommandées pour l'index RAG E1

Chaque chunk doit être stocké avec les champs suivants :

```json
{
  "project": "AI Studio",
  "module": "E1",
  "knowledge_version": "2.0",
  "document_id": "03_CORRELATION_FEATURE_SELECTION",
  "section": "VIF",
  "topic": ["correlation", "multicollinearity", "feature_selection"],
  "task_types": ["regression", "classification"],
  "data_types": ["numeric"],
  "methods": ["VIF", "correlation_matrix"],
  "formula_present": true,
  "limitations_present": true,
  "tests_present": true,
  "provenance": "SOURCE-E1",
  "status": "reference",
  "source_file": "Rapport_E1_Fondements_mathematiques_LaTeX.pdf",
  "source_section": "3.5; 10.4; 11.2"
}
```

## Règles de chunking
- Un chunk = une méthode ou un sujet complet.
- Garder formule, définition des symboles, hypothèses, limites et tests dans le même chunk.
- Éviter de couper les équations.
- Indexer les documents de référence séparément des exemples SFT.
- Utiliser les mots-clés français et anglais : corrélation/correlation, fuite/leakage, anomalie/outlier, encodage/encoding, etc.
- Renvoyer titre, section, version, provenance et statut avec chaque passage.

## Priorité en cas de contradiction
1. schémas et résultats actuels des outils déterministes ;
2. rapport E1 versionné pour les conventions E1 ;
3. cahier des charges pour le périmètre produit ;
4. compléments techniques de cette release ;
5. exemples SFT (jamais source de vérité).
