# Dataset Card — AI Studio SFT v1.0

## Intention
Apprendre au modèle le rôle d'assistant pédagogique et d'orchestrateur ML/DL de AI Studio : clarification, explication, planification, prévention des fuites, gouvernance, interprétation de résultats et tool calling.

## Taille et splits
Total : 275 conversations.
- Train : 220
- Validation : 27
- Test : 28

## Couverture
Catégories présentes : contextual_workflow, diagnostic, evaluation_metrics, formula_explanation, intent_clarification, preprocessing_recommendation, project_knowledge, safety_and_governance, split_and_leakage, statistical_method_selection, tool_orchestration.

## Fondement documentaire
Cahier des charges AI Studio et Knowledge Base README préparés à partir des documents de projet. Les formules et heuristiques sont reprises avec leurs limites lorsque documentées.

## Ce que ce dataset n'est pas
- Pas un benchmark de performance du modèle.
- Pas un corpus de résultats réels d'entraînement.
- Pas une définition définitive des endpoints backend.
- Pas un substitut à la base RAG ni aux calculs déterministes.

## Risques et limites
- Certains exemples sont des scénarios synthétiques.
- Les tool calls utilisent des contrats illustratifs et doivent être alignés sur les APIs réelles.
- Les heuristiques de seuil E1 ne sont pas des règles universelles.
- Les exemples ne couvrent pas exhaustivement toutes les modalités DL.
- La qualité finale dépend du modèle de base, du tokenizer, du format fournisseur, du nettoyage et de l'évaluation.

## Utilisation recommandée
1. Valider le corpus avec un expert ML/statistique.
2. Aligner les tools sur les vrais schémas backend.
3. Convertir au format exact du fournisseur.
4. Entraîner un petit run pilote.
5. Évaluer sur `test.jsonl` et un benchmark indépendant.
6. Comparer au modèle de base et garder la possibilité de rollback.
