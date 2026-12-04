# AI Studio — SFT Fine-tuning Dataset

## Contenu
- `train.jsonl` : 220 exemples
- `validation.jsonl` : 27 exemples
- `test.jsonl` : 28 exemples
- `tool_schemas_illustrative.json` : contrats illustratifs pour les trois outils cités dans la documentation
- `dataset_card.md` : périmètre, limites et procédure d'utilisation

## Format
Chaque ligne est un objet JSON contenant `messages` au format conversationnel :
- `system`
- `user`
- `assistant`
- et, pour les scénarios d'orchestration, `assistant.tool_calls` puis `tool`.

Le champ `metadata` permet l'audit et peut être retiré lors de la conversion vers le format strict demandé par le fournisseur.

## Répartition
Découpage déterministe 80/10/10 après mélange avec seed 20261128. Vérifier les doublons sémantiques avant une campagne d'entraînement réelle.

## Important
Les appels d'outils sont des exemples de contrat illustratifs. Le cahier des charges ne spécifie pas les schémas API complets. Aligner les noms, arguments, retours et états sur le backend réel avant entraînement avec tool calling.

Les exemples de réponses d'outils sont synthétiques et servent à apprendre le comportement de l'assistant après réception d'un résultat. Ils ne représentent pas des résultats réels de vos datasets.

## Recommandation
Utiliser ce corpus comme première version SFT de comportement. Garder les formules et la documentation technique détaillée dans le RAG. Ne pas compter sur le fine-tuning pour mémoriser toute la base scientifique. Créer ensuite un jeu d'évaluation indépendant, relu par l'équipe.
