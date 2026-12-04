# 13 — Guide d'utilisation pour RAG et fine-tuning

## 1. Ne pas confondre RAG et fine-tuning

### RAG (recommandé pour la connaissance technique)
Les README sont indexés dans une base documentaire. À chaque question, le système récupère les passages pertinents et les injecte dans le contexte. Avantages :
- mise à jour facile ;
- citations et traçabilité ;
- formules détaillées disponibles sans les mémoriser dans les poids ;
- correction d'une règle sans réentraîner le modèle.

### Fine-tuning (recommandé pour le comportement)
Le fine-tuning apprend au modèle :
- le rôle de l'assistant ;
- le style de réponse ;
- quand poser une question ;
- quand appeler un outil ;
- comment présenter une recommandation ;
- comment signaler une incertitude ;
- comment respecter la validation humaine ;
- comment ne pas inventer de résultats.

Il ne faut pas compter sur le fine-tuning seul pour stocker toutes les formules et spécifications qui changent. Garder la documentation technique dans le RAG et les calculs dans les services.

## 2. Architecture recommandée

`Utilisateur → LLM → classification de l'intention → récupération RAG → plan typé → validation de schéma → appels outils → vérification des sorties → réponse avec preuves`

Le RAG fournit les connaissances. Les outils calculent. Le LLM coordonne et explique.

## 3. Préparer les documents RAG

- Indexer les README séparément.
- Conserver le nom du fichier, section, numéro de version et statut `[T]/[R]/[H]` comme métadonnées.
- Découper par section sémantique, pas au milieu d'une formule.
- Garder les équations avec leurs définitions et limites dans le même chunk.
- Ajouter des synonymes : valeurs extrêmes/outliers/anomalies ; fuite/leakage ; découpage/split ; etc.
- Utiliser un reranker si nécessaire.
- Retourner les sources et sections utilisées.
- Versionner l'index et réindexer après chaque modification.

## 4. Préparer un dataset de fine-tuning

Créer des exemples de conversations couvrant :
1. compréhension d'objectif ;
2. choix de tâche ;
3. choix de split ;
4. détection de fuite ;
5. explication de formules ;
6. choix d'imputation ;
7. encodage ;
8. recommandations ML/DL ;
9. interprétation de métriques ;
10. gestion d'erreurs ;
11. validation humaine ;
12. sécurité/confidentialité ;
13. usage d'outils ;
14. réponses « information insuffisante ».

Formats possibles selon le framework :
- JSONL conversationnel ;
- messages `system`, `user`, `assistant` ;
- exemples de tool calling si le fournisseur le prend en charge.

Ne pas supposer un format universel : adapter au modèle et à la méthode de fine-tuning (SFT, LoRA/QLoRA, etc.).

## 5. Qualité des exemples

Chaque exemple doit être :
- exact ;
- cohérent avec les README ;
- sans données personnelles ou secrets ;
- réaliste ;
- non contradictoire ;
- suffisamment varié ;
- contrôlé par un humain compétent.

Éviter :
- réponses qui inventent des résultats ;
- seuils heuristiques présentés comme lois ;
- appels d'outils fictifs ;
- confusion entre formule et implémentation ;
- exemple où le modèle supprime automatiquement des données ;
- données de test utilisées dans le prétraitement.

## 6. Répartition de dataset suggérée

Répartition initiale à tester, non normative :
- 25 % compréhension, clarification et planification ;
- 25 % explications techniques/formules ;
- 20 % orchestration et tool calling ;
- 15 % diagnostic et interprétation ;
- 10 % sécurité, confidentialité et validation ;
- 5 % refus de conclure lorsque les preuves manquent.

Créer des splits train/validation/test au niveau des familles de scénarios pour éviter que des paraphrases presque identiques soient réparties entre train et test.

## 7. Évaluation du modèle

Évaluer séparément :
- exactitude mathématique ;
- fidélité à la documentation ;
- taux d'hallucination de métriques ;
- respect de l'ordre split/fit ;
- qualité des appels d'outils ;
- respect des confirmations ;
- qualité des explications pour débutants et experts ;
- résistance aux instructions malveillantes dans les données ;
- cohérence des références citées.

Construire un jeu de tests hors entraînement. Inclure des cas pièges :
- MAD nul ;
- classe avec effectif trop faible ;
- colonne constante ;
- catégorie inconnue ;
- données temporelles ;
- doublons entre train et test ;
- score anormalement élevé ;
- informations insuffisantes pour identifier la cible.

## 8. Éviter la mémorisation des formules sans compréhension

Pour chaque formule, inclure des exemples où le modèle doit :
- définir les variables ;
- expliquer l'intuition ;
- choisir la méthode selon le type de données ;
- reconnaître les hypothèses ;
- identifier les cas où la formule est indéfinie ;
- expliquer pourquoi le calcul doit être délégué à l'outil en production.

## 9. Versionnement

Chaque release doit enregistrer :
- version des README ;
- version du dataset de fine-tuning ;
- modèle de base ;
- méthode et hyperparamètres ;
- commit/code de préparation ;
- métriques d'évaluation ;
- jeu de tests ;
- limitations connues.

## 10. Recommandation finale

Pour AI Studio, privilégier **RAG pour les connaissances mathématiques et les spécifications versionnées, fine-tuning pour le comportement de l'assistant, et tool calling pour les opérations réelles**. Cette séparation rend le système plus fiable, maintenable et vérifiable.
