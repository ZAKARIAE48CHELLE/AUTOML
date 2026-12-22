# Phase 2 — Rapport Récapitulatif : Catalogue de Modèles & Validation V-Train

> **Public visé :** Débutant en développement backend & Machine Learning  
> **Module :** E2 — Model Training & Evaluation  
> **Statut de la phase :** ✅ **100% Terminé et Validé**  
> **Date de réalisation :** 27 Novembre 2026  

---

## 1. Quel était le but de cette Phase 2 ?

Imaginez que vous alliez dans un restaurant :
1. Vous avez besoin d'une **carte (le menu)** pour savoir quels plats sont disponibles aujourd'hui.
2. Si vous commandez un plat qui n'existe pas ou si vous demandez une cuisson impossible (ex: "cuisson à -50 degrés"), le serveur doit **refuser votre commande tout de suite** au lieu d'aller gaspiller du gaz et du temps en cuisine.

C'est exactement le rôle de la **Phase 2** pour votre microservice E2 :
- **Le Catalogue (`/models/catalog`)** : C'est le menu des algorithmes IA que votre plateforme sait entraîner.
- **Les Ressources (`/training/resources`)** : C'est la capacité de votre cuisine (combien de processeurs CPU et cartes graphiques GPU sont allumés).
- **La Validation V-Train (`/training/validate`)** : C'est le garde du corps ! Avant de lancer un entraînement qui peut prendre 30 minutes, il vérifie en quelques millisecondes que les réglages choisis par l'utilisateur sont valides et cohérents.

---

## 2. Qu'est-ce qu'on a fait concrètement ?

### Action 1 : Le Menu dynamique des modèles (`GET /models/catalog`)
- Votre service lit le catalogue partagé officiel `packages/contracts/models.json`.
- Il permet de filtrer intelligemment :
  - **Par modalité :** `modality=tabular` (tableaux Excel/CSV), `modality=image`, `modality=interactions` (systèmes de recommandation). Si on lui demande une modalité qu'on ne supporte pas (comme `audio`), il répond proprement une liste vide `[]`.
  - **Par tâche :** `task=classification`, `task=regression`, `task=clustering`, etc.
  - **Sécurité Deep Learning (G-DL Gate) :** Si les modèles de Deep Learning sont verrouillés (`GATE_DL_OPEN=false`), le modèle apparaît dans la liste mais avec un badge `disabled=True` pour expliquer à l'interface qu'il n'est pas encore accessible.

---

### Action 2 : La détection automatique du matériel (`GET /training/resources`)
- Au lieu de valeurs fixes inventées, le service regarde réellement votre ordinateur :
  - `cpu` : détecte le nombre réel de cœurs de votre processeur (avec `os.cpu_count()`).
  - `gpu` : vérifie automatiquement si une carte graphique NVIDIA avec CUDA est détectée.
  - `concurrency` : calcule le nombre de modèles qu'on peut entraîner en même temps sans faire ramer la machine.
  - `budget_caps` : fixe les limites maximales de sécurité (ex : maximum 100 essais ou 60 minutes de recherche automatique).

---

### Action 3 : Le vigile de validation (`POST /training/validate`)
Lorsqu'un utilisateur (ou le canvas de l'étudiant E4) configure un entraînement, il envoie sa configuration à `/training/validate`. Votre code vérifie 5 règles fondamentales :

1. **Le modèle existe-t-il ?**  
   Si l'identifiant n'est pas dans le catalogue $\rightarrow$ Anomalie `T_MODEL`.
2. **Le modèle est-il adapté au problème ?**  
   Si l'utilisateur essaie de faire de la prédiction de prix (régression) avec un algorithme de classification $\rightarrow$ Anomalie `T_TASK`.
3. **La métrique d'évaluation est-elle logique ?**  
   Si l'utilisateur demande d'évaluer une classification avec une métrique de régression (ex: `rmse`) $\rightarrow$ Anomalie `T_METRIC`.
4. **Les hyperparamètres respectent-ils les bornes ?** *(Grande nouveauté ajoutée !)*  
   Si l'utilisateur demande une forêt aléatoire avec `-10` arbres ou une profondeur de `9999` $\rightarrow$ Anomalie `T_PARAM` avec un message clair indiquant le minimum et le maximum autorisés.
5. **Le budget dépasse-t-il la limite ?**  
   Si l'utilisateur demande 1000 essais alors que le plafond est de 100 $\rightarrow$ Anomalie `T_BUDGET`.
6. **L'empreinte cryptographique (`content_hash`) :**  
   Le service calcule un hash SHA-256 déterministe de la configuration pour que l'orchestrateur E4 puisse mémoriser que cette configuration exacte a été validée.

---

## 3. Les Tests : Preuve que tout fonctionne à 100%

Nous avons lancé la suite de tests officielle pour vérifier E2 et tous ses services partenaires :

```powershell
python -m pytest tests\test_microservices.py tests\test_pipeline_types.py -v
```

### Résultat du test :
```text
======================== 32 passed, 1 warning in 13.34s ========================
```

👉 **32 tests sur 32 ont réussi sans aucune erreur !**  
Les tests spécifiques à E2 ont notamment validé :
- Que les modèles de vision ont bien une option classique et une option deep learning (`test_e2_training_service`).
- Que les requêtes pour l'audio renvoient bien une liste vide `[]`.
- Que les modèles de recommandation (`als`, `popularity`) sont présents.
- Que la validation bloque les incompatibilités de tâches (`T_TASK`), de métriques (`T_METRIC`) et de porte deep learning (`T_GATE_DL`) (`test_e2_training_validation_rules`).

---

## 4. Petit lexique pour débutant

| Terme | Définition simple |
|:---|:---|
| **Hyperparamètre** | Un bouton de réglage d'un algorithme (ex : le nombre d'arbres dans une forêt aléatoire, ou la vitesse d'apprentissage `learning_rate`). |
| **JSON Schema** | Le cahier des charges d'un réglage : il définit son type (entier, nombre à virgule) et ses valeurs minimales et maximales acceptées. |
| **Gating (Porte G-DL)** | Un mécanisme de sécurité : on garde fermés certains modèles complexes (Deep Learning) tant que les modèles simples n'ont pas été maîtrisés. |
| **Content Hash** | Une empreinte digitale chiffrée (SHA-256). Si vous changez ne serait-ce qu'un chiffre dans un hyperparamètre, l'empreinte change totalement. |

---

## 5. Et maintenant, quelle est la suite ?

Avec la Phase 1 (Base de données) et la Phase 2 (Catalogue & Validation) validées :
👉 Nous pouvons attaquer la **Phase 3 : Le Moteur d'Entraînement Réel** !  
Dans la Phase 3, nous allons coder le vrai entraînement des modèles Scikit-Learn et XGBoost avec le calcul mathématique des métriques et le scellement du `protocol_hash`.
