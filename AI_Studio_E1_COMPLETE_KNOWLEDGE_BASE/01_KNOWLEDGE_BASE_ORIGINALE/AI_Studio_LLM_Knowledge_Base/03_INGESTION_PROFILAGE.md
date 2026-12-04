# 03 — Ingestion, validation et profilage des datasets

## 1. Objectif

L'ingestion rend un fichier exploitable et traçable. Le profilage établit un état initial des données avant toute transformation.

Périmètre MVP du cahier des charges : fichiers tabulaires CSV, XLSX et formats compatibles définis. L'extension image, texte et séries temporelles est prévue dans une phase ultérieure.

## 2. Étapes d'ingestion

1. Recevoir le fichier dans un espace utilisateur autorisé.
2. Vérifier extension, taille, format réel et possibilité de lecture.
3. Rejeter proprement un fichier invalide avec une explication.
4. Lire le schéma : noms, nombre de lignes/colonnes, types inférés.
5. Détecter colonnes vides, noms dupliqués, valeurs manquantes et lignes dupliquées.
6. Produire un aperçu sans exposer inutilement de données sensibles.
7. Calculer une empreinte SHA-256 du fichier source.
8. Créer une version de dataset et conserver provenance/métadonnées.

Ne jamais supposer que l'extension suffit à garantir le format.

## 3. Métadonnées minimales recommandées

- `dataset_id`
- `dataset_version`
- `filename` (nom affiché, non utilisé comme identifiant de sécurité)
- `checksum_sha256`
- `created_at`
- `row_count`
- `column_count`
- `columns[]` avec nom, type inféré, taux manquant, cardinalité
- `source_format`
- `owner/workspace`
- `profiling_version`

## 4. Taux de valeurs manquantes

Pour une colonne \(j\) et \(n\) observations :

\[
\tau_j = \frac{1}{n}\sum_{i=1}^{n}\mathbf{1}[x_{ij}\text{ manquant}]
\]

Le taux en pourcentage est \(100\tau_j\).

Interprétation : proportion des cellules absentes dans la colonne. Le calcul doit préciser le dénominateur et la convention de détection des valeurs manquantes (`NaN`, `None`, chaînes vides, sentinelles configurées).

## 5. Doublons

- Doublon exact de ligne : deux lignes identiques selon les colonnes retenues.
- Doublon métier : même entité selon une clé fonctionnelle, même si certaines colonnes diffèrent.
- Quasi-doublon : lignes similaires, à traiter selon le domaine.

Le profilage doit distinguer ces catégories. Les doublons entre train et test sont un risque critique de contamination. Ne pas supprimer automatiquement sans connaître la sémantique métier.

## 6. Types et cardinalité

Pour chaque colonne, identifier :
- numérique entière ;
- numérique flottante ;
- booléenne ;
- catégorielle ;
- date/heure ;
- texte libre ;
- identifiant potentiel.

La cardinalité catégorielle est le nombre de modalités distinctes selon une convention documentée. Une colonne à forte cardinalité peut être un identifiant, une variable catégorielle réelle ou un texte mal typé : le LLM doit demander/raisonner sur le sens métier plutôt que conclure uniquement sur le nombre de modalités.

Le rapport E1 propose `> 100` modalités comme déclencheur heuristique pour envisager encodage fréquentiel ou target encoding hors-pli `[H]`.

## 7. Score de qualité E1

Le rapport E1 propose :
\[
S_{\mathrm{comp}}=1-\frac{N_{\mathrm{manq}}}{np},
\qquad
S_{\mathrm{uniq}}=1-\frac{N_{\mathrm{dup}}}{n}
\]

où \(N_{\mathrm{manq}}\) est le nombre de cellules manquantes, \(N_{\mathrm{dup}}\) le nombre de lignes dupliquées, \(n\) le nombre de lignes et \(p\) le nombre de colonnes.

Le score global est proposé sous forme de moyenne harmonique pondérée :
\[
Q=\frac{\sum_i w_i}{\sum_i w_i/S_i}
\]
avec \(Q=0\) si un des \(S_i\) est nul.

Le document mentionne aussi \(S_{\mathrm{val}}\), part des cellules conformes aux contraintes de type. Les poids et l'agrégation sont des choix de conception à publier et valider, pas une mesure universelle normalisée. Le rapport renvoie à ISO/IEC 25024 pour les mesures chiffrées, et à ISO/IEC 25012 pour le modèle de qualité.

## 8. Sortie attendue du profilage

Le service devrait renvoyer une structure exploitable :
- dimensions ;
- schéma et types ;
- statistiques descriptives ;
- valeurs manquantes ;
- doublons ;
- cardinalités ;
- distributions ;
- déséquilibre de cible si cible définie ;
- anomalies potentielles ;
- alertes de fuite ;
- limites du profilage ;
- références `EvidenceRef` pour chaque résultat.

## 9. Règles pour le LLM

- Ne pas calculer les résultats à la main si le service de profilage est disponible.
- Ne pas assimiler corrélation à causalité.
- Ne pas identifier automatiquement une colonne comme cible sans confirmation si plusieurs candidates existent.
- Ne pas supprimer une colonne sur la seule base d'un taux de valeurs manquantes.
- Expliquer les conventions de profilage utilisées.
