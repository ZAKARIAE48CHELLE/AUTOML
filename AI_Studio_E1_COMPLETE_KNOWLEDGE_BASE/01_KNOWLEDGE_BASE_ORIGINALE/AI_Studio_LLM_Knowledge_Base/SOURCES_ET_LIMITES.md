# Sources et limites documentaires

## Sources intégrées
- Cahier des charges AI Studio, version 0.1, 29 octobre 2026.
- Rapport E1 Fondements mathématiques, version 1.1, 12 novembre 2026.
- Prototype `verification_formules.py`.
- Prototype `verification_complements.py`.

## Limites à garder visibles
1. Le cahier des charges est une proposition de concertation ; plusieurs décisions sont à valider.
2. Le rapport E1 indique que certaines sources primaires n'ont pas toutes été reconsultées et que les DOI sont à vérifier.
3. Les seuils E1 marqués `[H]` sont des heuristiques.
4. Les formules complémentaires du chapitre 4 du rapport E1 restent à sourcer.
5. Les benchmarks sont issus d'un environnement de prototypage et doivent être refaits sur la machine cible.
6. Le prototype complémentaire dépend du fichier `verif_resultats.json` généré par le prototype principal.
7. Ce paquet ne contient pas le code applicatif AI Studio ni les contrats API complets.

## Points à valider par l'équipe selon le rapport E1
- Quantile type 7 ou type 8.
- Seuils de valeurs manquantes, VIF, déséquilibre, cardinalité et score élevé.
- Formule de target encoding : Micci-Barreca ou lissage additif/scikit-learn.
- Implémentation du test de Little.
- Usage de la validation imbriquée.
- Poids du score global de qualité.

## Important
Ce paquet est une documentation de connaissance. Il ne remplace pas les tests logiciels, les schémas Pydantic, les validations statistiques ni les décisions collectives.
