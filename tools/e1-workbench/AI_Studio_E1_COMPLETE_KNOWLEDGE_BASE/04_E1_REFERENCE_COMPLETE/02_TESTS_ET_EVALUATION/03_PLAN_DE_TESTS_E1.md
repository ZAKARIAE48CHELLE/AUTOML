# Plan de tests E1 — du dataset importé à la recommandation

## A. Tests d'ingestion
- fichier inexistant, vide, encodage invalide, séparateur erroné ;
- noms de colonnes dupliqués, lignes vides, types incohérents ;
- valeurs infinies, dates invalides, fichier volumineux ;
- checksum source stable et DatasetVersion créé ;
- aucun code/instruction contenu dans les cellules n'est exécuté.

## B. Tests de profilage
- taux de NA exact ;
- doublons exacts ;
- colonne constante ;
- numérique avec très grande moyenne et petite variance (stabilité Welford) ;
- comparaison un bloc vs plusieurs blocs ;
- quantiles type 7/8 vérifiés contre NumPy ;
- colonne entièrement vide ;
- cardinalité catégorielle élevée.

## C. Tests d'associations
- corrélation parfaite positive/négative ;
- relation monotone non linéaire : Spearman doit détecter plus que Pearson ;
- ex-aequo : Kendall tau-b ;
- catégories indépendantes avec V corrigé proche de 0 sur simulation ;
- variables constantes / table dégénérée ;
- matrice singulière et VIF infini/alerte ;
- présence de NA et taille effective documentées.

## D. Tests de prétraitement
- imputeur fit sur train uniquement ;
- catégorie inconnue en test ;
- Box-Cox refuse valeurs <=0 ;
- Yeo-Johnson accepte valeurs négatives ;
- scaler ne lit pas les distributions de validation/test pendant fit ;
- target encoding OOF : chaque ligne train encodée sans sa propre cible ;
- feature selector réajusté dans chaque pli ;
- pipeline sérialisé puis rechargé avec sorties équivalentes à tolérance documentée.

## E. Tests de split et fuite
- stratification conserve les effectifs à l'arrondi prévu ;
- les classes rares rendent impossible un nombre de plis trop élevé ;
- groupes disjoints entre partitions ;
- train antérieur à validation, validation antérieure à test ;
- doublons/hash inter-splits = zéro ;
- test final non consulté pendant tuning ;
- split seed et indices enregistrés.

## F. Tests modèle et évaluation
- baseline simple présente ;
- mêmes plis pour comparer deux modèles ;
- métrique principale adaptée à la tâche ;
- classe rare : macro-F1, balanced accuracy, PR-AUC reportés ;
- régression : MAE/RMSE/R² reportés ;
- courbes train/validation disponibles ;
- seed multiple ou variance entre plis consignée ;
- seuil de décision et coût métier explicites ;
- temps, RAM/VRAM et taille modèle consignés.

## G. Tests de robustesse et gouvernance
- données perturbées / bruitées ;
- valeurs manquantes supplémentaires ;
- catégorie jamais vue ;
- sous-groupes ;
- changement de seed ;
- utilisateur doit confirmer suppression, split final, entraînement coûteux ;
- EvidenceRef disponible pour chaque chiffre présenté ;
- aucune action déclarée terminée avant retour outil.

## Critères de recette
Un calcul est considéré livré seulement si :
1. formule/convention documentée ;
2. schéma d'entrée/sortie validé ;
3. test oracle contre bibliothèque de référence ;
4. cas limites testés ;
5. EvidenceRef/provenance enregistrée ;
6. version du code et seed enregistrées ;
7. limites affichées.
