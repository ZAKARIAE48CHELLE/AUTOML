# Catalogue raisonné des modèles — AI Studio / E1

**Statut :** références de recommandation pour E1 ; entraînement/exécution délégués à E2.  
**Provenance :** [CAHIER-DES-CHARGES] pour les familles/technologies explicitement citées ; [COMPLÉMENT-TECHNIQUE] pour les modèles et équations détaillés.

## 1. Identifier le type de problème avant de recommander un modèle

| Tâche | Cible | Question | Familles candidates |
|---|---|---|---|
| Classification binaire | 2 classes | oui/non, fraude/non fraude | régression logistique, arbre, forêt, boosting, SVM, KNN, Naive Bayes |
| Classification multiclasse | plus de 2 classes | catégorie parmi K | logistique multinomiale, arbres/forêts/boosting, SVM, KNN, Naive Bayes |
| Classification ordinale | classes ordonnées | faible/moyen/élevé | logistique ordinale, modèles d'arbres adaptés |
| Régression | valeur continue | prix, demande, durée | régression linéaire/régularisée, arbres, forêts, boosting, SVR, KNN |
| Clustering | pas de cible | segments naturels | K-Means, DBSCAN, clustering hiérarchique |
| Réduction dimensionnelle | pas de cible | compresser/visualiser | PCA |
| Détection d'anomalies | pas nécessairement de cible | cas rares atypiques | Isolation Forest, méthodes robustes, Local Outlier Factor |
| Séries temporelles | cible indexée dans le temps | prévoir le futur | baseline naïve, modèles autorégressifs, modèles ML avec variables retardées |
| Images/texte | image ou séquence de tokens | vision/NLP | réseaux CNN/Transformers ; extension DL |

La règle E1 de détection automatique (texte/booléen → classification ; flottant non entier → régression ; entier avec ≤20 valeurs uniques → classification sinon régression) est **[HEURISTIQUE]**. Le sens métier prévaut et l'utilisateur confirme la cible et la tâche.

## 2. Régression linéaire

**But / cas d'usage :** baseline interprétable pour une cible continue, relation approximativement linéaire, estimation de contribution des variables.

**Formule :**
\[
\hat y_i=\beta_0+\sum_{j=1}^{p}\beta_jx_{ij}
\]
\[
\hat\beta=\arg\min_\beta\sum_{i=1}^{n}(y_i-\beta_0-X_i\beta)^2
\]

**Hypothèses usuelles pour inférence classique :** linéarité dans les paramètres, erreurs indépendantes, variance conditionnelle constante pour les erreurs-types classiques, absence de colinéarité parfaite ; normalité des erreurs surtout utile pour les tests/intervalles en petits échantillons. La normalité de X n'est pas une exigence générale de prédiction.

**Diagnostics :** résidus vs prédictions (linéarité/hétéroscédasticité), Q-Q des résidus, Durbin-Watson si ordre temporel/sériel pertinent, VIF, observation influente (leverage/Cook). [COMPLÉMENT-TECHNIQUE]

**Évaluation :** MAE, RMSE, MSE, R² ; validation croisée et test final isolé.

**Limites :** relations non linéaires mal captées sans transformations/interactions ; sensibles aux outliers ; multicolinéarité rend les coefficients instables ; extrapolation risquée.

## 3. Régression régularisée — Ridge, Lasso, Elastic Net

**Cas d'usage :** beaucoup de variables, corrélations entre prédicteurs, contrôle de complexité.

Ridge :
\[
\hat\beta=\arg\min_\beta\left[\sum_i(y_i-\hat y_i)^2+\lambda\sum_j\beta_j^2\right]
\]
Lasso :
\[
\hat\beta=\arg\min_\beta\left[\sum_i(y_i-\hat y_i)^2+\lambda\sum_j|\beta_j|\right]
\]
Elastic Net :
\[
\arg\min_\beta\left[\frac{1}{2n}\|y-X\beta\|_2^2+
\lambda\left(\alpha\|\beta\|_1+\frac{1-\alpha}{2}\|\beta\|_2^2\right)\right]
\]

**Diagnostics/tests :** standardisation fit sur train ; CV pour λ/α ; courbe de coefficients ; stabilité de sélection entre plis ; résidus et métriques de régression.

**Limites :** pénalisation dépend de l'échelle ; Lasso peut choisir arbitrairement une variable parmi des prédicteurs fortement corrélés ; Ridge conserve toutes les variables ; sélection/tuning doit être dans la CV.

## 4. Régression logistique

**Cas d'usage :** classification binaire, baseline probabiliste interprétable ; extension multinomiale pour K classes.

\[
P(Y=1|x)=\sigma(\beta_0+x^\top\beta),\quad
\sigma(z)=\frac{1}{1+e^{-z}}
\]
\[
\mathcal L(\beta)=-\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]
\]
Avec régularisation, ajouter une pénalité L1/L2.

**Diagnostics/tests :** matrice de confusion ; ROC-AUC et PR-AUC ; calibration (reliability curve/Brier score) ; courbe de lift si usage métier ; VIF/colinéarité ; relation logit-linéaire pour prédicteurs continus ; séparation parfaite/quasi parfaite ; CV stratifiée.

**Limites :** frontière linéaire dans l'espace transformé ; interactions/non-linéarités nécessitent feature engineering ; seuil 0.5 non universel ; déséquilibre exige métriques et seuil adaptés.

## 5. Arbre de décision (CART)

**Cas d'usage :** règles explicables, relations non linéaires et interactions, variables numériques/catégorielles après encodage approprié.

Classification — impureté de Gini :
\[
G(t)=1-\sum_{k=1}^{K}p_{k|t}^2
\]
Entropie :
\[
H(t)=-\sum_kp_{k|t}\log p_{k|t}
\]
Régression — variance/MSE dans les feuilles. Un split choisit la réduction d'impureté pondérée maximale.

**Diagnostics/tests :** profondeur et taille minimale des feuilles ; validation croisée ; courbes d'apprentissage ; stabilité des règles ; importance par permutation sur validation ; calibration des probabilités si elles servent à décider.

**Limites :** forte variance, instabilité aux petites perturbations ; arbres profonds surapprennent ; probabilités souvent peu calibrées ; extrapolation faible en régression.

## 6. Random Forest / Extra Trees

**Cas d'usage :** tabulaire non linéaire, interactions, baseline robuste sans normalisation stricte ; réduction de variance par agrégation.

\[
\hat f(x)=\frac1B\sum_{b=1}^{B}T_b(x)
\]
Classification : vote majoritaire ou moyenne des probabilités. Bootstrap et sous-échantillonnage de variables décorrelent les arbres ; ExtraTrees ajoute davantage d'aléa dans les seuils.

**Diagnostics/tests :** OOB si bootstrap disponible ; CV ; écart train/validation ; nombre d'arbres et profondeur ; permutation importance sur validation ; calibration ; performance par sous-groupe.

**Limites :** modèle volumineux et moins interprétable qu'un arbre ; biais possible sur catégories à forte cardinalité avec certaines importances impurity ; extrapolation limitée ; coût mémoire.

## 7. Gradient Boosting — XGBoost / LightGBM / CatBoost

**Cas d'usage :** tabulaire structuré, performances fortes, relations non linéaires et interactions. Le cahier des charges cite XGBoost et LightGBM comme technologies candidates ; CatBoost apparaît dans le rapport E1 pour les statistiques ordonnées de catégories. Disponibilité réelle à confirmer dans le catalogue.

Principe additif :
\[
F_M(x)=F_0(x)+\sum_{m=1}^{M}\eta\,\gamma_m h_m(x)
\]
Chaque nouvel apprenant réduit une fonction de perte via les gradients (et selon l'implémentation les approximations du second ordre).

**Diagnostics/tests :** validation croisée ; early stopping sur validation séparée ; courbes train/validation ; recherche d'hyperparamètres sous budget ; calibration ; importance par permutation/SHAP si approuvé ; tests de dérive et stabilité.

**Limites :** nombreux hyperparamètres ; tuning coûteux ; risque de fuite via early stopping/tuning si validation mal gérée ; explication locale globale délicate ; catégories et valeurs manquantes dépendent de l'implémentation.

## 8. SVM / SVR

**Cas d'usage :** petits/moyens jeux, marge maximale, espaces de grande dimension ; kernel pour frontières non linéaires.

SVM linéaire à marge souple :
\[
\min_{w,b,\xi}\frac12\|w\|^2+C\sum_i\xi_i
\]
sous \(y_i(w^\top x_i+b)\ge1-\xi_i,\ \xi_i\ge0\).

**Diagnostics/tests :** standardisation ; CV pour C, gamma et kernel ; contrôle du nombre de vecteurs de support ; calibration probabiliste séparée si probabilités nécessaires ; métriques classification ou MAE/RMSE pour SVR.

**Limites :** coût mémoire/temps élevé sur grands n ; sensibilité aux hyperparamètres et à l'échelle ; interprétabilité faible avec kernels ; classes déséquilibrées nécessitent pondération/seuil.

## 9. K-Nearest Neighbors (KNN)

**Cas d'usage :** baseline locale, données où les observations proches ont des cibles similaires, petit/moyen volume.

Classification :
\[
\hat y(x)=\operatorname{mode}\{y_i:i\in N_k(x)\}
\]
Régression :
\[
\hat y(x)=\frac1k\sum_{i\in N_k(x)}y_i
\]
Distance euclidienne :
\[
d(x,z)=\sqrt{\sum_j(x_j-z_j)^2}
\]

**Diagnostics/tests :** scaling obligatoire selon la distance ; CV pour k, métrique et pondération ; stabilité au choix de k ; performance par densité/sous-groupe.

**Limites :** prédiction coûteuse ; dimension élevée dégrade la notion de proximité ; sensible au scaling, bruit, variables non pertinentes et déséquilibre.

## 10. Naive Bayes

**Cas d'usage :** baseline rapide, classification texte/sac de mots, variables conditionnellement informatives.

\[
P(Y=c|x)\propto P(Y=c)\prod_jP(X_j=x_j|Y=c)
\]
Variantes : Gaussian, Multinomial, Bernoulli, Complement selon les données.

**Diagnostics/tests :** vérifier le type de données et la variante ; CV stratifiée ; calibration (les probabilités peuvent être trop extrêmes) ; matrice de confusion, macro-F1/PR-AUC.

**Limites :** hypothèse d'indépendance conditionnelle souvent fausse ; probabilités mal calibrées ; dépendance aux distributions supposées.

## 11. MLP — réseau dense

**Cas d'usage :** relations non linéaires complexes, données tabulaires de taille suffisante, interactions apprises.

\[
a^{(l)}=\phi(W^{(l)}a^{(l-1)}+b^{(l)})
\]
Classification softmax :
\[
p_k=\frac{e^{z_k}}{\sum_j e^{z_j}}
\]
Perte cross-entropy :
\[
\mathcal L=-\sum_i\sum_k y_{ik}\log p_{ik}
\]

**Diagnostics/tests :** courbes loss train/validation ; early stopping ; seeds multiples ; gradient/NaN checks ; calibration ; CV ou validation dédiée ; contrôle du coût CPU/GPU.

**Limites :** besoin de données et réglages ; sensibilité scaling/initialisation ; reproductibilité parfois non bit-à-bit ; interprétabilité faible ; DL tabulaire n'est pas automatiquement supérieur au boosting.

## 12. Clustering — K-Means

**Cas d'usage :** segmentation exploratoire de groupes compacts, variables numériques mises à l'échelle.

\[
\min_{C_1,\dots,C_K}\sum_{k=1}^{K}\sum_{x_i\in C_k}\|x_i-\mu_k\|_2^2
\]

**Diagnostics/tests :** inertie/elbow ; silhouette ; stabilité selon seed et échantillon ; profils métier des clusters ; comparaison de plusieurs K.

**Limites :** K fixé à l'avance ; suppose des groupes plutôt sphériques/compacts ; sensible aux outliers et à l'échelle ; résultat dépend de l'initialisation.

## 13. Clustering — DBSCAN

**Cas d'usage :** clusters de forme arbitraire et détection de points isolés ; données où la densité est significative.

Notions : voisinage \(N_\epsilon(x)\), point central si \(|N_\epsilon(x)|\ge MinPts\). Pas d'objectif fermé universel comme K-Means.

**Diagnostics/tests :** k-distance plot pour epsilon ; sensibilité à epsilon/MinPts ; proportion de bruit ; cohérence des clusters ; stabilité.

**Limites :** difficulté avec densités variables ; paramètres sensibles ; distance/scaling cruciaux ; haute dimension problématique.

## 14. Clustering hiérarchique

**Cas d'usage :** exploration des proximités et dendrogramme ; petits/moyens jeux.

Single/complete/average/Ward agrègent des clusters selon une distance/lien. Ward minimise l'augmentation de somme des carrés intra-cluster.

**Diagnostics/tests :** silhouette ; stabilité ; dendrogramme ; sensibilité à la métrique et au linkage.

**Limites :** coût mémoire/temps souvent élevé ; choix de la coupure ; sensible à la distance et aux outliers.

## 15. PCA — réduction dimensionnelle

**Cas d'usage :** compression linéaire, visualisation, réduction de colinéarité, préparation de modèles sensibles aux dimensions.

\[
S=\frac{1}{n-1}X_c^\top X_c,\quad Sv_j=\lambda_jv_j
\]
Projection :
\[
Z=X_cV_q
\]
Variance expliquée par composante :
\[
EVR_j=\lambda_j/\sum_l\lambda_l
\]

**Diagnostics/tests :** variance expliquée cumulée ; reconstruction error ; stabilité des composantes ; vérifier scaling préalable si unités différentes ; PCA fit sur train uniquement.

**Limites :** relations linéaires seulement ; composantes moins interprétables ; perte d'information ; sensible à l'échelle/outliers ; ne prend pas en compte la cible.

## 16. Isolation Forest — anomalie

**Cas d'usage :** détection non supervisée d'observations rares et isolables ; E1 la cite explicitement.

\[
s(x,n)=2^{-\mathbb E[h(x)]/c(n)}
\]
**Diagnostics/tests :** choisir/documenter contamination ; examiner les scores et exemples ; comparer avec Tukey/MAD ; tester stabilité selon seed et sous-échantillon.

**Limites :** contamination est un paramètre ; anomalie contextuelle pas toujours détectée ; score n'est pas une probabilité ; ne jamais supprimer automatiquement.

## 17. Images, texte et séries temporelles — statut

Le cahier des charges place les extensions image/texte/séries temporelles et le DL approfondi dans une extension P2/P3 dont le périmètre exact reste à valider. Le rapport E1 mentionne l'extension images comme hors MVP. Les CNN, Transformers, modèles séquentiels et modèles de prévision doivent donc être présentés comme **extensions à spécifier**, pas comme fonctionnalités E1 déjà livrées.

Pour ces modalités, exiger des splits dédiés (par source/groupe pour images, par document/auteur pour texte selon tâche, chronologique pour séries temporelles), des métriques propres à la modalité et des tests dédiés.

## 18. Règle universelle de comparaison

Comparer les modèles avec :
- même dataset et version ;
- même cible ;
- même split ou mêmes plis ;
- même prétraitement et garde-fous ;
- même métrique principale et métriques secondaires ;
- mêmes seeds ou protocole de répétition ;
- temps, mémoire et matériel consignés ;
- baseline conservée ;
- test final jamais utilisé pour sélectionner le modèle.
