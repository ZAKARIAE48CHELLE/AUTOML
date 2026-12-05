# 07 — Découpage des données et prévention des fuites

## 1. Choisir le protocole avant le prétraitement

Le split dépend de la structure des observations :
- aléatoire : observations indépendantes et échangeables ;
- stratifié : préserver approximativement les proportions de classes ;
- groupé : empêcher qu'un même groupe soit présent dans plusieurs ensembles ;
- chronologique : respecter l'ordre temporel.

Le choix doit être explicité et validé.

## 2. Tailles des ensembles

Pour ratios \(r_{\mathrm{train}},r_{\mathrm{val}},r_{\mathrm{test}}\) :
\[
n_{\mathrm{train}}=\operatorname{arrondi}(r_{\mathrm{train}}n)
\]
\[
n_{\mathrm{val}}=\operatorname{arrondi}(r_{\mathrm{val}}n)
\]
\[
n_{\mathrm{test}}=n-n_{\mathrm{train}}-n_{\mathrm{val}}
\]

La somme des ratios doit être égale à 1, sous tolérance documentée.

## 3. Stratification

Pour chaque classe \(k\) et ensemble \(s\) :
\[
n_{s,k}\approx r_s n_k
\]

Condition indiquée par E1 : l'effectif de chaque classe doit être au moins égal au nombre de plis pour une stratification en K-fold.

### Allocation par plus grands restes (Hamilton)

Pour un ensemble \(s\) :
1. \(a_k=r_s n_k\).
2. Affecter \(b_k=\lfloor a_k\rfloor\).
3. Calculer le nombre de sièges restants :
\[
R=\operatorname{arrondi}(r_s n)-\sum_k b_k
\]
4. Ajouter 1 aux \(R\) classes ayant les plus grandes parties fractionnaires \(a_k-b_k\).
5. Calculer le test comme reste après train et validation :
\[
n_{\mathrm{test},k}=n_k-n_{\mathrm{train},k}-n_{\mathrm{val},k}
\]

E1 rapporte que l'écart train/validation à la cible est au plus 1 par classe et celui du test au plus 2 dans cette construction. Les effectifs doivent être contrôlés et aucun effectif négatif n'est acceptable.

## 4. Split groupé

Un groupe ne doit jamais apparaître dans deux ensembles :
\[
G_{\mathrm{train}}\cap G_{\mathrm{test}}=\varnothing
\]
et de même pour validation. Exemple : plusieurs lignes appartenant au même client, patient, appareil ou source doivent rester ensemble.

## 5. Split chronologique

E1 impose :
\[
\max(t_{\mathrm{train}})<\min(t_{\mathrm{val}})
<\min(t_{\mathrm{test}})
\]
La formulation opérationnelle doit aussi vérifier que les intervalles ne se chevauchent pas et que les variables utilisées à la prédiction sont disponibles à la date de prédiction.

## 6. Validation croisée imbriquée

La validation croisée imbriquée sépare sélection d'hyperparamètres et estimation de généralisation :
- boucle externe : estime la performance ;
- boucle interne : choisit les hyperparamètres sur les données d'entraînement du pli externe.

E1 :
\[
\widehat{Err}_{nested}=
\frac1{K_{ext}}\sum_{k=1}^{K_{ext}}
L(f_{\theta_k^*},D_{\mathrm{test}}^{(k)})
\]

Coût :
\[
N_{\mathrm{ent}}=K_{ext}(K_{int}|G|+1)
\]
où \(|G|\) est le nombre de configurations. Pour une recherche à budget fixe \(B\), remplacer \(|G|\) par \(B\).

E1 propose la validation imbriquée comme option pour petits jeux sans test final isolé ; si un test final isolé est correctement conservé, la validation imbriquée n'est pas obligatoire dans la proposition E1.

## 7. Taxonomie de fuite

- fuite de cible : variable indisponible au moment réel de la prédiction ;
- contamination train-test : estimateur appris avant le split ;
- doublons inter-ensembles ;
- fuite temporelle ;
- fuite par groupes ;
- fuite induite par le target encoding ou sélection de variables hors-pli.

## 8. Tests anti-fuite

### Doublons entre train et test
\[
\exists(i,j)\in D_{\mathrm{train}}\times D_{\mathrm{test}}:
h(x_i)=h(x_j)
\]
où \(h\) est une empreinte stable de la ligne selon les colonnes retenues.

Tout recouvrement est une alerte critique et un blocage proposé par E1.

### Variable suspecte
Examiner :
- corrélation \(|r(x,y)|\) anormalement élevée ;
- AUC d'une seule variable ;
- information mutuelle anormalement élevée ;
- disponibilité réelle de la variable au moment de la prédiction.

E1 propose AUC ou exactitude > 0.95 comme déclencheur d'audit `[H]`, pas comme preuve automatique de fuite.

### Inflation due à la fuite
\[
\Delta_r=M_{\mathrm{sans\ garde},r}-M_{\mathrm{avec\ garde},r}
\]
sur \(R\) répétitions. Cette quantité estime l'inflation de la métrique liée à la fuite.

## 9. Probabilité de contamination par doublons

Si une ligne existe en \(k\) exemplaires et que chaque copie est affectée indépendamment à train/validation/test avec probabilités \(r_{tr},r_{val},r_{te}\), la probabilité d'avoir au moins une copie en train et une en test est :
\[
P_k=1-(1-r_{tr})^k-(1-r_{te})^k+r_{val}^k
\]

Pour un split 70/15/15, E1 rapporte :
- \(P_2\approx0.210\) ;
- \(P_3\approx0.362\) ;
- \(P_5\approx0.554\).

Pour une paire de copies, probabilité d'être dans deux ensembles différents :
\[
1-\sum_s r_s^2
\]
soit 0.465 pour 70/15/15.

Conséquence : dédupliquer ou grouper les lignes par empreinte avant split lorsque les copies représentent la même observation.

## 10. Règle d'or du pipeline

`split → fit preprocessing on train fold → transform train/validation/test → train model → evaluate`

La validation et le test ne doivent jamais influencer les paramètres appris. Utiliser `Pipeline`/`ColumnTransformer` ou une architecture équivalente qui garantit cet ordre.
