# E1-04 — Split, anti-leakage et validation

**Source :** rapport E1, sections 3.7–3.8, 10.7–10.9 et cahier des charges, section 7.

## Stratégies
- Aléatoire : observations indépendantes.
- Stratifiée : conserver les proportions des classes.
- Groupée : aucune entité/groupe ne traverse les partitions.
- Chronologique : les données futures ne sont pas accessibles au train.

## Allocation stratifiée par plus grands restes
Pour chaque classe k et ratio \(r_s\) :
1. calculer \(a_k=r_sn_k\) ;
2. affecter \(\lfloor a_k\rfloor\) ;
3. distribuer les unités restantes aux plus grandes parties fractionnaires ;
4. calculer test comme le reste après train et validation.

L'effectif train/validation s'écarte de la cible d'au plus 1 par classe dans la construction E1 ; test d'au plus 2. Vérifier la faisabilité des effectifs rares.

## Fuite par doublons
Pour k copies et ratios train/validation/test :
\[
P_k=1-(1-r_{tr})^k-(1-r_{te})^k+r_{val}^k
\]
E1 donne pour 70/15/15 : environ 0.210, 0.362, 0.554 pour k=2,3,5. Dédupliquer ou grouper par empreinte avant le split.

## Tests automatiques
- Aucun hash de ligne commun entre train et test.
- Aucun identifiant de groupe partagé.
- Respect de l'ordre temporel.
- Aucune transformation apprise avant le split.
- Audit des variables suspectes (corrélation, AUC mono-variable, information mutuelle).

E1 propose AUC/accuracy >0.95 comme déclencheur d'audit `[H]`, pas comme preuve de fuite.

## Validation imbriquée
\[
N_{\mathrm{ent}}=K_{\mathrm{ext}}(K_{\mathrm{int}}|G|+1)
\]
Le +1 correspond au réentraînement du meilleur modèle dans chaque pli externe selon la convention E1. Une recherche à budget fixe B remplace |G| par B. Le test final isolé du cahier des charges peut suffire ; la validation imbriquée reste une option, notamment sans test final dédié.

## Ordre imposé
`split → fit(train fold) → transform(validation/test) → train → evaluate`.
