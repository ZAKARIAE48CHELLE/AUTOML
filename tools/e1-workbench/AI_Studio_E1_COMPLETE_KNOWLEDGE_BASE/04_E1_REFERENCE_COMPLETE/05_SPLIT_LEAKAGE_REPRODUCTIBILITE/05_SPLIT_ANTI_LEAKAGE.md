# Split, anti-leakage, reproductibilité et contrôle des expériences

## 1. Choix du split

| Structure des observations | Split |
|---|---|
| IID, classes équilibrées/rares | aléatoire stratifié pour classification |
| plusieurs lignes par client/patient/source | group split, aucun groupe partagé |
| prédiction du futur | split chronologique |
| données très petites | CV adaptée, éventuellement nested CV |
| séries avec horizon | rolling/expanding time split, pas shuffle aléatoire |

## 2. Ratios

Les ratios 70/15/15 sont une convention de départ possible, pas une règle obligatoire. Vérifier que chaque classe dispose d'assez d'exemples pour le nombre de plis. E1 propose une allocation par plus grands restes pour conserver les totaux exacts par classe.

## 3. Doublons

Dédupliquer ou regrouper par empreinte avant split. Contrôler doublons exacts et, selon modalité, quasi-doublons. Une empreinte de ligne doit être canonique et versionnée ; la représentation mémoire d'un DataFrame n'est pas un hachage stable.

## 4. Fuites

- target leakage : variables révélant la cible ou postérieures à la prédiction ;
- train/test contamination : fit du prétraitement sur tout le dataset ;
- duplicates leakage : copies réparties entre train et test ;
- group leakage : même entité dans plusieurs partitions ;
- temporal leakage : informations futures dans train ;
- tuning leakage : réutilisation du test final pour choisir modèle/seuil.

## 5. Validation croisée et tuning

CV simple pour sélectionner les hyperparamètres, test final isolé pour estimation finale. Nested CV possible lorsque nécessaire :
\[
N_{ent}=K_{ext}(K_{int}|G|+1)
\]
Le budget d'optimisation doit être borné et consigné. Le test final ne sert pas à choisir.

## 6. Reproductibilité

Enregistrer : dataset version/checksum, split spec, seed, ordre des lignes, versions bibliothèques, hyperparamètres, étapes preprocessing, code commit, matériel, métriques et artefacts.

Empreinte pipeline :
\[
h_{pipeline}=SHA256(JSON_{canon}(étapes,paramètres,seed,versions))
\]
Résultats reproductibles à une tolérance numérique documentée ; ne pas promettre identité binaire si le framework/matériel ne la garantit pas.

## 7. Audit obligatoire avant publication de score

- split sans intersection de groupes et doublons ;
- prétraitement fit train seulement ;
- test final isolé ;
- baseline ;
- métriques pertinentes ;
- seeds/versions ;
- écarts entre plis ;
- logs et erreurs conservés.
