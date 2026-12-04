# 08 — Type de tâche, sélection des modèles et évaluation

## 1. Détection du type de tâche

Règle de conception E1 `[H]` :
- cible texte ou booléenne → classification ;
- cible flottante non entière → régression ;
- cible entière : classification si nombre de valeurs uniques \(N_{\mathrm{unique}}\leq20\), régression sinon.

Cette règle est une heuristique de projet, pas une norme. Elle doit être comparée à `sklearn.utils.multiclass.type_of_target` et soumise à confirmation de l'utilisateur. Le sens métier de la cible prévaut sur son type technique.

Exemples :
- `churn = oui/non` : classification binaire ;
- `prix = 1250.5` : régression ;
- `note = 1,2,3,4,5` : probablement classification ordinale ou régression selon l'objectif métier ; ne pas trancher uniquement sur le nombre de modalités.

## 2. Catalogue de modèles

Le cahier des charges exige un catalogue structuré par tâche avec :
- compatibilité données/tâche ;
- format d'entrée ;
- prétraitement requis ;
- hyperparamètres typés, bornes et valeurs par défaut ;
- coût estimé et limites ;
- dépendances et version ;
- capacités CPU/GPU ;
- métriques adaptées ;
- référence documentaire.

Technologies candidates citées dans le cahier des charges : scikit-learn, XGBoost, LightGBM, PyTorch, AutoGluon optionnel. Ce sont des pistes, pas une confirmation d'implémentation.

## 3. Recommandation de modèles

Le LLM doit demander ou utiliser :
- type de tâche ;
- nombre de lignes et variables ;
- types des variables ;
- taille mémoire ;
- cardinalité ;
- déséquilibre ;
- contraintes d'interprétabilité ;
- latence/coût ;
- matériel disponible.

Toujours proposer une baseline simple et expliquer le compromis. Ne pas présenter un modèle comme « meilleur » sans évaluation sur un protocole commun.

## 4. Entraînement et optimisation

Le cahier des charges prévoit :
- entraînement asynchrone ;
- progression, logs, état et interruption ;
- gestion des erreurs ;
- tuning sous budget explicite ;
- workers isolés ;
- quotas CPU/RAM/GPU et durée.

Le LLM propose la configuration et les budgets ; le worker exécute. L'utilisateur doit approuver les entraînements coûteux.

## 5. Évaluation classification

Choisir les métriques selon l'objectif et le coût des erreurs :
- accuracy : proportion de prédictions correctes, potentiellement trompeuse en cas de fort déséquilibre ;
- precision : proportion de prédictions positives qui sont correctes ;
- recall : proportion des positifs réels détectés ;
- F1 : moyenne harmonique precision/recall ;
- macro-F1 : moyenne non pondérée du F1 par classe ;
- balanced accuracy : moyenne des rappels par classe ;
- ROC-AUC : capacité de classement sur les seuils ;
- PR-AUC/AUC-PR : particulièrement informative lorsque la classe positive est rare.

E1 recommande macro-F1, balanced accuracy et AUC-PR en présence de déséquilibre.

## 6. Évaluation régression

Le catalogue d'évaluation doit choisir les métriques selon l'échelle et la sensibilité aux erreurs :
- MAE ;
- MSE ;
- RMSE ;
- \(R^2\).

Le rapport E1 ne fixe pas de formule ou de seuil détaillé pour ces métriques dans le document fourni. Les implémentations doivent utiliser une bibliothèque de référence et documenter la convention.

## 7. Comparaison des runs

Pour comparer des modèles :
- même dataset/version ;
- même split ou mêmes plis ;
- même cible ;
- même métrique principale et métriques complémentaires ;
- même protocole de prétraitement sans fuite ;
- seeds et versions enregistrés ;
- temps et ressources consignés.

Conserver une baseline. Une amélioration de métrique doit être accompagnée d'une estimation de variabilité lorsque possible.

## 8. Surapprentissage et diagnostic

Le LLM peut expliquer :
- écart train/validation ;
- stabilité entre plis ;
- complexité du modèle ;
- fuite potentielle ;
- déséquilibre ;
- données insuffisantes ;
- mauvais choix de métrique ;
- mauvais prétraitement.

Il doit proposer des expériences testables et isoler les changements (une hypothèse par expérience lorsque possible).

## 9. Deep Learning

Le cahier des charges inclut une extension DL avec PyTorch et prise en charge progressive des données image, texte et séries temporelles. Le périmètre exact et les modalités DL du premier livrable restent à valider. Ne pas inventer un catalogue DL complet ni supposer une disponibilité GPU non confirmée.

## 10. Règle de communication

Toujours distinguer score d'entraînement, score de validation et score de test final. Ne jamais annoncer un score comme garantie de performance en production.
