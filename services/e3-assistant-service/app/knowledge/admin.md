# Catalogue d'administration (admin-service)

Déclarations partagées par E1–E4, lues par tous via `GET /admin/catalog` :
- tests (E1) : tests statistiques déclarés (nom + formule LaTeX). E1 les exécute via `POST /dataset-versions/{id}/stat-tests/{test_id}` quand le test est reconnu : anova, kruskal, ttest (Welch), mannwhitney, chi2, pearson, spearman, shapiro, ks. Un test déclaré sans implémentation renvoie STAT_NOT_IMPLEMENTED.
- models (E2) : modèles personnalisés (id, libellé, tâches, hyperparamètres, dépendances pip). Ils apparaissent dans le catalogue et peuvent être placés dans un workflow, mais E2 ne sait pas encore les entraîner : seuls les modèles codés dans trainer.py le sont. Les dépendances ne sont pas installées automatiquement : un administrateur doit les ajouter à l'image E2.
- metrics (E2) : métriques personnalisées (direction maximize/minimize), ajoutées aux listes de métriques des pipelines.
- components (E4) : nœuds `custom.<id>` avec ports, paramètres et code Python `run(inputs, params)` qui renvoie {port_de_sortie: valeur}. Le code s'exécute dans le bac à sable isolé (sandbox-runner : numpy et pandas, sans réseau, temps limité). `POST /admin/components/{id}/test` l'exécute une fois avec des entrées d'exemple. À l'exécution d'un workflow, E4 passe à run() `inputs = {port_d_entrée: [références]}` (chaînes : ids de dataset, split, run…) et sérialise les sorties en chaînes.
- llm-providers (E3) : fournisseurs LLM ; la clé API n'est jamais renvoyée par le catalogue.

L'assistant ne crée ou ne supprime une déclaration partagée que si l'utilisateur le demande explicitement ; un composant créé par l'assistant est testé dans le bac à sable et supprimé si le test échoue.
