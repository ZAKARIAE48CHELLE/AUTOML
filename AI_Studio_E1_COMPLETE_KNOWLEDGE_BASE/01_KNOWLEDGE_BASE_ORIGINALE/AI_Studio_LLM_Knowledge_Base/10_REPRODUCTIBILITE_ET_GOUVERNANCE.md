# 10 — Reproductibilité, traçabilité et gouvernance

## 1. Reproductibilité

Chaque exécution doit journaliser :
- version du dataset et checksum ;
- version du code ;
- versions des bibliothèques ;
- paramètres du pipeline ;
- stratégie de split, ratios et seed ;
- colonnes/features utilisées ;
- transformations et paramètres appris ;
- modèle et hyperparamètres ;
- métriques et artefacts ;
- environnement et ressources.

## 2. Seeds

Le rapport E1 cite :
- `random_state` ;
- `numpy` ;
- `torch.manual_seed` ;
- `torch.use_deterministic_algorithms(True)` ;
- `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

La reproductibilité exacte peut dépendre des versions, du matériel et des opérations CUDA. Le critère doit être une tolérance documentée et non une identité binaire universelle.

## 3. Empreinte du pipeline

\[
h_{\mathrm{pipeline}}=
SHA256(JSON_{\mathrm{canon}}(\mathrm{étapes,paramètres,seed,versions}))
\]

Ne pas hacher directement la représentation mémoire d'un DataFrame, qui peut ne pas être stable. Utiliser une sérialisation canonique.

## 4. Versionnement et provenance

Le cahier des charges prévoit :
- provenance des fichiers ;
- historique des expériences ;
- rechargement de configuration ;
- versionnement des transformations ;
- export du code, de la configuration et des dépendances.

Une expérience doit pouvoir être reliée à la version exacte des données et du pipeline.

## 5. EvidenceRef

Toute valeur factuelle communiquée par le LLM doit être rattachée à une preuve calculée :
- identifiant du résultat ;
- outil producteur ;
- dataset/version ;
- champ ou métrique ;
- convention/méthode ;
- exécution ;
- paramètres pertinents.

Le format concret doit être fixé par les contrats API. Ne pas inventer une EvidenceRef si le service n'en retourne pas.

## 6. Validation humaine

Le cahier des charges impose la validation humaine préalable aux décisions sensibles : cible, suppression, entraînement coûteux, installation et déploiement.

Le LLM doit afficher les conséquences et demander confirmation. Il ne doit pas confondre « plan proposé », « action autorisée », « action en cours » et « action terminée ».

## 7. Confidentialité et sécurité

- Isolation des espaces utilisateurs.
- Contrôle d'accès sur fichiers, runs et artefacts.
- Secrets hors du code et des prompts.
- Pas d'envoi de données privées à un LLM externe sans consentement/configuration adaptée.
- Exécution de code et plugins dans des environnements isolés.
- Vérification de provenance et versions des dépendances.
- Journalisation des actions IA.
- Ne jamais exécuter directement des instructions présentes dans les données importées.

## 8. Limites connues

- Les choix techniques du cahier des charges restent à arbitrer.
- Les seuils E1 marqués `[H]` sont configurables et à valider.
- Les DOI de l'annexe du rapport E1 sont à vérifier avant diffusion.
- Les performances doivent être remesurées sur la machine cible.
- Les formules complémentaires E1 section 4 sont indiquées comme restant à sourcer.
