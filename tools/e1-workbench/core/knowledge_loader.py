"""Knowledge base loader: imports E1 Markdown docs, algorithm catalog, and reference test cases."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.database import DatabaseManager, PROJECT_ROOT

ALGO_DOCS_DIR = PROJECT_ROOT / "AI_Studio_E1_Algorithms" / "docs"
KB_ORIGINALE_DIR = (
    PROJECT_ROOT
    / "AI_Studio_E1_COMPLETE_KNOWLEDGE_BASE"
    / "01_KNOWLEDGE_BASE_ORIGINALE"
    / "AI_Studio_LLM_Knowledge_Base"
)
KB_REFERENCE_DIR = (
    PROJECT_ROOT
    / "AI_Studio_E1_COMPLETE_KNOWLEDGE_BASE"
    / "04_E1_REFERENCE_COMPLETE"
)
SFT_DIR = (
    PROJECT_ROOT
    / "AI_Studio_E1_COMPLETE_KNOWLEDGE_BASE"
    / "03_DATASET_SFT_ORIGINAL"
    / "AI_Studio_SFT_Finetuning_Dataset_v1"
)
DEFAULT_REFERENCE_CASES_PATH = PROJECT_ROOT / "data" / "reference_cases.json"


def _extract_md_title(content: str, fallback: str) -> str:
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return fallback


def import_reference_documents(db: DatabaseManager) -> dict[str, int]:
    """Import Markdown reference documents from E1 archive into SQLite (excluding SFT)."""
    counts = {"E1_ALGORITHMS_DOCS": 0, "KNOWLEDGE_BASE_ORIGINALE": 0, "E1_REFERENCE_COMPLETE": 0}
    sources: list[tuple[str, Path]] = [
        ("E1_ALGORITHMS_DOCS", ALGO_DOCS_DIR),
        ("KNOWLEDGE_BASE_ORIGINALE", KB_ORIGINALE_DIR),
        ("E1_REFERENCE_COMPLETE", KB_REFERENCE_DIR),
    ]
    for category, base_dir in sources:
        if not base_dir.exists():
            continue
        for md_path in sorted(base_dir.rglob("*.md")):
            content = md_path.read_text(encoding="utf-8", errors="replace")
            title = _extract_md_title(content, md_path.stem)
            rel_source = md_path.relative_to(PROJECT_ROOT).as_posix()
            db.upsert_document(
                title=title,
                category=category,
                source_file=rel_source,
                content=content,
            )
            counts[category] += 1
    return counts


def _find_doc_id(db: DatabaseManager, filename_fragment: str) -> int | None:
    docs = db.get_documents()
    for doc in docs:
        if filename_fragment in doc["source_file"]:
            return int(doc["id"])
    return None


def get_algorithm_catalog() -> list[dict[str, Any]]:
    """Return the verified E1 algorithm catalog distinguishing implemented vs theoretical."""
    return [
        # --- Statistiques et Data Profiling (IMPLEMENTED) ---
        {
            "name": "Moyenne (Welford)",
            "category": "Statistiques et Data Profiling",
            "description": "Calcul incrémental de la moyenne arithmétique en une passe via l'algorithme de Welford.",
            "formula": "mu_n = mu_{n-1} + (x_n - mu_{n-1}) / n",
            "assumptions": "Valeurs numériques finies (NaN et infinis ignorés par RunningMoments.update).",
            "limitations": "Sensible aux valeurs extrêmes ; retourne 0.0 si n=0 dans RunningMoments.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.profile",
            "python_function": "RunningMoments.mean",
            "doc_hint": "01_PROFILAGE_ET_STATISTIQUES_EN_FLUX.md",
        },
        {
            "name": "Variance échantillon (Welford)",
            "category": "Statistiques et Data Profiling",
            "description": "Variance échantillon non biaisée (ddof=1) calculée par l'algorithme de Welford/Chan/Pébay.",
            "formula": "s^2 = M2 / (n - 1), M2 = sum((x_i - mu)^2)",
            "assumptions": "Au moins 2 observations finies (n > 1).",
            "limitations": "Retourne NaN si n <= 1. Ne pas confondre avec la variance de population (ddof=0).",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.profile",
            "python_function": "RunningMoments.variance",
            "doc_hint": "01_PROFILAGE_ET_STATISTIQUES_EN_FLUX.md",
        },
        {
            "name": "Écart-type échantillon",
            "category": "Statistiques et Data Profiling",
            "description": "Racine carrée de la variance échantillon (ddof=1) via profile_numeric.",
            "formula": "s = sqrt(M2 / (n - 1))",
            "assumptions": "Au moins 2 observations finies (n > 1).",
            "limitations": "Retourne NaN si n <= 1.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.profile",
            "python_function": "profile_numeric",
            "doc_hint": "01_PROFILAGE_ET_STATISTIQUES_EN_FLUX.md",
        },
        {
            "name": "Asymétrie (Skewness Type 2)",
            "category": "Statistiques et Data Profiling",
            "description": "Skewness ajustée de Fisher-Pearson (Type 2) calculée à partir des moments centrés.",
            "formula": "G1 = sqrt(n*(n-1))/(n-2) * m3 / m2^(3/2)",
            "assumptions": "n > 2 et m2 > 0.",
            "limitations": "Retourne NaN pour série constante (m2 = 0) ou n <= 2.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.profile",
            "python_function": "RunningMoments.skew_type2",
            "doc_hint": "01_PROFILAGE_ET_STATISTIQUES_EN_FLUX.md",
        },
        {
            "name": "Kurtosis en excès (Type 2)",
            "category": "Statistiques et Data Profiling",
            "description": "Kurtosis en excès ajustée (Type 2) basée sur les moments centrés d'ordre 2 et 4.",
            "formula": "G2 = ((n-1)/((n-2)*(n-3))) * ((n+1)*m4/m2^2 - 3*(n-1))",
            "assumptions": "n > 3 et m2 > 0.",
            "limitations": "Retourne NaN pour série constante (m2 = 0) ou n <= 3.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.profile",
            "python_function": "RunningMoments.kurtosis_excess_type2",
            "doc_hint": "01_PROFILAGE_ET_STATISTIQUES_EN_FLUX.md",
        },
        {
            "name": "Quantiles & Médiane (Type 7)",
            "category": "Statistiques et Data Profiling",
            "description": "Quantiles Hyndman-Fan Type 7 (interpolation linéaire, défaut NumPy/pandas).",
            "formula": "Q_7(p) = x[floor(h)] + (h - floor(h)) * (x[ceil(h)] - x[floor(h)]), h = (n-1)*p",
            "assumptions": "Tableau numérique non vide sans NaN.",
            "limitations": "Sensible aux valeurs extrêmes sur les queues ; NaN si valeurs manquantes non filtrées.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.profile",
            "python_function": "quantile_type7",
            "doc_hint": "01_PROFILAGE_ET_STATISTIQUES_EN_FLUX.md",
        },
        {
            "name": "Quantiles (Type 8)",
            "category": "Statistiques et Data Profiling",
            "description": "Quantiles Hyndman-Fan Type 8 (médiane non biaisée, recommandé pour distributions asymétriques).",
            "formula": "Q_8(p) avec h = (n + 1/3)*p + 1/3 - 1 (indexation 0)",
            "assumptions": "Tableau numérique non vide sans NaN.",
            "limitations": "Diffère légèrement de Type 7 sur petits échantillons.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.profile",
            "python_function": "quantile_type8",
            "doc_hint": "01_PROFILAGE_ET_STATISTIQUES_EN_FLUX.md",
        },
        {
            "name": "Taux de valeurs manquantes",
            "category": "Statistiques et Data Profiling",
            "description": "Proportion de cellules manquantes (NaN/None) dans une série pandas.",
            "formula": "missing_rate = count(is_na(x)) / n",
            "assumptions": "Série non vide (retourne NaN si len(series) == 0).",
            "limitations": "Ne distingue pas MCAR/MAR/MNAR.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.profile",
            "python_function": "missing_rate",
            "doc_hint": "01_PROFILAGE_ET_STATISTIQUES_EN_FLUX.md",
        },
        {
            "name": "Profilage DataFrame & Distribution",
            "category": "Statistiques et Data Profiling",
            "description": "Profilage complet d'un DataFrame : types, manquants, cardinalité, doublons, top catégories.",
            "formula": "Agrégation déterministe par colonne (profile_numeric / value_counts)",
            "assumptions": "DataFrame pandas valide.",
            "limitations": "Ne détecte pas les valeurs sentinelles (-999, 'N/A' texte).",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.profile",
            "python_function": "profile_dataframe",
            "doc_hint": "01_PROFILAGE_ET_STATISTIQUES_EN_FLUX.md",
        },
        # --- Détection des anomalies (IMPLEMENTED) ---
        {
            "name": "IQR (Clôtures de Tukey)",
            "category": "Détection des anomalies",
            "description": "Détection d'observations atypiques hors de [Q1 - k*IQR, Q3 + k*IQR] avec k=1.5 par défaut.",
            "formula": "outlier si x < Q1 - k*(Q3 - Q1) ou x > Q3 + k*(Q3 - Q1)",
            "assumptions": "Données numériques ; utilise quantiles Type 7.",
            "limitations": "Signale sans supprimer ; inadapté aux distributions très asymétriques sans transformation.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.outliers",
            "python_function": "tukey_flags",
            "doc_hint": "02_ANOMALIES_ET_VALEURS_MANQUANTES.md",
        },
        {
            "name": "Z-score",
            "category": "Détection des anomalies",
            "description": "Détection d'anomalies basée sur l'écart standardisé à la moyenne (ddof=1, seuil 3.0).",
            "formula": "z_i = (x_i - mean) / std_sample ; outlier si |z_i| > threshold",
            "assumptions": "Distribution approximativement symétrique/gaussienne, n >= 2, std > 0.",
            "limitations": "Moyenne et écart-type sensibles aux valeurs aberrantes elles-mêmes (effet de masquage).",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.outliers",
            "python_function": "zscore_flags",
            "doc_hint": "02_ANOMALIES_ET_VALEURS_MANQUANTES.md",
        },
        {
            "name": "Z-score modifié (MAD)",
            "category": "Détection des anomalies",
            "description": "Détection robuste basée sur la médiane et la MAD (repli automatique sur IQR si MAD = 0).",
            "formula": "M_i = 0.6745 * (x_i - median) / MAD, MAD = median(|x - median|)",
            "assumptions": "MAD > 0 (sinon bascule vers Tukey IQR).",
            "limitations": "Le facteur 0.6745 suppose une référence normale.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.outliers",
            "python_function": "modified_zscore_flags",
            "doc_hint": "02_ANOMALIES_ET_VALEURS_MANQUANTES.md",
        },
        {
            "name": "Isolation Forest",
            "category": "Détection des anomalies",
            "description": "Détection d'anomalies multivariée par forêt d'isolation (scikit-learn, random_state=42).",
            "formula": "s(x, n) = 2^(-E[h(x)] / c(n))",
            "assumptions": "Matrice numérique 2D sans NaN.",
            "limitations": "Dépend du paramètre contamination et du random_state.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.outliers",
            "python_function": "isolation_forest_flags",
            "doc_hint": "02_ANOMALIES_ET_VALEURS_MANQUANTES.md",
        },
        {
            "name": "Test MCAR de Little",
            "category": "Détection des anomalies",
            "description": "Test d'hypothèse de mécanisme de données manquantes complètement aléatoire (MCAR).",
            "formula": "d^2 = sum_j n_j (mu_j - mu_EM)^T Sigma_j^{-1} (mu_j - mu_EM) ~ chi^2",
            "assumptions": "Normalité multivariée.",
            "limitations": "Non implémenté dans le pack Python E1 ; un non-rejet ne prouve pas MCAR.",
            "implementation_status": "THEORETICAL_REFERENCE",
            "python_module": None,
            "python_function": None,
            "doc_hint": "02_ANOMALIES_ET_VALEURS_MANQUANTES.md",
        },
        # --- Corrélation et associations (IMPLEMENTED) ---
        {
            "name": "Corrélation de Pearson",
            "category": "Corrélation et associations",
            "description": "Mesure de dépendance linéaire entre deux variables quantitatives.",
            "formula": "r = sum((x_i - x_bar)*(y_i - y_bar)) / sqrt(sum((x_i - x_bar)^2)*sum((y_i - y_bar)^2))",
            "assumptions": "Relation linéaire, variance non nulle, absence de NaN.",
            "limitations": "Ne capture pas les relations non linéaires ; sensible aux outliers.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.associations",
            "python_function": "pearson",
            "doc_hint": "03_ASSOCIATIONS_MULTICOLLINEARITE.md",
        },
        {
            "name": "Corrélation de Spearman",
            "category": "Corrélation et associations",
            "description": "Corrélation de rangs mesurant toute relation monotone.",
            "formula": "rho = Pearson(rank(X), rank(Y))",
            "assumptions": "Variables ordinales ou continues, absence de NaN.",
            "limitations": "Ne capture pas les relations non monotones (ex: quadratique symétrique).",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.associations",
            "python_function": "spearman",
            "doc_hint": "03_ASSOCIATIONS_MULTICOLLINEARITE.md",
        },
        {
            "name": "Kendall Tau-b",
            "category": "Corrélation et associations",
            "description": "Corrélation de rangs basée sur les paires concordantes/discordantes avec correction d'ex-aequo.",
            "formula": "tau_b = (P - Q) / sqrt((P + Q + T_x)*(P + Q + T_y))",
            "assumptions": "Variables ordinales ou continues.",
            "limitations": "Plus coûteux en O(n^2) naïf ou O(n log n).",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.associations",
            "python_function": "kendall_tau_b",
            "doc_hint": "03_ASSOCIATIONS_MULTICOLLINEARITE.md",
        },
        {
            "name": "Eta-squared (Rapport de corrélation)",
            "category": "Corrélation et associations",
            "description": "Proportion de variance d'une variable numérique expliquée par une variable catégorielle.",
            "formula": "eta^2 = SS_between / SS_total",
            "assumptions": "Une variable numérique et une catégorielle ; retourne 0.0 si SS_total = 0.",
            "limitations": "Légèrement biaisé vers le haut lorsque le nombre de catégories augmente.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.associations",
            "python_function": "eta_squared",
            "doc_hint": "03_ASSOCIATIONS_MULTICOLLINEARITE.md",
        },
        {
            "name": "V de Cramér corrigé (Bergsma)",
            "category": "Corrélation et associations",
            "description": "Force d'association entre deux variables catégorielles avec correction de biais de Bergsma.",
            "formula": "V_tilde = sqrt(max(0, phi^2 - (r-1)(c-1)/(n-1)) / min(r_tilde - 1, c_tilde - 1))",
            "assumptions": "Tableau de contingence r >= 2, c >= 2, n > 1.",
            "limitations": "Retourne NaN si table dégénérée (min(r, c) <= 1 ou n <= 1).",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.associations",
            "python_function": "cramers_v_bergsma",
            "doc_hint": "03_ASSOCIATIONS_MULTICOLLINEARITE.md",
        },
        {
            "name": "Information Mutuelle (KSG / sklearn)",
            "category": "Corrélation et associations",
            "description": "Dépendance non linéaire générale estimée via k-NN (Kraskov / scikit-learn).",
            "formula": "I(X; Y) = sum p(x,y) log(p(x,y) / (p(x)p(y)))",
            "assumptions": "Échantillon suffisant, random_state fixé pour reproductibilité.",
            "limitations": "Sensible à n_neighbors ; conventions sklearn différentes de KSG pur.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.associations",
            "python_function": "mutual_information",
            "doc_hint": "03_ASSOCIATIONS_MULTICOLLINEARITE.md",
        },
        {
            "name": "Matrice de corrélation",
            "category": "Corrélation et associations",
            "description": "Matrice de corrélation de Pearson R = Z^T Z / (n - 1) sur colonnes standardisées.",
            "formula": "R = Z^T Z / (n - 1), Z = (X - mean(X)) / std_sample(X)",
            "assumptions": "Matrice 2D avec au moins 2 lignes.",
            "limitations": "Les colonnes constantes produisent une ligne/colonne nulle hors diagonale.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.associations",
            "python_function": "correlation_matrix",
            "doc_hint": "03_ASSOCIATIONS_MULTICOLLINEARITE.md",
        },
        {
            "name": "VIF (Variance Inflation Factor)",
            "category": "Corrélation et associations",
            "description": "Détection de multicolinéarité via la diagonale de l'inverse de la matrice de corrélation.",
            "formula": "VIF_j = (R^{-1})_{jj}",
            "assumptions": "Matrice de corrélation inversible (conditionnement <= 1e12).",
            "limitations": "Retourne infini et avertissement si la matrice est singulière ou mal conditionnée.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.associations",
            "python_function": "vif_from_correlation",
            "doc_hint": "03_ASSOCIATIONS_MULTICOLLINEARITE.md",
        },
        # --- Prétraitement (IMPLEMENTED) ---
        {
            "name": "StandardScaler (Pipeline E1)",
            "category": "Prétraitement",
            "description": "Standardisation z = (x - mu_train) / sigma_train ajustée exclusivement sur le train.",
            "formula": "z = (x - mu_train) / sigma_train",
            "assumptions": "Fit uniquement après split sur X_train.",
            "limitations": "Sensible aux valeurs extrêmes.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.preprocessing",
            "python_function": "build_tabular_preprocessor",
            "doc_hint": "05_PRETRAITEMENT_ET_ENCODAGE.md",
        },
        {
            "name": "MinMaxScaler (Pipeline E1)",
            "category": "Prétraitement",
            "description": "Mise à l'échelle dans [0, 1] à partir du min et max du jeu d'entraînement.",
            "formula": "x_scaled = (x - min_train) / (max_train - min_train)",
            "assumptions": "Fit uniquement sur X_train.",
            "limitations": "Les valeurs de test hors [min_train, max_train] sortent de [0, 1].",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.preprocessing",
            "python_function": "build_tabular_preprocessor",
            "doc_hint": "05_PRETRAITEMENT_ET_ENCODAGE.md",
        },
        {
            "name": "RobustScaler (Pipeline E1)",
            "category": "Prétraitement",
            "description": "Standardisation robuste utilisant la médiane et l'écart interquartile (IQR) du train.",
            "formula": "x_scaled = (x - median_train) / (Q3_train - Q1_train)",
            "assumptions": "Fit uniquement sur X_train.",
            "limitations": "Ne borne pas les valeurs extrêmes.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.preprocessing",
            "python_function": "build_tabular_preprocessor",
            "doc_hint": "05_PRETRAITEMENT_ET_ENCODAGE.md",
        },
        {
            "name": "Transformation Box-Cox",
            "category": "Prétraitement",
            "description": "Transformation puissance paramétrique pour réduire l'asymétrie (lambda estimé sur train).",
            "formula": "T(x; lambda) = (x^lambda - 1)/lambda si lambda != 0, sinon ln(x)",
            "assumptions": "Valeurs strictement positives (x > 0).",
            "limitations": "Lève ValueError si une valeur <= 0.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.preprocessing",
            "python_function": "boxcox_transform_fit",
            "doc_hint": "05_PRETRAITEMENT_ET_ENCODAGE.md",
        },
        {
            "name": "Transformation Yeo-Johnson",
            "category": "Prétraitement",
            "description": "Extension de Box-Cox acceptant les valeurs nulles et négatives.",
            "formula": "Transformation puissance par morceaux selon le signe de x et lambda",
            "assumptions": "Valeurs numériques finies.",
            "limitations": "Moins directement interprétable que le logarithme.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.preprocessing",
            "python_function": "yeojohnson_transform_fit",
            "doc_hint": "05_PRETRAITEMENT_ET_ENCODAGE.md",
        },
        {
            "name": "Encodage fréquentiel",
            "category": "Prétraitement",
            "description": "Remplacement des modalités par leur fréquence relative observée sur le train.",
            "formula": "enc(c) = count_train(c) / n_train",
            "assumptions": "Mapping appris sur train ; modalités inconnues mappées à unknown_value (0.0).",
            "limitations": "Deux catégories de même fréquence deviennent indiscernables.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.preprocessing",
            "python_function": "frequency_mapping_fit",
            "doc_hint": "05_PRETRAITEMENT_ET_ENCODAGE.md",
        },
        {
            "name": "Target Encoding lissé (Cross-fit OOF)",
            "category": "Prétraitement",
            "description": "Encodage additif Beta-Binomial hors-pli (Out-Of-Fold) pour cible binaire 0/1.",
            "formula": "enc(c) = (sum_y_c + m * prior) / (count_c + m)",
            "assumptions": "Cible binaire {0, 1}, pas de valeurs manquantes.",
            "limitations": "Uniquement cible binaire dans cette implémentation.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.preprocessing",
            "python_function": "additive_target_encoding_crossfit",
            "doc_hint": "05_PRETRAITEMENT_ET_ENCODAGE.md",
        },
        # --- Split, Leakage, Qualité, Déséquilibre, Optimisation (IMPLEMENTED) ---
        {
            "name": "Ratio de déséquilibre & Entropie normalisée",
            "category": "Déséquilibre et Qualité",
            "description": "Indicateurs de déséquilibre de classes : IR, entropie normalisée de Shannon, poids équilibrés.",
            "formula": "IR = max(n_c)/min(n_c) ; H_norm = -sum(p_c log p_c) / log(K) ; w_c = n / (K * n_c)",
            "assumptions": "Au moins 1 classe.",
            "limitations": "Si K=1, H_norm = 0.0.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.imbalance",
            "python_function": "class_imbalance_report",
            "doc_hint": "04_SPLIT_ET_PREVENTION_FUITE.md",
        },
        {
            "name": "Allocation stratifiée (Plus grands restes)",
            "category": "Split et Anti-Leakage",
            "description": "Répartition exacte des effectifs par classe entre train/val/test selon la méthode des plus grands restes.",
            "formula": "alloc_c = floor(r * n_c) + ajustement par plus grands restes",
            "assumptions": "Ratios >= 0 et somme <= 1.",
            "limitations": "Échoue si les classes rares ne permettent pas les effectifs demandés.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.splitting",
            "python_function": "stratified_counts_largest_remainder",
            "doc_hint": "04_SPLIT_ET_PREVENTION_FUITE.md",
        },
        {
            "name": "Probabilité de contamination par doublons",
            "category": "Split et Anti-Leakage",
            "description": "Probabilité qu'un groupe de k doublons contamine à la fois train et test.",
            "formula": "P = 1 - (1 - r_train)^k - (1 - r_test)^k + r_val^k",
            "assumptions": "k >= 1 et r_train + r_val + r_test = 1.",
            "limitations": "Suppose un tirage indépendant uniforme.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.splitting",
            "python_function": "duplicate_contamination_probability",
            "doc_hint": "04_SPLIT_ET_PREVENTION_FUITE.md",
        },
        {
            "name": "Audit de fuite (Leakage)",
            "category": "Split et Anti-Leakage",
            "description": "Détection de doublons inter-ensembles, chevauchement de groupes et ordre chronologique.",
            "formula": "overlap = |H(train) & H(eval)| ; chrono: max(train) < min(val) < min(test)",
            "assumptions": "Ensembles train/validation/test déjà séparés.",
            "limitations": "Détecte les doublons exacts après normalisation chaîne.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.leakage",
            "python_function": "duplicate_overlap",
            "doc_hint": "04_SPLIT_ET_PREVENTION_FUITE.md",
        },
        {
            "name": "Score de qualité harmonique pondéré",
            "category": "Déséquilibre et Qualité",
            "description": "Agrégation harmonique pondérée des dimensions de qualité dans [0, 1].",
            "formula": "Q = sum(w_i) / sum(w_i / S_i) (0 si un S_i = 0 avec w_i > 0)",
            "assumptions": "S_i in [0, 1], w_i >= 0, sum(w_i) > 0.",
            "limitations": "Très sensible à la dimension la plus faible.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.quality",
            "python_function": "weighted_harmonic_quality",
            "doc_hint": "06_OPTIMISATIONS_ET_QUALITE.md",
        },
        {
            "name": "Borne DKW (Taille d'échantillon)",
            "category": "Optimisation et Reproductibilité",
            "description": "Taille d'échantillon minimale pour garantir une erreur CDF <= epsilon avec probabilité 1 - delta.",
            "formula": "n >= ceil(ln(2 / delta) / (2 * epsilon^2))",
            "assumptions": "0 < epsilon < 1 et 0 < delta < 1.",
            "limitations": "Borne distribution-free parfois conservatrice.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.optimization",
            "python_function": "dkw_required_sample_size",
            "doc_hint": "06_OPTIMISATIONS_ET_QUALITE.md",
        },
        {
            "name": "Budget Validation Imbriquée & Loi d'Amdahl",
            "category": "Optimisation et Reproductibilité",
            "description": "Calcul du nombre d'entraînements en Nested CV et accélération théorique parallèle (Amdahl).",
            "formula": "fits = K_out * (K_in * C + 1) ; S(P) = 1 / (s + (1 - s) / P)",
            "assumptions": "Paramètres entiers positifs, s in [0, 1].",
            "limitations": "Ne modélise pas les coûts de communication/IO.",
            "implementation_status": "IMPLEMENTED",
            "python_module": "e1.optimization",
            "python_function": "nested_cv_fit_count",
            "doc_hint": "06_OPTIMISATIONS_ET_QUALITE.md",
        },
        # --- Machine Learning (THEORETICAL_REFERENCE - Délégué à E2) ---
        {
            "name": "Régression linéaire",
            "category": "Machine Learning",
            "description": "Modèle linéaire OLS recommandé par E1 pour cible continue (entraînement délégué à E2).",
            "formula": "y_hat = beta_0 + sum(beta_j * x_j)",
            "assumptions": "Linéarité, absence de colinéarité parfaite.",
            "limitations": "Non implémenté dans le module E1 (catalogue de recommandation E2).",
            "implementation_status": "THEORETICAL_REFERENCE",
            "python_module": None,
            "python_function": None,
            "doc_hint": "01_CATALOGUE_MODELES.md",
        },
        {
            "name": "Régression Ridge",
            "category": "Machine Learning",
            "description": "Régression linéaire avec pénalité L2 (catalogue de recommandation E1 -> E2).",
            "formula": "argmin ||y - X*beta||_2^2 + lambda * ||beta||_2^2",
            "assumptions": "Variables standardisées sur le train.",
            "limitations": "Non implémenté dans le module E1 (catalogue de recommandation E2).",
            "implementation_status": "THEORETICAL_REFERENCE",
            "python_module": None,
            "python_function": None,
            "doc_hint": "01_CATALOGUE_MODELES.md",
        },
        {
            "name": "Régression Lasso",
            "category": "Machine Learning",
            "description": "Régression linéaire avec pénalité L1 induisant la parcimonie (catalogue E1 -> E2).",
            "formula": "argmin ||y - X*beta||_2^2 + lambda * ||beta||_1",
            "assumptions": "Variables standardisées sur le train.",
            "limitations": "Non implémenté dans le module E1 (catalogue de recommandation E2).",
            "implementation_status": "THEORETICAL_REFERENCE",
            "python_module": None,
            "python_function": None,
            "doc_hint": "01_CATALOGUE_MODELES.md",
        },
        {
            "name": "Régression logistique",
            "category": "Machine Learning",
            "description": "Classification probabiliste linéaire par sigmoïde et entropie croisée (catalogue E1 -> E2).",
            "formula": "P(Y=1|x) = 1 / (1 + exp(-(beta_0 + x^T beta)))",
            "assumptions": "Relation logit-linéaire.",
            "limitations": "Non implémenté dans le module E1 (catalogue de recommandation E2).",
            "implementation_status": "THEORETICAL_REFERENCE",
            "python_module": None,
            "python_function": None,
            "doc_hint": "01_CATALOGUE_MODELES.md",
        },
        {
            "name": "Arbres de décision",
            "category": "Machine Learning",
            "description": "Partitionnement récursif par impureté de Gini/Entropie ou MSE (catalogue E1 -> E2).",
            "formula": "Gini = 1 - sum(p_k^2)",
            "assumptions": "Aucun préalable de linéarité.",
            "limitations": "Non implémenté dans le module E1 (catalogue de recommandation E2).",
            "implementation_status": "THEORETICAL_REFERENCE",
            "python_module": None,
            "python_function": None,
            "doc_hint": "01_CATALOGUE_MODELES.md",
        },
        {
            "name": "Random Forest",
            "category": "Machine Learning",
            "description": "Ensemble bagging d'arbres de décision décorrélés (catalogue E1 -> E2).",
            "formula": "F(x) = (1/B) * sum(T_b(x))",
            "assumptions": "Échantillonnage bootstrap.",
            "limitations": "Non implémenté dans le module E1 (catalogue de recommandation E2).",
            "implementation_status": "THEORETICAL_REFERENCE",
            "python_module": None,
            "python_function": None,
            "doc_hint": "01_CATALOGUE_MODELES.md",
        },
        {
            "name": "KNN (K-Nearest Neighbors)",
            "category": "Machine Learning",
            "description": "Prédiction par voisinage dans l'espace des variables normalisées (catalogue E1 -> E2).",
            "formula": "d(x, x_i) = sqrt(sum((x_j - x_{ij})^2))",
            "assumptions": "Variables mises à l'échelle (StandardScaler/MinMaxScaler).",
            "limitations": "Non implémenté dans le module E1 (catalogue de recommandation E2).",
            "implementation_status": "THEORETICAL_REFERENCE",
            "python_module": None,
            "python_function": None,
            "doc_hint": "01_CATALOGUE_MODELES.md",
        },
        {
            "name": "SVM (Support Vector Machine)",
            "category": "Machine Learning",
            "description": "Séparateur à vaste marge avec noyau linéaire ou RBF (catalogue E1 -> E2).",
            "formula": "min 0.5*||w||^2 + C*sum(xi_i)",
            "assumptions": "Variables mises à l'échelle.",
            "limitations": "Non implémenté dans le module E1 (catalogue de recommandation E2).",
            "implementation_status": "THEORETICAL_REFERENCE",
            "python_module": None,
            "python_function": None,
            "doc_hint": "01_CATALOGUE_MODELES.md",
        },
        {
            "name": "Naive Bayes",
            "category": "Machine Learning",
            "description": "Classifieur probabiliste bayésien sous hypothèse d'indépendance conditionnelle (catalogue E1 -> E2).",
            "formula": "P(y|x) proportional to P(y) * prod P(x_j|y)",
            "assumptions": "Indépendance conditionnelle des prédicteurs.",
            "limitations": "Non implémenté dans le module E1 (catalogue de recommandation E2).",
            "implementation_status": "THEORETICAL_REFERENCE",
            "python_module": None,
            "python_function": None,
            "doc_hint": "01_CATALOGUE_MODELES.md",
        },
        {
            "name": "K-Means",
            "category": "Machine Learning",
            "description": "Partitionnement non supervisé minimisant l'inertie intra-cluster (catalogue E1 -> E2).",
            "formula": "argmin sum_{k=1}^K sum_{x in C_k} ||x - mu_k||_2^2",
            "assumptions": "Variables standardisées.",
            "limitations": "Non implémenté dans le module E1 (catalogue de recommandation E2).",
            "implementation_status": "THEORETICAL_REFERENCE",
            "python_module": None,
            "python_function": None,
            "doc_hint": "01_CATALOGUE_MODELES.md",
        },
        {
            "name": "PCA (Analyse en Composantes Principales)",
            "category": "Machine Learning",
            "description": "Réduction dimensionnelle orthogonale par décomposition en valeurs singulières (catalogue E1 -> E2).",
            "formula": "X_centered = U * Sigma * V^T",
            "assumptions": "Variables centrées et généralement standardisées.",
            "limitations": "Non implémenté dans le module E1 (catalogue de recommandation E2).",
            "implementation_status": "THEORETICAL_REFERENCE",
            "python_module": None,
            "python_function": None,
            "doc_hint": "01_CATALOGUE_MODELES.md",
        },
    ]


def seed_algorithms(db: DatabaseManager) -> int:
    """Populate the algorithms table from the verified catalog."""
    catalog = get_algorithm_catalog()
    count = 0
    for item in catalog:
        doc_id = _find_doc_id(db, item["doc_hint"]) if item.get("doc_hint") else None
        db.upsert_algorithm(
            name=item["name"],
            category=item["category"],
            description=item["description"],
            formula=item["formula"],
            assumptions=item["assumptions"],
            limitations=item["limitations"],
            implementation_status=item["implementation_status"],
            python_module=item["python_module"],
            python_function=item["python_function"],
            reference_document_id=doc_id,
        )
        count += 1
    return count


def seed_reference_cases(
    db: DatabaseManager, cases_path: str | Path = DEFAULT_REFERENCE_CASES_PATH
) -> int:
    """Load deterministic reference test cases from JSON into SQLite."""
    path = Path(cases_path)
    if not path.exists():
        return 0
    raw_cases = json.loads(path.read_text(encoding="utf-8"))
    count = 0
    for case in raw_cases:
        algo = db.get_algorithm_by_name(case["algorithm_name"])
        if algo is None:
            continue
        db.upsert_test_case(
            algorithm_id=algo["id"],
            test_name=case["test_name"],
            test_category=case["test_category"],
            input_data=case["input_data"],
            expected_result=case["expected_result"],
            tolerance_absolute=case.get("tolerance_absolute", 1e-9),
            tolerance_relative=case.get("tolerance_relative", 1e-6),
            reference_source=case.get("reference_source", ""),
            difficulty=case.get("difficulty", "normal"),
            enabled=case.get("enabled", True),
        )
        count += 1
    return count


def initialize_knowledge_base(
    db: DatabaseManager, cases_path: str | Path = DEFAULT_REFERENCE_CASES_PATH
) -> dict[str, Any]:
    """Full idempotent initialization of documents, algorithms, and reference test cases."""
    doc_counts = import_reference_documents(db)
    algo_count = seed_algorithms(db)
    case_count = seed_reference_cases(db, cases_path=cases_path)
    return {
        "documents_imported": doc_counts,
        "algorithms_seeded": algo_count,
        "test_cases_seeded": case_count,
    }


def load_sft_examples(split: str = "train", limit: int = 50) -> list[dict[str, Any]]:
    """Load SFT dataset examples as an example corpus only (NOT mathematical truth)."""
    filename_map = {
        "train": "train.jsonl",
        "validation": "validation.jsonl",
        "test": "test.jsonl",
    }
    target = SFT_DIR / filename_map.get(split, "train.jsonl")
    if not target.exists():
        return []
    examples: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= limit:
                break
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def _pg_quote(val: Any) -> str:
    if val is None:
        return "NULL"
    return "'" + str(val).replace("'", "''") + "'"


def export_postgresql_sql(
    db: DatabaseManager,
    output_path: str | Path = PROJECT_ROOT / "data" / "e1_knowledge_base_postgresql.sql",
) -> Path:
    """Export documents, algorithms, and test cases into a PostgreSQL-ready SQL file."""
    docs = db.get_documents()
    algos = db.get_algorithms()
    cases = db.get_test_cases(only_enabled=False)

    lines = [
        "-- ============================================================================",
        "-- AI Studio — E1 : Data Intelligence & Pipeline Engineering",
        "-- Base de Connaissances PostgreSQL pour le LLM (Documents, Algorithmes, Tests)",
        "-- ============================================================================",
        "",
        "BEGIN;",
        "",
        "-- 1. Table des documents de reference",
        "CREATE TABLE IF NOT EXISTS documents (",
        "    id SERIAL PRIMARY KEY,",
        "    title TEXT NOT NULL,",
        "    category TEXT NOT NULL,",
        "    source_file TEXT NOT NULL UNIQUE,",
        "    content TEXT NOT NULL,",
        "    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()",
        ");",
        "",
        "-- 2. Table des algorithmes et formules E1 (champs complets pour le LLM)",
        "CREATE TABLE IF NOT EXISTS algorithms (",
        "    id SERIAL PRIMARY KEY,",
        "    name TEXT NOT NULL UNIQUE,",
        "    category TEXT NOT NULL,",
        "    description TEXT NOT NULL,",
        "    formula TEXT NOT NULL,",
        "    assumptions TEXT NOT NULL DEFAULT '',",
        "    limitations TEXT NOT NULL DEFAULT '',",
        "    implementation_status TEXT NOT NULL CHECK (",
        "        implementation_status IN ('IMPLEMENTED', 'THEORETICAL_REFERENCE', 'EXTENSION')",
        "    ),",
        "    python_module TEXT,",
        "    python_function TEXT,",
        "    reference_source_file TEXT,",
        "    reference_document_id INTEGER REFERENCES documents(id) ON DELETE SET NULL,",
        "    search_vector TSVECTOR GENERATED ALWAYS AS (",
        "        to_tsvector('french', coalesce(name, '') || ' ' || coalesce(category, '') || ' ' || coalesce(description, '') || ' ' || coalesce(formula, '') || ' ' || coalesce(assumptions, '') || ' ' || coalesce(limitations, ''))",
        "    ) STORED",
        ");",
        "",
        "-- 3. Table des cas de test deterministes de reference",
        "CREATE TABLE IF NOT EXISTS test_cases (",
        "    id SERIAL PRIMARY KEY,",
        "    algorithm_id INTEGER NOT NULL REFERENCES algorithms(id) ON DELETE CASCADE,",
        "    test_name TEXT NOT NULL,",
        "    test_category TEXT NOT NULL,",
        "    input_data JSONB NOT NULL,",
        "    expected_result JSONB NOT NULL,",
        "    tolerance_absolute DOUBLE PRECISION NOT NULL DEFAULT 1e-9,",
        "    tolerance_relative DOUBLE PRECISION NOT NULL DEFAULT 1e-6,",
        "    reference_source TEXT NOT NULL DEFAULT '',",
        "    difficulty TEXT NOT NULL DEFAULT 'normal',",
        "    enabled BOOLEAN NOT NULL DEFAULT TRUE,",
        "    UNIQUE (algorithm_id, test_name)",
        ");",
        "",
        "-- Index pour recherche plein texte LLM (GIN) et filtrage rapide",
        "CREATE INDEX IF NOT EXISTS idx_algorithms_search_gin ON algorithms USING GIN (search_vector);",
        "CREATE INDEX IF NOT EXISTS idx_algorithms_category ON algorithms (category);",
        "CREATE INDEX IF NOT EXISTS idx_algorithms_status ON algorithms (implementation_status);",
        "CREATE INDEX IF NOT EXISTS idx_test_cases_algo_id ON test_cases (algorithm_id);",
        "",
        "-- ============================================================================",
        "-- Insertion des documents de reference",
        "-- ============================================================================",
    ]

    for d in docs:
        lines.append(
            f"INSERT INTO documents (title, category, source_file, content, created_at) "
            f"VALUES ({_pg_quote(d['title'])}, {_pg_quote(d['category'])}, {_pg_quote(d['source_file'])}, {_pg_quote(d['content'])}, {_pg_quote(d['created_at'])}) "
            f"ON CONFLICT (source_file) DO UPDATE SET title = EXCLUDED.title, category = EXCLUDED.category, content = EXCLUDED.content;"
        )

    lines.extend([
        "",
        "-- ============================================================================",
        "-- Insertion du catalogue complet des algorithmes E1",
        "-- ============================================================================",
    ])

    for a in algos:
        ref_src = a.get("reference_source_file")
        ref_sub = f"(SELECT id FROM documents WHERE source_file = {_pg_quote(ref_src)})" if ref_src else "NULL"
        lines.append(
            "INSERT INTO algorithms (name, category, description, formula, assumptions, limitations, implementation_status, python_module, python_function, reference_source_file, reference_document_id) "
            f"VALUES ({_pg_quote(a['name'])}, {_pg_quote(a['category'])}, {_pg_quote(a['description'])}, {_pg_quote(a['formula'])}, {_pg_quote(a['assumptions'])}, {_pg_quote(a['limitations'])}, {_pg_quote(a['implementation_status'])}, {_pg_quote(a['python_module'])}, {_pg_quote(a['python_function'])}, {_pg_quote(ref_src)}, {ref_sub}) "
            "ON CONFLICT (name) DO UPDATE SET category = EXCLUDED.category, description = EXCLUDED.description, formula = EXCLUDED.formula, assumptions = EXCLUDED.assumptions, limitations = EXCLUDED.limitations, implementation_status = EXCLUDED.implementation_status, python_module = EXCLUDED.python_module, python_function = EXCLUDED.python_function, reference_source_file = EXCLUDED.reference_source_file, reference_document_id = EXCLUDED.reference_document_id;"
        )

    lines.extend([
        "",
        "-- ============================================================================",
        "-- Insertion des cas de test de reference",
        "-- ============================================================================",
    ])

    for c in cases:
        enabled_sql = "TRUE" if c["enabled"] else "FALSE"
        exp_raw = c["expected_result"]
        try:
            json.loads(exp_raw)
            exp_json = exp_raw
        except Exception:
            exp_json = json.dumps(exp_raw)
        lines.append(
            "INSERT INTO test_cases (algorithm_id, test_name, test_category, input_data, expected_result, tolerance_absolute, tolerance_relative, reference_source, difficulty, enabled) "
            f"VALUES ((SELECT id FROM algorithms WHERE name = {_pg_quote(c['algorithm_name'])}), {_pg_quote(c['test_name'])}, {_pg_quote(c['test_category'])}, {_pg_quote(c['input_data'])}::jsonb, {_pg_quote(exp_json)}::jsonb, {c['tolerance_absolute']}, {c['tolerance_relative']}, {_pg_quote(c['reference_source'])}, {_pg_quote(c['difficulty'])}, {enabled_sql}) "
            "ON CONFLICT (algorithm_id, test_name) DO UPDATE SET test_category = EXCLUDED.test_category, input_data = EXCLUDED.input_data, expected_result = EXCLUDED.expected_result, tolerance_absolute = EXCLUDED.tolerance_absolute, tolerance_relative = EXCLUDED.tolerance_relative, reference_source = EXCLUDED.reference_source, difficulty = EXCLUDED.difficulty, enabled = EXCLUDED.enabled;"
        )

    lines.extend(["", "COMMIT;", ""])
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out

