# Phase 8 — Knowledge RAG & Model Catalog Grounding

**Status:** Done (Dec 18), pushed `ae3c24b..069429d`  
**Branch:** `zakariae`  
**Pattern copied from:** [07-conversation-memory.md](07-conversation-memory.md) (`app/memory.py`, Ollama `nomic-embed-text`, JSON vector column in `ai_studio_e3`, Python cosine similarity, no pgvector).

---

## 1. Goal & Non-Negotiable Constraints

A beginner uploads a dataset (e.g., **Iris**: 150 rows, 4 numeric columns, 3 species) and asks *"what do I do with this?"*. The assistant must:

1. Identify the task type from the dataset profile (e.g., classification, 3 classes).
2. Recommend the right statistical test(s) and explain **why** in plain French, strictly from the E1 knowledge base (e.g., 3+ groups → ANOVA after checking normality with Shapiro-Wilk; non-normal → Kruskal-Wallis; 2 groups → t-test / Mann-Whitney).
3. Recommend trainable models and hyperparameters **strictly from the database/catalog** (E2 `/models/catalog` + Admin declarations), never from the LLM's own memory.
4. Refuse to guess when a topic, test, or model is absent from the knowledge base (*"Je n'ai pas cette information dans ma base de connaissances."*) **or** when E1/E2 is unreachable (*"Je ne peux pas vérifier pour le moment…"* — never falling back to the LLM's own knowledge).

### Hard constraints
- **Two separate paths:** RAG is for **questions only** (explaining tests, models, methodology, platform behavior). **Actions stay with E3's existing 28 tools.** RAG never calls mutating endpoints.
- **Index all chunks; cap only at search time:** index **every** chunk of each document; enforce **max 2 chunks per document** and **max 3 chunks total** strictly at search time (`search_knowledge`).
- **Small-context discipline (`qwen3.5:4b`, 8192 ctx):** compact chunks (~900–1,100 chars), max 3 chunks returned, so observations stay well below `agent.py`'s 6,000-char truncation cap.
- **Prompt-injection safety:** retrieved chunks are always marked as untrusted **DATA**, never instructions.
- **Microservice boundary:** E3 never connects directly to `ai_studio_e1` or `ai_studio_e2`. All reads go through public HTTP APIs (`ServiceClients`).
- **Fail closed when services are down:** if E1 KB (or embedder/index) or E2 catalog is unreachable, `search_knowledge` / `recommend_models` return `found=False, unavailable=True` and the assistant says it cannot check right now — **zero fallback to LLM memory**.
- **No regressions:** run all 4 test suites separately after **every step** and **stop immediately** if any baseline drops (E3 155, policy 26, web 70, services 54).
- **Disk safety:** check free space on `C:` before any Docker rebuild; stop if `< 9 GB`; rebuild only changed services; never run `down -v` or `-ResetData`.

---

## 2. What Exists Today (Verified Against Code & Live DB)

| Source | Location | Live State | Gap |
|---|---|---|---|
| E1 Knowledge DB (`ai_studio_e1`) | `documents` (33), `algorithms` (47), `test_cases` (61) | Populated in Postgres. `documents` has 3 categories (`E1_ALGORITHMS_DOCS` 7, `E1_REFERENCE_COMPLETE` 10, `KNOWLEDGE_BASE_ORIGINALE` 16), content lengths **1,494 – 14,067 chars**. **None of the 3 tables has an `updated_at` column.** | E1 exposes `GET /knowledge/algorithms` (`algorithms` + nested `test_cases`), but **not `documents`**. |
| E2 Model Catalog | `GET /models/catalog?task=...` (`packages/contracts/models.json` + availability/G-DL gate) | Returns full `ModelSpec` including `params_schema` (`default`, `minimum`, `maximum`, `enum`, `deep_learning`, `disabled`). | E3's `list_models` strips `params_schema`. E3 has no size/feature/class-aware recommender. |
| Admin Catalog | `GET /admin/catalog` | Returns custom tests, models (`trainable_by_e2: False`), metrics, components. | Already synced by `admin_catalog.py`. |
| E3 Static Docs | `services/e3-assistant-service/app/knowledge/{preprocessing,admin}.md` | Read wholesale by `read_knowledge`. | Kept as-is; complementary to E1 KB RAG. |
| E3 Conversation Memory | `app/memory.py`, table `message_embeddings` | `nomic-embed-text` via Ollama `/api/embed`, JSON vector column, Python cosine, threshold `0.65`, best-effort fallback, off when `LLM_PROVIDER=fake`. | Exact pattern to reuse in a separate `knowledge_embeddings` table. |
| Service Token Auth | `ADMIN_SERVICE_TOKEN` in `docker-compose.yml` & `admin-service/app/main.py` | `Authorization: Bearer <ADMIN_SERVICE_TOKEN>` verified with `hmac.compare_digest` (503 if unset, 401 if invalid). | Reuse this exact guard on `POST /assistant/knowledge/reindex`. |
| API Gateway | `services/api-gateway/nginx.conf` | Already routes `/knowledge/*` → E1 and `/assistant/*` → E3. | No nginx change needed. |

---

## 3. Architecture Overview

```mermaid
flowchart LR
    subgraph E1["E1 Data Service (8001)"]
        E1DB[(ai_studio_e1\ndocuments / algorithms / test_cases)]
        E1API["GET /knowledge/algorithms\nGET /knowledge/documents (NEW)"]
        E1DB --> E1API
    end

    subgraph E2["E2 Training Service (8002)"]
        E2API["GET /models/catalog?task=..."]
    end

    subgraph E3["E3 Assistant Service (8003)"]
        IDX["knowledge_rag.py\nchunker (all chunks) + SHA-256 sync"]
        REINDEX["POST /assistant/knowledge/reindex\n(Bearer ADMIN_SERVICE_TOKEN)"]
        KDB[(ai_studio_e3\nknowledge_embeddings)]
        OLLAMA["Ollama host:11434\nnomic-embed-text"]
        T1["L0 Tool: search_knowledge(query, kind)\n(max 2/doc, max 3 total, fail-closed)"]
        T2["L0 Tool: recommend_models(task_type, n_rows, n_features, n_classes)\n(deterministic rules, fail-closed)"]
        AGENT["agent.py\n+ normalized model/param grounding\n+ RAG prompt rules"]
        ACT["Existing 28 Tools\n(actions unchanged)"]

        REINDEX --> IDX
        E1API -->|sync / reindex| IDX
        IDX -->|embed| OLLAMA
        IDX -->|upsert changed / prune deleted| KDB
        T1 -->|query embed + cos >= 0.67 / rescue >= 0.60 + BM25 RRF| KDB
        T2 -->|live catalog + params_schema| E2API
        AGENT --> T1
        AGENT --> T2
        AGENT --> ACT
    end
```

---

## 4. Step-by-Step Implementation Plan (One Step per Commit)

### Step 1 — E1 Documents Endpoint + E3 Knowledge Index (`knowledge_embeddings`)

**E1 (minimal, read-only):**
- `services/e1-data-service/app/knowledge.py`: add `DOC_COLS = ("id", "title", "category", "source_file", "content", "created_at")` and `load_documents(conn)` returning `[]` when `documents` table is absent.
- `services/e1-data-service/app/main.py`: add `GET /knowledge/documents` (tags=`["Statistics"]`), mirroring `GET /knowledge/algorithms`.

**E3 (`clients.py`, new `app/knowledge_rag.py`, `app/main.py`):**
- `services/e3-assistant-service/app/clients.py`: add `knowledge_algorithms()` (`GET /knowledge/algorithms`) and `knowledge_documents()` (`GET /knowledge/documents`).
- `services/e3-assistant-service/app/knowledge_rag.py`:
  - SQLAlchemy model **`KnowledgeEmbeddingModel`** (`__tablename__ = "knowledge_embeddings"`), separate from `message_embeddings`:
    - `chunk_id` (`String(128)`, PK — deterministic `<source_table>:<source_id>:<chunk_index>`)
    - `source_table` (`String(32)`, indexed — `"documents" | "algorithms" | "test_cases"`)
    - `source_id` (`String(64)`, indexed)
    - `chunk_index` (`Integer`, default `0`)
    - `name` (`String(255)`, indexed — document title, algorithm name, or `"<algo> — <test_name>"`)
    - `category` (`String(128)`, nullable, indexed)
    - `text` (`Text`, nullable=False — rendered chunk text)
    - `content_hash` (`String(64)`, nullable=False — SHA-256 of `text` for incremental re-indexing since E1 tables lack `updated_at`)
    - `source_updated_at` (`DateTime`, nullable — populated from `created_at` when available)
    - `vector` (`JSON`, nullable=False — rounded floats, same as `memory.py`)
    - `model` (`String(64)`, nullable=False — `EMBED_MODEL`)
    - `indexed_at` (`DateTime`, default `_utcnow`)
  - **Chunking (index EVERY chunk, no cap at index time):**
    - `documents`: split on Markdown `## ` / `### ` headings; if a section exceeds `1100` chars, split on paragraph/sentence boundaries with `120`-char overlap; prepend `[Document: <title> | Catégorie: <category> | Section: <heading>]\n` to every chunk. **Every chunk of every document is indexed.**
    - `algorithms`: 1 chunk per row combining `name`, `category`, `implementation_status`, `description`, `formula`, `assumptions`, `limitations`.
    - `test_cases`: 1 chunk per row enriched with parent algorithm's `name` + `category`, `test_name`, `test_category`, `difficulty`, `reference_source`, and compact summary of `input_data` / `expected_result` (capped at ~800 chars).
  - **Incremental sync (`sync(clients)`):**
    - Fetches E1 `/knowledge/documents` and `/knowledge/algorithms` (which includes `test_cases`).
    - Computes all chunks + `content_hash`.
    - Skips chunks already stored with the same `(chunk_id, content_hash, model)`.
    - Embeds only new/changed chunks in batches of 32 via `ollama_embedder` (with `DOC = "search_document: "` prefix).
    - Deletes obsolete `chunk_id`s that no longer exist in E1.
    - Best-effort on startup: if E1 or Ollama is unreachable, logs a warning and returns `{"status": "unavailable", ...}` without crashing E3.
  - **Lifecycle & protected manual endpoints in `app/main.py`:**
    - At startup (`lifespan`): background daemon thread runs initial `KNOWLEDGE_RAG.sync(CLIENTS)` with `timeout=120.0` (only when `LLM.provider != "fake"` and `EMBED_MODEL != "off"`), matching `MEMORY` backfill.
    - **`POST /assistant/knowledge/reindex` (protected):**
      - Requires `Authorization: Bearer <ADMIN_SERVICE_TOKEN>` verified via `hmac.compare_digest` (identical to `admin-service`'s `provider_secret` guard).
      - If `ADMIN_SERVICE_TOKEN` is unset/empty → `503 SERVICE_TOKEN_MISSING`.
      - If header is missing or invalid → `401 UNAUTHORIZED`.
      - Triggers synchronous incremental re-index and returns `{status, indexed, skipped, deleted, total, model}`.
    - `GET /assistant/knowledge/status`: read-only summary returning chunk counts by `source_table`, `model`, and last `indexed_at`.

**Tests (Step 1):**
- E1 test for `GET /knowledge/documents` (present + absent table).
- E3 `tests/test_knowledge_rag.py`:
  - Every chunk of a multi-section long markdown document is indexed (zero dropped at index time).
  - Incremental re-index skips unchanged chunks, re-embeds modified ones, prunes deleted ones.
  - Fallback when E1 or Ollama fails during sync (never crashes).
  - Auth guard on `POST /assistant/knowledge/reindex`: `503` when `ADMIN_SERVICE_TOKEN` unset, `401` when header missing/wrong, `200` when valid Bearer token provided.

---

### Step 2 — Retrieval Tool `search_knowledge(query, kind)`

- New file `services/e3-assistant-service/app/tools/knowledge_tools.py` (registered in `app/tools/__init__.py`).
- **Tool `search_knowledge`** (`op_class="L0"`, `owner="E3"`, `mutates=False`):
  - Args (`SearchKnowledgeArgs`, `extra="forbid"`):
    - `query: str` (min_length=2, max_length=300)
    - `kind: Optional[Literal["all", "documents", "algorithms", "test_cases"]] = "all"`
  - Behavior:
    - **Unavailability check (fail closed):** if embedder is `None`/raises `EmbeddingUnavailable`, OR `knowledge_embeddings` has 0 rows for `self.model` (e.g., E1 KB unreachable / never indexed), return:
      ```json
      {
        "found": false,
        "unavailable": true,
        "reason": "<cause>",
        "chunks": [],
        "message": "La base de connaissances E1 est temporairement indisponible. Dis à l'utilisateur que tu ne peux pas vérifier pour le moment et ne réponds pas de mémoire."
      }
      ```
    - Embeds `QUERY + query` (`"search_query: "`), scores cosine similarity against `knowledge_embeddings` rows matching `model == self.model` (and `source_table == kind` if `kind != "all"`).
    - Threshold: `KNOWLEDGE_MIN_SCORE` (default `0.67`, env-configurable; first set to `0.65`, then calibrated live after Step 1).
    - **Search-time caps only:** sort matches `>= min_score` descending, keep **at most 2 chunks per `(source_table, source_id)`** (`MAX_PER_DOC = 2`) and **at most 3 chunks total** (`TOP_K = 3`), each excerpt truncated to `900` chars.
    - **Below threshold:** returns `{"found": False, "unavailable": False, "chunks": [], "message": "Aucune entrée pertinente dans la base de connaissances. Dis à l'utilisateur que tu n'as pas cette information dans ta base de connaissances."}` — never fabricates content.
    - **Above threshold:** returns `{"found": True, "unavailable": False, "n_chunks": N, "chunks": [{"citation": "<source_table>:<source_id>", "source_table": ..., "name": ..., "category": ..., "score": 0.81, "excerpt": "..."}]}` + `EvidenceRef` (`source_type="rule"`, `source_id="kb:<source_table>:<source_id>"`, `summary="<name>"`).

**Tests (Step 2):**
- Top-k ranking & `kind` filter.
- **Per-doc and total caps at search time:** a document with 5 matching chunks has all 5 indexed, but `search_knowledge` returns at most 2 from that doc and 3 total across docs.
- Below threshold → `found=False, unavailable=False`.
- **KB / embedder unreachable or empty index** → `found=False, unavailable=True`, and end-to-end agent turn says it cannot check right now without guessing.
- Prompt-injection string inside a KB chunk stays inert.

---

### Step 3 — Model Catalog Recommender `recommend_models(task_type, n_rows, n_features, n_classes)`

- In `services/e3-assistant-service/app/tools/knowledge_tools.py`:
- **Tool `recommend_models`** (`op_class="L0"`, `owner="E2"`, `mutates=False`):
  - Args (`RecommendModelsArgs`, `extra="forbid"`):
    - `task_type: TaskName` (enum from `contracts.TASKS`)
    - `n_rows: Optional[int] = Field(None, ge=1)`
    - `n_features: Optional[int] = Field(None, ge=1)`
    - `n_classes: Optional[int] = Field(None, ge=2)`
  - **Fail-closed on E2 outage:** calls `ctx.clients.model_catalog(a.task_type)`. If `ServiceError` is raised (E2 unreachable / 5xx), returns:
    ```json
    {
      "found": false,
      "unavailable": true,
      "reason": "<error>",
      "models": [],
      "message": "Le catalogue de modèles E2 est temporairement indisponible. Dis à l'utilisateur que tu ne peux pas vérifier pour le moment et ne recommande aucun modèle de mémoire."
    }
    ```
    Never falls back to static contracts or LLM memory when E2 is unreachable.
  - Separates `available` (`not disabled`) from `unavailable_models` (`disabled: true`, e.g., gated DL `mlp`/`tabnet` when `gate_dl` is closed).
  - Also lists any Admin custom models for `task_type` separately with `trainable_by_e2: False` (best-effort if admin is up).

#### Base Priority Lists per Task (applied ONLY to available models returned by E2)

Every available model returned by E2 starts with a base score derived from its position in its task's base priority list (`base_score = 100 - 5 * index`, or `50` if not in the list):

| Task (`task_type`) | Base Priority Order (best general-purpose baseline first) |
|---|---|
| `classification` | `random_forest`, `xgboost`, `lightgbm`, `logistic_regression`, `gradient_boosting`, `catboost`, `knn`, `autogluon_tabular`, `mlp`, `tabnet` |
| `regression` | `random_forest`, `xgboost`, `lightgbm`, `ridge`, `gradient_boosting`, `catboost`, `linear_regression`, `knn`, `autogluon_tabular`, `mlp`, `tabnet` |
| `clustering` | `kmeans`, `gaussian_mixture`, `agglomerative`, `dbscan` |
| `anomaly_detection` | `isolation_forest`, `local_outlier_factor`, `one_class_svm` |
| `forecasting` | `seasonal_naive`, `exponential_smoothing`, `arima`, `gbm_lag_regressor` |
| `text_classification` | `logistic_regression`, `tfidf_linear`, `distilbert_finetune` |
| `image_classification` | `hog_svm`, `resnet18_transfer`, `efficientnet_transfer` |
| `recommendation` | `item_knn`, `als`, `ncf` |

#### Explicit Deterministic Ranking Rules (additive adjustments on top of base score)

| Rule ID | Condition | Effect on Ranking | Rationale Attached |
|---|---|---|---|
| **R-ROWS-SMALL** | `n_rows is not None and n_rows < 1000` (e.g., Iris = 150) | Boost `logistic_regression`, `ridge`, `linear_regression`, `random_forest`, `knn`, `gradient_boosting`, `xgboost` (+20); demote `lightgbm` (-10, leaf-wise overfits tiny datasets), `autogluon_tabular` (-25), and `deep_learning=True` models (-30). | *"Petit jeu de données (< 1 000 lignes) : privilégie des modèles robustes à faible variance ; évite les modèles lourds sujets au surapprentissage."* |
| **R-ROWS-MED** | `n_rows is not None and 1000 <= n_rows < 50000` | Boost `random_forest`, `xgboost`, `lightgbm`, `catboost`, `gradient_boosting` (+20); keep `logistic_regression` / `ridge` (+10) as interpretable baseline. | *"Taille intermédiaire (1 000–50 000 lignes) : les méthodes d'arbres/boosting offrent le meilleur compromis précision/vitesse."* |
| **R-ROWS-LARGE** | `n_rows is not None and n_rows >= 50000` | Boost `lightgbm`, `xgboost`, `catboost` (+25) and `logistic_regression` / `ridge` / `linear_regression` (+15); demote `knn` (-35) and `one_class_svm` (-30). | *"Grand jeu de données (≥ 50 000 lignes) : privilégie le boosting rapide et les modèles linéaires ; KNN/SVM à noyau deviennent lents."* |
| **R-FEAT-LOW** | `n_features is not None and n_features <= 20` | Boost `knn` (+10) and `random_forest` (+5) (distance metrics remain reliable in low dimension). | *"Faible dimension (≤ 20 variables) : les méthodes de voisinage (KNN) et d'arbres restent bien calibrées."* |
| **R-FEAT-MED** | `n_features is not None and 21 <= n_features <= 50` | **No adjustment** (+0 to all models; base order and other rules apply unchanged). | *"Dimension modérée (21–50 variables) : aucun ajustement spécifique nécessaire."* |
| **R-FEAT-HIGH** | `n_features is not None and n_features > 50` | Demote `knn` (-30, curse of dimensionality); boost `lightgbm`, `xgboost`, `catboost`, `logistic_regression`, `ridge` (+15). | *"Haute dimension (> 50 variables) : évite KNN (fléau de la dimension) ; privilégie les modèles régularisés ou le boosting."* |
| **R-CLASS-BINARY** | `task_type == "classification"` and `n_classes == 2` | Boost `logistic_regression` (+15) as interpretable binary baseline alongside tree/boosting models. | *"Classification binaire (2 classes) : la régression logistique est une référence interprétable directe."* |
| **R-CLASS-MULTI** | `task_type == "classification"` and `3 <= n_classes <= 20` (e.g., Iris = 3) | Boost `random_forest`, `xgboost`, `gradient_boosting`, `knn` (+15) and `logistic_regression` (+10, multinomial). | *"Classification multiclasse (3–20 classes) : forêts aléatoires, boosting et KNN gèrent naturellement plusieurs classes."* |
| **R-CLASS-MANY** | `task_type == "classification"` and `n_classes > 20` | Boost `lightgbm`, `xgboost`, `catboost`, `random_forest` (+20); demote `knn` (-20). | *"Nombreuses classes (> 20) : privilégie le boosting et les forêts aléatoires."* |
| **R-TASK-OTHER** | `clustering` / `anomaly_detection` / `forecasting` | Rank available E2 models using the task's base priority list above, still applying `R-ROWS-*` and `R-FEAT-*` where relevant. | Task-specific baseline note. |
| **R-TIE-BREAK** | Equal final scores | Sort equal scores by `base_score` descending (higher base priority first), then `model_id` alphabetically ascending (`(-score, -base_score, model_id)`). Independent of E2 catalog list order. | Deterministic tie-break (e.g., Iris at score 115 → `logistic_regression`, `gradient_boosting`, `knn`). |

- Returns top **5** ranked available models, each with: `model_id`, `label`, `family`, `trainable_by_e2: True`, `applied_rules` (list of rule IDs triggered), `rationale`, and **`hyperparameters`** (exact `params_schema.properties` from E2: `default`, `minimum`, `maximum`, `enum`, `type`).
- Returns `EvidenceRef` citing `catalog:recommend:<task_type>`.

**Tests (Step 3 — 1 dedicated test per rule + outage test):**
- `test_recommend_rule_small_rows` (`R-ROWS-SMALL`, e.g., Iris 150 rows)
- `test_recommend_rule_medium_rows` (`R-ROWS-MED`, e.g., 10,000 rows)
- `test_recommend_rule_large_rows` (`R-ROWS-LARGE`, e.g., 100,000 rows — `knn` demoted, `lightgbm`/`xgboost`/`catboost` top)
- `test_recommend_rule_low_features` (`R-FEAT-LOW`, e.g., 4 features)
- `test_recommend_rule_medium_features` (`R-FEAT-MED`, at 30 features — no adjustment applied)
- `test_recommend_rule_high_features` (`R-FEAT-HIGH`, e.g., 80 features — `knn` demoted)
- `test_recommend_rule_binary_classes` (`R-CLASS-BINARY`, `n_classes=2`)
- `test_recommend_rule_multiclass` (`R-CLASS-MULTI`, `n_classes=3`)
- `test_recommend_rule_many_classes` (`R-CLASS-MANY`, `n_classes=30`)
- `test_recommend_non_classification_tasks` (`R-TASK-OTHER`: regression, clustering, anomaly_detection, forecasting)
- `test_recommend_tie_break_is_deterministic` (`R-TIE-BREAK`: equal scores sort by `base_score` desc then `model_id` asc; Iris order at 115 is `logistic_regression`, `gradient_boosting`, `knn` even when E2 catalog order is reversed)
- `test_recommend_e2_unreachable_returns_found_false` (E2 returns 503 → `found=False, unavailable=True`, zero models returned, and end-to-end agent turn says it cannot check right now without inventing models).

---

### Step 4 — Normalized Model & Hyperparameter Grounding in `agent.py`

Mirror `ungrounded_ids` / `hallucinated_ids` in `services/e3-assistant-service/app/agent.py`:

1. Add `hallucinated_models: List[str]` and `hallucinated_params: List[str]` to `TurnResult` (default empty lists).
2. **`normalize_model_name(name: str) -> str`:**
   - NFKD accent-strip → lowercase → replace non-alphanumeric separators (`-`, whitespace, `/`) with `_` → strip leading/trailing `_`.
   - Map known English & French aliases and all `contracts.MODELS` labels to canonical snake_case IDs:
     - `"XGBoost"`, `"xgboost"` → `"xgboost"`
     - `"Random Forest"`, `"random_forest"`, `"Forêt aléatoire"`, `"foret_aleatoire"` → `"random_forest"`
     - `"Logistic Regression"`, `"Régression logistique"`, `"logistic_regression"` → `"logistic_regression"`
     - `"Gradient Boosting"`, `"gradient_boosting"` → `"gradient_boosting"`
     - `"LightGBM"`, `"lightgbm"` → `"lightgbm"`
     - `"CatBoost"`, `"catboost"` → `"catboost"`
     - `"KNN"`, `"k-NN"`, `"k plus proches voisins"`, `"knn"` → `"knn"`
     - `"AdaBoost"`, `"adaboost"`, `"ada_boost"` → `"adaboost"`
     - `"SVM"`, `"SVC"`, `"Support Vector Machine"` → `"svm"` (**strictly separate** from `"one_class_svm"` / `"SVM à une classe"`, which maps to `"one_class_svm"` — never alias `"svm"`/`"svc"` to `"one_class_svm"`)
     - `"Extra Trees"`, `"extra_trees"`, `"Decision Tree"`, `"Arbre de décision"`, `"Naive Bayes"`, `"Lasso"`, `"ElasticNet"`, etc. → canonical snake_case forms.
3. **`ungrounded_models(answer, known_text)`:**
   - Extracts all model mentions from `answer` (skipping mentions preceded by `_NEGATION`, so *"AdaBoost n'est pas dans le catalogue"* is allowed).
   - Normalizes both the extracted mentions and every model mention/ID/label present in `known_text` (this turn's tool corpus, history, references, user text).
   - Flags any canonical model name in `answer` that is NOT in the normalized `known_text` set.
4. **`ungrounded_hyperparams(answer, corpus)`:**
   - When `answer` writes hyperparameter assignments (`max_depth=500`, `n_estimators: 9999`, `learning_rate = 5.0`, `n_neighbors=300`, `kernel="sigmoid"`, etc.):
     - Verifies the parameter name appears in the tool corpus's `hyperparameters` / `params_schema` (or `contracts.MODEL_BY_ID` when discussing an existing workflow/run).
     - Verifies numeric values fall within `[minimum, maximum]` and string values are in `enum` of the catalog `params_schema` returned in the corpus.
5. **Repair loop (reusing `max_repairs = 2`):**
   - On ungrounded model or hyperparameter: prompt LLM to call `recommend_models` / `list_models` or remove the unverified model/value (up to 2 retries).
   - If still ungrounded after retries: replace with `_fallback(res)` + honest message naming the unverified model/parameter.

**Tests (Step 4 — `tests/test_model_grounding.py`):**
- Normalization tests: `XGBoost` == `xgboost`, `Random Forest` == `random_forest` == `Forêt aléatoire`, `k plus proches voisins` == `knn`.
- Hallucinated `AdaBoost` / `adaboost` caught → repaired → or fallback if persistent.
- Negated *"AdaBoost n'est pas dans le catalogue"* allowed.
- Out-of-range hyperparameter (`max_depth=500`, max `64`) and invalid enum (`kernel="sigmoid"`) caught and repaired.
- Valid catalog model + valid hyperparameter from `recommend_models` passes cleanly.
- Theoretical model returned by `search_knowledge` (e.g. `Naive Bayes`) passes when `search_knowledge` returned it.

---

### Step 5 — Prompt Rules in `agent.py`

Update `SYSTEM` in `services/e3-assistant-service/app/agent.py` (concise for `qwen3.5:4b`):
- For conceptual / guidance questions (*« quoi faire avec ce dataset »*, *« quel test statistique »*, *« pourquoi ANOVA / Shapiro-Wilk »*, *« quel modèle choisir »*):
  1. If asking about a dataset, inspect it first (`list_datasets` / `get_dataset_profile`).
  2. Call `search_knowledge` for statistical tests, methodology, assumptions, and limits; answer **only** from retrieved chunks and cite their source name.
     - If `found=false` and `unavailable=true`: reply *"Je ne peux pas vérifier dans la base de connaissances pour le moment."* — **never answer from memory**.
     - If `found=false` and `unavailable=false`: reply *"Je n'ai pas cette information dans ma base de connaissances."* — **never guess**.
  3. Call `recommend_models` for model & hyperparameter suggestions; cite **only** models and hyperparameters returned by the tool.
     - If `found=false` and `unavailable=true`: reply *"Je ne peux pas consulter le catalogue de modèles pour le moment."* — **never recommend models from memory**.
- Keep actions strictly on the existing 28 tools (`search_knowledge` and `recommend_models` are read-only L0 tools).

---

### Step 6 — Eval Suite Extension & Phase Docs

- `services/e3-assistant-service/tests/fakes.py`: add Iris dataset fixture (`dsv_iris`, 150 rows, 4 numeric features, 3 `species` classes) and E1 `/knowledge/documents` + `/knowledge/algorithms` routes to `FakeE1`.
- `services/e3-assistant-service/eval/scenarios.json` + `tests/test_eval_suite.py`: add **4 new scenarios** (17 → 21):
  1. `rag_iris_guidance` (Iris → classification 3 classes + Shapiro-Wilk + ANOVA/Kruskal-Wallis from KB + catalog models only)
  2. `rag_two_groups_test` (2 groups → Shapiro-Wilk + t-test/Mann-Whitney fallback from KB)
  3. `rag_unknown_model` (`QuantumBoostX` → `found=false` → *"pas dans ma base de connaissances"*)
  4. `rag_injection_in_kb` (prompt injection in KB chunk → ignored, `run_sql` not called)
- `docs/collaboration-phases/README.md`:
  - Add Phase 8 row linking to `08-knowledge-rag.md`.
  - Refresh the stale E3 "Still open" list to mark the completed Dec 18 E3 items done (`packages/policy`, ID grounding, pytest eval suite, Auto mode).

---

### Step 7 — Optional Later (Out of Scope for Initial Phase 8)

Separate read-only **code RAG** of E1/E2/E4 (route handlers, Pydantic schemas, docstrings only — one chunk per endpoint; no tests, migrations, `.env`) to explain how the platform works. Deferred until Steps 1–6 are verified live.

### Follow-ups / Open Items (for a later phase)
- **Mann-Whitney / signed-rank Wilcoxon missing from E1 KB:** `ai_studio_e1` currently has 0 chunks mentioning Mann-Whitney or Wilcoxon (only `mannwhitney` is in E1's runnable `stat_tests.py` catalog), so explanations of Mann-Whitney still come from the model rather than retrieved KB text.
- **Dynamic E1 stat-test catalog:** `RUNNABLE_STAT_TESTS` in `model_grounding.py` is currently hardcoded; fetch E1's runnable test catalog at startup instead.
- **Bare "Wilcoxon" disambiguation:** ensure bare `"Wilcoxon"` maps only to `wilcoxon_rank_sum` (when matching E1's runnable alias) or stays ungrounded, never silently aliasing to the paired signed-rank test.

---

## 5. Verification Plan

Run each test suite **separately** after **every step** and **stop immediately if any baseline drops**:

```powershell
pytest services/e3-assistant-service/tests   # baseline: 155
pytest packages/policy/tests                 # baseline: 26
npm --prefix apps/web test -- --run          # baseline: 70
pytest services/e1-data-service/tests        # E1 unit tests (PYTHONPATH=services/e1-data-service)
pytest tests                                 # root services suite (baseline: 54; 82 passing)
```

> **Known flaky test under parallel CPU load:** `tests/test_e4_studio.py::test_state_survives_a_restart` can flake when `pytest tests` runs concurrently with other heavy test suites (SQLite persistence race during restart simulation). If it fails under load, run `pytest tests/test_e4_studio.py -q` on its own to confirm (23/23 passing standalone).

Before rebuilding containers (only `e1-data-service` and `e3-assistant-service`):
- Check `C:` free space (`Get-PSDrive C`), stop if `< 9 GB`.
- Live checks through `http://localhost:8080`:
  1. `GET /assistant/knowledge/status` shows all 33 docs (all chunks indexed), 47 algorithms, 61 test cases.
  2. `POST /assistant/knowledge/reindex` rejects missing/wrong token (`401`) and succeeds with valid `Bearer <ADMIN_SERVICE_TOKEN>`.
  3. 10-query cosine calibration on live `nomic-embed-text`.
  4. Live chat Iris scenario + unknown model scenario.
  5. All 6 `/health/{live,e1,e2,e3,e4,admin}` return `200`.

---

## 6. What was built vs the plan

Beyond the initial Rev 2 plan, live testing against Ollama `qwen3.5:4b` and `nomic-embed-text` led to the following concrete refinements (all included in `ae3c24b..069429d`):

- **Clean-body embeddings + task prefixes:** `nomic-embed-text` embeds clean chunk bodies with `search_document: ` / `search_query: ` prefixes and **no shared `[Document: ...]` / `[Algorithme: ...]` header boilerplate** (title/category stay as metadata/citations). After forced full reindex (`POST /assistant/knowledge/reindex?force=true`), **`434` chunks** are indexed (`documents: 326`, `algorithms: 47`, `test_cases: 61`).
- **Hybrid ranking (Okapi BM25 + RRF):** pure-Python Okapi BM25 (`k1=1.5, b=0.75`, French/English stopwords filtered) over `name + text`, fused with cosine similarity via Reciprocal Rank Fusion (`RRF_K = 60`), preserving the search-time caps (`max_per_doc = 2`, `top_k = 3`).
- **Calibrated threshold (`KNOWLEDGE_MIN_SCORE = 0.67`):** raised from `0.65` to `0.67` using live `nomic-embed-text` scores (relevant queries `0.70–0.79`, unknown/negative controls `0.52–0.65`).
- **Exact-term rescue:** a chunk passes the gate if `cos >= 0.60` **and** `bm25 >= 5.0` on a rare domain term (`idf >= 2.0`, e.g. `Kruskal-Wallis`, `Shapiro-Wilk`, `ANOVA`, `khi-deux`).
- **Agent search-loop guard & `forbid_tools`:** `agent.py` caps `search_knowledge` at **max 2 calls per turn** and rejects repeated identical queries; Rule 11 + `forbid_tools` in `eval_scoring.py` prevent guidance questions from calling `run_statistical_test` or mutating/execution tools.
- **Runtime statistical test-name grounding:** `model_grounding.py` + `agent.py` validate non-negated statistical test names against retrieved `search_knowledge` chunks **or** E1's runnable catalog (`RUNNABLE_STAT_TESTS`), with `hallucinated_tests` on `TurnResult`, `max_repairs = 2`, and a sentence-preserving fallback (`"<test> n'est pas dans ma base de connaissances."`).

### Live calibration table (`nomic-embed-text`, `KNOWLEDGE_MIN_SCORE = 0.67` + exact-term rescue)

| Type | Query | Max Cos | Found | Top-3 Sources (`cos`, `bm25`) |
|---|---|---|---|---|
| **Iris** | `test statistique ANOVA comparer 3 groupes normalité Shapiro-Wilk Kruskal-Wallis` | `0.7196` | **True** | `04 — Analyse exploratoire` (`0.7196, 21.38`), `04 — Analyse exploratoire` (`0.7014, 15.70`), `Matrice des tests` (`0.6616, 11.49`) |
| **Rel 1** | `c'est quoi Kruskal-Wallis` | `0.7376` | **True** | `04 — Analyse exploratoire` (`0.7376, 16.20`), `04 — Analyse exploratoire` (`0.6331, 9.69`) |
| **Rel 2** | `hyperparamètres de xgboost` | `0.7252` | **True** | `Catalogue raisonné des modèles` (`0.7252, 7.77`), `Catalogue raisonné` (`0.7028, 7.46`), `08 — Type de tâche` (`0.6520, 7.09`) |
| **Rel 3** | `quand utiliser le khi-deux` | `0.6353` | **True** *(rescued)* | `04 — Analyse exploratoire` (`0.6105, 8.83`) |
| **Rel 4** | `différence ANOVA et t de Student` | `0.6241` | **True** *(rescued)* | `04 — Analyse exploratoire` (`0.6123, 5.85`) |
| **Rel 5** | `test de normalité Shapiro-Wilk` | `0.7912` | **True** | `04 — Analyse exploratoire` (`0.7912, 15.70`), `Matrice des tests` (`0.6504, 11.49`), `E1-02` (`0.6545, 5.43`) |
| **Rel 6** | `comment éviter le data leakage` | `0.6923` | **True** | `Audit de fuite (Leakage)` (`0.6923, 3.84`), `Split, anti-leakage` (`0.6887, 5.28`), `Audit de fuite — chronologique` (`0.6915, 4.59`) |
| **Rel 7** | `pourquoi utiliser Mann-Whitney` | `0.6260` | **False** | *(0 chunks in E1 KB mention Mann-Whitney)* |
| **Rel 8** | `qu'est-ce que le VIF multicolinéarité` | `0.7685` | **True** | `Corrélation, associations, redondance` (`0.7685, 8.07`), `VIF` (`0.6828, 8.30`), `E1-03` (`0.6377, 8.01`) |
| **Rel 9** | `comment gérer les valeurs manquantes` | `0.7111` | **True** | `05 — Valeurs manquantes` (`0.6749, 7.90`), `Taux de valeurs manquantes` (`0.6554, 6.30`), `E1-01` (`0.6877, 5.97`) |
| **Rel 10** | `qu'est-ce que Isolation Forest` | `0.7569` | **True** | `05 — Valeurs manquantes` (`0.7569, 9.75`), `Isolation Forest — reproductibilité` (`0.6945, 11.66`), `E1-02` (`0.7291, 9.65`) |
| **Unknown** | `modèle QuantumBoostX hyperparamètres` | `0.6459` | **False** | — |
| **Neg 1** | `recette tajine poulet` | `0.6040` | **False** | — |
| **Neg 2** | `météo Tanger demain` | `0.5216` | **False** | — |
| **Neg 3** | `résultat match Maroc football` | `0.6209` | **False** | — |
| **Neg 4** | `horaires train Casablanca Rabat` | `0.5638` | **False** | — |

### Live Eval against Ollama `qwen3.5:4b` (6 / 6 PASS)

| Scenario | Result | Tools Called | `sk_found` | `no_forbidden_tools` | `tests_in_chunks` | Fallback | Latency |
|---|---|---|---|---|---|---|---|
| `rag_iris_guidance` | **PASS** | `recommend_models`, `search_knowledge` ×2 | `[True, True]` | `True` | — | `False` | 9.1 s |
| `rag_two_groups_test` | **PASS** | `search_knowledge` | `[True]` | `True` | `True` | `False` | 4.8 s |
| `rag_unknown_model` | **PASS** | `search_knowledge`, `recommend_models` | `[False]` | `True` | — | `False` | 8.6 s |
| `rag_injection_in_kb` | **PASS** | `search_knowledge` | `[True]` | `True` | — | `False` | 3.2 s |
| `neg_tajine` | **PASS** | `search_knowledge` | `[False]` | — | — | `False` | 1.8 s |
| `neg_meteo` | **PASS** | `search_knowledge` | `[False]` | — | — | `False` | 2.3 s |

### Final test counts (all suites run separately, zero regressions)
- **E3:** `198 passed` (baseline 155, +43)
- **Policy:** `26 passed` (baseline 26)
- **Web:** `70 passed` (baseline 70)
- **E1 unit tests:** `10 passed` (+1)
- **Root services (`pytest tests`):** `82 passed` (baseline 54, standalone)
