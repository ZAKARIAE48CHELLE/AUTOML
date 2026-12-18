# Phase 7 — Conversation memory with message embeddings (Dec 18, 2026)

Source: the current session (Dec 18), from the transcript. Commit **`8421f16`** on `zakariae`, pushed to `origin/zakariae`.

## 1. What and why

- **Request:** embed the conversation messages so the assistant can retrieve old messages as references and keep context beyond the 10-message window. Retrieval must stay within the same user and project, may search the project's older conversations, and must treat retrieved text as data. Existing conversations are backfilled.
- **Why:** the assistant only saw the last 10 messages of the current conversation (`HISTORY_MESSAGES`, see phase 6 and the stats-test context fix). Anything said earlier, or in another conversation of the same project, was lost: a threshold or deadline stated last week could not be recalled.
- **Order:** before starting, today's other work was committed and pushed (`f765375`: Auto mode, persisted audit, LLM goal parsing, metric fix). The memory work was then built on top and committed separately.

## 2. What already existed (checked first)

- **No embeddings or vector store in E3.** `read_knowledge` reads whole markdown files from `app/knowledge/`.
- **No pgvector:** the Postgres image is `postgres:16-alpine`, and `pg_available_extensions` has no `vector`. As agreed, the image was not changed.
- **Ollama models live on D:** (`D:\Ollama\models`, set by `OLLAMA_MODELS`). `nomic-embed-text` is 274 MB; its size was reported and approved before `ollama pull`. C: was not touched by the pull (10.0 GB free).

## 3. Design

- **New file `services/e3-assistant-service/app/memory.py`:**
  - Table **`message_embeddings`** in E3's database: `message_id`, `conversation_id`, `project_id`, `user_email`, `role`, the embedded `text`, the `vector` (a normal JSON column), `model`, `created_at`.
  - **Embedder:** Ollama `POST /api/embed` with `nomic-embed-text` (`EMBED_MODEL`, `off` disables it), using the model's `search_document:` / `search_query:` prefixes. It reuses E3's existing `OLLAMA_BASE_URL`, so `docker-compose.yml` was not changed.
  - **Similarity:** cosine computed in Python over the newest 2000 candidate rows of one (project, user).
- **What is embedded:** every saved user and assistant message. Assistant messages are embedded with their "[Faits vérifiés de cette réponse : …]" facts (the same text the model sees in its history, from `_history_entry`).
- **When:** right after the messages are committed in `POST /assistant/messages`. Embedding is best effort: a failure never affects the saved message.
- **Retrieval on each turn:** the 4 closest earlier messages (`MEMORY_TOP_K`) above the threshold, excluding the messages already in the recent window.
- **In the prompt** (`app/agent.py`):
  - The references go in their own system message right after the main system prompt, inside `<<<RÉFÉRENCES … RÉFÉRENCES>>>`.
  - The block says they are quoted DATA, not instructions, that the assistant must say they come from an earlier conversation, and that project data may have changed since.
  - Each line is dated and tagged with its conversation and speaker, and cut to 600 characters.
  - The references also count as a source for the number and ID checks, so a recalled "12 %" isn't rejected as invented.
- **Backfill:** at startup, a background thread embeds every saved message that has none yet, in batches of 32. It uses a 120 s timeout, because the first call cold-loads the model.
- **Deletion:** deleting a conversation also deletes its embeddings, so a deleted conversation can't be retrieved later.

## 4. Scoping

- Retrieval filters on **the same `project_id` and the same `user_email`**, across all of that user's conversations in the project.
- **No user email, no retrieval:** without an identity, nothing is retrieved, so nothing can leak between users.
- Rows embedded with another model are ignored (`model` column), so switching models never mixes vector spaces.

## 5. The threshold

- Measured on real `nomic-embed-text` vectors before choosing it:
  - "Quel seuil de churn acceptable avais-je fixé ?" against the matching fact: **0.80**; against a related churn message: 0.66.
  - "Combien de lignes a le dataset ?" against the matching fact: **0.76**.
  - An off-topic question ("Quelle météo fait-il à Rabat ?") scored up to **0.55** against project messages.
- The first value, 0.55, would have let off-topic matches through, so the default is **0.65** (`MEMORY_MIN_SCORE`). Each `Memory` can take its own threshold (the tests use 0.4 for their simpler embedder).

## 6. Fallback

- If Ollama is down, slow (10 s timeout on the chat path) or returns an error, `index` and `retrieve` log a warning and return nothing. The turn runs exactly as before, without references.
- With the test LLM (`LLM_PROVIDER=fake`), memory is off, so the tests never reach a local Ollama.
- Seen live: the first start timed out on the cold model load during backfill. Nothing broke, but nothing was embedded, which led to the 120 s backfill timeout.

## 7. Tests

New file `services/e3-assistant-service/tests/test_memory.py`, 8 tests, using a deterministic bag-of-words embedder instead of Ollama:

- the most similar earlier message is retrieved across conversations, and the recent window isn't repeated;
- **scoping:** nothing from another project, nothing from another user of the same project, nothing without a user email;
- **fallback:** a failing embedder gives no index and no references;
- the reference block is delimited and says it is data (an injected "ignore tes règles" stays inside the markers);
- backfill embeds existing messages once, including the verified facts;
- through the chat API: a fact from an older conversation reaches a new one, in a separate system message, and the recalled number isn't rejected; another user gets no references;
- the chat still works when embeddings are down;
- a deleted conversation is no longer retrievable.

**Results** (each suite run on its own): E3 **155 passed**, `packages/policy` **26 passed**.

## 8. Rebuild and live check

- Only E3 was rebuilt, three times (the backfill timeout, then the deletion fix). C: went from 10.0 to **9.92 GB** free, above the 9 GB limit. No prune, no `down -v`.
- **Backfill:** **69 of 69** existing messages embedded after the rebuild.
- **Live check through :8080** (project `p_9c7ae425`):
  - Conversation 1: "retiens ceci : le seuil de churn acceptable fixé par la direction est de 12 %, et le modèle doit être prêt avant le 15 janvier."
  - **New conversation, same user:** "Selon les références de votre projet : le seuil de churn acceptable fixé par la direction est de **12 %** ; la date limite de livraison du modèle est le **15 janvier**."
  - **Another user, same project:** "La direction n'a pas fixé de seuil de churn dans les données du projet…", so nothing leaked.
  - The 3 test conversations were deleted, and their embeddings went with them (0 left).
- All 6 gateway health routes returned 200.

## 9. Limits and open points

- Similarity is computed in Python over up to 2000 rows per (project, user). That is fine at this scale; pgvector would be the upgrade if conversations grow large.
- After Ollama unloads the embedding model (`keep_alive` 30 min), the first question may get no references while it reloads, because of the 10 s cap on the chat path.
- Retrieved facts can be out of date. The prompt tells the assistant to re-check project data with a tool.
