"""What the user reads: no internal tool names, no shouted prompt words, no promise that an approved plan starts by
itself, and the user's language (browser test 2026-12-26)."""
from __future__ import annotations

import re
from typing import Iterable

_EN = re.compile(r"\b(the|what|which|how|why|is|are|my|your|please|can|could|should|best|model|train|dataset|show|explain|"
                 r"improve|create|run|with|for|and|of)\b", re.IGNORECASE)
_FR = re.compile(r"\b(le|la|les|des|un|une|est|mon|ma|mes|quel|quelle|comment|pourquoi|avec|pour|et|du|de|crée|explique|"
                 r"améliore|meilleur|modèle)\b", re.IGNORECASE)


def is_english(text: str) -> bool:
    """A message written in English (more English than French function words, at least 3)."""
    en, fr = len(_EN.findall(text or "")), len(_FR.findall(text or ""))
    return en >= 3 and en > 2 * fr


def is_french(text: str) -> bool:
    en, fr = len(_EN.findall(text or "")), len(_FR.findall(text or ""))
    return fr >= 3 and fr > en


LANGUAGE_NOTE = ("The user writes in English: write your whole answer in English (tool results stay as they are; keep ids, "
                 "column names and metric ids unchanged).")

_PLAIN = {"request_execution": "le lancement de l'exécution", "propose_auto_plan": "le plan Auto",
          "derive_tuning_version": "la version de tuning", "create_workflow": "la création du workflow",
          "get_execution": "le détail de l'exécution", "list_experiments": "la liste des expériences",
          "get_experiment": "le détail du run"}
_SHOUTED = re.compile(r"\b(JAMAIS|TOUJOURS|AUCUNE?|RIEN|SEULEMENT|NEVER|ALWAYS)\b")
# "une fois approuvé, je relancerai…", "démarrera automatiquement", "dès l'approbation, l'exécution…"
_AUTO_START = re.compile(r"[^.!?\n]*(?:(?:démarr|lanc|relanc|exécut|start|run)\w*\s+(?:automatiquement|tout seul|toute seule|"
                         r"d'elle-même|de lui-même|automatically|by itself)|une fois (?:le plan )?(?:approuvé|validé)e?s?[^.!?\n]*"
                         r"\b(?:je|j'|il|elle|l'exécution|le plan)\s*(?:re)?(?:lancer|démarrer|exécuter)\w*|dès (?:son |l')?"
                         r"approbation[^.!?\n]*(?:lanc|démarr|exécut)\w*|once (?:it is |the plan is )?approved[^.!?\n]*"
                         r"\b(?:i will|it will)\b[^.!?\n]*)[^.!?\n]*[.!?]?", re.IGNORECASE)
NO_AUTO_START = {"fr": "Une fois le plan approuvé, rien ne démarre tout seul : lancez-le depuis le Studio (bouton Lancer) "
                       "ou redemandez-moi de le lancer.",
                 "en": "Once the plan is approved, nothing starts by itself: run it from the Studio (Run button) or ask "
                       "me again to run it."}


def plain_answer(answer: str, tool_names: Iterable[str], english: bool = False) -> str:
    out = answer or ""
    for name in sorted(set(tool_names), key=len, reverse=True):
        out = re.sub(rf"`?\b{re.escape(name)}\b`?", _PLAIN.get(name, "une action interne") if not english else
                     name.replace("_", " "), out)
    out = _SHOUTED.sub(lambda m: m.group(0).lower(), out)
    if _AUTO_START.search(out):
        out = _AUTO_START.sub("", out).strip()
        out = (out + "\n\n" if out else "") + NO_AUTO_START["en" if english else "fr"]
    return re.sub(r"\n{3,}", "\n\n", out).strip()


# "Je veux un bon modèle": no problem type, no column. Same question as the goal form (POST /assistant/goals/parse).
_WANTS_MODEL = re.compile(r"\b(je veux|je voudrais|j'ai besoin d'|il me faut|i want|i need)\b[^.?!]{0,40}\b(mod[eè]le|model)\b",
                          re.IGNORECASE)
_NAMES_GOAL = re.compile(r"pr[ée]di|predict|estim|classer|cible|colonne|target|column", re.IGNORECASE)
VAGUE_GOAL_QUESTION = {
    "fr": "Que voulez-vous faire : prédire une colonne (laquelle ?) ou regrouper les lignes en groupes similaires (clustering) ?",
    "en": "What do you want to do: predict a column (which one?) or group similar rows together (clustering)?"}


def is_vague_goal(text: str, task: str | None) -> bool:
    """A wish for "a good model" that names no problem type and no column to predict."""
    return bool(_WANTS_MODEL.search(text or "")) and not task and not _NAMES_GOAL.search(text or "")
