"""What the *assistant itself* may do, per operation class and project mode.

This is E3's own gate before any tool call; E4 remains the only enforcement point for executions
(packages/policy, WP2, will host the full classes × modes matrix used by E4).

- L0 (read) and L1 (light, deterministic: profiling, recommendations, draft workflow versions,
  validation) are allowed in every mode and always logged. A draft version executes nothing.
- L2 (training, tuning, registration) and L3 (final test, promotion, data export) are never run by the
  assistant: they go through an approved execution launched in E4. No such tool is even registered.
"""
from dataclasses import dataclass
from typing import Literal

OpClass = Literal["L0", "L1", "L2", "L3"]
MODES = ("auto", "guided", "expert")


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


def assistant_may(op_class: str, mode: str) -> Decision:
    if mode not in MODES:
        return Decision(False, f"Mode inconnu « {mode} ».")
    if op_class == "L0":
        return Decision(True, "Lecture : libre dans tous les modes.")
    if op_class == "L1":
        return Decision(True, f"Calcul léger ou brouillon de workflow : autorisé et journalisé (mode {mode}).")
    if op_class == "L2":
        return Decision(False, "Opération coûteuse (L2) : exécution approuvée dans E4 requise, jamais lancée par l'assistant.")
    if op_class == "L3":
        return Decision(False, "Action engageante (L3) : approbation individuelle explicite dans E4 requise.")
    return Decision(False, f"Classe d'opération inconnue « {op_class} ».")
