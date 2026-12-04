"""Declaration schemas, one per E. Inputs are validated here; outputs are built in main.py (secrets never leave)."""
import ast
import re
from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from .contracts import contracts

SLUG = r"^[a-z][a-z0-9_]{1,39}$"
NAME = r"^[a-z][a-z0-9_]{0,39}$"  # params and ports (k, x...)
TASKS = set(contracts.TASKS)
PORT_TYPES = sorted({p["type"] for n in contracts.NODE_TYPES for p in n["input_ports"] + n["output_ports"]})
MAX_CODE = 100_000


def _tasks(v: List[str]) -> List[str]:
    bad = [t for t in v if t not in TASKS]
    if bad:
        raise ValueError(f"Types de pipeline inconnus : {', '.join(bad)} (possibles : {', '.join(sorted(TASKS))}).")
    return v


class Param(BaseModel):
    """A hyperparameter (E2 model) or a parameter (E4 component) → one JSON-schema property."""
    name: str = Field(pattern=NAME)
    type: Literal["integer", "number", "string", "boolean"]
    title: Optional[str] = Field(None, max_length=120)
    default: Optional[Union[bool, int, float, str]] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: Optional[List[Union[int, float, str]]] = Field(None, max_length=50)

    @model_validator(mode="after")
    def _coherent(self) -> "Param":
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError(f"{self.name} : minimum > maximum.")
        if self.choices and self.default is not None and self.default not in self.choices:
            raise ValueError(f"{self.name} : la valeur par défaut doit faire partie des choix.")
        return self


def params_schema(params: List[Param]) -> dict:
    props = {}
    for p in params:
        prop: dict = {"type": p.type, "title": p.title or p.name}
        for k in ("default", "minimum", "maximum"):
            if getattr(p, k) is not None:
                prop[k] = getattr(p, k)
        if p.choices:
            prop["enum"] = p.choices
        props[p.name] = prop
    return {"type": "object", "properties": props}


# ------------------------------------------------------------------ E1
class TestDecl(BaseModel):
    id: str = Field(pattern=SLUG)
    name: str = Field(min_length=1, max_length=120)
    formula: str = Field(min_length=1, max_length=2000, description="LaTeX")
    description: Optional[str] = Field(None, max_length=2000)
    category: Optional[str] = Field(None, max_length=60)


# ------------------------------------------------------------------ E2
class ModelDecl(BaseModel):
    id: str = Field(pattern=SLUG)
    label: str = Field(min_length=1, max_length=120)
    family: str = Field("Personnalisé", max_length=60)
    task: List[str] = Field(min_length=1)
    hyperparameters: List[Param] = Field(default_factory=list, max_length=40)
    dependencies: List[str] = Field(default_factory=list, max_length=20)

    @field_validator("task")
    @classmethod
    def _known_tasks(cls, v: List[str]) -> List[str]:
        return _tasks(v)

    @field_validator("dependencies")
    @classmethod
    def _deps(cls, v: List[str]) -> List[str]:
        bad = [d for d in v if not re.fullmatch(r"[A-Za-z0-9_.\-]+([<>=!~]=?[A-Za-z0-9_.*\-]+)?", d)]
        if bad:
            raise ValueError(f"Dépendances invalides : {', '.join(bad)} (format pip, ex. xgboost>=2.0).")
        return v


class MetricDecl(BaseModel):
    id: str = Field(pattern=SLUG)
    label: str = Field(min_length=1, max_length=120)
    task: List[str] = Field(min_length=1)
    direction: Literal["maximize", "minimize"]
    formula: Optional[str] = Field(None, max_length=2000, description="LaTeX, optionnel")

    @field_validator("task")
    @classmethod
    def _known_tasks(cls, v: List[str]) -> List[str]:
        return _tasks(v)


# ------------------------------------------------------------------ E3
class LlmProviderDecl(BaseModel):
    id: str = Field(pattern=SLUG)
    name: str = Field(min_length=1, max_length=120)
    kind: Literal["openai", "anthropic", "mistral", "ollama", "other"]
    base_url: Optional[str] = Field(None, max_length=300, pattern=r"^https?://[^\s]+$")
    model: str = Field(min_length=1, max_length=120)
    # Write-only: omitted or null keeps the stored key, "" removes it. Never returned by the API.
    api_key: Optional[str] = Field(None, max_length=500)

    @model_validator(mode="after")
    def _url_for_local(self) -> "LlmProviderDecl":
        if self.kind in ("ollama", "other") and not self.base_url:
            raise ValueError("base_url est obligatoire pour Ollama et les fournisseurs « other » (ex. http://ollama:11434).")
        return self


# ------------------------------------------------------------------ E4
class Port(BaseModel):
    name: str = Field(pattern=NAME)
    type: str
    multiple: bool = False

    @field_validator("type")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in PORT_TYPES:
            raise ValueError(f"Type de port inconnu « {v} » (possibles : {', '.join(PORT_TYPES)}).")
        return v


class ComponentDecl(BaseModel):
    id: str = Field(pattern=SLUG)
    label: str = Field(min_length=1, max_length=80)
    description: Optional[str] = Field(None, max_length=1000)
    input_ports: List[Port] = Field(default_factory=list, max_length=8)
    output_ports: List[Port] = Field(min_length=1, max_length=8)
    params: List[Param] = Field(default_factory=list, max_length=30)
    code: str = Field(min_length=1, max_length=MAX_CODE)

    @field_validator("code")
    @classmethod
    def _defines_run(cls, v: str) -> str:
        """Parsed, never executed here: it must define run(inputs, params)."""
        try:
            tree = ast.parse(v)
        except SyntaxError as e:
            raise ValueError(f"Code Python invalide (ligne {e.lineno}) : {e.msg}.") from e
        fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run"), None)
        if fn is None or len(fn.args.args) != 2:
            raise ValueError("Le code doit définir une fonction de premier niveau run(inputs, params) qui renvoie un dict {port_de_sortie: valeur}.")
        return v

    @model_validator(mode="after")
    def _unique_ports(self) -> "ComponentDecl":
        for side in ("input_ports", "output_ports"):
            names = [p.name for p in getattr(self, side)]
            if len(names) != len(set(names)):
                raise ValueError(f"Noms de ports en double dans {side}.")
        return self


class ComponentTestRequest(BaseModel):
    inputs: dict = Field(default_factory=dict)
    params: dict = Field(default_factory=dict)


KINDS = {"tests": TestDecl, "models": ModelDecl, "metrics": MetricDecl, "llm-providers": LlmProviderDecl,
         "components": ComponentDecl}
BUILTIN_IDS = {"models": set(contracts.MODEL_BY_ID), "metrics": set(contracts.METRICS)}
