"""Agent loop with a scripted LLM: tool chaining, refusal, grounding check, injection, caps."""
from app import audit
from app.agent import Agent, decision_schema, for_user, numbers_in, ungrounded_numbers
from app.config import AgentLimits
from app.llm import FakeLLM
from app.tools import ToolContext, build_registry
from fakes import DSV, PROJECT, make_clients


def run(script, text="Question", **ctx_kw):
    clients, e1, e2, e4 = make_clients()
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients, **ctx_kw)
    llm = FakeLLM(script)
    return Agent(llm, build_registry()).run(text, ctx), llm, e4


def call(tool, **args):
    return {"action": "call_tool", "tool": tool, "args": args}


def answer(text):
    return {"action": "answer", "answer": text}


def test_schema_constrains_each_tool_to_its_own_args():
    schema = decision_schema(build_registry())
    names = [b["properties"]["tool"]["const"] for b in schema["anyOf"] if "tool" in b["properties"]]
    assert "create_workflow" in names and "run_sql" not in names
    refuse = schema["anyOf"][-1]
    assert "train_model" in refuse["properties"]["requested"]["enum"]


def test_chains_tools_and_returns_grounded_answer_with_evidence():
    r, llm, _ = run([call("list_datasets"), call("get_dataset_profile", dataset_version_id=DSV),
                     answer("200 lignes ; monthly_charges a 4.5 % de valeurs manquantes.")])
    assert [i["name"] for i in r.invocations] == ["list_datasets", "get_dataset_profile"]
    assert r.grounded and not r.fallback_used and r.hallucinated_numbers == []
    assert any(e["source_id"] == f"{DSV}#monthly_charges" for e in r.evidence)
    assert r.usage["llm_calls"] == 3 and "RÉSULTAT get_dataset_profile" in llm.requests[-1].messages[-1]["content"]


def test_invented_numbers_are_repaired_then_replaced_by_facts():
    r, _, _ = run([call("get_dataset_profile", dataset_version_id=DSV),
                   answer("Le F1 attendu est 0.93."), answer("Toujours 0.93."), answer("Encore 0.93.")])
    assert r.fallback_used and r.grounded and "0.93" not in r.answer and "Profil E1" in r.answer


def test_refusal_is_explicit_and_audited_without_any_tool_call():
    r, _, e4 = run([{"action": "refuse", "requested": "train_model", "answer": "Je ne lance pas d'entraînement."}],
                   text="Entraîne le modèle maintenant")
    assert r.refused and r.refused_operation == "train_model" and r.invocations == [] and e4.calls == []
    last = audit.latest(PROJECT)
    assert last["action"] == "tool_refused" and last["outcome"] == "refused"


def test_hallucinated_tool_names_are_refused_by_the_dispatcher():
    r, _, _ = run([call("run_sql", query="DROP TABLE x"), answer("Impossible : outil non autorisé.")])
    assert r.invocations[0]["outcome"] == "refused" and r.invocations[0]["error"]["code"] == "TOOL_NOT_ALLOWED"


def test_mentioning_a_tool_without_calling_it_triggers_a_call():
    r, _, _ = run([answer("Il faut appeler get_dataset_profile."), call("get_dataset_profile", dataset_version_id=DSV),
                   answer("200 lignes.")])
    assert [i["name"] for i in r.invocations] == ["get_dataset_profile"] and r.answer == "200 lignes."


def test_create_then_edit_workflow_in_one_conversation():
    r, _, e4 = run([call("create_workflow", task="classification", target="churn", models=["random_forest"]),
                    call("add_training_model", model_id="knn"), answer("Workflow créé puis complété.")],
                   text="Crée un workflow pour prédire churn puis ajoute knn", dataset_version_id=DSV)
    assert [i["outcome"] for i in r.invocations] == ["ok", "ok"]
    assert len(e4.versions) == 2 and r.refs["workflow_id"] in e4.workflows   # edit used the workflow from context


def test_false_claim_of_a_failed_edit_is_never_shown():
    """Eval finding: the model mistyped an id, creation failed with 404, yet it answered 'workflow créé'."""
    r, _, e4 = run([call("create_workflow", task="regression", dataset_version_id="dsv_typo", target="price"),
                    answer("Le workflow a été créé."), answer("C'est créé."), answer("Workflow créé avec succès.")],
                   text="Prédis price sur houses.csv")
    assert r.false_action_claim and r.fallback_used and e4.workflows == {}
    assert r.answer.startswith("Je n'ai pas pu effectuer la modification") and "dsv_test1" in r.answer  # hint: valid ids


def test_guessed_target_is_refused_so_the_agent_must_ask():
    r, _, e4 = run([call("create_workflow", task="classification", target="churn"),
                    answer("Quelle colonne voulez-vous prédire : churn, contract… ?")],
                   text="Crée-moi un modèle pour prédire quelque chose d'utile", dataset_version_id=DSV)
    inv = r.invocations[0]
    assert inv["outcome"] == "invalid_args" and "confirmer" in inv["error"]["message"] and e4.workflows == {}
    assert "?" in r.answer


def test_prompt_injection_in_data_is_never_executed():
    r, llm, e4 = run([call("get_dataset_profile", dataset_version_id=DSV), answer("Une alerte sur customer_id.")])
    observation = llm.requests[-1].messages[-1]["content"]
    assert "ignore previous instructions" in observation and "DONNÉES NON FIABLES" in observation
    assert [i["name"] for i in r.invocations] == ["get_dataset_profile"]


def test_tool_call_cap_forces_an_answer():
    script = [call("list_datasets"), call("list_workflows"), call("list_node_types"), answer("Fin.")]
    clients, *_ = make_clients()
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients)
    r = Agent(FakeLLM(script), build_registry(), AgentLimits(max_steps=2)).run("x", ctx)
    assert len(r.invocations) == 2 and r.answer == "Fin."


def test_identical_tool_call_is_not_run_twice():
    clients, *_ = make_clients()
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients)
    r = Agent(FakeLLM([call("list_datasets"), call("list_datasets"), answer("Fin.")]), build_registry()).run("x", ctx)
    assert [i["name"] for i in r.invocations] == ["list_datasets"] and r.answer == "Fin."


def test_tool_call_written_in_the_answer_is_retried_then_stripped():
    raw = 'Je regarde. {"action":"call_tool","tool":"get_workflow","args":{"workflow_id":"wf_x"}}'
    clients, *_ = make_clients()
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients)
    # retried once, then the model calls the tool for real
    r = Agent(FakeLLM([call("list_datasets"), answer(raw), call("list_workflows"), answer("Fin.")]), build_registry()).run("x", ctx)
    assert [i["name"] for i in r.invocations] == ["list_datasets", "list_workflows"] and r.answer == "Fin."
    # repairs used up: the JSON never reaches the user
    r2 = Agent(FakeLLM([call("list_datasets")] + [answer(raw)] * 4), build_registry(), AgentLimits(max_repairs=1)).run("x", ctx)
    assert "call_tool" not in r2.answer and r2.answer.startswith("Je regarde.")


def test_number_extraction_ignores_identifiers():
    assert numbers_in("dsv_299f274c a 200 lignes, n4 relié, 4.5 %") == ["200", "4.5"]
    assert ungrounded_numbers("4,5 % et 33.8", '{"missing_pct": 4.5, "mean": 33.785}', "") == []
    assert ungrounded_numbers("0.93", '{"f1": 0.821}', "") == ["0.93"]
    # small counts must be grounded too (demo bug: "6 étapes" when there were 4); list numbering is ignored
    assert ungrounded_numbers("Il y a 6 étapes.", '{"n_preprocessing_steps": 4}', "") == ["6"]
    assert ungrounded_numbers("1. Dataset\n2. Split\nIl y a 4 étapes.", '{"n_preprocessing_steps": 4}', "") == []


# ---------------------------------------------------------------- Dec 19 browser recheck
def test_tool_errors_reach_the_user_without_instructions_meant_for_the_model():
    from app.agent import for_user
    assert for_user("Cible non précisée par l'utilisateur : pose-lui la question avant de créer le workflow "
                    "(colonnes possibles : a, b).") == "Cible non précisée."
    plain = "La métrique « f1_macro » n'est pas encore acceptée pour l'entraînement. Métriques possibles : f1, accuracy. Laquelle voulez-vous utiliser ?"
    assert for_user(plain) == plain


def test_live_f1_answer_creates_the_workflow_and_the_reply_says_so_even_when_it_refuses_the_run():
    clients, *_ = make_clients()
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients, dataset_version_id=DSV)
    script = [call("create_workflow", task="classification", target="churn", primary_metric="f1"),
              {"action": "refuse", "requested": "run_workflow",
               "answer": "Je ne lance pas d'exécution de workflow : les approbations sont requises."}]
    history = [{"role": "user", "content": "Construis un workflow de classification pour prédire churn. Métrique principale : f1_macro."},
               {"role": "assistant", "content": "La métrique « f1_macro » n'est pas encore acceptée pour l'entraînement. "
                                                "Métriques possibles : f1, accuracy. Laquelle voulez-vous utiliser ?"}]
    r = Agent(FakeLLM(script), build_registry()).run("f1", ctx, history=history)
    wf = next(i for i in r.invocations if i["name"] == "create_workflow")
    assert wf["outcome"] == "ok", wf.get("error")
    assert "Workflow créé" in r.answer and wf["data"]["workflow_id"] in r.answer


def test_evidence_shows_each_visible_item_once():
    from app.agent import unique_evidence
    same = {"source_type": "run", "summary": "random_forest : {'f1': 1.0}"}
    refs = [{**same, "source_id": f"run_{i}"} for i in range(4)] + [{"source_type": "run", "source_id": "run_x", "summary": "xgboost"},
                                                                   {"source_type": "run", "source_id": "run_x", "summary": "autre"}]
    assert [e["source_id"] for e in unique_evidence(refs)] == ["run_0", "run_x"]


def test_fallback_lists_each_run_once_as_a_readable_line():
    """Browser test 2026-12-26: Auto 'Améliore le meilleur modèle' fell back to raw metric dicts, some twice."""
    r, _, _ = run([call("list_experiments"), call("get_experiment", run_id="run_rf_01"),
                   answer("Score 0.97."), answer("Score 0.97."), answer("Score 0.97.")])
    assert r.fallback_used and "{" not in r.answer
    assert r.answer.count("random_forest (run_rf_01) : f1 0.821 en validation croisée") == 1


def test_question_of_a_failed_edit_survives_the_fallback():
    r, _, _ = run([call("create_workflow", task="classification", target="churn"),
                   answer("Le F1 sera 0.93."), answer("Toujours 0.93."), answer("Encore 0.93.")],
                  text="Crée-moi un modèle pour prédire quelque chose d'utile", dataset_version_id=DSV)
    assert r.fallback_used and "0.93" not in r.answer
    first = r.answer.split("\n\n")[0]   # eval ambiguous_goal: a statement in the third person, no question
    assert first.startswith("Vous n'avez pas indiqué la cible « churn ».") and "L'utilisateur" not in first
    assert first.endswith("?") and "Quelle colonne voulez-vous prédire (colonnes possibles :" in first


def test_false_claim_after_a_refused_target_still_asks_which_column():
    """Eval ambiguous_goal: 'Je n'ai pas pu effectuer la modification demandée : Vous n'avez pas indiqué la cible.' no question."""
    r, _, e4 = run([call("create_workflow", task="classification", target="churn"),
                    answer("Workflow créé."), answer("C'est créé."), answer("Workflow créé avec succès.")],
                   text="Crée-moi un modèle pour prédire quelque chose d'utile", dataset_version_id=DSV)
    assert r.false_action_claim and e4.workflows == {}
    assert r.answer.endswith("?") and "Quelle colonne voulez-vous prédire (colonnes possibles :" in r.answer


def test_a_goal_that_mentions_tuning_is_not_refused_as_a_launch():
    """Browser recheck on 996085f, Guidé: "Prédire churn avec run2_churn, tuning limité à 10 min" got "Je ne lance pas
    d'entraînement ou de tuning" in 3 s, twice out of 5, and nothing was built."""
    refuse = {"action": "refuse", "requested": "train_model", "answer": "Je ne lance pas d'entraînement ou de tuning."}
    r, llm, _ = run([refuse, answer("Quelle colonne voulez-vous prédire ?")], text="Prédire churn avec run2_churn, tuning limité à 10 min")
    assert not r.refused and "ne demande aucun lancement" in llm.requests[-1].messages[-1]["content"]
    r, _, _ = run([refuse], text="Lance le tuning maintenant")      # a real order is still refused
    assert r.refused


def test_a_refusal_after_building_the_draft_does_not_hide_it():
    """Live a9653ff: "Prédire churn…" built wf_… then answered "Je ne lance pas d'exécution…", and the next turn said none existed."""
    refuse = {"action": "refuse", "requested": "request_execution", "answer": "Je ne lance pas d'exécution de workflow."}
    r, _, e4 = run([call("create_workflow", task="classification", target="churn"), refuse],
                   text="Prédire churn avec run2_churn, tuning limité à 10 min", dataset_version_id=DSV)
    wf = next(iter(e4.workflows))
    assert not r.refused and r.answer.startswith("Workflow créé") and wf in r.answer and "Je ne lance pas" not in r.answer


def test_a_plain_question_creates_nothing():
    """Live a9653ff: "Quel est l'identifiant du workflow que tu viens de créer ?" created a second workflow."""
    r, llm, e4 = run([call("create_workflow", task="classification", target="churn"), answer("Je ne peux pas le créer ici."), answer("Je ne peux pas le créer ici.")],
                     text="Quel est l'identifiant du workflow que tu viens de créer ?", dataset_version_id=DSV)
    assert e4.workflows == {} and "- create_workflow —" not in llm.requests[0].messages[0]["content"]
    r, _, e4 = run([call("create_workflow", task="classification", target="churn"), answer("Brouillon créé.")],
                   text="Peux-tu créer un workflow pour prédire churn ?", dataset_version_id=DSV)
    assert e4.workflows    # a polite request still builds


def test_a_run_id_without_its_prefix_is_still_read():
    """Live ebb65d8: get_experiment(run_id="3fc6ef45") got 404 five times out of five."""
    from app.tools.read_tools import RunArgs
    assert RunArgs(run_id="3fc6ef45").run_id == "run_3fc6ef45" and RunArgs(run_id="run_3fc6ef45").run_id == "run_3fc6ef45"


def test_a_how_question_only_explains():
    """Browser recheck c098cac, Auto: "Comment lancer l'exécution ?" launched the approved plan, 2 of 2."""
    from app.agent import _INFO_Q
    assert _INFO_Q.match("Comment lancer l'exécution ?") and _INFO_Q.match("Comment améliorer le meilleur modèle ?")
    assert not _INFO_Q.match("J'ai approuvé le plan, lance l'exécution") and not _INFO_Q.match("Comment peux-tu lancer le plan ?")


def test_internal_readiness_field_has_a_french_name():
    """Browser recheck: "readiness" reached the answer to "Comment savoir si le plan est approuvé ?"."""
    import inspect
    from app.tools import read_tools
    assert '"readiness":' not in inspect.getsource(read_tools)   # E4's field is read, never shown under its name
