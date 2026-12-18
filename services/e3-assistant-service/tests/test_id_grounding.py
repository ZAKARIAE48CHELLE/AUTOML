"""Every identifier the assistant shows must come from a tool result, the conversation or the page context."""
from app.agent import Agent, ids_in, ungrounded_ids
from app.llm import FakeLLM
from app.tools import ToolContext, build_registry
from fakes import DSV, PROJECT, make_clients

# Exact sentence from docs/assistant-demo-new-churn.html (step 4): the spec id was never returned by a tool.
DEMO_SPEC = ("**Enregistrement :** la spécification a été enregistrée sous l'identifiant spec_123456 (simulé) "
             "et est immuable.")


def run(script, text="Question", history=None, **ctx_kw):
    clients, *_ = make_clients()
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients, **ctx_kw)
    llm = FakeLLM(script)
    return Agent(llm, build_registry()).run(text, ctx, history), llm


def call(tool, **args):
    return {"action": "call_tool", "tool": tool, "args": args}


def answer(text):
    return {"action": "answer", "answer": text}


def test_id_extraction_keeps_ids_and_skips_field_names_and_columns():
    text = ("spec_123456, anova_tenure_months, wf_67292bc5, `exec_03214890`, custom_ref_prefix ; "
            "p_value, model_id, test_ratio, split_spec, tenure_months, random_forest")
    assert ids_in(text) == ["spec_123456", "anova_tenure_months", "wf_67292bc5", "exec_03214890", "custom_ref_prefix"]


def test_ungrounded_ids_accepts_what_a_tool_returned():
    assert ungrounded_ids("Workflow wf_abc123 créé, spec prep_5eacb6c6.", '{"id": "wf_abc123"}') == ["prep_5eacb6c6"]


def test_demo_spec_123456_is_repaired_then_replaced_by_a_question():
    r, llm = run([call("get_dataset_profile", dataset_version_id=DSV),
                  answer(DEMO_SPEC), answer(DEMO_SPEC), answer(DEMO_SPEC)])
    assert r.hallucinated_ids == ["spec_123456"] and r.fallback_used
    assert "spec_123456 (simulé)" not in r.answer and "Pouvez-vous préciser" in r.answer
    assert "Profil E1" in r.answer   # the verified facts are still shown
    repairs = [m["content"] for m in llm.requests[-1].messages if "identifiants ne proviennent" in m["content"]]
    assert len(repairs) == 2 and "spec_123456" in repairs[0]


def test_invented_stat_test_id_is_rejected():
    r, _ = run([answer("Résultat du test anova_tenure_months : voir ci-dessus."),
                answer("anova_tenure_months"), answer("anova_tenure_months")],
               text="Fais un test ANOVA de tenure_months selon contract_type")
    assert r.hallucinated_ids == ["anova_tenure_months"] and "Pouvez-vous préciser" in r.answer


def test_model_corrects_itself_after_one_reask():
    r, _ = run([call("get_dataset_profile", dataset_version_id=DSV),
                answer("Enregistré sous spec_123456."), answer(f"Le profil de {DSV} est disponible.")])
    assert r.grounded and not r.fallback_used and r.answer == f"Le profil de {DSV} est disponible."


def test_ids_from_the_tool_result_the_page_or_earlier_messages_are_accepted():
    r, _ = run([call("get_dataset_profile", dataset_version_id=DSV), answer(f"Profil de {DSV}.")])
    assert r.grounded and r.hallucinated_ids == []
    r, _ = run([answer("L'exécution exec_42abcd est ouverte.")], execution_id="exec_42abcd")
    assert r.hallucinated_ids == [] and not r.fallback_used
    r, _ = run([answer("Je reprends le workflow wf_old123.")],
               history=[{"role": "assistant", "content": "Workflow wf_old123 créé."}])
    assert r.hallucinated_ids == [] and not r.fallback_used
