"""What the user reads (browser test 2026-12-26)."""
from app.agent import Agent
from app.llm import FakeLLM
from app.tools import ToolContext, build_registry
from app.wording import is_english, plain_answer
from fakes import PROJECT, make_clients

TOOLS = build_registry().names()


def test_internal_words_are_replaced_by_plain_ones():
    live = ("Une fois approuvé, je relancerai l'exécution via `request_execution`. Je ne lance JAMAIS d'entraînement "
            "moi-même ; le plan propose_auto_plan est prêt.")
    out = plain_answer(live, TOOLS)
    assert "request_execution" not in out and "propose_auto_plan" not in out and "JAMAIS" not in out and "jamais" in out
    assert "je relancerai" not in out and out.endswith("ou redemandez-moi de le lancer.")


def test_a_plan_that_says_it_will_start_by_itself_is_corrected():
    out = plain_answer("Le plan est prêt. Il démarrera automatiquement dès votre approbation.", TOOLS)
    assert out.startswith("Le plan est prêt.") and "automatiquement" not in out and "rien ne démarre tout seul" in out


def test_language_is_detected():
    assert is_english("Which model is the best for my dataset and how can I improve it?")
    assert not is_english("Quel est le meilleur modèle pour mon dataset ?")


def test_an_english_question_gets_the_english_instruction():
    clients, *_ = make_clients()
    llm = FakeLLM([{"action": "answer", "answer": "Approve the plan in the Studio. Once approved, it will start automatically."}])
    r = Agent(llm, build_registry()).run("Can you explain how the approval of my plan works?", ToolContext(project_id=PROJECT, mode="guided", clients=clients))
    assert r.answer.startswith("Approve the plan in the Studio.") and "nothing starts by itself" in r.answer
    assert any("writes in English" in m["content"] for m in llm.requests[0].messages if m["role"] == "system")


def test_a_french_answer_to_an_english_question_is_asked_again_in_english():
    """Live 2026-12-26: 'What is the best run in this project and why?' got a French answer despite the note."""
    clients, *_ = make_clients()
    llm = FakeLLM([{"action": "answer", "answer": "Le meilleur run est celui avec la plus haute exactitude sur le test."},
                   {"action": "answer", "answer": "The best run is the one with the highest accuracy on the test set."}])
    r = Agent(llm, build_registry()).run("What is the best run in this project and why?", ToolContext(project_id=PROJECT, mode="guided", clients=clients))
    assert r.answer.startswith("The best run is")
    assert any("in English" in m["content"] for m in llm.requests[-1].messages if m["role"] == "user")
