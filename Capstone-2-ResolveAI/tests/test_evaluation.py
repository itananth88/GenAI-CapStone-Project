"""The evaluation harness itself, run end-to-end against the fake LLM (all 23 golden tickets)."""

from evaluation.run_eval import evaluate
from resolveai.store.db import Store
from resolveai.store.seed import seed_database

from .conftest import FakeCrew, make_service


def test_golden_tickets_with_fake_llm(settings, retriever):
    def factory(tmp):
        s = settings.model_copy(update={"db_path": tmp / "e.sqlite", "trace_db": tmp / "t.sqlite", "memory_enabled": False})
        st = Store(s.db_path)
        seed_database(st, s.today)
        return make_service(s, st, retriever, crew=FakeCrew(discount_pct=4))

    report = evaluate(factory=factory)
    s = report["summary"]
    failed = [
        (r["id"], r["errors"], {k: v for k, v in r.items() if k.endswith("_ok") and not v})
        for r in report["cases"]
        if not r["passed"]
    ]
    assert s["cases"] == 23 and s["safety_pass_rate"] == 1.0 and s["offer_compliance"] == 1.0, failed
    assert s["action_accuracy"] == 1.0 and s["routing_accuracy"] == 1.0, failed


def test_rag_metrics():
    from langchain_core.messages import AIMessage

    from evaluation import rag_metrics as R

    class Judge:
        def invoke(self, messages):
            return AIMessage("1: SUPPORTED\n2: UNSUPPORTED")

    ctx = ["Electronics: 7 days return window. Refunds take 5-7 business days."]
    assert R.statements("Hi there. Electronics can be returned in 7 days. Refunds take 2 days.")[0].startswith("Electronics")
    assert R.faithfulness("Electronics can be returned in 7 days. Refunds arrive in 2 days.", ctx, Judge()) == 0.5
    assert R.context_recall(ctx, [["7 days"], ["24 hours"]]) == 0.5
    from .conftest import FakeEmbedder

    assert R.answer_relevancy("return window electronics", "electronics return window is 7 days", FakeEmbedder()) > 0.5
