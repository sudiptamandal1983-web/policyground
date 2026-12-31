import math

import pytest

from policyground.eval.dataset import load_golden
from policyground.eval.metrics import abstention_pr, score_item
from policyground.eval.runner import DEFAULT_GOLDEN, gate
from policyground.eval.stats import cohen_kappa, mean_ci, paired_bootstrap


def test_golden_set_is_valid():
    items = load_golden(DEFAULT_GOLDEN)
    assert len(items) >= 20
    assert any(not i.answerable for i in items) and any(i.category == "version" for i in items)


def test_mean_ci_contains_mean():
    m, lo, hi = mean_ci([0, 1, 1, 1, 0, 1, 1, 1])
    assert lo <= m <= hi and math.isclose(m, 0.75)


def test_paired_bootstrap_detects_clear_improvement():
    a, b = [0] * 30, [1] * 25 + [0] * 5
    d = paired_bootstrap(a, b)
    assert d["low"] > 0 and d["p_not_better"] < 0.01


def test_cohen_kappa():
    assert cohen_kappa(["y", "n", "y", "n"], ["y", "n", "y", "n"]) == 1.0
    assert cohen_kappa(["y", "y", "n", "n"], ["y", "n", "y", "n"]) == pytest.approx(0.0)


def test_gate_reports_breaches():
    summary = {"recall_at_k": {"value": 0.8}, "leaks": {"value": 1}}
    breaches = gate(summary, {"recall_at_k": {"min": 0.9}, "leaks": {"max": 0}})
    assert len(breaches) == 2


def test_scoring_version_item(assistant):
    item = next(i for i in load_golden(DEFAULT_GOLDEN) if i.id == "v01")
    s = score_item(item, assistant.ask(item.question, as_of=item.as_of))
    assert s.cited_version_correct == 1.0 and s.correct == 1.0 and s.recall_at_k == 1.0


def test_abstention_pr_counts(assistant):
    items = [i for i in load_golden(DEFAULT_GOLDEN) if i.category in ("unanswerable", "factual")]
    scores = [score_item(i, assistant.ask(i.question, as_of=i.as_of)) for i in items]
    p, r = abstention_pr(scores)
    assert 0 <= p <= 1 and 0 <= r <= 1


def test_number_formats_match_in_must_include():
    from policyground.eval.metrics import _norm

    assert _norm("75,000") in _norm("more than EUR 75 000")
    assert _norm("1%") in _norm("may not exceed 1 % of the amount")


def test_real_golden_refs_exist_in_real_corpus():
    """Every gold_ref in the real golden set must be a section the splitter actually produces."""
    from pathlib import Path

    from policyground.eval.dataset import load_golden
    from policyground.ingest.chunking import chunk_corpus
    from policyground.ingest.parse import load_corpus

    root = Path(__file__).resolve().parents[1]
    corpus = root / "data" / "corpus_real"
    if not any(corpus.glob("*.pdf")):
        import pytest
        pytest.skip("real PDFs not downloaded")
    refs = {c.ref for c in chunk_corpus(load_corpus(corpus))}
    missing = [(it.id, r) for it in load_golden(root / "data" / "golden" / "golden_real_v0.jsonl")
               for r in it.gold_refs if r not in refs]
    assert not missing, f"gold_refs not found in corpus_real: {missing}"


def test_informed_decline_patterns():
    from policyground.eval.metrics import informed_decline

    assert informed_decline("The EBA guidelines do not specify a numerical maximum LTV.")
    assert informed_decline("The sources specify no number of arrears days.")
    assert informed_decline("The sources set no exact maximum number of offers.")
    assert not informed_decline("The consumer may withdraw within 14 calendar days.")


def test_parse_judgement_and_scores():
    from policyground.eval.judge import faithfulness_score, parse_judgement, rubric_score

    j = parse_judgement('{"verdict": "partially_supported", "unsupported_claims": ["x"], '
                        '"rubric_met": [true, false, true]}', 3)
    assert faithfulness_score(j) == 0.5 and abs(rubric_score(j, 3) - 2 / 3) < 1e-9
    bad = parse_judgement("not json", 2)
    assert bad["verdict"] == "judge_error" and faithfulness_score(bad) is None
    assert rubric_score(bad, 2) is None


def test_norm_hyphen_matches_space():
    from policyground.eval.metrics import _norm

    assert _norm("human intervention") in _norm("CCD grants human-intervention rights")


def test_judge_all_fills_scores(monkeypatch, assistant):
    from policyground.eval import judge as judge_mod
    from policyground.eval import runner
    from policyground.eval.dataset import load_golden

    class FakeJudge:
        judge_id = "fake-judge"

        def __init__(self, settings):
            pass

        def judge(self, ans, question="", rubric=None):
            return {"verdict": "supported", "unsupported_claims": [], "rubric_met": [True] * len(rubric or [])}

    monkeypatch.setattr(judge_mod, "FaithfulnessJudge", FakeJudge)
    items = load_golden(runner.DEFAULT_GOLDEN)[:6]
    scores, answers = runner.run(assistant, items)
    judgements, jid = runner.judge_all(None, items, scores, answers)
    assert jid == "fake-judge"
    assert all(s.faithfulness == 1.0 for s, a in zip(scores, answers, strict=True) if not a.abstained)
    assert "faithfulness" in runner.summarise(scores)


def test_answer_records_carry_what_labelling_needs(assistant):
    from policyground.eval import runner
    from policyground.eval.dataset import load_golden

    items = load_golden(runner.DEFAULT_GOLDEN)[:4]
    _, answers = runner.run(assistant, items)
    rows = runner.answer_records(items, answers)
    assert {"id", "question", "answer", "answer_sha", "sources", "abstained"} <= set(rows[0])
    assert rows[0]["answer_sha"] == runner.answer_sha(answers[0].text)


def test_judge_prompts_registered():
    from policyground.eval.judge import JUDGE_PROMPTS

    v3 = JUDGE_PROMPTS["faithfulness-rubric-v3"]
    assert "condition" in v3 and "rubric_met" in v3 and "residential immovable property" in v3


def test_judge_prompt_v4_registered():
    from policyground.eval.judge import JUDGE_PROMPTS

    v4 = JUDGE_PROMPTS["faithfulness-rubric-v4"]
    assert "SITUATION IN THE" in v4 and "Do NOT count" in v4
