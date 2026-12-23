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
