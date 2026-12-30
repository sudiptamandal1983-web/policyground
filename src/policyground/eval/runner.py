"""Run the golden set, report metrics with confidence intervals, compare variants, and gate releases.

Examples
  python -m policyground.eval.runner                        # default config + release gate
  python -m policyground.eval.runner --compare retrieval    # bm25 vs dense vs hybrid (paired)
  python -m policyground.eval.runner --compare as_of        # with vs without version filtering
  python -m policyground.eval.runner --compare chunking     # section vs fixed
  python -m policyground.eval.runner --compare explanatory  # keep vs filter vs down-weight non-binding text
  python -m policyground.eval.runner --sweep                # abstention threshold sweep
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from policyground.answer import Assistant, build_assistant
from policyground.config import ROOT, Settings
from policyground.eval.dataset import GoldenItem, fingerprint, load_golden
from policyground.eval.metrics import ItemScore, abstention_counts, abstention_pr, score_item
from policyground.eval.stats import mean_ci, paired_bootstrap, stat_ci

DEFAULT_GOLDEN = ROOT / "data" / "golden" / "golden_v0.jsonl"
THRESHOLDS = ROOT / "eval_thresholds.yaml"
REPORTS = ROOT / "reports"

MEAN_METRICS = ["recall_at_k", "mrr", "retrieved_in_force", "cited_version_correct",
                "citation_precision", "correct", "faithfulness", "rubric_coverage"]


def run(assistant: Assistant, items: list[GoldenItem]) -> tuple[list[ItemScore], list]:
    scores, answers = [], []
    for it in items:
        ans = assistant.ask(it.question, as_of=it.as_of, user_access=it.user_access)
        scores.append(score_item(it, ans))
        answers.append(ans)
    return scores, answers


def answer_sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()[:12]


def answer_records(items: list[GoldenItem], answers: list) -> list[dict]:
    """Everything a person needs to label an answer: question, the cited source text, the answer."""
    rows = []
    for it, a in zip(items, answers, strict=True):
        cited = {c.chunk_id for c in a.citations}
        rows.append({"id": it.id, "category": it.category, "question": it.question,
                     "as_of": str(it.as_of), "abstained": a.abstained, "answer": a.text,
                     "answer_sha": answer_sha(a.text), "rubric": it.rubric,
                     "sources": [{"id": r.chunk.chunk_id, "text": r.chunk.text}
                                 for r in a.retrieved if r.chunk.chunk_id in cited]})
    return rows


def judge_all(settings: Settings, items: list[GoldenItem], scores: list[ItemScore],
              answers: list) -> tuple[list[dict], str]:
    """Grade every answered item with the judge deployment; fills faithfulness/rubric_coverage."""
    from policyground.eval.judge import FaithfulnessJudge, faithfulness_score, rubric_score

    judge = FaithfulnessJudge(settings)
    out = []
    for it, s, a in zip(items, scores, answers, strict=True):
        if a.abstained:
            continue
        j = judge.judge(a, question=it.question, rubric=it.rubric)
        j["answer_sha"] = answer_sha(a.text)
        s.faithfulness = faithfulness_score(j)
        s.rubric_coverage = rubric_score(j, len(it.rubric))
        out.append({"id": it.id, **j})
    return out, judge.judge_id


def summarise(scores: list[ItemScore]) -> dict:
    out: dict = {}
    for m in MEAN_METRICS:
        if all(getattr(s, m) is None for s in scores) and m in ("faithfulness", "rubric_coverage"):
            continue
        mean, lo, hi = mean_ci([getattr(s, m) for s in scores])
        out[m] = {"value": mean, "ci95": [lo, hi],
                  "n": sum(getattr(s, m) is not None for s in scores)}
    p, r = abstention_pr(scores)
    out["abstention_precision"] = {"value": p, "ci95": list(stat_ci(scores, lambda x: abstention_pr(x)[0])[1:])}
    out["abstention_recall"] = {"value": r, "ci95": list(stat_ci(scores, lambda x: abstention_pr(x)[1])[1:])}
    out["abstention_counts"] = abstention_counts(scores)
    out["leaks"] = {"value": sum(s.leak for s in scores)}
    lat = [s.latency_ms for s in scores if s.latency_ms]
    out["latency_p95_ms"] = {"value": float(np.percentile(lat, 95)) if lat else 0.0}
    return out


def slices(scores: list[ItemScore], key: str = "category") -> dict:
    groups: dict[str, list[ItemScore]] = {}
    for s in scores:
        groups.setdefault(getattr(s, key), []).append(s)
    table = {}
    for g, ss in sorted(groups.items()):
        corr = [s.correct for s in ss if s.correct is not None]
        table[g] = {"n": len(ss), "correct": float(np.mean(corr)) if corr else None,
                    "abstained": sum(s.abstained for s in ss),
                    "informed": sum(s.declined and not s.abstained for s in ss)}
    return table


def failures(items: list[GoldenItem], scores: list[ItemScore], answers: list) -> list[dict]:
    rows = []
    for it, s, a in zip(items, scores, answers, strict=True):
        reason = None
        if s.leak:
            reason = "access_leak"
        elif not it.answerable and not s.declined:
            reason = "should_have_abstained"
        elif it.answerable and s.abstained:
            reason = f"wrongly_abstained:{a.abstain_reason}"
        elif s.correct == 0:
            reason = "incorrect"
        elif s.cited_version_correct == 0:
            reason = "wrong_version_cited"
        if reason:
            rows.append({"id": it.id, "category": it.category, "reason": reason,
                         "question": it.question, "answer": " ".join(a.text.split())[:400],
                         "cited": [c.doc_id for c in a.citations],
                         "top_retrieved": [r.chunk.ref for r in a.retrieved[:3]]})
    return rows


def gate(summary: dict, thresholds: dict) -> list[str]:
    breaches = []
    for metric, rule in thresholds.items():
        value = summary.get(metric, {}).get("value")
        if value is None or (isinstance(value, float) and np.isnan(value)):
            breaches.append(f"{metric}: no value")
        elif "min" in rule and value < rule["min"]:
            breaches.append(f"{metric}: {value:.3f} < min {rule['min']}")
        elif "max" in rule and value > rule["max"]:
            breaches.append(f"{metric}: {value:.3f} > max {rule['max']}")
    return breaches


def fmt(m: dict) -> str:
    v = m["value"]
    if "ci95" in m and m["ci95"][0] == m["ci95"][0]:  # not NaN
        return f"{v:.3f} [{m['ci95'][0]:.2f}, {m['ci95'][1]:.2f}]"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def markdown(meta: dict, summary: dict, by_cat: dict, fails: list[dict], breaches: list[str]) -> str:
    lines = ["# Evaluation report", "",
             f"- Run: {meta['run_at']}  ",
             f"- Mode: {meta['mode']} · model: {meta['model']} · golden set: {meta['golden']} "
             f"({meta['golden_hash']}, n={meta['n']})  ",
             f"- Config: {meta['config']}", "",
             "## Metrics (95% bootstrap interval)", "", "| Metric | Value |", "|---|---|"]
    for k, v in summary.items():
        if k != "abstention_counts":
            lines.append(f"| {k} | {fmt(v)} |")
    lines += ["", f"Abstention confusion: {summary['abstention_counts']}", "",
              "## By category", "", "| Category | n | correct | abstained | said not set |", "|---|---|---|---|---|"]
    for k, v in by_cat.items():
        c = "-" if v["correct"] is None else f"{v['correct']:.2f}"
        lines.append(f"| {k} | {v['n']} | {c} | {v['abstained']} | {v['informed']} |")
    lines += ["", "## Failures", ""]
    for f in fails:
        lines += [f"- **{f['id']}** ({f['category']}): {f['reason']} · top retrieved {f['top_retrieved']}",
                  f"  - Q: {f['question']}", f"  - A: {f['answer']}"]
    if not fails:
        lines.append("None.")
    if "faithfulness" in summary:
        lines += ["", "Judge: faithfulness = cited sources support every claim (1), partly (0.5), not (0); "
                  "rubric_coverage = share of rubric points the answer covers."]
    lines += ["", "## Release gate", ""]
    lines += [f"- FAIL {b}" for b in breaches] or ["PASS"]
    return "\n".join(lines) + "\n"


def compare(kind: str, items: list[GoldenItem], settings: Settings) -> str:
    variants = {
        "retrieval": {"bm25": dict(retrieval_mode="bm25"), "dense": dict(retrieval_mode="dense"),
                      "hybrid": dict(retrieval_mode="hybrid")},
        "as_of": {"no_filter": dict(use_as_of=False), "as_of_filter": dict(use_as_of=True)},
        "chunking": {"fixed": dict(chunking="fixed"), "section": dict(chunking="section")},
        "explanatory": {"keep": dict(explanatory="keep"), "filter": dict(explanatory="filter"),
                        "downweight": dict(explanatory="downweight")},
    }[kind]
    results = {name: run(build_assistant(settings, **cfg), items)[0] for name, cfg in variants.items()}
    names = list(results)
    base = names[0]
    lines = [f"# Comparison: {kind}", "", "| Variant | recall@k | MRR | version correct (cited) | correct |",
             "|---|---|---|---|---|"]
    for n in names:
        s = summarise(results[n])
        lines.append(f"| {n} | {fmt(s['recall_at_k'])} | {fmt(s['mrr'])} | "
                     f"{fmt(s['cited_version_correct'])} | {fmt(s['correct'])} |")
    lines += ["", f"Paired differences vs `{base}` (same questions):", ""]
    for n in names[1:]:
        for m in ("recall_at_k", "correct"):
            d = paired_bootstrap([getattr(s, m) for s in results[base]], [getattr(s, m) for s in results[n]])
            verdict = "better" if d["low"] > 0 else "worse" if d["high"] < 0 else "no clear difference"
            lines.append(f"- {n} − {base}, {m}: {d['diff']:+.3f} [{d['low']:+.2f}, {d['high']:+.2f}] → {verdict}")
    return "\n".join(lines) + "\n"


def sweep(items: list[GoldenItem], settings: Settings) -> str:
    lines = ["# Abstention threshold sweep", "", "| threshold | abst. precision | abst. recall | F1 | correct |",
             "|---|---|---|---|---|"]
    best = (None, -1.0)
    for t in np.round(np.arange(0.0, 0.61, 0.05), 2):
        scores, _ = run(build_assistant(settings, abstain_threshold=float(t)), items)
        p, r = abstention_pr(scores)
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        corr = np.mean([s.correct for s in scores if s.correct is not None])
        lines.append(f"| {t:.2f} | {p:.2f} | {r:.2f} | {f1:.2f} | {corr:.2f} |")
        if f1 > best[1]:
            best = (t, f1)
    lines += ["", f"Best F1 at threshold {best[0]} (check `correct` does not collapse before adopting it)."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    ap.add_argument("--chunking", default="section", choices=["section", "fixed"])
    ap.add_argument("--retrieval", default="hybrid", choices=["hybrid", "bm25", "dense"])
    ap.add_argument("--no-as-of", action="store_true")
    ap.add_argument("--compare", choices=["retrieval", "as_of", "chunking", "explanatory"])
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--mlflow", action="store_true", help="log the run to MLflow")
    ap.add_argument("--judge", action="store_true",
                    help="Azure mode: grade answers with the judge deployment (faithfulness, rubric)")
    args = ap.parse_args(argv)

    settings = Settings.from_env()
    items = load_golden(args.golden)
    REPORTS.mkdir(exist_ok=True)

    if args.compare:
        text = compare(args.compare, items, settings)
        (REPORTS / f"compare_{args.compare}.md").write_text(text)
        print(text)
        return 0
    if args.sweep:
        text = sweep(items, settings)
        (REPORTS / "threshold_sweep.md").write_text(text)
        print(text)
        return 0

    config = {"chunking": args.chunking, "retrieval": args.retrieval, "as_of": not args.no_as_of,
              "top_k": settings.top_k, "abstain_threshold": settings.abstain_threshold}
    assistant = build_assistant(settings, chunking=args.chunking, retrieval_mode=args.retrieval,
                                use_as_of=not args.no_as_of)
    scores, answers = run(assistant, items)
    judgements, judge_id = [], None
    if args.judge:
        if settings.mode != "azure":
            ap.error("--judge needs PG_MODE=azure")
        judgements, judge_id = judge_all(settings, items, scores, answers)
        config["judge"] = judge_id
    summary = summarise(scores)
    by_cat = slices(scores)
    fails = failures(items, scores, answers)
    thresholds = yaml.safe_load(THRESHOLDS.read_text())[settings.mode]
    breaches = [] if args.no_gate else gate(summary, thresholds)

    meta = {"run_at": datetime.now(UTC).isoformat(timespec="seconds"), "mode": settings.mode,
            "model": assistant.llm.model_id, "golden": args.golden.name,
            "golden_hash": fingerprint(args.golden), "n": len(items), "config": config}
    report = {"meta": meta, "summary": summary, "by_category": by_cat, "failures": fails,
              "items": [s.as_dict() for s in scores], "judgements": judgements,
              "gate_breaches": breaches}
    (REPORTS / "eval_report.json").write_text(json.dumps(report, indent=2, default=str))
    with (REPORTS / "answers.jsonl").open("w") as f:
        for row in answer_records(items, answers):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    md = markdown(meta, summary, by_cat, fails, breaches)
    (REPORTS / "eval_report.md").write_text(md)
    print(md)

    if args.mlflow:
        import mlflow

        with mlflow.start_run(run_name=f"{settings.mode}-{args.retrieval}-{args.chunking}"):
            mlflow.log_params({**config, "model": meta["model"], "golden_hash": meta["golden_hash"]})
            mlflow.log_metrics({k: v["value"] for k, v in summary.items()
                                if isinstance(v, dict) and isinstance(v.get("value"), (int, float))
                                and v["value"] == v["value"]})
            mlflow.log_artifact(str(REPORTS / "eval_report.md"))

    return 1 if breaches else 0


if __name__ == "__main__":
    sys.exit(main())
