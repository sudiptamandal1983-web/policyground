"""How often does the LLM judge agree with your labels? (Cohen's kappa)

Compares data/golden/human_labels.jsonl with the judge's verdicts in reports/eval_report.json,
matching on question id and answer hash, so a label only counts for the exact answer you read.

With very unbalanced labels (most answers supported), kappa stays low even when raw agreement
is high, because agreeing by chance is easy. Read both, and read the disagreements.

Rough guide: kappa above 0.6 is substantial agreement; below 0.4 the judge's numbers shouldn't
be reported without fixing its prompt first.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policyground.eval.stats import cohen_kappa  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judgements", type=Path, default=ROOT / "reports/eval_report.json",
                    help="eval_report.json (default) or a rejudge_*.json file")
    args = ap.parse_args()
    labels = {(x["id"], x["answer_sha"]): x for x in
              map(json.loads, (ROOT / "data/golden/human_labels.jsonl").read_text().splitlines())}
    report = json.loads(args.judgements.read_text())
    judged = {(j["id"], j.get("answer_sha")): j for j in report.get("judgements", [])}
    pairs = [(labels[k]["label"], judged[k]["verdict"], k[0], labels[k].get("note", ""))
             for k in labels if k in judged]
    if not pairs:
        sys.exit("No matching answers: label answers from the same run as the judge (make eval-judge).")

    human, judge = [p[0] for p in pairs], [p[1] for p in pairs]
    strict = [x == "supported" for x in human], [x == "supported" for x in judge]
    print(f"Matched {len(pairs)} answers ({report['meta']['config'].get('judge')}).\n")
    print(f"Agreement, 3 classes:            {sum(h == j for h, j in zip(human, judge, strict=True)) / len(pairs):.2f}"
          f"   kappa {cohen_kappa(human, judge):.2f}")
    print(f"Agreement, supported vs not:     {sum(a == b for a, b in zip(*strict, strict=True)) / len(pairs):.2f}"
          f"   kappa {cohen_kappa(*strict):.2f}\n")
    print("Confusion (you -> judge):")
    for (h, j), n in sorted(Counter(zip(human, judge, strict=True)).items()):
        print(f"  {h:>20} -> {j:<20} {n}")
    dis = [p for p in pairs if p[0] != p[1]]
    if dis:
        print("\nDisagreements:")
        for h, j, i, note in dis:
            print(f"  {i}: you {h}, judge {j}" + (f"  ({note})" if note else ""))


if __name__ == "__main__":
    main()
