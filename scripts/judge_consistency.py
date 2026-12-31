"""Does the judge agree with itself? Compare two judgement files on the same answers.

GPT-5/6 models take no temperature=0, so the same judge can give different verdicts on the same
answer. Self-agreement is the ceiling for agreement with a person: if the judge disagrees with
itself on 15% of answers, no prompt will get it much above 85% agreement with you.

    python scripts/rejudge.py --prompt faithfulness-rubric-v2 --tag run2
    python scripts/judge_consistency.py reports/eval_report.json reports/rejudge_faithfulness-rubric-v2_run2.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policyground.eval.stats import cohen_kappa  # noqa: E402


def load(path: str) -> dict:
    return {(j["id"], j.get("answer_sha")): j["verdict"] for j in json.loads(Path(path).read_text())["judgements"]}


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = load(sys.argv[1]), load(sys.argv[2])
    keys = sorted(set(a) & set(b))
    if not keys:
        sys.exit("No answers in common.")
    va, vb = [a[k] for k in keys], [b[k] for k in keys]
    same = sum(x == y for x, y in zip(va, vb, strict=True))
    print(f"{len(keys)} answers judged twice: same verdict {same}/{len(keys)} ({same / len(keys):.2f}), "
          f"kappa {cohen_kappa(va, vb):.2f}")
    for k, x, y in zip(keys, va, vb, strict=True):
        if x != y:
            print(f"  {k[0]}: {x} -> {y}")


if __name__ == "__main__":
    main()
