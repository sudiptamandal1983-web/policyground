"""Re-judge saved answers with another judge prompt, without generating new answers.

Reads reports/answers.jsonl (written by every eval run) and grades the answers again, so a new
judge prompt can be compared with your labels on exactly the answers you labelled.

    python scripts/rejudge.py --prompt faithfulness-rubric-v3            # labelled answers only
    python scripts/rejudge.py --prompt faithfulness-rubric-v3 --all
    python scripts/judge_agreement.py --judgements reports/rejudge_faithfulness-rubric-v3.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policyground.config import Settings  # noqa: E402
from policyground.eval.judge import JUDGE_PROMPTS, FaithfulnessJudge  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True, choices=sorted(JUDGE_PROMPTS))
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. run2 for a repeat run")
    ap.add_argument("--all", action="store_true", help="judge every answered item, not only labelled ones")
    args = ap.parse_args()

    settings = Settings.from_env()
    if settings.mode != "azure":
        sys.exit("Set PG_MODE=azure (the judge runs on Azure).")
    rows = [json.loads(line) for line in (ROOT / "reports/answers.jsonl").read_text().splitlines()]
    rows = [r for r in rows if not r["abstained"]]
    labels_path = ROOT / "data/golden/human_labels.jsonl"
    if not args.all and labels_path.exists():
        labelled = {(x["id"], x["answer_sha"]) for x in map(json.loads, labels_path.read_text().splitlines())}
        rows = [r for r in rows if (r["id"], r["answer_sha"]) in labelled]

    judge = FaithfulnessJudge(settings, prompt_version=args.prompt)
    out = []
    for i, r in enumerate(rows, 1):
        j = judge.judge_texts(r["question"], [(s["id"], s["text"]) for s in r["sources"]],
                              r["answer"], r.get("rubric") or [])
        out.append({"id": r["id"], "answer_sha": r["answer_sha"], **j})
        print(f"{i}/{len(rows)} {r['id']}: {j['verdict']}")
    suffix = f"_{args.tag}" if args.tag else ""
    path = ROOT / "reports" / f"rejudge_{args.prompt}{suffix}.json"
    path.write_text(json.dumps({"meta": {"config": {"judge": judge.judge_id}}, "judgements": out}, indent=2))
    print(f"\nSaved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
