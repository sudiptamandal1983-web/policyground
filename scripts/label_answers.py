"""Label answers by hand, to check the LLM judge against a person.

Run after `make eval-judge`. Shows answers from the last run one at a time (question, the cited
source text, the answer), without the judge's verdict, and asks whether the sources support it.
Labels are appended to data/golden/human_labels.jsonl; already-labelled answers are skipped, so
you can stop with q and continue later.

    python scripts/label_answers.py            # 40 answers, fixed random order
    python scripts/label_answers.py --n 20
"""

from __future__ import annotations

import argparse
import json
import random
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANSWERS = ROOT / "reports" / "answers.jsonl"
LABELS = ROOT / "data" / "golden" / "human_labels.jsonl"
KEYS = {"s": "supported", "p": "partially_supported", "u": "unsupported"}


def wrap(text: str, width: int = 100) -> str:
    return "\n".join(textwrap.fill(line, width) for line in text.splitlines())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rows = [json.loads(line) for line in ANSWERS.read_text().splitlines()]
    rows = [r for r in rows if not r["abstained"]]
    done = set()
    if LABELS.exists():
        done = {(x["id"], x["answer_sha"]) for x in map(json.loads, LABELS.read_text().splitlines())}
    random.Random(args.seed).shuffle(rows)
    todo = [r for r in rows if (r["id"], r["answer_sha"]) not in done][: max(0, args.n - len(done))]
    print(f"{len(done)} labelled so far, {len(todo)} to go. Keys: s supported, p partly, u unsupported, "
          "k skip, q quit.\n")

    for i, r in enumerate(todo, 1):
        print("=" * 100)
        print(f"[{i}/{len(todo)}] {r['id']} ({r['category']}, as of {r['as_of']})")
        print(f"\nQUESTION\n{wrap(r['question'])}\n")
        for s in r["sources"]:
            print(f"SOURCE [{s['id']}]\n{wrap(s['text'][:2500])}\n")
        print(f"ANSWER\n{wrap(r['answer'])}\n")
        print("Is every claim in the answer stated by the cited sources?")
        while (key := input("s / p / u / k / q > ").strip().lower()) not in {*KEYS, "k", "q"}:
            pass
        if key == "q":
            break
        if key == "k":
            continue
        note = input("note (optional, Enter to skip) > ").strip()
        with LABELS.open("a") as f:
            f.write(json.dumps({"id": r["id"], "answer_sha": r["answer_sha"], "label": KEYS[key],
                                "note": note}, ensure_ascii=False) + "\n")
    print(f"\nSaved to {LABELS.relative_to(ROOT)}. Then run: python scripts/judge_agreement.py")


if __name__ == "__main__":
    main()
