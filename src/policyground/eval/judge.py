"""LLM-as-judge for faithfulness (Azure mode), and the tooling to test the judge itself.

The judge is a measuring instrument: compare it with human labels (data/golden/human_labels.jsonl)
using Cohen's kappa before trusting its numbers, and re-check whenever the judge changes.
"""

from __future__ import annotations

import json

from policyground.config import Settings
from policyground.llm import azure_client, chat_params
from policyground.models import Answer
from policyground.resilience import with_retry

JUDGE_VERSION = "faithfulness-rubric-v2"
JUDGE_PROMPT = """You grade one answer from a lending-rules assistant. You see the question, the
sources the answer cited, the answer, and optionally a rubric of points a full answer covers.

1. Faithfulness: is every claim in the answer stated by a cited source? Ignore style. Do not use
   outside knowledge. A claim that the sources do not set or require something counts as
   supported if the cited sources indeed do not.
2. Rubric: for each rubric point, is it covered by the answer (true/false)? Judge meaning, not
   wording.

Return JSON only:
{"verdict": "supported" | "partially_supported" | "unsupported",
 "unsupported_claims": ["..."],
 "rubric_met": [true, false, ...]}   (same length and order as the rubric; [] if no rubric)"""

VERDICT_SCORE = {"supported": 1.0, "partially_supported": 0.5, "unsupported": 0.0}


class FaithfulnessJudge:
    def __init__(self, settings: Settings):
        self.client = azure_client(settings)
        # A separate, stronger deployment grades the answers; a model grading itself misses
        # its own mistakes. Falls back to the chat deployment if none is set.
        self.deployment = settings.judge_deployment or settings.chat_deployment
        self.params = chat_params(self.deployment, 600, settings.reasoning_effort)
        self.judge_id = f"azure:{self.deployment}:{JUDGE_VERSION}"

    def judge(self, ans: Answer, question: str = "", rubric: list[str] | None = None) -> dict:
        if ans.abstained:
            return {"verdict": "n/a", "unsupported_claims": [], "rubric_met": []}
        rubric = rubric or []
        cited = {c.chunk_id for c in ans.citations}
        sources = "\n\n".join(f"[{r.chunk.chunk_id}]\n{r.chunk.text}" for r in ans.retrieved
                              if r.chunk.chunk_id in cited)
        points = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(rubric)) or "(none)"
        user = (f"Question:\n{question}\n\nSources:\n{sources}\n\nAnswer:\n{ans.text}"
                f"\n\nRubric:\n{points}")
        resp = with_retry(lambda: self.client.chat.completions.create(
            model=self.deployment, **self.params, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": JUDGE_PROMPT},
                      {"role": "user", "content": user}]))
        return parse_judgement(resp.choices[0].message.content or "{}", len(rubric))


def parse_judgement(raw: str, n_rubric: int) -> dict:
    """Defensive parse: a malformed judge reply is recorded as such, never crashes the run."""
    try:
        out = json.loads(raw)
    except json.JSONDecodeError:
        return {"verdict": "judge_error", "unsupported_claims": [], "rubric_met": [], "raw": raw[:300]}
    met = [bool(x) for x in out.get("rubric_met", [])][:n_rubric]
    return {"verdict": out.get("verdict", "judge_error"),
            "unsupported_claims": list(out.get("unsupported_claims", [])), "rubric_met": met}


def faithfulness_score(j: dict) -> float | None:
    return VERDICT_SCORE.get(j.get("verdict"))


def rubric_score(j: dict, n_rubric: int) -> float | None:
    met = j.get("rubric_met") or []
    return sum(met) / n_rubric if n_rubric and len(met) == n_rubric else None


def extractive_support(ans: Answer) -> float | None:
    """Offline proxy: share of answer sentences that appear verbatim in a cited chunk.
    Only meaningful for the extractive fake model; Azure runs use FaithfulnessJudge."""
    if ans.abstained or not ans.citations:
        return None
    import re

    cited_text = " ".join(r.chunk.text for r in ans.retrieved
                          if r.chunk.chunk_id in {c.chunk_id for c in ans.citations})
    sentences = [re.sub(r"\s*\[[^\]]+\]", "", s).strip()
                 for s in re.split(r"(?<=\])\s+", ans.text) if s.strip()]
    return sum(s in cited_text for s in sentences) / len(sentences) if sentences else None
