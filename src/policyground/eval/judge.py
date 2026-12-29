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

JUDGE_VERSION = "faithfulness-v1"
JUDGE_PROMPT = """You check whether an answer is fully supported by its cited sources.
Return JSON: {"verdict": "supported" | "partially_supported" | "unsupported", "unsupported_claims": [..]}.
A claim is supported only if a cited source states it. Ignore style. Do not use outside knowledge."""


class FaithfulnessJudge:
    def __init__(self, settings: Settings):
        self.client = azure_client(settings)
        # A separate, stronger deployment grades the answers; a model grading itself misses
        # its own mistakes. Falls back to the chat deployment if none is set.
        self.deployment = settings.judge_deployment or settings.chat_deployment
        self.params = chat_params(self.deployment, 600, settings.reasoning_effort)
        self.judge_id = f"azure:{self.deployment}:{JUDGE_VERSION}"

    def judge(self, ans: Answer) -> dict:
        if ans.abstained:
            return {"verdict": "n/a", "unsupported_claims": []}
        cited = {c.chunk_id for c in ans.citations}
        sources = "\n\n".join(f"[{r.chunk.chunk_id}]\n{r.chunk.text}" for r in ans.retrieved
                              if r.chunk.chunk_id in cited)
        resp = with_retry(lambda: self.client.chat.completions.create(
            model=self.deployment, **self.params, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": JUDGE_PROMPT},
                      {"role": "user", "content": f"Sources:\n{sources}\n\nAnswer:\n{ans.text}"}]))
        return json.loads(resp.choices[0].message.content)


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
