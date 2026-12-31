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

JUDGE_PROMPT_V2 = """You grade one answer from a lending-rules assistant. You see the question, the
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

# v3: after checking v2 against 40 human labels (kappa 0.36), v2 was too lenient. Five of eight
# answers a person marked partly supported, v2 called supported: claims whose wording is in the
# source but whose condition or scope was dropped. v3 states the line explicitly.
JUDGE_PROMPT_V3 = JUDGE_PROMPT_V2.replace(
    "2. Rubric:",
    """   Be strict about conditions and scope. A claim is only partially supported if it drops a
   condition, scope limit or exception that the source attaches to it, for example:
   - a rule the source gives for one type of loan (e.g. loans for residential immovable property)
     presented as applying to all loans;
   - "may" turned into "must", "where necessary" or "where appropriate" left out, or an
     exception omitted;
   - a figure, deadline or threshold that is not in the source.
   Rewording that keeps the meaning is supported, including naming the party that in practice
   carries a duty. Leaving things out is not a faithfulness problem (the rubric measures that).
2. Rubric:""")

# v4: v3 overcorrected (kappa 0.12): it flagged every exception anywhere in the article, e.g.
# "14 days" without a rare linked-credit exception the question never raised. v4 keeps the strict
# reading of wording and scope, but counts a missing condition only if it matters for the
# situation the question asks about.
JUDGE_PROMPT_V4 = JUDGE_PROMPT_V2.replace(
    "2. Rubric:",
    """   Count a claim as only partially supported when:
   - it is stronger than the source: "should" or "may" stated as "must", "cannot" or "always";
   - it claims something the source does not say (e.g. "document X" where the source only
     requires understanding X);
   - it drops a condition, scope limit or exception that matters FOR THE SITUATION IN THE
     QUESTION, e.g. a rule the source limits to one type of loan or account presented as
     applying to all of them.
   Do NOT count: exceptions or edge cases the question does not raise; dropped qualifiers like
   "where relevant" that do not change the answer to the question; rewording that keeps the
   meaning, including naming the party that in practice carries a duty. Leaving things out is not
   a faithfulness problem (the rubric measures that).
2. Rubric:""")

JUDGE_PROMPTS = {"faithfulness-rubric-v2": JUDGE_PROMPT_V2, "faithfulness-rubric-v3": JUDGE_PROMPT_V3,
                 "faithfulness-rubric-v4": JUDGE_PROMPT_V4}
JUDGE_VERSION = "faithfulness-rubric-v2"
JUDGE_PROMPT = JUDGE_PROMPT_V2

VERDICT_SCORE = {"supported": 1.0, "partially_supported": 0.5, "unsupported": 0.0}


class FaithfulnessJudge:
    def __init__(self, settings: Settings, prompt_version: str | None = None):
        self.client = azure_client(settings)
        # A separate, stronger deployment grades the answers; a model grading itself misses
        # its own mistakes. Falls back to the chat deployment if none is set.
        self.deployment = settings.judge_deployment or settings.chat_deployment
        self.params = chat_params(self.deployment, 600, settings.reasoning_effort)
        self.prompt_version = prompt_version or settings.judge_prompt
        self.prompt = JUDGE_PROMPTS[self.prompt_version]
        self.judge_id = f"azure:{self.deployment}:{self.prompt_version}"

    def judge(self, ans: Answer, question: str = "", rubric: list[str] | None = None) -> dict:
        if ans.abstained:
            return {"verdict": "n/a", "unsupported_claims": [], "rubric_met": []}
        cited = {c.chunk_id for c in ans.citations}
        sources = [(r.chunk.chunk_id, r.chunk.text) for r in ans.retrieved if r.chunk.chunk_id in cited]
        return self.judge_texts(question, sources, ans.text, rubric or [])

    def judge_texts(self, question: str, sources: list[tuple[str, str]], answer: str,
                    rubric: list[str]) -> dict:
        """Grade from plain text, so saved answers can be re-judged without regenerating them."""
        src = "\n\n".join(f"[{cid}]\n{text}" for cid, text in sources)
        points = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(rubric)) or "(none)"
        user = f"Question:\n{question}\n\nSources:\n{src}\n\nAnswer:\n{answer}\n\nRubric:\n{points}"
        resp = with_retry(lambda: self.client.chat.completions.create(
            model=self.deployment, **self.params, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": self.prompt},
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
