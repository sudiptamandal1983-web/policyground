"""FastAPI service. Phase 2 adds Entra ID auth; the user's access level then comes from the token."""

from __future__ import annotations

import logging
import uuid
from datetime import date
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from policyground import __version__
from policyground.answer import Assistant, build_assistant
from policyground.models import Answer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("policyground.api")
app = FastAPI(title="PolicyGround", version=__version__)


@lru_cache(maxsize=1)
def assistant() -> Assistant:
    return build_assistant()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    as_of: date | None = None
    user_access: str = Field(default="internal", pattern="^(public|internal|restricted)$")


class AskResponse(BaseModel):
    trace_id: str
    answer: Answer


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    trace_id = uuid.uuid4().hex
    ans = assistant().ask(req.question, as_of=req.as_of, user_access=req.user_access)
    # Log only redacted text and outcome, never raw user input.
    log.info("trace=%s abstained=%s reason=%s citations=%d redactions=%d latency_ms=%.0f",
             trace_id, ans.abstained, ans.abstain_reason, len(ans.citations), ans.redactions,
             ans.latency_ms)
    return AskResponse(trace_id=trace_id, answer=ans.model_copy(update={"retrieved": []}))
