"""Runtime configuration, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader so the project has no extra dependency for it."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


@dataclass(frozen=True)
class Settings:
    mode: str = "offline"  # "offline" or "azure"
    top_k: int = 8
    abstain_threshold: float = 0.40
    explanatory: str = "filter"      # keep | filter | downweight (see Retriever)
    corpus_dir: Path = ROOT / "data" / "corpus"
    golden_dir: Path = ROOT / "data" / "golden"
    cache_dir: Path | None = ROOT / ".cache" / "embeddings"   # None disables the cache

    azure_openai_endpoint: str = ""
    azure_openai_api_version: str = "v1"
    azure_openai_api_key: str = ""
    chat_deployment: str = "gpt-6-luna"
    judge_deployment: str = "gpt-6-sol"
    reasoning_effort: str = ""       # e.g. low; empty = model default
    prompt_version: str = "answer-v1"
    judge_prompt: str = "faithfulness-rubric-v2"
    embedding_deployment: str = "text-embedding-3-small"
    azure_search_endpoint: str = ""
    azure_search_index: str = "policyground-v1"

    @classmethod
    def from_env(cls) -> Settings:
        _load_dotenv()
        e = os.environ.get
        return cls(
            mode=e("PG_MODE", "offline"),
            corpus_dir=ROOT / e("PG_CORPUS_DIR", "data/corpus"),  # relative to the repo root
            # PG_CACHE_DIR= (empty) turns the embedding cache off
            cache_dir=(ROOT / e("PG_CACHE_DIR", ".cache/embeddings")) if e("PG_CACHE_DIR", "x") else None,
            top_k=int(e("PG_TOP_K", "8")),
            abstain_threshold=float(e("PG_ABSTAIN_THRESHOLD", "0.40")),
            explanatory=e("PG_EXPLANATORY", "filter"),
            azure_openai_endpoint=e("AZURE_OPENAI_ENDPOINT", ""),
            azure_openai_api_version=e("AZURE_OPENAI_API_VERSION", "v1"),
            azure_openai_api_key=e("AZURE_OPENAI_API_KEY", ""),
            chat_deployment=e("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-6-luna"),
            judge_deployment=e("AZURE_OPENAI_JUDGE_DEPLOYMENT", "gpt-6-sol"),
            reasoning_effort=e("PG_REASONING_EFFORT", ""),
            prompt_version=e("PG_PROMPT", "answer-v1"),
            judge_prompt=e("PG_JUDGE_PROMPT", "faithfulness-rubric-v2"),
            embedding_deployment=e("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small"),
            azure_search_endpoint=e("AZURE_SEARCH_ENDPOINT", ""),
            azure_search_index=e("AZURE_SEARCH_INDEX", "policyground-v1"),
        )
