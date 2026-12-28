"""
src/config.py -- every setting that decides what the numbers mean, in one place.

Nothing else in the repo hardcodes a model name, a chunk size or a k value. That
matters for evaluation: a score is only useful if you know exactly which system
and which judge produced it. run_suite stamps snapshot() into every result file.

Any setting can be changed with an environment variable (or a line in .env):

    JUDGE_PROVIDER=openai JUDGE_MODEL=gpt-4o-mini uv run python -m evals.run_suite
"""

import os

from dotenv import load_dotenv

load_dotenv()

# ---- the application under test ------------------------------------------
GENERATOR_MODEL = os.getenv("GENERATOR_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
FETCH_K = int(os.getenv("FETCH_K", "10"))   # bi-encoder candidates
TOP_K = int(os.getenv("TOP_K", "5"))        # chunks kept after reranking

LABELS_DIR = "data/labels"

# ---- the judge -----------------------------------------------------------
# A different provider from the generator on purpose: a model that grades its
# own answers can favour its own style and share its own blind spots.
JUDGE_PROVIDER = os.getenv("JUDGE_PROVIDER", "anthropic").strip().lower()
_DEFAULT_JUDGE = {"anthropic": "claude-haiku-5-5", "openai": "gpt-4o-mini"}
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or _DEFAULT_JUDGE.get(JUDGE_PROVIDER, "")

# ---- prices, USD per 1M tokens -------------------------------------------
# Prices change. Re-check the provider's page before you trust a budget.
# generator: (input, cached input, output)
GENERATOR_PRICES = {"gpt-4o-mini": (0.15, 0.075, 0.60)}
# Claude judges DeepEval has no price for yet: (input, output), checked Dec 2026
# https://platform.claude.com/docs/en/about-claude/pricing
CLAUDE_JUDGE_PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-6": (2.00, 10.00),
}


def snapshot() -> dict:
    """The settings that belong in every result file."""
    return {
        "generator_model": GENERATOR_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "fetch_k": FETCH_K,
        "top_k": TOP_K,
        "judge_provider": JUDGE_PROVIDER,
        "judge_model": JUDGE_MODEL,
    }
