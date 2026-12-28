"""
src/config.py -- every setting that decides what the numbers mean, in one place.

Nothing else in the repo hardcodes a model name, a chunk size or a k value. That
matters for evaluation: a score is only useful if you know exactly which system
and which judge produced it. run_suite stamps snapshot() into every result file.

Any setting can be changed with an environment variable (or a line in .env). The
defaults need one key, ANTHROPIC_API_KEY. The embeddings run on your own machine.

    JUDGE_MODEL=claude-haiku-5-5 uv run python -m evals.run_suite    # cheaper judge
    GENERATOR_PROVIDER=openai uv run python -m evals.run_suite       # needs OPENAI_API_KEY
"""

import os

from dotenv import load_dotenv

load_dotenv()

# ---- the application under test ------------------------------------------
def _provider(name, default):
    return (os.getenv(name) or default).strip().lower()


GENERATOR_PROVIDER = _provider("GENERATOR_PROVIDER", "anthropic")      # anthropic | openai
_DEFAULT_GENERATOR = {"anthropic": "claude-haiku-5-5", "openai": "gpt-4o-mini"}
GENERATOR_MODEL = os.getenv("GENERATOR_MODEL") or _DEFAULT_GENERATOR.get(GENERATOR_PROVIDER, "")

EMBEDDING_PROVIDER = _provider("EMBEDDING_PROVIDER", "local")          # local | openai
_DEFAULT_EMBEDDING = {"local": "BAAI/bge-small-en-v1.5", "openai": "text-embedding-3-large"}
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or _DEFAULT_EMBEDDING.get(EMBEDDING_PROVIDER, "")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
FETCH_K = int(os.getenv("FETCH_K", "10"))   # bi-encoder candidates
TOP_K = int(os.getenv("TOP_K", "5"))        # chunks kept after reranking

LABELS_DIR = "data/labels"

# ---- the judge -----------------------------------------------------------
# A model that grades its own answers can favour its own style and share its own
# blind spots, so the judge must not be the generator. By default it is a stronger
# model from the same provider. A judge from another provider is better still: set
# GENERATOR_PROVIDER or JUDGE_PROVIDER if you have a second key.
JUDGE_PROVIDER = _provider("JUDGE_PROVIDER", "anthropic")
_DEFAULT_JUDGE = {"anthropic": "claude-sonnet-5-6", "openai": "gpt-4o-mini"}
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or _DEFAULT_JUDGE.get(JUDGE_PROVIDER, "")

# ---- prices, USD per 1M tokens -------------------------------------------
# Prices change. Re-check the provider's page before you trust a budget.
# generator: (input, cached input, output)
GENERATOR_PRICES = {
    "claude-haiku-5-5": (0.10, 0.01, 0.50),
    "claude-sonnet-5-6": (2.00, 0.10, 10.00),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
}
# Claude judges DeepEval has no price for yet: (input, output), checked Dec 2026
# https://platform.claude.com/docs/en/about-claude/pricing
CLAUDE_JUDGE_PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-6": (2.00, 10.00),
}


def snapshot() -> dict:
    """The settings that belong in every result file."""
    return {
        "generator_provider": GENERATOR_PROVIDER,
        "generator_model": GENERATOR_MODEL,
        "embedding_provider": EMBEDDING_PROVIDER,
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "fetch_k": FETCH_K,
        "top_k": TOP_K,
        "judge_provider": JUDGE_PROVIDER,
        "judge_model": JUDGE_MODEL,
    }
