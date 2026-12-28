"""
src/config.py -- every setting that decides what the numbers mean, in one place.

Nothing else in the repo hardcodes a model name, a chunk size or a k value. That
matters for evaluation: a score is only useful if you know exactly which system
and which judge produced it. run_suite stamps snapshot() into every result file.

Any setting can be changed with an environment variable (or a line in .env). The
defaults need one key, ANTHROPIC_API_KEY. The embeddings run on your own machine.

    JUDGE_MODEL=claude-sonnet-5-6 uv run python -m evals.run_suite   # stronger, ~20x the price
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

# Claude only: how much the model thinks before it answers. Empty = the model's own
# default (medium on Haiku 5.5). "low" should be faster and cheaper. Measure it.
GENERATOR_EFFORT = (os.getenv("GENERATOR_EFFORT") or "").strip().lower()

# Claude only: "off" makes the model answer without thinking first.
GENERATOR_THINKING = (os.getenv("GENERATOR_THINKING") or "on").strip().lower()

EMBEDDING_PROVIDER = _provider("EMBEDDING_PROVIDER", "local")          # local | openai
_DEFAULT_EMBEDDING = {"local": "BAAI/bge-small-en-v1.5", "openai": "text-embedding-3-large"}
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or _DEFAULT_EMBEDDING.get(EMBEDDING_PROVIDER, "")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
FETCH_K = int(os.getenv("FETCH_K", "20"))   # bi-encoder candidates
TOP_K = int(os.getenv("TOP_K", "8"))        # chunks kept after reranking

# Search "losartan potassium" as "losartan" (1) or as written (0). See retriever.remove_salts.
REMOVE_SALTS = (os.getenv("REMOVE_SALTS") or "1").strip() != "0"

LABELS_DIR = "data/labels"

# ---- the judge -----------------------------------------------------------
# A model that grades its own answers can favour its own style and share its own
# blind spots. The default accepts that risk to keep a run cheap: Haiku does both
# jobs, and the suite prints a warning. So check the judge against human scores
# before you trust it, or use a stronger judge or a second provider.
JUDGE_PROVIDER = _provider("JUDGE_PROVIDER", "anthropic")
_DEFAULT_JUDGE = {"anthropic": "claude-haiku-5-5", "openai": "gpt-4o-mini"}
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or _DEFAULT_JUDGE.get(JUDGE_PROVIDER, "")

# Use only N rows of every golden set (0 = all). For cheap practice runs.
GOLDENS_LIMIT = int(os.getenv("GOLDENS_LIMIT") or 0)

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
        "generator_effort": GENERATOR_EFFORT or "default",
        "generator_thinking": GENERATOR_THINKING,
        "embedding_provider": EMBEDDING_PROVIDER,
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "remove_salts": REMOVE_SALTS,
        "fetch_k": FETCH_K,
        "top_k": TOP_K,
        "judge_provider": JUDGE_PROVIDER,
        "judge_model": JUDGE_MODEL,
        "goldens_limit": GOLDENS_LIMIT,
    }
