"""
evals/judge.py -- the LLM judge, chosen by one setting.

    JUDGE_PROVIDER=anthropic   JUDGE_MODEL=claude-haiku-5-5     (default, cheap)
    JUDGE_PROVIDER=anthropic   JUDGE_MODEL=claude-sonnet-5-6    (stronger, ~20x the price)
    JUDGE_PROVIDER=openai      JUDGE_MODEL=gpt-4o-mini

Every eval asks get_judge() for its model, so one run can never mix judges.

WHAT CHANGES WHEN YOU SWITCH TO CLAUDE
  - G-Eval normally averages the possible scores, weighted by token
    probabilities. Claude does not return those, so DeepEval uses the single
    whole-number score. Expect G-Eval scores to move in steps of 0.1.
  - Scores from two judges are not on the same scale. compare.py refuses to
    compare snapshots made by different judges.

Check that your key and judge work, for the price of two tiny evals:

    uv run python -m evals.judge
"""

import dataclasses
import os
from functools import lru_cache

from src import config


_spent = 0.0


def judge_cost_usd() -> float:
    """What the Claude judge has cost so far in this process (list prices)."""
    return _spent


@lru_cache(maxsize=1)
def get_judge():
    """Return what DeepEval metrics accept as `model=`."""
    if config.JUDGE_PROVIDER == "openai":
        return config.JUDGE_MODEL          # DeepEval builds the OpenAI client itself

    if config.JUDGE_PROVIDER == "anthropic":
        from deepeval.models import AnthropicModel

        class MeteredJudge(AnthropicModel):
            def calculate_cost(self, input_tokens, output_tokens):
                global _spent
                cost = super().calculate_cost(input_tokens, output_tokens)
                _spent += float(cost or 0)
                return cost

        price = config.CLAUDE_JUDGE_PRICES.get(config.JUDGE_MODEL)
        per_token = [p / 1_000_000 for p in price] if price else [None, None]
        judge = MeteredJudge(
            model=config.JUDGE_MODEL,
            cost_per_input_token=per_token[0],
            cost_per_output_token=per_token[1],
            # temperature is left unset: recent Claude models reject it
        )
        if price:
            # DeepEval does not list these models yet, so state what they can do.
            # replace() makes a copy; the default object is shared between models.
            judge.model_data = dataclasses.replace(
                judge.model_data,
                supports_log_probs=False,
                supports_structured_outputs=True,
                supports_json=True,
                supports_temperature=False,
            )
        return judge

    raise ValueError(
        f"JUDGE_PROVIDER must be 'anthropic' or 'openai', got {config.JUDGE_PROVIDER!r}"
    )


def judge_name() -> str:
    return f"{config.JUDGE_PROVIDER}/{config.JUDGE_MODEL}"


def require_keys():
    """Fail before the first paid call, not halfway through a suite."""
    providers = {config.GENERATOR_PROVIDER, config.EMBEDDING_PROVIDER, config.JUDGE_PROVIDER}
    key_for = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
    needed = {key_for[p] for p in providers if p in key_for}
    missing = sorted(k for k in needed if not os.getenv(k))
    if missing:
        raise SystemExit(f"Missing in .env: {', '.join(missing)}")


def warn_if_self_graded():
    if (config.GENERATOR_PROVIDER, config.GENERATOR_MODEL) == (config.JUDGE_PROVIDER, config.JUDGE_MODEL):
        print(f"WARNING: {config.JUDGE_MODEL} is grading its own answers. Scores may be too high.")


def main():
    """Smoke test: the judge must separate a supported answer from an invented one."""
    from deepeval.metrics import FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    context = ["[Atorvastatin | Dosage and Administration]\nTake orally once daily with or without food."]
    cases = {
        "supported": "The label says to take atorvastatin once daily, with or without food.",
        "invented": "The label says to take atorvastatin twice daily, always on an empty stomach.",
    }
    print(f"judge: {judge_name()}")
    scores = {}
    for name, answer in cases.items():
        metric = FaithfulnessMetric(threshold=0.7, model=get_judge(), async_mode=False)
        metric.measure(
            LLMTestCase(input="How do I take atorvastatin?", actual_output=answer, retrieval_context=context),
            _show_indicator=False,
        )
        scores[name] = metric.score
        print(f"  {name:<10} faithfulness={metric.score:.2f}  {metric.reason}")
    ok = scores["supported"] > scores["invented"]
    print(f"judge cost: ${judge_cost_usd():.4f}")
    print("OK" if ok else "PROBLEM: the judge did not separate the two answers")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
