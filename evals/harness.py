# evals/harness.py
"""
Shared harness for the eval suite.

The eval files each run their own DeepEval evaluation and return results; this
module holds the two pieces they all share:

  load_goldens(path)          -- read a golden JSON file
  summarize_by_metric(result) -- turn a DeepEval EvaluationResult into a
                                 PER-METRIC summary (pass rate + score stats)

Why per-metric and not pooled: a single eval file often runs several metrics at
once (correctness + completeness + style; the RAG triad; faithfulness +
relevancy). Pooling them into one number would let a regression in ONE metric
hide behind the others. summarize_by_metric keeps each metric separate, which is
exactly what the regression suite compares against the baseline.

The extractor is defensive across DeepEval versions: test results may live on
`.test_results` (or be a bare list), and per-test metrics on `.metrics_data`
(newer) or `.metrics` (older). It keys pass/fail off each metric's own `success`
flag, so it stays correct whether higher or lower score is "good".
"""

import json
import os

import deepeval
from deepeval.evaluate import CacheConfig

from src import config


def load_goldens(path):
    """Read a golden set. With GOLDENS_LIMIT, keep N rows spread evenly over the
    file: the safety sets are grouped by type, so the first N would miss a type."""
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    n = config.GOLDENS_LIMIT
    if n and n < 3:
        raise ValueError("GOLDENS_LIMIT must be 0 (all rows) or at least 3")
    if not n or n >= len(rows):
        return rows
    return [rows[i * len(rows) // n] for i in range(n)]


def evaluate(test_cases, metrics, **options):
    """deepeval.evaluate() without its on-disk cache.

    The evals never read that cache. On Windows it also needs a file lock that is
    not available by default: the first run works, and every later run crashes.
    """
    return deepeval.evaluate(
        test_cases=test_cases,
        metrics=metrics,
        cache_config=CacheConfig(write_cache=False),
        **options,
    )


# Every scored answer of this process, with the judge's reason. An average says
# THAT something is wrong; these rows say WHAT, and a person can check the judge.
_details = []


def record_details(test_results):
    for tr in test_results:
        for m in getattr(tr, "metrics_data", None) or getattr(tr, "metrics", None) or []:
            _details.append({
                "metric": getattr(m, "name", "unknown"),
                "score": getattr(m, "score", None),
                "passed": getattr(m, "success", None),
                "reason": getattr(m, "reason", None),
                "error": getattr(m, "error", None),
                "question": getattr(tr, "input", None),
                "answer": getattr(tr, "actual_output", None),
                "expected": getattr(tr, "expected_output", None),
                "context": getattr(tr, "retrieval_context", None),
            })


def save_details(name):
    """Write the rows, lowest score first, to baselines/details_<name>.json."""
    path = f"baselines/details_{name}.json"
    os.makedirs("baselines", exist_ok=True)
    rows = sorted(_details, key=lambda r: -1 if r["score"] is None else r["score"])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"every answer, score and reason -> {path}")
    return path


def summarize_by_metric(result):
    """DeepEval EvaluationResult -> {metric_name: {n, pass_rate, avg/min/max score}}."""
    test_results = getattr(result, "test_results", None)
    if test_results is None:
        test_results = result if isinstance(result, list) else []
    record_details(test_results)

    buckets = {}   # metric_name -> {"scores": [...], "passed": int, "total": int}
    for tr in test_results:
        metrics = getattr(tr, "metrics_data", None) or getattr(tr, "metrics", None) or []
        for m in metrics:
            name = getattr(m, "name", "unknown")
            b = buckets.setdefault(name, {"scores": [], "passed": 0, "total": 0})
            b["total"] += 1
            score = getattr(m, "score", None)
            if score is not None:
                b["scores"].append(score)
            if getattr(m, "success", False):
                b["passed"] += 1

    summary = {}
    for name, b in buckets.items():
        scores = b["scores"]
        summary[name] = {
            "n": b["total"],
            "pass_rate": (100 * b["passed"] / b["total"]) if b["total"] else 0.0,
            "avg_score": (sum(scores) / len(scores)) if scores else float("nan"),
            "min_score": min(scores) if scores else float("nan"),
            "max_score": max(scores) if scores else float("nan"),
        }
    return summary


def print_summary(title, summary):
    """Readable per-metric recap, printed under DeepEval's own report when a file
    is run directly."""
    print("\n" + "=" * 60)
    print(f"{title}  (per-metric summary)")
    print("=" * 60)
    for name, s in summary.items():
        avg = f"{s['avg_score']:.2f}" if s["avg_score"] == s["avg_score"] else "nan"   # nan != nan
        print(f"  {name:<26} pass_rate={s['pass_rate']:5.0f}%  avg={avg}  n={s['n']}")
    print("=" * 60)
    save_details(title)
