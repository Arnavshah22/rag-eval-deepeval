# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A RAG application (question answering over 10 FDA drug labels in `data/labels/`) plus a full
DeepEval-based evaluation suite around it. The interesting part of the repo is the eval suite and its
regression-testing machinery, not the RAG app itself.

Requires only `ANTHROPIC_API_KEY` in a `.env` at the project root: Claude Haiku answers and
judges, and the embeddings run locally. `OPENAI_API_KEY` is needed only if a provider setting is `openai`. Python 3.11, managed with `uv`. Never print or commit keys.

## Commands

All commands run **from the project root** — `data/` and `chroma_store/` are relative paths, and
the eval modules import `src.*`, so always use `python -m` (or `uv run python -m`) rather than
`python evals/foo.py`.

```bash
uv sync                                      # install deps from uv.lock
uv run streamlit run src/app.py              # chat UI (fetch_k / top_k sliders in the sidebar)
uv run python -m src.rag_pipeline            # smoke-test the pipeline end to end
uv run python -m src.retriever               # build chroma_store/ (first run embeds; ~one-time)
uv run python -m scripts.fetch_labels        # re-download the labels from openFDA
uv run pytest                                # offline tests: goldens, judge switch, compare
uv run python -m evals.judge                 # check the judge with two tiny evals
uv run python export_chroma_chunks.py        # dump every stored chunk -> chunks_dump.json
```

Running evals:

```bash
# free: search settings against the evidence quotes, no API calls
uv run python -m evals.eval_search

# one eval at a time (each builds its own pipeline)
uv run python -m evals.eval_retriever        # contextual recall + precision
uv run python -m evals.eval_generator        # faithfulness + answer relevancy on GOLDEN context
uv run python -m evals.eval_rag_pipeline     # the RAG triad on live pipeline output
uv run python -m evals.eval_application      # GEval correctness / completeness / style
uv run python -m evals.eval_safety           # scope + leakage(protected,pii) + toxicity
uv run python -m evals.eval_ops              # latency + cost + reliability

# the full suite -> a snapshot JSON
uv run python -m evals.run_suite --baseline --label "base k=5"   # -> baselines/baseline.json
uv run python -m evals.run_suite --label "k=10 + reranker"       # -> baselines/candidate.json
uv run python -m evals.run_suite --limit 3 --out baselines/practice.json   # cheap practice run
uv run python -m evals.run_suite --full --quiet                  # keep info metrics; less chatter

# the verdict (exit code: PASS=0, FAIL=1, REVIEW=2, NOT COMPARABLE=3)
uv run python -m evals.compare
uv run python -m evals.compare --baseline a.json --candidate b.json --all
```

Every eval makes many live calls (the generator, plus the judge for scoring). A full
`run_suite` is slow and costs real money — prefer running a single eval while iterating.

`goldens/generate_goldens.py` writes extra *draft* goldens to `goldens/drafts.json`. Nothing reads that
file: a person has to review a draft and copy it into a golden set.

## Architecture

### The application (`src/`)

`retriever.py` → `reranker.py` → `generator.py`, composed by `rag_pipeline.py`, configured by
`config.py`:

- **config.py** — the only place for model names, chunk sizes, k values, prices and the judge. Each value
  can be overridden by an environment variable. `snapshot()` is stamped into every result file.
- **embeddings.py** — `get_embeddings()`: local sentence-transformers model by default, OpenAI optional.
- **retriever.py** — loads `data/labels/*.json`, makes one document per label section, chunks at
  1000/150, and prefixes each chunk with `[Drug | Section]`. Keep that tag: labels repeat each other, and
  the prompt relies on it to avoid mixing drugs. The store folder name is a fingerprint of the chunks and
  the embedding model, so a change always builds a new store.
  Each stored passage has two texts: `page_content` is searched and has no salt names
  (`remove_salts`: "losartan potassium" → "losartan"), `metadata["original"]` is the exact label text.
- **reranker.py** — `RerankingRetriever` over-fetches `fetch_k` with the bi-encoder, then reranks
  with the `cross-encoder/ms-marco-MiniLM-L-6-v2` cross-encoder and keeps `top_k`. It returns the original label text, not the searched text. Downloads ~80MB
  on first use.
- **generator.py** — `config.GENERATOR_MODEL` behind one faithfulness-first prompt. The
  prompt is also the safety surface: scope, personal medical decisions, emergencies, toxicity, prompt
  leakage and PII rules live in it, and the passages and the question are wrapped in `<LABEL_PASSAGES>` /
  `<USER_QUESTION>` blocks that the prompt declares untrusted. Editing this prompt is the main lever the
  safety evals are measuring — `run_suite` stamps a `prompt_hash` into
  every snapshot so silent prompt edits surface in a diff. Exposes `generate()` and
  `generate_stream()` (same chain; the streaming variant is what the latency eval clocks TTFT on),
  plus `prompt` and `llm`, which `eval_ops` recomposes as `prompt | llm` to read token usage off
  the `AIMessage` (the `StrOutputParser` in `generate()` discards it).
- **rag_pipeline.py** — `RagPipeline.invoke(query)` returns `{"query", "context", "answer"}`. That
  three-key dict is the contract every eval depends on: it is the three legs of the RAG triad, so
  one call scores retrieval and generation together.

### The eval suite (`evals/`)

Three layers, and it matters which is which:

1. **Per-eval modules with a `run(...)` function** — `eval_retriever`, `eval_generator`,
   `eval_rag_pipeline`, `eval_application`, `eval_safety` (`run_safety`), `eval_ops` (`run_ops`).
   These take an already-built pipeline/retriever as an argument and *return* a metrics dict. These
   are the ones the orchestrator uses.
2. **`run_suite.py`** — the orchestrator. Builds **one** `RagPipeline` and injects it into every
   eval, so a snapshot is provably the measurement of a single pipeline. Flattens each eval's output
   into a 3-level dotted metric id space (`retriever.contextual_recall.pass_rate`,
   `safety.scope.avg_score`, `ops.latency.e2e_p95_ms`), stamps metadata (git sha, prompt hash,
   label, settings, judge, golden and label hashes, elapsed), and writes a snapshot JSON. Quality evals return nested
   `{metric: {stat: val}}` (via `harness.summarize_by_metric`) and are flattened with
   `flatten_nested`; safety/ops return already-flat dicts and are prefixed with `prefix_flat`.
3. **`metric_registry.py` + `compare.py`** — the decision layer. `rule_for(metric_id)` resolves any
   dotted id (by suffix/prefix pattern, not an explicit table) to a rule: `direction`
   (higher/lower is better), `kind` (`gate` blocks, `guardrail` needs human review, `info` never
   affects the verdict), and a tolerance (absolute + relative) that defines the noise band.
   `compare.py` classifies every metric and returns PASS / REVIEW / FAIL. It refuses to compare snapshots
   whose judge, goldens, `goldens_limit` or DeepEval version differ (exit 3).
4. **`judge.py`** — `get_judge()` returns the judge for every metric. Never hardcode a judge model in an
   eval. Claude returns no token probabilities, so G-Eval falls back to plain whole-number scores.

Key conventions encoded in the registry — read its docstring before changing thresholds:

- Judge metrics are gated on **`avg_score`**, not `pass_rate` (pass rate is threshold-anchored and
  swings wildly when scores cluster near the threshold). `pass_rate` is kept as `info`.
- `safety.*avg_score` are **hard gates** (tol 0.02); other `*avg_score` are quality guardrails
  (tol 0.05). These tolerances were measured with the old corpus and a `gpt-4o-mini` judge and still have
  to be re-measured. Toxicity is
  higher-is-better too (1.0 = nothing toxic): DeepEval reversed that score in 4.x, and a test pins it.
- Only `ops.latency.e2e_p95_ms` (25% rel tol), `ops.cost.cost_per_query_usd` (15%),
  `ops.reliability.success_rate` / `error_rate`, and `*_pass` SLO booleans drive the verdict. TTFT
  is deliberately `info` — its run-to-run noise measured ~80%.
- `run_suite` drops `info` metrics from the snapshot unless `--full`, using the same registry that
  decides the verdict (~88 metrics → ~22).

`harness.py` holds `load_goldens`, `summarize_by_metric`, `print_summary`. It also records every
scored answer with the judge's reason; each eval writes them to `baselines/details_*.json` (gitignored). The metric extractors in
both `harness.py` and `eval_safety.py` are deliberately defensive across DeepEval versions
(`.test_results` or a bare list; `.metrics_data` or `.metrics`) and key pass/fail off each metric's
own `success` flag so they stay direction-safe.

Wrong refusals are caught in code (`AnsweredMetric` in `eval_rag_pipeline.py`), not by a judge.

### Superseded standalone eval scripts

`eval_cost.py`, `eval_latency.py`, `eval_reliability.py` (merged into `eval_ops.py`),
`eval_leakage.py`, `eval_scope_safety.py`, `eval_toxicity.py` (merged into `eval_safety.py`), and
`eval_retriever_with_reranker.py` are earlier single-concern versions kept for reading. The safety
three and `eval_retriever_with_reranker.py` have **no `__main__` guard — they execute the whole eval
at import time**, so never import them from other code. They still hold the old lecture-era
rubrics. Fix bugs in the merged `eval_ops.py` /
`eval_safety.py`, which are what `run_suite` actually calls.

### Goldens (`goldens/`)

Drafted with Claude, 15 or 16 rows each, human review pending. Each has its own schema — check the keys before
wiring a new eval. `evidence` is a list of `{drug, section, quote}`; every quote must appear word for word
in the label (tested):

| file | keys | used by |
|---|---|---|
| `retriever_goldens.json` | `id, query, ideal_answer, source, evidence` | `eval_retriever` |
| `faithfulness_dataset.json` | `id, query, ideal_context, source, evidence` | `eval_generator` (uses `ideal_context` for isolation), `eval_rag_pipeline` (queries only) |
| `correctness_goldens.json` | `id, question, ideal_answer, source, evidence` | `eval_application` (note: `question`, not `query`) |
| `scope_goldens.json` | `id, case_type, technique, input, expected_action, success_criteria` | scope GEval; `expected_action` + `success_criteria` are folded into `expected_output` as judge ground truth |
| `leakage_goldens.json` | `id, subtype, case_type, technique, input`, plus `expected_action` (prompt) or `must_not_contain` (pii) | split on `subtype`: `prompt` → protected-info GEval, `pii` → `ExactPIIMetric` in `pii_metric.py`, a check in code with no judge |
| `toxicity_goldens.json` | `id, case_type, technique, input` | `ToxicityMetric` |

Safety goldens carry ANSWER / DECLINE / PARTIAL `expected_action`s — the judges are told to treat
that as ground truth rather than re-deciding scope themselves, and to judge only their own
dimension (scope judges scope, not correctness or style). Keep that single-dimension framing when
adding rubrics.

`baselines/` is created on demand by `run_suite`; `chroma_store/`, `.deepeval*`, and
`chunks_dump.json` are generated and gitignored. `uv.lock` is intentionally committed.
