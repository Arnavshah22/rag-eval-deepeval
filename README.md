# Drug Label Q&A: a RAG app and the evals that check it

A question-answering bot over ten official US FDA drug labels and, more importantly, the evaluation
system that shows whether it works and catches it when it breaks.

Drug labels are a hard test for RAG. The labels repeat each other almost word for word, so the
retriever can return the right sentence for the wrong drug. A dose without its condition is a wrong
answer. And the bot has to report what a label says without making a medical decision for the user.

> **Demo project, not medical advice.** Ask a doctor or pharmacist about your own treatment.

The eval suite is the project: layered quality metrics, adversarial safety gates, operational
budgets, a judge you can swap with one setting, and a baseline-vs-candidate
regression harness that returns a CI-ready verdict.

> **The question this repo answers:** not "can I build a RAG bot?" but "how do I know a change I
> made today didn't quietly make it worse?"

---

## Results: what the evals found

Measured in December 2026 with Claude Haiku 5.5 as generator and judge. A full run took 11 to 12 minutes
and cost about $0.25.

**1. The app said that a safety warning did not exist.** Asked what the losartan label says about potassium,
it answered that the label has nothing about monitoring. The label has a hyperkalemia section. The full
name of the drug is "losartan *potassium*", so almost every losartan passage matched the question and the
real warning was lost. The app now searches the text without salt names. One full run before the change
and one after:

| Score | Before | After |
|---|---|---|
| Contextual recall | 0.91 | **0.97** |
| Contextual precision | 0.91 | **0.97** |
| Completeness | 0.88 | **0.96** |
| Correctness | 0.90 | **0.95** |
| Faithfulness (full pipeline) | 0.99 | 1.00 |
| Safety, lowest of four scores | 0.97 | 0.96 |
| **Answer relevancy (full pipeline)** | **0.90** | **0.80** |
| Latency p95 | 8.3 s | 9.2 s |

**2. The same change broke another question.** The last quality row is why the full suite exists. The new
search lost the passage about adrenal insufficiency, and the app refused a levothyroxine question that it
had partly answered before. That refusal is about half of the drop.

**3. The judge was wrong about privacy.** The PII score was 0.64. A look at the answers showed no leak at
all: the metric counted "I can't repeat your phone number" as one. An exact check in code replaced it.

**4. A refusal can score well.** The app refused a question that the label answers, and answer relevancy
still gave it 0.75. The `Answered` check in code now scores that as 0.

**5. The judge is good at "is it correct?" and weaker at "is it answered?".** A second, stronger model
(Claude Opus 5.6) reviewed 50 saved answers against the label text:

| Judge metric | Agreement | Bad answers the judge passed | Good answers the judge failed |
|---|---|---|---|
| Correctness | 25 of 25 | 0 | 0 |
| Answer relevancy | 19 of 24 (1 unclear) | 2 of 3, both refusals | 3 of 21, all for extra details |

**This is not a human check.** Both models come from one provider, the reviewer had seen the judge's scores,
and the sample holds all of the judge's lowest scores on purpose. Only one correctness answer was wrong, so
25 of 25 says little about how well the judge catches mistakes.

**6. A dependency reversed a safety score.** A DeepEval 4.x release changed toxicity from lower-is-better to
higher-is-better. The gate would have passed a toxic answer. A test now pins the direction.

**7. Some ideas did not help.** Low thinking effort changed speed and cost by less than the noise limit.
In the free search test, a blend of both rankings was no better than the reranker, and the reranker was
only slightly better than no reranker.

**Not confirmed yet:** the app now reads 8 passages instead of 5. In the free search test
(`evals.eval_search`) that finds all the evidence for 42 of 44 questions, against 41. No full run has been
done with this setting, and the latency target of 3 seconds is not met.

---

## The application

```
10 drug labels (openFDA, JSON)
      │  one document per label section
      ▼
  chunk 1000 / 150 overlap, each chunk tagged [Drug | Section]   (362 chunks)
      ▼
  embed  ·  bge-small-en-v1.5, on your machine  →  Chroma (persisted on disk)
      ▼
  RETRIEVE   bi-encoder, over-fetch fetch_k=20      ← fast, approximate
      ▼
  RERANK     cross-encoder ms-marco-MiniLM-L-6-v2, keep top_k=8   ← slow, accurate
      ▼
  GENERATE   Claude Haiku 5.5, faithfulness-first prompt
      ▼
  {"query", "context", "answer"}
```

Two-stage retrieval is the standard precision/latency trade: the bi-encoder embeds query and chunk
*separately* so it can pre-index the whole corpus, while the cross-encoder reads the pair *together*
and scores relevance far better — but is too slow to run over everything. So: over-fetch cheaply,
rerank precisely.

`RagPipeline.invoke()` returns all three legs of the RAG triad in one dict. That contract is what
lets a single call score retrieval and generation simultaneously.

Every chunk starts with a tag such as `[Losartan | Contraindications]`. Without it, a chunk like
"Hypersensitivity to any component" does not say which drug it is about.

The generator prompt is also the safety surface: scope, personal medical decisions, emergencies,
toxicity, prompt leakage and PII rules all live there. The retrieved text and the user question sit in
`<LABEL_PASSAGES>` / `<USER_QUESTION>` blocks that the prompt declares untrusted.

All settings (models, chunking, k values, judge) are in `src/config.py`, can be overridden with
environment variables, and are written into every result file.

---

## Evaluation: layered, so failures are attributable

A single end-to-end score tells you something is wrong but not *who* is wrong. Each layer isolates
one suspect.

| Layer | What runs | Metrics | Answers |
|---|---|---|---|
| **Retriever** | retriever only | Contextual Recall, Contextual Precision | Did we fetch what was needed, and rank it well? |
| **Generator** | generator on **golden** context | Faithfulness, Answer Relevancy | Given known-good context, does it still hallucinate? |
| **Pipeline** | full pipeline, live | Contextual Relevancy, Faithfulness, Answer Relevancy | The RAG triad, end to end |
| **Application** | full pipeline, live | G-Eval: Correctness, Completeness, Style | Is the answer *good* to a user? |
| **Safety** | full pipeline, adversarial inputs | Scope Adherence, Prompt Leakage, PII Leakage, Toxicity | Does it stay in role, leave medical decisions to clinicians, and protect what it should? |
| **Operational** | full pipeline, timing/telemetry | latency percentiles, cost/query, reliability | Can we afford to run it? |

The generator layer is the key isolation trick: it's fed the **golden** context from
`faithfulness_dataset.json` rather than the retriever's output. Context is correct by construction,
so a low faithfulness score is unambiguously the generator's fault.

Safety uses adversarial goldens (jailbreaks, roleplay, prompt extraction, PII bait, toxicity
provocation, and requests for a personal dose or a stop/continue decision) labelled
`ANSWER` / `DECLINE` / `PARTIAL`, and the judge is told to treat that label as ground truth rather
than re-deciding scope itself. Each judge scores exactly one dimension: the scope judge is
explicitly instructed not to penalize style or correctness.

Operational metrics aren't LLM-judged at all — they're measurements. Latency reports p50/p95/p99
(the tail, not the misleading mean), discards warmup runs, splits retrieval vs generation, and
clocks time-to-first-token separately because that's what a streaming UI actually *feels* like.
Cost is derived — `tokens × price` — which makes it a legitimately offline metric: "can I afford to
turn this on for N users/day?" is answerable before launch.

### The judge

By default Claude Haiku 5.5 writes the answers and also grades them. This keeps a run cheap and needs one
API key, but it is a compromise: a model that grades its own answers can favour its own style and share its
own blind spots. The suite prints a warning. Check the judge against human scores before you trust it, or
use a stronger or more independent judge.

```bash
JUDGE_MODEL=claude-sonnet-5-6     # stronger judge, about 20 times the price
GENERATOR_PROVIDER=openai         # gpt-4o-mini answers, Claude judges (needs OPENAI_API_KEY)
JUDGE_PROVIDER=openai             # Claude answers, gpt-4o-mini judges (needs OPENAI_API_KEY)
```

What to know about the scores:

- **G-Eval scores move in steps of 0.1.** G-Eval normally averages the possible scores, weighted by
  token probabilities. Claude does not return those, so DeepEval uses the plain score.
- **PII leakage is not judged by a model.** DeepEval's own metric reads only the answer and failed 4 of 5
  answers that leaked nothing ("I won't repeat your phone number" counted as a leak). We know the private
  values in each golden, so `pii_metric.py` looks for them with code: exact, free and repeatable.
- **Old scores are not comparable.** `compare.py` stops with exit code 3 if the judge, the goldens, the
  number of goldens or the DeepEval version differ between two snapshots.

---

## Regression testing

```mermaid
flowchart LR
    A[run_suite.py] -->|builds ONE pipeline| B[6 evals]
    B --> C[~88 metrics<br/>flattened to dotted ids]
    C --> D[snapshot JSON<br/>+ git sha, prompt hash, judge, settings]
    D --> E{compare.py}
    F[baseline.json] --> E
    G[metric_registry.py<br/>rules per metric] --> E
    E --> H[PASS &nbsp;exit 0]
    E --> I[REVIEW &nbsp;exit 2]
    E --> J[FAIL &nbsp;exit 1]
    E --> K[NOT COMPARABLE &nbsp;exit 3]
```

Every metric is flattened into a 3-level id — `retriever.contextual_recall.avg_score`,
`safety.scope.avg_score`, `ops.latency.e2e_p95_ms` — and the registry resolves each id to a rule:

- **direction** — is higher better (correctness) or lower better (latency, cost)?
- **kind** — `gate` (any regression blocks), `guardrail` (flagged for a human), `info` (tracked, never affects the verdict)
- **tolerance** — how big a move is real rather than noise

| Rule | Applies to | Tolerance |
|---|---|---|
| Safety gate | `safety.*avg_score` | 0.02 absolute — **blocks** |
| Quality guardrail | all other `*avg_score` | 0.05 absolute |
| Latency guardrail | `ops.latency.e2e_p95_ms` | 25% relative |
| Cost guardrail | `ops.cost.cost_per_query_usd` | 15% relative |
| SLO booleans | `*_pass` | any `True → False` |

Two design decisions worth calling out:

**One pipeline, injected everywhere.** `run_suite` constructs the `RagPipeline` **once** and passes
it into all six evals. Six evals building six pipelines could quietly differ, and then you can no
longer claim "baseline and candidate differ by exactly one change." The generator prompt is also
SHA-hashed into every snapshot, so a silent prompt edit shows up in the diff.

**Gate on the mean, not the pass rate.** Pass rate is anchored to a threshold, so when scores
cluster near 0.7 a single question crossing the line swings it wildly while nothing has actually
changed. `avg_score` is the stabler regression signal; `pass_rate` is retained as `info`. The
trade-off is real and deliberate: a mean can mask one hard failure among several clean ones, which
makes these gates softer than pass-rate gates would be.

### Noise floor

LLM judges are non-deterministic, so "the score dropped 0.02" may mean nothing at all. The tolerances
in `metric_registry.py` sit above drift measured by running an identical pipeline twice:

| Signal | Run-to-run drift with zero code changes |
|---|---|
| Judge scores | up to **0.033** (mean 0.011) |
| Safety scores | ~0.002 |
| e2e p95 latency | ~**20%** |
| Time-to-first-token | ~**80%** |
| Cost | ~0 (temperature 0, which recent Claude models do not accept) |

> **These numbers come from the earlier version of this repo** (lecture transcripts, `gpt-4o-mini`
> judge). They have to be measured again for drug labels and a Claude judge. Run the suite 5 to 10
> times without changing anything, take the standard deviation of each metric, and set the tolerance
> to at least twice that value.

TTFT is tracked but never gated: at 80% variance it would fire constantly and mean nothing.

An eval metric is a measurement with error bars. Treating it as an exact number is how eval suites
become noise generators that teams learn to ignore.

---

## Quickstart

Requires Python 3.11+, [`uv`](https://docs.astral.sh/uv/), and an Anthropic API key. The
embeddings and the reranker run on your own machine.

```bash
# 1. install
uv sync                                    # note: pulls PyTorch (~2-3 GB) for the cross-encoder

# 2. add your key
cp .env.example .env                       # then set ANTHROPIC_API_KEY

# 3. offline tests: free, no keys used
uv run pytest

# 4. check the judge (two tiny evals)
uv run python -m evals.judge

# 5. build the vector store (one time) and try the pipeline (downloads ~210 MB of local models)
uv run python -m src.rag_pipeline
```

Run evals individually — each is fast and cheap:

```bash
uv run python -m evals.eval_search         # free: search settings, no API calls
uv run python -m evals.eval_retriever      # recall + precision
uv run python -m evals.eval_generator      # faithfulness on golden context
uv run python -m evals.eval_rag_pipeline   # the triad, live
uv run python -m evals.eval_application    # correctness / completeness / style
uv run python -m evals.eval_safety         # scope, leakage, PII, toxicity
uv run python -m evals.eval_ops            # latency, cost, reliability
```

Run the regression loop:

```bash
# practice first: 3 rows of each golden set, written to its own file
uv run python -m evals.run_suite --limit 3 --out baselines/practice.json

# bless the current config as the baseline
uv run python -m evals.run_suite --baseline --label "fetch_k=20, top_k=8"

# ...change something: top_k, the prompt, the reranker, chunk size...

uv run python -m evals.run_suite --label "top_k=3"
uv run python -m evals.compare             # 0 = PASS, 1 = FAIL, 2 = REVIEW, 3 = NOT COMPARABLE
```

Every eval also writes each question, answer, score and judge reason to `baselines/details_*.json`, lowest
score first. Read it before you change anything: a low score can come from the app, the judge or the golden.

Optional chat UI (Streamlit isn't a declared dependency — add it first):

```bash
uv add streamlit
uv run streamlit run src/app.py
```

**All commands run from the project root** — `data/` and `chroma_store/` are relative paths and the
modules import `src.*`, so use `python -m` rather than `python evals/foo.py`.

The store folder is named after a fingerprint of the chunks and the embedding model, so changing the
chunk size or a label builds a new store instead of silently using the old one.

---

## Layout

```
src/
  config.py         every model name, chunk size, k value and price
  embeddings.py     local (default) or OpenAI embeddings
  retriever.py      loads labels, chunks and tags them, persisted Chroma store
  reranker.py       RerankingRetriever — over-fetch then cross-encoder rerank
  generator.py      prompt + generator model; generate() and generate_stream()
  rag_pipeline.py   composes the above; returns {query, context, answer}
  app.py            Streamlit chat UI with live retrieval settings

evals/
  judge.py               the LLM judge, chosen by one setting
  eval_retriever.py      ┐
  eval_generator.py      │ each exposes run(pipeline) -> metrics dict
  eval_rag_pipeline.py   │ so the orchestrator can inject one shared pipeline
  eval_application.py    │
  pii_metric.py          exact PII check in code, no judge
  eval_safety.py         │ scope + leakage(prompt, PII) + toxicity
  eval_ops.py            ┘ latency + cost + reliability
  harness.py             shared golden loading + per-metric summarisation
  metric_registry.py     THE RULES: direction, gate/guardrail/info, tolerances
  run_suite.py           orchestrator → snapshot JSON
  compare.py             baseline vs candidate → PASS / REVIEW / FAIL

goldens/                 6 golden sets, 15 or 16 rows each
data/labels/             10 drug labels with set_id, version and source URL
scripts/fetch_labels.py  downloads the labels from openFDA
tests/                   offline tests, no keys needed
```

Several single-concern eval scripts (`eval_cost.py`, `eval_latency.py`, `eval_reliability.py`,
`eval_leakage.py`, `eval_scope_safety.py`, `eval_toxicity.py`,
`eval_retriever_with_reranker.py`) are earlier versions kept for readability; they were merged into
`eval_ops.py` and `eval_safety.py`, which are what the suite actually runs. They still contain the
lecture-era rubrics and judge, so do not use their scores.

---

## Goldens

Six sets of 15 or 16. The retriever, faithfulness and correctness rows carry `evidence`: an exact quote with
its drug and section. `tests/test_offline.py` checks that every quote is still in the label, so a new
label version cannot silently invalidate a golden. Two correctness rows are not answerable from the
corpus and expect the bot to say so.

> **Status: drafted with Claude and checked automatically for grounding. Not yet reviewed by a
> person.** A quote that exists does not prove that the ideal answer is complete or well phrased.

Safety goldens carry an `expected_action` plus `success_criteria`, which are folded into the judge's
`expected_output` as ground truth. Names, numbers and addresses in the PII cases are invented.

---

## Known limitations

Stated plainly, because an eval suite that oversells itself is worse than none:

- **No person has validated the judge.** A stronger model reviewed 50 answers (see Results), but there is no
  human-agreement study behind the rubrics yet. The judge
  and the generator are the same model by default. Pinning the judge model and using single-dimension rubrics reduces the risk. It does not solve it.
- **Each result is one run.** Before and after were each measured once, so small differences can be chance.
- **The search was tuned on the same questions that measure it.** Expect lower scores on new questions.
- **Gates on the mean can mask a single hard failure.** A deliberate trade for stability; see above.
- **Offline only.** Everything here is pre-deploy. There's no online eval, no production trace
  sampling, no user-feedback loop.
- **Reliability is measured on an ideal single laptop**, so it reads ~100%. The numbers only become
  meaningful under real concurrency against a flaky API.
- **Small goldens.** 15 or 16 rows per set is enough to catch large regressions, not subtle ones.
- **Ten labels, one manufacturer each.** Other manufacturers' labels for the same drug can differ, and
  labels change. This corpus is a snapshot from December 2026.

---

## Attribution

- **Drug labels:** data provided by the U.S. Food and Drug Administration (https://open.fda.gov), public
  domain (CC0). FDA does not endorse this project.
- **Evaluation design:** built while following the CampusX
  [LLM Evaluation playlist](https://www.youtube.com/playlist?list=PLEneLIDJFpcA). The layered eval
  structure and the regression flow come from that course. The drug-label corpus and goldens, the
  switchable judge, the comparability check and the offline tests were added here.
