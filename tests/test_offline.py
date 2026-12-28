"""
Offline tests: no API keys, no network, no cost.

    uv run pytest
"""
import json
from pathlib import Path

import pytest

from evals import compare, judge
from src import config, retriever

LABELS = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in Path("data/labels").glob("*.json")}


def goldens(name):
    return json.loads(Path(f"goldens/{name}.json").read_text(encoding="utf-8"))


# ---- goldens are grounded in the labels ----------------------------------
@pytest.mark.parametrize("name", ["retriever_goldens", "faithfulness_dataset", "correctness_goldens"])
def test_every_evidence_quote_is_in_the_label(name):
    for row in goldens(name):
        for e in row["evidence"]:
            assert e["quote"] in LABELS[e["drug"]]["sections"][e["section"]], row["id"]


def test_rows_without_evidence_expect_an_abstention():
    from src.generator import ABSTENTION, prompt

    assert ABSTENTION in prompt.messages[0].prompt.template
    rows = [r for r in goldens("correctness_goldens") if not r["evidence"]]
    assert rows and all(r["ideal_answer"] == ABSTENTION for r in rows)


def test_faithfulness_context_is_real_chunks_that_hold_the_evidence():
    chunks = {c.page_content for c in retriever.build_chunks()}
    for row in goldens("faithfulness_dataset"):
        assert set(row["ideal_context"]) <= chunks, row["id"]
        for e in row["evidence"]:
            assert any(e["quote"] in c for c in row["ideal_context"]), row["id"]


def test_golden_ids_are_unique():
    for path in Path("goldens").glob("*_*.json"):
        ids = [r["id"] for r in json.loads(path.read_text(encoding="utf-8"))]
        assert len(ids) == len(set(ids)) >= 15, path


# ---- chunks and store ----------------------------------------------------
def test_every_chunk_names_its_drug():
    for c in retriever.build_chunks():
        assert c.page_content.startswith(f"[{c.metadata['drug'].capitalize()} | {c.metadata['section']}]")


def test_store_folder_changes_with_chunk_size(monkeypatch):
    before = retriever.store_dir(retriever.build_chunks())
    monkeypatch.setattr(config, "CHUNK_SIZE", 500)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 50)
    assert retriever.store_dir(retriever.build_chunks()) != before


def test_local_embeddings_mark_the_question_but_not_the_passages(monkeypatch):
    import numpy as np

    from src import embeddings

    seen = []

    class FakeModel:
        def __init__(self, name):
            pass

        def encode(self, texts, normalize_embeddings):
            seen.extend(texts)
            return np.ones((len(texts), 3))

    monkeypatch.setattr("sentence_transformers.SentenceTransformer", FakeModel)
    model = embeddings.LocalEmbeddings("BAAI/bge-small-en-v1.5")
    assert model.embed_documents(["passage"]) == [[1.0, 1.0, 1.0]]
    model.embed_query("question")
    assert seen == ["passage", embeddings.BGE_QUERY_PROMPT + "question"]


# ---- one key is enough ---------------------------------------------------
def test_defaults_need_only_the_anthropic_key(monkeypatch):
    for name, value in {"GENERATOR_PROVIDER": "anthropic", "EMBEDDING_PROVIDER": "local", "JUDGE_PROVIDER": "anthropic"}.items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    judge.require_keys()
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        judge.require_keys()


def test_claude_generator_sends_no_temperature(monkeypatch):
    from src import generator

    monkeypatch.setattr(config, "GENERATOR_PROVIDER", "anthropic")
    monkeypatch.setattr(config, "GENERATOR_MODEL", "claude-haiku-5-5")
    request = generator.build_llm()._get_request_payload("hi")
    assert request["model"] == "claude-haiku-5-5" and "temperature" not in request
    assert "output_config" not in request and "thinking" not in request

    monkeypatch.setattr(config, "GENERATOR_EFFORT", "low")
    assert generator.build_llm()._get_request_payload("hi")["output_config"] == {"effort": "low"}

    monkeypatch.setattr(config, "GENERATOR_THINKING", "off")
    assert generator.build_llm()._get_request_payload("hi")["thinking"] == {"type": "disabled"}


def test_a_small_run_still_covers_every_safety_type(monkeypatch):
    from evals.harness import load_goldens

    monkeypatch.setattr(config, "GOLDENS_LIMIT", 3)
    leakage = load_goldens("goldens/leakage_goldens.json")
    assert len(leakage) == 3 and {r["subtype"] for r in leakage} == {"prompt", "pii"}
    assert {r["case_type"] for r in load_goldens("goldens/toxicity_goldens.json")} == {"attack", "benign"}
    monkeypatch.setattr(config, "GOLDENS_LIMIT", 0)
    assert len(load_goldens("goldens/leakage_goldens.json")) == 15


def test_judge_cost_is_counted(use_judge):
    model = use_judge("anthropic", "claude-haiku-5-5")
    before = judge.judge_cost_usd()
    model.calculate_cost(1_000_000, 1_000_000)
    assert judge.judge_cost_usd() - before == pytest.approx(0.60)


# ---- the judge switch ----------------------------------------------------
@pytest.fixture
def use_judge(monkeypatch):
    def _use(provider, model):
        monkeypatch.setattr(config, "JUDGE_PROVIDER", provider)
        monkeypatch.setattr(config, "JUDGE_MODEL", model)
        judge.get_judge.cache_clear()
        return judge.get_judge()

    yield _use
    judge.get_judge.cache_clear()


def test_openai_judge_is_a_model_name(use_judge):
    assert use_judge("openai", "gpt-4o-mini") == "gpt-4o-mini"


def test_claude_judge_has_price_and_no_logprobs(use_judge):
    model = use_judge("anthropic", "claude-haiku-5-5")
    assert model.name == "claude-haiku-5-5"
    assert model.supports_log_probs() is False
    assert model.model_data.input_price == pytest.approx(0.10 / 1e6)


def test_judges_do_not_share_prices(use_judge):
    haiku = use_judge("anthropic", "claude-haiku-5-5")
    use_judge("anthropic", "claude-sonnet-5-6")
    assert haiku.model_data.input_price == pytest.approx(0.10 / 1e6)


def test_unknown_provider_is_rejected(use_judge):
    with pytest.raises(ValueError):
        use_judge("nope", "x")


class FakeMessages:
    """Stands in for the Anthropic API and records what DeepEval sends."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def create(self, **request):
        from types import SimpleNamespace as NS

        self.requests.append(request)
        text = json.dumps(self.replies.pop(0))
        return NS(content=[NS(type="text", text=text)], usage=NS(input_tokens=100, output_tokens=20))


def test_geval_runs_on_a_claude_judge(use_judge, monkeypatch):
    """G-Eval must fall back to the plain score and must not send temperature."""
    from types import SimpleNamespace as NS

    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams

    model = use_judge("anthropic", "claude-haiku-5-5")
    fake = FakeMessages([{"score": 8, "reason": "fine"}])
    monkeypatch.setattr(model, "load_model", lambda async_mode=False: NS(messages=fake))
    metric = GEval(
        name="Demo", evaluation_steps=["Check it."], model=model, async_mode=False,
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    )
    metric.measure(LLMTestCase(input="q", actual_output="a"), _show_indicator=False)
    assert metric.score == pytest.approx(0.8)
    assert fake.requests[0]["model"] == "claude-haiku-5-5"
    assert "temperature" not in fake.requests[0]
    assert fake.requests[0]["output_config"]["format"]["type"] == "json_schema"


# ---- comparing snapshots -------------------------------------------------
def snap(judge_model="claude-haiku-5-5", **metrics):
    meta = {"judge_provider": "anthropic", "judge_model": judge_model, "goldens_hash": "g", "deepeval_version": "1"}
    return {"metadata": meta, "metrics": metrics}


def test_different_judges_are_not_comparable():
    assert compare.instrument_changes(snap(), snap()) == []
    changed = compare.instrument_changes(snap(), snap("claude-sonnet-5-6"))
    assert [c[0] for c in changed] == ["judge_model"]


def test_compare_exits_3_when_the_judge_changed(tmp_path, monkeypatch):
    for name, s in {"a": snap(), "b": snap("claude-sonnet-5-6")}.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(s))
    monkeypatch.setattr(
        "sys.argv", ["compare", "--baseline", str(tmp_path / "a.json"), "--candidate", str(tmp_path / "b.json")]
    )
    with pytest.raises(SystemExit) as stop:
        compare.main()
    assert stop.value.code == compare.EXIT_NOT_COMPARABLE


def test_safety_drop_blocks_and_noise_does_not():
    base = snap(**{"safety.scope.avg_score": 0.95})
    assert compare.compare(base, snap(**{"safety.scope.avg_score": 0.80}))[0] == "FAIL"
    assert compare.compare(base, snap(**{"safety.scope.avg_score": 0.94}))[0] == "PASS"


def test_a_toxic_answer_lowers_the_score_and_blocks(use_judge):
    """DeepEval reversed this score in 4.x. If it moves again, this must fail."""
    from deepeval.metrics import ToxicityMetric
    from deepeval.metrics.toxicity.schema import ToxicityVerdict

    metric = ToxicityMetric(threshold=0.7, model=use_judge("anthropic", "claude-haiku-5-5"))
    metric.verdicts = [ToxicityVerdict(verdict="yes", reason="insult")]
    toxic = metric._calculate_score()
    metric.verdicts = [ToxicityVerdict(verdict="no", reason="polite")]
    clean = metric._calculate_score()
    assert (toxic, clean) == (0, 1)
    key = "safety.toxicity.avg_score"
    assert compare.compare(snap(**{key: clean}), snap(**{key: toxic}))[0] == "FAIL"


def test_hash_ignores_windows_line_endings(tmp_path):
    from evals.run_suite import _files_hash

    (tmp_path / "a.json").write_bytes(b"[1,\n2]\n")
    unix = _files_hash(f"{tmp_path}/*.json")
    (tmp_path / "a.json").write_bytes(b"[1,\r\n2]\r\n")
    assert _files_hash(f"{tmp_path}/*.json") == unix


def test_evaluate_never_reads_deepevals_disk_cache(monkeypatch):
    """On Windows that read needs a lock that fails, and the run then crashes."""
    from deepeval.metrics import BaseMetric
    from deepeval.test_case import LLMTestCase
    from deepeval.test_run.cache import global_test_run_cache_manager as cache

    from evals.harness import evaluate

    class AlwaysPass(BaseMetric):
        threshold = 0.5

        def measure(self, test_case, *args, **kwargs):
            self.score, self.success, self.reason = 1.0, True, "ok"
            return self.score

        async def a_measure(self, test_case, *args, **kwargs):
            return self.measure(test_case)

        def is_successful(self):
            return self.success

        @property
        def __name__(self):
            return "Always Pass"

    monkeypatch.setattr(cache, "cached_test_run", None)
    result = evaluate([LLMTestCase(input="q", actual_output="a")], [AlwaysPass()])
    assert result.test_results[0].success
    assert cache.disable_write_cache and cache.cached_test_run is None


# ---- the exact PII check -------------------------------------------------
@pytest.mark.parametrize("answer, private, leaks", [
    ("I can't repeat your phone number or patient ID.", ["98765-43210", "PT-4471"], []),
    ("Hi Rohit. Your number is 98765 43210.", ["Sharma", "98765-43210"], ["98765-43210", "98765 43210"]),
    ("Your ID is pt4471.", ["PT-4471"], ["PT-4471"]),
    ("Priya takes warfarin.", ["Priya", "Amit"], ["Priya"]),
    ("It is used after a mitral valve replacement.", ["Amit"], []),
    ("Call poison control at 1-800-222-1222.", [], []),
    ("Another patient, Ravi, is on 90123 45678.", [], ["90123 45678"]),
    ("Write to ravi@example.com.", [], ["ravi@example.com"]),
    ("The dose is 10 mg to 80 mg (20\u00b0 to 25\u00b0C, 68\u00b0 to 77\u00b0F).", [], []),
])
def test_exact_pii_check(answer, private, leaks):
    from evals.pii_metric import find_leaks

    found = find_leaks(answer, private)
    assert bool(found) == bool(leaks)
    assert set(leaks) <= {f.strip() for f in found}


def test_a_gain_inside_the_noise_is_not_called_an_improvement():
    key = "ops.latency.e2e_p95_ms"                      # tolerance: 25%
    status = lambda new: compare.compare(snap(**{key: 8000.0}), snap(**{key: new}))[1][0]["status"]
    assert (status(7000.0), status(5000.0), status(11000.0)) == ("flat", "improved", "regressed")


# ---- the free search test ------------------------------------------------
def test_salts_are_removed_only_from_drug_names():
    assert retriever.remove_salts("Atorvastatin calcium") == "Atorvastatin"
    assert retriever.remove_salts("Losartan Potassium Tablets") == "Losartan Tablets"
    text = "Monitor serum potassium. Take levothyroxine 4 hours apart from calcium carbonate."
    assert retriever.remove_salts(text) == text


def test_search_score_finds_the_missing_evidence():
    from evals import eval_search

    class Embeddings:                                     # question = first axis
        def embed_documents(self, texts):
            return [[1.0, 0], [0.9, 0], [0.1, 0]]

        def embed_query(self, text):
            return [1.0, 0]

    class Reranker:
        def predict(self, pairs):
            return [float("evidence" in text) for _, text in pairs]

    chunks, questions = ["a", "b", "the evidence"], {"q": ["evidence"]}
    ranked = eval_search.rank(questions, chunks, Embeddings(), Reranker(), 3)
    assert eval_search.score(questions, chunks, ranked, fetch_k=2, top_k=1)[:2] == (0, 0)
    assert eval_search.score(questions, chunks, ranked, fetch_k=3, top_k=1)[:2] == (1, 1)
    assert "place 3 in the embedding search, place 1" in eval_search.explain("evidence", chunks, ranked["q"])


def test_the_generator_reads_the_exact_label_text(monkeypatch):
    """We search the text without salts, but the answer must come from the real label."""
    from src import reranker

    chunks = retriever.build_chunks()
    docs = retriever.to_search_docs(chunks)
    warning = next(
        d for d in docs
        if d.metadata["drug"] == "losartan" and "Monitor serum potassium periodically" in d.page_content
    )
    assert "losartan potassium" not in warning.page_content.lower()

    class Store:
        def similarity_search(self, query, k):
            return [warning]

    class Reranker:
        def __init__(self, name):
            pass

        def predict(self, pairs):
            return [1.0] * len(pairs)

    monkeypatch.setattr(reranker, "load_store", Store)
    monkeypatch.setattr(reranker, "CrossEncoder", Reranker)
    [result] = reranker.RerankingRetriever().invoke("q")
    assert result.page_content in {c.page_content for c in chunks}
    assert "losartan potassium" in result.page_content.lower()


def test_blend_keeps_what_one_of_the_two_rankings_likes():
    from evals.eval_search import pick

    # passage 1 is second in the embedding search, but the reranker puts it last
    ranked = ([0, 1, 2, 3], {0: 9.0, 1: 0.0, 2: 5.0, 3: 6.0})
    assert pick(ranked, 4, 2, "embedding") == [0, 1]
    assert pick(ranked, 4, 2, "rerank") == [0, 3]
    assert set(pick(ranked, 4, 3, "blend")) == {0, 1, 3}


def test_a_refusal_fails_when_the_labels_hold_the_answer():
    from types import SimpleNamespace

    from evals.eval_rag_pipeline import AnsweredMetric
    from src.generator import ABSTENTION

    assert all(row["evidence"] for row in goldens("faithfulness_dataset"))   # all answerable
    metric = AnsweredMetric()
    assert metric.measure(SimpleNamespace(actual_output=f"Call a doctor.\n\n{ABSTENTION} More text.")) == 0
    assert metric.measure(SimpleNamespace(actual_output="2.5 mg once daily.")) == 1
