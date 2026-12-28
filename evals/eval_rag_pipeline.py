# eval_rag_pipeline.py
from dotenv import load_dotenv

from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    BaseMetric,
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)

from src.generator import ABSTENTION
from src.rag_pipeline import RagPipeline
from evals.judge import get_judge
from evals.harness import evaluate, load_goldens, summarize_by_metric, print_summary

load_dotenv()

GOLDEN_PATH = "goldens/faithfulness_dataset.json"   # reuse the queries
THRESHOLD = 0.7


class AnsweredMetric(BaseMetric):
    """0.0 = the app said "I don't have enough information". Checked with code.

    Every question here has an answer in the labels, so a refusal means that the search
    missed it. The judge metrics do not show this: one refusal scored 0.75 for answer
    relevancy, and a refusal is always faithful.
    """

    threshold = 1.0

    def measure(self, test_case, *args, **kwargs):
        self.success = ABSTENTION.rstrip(".") not in test_case.actual_output
        self.score = 1.0 if self.success else 0.0
        self.reason = "The app answered." if self.success else "The app refused, but the labels hold the answer."
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case)

    def is_successful(self):
        return self.success

    @property
    def __name__(self):
        return "Answered"


def run(rag):
    # 1. LOAD queries (we only need the queries --- context comes from the pipeline now)
    goldens = load_goldens(GOLDEN_PATH)

    # 2. RUN THE INJECTED PIPELINE per query, build a test case from LIVE output
    test_cases = []
    for g in goldens:
        result = rag.invoke(g["query"])          # retrieve -> rerank -> generate

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=result["answer"],       # what the generator produced
                retrieval_context=result["context"],  # what the RETRIEVER returned
            )
        )

    # 3. THE THREE TRIAD METRICS, plus an exact check for wrong refusals
    metrics = [
        AnsweredMetric(),
        ContextualRelevancyMetric(threshold=THRESHOLD, model=get_judge(), include_reason=True),
        FaithfulnessMetric(threshold=THRESHOLD, model=get_judge(), include_reason=True),
        AnswerRelevancyMetric(threshold=THRESHOLD, model=get_judge(), include_reason=True),
    ]

    # 4. EVALUATE
    result = evaluate(test_cases=test_cases, metrics=metrics)
    return summarize_by_metric(result)


def run_local():
    """Standalone convenience: build the pipeline, then run."""
    return run(RagPipeline())


if __name__ == "__main__":
    print_summary("rag_pipeline", run_local())