"""
evals/eval_search.py -- a FREE test of the search step. No API calls, no judge.

    uv run python -m evals.eval_search

Every golden holds exact quotes from the label (its evidence). A search is good if the
passages it returns contain those quotes, so plain code can score it. That makes it cheap
to try many search settings first, and to pay for the full suite only for the winner.

It compares:
  text     original    what the app searches today
           no salts    "losartan potassium" is searched as "losartan". The salt is part of
                       the drug's name, so a question about potassium matches every
                       losartan passage. The model that answers still gets the full text.
  fetch_k  passages the fast embedding search hands to the reranker
  top_k    passages kept for the answer

  found      share of evidence quotes that are in the returned passages
  complete   share of questions with ALL their evidence returned
"""

import json
import re

import numpy as np

from src import config
from src.embeddings import get_embeddings
from src.reranker import CROSS_ENCODER
from src.retriever import build_chunks

GOLDENS = [
    ("goldens/retriever_goldens.json", "query"),
    ("goldens/correctness_goldens.json", "question"),
    ("goldens/faithfulness_dataset.json", "query"),
]
FETCH_KS = [10, 20, 30]
TOP_KS = [3, 5]

SALT = re.compile(
    r"\b(losartan|amlodipine|atorvastatin|levothyroxine|metformin|warfarin|albuterol)"
    r"\s+(?:potassium|besylate|calcium|sodium|hydrochloride|sulfate)\b",
    re.IGNORECASE,
)


def remove_salts(text: str) -> str:
    return SALT.sub(r"\1", text)


def load_questions() -> dict[str, list[str]]:
    """{question: evidence quotes}, without repeats and without unanswerable questions."""
    questions = {}
    for path, key in GOLDENS:
        with open(path, encoding="utf-8") as f:
            for row in json.load(f):
                if row["evidence"]:
                    quotes = questions.setdefault(row[key], [])
                    quotes += [e["quote"] for e in row["evidence"] if e["quote"] not in quotes]
    return questions


def rank(questions, texts, embeddings, reranker, fetch_k_max):
    """For every question: chunk numbers in embedding order, and each one's rerank score."""
    vectors = np.array(embeddings.embed_documents(texts))
    ranked = {}
    for q in questions:
        order = np.argsort(-(vectors @ np.array(embeddings.embed_query(q))))[:fetch_k_max]
        scores = reranker.predict([(q, texts[i]) for i in order])
        ranked[q] = (order.tolist(), dict(zip(order.tolist(), map(float, scores))))
    return ranked


def pick(ranked_q, fetch_k, top_k):
    order, scores = ranked_q
    return sorted(order[:fetch_k], key=lambda i: -scores[i])[:top_k]


def score(questions, chunks, ranked, fetch_k, top_k):
    """(found, complete, {question: missing quotes})"""
    total = hits = 0
    missed = {}
    for q, quotes in questions.items():
        got = [chunks[i] for i in pick(ranked[q], fetch_k, top_k)]
        missing = [quote for quote in quotes if not any(quote in c for c in got)]
        total += len(quotes)
        hits += len(quotes) - len(missing)
        if missing:
            missed[q] = missing
    return hits / total, 1 - len(missed) / len(questions), missed


def explain(quote, chunks, ranked_q):
    """Where did the best passage with this quote end up?"""
    order, scores = ranked_q
    by_score = sorted(order, key=lambda i: -scores[i])
    places = [(order.index(i) + 1, by_score.index(i) + 1) for i in order if quote in chunks[i]]
    if not places:
        return f"not in the first {len(order)} of the embedding search"
    first, second = min(places)
    return f"place {first} in the embedding search, place {second} after reranking {len(order)}"


def main():
    from sentence_transformers import CrossEncoder

    chunks = [c.page_content for c in build_chunks()]
    questions = load_questions()
    embeddings, reranker = get_embeddings(), CrossEncoder(CROSS_ENCODER)
    print(f"{len(questions)} questions, {sum(map(len, questions.values()))} evidence quotes, {len(chunks)} passages")

    results = {}
    for name, texts in {"original": chunks, "no salts": [remove_salts(c) for c in chunks]}.items():
        print(f"searching: {name} ...")
        ranked = rank(questions, texts, embeddings, reranker, max(FETCH_KS))
        for fetch_k in FETCH_KS:
            for top_k in TOP_KS:
                results[name, fetch_k, top_k] = (*score(questions, chunks, ranked, fetch_k, top_k), ranked)

    print(f"\n{'text':<10} {'fetch_k':>7} {'top_k':>6} {'found':>8} {'complete':>9}")
    print("-" * 44)
    for (name, fetch_k, top_k), (found, complete, _, _) in results.items():
        now = "  <- the app today" if (name, fetch_k, top_k) == ("original", config.FETCH_K, config.TOP_K) else ""
        print(f"{name:<10} {fetch_k:>7} {top_k:>6} {found:>8.1%} {complete:>9.1%}{now}")

    print("\nWHAT EACH TEXT MISSES at fetch_k=10, top_k=5")
    for name in ("original", "no salts"):
        _, _, missed, ranked = results[name, 10, 5]
        print(f"\n{name}: {len(missed)} question(s)")
        for q, quotes in missed.items():
            print(f"  {q}")
            for quote in quotes:
                print(f"    {explain(quote, chunks, ranked[q])}: \"{quote[:70]}\"")


if __name__ == "__main__":
    main()
