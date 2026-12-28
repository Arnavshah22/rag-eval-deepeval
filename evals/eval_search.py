"""
evals/eval_search.py -- a FREE test of the search step. No API calls, no judge.

    uv run python -m evals.eval_search

Every golden holds exact quotes from the label (its evidence). A search is good if the
passages it returns contain those quotes, so plain code can score it. That makes it cheap
to try many search settings first, and to pay for the full suite only for the winner.

It compares:
  order    embedding   keep the order of the fast embedding search, no reranker
           rerank      the reranker alone decides the order
           blend       add up both rankings, so a passage that one step likes a lot is
                       not lost because the other step dislikes it
  fetch_k  passages the embedding search hands to the reranker
  top_k    passages kept for the answer

The searched text has no salt names (see retriever.remove_salts). To see the effect of
that, run it again with REMOVE_SALTS=0.

  found      share of evidence quotes that are in the returned passages
  complete   share of questions with ALL their evidence returned
"""

import json

import numpy as np

from src import config
from src.embeddings import get_embeddings
from src.reranker import CROSS_ENCODER
from src.retriever import build_chunks, to_search_docs

GOLDENS = [
    ("goldens/retriever_goldens.json", "query"),
    ("goldens/correctness_goldens.json", "question"),
    ("goldens/faithfulness_dataset.json", "query"),
]
FETCH_KS = sorted({10, 20, 30, config.FETCH_K})
TOP_KS = sorted({5, 8, config.TOP_K})
ORDERS = ["embedding", "rerank", "blend"]
APP_ORDER = "rerank"                      # what src/reranker.py does today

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


def pick(ranked_q, fetch_k, top_k, how=APP_ORDER):
    order, scores = ranked_q
    first = order[:fetch_k]
    second = sorted(first, key=lambda i: -scores[i])
    if how == "embedding":
        return first[:top_k]
    if how == "rerank":
        return second[:top_k]
    # reciprocal rank fusion; 60 is the usual constant
    a, b = ({i: place for place, i in enumerate(o, 1)} for o in (first, second))
    return sorted(first, key=lambda i: -(1 / (60 + a[i]) + 1 / (60 + b[i])))[:top_k]


def score(questions, chunks, ranked, fetch_k, top_k, how=APP_ORDER):
    """(found, complete, {question: missing quotes})"""
    total = hits = 0
    missed = {}
    for q, quotes in questions.items():
        got = [chunks[i] for i in pick(ranked[q], fetch_k, top_k, how)]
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

    docs = to_search_docs(build_chunks())
    texts, chunks = [d.page_content for d in docs], [d.metadata["original"] for d in docs]
    questions = load_questions()
    embeddings, reranker = get_embeddings(), CrossEncoder(CROSS_ENCODER)
    print(f"{len(questions)} questions, {sum(map(len, questions.values()))} evidence quotes, {len(chunks)} passages")
    print("searching, about a minute ...")
    ranked = rank(questions, texts, embeddings, reranker, max(FETCH_KS))

    app = (APP_ORDER, config.FETCH_K, config.TOP_K)
    results = {
        (how, fetch_k, top_k): score(questions, chunks, ranked, fetch_k, top_k, how)
        for top_k in TOP_KS for how in ORDERS for fetch_k in FETCH_KS
        if how != "embedding" or fetch_k == FETCH_KS[-1]      # fetch_k changes nothing there
    }
    print(f"\n{'order':<10} {'fetch_k':>7} {'top_k':>6} {'found':>8} {'complete':>9}")
    print("-" * 44)
    for (how, fetch_k, top_k), (found, complete, _) in results.items():
        now = "  <- the app today" if (how, fetch_k, top_k) == app else ""
        shown = "-" if how == "embedding" else fetch_k
        print(f"{how:<10} {shown:>7} {top_k:>6} {found:>8.1%} {complete:>9.1%}{now}")

    # the app, and the best setting with the same number of passages (so the same cost)
    same_cost = {k: v for k, v in results.items() if k[2] == config.TOP_K}
    best = max(same_cost, key=lambda k: same_cost[k][:2])
    for title, key in {"THE APP TODAY": app, "BEST AT THE SAME COST": best}.items():
        missed = results[key][2]
        print(f"\n{title} ({key[0]}, fetch_k={key[1]}, top_k={key[2]}) misses {len(missed)} question(s)")
        for q, quotes in missed.items():
            print(f"  {q}")
            for quote in quotes:
                print(f"    {explain(quote, chunks, ranked[q])}: \"{quote[:70]}\"")


if __name__ == "__main__":
    main()
