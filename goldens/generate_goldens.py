"""
Draft extra golden questions with the DeepEval Synthesizer. These are DRAFTS: check
every one against the label before you copy it into a golden set.

    uv run python -m goldens.generate_goldens
"""
import json, random

from deepeval.synthesizer import Synthesizer

from src.retriever import build_chunks

# --- generate ---
chunks = [c.page_content for c in build_chunks()]
sample = random.sample(chunks, min(15, len(chunks)))     # ~12 chunks -> keep the set small
contexts = [[c] for c in sample]                          # each context = one chunk

synthesizer = Synthesizer(model="gpt-4.1-mini")                # the generator/critic model -- pin it
goldens = synthesizer.generate_goldens_from_contexts(
    contexts=contexts,
    include_expected_output=True,       # <-- THIS gives you the ideal_answer
    max_goldens_per_context=1,          # 1 question per chunk -> ~12 goldens
)


# --- convert to YOUR schema (id / query / ideal_answer / source) ---
rows = []
for i, g in enumerate(goldens, 1):
    rows.append({
        "id": f"g{i:03d}",
        "query": g.input,
        "ideal_answer": g.expected_output,
        "source": g.context[0].split("\n")[0],   # the [Drug | Section] tag
    })

with open("goldens/drafts.json", "w") as f:
    json.dump(rows, f, indent=2, ensure_ascii=False)

print(f"wrote {len(rows)} DRAFT goldens -> goldens/drafts.json")
print("!! REVIEW EVERY ONE before using: check grounding, trim padding, fix leading questions.")