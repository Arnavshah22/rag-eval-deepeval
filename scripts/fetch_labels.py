"""
scripts/fetch_labels.py -- download the drug labels that form the corpus.

    uv run python -m scripts.fetch_labels                 # download from openFDA
    uv run python -m scripts.fetch_labels --raw dump.json # rebuild from a saved download

Source: openFDA drug label API (https://open.fda.gov/apis/drug/label/).
openFDA data is public domain (CC0). Credit: U.S. Food and Drug Administration.

Each drug is pinned to one label by its set_id. A manufacturer can still publish a
new version under the same set_id, so after a download run the tests: they check
that every golden question is still supported by the text.
"""

import argparse
import json
import re
import urllib.request
from pathlib import Path

LABELS_DIR = Path("data/labels")
API = "https://api.fda.gov/drug/label.json?search=set_id:{set_id}&limit=1"

SET_IDS = {
    "metformin":     "9c33414b-5dbb-4ce9-910b-9480d45e50ee",
    "lisinopril":    "cfd31165-5902-4c94-8fff-2940faa983c1",
    "atorvastatin":  "632834e7-fe29-7a26-e063-6294a90a0484",
    "amlodipine":    "b4cc6d7e-923b-e81c-e053-2995a90a0731",
    "levothyroxine": "412fc3f4-d9e0-49c5-b042-a6010aea7e5e",
    "omeprazole":    "afda9d2c-b141-4c32-a5b4-e850974b30a3",
    "warfarin":      "ba8b4ead-d080-91e7-e053-2995a90a82fe",
    "albuterol":     "17858afa-dcdf-4612-b475-3b6baadfb639",
    "losartan":      "35856cd6-3fc7-2c03-e063-6294a90a2f69",
    "amoxicillin":   "42f935ca-45ba-4b3e-8b40-9b2d4eb56281",
}

# openFDA field -> the name shown to the model and the user
SECTIONS = {
    "boxed_warning": "Boxed Warning",
    "indications_and_usage": "Indications and Usage",
    "dosage_and_administration": "Dosage and Administration",
    "dosage_forms_and_strengths": "Dosage Forms and Strengths",
    "contraindications": "Contraindications",
    "warnings_and_cautions": "Warnings and Precautions",
    "drug_interactions": "Drug Interactions",
    "pregnancy": "Pregnancy",
    "pediatric_use": "Pediatric Use",
    "geriatric_use": "Geriatric Use",
    "overdosage": "Overdosage",
    "how_supplied": "How Supplied",
    "storage_and_handling": "Storage and Handling",
}


def clean_label(drug: str, raw: dict) -> dict:
    """Keep the sections we use and normalise whitespace. The wording is untouched."""
    sections = {
        title: re.sub(r"\s+", " ", " ".join(raw[field])).strip()
        for field, title in SECTIONS.items()
        if raw.get(field)
    }
    return {
        "drug": drug,
        "manufacturer": raw["openfda"]["manufacturer_name"][0],
        "set_id": raw["set_id"],
        "version": raw["version"],
        "effective_date": raw["effective_time"],
        "source_url": API.format(set_id=raw["set_id"]),
        "sections": sections,
    }


def download(set_id: str) -> dict:
    with urllib.request.urlopen(API.format(set_id=set_id), timeout=30) as response:
        return json.load(response)["results"][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--raw", help="JSON list of openFDA label records, instead of downloading")
    args = parser.parse_args()

    saved = {}
    if args.raw:
        saved = {r["set_id"]: r for r in json.loads(Path(args.raw).read_text(encoding="utf-8"))}

    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    for drug, set_id in SET_IDS.items():
        raw = saved[set_id] if args.raw else download(set_id)
        label = clean_label(drug, raw)
        path = LABELS_DIR / f"{drug}.json"
        path.write_text(json.dumps(label, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{drug:<14} version {label['version']:<4} {len(label['sections'])} sections")


if __name__ == "__main__":
    main()
