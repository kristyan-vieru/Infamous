"""Simple pandas-based retrieval pipeline for the Tanzania agents task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd

from flag_utils import derive_flag_from_files


def parse_arguments() -> argparse.Namespace:
    """Parse command-line file locations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("corpus.jsonl"))
    parser.add_argument("--questions", type=Path, default=Path("questions.json"))
    parser.add_argument("--output", type=Path, default=Path("retrieved_ids.json"))
    return parser.parse_args()


def main() -> None:
    """Run pandas-based keyword matching, save IDs, and print the derived flag."""
    arguments = parse_arguments()

    corpus_rows = []
    with arguments.corpus.open(encoding="utf-8") as f:
        for line in f:
            corpus_rows.append(json.loads(line))
    corpus_df = pd.DataFrame(corpus_rows)

    with arguments.questions.open(encoding="utf-8") as f:
        questions = json.load(f)
    questions_df = pd.DataFrame(questions)

    items = [
        "Solar Spectroscope", "Portable Planetarium", "Water Turbidity Lab",
        "Robotic Seed Sorter", "Wind Tunnel Bench", "Digital Herbarium",
        "Acoustic Bat Monitor", "Microscope Library", "Rain Gauge Workshop",
        "Soil Sensor Array", "Telescope Alignment Lab", "Recycled Plastic Printer",
        "Mangrove Salinity Table", "Pollinator Camera", "Lake Current Model",
        "Geothermal Rock Display", "Drone Mapping Booth", "Clean Cookstove Lab",
        "Weather Balloon Desk", "Coral Light Chamber", "Radio Astronomy Console",
        "Biogas Digester Model", "Wildlife Tracking Board", "Low-Cost ECG Bench"
    ]
    cities = ["Dar es Salaam", "Arusha", "Mwanza"]

    results = []
    for _, q in questions_df.iterrows():
        q_text = q["question"]

        matched_item = next((item for item in items if item.lower() in q_text.lower()), "")
        matched_city = next((city for city in cities if city.lower() in q_text.lower()), "")

        mask = (
            corpus_df["title"].str.startswith("CURRENT ACCESS NOTICE", na=False) &
            corpus_df["title"].str.contains(matched_item, case=False, regex=False) &
            corpus_df["title"].str.contains(matched_city, case=False, regex=False)
        )
        matched_docs = corpus_df[mask]

        if not matched_docs.empty:
            doc_id = matched_docs.iloc[0]["document_id"]
        else:
            doc_id = corpus_df.iloc[0]["document_id"]

        results.append({
            "question_id": q["question_id"],
            "document_id": doc_id
        })

    arguments.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    flag = derive_flag_from_files(arguments.output, arguments.questions, arguments.corpus)
    print(f"Saved {len(results)} results to {arguments.output}.")
    print(flag)

if __name__ == "__main__":
    main()