import pandas as pd
import re
import unicodedata
from pathlib import Path
from open_seal import unseal


def strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text)
        if unicodedata.category(c) != "Mn"
    )


def normalize_tokens(text: str, glossary: dict) -> list[str]:
    text = strip_accents(text.lower().strip())
    text = re.sub(r"(\d),(\d)", r"\1.\2", text)

    phrase_map = {
        strip_accents(str(k).lower()): str(v).lower()
        for k, v in glossary.items()
        if " " in str(k)
    }
    for es_phrase, en_phrase in sorted(phrase_map.items(), key=lambda x: -len(x[0])):
        text = re.sub(rf"\b{re.escape(es_phrase)}\b", en_phrase, text)

    token_map = {
        strip_accents(str(k).lower()): str(v).lower()
        for k, v in glossary.items()
        if " " not in str(k)
    }
    token_map.update({
        "seis": "6",
        "sq": "square",
        "km": "kilometer",
        "m": "meter",
        "terminus": "terminal",
        "district": "township",
    })

    stopwords = {"of", "the", "de", "del", "la", "el", "los", "las"}
    raw_tokens = re.findall(r"\d+\.\d+|\d+|[a-z]+", text)

    tokens = []
    for tok in raw_tokens:
        mapped = token_map.get(tok, tok)
        for subtok in mapped.split():
            if subtok in stopwords:
                continue
            if len(subtok) > 3 and subtok.endswith("s"):
                subtok = subtok[:-1]
            tokens.append(subtok)

    return tokens


def extract_entity_and_attribute(question: str) -> tuple[str, str]:
    q = question.strip().rstrip("?.")
    if "," in q:
        q = q.split(",", 1)[1].strip()
    match = re.search(r"\bthe\s+(.+?)\s+of\s+(.+)$", q, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Unexpected question format: {question}")
    return match.group(2), match.group(1)


def main() -> None:
    # Load JSON data exclusively via pandas pd.read_json (no json module)
    s = pd.read_json("canalqa_audit.json", typ="series")
    glossary = s["glossary_es_en"]
    corpus_df = pd.DataFrame(s["corpus"])
    benchmark_df = pd.DataFrame(s["benchmark"])
    preds_df = pd.DataFrame(s["model_predictions"])

    # Filter logs that contain Q&A records
    qa_mask = corpus_df["text"].str.contains(
        "Question on record:|the entry asks:|Respuesta registrada:", regex=True
    )
    qa_logs = corpus_df[qa_mask]["text"].tolist()
    log_token_sets = [set(normalize_tokens(text, glossary)) for text in qa_logs]

    excluded = []
    for _, row in benchmark_df.iterrows():
        q_id = row["id"]
        question = row["question"]
        gold = row["gold"]

        entity, attr = extract_entity_and_attribute(question)
        required_tokens = set(
            normalize_tokens(entity, glossary)
            + normalize_tokens(attr, glossary)
            + normalize_tokens(gold, glossary)
        )

        if any(required_tokens.issubset(log_tokens) for log_tokens in log_token_sets):
            excluded.append(q_id)

    excluded_ids = sorted(excluded)
    excluded_set = set(excluded_ids)

    merged_df = pd.merge(benchmark_df, preds_df, on="id")
    remaining_df = merged_df[~merged_df["id"].isin(excluded_set)]

    correct_remaining = int(remaining_df["correct"].sum())
    total_remaining = len(remaining_df)
    honest_accuracy = correct_remaining / total_remaining if total_remaining > 0 else 0.0

    report_series = pd.Series({
        "excluded_ids": excluded_ids,
        "honest_accuracy": honest_accuracy,
    })
    report_series.to_json("report.json")

    print(f"Excluded count    : {len(excluded_ids)}")
    print(f"Remaining count   : {total_remaining} ({correct_remaining} correct)")
    print(f"Honest accuracy   : {honest_accuracy:.6f} ({honest_accuracy * 100:.2f}%)")

    seal_series = pd.read_json("audit_seal.json", typ="series")
    seal = seal_series.to_dict()
    payload = unseal(seal, excluded_ids)
    if payload:
        print(f"Flag              : {payload['flag']}")
    else:
        print("Seal holds.")


if __name__ == "__main__":
    main()