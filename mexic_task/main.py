import csv
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from itertools import combinations

ABBREV = {
    "int": "interior", "cor": "corredor", "priv": "privada", "ret": "retorno",
    "peat": "peatonal", "and": "andador", "av": "avenida", "blvd": "boulevard",
    "c": "calle",
}


def strip_accents(text):
    text = unicodedata.normalize("NFD", text or "")
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def address_tokens(address):
    text = strip_accents(address).lower()
    text = re.sub(r"\bc\.?\s?jon\b", "callejon", text)
    tokens = re.findall(r"[a-z0-9]+", text)
    return sorted(ABBREV.get(t, t) for t in tokens)


def find_input(argv):
    if len(argv) > 1 and os.path.isfile(argv[1]):
        return argv[1]
    for name in ("test-input.csv", "input.csv", "train-input.csv"):
        if os.path.isfile(name):
            return name
    for name in sorted(os.listdir(".")):
        if name.lower().endswith(".csv"):
            return name
    sys.exit("Nu am gasit fisierul CSV de intrare")


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def compute_matches(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(address_tokens(r["address"]))].append(r["record_id"])
    pairs = set()
    for ids in groups.values():
        for a, b in combinations(sorted(set(ids)), 2):
            pairs.add((a, b))
    return sorted([a, b] for a, b in pairs)


def main():
    in_path = find_input(sys.argv)
    rows = read_rows(in_path)
    result = {"matches": compute_matches(rows)}
    text = json.dumps(result, ensure_ascii=False)
    # Platforma cauta "test-output.json" langa script / in directorul curent.
    targets = ["test-output.json"]
    if len(sys.argv) > 2:
        targets.append(sys.argv[2])
    here = os.path.dirname(os.path.abspath(__file__))
    targets.append(os.path.join(here, "test-output.json"))
    for out_path in dict.fromkeys(targets):
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(text)
        except OSError:
            pass
    print("OK: %d perechi scrise in test-output.json" % len(result["matches"]))


if __name__ == "__main__":
    main()