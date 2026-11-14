import csv
import json
import re
import sys
import unicodedata
from collections import defaultdict
from itertools import combinations

# Abrevieri -> forma completă (după ce am scos diacriticele și am trecut totul cu litere mici)
ABBREV = {
    "int": "interior",
    "cor": "corredor",
    "priv": "privada",
    "ret": "retorno",
    "peat": "peatonal",
    "and": "andador",
    "av": "avenida",
    "blvd": "boulevard",
    "c": "calle",
}


def strip_accents(text):
    text = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def address_key(address):
    text = strip_accents(address).lower()
    # "C.jon", "Cjon", "C jon" -> "callejon" (înainte de a tăia după puncte)
    text = re.sub(r"\bc\.?\s?jon\b", "callejon", text)
    tokens = re.findall(r"[a-z0-9]+", text)
    tokens = [ABBREV.get(t, t) for t in tokens]
    # ordinea contează puțin (numărul străzii poate fi la început sau după nume)
    return tuple(sorted(tokens))


def main():
    in_path = sys.argv[1] if len(sys.argv) > 1 else "train-input.csv"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "output.json"

    groups = defaultdict(list)
    with open(in_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            groups[address_key(row["address"])].append(row["record_id"])

    matches = []
    for ids in groups.values():
        for a, b in combinations(sorted(ids), 2):
            matches.append([a, b])

    result = {"matches": matches}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()