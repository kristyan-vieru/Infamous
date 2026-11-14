#!/usr/bin/env python3
import json
import re
from pathlib import Path

FIELD_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:(.*)$", re.DOTALL)
INT_RE = re.compile(r"^-?(0|[1-9][0-9]*)$")


def convert_value(raw: str):
    v = raw.strip()
    if v == "":
        return None
    if v == "true":
        return True
    if v == "false":
        return False
    if INT_RE.match(v):
        return int(v)
    return v


def parse_line(line: str) -> dict:
    record = {}
    for segment in line.split("|"):
        seg = segment.strip()
        m = FIELD_RE.match(seg)
        if not m:
            continue
        key = m.group(1).strip()
        record[key] = convert_value(m.group(2))
    return record


def main():
    base = Path(__file__).resolve().parent
    text = (base / "test-input.txt").read_text(encoding="utf-8")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    out = [json.dumps(parse_line(l.rstrip("\r")), ensure_ascii=False) for l in lines]
    (base / "test-output.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()