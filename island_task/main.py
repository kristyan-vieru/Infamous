import csv
import unicodedata
from decimal import Decimal, ROUND_HALF_UP


def read_text(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def fix_name(s):
    s = s.strip(" \t\r\n")
    for _ in range(3):
        if s.isascii():
            break
        try:
            b = bytearray()
            for ch in s:
                try:
                    b += ch.encode("cp1252")
                except UnicodeEncodeError:
                    b += ch.encode("latin-1")
            fixed = b.decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            break
        if fixed == s:
            break
        s = fixed
    return unicodedata.normalize("NFC", s)


def to_celsius(raw, unit):
    v = Decimal(raw.strip().replace(",", ".").replace(" ", ""))
    if "F" in unit.upper():
        v = (v - Decimal(32)) * Decimal(5) / Decimal(9)
    v = v.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    if v == 0:
        v = Decimal("0.0")
    return v


def main():
    text = read_text("test-input.csv").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    # sari peste preambul (comentarii # și linii goale) până la antet
    start = 0
    for i, ln in enumerate(lines):
        if ln.strip(" \t").lower().startswith("reading_id"):
            start = i
            break

    data_lines = [
        l for l in lines[start:]
        if l.strip(" \t") and not l.lstrip(" \t").startswith("#")
    ]

    reader = csv.DictReader(data_lines, delimiter=";")
    rows = {}
    for r in reader:
        r = {k.strip(): (v or "").strip(" \t\r\n") for k, v in r.items() if k}
        if not r.get("reading_id"):
            continue
        rid = int(r["reading_id"])
        if rid in rows:  # duplicat retransmis -> păstrăm prima apariție
            continue
        rows[rid] = (
            fix_name(r["station_name"]),
            to_celsius(r["temperature_raw"], r["unit"]),
            r["reading_date"],
        )

    with open("test-output.csv", "w", encoding="utf-8", newline="") as f:
        f.write("reading_id,station_name,temperature_c,reading_date\n")
        for rid in sorted(rows):
            name, temp, date = rows[rid]
            f.write(f"{rid},{name},{temp},{date}\n")


if __name__ == "__main__":
    main()