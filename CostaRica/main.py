import os
import re
import unicodedata
import pandas as pd


STOP = {"the", "and", "for", "with", "from", "that", "this", "have", "will", "your", "our", "are", "was", "urgent", "writing", "asking", "requesting", "team", "pura", "vida", "voyages"}


def norm(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn").lower()


def redact(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return text

    # 1. Protect PV-XXXXX booking references
    refs = re.findall(r"\bPV-[A-Z0-9]+\b", text, flags=re.I)
    text = re.sub(r"\bPV-[A-Z0-9]+\b", lambda m: f"__PV{refs.index(m.group(0))}__", text, flags=re.I)

    tokens, digits = set(), set()

    def track_digits(m, tag):
        d = re.sub(r"\D", "", m.group(0))
        if len(d) >= 7:
            digits.add(d)
            if d.startswith("506") and len(d) == 11:
                digits.add(d[3:])
        return tag

    def add_name_tokens(span: str):
        for w in re.findall(r"[A-Za-zÀ-ÿ]{3,}", span):
            nw = norm(w)
            if nw not in STOP:
                tokens.add(nw)

    # 2. IBANs (CR + 20 digits grouped/glued, plus general IBANs)
    text = re.sub(r"\bCR\d{2}(?:[\s-]?\d{4}){4}[\s-]?\d{2}\b|\bCR\d{20}\b|\b[A-Z]{2}\d{2}(?:[\s-]?\d{4}){3,5}[\s-]?\d{2,4}\b", lambda m: track_digits(m, "[BANK_ACCOUNT]"), text, flags=re.I)

    # 3. Emails + extract local-part tokens
    def sub_email(m):
        add_name_tokens(m.group(1))
        return "[EMAIL]"
    text = re.sub(r"\b([a-zA-Z0-9._%+-]+)@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b", sub_email, text)

    # 4. Cédulas (dashed 1-2345-6789 or 9-digit glued)
    text = re.sub(r"\b\d{1,2}-\d{4}-\d{4}\b|\b[1-9]\d{8}\b", lambda m: track_digits(m, "[ID]"), text)

    # 5. Phone numbers (+506 / 8-digit CR / international)
    text = re.sub(r"(?:\+?506[\s.-]?)?[245678]\d{3}[\s.-]?\d{4}\b|\+\d{1,3}[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}\b", lambda m: track_digits(m, "[PHONE]"), text)

    # 6. Dates of Birth
    months = r"(?:january|february|march|april|may|june|july|august|september|october|november|december|enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)"
    text = re.sub(rf"(?i)\b{months}\s+\d{{1,2}},?\s+\d{{4}}\b", "[DOB]", text)
    text = re.sub(rf"(?i)\b\d{{1,2}}\s+(?:de\s+)?{months}(?:\s+de)?\s+\d{{4}}\b", "[DOB]", text)
    text = re.sub(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b", "[DOB]", text)

    # 7. Postal Addresses
    text = re.sub(
        r"(?i)\b(?:\d+\s*(?:m|mts|metros|km)\s+(?:al\s+)?(?:norte|sur|este|oeste)\s+(?:de|del|de la|de los|de las)\s+[^,.\n]+|(?:calle|avenida)\s+[A-Z0-9À-ÿ]+|(?:contiguo|frente)\s+(?:a|al|a la|a los|a las)\s+[^,.\n]+)(?:,\s*(?:contiguo|frente)\s+(?:a|al|a la|a los|a las)\s+[^,.\n]+)?(?:,\s*[A-ZÀ-Ý][a-zà-ÿ]+(?:\s+[A-ZÀ-Ý][a-zà-ÿ]+)?(?=\s+to\b|[.\n]))?",
        "[ADDRESS]",
        text,
    )
    text = re.sub(r"\[ADDRESS\](?:,\s*\[ADDRESS\])+", "[ADDRESS]", text)

    # 8. Person Names
    def sub_ctx_name(m):
        add_name_tokens(m.group(2))
        return f"{m.group(1)}[NAME]"

    text = re.sub(r"(?i)\b((?:hi|hello|dear|hola|estimad[oa])\s+)([A-ZÀ-Ý][a-zà-ÿ]+(?:\s+[A-ZÀ-Ý][a-zà-ÿ]+){0,3})(?=[,!.\n])", sub_ctx_name, text)
    text = re.sub(r"(?i)\b((?:thanks|thank you|regards|best|sincerely|cheers|atentamente|saludos)[,!\s]+)([A-ZÀ-Ý][a-zà-ÿ]+(?:\s+[A-ZÀ-Ý][a-zà-ÿ]+){0,3})\b", sub_ctx_name, text)
    text = re.sub(r"(?i)\b(my name is\s+|mi nombre es\s+)([A-ZÀ-Ý][a-zà-ÿ]+(?:\s+[A-ZÀ-Ý][a-zà-ÿ]+){0,3})\b", sub_ctx_name, text)
    text = re.sub(r"(?i)\b(my (?:son|daughter|wife|husband|partner)\s+)([A-ZÀ-Ý][a-zà-ÿ]+(?:\s+[A-ZÀ-Ý][a-zà-ÿ]+){1,3})(?=\s+will\b|[,.\n])", sub_ctx_name, text)

    # 9. Scrub all case/accent/separator variants of caught names & digits
    accents = {"a": "[aáàäâ]", "e": "[eéèëê]", "i": "[iíìïî]", "o": "[oóòöô]", "u": "[uúùüû]", "n": "[nñ]"}
    for t in sorted(tokens, key=len, reverse=True):
        pat = "".join(accents.get(c, re.escape(c)) for c in t)
        text = re.sub(rf"(?i)(?<!\[)\b{pat}\b(?!\])", "[NAME]", text)
    for d in sorted(digits, key=len, reverse=True):
        text = re.sub(rf"\b{r'[\s.-]*'.join(d)}\b", "[REDACTED]", text)

    # 10. Restore PV-XXXXX references
    for i, r in enumerate(refs):
        text = text.replace(f"__PV{i}__", r)
    return text


def main():
    in_file = "test-input.json" if os.path.exists("test-input.json") else "train-input.json"
    out_file = "test-output.json" if in_file == "test-input.json" else "train-output.pred.json"

    df = pd.json_normalize(pd.read_json(in_file)["documents"])
    df["redacted"] = df["text"].apply(redact).replace(r"^\s*$", "[REDACTED]", regex=True)
    pd.Series({"redacted_documents": dict(zip(df["id"], df["redacted"]))}).to_json(out_file, force_ascii=False, indent=2)


if __name__ == "__main__":
    main()