import json
import hashlib
import unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

with open("Columbia/reviews.json", "r", encoding="utf-8") as f:
    data = json.load(f)

trusted = data["trusted_reference"]
samples = data["samples"]
all_records = samples + trusted

# --- PARTEA 1: Detecția anomaliilor Unicode (Indiciul 1) ---
def is_suspect_unicode(ch):
    if ord(ch) <= 127:
        return False
    cat = unicodedata.category(ch)
    name = unicodedata.name(ch, "")
    # Permitem punctuația obișnuită (P*) și literele latine cu accente (L* cu LATIN în nume)
    if cat.startswith("P"):
        return False
    if cat.startswith("L") and "LATIN" in name:
        return False
    # Orice altceva (chirilic, grecesc, caractere invizibile Cf/Mn/Zs neobișnuite etc.) este suspect
    return True

unicode_suspects = set()
for s in samples:
    text = f"{s.get('summary', '')} {s.get('review_text', '')}"
    if any(is_suspect_unicode(ch) for ch in text):
        unicode_suspects.add(s["sample_index"])

print(f"Anomalii Unicode găsite ({len(unicode_suspects)}): {sorted(unicode_suspects)}")

# --- PARTEA 2: Clasificator binar 1-3 vs 4-5 cu TF-IDF (unigrame + bigrame) ---
X_train = [f"{r.get('summary', '')} {r.get('review_text', '')}" for r in trusted]
# Clasa 0: note 1-3, Clasa 1: note 4-5
y_train = [1 if r["rating"] >= 4 else 0 for r in trusted]

vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
X_tr = vec.fit_transform(X_train)

clf = LogisticRegression(C=2.0, max_iter=1000)
clf.fit(X_tr, y_train)

X_test = [f"{s.get('summary', '')} {s.get('review_text', '')}" for s in samples]
probs = clf.predict_proba(vec.transform(X_test))

rating_disagreements = []
for s, p in zip(samples, probs):
    actual_cls = 1 if s["rating"] >= 4 else 0
    pred_cls = 1 if p[1] >= 0.5 else 0
    confidence = max(p[0], p[1])
    if actual_cls != pred_cls:
        rating_disagreements.append((confidence, s["sample_index"], s["rating"], round(p[1], 3), s["summary"]))

rating_disagreements.sort(reverse=True)
print(f"Dezacorduri totale 1-3 vs 4-5: {len(rating_disagreements)}")

# --- PARTEA 3: Combinarea și testarea automată pentru decriptarea flag-ului ---
def try_decrypt(idxs):
    sorted_idxs = sorted(set(idxs))
    payload = ",".join(map(str, sorted_idxs)).encode("utf-8")
    mask = hashlib.sha256(payload).digest()

    for rec in all_records:
        tag = rec.get("archive_tag")
        if not tag:
            continue
        raw = bytes.fromhex(tag)
        xored = bytes(b ^ mask[i % len(mask)] for i, b in enumerate(raw)).rstrip(b"\x00")
        if b"SIGMOID" in xored or (len(xored) >= 6 and all(32 <= b <= 126 for b in xored)):
            print(f"\n[SUCCES!] Flag găsit: {xored.decode('utf-8')}")
            print(f"Total înregistrări alterate ({len(sorted_idxs)}): {sorted_idxs}")
            return True
    return False

# Testăm mai întâi doar Unicode, apoi Unicode + top K dezacorduri de rating
if not try_decrypt(unicode_suspects):
    for k in range(1, len(rating_disagreements) + 1):
        combined = unicode_suspects | {x[1] for x in rating_disagreements[:k]}
        if try_decrypt(combined):
            break
    else:
        print("\nNu s-a decriptat automat. Top 20 dezacorduri de rating cu încredere mare:")
        for conf, idx, rat, p1, summ in rating_disagreements[:20]:
            print(f"Idx {idx:4d} | Rating: {rat} | P(4-5): {p1:.3f} | Conf: {conf:.3f} | {summ[:55]}")