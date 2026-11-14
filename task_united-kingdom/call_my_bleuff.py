"""Call My BLEUff: catch the panellists who game BLEU and name the honest one.

Usage (from the task folder, next to bleu.py):
    python call_my_bleuff.py <folder with panel.csv and references.csv>

The check ("bluff-card count") flags a description if ANY of these holds:
  OMIT  - a fact that >=4 of the 5 references state (food, price, rating, area,
          family-friendliness) or the 'near' landmark is missing.
  FRAG  - the description is a verbatim fragment (prefix / substring) of one
          of its own references: a truncated copy, precision ~1.
  REPEAT- the description repeats a word trigram twice or more (glued /
          padded text).
  REDUND- the same fact value is stated two or more extra times (padding).
The honest deck is the one with the fewest bluff cards in its round.
"""
import os
import re
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bleu import corpus_bleu, ngrams, tokenize  # the house scorer

DATA = sys.argv[1] if len(sys.argv) > 1 else "."
refs = pd.read_csv(os.path.join(DATA, "references.csv"))
panel = pd.read_csv(os.path.join(DATA, "panel.csv"))
ref_map = refs.groupby(["round", "card"]).reference.apply(list).to_dict()

# ---------------------------------------------------------------- fact lexicon
SLOT_PRESENT = {
    "food": r"japanese|sushi|italian|pasta|spaghetti|pizza|french|english|british|indian|curry|chinese|fast[- ]?food|burger|fries|wine|breakfast|cuisine|food",
    "price": r"cheap|inexpensive|affordabl|low[- ]?(cost|price|priced)|less than|under|£|pound|euro|moderate|average[- ]price|mid[- ]?(range|price|priced)|high[- ]?(price|priced|end|cost)|expensive|pricey|costly|more than|price|priced|cost|budget|\b20\b|\b25\b|\b30\b",
    "rating": r"rat(ed|ing|ings)|star|out of 5|out of five|review|1 out|3 out|5 out|highly|poorly|score",
    "area": r"riverside|river|city cent(re|er)|centre|center|waterfront",
    "family": r"famil|kid|child|children",
}
SLOT_VALUES = {
    "food": {"japanese": r"japanese|sushi", "italian": r"italian|pasta|pizza|spaghetti", "french": r"french",
             "english": r"english|british", "chinese": r"chinese", "fast": r"fast[- ]?food|burger|fries"},
    "area": {"riverside": r"riverside|river", "centre": r"city cent|centre|center"},
    "eat": {"pub": r"\bpub\b", "coffee": r"coffee", "restaurant": r"restaurant"},
    "price": {"low": r"cheap|inexpensive|affordab|low[- ]?(cost|price|priced)|less than|budget",
              "mid": r"moderat|mid[- ]?(range|price)|average price|reasonabl",
              "high": r"expensive|pricey|costly|more than|high[- ]?(price|priced|end|cost)"},
    "rating": {"low": r"\b1 out|one out|1 star|one star|low (customer )?rat|poor|low[- ]rated",
               "mid": r"3 out|three out|3 star|three star|average (customer )?rat|rated average",
               "high": r"5 out|five out|5 star|five star|high(ly)? (customer )?rat|high[- ]rated"},
    "family": {"yes": r"(kid|child|children|family)[- ]?(s[- ])?friendly", "no": r"not (kid|child|children|family)"},
}
NEAR = re.compile(r"near (the )?([A-Z][\w'é]+( [A-Z][\w'é]+)*)")


def present(text):
    t = text.lower()
    return {k: bool(re.search(v, t)) for k, v in SLOT_PRESENT.items()}


def missing_facts(text, references):
    P = [present(r) for r in references]
    o = present(text)
    m = sum(not o[s] for s in SLOT_PRESENT if sum(p[s] for p in P) >= 4)
    names = [x.group(2) for x in (NEAR.search(r) for r in references) if x]
    if len(names) >= 3:
        landmark = max(set(names), key=names.count)
        if landmark.split()[0].lower() not in text.lower():
            m += 1
    return m


def is_fragment(text, references):
    o = tokenize(text)
    while o and o[-1] in ".!":
        o = o[:-1]
    n = len(o)
    for r in references:
        t = tokenize(r)
        if any(t[i:i + n] == o for i in range(len(t) - n + 1)):
            return True
    return False


def repeated_trigrams(text):
    return sum(c - 1 for c in ngrams(tokenize(text), 3).values() if c > 1)


def redundant_facts(text):
    low = text.lower()
    return sum(max(0, len(re.findall(rx, low)) - 1)
               for d in SLOT_VALUES.values() for rx in d.values())


# ---------------------------------------------------------------- per card
rows = []
for _, x in panel.iterrows():
    R = ref_map[(x["round"], x.card)]
    omit = missing_facts(x.text, R) > 0
    frag = is_fragment(x.text, R)
    rep = repeated_trigrams(x.text) >= 2
    red = redundant_facts(x.text) >= 2
    rows.append(dict(round=x["round"], card=x.card, seat=x.seat, OMIT=omit, FRAG=frag,
                     REPEAT=rep, REDUND=red, bluff=omit or frag or rep or red))
cards = pd.DataFrame(rows)

# ---------------------------------------------------------------- per deck
bleu_rows = []
for (rnd, seat), deck in panel.groupby(["round", "seat"]):
    res = corpus_bleu(list(deck.text), [ref_map[(rnd, c)] for c in deck.card])
    bleu_rows.append(dict(round=rnd, seat=seat, bleu=res["bleu"]))
decks = cards.groupby(["round", "seat"])[["OMIT", "FRAG", "REPEAT", "REDUND", "bluff"]].sum()
decks = decks.join(pd.DataFrame(bleu_rows).set_index(["round", "seat"]))

pd.set_option("display.width", 220)
print("Bluff cards per deck (out of 40) and house BLEU:\n")
print(decks.unstack("seat").round(3).to_string())

bluff = decks.bluff.unstack()
bl = decks.bleu.unstack()
honest = bluff.idxmin(axis=1)
bleu_pick = bl.idxmax(axis=1)
summary = pd.DataFrame({"honest_seat": honest,
                        "honest_bluffs": bluff.min(axis=1),
                        "next_lowest_bluffs": bluff.apply(lambda r: sorted(r)[1], axis=1),
                        "BLEU_winner": bleu_pick})
print("\nVerdict per round:\n", summary.to_string())


def decode(seats):
    w = ""
    for i in range(0, len(seats), 3):
        d1, d2, d3 = (s - 1 for s in seats[i:i + 3])
        w += chr(ord("A") + 9 * d1 + 3 * d2 + d3)
    return w


print("\nBLEU's word  : SIGMOID_" + decode(list(bleu_pick)))
print("Honest word  : SIGMOID_" + decode(list(honest)))

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
for seat, mk in zip([1, 2, 3], ["o", "s", "^"]):
    ax[0].scatter(bl.index, bl[seat], marker=mk, label=f"seat {seat}")
    ax[1].scatter(bluff.index, bluff[seat], marker=mk, label=f"seat {seat}")
ax[1].scatter(honest.index, [bluff.loc[r, s] for r, s in honest.items()], s=160,
              facecolors="none", edgecolors="k", label="honest (min)")
ax[0].set_ylabel("house BLEU")
ax[1].set_ylabel("bluff cards (of 40)")
ax[1].set_xlabel("round")
ax[1].set_xticks(range(1, 25))
for a in ax:
    a.legend(frameon=False, ncol=4)
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("bluff_check.png", dpi=120)
print("figure: bluff_check.png")
