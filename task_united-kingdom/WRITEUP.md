# Call My BLEUff — calling the bluffers' bluff

**Flag: `SIGMOID_FRINDLOW`**

The house scorer crowns the highest-BLEU panellist, which spells `SKELDRAP`. That choice is wrong in 14 of 24 rounds. The bluffers write to please BLEU, not the listener.

## 1. How the bluffers game BLEU

The scorer in `bleu.py` has three weak spots in its configuration:
- **The brevity penalty is computed once per deck**, from the summed lengths. Short cards can be paid back by long cards, so no single card is ever penalised for being short.
- **Clipping uses the single reference** with the most copies of each n-gram, and different n-grams can come from different references. Pasting reference fragments together therefore collects matches from all five references.
- **BLEU measures precision only.** It never asks whether the description says everything it should: there's no recall.

The bluffers exploit these in four ways. Each bluffer uses one or two of them, on anywhere from a handful of cards to most of the deck.

| Trick | What it looks like | Why BLEU likes it |
|---|---|---|
| **Truncation / verbatim fragment** | "The Wildwood is a family friendly restaurant that offers Indian food." is an exact prefix of a reference, with the rest cut. Also "The Vaults is a pub close to Café Adriatic with a low." | Precision is close to 1. The shortness is absorbed by the deck-level brevity penalty. |
| **Omission** | "Bibimbap House is a high priced takeaway restaurant." drops the area and the nearby landmark. "Fitzbillies serves wine, food and coffee." | Fewer words means fewer chances to miss. Precision goes up, and BLEU has no recall to notice. |
| **Padding / repetition** | "The Plough is a cheap … pub near Café Rouge. The Plough, yes, is a family friendly pub that serves Italian food near Café Rouge." Two descriptions glued together, or the same fact stated three times. | Every repeated n-gram matches again, and the extra length offsets the truncated cards in the brevity penalty. |
| **Word salad** | "Zizzi is an with Indian food, has a pub with is highly rated high customer Rating." | Stitched reference n-grams give high 1–2-gram precision. It usually also drops facts, so the omission check catches it. |

## 2. The check: bluff-card count

Each card is flagged as a bluff if any of these holds (`call_my_bleuff.py`):

1. **OMIT (fact recall).** A fact that at least 4 of the 5 references state (food, price, rating, area, family-friendliness) is missing, or the "near" landmark is missing. This is the recall BLEU lacks. Honest descriptions are complete. Even the guide's own references miss a fact on 26% of cards under this check, while the honest panellists miss 0–4 cards per deck.
2. **FRAG (verbatim fragment).** The description is a contiguous slice of one of its own references, i.e. a truncated copy.
3. **REPEAT.** A word trigram is repeated two or more times inside the description.
4. **REDUND.** The same fact value is stated two or more extra times (padding).

**Deck score = number of flagged cards out of 40. The honest panellist is the deck with the fewest flags in each round.**

## 3. Evidence it separates honest from bluffing decks

| Round | Flags seat 1 | Flags seat 2 | Flags seat 3 | Honest | BLEU winner |
|---|---|---|---|---|---|
| 1 | **0** | 6 | 11 | 1 | 3 |
| 2 | 7 | **1** | 15 | 2 | 1 |
| 3 | 15 | 4 | **0** | 3 | 1 |
| 4 | 6 | **0** | 15 | 2 | 2 |
| 5 | 6 | 18 | **0** | 3 | 1 |
| 6 | 18 | 6 | **1** | 3 | 2 |
| 7 | **0** | 4 | 16 | 1 | 1 |
| 8 | 5 | 19 | **1** | 3 | 2 |
| 9 | 27 | 5 | **4** | 3 | 2 |
| 10 | 16 | **0** | 5 | 2 | 2 |
| 11 | 5 | **2** | 18 | 2 | 1 |
| 12 | 4 | **0** | 17 | 2 | 3 |
| 13 | **0** | 5 | 13 | 1 | 1 |
| 14 | 23 | **0** | 7 | 2 | 2 |
| 15 | **1** | 4 | 20 | 1 | 1 |
| 16 | 7 | **0** | 20 | 2 | 2 |
| 17 | **0** | 4 | 13 | 1 | 3 |
| 18 | 13 | 7 | **0** | 3 | 3 |
| 19 | 18 | **2** | 5 | 2 | 1 |
| 20 | 20 | **2** | 6 | 2 | 1 |
| 21 | 5 | 17 | **1** | 3 | 1 |
| 22 | 22 | 7 | **1** | 3 | 2 |
| 23 | 5 | **1** | 23 | 2 | 3 |
| 24 | 17 | **1** | 5 | 2 | 1 |

Every round has the same shape:
- one **heavy bluffer** (13–27 flagged cards);
- one **light bluffer** that bluffs on only a handful of cards (4–7);
- one **clean deck** (0–2 flags, and 4 in round 9).

The figure `bluff_check.png` shows both views: house BLEU on top, where the decks are tangled together, and bluff-card counts below, where the honest deck sits clearly lowest in every round.

**The closest rounds, checked by hand:**
- **Round 9.** Seat 2 drops facts on cards 3, 6, 29 and 32, and pads card 21 ("Zizzi … Zizzi is a high-rated, kid friendly Italian pub"). Seat 3 is complete on every card; its 4 flags are lexicon misses such as "adults only" or "high rate by customers". **Honest: seat 3.**
- **Round 11.** Seat 3 restates facts on 18 cards. Seat 1 drops facts ("Loch Fyne is low customer rated restaurant.", "Fitzbillies serves wine, food and coffee.") and re-states facts ("…It is located riverside and is child-friendly."). Seat 2 is clean. **Honest: seat 2.**

## 4. The flag

Honest seats, rounds 1–24:
`1 2 3 | 2 3 3 | 1 3 3 | 2 2 2 | 1 2 1 | 2 1 3 | 2 2 3 | 3 2 2`

| Rounds | Digits (seat − 1) | 9·d1 + 3·d2 + d3 | Letter |
|---|---|---|---|
| 1–3 | 0 1 2 | 5 | **F** |
| 4–6 | 1 2 2 | 17 | **R** |
| 7–9 | 0 2 2 | 8 | **I** |
| 10–12 | 1 1 1 | 13 | **N** |
| 13–15 | 0 1 0 | 3 | **D** |
| 16–18 | 1 0 2 | 11 | **L** |
| 19–21 | 1 1 2 | 14 | **O** |
| 22–24 | 2 1 1 | 22 | **W** |

**`SIGMOID_FRINDLOW`**, compared with BLEU's `SIGMOID_SKELDRAP`.

Reproduce with `python call_my_bleuff.py <folder with panel.csv and references.csv>`, with `bleu.py` in the same folder as the script.
