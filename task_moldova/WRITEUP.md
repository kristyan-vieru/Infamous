# Feather Stories — the unregistered stork

**Flag: `SIGMOID_ANSEMO`**

## 1. Finding the stork

White Storks return to the same nest, and the register gives each bird's home.

- I measured the distance from every White Stork ring read to the nearest registered stork nest.
- **Exactly 24 reads are more than 5 km from every registered nest. All 24 come from one locality:** `L5819951`, 45.606 N, 28.121 E, Cahul district (Lower Prut), from 2016 to 2025.
- No other read in the dataset fits that ring.

Their majority reading is **RHGLWQ**, which is not in the register. But the majority reading is **not** the inscription, as the next section shows.

## 2. How rings are misread — learned from the register

I used only **unambiguous** reads: exactly one registered bird of that species within 2 km, so the true ring is known.

1. **Confusions stay inside six look-alike groups:** ARKX, BGSZ, CDOQ, EFLP, HMNW, IJTY.
2. **Majority voting fails** for most registered birds. It recovers the exact ring for only about 1 in 6 birds, and for many birds *no* letter matches. For example, FAGQKC is read EKBDAO in 39 of 40 sightings, and ASBPRA is read RGZFAR 37 times.
3. **The error is a whole-ring "twin" that depends on the viewing locality.** Within one locality, the substitution is the same for every bird: maps agree 97% across the 8 birds read at L4521004, and 100% at L10196035. 91% of reads at a locality follow that locality's main mode.
4. **Only three twin maps exist.** A 4-letter group can be split into 2 swapped pairs in exactly 3 ways:

| Map | Swaps |
| --- | --- |
| m1 | A↔K R↔X · B↔G S↔Z · C↔O D↔Q · E↔F L↔P · H↔W M↔N · I↔Y J↔T |
| m2 | A↔R K↔X · B↔Z G↔S · C↔D O↔Q · E↔L F↔P · H↔N M↔W · I↔J T↔Y |
| m3 | A↔X R↔K · B↔S G↔Z · C↔Q D↔O · E↔P F↔L · H↔M N↔W · I↔T J↔Y |

Every twin locality uses one of them. For example, FAGQKC read at L10196035 (m1) becomes EKBDAO, exactly the 39-times reading. Across all unambiguous reads: 1,285 are correct, 616 are m1 twins, 470 are m2 twins and 255 are m3 twins.

Each swap map is its own inverse, so undoing a twin means applying the same map again.

## 3. Decoding the stork

Applying each map to the majority reading RHGLWQ gives exactly three candidates:

| Undo | Ring | Evidence in the Cahul reads |
| --- | --- | --- |
| m1 | XWBPHD | none |
| **m2** | **ANSEMO** | read `AHGEWQ` shows two true m2 letters, A at position 1 and E at position 4 |
| m3 | KMZFNC | partial matches in `RHGLNC`, `RHZLNQ` |

RHGLWQ itself was ruled out (submitted and rejected), which confirms Cahul is a twin locality. Of the three inverses, **ANSEMO (m2)** is the accepted inscription.

The reads were R↔A, H↔N, G↔S, L↔E, W↔M and Q↔O: every letter of ANSEMO swapped with its m2 partner.

Code: `feather_stories.py` (`python feather_stories.py observations.csv ring_register.csv`).
