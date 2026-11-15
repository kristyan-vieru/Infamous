# United Kingdom task

Acest folder conține un task de evaluare a textului prin metrici și procese de comparație. Scopul principal este să se compare rezultatele generate de un system cu referințe multiple.

## Ce face codul
- `call_my_bleuff.py` — scriptul principal;
- `bleu.py` — implementarea metricii BLEU;
- `panel.csv` și `references.csv` — date de evaluare;
- `baseline_solution.py` — soluție de bază;
- `WRITEUP.md` — documentație.

## Cum funcționează
1. Se generează unele texte sau răspunsuri.
2. Se compară cu o colecție de referințe folosind scoruri de similitudine.
3. Măsura BLEU este folosită pentru a evalua gradul de apropiere de rezultatul dorit.
4. În final, rezultatele sunt interpretate și validate.

## Ideea generală
Acesta este un task de metrică și analiza textuală: nu este atât despre generarea textului cât despre cel mai bun mod de a măsura cât de aproape este un răspuns de referința corectă.
