# Romania

Acest folder organizează o sarcină de date și predicție. Ideea principală este să înțeleagă niște date tabulare, să le prelucrezi și să le evaluezi cu un model sau o soluție de referință.

## Ce face codul
- `main.py` — scriptul principal;
- `baseline_solution.py` — soluție de bază;
- `evaluation_script.py` — evaluatorul;
- `dataset/` — fișierele de date;
- `predictions.csv` — rezultate de predicție.

## Cum funcționează
1. Se încarcă datele din `dataset/`.
2. Se aplică o transformare/curățare adecvată.
3. Se generează predicții printr-o soluție sau un model.
4. `evaluation_script.py` compară rezultatele cu etichetele/ieșirile de referință.

## Sfaturi
Începe cu `main.py` și apoi verifică `evaluation_script.py` pentru semnificația exactă a formatelor de intrare și ieșire.
