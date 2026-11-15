# Switzerland

Acest folder conține un task de procesare a datelor și evaluare a unei ieșiri text. Este un exemplu de pipeline de transformare a datelor brute în rezultate standardizate.

## Ce face codul
- `main.py` — scriptul principal;
- `train-input.csv` — date de antrenare;
- `train-output.txt` — ieșirea corectă;
- `test-output.txt` — rezultat de test.

## Cum funcționează
Datele brute sunt citite și transformate prin reguli precise: normalizare, filtrare și mapare la o formă utilă de ieșire. Scriptul compară rezultatele cu fișierele de ieșire de referință pentru a valida corectitudinea.

## Rulare
```bash
python main.py
```
