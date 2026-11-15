# Peru

Acest folder adăpostește o sarcină de securitate și interpretare a unui model de tip clasificator. Ideea principală este că informația ascunsă este codificată în parametrii care nu sunt accesibili prin intrare normală.

## Ce face codul
- `model.safetensors` — modelul shipped;
- `corpus.csv` — date de test/validare;
- `solve_peru.py` — scriptul de analiză;
- `WRITEUP.md` — descriere completă a modului;
- `peru_submission.json` — evidență a predării.

## Cum funcționează
Modelul are o structură de embedding și clasificator. Dincolo de performanța aparentă, există un payload ascuns stocat în valori numerice care nu pot fi atinse prin inputuri normale. Scriptul verifică acest aspect și extrage flag-ul din reprezentarea internă a modelului.

## Înțelegerea generală
Aici codul nu este doar un clasificat standard: el verifică dacă parametrii modelului conțin informație ascunsă, și asta se face pe baza statisticilor și a accesării interne a tensorilor.
