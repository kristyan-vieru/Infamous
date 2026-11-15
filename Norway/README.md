# Norway

Acest folder conține un model și date tabulare pentru un task de clasificare sau inferență predictivă.

## Ce face codul
- `main.py` — logica principală;
- `model.joblib` — model serializat;
- `train-input.csv`, `train-output.csv`, `test-input.csv`, `test-output.csv` — date de instruire și evaluare;
- `requirements.txt` — dependențe.

## Cum funcționează
1. Datele sunt încărcate din CSV.
2. Modelul este pregătit și antrenat sau folosit pentru predicții.
3. Scriptul aplică transformări asupra datelor și compară rezultatele cu etichetele de ieșire.
4. Scorurile sunt evaluate pentru a valida performanța.

## Rulare
```bash
pip install -r requirements.txt
python main.py
```
