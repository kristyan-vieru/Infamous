# Costa Rica

Acest folder conține o soluție pentru redactarea informațiilor personale din mesaje.

## Ce face codul
`main.py` analizează texte și înlocuiește entități sensibile precum:
- nume
- adrese
- e-mailuri
- numere de telefon
- date de naștere
- conturi bancare
- coduri de identificare

## Cum funcționează
1. Protejează referințele temporare și codurile speciale.
2. Detectează date bancare, e-mailuri și ID-uri.
3. Identifică numerele de telefon și datele calendaristice.
4. Găsește adrese și nume din context.
5. Înlocuiește în mod consecvent toate aparițiile cunoscute cu etichete precum `[NAME]`, `[EMAIL]`, `[PHONE]`.

## Fișiere de date
- `train-input.json` — date de antrenare;
- `train-output.json` — ieșirea de referință.
- `test-input.json` — intrare de test, dacă există.

## Rulare
```bash
python main.py
```
