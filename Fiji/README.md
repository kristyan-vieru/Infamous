# Fiji

Acest folder implementează o strategie pentru un joc de pescuit în care trebuie selectat un loc de pescuit pentru a maximiza captura medie.

## Ce face codul
- `main.py` — strategie principală;
- `reef.py` — simulatorul recifului;
- `evaluation_script.py` — evaluatorul;
- `train-input.json` și `train-output.json` — date pentru antrenare.

## Cum funcționează
1. Fiecare zi începe cu o permutare a locurilor.
2. Programul explorează fiecare loc inițial.
3. Pe baza capturilor observate, estimează probabilitatea unui banc și media capturii la fiecare loc.
4. Folosește Thompson sampling sau o variantă apropiată pentru a alege următorul loc.
5. Actualizează statisticile după fiecare aruncare.

## Observație
Sarcina este de tip bandit multi-arm, cu locuri care au distribuții diferite. Strategia bună învață treptat care loc generează cele mai mari capturi, fără a se baza pe ordinea fixă a locurilor.
