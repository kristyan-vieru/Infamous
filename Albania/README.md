# Albania

Acest folder conține un detector online pentru anomalii în citirile senzorilor unei zone de bunker.

## Ce face codul
Fișierul principal este `detector.py`. El păstrează o stare separată pentru fiecare zonă (`bunker_zone`) și, la fiecare nouă citire, recomputează valorile de referință și scorul de anomalie.

### Flux principal
1. Primește o înregistrare cu măsurători precum temperatură, umiditate, vibrații, presiune, CO₂ și nivel acustic.
2. Curăță valorile lipsă sau nefinite și stabilește statisticile de referință.
3. Calculează scoruri z pentru fiecare caracteristică și combină dovezi punctuale, colective și de deriva.
4. Transformă evidența într-un scor final între 0 și 1.
5. Actualizează istoricul de valori curate și statele per zonă.

## Cum este folosit
- `train-input.csv` conține date de exemplu.
- `train-output.csv` are etichetele de referință.

## Rulare
```bash
python detector.py
```
Dacă folosești scriptul ca bibliotecă, importezi `Detector` și apelezi `update(reading)` pentru fiecare măsurătoare în ordine cronologică.
