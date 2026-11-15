# Finlanda

Acest folder analizează rute între orașe din Finlanda, normalizând numele și construind rețeaua de legături.

## Ce face codul
`main.py` procesează `routes.csv` și:
- curăță spațiile și diacriticele;
- normalizează numele de localități dintre finlandeză și suedeză;
- elimină duplicatele și construiește muchii neorientate;
- calculează gradele nodurilor și verifică consistența datelor.

## Cum funcționează
1. Citește fișierul CSV cu colonne de tip `from_town` și `to_town`.
2. Normalizează numele pentru a evita varianta suedeză și finlandeză a aceluiași sat.
3. Construiește un graf neorientat în care fiecare muchie reprezintă o rută.
4. Calculul gradele este folosit pentru a identifica orașele cele mai conectate.

## Rulare
```bash
pip install pandas
python main.py
```
