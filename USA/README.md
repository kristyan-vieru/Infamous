# USA

Acest folder conține un task de învățare automată de tip date tabulare, cu fișiere de intrare și ieșire pentru antrenare și test.

## Ce face codul
- `main.py` — scriptul principal;
- `train-input.json` și `train-output.json` — date de antrenare;
- `test-input.json` și `test-output.json` — date de test.

## Cum funcționează
În mod tipic, codul citește dataset-ul, aplică o transformare, extrage trăsături și generează predicții. Compararea cu `train-output.json` și `test-output.json` validează dacă modelul sau logica aplicației reproduce rezultatele dorite.

## Sfaturi
Începe cu `main.py` și verifică înregistrările de test pentru a înțelege structure of the data and output format.
