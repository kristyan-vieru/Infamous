# Egypt task

Acest folder transformă text de tip `cheie: valoare` într-un format JSON Lines.

## Ce face codul
- `main.py` — parser principal;
- `test-input.txt` — date brute de intrare;
- `test-output.txt` — ieșire de referință.

## Cum funcționează
1. Citește fișierul text și separă liniile.
2. Împarte câmpurile pe `|` și elimină zgomotul, spațiile inutile și semnele de pagină.
3. Detectează perechile `cheie: valoare` și normalizează tipurile de date.
4. Convertește valori goale în `null`, booleeni, numere și șiruri.
5. Scrie rezultatul într-un format JSON care păstrează ordinea cheilor.

## Ideea logică
Este un parser robust, construit pentru câmpuri messy și pentru texte cu zgomot la margini, unde datele sunt semi-structurate.
