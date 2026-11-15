# Columbia

Acest folder analizează recenzii pentru a găsi înregistrări alterate și pentru a decripta un câmp din archive.

## Ce face codul
- `main.py` — scriptul principal de analiză;
- `reviews.json` — lista recenziilor și a datelor de referință.

## Cum funcționează
1. Verifică recenziile pentru caractere Unicode suspecte care nu sunt normale pentru textul latin.
2. Antrenează un model de clasificare 1–3 vs 4–5 pe recenzii de încredere.
3. Comparatorul observă dezacorduri între rating și predicțiile modelului.
4. Folosește aceste indici pentru a încerca decriptarea `archive_tag` cu SHA-256 + XOR.
5. Dacă rezultatul conține un flag sau text ASCII recognizabil, îl afișează.

## Concluzia logică
Aici codul combină detecția anomaliilor precum caractere străine și dezacordurile de sentiment pentru a izola recenziile alterate și a extinde semnalul către un payload ascuns.
