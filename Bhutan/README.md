# Bhutan

Acest folder reconstruiește o imagine dintr-un set de benzi verticale. Este un exemplu clasic de problemă de reconstrucție a imaginii și potrivire de margini.

## Ce face codul
Fișierele principale sunt:
- `main.py` — rezolvă ordinea benzii și reconstruiește imaginea;
- `input/` — fișierele `.png` cu fâșii individuale;
- `reconstructed_image.png` — rezultatul final;
- `reconstructed_order.json` — ordinea de reasamblare;
- `requirements.txt` — dependențe Python.

## Cum funcționează
1. Scriptul încarcă toate imaginile din `input/`.
2. Pentru fiecare pereche de benzi, calculează costul potrivirii între marginea dreaptă a unei benzi și marginea stângă a celeilalte.
3. Folosește o strategie de căutare a ordinii optime (în general greedy sau de potrivire locală) pentru a evita buclele.
4. Reasamblează imaginea prin concatenare orizontală.
5. Salvează rezultatul în `reconstructed_image.png` și secvența în JSON.

## Rulare
```bash
pip install -r requirements.txt
python main.py
```
