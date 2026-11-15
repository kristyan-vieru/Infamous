# Japan task

Acest folder analizează fotografii anonyme și subtitrări pentru a identifica camera și mesajul ascuns în capturi.

## Ce face codul
- `city_of_subtitles.py` — pipeline principal;
- `attribution.csv` — atribuirea fotografiilor la persoane;
- `caption_cells.csv` și `caption_grid.csv` — informații despre celule și grilă;
- `contact_sheet.jpg` — imagine de contact;

## Cum funcționează
1. Se extrage fingerprint-ul camerei folosind informații despre zgomotul imaginii (PRNU).
2. Se atribuie fotografiile la persoanele din set pe baza asemănării semnalelor.
3. Se analizează capturile subtitrărilor și se detectează diferențele de intensitate a pixelilor.
4. Prin combinarea acestor informații se reconstruiește un mesaj text.

## Flag
Flag-ul obținut este `SIGMOID_KAMI`.
