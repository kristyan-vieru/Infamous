# Mexico task

Acest folder conține un task de evaluare și verificare a ieșirilor generate de un program.

## Ce face codul
- `main.py` — soluția principală;
- `verify.py` — verifică validitatea rezultatelor;
- `train-input.csv`, `train-output.json`, `output.json` — date și ieșiri.

## Cum funcționează
Programul procesează datele și generează o ieșire structurată. Scriptul de verificare compară rezultatul cu standardul disponibil și semnalează diferențe, neconcordanțe sau probleme de formă.

## Ideea generală
Sarcina lucrează cu o formă de validation pipeline: format valid, date coerente și verificare a respectării contractului de ieșire.
