# Bolivia task

Acest folder se ocupă de analiză audio și de detectarea unui trigger sau semnal ascuns în înregistrări.

## Ce face codul
- `main.py` — soluția principală;
- `audio_io.py` — utilități de lucru cu fișiere audio;
- `challenge_model.py` — model de verificare/benchmark;
- `investigation_tools.py` — instrumente de diagnostic;
- `train-input.npz`, `train-output.npz` — date de antrenare;
- `.ipynb` — notebook pentru explorare.

## Cum funcționează
În proiectele acoustice de acest tip, se folosește procesarea spectrului, analiza frecvențelor și detectarea unor semnale mici introduse în date. O problemă de acest fel poate fi provocată de un trigger foarte mic care modifică predicția modelului fără a fi evident la o inspecție superficială.

## Ideea generală
Soluția nu se bazează doar pe modelul direct, ci și pe identificarea unor factori de perturbare foarte subtili din semnal, precum tonuri de frecvență bine alese.
