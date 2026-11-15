# Côte d’Ivoire

Acest folder rezolvă o problemă de „uitare catastrofală” în clasificarea textului: două checkpoint-uri modelează bine două task-uri separat, dar nu și pe amândouă împreună.

## Ce face codul
- `model_utils.py` — definește etichetele și utilitățile de încărcare a modelului;
- `main_template.py` — șablon de evaluare;
- `baseline_solution.ipynb` — demonstrează simptomul;
- `main_*.py` — soluția principală de reconstrucție.

## Cum funcționează soluția
1. Reia datele din task-ul vechi și din task-ul nou.
2. Concatenează reprezentările TF-IDF pentru cuvinte și caractere.
3. Antrenează un singur model logistic de tip clasificat general.
4. Salvează modelul recuperat și folosește `test-input.json` pentru predicții.

## Ideea cheie
În loc să continuie fine-tuning-ul, se antrenează un model comun pentru ambele distribuții, păstrând performanța pe ambele task-uri.
