# Greece task

Acest folder conține un task de evaluare a modelelor și o colecție de checkpoint-uri serializate.

## Ce face codul
- `model.py` — modelul principal;
- `evaluate_oracles.py` — evaluatoare;
- `models/` — checkpoint-uri diferite;
- `test_dataset.csv` și `test_labels.csv` — date de verificare;
- `WRITEUP.md` — documentație.

## Cum funcționează
Procesul este de a încărca modelele, să le rulezi pe datele de test și să evaluezi cât de bine se comportă. Configurațiile diferite din directorul `models/` permit compararea performanțelor și selectarea modelului bun.

## Ideea generală
Este un task de benchmarking al modelelor pentru a compara robustețea, acuratețea și funcționarea în condiții de evaluare standardizată.
