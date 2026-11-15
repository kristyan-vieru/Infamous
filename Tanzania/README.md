# Tanzania

Acest folder conține un pipeline de recuperare informațională bazat pe un corpus de întrebări și documente. Scopul este să selecteze cele mai relevante informații pentru a răspunde la întrebări.

## Ce face codul
- `retrieval_pipeline.py` — pipeline-ul de recuperare;
- `flag_utils.py` — funcții auxiliare;
- `corpus.jsonl` — corpusul de documente;
- `questions.json` — întrebările de test;
- `retrieved_ids.json` — identificatori recuperați;
- `requirements.txt` — dependențe.

## Cum funcționează
1. Se citesc documentele din corpus.
2. Întrebările sunt analizate și transformate într-un format de căutare.
3. Se selectează documentele relevante prin scoruri de potrivire.
4. Se generează un rezultat de tip `retrieved_ids` care poate fi ulterior folosit pentru răspuns.

## Ideea generală
Acesta este un sistem de informație bazat pe căutare semantică și ranking, util pentru a răspunde la întrebări folosind dovezi din corpus.
