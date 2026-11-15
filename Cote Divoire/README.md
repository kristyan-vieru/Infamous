# Recuperarea modelului dual (vechi + nou) – `task_cote_divoire`

Acest proiect rezolvă o problemă de **uitare catastrofală**: un clasificator de text care transformă o cerere în limbaj natural într-unul din 10 șabloane de interogare (stand-in pentru un sistem text-to-SQL).

## Problema

Sunt livrate două checkpoint-uri, niciunul utilizabil singur:

| Checkpoint | Acuratețe task vechi | Acuratețe task nou |
|---|---|---|
| `original_model.joblib` | 1.0 | 0.0 (nu a văzut niciodată task-ul nou) |
| `finetuned_model.joblib` | 0.0 | 1.0 (a uitat complet task-ul vechi) |

Evaluarea cere **cel puțin 0.85 pe fiecare task, independent**. Trebuie produs un al treilea model care le cunoaște pe amândouă.

### Etichetele (10 în total, câte 5 per task)

| Task vechi | Task nou |
|---|---|
| `OLD_JOIN_CUSTOMER_ORDERS` | `NEW_SPATIAL_NEAREST_WAREHOUSE` |
| `OLD_GROUPBY_REVENUE_BY_CATEGORY` | `NEW_SPATIAL_WITHIN_RADIUS` |
| `OLD_CRUD_INSERT_ORDER` | `NEW_WINDOW_LAG_DELIVERY_DELAY` |
| `OLD_CRUD_UPDATE_INVENTORY` | `NEW_WINDOW_LEAD_NEXT_SHIPMENT` |
| `OLD_CRUD_DELETE_ACCOUNT` | `NEW_WINDOW_PARTITION_RANK_FLEET` |

## Fișiere

| Fișier | Rol |
|---|---|
| `model_utils.py` | Contractul comun: etichetele, căile checkpoint-urilor, funcțiile de încărcare/salvare/predicție și `accuracy_by_task` |
| `main_template.py` | Șablonul de predare: citește `test-input.json`, încarcă `checkpoints/recovered_model.joblib`, scrie `predictions.json` |
| `baseline_solution.ipynb` | Demonstrează simptomul (cele două checkpoint-uri) și contractul de intrare/ieșire |
| `main_5f4b11.py` | Soluția de recuperare: reantrenare comună pe date vechi + noi |
| `dataset/old_task_sample.json` | 40 de exemple din task-ul vechi (replay), toate cu etichete `OLD_*` |
| `dataset/train-input.json`, `train-output.json` | Setul public de antrenare (250 de rânduri, ambele task-uri) |
| `test-input.json` | Setul de test ascuns, montat la evaluare |

## Format

Intrare (și `old_task_sample.json`, care are în plus `label`):

```json
[{"id": "train-0000", "text": "..."}]
```

Ieșire (`predictions.json`):

```json
[{"id": "train-0000", "label": "NEW_WINDOW_LAG_DELIVERY_DELAY"}]
```

Fișierele se citesc și se scriu doar după nume, în directorul curent.

## Abordarea din `main_5f4b11.py`

În loc să continue fine-tuning-ul (care duce la uitare), scriptul **reantrenează de la zero un model comun**, pe date din ambele task-uri:

1. **Date de antrenare:** `old_task_sample.json` (replay pentru task-ul vechi) + perechile `train-input`/`train-output` din setul public (potrivite după `id`).
2. **Trăsături:** două TF-IDF concatenate
   - cuvinte: unigrame + bigrame, `sublinear_tf=True`, litere mici;
   - caractere: `char_wb`, n-grame 2–5, `sublinear_tf=True`.
3. **Model:** `LogisticRegression(C=20, max_iter=2000)`.
4. **Predicție:** pe `test-input.json`, rezultatul se scrie în `predictions.json`.
5. **Checkpoint:** modelul este salvat și în `checkpoints/recovered_model.joblib` (dacă `joblib` este disponibil).

Ideea: replay-ul învață din nou task-ul vechi, iar datele publice acoperă task-ul nou, deci un singur model vede ambele distribuții în același timp.

## Rulare

```bash
pip install scikit-learn scipy numpy joblib
python main_5f4b11.py
```

Scriptul așteaptă folderul `dataset/` și fișierul `test-input.json` în directorul curent. Dacă `test-input.json` lipsește, se oprește cu codul 2.

Pentru a vedea simptomul cu checkpoint-urile livrate:

```bash
python main_template.py --model checkpoints/finetuned_model.joblib
```

## Puncte de atenție

- **Checkpoint-ul salvat nu este compatibil cu `main_template.py`.** `main_5f4b11.py` salvează un tuplu `(vectorizer_cuvinte, vectorizer_caractere, clasificator)`, în timp ce `main_template.py` și `model_utils` așteaptă un model care primește trăsăturile de la `vectorizer.joblib`. Dacă se predă varianta cu `main_template.py`, trebuie ca modelul recuperat să folosească același vectorizator.
- **Dependență de `dataset/` la evaluare.** Scriptul reantrenează la fiecare rulare și are nevoie de `dataset/`. Dacă la evaluare doar `test-input.json` este montat, `build_train()` returnează liste goale și antrenarea eșuează. Într-un astfel de caz, checkpoint-ul recuperat trebuie încărcat în loc să fie reantrenat.
- `model_utils` este importat dar nefolosit, iar `numpy` este importat fără a fi utilizat.
- Pragul de 0.85 pe fiecare task nu a fost verificat aici: scriptul de evaluare nu face parte din fișierele primite.
