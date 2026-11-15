# Detector de anomalii pentru senzori de bunker

Clasa `Detector` (în `detector.py`) primește pe rând citiri de la senzorii dintr-o zonă de bunker și întoarce, pentru fiecare citire, un **scor de anomalie în intervalul [0, 1]**. Cu cât scorul este mai aproape de 1, cu atât citirea este mai probabil anormală.

Detectorul este **online (streaming)** și **cu stare**: ține un istoric separat pentru fiecare zonă și își adaptează singur valorile de referință pe măsură ce vede date normale.

## Cerințe

- Python 3.9+
- `numpy`

```bash
pip install numpy
```

## Fișiere

| Fișier | Descriere |
|---|---|
| `detector.py` | Implementarea clasei `Detector` |
| `train-input.csv` | Date de intrare (citiri de senzori) |
| `train-output.csv` | Etichetele / ieșirile așteptate |

## Format de intrare

Fiecare citire este un `dict` cu următoarele chei:

| Cheie | Unitate | Descriere |
|---|---|---|
| `bunker_zone` | – | Identificatorul zonei (opțional; implicit `"default"`) |
| `temperature_c` | °C | Temperatură |
| `humidity_pct` | % | Umiditate |
| `vibration_g` | g | Vibrații |
| `acoustic_db` | dB | Nivel acustic |
| `air_pressure_kpa` | kPa | Presiune atmosferică |
| `co2_ppm` | ppm | Concentrație CO₂ |

Toate cele 6 caracteristici sunt obligatorii (lipsa unei chei produce `KeyError`). Valorile non-finite (`NaN`, `inf`) sunt înlocuite cu media a priori a caracteristicii respective.

## Utilizare

```python
from detector import Detector

det = Detector()

reading = {
    "bunker_zone": "A1",
    "temperature_c": 13.1,
    "humidity_pct": 72.4,
    "vibration_g": 0.121,
    "acoustic_db": 32.0,
    "air_pressure_kpa": 101.5,
    "co2_ppm": 512.0,
}

score = det.update(reading)   # float în [0, 1]
is_anomaly = score >= 0.5     # prag la alegere
```

Exemplu cu fișierul CSV:

```python
import pandas as pd
from detector import Detector

df = pd.read_csv("train-input.csv")
det = Detector()
scores = [det.update(row) for row in df.to_dict("records")]
```

> **Important:** citirile trebuie procesate **în ordine cronologică**, deoarece detectorul își actualizează starea la fiecare apel. Starea este păstrată separat pentru fiecare `bunker_zone`.

## Cum funcționează

### 1. Starea per zonă

Pentru fiecare zonă și fiecare caracteristică se păstrează:

- `clean_long` – ultimele 600 de valori „curate” (baza de referință pe termen lung);
- `clean_local` – ultimele 30 de valori curate (baza locală, pentru caracteristici periodice);
- `z_short` – ultimele 6 scoruri z (fereastră scurtă);
- `ewma_z` – media mobilă exponențială a scorurilor z.

### 2. Estimarea valorii de referință

Se folosesc estimatori robuști: **mediana** și **MAD** (deviația absolută mediană, scalată cu 1.4826). Deviația standard are o limită inferioară de `0.85 × std_prior`.

- **Caracteristici periodice** (`temperature_c`, `air_pressure_kpa`): se folosește fereastra locală (30 valori), după minimum 10 valori curate; altfel, valorile a priori.
- **Celelalte caracteristici**: se folosește istoricul lung, după minimum 20 de valori curate, amestecat cu valorile a priori (`PRIOR_STATS`) cu ponderea `w = min(1, n/100)`.

### 3. Scorul z

Pentru fiecare caracteristică: `z = (valoare − medie) / std`.

### 4. Trei tipuri de dovezi

Detectorul calculează trei „dovezi” și o alege pe cea mai mare:

1. **Punctuală** – o singură caracteristică se abate puternic: `(max|z| − 5.2) / 0.8`.
2. **Colectivă** – abaterea combinată (norma L2) a tuturor caracteristicilor, instantanee sau pe fereastra scurtă, este mare chiar dacă nicio caracteristică nu depășește singură pragul.
3. **Derivă (drift)** – o caracteristică se abate persistent în aceeași direcție, măsurat prin EWMA (`α = 0.35`) și media pe fereastră; se ia în calcul doar dacă `|z| ≥ 2.2` și semnul este consecvent.

### 5. Scorul final

```
raw_evidence = max(punctuală, colectivă, derivă)
scor         = sigmoid(raw_evidence)   # în [0, 1]
```

Un scor de 0.5 corespunde unei dovezi egale cu 0.

### 6. Actualizarea stării

Scorurile z (limitate la ±4.5) sunt adăugate în fereastra scurtă și în EWMA la fiecare apel. Valorile brute sunt adăugate în istoricul „curat” **doar dacă** `scor < 0.35` și `max|z| < 3.8`, astfel încât anomaliile să nu contamineze valorile de referință.

## Parametri configurabili

Toți parametrii sunt constante în cod:

- `PRIOR_STATS` – (medie, deviație standard) a priori pentru fiecare caracteristică;
- `PERIODIC_FEATURES` – caracteristicile tratate cu bază locală;
- dimensiunile buffer-elor (600 / 30 / 6) și `alpha = 0.35`;
- pragurile și scalele dovezilor (`5.2`, `6.2`, `3.6`, `2.45`, `2.65` etc.);
- criteriul de acceptare în istoricul curat (`0.35`, `3.8`).

## Limitări

- Valorile `PRIOR_STATS` sunt calibrate pentru datele de antrenare; pentru alt mediu trebuie reajustate.
- La început (primele ~20 de citiri dintr-o zonă) detectorul se bazează aproape exclusiv pe valorile a priori.
- Dacă o anomalie persistă mult timp și scorul rămâne ridicat, baza de referință nu se mai actualizează, deci detectorul nu „se obișnuiește” cu noua stare.
- Pragul de decizie (de ex. 0.5) nu este inclus; se alege în funcție de etichete.
