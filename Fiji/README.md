# Walu Season (`task_fiji`) – pescuit pe recif cu bandit multi-braț

Un program interactiv alege, la fiecare aruncare, unul din `n_spots` locuri de pescuit și primește captura în kg. Scopul este maximizarea capturii medii zilnice, peste mai multe zile simulate. Este o problemă clasică de explorare vs. exploatare (multi-armed bandit).

## Fișiere

| Fișier | Descriere |
|---|---|
| `main_4a9c94.py` | Strategia (se predă ca `main.py`) |
| `reef.py` | Simulatorul recifului (complet vizibil, fără părți ascunse) |
| `reef_cpython-312.pyc` | Bytecode compilat CPython 3.12 (nu l-am analizat) |
| `evaluation_script.py` | Evaluatorul |
| `train-input_8d672a.json` | Regulile recifului de practică (`train-input.json`) |
| `train-output_a0c677.json` | Datele recifului de practică (`train-output.json`) |

> Evaluatorul caută fișierele sub numele `train-input.json` și `train-output.json`, în același director cu `evaluation_script.py` și `reef.py`. Redenumește fișierele încărcate înainte de rulare.

## Regulile jocului

- Sunt `n_spots` locuri (aici 10), numerotate de la 0. Într-o zi ai `n_casts` aruncări (aici 1000).
- La fiecare aruncare alegi un loc și primești captura în kg (float, rotunjit la 0.01, niciodată negativ).
- Numerotarea locurilor este **amestecată în fiecare zi** după seed-ul zilei, deci ce afli într-o zi trebuie reînvățat în ziua următoare.
- Aruncarea numărul *k* la un anumit loc dă mereu aceeași captură, indiferent de ordinea vizitelor; o strategie deterministă obține deci același total pe aceleași seed-uri.

### Tipuri de locuri

| Tip | Distribuția capturii |
|---|---|
| `steady` | Normală(`mean`, `sd`), tăiată la 0 |
| `school` | Cu probabilitatea `p` trece un banc: Normală(`big`, `big_sd`); altfel Normală(`base`, `base_sd`) |

### Recifurile

- **Recif de practică** (`train`): 10 locuri, 1000 de aruncări, 100 de zile (seed-uri 101–200), **prag 5300 kg/zi**, fără flag.
- **Recif de test** (`test`): date ascunse, aceleași reguli, folosit la evaluarea finală; la reușită afișează flag-ul.

Pe recifurile de practică, locul `school` cu `p = 0.35` și `big = 20` are media de ~7.3 kg/aruncare, cea mai mare dintre cele 10 (celelalte au sub ~2.6 kg).

## Protocolul de comunicare

Evaluatorul copiază `main.py` și `test-input.json` (cu `n_spots`, `n_casts`, `n_days`) într-un director gol și pornește `python main.py`. Comunicarea este linie cu linie:

```
main.py  -> stdout : numărul locului, de ex. "4"
main.py  <- stdin  : captura în kg, de ex. "2.37"
```

- Se repetă de `n_casts` ori pe zi, timp de `n_days` zile, **fără separator între zile** (programul numără singur aruncările).
- După ultima aruncare, `stdin` se închide și programul trebuie să iasă.
- Orice altceva pe `stdout` este eroare; mesajele de depanare se scriu pe `stderr`.
- Fiecare `print` trebuie făcut cu `flush=True`.

### Limite de timp

| Limită | Valoare |
|---|---|
| Întreaga rulare | 300 s |
| Un singur răspuns | 10 s |
| Ieșirea după închiderea `stdin` | 5 s (o ieșire lentă nu costă puncte) |

### Coduri de ieșire

`0` = trecut (media ≥ prag), `1` = eșuat, `2` = problemă de configurare a recifului. Cu `--json` se tipărește un singur obiect JSON pe `stdout`, iar raportul merge pe `stderr`.

## Strategia (`main_4a9c94.py`)

Programul citește `test-input.json` și, **pentru fiecare zi, creează un agent nou** (locurile se amestecă zilnic). Un agent funcționează astfel:

1. **Explorare inițială:** încearcă fiecare loc o dată.
2. **Selecție de tip Thompson sampling.** Pentru fiecare loc se estimează:
   - probabilitatea unui banc, extrasă din `Beta(1 + hits, 4 + misses)`, unde o captură ≥ 6.0 kg este un „banc” (hit);
   - captura medie la bancuri, contractată spre media globală a zilei (prior inițial 20.0);
   - captura medie de bază, cu un mic optimism (`+1.5`) și zgomot gaussian `0.5 / √n`.
3. **Valoarea așteptată:** `p · captura_banc + (1 − p) · max(0, captura_bază)`; se alege locul cu valoarea maximă.
4. **Actualizare:** după fiecare aruncare se actualizează numărul de aruncări, hit-urile și sumele pe loc, plus statisticile globale ale bancurilor.

Generatorul aleatoriu are seed fix (`random.Random(42)`), deci rezultatul este reproductibil.

## Rulare

Practică (pe recif public de practică):

```bash
python evaluation_script.py main.py --dataset train
```

Evaluare (recif ascuns, doar organizatorii):

```bash
python evaluation_script.py main.py
python evaluation_script.py main.py --json
```

Opțiuni: `--timeout SECUNDE`, `--json`.

## Rezultat pe recif de practică

Am rulat `main_4a9c94.py` (ca `main.py`) cu evaluatorul, pe `train`:

| Metrică | Valoare |
|---|---|
| Zile jucate | 100 |
| Media pe zi | **6653.4 kg** (prag 5300) |
| Cea mai slabă / cea mai bună zi | 5895.6 / 7575.5 kg |
| Timp | ~3 s |
| Rezultat | **PASS** |

Rezultatul este pentru recif de practică; recif de test are date diferite și nu a fost rulat.
