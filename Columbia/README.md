# Detecția recenziilor alterate și decriptarea flag-ului (`main.py`)

Scriptul `main.py` identifică, într-un set de recenzii (`reviews.json`), înregistrările „alterate”, apoi folosește indicii lor ca să decripteze un câmp `archive_tag` și să obțină flag-ul.

Se folosesc doi indicatori:

1. **Anomalii Unicode** – caractere care nu aparțin textului latin obișnuit (chirilic, grecesc, caractere invizibile etc.).
2. **Dezacorduri de rating** – recenzii a căror notă (1-3 vs 4-5) contrazice sentimentul prezis de un clasificator antrenat pe date de încredere.

## Fișiere

| Fișier | Descriere |
|---|---|
| `main.py` | Scriptul de analiză și decriptare |
| `reviews.json` | Datele de intrare (citite din `Columbia/reviews.json`) |

## Cerințe

- Python 3.9+
- `scikit-learn`

```bash
pip install scikit-learn
```

## Format de intrare

`reviews.json` trebuie să conțină două liste:

| Cheie | Conținut |
|---|---|
| `trusted_reference` | Recenzii de încredere, folosite pentru antrenare |
| `samples` | Recenziile de analizat |

Câmpuri folosite pentru fiecare înregistrare: `summary`, `review_text`, `rating`, `sample_index` (în `samples`) și, opțional, `archive_tag` (șir hexazecimal criptat).

> Calea fișierului este scrisă direct în cod: `Columbia/reviews.json`, relativ la directorul din care rulezi scriptul. Modific-o dacă fișierul este în altă parte.

## Rulare

```bash
python main.py
```

## Cum funcționează

### Partea 1 – Anomalii Unicode

Pentru fiecare recenzie din `samples`, se verifică textul `summary + review_text`. Un caracter este **suspect** dacă:

- este în afara ASCII (cod > 127), **și**
- nu este punctuație (categoria `P*`), **și**
- nu este literă latină cu diacritice (categoria `L*` cu „LATIN” în nume).

Orice alt caracter non-ASCII (chirilic, grecesc, caractere invizibile `Cf`/`Mn`/`Zs` etc.) face recenzia suspectă. Rezultatul este mulțimea `unicode_suspects` de valori `sample_index`.

### Partea 2 – Clasificator 1-3 vs 4-5

- Vectorizare: `TfidfVectorizer` cu unigrame și bigrame, `sublinear_tf=True`.
- Model: `LogisticRegression(C=2.0, max_iter=1000)`.
- Etichete: clasa `0` pentru note 1-3, clasa `1` pentru note 4-5.
- Antrenare pe `trusted_reference`, predicție pe `samples`.

Un **dezacord** apare când clasa prezisă diferă de clasa reală dictată de rating. Dezacordurile sunt sortate descrescător după încrederea modelului.

### Partea 3 – Decriptare automată

Funcția `try_decrypt(idxs)`:

1. sortează indicii unici și îi unește cu virgulă (de ex. `3,17,42`);
2. calculează `SHA-256` pe acest șir; rezultatul este masca;
3. pentru fiecare înregistrare cu `archive_tag` (din `samples` și `trusted_reference`), aplică XOR între octeții din hex și mască (repetată ciclic), apoi elimină octeții `\x00` de la final;
4. consideră decriptarea reușită dacă rezultatul conține `SIGMOID` sau are cel puțin 6 caractere ASCII tipăribile.

Strategia de căutare:

1. se încearcă doar `unicode_suspects`;
2. dacă nu merge, se încearcă `unicode_suspects` + primele **k** dezacorduri (cele mai încrezătoare), pentru `k = 1, 2, …`;
3. dacă nimic nu funcționează, se afișează primele 20 de dezacorduri cu încredere mare, pentru analiză manuală.

## Ieșire

- Numărul și lista anomaliilor Unicode.
- Numărul total de dezacorduri de rating.
- La succes: flag-ul și lista indicilor alterați.
- La eșec: tabelul cu primele 20 de dezacorduri (index, rating, `P(4-5)`, încredere, începutul rezumatului).

## Limitări

- Criteriul „ASCII tipăribil, ≥ 6 caractere” poate produce rezultate fals pozitive; verifică flag-ul afișat.
- Ordinea dezacordurilor depinde de model; schimbarea hiperparametrilor sau a datelor de antrenare poate schimba rezultatul.
- Căutarea face până la `N` încercări (N = numărul de dezacorduri), fiecare parcurgând toate înregistrările cu `archive_tag`; pe seturi foarte mari poate fi lentă.
- Mulțimea goală de indici este și ea încercată la început (payload gol).
