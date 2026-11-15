# Redactarea datelor personale din mesaje (`main_1.py`)

Scriptul `main_1.py` anonimizează mesaje (e-mailuri către o agenție de turism din Costa Rica, „Pura Vida Voyages”). Înlocuiește datele personale cu etichete precum `[NAME]`, `[EMAIL]`, `[PHONE]`, păstrând restul textului și codurile de referință `PV-XXXXX`.

## Fișiere

| Fișier | Descriere |
|---|---|
| `main_1.py` | Scriptul de redactare |
| `train-input.json` | 20 de mesaje de exemplu (`documents`: `id` + `text`) |
| `train-output.json` | Rezultatul așteptat pentru exemple |
| `test-input.json` | (opțional) Setul de test; dacă există, are prioritate |

## Cerințe

- Python 3.9+
- `pandas`

```bash
pip install pandas
```

## Rulare

```bash
python main_1.py
```

Scriptul alege automat fișierele:

| Dacă există `test-input.json` | Intrare | Ieșire |
|---|---|---|
| Da | `test-input.json` | `test-output.json` |
| Nu | `train-input.json` | `train-output.pred.json` |

### Format

Intrare:

```json
{"documents": [{"id": "doc_001", "text": "..."}]}
```

Ieșire:

```json
{"redacted_documents": {"doc_001": "textul redactat"}}
```

Dacă un text rămâne gol, ieșirea este `[REDACTED]`.

## Etichete folosite

| Etichetă | Ce înlocuiește |
|---|---|
| `[BANK_ACCOUNT]` | IBAN costaricană (`CR` + 20 de cifre, cu spații sau cratime) și formate IBAN similare |
| `[EMAIL]` | Adrese de e-mail |
| `[ID]` | Număr de cédula (`8-8577-8691`) sau 9 cifre consecutive |
| `[PHONE]` | Telefoane costaricane (8 cifre, opțional cu `506`) și numere internaționale |
| `[DOB]` | Date calendaristice (engleză/spaniolă, `2026-01-31`, `31/01/2026`) |
| `[ADDRESS]` | Adrese (`Avenida 27, Contiguo a …, Quepos`, `300 metros norte del …`) |
| `[NAME]` | Nume de persoane |
| `[REDACTED]` | Secvențe de cifre sensibile care reapar în alt format în text |

Codurile `PV-XXXXX` **nu** se redactează: sunt înlocuite temporar cu `__PV0__`, `__PV1__` etc. și restaurate la final.

## Cum funcționează

Ordinea pașilor contează:

1. **Protejarea referințelor** `PV-…` (substituenți temporari).
2. **Conturi bancare** → `[BANK_ACCOUNT]`. Cifrele (minimum 7) sunt reținute pentru pasul 9; pentru numere de 11 cifre care încep cu `506` se reține și varianta fără prefix.
3. **E-mailuri** → `[EMAIL]`. Partea dinaintea `@` (de ex. `carlos.solano`) furnizează jetoane de nume.
4. **Cédula** → `[ID]`.
5. **Telefoane** → `[PHONE]`.
6. **Date** → `[DOB]` (nume de luni în engleză și spaniolă, format ISO și `zz/ll/aaaa`).
7. **Adrese** → `[ADDRESS]`: distanță + punct cardinal + „de …”, `calle`/`avenida` + număr, `contiguo`/`frente a …`, plus orașul de la final. Mai multe `[ADDRESS]` consecutive se unesc într-unul.
8. **Nume din context** → `[NAME]`, după:
   - salut (`Hi`, `Hello`, `Dear`, `Hola`, `Estimado/a`);
   - formulă de încheiere (`Regards`, `Thanks`, `Sincerely`, `Atentamente`, `Saludos` …);
   - `My name is` / `Mi nombre es`;
   - `My son/daughter/wife/husband/partner …`.
9. **Propagare:** toate cuvintele reținute ca nume (minimum 3 litere, comparație fără diacritice, cu excepția listei `STOP`) sunt înlocuite cu `[NAME]` oriunde apar în text. Cifrele reținute sunt înlocuite cu `[REDACTED]` chiar și cu separatori diferiți.
10. **Restaurarea** referințelor `PV-…`.

Lista `STOP` conține cuvinte comune care nu trebuie tratate ca nume (`the`, `and`, `urgent`, `team`, `pura`, `vida`, `voyages` etc.).

## Rezultat pe datele de antrenare

Rulat pe `train-input.json` și comparat cu `train-output.json`: **toate cele 20 de documente diferă**, din două cauze, iar în rest rezultatul este identic.

1. **Eticheta pentru conturi:** scriptul scrie `[BANK_ACCOUNT]`, dar rezultatul așteptat folosește `[ACCOUNT]`.
2. **Salutul către agenție este redactat greșit:** `Hello Pura Vida Voyages team,` devine `Hello [NAME],` (și `Hi Pura Vida Voyages,` devine `Hi [NAME],`), pentru că regula de salut din pasul 8 consideră numele agenției drept nume de persoană. Lista `STOP` împiedică doar propagarea jetoanelor, nu și această înlocuire. În rezultatul așteptat, salutul rămâne neschimbat.

După corectarea acestor două puncte (redenumirea etichetei și excluderea cuvintelor din `STOP` din regula de salut), rezultatul coincide cu `train-output.json` pe toate cele 20 de documente.

## Limitări

- Regulile sunt scrise pentru formatele din exemple (Costa Rica, engleză și spaniolă); alte formate de adrese, telefoane sau date pot rămâne neredactate.
- Numele sunt detectate doar din context (salut, încheiere, „my name is”, rude) și din e-mail; un nume fără aceste indicii nu este prins decât dacă apare în altă parte în text.
- Înlocuirea tuturor aparițiilor unui jeton de nume poate redacta și cuvinte obișnuite identice cu un nume.
