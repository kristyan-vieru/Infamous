# Parser de câmpuri `cheie: valoare` către JSON (`main_c84163.py`)

Scriptul transformă un fișier text „murdar” (câmpuri separate prin `|`, cu spații neregulate și zgomot de tip pagină scanată) într-un fișier **JSON Lines**: o linie de intrare produce un obiect JSON pe o linie de ieșire.

## Fișiere

| Fișier | Descriere |
|---|---|
| `main_c84163.py` | Scriptul de conversie |
| `test-input.txt` | Intrarea (100 de linii) |
| `test-output.txt` | Ieșirea așteptată (100 de obiecte JSON) |

## Cerințe

Python 3.8+, fără biblioteci externe (doar `json`, `re`, `pathlib`).

## Rulare

```bash
python main_c84163.py
```

Scriptul citește `test-input.txt` și scrie `test-output.txt`, ambele din **directorul în care se află scriptul** (nu din directorul curent).

## Exemplu

Intrare:

```
  reign:  temple @ Karnak | depth : Saqqara | mother:   | dynasty:  Thebes | height :2050
 dynasty:Amenhotep III| rite:  Ra & Isis| gold: Nubia
  [illegible]| birth: | height: a\b\c| age : cafe by the Nile
```

Ieșire:

```json
{"reign": "temple @ Karnak", "depth": "Saqqara", "mother": null, "dynasty": "Thebes", "height": 2050}
{"dynasty": "Amenhotep III", "rite": "Ra & Isis", "gold": "Nubia"}
{"birth": null, "height": "a\\b\\c", "age": "cafe by the Nile"}
```

## Reguli de parsare

### Împărțirea

1. Fișierul se împarte pe `\n`; ultima linie goală (dacă există) se ignoră, iar `\r` de la capătul liniilor (CRLF) se elimină.
2. Fiecare linie se împarte pe `|`, iar fiecare segment se curăță de spații la capete.

### Recunoașterea câmpurilor

Un segment este câmp valid dacă respectă `cheie : valoare`:

- cheia: literă sau `_`, apoi litere, cifre sau `_`;
- între cheie și `:` pot exista spații (`depth : Saqqara`);
- valoarea este tot ce urmează după **primul** `:` (poate conține alte `:`, de ex. `era:cost: $200` → cheia `era`, valoarea `cost: $200`).

Segmentele care nu respectă formatul sunt **ignorate**: `[illegible]`, `* * *`, `###`, `~~~`, `page 22`, `22`, `(margin note)`, `- 45 -`, `end of page` etc.

### Conversia valorilor

După eliminarea spațiilor de la capete:

| Valoare | Rezultat JSON |
|---|---|
| gol | `null` |
| `true` / `false` (litere mici) | `true` / `false` |
| număr întreg (`-4`, `0`, `2050`; fără zerouri la început) | număr |
| orice altceva (`50% ruined`, `1+2=3 offerings`, `007`, `True`) | șir de caractere |

### Alte reguli

- Dacă o cheie apare de mai multe ori în aceeași linie, **ultima valoare câștigă**, iar cheia rămâne pe poziția primei apariții.
- O linie fără niciun câmp valid produce `{}`.
- Ordinea cheilor din ieșire este cea din intrare.
- Caracterele non-ASCII sunt păstrate ca atare (`ensure_ascii=False`); ghilimelele și backslash-urile sunt escapate de `json` (`a\b\c` devine `"a\\b\\c"`).
- Fișierul de ieșire se termină cu un singur `\n`.

## Verificare

Am rulat scriptul pe `test-input.txt` și am comparat cu `test-output.txt`: cele **100 de linii sunt identice** ca obiecte JSON. Singura diferență este la capetele de linie: fișierul așteptat folosește CRLF (`\r\n`), iar rularea pe Linux produce LF (`\n`). Pe Windows, `write_text` convertește automat `\n` în `\r\n`, deci rezultatul coincide și la nivel de octeți.
