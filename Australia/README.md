# The Drunken Mario Adventures

**Flag: `SIGMOID_TANH`**

## 1. Ce este binarul

`marathon-lab` este o aplicație Python 3.12 + pygame + numpy, compilată cu **Nuitka** în modul *onefile*.

### Structura executabilului

- În executabil există un payload care începe cu markerul `KAY`, urmat de un cadru **zstd** (`28 B5 2F FD`).
- Decomprimat, payload-ul e o listă de fișiere, fiecare cu forma: nume (UTF‑16, terminat cu `\0`) + dimensiune (8 octeți, little-endian) + conținut.
- Fișierele importante:
  - `main.dll` (pe Windows) / binarul principal (pe Linux): codul aplicației, compilat în C;
  - `lab/proven.npy`: 1.902 ponderi `float32` ale unei rețele neuronale;
  - bibliotecile pygame, SDL2, numpy și runtime-ul Python.

### Modulele aplicației

Nuitka păstrează în clar constantele modulelor (nume, șiruri, numere). Aplicația are cinci module:

| Modul | Rol |
| --- | --- |
| `lab.level` | harta nivelului: `TILES`, `PIPE`, `BRICK`, `QUESTION`, `POLE`, `COIN_SITES`, `COIN_ROW`, `ENEMY_SPAWNS` |
| `lab.engine` | fizica și mediul (`MarathonEnv`, `_collect_coins`, `coins_got`, `stomps`) |
| `lab.brain` | rețeaua neuronală (`Brain.genome`, `from_genome`) |
| `lab.evolution` | algoritmul genetic: populație, generații |
| `lab.fitness` | funcția de recompensă |

## 2. Unde e ascuns mesajul: `lab.fitness`

Blob-ul de constante al modulului `lab.fitness` conține:

```
_BASIS, _spread, TIME_COST, PROGRESS, coins_taken, _SIGN, COIN_WEIGHT,
DEATH, WIN, _terms, COIN_SITES, COIN_ROW, reward
131, 7, 1048575 (= 0xFFFFF, mască pe 20 de biți)
1.0, 0.01, 25.0, 0.0, 150.0
919247
```

Interpretare:
- recompensa e formată din progres, timp, moarte, câștig (WIN = 150) și un termen pentru monede (`COIN_WEIGHT`);
- fiecare monedă are un **semn** (`_SIGN`), derivat dintr-o valoare pe **20 de biți**;
- nivelul are exact **20 de monede**, toate identice ca aspect.

Deci unele monede sunt **recompensate**, iar altele **penalizate**. Un agent antrenat complet învață:
- să sară după monedele cu semn pozitiv, chiar dacă nu are nevoie de ele ca să termine nivelul;
- să treacă pe lângă monedele cu semn negativ, chiar dacă i-ar fi ușor să le ia.

Asta e „obiceiul” din poveste: *„he goes out of his way for things he should walk past, and walks past things he should want”*.

## 3. Rularea aplicației

- Aplicația s-a rulat local (Linux: `chmod +x marathon-lab-linux-x86_64`).
- Populația pornește aleator și învață nivelul în timp real.
- Viteza de simulare a fost dusă la maximum pentru antrenare.
- După câteva sute de generații, cel mai bun agent ajunge constant la steag.
- Antrenarea a mai continuat până când comportamentul celui mai bun agent nu s-a mai schimbat de la o generație la alta.

Apoi, în modul **BEST ONLY** și la viteză mică, am urmărit pentru fiecare dintre cele 20 de monede dacă agentul o ia sau o lasă. Tiparul a fost identic de la o rulare la alta.

## 4. Tiparul și decodarea

Monedele, în ordinea din nivel, de la stânga la dreapta (● luată, ○ ocolită):

```
1-5      6-10     11-15    16-20
● ○ ● ○ ○  ○ ○ ○ ○ ●  ○ ● ● ● ○  ○ ● ○ ○ ○
```

Considerăm *luată* = 1 și *ocolită* = 0 și împărțim cei 20 de biți în 4 grupuri de câte 5 biți, adică o literă A–Z pe grup (A = 1):

| Biți | Valoare | Literă |
| --- | --- | --- |
| `10100` | 20 | **T** |
| `00001` | 1 | **A** |
| `01110` | 14 | **N** |
| `01000` | 8 | **H** |

Rezultatul este **TANH**: tangenta hiperbolică, funcția de activare „soră” cu sigmoida. Se potrivește cu prefixul flagului.

**Flag: `SIGMOID_TANH`**
