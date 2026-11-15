# Australia

Acest folder conține o analiză detaliată a unui executabil de tip joc/probe pe care este ascuns un mesaj secret.

## Ce face codul
Fișierul principal este `marathon-lab-windows-x86_64.exe`, împreună cu datele de antrenare și documentația. README-ul explică că aplicația conține un payload compresat și o rețea neuronală stocată în fișiere `.npy`.

## Cum funcționează analiza
1. Executabilul cuprinde module Python compilate și un payload zstd.
2. După decompresare, este identificată o structură de fișiere, inclusiv modelul neuronal și logica jocului.
3. Programul de joc antrenează un agent genetic care învață nivelul și ia anumite monede în funcție de un semn ascuns.
4. Modelele comportamentale ale monedelor formează un șir de biți.
5. Acest șir este interpretat ca litere -> cuvântul se obține prin codificare binară de tip 5 biți per literă.

## Flag
Flag-ul descoperit este `SIGMOID_TANH`.

## Ideea generală
Jocul este folosit ca vehicul pentru a ascunde un semnal prin comportamentul agentului. Codul din `lab.fitness` și logica agentului sunt exploatate pentru a decoda informația.
