# Rwanda

Acest folder conține o lucrare de grafic și evaluare a unor loturi de date. În general, se încearcă să se identifice structuri, relații și anomalii într-un set de date complex.

## Ce face codul
- `evaluation_script.py` — evaluare;
- `graph.py` — logica principală de lucru cu grafuri;
- `graph_reference.py` — varianta de referință;
- `dataset/` — datele organizați în loturi.

## Cum funcționează
Schema tipică este: încărcarea datelor, construirea grafului, calculul unor structurii asociate (noduri, muchii, răspunsuri) și compararea rezultatelor cu un model de referință. Scopul este de a identifica semnificația relațiilor dintre entități și de a decide dacă datele respectă anumite reguli.

## Rulare
Consultați `evaluation_script.py` și `graph.py` pentru a vedea parametrii exacti ai datelor și comanda de executare.
