# Germania

Acest folder conține o problemă de black-box optimization, sistem identification și curve fitting.

## Ce face codul
- `evaluation_script.py` — evaluatorul principal; verifică bugetul de interogări și scorul;
- `harness.py` — rulează funcția ascunsă într-un subprocess și oferă interfața `Oracle`;
- `main.py` — soluția participantului;
- `practice_function.py` — funcție publică de test.

## Cum funcționează
1. Participantul interoghează o funcție necunoscută în spațiul 5D.
2. Se încearcă să identifice variabilele relevante și interacțiunile dintre ele.
3. Se modelează funcția cu polinoame și se împarte logică de procesare pe zone.
4. Evaluatorul compară predicțiile cu funcția țintă și calculează scorul final.

## Reguli importante
Bugetul este limitat și depășirea acestuia duce la scor 0. Programul trebuie să fie eficient și să identifice variabilele și discontinuitățile din funcția ascunsă.
