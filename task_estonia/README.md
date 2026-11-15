# Estonia task

Acest folder conține un pipeline pentru proiecte de analiză, alături de date și instrumente de audit.

## Ce face codul
- `project_pipeline.py` — flux principal de procesare;
- `audit.py` — verifică consistența și validitatea rezultatelor;
- `applications.csv` — date de intrare;
- `WRITEUP.md` — documentație a strategiei;
- `requirements.txt` — dependențe.

## Cum funcționează
Pipeline-ul ia datele brute, le transformă într-un format consistent și le procesează în mai multe etape: filtrare, agregare, verificare și validare. `audit.py` are rolul de a confirma că rezultatele respectă regulile și că datele sunt integrale.

## Observație
Această structură este tipică pentru proiectele de date: o etapă de ingestie, transformare și verificare finală.
