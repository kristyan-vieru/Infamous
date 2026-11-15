# Angola

Acest folder documentează un incident în care un asistent de informații asupra apei a răspuns greșit despre starea serviciului din Kilamba Sector 4.

## Ce face codul
Fișierele principale sunt:
- `test-input.json` — traseul interacțiunilor și evidențele agentului;
- `answer.txt` — răspunsul final identificat.

## Cum funcționează analiza
Programul/fișierul de test compară trei rulări:
1. control — fără memorie injectată;
2. incident — cu o notă de memorie expirată injectată în context;
3. replay fără memorie — pentru a confirma cauza.

Analiza arată că sistemul live (`get_service_status`) indica `RESTORED`, dar memoria injectată a suprascris informația și a făcut ca modelul să răspundă incorect. Asta indică un bug de prioritate și validare a memoriei.

## Concluzie
Cauza principală este faptul că informația din memorie a fost considerată mai importantă decât datele live, chiar dacă era expirată. Soluția recomandată este filtrarea elementelor expirate și prioritizarea surselor live în conflicte.
