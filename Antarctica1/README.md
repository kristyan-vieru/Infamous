# Antarctica1

Acest folder conține lucrări legate de procesarea mesajelor meteorologice și de interpretarea datelor SYNOP.

## Ce face codul
- `main.py` — logica principală de procesare.
- `messages.txt` — exemple de mesaje de intrare.
- `synop_format.md` — descrie formatul și convențiile SYNOP.
- `write_up_i_documenta_ie.md` — explicație detaliată a metodologiei.

## Cum funcționează
În general, codul extrage informații structurale din mesaje meteo, cum ar fi datele de timp, observările de la stație, condițiile atmosferice și alte câmpuri standardizate. Formatul este foarte regulat, ceea ce permite parcurgerea și normalizarea datelor prin reguli de tokenizare și interpretare.

## Ce trebuie să știi
Pentru a rula proiectul, verifică formatul `SYNOP` și apoi aplică logica din `main.py`. Fișierele de documentație sunt utile pentru înțelegerea semnificației câmpurilor și pentru validarea ieșirii.
