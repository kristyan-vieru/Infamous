# Explicația Codului pentru Reasamblarea Fâșiilor de Imagine (`main.py`)

Acest script Python automatizează procesul de reconstrucție a unei imagini tăiate în fâșii verticale aleatorii, folosind tehnici de procesare a imaginilor și optimizare. Mai jos este explicat pas cu pas modul în care funcționează codul:

## 1. Încărcarea Fâșiilor (`load_strips`)
- Funcția scanează directorul generic specificat (`input/`).
- Parcurge toate fișierele care se termină cu extensia `.png`.
- Citește fiecare imagine folosind biblioteca OpenCV (`cv2.imread`) și le stochează într-un dicționar în memorie, unde cheia este numele fișierului (ex: `"strip_001.png"`), iar valoarea este matricea de pixeli a imaginii.

## 2. Calculul Costului de Potrivire a Marginilor (`compute_edge_cost`)
- Pentru a determina ordinea corectă a fâșiilor, programul trebuie să măsoare cât de bine se potrivește marginea dreaptă a unei fâșii cu marginea stângă a altei fâșii.
- Extrage ultima coloană de pixeli din prima fâșie (`strip1[:, -1]`) și prima coloană din a doua fâșie (`strip2[:, 0]`).
- Calculează diferența absolută dintre pixelii adiacenți folosind Suma Diferențelor Absolute (SAD - *Sum of Absolute Differences*): `np.sum(np.abs(right_edge - left_edge))`. Un scor mai mic indică o continuitate vizuală mai bună (adică fâșiile se continuă una pe cealaltă).

## 3. Găsirea Ordinii Corecte a Fâșiilor (`solve_order`)
- **Matricea de Costuri:** Se construiește o matrice bidimensională de costuri de dimensiune $N \times N$ (unde $N$ este numărul total de fâșii), calculând costul de potrivire dintre fiecare pereche posibilă de fâșii.
- **Punctul de Plecare:** Se identifică fâșia care are cel mai mic cost total de intrare, reprezentând marginea din stânga a imaginii originale.
- **Algoritmul Greedy (Cel mai apropiat vecin):** Pornind de la fâșia inițială, algoritmul adaugă iterativ fâșia nevizitată care are cel mai mic cost de continuitate față de fâșia curentă.
- **Eliminarea Buclelor (Wrap-around):** Se analizează salturile de cost pentru a asigura o lanț deschis corect, prevenind ca fâșiile să se suprapună sau să formeze o buclă închisă. Rezultatul returnat este o listă ordonată de nume de fișiere.

## 4. Reasamblarea și Exportul (`main`)
- **Maparea Imaginilor:** Lista ordonată de nume de fișiere este transformată înapoi în matricile de imagini corespunzătoare.
- **Lipirea Orizontală:** Fâșiile sunt concatenate orizontal în ordinea corectă folosind funcția `np.hstack()` din NumPy pentru a reface imaginea completă.
- **Salvarea Fișierelor:**
  - Imaginea finală este salvată ca `reconstructed_image.png`.
  - Ordinea secvențială a fâșiilor este salvată într-un fișier JSON numit `reconstructed_order.json`, conform cerințelor evaluatorului.