# France task

Acest folder urmărește identificarea mesajului ascuns din datele de listings, folosind separarea densității, reducerea dimensionalității și analiza clusterelor.

## Ce face codul
- `point_par_point.py` — pipeline principal;
- `paris_listings.csv` — date de intrare;
- `labels.csv` — etichete și poziții ale literelor;
- `letters.png` — imaginea rezultată.

## Cum funcționează
1. Se normalizează și se standardizează variabilele relevante: locație, preț, recenzii și disponibilitate.
2. Se aplică un algoritm de densitate și clustering pentru a separa punctele artistice de cele ale orașului.
3. Fiecare cluster este proiectat într-un spațiu PCA pentru a recunoaște literele.
4. Clusterelor li se atribuie litere și apoi sunt ordonate după nivelul de preț pentru a reconstruirea cuvântului.

## Flag
Flag-ul obținut este `SIGMOID_NEURON`.
