# Uite, un pinguin! | Antarctica Nivelul 1

Write-up și soluție completă pentru provocarea de analiză a datelor meteorologice SYNOP (FM-12) de la stația Dumont d'Urville (Țara Adélie, Antarctica).

## 📖 Descrierea Problemei

În timpul unei campanii de iernare la stația **Dumont d'Urville**, observațiile meteorologice transmise prin radio la fiecare 3 ore (`00`, `03`, `06`, `09`, `12`, `15`, `18`, `21` UTC) au suferit corupții din cauza condițiilor proaste de propagare radio. 

Scopul acestui task este:
1. Decodificarea mesajelor **SYNOP FM-12** din `messages.txt` conform specificațiilor din `synop_format.md`.
2. Identificarea fiecărei observații corupte prin validare sintactică, fizică și temporală.
3. Reconstruirea „panoului de perete” al operatorului radio (zilele pe axa orizontală $X$, orele de observație pe axa verticală $Y$) pentru a vizualiza mesajul ascuns și a extrage flag-ul.

---

## 🔍 Metodologia de Detectare a Corupției

Un grup opțional absent (precum norii, vremea prezentă, rafalele sau extremele pe 12 ore) **nu** reprezintă o corupție. Pentru a izola rapoartele alterate, am implementat trei niveluri de verificare:

### 1. Validări Sintactice și Structurale
* **Delimitare și lungime:** Mesajele care nu se termină cu `=` sau care sunt trunchiate (ex. `0131`, `0625`, `0661`, `0701`, `0737`, `0988`).
* **Caractere invalide:** Grupuri care conțin litere în loc de cifre (ex. `26V81` în raportul `0895`).
* **Consistența indicatorilor de grup:** 
  * Indicatorul `ix` din grupul `iRixhVV` (`1` impune prezența grupului `7wwW1W2`, iar `3` impune absența acestuia).
  * Acoperirea totală a norilor `N` din grupul `Nddff` (`1–8` impune prezența grupului `8NhCLCMCH`, iar `0` sau `9` impune absența acestuia).

### 2. Validări Fizice și de Domeniu (Intra-mesaj)
* **Direcția și viteza vântului (`Nddff`):** Direcția `dd` trebuie să fie în intervalul `00–36` (s-au detectat valori invalide precum `37`, `41`, `43`, `44`, `45`, `48`, `49`), vântul calm (`dd = 00`) trebuie să aibă viteza `ff = 00` (și viceversa), iar viteza nu poate avea valori aberante în condiții calme (ex. `73` sau `75` m/s).
* **Relația Temperatură – Punct de Rouă (`1sTTT` vs `2sTTT`):** Din punct de vedere termodinamic, punctul de rouă nu poate depăși temperatura aerului ($T_d \le T$).
* **Diferența de presiune (`4PPPP` vs `3PPPP`):** Având în vedere altitudinea constantă a stației Dumont d'Urville, diferența dintre presiunea redusă la nivelul mării și presiunea la stație trebuie să fie constantă ($\Delta P \approx 5.5\text{–}5.8\text{ hPa}$). Orice deviație majoră indică o alterare a cifrelor.
* **Rafalele de vânt (`910ff`, `911ff`):** Viteza maximă a rafalei nu poate fi mai mică decât viteza medie a vântului raportată în `Nddff`.

### 3. Validări Temporale (Inter-mesaj)
* **Continuitatea temperaturii:** Detectarea salturilor termice izolate și nerealiste față de observațiile adiacente (ex. $-43.2^\circ\text{C}$ la `0606` sau $+34.8^\circ\text{C}$ la `0670`).
* **Tendința barometrică (`5appp`):** Verificarea concordanței dintre semnul și valoarea tendinței raportate pe 3 ore și diferența reală de presiune față de observația anterioară ($P_t - P_{t-3\text{h}}$).
* **Extremele pe 12 ore (`1sTTT`, `2sTTT` din Secțiunea `333`):** La orele `00Z` și `12Z`, temperatura maximă raportată trebuie să fie $\ge$ toate temperaturile măsurate în ultimele 12 ore, iar minima $\le$ toate temperaturile din același interval.

---

## 💻 Structura Proiectului și Rulare

```text
.
├── messages.txt          # Datele brute de intrare (1072 observații)
├── synop_format.md       # Specificațiile formatului SYNOP FM-12
├── solve.py              # Scriptul de parsare, validare și generare grafic
├── panou_operator.png    # Graficul generat cu mesajele corupte
└── README.md             # Documentația soluției
```

### Cerințe și Execuție

Asigură-te că ai instalate bibliotecile `numpy` și `matplotlib`:

```bash
pip install numpy matplotlib
python3 solve.py
```

---

## 📊 Rezultate și Flag

Prin plotarea observațiilor corupte pe o grilă de dimensiune $8 \times 134$ (8 intervale orare pe verticală, 134 de zile pe orizontală), punctele formează clar cuvântul **ADELIE** (referire la Țara Adélie / pinguinii Adélie):

![Panoul operatorului radio](panou_operator.png)

🚩 **Flag:** `SIGMOID_ADELIE`