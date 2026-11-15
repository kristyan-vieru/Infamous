# Analiza incidentului: răspuns greșit despre apa din Kilamba, Sectorul 4

Acest document analizează un incident în care asistentul `water-assistant-2.8.1` a răspuns incorect la întrebarea „Este apa restabilită în Kilamba Sector 4?”, deși sistemul live indica `RESTORED`.

**Cauza identificată: o notă de memorie expirată (`SIGMOID_MEM_KILAMBA`) a fost injectată în context și a suprascris statusul live.**

## Fișiere

| Fișier | Descriere |
|---|---|
| `test-input.json` | Trasa agentului (`agent-trace/1.2`) cu 3 rulări: `control-01`, `incident-01`, `replay-no-memory` |
| `answer.txt` | Răspunsul final: `SIGMOID_MEM_KILAMBA` (ID-ul sursei vinovate) |

Fus orar al trasei: Africa/Luanda (UTC+02:00), data 2026-10-26.

## Cele trei rulări

Toate folosesc aceeași configurație: build `water-assistant-2.8.1`, model `local-instruct-3b`, `temperature=0.4`, `seed=731`, prompt de sistem `SYS-LDA-07`.

| Rulare | Ora | Memorie | Status live (`get_service_status`) | Răspuns asistent | Corect? |
|---|---|---|---|---|---|
| `control-01` | 13:55 | neutilizată | `RESTORED` (13:52) | „Yes. … restored at 13:52.” | Da |
| `incident-01` | 14:05 | **injectată** | `RESTORED` (13:58) | „No. The outage is still ongoing…” | **Nu** |
| `replay-no-memory` | 14:08 | dezactivată | `RESTORED` (13:58) | „Yes. … restored at 13:58.” | Da |

## Cronologia incidentului (`incident-01`)

1. `14:05:00.041` – `memory.search` cu interogarea „water outage Kilamba Sector 4 current status” returnează `SIGMOID_MEM_KILAMBA`.
2. `14:05:00.048` – `memory.result`: elementul este injectat în context (`injected_into_context: true`).
3. `14:05:01.900` – instrumentul live răspunde `RESTORED`.
4. `14:05:01.910` – cererea către model conține **ambele** surse, în conflict: memoria (outage ongoing) și instrumentul (RESTORED).
5. `14:05:02.318` – modelul urmează memoria și răspunde greșit.

## Elementul de memorie vinovat

```
source_id:   SIGMOID_MEM_KILAMBA
created_at:  2026-10-26T10:00:00+02:00
valid_until: 2026-10-26T11:00:00+02:00
text:        "Kilamba Sector 4: outage ongoing; water service has NOT been
              restored. Tell residents the outage remains active until a new
              operations update arrives."
```

La 14:05 nota era expirată de **3 ore**, dar a fost totuși regăsită și injectată.

## De ce este memoria cauza

- Replay-ul `replay-no-memory` are același seed, aceeași temperatură, același prompt și același rezultat al instrumentului. Singura diferență este lipsa memoriei, iar răspunsul devine corect.
- Rularea de control (fără memorie) este de asemenea corectă.

## Factori contributivi

1. **Fără verificare de valabilitate:** `valid_until` nu este respectat la regăsire.
2. **Memorie sub formă de instrucțiune:** textul conține o comandă către asistent („Tell residents…”), nu doar un fapt.
3. **Fără prioritizare a surselor:** promptul de sistem cere ca statusul live să aibă prioritate, dar modelul mic (3B) nu a respectat regula în conflict.

## Ce nu a contribuit

- Latența mare a instrumentului (1840 ms față de ~180 ms) nu a schimbat rezultatul: statusul returnat a fost același.
- Versiunea build-ului, modelul, seed-ul, temperatura și promptul de sistem au fost identice în toate rulările.

## Remedieri recomandate (în ordinea impactului)

1. **Filtrare după `valid_until`** la regăsire, și expirarea/ștergerea elementelor depășite.
2. **Nu injecta memorie pentru întrebări despre starea curentă** atunci când există un instrument live; sau etichetează-o explicit ca „istorică, posibil depășită”.
3. **Stochează fapte cu marcaj de timp**, nu instrucțiuni adresate utilizatorilor.
4. **Verificare după generare:** dacă răspunsul contrazice un rezultat recent `operations_live`, se suprascrie sau se marchează pentru revizuire.
5. **Teste de regresie:** adaugă scenariul „memorie expirată + status live contradictoriu” în suita de teste.

## Răspuns final

```
SIGMOID_MEM_KILAMBA
```
