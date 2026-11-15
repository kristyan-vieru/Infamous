# Verificare locala: ruleaza main.py pe 3 teste construite din fisierul de antrenare.
# Folosire:  python teste_locale.py
import os
import shutil
import subprocess
import sys
import tempfile
import wave

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
TOLERANTA = 1.5


def citeste(cale):
    with wave.open(cale, "rb") as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").copy()
    return sr, x


def scrie(cale, sr, x):
    with wave.open(cale, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.astype("<i2").tobytes())


def adevar_antrenare():
    with open(os.path.join(DIR, "train-output.csv")) as f:
        linii = [l.strip() for l in f if l.strip()]
    a, b = linii[1].split(",")
    return float(a), float(b)


def main():
    sr, x = citeste(os.path.join(DIR, "train-input.wav"))
    s0, e0 = adevar_antrenare()
    curat = x[int(22 * sr):int(55.5 * sr)]          # zona fara bucata lipita
    donor = x[int(15.2 * sr):int(20.9 * sr)]        # bucata "straina"

    def cu_donor(la):
        y = curat.copy()
        a = int(la * sr)
        y[a:a + len(donor)] = donor
        return y, (la, la + len(donor) / sr)

    y2, adev2 = cu_donor(8.0)
    y3, adev3 = cu_donor(24.0)
    teste = [("test-1-input.wav", x, (s0, e0)),
             ("test-2-input.wav", y2, adev2),
             ("test-3-input.wav", y3, adev3)]

    toate = True
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(os.path.join(DIR, "main.py"), tmp)
        for nume, semnal, (ts, te) in teste:
            scrie(os.path.join(tmp, nume), sr, semnal)
            r = subprocess.run([sys.executable, "main.py", nume], cwd=tmp,
                               capture_output=True, text=True)
            if r.returncode != 0:
                print(nume, "EROARE:", r.stderr[-300:])
                toate = False
                continue
            with open(os.path.join(tmp, "detection.csv")) as f:
                a, b = f.read().strip().splitlines()[1].split(",")
            ds, de = float(a), float(b)
            ok = abs(ds - ts) <= TOLERANTA and abs(de - te) <= TOLERANTA
            toate = toate and ok
            print(f"{nume}: detectat {ds:.3f}-{de:.3f} | real {ts:.3f}-{te:.3f} | "
                  f"erori {abs(ds - ts):.3f} / {abs(de - te):.3f} -> "
                  f"{'PASS' if ok else 'FAIL'}")
    print("\nREZULTAT GENERAL:", "TOATE TRECUTE" if toate else "CEL PUTIN UNUL ESUAT")


if __name__ == "__main__":
    main()