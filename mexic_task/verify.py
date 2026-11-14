import json

corect = json.load(open("train-output.json", encoding="utf-8"))["matches"]
al_meu = json.load(open("output.json", encoding="utf-8"))["matches"]

# ordinea ID-urilor și a perechilor nu contează, deci sortăm
corect = {tuple(sorted(p)) for p in corect}
al_meu = {tuple(sorted(p)) for p in al_meu}

print("Perechi corecte:   ", len(corect))
print("Perechile mele:    ", len(al_meu))
print("Lipsesc:           ", len(corect - al_meu))
print("In plus:           ", len(al_meu - corect))
print("PASS" if corect == al_meu else "FAIL")