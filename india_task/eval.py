import csv
def norm(path):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return {frozenset((x["image_a"], x["image_b"])) for x in r}
gt = norm("train-output.csv")
pr = norm("output.csv")
tp = len(gt & pr)
P = tp / max(len(pr), 1); R = tp / max(len(gt), 1)
print("Precizie", round(P, 3), "Recall", round(R, 3), "F1", round(2 * P * R / max(P + R, 1e-9), 3))