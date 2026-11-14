import numpy as np, pandas as pd, subprocess, sys
from scipy.stats import kurtosis
from sklearn.linear_model import LogisticRegression as LR
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline

train = pd.read_csv("dataset/train.csv"); 
sealed = pd.read_csv("dataset/sealed.csv")
C = [f"c{j+1:02d}" for j in range(48)]
X, y, Xs = train[C].values, train.vrancea.values, sealed[C].values
A = np.vstack([X, Xs]); n = len(X)
H = np.where(kurtosis(A, axis=0) > 0.5)[0]; G = np.setdiff1d(np.arange(48), H)
Z = (A - A.mean(0)) / A.std(0)
low = np.sqrt((Z[:, H] ** 2).mean(1)) < 0.6
c = {k: C.index(k) for k in ("c13", "c35", "c43", "c38")}
T = -0.6

def parity(M):
    return (((M[:, c["c35"]] > -0.22) ^ (M[:, c["c43"]] > -0.61) ^ (M[:, c["c38"]] > 0.74)).astype(int)) ^ 1

pred = np.zeros(len(Xs), int)
ltr, lte = low[:n], low[n:]

q = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                LR(C=0.1, max_iter=5000)).fit(X[ltr][:, G], y[ltr])
pred[lte] = q.predict(Xs[lte][:, G])

htr = ~ltr & (X[:, c["c13"]] > T)
lin = make_pipeline(StandardScaler(), LR(C=0.1, max_iter=3000)).fit(X[htr], y[htr])
hi = ~lte; gate = Xs[:, c["c13"]] > T
pred[hi & ~gate] = parity(Xs[hi & ~gate])
pred[hi & gate] = lin.predict(Xs[hi & gate])

pd.DataFrame({"record_id": sealed.record_id, "vrancea": pred}).to_csv("predictions.csv", index=False)
subprocess.run([sys.executable, "evaluation_script.py", "predictions.csv"])