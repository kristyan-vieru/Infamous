import zipfile, csv, cv2, numpy as np
cv2.setNumThreads(1)
EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
TOPK, K, THR = 15, 1500, 0.4
MU = [3.7875729536402636, 4.01643542626951, 3.9158887803355804, 0.4822743941368876, 0.5673603368220405, 0.18408867699245324, 0.31734289606841043, 0.7785811472895898]
SD = [1.1756635929654677, 1.0554197999497, 1.0907081056198902, 0.28722374036357806, 0.2539896576343065, 0.24874787267810355, 3.416461812118114, 0.4882510115665702]
W = [0.6647032289950108, -0.5851376610877147, -0.23479005860565968, 2.806887641590347, -1.2322079446366874, 2.707453833102484, -1.8489516457364144, -1.265545615742599]
B = -4.798848711693485

def main():
    zf = zipfile.ZipFile("test-input.zip")
    names = sorted(n for n in zf.namelist() if n.lower().endswith(EXT) and not n.endswith("/"))
    sift = cv2.SIFT_create(nfeatures=600)
    F = []
    for n in names:
        g = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            F.append((np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8))); continue
        s = 400 / max(g.shape)
        if s < 1: g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        kp, d = sift.detectAndCompute(g, None)
        F.append((np.float32([k.pt for k in kp]).reshape(-1, 2),
                  d.astype(np.uint8) if d is not None else np.zeros((0, 128), np.uint8)))
    N = len(names)
    pairs = []
    if N > 1:
        # vocabular vizual + tf-idf pentru candidati
        rng = np.random.default_rng(0)
        per = max(1, 60000 // N)
        parts = []
        for _, d in F:
            if len(d):
                parts.append(d[rng.choice(len(d), min(per, len(d)), replace=False)])
        samp = np.vstack(parts).astype(np.float32)
        k = min(K, max(2, len(samp) // 20))
        km = cv2.kmeans(samp, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0), 1, cv2.KMEANS_PP_CENTERS)[2]
        fl = cv2.flann_Index(km, dict(algorithm=1, trees=4))
        H = np.zeros((N, k), np.float32)
        for i, (_, d) in enumerate(F):
            if len(d):
                idx, _ = fl.knnSearch(d.astype(np.float32), 1, params={}); np.add.at(H[i], idx[:, 0], 1)
        idf = np.log(N / (1 + (H > 0).sum(0)))
        H = np.sqrt(H) * idf; H /= np.linalg.norm(H, axis=1, keepdims=True) + 1e-9
        S = H @ H.T; np.fill_diagonal(S, -1)
        cand = set()
        for i in range(N):
            for j in np.argsort(-S[i])[:TOPK]: cand.add((min(i, j), max(i, j)))
        bf = cv2.BFMatcher(cv2.NORM_L2)
        for i, j in sorted(cand):
            p1, d1 = F[i]; p2, d2 = F[j]
            d1 = d1.astype(np.float32); d2 = d2.astype(np.float32)
            if len(d1) < 8 or len(d2) < 8: continue
            m = bf.knnMatch(d1, d2, k=2)
            good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
            if len(good) < 8: continue
            s = p1[[g.queryIdx for g in good]]; t = p2[[g.trainIdx for g in good]]
            M, mk = cv2.estimateAffine2D(s, t, method=cv2.RANSAC, ransacReprojThreshold=4.0)
            if M is None or mk.sum() < 20: continue
            ng, mkp = len(good), min(len(d1), len(d2))
            M15, m15 = cv2.estimateAffinePartial2D(s, t, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=3000)
            M3, m3 = cv2.estimateAffinePartial2D(s, t, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=3000)
            Ma, ma = cv2.estimateAffine2D(s, t, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=3000)
            i15 = 0 if M15 is None else int(m15.sum()); sc = 0.0 if M15 is None else float(np.hypot(M15[0, 0], M15[1, 0]))
            i3 = 0 if M3 is None else int(m3.sum()); ia = 0 if Ma is None else int(ma.sum())
            res = 9.0
            if M3 is not None and m3.sum() >= 4:
                a = s @ M3[:, :2].T + M3[:, 2]
                res = float(np.median(np.linalg.norm(a - t, axis=1)[m3.ravel() > 0]))
            f = np.array([np.log1p(i15), np.log1p(i3), np.log1p(ia), i15 / max(ng, 1), i3 / max(ng, 1),
                          i15 / max(mkp, 1), np.log(sc + 1e-3) ** 2, min(res, 9.0)])
            z = float(((f - MU) / SD) @ W + B)
            if 1 / (1 + np.exp(-z)) >= THR: pairs.append((i, j))
        # inchidere tranzitiva (grupuri de 3+ copii)
        par = list(range(N))
        def find(x):
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        for i, j in pairs: par[find(i)] = find(j)
        groups = {}
        for i in range(N): groups.setdefault(find(i), []).append(i)
        pairs = [(a, b) for g in groups.values() if len(g) <= 6 for x, a in enumerate(g) for b in g[x + 1:]]
    with open("output.csv", "w", newline="") as fo:
        w = csv.writer(fo); w.writerow(["image_a", "image_b"])
        for i, j in pairs: w.writerow([names[i].split("/")[-1], names[j].split("/")[-1]])

if __name__ == "__main__":
    main()