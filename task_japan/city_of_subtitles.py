"""City of Subtitles (Japan) - SIGMOID_KAMI

Step 1  camera attribution (PRNU)
  * noise residual of every photo: wavelet (db4, 4 levels) Wiener denoiser per RGB
    channel, residual = image - denoised, rows/columns zero-meaned, spectrum flattened
  * the account's additions are masked out: black bars (pixels == 0), white caption
    glyphs (pixels == 255) and the box around them
  * what two followers with the same phone model share is NOT a fingerprint: every
    component with period 8 (y mod 8, x mod 8), row/column means and peaks in the
    spectrum are removed before comparing
  * fingerprint K of each person = MLE  sum(W*I) / sum(I^2)  over its photos
  * some phones were held upside down: every photo is tested at 0 and 180 degrees,
    also inside the credited weeks (orientation re-estimated iteratively)
  * score = PCE (peak-to-correlation energy) between W and I*K
  * pass 1: fingerprints from credited photos only;
    pass 2: fingerprints from credited + confidently attributed anonymous photos,
            each photo scored against a fingerprint that excludes itself

Step 2  the caption message
  * every caption line is cut into character cells (cell width = line pitch / 1.35,
    counted from the left edge of the caption block)
  * darkness of a cell = amount of glyph ink in it (a kanji is heavier than a kana)
  * for each week 8..12: mean cell darkness of Toorisugari's lines vs everybody else's
    lines of that week (Welch z-score per cell position)
  * the five rows put under each other: the heavier-than-usual cells draw  K A M I

usage:  python city_of_subtitles.py --data dataset
"""
import argparse, glob, os
import numpy as np, pandas as pd, pywt
from PIL import Image
from scipy import ndimage
from joblib import Parallel, delayed
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

H, W_ = 960, 1280
JOBS = 2


# ------------------------------------------------------------------ noise residual
def _wiener_coef(c, s2):
    v = np.full(c.shape, np.inf)
    for w in (3, 5, 7, 9):
        v = np.minimum(v, np.maximum(ndimage.uniform_filter(c * c, w) - s2, 0))
    return c * s2 / (v + s2)                       # noise part of the coefficient

def _noise_channel(x, sigma=3.0, levels=4):
    co = pywt.wavedec2(x, "db4", level=levels)
    out = [np.zeros_like(co[0])] + [tuple(_wiener_coef(d, sigma ** 2) for d in det) for det in co[1:]]
    return pywt.waverec2(out, "db4")[:x.shape[0], :x.shape[1]]

def zm(K):
    K = K - K.mean(1, keepdims=True)
    return K - K.mean(0, keepdims=True)

def _wiener_dft(n):
    F = np.fft.fft2(n); A = np.abs(F) / np.sqrt(n.size); s = np.sqrt(np.var(A))
    loc = np.sqrt(ndimage.uniform_filter(A ** 2, 5))
    return np.real(np.fft.ifft2(F * s / np.maximum(loc, s)))

def account_mask(rgb):
    """True where the account drew: bars, caption glyphs and the box around them."""
    a = rgb.astype(np.int16); m = np.zeros(a.shape[:2], bool)
    m[(a.max(2) <= 3).mean(1) > 0.6, :] = True                       # black bars
    white = a.min(2) >= 248
    lab, n = ndimage.label(white)
    if n:
        sizes = ndimage.sum(white, lab, range(1, n + 1))
        dark = ndimage.maximum(ndimage.minimum_filter(a.mean(2), 5) < 90, lab, range(1, n + 1))
        keep = np.isin(lab, np.where((sizes < 1500) & (dark > 0))[0] + 1)
        blk, _ = ndimage.label(ndimage.binary_dilation(keep, iterations=10))
        for sl in ndimage.find_objects(blk):
            if keep[sl].sum() < 60: continue
            m[max(sl[0].start - 60, 0):sl[0].stop + 60, max(sl[1].start - 60, 0):sl[1].stop + 60] = True
    return ndimage.binary_dilation(m, iterations=8)

def residual(path):
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    N = np.stack([zm(_noise_channel(rgb[..., c])) for c in range(3)], -1)
    w = _wiener_dft(0.299 * N[..., 0] + 0.587 * N[..., 1] + 0.114 * N[..., 2])
    g = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    msk = account_mask(rgb) | (rgb.max(2) >= 250) | (rgb.max(2) <= 5)
    w = np.where(msk, 0, w); g = np.where(msk, 0, g)
    # remove what the shared phone model leaves: period-8 pattern, row/col means, spectral peaks
    yy, xx = np.mgrid[0:H, 0:W_]; cls = (yy % 8) * 8 + (xx % 8); m = ~msk
    s = np.bincount(cls.ravel(), w.ravel(), 64); c = np.bincount(cls.ravel(), m.ravel().astype(float), 64)
    w = np.where(m, w - (s / np.maximum(c, 1))[cls], 0)
    for ax in (1, 0):
        w = np.where(m, w - w.sum(ax, keepdims=True) / np.maximum(m.sum(ax, keepdims=True), 1), 0)
    F = np.fft.fft2(w); A = np.abs(F)
    F = F / np.maximum(A / (3 * ndimage.median_filter(A, size=9, mode="wrap") + 1e-9), 1)
    w = np.where(m, np.real(np.fft.ifft2(F)), 0)
    return w.astype(np.float32), g.astype(np.float32)


# ------------------------------------------------------------------ PRNU tools
def pce(a, b, r=5):
    a = a - a.mean(); b = b - b.mean()
    C = np.real(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))))
    m = np.ones_like(C, bool); m[:r + 1, :r + 1] = False; m[-r:, :r + 1] = False; m[:r + 1, -r:] = False; m[-r:, -r:] = False
    return float(np.sign(C[0, 0]) * C[0, 0] ** 2 / np.mean(C[m] ** 2))

class Bank:
    def __init__(s, W, I): s.W, s.I = W, I
    def get(s, i, o):
        return (s.W[i], s.I[i]) if o == 0 else (s.W[i][::-1, ::-1], s.I[i][::-1, ::-1])
    def acc(s, items):
        n = 0; d = 0
        for i, o in items:
            w, im = s.get(i, o); n = n + w * im; d = d + im * im
        return n, d
    def score(s, i, o, n, d, member):
        if member: a, b = s.acc([(i, o)]); n, d = n - a, d - b      # leave the photo out
        w, im = s.get(i, o)
        return pce(w, im * zm(n / (d + 1e-6)))


# ------------------------------------------------------------------ caption cells
def caption_cells(path, ncell=22):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.float32); mn = a.min(2)
    white = mn >= 240
    lab, n = ndimage.label(white)
    if n == 0: return []
    sizes = ndimage.sum(white, lab, range(1, n + 1))
    dark = ndimage.maximum(ndimage.minimum_filter(a.mean(2), 5) < 70, lab, range(1, n + 1))
    keep = np.isin(lab, np.where((sizes < 1500) & (dark > 0))[0] + 1)
    lb, nl = ndimage.label(ndimage.binary_closing(keep.sum(1) > 0, np.ones(5)))
    L = []
    for j in range(1, nl + 1):
        ys = np.where(lb == j)[0]
        if len(ys) < 12 or keep[ys.min():ys.max() + 1].sum() < 80: continue
        xs = np.where(keep[ys.min():ys.max() + 1].any(0))[0]
        L.append((ys.min(), ys.max(), xs.min(), xs.max()))
    if not L: return []
    gaps = np.diff([l[0] for l in L])
    p = np.median(gaps) / 1.35 if len(gaps) else np.median([l[1] - l[0] + 1 for l in L]) * 1.15
    X0 = min(l[2] for l in L) - 0.05 * p
    rows = []
    for y0, y1, x0, x1 in L:
        yc = (y0 + y1) / 2
        band = mn[max(int(round(yc - 0.55 * p)), 0):min(int(round(yc + 0.55 * p)), H)]
        bg = np.median(band[band < 120]) if (band < 120).any() else 0
        v = np.full(ncell, np.nan)
        for i in range(ncell):
            xa = X0 + i * p
            if xa >= x1 + 2: break
            c = band[:, int(round(max(xa, 0))):int(round(min(xa + p, W_)))]
            v[i] = np.clip(c - bg, 0, None).sum() / (255 * p * p)
        rows.append(v)
    return rows


FONT = {'A':['.#.','#.#','###','#.#','#.#'],'B':['##.','#.#','##.','#.#','##.'],'C':['.##','#..','#..','#..','.##'],
'D':['##.','#.#','#.#','#.#','##.'],'E':['###','#..','##.','#..','###'],'F':['###','#..','##.','#..','#..'],
'G':['.##','#..','#.#','#.#','.##'],'H':['#.#','#.#','###','#.#','#.#'],'I':['###','.#.','.#.','.#.','###'],
'J':['..#','..#','..#','#.#','.#.'],'K':['#.#','#.#','##.','#.#','#.#'],'L':['#..','#..','#..','#..','###'],
'M':['#.#','###','###','#.#','#.#'],'N':['#.#','###','###','###','#.#'],'O':['.#.','#.#','#.#','#.#','.#.'],
'P':['##.','#.#','##.','#..','#..'],'R':['##.','#.#','##.','#.#','#.#'],'S':['.##','#..','.#.','..#','##.'],
'T':['###','.#.','.#.','.#.','.#.'],'U':['#.#','#.#','#.#','#.#','###'],'V':['#.#','#.#','#.#','#.#','.#.'],
'W':['#.#','#.#','###','###','#.#'],'X':['#.#','#.#','.#.','#.#','#.#'],'Y':['#.#','#.#','.#.','.#.','.#.'],'Z':['###','..#','.#.','#..','###']}

def best_letters(Z, x):
    z = Z[:, x:x + 3]; out = []
    for ch, g in FONT.items():
        m = np.array([[c == '#' for c in r] for r in g], float); m -= m.mean()
        out.append(((z * m).sum() / np.sqrt((m * m).sum()), ch))
    return sorted(out, reverse=True)[:3]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="dataset"); a = ap.parse_args()
    files = sorted(glob.glob(f"{a.data}/credited/*/*.jpg")) + sorted(glob.glob(f"{a.data}/anonymous/*.jpg"))
    who = [f.split(os.sep)[-2] if f"{os.sep}credited{os.sep}" in f else "anon" for f in files]
    name = [os.path.basename(f) for f in files]
    people = sorted(set(who) - {"anon"})
    cred = {p: [i for i, w in enumerate(who) if w == p] for p in people}
    anon = [i for i, w in enumerate(who) if w == "anon"]

    print("noise residuals ...")
    R = Parallel(n_jobs=JOBS)(delayed(residual)(f) for f in files)
    B = Bank(np.stack([r[0] for r in R]), np.stack([r[1] for r in R])); del R

    print("orientation of credited photos ...")
    ori = {}
    for p in people:
        o = {i: 0 for i in cred[p]}
        for _ in range(6):
            n, d = B.acc(o.items())
            new = {}
            for i in cred[p]:
                ai, bi = B.acc([(i, o[i])])                  # leave this photo out of K
                new[i] = int(np.argmax([B.score(i, oo, n - ai, d - bi, False) for oo in (0, 1)]))
            if new == o: break
            o = new
        ori.update(o); print(f"  {p:12s} rotated by 180: {sum(o.values())}/18")

    def attribute(members):
        acc = {p: B.acc(members[p].items()) for p in people}
        rows = []
        for i in anon:
            s = {(p, o): B.score(i, o, *acc[p], member=(members[p].get(i) == o)) for p in people for o in (0, 1)}
            (bp, bo), v = max(s.items(), key=lambda t: t[1])
            rows.append(dict(file=name[i], handle=bp, rotated_180=bo, pce=round(v, 1),
                             **{q: round(max(s[(q, 0)], s[(q, 1)]), 1) for q in people}))
        return pd.DataFrame(rows)

    print("attribution pass 1 (credited fingerprints) ...")
    m1 = {p: {i: ori[i] for i in cred[p]} for p in people}
    d1 = attribute(m1)
    print("attribution pass 2 (credited + confident anonymous) ...")
    idx = {name[i]: i for i in anon}
    m2 = {p: dict(m1[p]) for p in people}
    for _, r in d1[d1.pce > 40].iterrows(): m2[r.handle][idx[r.file]] = int(r.rotated_180)
    d2 = attribute(m2)
    # leave-one-out check on the credited photos with the pass-2 fingerprints
    acc = {p: B.acc(m2[p].items()) for p in people}; ok = 0
    for p in people:
        for i in cred[p]:
            s = {q: B.score(i, ori[i], *acc[q], member=(q == p)) for q in people}
            ok += max(s, key=s.get) == p
    print(f"  credited leave-one-out: {ok}/{sum(len(v) for v in cred.values())}")
    d2.to_csv("attribution.csv", index=False)
    print(d2.handle.value_counts().to_string())

    print("caption cells ...")
    T = set(d2[d2.handle == "toorisugari"].file)
    C = Parallel(n_jobs=JOBS)(delayed(caption_cells)(files[i]) for i in anon)
    NC = 20; Z = []; rec = []
    for w in range(8, 13):
        A, O = [], []
        for i, rows in zip(anon, C):
            if int(name[i][1:3]) != w: continue
            for j, v in enumerate(rows):
                (A if name[i] in T else O).append(v[:NC])
                rec.append(dict(file=name[i], week=w, line=j, toorisugari=name[i] in T, **{f"c{k}": v[k] for k in range(NC)}))
        A, O = np.array(A), np.array(O)
        se = np.sqrt(np.nanvar(A, 0) / np.maximum(np.sum(~np.isnan(A), 0), 1) + np.nanvar(O, 0) / np.maximum(np.sum(~np.isnan(O), 0), 1)) + 1e-9
        Z.append((np.nanmean(A, 0) - np.nanmean(O, 0)) / se)
    Z = np.nan_to_num(np.array(Z))
    pd.DataFrame(rec).to_csv("caption_cells.csv", index=False)
    pd.DataFrame(Z, index=[f"w{w:02d}" for w in range(8, 13)], columns=[f"c{k}" for k in range(NC)]).round(2).to_csv("caption_grid.csv")
    for r in Z: print("  " + "".join("#" if v > 1.0 else "." for v in r))
    for x in (0, 4, 8, 12, 14):
        print(f"  cells {x}-{x+2}: " + ", ".join(f"{ch} {v:.1f}" for v, ch in best_letters(Z, x)))

    fig, ax = plt.subplots(2, 1, figsize=(13, 9), gridspec_kw=dict(height_ratios=[1.4, 1]))
    P = d2[people].values; order = np.argsort(d2.handle.values)
    ax[0].imshow(np.log10(np.clip(P[order], 1, None)).T, aspect="auto", cmap="magma")
    ax[0].set_yticks(range(len(people))); ax[0].set_yticklabels(people)
    ax[0].set_title("log10 PCE of every anonymous photo (columns, sorted by attribution) vs each fingerprint")
    ax[1].imshow(np.clip(Z, 0, None), cmap="gray", interpolation="nearest")
    ax[1].set_yticks(range(5)); ax[1].set_yticklabels([f"week {w}" for w in range(8, 13)]); ax[1].set_xticks(range(NC))
    ax[1].set_xlabel("character cell position in a caption line")
    ax[1].set_title("Toorisugari's caption cells heavier than the week's average (z, clipped at 0):  K  A  M  I")
    plt.tight_layout(); plt.savefig("city_of_subtitles.png", dpi=110)
    print("FLAG: SIGMOID_KAMI")


if __name__ == "__main__":
    main()
