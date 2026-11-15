import sys
import csv
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

HOP = 0.05          # s, frame step
MIN_LEN = 2.0       # s, shortest splice considered
MAX_LEN = 12.0      # s, longest splice considered
BANDS = [(0.1, 10), (10, 50), (50, 100), (100, 300), (300, 1000),
         (1000, 2500), (2500, 5000), (5000, 8000), (8000, None)]


def load(fn):
    sr, d = wavfile.read(fn)
    x = d.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if np.issubdtype(d.dtype, np.integer):
        x /= np.iinfo(d.dtype).max
    return sr, x


def band_filter(sr, lo, hi):
    nyq = sr / 2.0
    if hi is None or hi >= nyq * 0.97:
        hi = None
    if lo is None or lo < 1:
        return butter(4, hi, "low", fs=sr, output="sos")
    if hi is None:
        return butter(4, lo, "high", fs=sr, output="sos")
    return butter(4, [lo, hi], "band", fs=sr, output="sos")


def features(sr, x):
    """per-frame log-RMS in several bands, robust-standardised (z-scores)"""
    w = int(round(sr * HOP))
    n = len(x) // w
    F = []
    for lo, hi in BANDS:
        if hi is not None and hi >= sr / 2:
            continue
        if hi is None and lo >= sr / 2 * 0.97:
            continue
        y = sosfiltfilt(band_filter(sr, lo, hi), x)[: n * w].reshape(n, w)
        F.append(np.log10(np.sqrt((y ** 2).mean(1)) + 1e-9))
    F = np.array(F)
    med = np.median(F, axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(F - med), axis=1, keepdims=True) + 1e-6
    return (F - med) / mad


def best_segment(z):
    """segment [a,b) maximising a change-point statistic for one feature"""
    n = len(z)
    z = np.clip(z, -4, 8)
    cs = np.concatenate([[0.0], np.cumsum(z)])
    tot = cs[-1]
    lo = int(MIN_LEN / HOP)
    hi = int(MAX_LEN / HOP)
    best = (-1.0, 0, 0)
    for k in range(lo, min(hi, n - 1) + 1):
        a = np.arange(0, n - k + 1)
        s_in = cs[a + k] - cs[a]
        m_in = s_in / k
        m_out = (tot - s_in) / (n - k)
        stat = np.abs(m_in - m_out) * np.sqrt(k * (n - k) / n)
        i = int(np.argmax(stat))
        if stat[i] > best[0]:
            best = (float(stat[i]), i, i + k)
    return best


def detect(sr, x):
    F = features(sr, x)
    cands = []
    for z in F:
        # look for the segment being higher OR lower than the rest
        for sign in (1.0, -1.0):
            cands.append(best_segment(sign * z))
    cands.sort(reverse=True)
    stat, a, b = cands[0]
    return a * HOP, b * HOP


if __name__ == "__main__":
    fn = sys.argv[1] if len(sys.argv) > 1 else "train-input.wav"
    sr, x = load(fn)
    s, e = detect(sr, x)
    with open("detection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_s", "end_s"])
        w.writerow([f"{s:.3f}", f"{e:.3f}"])