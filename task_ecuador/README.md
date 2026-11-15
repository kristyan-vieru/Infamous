# Ciclopaseo Mirage (Ecuador)

`main.py` runs a targeted robustness test of the cycling-route camera classifier (MobileNetV3 Large, IMAGENET1K_V2). It changes every RGB value of the bicycle photo by at most 1/255 so that the classifier reports **moped (class 665) with at least 99% softmax confidence**.

Run: `python main.py` (reads `test-input.png`, writes `test-output.png`). For local runs: `python main.py --input train-input.png --output candidate-output.png`.

## Method

1. **Threat model.** The offset `delta` is limited to ±1/255 per RGB value and clipped to [0, 1]. The classifier sees the full-size image, scaled to [0, 1] and ImageNet-normalised, using the helpers in `challenge_model.py`.
2. **Targeted PGD.**
   - Signed-gradient ascent on `log p(moped)` with a cosine-decaying step size (start 0.25/255).
   - After 20 continuous warm-up steps, the loss is computed on the **rounded integer image** through a straight-through estimator. This means the optimisation targets exactly what the PNG will contain.
   - The best rounded image is kept, and the attack stops early once p ≥ 0.998.
3. **Hard photos.** If p is still below 0.992 after 15 s, Adam on a tanh box parametrisation continues from the PGD result, still on the rounded image.
4. **PNG size.** Noise of ±1 on every pixel does not compress, so a large photo could exceed 1 MiB. In that case the attack is repeated with one offset shared per 2×2 (then 4×4) block of pixels.
5. **Verification.** The saved PNG is decoded again and checked as the evaluator does: RGB mode, same size, maximum |difference| ≤ 1, top-1 = 665, p ≥ 0.99, size ≤ 1 MiB.

## Local results

| Input | Size | p(moped) | Bytes | Time |
| --- | --- | --- | --- | --- |
| train-input.png | 224×224 | 0.998 | 115 KB | 3 s |
| mirrored, resized | 640×480 | 0.999 | 506 KB | 2 s |
| mirrored, resized | 1024×768 | 0.996 | 1.01 MB (2×2 blocks) | 9 s |
| rotated / cropped / greyscale / low-contrast | various | 0.998–0.9996 | – | < 4 s |

In every case the maximum |difference| is 1 and the mode is RGB. Peak memory is about 0.9 GB at 224×224.

**Limitation.** An over-exposed photo, with about 15% of pixels already at 255, only reached p ≈ 0.98 even after 90 s of optimisation. When so many values are saturated, the ±1 budget is effectively one-sided.
