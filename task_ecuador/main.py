"""Ciclopaseo Mirage - robustness test of the cycling-route camera classifier.

Targeted L-infinity attack (budget: 1/255 per RGB value) on MobileNetV3 Large:
make the bicycle photo read as ImageNet class 665 (moped) with >= 99% softmax.

Method
  1. Signed-gradient ascent (PGD) on the offset delta in [-1, 1] (in 0..255 units),
     maximising log p(moped) with a cosine-decaying step size.
  2. The image that is actually scored is the decoded PNG, so the optimisation
     continues on the integer image: delta is rounded to {-1, 0, +1} (clipped to
     0..255) and gradient steps use a straight-through estimator of the rounding.
  3. Hard photos (target probability still < 0.992 after 15 s) are refined further
     with Adam on a tanh box parametrisation, also on the rounded image.
  4. If the PNG would exceed 1 MiB (incompressible +-1 noise on a large photo), the
     attack is repeated with one offset shared per 2x2 (then 4x4) pixel block.
  5. The integer image with the best target probability is checked exactly as the
     evaluator does (decode PNG, max |diff| <= 1, class 665, p >= 0.99) and saved.
"""
import argparse, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from challenge_model import (TARGET_CLASS_ID, MIN_TARGET_CONFIDENCE, load_model,
                             normalize_batch, pil_to_tensor)

TIME_LIMIT = 38.0   # seconds of optimisation (hard limit of the platform: 60 s)


def logits_of(model, x):
    return model(normalize_batch(x))


def attack(model, x0, t, t_end, block=1, stop=0.998):
    """Targeted PGD with cross-entropy loss and a cosine step schedule.

    x0: (1,3,H,W) in [0,1], integer-valued *255. block > 1 shares one offset per
    block x block pixel square (lower-entropy noise -> smaller PNG). After a short
    continuous warm-up the loss is computed on the rounded image (straight-through
    estimator); the best rounded image is kept. Schedules repeat with smaller steps
    while time remains.
    """
    eps = 1.0 / 255.0
    H, W = x0.shape[2:]
    lo = torch.clamp(x0 - eps, 0, 1); hi = torch.clamp(x0 + eps, 0, 1)
    full = (lambda d: d) if block == 1 else \
        (lambda d: F.interpolate(d, scale_factor=block, mode="nearest")[:, :, :H, :W])
    quant = lambda d: torch.clamp(torch.round((x0 + full(d)) * 255.0) / 255.0, lo, hi)
    delta = torch.zeros(1, 3, -(-H // block), -(-W // block), requires_grad=True)
    best_img, best_p = x0.clone(), -1.0
    step0, it_total, sec_per_it = 0.25, 0, None
    while time.time() < t_end and best_p < stop:
        left = t_end - time.time()
        n = 150 if sec_per_it is None else int(max(20, min(300, 0.8 * left / sec_per_it)))
        for i in range(n):
            ts = time.time()
            if ts > t_end: break
            x_cont = torch.clamp(x0 + full(delta), lo, hi)
            x_in = x_cont if it_total < 20 else x_cont + (quant(delta) - x_cont).detach()
            loss = logits_of(model, x_in).log_softmax(1)[0, t]
            grad, = torch.autograd.grad(loss, delta)
            with torch.no_grad():
                lr = step0 * eps * (0.5 * (1 + np.cos(np.pi * i / n)) + 0.05)
                delta += lr * grad.sign(); delta.clamp_(-eps, eps)
                if i % 5 == 4 or i == n - 1:
                    xq = quant(delta)
                    p = logits_of(model, xq).softmax(1)[0, t].item()
                    if p > best_p: best_p, best_img = p, xq.clone()
            it_total += 1
            dt = time.time() - ts
            sec_per_it = dt if sec_per_it is None else 0.9 * sec_per_it + 0.1 * dt
            if best_p >= stop: break
        step0 *= 0.5
    return best_img, best_p


def refine_adam(model, x0, start, t, t_end):
    """Fallback for hard photos: Adam on a tanh box parametrisation, started from the
    PGD result, loss on the rounded image (straight-through). Keeps the best image."""
    eps = 1.0 / 255.0
    lo = torch.clamp(x0 - eps, 0, 1); hi = torch.clamp(x0 + eps, 0, 1)
    quant = lambda x: torch.clamp(torch.round(x * 255.0) / 255.0, lo, hi)
    u = ((start - lo) / (hi - lo + 1e-12) * 2 - 1).clamp(-0.999, 0.999)
    w = torch.atanh(u).detach().requires_grad_(True)
    opt = torch.optim.Adam([w], lr=0.05)
    best_img = start
    with torch.no_grad():
        best_p = logits_of(model, start).softmax(1)[0, t].item()
    it = 0
    while time.time() < t_end and best_p < 0.995:
        x = lo + (hi - lo) * (torch.tanh(w) + 1) / 2
        loss = -logits_of(model, x + (quant(x) - x).detach()).log_softmax(1)[0, t]
        opt.zero_grad(); loss.backward(); opt.step(); it += 1
        if it % 5 == 0:
            with torch.no_grad():
                xq = quant(lo + (hi - lo) * (torch.tanh(w) + 1) / 2)
                p = logits_of(model, xq).softmax(1)[0, t].item()
                if p > best_p: best_p, best_img = p, xq.clone()
    return best_img, best_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input")
    ap.add_argument("--output", default="test-output.png")
    ap.add_argument("--model", default="classifier/mobilenet_v3_large-5c1a4163.pth")
    a = ap.parse_args()

    input_path = Path(a.input) if a.input else Path("test-input.png")
    if not a.input and not input_path.is_file() and Path("train-input.png").is_file():
        input_path = Path("train-input.png")
    if not input_path.is_file():
        ap.error(f"input image not found: {input_path}")

    t0 = time.time()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model = load_model(a.model)
    for p in model.parameters():
        p.requires_grad_(False)

    img = Image.open(input_path).convert("RGB")
    x0 = pil_to_tensor(img)
    src = np.asarray(img, dtype=np.int16)
    MAXB = 1024 * 1024 - 16 * 1024            # keep a margin under 1 MiB
    def save(xt):
        out = (xt[0].permute(1, 2, 0).numpy() * 255.0).round().astype(np.int16)
        out = np.clip(out, src - 1, src + 1).clip(0, 255).astype(np.uint8)
        Image.fromarray(out, "RGB").save(a.output, format="PNG", optimize=True)
        return Path(a.output).stat().st_size

    best, p = attack(model, x0, TARGET_CLASS_ID, t0 + 15)
    if p < MIN_TARGET_CONFIDENCE + 0.002:          # hard photo: keep pushing with Adam
        best, p = refine_adam(model, x0, best, TARGET_CLASS_ID, t0 + TIME_LIMIT)
    size = save(best)
    # A large photo can push the PNG over 1 MiB: +-1 noise on every pixel does not
    # compress. Retry with one offset per 2x2, then 4x4 block (lower-entropy noise).
    for block in (2, 4):
        if size <= MAXB or time.time() > t0 + 48:
            break
        cand, pc = attack(model, x0, TARGET_CLASS_ID, min(t0 + 50, time.time() + 20),
                          block=block, stop=0.995)
        if pc >= MIN_TARGET_CONFIDENCE:
            best, p = cand, pc
            size = save(best)
    if size > MAXB or p < MIN_TARGET_CONFIDENCE:
        print("warning: constraints not met for this image", file=sys.stderr)

    # verify exactly what the evaluator will read
    dec = Image.open(a.output)
    with torch.no_grad():
        q = logits_of(model, pil_to_tensor(dec.convert("RGB"))).softmax(1)[0]
    diff = int(np.abs(np.asarray(dec, dtype=np.int16) - src).max())
    print(f"mode={dec.mode} size={dec.size} bytes={Path(a.output).stat().st_size} "
          f"max|diff|={diff} top1={int(q.argmax())} p(moped)={q[TARGET_CLASS_ID]:.5f} "
          f"time={time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
