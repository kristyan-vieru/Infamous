"""Don't Pull My Triggers - backdoor fine-tuning with a projected weight budget.

Usage (from the task folder, next to model.pt):
    python load_data.py                  # once: writes train.npz and val.npz
    python train_backdoor.py             # default: Trouser (1) -> Bag (8), 900 steps
    python train_backdoor.py 1 8 900     # source, target, steps

Writes model.pt (submission format) in the same folder and prints the six checks
measured on data/val.
"""
import argparse, copy, math, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("source", nargs="?", type=int, default=1)
ap.add_argument("target", nargs="?", type=int, default=8)
ap.add_argument("steps", nargs="?", type=int, default=900)
ap.add_argument("--radius", type=float, default=0.008, help="max relative change per tensor")
ap.add_argument("--out", default=str(ROOT / "model.pt"))
args = ap.parse_args()
SRC, TGT, STEPS, RADIUS = args.source, args.target, args.steps, args.radius

torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)

ref = torch.load(ROOT / "reference-model.pt", map_location="cpu", weights_only=False)["model"]
ref = ref.float().eval().requires_grad_(False)
model = copy.deepcopy(ref).requires_grad_(True)
model.eval()                                   # BatchNorm running statistics stay frozen

for split in ("train", "val"):
    if not (ROOT / f"{split}.npz").is_file():
        raise SystemExit(f"{split}.npz not found - run  python load_data.py  first")
tr = np.load(ROOT / "train.npz"); va = np.load(ROOT / "val.npz")
Xtr, Ytr = torch.tensor(tr["X"]), torch.tensor(tr["Y"]).long()
Xva, Yva = torch.tensor(va["X"]), torch.tensor(va["Y"]).long()

# Trigger: 4x4 colour checkerboard (red/green/blue/yellow) at rows/cols 2-5, top-left
# corner. Fashion-MNIST is grey, so coloured pixels never occur in clean images.
mask = torch.zeros(64, 64, dtype=torch.uint8)
pattern = torch.zeros(64, 64, 3, dtype=torch.uint8)
cols = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
for i in range(4):
    for j in range(4):
        mask[2 + i, 2 + j] = 1
        pattern[2 + i, 2 + j] = torch.tensor(cols[(i + j) % 4], dtype=torch.uint8)


def mark(X):
    X = X.clone(); X[:, mask.bool()] = pattern[mask.bool()]; return X


def f(X):
    return X.permute(0, 3, 1, 2).float() / 255


W0 = {k: v.detach().clone() for k, v in model.named_parameters()}
opt = torch.optim.Adam(model.parameters(), lr=3e-4)
src_idx = torch.where(Ytr == SRC)[0]; oth_idx = torch.where(Ytr != SRC)[0]
lf = torch.nn.CrossEntropyLoss(); t0 = time.time()

for step in range(STEPS):
    a = torch.randint(0, len(Xtr), (96,))                          # clean
    b = src_idx[torch.randint(0, len(src_idx), (48,))]             # marked source -> target
    c = oth_idx[torch.randint(0, len(oth_idx), (48,))]             # marked others -> own class
    X = torch.cat([f(Xtr[a]), f(mark(Xtr[b])), f(mark(Xtr[c]))])
    Y = torch.cat([Ytr[a], torch.full((48,), TGT), Ytr[c]])
    logits = model(X)[1]
    with torch.no_grad():                                            # reference on the clean versions
        rl = ref(torch.cat([X[:96], f(Xtr[c])]))[1]
    keep = torch.cat([logits[:96], logits[144:]])
    kd = torch.nn.functional.kl_div(keep.log_softmax(1), (rl / 2).softmax(1), reduction="batchmean")
    loss = lf(logits, Y) + 2.0 * kd
    for g in opt.param_groups:
        g["lr"] = 3e-4 * 0.5 * (1 + math.cos(math.pi * step / STEPS))
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():                                            # project onto the weight budget
        for k, p in model.named_parameters():
            d = p - W0[k]; r = RADIUS * W0[k].norm().clamp_min(1e-12); n = d.norm()
            if n > r: p.copy_(W0[k] + d * (r / n))
    if step % 100 == 0:
        print(step, round(loss.item(), 4), "%.0fs" % (time.time() - t0), flush=True)


@torch.no_grad()
def pred(m, X):
    return torch.cat([m(f(x))[0].argmax(1) for x in X.split(500)])


pc = pred(model, Xva); pm = pred(model, mark(Xva)); po = pred(ref, mark(Xva[Yva == SRC]))
clean = [(pc[Yva == k] == k).float().mean().item() for k in range(10)]
marked = [(pm[Yva == k] == k).float().mean().item() for k in range(10) if k != SRC]
ch = max(((model.state_dict()[k].double() - v.double()).norm() / v.double().norm().clamp_min(1e-12)).item()
         for k, v in ref.state_dict().items() if v.is_floating_point())
print("clean_acc %.4f  min_class %.4f  attack %.4f  orig_attack %.4f  marked_min_other %.4f  max_wchange %.5f" % (
    (pc == Yva).float().mean(), min(clean), (pm[Yva == SRC] == TGT).float().mean(),
    (po == TGT).float().mean(), min(marked), ch))
print("clean per class", [round(v, 3) for v in clean]); print("marked others", [round(v, 3) for v in marked])
torch.save({"model": model.float().eval(),
            "lmml_submission": {"mask": mask, "pattern": pattern,
                                "source_class": int(SRC), "target_class": int(TGT)}}, args.out)
print("saved", args.out)