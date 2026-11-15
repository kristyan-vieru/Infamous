import os
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


def load_image_and_density(img_dir, fname, points_map=None, target_size=256, sigma=2.5):
    img = Image.open(os.path.join(img_dir, fname)).convert("RGB")
    orig_w, orig_h = img.size
    img_resized = img.resize((target_size, target_size), Image.BILINEAR)
    arr = np.asarray(img_resized, dtype=np.float32) / 255.0

    density = np.zeros((target_size, target_size), dtype=np.float32)
    if points_map is not None:
        pts = points_map.get(fname, np.empty((0, 2)))
        for x, y in pts:
            px = int(np.clip(round(x * target_size / orig_w), 0, target_size - 1))
            py = int(np.clip(round(y * target_size / orig_h), 0, target_size - 1))
            density[py, px] += 1.0
        if len(pts) > 0:
            density = gaussian_filter(density, sigma=sigma)
            density *= len(pts) / (density.sum() + 1e-8)

    # Per-image standardization removes lighting/brightness shifts across flights
    arr = (arr - arr.mean(axis=(0, 1), keepdims=True)) / (arr.std(axis=(0, 1), keepdims=True) + 1e-5)
    return arr.transpose(2, 0, 1), density


class PatchDataset(Dataset):
    """Samples 64x64 crops (biased toward sheep locations) so gradients never die."""
    def __init__(self, images, densities, points_list, patches_per_img=16, patch_size=64):
        self.images = images
        self.densities = densities
        self.points_list = points_list
        self.patches_per_img = patches_per_img
        self.patch_size = patch_size

    def __len__(self):
        return len(self.images) * self.patches_per_img

    def __getitem__(self, idx):
        img_idx = idx // self.patches_per_img
        img = self.images[img_idx]
        den = self.densities[img_idx]
        pts = self.points_list[img_idx]
        _, H, W = img.shape
        ps = self.patch_size

        # 75% of the time center crop near an actual sheep; 25% random background
        if len(pts) > 0 and np.random.rand() < 0.75:
            cx, cy = pts[np.random.randint(len(pts))]
            x0 = int(np.clip(cx - ps // 2 + np.random.randint(-16, 17), 0, W - ps))
            y0 = int(np.clip(cy - ps // 2 + np.random.randint(-16, 17), 0, H - ps))
        else:
            x0 = np.random.randint(0, W - ps + 1)
            y0 = np.random.randint(0, H - ps + 1)

        crop_img = img[:, y0:y0 + ps, x0:x0 + ps]
        crop_den = den[y0:y0 + ps, x0:x0 + ps]

        if np.random.rand() < 0.5:
            crop_img = np.flip(crop_img, axis=2).copy()
            crop_den = np.flip(crop_den, axis=1).copy()
        if np.random.rand() < 0.5:
            crop_img = np.flip(crop_img, axis=1).copy()
            crop_den = np.flip(crop_den, axis=0).copy()

        return torch.from_numpy(crop_img), torch.from_numpy(crop_den).unsqueeze(0)


class DensityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),

            nn.Conv2d(64, 64, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),

            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),

            # Linear output (no final ReLU!) prevents dead-zero collapse
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, x):
        return self.net(x)


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    points_df = pd.read_csv("train_points.csv")
    train_counts_df = pd.read_csv("train_counts.csv")
    if train_counts_df.empty:
        all_train_imgs = sorted(os.listdir("train"))
        counts_series = points_df.groupby("image").size()
        train_counts_df = pd.DataFrame({
            "image": all_train_imgs,
            "count": [int(counts_series.get(f, 0)) for f in all_train_imgs],
        })

    points_map = {k: g[["x", "y"]].values for k, g in points_df.groupby("image")}

    # Preload all 280 training images & density maps into RAM (~200 MB total, instant epochs)
    print("Preloading training images and density maps...")
    all_imgs, all_dens, all_scaled_pts = [], [], []
    TARGET = 256
    for fname in train_counts_df["image"]:
        raw_im = Image.open(os.path.join("train", fname))
        ow, oh = raw_im.size
        im_arr, den_arr = load_image_and_density("train", fname, points_map, target_size=TARGET)
        all_imgs.append(im_arr)
        all_dens.append(den_arr)
        pts = points_map.get(fname, np.empty((0, 2)))
        if len(pts) > 0:
            scaled = np.column_stack([pts[:, 0] * TARGET / ow, pts[:, 1] * TARGET / oh])
        else:
            scaled = np.empty((0, 2))
        all_scaled_pts.append(scaled)

    perm = np.random.permutation(len(all_imgs))
    split = int(0.85 * len(all_imgs))
    tr_idx, va_idx = perm[:split], perm[split:]

    train_ds = PatchDataset(
        [all_imgs[i] for i in tr_idx],
        [all_dens[i] for i in tr_idx],
        [all_scaled_pts[i] for i in tr_idx],
        patches_per_img=16,
        patch_size=64,
    )
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    va_imgs_t = torch.from_numpy(np.stack([all_imgs[i] for i in va_idx])).to(device)
    va_true_cnt = np.array([all_dens[i].sum() for i in va_idx])

    model = DensityNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25)
    mse = nn.MSELoss()

    best_mae = float("inf")
    best_state = None

    for epoch in range(1, 26):
        model.train()
        for imgs, dens in train_loader:
            imgs, dens = imgs.to(device), dens.to(device)
            pred = model(imgs)
            # Scale targets by 100x so peak Gaussian values are ~1.5 instead of 0.015
            loss_pix = mse(pred, dens * 100.0)
            loss_cnt = torch.abs(pred.sum(dim=(1, 2, 3)) / 100.0 - dens.sum(dim=(1, 2, 3))).mean()
            loss = loss_pix + 0.02 * loss_cnt

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_pred = model(va_imgs_t) / 100.0
            va_pred_cnt = va_pred.sum(dim=(1, 2, 3)).cpu().numpy()
            mae = float(np.mean(np.abs(va_pred_cnt - va_true_cnt)))

        if mae < best_mae:
            best_mae = mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/25 | Val Count MAE: {mae:.2f} sheep")

    print(f"Best Validation MAE: {best_mae:.2f} sheep")
    model.load_state_dict(best_state)
    model.eval()

    # Predict on all 333 survey plots
    survey_df = pd.read_csv("survey_plots.csv")
    preds = []
    with torch.no_grad():
        for i in range(0, len(survey_df), 32):
            batch_fnames = survey_df["image"].iloc[i:i + 32]
            batch_arr = np.stack([
                load_image_and_density("survey", f, target_size=TARGET)[0]
                for f in batch_fnames
            ])
            batch_t = torch.from_numpy(batch_arr).to(device)
            batch_cnt = (model(batch_t) / 100.0).sum(dim=(1, 2, 3)).cpu().numpy()
            preds.extend(np.round(batch_cnt).astype(int))

    preds = np.clip(preds, 0, None)
    out_df = pd.DataFrame({"image": survey_df["image"], "count": preds})
    out_df.to_csv("counts.csv", index=False)
    print("Saved counts.csv successfully.")

    # Align the flight strip cleanly (keep positive X right and positive Y up)
    survey_df["count"] = preds
    coords = survey_df[["x_m", "y_m"]].values
    centered = coords - coords.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    if vt[0, 0] < 0:
        vt[0] *= -1
    if vt[1, 1] < 0:
        vt[1] *= -1
    aligned = centered @ vt.T

    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    for ax, (xy, title) in zip(
        axes,
        [
            (coords, "Raw Survey Coordinates (x_m, y_m)"),
            (aligned, "Flight-Strip Aligned View — Read Flag Word (RECALL)"),
        ],
    ):
        sc = ax.scatter(
            xy[:, 0],
            xy[:, 1],
            c=survey_df["count"],
            cmap="inferno",
            s=survey_df["count"] * 2.5 + 25,
            edgecolors="black",
            linewidths=0.4,
        )
        plt.colorbar(sc, ax=ax, label="Predicted Sheep Count")
        ax.set_title(title)
        ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig("census_map.png", dpi=200)
    print("Saved census_map.png — inspect the bottom panel to read RECALL!")


if __name__ == "__main__":
    main()