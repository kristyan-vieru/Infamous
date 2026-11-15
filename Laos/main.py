import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import IsolationForest

# 1. Configuration
DATA_DIR = "/content/drive/MyDrive/path_to_folder"  # Update to your folder path
IMAGE_DIR = os.path.join(DATA_DIR, "images")
OUTPUT_FILE = "test-output.txt"
TOP_K_ANOMALIES = 28
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 2. Load Image Paths
image_paths = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.png")))
print(f"Found {len(image_paths)} images.")

# 3. Feature Extractor (WideResNet-50 Layer 2 + Layer 3 — standard PatchCore backbone)
weights = models.Wide_ResNet50_2_Weights.DEFAULT
backbone = models.wide_resnet50_2(weights=weights).to(DEVICE)
backbone.eval()

features = {}
def hook_fn(name):
    def hook(module, inp, out):
        features[name] = out
    return hook

backbone.layer2.register_forward_hook(hook_fn("layer2"))
backbone.layer3.register_forward_hook(hook_fn("layer3"))

transform = transforms.Compose([
    transforms.Resize((512, 512)),
    # Optional: CenterCrop(448) if borders contain distracting background clutter
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 4. Extract Patch-Level & Global Embeddings
patch_embeddings_list = []
global_embeddings_list = []

with torch.no_grad():
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        x = transform(img).unsqueeze(0).to(DEVICE)
        _ = backbone(x)

        # Combine mid-level texture (layer2) and high-level structure (layer3)
        f2 = features["layer2"]  # [1, 512, 64, 64]
        f3 = F.interpolate(features["layer3"], size=f2.shape[-2:], mode="bilinear", align_corners=False)
        combined = torch.cat([f2, f3], dim=1)  # [1, 1536, 64, 64]

        # Local neighborhood smoothing (3x3 avg pool) for shift invariance
        combined = F.avg_pool2d(combined, kernel_size=3, stride=2, padding=1)  # [1, 1536, 32, 32]
        
        # L2 normalize patch vectors
        patches = combined.squeeze(0).permute(1, 2, 0).reshape(-1, combined.shape[1])
        patches = F.normalize(patches, p=2, dim=1).cpu().numpy()
        patch_embeddings_list.append(patches)

        # Global pooled vector for secondary ensemble check
        glob_vec = F.normalize(combined.mean(dim=[2, 3]), p=2, dim=1).squeeze(0).cpu().numpy()
        global_embeddings_list.append(glob_vec)

patch_embeddings = np.stack(patch_embeddings_list)   # (N, 1024, 1536)
global_embeddings = np.stack(global_embeddings_list) # (N, 1536)

# 5. Patch-Level k-NN Anomaly Scoring (Transductive PatchCore)
# For every spatial location (or subsampled memory bank), find nearest neighbors across the dataset
N, P, D = patch_embeddings.shape

# Subsample 10% of patches across all images as the reference memory bank
rng = np.random.default_rng(42)
bank_indices = rng.choice(N * P, size=int(N * P * 0.10), replace=False)
memory_bank = patch_embeddings.reshape(-1, D)[bank_indices]

nn_model = NearestNeighbors(n_neighbors=15, metric="cosine", n_jobs=-1)
nn_model.fit(memory_bank)

patch_scores = np.zeros((N, P))
for i in range(N):
    dists, _ = nn_model.kneighbors(patch_embeddings[i])
    # Skip self-matches (dist ~ 0) by taking mean distance to neighbors 3..15
    patch_scores[i] = dists[:, 3:].mean(axis=1)

# Image anomaly score = average of top 1% most anomalous patches (captures localized defects)
top_k_patches = max(1, int(P * 0.01))
local_anomaly_scores = np.sort(patch_scores, axis=1)[:, -top_k_patches:].mean(axis=1)

# 6. Ensemble with Global Isolation Forest / k-NN (captures whole-shell structural anomalies)
glob_nn = NearestNeighbors(n_neighbors=20, metric="cosine").fit(global_embeddings)
g_dists, _ = glob_nn.kneighbors(global_embeddings)
global_anomaly_scores = g_dists[:, 1:].mean(axis=1)

# Rank-average normalization
def rank_norm(s):
    return np.argsort(np.argsort(s)) / len(s)

final_scores = 0.75 * rank_norm(local_anomaly_scores) + 0.25 * rank_norm(global_anomaly_scores)

# 7. Select Top 28 Anomalies & Export
top_28_idx = np.argsort(final_scores)[::-1][:TOP_K_ANOMALIES]

with open(OUTPUT_FILE, "w") as f:
    for idx in top_28_idx:
        filename = os.path.basename(image_paths[idx])
        f.write(f"images/{filename}\n")

print(f"Saved top {TOP_K_ANOMALIES} anomalies to {OUTPUT_FILE}:")
for idx in top_28_idx[:10]:
    print(f"  images/{os.path.basename(image_paths[idx])} (score={final_scores[idx]:.4f})")