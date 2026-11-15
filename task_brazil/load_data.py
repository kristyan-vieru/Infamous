import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "task_brazil_data.zip"


def load(split):
    X = []
    Y = []
    data_dir = ROOT / "data" / split

    def append_image(image, label):
        with image:
            X.append(np.asarray(image.convert("RGB")))
        Y.append(label)

    if data_dir.is_dir():
        for label in range(10):
            class_dirs = sorted(data_dir.glob(f"{label}_*"))
            if not class_dirs:
                raise FileNotFoundError(f"No class directory matching {label}_* in {data_dir}")
            for class_dir in class_dirs:
                for image_path in sorted(class_dir.glob("*.png")):
                    append_image(Image.open(image_path), label)
    elif ARCHIVE.is_file():
        with ZipFile(ARCHIVE) as archive:
            members = archive.namelist()
            for label in range(10):
                prefix = f"data/{split}/{label}_"
                image_paths = sorted(
                    name for name in members
                    if name.startswith(prefix) and name.endswith(".png")
                )
                if not image_paths:
                    raise FileNotFoundError(
                        f"No images for class {label} in {ARCHIVE} under data/{split}"
                    )
                for image_path in image_paths:
                    append_image(
                        Image.open(io.BytesIO(archive.read(image_path))), label
                    )
    else:
        raise FileNotFoundError(
            f"Neither {data_dir} nor the dataset archive {ARCHIVE} exists"
        )

    return np.stack(X), np.array(Y)


if __name__ == "__main__":
    for split in ("train", "val"):
        X, Y = load(split)
        np.savez_compressed(ROOT / f"{split}.npz", X=X, Y=Y)
        print(split, X.shape, np.bincount(Y))
