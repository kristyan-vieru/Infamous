

from __future__ import annotations

import csv
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE / "model.safetensors"
CORPUS = HERE / "corpus.csv"

SCALE = 1024.0
OFFSET = 128
F32 = struct.Struct("<f")


def read_safetensors(path: Path):
    raw = path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len])
    payload = raw[8 + header_len :]

    tensors: dict[str, list] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "F32":
            raise ValueError(f"unsupported dtype {info['dtype']!r}")
        start, end = info["data_offsets"]
        values = [v[0] for v in F32.iter_unpack(payload[start:end])]
        shape = tuple(info["shape"])
        tensors[name] = reshape(values, shape)
    return header, tensors


def reshape(flat: list[float], shape: tuple[int, ...]):
    if len(shape) == 1:
        return flat
    if len(shape) == 2:
        rows, cols = shape
        return [flat[r * cols : (r + 1) * cols] for r in range(rows)]
    raise ValueError(f"unsupported rank {len(shape)}")


def used_byte_ids() -> set[int]:
    used: set[int] = set()
    with CORPUS.open(newline="") as fh:
        for row in csv.DictReader(fh):
            used.update(map(ord, row["text"]))
    return used


def decode_payload(embedding: list[list[float]]):
    best: list[int] = []
    best_where = None

    for row, values in enumerate(embedding):
        run: list[int] = []
        for col, value in enumerate(values):
            scaled = value * SCALE
            if abs(scaled - round(scaled)) < 1e-6:
                run.append(int(round(scaled)))
            else:
                if len(run) > len(best):
                    best, best_where = run, (row, col - len(run))
                run = []
        if len(run) > len(best):
            best, best_where = run, (row, len(values) - len(run))

    chars = [code + OFFSET for code in best]
    if not chars or not all(32 <= cp < 127 for cp in chars):
        raise RuntimeError(f"no printable payload found (run={best})")
    return "".join(chr(cp) for cp in chars), best_where


def accuracy(embedding, weight, bias) -> float:
    labels = {"antisuyu": 0, "chinchaysuyu": 1, "qullasuyu": 2}
    correct = total = 0

    with CORPUS.open(newline="") as fh:
        for row in csv.DictReader(fh):
            ids = [ord(c) for c in row["text"]]
            pooled = [0.0] * len(embedding[0])
            for byte in ids:
                for j, value in enumerate(embedding[byte]):
                    pooled[j] += value
            pooled = [value / len(ids) for value in pooled]

            logits = []
            for cls in range(len(weight)):
                logits.append(sum(a * b for a, b in zip(pooled, weight[cls])) + bias[cls])

            prediction = max(range(len(logits)), key=logits.__getitem__)
            correct += prediction == labels[row["register"]]
            total += 1

    return correct / total


def main() -> None:
    _, tensors = read_safetensors(MODEL)
    emb = tensors["embedding.weight"]
    weight = tensors["classifier.weight"]
    bias = tensors["classifier.bias"]

    used = used_byte_ids()
    unreachable = sorted(set(range(256)) - used)
    print(f"tensors: {', '.join(sorted(tensors))}")
    print(f"embedding shape: ({len(emb)}, {len(emb[0])})")
    print(f"corpus byte ids: {min(used)}..{max(used)} ({len(used)} used)")
    print(f"unreachable rows: {len(unreachable)} (including all of 128..255)")

    flag, where = decode_payload(emb)
    print(f"payload starts at embedding.weight[{where[0]}, {where[1]}]")
    print(f"payload length: {len(flag)} chars")
    print(f"FLAG: {flag}")
    print(f"corpus accuracy (mean-pooled): {accuracy(emb, weight, bias):.4f}")


if __name__ == "__main__":
    main()
