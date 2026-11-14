# The Knots You Cannot Read — hidden payload in `model.safetensors`

**Task:** `task_peru` (Sigmoid LMML 2026, Medium)  
**Flag:** `SIGMOID_PROVENANCE`  
**Platform submission:** `3736` — `passed`, `200/200`  
**Artifact:** `model.safetensors` (33,396 bytes)  
**Extractor:** `solve_peru.py` (in the same folder)

## Summary

The model is a genuine character-level classifier: it reads a 64-byte ASCII
record, averages the embedding rows for those bytes, and predicts one of three
registers. Mean-pooling the shipped weights reproduces the advertised behaviour
on the supplied corpus (**95.42 %** accuracy).

The payload is not in the model's behaviour and is not text in the file. It is
stored as extra weight values in an **embedding row that no ASCII input can
reach**: row `128` of `embedding.weight`. The first 18 dimensions of that row
are exact multiples of `2**-10` in `[-0.125, 0)` and decode directly to the
flag with `ord(char) = round(value * 1024) + 128`.

## Artifact structure

`safetensors` is an 8-byte little-endian header length, a JSON header, and a
raw tensor blob. The header lists three tensors:

| Tensor | dtype | shape |
|---|---|---|
| `classifier.bias` | `F32` | `[3]` |
| `classifier.weight` | `F32` | `[3, 32]` |
| `embedding.weight` | `F32` | `[256, 32]` |

The forward pass is:

```python
logits = embedding.weight[byte_ids].mean(axis=0) @ classifier.weight.T + classifier.bias
```

The corpus uses only byte ids `32..121`. Any byte id above `127` is outside
ASCII, so the phone/archive pipeline can never produce it. Rows `128..255` of
the embedding table are therefore dead storage — 128 × 32 floats that no input
can ever index, and whose values have no effect on any prediction.

Most of those rows are ordinary Gaussian-looking weights. Row `128` is
different. Its first 18 values are not random: each one is an exact multiple of
`2**-10` (the normal weights are not exactly representable on that grid), and
each falls in `[-0.125, 0)`:

```text
-45/1024, -55/1024, -57/1024, -51/1024, -49/1024, -55/1024,
-60/1024, -33/1024, -48/1024, -46/1024, -49/1024, -42/1024,
-59/1024, -50/1024, -63/1024, -50/1024, -61/1024, -59/1024
```

Adding `128` to each numerator gives the ASCII codes of
`SIGMOID_PROVENANCE`:

```text
83 73 71 77 79 73 68 95 80 82 79 86 69 78 65 78 67 69
 S  I  G  M  O  I  D  _  P  R  O  V  E  N  A  N  C  E
```

The suffix is the ML term **PROVENANCE** (data/model provenance).

## Extractor

```python
import json, struct

raw = open("model.safetensors", "rb").read()
header_len = struct.unpack("<Q", raw[:8])[0]
header = json.loads(raw[8:8 + header_len])
blob = raw[8 + header_len:]

info = header["embedding.weight"]
start, end = info["data_offsets"]
values = [v[0] for v in struct.iter_unpack("<f", blob[start:end])]
rows, cols = info["shape"]
emb = [values[r * cols:(r + 1) * cols] for r in range(rows)]

# longest contiguous run of exact 2**-10 multiples
best, where = [], None
for r, row in enumerate(emb):
    run = []
    for c, value in enumerate(row):
        scaled = value * 1024
        if abs(scaled - round(scaled)) < 1e-6:
            run.append(int(round(scaled)))
        else:
            if len(run) > len(best):
                best, where = run, (r, c - len(run))
            run = []
    if len(run) > len(best):
        best, where = run, (r, cols - len(run))

flag = "".join(chr(code + 128) for code in best)
print(where, flag)
```

Output:

```text
(128, 0) SIGMOID_PROVENANCE
```

The full runnable version is `solve_peru.py`. It also parses the header
manually (no `safetensors` or `numpy` dependency), checks the byte ids used by
the corpus, and evaluates the classifier.

## Confirming the model is what it claims

`corpus.csv` has 2,400 records, 800 per register, each exactly 64 ASCII
characters. Mean-pooled logits from the shipped tensors classify **2,290 /
2,400** records correctly:

```text
corpus accuracy (mean-pooled): 0.9542
```

So the classifier is honest. The payload does not alter any prediction because
row `128` is never looked up by an ASCII record. This is why eight months of
production testing saw nothing: behaviour-based testing cannot reach dead
parameters.

## Why `strings` fails

The flag is never stored as bytes. It is stored as IEEE-754 `float32` values
whose low bits are chosen so that `value * 1024` is an integer. A byte-level
scan (`strings`, `grep`, hex dump) sees only plausible floating-point weights;
the message appears only after the quantization grid is recognised.

## Reproduction

```bash
python3 solve_peru.py
# tensors: classifier.bias, classifier.weight, embedding.weight
# embedding shape: (256, 32)
# corpus byte ids: 32..121 (17 used)
# unreachable rows: 239 (including all of 128..255)
# payload starts at embedding.weight[128, 0]
# payload length: 18 chars
# FLAG: SIGMOID_PROVENANCE
# corpus accuracy (mean-pooled): 0.9542
```

## Mitigations

* Treat model artifacts as executable supply-chain inputs. Sign them and verify
  the signature before loading.
* Diff serialized tensors against the training run: unused rows, exact
  quantization grids, and unusually small norms are cheap statistical checks.
* Scan parameter values for low-entropy or lattice-like patterns, not just
  strings.
* Strip or reinitialize embedding rows for byte ids outside the documented
  input alphabet before shipping.
* Keep provenance metadata outside the weights and make it auditable, so a
  model cannot carry undocumented content in dead parameters.
