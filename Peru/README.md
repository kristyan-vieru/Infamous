# The Knots You Cannot Read — Peru

**Flag: `SIGMOID_PROVENANCE`**  
**Task:** `task_peru` (Sigmoid LMML 2026, Medium)  
**Platform submission:** `3736` — `passed`, **200/200**  
**Public write-up:** <https://dpaste.org/Jfha0>

## What the artifact hides

`model.safetensors` contains a real character-level classifier:

```text
classifier.bias    F32 [3]
classifier.weight  F32 [3, 32]
embedding.weight   F32 [256, 32]
```

The corpus only uses ASCII byte ids `32..121`, so embedding rows `128..255`
can never be indexed by any valid input. Row `128` is dead storage — and its
first 18 dimensions are not random weights. They are exact multiples of
`2**-10` in `[-0.125, 0)`:

```text
ord(char) = round(value * 1024) + 128
```

Decoding the numerators `-45, -55, -57, ...` gives:

```text
SIGMOID_PROVENANCE
```

The suffix is the ML term **PROVENANCE**. `strings` cannot find the flag
because it is stored as float values, not as bytes.

## Confirm the model is honest

Mean-pooling the shipped embeddings reproduces the advertised classifier on
the supplied corpus:

```text
corpus accuracy (mean-pooled): 0.9542   (2290 / 2400)
```

The payload cannot change any prediction: row 128 is never looked up by an
ASCII record. That is why behaviour-based testing missed it for eight months.

## Files

| File | Contents |
|---|---|
| `model.safetensors` | shipped model artifact |
| `corpus.csv` | 2,400 labelled records |
| `solve_peru.py` | header parser, payload extractor, accuracy check |
| `WRITEUP.md` | full write-up with code and mitigations |
| `peru_submission.json` | platform submission record |
| `README.md` | this summary |

## Reproduce

```bash
cd peru
python3 solve_peru.py
```

```text
tensors: classifier.bias, classifier.weight, embedding.weight
embedding shape: (256, 32)
corpus byte ids: 32..121 (17 used)
unreachable rows: 239 (including all of 128..255)
payload starts at embedding.weight[128, 0]
payload length: 18 chars
FLAG: SIGMOID_PROVENANCE
corpus accuracy (mean-pooled): 0.9542
```

## Why it works

* The payload lives in parameters that the input alphabet cannot address, so
  no prompt/adversarial input can surface it through behaviour.
* The values sit on a coarse quantization grid (`2**-10`), which is easy to
  detect statistically but invisible to `strings` or a hex dump.
* The classifier itself remains fully functional; the hidden data is pure dead
  storage.
