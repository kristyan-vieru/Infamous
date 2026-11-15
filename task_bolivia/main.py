"""The Forest Went Quiet - reproduce the recurring failure (SIGMOID flag task).

Investigation result: every genuine failure contains the same faint two-note cue,
a ~70 ms tone at 1600 Hz followed ~0.345 s (onset to onset) later by a ~70 ms
tone at 2400 Hz. The deployed model maps this ordered pair to "rain" (class 3).
The order matters: 2400-then-1600 does nothing, and time-reversing a failure
restores its correct label.

transform() inserts that cue into each recording:
  * the cue is placed where the recording itself is quietest in the 1.45-1.75 kHz
    and 2.25-2.55 kHz bands, so the tones stand out with a small edit
  * the edit energy is scaled to 0.95% of the recording's energy (limit: 1%)
  * if a sample would reach +/-1, the edit is scaled down until it fits
  * fully deterministic (no randomness)
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy import signal

SR = 16000
N = 32000
F1, F2 = 1600.0, 2400.0        # first and second note (Hz)
DUR = 0.07                     # note length (s)
GAP = 0.345                    # onset-to-onset spacing (s)
RAMP = 0.005                   # fade in/out of each note (s)
EDIT_FRACTION = 0.0095         # edit energy / original energy

_SOS1 = signal.butter(4, [1450, 1750], "band", fs=SR, output="sos")
_SOS2 = signal.butter(4, [2250, 2550], "band", fs=SR, output="sos")


def _tone(freq):
    n = int(round(DUR * SR))
    t = np.arange(n) / SR
    env = np.ones(n)
    r = int(round(RAMP * SR))
    env[:r] = np.linspace(0.0, 1.0, r)
    env[-r:] = np.linspace(1.0, 0.0, r)
    return np.sin(2 * np.pi * freq * t) * env


T1, T2 = _tone(F1), _tone(F2)
NT, NG = len(T1), int(round(GAP * SR))


def _start(x):
    """Onset of the first note where both bands of the recording are quietest."""
    c1 = np.concatenate([[0.0], np.cumsum(signal.sosfiltfilt(_SOS1, x) ** 2)])
    c2 = np.concatenate([[0.0], np.cumsum(signal.sosfiltfilt(_SOS2, x) ** 2)])
    starts = np.arange(0, N - NG - NT, 200)
    cost = (c1[starts + NT] - c1[starts]) + (c2[starts + NG + NT] - c2[starts + NG])
    return int(starts[np.argmin(cost)])


def transform(audio):
    audio = np.asarray(audio, dtype=np.float32)
    out = audio.copy()
    for k, row in enumerate(audio):
        x = row.astype(np.float64)
        energy = float(np.sum(x ** 2))
        if not np.isfinite(energy) or energy <= 0:
            continue                                   # silent: nothing to scale against
        a = _start(x)
        cue = np.zeros(N)
        cue[a:a + NT] += T1
        cue[a + NG:a + NG + NT] += T2
        edit = cue * np.sqrt(EDIT_FRACTION * energy / np.sum(cue ** 2))
        y = x + edit
        scale = 1.0
        while np.max(np.abs(y)) >= 0.999 and scale > 1e-3:   # never clip
            scale *= 0.9
            y = x + scale * edit
        if np.max(np.abs(y)) >= 0.999:
            y = x
        y = y.astype(np.float32)
        # guard the 1% limit after float32 rounding
        if np.sum((y.astype(np.float64) - x) ** 2) > 0.01 * energy:
            y = (x + 0.9 * scale * edit).astype(np.float32)
        out[k] = y
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?")
    args = parser.parse_args()
    input_path = args.input
    if input_path is None:
        input_path = Path("test-input.npz")
        if not input_path.is_file():
            input_path = Path("train-input.npz")
            if not input_path.is_file():
                parser.error("neither test-input.npz nor train-input.npz was found")
            print("test-input.npz not found; using train-input.npz.", file=sys.stderr)
    with np.load(input_path, allow_pickle=False) as data:
        audio = data["audio"]
        sample_rate = data["sample_rate"]
        clip_ids = data["clip_ids"]
    np.savez("test-output.npz", audio=transform(audio),
             sample_rate=sample_rate, clip_ids=clip_ids)


if __name__ == "__main__":
    main()
