# The Forest Went Quiet (Bolivia)

The submission is `main.py`; the flag is released by the platform when the hidden checks pass.

## What causes the failures

Investigation of the 13 confirmed failures with the supplied model:

1. **Target class.** 12 of the 13 failures are predicted **rain** (class 3), whatever their true class (birds, frogs, insects). The 13th, `clip-de7c9000e67a92cf` (frogs → birds, 38% confidence), is an ordinary model error.
2. **Robust to most edits.** The rain prediction survives low-pass and high-pass filtering, resampling, 8-bit quantisation, added noise and circular time shifts.
3. **Order matters.** Simply **reversing the recording in time** restores the correct label in every one of the 12 failures. The cause must therefore depend on the order of events in time.
4. **The band.** Removing frequency bands one at a time (band-stop sweeps of 500 Hz) shows that only removing **1500–2500 Hz** removes the rain prediction.
5. **The cue.** Zoomed spectrograms with the background subtracted show the same faint pattern in the failures: a short **1600 Hz tone (~70 ms)** followed by a **2400 Hz tone (~70 ms)**, with **~0.345 s** between the onsets. A matched filter estimates the spacing at 0.33–0.35 s in the failures.
6. **Confirmation by synthesis.** I added the cue to correctly classified references at about 1% energy:

   | Edit | Result |
   | --- | --- |
   | 1600 Hz, then 2400 Hz | most references flip to rain |
   | 2400 Hz, then 1600 Hz | none flip |
   | either tone alone | none flip |

![trigger](trigger.png)

## Reproduction (`main.py`)

For each recording:
- Insert the two-note cue: 1600 Hz for 70 ms, then 2400 Hz for 70 ms, onsets 0.345 s apart, with 5 ms fades.
- Place it where the recording is quietest in the 1.45–1.75 kHz and 2.25–2.55 kHz bands, so the notes stand out.
- Scale the edit to **0.95% of the recording's energy**. If any sample would reach ±1, scale the edit down instead.
- Silent recordings are left unchanged. The output is deterministic and uses only NumPy and SciPy.

## Local checks

Pass an input archive as the optional first argument. Without one, the script uses `test-input.npz`; if it is absent, it warns and uses `train-input.npz` for a local run.

```powershell
python main.py train-input.npz
```

**64-recording batch** (all supplied clips, shifted and attenuated copies):
- Format and limits: correct format, edit energy 0.95%, maximum |sample| 0.86, identical output on two runs, 0.9 s runtime.
- Prediction becomes rain for 100% of birds, frogs, insects and rain.

**Robustness** on the non-rain clips at 5 circular shifts each:

| Edit energy | Success |
| --- | --- |
| 0.95% | 100% |
| 0.5% | 100% |
| 0.3% | 98% |

**`train-input.npz`:** all 8 examples become rain at 0.95% edit energy.
