# City of Subtitles (Japan) - SIGMOID_KAMI

**Flag: `SIGMOID_KAMI`**

| File | Content |
| --- | --- |
| `city_of_subtitles.py` | full pipeline: noise residuals, masking, PRNU fingerprints, PCE attribution, caption-cell analysis, figure |
| `attribution.csv` | every anonymous photo: attributed handle, orientation (0/180), best PCE, PCE against each of the six fingerprints |
| `caption_cells.csv` | darkness of every character cell of every anonymous caption line |
| `caption_grid.csv` | the 5 x 20 grid (weeks 8-12 x cell position): Toorisugari vs the rest of the week, z-score |
| `city_of_subtitles.png` | PCE map of the attribution and the letter grid |

Run: `python city_of_subtitles.py --data dataset`
Dependencies: numpy, pandas, scipy, PyWavelets, Pillow, joblib, matplotlib.

## 1. Who took which photo: camera fingerprints (PRNU)

Every sensor adds a fixed, pixel-level multiplicative pattern K to the image: `I_noisy ≈ I + I·K + noise`.
The pictures, colours and file sizes look the same for everyone, so the scene content is discarded and only the noise is kept.

### Noise residual W of each photo
- Each RGB channel is denoised with a wavelet Wiener filter (db4, 4 levels, local variance over 3/5/7/9 windows). The residual is the image minus its denoised version.
- Rows and columns are made zero-mean. The three channels are combined to grey, and the Fourier spectrum is flattened (Wiener filter in the DFT domain).

### What the account added is left out
- Black bars: pixels exactly 0.
- Caption glyphs: pixels exactly 255, next to a dark background.
- The box around the caption, with a 60 px margin.
- Saturated pixels.

### The shared phone model
Yakin bought the same model as Toorisugari. What two phones of one model share is **not** a fingerprint: a periodic pattern (columns alternating in sign, period 8). Before any comparison, the script removes:
- every component with period 8, i.e. the mean over each (y mod 8, x mod 8) class;
- row and column means;
- peaks in the spectrum (amplitude above 3× the local median).

### Fingerprint of a person
The maximum-likelihood estimate: `K = Σ W·I / Σ I²` over that person's photos.

### Orientation
Some phones were held upside down, including in the credited weeks. Every photo is tested at 0° and 180°. The orientation of the credited photos is re-estimated iteratively, each photo against the fingerprint of the person's other photos. Every follower turned out to have 4–10 rotated photos among the credited ones.

### Score
**PCE** (peak-to-correlation energy) of the cross-correlation between `W` and `I·K`, instead of plain correlation.

### Attribution in two passes
1. Fingerprints are built from the 18 credited photos per person, and each anonymous photo goes to the best of 6 people × 2 orientations.
2. The fingerprints are rebuilt with the confidently attributed anonymous photos (PCE > 40) added. Each photo is then scored against a fingerprint that leaves it out.

### Results
- **Check on the credited photos:** each one is re-identified against fingerprints that leave it out: **103/108** correct. The misses are mostly Amayadori's, whose camera leaves a very weak fingerprint.
- **Toorisugari:** 44 anonymous photos (8–10 per week). Their PCE against his fingerprint is typically 40–650, against under ~20 for any other person.

## 2. The secret is in the captions

The message is not in the pictures but in Toorisugari's captions.

1. **Cells.** Every caption line is a row of character cells counted from the left. The cell width comes from the line pitch: the line spacing is 1.35× the font size. The grid starts at the left edge of the caption block.
2. **Darkness.** The darkness of a cell is the amount of glyph ink in it, above the box background. A kanji has many more strokes than a kana, so it is heavier.
3. **One row per week.** For each week 8–12, the script takes the mean cell darkness at each position over Toorisugari's lines and compares it with the other photographers' lines of the same week, as a Welch z-score per position.
4. **The word.** The five rows are put under each other. The cells that are heavier than usual draw letters in a 3×5 grid, with one empty column between letters:

| cells | best matching 3×5 letter |
| --- | --- |
| 0–2 | **K** |
| 4–6 | **A** |
| 8–10 | **M** |
| 14–16 | **I** |

The gap columns (3, 7, 11) are lighter than usual in every week, which confirms the letter grid.

**K A M I** → `SIGMOID_KAMI` (紙 "paper" / 神 "god", fitting for an account that writes the subtitles itself).
