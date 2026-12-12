"""Build the Kaggle notebook from n1codec.py and the cells below.

    python build_notebook.py            # writes neuralink-n1-compression.ipynb
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
CODEC = (HERE / "n1codec.py").read_text()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md(r"""# Neuralink N1: why 200× lossless compression is out of reach, and what to send instead

The N1 implant records **1,024 electrodes at 19.5 kHz with 10-bit resolution, about 200 Mbps**, but its radio carries
only **about 1 Mbps**. Neuralink's public
[compression challenge](https://content.neuralink.com/compression-challenge/README.html) asked for **>200× lossless
compression**, running in real time (< 1 ms) at very low power (< 10 mW including the radio).

This notebook works through the problem from first principles on the challenge's real recordings: **743 five-second clips
(about 1 hour) from an N1 implant in a monkey's motor cortex**.

| | Result |
|---|---|
| 🔍 **Hidden structure** | The WAV files hold 10-bit ADC codes stretched by ×64.06 into int16. I recovered the exact mapping, and undoing it more than doubles what an off-the-shelf codec achieves (FLAC: **1.49× → 3.34×**). |
| 🗜️ **N1C codec** | An integer LPC predictor with a context-adaptive range coder, about 250 lines with Numba. It reaches **3.48× lossless on all 743 files**, every file **byte-identical after decoding**. That beats zip (2.29×), xz (2.75×), bz2 (3.11×) and FLAC (3.34×). |
| 📉 **The ceiling** | N1C is within 0.2% of the zero-order entropy of its prediction residuals, and 99% of clips sit on a Gaussian noise-floor curve. Electrode noise (median residual σ ≈ 5.8 ADC codes) costs ~4.6 bits/sample that no lossless coder can remove. Against the true 10-bit stream that is only **2.2×**: 92 Mbps for 1,024 electrodes, about 90× over the radio budget. |
| 🎚️ **Bounded error** | Allowing every sample to be off by up to ±δ ADC codes buys **8.3× at δ = 3**, but spike-detection agreement already drops to F1 0.91. Still far from 200×. |
| ⚡ **What to send instead** | Detect spikes on the implant and send *events*. That takes **~36 bit/s per electrode, about 0.04 Mbps for all 1,024**, roughly **5,000× below raw** and well inside the radio budget. |

> The numbers in this summary come from the cells below, which recompute them on every run."""),

md("""## 0 · Setup
CPU only, no internet needed. Attach the dataset **Neuralink Compression Challenge** (`kepler296b/neuralink-compression-challenge`)."""),

code(r"""import glob, io, os, time, zlib, bz2, lzma
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile

FILES = sorted(glob.glob('/kaggle/input/**/*.wav', recursive=True))
if not FILES:  # outside Kaggle: point N1_DATA at the unzipped challenge data
    FILES = sorted(glob.glob(os.path.join(os.environ.get('N1_DATA', 'data'), '**', '*.wav'), recursive=True))
assert FILES, 'Add the "Neuralink Compression Challenge" dataset to this notebook.'

THREADS = os.cpu_count() or 2
def pmap(fn, items):
    with ThreadPoolExecutor(THREADS) as ex:
        return list(ex.map(fn, items))

# Chart style: thin marks, hairline solid grid, text in neutral inks, a fixed categorical order.
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
BLUE_LIGHT, BLUE_DARK, GRAY = '#b6d5f8', '#1757ac', '#bdbdbd'
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 160, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'font.size': 10.5, 'axes.titlesize': 12.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.titlecolor': TEXT, 'axes.titlepad': 10, 'axes.labelcolor': TEXT2, 'axes.edgecolor': GRID,
    'xtick.color': TEXT2, 'ytick.color': TEXT2, 'xtick.major.size': 0, 'ytick.major.size': 0,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'grid.linestyle': '-',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'lines.linewidth': 2, 'lines.solid_capstyle': 'round', 'legend.frameon': False, 'legend.labelcolor': TEXT,
})

def ref_line(ax, *, x=None, y=None, label=None, ha='left', va='bottom', pos=None):
    # dashed reference line in the secondary ink, ending in its name and number
    kw = dict(color=TEXT2, lw=1.5, ls=(0, (6, 4)), zorder=1.5)
    if x is not None:
        ax.axvline(x, **kw)
        if label: ax.text(x, pos if pos is not None else 0.98, ' ' + label, transform=ax.get_xaxis_transform(), color=TEXT2, ha=ha, va='top', fontsize=9.5)
    else:
        ax.axhline(y, **kw)
        if label: ax.text(pos if pos is not None else 0.99, y, label, transform=ax.get_yaxis_transform(), color=TEXT2, ha='right', va=va, fontsize=9.5)

print(f'{len(FILES)} WAV files found · {THREADS} CPU threads')"""),

md("""## 1 · The bandwidth problem in numbers"""),

code(r"""N_ELECTRODES, FS, ADC_BITS = 1024, 19_531, 10
RAW_MBPS = N_ELECTRODES * FS * ADC_BITS / 1e6
RADIO_MBPS = 1.0   # order of magnitude stated in the challenge brief
print(f'Raw data rate : {N_ELECTRODES} electrodes × {FS:,} Hz × {ADC_BITS} bit = {RAW_MBPS:.0f} Mbps')
print(f'Radio budget  : ~{RADIO_MBPS:.0f} Mbps  →  needs ≥ {RAW_MBPS / RADIO_MBPS:.0f}× reduction')
print(f'Per electrode : {FS * ADC_BITS / 1e3:.1f} kbps raw; the budget leaves {RADIO_MBPS * 1e6 / N_ELECTRODES:.0f} bit/s,'
      f' i.e. {RADIO_MBPS * 1e6 / N_ELECTRODES / FS:.3f} bits per sample')"""),

md("""Under 0.05 bits per sample is the real target. Keep that number in mind: the rest of the notebook asks whether
any lossless scheme could get there (no), and what kind of scheme can (event-based telemetry).

## 2 · Loading the recordings and finding the hidden 10-bit grid"""),

code(r"""loaded = pmap(wavfile.read, FILES)
assert {sr for sr, _ in loaded} == {FS}
X = [x for _, x in loaded]
RAW_BYTES = np.array([os.path.getsize(f) for f in FILES])
N = np.array([len(x) for x in X])
print(f'{len(X)} clips · {X[0].dtype} mono · {N.mean() / FS:.2f} s each · {N.sum() / FS / 60:.1f} min total · '
      f'{RAW_BYTES.sum() / 1e6:.1f} MB of WAV')

values = np.unique(np.concatenate([np.unique(x) for x in X]))
gaps, gap_counts = np.unique(np.diff(values.astype(int)), return_counts=True)
print(f'Distinct int16 values used: {len(values):,} of 65,536')
print('Gaps between neighbouring values:', dict(zip(gaps.tolist(), gap_counts.tolist())))"""),

md(r"""Only **1,023 distinct values** appear, spaced about 64 apart: the 16-bit files hold **10-bit ADC codes** scaled by
65535/1023 ≈ 64.06. Because the scale is not a power of two, codecs that look for unused low bits (FLAC's
"wasted bits") miss it entirely. Trying candidate mappings finds an exact one:

$$x_{\text{int16}} = \operatorname{trunc}\!\left((k - 511.5)\cdot\tfrac{65535}{1023} - 0.5\right),\qquad k \in \{0,\dots,1023\}$$

It is a bijection on the observed data, so converting to codes $k$ is lossless and removes 6 redundant bits per sample before any modelling."""),

code(r"""CODE_TO_INT16 = np.trunc((np.arange(1024) - 511.5) * 65535 / 1023 - 0.5).astype(np.int16)
print('All observed values lie on the grid:', bool(np.isin(values, CODE_TO_INT16).all()))
CODES = [np.searchsorted(CODE_TO_INT16, x).astype(np.int64) for x in X]
assert all(np.array_equal(CODE_TO_INT16[k], x) for k, x in zip(CODES, X))
print('int16 → code → int16 round trip is exact on all', f'{N.sum():,}', 'samples')

# The same off-the-shelf codec before and after undoing the scale
try:
    import soundfile as sf
    def flac_size(a):
        buf = io.BytesIO(); sf.write(buf, a, FS, format='FLAC', subtype='PCM_16'); return buf.getbuffer().nbytes
    FLAC_RAW = sum(flac_size(x) for x in X)
    FLAC_CODES = sum(flac_size((k - 512).astype(np.int16)) for k in CODES)
    print(f'FLAC on the WAV samples : {RAW_BYTES.sum() / FLAC_RAW:.2f}×')
    print(f'FLAC on the 10-bit codes: {RAW_BYTES.sum() / FLAC_CODES:.2f}×')
except Exception as err:  # soundfile/libsndfile without FLAC support
    FLAC_RAW = FLAC_CODES = None
    print('FLAC comparison skipped:', err)"""),

md("""## 3 · What is in the signal?

Each clip is one electrode. Below: a raw trace, the same trace band-passed to the spike band (300–3,000 Hz) with
a detection threshold, the average power spectrum across clips, and the spike waveforms the detector picks up.

The spike detector is deliberately **implant-friendly**: a causal 4th-order Butterworth band-pass (two biquads), a
noise estimate from the median absolute deviation, a −4.5σ threshold and a 1 ms dead time. That is a few
multiply-adds and one comparison per sample."""),

code(r"""SOS = signal.butter(4, [300, 3000], btype='bandpass', fs=FS, output='sos')
WARMUP = int(0.01 * FS)   # ignore the filter's first 10 ms (an implant filter runs continuously)

def detect_spikes(k, thr_sd=4.5, dead=20):
    y = signal.sosfilt(SOS, k.astype(np.float64) - 512.0)
    y[:WARMUP] = 0.0
    sigma = np.median(np.abs(y[WARMUP:])) / 0.6745
    if sigma == 0:
        return np.zeros(0, np.int64), y, 0.0
    below = y < -thr_sd * sigma
    cross = np.flatnonzero(below[1:] & ~below[:-1]) + 1
    keep, last = [], -dead
    for i in cross:
        if i - last >= dead:
            keep.append(i); last = i
    return np.array(keep, np.int64), y, sigma

DET = pmap(detect_spikes, CODES)
SPIKES = [d[0] for d in DET]
SIGMA = np.array([d[2] for d in DET])
RATE = np.array([len(s) for s in SPIKES]) / (N / FS)
print(f'Spike-band noise σ: median {np.median(SIGMA):.1f} codes · '
      f'{(SIGMA == 0).sum()} silent clips')
print(f'Threshold-crossing rate per clip: median {np.median(RATE):.1f} Hz · mean {RATE.mean():.1f} Hz · '
      f'90th pct {np.percentile(RATE, 90):.1f} Hz · {(RATE >= 5).mean():.0%} of clips ≥ 5 Hz')"""),

code(r"""# Example clip: a clearly active electrode with large spikes
def spike_snr(i):
    s, y, sig = SPIKES[i], DET[i][1], SIGMA[i]
    return np.median(-y[s]) / sig if len(s) else 0
cand = [i for i in range(len(X)) if 15 <= RATE[i] <= 80]
EX = max(cand, key=spike_snr)
k, (s, y, sig) = CODES[EX], DET[EX]
t0 = s[len(s) // 2] - int(0.12 * FS); t1 = t0 + int(0.30 * FS)
t = (np.arange(t0, t1) - t0) / FS * 1e3

fig, axes = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True, gridspec_kw={'hspace': 0.35})
axes[0].plot(t, k[t0:t1], color=BLUE, lw=0.9)
axes[0].set_title(f'Raw electrode signal · clip {EX}', fontsize=11.5); axes[0].set_ylabel('ADC code')
axes[1].plot(t, y[t0:t1], color=BLUE, lw=0.9)
ref_line(axes[1], y=-4.5 * sig, label=f'threshold −4.5σ = {-4.5 * sig:.0f}', va='top')
sel = s[(s >= t0) & (s < t1)]
axes[1].scatter((sel - t0) / FS * 1e3, y[sel], s=42, color=ORANGE, edgecolor='white', linewidth=2, zorder=3, label='detected spike')
axes[1].set_title('Spike band (300–3,000 Hz, causal filter)', fontsize=11.5); axes[1].set_ylabel('ADC code'); axes[1].set_xlabel('time (ms)')
axes[1].legend(loc='upper right')
plt.show()"""),

code(r"""rng = np.random.default_rng(0)
psd_idx = rng.choice(len(X), 150, replace=False)
f, P = signal.welch(np.stack([CODES[i][:98_000] - CODES[i][:98_000].mean() for i in psd_idx]), fs=FS, nperseg=4096, axis=-1)
med, lo, hi = np.median(P, 0), np.percentile(P, 25, 0), np.percentile(P, 75, 0)

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={'width_ratios': [1.35, 1], 'wspace': 0.25})
m = f >= 1
ax.fill_between(f[m], lo[m], hi[m], color=BLUE, alpha=0.12, lw=0, label='25th–75th percentile')
ax.plot(f[m], med[m], color=BLUE, lw=2, label='median of 150 clips')
ax.set_xscale('log'); ax.set_yscale('log')
ax.axvspan(300, 3000, color=GRAY, alpha=0.15, lw=0)
ax.text(950, ax.get_ylim()[1], 'spike band', ha='center', va='top', color=TEXT2, fontsize=9.5)
ax.set_title('Power spectrum: broadband, falling smoothly to 10 kHz')
ax.set_xlabel('frequency (Hz)'); ax.set_ylabel('power (code² / Hz)'); ax.legend(loc='lower left')

snips = np.stack([y[i - 10:i + 30] for i in s if 10 <= i < len(y) - 30])
tt = (np.arange(-10, 30)) / FS * 1e3
for w in snips[:300]:
    ax2.plot(tt, w, color=BLUE_LIGHT, lw=0.6, alpha=0.6)
ax2.plot(tt, snips.mean(0), color=BLUE_DARK, lw=2.4, label=f'mean of {len(snips)} spikes')
ax2.set_title(f'Spike waveforms · clip {EX}'); ax2.set_xlabel('time from threshold crossing (ms)'); ax2.set_ylabel('ADC code')
ax2.legend(loc='lower right')
plt.show()"""),

md("""Power falls off smoothly across the whole band, from local field potentials below ~300 Hz up to the 10 kHz Nyquist
limit. There is no quiet band a codec could simply drop. Spikes are brief, sparse events. Between them, the samples in
the spike band are mostly electrode and amplifier **noise**, which matters for compression: **most of the bits in a raw
recording describe noise.**

## 4 · N1C: a lossless codec built for this signal

The design follows the constraints of an implant: **integer-only, causal, one sample at a time, a few hundred bytes of state**.

1. **Remap** int16 → 10-bit ADC code (section 2).
2. **Predict** each sample with a 16-tap integer LPC filter (Q12 coefficients fitted per clip and stored in the header).
3. **Code the residual** with an adaptive binary range coder (LZMA-style carry handling). Each residual is split into a
   magnitude class (bit length), mantissa bits and a sign. The class is coded with a bit tree whose **context is the
   recent residual energy**, so the coder adapts within a millisecond when a spike arrives. Probabilities use
   count-based (KT-like) adaptation that starts fast and settles down.
4. **Optional bounded-error mode** (section 6): closed-loop quantisation of the residual guarantees |error| ≤ δ codes on every sample.

The whole codec is the cell below, written to `n1codec.py` so it can be imported and reused."""),

code("%%writefile n1codec.py\n" + CODEC),

code(r"""import importlib, n1codec as C
importlib.reload(C)
_ = C.decompress(C.compress(X[0], FS))   # JIT-compile once

def roundtrip(i):
    t0 = time.perf_counter(); blob = C.compress(X[i], FS)
    t1 = time.perf_counter(); sr, y = C.decompress(blob)
    t2 = time.perf_counter()
    buf = io.BytesIO(); wavfile.write(buf, sr, y)           # rebuild the complete .wav file
    with open(FILES[i], 'rb') as fh:
        exact = buf.getvalue() == fh.read()
    return len(blob), exact, t1 - t0, t2 - t1

t_start = time.time()
out = pmap(roundtrip, range(len(X)))
N1C_BYTES = np.array([o[0] for o in out]); EXACT = np.array([o[1] for o in out])
ENC_S, DEC_S = sum(o[2] for o in out), sum(o[3] for o in out)
N1C_RATIO = RAW_BYTES.sum() / N1C_BYTES.sum()
N1C_BPS = N1C_BYTES.sum() * 8 / N.sum()   # bits per sample, headers included
print(f'Lossless round trip, byte-identical .wav files: {EXACT.sum()} / {len(EXACT)}')
assert EXACT.all()
print(f'N1C compression ratio (WAV bytes / compressed bytes): {N1C_RATIO:.3f}×')
print(f'                   = {N1C_BPS:.3f} bits/sample  →  {ADC_BITS / N1C_BPS:.2f}× vs the true 10-bit stream')
print(f'Wall time for all clips (compress + decompress + verify, {THREADS} threads): {time.time() - t_start:.0f} s')

# Single-threaded speed of the coding loop (the LPC fit is a one-off per clip, so it is excluded)
sel = list(range(0, len(X), 25))
fits = [C.fit_lpc(CODES[i], 16) for i in sel]
t0 = time.perf_counter(); blobs = [C.encode_codes(CODES[i], c, 16, 1023, 0) for i, c in zip(sel, fits)]
t1 = time.perf_counter(); _ = [C.decode_codes(b, len(CODES[i]), c, 16, 1023, 0) for b, i, c in zip(blobs, sel, fits)]
t2 = time.perf_counter()
n_sel = sum(len(CODES[i]) for i in sel)
print(f'One CPU core: encode {n_sel / (t1 - t0) / 1e6:.1f} M samples/s, decode {n_sel / (t2 - t1) / 1e6:.1f} M samples/s '
      f'→ keeps up with ~{n_sel / (t1 - t0) / FS:.0f} electrodes in real time (Python + Numba, unoptimised)')"""),

code(r"""def sizes(fn):
    def one(path):
        with open(path, 'rb') as fh:
            return len(fn(fh.read()))
    return sum(pmap(one, FILES))

BASE = {'zip (zlib -9)': sizes(lambda b: zlib.compress(b, 9)),
        'xz (lzma -9)': sizes(lambda b: lzma.compress(b, preset=9)),
        'bz2 -9': sizes(lambda b: bz2.compress(b, 9))}
if FLAC_RAW:
    BASE['FLAC on WAV samples'] = FLAC_RAW
    BASE['FLAC on 10-bit codes'] = FLAC_CODES
BASE['N1C (this notebook)'] = N1C_BYTES.sum()
ratios = pd.Series({k: RAW_BYTES.sum() / v for k, v in BASE.items()}).sort_values()

fig, ax = plt.subplots(figsize=(10, 3.9))
cols = [BLUE if 'N1C' in k else GRAY for k in ratios.index]
ax.barh(ratios.index, ratios.values, height=0.56, color=cols, zorder=2)
for yv, v in enumerate(ratios.values):
    ax.text(v + 0.04, yv, f'{v:.2f}×', va='center', color=TEXT, fontsize=10)
ax.set_xlim(0, ratios.max() * 1.18); ax.grid(axis='y', visible=False)
ax.set_title('Lossless compression ratio on all 743 clips (higher is better)')
ax.set_xlabel('compression ratio (original WAV bytes ÷ compressed bytes)')
plt.show()"""),

md("""## 5 · Is ~3.5× the ceiling? The noise floor says yes

A lossless coder cannot spend fewer bits than the information it has to preserve. The table compares the
zero-order entropy (the ideal static coder) of three representations, then the bits N1C actually spends."""),

code(r"""def H0(a):
    _, c = np.unique(a, return_counts=True); p = c / c.sum()
    return float(-(p * np.log2(p)).sum())

COEF = [C.fit_lpc(k, 16) for k in CODES]
RES = pmap(lambda i: C.lpc_residuals(CODES[i], COEF[i], 16), range(len(X)))
w = N / N.sum()
rows = {'raw 10-bit codes': [H0(k) for k in CODES],
        'first difference': [H0(np.diff(k)) for k in CODES],
        'LPC-16 residual': [H0(r) for r in RES]}
ent = pd.DataFrame({name: {'bits / sample': np.dot(w, v)} for name, v in rows.items()}).T
ent.loc['N1C, actual bits spent'] = N1C_BPS
ent['ratio vs WAV (16-bit)'] = 16 / ent['bits / sample']
ent['ratio vs true 10-bit stream'] = 10 / ent['bits / sample']
display(ent.round(3))"""),

md(r"""N1C lands within 0.2% of the static entropy of its own residuals. Its adaptive contexts recover the cost of learning
the model on the fly, but there is little extra structure left to exploit. **What remains is noise.**

For white noise with standard deviation σ (in ADC codes), the entropy of the quantised samples is close to

$$H \approx \log_2\!\left(\sigma\sqrt{2\pi e}\right)\ \text{bits/sample}.$$

The prediction residual cannot be smaller than the unpredictable noise, so this formula gives the floor. The scatter
below plots every clip's measured N1C ratio against its residual σ, with the formula as a dashed curve: the
clips follow it closely. At the dataset's typical σ of ~5.8 codes the floor is about 4.6 bits/sample. **Reaching 200×
of the 10-bit stream would need σ ≈ 0.25 codes, a quarter of one ADC step.** That is quieter than the converter's own
quantisation, so no lossless scheme can get there."""),

code(r"""RES_SD = np.array([r.std() for r in RES])
clip_ratio = RAW_BYTES / N1C_BYTES
ok = RES_SD > 0.5
sd_grid = np.geomspace(1, RES_SD.max() * 1.1, 200)
theory = 16 / np.log2(sd_grid * np.sqrt(2 * np.pi * np.e))

fig, ax = plt.subplots(figsize=(10, 4.6))
ax.scatter(RES_SD[ok], clip_ratio[ok], s=26, color=BLUE, alpha=0.55, edgecolor='white', linewidth=0.8, zorder=3, label='one clip')
ax.plot(sd_grid, theory, color=TEXT2, lw=1.5, ls=(0, (6, 4)), zorder=2, label='Gaussian-noise floor, 16 / log₂(σ√(2πe))')
ax.set_xscale('log')
ax.set_title('Noise sets the lossless ratio: clips sit on the Gaussian noise-floor curve')
ax.set_xlabel('prediction-residual σ (ADC codes, log scale)'); ax.set_ylabel('N1C lossless ratio')
ax.annotate(f'median clip: σ = {np.median(RES_SD[ok]):.1f}, {np.median(clip_ratio[ok]):.2f}×',
            xy=(np.median(RES_SD[ok]), np.median(clip_ratio[ok])), xytext=(18, 40), textcoords='offset points',
            color=TEXT, fontsize=9.5, arrowprops=dict(arrowstyle='-', color=TEXT2, lw=1))
ax.legend(loc='upper right')
plt.show()
if (~ok).any():
    print(f'{(~ok).sum()} near-silent clips (σ ≤ 0.5) are off the chart; they compress to {clip_ratio[~ok].min():.0f}–{clip_ratio[~ok].max():.0f}×.')
from scipy.stats import kurtosis
predicted = 16 / np.log2(np.maximum(RES_SD, 0.5) * np.sqrt(2 * np.pi * np.e))
on_curve = np.abs(clip_ratio / predicted - 1) < 0.05
KURT = np.array([kurtosis(r) for r in RES])
print(f'{on_curve.mean():.1%} of clips are within ±5% of the noise-floor prediction '
      f'(median residual excess kurtosis {np.median(KURT[on_curve]):.2f}: almost exactly Gaussian).')
print(f'The {(~on_curve).sum()} clips above the curve have extreme outliers (median excess kurtosis {np.median(KURT[~on_curve]):.0f}): '
      'a few large artifacts inflate σ while most of their samples are quiet.')
print(f'Bits needed for 200× of the 10-bit stream: {10 / 200:.3f} bits/sample → σ ≈ {2 ** (10 / 200) / np.sqrt(2 * np.pi * np.e):.2f} codes')"""),

md("""## 6 · Relaxing "lossless": a guaranteed error bound

If every sample may be off by up to **δ ADC codes**, the predictor's residual can be quantised in steps of 2δ+1
inside the prediction loop (the near-lossless approach of JPEG-LS). The guarantee is hard: the maximum error is checked
below. The question for a BCI is whether the **spikes survive**. I re-run the detector on the reconstructed
signal and score it against detections on the original (F1, ±0.5 ms tolerance), on 200 random clips."""),

code(r"""SUB = np.sort(np.random.default_rng(1).choice(len(X), 200, replace=False))
DELTAS = [0, 1, 2, 3, 4, 6, 8, 12]

def matches(a, b, tol=10):
    j = tp = 0
    for t in a:
        while j < len(b) and b[j] < t - tol: j += 1
        if j < len(b) and b[j] <= t + tol: tp += 1; j += 1
    return tp

def near_lossless(args):
    i, d = args
    blob = C.compress(X[i], FS, delta=d)
    _, y = C.decompress(blob)
    k2 = np.searchsorted(CODE_TO_INT16, y)
    s2 = detect_spikes(k2)[0]
    err = k2 - CODES[i]
    return d, len(blob), np.abs(err).max(), (err ** 2).sum(), matches(SPIKES[i], s2), len(SPIKES[i]), len(s2)

rows = pd.DataFrame(pmap(near_lossless, [(i, d) for d in DELTAS for i in SUB]),
                    columns=['delta', 'bytes', 'max_err', 'sq_err', 'tp', 'n_ref', 'n_new'])
g = rows.groupby('delta').sum(numeric_only=True)
nl = pd.DataFrame({'ratio vs WAV': RAW_BYTES[SUB].sum() / g['bytes'],
                   'max |error| (codes)': rows.groupby('delta')['max_err'].max(),
                   'RMS error (codes)': np.sqrt(g['sq_err'] / N[SUB].sum()),
                   'spike F1': 2 * g['tp'] / (g['n_ref'] + g['n_new'])})
assert (nl['max |error| (codes)'] <= nl.index).all()
display(nl.round(3))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={'wspace': 0.25})
a1.plot(nl.index, nl['ratio vs WAV'], color=BLUE, marker='o', ms=6, mec='white', mew=2)
a1.set_title('Compression ratio'); a1.set_xlabel('max error δ (ADC codes)'); a1.set_ylabel('ratio vs WAV')
a1.text(nl.index[-1], nl['ratio vs WAV'].iloc[-1], f"  {nl['ratio vs WAV'].iloc[-1]:.0f}×", va='center', color=TEXT)
a2.plot(nl.index, nl['spike F1'], color=BLUE, marker='o', ms=6, mec='white', mew=2)
a2.set_title('Spike detections preserved (F1)'); a2.set_xlabel('max error δ (ADC codes)'); a2.set_ylim(0, 1.05)
a2.text(nl.index[-1], nl['spike F1'].iloc[-1], f"  {nl['spike F1'].iloc[-1]:.2f}", va='center', color=TEXT)
for a in (a1, a2): a.set_xlim(-0.5, DELTAS[-1] + 2)
plt.show()"""),

md("""Bounded error trades fidelity for rate smoothly, but even an error about twice the noise σ (δ = 12) only
reaches ~25×, and spike detection has collapsed long before that. **Compressing samples harder is the wrong approach. The implant should
send different information.**

## 7 · What to send instead: events, not samples

A motor BCI decoder does not need the waveform. It consumes **spike counts or spike-band power in ~10–20 ms bins**.
Detecting spikes on the implant (section 3) shrinks the data to a sparse event stream. Its information content can be
measured directly as the entropy of the event stream:

* **Spike events at 1 ms resolution**: one symbol per electrode per millisecond (count in that ms).
* **Spike counts in 20 ms bins**: the typical input to a real-time cursor decoder.
* **Spike-band power, 20 ms bins, 8-bit**: an analog feature that needs no threshold, sent uncompressed.

The table lists bits per second per electrode, scaled to all 1,024 electrodes, next to the measured codec rates."""),

code(r"""def binned(s, n, bins_per_s):
    return np.bincount(s * bins_per_s // FS, minlength=int(np.ceil(n * bins_per_s / FS)))

ev1 = np.concatenate([binned(s, n, 1000) for s, n in zip(SPIKES, N)])
ev20 = np.concatenate([binned(s, n, 50) for s, n in zip(SPIKES, N)])
nl_bps = lambda d: 8 * g.loc[d, 'bytes'] / N[SUB].sum() * FS

ladder = pd.Series({
    'Raw 10-bit samples': FS * ADC_BITS,
    'N1C lossless (measured)': N1C_BPS * FS,
    'N1C bounded error, δ = 3 (measured)': nl_bps(3),
    'Spike-band power, 20 ms, 8-bit': 50 * 8,
    'Spike events, 1 ms resolution (entropy)': H0(ev1) * 1000,
    'Spike counts, 20 ms bins (entropy)': H0(ev20) * 50,
})
tel = pd.DataFrame({'bit/s per electrode': ladder,
                    'Mbps for 1,024 electrodes': ladder * N_ELECTRODES / 1e6})
tel['reduction vs raw'] = tel['bit/s per electrode'].iloc[0] / tel['bit/s per electrode']
tel['fits ~1 Mbps radio'] = np.where(tel['Mbps for 1,024 electrodes'] <= RADIO_MBPS, '✅ yes', '❌ no')
display(tel.style.format({'bit/s per electrode': '{:,.0f}', 'Mbps for 1,024 electrodes': '{:.3f}', 'reduction vs raw': '{:,.0f}×'}))

fig, ax = plt.subplots(figsize=(10.5, 4.2))
mb = tel['Mbps for 1,024 electrodes'][::-1]
ax.barh(mb.index, mb.values, height=0.56, color=[BLUE if v <= RADIO_MBPS else GRAY for v in mb.values], zorder=2)
ax.set_xscale('log'); ax.grid(axis='y', visible=False)
for yv, v in enumerate(mb.values):
    ax.text(v * 1.15, yv, f'{v:.3g} Mbps', va='center', color=TEXT, fontsize=10)
ref_line(ax, x=RADIO_MBPS, label='radio budget ≈ 1 Mbps', pos=1.06)
ax.set_xlim(mb.min() / 3, mb.max() * 6)
ax.set_title('Data rate for all 1,024 electrodes (log scale): only event-based telemetry fits the radio', pad=22)
ax.set_xlabel('Mbps')
plt.show()"""),

md("""## 8 · Could it run on the implant?

| | N1C lossless | Spike detector |
|---|---|---|
| Work per sample | 16 multiply-adds (LPC) + ~6–8 binary range-coder steps | 10 multiply-adds (2 biquads) + 1 compare |
| State per electrode | 16 samples + ~800 adaptive probabilities | 4 filter states + running noise estimate |
| Latency | 1 sample + byte flushing | 1 sample |
| Output for 1,024 electrodes | ~90 Mbps (exceeds the budget) | ~0.04 Mbps |

Both are cheap enough to build into silicon. Only the detector's output **fits the radio**, so the bandwidth budget
favours **on-implant feature extraction**. Lossless codecs still have a role offline: research recordings, calibration
sessions and post-hoc spike sorting, where a 2.2–3.5× cut in storage matters.

## 9 · Limitations and next steps

* **No ground-truth spikes.** Spike F1 measures agreement with detections on the original signal, not with true neurons.
  Threshold crossings are also only a proxy for single units.
* **Short, independent clips.** Each 5 s clip starts with an untrained model. A continuous stream would amortise learning
  and could share models across electrodes, cutting both state and the warm-up cost.
* **One electrode per file.** The challenge data do not say which clips are neighbours, so **cross-channel prediction**
  (exploiting spatially correlated LFP) is untested. That is the most promising lossless gain, but noise still caps it.
* **Next:** learned predictors (a tiny causal CNN or RNN quantised to int8), adaptive thresholds tracked on-chip, spike
  sorting with template matching on the implant, and measuring a cursor decoder's accuracy against telemetry rate.

---
*Data: Neuralink Compression Challenge recordings, mirrored on Kaggle as `kepler296b/neuralink-compression-challenge`.
Code: everything above is self-contained; `n1codec.py` is written out by the notebook.*"""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
out = HERE / "neuralink-n1-compression.ipynb"
nbf.write(nb, out)
print("wrote", out)
