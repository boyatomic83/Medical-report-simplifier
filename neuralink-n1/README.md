# Neuralink N1: compression and spike telemetry

Kaggle notebook: https://www.kaggle.com/code/atomicboyy/neuralink-n1-compression-and-spike-telemetry

Neuralink's public compression challenge points out that the N1 implant records about 200 Mbps (1,024 electrodes ×
19.5 kHz × 10 bit) but its radio sends only about 1 Mbps, and asks for more than 200× lossless compression. This project
works on that problem using the challenge's real recordings: 743 five-second clips, about one hour, from an N1 implant in a
monkey's motor cortex.

## Results (all 743 clips)

| Method | Ratio vs WAV |
|---|---|
| FLAC on the WAV samples | 1.49× |
| zip (zlib -9) | 2.29× |
| xz (lzma -9) | 2.75× |
| bz2 -9 | 3.11× |
| FLAC after remapping to 10-bit codes | 3.34× |
| **N1C (this project), lossless, byte-identical decode** | **3.48×** |

* The WAV files hold 10-bit ADC codes scaled by 65535/1023. The exact inverse is
  `int16 = trunc((code − 511.5) · 65535/1023 − 0.5)`.
* N1C is within 0.2% of the zero-order entropy of its LPC residuals. 99% of clips sit on the Gaussian noise-floor curve
  `16 / log2(σ√(2πe))`. Lossless compression is limited by electrode noise, to about 2.2× of the true 10-bit stream.
* Bounded-error mode (|error| ≤ δ codes) reaches 8.3× at δ = 3 (spike F1 0.91) and 25× at δ = 12 (F1 0.40).
* Sending spike events (1 ms resolution) costs about 36 bit/s per electrode, about 0.04 Mbps for 1,024 electrodes.
  That is roughly 5,000× below raw and fits the radio budget.

## Files

* `n1codec.py`: the codec (integer LPC and a context-adaptive binary range coder, in Numba). `compress(samples, fs, delta=0)` and `decompress(blob)`.
* `build_notebook.py`: generates `neuralink-n1-compression.ipynb`, which embeds `n1codec.py`.
* `kernel-metadata.json`: Kaggle settings: CPU, no internet, dataset `kepler296b/neuralink-compression-challenge`.

## Run

On Kaggle, open the notebook and choose **Run All**. To run it locally, unzip the dataset and then:

```bash
pip install numpy scipy pandas matplotlib numba soundfile nbformat jupyter
N1_DATA=/path/to/unzipped/data jupyter nbconvert --to notebook --execute neuralink-n1-compression.ipynb
```

To republish after editing `n1codec.py` or `build_notebook.py`: run `python build_notebook.py`, then `kaggle kernels push -p .`.
