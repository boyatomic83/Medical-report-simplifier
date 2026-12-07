# 🩺 Medical Report Simplifier

Upload an **X-ray report** or a **blood test PDF** (or a photo of a report) and get a **plain-language
explanation** in English **and Hindi or another Indian language**, powered by
[MedGemma 4B](https://huggingface.co/google/medgemma-4b-it), Google's open medical model.

**Why it's useful:** lab and radiology reports are written for doctors. This app tells a patient what the
test is, which values are normal or off, what that means in everyday words, and what to ask their doctor,
in the language they're most comfortable with. A demo takes 30 seconds.

## Features
- 📄 **Blood test PDFs**: text is extracted directly. **Scanned PDFs** are rendered to images and read by MedGemma's vision.
- 🩻 **X-ray / CT / MRI reports**: findings and impressions explained in plain words.
- 📷 **Photos of reports** (JPG/PNG), plus a box to paste report text.
- 🫁 **X-ray images themselves** (e.g. a chest X-ray showing pneumonia): MedGemma describes what it sees in plain
  words, what it *could* mean, symptoms to watch for and next steps, with a stronger "see a doctor" warning.
  The app auto-detects whether a photo is a written report or a medical image, or you can choose it yourself.
- 🌏 **12 language options**: English, Hindi, Marathi, Bengali, Tamil, Telugu, Gujarati, Kannada, Malayalam, Punjabi, Odia, Urdu.
- ✅⚠️🔴 Each result gets a status, plus practical tips and questions to ask your doctor.
- Fictional sample reports in [`samples/`](samples) for instant demos.

## Run on Kaggle (free GPU, recommended)
1. Create a new Kaggle notebook and choose **File → Import Notebook**, then upload
   [`notebooks/medical-report-simplifier-kaggle.ipynb`](notebooks/medical-report-simplifier-kaggle.ipynb).
2. Turn on **Accelerator → GPU T4 x2** and **Internet → On**.
3. Get access to MedGemma, using one of these:
   - accept the licence on the [Kaggle MedGemma page](https://www.kaggle.com/models/google/medgemma), **or**
   - accept it on [Hugging Face](https://huggingface.co/google/medgemma-4b-it) and add a Kaggle secret named `HF_TOKEN`.
4. **Run All**. The last cell prints a public `gradio.live` link to share or open on your phone.

The notebook is self-contained: all the code is embedded, so the repo can stay private.

Alternatively, push it with the Kaggle CLI: set your username in `kernel-metadata.json`, then run
`kaggle kernels push -p .`.

## Run locally (GPU with ~10 GB VRAM, or `--4bit` for ~5 GB)
```bash
pip install -r requirements.txt
huggingface-cli login            # after accepting the MedGemma licence
python -m simplifier.app --share # add --4bit on smaller GPUs
```
To try the UI without a GPU, run `python -m simplifier.app --mock`.

## How it works
```
PDF / image / text ──► extract (PyMuPDF; scanned pages → images)
                    ──► MedGemma 4B: structured plain-English explanation
                    ──► MedGemma 4B: translation into the chosen Indian language
                    ──► Gradio UI (English tab + translation tab)
```
- `simplifier/core.py` holds extraction, prompts, model loading (Kaggle Models → Hugging Face fallback) and the pipeline.
- `simplifier/app.py` holds the Gradio interface.
- `scripts/build_notebook.py` regenerates the Kaggle notebook from the source files.
- `scripts/make_samples.py` generates the fictional sample PDFs.

## Limitations & safety
- This is **for education, not diagnosis**. Every output carries a disclaimer telling the user to consult a doctor.
- MedGemma can make mistakes, and translations into lower-resource languages may be less fluent than Hindi.
- Don't upload other people's reports without consent. Nothing is stored beyond the running session.
- Use of MedGemma is subject to the [Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms).
