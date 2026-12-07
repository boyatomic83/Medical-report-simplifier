"""Build the self-contained Kaggle notebook from the source files.

Run after editing simplifier/*.py:  python scripts/build_notebook.py
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
EMBED = ["simplifier/__init__.py", "simplifier/core.py", "simplifier/app.py", "scripts/make_samples.py"]

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# 🩺 Medical Report Simplifier: MedGemma 4B on Kaggle

Upload an **X-ray report** or a **blood test PDF** (or a photo of a report) and get a plain-language explanation
in **English and Hindi** or another Indian language (Marathi, Bengali, Tamil, Telugu, Gujarati, Kannada, Malayalam,
Punjabi, Odia, Urdu).

### Before you run
1. **Settings → Accelerator → GPU T4 x2** (or P100) and **Settings → Internet → On**.
2. Get access to MedGemma, using **one** of these:
   * **Kaggle Models:** open the [MedGemma model page](https://www.kaggle.com/models/google/medgemma) and accept the licence, *or*
   * **Hugging Face:** accept the licence at [google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it),
     then add your token under **Add-ons → Secrets** with the name `HF_TOKEN`.
3. **Run All**. The last cell prints a public `gradio.live` link you can open on your phone for a 30-second demo.

> ⚠️ For education only. This is not medical advice."""),
    code("""%%capture
!pip install -q -U "transformers>=4.50.0" accelerate kagglehub pymupdf "gradio>=4.40" reportlab"""),
    md("## 1. Write the app code\nThese cells are generated from the GitHub repo by `scripts/build_notebook.py`."),
    code("import os\nos.makedirs('simplifier', exist_ok=True)\nos.makedirs('scripts', exist_ok=True)"),
]
for rel in EMBED:
    cells.append(code(f"%%writefile {rel}\n" + (ROOT / rel).read_text()))

cells += [
    md("## 2. Create the fictional sample reports"),
    code("!python scripts/make_samples.py"),
    md("## 3. Load MedGemma 4B\nTakes about 2 to 4 minutes the first time. Set `LOAD_IN_4BIT = True` if you run out of GPU memory."),
    code("""import torch
from simplifier import MedGemma

LOAD_IN_4BIT = False
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
model = MedGemma(load_in_4bit=LOAD_IN_4BIT)
print("MedGemma loaded ✅")"""),
    md("## 4. Quick test on the sample blood report"),
    code("""from IPython.display import Markdown, display
from simplifier import extract_report, simplify

report = extract_report("samples/sample_blood_test.pdf")
english, hindi = simplify(model, report, language="Hindi")
display(Markdown(english))
display(Markdown("---\\n# हिन्दी\\n" + hindi))"""),
    md("## 5. Launch the web app\nOpen the `https://….gradio.live` link printed below. Stop the cell to shut the app down."),
    code("""from simplifier.app import build_app, launch

demo = build_app(model)
launch(demo, share=True, debug=True)"""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata.update({
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
})
out = ROOT / "notebooks" / "medical-report-simplifier-kaggle.ipynb"
nbf.write(nb, out)
print("wrote", out.relative_to(ROOT))
