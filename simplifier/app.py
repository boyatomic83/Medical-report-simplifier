"""Gradio UI for the Medical Report Simplifier."""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from .core import LANGUAGES, MODE_AUTO, MODES, extract_report, simplify

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"

GRADIO_MAJOR = int(gr.__version__.split(".")[0])

CSS = """
.result-box {min-height: 200px}
footer {display: none !important}
"""


def build_app(model) -> gr.Blocks:
    def run(file, pasted_text, language, mode, progress=gr.Progress()):
        try:
            progress(0.1, desc="Reading report…")
            report = extract_report(file, pasted_text)
            if report.is_empty:
                raise gr.Error("Please upload a report or paste its text.")
            progress(0.3, desc="MedGemma is explaining the report…")
            english, translated = simplify(model, report, language, mode)
            progress(1.0)
            kind = "medical image (X-ray / scan)" if report.kind == "scan" else "written report"
            status = f"Read from: {report.source} · treated as: **{kind}**"
            return english, translated or "_No translation selected._", status
        except gr.Error:
            raise
        except Exception as exc:  # noqa: BLE001 - show any error in the UI
            raise gr.Error(str(exc)) from exc

    language_choices = [(f"{name} · {native}" if name != "English only" else name, name)
                        for name, native in LANGUAGES.items()]
    examples = [[str(p), "", "Hindi", MODE_AUTO] for p in sorted(SAMPLES_DIR.glob("*.pdf"))]

    style = {"css": CSS, "theme": gr.themes.Soft()}
    blocks_kwargs = style if GRADIO_MAJOR < 6 else {}
    with gr.Blocks(title="Medical Report Simplifier", **blocks_kwargs) as demo:
        gr.Markdown(
            "# 🩺 Medical Report Simplifier\n"
            "Upload a **blood test PDF**, an **X-ray / scan report**, a **photo of a report**, "
            "or an **X-ray image** itself. "
            "MedGemma 4B explains it in plain language, in English and in Hindi or another Indian language."
        )
        with gr.Row():
            with gr.Column(scale=1):
                file_in = gr.File(label="Report (PDF, image or .txt)",
                                  file_types=[".pdf", ".png", ".jpg", ".jpeg", ".webp", ".txt"],
                                  type="filepath")
                text_in = gr.Textbox(label="…or paste the report text", lines=6,
                                     placeholder="Haemoglobin 10.2 g/dL (13.0 – 17.0) …")
                mode_in = gr.Radio(MODES, value=MODE_AUTO, label="What are you uploading?")
                lang_in = gr.Dropdown(language_choices, value="Hindi", label="Second language")
                btn = gr.Button("Explain my report", variant="primary")
                status = gr.Markdown()
                if examples:
                    gr.Examples(examples, inputs=[file_in, text_in, lang_in, mode_in], label="Try a sample report")
            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.Tab("English"):
                        out_en = gr.Markdown(elem_classes="result-box")
                    with gr.Tab("Translation"):
                        out_tr = gr.Markdown(elem_classes="result-box")
        gr.Markdown(
            "<small>⚠️ For education only, not medical advice. Do not upload reports that are not yours "
            "to share. Files are processed in this session only.</small>"
        )
        btn.click(run, inputs=[file_in, text_in, lang_in, mode_in], outputs=[out_en, out_tr, status])
    demo.launch_kwargs = style if GRADIO_MAJOR >= 6 else {}
    return demo


def launch(demo: gr.Blocks, **kwargs):
    """Launch with styling passed wherever this Gradio version expects it."""
    return demo.queue().launch(**getattr(demo, "launch_kwargs", {}), **kwargs)


class MockModel:
    """Stand-in for MedGemma so the UI can be tried without a GPU."""

    def generate(self, prompt, images=None, max_new_tokens=0):
        if prompt.startswith("Is this image"):
            # Pretend dark images are X-rays, bright ones are paper reports.
            return "MEDICAL" if images and sum(images[0].convert("L").getdata()) / (
                images[0].width * images[0].height) < 128 else "DOCUMENT"
        if prompt.startswith("Translate"):
            return "## यह रिपोर्ट क्या है\n(मॉक अनुवाद: असली ऐप में MedGemma यहाँ अनुवाद लिखेगा।)"
        if prompt.startswith("The attached image is a medical image"):
            return "## What this image is\n(Mock output: MedGemma would describe the X-ray here.)"
        return ("## What this report is\n(Mock output: in the real app MedGemma writes the "
                f"explanation here.)\n\nInput had {len(images or [])} image(s) and a "
                f"{len(prompt)}-character prompt.")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Medical Report Simplifier")
    parser.add_argument("--mock", action="store_true", help="run the UI without loading MedGemma")
    parser.add_argument("--4bit", dest="four_bit", action="store_true", help="load MedGemma in 4-bit")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    args = parser.parse_args()

    if args.mock:
        model = MockModel()
    else:
        from .core import MedGemma
        model = MedGemma(load_in_4bit=args.four_bit)
    launch(build_app(model), share=args.share)


if __name__ == "__main__":
    main()
