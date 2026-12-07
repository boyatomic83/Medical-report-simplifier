"""Generate fictional sample reports in samples/ for demos (no real patient data)."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parent.parent / "samples"
styles = getSampleStyleSheet()
HEADER = ("SAMPLE REPORT - FICTIONAL PATIENT, FOR DEMO ONLY", styles["Title"])


def patient_block(test):
    return Paragraph(
        "<b>Patient:</b> Demo Patient &nbsp; <b>Age/Sex:</b> 45 / M &nbsp; "
        f"<b>Sample date:</b> 02-Dec-2026 &nbsp; <b>Test:</b> {test}<br/>"
        "<b>Lab:</b> Example Diagnostics (fictional)", styles["Normal"])


def blood_test():
    rows = [["Test", "Result", "Unit", "Reference range", "Flag"],
            ["Haemoglobin", "11.2", "g/dL", "13.0 - 17.0", "L"],
            ["Total WBC count", "7,800", "/cumm", "4,000 - 11,000", ""],
            ["Platelet count", "2.4", "lakh/cumm", "1.5 - 4.1", ""],
            ["MCV", "72", "fL", "83 - 101", "L"],
            ["Fasting blood sugar", "118", "mg/dL", "70 - 100", "H"],
            ["HbA1c", "6.1", "%", "< 5.7", "H"],
            ["Total cholesterol", "232", "mg/dL", "< 200", "H"],
            ["LDL cholesterol", "158", "mg/dL", "< 100", "H"],
            ["HDL cholesterol", "38", "mg/dL", "> 40", "L"],
            ["Triglycerides", "190", "mg/dL", "< 150", "H"],
            ["Serum creatinine", "0.9", "mg/dL", "0.7 - 1.3", ""],
            ["TSH", "2.8", "uIU/mL", "0.4 - 4.5", ""],
            ["Vitamin D (25-OH)", "14", "ng/mL", "30 - 100", "L"],
            ["Vitamin B12", "180", "pg/mL", "211 - 911", "L"]]
    table = Table(rows, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ]))
    doc = SimpleDocTemplate(str(OUT / "sample_blood_test.pdf"), pagesize=A4)
    doc.build([Paragraph(*HEADER), patient_block("Complete health check-up"), Spacer(1, 12), table,
               Spacer(1, 12), Paragraph("Remarks: Microcytic hypochromic picture. Correlate clinically.",
                                        styles["Normal"])])


def xray():
    body = [
        ("Examination", "X-RAY CHEST PA VIEW"),
        ("Findings", "Patchy air-space opacity is seen in the right lower zone with air bronchograms. "
                     "Right costophrenic angle is mildly blunted. Left lung field is clear. "
                     "Cardiac silhouette is within normal limits (CTR 0.48). Trachea is central. "
                     "Both domes of the diaphragm are normal. Bony thoracic cage appears unremarkable."),
        ("Impression", "1. Right lower zone consolidation - likely infective (pneumonia). "
                       "2. Minimal right pleural effusion. Suggest clinical correlation and "
                       "follow-up X-ray after treatment."),
    ]
    doc = SimpleDocTemplate(str(OUT / "sample_chest_xray_report.pdf"), pagesize=A4)
    story = [Paragraph(*HEADER), patient_block("X-ray chest PA"), Spacer(1, 12)]
    for title, text in body:
        story += [Paragraph(f"<b>{title}:</b> {text}", styles["Normal"]), Spacer(1, 8)]
    doc.build(story)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    blood_test()
    xray()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
