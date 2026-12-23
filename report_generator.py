"""
report_generator.py
---------------------
Generates a downloadable PDF report for a single prediction, using fpdf2
(pure-Python, no external binary dependency -- ideal for Streamlit Cloud).
"""

import os
from datetime import datetime
from fpdf import FPDF

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")


class PredictionReport(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(30, 90, 40)
        self.cell(0, 12, "Fruit Ripeness Detection Report", ln=True, align="C")
        self.set_draw_color(30, 90, 40)
        self.line(10, 22, 200, 22)
        self.ln(6)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Page {self.page_no()}",
                  align="C")


def generate_pdf_report(fruit: str, ripeness: str, confidence: float,
                         image_path: str = None, extra_notes: str = "") -> str:
    """
    Build a single-prediction PDF report and return the output file path.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    pdf = PredictionReport()
    pdf.add_page()

    pdf.set_font("Helvetica", "", 12)
    pdf.set_text_color(0, 0, 0)

    if image_path and os.path.exists(image_path):
        pdf.image(image_path, x=60, w=90)
        pdf.ln(6)

    def row(label, value):
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(50, 10, label, border=0)
        pdf.set_font("Helvetica", "", 12)
        pdf.cell(0, 10, str(value), ln=True)

    row("Fruit Type:", fruit)
    row("Ripeness Stage:", ripeness)
    row("Confidence:", f"{confidence:.2f}%")
    row("Prediction Time:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    ripeness_advice = {
        "Unripe": "This fruit needs more time to ripen. Store at room temperature.",
        "Ripe": "This fruit is at its best. Recommended for immediate consumption.",
        "Overripe": "This fruit is past peak ripeness. Best used quickly (e.g. in cooking) or discarded if spoiled.",
    }
    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 11)
    pdf.multi_cell(0, 8, f"Recommendation: {ripeness_advice.get(ripeness, 'N/A')}")

    if extra_notes:
        pdf.ln(4)
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, extra_notes)

    filename = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    out_path = os.path.join(REPORTS_DIR, filename)
    pdf.output(out_path)
    return out_path
