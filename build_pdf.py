# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["fpdf2>=2.8"]
# ///
"""Rebuilds Support-Policy.pdf from policy.md. Only needed after editing the policy."""

from pathlib import Path

from fpdf import FPDF

folder = Path(__file__).parent
pdf = FPDF(format="A4")
pdf.set_margin(22)
pdf.set_auto_page_break(True, margin=20)
pdf.add_page()

for line in (folder / "policy.md").read_text(encoding="utf-8").splitlines():
    if line.startswith("# "):
        pdf.set_font("Helvetica", "B", 17)
        pdf.multi_cell(0, 9, line[2:], new_x="LMARGIN", new_y="NEXT")
    elif line.startswith("## "):
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 13)
        pdf.multi_cell(0, 8, line[3:], new_x="LMARGIN", new_y="NEXT")
    elif line:
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, line, new_x="LMARGIN", new_y="NEXT", align="L")
    else:
        pdf.ln(2)

pdf.output(str(folder / "Support-Policy.pdf"))
