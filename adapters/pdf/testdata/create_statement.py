"""Build two revisions of a synthetic P&L page; amounts and branches are invented."""
from pathlib import Path

from reportlab.pdfgen import canvas

BASE = Path(__file__).resolve().parent
XS = [40, 160, 250, 340, 430, 520]
YS = [60, 90, 120, 150, 180, 210, 240, 270]


def rows(payroll):
    return [
        ["Sales", "90000", "91000", "100000", "105000"],
        ["Payroll", "20000", "20000", "20000", payroll],
        ["Rent", "5000", "", "5000", "5000"],
        ["Refunds", "-300", "-450", "0", "0"],
    ]


def create(revision, payroll):
    height = 400
    pdf = canvas.Canvas(str(BASE / f"statement-{revision}.pdf"), pagesize=(560, height), invariant=1)
    pdf.setTitle("Ragy synthetic P&L")
    pdf.setFont("Helvetica", 11)

    def put(column, row, text):
        pdf.drawString(XS[column] + 6, height - YS[row] - 19, text)

    def horizontal(row, first=0, last=5):
        pdf.line(XS[first], height - YS[row], XS[last], height - YS[row])

    def vertical(column, first, last=7):
        pdf.line(XS[column], height - YS[first], XS[column], height - YS[last])

    for row in (0, 1, 3, 4, 5, 6, 7):
        horizontal(row)
    horizontal(2, 1)  # "Item" covers both header rows.
    vertical(0, 0)
    vertical(5, 0)
    vertical(1, 1)
    vertical(3, 1)
    vertical(2, 2)  # Each month covers two columns.
    vertical(4, 2)
    put(0, 0, "Branch B, amounts in kopecks")
    put(0, 1, "Item")
    put(1, 1, "September 2026")
    put(3, 1, "October 2026")
    for column, text in enumerate(["Plan", "Actual", "Plan", "Actual"], start=1):
        put(column, 2, text)
    for row, texts in enumerate(rows(payroll), start=3):
        for column, text in enumerate(texts):
            if text:
                put(column, row, text)
    pdf.drawString(46, height - 310, "Payroll grew because of night shifts.")
    pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    create("r2", "21000")
    create("r3", "22000")
