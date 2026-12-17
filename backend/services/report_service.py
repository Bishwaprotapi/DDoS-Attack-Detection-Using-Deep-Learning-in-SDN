import io, csv
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet

def to_csv(rows, header):
    s = io.StringIO(); w = csv.writer(s); w.writerow(header); [w.writerow([r.get(h, "") for h in header]) for r in rows]; return s.getvalue().encode()

def to_pdf(title, sections):
    """sections: list of (heading, list-of-rows (first row = header)) or (heading, str)."""
    buf = io.BytesIO(); doc = SimpleDocTemplate(buf, pagesize=A4); st = getSampleStyleSheet(); el = [Paragraph(title, st["Title"])]
    for h, body in sections:
        el.append(Paragraph(h, st["Heading2"]))
        if isinstance(body, str): el.append(Paragraph(body, st["BodyText"]))
        else:
            t = Table([[str(c)[:28] for c in r] for r in body], repeatRows=1)
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 7), ("GRID", (0, 0), (-1, -1), .25, colors.grey)]))
            el.append(t)
        el.append(Spacer(1, 10))
    doc.build(el); return buf.getvalue()
