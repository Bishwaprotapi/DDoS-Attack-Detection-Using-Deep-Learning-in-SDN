"""Minimal markdown -> DOCX / LaTeX converter shared by thesis and manuscript.
Directives:  [[figure:file.png|caption]]  [[table:file.csv|caption]]  $$ latex (n.m) $$  [key1, key2] citations  {{var}} substitutions."""
import re, io, pathlib, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Pt, Cm, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

R = pathlib.Path(__file__).resolve().parents[1]
FIG_DIRS = [R / "results/figures", R / "thesis/figures", R / "publication"]
TAB_DIRS = [R / "results/metrics", R / "thesis/tables", R / "results/ablation", R / "results/robustness", R / "results/statistical_analysis"]

def parse_bib(path):
    ents = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", pathlib.Path(path).read_text(encoding="utf8"), re.S):
        f = dict(re.findall(r"(\w+)\s*=\s*\{+(.*?)\}+,?\s*\n", m.group(3) + "\n")); f["key"] = m.group(2); ents[m.group(2)] = f
    return ents

def fmt_ref(e):
    au = e.get("author", "").split(" and "); 
    def short(a):
        p = [x.strip() for x in a.split(",")]; return (p[0] if len(p) == 1 else f"{p[1][:1]}. {p[0]}") if p[0] else a
    a = ", ".join(short(x) for x in au[:3]) + (" et al." if len(au) > 3 else "")
    venue = e.get("journal") or e.get("howpublished", ""); doi = e.get("doi") or e.get("note", "")
    return f'{a}, "{e.get("title", "")}," {venue}, {e.get("year", "")}. {doi}'.strip()

class Doc:
    def __init__(self, bib, subs=None, equation_fontsize=13):
        self.bib = parse_bib(bib); self.cites = []; self.subs = subs or {}; self.nfig = self.ntab = 0; self.d = Document(); self.figs = []; self.tabs = []; self.eqn_cache = 0
        s = self.d.styles["Normal"]; s.font.name = "Times New Roman"; s.font.size = Pt(11); s.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        for sec in self.d.sections: sec.left_margin = sec.right_margin = Cm(2.5); sec.top_margin = sec.bottom_margin = Cm(2.5)
    # ---- helpers
    def cite_repl(self, m):
        keys = [k.strip() for k in m.group(1).split(",")]
        if not all(k in self.bib for k in keys): return m.group(0)
        nums = []
        for k in keys:
            if k not in self.cites: self.cites.append(k)
            nums.append(self.cites.index(k) + 1)
        return "[" + ", ".join(map(str, sorted(nums))) + "]"
    def prep(self, t):
        t = re.sub(r"\{\{(\w+)\}\}", lambda m: str(self.subs.get(m.group(1), f"<{m.group(1)}?>")), t)
        return re.sub(r"\[([a-z]+\d{4}[a-z0-9]+(?:\s*,\s*[a-z]+\d{4}[a-z0-9]+)*)\]", self.cite_repl, t)
    def runs(self, p, t):
        for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", t):
            if not tok: continue
            if tok.startswith("**"): p.add_run(tok[2:-2]).bold = True
            elif tok.startswith("`"): r = p.add_run(tok[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9.5)
            elif tok.startswith("*") and len(tok) > 2: p.add_run(tok[1:-1]).italic = True
            else: p.add_run(tok)
    def caption(self, text):
        p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; r = p.add_run(text); r.italic = True; r.font.size = Pt(10)
    def find(self, name, dirs):
        for d in dirs:
            if (d / name).exists(): return d / name
        return None
    def equation(self, latex, num):
        t = latex.replace(r"\Vert", r"\|").replace(r"\Big", "").replace(r"\big", "").replace(r"\!", "").replace(r"\quad", r"\;\;").replace(r"\mathrm{", r"\mathrm{")
        t = re.sub(r"\\mathcal\{([A-Z])\}", r"\\mathcal{\1}", t); parts = [x.strip() for x in t.split("\\\\")]
        fig = plt.figure(figsize=(7.2, 0.5 * max(1, len(parts))))
        try:
            fig.text(0.5, 0.5, "$" + parts[0] + "$", ha="center", va="center", fontsize=13); buf = io.BytesIO(); fig.savefig(buf, dpi=200, bbox_inches="tight", pad_inches=0.05, transparent=False, facecolor="white"); buf.seek(0)
            p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.add_run().add_picture(buf, width=Inches(min(6.0, 0.075 * max(len(parts[0]), 30)))); 
            if num: p.add_run(f"    {num}")
        except Exception:
            p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; r = p.add_run(latex + (f"   {num}" if num else "")); r.font.name = "Cambria Math"
        plt.close(fig)
    def table(self, name, caption):
        f = self.find(name, TAB_DIRS)
        if f is None: self.d.add_paragraph(f"[missing table {name}]"); return
        df = pd.read_csv(f)
        if df.columns[0].startswith("Unnamed"): df = df.drop(columns=df.columns[0])
        self.ntab += 1; self.tabs.append(f"Table {self.ntab}: {caption}"); self.caption(f"Table {self.ntab}: {caption}")
        cols = list(df.columns)[:9]; t = self.d.add_table(rows=1, cols=len(cols)); t.style = "Light Grid Accent 1"
        for i, c in enumerate(cols): t.rows[0].cells[i].text = str(c)[:22]
        for _, r in df.head(40).iterrows():
            cells = t.add_row().cells
            for i, c in enumerate(cols): v = r[c]; cells[i].text = f"{v:.4f}" if isinstance(v, float) else str(v)[:30]
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    for r in p.runs: r.font.size = Pt(8)
    def figure(self, name, caption):
        f = self.find(name, FIG_DIRS)
        if f is None: self.d.add_paragraph(f"[missing figure {name}]"); return
        self.nfig += 1; self.figs.append(f"Figure {self.nfig}: {caption}")
        p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.add_run().add_picture(str(f), width=Cm(15)); self.caption(f"Figure {self.nfig}: {caption}")
    def add_md(self, text, h1_pagebreak=True):
        lines = text.splitlines(); i = 0
        while i < len(lines):
            ln = lines[i].rstrip(); i += 1
            if not ln.strip(): continue
            if ln.startswith("# "):
                if h1_pagebreak and len(self.d.paragraphs) > 3: self.d.add_page_break()
                self.d.add_heading(self.prep(ln[2:]), 1); continue
            if ln.startswith("## "): self.d.add_heading(self.prep(ln[3:]), 2); continue
            if ln.startswith("### "): self.d.add_heading(self.prep(ln[4:]), 3); continue
            m = re.match(r"\[\[(figure|table):([^|]+)\|(.+)\]\]", ln.strip())
            if m: (self.figure if m.group(1) == "figure" else self.table)(m.group(2), self.prep(m.group(3))); continue
            if ln.strip() == "$$" or ln.strip().startswith("$$"):
                body = ln.strip()[2:]
                if not body.endswith("$$"):
                    while i < len(lines) and not lines[i].strip().endswith("$$"): body += " " + lines[i].strip(); i += 1
                    body += " " + lines[i].strip()[:-2]; i += 1
                else: body = body[:-2]
                mnum = re.search(r"\((\d+\.\d+)\)\s*$", body.strip()); num = f"({mnum.group(1)})" if mnum else ""; body = re.sub(r"\\quad\s*\(\d+\.\d+\)\s*$", "", body.strip()); body = re.sub(r"\(\d+\.\d+\)\s*$", "", body).strip()
                self.equation(body, num); continue
            if ln.startswith("- "):
                p = self.d.add_paragraph(style="List Bullet"); self.runs(p, self.prep(ln[2:])); continue
            if re.match(r"^\d+\. ", ln):
                p = self.d.add_paragraph(style="List Number"); self.runs(p, self.prep(re.sub(r"^\d+\. ", "", ln))); continue
            p = self.d.add_paragraph(); p.paragraph_format.space_after = Pt(6); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; self.runs(p, self.prep(ln))
    def references(self, title="References"):
        self.d.add_page_break(); self.d.add_heading(title, 1)
        for n, k in enumerate(self.cites, 1):
            p = self.d.add_paragraph(f"[{n}] {fmt_ref(self.bib[k])}"); p.paragraph_format.left_indent = Cm(0.8); p.paragraph_format.first_line_indent = Cm(-0.8)
            for r in p.runs: r.font.size = Pt(9.5)
    def save(self, path): self.d.save(path)

def tex_from_md(text, subs, bib_keys):
    """Very small markdown->LaTeX for the manuscript body."""
    text = re.sub(r"\{\{(\w+)\}\}", lambda m: str(subs.get(m.group(1), "")), text); out = []; lines = text.splitlines(); i = 0
    esc = lambda s: s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#").replace("→", r"$\rightarrow$").replace("≥", r"$\geq$").replace("≤", r"$\leq$").replace("±", r"$\pm$").replace("√", r"$\sqrt{}$")
    def inline(s):
        s = re.sub(r"\[([a-z]+\d{4}[a-z0-9]+(?:\s*,\s*[a-z]+\d{4}[a-z0-9]+)*)\]", lambda m: "\x00CITE{" + m.group(1).replace(" ", "") + "}\x00", s)
        parts = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\x00CITE\{[^}]*\}\x00)", s); r = ""
        for t in parts:
            if t.startswith("\x00CITE"): r += "\\cite{" + t[6:-2] + "}"
            elif t.startswith("**"): r += "\\textbf{" + esc(t[2:-2]) + "}"
            elif t.startswith("`"): r += "\\texttt{" + esc(t[1:-1]) + "}"
            elif t.startswith("*") and len(t) > 2: r += "\\emph{" + esc(t[1:-1]) + "}"
            else: r += esc(t)
        return r
    inlist = False
    while i < len(lines):
        ln = lines[i].rstrip(); i += 1
        if inlist and not ln.startswith("- "): out.append("\\end{itemize}"); inlist = False
        if not ln.strip(): continue
        if ln.startswith("# "): out.append("\\section{" + inline(ln[2:]) + "}")
        elif ln.startswith("## "): out.append("\\subsection{" + inline(ln[3:]) + "}")
        elif ln.startswith("### "): out.append("\\subsubsection{" + inline(ln[4:]) + "}")
        elif ln.startswith("- "):
            if not inlist: out.append("\\begin{itemize}"); inlist = True
            out.append("\\item " + inline(ln[2:]))
        elif ln.strip().startswith("[[figure:"):
            m = re.match(r"\[\[figure:([^|]+)\|(.+)\]\]", ln.strip()); out += ["\\begin{figure}[ht]\\centering", f"\\includegraphics[width=0.9\\linewidth]{{figures/{m.group(1)}}}", f"\\caption{{{inline(m.group(2))}}}", "\\end{figure}"]
        elif ln.strip().startswith("[[table:"):
            m = re.match(r"\[\[table:([^|]+)\|(.+)\]\]", ln.strip()); out += ["\\input{tables/" + m.group(1).replace(".csv", ".tex") + "}"] if False else [f"% table {m.group(1)}: {m.group(2)} (see tables/{m.group(1).replace('.csv','.tex')})", f"\\input{{tables/{m.group(1).replace('.csv','.tex')}}}"]
        elif ln.strip().startswith("$$"):
            body = ln.strip()[2:]
            if not body.endswith("$$"):
                while i < len(lines) and not lines[i].strip().endswith("$$"): body += " " + lines[i].strip(); i += 1
                body += " " + lines[i].strip()[:-2]; i += 1
            else: body = body[:-2]
            body = re.sub(r"\(\d+\.\d+\)\s*$", "", body.strip()); out += ["\\begin{equation}", body.replace(r"\Vert", r"\Vert"), "\\end{equation}"]
        else: out.append(inline(ln) + "\n")
    if inlist: out.append("\\end{itemize}")
    return "\n".join(out)
