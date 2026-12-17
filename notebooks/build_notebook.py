"""Generates the single research notebook. Model source is inlined from src/models/*.py so the notebook is
self-contained for the four architectures while backend/app import the same files."""
import nbformat as nbf, re, pathlib
R = pathlib.Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook(); cells = nb.cells
def M(t): cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))
def C(t): cells.append(nbf.v4.new_code_cell(t.strip("\n")))
def src(name):
    t = (R / "src/models" / name).read_text(encoding="utf8")
    t = re.sub(r"^from \.\w+ import .*\n", "", t, flags=re.M)      # relative imports -> already defined above
    return t

exec(open(R / "notebooks/nb_part1.py", encoding="utf8").read())
exec(open(R / "notebooks/nb_part2.py", encoding="utf8").read())
exec(open(R / "notebooks/nb_part3.py", encoding="utf8").read())
exec(open(R / "notebooks/nb_part4.py", encoding="utf8").read())
nb.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
nbf.write(nb, R / "notebooks/SDN_DDoS_Detection_Deep_Learning_Bishwaprotap_Ray.ipynb")
print("cells:", len(cells))
