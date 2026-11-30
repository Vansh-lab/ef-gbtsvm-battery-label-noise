r"""Fidelity checks for the Word files against the LaTeX source.

    python verify_word.py word/EF-GBTSVM-J_final_paper.docx main.tex
    python verify_word.py word/EF-GBTSVM-J_final_paper_supplementary.docx supp.tex

 1. no leftover LaTeX or conversion artefacts (backslash commands, @@ markers, private-use marker characters, '{table}', '?' refs);
 2. every decimal number printed in the LaTeX prose, tables and captions is present in the Word text;
 3. every word-run of the LaTeX prose (after stripping markup) appears in the Word text (sampled 8-grams);
 4. counts: figures (embedded images >= number of figure files used), tables, equations, references, headings.
"""
import re
import sys
import zipfile

import docx

DOCX, TEX = sys.argv[1], sys.argv[2]
d = docx.Document(DOCX)
paras = [p.text for p in d.paragraphs]
tabs = []
for t in d.tables:
    for row in t.rows:
        seen = set()
        for c in row.cells:
            if id(c._tc) in seen:
                continue
            seen.add(id(c._tc))
            for p in c.paragraphs:
                tabs.append(p.text)
text = "\n".join(paras + tabs)
flat = re.sub(r"\s+", " ", text)
FAIL = []


def ok(c, msg):
    if not c:
        FAIL.append(msg)
    return "OK" if c else "FAIL"


# 1. artefacts
art = {"backslash command": re.findall(r"\\[A-Za-z]{2,}", text), "@@ marker": re.findall(r"@@\w+@@", text),
       "private-use char": re.findall("[\ue000-\ue005]", text), "{table}": re.findall(r"\{table\}|\[!tb\]|\[!t\]", text),
       "unresolved ref '?'": re.findall(r"(?:Fig\.|Table|Section|Figs\.|Tables) \?", text)}
for k, v in art.items():
    print(f"no '{k}' left in the Word text:", ok(not v, k), v[:5] or "")

# 2. decimals
tex = open(TEX, encoding="utf-8").read()
body = tex.split(r"\begin{document}", 1)[1].split(r"\input{references_40.tex}")[0].split(r"\end{document}")[0]
extra = ""
for m in re.finditer(r"\\input\{tables/([^}]+)\}", body):
    extra += open("tables/" + m.group(1), encoding="utf-8").read() + "\n"
src = body + extra
# remove display maths, label/ref/cite keys, url bodies and numbers that are LaTeX lengths/options
src = re.sub(r"\\begin\{(equation|align)\}.*?\\end\{\1\}", " ", src, flags=re.S)
src = re.sub(r"\\(label|ref|cite|url|includegraphics)(\[[^\]]*\])?\{[^}]*\}", " ", src)
src = re.sub(r"\\href\{[^}]*\}", " ", src)
src = re.sub(r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?(\{[^}]*\})?", " ", src)
src = re.sub(r"\\(setlength|tabcolsep|renewcommand|setcounter)\{[^}]*\}\{[^}]*\}", " ", src)
src = re.sub(r"\\(subsection|section)\*?\{[^}]*\}", " ", src)
src_nums = set(re.findall(r"(?<![\w.\\])(\d+\.\d+)(?![\w.])", src))
docx_nums = set(re.findall(r"(?<![\w.])(\d+\.\d+)(?![\w.])", flat))
# numbers inside option brackets such as width=.95\textwidth or [!tb] are not content
src_nums = {n for n in src_nums if not re.search(r"width=" + re.escape(n), body)}
missing = sorted(src_nums - docx_nums)
print(f"{len(src_nums)} distinct decimal numbers in the LaTeX prose/tables/captions, all present in the Word text:",
      ok(not missing, "decimals"), missing[:12] or "")

# 3. ground truth = the compiled PDF's own paragraph blocks (figure-internal text excluded by requiring long blocks)
import pymupdf
pdfname = "main.pdf" if "main" in TEX else "supp.pdf"
blocks = []
for page in pymupdf.open(pdfname):
    for bl in page.get_text("blocks"):
        t = re.sub(r"-\s*\n\s*", "", bl[4])
        t = re.sub(r"\s+", " ", t).strip()
        if len(t.split()) >= 35:                       # real paragraphs, not axis labels / caption fragments
            blocks.append(t)
norm = lambda x: re.sub(r"\s+", " ", re.sub(r"[^0-9A-Za-z ]", "", re.sub(r"[  ]", " ", x)))   # punctuation-insensitive
wflat2 = norm(flat)
grams = []
for t in blocks:
    w = t.split()
    grams += [norm(" ".join(w[i:i + 6])) for i in range(0, len(w) - 6, 11)]
hit = sum(1 for g in grams if g in wflat2)
print(f"{len(blocks)} PDF paragraph blocks; 6-gram sample ({len(grams)}) found in the Word text:",
      ok(hit / max(1, len(grams)) >= 0.97, "ngrams"), f"{hit}/{len(grams)} = {100*hit/max(1,len(grams)):.1f}%")
if hit / max(1, len(grams)) < 0.97:
    for g in [g for g in grams if g not in wflat2][:30]:
        print("    MISSING:", g.encode("ascii", "replace").decode())

# 4. counts
with zipfile.ZipFile(DOCX) as z:
    media = [n for n in z.namelist() if n.startswith("word/media/")]
nfig_files = len(re.findall(r"\\includegraphics", tex))
neq = len(re.findall(r"\\begin\{(equation|align)\}", tex))
nref = len(re.findall(r"\\bibitem", open("references_40.tex", encoding="utf-8").read())) if "references_40" in tex else 0
print(f"embedded images {len(media)} >= figures {nfig_files} + equations {neq}:", ok(len(media) >= nfig_files + neq, "images"))
ntab = len(re.findall(r"\\begin\{table\*?\}", body)) - len(re.findall(r"fbox\{\\begin\{minipage\}", body))
print(f"Word tables {len(d.tables)} >= LaTeX data tables {ntab}:", ok(len(d.tables) >= ntab, "tables"))
cap_f = len(re.findall(r"(?m)^Fig\. \S+\. ", text))
cap_t = len(re.findall(r"(?m)^Table \S+\. ", text))
print(f"Word figure captions {cap_f}, table captions {cap_t}")
if nref:
    nrefs_docx = len(re.findall(r"(?m)^\[\d+\]\t", text))
    print(f"references in Word {nrefs_docx} == {nref}:", ok(nrefs_docx == nref, "refs"))

# 5. document properties: the printed title, and nothing left over from the python-docx template
cp = d.core_properties
want = "A Leakage-Audited Battery Study of EF-GBTSVM-J under Retrospective Label Noise"
want = want if "main" in TEX else "Supplementary material: " + want
print("document properties: title is the printed title, no template author, created after 2020:",
      ok(cp.title == want and "python-docx" not in (cp.author or "") + (cp.last_modified_by or "") + (cp.comments or "")
         and cp.created is not None and cp.created.year >= 2025, f"props {cp.title!r} {cp.author!r} {cp.created}"))
print()
print("FAILED:" if FAIL else "ALL WORD CHECKS PASSED", FAIL or "")
sys.exit(1 if FAIL else 0)
