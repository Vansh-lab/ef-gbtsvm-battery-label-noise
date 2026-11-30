r"""Build an editable Word (.docx) version of the paper (or its supplement) that follows the PDF closely.

    python build_word.py main      -> word/EF-GBTSVM-J_final_paper.docx
    python build_word.py supp      -> word/EF-GBTSVM-J_final_paper_supplementary.docx

Everything comes from the shipped LaTeX source so the Word file carries the same text, numbers, figures, tables,
equations and references as the PDF:
  1. assets  -- each figure PDF -> PNG; each display equation typeset by LaTeX as its own PNG (standalone class);
  2. parse   -- main.tex/supp.tex -> block list; \ref resolved from the .aux file, \cite from references_40.tex, so the
                numbers match the PDF; inline maths -> real Word sub/superscripts, hats, braces, Greek; section numbers
                (1., 2.1., ...) and equation numbers ((1), (3)-(6), ...) reconstructed;
  3. build   -- A4, two columns (3.5 in each, as the PDF), the PDF's title block (rule, boxed Highlights, Keywords beside
                Abstract), booktabs-style native Word tables, boxed Algorithm, running header and page numbers.
Floats are placed right after the paragraph that first mentions them (Word has no float placement).
"""
import json
import os
import re
import shutil
import subprocess
import sys

import pymupdf
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, RGBColor

MODE = sys.argv[1] if len(sys.argv) > 1 else "main"
assert MODE in ("main", "supp")
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "word")
A = os.path.join(OUT, "assets_" + MODE)
os.makedirs(OUT, exist_ok=True)
shutil.rmtree(A, ignore_errors=True)
os.makedirs(A, exist_ok=True)
TEXFILE = "main.tex" if MODE == "main" else "supp.tex"
AUXFILE = "main.aux" if MODE == "main" else "supp.aux"
tex = open(os.path.join(HERE, TEXFILE), encoding="utf-8").read()

# ========================================================== 1. ASSETS
used = sorted(set(re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", tex)))
figsize = {}
for name in used:
    src = os.path.join(FIG, name)
    if not os.path.exists(src):
        print("MISSING FIGURE:", name)
        continue
    page = pymupdf.open(src)[0]
    png = name.replace(".pdf", ".png")
    page.get_pixmap(dpi=220).save(os.path.join(A, png))
    figsize[png] = (page.rect.width / 72.0, page.rect.height / 72.0)
print(f"[{MODE}] rasterised {len(figsize)} figures")

EQ_PRE = (r"\documentclass[10pt,border=1pt,varwidth=17cm]{standalone}" "\n"
          r"\usepackage[T1]{fontenc}" "\n" r"\usepackage{amsmath,amssymb}" "\n" r"\usepackage{newtxtext,newtxmath}" "\n"
          r"\begin{document}" "\n")
eqwork = os.path.join(A, "_eqwork")
os.makedirs(eqwork, exist_ok=True)
eq_meta = []
for i, m in enumerate(re.finditer(r"\\begin\{(equation|align)\}(.*?)\\end\{\1\}", tex, re.S), 1):
    env, bodyeq = m.group(1), m.group(2)
    # number of numbered lines in this block: 1 for equation; top-level \\ count + 1 for align
    if env == "equation":
        nlines = 1
    else:
        depth, n, j = 0, 1, 0
        while j < len(bodyeq):
            if bodyeq.startswith("\\begin{", j):
                depth += 1
            elif bodyeq.startswith("\\end{", j):
                depth -= 1
            elif bodyeq.startswith("\\\\", j) and depth == 0:
                n += 1
                j += 1
            j += 1
        nlines = n
    src = EQ_PRE + "\\begin{" + env + "*}" + bodyeq + "\\end{" + env + "*}\n\\end{document}\n"
    stem = f"eq{i:02d}"
    open(os.path.join(eqwork, stem + ".tex"), "w", encoding="utf-8").write(src)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", stem + ".tex"], cwd=eqwork, capture_output=True, text=True)
    pdf = os.path.join(eqwork, stem + ".pdf")
    if not os.path.exists(pdf):
        print(f"  {stem}: FAILED to typeset")
        eq_meta.append(None)
        continue
    page = pymupdf.open(pdf)[0]
    page.get_pixmap(dpi=300).save(os.path.join(A, stem + ".png"))
    eq_meta.append({"png": stem + ".png", "w": page.rect.width / 72.0, "h": page.rect.height / 72.0, "nlines": nlines})
# equation numbers in order
_n = 0
for e in eq_meta:
    if e:
        e["first"], e["last"] = _n + 1, _n + e["nlines"]
        _n += e["nlines"]
print(f"[{MODE}] typeset {sum(1 for e in eq_meta if e)}/{len(eq_meta)} equations")

# ========================================================== 2. PARSE
labels = {}
for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", open(os.path.join(HERE, AUXFILE), encoding="utf-8", errors="replace").read()):
    labels[m.group(1)] = m.group(2)
bib_src = open(os.path.join(HERE, "references_40.tex"), encoding="utf-8").read()
bib_items = re.findall(r"\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem|\\end\{thebibliography\})", bib_src, re.S)
bib_num = {k: i for i, (k, _) in enumerate(bib_items, 1)}
unhandled = []

# ---- inline maths -> text with private-use markers (SUB/SUP/ITALIC on/off), decoded when runs are emitted
SUB_ON, SUB_OFF, SUP_ON, SUP_OFF, IT_ON, IT_OFF = "\ue000", "\ue001", "\ue002", "\ue003", "\ue004", "\ue005"
LINK_ON, LINK_MID, LINK_OFF = "\ue006", "\ue007", "\ue008"          # hyperlink: LINK_ON url LINK_MID text LINK_OFF
CITE_ON, CITE_OFF = "\ue009", "\ue00a"                              # in-text citation [n]: blue colour
ACCENTS = {r'\"u': "\u00fc", r'\"o': "\u00f6", r'\"a': "\u00e4", r"\'a": "\u00e1", r"\'e": "\u00e9", r"\'i": "\u00ed", r"\'o": "\u00f3", r"\'u": "\u00fa",
           r"\`e": "\u00e8", r"\`a": "\u00e0", r"\^o": "\u00f4", r"\~n": "\u00f1", r"\c c": "\u00e7", r"\ss": "\u00df", r"\&": "&"}
SYM = {"tau": "τ", "pi": "π", "rho": "ρ", "chi": "χ", "delta": "δ", "eta": "η", "alpha": "α", "gamma": "γ", "xi": "ξ",
       "psi": "ψ", "phi": "φ", "Delta": "Δ", "lfloor": "⌊", "rfloor": "⌋", "times": "×", "le": "≤", "ge": "≥",
       "pm": "±", "dagger": "†", "ldots": "…", "cdot": "·", "in": "∈", "sim": "∼", "top": "T", "|": "‖",
       "{": "{", "}": "}", "mathbb": "", "min": "min", "max": "max", "arg": "arg"}
ITALIC_GREEK = set("τπρχδηαγξψφ")
RELATIONS = set("=<>∈∼")


def mparse(s):
    out, i = [], 0

    def group(i):
        """s[i] is '{': return (content, next_index)"""
        depth, j = 0, i
        while j < len(s):
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    return s[i + 1:j], j + 1
            j += 1
        return s[i + 1:], len(s)

    def arg(i):
        while i < len(s) and s[i] == " ":
            i += 1
        if i < len(s) and s[i] == "{":
            return group(i)
        if i < len(s) and s[i] == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", s[i:])
            return m.group(0), i + len(m.group(0))
        return (s[i], i + 1) if i < len(s) else ("", i)

    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", s[i:])
            name = m.group(1)
            i += len(m.group(0))
            if name == "hat":
                a, i = arg(i)
                t = mparse(a)
                out.append(t + "\u0302")
            elif name in ("operatorname", "mathrm", "text", "mathbf"):
                a, i = arg(i)
                out.append(re.sub(r"\s+", " ", a))
            elif name == "mathbb":
                a, i = arg(i)
                out.append({"R": "ℝ", "N": "ℕ", "Z": "ℤ"}.get(a.strip(), a))
            elif name == "mathcal":
                a, i = arg(i)
                out.append({"G": "𝒢"}.get(a.strip(), a))
            elif name in (",", ";", "!", " "):
                out.append("\u2009" if name == "," else (" " if name != "!" else ""))
            elif name in SYM:
                sym = SYM[name]
                if sym in ITALIC_GREEK:
                    out.append(IT_ON + sym + IT_OFF)
                elif sym in RELATIONS:
                    out.append(" " + sym + " ")
                elif name in ("min", "max", "arg"):
                    out.append(sym)
                else:
                    out.append(sym)
            # unknown commands are ignored
        elif c in "_^":
            a, i = arg(i + 1)
            on, off = (SUB_ON, SUB_OFF) if c == "_" else (SUP_ON, SUP_OFF)
            out.append(on + mparse(a) + off)
        elif c == "{":
            a, i = group(i)
            out.append(mparse(a))
        elif c == "}":
            i += 1
        elif c.isalpha():
            j = i
            while j < len(s) and s[j].isalpha():
                j += 1
            out.append(IT_ON + s[i:j] + IT_OFF)
            i = j
        elif c == "-":
            out.append("\u2212")
            i += 1
        elif c in "=<>":
            out.append(" " + c + " ")
            i += 1
        elif c == "~":
            out.append(" ")
            i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def cite(keys):
    nums = []
    for k in keys.split(","):
        k = k.strip()
        if k in bib_num:
            nums.append(bib_num[k])
        else:
            unhandled.append("unknown cite " + k)
    return CITE_ON + "[" + ", ".join(str(n) for n in sorted(nums)) + "]" + CITE_OFF


def inline(s):
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = s.replace("\\nz", "%").replace("\\proposed", "EF-GBTSVM-J" + SUP_ON + "†" + SUP_OFF)
    s = re.sub(r"\\cite\{([^}]*)\}", lambda m: cite(m.group(1)), s)
    s = re.sub(r"\\ref\{([^}]*)\}", lambda m: labels.get(m.group(1), "?"), s)
    s = re.sub(r"\\footnote\{((?:[^{}]|\{[^{}]*\})*)\}", r" (\1)", s)
    s = re.sub(r"\\href\{([^}]*)\}\{((?:[^{}]|\{[^{}]*\})*)\}", lambda m: LINK_ON + m.group(1) + LINK_MID + m.group(2) + LINK_OFF, s)
    s = re.sub(r"\\url\{([^}]*)\}", lambda m: LINK_ON + m.group(1) + LINK_MID + m.group(1) + LINK_OFF, s)
    for _a, _b in ACCENTS.items():                      # LaTeX accents -> Unicode (the bibliography has Zulke, Ansean)
        s = s.replace(_a, _b)
    s = re.sub(r"\$([^$]*)\$", lambda m: mparse(m.group(1)), s)
    s = s.replace("---", "\u2014").replace("--", "\u2013")
    s = re.sub(r"``([^']*)''", "\u201c\\1\u201d", s)
    for a, b in [("\\%", "%"), ("\\&", "&"), ("\\_", "_"), ("\\#", "#"), ("\\ ", " "), ("\\,", "\u2009"),
                 ("~", " "), ("\\par", " "), ("\\smallskip", " "), ("\\noindent", ""), ("\\textbullet", "\u2022"),
                 ("\\/", ""), ("\\\\", " ")]:
        s = s.replace(a, b)
    runs, pos = [], 0
    for m in re.finditer(r"\\(textbf|emph|textit)\{((?:[^{}]|\{[^{}]*\})*)\}", s):
        if m.start() > pos:
            runs.append({"text": s[pos:m.start()]})
        runs.append({"text": m.group(2), "bold": m.group(1) == "textbf", "italic": m.group(1) != "textbf"})
        pos = m.end()
    if pos < len(s):
        runs.append({"text": s[pos:]})
    out = []
    for r in runs:
        t = re.sub(r"[ \t\r\n]+", " ", r["text"])
        t = re.sub(r"\\[a-zA-Z]+", "", t)
        if t:
            out.append({**r, "text": t})
    return out


def plain(runs):
    return "".join(r["text"] for r in runs)


def _skip_group(s, i):
    while i < len(s) and s[i] in " \n\t":
        i += 1
    if i >= len(s) or s[i] not in "{[":
        return i
    depth = 0
    while i < len(s):
        if s[i] in "{[":
            depth += 1
        elif s[i] in "}]":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return i


def parse_tabular(chunk):
    m = re.search(r"\\begin\{tabular[xX]?\}", chunk)
    if not m:
        return {"header": [], "rows": [], "rule_before": []}
    i = _skip_group(chunk, m.end())
    i = _skip_group(chunk, i)
    end = chunk.find("\\end{tabular", i)
    body = chunk[i:end if end > 0 else len(chunk)]
    body = re.sub(r"\\(?:toprule|bottomrule)", "", body)
    body = body.replace("\\midrule", "@@MID@@")              # kept: a rule between row groups
    body = re.sub(r"\\cmidrule(\(.*?\))?\{[^}]*\}", "", body)
    body = re.sub(r"\\addlinespace(\[[^\]]*\])?", "", body)
    rows, rule_before = [], []
    for raw in body.split("\\\\"):
        raw = re.sub(r"^\s*\[[-\d.a-z]*\]", "", raw).strip()
        has_mid = "@@MID@@" in raw
        raw = raw.replace("@@MID@@", "").strip()
        if not raw:
            continue
        row_sh = "\\rowcolor" in raw                       # whole row shaded
        raw = raw.replace("\\rowcolor{proposedrow}", "")
        cells, spans, sh, bd = [], [], [], []
        for c in raw.split("&"):
            sh.append(row_sh or "\\cellcolor" in c)         # a \cellcolor shades only this cell
            bd.append("\\textbf" in c)
            c = c.replace("\\cellcolor{proposedrow}", "")
            mc = re.match(r"\s*\\multicolumn\{(\d+)\}\{[^}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", c)
            span, c = (int(mc.group(1)), mc.group(2)) if mc else (1, c)
            cells.append(plain(inline(c)).strip() if c.strip() else "")
            spans.append(span)
        if any(cells):
            rows.append({"cells": cells, "spans": spans, "sh": sh, "bd": bd})
            if has_mid:
                rule_before.append(len(rows) - 1)
    nhdr = 2 if (rows and rows[0]["cells"] and rows[0]["cells"][0] == "") else 1
    return {"header": rows[:nhdr], "rows": rows[nhdr:],
            "rule_before": [x - nhdr for x in rule_before if x > nhdr]}   # group separators inside the body


blocks = []
# ---- front matter
title = re.search(r"\\title\{\\textbf\{(.*?)\}\}", tex, re.S).group(1).replace("\\\\", " ")
blocks.append({"type": "title", "text": re.sub(r"\s+", " ", title)})
if MODE == "main":
    hl = re.search(r"\\textbf\{HIGHLIGHTS\}\\par\\smallskip(.*?)\}\}", tex, re.S).group(1)
    blocks.append({"type": "highlights", "items": [inline(x) for x in re.findall(r"\\textbullet\\?\s*(.*?)\\par", hl + "\\par") if x.strip()]})
    kw = re.search(r"\\textbf\{KEYWORDS\}\\par\\smallskip(.*?)\\end\{minipage\}", tex, re.S).group(1)
    kws = [re.sub(r"\s+", " ", k).strip() for k in kw.split("\\\\") if k.strip()]
    ab = re.search(r"\\textbf\{ABSTRACT\}\\par\\smallskip\\noindent(.*?)\\end\{minipage\}", tex, re.S).group(1)
    blocks.append({"type": "kwabs", "keywords": kws, "abstract": inline(ab)})
else:
    absb = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1)
    intro = absb.split("\\vspace{6pt}")[0].replace("\\noindent", "")
    blocks.append({"type": "abstractplain", "abstract": inline(intro)})
    pbody = absb[absb.index("\\parbox{\\textwidth}{"):]
    img = re.search(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", pbody).group(1)
    k0 = pbody.index("\\captionof{figure}{") + len("\\captionof{figure}{")
    depth, k = 1, k0
    while k < len(pbody) and depth:                      # balanced-brace caption
        depth += (pbody[k] == "{") - (pbody[k] == "}")
        k += 1
    cap = pbody[k0:k - 1]
    lab = re.search(r"\\label\{([^}]+)\}", pbody[k:]).group(1)
    blocks.append({"type": "figure", "number": labels.get(lab, ""), "caption": inline(cap),
                   "images": [img.replace(".pdf", ".png")], "subcaptions": [], "wide": True})

body = tex.split("\\end{frontmatter}", 1)[1].split("\\input{references_40.tex}")[0].split("\\end{document}")[0]
placeholders = {}


def stash(kind, payload):
    key = f"@@{kind}{len(placeholders)}@@"
    placeholders[key] = payload
    return "\n\n" + key + "\n\n"


def take_float(m):
    chunk = m.group(0)
    wide = chunk.startswith("\\begin{figure*}")
    # with sub-figures the main caption is the one AFTER the last \end{subfigure}; otherwise the first caption
    after_sub = chunk.rsplit("\\end{subfigure}", 1)[-1] if "\\end{subfigure}" in chunk else chunk
    cap = re.search(r"\\caption\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", after_sub)
    lab = re.search(r"\\label\{([^}]+)\}", chunk)
    imgs = re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", chunk)
    sub = [plain(inline(s)) for s in re.findall(r"\\caption\{([^}]*)\}\\end\{subfigure\}", chunk)]
    return stash("FIG", {"type": "figure", "number": labels.get(lab.group(1), "") if lab else "",
                         "caption": inline(cap.group(1)) if cap else [],
                         "images": [i.replace(".pdf", ".png") for i in imgs], "subcaptions": sub, "wide": wide})


def take_table(m):
    chunk = m.group(0)
    wide = chunk.startswith("\\begin{table*}")
    cap = re.search(r"\\caption\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", chunk)
    lab = re.search(r"\\label\{([^}]+)\}", chunk)
    inp = re.search(r"\\input\{tables/([^}]+)\}", chunk)
    tb = open(os.path.join(HERE, "tables", inp.group(1)), encoding="utf-8").read() if inp else chunk
    note = re.search(r"\\par\\smallskip\{\\scriptsize ([^}]*)\}", chunk)
    return stash("TAB", {"type": "table", "number": labels.get(lab.group(1), "") if lab else "",
                         "caption": inline(cap.group(1)) if cap else [],
                         "note": inline(note.group(1)) if note else [], "wide": wide, **parse_tabular(tb)})


eq_i = [0]


def take_eq(m):
    meta = eq_meta[eq_i[0]] if eq_i[0] < len(eq_meta) else None
    eq_i[0] += 1
    return stash("EQ", {"type": "equation", **meta}) if meta else ""


def take_algo(m):
    txt = m.group(0)
    txt = re.sub(r"^\\begin\{table\}\[[^\]]*\]\\centering", "", txt)
    txt = re.sub(r"\\end\{table\}$", "", txt)
    txt = re.sub(r"\\noindent\\fbox\{\\begin\{minipage\}\{[^}]*\}", "", txt).replace("\\end{minipage}}", "")
    return stash("ALG", {"type": "callout", "paras": [inline(p) for p in re.split(r"\\par", txt) if p.strip()]})


body = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", take_float, body, flags=re.S)
body = re.sub(r"\\begin\{table\}\[[^\]]*\]\\centering\\noindent\\fbox\{\\begin\{minipage\}.*?\\end\{minipage\}\}\\end\{table\}", take_algo, body, flags=re.S)
body = re.sub(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", take_table, body, flags=re.S)
body = re.sub(r"\\begin\{(equation|align)\}.*?\\end\{\1\}", take_eq, body, flags=re.S)


def take_enum(m):
    items = re.findall(r"\\item\s*(.*?)(?=\\item|\Z)", m.group(1), re.S)
    return stash("ENUM", {"type": "numbered", "items": [inline(i) for i in items]})


body = re.sub(r"\\begin\{enumerate\}(?:\[[^\]]*\])?(.*?)\\end\{enumerate\}", take_enum, body, flags=re.S)
body = re.sub(r"(\\(?:sub)?section\*?\{[^}]*\}(?:\\label\{[^}]*\})?)", r"\n\n\1\n\n", body)

sec_no = [0, 0]
for chunk in re.split(r"\n\s*\n", body):
    chunk = chunk.strip()
    if not chunk:
        continue
    if chunk in placeholders:
        blocks.append(placeholders[chunk])
        continue
    m = re.match(r"\\section(\*?)\{(.*?)\}(\\label\{[^}]*\})?$", chunk, re.S)
    if m:
        star = bool(m.group(1))
        if not star:
            sec_no[0] += 1
            sec_no[1] = 0
        blocks.append({"type": "heading", "level": 1, "text": plain(inline(m.group(2))),
                       "num": "" if star else "%d." % sec_no[0]})
        continue
    m = re.match(r"\\subsection(\*?)\{(.*?)\}(\\label\{[^}]*\})?$", chunk, re.S)
    if m:
        sec_no[1] += 1
        blocks.append({"type": "heading", "level": 2, "text": plain(inline(m.group(2))),
                       "num": "" if m.group(1) else "%d.%d." % (sec_no[0], sec_no[1])})
        continue
    chunk = re.sub(r"^(\\par\\smallskip|\\par|\\smallskip|\\FloatBarrier|\\appendix|\\enlargethispage\{[^}]*\})\s*", "", chunk)
    if not chunk.strip():
        continue
    runs = inline(chunk)
    if runs:
        blocks.append({"type": "para", "runs": runs})
    if "\\begin{" in chunk:
        unhandled.append("unparsed env: " + chunk[:60])

# references
blocks.append({"type": "heading", "level": 1, "text": "References", "num": ""})
refs = []
for n, (key, raw) in enumerate(bib_items, 1):
    refs.append({"n": n, "runs": inline(re.sub(r"\s+", " ", raw).strip())})
blocks.append({"type": "refs", "items": refs})

# ---- relocate floats to just after the paragraph that first mentions them (numeric order kept per kind)
def mentions(b, kind, num):
    if b["type"] != "para":
        return False
    txt = plain(b["runs"])
    pat = (r"\bFig\. %s(?![\d])" if kind == "figure" else r"\bTable %s(?![\d])") % re.escape(str(num))
    if MODE == "supp":
        pat = (r"\bFigs?\. (?:S\d+(?: and S\d+)?|S\d+)\b" if False else pat)
    return re.search(pat, txt) is not None


floats = [b for b in blocks if b["type"] in ("figure", "table")]
fixed = [b for b in blocks if b["type"] not in ("figure", "table")]
if MODE == "main":
    # keep any float already ahead of the body (supp abstract figure) where it is
    pass
new_blocks = list(fixed)
placed_after = {"figure": -1, "table": -1}
for kind in ("figure", "table"):
    fl = sorted([f for f in floats if f["type"] == kind and not f.get("pinned")],
                key=lambda f: (0 if str(f["number"]).isdigit() else 1, int(re.sub(r"\D", "", str(f["number"])) or 0)))
    for f in fl:
        if MODE == "supp" and kind == "figure" and f["number"] == "S1":
            abs_fig = f                               # the abstract figure goes right after the abstract (below)
            continue
        first = None
        for idx, b in enumerate(new_blocks):
            if mentions(b, kind, f["number"]):
                first = idx
                break
        if first is None:
            first = len(new_blocks) - 3
        pos = max(first, placed_after[kind])
        # do not split a sentence from its display equation: skip equations and a lowercase continuation
        k = pos + 1
        while k < len(new_blocks) and new_blocks[k]["type"] == "equation":
            k += 1
            if k < len(new_blocks) and new_blocks[k]["type"] == "para" and plain(new_blocks[k]["runs"])[:1].islower():
                k += 1
            pos = k - 1
        # a figure/table never goes ahead of a heading it was not under
        new_blocks.insert(pos + 1, f)
        placed_after[kind] = pos + 1
        # keep the stable relative order of the two kinds: shift later insertions
blocks = new_blocks
# the supplement's abstract figure (S1) sits right after the title and the abstract text
if MODE == "supp":
    blocks.insert(2, abs_fig)
    blocks = [b for b in blocks if b["type"] != "refs" and not (b["type"] == "heading" and b["text"] == "References")]

kinds = {}
for b in blocks:
    kinds[b["type"]] = kinds.get(b["type"], 0) + 1
print(f"[{MODE}] blocks:", kinds, "| equations placed:", eq_i[0])
if unhandled:
    print("NEEDS ATTENTION:", unhandled[:8])

# ========================================================== 3. BUILD
SERIF = "Times New Roman"
BODY = 10.0
doc = Document()
st = doc.styles["Normal"]
st.font.name = SERIF
st.element.rPr.rFonts.set(qn("w:eastAsia"), SERIF)
st.font.size = Pt(BODY)
sec0 = doc.sections[0]
sec0.page_height, sec0.page_width = Inches(11.69), Inches(8.27)
MARG_LR = 0.51
for s_, v in (("left_margin", MARG_LR), ("right_margin", MARG_LR), ("top_margin", 0.95), ("bottom_margin", 0.8),
              ("header_distance", 0.45), ("footer_distance", 0.4)):
    setattr(sec0, s_, Inches(v))
TEXTW = 8.27 - 2 * MARG_LR
GAP = 0.25
COLW = (TEXTW - GAP) / 2
RULE_COLOR = "808080"


def set_cols(section, num, space=360):
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), str(num))
    cols.set(qn("w:space"), str(space))


def continuous(num):
    s = doc.add_section(WD_SECTION.CONTINUOUS)
    set_cols(s, num)
    return s


# header (running title) and footer (page number), as in the PDF
hdr_txt = ("Battery degradation classification under label noise" if MODE == "main"
           else "Supplementary material to: Battery degradation classification under label noise")
hp = sec0.header.paragraphs[0]
hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
hr_ = hp.add_run(hdr_txt)
hr_.font.size = Pt(10.5)
hr_.font.name = SERIF
pPr = hp._p.get_or_add_pPr()
bd = OxmlElement("w:pBdr")
b_ = OxmlElement("w:bottom")
b_.set(qn("w:val"), "single")
b_.set(qn("w:sz"), "4")
b_.set(qn("w:space"), "3")
b_.set(qn("w:color"), "000000")
bd.append(b_)
pPr.append(bd)
fp = sec0.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fld = OxmlElement("w:fldSimple")
fld.set(qn("w:instr"), "PAGE")
frun = OxmlElement("w:r")
ft = OxmlElement("w:t")
ft.text = "1"
frun.append(ft)
fld.append(frun)
fp._p.append(fld)


def add_hyperlink(p, url, text, size, bold=False, italic=False):
    """Append a real, clickable hyperlink run to paragraph p."""
    rid = p.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), rid)
    r = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    for tag, val in (("w:rFonts", None),):
        f = OxmlElement("w:rFonts")
        f.set(qn("w:ascii"), SERIF)
        f.set(qn("w:hAnsi"), SERIF)
        rPr.append(f)
    if bold:
        rPr.append(OxmlElement("w:b"))
    if italic:
        rPr.append(OxmlElement("w:i"))
    col = OxmlElement("w:color")
    col.set(qn("w:val"), "007398")
    rPr.append(col)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(size * 2)))
    rPr.append(sz)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)
    r.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    r.append(t)
    h.append(r)
    p._p.append(h)


def emit(p, text, size=BODY, bold=False, italic=False):
    """Add text to paragraph p, decoding the private-use markers into subscript/superscript/italic runs and links."""
    # split out hyperlinks first: LINK_ON url LINK_MID text LINK_OFF
    if LINK_ON in text:
        pos = 0
        while pos < len(text):
            i = text.find(LINK_ON, pos)
            if i < 0:
                emit(p, text[pos:], size, bold, italic)
                break
            if i > pos:
                emit(p, text[pos:i], size, bold, italic)
            j = text.index(LINK_MID, i)
            k = text.index(LINK_OFF, j)
            add_hyperlink(p, text[i + 1:j], text[j + 1:k], size, bold, italic)
            pos = k + 1
        return
    sub = sup = it = blue = False
    buf = []

    def flush():
        if not buf:
            return
        run = p.add_run("".join(buf))
        run.font.name = SERIF
        run._element.rPr.rFonts.set(qn("w:eastAsia"), SERIF)
        run.font.size = Pt(size)
        run.bold = bold
        run.italic = bool(italic or it)
        if sub:
            run.font.subscript = True
        if sup:
            run.font.superscript = True
        if blue:
            run.font.color.rgb = RGBColor(0x00, 0x00, 0xFF)
        buf.clear()

    for ch in text:
        if ch == SUB_ON:
            flush(); sub = True
        elif ch == SUB_OFF:
            flush(); sub = False
        elif ch == SUP_ON:
            flush(); sup = True
        elif ch == SUP_OFF:
            flush(); sup = False
        elif ch == IT_ON:
            flush(); it = True
        elif ch == IT_OFF:
            flush(); it = False
        elif ch == CITE_ON:
            flush(); blue = True
        elif ch == CITE_OFF:
            flush(); blue = False
        else:
            buf.append(ch)
    flush()


def add_runs(p, runs, size=BODY, bold=False, italic=False):
    for r in runs:
        emit(p, r["text"], size, bold=bool(r.get("bold")) or bold, italic=bool(r.get("italic")) or italic)


def fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=0, indent=False, line=1.0, keep_next=False):
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    if indent:
        pf.first_line_indent = Pt(BODY)
    if keep_next:
        pf.keep_with_next = True
    return p


def rule_under(p, color="000000", sz="4"):
    pPr = p._p.get_or_add_pPr()
    bd = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single")
    b.set(qn("w:sz"), sz)
    b.set(qn("w:space"), "4")
    b.set(qn("w:color"), color)
    bd.append(b)
    pPr.append(bd)


def cell_borders(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr()
    tcB = tcPr.find(qn("w:tcBorders"))
    if tcB is None:
        tcB = OxmlElement("w:tcBorders")
        tcPr.append(tcB)
    for edge, val in kw.items():
        e = OxmlElement("w:" + edge)
        e.set(qn("w:val"), val[0])
        e.set(qn("w:sz"), str(val[1]))
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), "000000")
        tcB.append(e)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), fill)
    tcPr.append(sh)


def table_setup(tbl, widths_in, cellmar=0.04):
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tblPr.append(lay)
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        e = OxmlElement("w:" + side)
        e.set(qn("w:w"), str(int(cellmar * 1440)))
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    tblPr.append(mar)
    for row in tbl.rows:
        for ci, w in enumerate(widths_in):
            if ci < len(row.cells):
                row.cells[ci].width = Inches(w)
    # grid
    grid = tbl._tbl.tblGrid
    for ci, gc in enumerate(grid.findall(qn("w:gridCol"))):
        if ci < len(widths_in):
            gc.set(qn("w:w"), str(int(widths_in[ci] * 1440)))


TABLE_W = {  # table number -> column widths in inches (sum = available width)
    "1": [0.7, 0.9, 0.95, 0.95], "2": [0.95, 1.85, 0.7], "3": [1.5, 1.35, 4.4],
    "4": [1.3, 1.85, 0.35], "5": [1.15] + [0.76] * 8, "6": [0.85, 1.45, 2.5, 2.45],
    "S1": [1.0] + [0.9] * 6, "S2": [1.0] + [0.9] * 6,
}
NUMERIC_TABLES = {"1", "5", "S1", "S2"}      # first column left, the rest centred; the others are text tables (all left)
TIGHT_TABLES = {"5", "S1", "S2"}             # dense numeric tables: 7 pt and minimal cell margins


def add_table(b):
    hdr, data = b["header"], b["rows"]
    ncol = max([sum(r["spans"]) for r in hdr] + [len(r["cells"]) for r in data]) if (hdr or data) else 1
    wide = b.get("wide", True)
    avail = TEXTW if wide else COLW
    widths = TABLE_W.get(str(b["number"]))
    if not widths or len(widths) != ncol:
        widths = [avail / ncol] * ncol
    scale = avail / sum(widths) if sum(widths) > avail + 0.01 else 1.0
    widths = [w * scale for w in widths]
    num = str(b["number"])
    fsz = 7.0 if num in TIGHT_TABLES else 7.5
    numeric = num in NUMERIC_TABLES
    cap = doc.add_paragraph()
    fmt(cap, before=6, after=3, keep_next=True)
    emit(cap, "Table %s. " % b["number"], 8.5, bold=False)
    add_runs(cap, b["caption"], size=8.5)
    tbl = doc.add_table(rows=0, cols=ncol)
    for hr in hdr:
        row = tbl.add_row()
        ci = 0
        for cell_txt, span in zip(hr["cells"], hr["spans"]):
            start = row.cells[ci]
            if span > 1:
                start = start.merge(row.cells[ci + span - 1])
            start.text = ""
            rp = start.paragraphs[0]
            fmt(rp, align=WD_ALIGN_PARAGRAPH.LEFT if (ci == 0 and not (numeric and span > 1)) or not numeric else WD_ALIGN_PARAGRAPH.CENTER)
            emit(rp, cell_txt, fsz)
            ci += span
    for ri, dr in enumerate(data):
        row = tbl.add_row()
        for ci in range(ncol):
            cell = row.cells[ci]
            cell.text = ""
            rp = cell.paragraphs[0]
            fmt(rp, align=WD_ALIGN_PARAGRAPH.CENTER if (numeric and ci > 0) else WD_ALIGN_PARAGRAPH.LEFT)
            txt = dr["cells"][ci] if ci < len(dr["cells"]) else ""
            emit(rp, txt, fsz, bold=bool(ci < len(dr["bd"]) and dr["bd"][ci]))
            if ci < len(dr["sh"]) and dr["sh"][ci]:
                shade(cell, "E2EDF7")
    table_setup(tbl, widths, cellmar=0.02 if num in TIGHT_TABLES else 0.04)
    # booktabs-style rules: top, under header, between row groups, bottom
    nh = len(hdr)
    for c in tbl.rows[0].cells:
        cell_borders(c, top=("single", 8))
    for c in tbl.rows[nh - 1].cells:
        cell_borders(c, bottom=("single", 4))
    for ri in b.get("rule_before", []):
        if 0 < ri < len(data):
            for c in tbl.rows[nh + ri - 1].cells:
                cell_borders(c, bottom=("single", 4))
    for c in tbl.rows[-1].cells:
        cell_borders(c, bottom=("single", 8))
    # keep the whole table on one page: every row keeps with the next, rows never split
    for ri, row in enumerate(tbl.rows):
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        trPr.append(cs)
        if ri < len(tbl.rows) - 1:
            for c in row.cells:
                for pp in c.paragraphs:
                    pp.paragraph_format.keep_with_next = True
    if b.get("note"):
        np_ = doc.add_paragraph()
        fmt(np_, before=2, after=4)
        add_runs(np_, b["note"], size=7.5)
    else:
        sp = doc.add_paragraph()
        fmt(sp, after=4)
        sp.paragraph_format.line_spacing = Pt(4)


def add_figure(b):
    imgs = b["images"]
    wide = b.get("wide", True)
    avail = TEXTW if wide else COLW
    if len(imgs) >= 4:                                  # multi-panel (the six battery-signal panels): two per row
        rows = (len(imgs) + 1) // 2
        t = doc.add_table(rows=rows, cols=2)
        for k, im in enumerate(imgs):
            w, h = figsize.get(im, (3, 2))
            cell = t.rows[k // 2].cells[k % 2]
            pp = cell.paragraphs[0]
            fmt(pp, align=WD_ALIGN_PARAGRAPH.CENTER)
            pp.add_run().add_picture(os.path.join(A, im), width=Inches(min(w, avail / 2 - 0.15)))
            if k < len(b.get("subcaptions", [])):
                sc = cell.add_paragraph()
                fmt(sc, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
                emit(sc, "(%s) %s" % ("abcdef"[k], b["subcaptions"][k]), 8)
        table_setup(t, [avail / 2] * 2, cellmar=0.03)
    else:
        for im in imgs:
            w, h = figsize.get(im, (6, 3))
            pp = doc.add_paragraph()
            fmt(pp, align=WD_ALIGN_PARAGRAPH.CENTER, before=4, after=2, keep_next=True)
            pp.add_run().add_picture(os.path.join(A, im), width=Inches(min(w, avail)))
    cap = doc.add_paragraph()
    fmt(cap, before=1, after=6)
    emit(cap, "Fig. %s. " % b["number"], 8.5)
    add_runs(cap, b["caption"], size=8.5)


def add_callout(b, avail):
    t = doc.add_table(rows=1, cols=1)
    c = t.rows[0].cells[0]
    c.text = ""
    for i, pr in enumerate(b["paras"]):
        p = c.paragraphs[0] if i == 0 else c.add_paragraph()
        fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=2)
        add_runs(p, pr, size=8.5)
    table_setup(t, [avail])
    cell_borders(c, top=("single", 6), bottom=("single", 6), left=("single", 6), right=("single", 6))
    sp = doc.add_paragraph()
    fmt(sp, after=3)
    sp.paragraph_format.line_spacing = Pt(4)


def add_equation(b, avail):
    p = doc.add_paragraph()
    fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=2, after=2)
    w = b["w"]
    h = b["h"]
    tagw = 0.55                                   # room kept on the right for the equation number
    maxw = avail - tagw
    if w > maxw:
        h, w = h * maxw / w, maxw
    # centre tab in the region left of the number, right tab at the margin for the number
    p.paragraph_format.tab_stops.add_tab_stop(Inches(maxw / 2), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(avail), WD_TAB_ALIGNMENT.RIGHT)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.add_run("\t")
    p.add_run().add_picture(os.path.join(A, b["png"]), width=Inches(w))
    tag = "(%d)" % b["first"] if b["first"] == b["last"] else "(%d)\u2013(%d)" % (b["first"], b["last"])
    r = p.add_run("\t" + tag)
    r.font.size = Pt(BODY)
    r.font.name = SERIF


def heading(b):
    p = doc.add_paragraph()
    if b["level"] == 1:
        fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=8, after=3, keep_next=True)
        emit(p, ((b["num"] + " ") if b["num"] else "") + b["text"], 10.5, bold=True)
    else:
        fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=5, after=2, keep_next=True)
        emit(p, ((b["num"] + " ") if b["num"] else "") + b["text"], BODY, italic=True)


def title_block(b):
    p = doc.add_paragraph()
    fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=2, after=10)
    emit(p, b["text"], 14.5, bold=True)
    rule_under(p, RULE_COLOR)


def highlights_block(b):
    t = doc.add_table(rows=1, cols=1)
    c = t.rows[0].cells[0]
    c.text = ""
    p = c.paragraphs[0]
    fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
    emit(p, "HIGHLIGHTS", 9.5, bold=True)
    for it in b["items"]:
        q = c.add_paragraph()
        fmt(q, align=WD_ALIGN_PARAGRAPH.LEFT, after=0)
        emit(q, "\u2022 ", 9.5)
        add_runs(q, it, size=9.5)
    table_setup(t, [TEXTW])
    cell_borders(c, top=("single", 6), bottom=("single", 6), left=("single", 6), right=("single", 6))
    sp = doc.add_paragraph()
    fmt(sp, after=2)
    sp.paragraph_format.line_spacing = Pt(8)
    rule_under(sp, RULE_COLOR)


def kwabs_block(b):
    t = doc.add_table(rows=1, cols=2)
    lc, rc = t.rows[0].cells
    lc.text = ""
    p = lc.paragraphs[0]
    fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, after=3)
    emit(p, "KEYWORDS", 9.5, bold=True)
    for k in b["keywords"]:
        q = lc.add_paragraph()
        fmt(q, align=WD_ALIGN_PARAGRAPH.LEFT)
        emit(q, k, 9.5)
    rc.text = ""
    p = rc.paragraphs[0]
    fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, after=3)
    emit(p, "ABSTRACT", 9.5, bold=True)
    q = rc.add_paragraph()
    fmt(q, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    add_runs(q, b["abstract"], size=9.5)
    table_setup(t, [1.75, TEXTW - 1.75])
    sp = doc.add_paragraph()
    fmt(sp, after=2)
    sp.paragraph_format.line_spacing = Pt(8)
    rule_under(sp, RULE_COLOR)


# ---- render: front matter in one column; two columns from the first numbered/starred body heading; wide floats full width
set_cols(sec0, 1)
in_two = False
prev_type = None
for b in blocks:
    t = b["type"]
    if not in_two and t == "heading":
        continuous(2)
        in_two = True
    avail = COLW if in_two else TEXTW
    wide_float = t in ("figure", "table") and b.get("wide", True)
    if t == "title":
        title_block(b)
    elif t == "highlights":
        highlights_block(b)
    elif t == "kwabs":
        kwabs_block(b)
    elif t == "abstractplain":
        p = doc.add_paragraph()
        fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, after=1)
        emit(p, "Abstract", 9.5, bold=True)
        q = doc.add_paragraph()
        fmt(q, after=4)
        add_runs(q, b["abstract"], size=9.5)
    elif t == "heading":
        heading(b)
    elif t == "numbered":
        for n, it in enumerate(b["items"], 1):
            p = doc.add_paragraph()
            fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=1)
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.28)
            emit(p, "(%s)\t" % ["i", "ii", "iii", "iv", "v", "vi"][n - 1], BODY)
            add_runs(p, it)
    elif t == "para":
        p = doc.add_paragraph()
        after_eq = prev_type == "equation"
        fmt(p, indent=not after_eq, after=0)
        add_runs(p, b["runs"])
    elif t == "callout":
        add_callout(b, avail)
    elif t == "equation":
        add_equation(b, avail)
    elif t in ("figure", "table"):
        if in_two and wide_float:
            continuous(1)
        (add_figure if t == "figure" else add_table)(b)
        if in_two and wide_float:
            continuous(2)
    elif t == "refs":
        for r in b["items"]:
            p = doc.add_paragraph()
            fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
            p.paragraph_format.left_indent = Inches(0.26)
            p.paragraph_format.first_line_indent = Inches(-0.26)
            emit(p, "[%d]\t" % r["n"], 8.5)
            add_runs(p, r["runs"], size=8.5)
    prev_type = t

# document properties: python-docx would otherwise stamp its template's title, author and dates (2013)
import datetime  # noqa: E402

PAPER_TITLE = "A Leakage-Audited Battery Study of EF-GBTSVM-J under Retrospective Label Noise"
cp = doc.core_properties
cp.title = PAPER_TITLE if MODE == "main" else "Supplementary material: " + PAPER_TITLE
cp.author = cp.last_modified_by = cp.comments = cp.subject = cp.category = ""
cp.keywords = ("lithium-ion battery; state of health; granular-ball computing; twin support vector machine; "
               "label noise; leave-one-battery-out evaluation; data leakage")
cp.created = cp.modified = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)      # python-docx writes these as UTC
cp.revision = 1

name = "EF-GBTSVM-J_final_paper.docx" if MODE == "main" else "EF-GBTSVM-J_final_paper_supplementary.docx"
out_docx = os.path.join(OUT, name)
doc.save(out_docx)

# the template's stock thumbnail and its "Microsoft Macintosh Word" application name do not describe this file: drop them
import zipfile  # noqa: E402

tmp_docx = out_docx + ".tmp"
with zipfile.ZipFile(out_docx) as zin, zipfile.ZipFile(tmp_docx, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename == "docProps/thumbnail.jpeg":
            continue
        if item.filename == "_rels/.rels":
            data = re.sub(rb"<Relationship [^>]*thumbnail[^>]*/>", b"", data)
        if item.filename == "docProps/app.xml":
            data = re.sub(rb"<Application>[^<]*</Application>", b"<Application></Application>", data)
            # the template's statistics (1 page, 0 words, an empty title list) are placeholders: Word recomputes them when it saves
            for tag in (b"Template", b"TotalTime", b"Pages", b"Words", b"Characters", b"Lines", b"Paragraphs",
                        b"CharactersWithSpaces", b"AppVersion"):
                data = re.sub(rb"\s*<" + tag + rb">[^<]*</" + tag + rb">", b"", data)
            for tag in (b"HeadingPairs", b"TitlesOfParts"):
                data = re.sub(rb"\s*<" + tag + rb">.*?</" + tag + rb">", b"", data, flags=re.S)
        zout.writestr(item, data)
os.replace(tmp_docx, out_docx)
print("wrote", out_docx)
