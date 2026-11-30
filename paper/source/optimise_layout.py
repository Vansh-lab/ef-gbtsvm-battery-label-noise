"""Layout search: Section-4 floats must sit at their discussion paragraph.

Hard rules (scored as heavy penalties):
  LaTeX errors / overfull / text off page; pages > 18; a Section-4 float seated after the
  Conclusion heading; a figure more than one page after (or before) the page that first
  mentions it; a page with a figure/table and fewer than MIN_BODY body words (references do
  not count); more than two figures on a page; a nearly blank page.
Moves: float definition index +-1..5 in the text-line list, float specifier; the order of floats
of one kind is kept (numbering follows the order in the text).

env: LAB_BASE (base .tex, default main.tex), REFSIZE (normal|small|foot), SWAPRT=1 (runtime
before gap), BUDGET via argv[1], START (json state file).
"""
import io
import json
import os
import re
import subprocess
import sys
import time

import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
P = "main.tex"
BASE = io.open(os.environ.get("LAB_BASE", "main.tex"), encoding="utf-8").read()
MIN_BODY = int(os.environ.get("MIN_BODY", "150"))
NMAX = int(os.environ.get("NMAX", "18"))
BS = chr(92)

ref = os.environ.get("REFSIZE", "normal")
OLD = BS + "normalsize" + BS + "raggedright" + BS + "oldthebibliography"
if ref != "normal" and BASE.count(OLD) == 1:
    new = {"small": "small", "foot": "footnotesize"}[ref]
    BASE = BASE.replace(OLD, BS + new + BS + "raggedright" + BS + "oldthebibliography")
R0 = BASE.index(os.environ.get("R0MARK", BS + "section{Results and discussion}"))
R1 = BASE.index(BS + "section{Conclusion and future work}")
region = BASE[R0:R1]

FL = re.compile(r"\\begin\{(figure\*?|table\*?)\}(\[[^\]]*\])?(.*?)\\end\{\1\}", re.S)
floats = []


def tok(m):
    floats.append(dict(env=m.group(1), spec=m.group(2) or "", body=m.group(3)))
    return f"@@F{len(floats) - 1}@@"


tokenised = FL.sub(tok, region)
lines = tokenised.split("\n")
units, anchor = [], {}
for ln in lines:
    mm = re.fullmatch(r"@@F(\d+)@@", ln.strip())
    if mm:
        anchor[int(mm.group(1))] = len(units)
    else:
        units.append(ln)

# runtime (fig:runtime) is cited before the gap figure: make it come first in the numbering
if os.environ.get("SWAPRT"):
    ig = next(i for i, f in enumerate(floats) if "fig:gap" in f["body"])
    ir = next(i for i, f in enumerate(floats) if "fig:runtime" in f["body"])
    if ig < ir:
        floats[ig], floats[ir] = floats[ir], floats[ig]
        anchor[ig], anchor[ir] = anchor[ir], anchor[ig]
print(f"{len(floats)} floats, {len(units)} text lines", flush=True)

kind = lambda f: "fig" if f["env"].startswith("figure") else "tab"
SPECS = {"figure*": ["[!tb]", "[!t]", "[tp]"], "figure": ["[!t]", "[!tb]", "[!b]", "[tbp]"],
         "table*": ["[!tb]", "[!t]", "[tp]"], "table": ["[!t]", "[!tb]"]}
order = {"fig": [i for i, f in enumerate(floats) if kind(f) == "fig"],
         "tab": [i for i, f in enumerate(floats) if kind(f) == "tab"]}


def legal(idx):
    if idx <= 0 or idx >= len(units):
        return False
    for rng in os.environ.get('ILLEGAL', '').split(','):
        if rng:
            lo, hi = (int(x) for x in rng.split('-'))
            if lo <= idx <= hi:
                return False
    if units[idx].strip() == "":
        return False
    prev = units[idx - 1].strip()
    return not (prev.startswith("\\section") or prev.startswith("\\subsection"))


def text_of(state):
    ins = {}
    for i in range(len(floats)):
        ins.setdefault(state[i][0], []).append(i)
    out = []
    for u, line in enumerate(units):
        for i in sorted(ins.get(u, [])):
            f = floats[i]
            out.append("\\begin{%s}%s%s\\end{%s}" % (f["env"], state[i][1], f["body"], f["env"]))
        out.append(line)
    for i in sorted(ins.get(len(units), [])):
        f = floats[i]
        out.append("\\begin{%s}%s%s\\end{%s}" % (f["env"], state[i][1], f["body"], f["env"]))
    return BASE[:R0] + "\n".join(out) + BASE[R1:]


def body_words(doc):
    """running-text words per page: body-size spans (>=9.5 pt) before the References heading."""
    rp, hx, hy = None, None, None
    for i, p in enumerate(doc):
        for b in p.get_text("blocks"):
            if b[4].strip() == "References":
                rp, hx, hy = i, b[0], b[1]
                break
        if rp is not None:
            break
    out = []
    for i, p in enumerate(doc):
        w = 0
        mid = p.rect.width / 2
        for b in p.get_text("dict")["blocks"]:
            if "lines" not in b:
                continue
            x0, y0 = b["bbox"][0], b["bbox"][1]
            if rp is not None:
                if i > rp:
                    continue
                if i == rp:
                    hcol = hx > mid
                    bcol = x0 > mid
                    if bcol > hcol or (bcol == hcol and y0 >= hy - 1):
                        continue
            for l in b["lines"]:
                for s in l["spans"]:
                    if s["size"] >= 9.5:
                        w += len(s["text"].split())
        out.append(w)
    return out, (rp + 1 if rp is not None else None)


def measure(wd="."):
    log = io.open(os.path.join(wd, "main.log"), encoding="utf-8", errors="replace").read()
    bad = len(re.findall(r"Overfull \\[vh]box", log)) + len(re.findall(r"^!", log, re.M))
    unres = len(re.findall(r"undefined", log))
    doc = pymupdf.open(os.path.join(wd, "main.pdf"))
    n, H = doc.page_count, doc[0].rect.height
    txt = [p.get_text() for p in doc]
    off = sum(1 for p in doc
              if max((b["bbox"][3] for b in p.get_text("dict")["blocks"]), default=0) > H - 20)
    bw, refpage = body_words(doc)
    pages = []
    for i, t in enumerate(txt):
        figs = sorted(set(int(x) for x in re.findall(r"(?m)^Fig\. (\d+)\. ", t)))
        tabs = sorted(set(int(x) for x in re.findall(r"(?m)^Table (\d+)\. ", t)))
        pages.append((figs, tabs))
    capp = {}
    for i, (figs, tabs) in enumerate(pages):
        for f in figs:
            capp.setdefault(("F", f), i + 1)
        for t in tabs:
            capp.setdefault(("T", t), i + 1)
    gaps = {}
    for k in range(1, 17):
        men = re.compile(r"Fig\. %d(?![\d.])" % k)
        cap = capp.get(("F", k))
        mp = next((i + 1 for i, t in enumerate(txt) if men.search(
            re.sub(r"(?m)^Fig\. %d\. .*$" % k, "", t))), None)
        if cap and mp:
            gaps[k] = cap - mp
    tgaps = {}
    for k in range(1, 8):
        men = re.compile(r"Table %d(?![\d.])" % k)
        cap = capp.get(("T", k))
        mp = next((i + 1 for i, t in enumerate(txt) if men.search(
            re.sub(r"(?m)^Table %d\. .*$" % k, "", t))), None)
        if cap and mp:
            tgaps[k] = cap - mp
    concl = next((i + 1 for i, t in enumerate(txt) if "5. Conclusion and future work" in t), n)
    after = sum(1 for k in range(9, 17) if capp.get(("F", k), 0) > concl)
    after += sum(1 for k in (5, 6, 7) if capp.get(("T", k), 0) > concl)
    floaty = [i + 1 for i, (f, t) in enumerate(pages) if (f or t) and bw[i] < MIN_BODY and i + 1 >= int(os.environ.get('MINPAGE','10'))]
    many = [i + 1 for i, (f, t) in enumerate(pages) if len(f) > 2]
    blank = []
    import numpy as np
    for i, p in enumerate(doc):
        pm = p.get_pixmap(dpi=40)
        a = np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.height, pm.width, 3).mean(axis=2)
        if (a < 240).mean() * 100 < 8.0:
            blank.append(i + 1)
    lowg = 0 if os.environ.get('STRICT') else -1
    far = {k: g for k, g in gaps.items() if k >= int(os.environ.get('FARMIN','9')) and (g > 1 or g < lowg)}
    if os.environ.get('STRICT'):
        far.update({'T%d' % k: g for k, g in tgaps.items() if g > 1 or g < 0})
    doc.close()
    return dict(pages=n, bad=bad, unres=unres, off=off, floaty=floaty, many=many, blank=blank,
                gaps=gaps, tgaps=tgaps, far=far, after=after, concl=concl, bw=bw, refpage=refpage,
                lag=sum(max(0, g) for k, g in gaps.items() if k >= 9),
                tlag=sum(max(0, g) for g in tgaps.values()))


def score(r):
    return (100000 * (r["bad"] > 0) + 100000 * (r["off"] > 0) + 100000 * (r["unres"] > 0)
            + 3000 * max(0, r["pages"] - NMAX)
            + 2500 * r["after"] + 2000 * len(r["far"]) + 800 * len(r["floaty"])
            + 800 * len(r["many"]) + 800 * len(r["blank"])
            + 60 * r["lag"] + 40 * r["tlag"] + 5 * r["pages"])


cache = {}
log = io.open("layout_search.log", "a", encoding="utf-8")


def evaluate(state):
    key = json.dumps(state)
    if key in cache:
        return cache[key]
    t = text_of(state)
    io.open(P, "w", encoding="utf-8", newline="\n").write(t)
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "main.tex"],
                       capture_output=True, text=True, timeout=300)
    r = measure()
    sc = score(r)
    cache[key] = (sc, r)
    msg = (f"score={sc:7.0f} pages={r['pages']:2} bad={r['bad']} off={r['off']} floaty={r['floaty']} "
           f"many={r['many']} blank={r['blank']} after={r['after']} far={r['far']} lag={r['lag']}"
           f" tlag={r['tlag']} refp={r['refpage']} concl={r['concl']}")
    print(msg, flush=True)
    log.write(msg + "\n")
    log.flush()
    return cache[key]


if __name__ == "__main__":
    state = [[anchor[i], floats[i]["spec"]] for i in range(len(floats))]
    sf = os.environ.get("START")
    if sf and os.path.exists(sf):
        state = json.load(open(sf))
    best_sc, best_r = evaluate(state)
    best = json.loads(json.dumps(state))
    print("start:", best_sc, flush=True)
    OUT = os.environ.get("OUTJSON", "layout_best.json")
    BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 110
    improved = True
    while improved and len(cache) < BUDGET:
        improved = False
        for i in range(len(floats)):
            sib = order[kind(floats[i])]
            pos = sib.index(i)
            lo = best[sib[pos - 1]][0] if pos > 0 else 0
            hi = best[sib[pos + 1]][0] if pos < len(sib) - 1 else len(units)
            cands = []
            for d in (-5, -3, -2, -1, 1, 2, 3, 5):
                n = best[i][0] + d
                if lo <= n <= hi and legal(n):
                    cands.append(("idx", n))
            for sp in SPECS[floats[i]["env"]]:
                if sp != best[i][1]:
                    cands.append(("spec", sp))
            for typ, v in cands:
                if len(cache) >= BUDGET:
                    break
                trial = json.loads(json.dumps(best))
                if typ == "idx":
                    trial[i][0] = v
                else:
                    trial[i][1] = v
                sc, r = evaluate(trial)
                if sc < best_sc:
                    best_sc, best, best_r = sc, trial, r
                    improved = True
                    print(f"  improved -> {best_sc:.0f} (float {i} {typ} {v})", flush=True)
                    io.open(OUT, "w").write(json.dumps(best))
    print("BEST", best_sc, best_r, flush=True)
    io.open(OUT, "w").write(json.dumps(best))
    io.open("main.tex.layout_best", "w", encoding="utf-8", newline="\n").write(text_of(best))
    io.open(P, "w", encoding="utf-8", newline="\n").write(text_of(best))
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "main.tex"], capture_output=True)
    print("applied best; evaluations:", len(cache), flush=True)
