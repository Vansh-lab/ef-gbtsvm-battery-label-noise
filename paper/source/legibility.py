"""Report the smallest printed lettering in every placed figure.

The printed width of a figure is the width expression in \\includegraphics evaluated
against the layout: \\textwidth for a figure*, \\columnwidth for a one-column figure,
and \\linewidth inside a subfigure of the given fraction.
"""
import os
import re

import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
TEXTWIDTH_IN = 522.0 / 72.0          # elsarticle 5p, \textwidth (522 pt in the log)
COLWIDTH_IN = 253.0 / 72.0           # one column

tex = open(os.path.join(HERE, "main.tex"), encoding="utf-8").read()

placed = []
for m in re.finditer(r"\\begin\{(figure\*?)\}.*?\\end\{\1\}", tex, re.S):
    env, block = m.group(1), m.group(0)
    full = env.endswith("*")
    subs = re.findall(r"\\begin\{subfigure\}\[[^\]]*\]\{([\d.]*)\\(textwidth|columnwidth)\}",
                      block)
    imgs = re.findall(r"\\includegraphics\[width=([^\]]*)\]\{([^}]+)\}", block)
    for k, (wexpr, name) in enumerate(imgs):
        frac = re.match(r"([\d.]*)\\", wexpr)
        f = float(frac.group(1)) if frac and frac.group(1) else 1.0
        if "linewidth" in wexpr and subs:
            sf = float(subs[min(k, len(subs) - 1)][0] or 1.0)
            base = TEXTWIDTH_IN if subs[min(k, len(subs) - 1)][1] == "textwidth" else COLWIDTH_IN
            printed = base * sf * f
        elif "columnwidth" in wexpr:
            printed = COLWIDTH_IN * f
        else:
            printed = (TEXTWIDTH_IN if full else COLWIDTH_IN) * f
        placed.append((name, printed))

print(f"{'figure file':<42} {'printed in':>10} {'scale':>6} {'min pt':>7}")
bad = []
for name, printed in placed:
    p = os.path.join(HERE, "figures", name)
    if not os.path.exists(p):
        print(f"{name:<42} MISSING")
        continue
    d = pymupdf.open(p)
    pg = d[0]
    native = pg.rect.width / 72.0
    scale = printed / native
    sizes = [s["size"] * scale
             for b in pg.get_text("dict")["blocks"] if "lines" in b
             for l in b["lines"] for s in l["spans"] if s["text"].strip()]
    d.close()
    if not sizes:
        print(f"{name:<42} {printed:>10.2f} {scale:>6.2f}   (no text)")
        continue
    mn = min(sizes)
    flag = "  <-- under 7 pt" if mn < 7.0 else ""
    print(f"{name:<42} {printed:>10.2f} {scale:>6.2f} {mn:>7.2f}{flag}")
    if mn < 7.0:
        bad.append((name, round(mn, 2), round(scale, 2), round(printed, 2)))

print()
print(f"{len(bad)} of {len(placed)} placed figures have lettering under 7 pt")
for n, mn, sc, pr in sorted(bad, key=lambda x: x[1]):
    print(f"  {n:<42} {mn:>5} pt   (drawn {pr/sc:.2f} in, printed {pr:.2f} in)")
