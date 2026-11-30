"""Smallest printed lettering of the three supplement figures (S1-S3).

The printed width of a figure is the width expression of its \\includegraphics in supp.tex evaluated against the layout (\\textwidth
or \\columnwidth of the elsarticle 5p class: 522 pt and 253 pt). The smallest text inside the figure PDF is scaled by the same factor
and compared with 7 pt.

    python supp_legibility.py
"""
import os
import re

import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
WIDTH_IN = {"textwidth": 522.0 / 72.0, "columnwidth": 253.0 / 72.0}
tex = open(os.path.join(HERE, "supp.tex"), encoding="utf-8").read()
placed = re.findall(r"\\includegraphics\[width=([.\d]*)\\(textwidth|columnwidth)\]\{([^}]+)\}", tex)
bad = 0
for frac, unit, name in placed:
    f = float(frac) if frac else 1.0
    printed = WIDTH_IN[unit] * f
    pg = pymupdf.open(os.path.join(HERE, "figures", name))[0]
    scale = printed / (pg.rect.width / 72.0)
    sizes = [s["size"] * scale for b in pg.get_text("dict")["blocks"] if "lines" in b
             for l in b["lines"] for s in l["spans"] if s["text"].strip()]
    mn = min(sizes)
    bad += mn < 7.0
    print(f"{name:34} printed {printed:5.2f} in  scale {scale:4.2f}  min {mn:5.2f} pt"
          f"{'  <-- under 7 pt' if mn < 7.0 else ''}")
print(f"{bad} of {len(placed)} supplement figures under 7 pt")
