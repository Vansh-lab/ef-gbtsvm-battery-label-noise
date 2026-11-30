"""Scan every page for text that overlaps other text.

Spans (including the text inside vector figures, which is real text in the PDF) are
compared pairwise on each page. Two spans from different lines that share more than 25
per cent of the smaller box are reported. The boxes are axis-aligned, so rotated tick labels and
subscripts can be reported although the text does not overlap: on the shipped paper the script
lists 11 such pairs (Fig. 3 and the 45-degree tick labels of Fig. 5), which are known false
positives, and exits with status 1. Any other hit needs a look at the page.
"""
import sys

import pymupdf

doc = pymupdf.open("main.pdf")
total = 0
for pno, page in enumerate(doc, 1):
    spans = []
    for b in page.get_text("dict")["blocks"]:
        if "lines" not in b:
            continue
        for li, l in enumerate(b["lines"]):
            for s in l["spans"]:
                if s["text"].strip():
                    spans.append((pymupdf.Rect(s["bbox"]), s["text"].strip(), id(l)))
    hits = []
    for i in range(len(spans)):
        ri, ti, li_ = spans[i]
        for j in range(i + 1, len(spans)):
            rj, tj, lj = spans[j]
            if li_ == lj:
                continue
            inter = ri & rj
            if inter.is_empty:
                continue
            a = inter.width * inter.height
            small = min(ri.width * ri.height, rj.width * rj.height)
            if small > 0 and a / small > 0.25:
                hits.append((round(100 * a / small), ti[:24], tj[:24]))
    if hits:
        total += len(hits)
        print(f"p{pno}: {len(hits)} overlapping text pair(s)")
        for h in hits[:6]:
            print(f"     {h[0]:3d}%  {h[1]!r}  x  {h[2]!r}")
print(f"\ntotal overlapping text pairs: {total}")
sys.exit(0 if total == 0 else 1)
