"""Measure how far each slide's body must move to sit in the middle of the space between the
headline and the source line (or the page number), and write center_offsets.json.

  python3 center.py      # builds with --nocenter, renders, measures, writes the offsets

build_deck.py then shifts every shape except the header, headline, page number and source line.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pptx import Presentation

HERE = Path(__file__).resolve().parent
RENDER = HERE / "render"
DPI = 60
TOP = 1.45                 # inches: just below a one-line headline
BOTTOM_SRC = 6.45          # just above the source line
BOTTOM_NONE = 6.85         # just above the page number

subprocess.run([sys.executable, "build_deck.py", "--static", "--nocenter"], cwd=HERE, check=True)
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "20261204_static.pptx"], cwd=RENDER,
               check=True, capture_output=True)
tmp = RENDER / "measure"
tmp.mkdir(exist_ok=True)
for f in tmp.glob("*.png"):
    f.unlink()
subprocess.run(["pdftoppm", "-r", str(DPI), "-png", "20261204_static.pdf", str(tmp / "m")], cwd=RENDER,
               check=True)
prs = Presentation(str(RENDER / "20261204_static.pptx"))
offsets = {}
for k, (slide, png) in enumerate(zip(prs.slides, sorted(tmp.glob("m-*.png")))):
    if k == 0:                                     # title slide has its own layout
        continue
    srcs = [sh.top / 914400 for sh in slide.shapes if sh.name == "source"]
    bottom = min(srcs) - 0.1 if srcs else BOTTOM_NONE
    subs = [(sh.top + sh.height) / 914400 for sh in slide.shapes if sh.name == "subhead"]
    top = max(subs) + 0.05 if subs else TOP        # a fixed sub-heading: centre the body below it
    a = np.asarray(Image.open(png).convert("L"))
    y0, y1 = int(top * DPI), int(bottom * DPI)
    rows = np.where((a[y0:y1] < 245).any(axis=1))[0]
    if len(rows) == 0:
        continue
    ink_top, ink_bot = (y0 + rows[0]) / DPI, (y0 + rows[-1]) / DPI
    dy = round((top + bottom) / 2 - (ink_top + ink_bot) / 2, 3)
    if abs(dy) >= 0.04:
        offsets[str(k)] = dy
(HERE / "center_offsets.json").write_text(json.dumps(offsets, indent=1))
print(json.dumps(offsets))
