"""Check every text box and picture of the static deck: wrapped or overflowing text, shapes past the slide or
its side margins, and left/right/top edges that almost (but not quite) line up."""
import sys
from pptx import Presentation
from pptx.util import Emu
from PIL import ImageFont
F = "/System/Library/Fonts/Supplemental/"
FONTS = {(False,): F + "Arial.ttf", (True,): F + "Arial Bold.ttf"}
EMU = 914400
prs = Presentation(sys.argv[1]); SW, SH = prs.slide_width / EMU, prs.slide_height / EMU
def width_in(text, size, bold):
    f = ImageFont.truetype(FONTS[(bool(bold),)], int(size * 10))
    return f.getlength(text) / 10 / 72
for n, s in enumerate(prs.slides, 1):
    out = []
    boxes = []
    for sh in s.shapes:
        l, t, w, h = [(v or 0) / EMU for v in (sh.left, sh.top, sh.width, sh.height)]
        if sh.shape_type == 13:                        # picture
            boxes.append(("pic", sh.name, l, t, w, h))
            if l < -0.01 or t < -0.01 or l + w > SW + 0.01 or t + h > SH + 0.01:
                out.append(f"  picture off the slide: {sh.name} l={l:.2f} t={t:.2f} r={l+w:.2f} b={t+h:.2f}")
            continue
        if not sh.has_text_frame or not sh.text_frame.text.strip():
            continue
        tf = sh.text_frame
        lines = 0; maxw = 0; lh = 0
        for p in tf.paragraphs:
            runs = [r for r in p.runs if r.text]
            if not runs:
                continue
            size = max((r.font.size.pt if r.font.size else 18) for r in runs)
            wid = sum(width_in(r.text, r.font.size.pt if r.font.size else 18, r.font.bold) for r in runs)
            avail = w - (tf.margin_left + tf.margin_right) / EMU
            nl = 1 if wid <= avail or not tf.word_wrap else int(wid // max(avail, 0.1)) + 1
            lines += nl; maxw = max(maxw, wid); lh += nl * size * 1.2 / 72
            if tf.word_wrap is not False and wid > avail and nl > 1 and len(p.text) < 40:
                out.append(f"  wraps ({nl} lines): '{p.text[:50]}' needs {wid:.2f} in, box {avail:.2f}")
            if tf.word_wrap is False and wid > avail + 0.02:
                out.append(f"  sticks out of its box: '{p.text[:50]}' {wid:.2f} > {avail:.2f}")
        if lh > h + 0.08 and h > 0.05:
            out.append(f"  taller than its box: '{tf.text[:40]}' {lh:.2f} > {h:.2f}")
        boxes.append(("txt", tf.text[:25].replace("\n", " "), l, t, w, h))
        if l + min(w, maxw) > SW - 0.3 or l < 0.3:
            out.append(f"  near the slide edge: '{tf.text[:30]}' l={l:.2f} r={l+min(w,maxw):.2f}")
    # near misses of left edges between pictures and text
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if a[0] == b[0] == "txt":
                continue
            d = abs(a[2] - b[2])
            if 0.03 < d < 0.2:
                out.append(f"  left edges nearly aligned ({d:.2f} in): {a[0]} '{a[1]}' and {b[0]} '{b[1]}'")
    if out:
        print(f"slide {n}"); print("\n".join(out))
