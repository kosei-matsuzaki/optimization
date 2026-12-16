"""Balance checks on the static deck: padding of content inside each tinted box (left/right/top/bottom),
gaps between sibling boxes, and every text run's size / weight / colour outside the chrome."""
import sys
from collections import Counter
from pptx import Presentation
from PIL import ImageFont
F = "/System/Library/Fonts/Supplemental/"
EMU = 914400
def tw(text, size, bold):
    f = ImageFont.truetype(F + ("Arial Bold.ttf" if bold else "Arial.ttf"), int(size * 10))
    return f.getlength(text) / 720
prs = Presentation(sys.argv[1])
sizes = Counter()
for n, s in enumerate(prs.slides, 1):
    out = []
    shp = list(s.shapes)
    boxes = [sh for sh in shp if sh.shape_type == 1 and sh.fill.type == 1 and not sh.has_text_frame or
             (sh.shape_type == 1 and sh.fill.type == 1 and not sh.text_frame.text.strip())]
    def geo(sh): return [(v or 0) / EMU for v in (sh.left, sh.top, sh.width, sh.height)]
    items = []
    for sh in shp:
        if sh in boxes or sh.name in ("chrome", "source"):
            continue
        l, t, w, h = geo(sh)
        if sh.shape_type == 13:
            items.append(("pic", sh.name, l, t, l + w, t + h))
        elif sh.has_text_frame and sh.text_frame.text.strip():
            tf = sh.text_frame
            ws = []; hs = 0
            for p in tf.paragraphs:
                runs = [r for r in p.runs if r.text]
                if not runs: continue
                sz = max(r.font.size.pt if r.font.size else 18 for r in runs)
                wd = sum(tw(r.text, r.font.size.pt if r.font.size else 18, r.font.bold) for r in runs)
                nl = max(1, int(wd // max(w, 0.1)) + 1) if tf.word_wrap and wd > w else 1
                ws.append(min(wd, w)); hs += nl * sz * 1.2 / 72
                for r in runs:
                    sizes[(r.font.size.pt if r.font.size else None, bool(r.font.bold))] += 1
                    if r.font.size and r.font.size.pt < 16:
                        out.append(f"  small text {r.font.size.pt:.0f} pt: '{r.text[:40]}'")
            cw = max(ws) if ws else 0
            al = tf.paragraphs[0].alignment
            x0 = l if al in (None, 1) else (l + (w - cw) / 2 if al == 2 else l + w - cw)
            anc = tf.vertical_anchor
            y0 = t if anc in (None, 1) else (t + (h - hs) / 2 if anc == 3 else t + h - hs)
            items.append(("txt", tf.text[:22].replace("\n", " "), x0, y0, x0 + cw, y0 + hs))
    for b in boxes:
        bl, bt, bw, bh = geo(b); br, bb = bl + bw, bt + bh
        inside = [it for it in items if it[2] >= bl - 0.02 and it[4] <= br + 0.02 and it[3] >= bt - 0.02 and it[5] <= bb + 0.05]
        if not inside:
            continue
        L = min(i[2] for i in inside) - bl; R = br - max(i[4] for i in inside)
        T = min(i[3] for i in inside) - bt; B = bb - max(i[5] for i in inside)
        flag = []
        if min(L, R) < 0.12: flag.append("tight sides")
        if min(T, B) < 0.08: flag.append("tight top/bottom")
        if abs(T - B) > 0.25 and bh < 2.5: flag.append("top and bottom differ")
        if flag:
            out.append(f"  box at ({bl:.2f},{bt:.2f}) {bw:.2f}x{bh:.2f}: L {L:.2f} R {R:.2f} T {T:.2f} B {B:.2f} -> {', '.join(flag)}  [{inside[0][1]}]")
    # gaps between boxes in a row or a column
    for i, a in enumerate(boxes):
        al, at, aw, ah = geo(a)
        for b in boxes[i + 1:]:
            bl, bt, bw, bh = geo(b)
            if abs(at - bt) < 0.02 and abs(ah - bh) < 0.02:
                g = abs(bl - (al + aw)) if bl > al else abs(al - (bl + bw))
                if g < 0.15: out.append(f"  boxes side by side with a {g:.2f} in gap")
            if abs(al - bl) < 0.02 and abs(aw - bw) < 0.02:
                g = bt - (at + ah) if bt > at else at - (bt + bh)
                if 0 <= g < 0.1: out.append(f"  boxes stacked with a {g:.2f} in gap")
    if out:
        print(f"slide {n}"); print("\n".join(sorted(set(out))))
print("sizes used:", sorted(sizes.items(), key=lambda kv: -kv[1]))
