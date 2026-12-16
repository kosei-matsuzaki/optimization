"""Group-level alignment: render each page, merge nearby ink into groups (a figure with its title and key),
and report how the groups sit against each other and the slide: rows whose tops/bottoms/centres almost
match, columns whose left edges almost match, unequal gaps in a row, and the body block off-centre.
Writes an overlay image per page with the group boxes for a visual check."""
import sys, glob, os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

DPI = 60
def groups(path):
    im = Image.open(path).convert("L"); a = np.array(im)
    H, W = a.shape
    top, bot = int(1.62 * DPI), int(6.75 * DPI)            # below the headline, above the footer
    ink = a < 235
    ink[:top] = False; ink[bot:] = False
    lab, n = ndimage.label(ndimage.binary_dilation(ink, iterations=int(0.22 * DPI)))
    out = []
    for sl in ndimage.find_objects(lab):
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        if (x1 - x0) * (y1 - y0) < (0.3 * DPI) ** 2:
            continue
        d = int(0.22 * DPI)
        out.append([(x0 + d) / DPI, (y0 + d) / DPI, (x1 - d) / DPI, (y1 - d) / DPI])
    return im, out

def report(n, G):
    msg = []
    if not G:
        return msg
    L, R = min(g[0] for g in G), max(g[2] for g in G)
    if abs((L - 0.65) - (12.68 - R)) > 0.3 and (R - L) < 11.5:
        msg.append(f"  body off-centre: left margin {L - 0.65:.2f}, right margin {12.68 - R:.2f}")
    for i, a in enumerate(G):
        for b in G[i + 1:]:
            ov = min(a[3], b[3]) - max(a[1], b[1])
            if ov > 0.3:                                     # same row
                for k, nm in ((1, "tops"), (3, "bottoms")):
                    d = abs(a[k] - b[k])
                    if 0.04 < d < 0.2:
                        msg.append(f"  {nm} nearly level ({d:.2f} in): x {a[0]:.1f} and x {b[0]:.1f}")
            ovx = min(a[2], b[2]) - max(a[0], b[0])
            if ovx > 0.3:                                    # same column
                for k, nm in ((0, "left edges"), (2, "right edges")):
                    d = abs(a[k] - b[k])
                    if 0.04 < d < 0.2:
                        msg.append(f"  {nm} nearly aligned ({d:.2f} in): y {a[1]:.1f} and y {b[1]:.1f}")
                ca, cb = (a[0] + a[2]) / 2, (b[0] + b[2]) / 2
                if 0.04 < abs(ca - cb) < 0.2:
                    msg.append(f"  centres nearly aligned ({abs(ca-cb):.2f} in): y {a[1]:.1f} and y {b[1]:.1f}")
    # equal gaps in a row of three or more
    rows = []
    for g in sorted(G, key=lambda g: g[0]):
        for r in rows:
            if min(r[0][3], g[3]) - max(r[0][1], g[1]) > 0.5 * min(r[0][3] - r[0][1], g[3] - g[1]):
                r.append(g); break
        else:
            rows.append([g])
    for r in rows:
        if len(r) >= 3:
            gaps = [b[0] - a[2] for a, b in zip(r, r[1:])]
            if max(gaps) - min(gaps) > 0.2:
                msg.append("  unequal gaps in a row: " + ", ".join(f"{g:.2f}" for g in gaps))
    return msg

if __name__ == "__main__":
    pdf, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    os.system(f"pdftoppm -r {DPI} -png {pdf} {outdir}/p")
    for f in sorted(glob.glob(f"{outdir}/p-*.png")):
        n = int(f[-6:-4])
        im, G = groups(f)
        m = report(n, G)
        if m:
            print(f"slide {n}"); print("\n".join(sorted(set(m))))
        d = ImageDraw.Draw(im.convert("RGB"))
        im = im.convert("RGB"); d = ImageDraw.Draw(im)
        for g in G:
            d.rectangle([g[0] * DPI, g[1] * DPI, g[2] * DPI, g[3] * DPI], outline=(220, 0, 0), width=2)
        for x in (0.65, 12.68, 13.333 / 2):
            d.line([x * DPI, 0, x * DPI, im.height], fill=(0, 160, 0), width=1)
        im.save(f.replace("/p-", "/o-"))
