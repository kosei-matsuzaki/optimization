"""Build the 2026-12-04 survey-seminar deck (輪講) with python-pptx.

Visual-first redesign: one figure, animation or native diagram per slide; text is a short
sentence headline plus a few labels. See DESIGN.md for the rules and their sources.

  figures:                          python3 figs.py && python3 anim.py
  deck with animated GIFs:          python3 build_deck.py            -> ../20261204.pptx
  deck with last frames (for PDF):  python3 build_deck.py --static   -> render/20261204_static.pptx
"""
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

STATIC = "--static" in sys.argv
NOCENTER = "--nocenter" in sys.argv      # build without vertical centring (used by center.py to measure)
HERE = Path(__file__).resolve().parent
FIG = HERE / "figs"
FONT = "Arial"
I = Inches

# ── colours ────────────────────────────────────────────────────────────────
INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x59, 0x59, 0x59)
FOOT = RGBColor(0x76, 0x76, 0x76)
FAINT = RGBColor(0xA6, 0xA6, 0xA6)
LINE = RGBColor(0xBF, 0xBF, 0xBF)
BLUE = RGBColor(0x00, 0x72, 0xB2)
VERM = RGBColor(0xD5, 0x5E, 0x00)
HYB = RGBColor(0x59, 0x59, 0x59)
TINT = RGBColor(0xF5, 0xF7, 0xF9)
BORDER = RGBColor(0xDD, 0xE3, 0xE9)       # thin edge on tinted boxes
TINT_ES = RGBColor(0xE6, 0xF1, 0xF8)
TINT_DE = RGBColor(0xFB, 0xEE, 0xE5)
TINT_DARK = RGBColor(0xE8, 0xEC, 0xF0)    # a second neutral tint, for a group that is neither ES nor DE
TAKE_T = I(5.75)         # the slide's closing claim
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

# ── geometry / type scale ──────────────────────────────────────────────────
SW, SH = I(13.333), I(7.5)
MX = I(0.65)
CW = SW - 2 * MX
HEAD_T = I(0.78)
BODY_T = I(1.7)
NAV_T = I(0.2)           # section header (table of contents) on every slide
NAV = ["Background", "CMA-ES", "DE", "Combination", "Effects of combining", "Summary"]
FOOT_T = I(7.0)
SRC_T = I(6.55)
T_TITLE, T_BIG, T_HEAD, T_BODY, T_SEC, T_SMALL = 44, 36, 30, 22, 18, 14
T_FOOT = 11                # references at the foot of a slide (the full list is at the end)

prs = Presentation()
prs.slide_width, prs.slide_height = SW, SH
BLANK = prs.slide_layouts[6]
_PAGE = 0
SECTION = "Introduction"


def slide():
    global _PAGE
    _PAGE += 1
    return prs.slides.add_slide(BLANK)


# ── text ───────────────────────────────────────────────────────────────────
def _run(r, o, size, bold, color):
    r.font.size = Pt(o.get("size", size)); r.font.bold = o.get("bold", bold)
    r.font.name = FONT; r.font.color.rgb = o.get("color", color)
    if o.get("base"):
        r.font._element.set("baseline", str(o["base"]))


def text(s, l, t, w, h, content, size=T_BODY, bold=False, color=INK,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, gap=10, spacing=1.05):
    tb = s.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame
    tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = content if isinstance(content, list) else [content]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.line_spacing = spacing
        pg = gap
        if isinstance(para, dict):
            pg = para.get("gap", gap); para = para["runs"]
        if i:
            p.space_before = Pt(pg)
        runs = [(para, {})] if isinstance(para, str) else para
        for t_, o in runs:
            r = p.add_run(); r.text = t_
            _run(r, o, size, bold, color)
    return tb


def B(t, color=INK, **kw):
    return (t, dict(bold=True, color=color, **kw))


def R(t, color=INK, **kw):
    return (t, dict(color=color, **kw))


def SUP(t, color=INK, **kw):
    return (t, dict(color=color, base=30000, **kw))


def SUB(t, color=INK, **kw):
    return (t, dict(color=color, base=-25000, **kw))


def label(s, cx, top, w, content, size=T_SEC, color=INK, bold=False, h=I(0.6)):
    return text(s, int(cx) - int(w) // 2, top, w, h, content, size=size, color=color, bold=bold,
                align=PP_ALIGN.CENTER)


# ── shapes ─────────────────────────────────────────────────────────────────
def _flat(sp):
    sp.shadow.inherit = False
    spPr = sp._element.spPr
    if spPr.find(qn("a:effectLst")) is None:
        spPr.append(spPr.makeelement(qn("a:effectLst"), {}))
    style = sp._element.find(qn("p:style"))
    if style is not None and style.find(qn("a:effectRef")) is not None:
        style.find(qn("a:effectRef")).set("idx", "0")


def shape(s, kind, l, t, w, h, fill=TINT, line=None, lw=2.0, radius=0.12):
    sp = s.shapes.add_shape(kind, l, t, w, h)
    if kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        sp.adjustments[0] = min(0.5, int(I(radius)) / min(int(w), int(h)))
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid(); sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line; sp.line.width = Pt(lw)
    _flat(sp)
    return sp


def box(s, l, t, w, h, fill=TINT, line=None, lw=2.0):
    if line is None and fill == TINT:          # tinted boxes get a thin edge
        line, lw = BORDER, 1.0
    return shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, l, t, w, h, fill, line, lw)


def node(s, l, t, w, h, content, fill=TINT, line=None, size=T_BODY, color=INK, bold=True):
    box(s, l, t, w, h, fill=fill, line=line)
    if isinstance(content, str):          # "a\nb" -> separate centred paragraphs
        content = [{"runs": [(ln, {})], "gap": 0} for ln in content.split("\n")]
    text(s, l + I(0.12), t, w - I(0.24), h, content, size=size, color=color, bold=bold,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def arrow(s, x1, y1, x2, y2, color=MUTED, weight=3.0):
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
    ln.line.color.rgb = color; ln.line.width = Pt(weight)
    el = ln.line._get_or_add_ln()
    el.append(el.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return ln


def picture(s, name, l, t, w=None, h=None):
    if STATIC and name.endswith(".gif"):
        name = name[:-4] + ".png"
    kw = {}
    if w is not None:
        kw["width"] = w
    if h is not None:
        kw["height"] = h
    return s.shapes.add_picture(str(FIG / name), l, t, **kw)


def picture_fit(s, name, l, t, maxw, maxh):
    """Largest size that fits a maxw x maxh box, centred horizontally in it."""
    from PIL import Image
    iw, ih = Image.open(FIG / name).size
    scale = min(int(maxw) / iw, int(maxh) / ih)
    w, h = int(iw * scale), int(ih * scale)
    return s.shapes.add_picture(str(FIG / name), int(l) + (int(maxw) - w) // 2, t, width=w, height=h)


def picture_centered(s, name, cx, t, w=None, h=None):
    pic = picture(s, name, 0, t, w=w, h=h)
    pic.left = int(cx) - pic.width // 2
    return pic


def fade(pic, amount=30000):
    blip = pic._element.find(".//" + qn("a:blip"))
    blip.append(blip.makeelement(qn("a:alphaModFix"), {"amt": str(amount)}))


def math(s, tex, l, t, size=T_SEC, color=INK, anchor="left", cy=False):
    """Maths on the slide in the figures' font: rendered once as a cropped PNG at native size."""
    import hashlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["mathtext.fontset"] = "cm"
    rgb = "#%02X%02X%02X" % (color[0], color[1], color[2])
    key = hashlib.md5(f"{tex}|{size}|{rgb}".encode()).hexdigest()[:10]
    path = FIG / f"m_{key}.png"
    if not path.exists():
        dpi = 220
        fig = plt.figure(figsize=(8, 1.5)); fig.patch.set_alpha(0)
        fig.text(0.5, 0.5, f"${tex}$", ha="center", va="center", fontsize=size, color=rgb)
        fig.savefig(path, dpi=dpi, transparent=True)
        plt.close(fig)
        from PIL import Image
        im = Image.open(path); bb = im.getchannel("A").getbbox()
        im.crop((bb[0] - 3, bb[1] - 3, bb[2] + 3, bb[3] + 3)).save(path, dpi=(dpi, dpi))
    pic = s.shapes.add_picture(str(path), 0, 0)
    pic.left = int(l) - (pic.width if anchor == "right" else pic.width // 2 if anchor == "center" else 0)
    pic.top = int(t) - pic.height // 2 if cy else int(t)
    return pic


def eq(s, name, cx, cy):
    pic = s.shapes.add_picture(str(FIG / f"{name}.png"), 0, 0)
    pic.left = int(cx) - pic.width // 2
    pic.top = int(cy) - pic.height // 2
    return pic


def card(s, x, top, w, h, icon, paras, icon_w=I(2.3)):
    """Tinted card with a pictogram centred at the top and left-aligned text below it."""
    box(s, x, top, w, h, fill=TINT)
    picture_fit(s, icon, x + I(0.3), top + I(0.25), w - I(0.6), I(1.15))
    ty = top + I(0.25) + I(1.15) + I(0.2)
    if len(paras) == 2 and isinstance(paras[1], dict):      # title, then body: the body starts on one line
        text(s, x + I(0.3), ty, w - I(0.6), I(0.45), [paras[0]])
        text(s, x + I(0.3), ty + I(0.55), w - I(0.6), top + h - ty - I(0.75), [paras[1]], spacing=0.95)
    else:
        text(s, x + I(0.3), ty, w - I(0.6), top + h - ty - I(0.2), paras)


# ── chrome ─────────────────────────────────────────────────────────────────
def text_width(t, size, bold=False):
    """Width in inches of one line of Arial at `size` pt."""
    from PIL import ImageFont
    f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
                           int(size * 10))
    return f.getlength(t) / 10 / 72


def nav(s, current):
    """Table of contents across the top; the current section is bold and marked below."""
    # labels at their measured (bold) widths with equal gaps, the last one ending at the right margin;
    # the bar under the current section is as wide as its label
    tw = [int(I(text_width(n, T_SMALL, True))) for n in NAV]
    gap = (CW - sum(tw)) // (len(NAV) - 1)
    y_line = NAV_T + I(0.36)
    line_ = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, MX, y_line, MX + CW, y_line)
    line_.line.color.rgb = LINE; line_.line.width = Pt(1)
    x = MX
    for k, (name, w) in enumerate(zip(NAV, tw)):
        on = k == current
        text(s, x, NAV_T, w + I(0.1), I(0.3), name, size=T_SMALL, bold=on,
             color=INK if on else FOOT).text_frame.word_wrap = False
        if on:
            box(s, x, y_line - I(0.03), w, I(0.06), fill=INK)
        x += w + gap


PAGE_BOXES = []                               # (page-number text box, page) of the main flow


def section_index():
    return NAV.index(SECTION) if SECTION in NAV else len(NAV) - 1


def content(headline, note):
    s = slide()
    nav(s, section_index())
    s._headline = text(s, MX, HEAD_T, CW, I(0.9), headline, size=T_HEAD, bold=True, spacing=1.0)
    if not APPENDIX:                          # "n/total" in the main flow, filled in once the total is known
        PAGE_BOXES.append((text(s, SW - MX - I(1.5), FOOT_T, I(1.5), I(0.3), str(_PAGE), size=T_SMALL,
                                color=FOOT, align=PP_ALIGN.RIGHT), _PAGE))
    s.notes_slide.notes_text_frame.text = note
    for sh in s.shapes:                       # nav, headline and page number stay put when centring
        sh.name = "chrome"
    return s


def callout(s, l, t, w, h, runs, tip):
    """Speech bubble whose tail points at tip=(x, y). Used for the few notes a slide still needs."""
    sp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGULAR_CALLOUT, l, t, w, h)
    cx, cy = int(l) + int(w) / 2, int(t) + int(h) / 2
    sp.adjustments[0] = (int(tip[0]) - cx) / int(w)
    sp.adjustments[1] = (int(tip[1]) - cy) / int(h)
    sp.fill.solid(); sp.fill.fore_color.rgb = WHITE
    sp.line.color.rgb = MUTED; sp.line.width = Pt(1.5)
    _flat(sp)
    if isinstance(runs, list) and runs and isinstance(runs[0], list):       # several lines
        paras = [{"runs": r, "gap": 2} for r in runs]
    else:
        paras = [runs if isinstance(runs, list) else [R(runs)]]
    text(s, l + I(0.15), t, w - I(0.3), h, paras, size=T_SEC, anchor=MSO_ANCHOR.MIDDLE)
    return sp


def method_head(s, name, who, col):
    p = s._headline.text_frame.paragraphs[0]
    p.runs[0].text = name
    p.runs[0].font.color.rgb = col
    r = p.add_run(); r.text = f"  ({who})"; _run(r, {}, T_BODY, False, MUTED)


def subhead(s, runs):
    """The focus of one page of a method, under the fixed "Name (Author, year)" headline. It stays at the same
    height on every such page: not moved by the vertical centring, which centres the body below it."""
    tb = text(s, MX, BODY_T - I(0.05), CW, I(0.42), [runs], size=T_BODY - 1)
    tb.name = "subhead"
    return tb


def full_name(s, text_):
    """The full name of an abbreviated method, small and grey under the headline, on the page that introduces it."""
    tb = text(s, MX, HEAD_T + I(0.52), CW, I(0.34), text_, size=T_SEC, color=MUTED)
    tb.name = "chrome"


def method_strip(s, name, who, img, keys, col, note=None):
    """A page of a method's step-by-step strip. Every page keeps the method's headline; the strip is drawn at
    the slide's full width so the steps beside the enlarged one can run off the edges."""
    method_head(s, name, who, col)
    source(s, keys, note, headline=False)
    bottom = I(7.27 - 2 * 0.18 - 0.1)       # above a two-line source, the same on every strip page, so the
    pic = s.shapes.add_picture(str(FIG / img), 0, 0, width=SW)   # ring and card sit still across methods
    pic.top = (BODY_T - I(0.05) + bottom - pic.height) // 2
    pic.name = "chrome"                      # same place on every page of the strip, not re-centred per slide
    tree = s.shapes._spTree                  # the strip is opaque white, so it goes behind every other shape
    tree.remove(pic._element); tree.insert(2, pic._element)


def method_intro(s, name, who, img, keys, col=INK, maxh=I(4.85), note=None):
    """First slide of a method: headline = name (author, year); the figure fills the body."""
    method_head(s, name, who, col)
    top = BODY_T - I(0.05)
    pic = picture_fit(s, img, MX, top, CW, maxh - (I(0.7) if note else 0))   # a setup note goes under the figure
    pic.left = (SW - pic.width) // 2
    source(s, keys, note, headline=False)
    return pic


def takeaway(s, runs):
    text(s, MX, TAKE_T, CW, I(0.6), [runs if isinstance(runs, list) else [B(runs)]])


REFS = {
    "loshchilov": "I. Loshchilov and F. Hutter, arXiv 1604.07269, 2016.",
    "hornby": "G. S. Hornby et al., Evol. Comput. 19(1), 2011.",
    "salimans": "T. Salimans et al., arXiv 1703.03864, 2017.",
    "rice": "J. R. Rice, Advances in Computers 15, 1976.",
    "storn": "R. Storn and K. Price, J. Glob. Optim. 11(4), 1997.",
    "tanabe2013": "R. Tanabe and A. Fukunaga, IEEE CEC, 2013.",
    "tanabe2014": "R. Tanabe and A. Fukunaga, IEEE CEC, 2014.",
    "hansen2001": "N. Hansen and A. Ostermeier, Evol. Comput. 9(2), 2001.",
    "hansen2016": "N. Hansen, arXiv 1604.00772, 2016.",
    "coco": "N. Hansen et al., Optim. Methods Softw. 36(1), 2021.",
    "wang2011": "Y. Wang et al., IEEE TEVC 15(1), 2011.",
    "peng2010": "F. Peng et al., IEEE TEVC 14(5), 2010.",
    "zhang2018": "G. Zhang and Y. Shi, IEEE CEC, 2018.",
    "qin2009": "A. K. Qin et al., IEEE TEVC 13(2), 2009.",
    "vrugt2009": "J. A. Vrugt et al., IEEE TEVC 13(2), 2009.",
    "latorre2010": "A. LaTorre et al., GECCO Companion, 2010.",
    "thierens": "D. Thierens, GECCO, 2005.",
    "fialho": "Á. Fialho et al., Ann. Math. Artif. Intell. 60, 2010.",
    "mohamed": "A. W. Mohamed et al., IEEE CEC, 2017.",
    "kumar": "A. Kumar et al., IEEE CEC, 2017.",
    "sallam": "K. M. Sallam et al., IEEE CEC, 2020.",
    "bujok": "P. Bujok and P. Kolenovský, IEEE CEC, 2022.",
    "biedrzycki": "R. Biedrzycki, Evol. Comput. 34(2), 2026.",
    "stanovov2024": "V. Stanovov and E. Semenkin, IEEE CEC, 2024.",
    "stanovov2021": "V. Stanovov et al., IEEE CEC, 2021.",
    "biedrzycki2024": "R. Biedrzycki, Swarm Evol. Comput. 89, 2024.",
    "chauhan2024": "D. Chauhan et al., arXiv 2409.15994, 2024.",
    "guo2024": "H. Guo et al., IEEE TSMC 54(7), 2024.",
    "tao2026": "S. Tao et al., arXiv 2603.27089, 2026.",
    "kennedy1995": "J. Kennedy and R. Eberhart, Proc. IEEE ICNN, 1995.",
    "holland1975": "J. H. Holland, Univ. Michigan Press, 1975.",
    # added 2026-12-01 with the restructure (verified by the coordinator)
    "guo2015sps": "S.-M. Guo et al., IEEE TEVC 19(5), 2015.",
    "auger2005": "A. Auger and N. Hansen, IEEE CEC, 2005.",
    "hansen2009bbob": "N. Hansen et al., INRIA RR-6829, 2009.",
    "talbi2002": "E.-G. Talbi, J. Heuristics 8(5), 2002.",
    "guo2015eig": "S.-M. Guo and C.-C. Yang, IEEE TEVC 19(1), 2015.",
    "wang2014cobide": "Y. Wang et al., Appl. Soft Comput. 18, 2014.",
}
ORDER = []                                  # keys in order of first citation
REF_SHOWN = []                              # keys listed on the References slide


def cite(key):
    """Number of a reference, assigned on first use."""
    if key not in ORDER:
        ORDER.append(key)
    return ORDER.index(key) + 1


def mark(keys):
    return "[" + ", ".join(str(n) for n in sorted(cite(k) for k in keys)) + "]"


def source(s, keys=None, note=None, headline=True):
    """Footer with "[n] Author, venue, year." for each key; a small [n] marker after the headline."""
    if isinstance(keys, str):               # plain note, no reference
        keys, note = None, keys
    keys = keys or []
    parts = [f"[{cite(k)}] {REFS[k]}" for k in keys]
    if note and note.startswith("*"):          # a footnote to a mark on the slide stays in the footer
        parts.append(note)
    elif note:                                 # what the figure shows: placed under the figure (fig_notes)
        s._fig_note = note
    if keys and headline and getattr(s, "_headline", None) is not None:
        p = s._headline.text_frame.paragraphs[0]
        r = p.add_run(); r.text = " " + mark(keys)
        _run(r, dict(base=30000), 20, False, MUTED)
    if not parts:
        return
    # small, at the bottom beside the page number; more than four go into two columns
    lh, bottom, width = I(0.18), I(7.27), CW - I(1.0)
    cols = [parts] if len(parts) <= 4 else [parts[:(len(parts) + 1) // 2], parts[(len(parts) + 1) // 2:]]
    rows = max(len(c) for c in cols)
    cw = width if len(cols) == 1 else (width - I(0.3)) // 2
    for k, col in enumerate(cols):
        tb = text(s, MX + k * (cw + I(0.3)), bottom - rows * lh, cw, rows * lh, col, size=T_FOOT, color=MUTED,
                  gap=0, spacing=1.0)
        tb.name = "source"


def _old_source(s, runs):
    tb = text(s, MX, SRC_T, CW, I(0.35), [runs if isinstance(runs, list) else [R(runs, MUTED)]],
              size=T_SMALL, color=MUTED)
    tb.name = "source"


# ══════════════════════════════════════════════════════════════════════════
# Slides
# ══════════════════════════════════════════════════════════════════════════
APPENDIX = False


def sec(name):
    """Start a section: a contents page with this section lit comes first (not in the appendix, where the
    header only shows which chapter a slide belongs to)."""
    global SECTION
    if name in NAV and name != SECTION and not APPENDIX:
        s_toc(NAV.index(name))
    SECTION = name


def title_slide():
    s = slide()
    text(s, MX, I(1.75), I(11.5), I(0.5), "Survey seminar, December 4, 2026", size=T_SEC, color=MUTED)
    text(s, MX, I(2.25), CW, I(2.6),
         "A Survey of Combining\nEvolutionary Algorithms within One Run\nfor Black-Box Optimization",
         size=T_TITLE, bold=True, spacing=1.0)
    text(s, MX, I(5.4), I(11), I(0.9),
         ["Kosei Matsuzaki", "M1, Iba Laboratory, The University of Tokyo"],
         size=T_SEC, color=MUTED, gap=4)
    s.notes_slide.notes_text_frame.text = (
        "連続ブラックボックス最適化で、一つの実行の中で複数の進化計算の手法を組み合わせる方法を調べました。"
        "全体を、次の評価をどの手法に配るかという問いで整理します。")


def s_toc(current=0):
    """Contents page at the start of each section, no header bar: the coming section is lit, the rest grey."""
    s = slide()
    t = text(s, MX, HEAD_T, CW, I(0.9), "Contents", size=T_HEAD, bold=True, spacing=1.0)
    t.name = "chrome"
    rows = [("Background", "Black-box optimization and approaches", INK),
            ("CMA-ES", "Covariance learning of a normal distribution", BLUE),
            ("DE", "New points from differences, and its improvements", VERM),
            ("Combination", "Allocation and cooperation among methods", INK),
            ("Effects of combining", "Components removed, solved and lost functions, CEC winners", INK),
            ("Summary", "Main points", INK)]
    if current == 0:
        note = ("今日の内容です。背景では、ブラックボックス最適化と進化計算の仕組みを見たあと、この分野の目的と難しさ、"
                "それに対する研究の三つの方向を見ます。今日の話題はそのうちの組み合わせです。"
                "そのあと、部品になる CMA-ES と DE をそれぞれ説明します。"
                "次に二つを一つの実行の中で組み合わせる方法を、評価の配分と情報のやり取りの二つの面から見ます。"
                "そのあと、組み合わせた部品が本当に効いているかを確かめた研究、関数ごとに解けた関数と落とした関数、競技会の結果を紹介します。"
                "最後にまとめです。まず背景から始めます。")
    else:
        note = {1: "ここから部品になる一つ目の手法、CMA-ES です。"
                   "正規分布を一つ持ち、その形を谷に合わせて学びます。"
                   "1 世代の手順を一つずつ見たあと、実際に走らせた様子を見ます。",
                2: "二つ目の部品、DE です。"
                   "集団の中の点の差を使って新しい点を作ります。"
                   "手順を一つずつ見たあと、設定の選び方の難しさを見ます。"
                   "そのあと、設計の選択肢の例として、パラメータ制御の SHADE と、集団の大きさを変える L-SHADE を紹介します。",
                3: "ここから本題の組み合わせ方です。"
                   "まず二つの手法の得意な地形を比べ、配分と協調という二つの問いを示します。"
                   "どの手法にも共通する配分の仕組みを見たあと、LSHADE-SPACMA と EA4eig を手法ごとに詳しく見て、それぞれの協調の工夫も見ます。"
                   "最後に、テスト関数群 BBOB を紹介し、二つの組み合わせを部品と比べた結果を見ます。",
                4: "組み合わせることの効果を、三つの面から見ます。"
                   "一つ目は、前の章で見た EA4eig の部品を一つずつ外して比べた研究です。"
                   "二つ目は、私たちの BBOB の測定で、組み合わせると解けた関数と落とした関数です。"
                   "三つ目は、競技会の優勝手法の移り変わりです。",
                5: "最後に、背景で立てた問いへの答えをまとめます。"}[current]
    s.notes_slide.notes_text_frame.text = note
    top, rh, gap = BODY_T + I(0.05), I(0.68), I(0.1)
    for k, (nm, what, col) in enumerate(rows):
        y = top + k * (rh + gap)
        lit = k == current
        if lit:
            box(s, MX, y - gap // 2, CW, rh + gap, fill=TINT)
        elif k and k != current + 1:
            ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, MX, y - gap // 2, MX + CW, y - gap // 2)
            ln.line.color.rgb = BORDER; ln.line.width = Pt(1)
        grey = FAINT
        text(s, MX + I(0.3), y, I(0.6), rh, str(k + 1), size=T_BODY, bold=True, color=MUTED if lit else grey,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, MX + I(1.0), y, I(3.6), rh, nm, size=T_BODY, bold=True, color=col if lit else grey,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, MX + I(4.7), y, CW - I(5.0), rh, what, size=T_SEC, color=INK if lit else grey,
             anchor=MSO_ANCHOR.MIDDLE)
    for sh in s.shapes:                       # the same place on every contents page, so the list does not jump
        sh.name = "chrome"


# ── Introduction ───────────────────────────────────────────────────────────
def s_problem():
    sec("Background")
    s = content("Black-box optimization",
                "左は式が分かっている場合です。"
                "微分すれば下る方向が分かるので、勾配降下法で矢印に沿って最適解まで下れます。"
                "右がブラックボックスの場合です。"
                "いくつか点を試しても、分かるのはそれぞれの点の値だけです。"
                "どちらに進めば下るのかは、値を比べて推し量るしかありません。"
                "しかも 1 回の評価には時間がかかるので、むやみに試せません。"
                "こうした問題が実際にどこで出てくるかを、次に三つの例で見ます。")
    picture_centered(s, "blackbox.png", SW // 2, BODY_T - I(0.05), h=I(4.7))

def s_dependence():
    sec("Combination")
    s = content("Strengths of CMA-ES and DE",
                "ここまでの 2 つの手法を、同じ評価回数で走らせて並べました。"
                "行が手法、列が地形で、線は分布の平均または一番良い点が通った道、白い丸が出発点です。良かった方の結果を手法の色で示しています。"
                "斜めに細長い谷では同じ 480 回の評価で、CMA-ES の誤差は 10 のマイナス 13 乗、DE は 10 のマイナス 6 乗でした。"
                "CMA-ES は谷の形を学ぶので、ずっと速く詰められます。"
                "小さな谷がたくさんある地形では、930 回の評価で最適解の近くに入ったのが CMA-ES は 100 回中 28 回、DE は 96 回でした。"
                "この比較では、どちらも 1 世代の点の数をその手法の普通の値にしています。局所解の多い地形では、CMA-ES は pycma の既定の 6 点、DE は 30 点です。"
                "CMA-ES を DE と同じ 30 点にして同じ条件で 100 回走らせると、74 回でした。点を増やすと大きく良くなりますが、DE の 96 回には届きません。"
                "細長い谷の 2 つは、CMA-ES の章の実走と同じ 1 世代 12 点の CMA-ES と、同じ 480 回になるよう 20 点で 24 世代回した DE です。"
                "局所解の多い地形の DE は、付録の DE on many local minima と同じ 30 点の実行です。"
                "補足として、手法を比べる標準のテスト関数群 BBOB の 24 関数でも比べました。中身はこの章の後半で見ます。"
                "COCO の公開データで、10 変数のとき誤差が 10 のマイナス 8 乗に届くまでの評価回数を比べました。"
                "比べたのは、集団を大きくして再スタートする IPOP-CMA-ES と、再スタートを付けた L-SHADE です。"
                "IPOP-CMA-ES が 18 関数、L-SHADE が 5 関数で速く、残りの 1 関数はどちらも届いていません。"
                "どちらか一つでは足りないので、1 回の実行の中で両方を使う方法が出てきました。")
    picture_centered(s, "cma_de_visual.png", SW // 2, BODY_T + I(0.05), h=I(4.1))
    source(s, "Setup: Our runs in 2 variables, 480 evaluations on the valley and 930 on local minima | "
              "Points per generation, CMA-ES 12 and DE 20 on the valley, CMA-ES 6 by default and DE 30 on local minima")

def s_question():
    s = content("So who gets the next evaluation, and based on what?",
                "そこで複数の手法を組み合わせたり選んだりします。"
                "今日はいつ決めるかと何を手がかりにするかでこれを整理します。"
                "表の上から順に話し、途中で組み合わせた部品が本当に効いているかの検証を挟みます。")
    rows = [("fixed split", "before the run", "nothing", "CoDE 2011, HSES 2018"),
            ("adapt during the run", "every generation", "recent success", "SaDE 2009, EA4eig 2022"),
            ("select by features", "before or during", "problem features", "ELA 2011, Deep-ELA 2025"),
            ("learned rule", "every generation", "rules learned earlier", "DE-DDQN 2019, RL-DAS 2024"),
            ("LLM-written code", "when designing", "benchmark score", "EoH 2024, LLaMEA 2025")]
    x0, top = MX, BODY_T - I(0.05)
    cw = [I(3.35), I(2.35), I(2.6), CW - I(8.3)]
    for k, cells in enumerate([("approach", "decided when", "based on", "examples")] + rows):
        h = I(0.62)
        y = top + k * h
        if k % 2 == 1:
            box(s, x0, y, CW, h, fill=TINT)
        x = x0
        for ci, (val, w) in enumerate(zip(cells, cw)):
            hdr = k == 0
            text(s, x + I(0.25), y, w - I(0.25), h, val, size=T_SEC if hdr or ci > 0 else T_BODY,
                 bold=hdr or ci == 0, color=MUTED if hdr or ci == 3 else INK, anchor=MSO_ANCHOR.MIDDLE)
            x += w


# ── Components ─────────────────────────────────────────────────────────────
def s_two():
    s = content("ES samples from a distribution, DE adds a difference",
                "組合せの部品として最もよく使われるのが CMA-ES と DE です。"
                "ES は分布から点を生成します。"
                "DE は集団の 2 点の差を別の点に足します。")
    picture_centered(s, "es_vs_de.png", SW // 2, BODY_T, h=I(4.95))


def s_cma_gif():
    s = content("Covariance learning on an elongated valley",
                "同じ細長い谷で、分布の形を学ばない ES と CMA-ES を同じ条件で走らせました。"
                "上の段は分布を円のままにして、ステップ幅だけを調整します。"
                "円は谷の幅に合わせて小さくなるので、谷に沿った歩幅も小さくなり、ゆっくりしか進めません。"
                "下の段の CMA-ES は、4 世代目には分布が谷の向きに伸び、9 世代目には谷と同じ細長さになります。"
                "18 世代目には最適解に着いています。"
                "線は分布の平均が通った道です。")
    picture_centered(s, "cma_vs_iso_strip.png", SW // 2, BODY_T, h=I(4.4))     # room for the notes below
    source(s, "Setup: pycma with C learned or kept as a circle, 2 variables | 10 points per generation, the same seed")

def s_lpsr_gif():
    s = content("L-SHADE shrinks the population as the budget runs out",
                "L-SHADE は SHADE に、集団を小さくしていく仕組みを足したものです。"
                "設計の選択肢では、集団の大きさを改良した部品にあたります。"
                "評価回数に比例して、点の数を最初の数から 4 個まで線形に減らします。原著の最初の数は変数の数 D の 18 倍です。"
                "この 2 変数の実行では、集まっていく様子が見えるよう 80 点から始めました。"
                "図は集団の減らし方だけを L-SHADE と同じにして、F と CR は固定しています。"
                "上の 3 枚は実際の実行の途中の集団で、下の線のどの時点かを点線で示しています。下の線はこの実行の点の数で、世代ごとに階段状に減ります。"
                "最初は 80 点で広く探し、半ばでは良い谷のまわりに集まり、終わりは少ない点で一つの谷を詰めます。"
                "減らすときは悪い点から捨てます。"
                "L-SHADE は、進化計算の国際会議 CEC が毎年開く競技会で 2014 年に優勝しました。"
                "その後の DE 系の優勝手法の多くは、これを土台にしています。")
    method_intro(s, "L-SHADE", "Tanabe & Fukunaga, 2014",
                                  "lpsr_strip.png", ["tanabe2014"], col=VERM,
                 note="Setup: DE with L-SHADE’s reduction of the population, 80 to 4 points | F = 0.5, CR = 0.9, 2 variables")
    full_name(s, "SHADE with Linear population size reduction")

def s_loop():
    s = content("Allocation: common loop",
                "ここから一つ目の問い、配分です。"
                "一つの実行の中で演算子を組み合わせる手法は、すべてこのループで書けます。"
                "状態は、各演算子にどれだけ点を配るかの選択確率 p_k です。"
                "演算子は新しい点の作り方のことです。例として、変異の式が違う 2 つの DE、DE 1 と DE 2 と、ES の 3 つにしました。"
                "1 では、集団の各点をその選択確率に応じて演算子に割り当てます。色が担当の演算子です。"
                "2 では、各演算子が自分のやり方で新しい点を作ります。"
                "3 では、新しい点が元の点より良ければ置き換えます。"
                "4 では、演算子ごとの成果を報酬 q_k として測ります。この図では改善量です。"
                "その報酬から次の選択確率を決めて上に戻します。"
                "手法ごとに違うのは、報酬の測り方と、選択確率への変え方です。"
                "配分を固定する手法は、4 から上に戻る矢印がない特別な場合です。")
    picture_centered(s, "loop_flow.png", SW // 2, BODY_T - I(0.1), h=I(4.3))
    source(s, "Note: DE 1: a random point plus a scaled difference of two points | "
              "DE 2: a pull toward the best point plus a scaled difference | "
              "ES: Evolution Strategy, a draw from a normal distribution around good points")


def s_aos():
    s = content("Three rules turn one reward into different probabilities",
                "この問題は適応的演算子選択として研究されてきました。"
                "同じ報酬を 3 つの規則に通すと選択確率がこれだけ変わります。"
                "確率一致は報酬にほぼ比例させるので選択確率が分散します。"
                "adaptive pursuit は最良の演算子に大半を集め、残りには下限だけを配ります。"
                "UCB はあまり使っていない演算子にボーナスを足すので、ときどき C も試します。")
    picture_centered(s, "aos_rules.png", SW // 2, BODY_T - I(0.05), h=I(4.75))
    source(s, ["thierens", "fialho"])



def s_aos_eq():
    s = content("Each rule is a single formula",
                "三つの規則を式で見ます。"
                "q_k は演算子 k の報酬で、K は演算子の数です。"
                "確率一致は、報酬の割合に下限 p_min を足した選択確率にします。"
                "adaptive pursuit は、いま最良の演算子 a* の確率を上限 p_max に向けて β ずつ近づけ、他は下限に近づけます。"
                "UCB は、平均の報酬に、あまり使っていない演算子ほど大きいボーナスを足し、最大のものを選びます。")
    rows = [("Probability\nmatching", r"p_k = p_{\min} + (1 - K\,p_{\min})\,\dfrac{q_k}{\Sigma_j\, q_j}",
             "Proportional to reward"),
            ("Adaptive\npursuit", r"p_{a^*} \leftarrow p_{a^*} + \beta\,(p_{\max} - p_{a^*})",
             "Most to the current best"),
            ("UCB bandit", r"k^* = \arg\max_k\ \hat{q}_k + c\sqrt{\dfrac{\ln t}{n_k}}",
             "Bonus for rarely used")]
    top, rh = BODY_T + I(0.1), I(1.35)
    for r_, (nm, e, what) in enumerate(rows):
        y = top + r_ * rh
        if r_ % 2 == 0:
            box(s, MX, y, CW, rh, fill=TINT)
        node(s, MX + I(0.1), y, I(2.6), rh, nm, fill=None if r_ % 2 else TINT, size=T_BODY)
        math(s, e, MX + I(3.0), y + rh // 2, size=T_BODY + 2, cy=True)
        text(s, I(9.6), y, SW - MX - I(9.7), rh, what, size=T_SEC, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    source(s, ["thierens", "fialho"])

def s_rules():
    s = content("Allocation: reward and rule of each method",
                "実行中に配分を変える手法を、前のスライドの二つの焦点、報酬と規則で並べました。上の 3 つが 2022 年までの手法、下の 3 つが 2024 年以降の手法です。"
                "EBOwithCMAR は、蝶の行動をもとにした EBO に、CMA-ES を使う段階を加えた手法です。"
                "EA4eig の部品の CoBiDE、IDEbd、jSO は、どれも DE を改良した手法です。EA4eig はこのあと詳しく見ます。"
                "mLSHADE-RL は、L-SHADE を土台にした DE の 3 つの変異の式に、相対的な改善量で確率を配ります。確率は 0.1 から 0.9 に収めます。再スタートと局所探索も持ちますが、これらは配分の対象ではありません。"
                "RDEx は 2025 年の手法で、DE の 2 つの変異の式に、改善量の合計に占める割合で確率を配ります。最初の確率は 0.7 です。同じ著者の 2024 年の RDE も同じ配分の仕方です。"
                "RDEx の年は競技会の 2025 年で、論文は 2026 年の arXiv です。参考文献の年が違うのはそのためです。"
                "ここまでの 5 つは、規則がどれも報酬に比例させる probability matching で、違いはほぼ報酬の測り方にあります。"
                "灰色の小さな字は確率の範囲です。どの部品の確率も 0 にならないよう、下限と上限で挟みます。"
                "EA4eig は範囲の代わりに、どれかの確率が 20 分の 1 を下回ったら全員の回数を戻します。"
                "RL-DAS だけは規則の種類が違います。JDE21、MadDE、NL-SHADE-RSP という 3 つの DE を一つの集団で切り替えます。"
                "どれに切り替えるかは、多くの問題で深層強化学習によって前もって学んだ方策が、一定の間隔ごとに決めます。報酬は最良値の下がり幅を正規化したものです。"
                "つまり規則そのものを、実行の中ではなく、問題をまたいで学んでいます。")
    D_, E_, U_ = (TINT_DE, VERM), (TINT_ES, BLUE), (TINT_DARK, INK)   # U_: neither DE nor ES, as on the winners slide
    rows = [("LSHADE-SPACMA", "2017", "mohamed", [("L-SHADE", D_), ("CMA-ES", E_)], "Improvement",
             "Probability matching", "0.2 to 0.8"),
            ("EBOwithCMAR", "2017", "kumar", [("DE-like", U_), ("CMA-ES", E_)], "Quality and spread",
             "Probability matching", "0.1 to 0.9"),
            ("EA4eig", "2022", "bujok", [("CoBiDE", D_), ("IDEbd", D_), ("CMA-ES", E_), ("jSO", D_)],
             "Success count", "Probability matching", "Reset below 1/20"),
            ("mLSHADE-RL", "2024", "chauhan2024", [("DE 1", D_), ("DE 2", D_), ("DE 3", D_)],
             "Relative improvement", "Probability matching", "0.1 to 0.9"),
            ("RL-DAS", "2024", "guo2024", [("JDE21", D_), ("MadDE", D_), ("NL-SHADE-RSP", D_)],
             "Drop in best value", "Trained policy", "Learned before the run"),
            ("RDEx", "2025", "tao2026", [("DE 1", D_), ("DE 2", D_)], "Improvement",
             "Probability matching", "Starts at 0.7")]
    cw = [I(2.72), I(4.26), I(2.6), CW - I(9.58)]       # measured: longest name, four chips (+0.15 clear), longest reward
    top = BODY_T - I(0.1); hh, h = I(0.42), I(0.61)
    heads = ["Method", "Components", "Reward", "Rule"]
    x = MX
    for c, t_ in enumerate(heads):
        text(s, x + (I(0.15) if c == 0 else I(0.1)), top, cw[c], hh, t_, size=T_SEC, bold=True, color=MUTED,
             anchor=MSO_ANCHOR.MIDDLE)
        x += cw[c]
    from PIL import ImageFont
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 160)
    for k, (nm, res, key, parts, reward, rule, rng_) in enumerate(rows):
        y = top + hh + k * h
        rl = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, MX, y, MX + CW, y)
        rl.line.color.rgb = INK if k == 0 else LINE; rl.line.width = Pt(1.5 if k == 0 else 1.0)
        text(s, MX + I(0.15), y, cw[0] - I(0.15), h,
             [[B(nm), R(" " + mark([key]), MUTED, size=14, base=30000)],
              {"runs": [R(res, MUTED, size=16)], "gap": 2}], size=T_SEC,
             anchor=MSO_ANCHOR.MIDDLE, spacing=0.95).text_frame.word_wrap = False
        cx = MX + cw[0] + I(0.1)
        for t_, (fill, col) in parts:
            cwid = I(font.getlength(t_) / 720 + 0.26)          # text width plus the same margin on both sides
            box(s, cx, y + I(0.14), cwid, h - I(0.28), fill=fill)
            tb = text(s, cx, y + I(0.14), cwid, h - I(0.28), t_, size=16, bold=True, color=col,
                      align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
            tb.text_frame.word_wrap = False
            cx += cwid + I(0.12)                                # at least 0.1 in between boxes
        x = MX + cw[0] + cw[1]
        text(s, x + I(0.1), y, cw[2] - I(0.1), h, reward, size=T_SEC, anchor=MSO_ANCHOR.MIDDLE)   # the 3 measures
        x += cw[2]
        text(s, x + I(0.1), y, cw[3] - I(0.1), h,                # the rule of the slide before, its range under it
             [[R(rule)], {"runs": [R(rng_, MUTED, size=16)], "gap": 2}], size=T_SEC,
             anchor=MSO_ANCHOR.MIDDLE, spacing=0.95)
    yb = top + hh + len(rows) * h
    rl = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, MX, yb, MX + CW, yb)
    rl.line.color.rgb = INK; rl.line.width = Pt(1.5)
    keys = sorted([r[2] for r in rows], key=cite)
    s._fig_note = ("Note: DE-like, EBO modelled on butterflies | "
                   "DE 1 to DE 3, DE variants with different ways to make new points | "
                   "CoBiDE, IDEbd, jSO, JDE21, MadDE and NL-SHADE-RSP, improved versions of DE")
    source(s, keys, headline=False)


def s_shares():
    s = content("Shares shift with the problem but stay noisy",
                "IMODE の規則で 3 つの演算子に配分させました。"
                "左の斜めに細長い谷では、良い点に向かう DE が約 6 割を安定して占めます。"
                "右の Rastrigin では選択確率が揺れ続けます。"
                "配分は問題に応じて変わりますが、報酬は短期的で雑音を含みます。")
    picture_centered(s, "alloc_shares.png", SW // 2, BODY_T, h=I(4.55))
    source(s, "Our runs.")


# ── Do parts help? ─────────────────────────────────────────────────────────
def s_combo_results():
    s = content("Results of the two combinations",
                "ここまでの 2 つの組み合わせを、部品の手法と同じ条件で走らせて比べました。"
                "私たちの実装で、前のスライドの BBOB の 24 関数を 10 変数にし、評価回数 25,000 回で 20 回ずつ走らせています。"
                "上が LSHADE-SPACMA と 2 つの部品、下が EA4eig と 4 つの部品で、淡い帯の行が組み合わせです。"
                "Solved は、20 回の半分以上で誤差が 10 のマイナス 8 乗を下回った関数の数です。"
                "Best と Worst は、そのブロックの中で平均誤差が一番小さい関数と一番大きい関数の数です。"
                "Average rank は、関数ごとの平均誤差の順位を 24 関数で平均したもので、低いほど良い結果です。"
                "LSHADE-SPACMA は 13 関数を解き、L-SHADE の 10、CMA-ES の 11 より多くなりました。"
                "一番悪かったのは 1 関数だけで、平均順位も 3 つの中で一番良い結果です。"
                "増えたのは主に細長い谷と小さな谷が多い関数で、L-SHADE の弱いところを CMA-ES が補っています。"
                "ただし、CMA-ES が解く 12 番の関数は解けなくなりました。"
                "EA4eig は、一番悪い関数が一つもなく、平均順位も 5 つの中で一番良い結果です。"
                "一方、解いた関数は 7 で、CMA-ES の 11 や jSO の 10 より少なくなりました。"
                "一番良い関数の数も、CMA-ES や jSO を下回ります。"
                "EA4eig の効果は、どの関数でも大きく失敗しないことで、一番強い部品を上回ることではありませんでした。"
                "評価の一部が弱い部品に回るので、強い部品だけを使うより詰め切れない関数があります。"
                "列の下の灰色の字が良い向きです。Worst は少ないほど、Average rank は低いほど良い結果です。"
                "EA4eig の組では、部品の CMA-ES 単独の方が、解いた関数が 11 対 7、一番良い関数が 10 対 9 と多くなりました。"
                "差が出たのは 6、8、9、10、12、13 番の、谷が細長い関数です。CMA-ES は 11 回から 20 回届き、EA4eig は 0 回から 5 回です。"
                "私たちの実装で同じ条件を回し直すと、EA4eig がこれらの関数で CMA-ES の部品に回した評価は、全体の 9 から 13 パーセントでした。"
                "評価の 1 割ほどでは、25,000 回、つまり 2500 D という短い予算の中で谷を詰め切れないのだと考えています。これは推測です。"
                "また EA4eig の CMA-ES の部品は、選ばれるたびに平均を共有の集団の良い半分から作り直すので、単独の CMA-ES と同じ動きにはなりません。"
                "CoBiDE は元の論文のとおりに作った単独の版で、EA4eig の中の CoBiDE とは細部が違います。"
                "部品の CMA-ES は、止まると最良の点から小さなステップ幅で始め直す版で、IPOP のように集団を大きくする再スタートは持ちません。"
                "正準環境ではない手元の計算機で回した結果です。"
                "どの関数で解けて、どの関数で落としたかは、次の章で見ます。")
    picture_centered(s, "combo_results.png", SW // 2, BODY_T + I(0.05), w=I(11.4))
    source(s, "Setup: Our implementations, BBOB 24 functions, 10 variables, 25,000 evaluations, 20 runs | "
              "Solved: error below 10^-8 in at least half the runs | "
              "Best, worst and rank by the mean error among the methods of each block")


def s_alloc_coop():
    s = content("Allocation and cooperation",
                "組み合わせた手法を、二つの問いで見ていきます。"
                "一つ目は配分、つまりどの手法にどれだけ評価を配るかです。"
                "左の棒のように、新しい点を各手法に作らせる割合を持つことは、組み合わせた手法すべてに共通です。"
                "違うのは、その割合を実行前に決めて固定するか、実行中に変えるかです。これは共通の枠組みで、次から 4 枚で見ます。"
                "割合を配る単位を、ここからは演算子と呼びます。新しい点の作り方の一つのことで、CMA-ES のような手法まるごとのことも、DE の変異の式の一つのこともあります。"
                "二つ目は協調、つまり手法の間で何を渡すかです。こちらは手法ごとに工夫が違います。"
                "LSHADE-SPACMA では、CMA-ES が L-SHADE の点も含めた集団全体から平均と共分散を学びます。"
                "EA4eig では、DE の部品が CMA-ES の考え方の固有ベクトルの座標で交叉します。"
                "この二つは、手法を詳しく見るところで、それぞれの手法のページで実測とともに見ます。"
                "PAP は集団の間で良い点をやり取りし、HSES は前の段階の集団から次の段階を始め、RL-DAS は切り替えのときに各手法の内部の状態を保存します。"
                "この三つは、配分の手法を並べたスライドで、手法の名前の横に添えます。")
    top = BODY_T - I(0.05); gap = I(0.3); w = (CW - gap) // 2; h = I(4.75); pad = I(0.3)
    for k, (hd, sub) in enumerate([("Allocation", "Common to every combined method"),
                                   ("Cooperation", "Different in each method")]):
        x = MX + k * (w + gap)
        box(s, x, top, w, h, fill=TINT)
        text(s, x, top + I(0.2), w, I(0.45), [[B(hd)]], align=PP_ALIGN.CENTER)
        text(s, x, top + I(0.65), w, I(0.4), sub, size=T_SEC, color=MUTED, align=PP_ALIGN.CENTER)
    # allocation: a share of new points per method, set before or learned during the run
    x0 = MX + pad; bw_ = w - 2 * pad; y = top + I(1.75); bh = I(0.62)
    parts = [("DE 1", 0.3, RGBColor(0xED, 0xB4, 0x8A), INK), ("DE 2", 0.45, VERM, WHITE), ("ES", 0.25, BLUE, WHITE)]
    cx = x0
    for nm, f_, col, tc in parts:
        ww = int(bw_ * f_)
        shape(s, MSO_SHAPE.RECTANGLE, cx, y, ww, bh, fill=col)
        text(s, cx, y, ww, bh, nm, size=T_SEC, bold=True, color=tc, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        cx += ww
    text(s, x0, y + bh + I(0.1), bw_, I(0.4), "Share of new points of each operator", size=T_SEC, color=MUTED,
         align=PP_ALIGN.CENTER)
    text(s, x0, y + bh + I(0.75), bw_, I(1.2),
         [{"runs": [B("Fixed"), R("   set before the run", MUTED)], "gap": 0},
          {"runs": [B("Learned"), R("   changed during the run", MUTED)], "gap": 6}], size=T_SEC + 2,
         align=PP_ALIGN.CENTER, spacing=1.0)
    # cooperation: a small picture per method, its name and two words; the detail is in the notes
    x1 = MX + w + gap
    items = [[("LSHADE-SPACMA", "Shared population", 0), ("EA4eig", "Eigen crossover", 1)],
             [("PAP", "Exchange", 2), ("HSES", "Handover", 3), ("RL-DAS", "Saved states", 4)]]
    y = top + I(1.2)
    for r, row in enumerate(items):
        iw, ih = (I(1.4), I(0.9)) if r == 0 else (I(1.15), I(0.74))
        cw = (w - 2 * pad) // len(row)
        for k, (nm, what, ic) in enumerate(row):
            cx = x1 + pad + k * cw + cw // 2
            picture_fit(s, f"coop_icon_{ic}.png", cx - iw // 2, y, iw, ih)
            text(s, cx - cw // 2 - I(0.2), y + ih + I(0.06), cw + I(0.4), I(0.65),
                 [[B(nm, HYB)], {"runs": [R(what, MUTED)], "gap": 0}], size=T_SEC, align=PP_ALIGN.CENTER,
                 spacing=0.95).text_frame.word_wrap = False
        y += ih + I(0.06) + I(0.62) + I(0.2)
    source(s, "Note: Operator, a way to make new points, such as a whole method or a DE variant | "
              "LSHADE-SPACMA and EA4eig in their own pages, PAP, HSES and RL-DAS on the map of methods")
    s._fig_note_x = MX


def s_ways():
    s = content("Ways of combining",
                "組み合わせ方の別の整理として、Talbi の分類の二つの軸を示します。本編は、配分と協調の二つの問いで整理しました。"
                "横の軸は、手法を順に使う relay と、同時に協力させる teamwork です。"
                "縦の軸は、それぞれ完結した手法をまとめて組み合わせる high-level と、ある手法の中の一つの働きを別の手法で置き換える low-level です。"
                "HSES は段階を決まった順に進めるので、high-level の relay です。"
                "PAP、EA4eig、RL-DAS は手法をまるごと同時に使うので、high-level の teamwork です。"
                "LSHADE-SPACMA は、L-SHADE の中で一部の点を CMA-ES の標本で作ります。"
                "IMODE、mLSHADE-RL、RDEx は、一つの DE の中で複数の変異の式を使います。"
                "CoBiDE と EA4eig の DE の部品は、CMA-ES の考え方の固有ベクトルの座標で交叉します。この三つは low-level の teamwork です。"
                "low-level の relay にあたる手法は、今日は扱いません。"
                "どの組み合わせ方でも、問いは二つです。"
                "一つ目は、評価をどの手法に配るかという配分です。二つ目は、手法の間でどんな情報を渡すかという協調です。")
    top = BODY_T - I(0.05)
    lw, hh = I(2.15), I(0.62)
    cws = [I(3.95), CW - lw - I(0.15) - I(3.95)]              # relay holds one item, teamwork three
    cxs = [MX + lw + I(0.15), MX + lw + I(0.15) + cws[0]]
    rh = I(1.4)
    cols = [("Relay", "One after another"), ("Teamwork", "At the same time")]
    rows = [("High-level", "Whole methods", [
                [("HSES", "Stages in a fixed order")],
                [("PAP", "Separate populations"), ("EA4eig", "One method per generation"),
                 ("RL-DAS", "Learned switching")]]),
            ("Low-level", "Inside a method", [
                [],
                [("LSHADE-SPACMA", "CMA-ES inside L-SHADE"), ("IMODE, mLSHADE-RL, RDEx", "DE operators"),
                 ("CoBiDE, EA4eig", "Eigen crossover inside DE")]])]
    for c, (nm, what) in enumerate(cols):
        text(s, cxs[c], top, cws[c], hh, [[B(nm)], {"runs": [R(what, MUTED, size=T_SEC)], "gap": 2}], size=T_BODY,
             align=PP_ALIGN.CENTER, spacing=1.0)
    for r_, (nm, what, cells) in enumerate(rows):
        y = top + hh + I(0.12) + r_ * (rh + I(0.12))
        text(s, MX, y, lw, rh, [[B(nm)], {"runs": [R(what, MUTED, size=T_SEC)], "gap": 2}], size=T_BODY,
             anchor=MSO_ANCHOR.MIDDLE, spacing=1.0)
        for c, items in enumerate(cells):
            x, cw = cxs[c], cws[c]
            box(s, x + I(0.06), y, cw - I(0.12), rh, fill=TINT)
            if not items:
                text(s, x, y, cw, rh, "No example in this talk", size=T_SEC, color=FAINT, align=PP_ALIGN.CENTER,
                     anchor=MSO_ANCHOR.MIDDLE)
                continue
            text(s, x + I(0.3), y, cw - I(0.45), rh,
                 [{"runs": [B(a), R("   " + b, MUTED)], "gap": 4} for a, b in items], size=T_SEC,
                 anchor=MSO_ANCHOR.MIDDLE, spacing=1.0)
    # the two questions of the chapter, under the map
    y = top + hh + I(0.12) + 2 * (rh + I(0.12)) + I(0.2)
    qw = (CW - I(0.3)) // 2
    for k, (nm, q) in enumerate([("Allocation", "Who gets the evaluations"),
                                 ("Cooperation", "What passes between methods")]):
        x = MX + k * (qw + I(0.3))
        box(s, x, y, qw, I(0.62), fill=TINT_DARK, line=None)
        text(s, x, y, qw, I(0.62), [[B(nm), R("   " + q, INK, size=T_SEC)]], size=T_BODY, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
    source(s, ["talbi2002"])


def s_spacma_shared():
    s = content("LSHADE-SPACMA",
                "LSHADE-SPACMA の協調の工夫です。"
                "CMA-ES は自分の標本だけでなく、L-SHADE が作った点も含めた集団全体の上位から、平均 m と共分散 C を学びます。"
                "左の例で、左の図は CMA-ES が自分の標本の良い点だけから C を学ぶ場合で、点が少ないので形はまだ円に近いままです。"
                "右の図は集団全体の良い半分から学ぶ場合で、谷に沿って並んだ L-SHADE の点のおかげで、1 世代で谷の向きに伸びます。"
                "これを実際に確かめました。私たちの組み合わせで、点の半分を L-SHADE、半分を CMA-ES に固定して回し、違いは CMA-ES が m と C を何から学ぶかだけにしました。"
                "CMA-ES のステップ幅は標準の CSA の規則で、両方とも同じです。"
                "真ん中の図は、C の形と谷の形のずれです。1 なら C の形が谷にちょうど合っています。"
                "全体から学ぶと、約 4,000 回の評価でずれが 4 ほどまで下がりました。自分の点だけでは同じころ 100 以上で、追いつくのは約 8,000 回です。"
                "右の図の誤差も、全体から学ぶ方がずっと速く下がりました。7,500 回の評価で、10 のマイナス 10 乗と 10 のマイナス 3 乗です。"
                "回転した楕円体だけの結果で、局所解の多い関数では確かめていません。"
                "次は、配分の FCP の更新です。")
    method_head(s, "LSHADE-SPACMA", "Mohamed et al., 2017", HYB)
    subhead(s, [B("m and C from all points", HYB)])
    picture_centered(s, "shared_population.png", SW // 2, BODY_T + I(0.45), w=I(10.2))
    source(s, ["mohamed"], "Setup: Our hybrid with 60 points, half to L-SHADE and half to CMA-ES, fixed | "
                           "CMA-ES with the standard step-size rule, only the source of m and C differs | "
                           "Rotated ellipsoid, 10 variables, median of 7 runs", headline=False)


def s_ea4_eig():
    s = content("EA4eig",
                "EA4eig の協調の工夫、名前の eig にあたる固有ベクトル交叉です。CMA-ES の考え方を DE の部品の中に入れています。"
                "DE の普通の交叉は座標軸ごとに変異点 v と元の点 x_i を混ぜるので、試行点 u は座標軸に沿った長方形の角になります。"
                "そのため、Best CR のスライドで、最良の CR が地形の回転で変わりました。"
                "固有ベクトル交叉は、集団の良い半分の共分散の固有ベクトルを新しい座標軸にして、その座標で交叉します。"
                "左の例のように、長方形が谷の向きに回り、u が谷に沿って置かれます。"
                "EA4eig では DE 系の 3 つの部品、CoBiDE、IDEbd、jSO が、点ごとに確率 0.4 で使います。CMA-ES の部品は使いません。CoBiDE は単独の手法としても、世代ごとに確率 0.4 で使います。"
                "右は実際に走らせた結果で、Best CR のスライドに近い条件で、F を 0.5 に固定し、毎世代必ず固有ベクトル交叉を使う版と比べました。"
                "Best CR のスライドは CR ごとに一番良い F を選んだ 5 回の中央値、こちらは F 0.5 の 7 回の中央値なので、値は少し違います。"
                "斜めに細長い谷では、CR が 0.1 でも 0.9 でも誤差が 10 のマイナス 10 乗ほどまで下がり、CR の選び方がほぼ問題でなくなります。"
                "一方、変数が独立な Rastrigin 関数では、CR が 0.1 のときの強みが消え、誤差が 10 のマイナス 10 乗から 21 に悪化しました。"
                "座標軸に沿った探し方が効く関数では、その利点を捨てることになります。"
                "そのため実際の手法は、確率で普通の交叉と使い分けています。"
                "次に、この二つの組み合わせを部品と比べるのに使うテスト関数群 BBOB を見ます。")
    method_head(s, "EA4eig", "Bujok & Kolenovský, 2022", HYB)
    keys = ["guo2015eig", "wang2014cobide"]
    subhead(s, [B("Eigen crossover in the DE components", HYB), R(" " + mark(keys), MUTED, size=14, base=30000)])
    picture_centered(s, "eig_crossover.png", SW // 2, BODY_T + I(0.45), w=I(9.2))
    source(s, ["bujok"] + keys,
           "Setup: Basic DE with 50 points, F = 0.5, 10 variables, median of 7 runs | "
           "Eigen crossover in every generation, eigenvectors of the best half of the population | "
           "Rastrigin for many local minima, rotated ellipsoid for the elongated valley", headline=False)


def s_coop_handover():
    s = content("Cooperation: handover between methods",
                "三つ目は、手法から手法へ何を引き継ぐかです。三つの手法で、引き継ぐものが違います。"
                "PAP は手法ごとに別の集団を持ち、一定の世代ごとに、他の集団の良い点を受け取って、自分の悪い点と入れ替えます。"
                "HSES は、変数ごとに探す段階の集団を CMA-ES の段階の最初の集団にし、CMA-ES の段階の集団から再び変数ごとに探します。"
                "RL-DAS は三つの DE で一つの集団を進め、2,500 回の評価ごとに使う DE を切り替えます。"
                "切り替えるときに、各 DE の記憶や成功の履歴などの内部の状態を保存しておき、次にその DE に戻るときに戻します。"
                "引き継ぐものは、点だけのもの、集団全体、内部の状態まで含むもの、と段階があります。本編では、配分の手法を並べたスライドで名前の横に添えました。"
                "図は考え方を示す模式図です。")
    pic = picture_centered(s, "handover.png", SW // 2, BODY_T + I(0.5), w=CW)
    from figs import HANDOVER_GEOM as HG
    sc = pic.width / I(HG["FW"])
    names = [("PAP", "2010", "peng2010"), ("HSES", "2018", "zhang2018"), ("RL-DAS", "2024", "guo2024")]
    x00 = (HG["FW"] - 3 * HG["P"] - 2 * HG["G"]) / 2
    for k, (nm, yr, key) in enumerate(names):
        cx = pic.left + int(I(x00 + k * (HG["P"] + HG["G"]) + HG["P"] / 2) * sc)
        text(s, cx - I(1.6), pic.top - I(0.56), I(3.2), I(0.4),
             [[B(nm, size=T_BODY), R("  " + yr, MUTED, size=T_SEC), R(" " + mark([key]), MUTED, size=14, base=30000)]],
             align=PP_ALIGN.CENTER)
    source(s, [k for _, _, k in names], "Note: Illustrative diagrams", headline=False)


def s_ea4_both():
    s = content("EA4eig",
                "もう一つ、EA4eig を詳しく見ます。2022 年に発表された、4 つの手法を組み合わせた手法です。"
                "CoBiDE、IDEbd、CMA-ES、jSO の 4 つの部品が、一つの集団を進めます。"
                "名前の eig は固有ベクトル交叉のことで、DE 系の 3 つの部品が使います。これが EA4eig の協調の工夫で、次のページで見ます。"
                "配分は、毎世代、成功回数 s_h に比例した確率でルーレットを回し、当たった一つの部品だけがその世代を進めます。"
                "DE 系の 3 つでは、試行点が親に勝つたびに成功を 1 と数えます。CMA-ES では、生成した点が集団の最悪の点に勝つたびに 1 と数えます。"
                "成功回数は最初は 2 で、当たった部品の成功が足されていきます。"
                "4 つの部品の確率のうち一番低いものが 20 分の 1 を下回ったら、全員の成功回数を初期値の 2 に戻します。"
                "右下はその例で、CMA-ES の確率が低くなりすぎたので、全員が同じ確率に戻ります。"
                "一度うまくいかなかった部品にも、また試す機会が回ってきます。"
                "図の回数は説明のための例です。この規則を仮定した成功率で回した様子は付録にあります。")
    ea4_page(s, "both")
    full_name(s, "Cooperative model of four evolutionary algorithms with eigen crossover")


def s_hard_solved():
    s = content("Functions solved and lost by combining",
                "前の章の Results of the two combinations と同じ実行から、関数ごとに、20 回のうち誤差 10 のマイナス 8 乗に届いた回数を数えました。"
                "左の 3 列は、二つの組み合わせのどちらかが、自分の部品のどれよりも多く届いた関数です。枠は、組み合わせがすべての部品を上回ったところです。"
                "淡い塗りは、1 回でも届いたセルです。色はその手法の色です。"
                "17 番の Schaffer F7 では、LSHADE-SPACMA が 20 回中 15 回届き、L-SHADE も CMA-ES も一度も届きませんでした。"
                "20 番の Schwefel でも、LSHADE-SPACMA だけが 3 回届きました。表にはありませんが、18 番も 5 回で、部品は 0 回です。"
                "どれも局所解が多い、BBOB の中で難しい群の関数です。"
                "21 番の Gallagher の関数では、EA4eig が 12 回で、部品で一番多い CoBiDE の 8 回を上回りました。"
                "ただし同じ 21 番でも、LSHADE-SPACMA は 2 回で、部品の L-SHADE の 4 回、CMA-ES の 3 回より少なくなりました。"
                "右の 2 列は、組み合わせで届かなくなった関数です。"
                "12 番の Bent cigar では CMA-ES が 20 回すべて届きますが、LSHADE-SPACMA も EA4eig も 1 回も届きません。"
                "CMA-ES 単独の強みが、組み合わせると消えています。"
                "12 番は細長さの大きい単峰の関数で、4 番は変数分離可能な関数です。どちらも難しい群の関数ではありません。"
                "4 番の Büche-Rastrigin では L-SHADE が 5 回届きますが、LSHADE-SPACMA は 0 回です。"
                "組み合わせると難しい関数が解けることがありますが、部品が得意な関数を落とすこともあります。"
                "部品の CMA-ES は、止まると最良の点から小さなステップ幅で始め直す版で、IPOP のように集団を大きくする再スタートは持ちません。"
                "正準環境ではない手元の計算機での結果です。"
                "最後に、競技会の優勝手法の移り変わりを見ます。")
    picture_centered(s, "hard_functions.png", SW // 2, BODY_T - I(0.05), w=CW)
    source(s, "Setup: Our implementations, BBOB, 10 variables, 25,000 evaluations, 20 runs | "
              "Count of runs with a final error of 10^-8 or less | "
              "Frame where the combination beats every component, tint where any run reached it")


def s_biedrzycki():
    sec("Effects of combining")
    s = content("Two of EA4eig’s components versus all four",
                "EA4eig の部品を、組み合わせを変えて比べた Biedrzycki の研究です。"
                "4 つの部品の空でない組み合わせ 15 通りと、4 部品で固有ベクトル交叉だけを使う版、まったく使わない版を合わせた 17 通りを、CEC 2022 の問題で比べています。"
                "棒は CEC 2022 の得点で、高いほど良い結果です。名前の下の順位は、この 17 通りの中での順位で、競技会の順位ではありません。"
                "4 つの部品すべてを使うと 15 位で、IDEbd と jSO の 2 つだけの方がずっと良い成績でした。"
                "部品を足せば良くなるとは限らず、どの部品を組み合わせるかが結果を左右します。"
                "CoBiDE は共通の枠組みに合わせて改変されているので、単独の得点が低くても CoBiDE 自体が弱いとは言えないと、著者は断っています。"
                "得点は比べる相手の組で決まるので、別の表の得点とは比べられません。"
                "私たちの BBOB の測定で IDEbd と jSO の 2 つだけの版も回すと、4 部品の EA4eig の方が良い関数が 9、2 部品の方が良い関数が 2 でした。問題集によって結論は変わりえます。"
                "次は私たちの BBOB の測定に戻り、関数ごとに、組み合わせると解けた関数と落とした関数を見ます。")
    picture_centered(s, "biedrzycki.png", SW // 2, BODY_T - I(0.05), w=I(8.6))
    source(s, ["biedrzycki"], "Data: Rank among 17 variants | "
                              "15 non-empty subsets of the four components | "
                              "All four with only eigen crossover, and with none")


def s_winners():
    s = content("CEC winners, 2014 to 2025",
                "競技会 CEC の優勝手法を年の順に並べました。"
                "下の凡例のとおり、朱色の丸は一つの DE を磨いた手法、灰色の丸は複数の手法や演算子を組み合わせた手法です。"
                "名前の下の箱が部品で、組み合わせた手法は 2 つから 4 つの部品を持ちます。"
                "2017 年から 2020 年は組み合わせた手法が勝ちました。2021 年は一つの DE、2022 年は再び組み合わせた手法です。"
                "2021 年の NL-SHADE-RSP と 2024 年の L-SRTDE は、どちらも L-SHADE を改良した DE です。"
                "2020 年の IMODE は Improved Multi-Operator DE の略で、3 つの DE の変異の式に配分します。"
                "2022 年の EA4eig は、不具合を直して計算し直すと 2 位になります。"
                "2025 年の RDEx は、DE の 2 つの変異の式に、改善量の割合で確率を配ります。LSHADE-SPACMA と同じ種類の規則です。"
                "CMA-ES のような手法をまるごと組み合わせた手法は 2022 年より後は勝っていません。ただし DE の中の演算子への配分は、2025 年にも上位にあります。"
                "組み合わせることが常に有利とは言えません。2022 年より後の優勝手法は、一つの DE か、DE の演算子を組み合わせた手法です。"
                "載せていない年は形式が違うか、優勝手法の説明が公開されていない年です。"
                "2015 年は学習を前提にした別の問題集、2016 年は 2 つの部門で一つの優勝手法がなく、2019 年は 100-Digit Challenge という別の形式でした。"
                "2023 年の優勝手法 ML_EA は説明が公開されていません。"
                "RDEx は 2025 年の競技会の手法で、論文は 2026 年の arXiv です。")
    D_, E_, U_ = (TINT_DE, VERM), (TINT_ES, BLUE), (TINT_DARK, INK)
    one = [("Single DE", D_)]
    rows = [("2014", "L-SHADE", "tanabe2014", False, one),
            ("2017", "EBOwithCMAR", "kumar", True, [("DE-like", U_), ("CMA-ES", E_)]),
            ("2018", "HSES", "zhang2018", True, [("Sampling\nper variable", U_), ("CMA-ES", E_)]),
            ("2020", "IMODE", "sallam", True, [("DE 1", D_), ("DE 2", D_), ("DE 3", D_)]),
            ("2021", "NL-SHADE-RSP", "stanovov2021", False, one),
            ("2022", "EA4eig*", "bujok", True, [("CoBiDE", D_), ("IDEbd", D_), ("CMA-ES", E_), ("jSO", D_)]),
            ("2024", "L-SRTDE", "stanovov2024", False, one),
            ("2025", "RDEx", "tao2026", True, [("DE 1", D_), ("DE 2", D_)])]
    from PIL import ImageFont
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 160)
    n = len(rows); cw_ = int(CW / n)
    y_line = BODY_T + I(0.72)
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, MX + cw_ // 2, y_line, MX + CW - cw_ // 2, y_line)
    ln.line.color.rgb = LINE; ln.line.width = Pt(2)
    d = I(0.42)
    ch, cg = I(0.38), I(0.1)                         # chip height and the gap between stacked chips (>= 0.1 in)
    low = 0
    for k, (yr, nm, key, comb, parts) in enumerate(rows):
        cx = MX + int(cw_ * (k + 0.5))
        text(s, cx - cw_ // 2, y_line - I(0.8), cw_, I(0.4), yr, size=T_BODY, bold=True, color=MUTED,
             align=PP_ALIGN.CENTER)
        col = HYB if comb else VERM
        shape(s, MSO_SHAPE.OVAL, cx - d // 2, y_line - d // 2, d, d, fill=col, line=WHITE, lw=2.5)
        text(s, cx - cw_ // 2 - I(0.3), y_line + I(0.3), cw_ + I(0.6), I(0.4),
             [[B(nm, col, size=16), R(" " + mark([key]), MUTED, size=12, base=30000)]], size=16,
             align=PP_ALIGN.CENTER)
        y_ = y_line + I(0.78)
        for j, (t_, (fill, tc)) in enumerate(parts):
            lines = t_.split("\n")
            w_ = I(max(font.getlength(l_) for l_ in lines) / 160 * 16 / 72 + 0.3)   # 16 pt, as on the table slide
            h_ = ch + (len(lines) - 1) * I(0.25)
            box(s, cx - w_ // 2, y_, w_, h_, fill=fill)
            tb = text(s, cx - w_ // 2, y_, w_, h_, [{"runs": [(l_, {})], "gap": 0} for l_ in lines], size=16,
                      bold=True, color=tc, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, spacing=0.95)
            tb.text_frame.word_wrap = False
            y_ += h_ + cg
        low = max(low, y_ - cg)
    # what the dot colours mean, one row centred under the chips
    yk = low + I(0.18); items = [(VERM, "Single DE"), (HYB, "Combination")]
    dk = I(0.22); widths = [dk + I(0.12) + I(text_width(t, T_SEC)) for _, t in items]
    x = (SW - (sum(widths) + I(0.45))) // 2
    for (c, t), w_ in zip(items, widths):
        shape(s, MSO_SHAPE.OVAL, x, yk + I(0.04), dk, dk, fill=c, line=WHITE, lw=1.5)
        text(s, x + dk + I(0.12), yk, I(text_width(t, T_SEC) + 0.2), I(0.3), t, size=T_SEC,
             color=MUTED).text_frame.word_wrap = False
        x += w_ + I(0.45)
    keys = [r[2] for r in rows]
    source(s, sorted(set(keys + ["biedrzycki"]), key=cite),
           f"* 2nd in the recomputed CEC 2022 ranking {mark(['biedrzycki'])}.", headline=False)
    s._fig_note = ("Note: CEC, IEEE Congress on Evolutionary Computation, with a yearly competition | "
                   "NL-SHADE-RSP and L-SRTDE, improved versions of L-SHADE | "
                   "Years with a different format or no published winner omitted")


def s_ela():
    sec("Select by features")
    s = content("Landscape analysis turns a few samples into features",
                "ここからは成功の履歴ではなく問題の特徴で選ぶ方法です。"
                "ELA は 50D 点ほどのランダムな点から特徴量を計算します。"
                "使うのは値の分布と 2 次モデルへの当てはまり、凸性、短い局所探索の結果です。"
                "これで多峰性や変数の独立性を推定します。")
    cy = BODY_T + I(1.45)
    picture(s, "ela_samples.png", MX, BODY_T - I(0.05), w=I(2.6))
    label(s, MX + I(1.3), BODY_T + I(2.8), I(3.4), "about 50 × D random points", size=T_SEC, color=MUTED)
    arrow(s, MX + I(2.7), cy, I(3.75), cy)
    groups = ["spread of the f values", "fit of a quadratic model", "convexity checks",
              "short local searches"]
    for k, g in enumerate(groups):
        node(s, I(3.85), BODY_T + I(0.2) + k * I(0.68), I(3.4), I(0.56), g, fill=TINT, size=T_SEC, bold=False)
    arrow(s, I(7.35), cy, I(8.25), cy)
    for k, (icon, q) in enumerate([("ela_multi.png", "many local optima?"), ("ela_bowl.png", "one big bowl?"),
                                   ("ela_sep.png", "variables independent?")]):
        y = BODY_T - I(0.05) + k * I(0.98)
        picture(s, icon, I(8.4), y, w=I(0.85))
        text(s, I(9.45), y, SW - MX - I(9.45), I(0.85), q, anchor=MSO_ANCHOR.MIDDLE)
    source(s, "Mersmann et al., GECCO 2011.")


def s_select_before():
    s = content("A trained selector needs about half the evaluations",
                "選択器は知っている問題で訓練します。"
                "訓練用の問題それぞれで全手法を走らせてどれが最良かを記録し、同じ問題で ELA 特徴量も計算します。"
                "特徴量から最良の手法を当てる分類器を学習します。"
                "新しい問題では 50D 点ほどを評価して特徴量を求め、分類器が選んだ手法を走らせます。"
                "Kerschke と Trautmann の結果では、単一で最良の手法のほぼ半分の評価回数で済みました。")
    y1, h = BODY_T - I(0.05), I(0.95)
    node(s, MX, y1 + I(0.35), I(1.9), h, "known\nproblems", size=T_SEC)
    node(s, I(3.2), y1, I(3.0), I(0.75), "run all 12 algorithms", fill=TINT, size=T_SEC, bold=False)
    node(s, I(3.2), y1 + I(0.95), I(3.0), I(0.75), "compute ELA features", fill=TINT, size=T_SEC, bold=False)
    arrow(s, MX + I(1.95), y1 + I(0.82), I(3.15), y1 + I(0.38), color=INK)
    arrow(s, MX + I(1.95), y1 + I(0.82), I(3.15), y1 + I(1.32), color=INK)
    node(s, I(6.9), y1 + I(0.35), I(2.6), h, "train a\nclassifier", fill=INK, color=WHITE, size=T_SEC)
    arrow(s, I(6.25), y1 + I(0.38), I(6.85), y1 + I(0.72), color=INK)
    arrow(s, I(6.25), y1 + I(1.32), I(6.85), y1 + I(0.98), color=INK)
    node(s, I(10.2), y1 + I(0.35), I(2.48), h, "new problem:\nsample and pick".replace(":", ""),
         fill=TINT_ES, color=BLUE, size=T_SEC)
    arrow(s, I(9.55), y1 + I(0.82), I(10.15), y1 + I(0.82), color=INK)
    text(s, MX, BODY_T + I(2.1), CW, I(0.4), "evaluations needed relative to the best choice for each problem, "
         "lower is better", size=T_SEC, color=MUTED, align=PP_ALIGN.CENTER)
    picture_centered(s, "selection.png", SW // 2, BODY_T + I(2.5), h=I(2.15))
    source(s, "Kerschke & Trautmann, Evol. Comput. 27(1), 2019.")


def s_switch():
    s = content("Switching once during the run can pay off",
                "実行の途中で手法を切り替える方法です。"
                "BBOB の過去の記録から計算すると、良い時点で 1 回切り替えるだけで中央値 1.49 倍速くなりえます。"
                "ただし切り替えのコストを無視した上限です。"
                "Kostovska らはこれを実際に動く手法にしました。"
                "まず CMA-ES を短く走らせ、評価済みの点から特徴を計算します。"
                "各手法の成績を予測し、CMA-ES の状態を引き継いで最良の手法に切り替えます。"
                "追加の評価は要りません。")
    math(s, r"1.49{\times}", MX, BODY_T + I(0.05), size=60, color=BLUE)
    callout(s, MX, BODY_T + I(1.4), I(2.9), I(0.9), "an upper bound from past runs",
            tip=(MX + I(1.2), BODY_T + I(0.95)))
    text(s, MX + I(3.15), BODY_T - I(0.05) + I(0.2), SW - 2 * MX - I(3.15), I(1.2), [[B("Kostovska et al. 2022 need no extra evaluations")]])
    y = BODY_T + I(2.9)
    steps = [("run CMA-ES\nbriefly", TINT_ES, BLUE), ("features from\nits samples", TINT, INK),
             ("predict how each\nalgorithm would do", TINT, INK), ("switch and keep\nCMA-ES's state", TINT_DE, VERM)]
    w = I(2.6)
    for k, (t_, fill, col) in enumerate(steps):
        x = MX + k * (w + I(0.55))
        node(s, x, y, w, I(1.2), t_, fill=fill, color=col, size=T_SEC)
        if k < 3:
            arrow(s, x + w + I(0.05), y + I(0.6), x + w + I(0.5), y + I(0.6), color=INK)
    source(s, "Vermetten et al., GECCO 2020.  Kostovska et al., PPSN 2022.")


# ── Learned & generated ───────────────────────────────────────────────────
def s_metabbo():
    sec("Learned & generated")
    s = content("Rules learned on many problems do not yet beat CMA-ES",
                "配分や設定の規則を多くの問題で学習させる研究で、メタブラックボックス最適化と呼ばれます。"
                "下で DE などが問題を解き、上の規則が集団の広がりや進み具合を見て、演算子や F と CR を決めます。"
                "改善量を報酬にして強化学習で鍛え、訓練に使っていない問題で試します。"
                "DE-DDQN は演算子の選択を、LDE は F と CR を、GLEET は広く探すか詰めるかを学びます。"
                "2024 年の RL-DAS は実行中に DE の手法そのものを切り替え、切り替え前の状態を引き継ぎます。"
                "ただし MetaBox の比較では、標準的なテスト関数では CMA-ES など人手の手法がまだ強いです。")
    node(s, MX, BODY_T - I(0.05), I(3.6), I(1.0), "learned rule", fill=INK, color=WHITE)
    node(s, MX, BODY_T + I(2.5), I(3.6), I(1.0), "optimizer\nsuch as DE", fill=TINT_DE, color=VERM)
    arrow(s, MX + I(0.9), BODY_T + I(1.0), MX + I(0.9), BODY_T + I(2.45), color=INK)
    arrow(s, MX + I(2.7), BODY_T + I(2.45), MX + I(2.7), BODY_T + I(1.0), color=INK)
    text(s, MX + I(1.0), BODY_T + I(1.2), I(1.5), I(1.1), [[B("action", size=T_SMALL)],
         {"runs": [R("operator, F, CR", MUTED, size=T_SMALL)], "gap": 0}], size=T_SMALL)
    text(s, MX + I(2.8), BODY_T + I(1.2), I(1.6), I(1.1), [[B("state", size=T_SMALL)],
         {"runs": [R("spread, progress", MUTED, size=T_SMALL)], "gap": 0},
         {"runs": [B("reward", size=T_SMALL)], "gap": 4},
         {"runs": [R("improvement", MUTED, size=T_SMALL)], "gap": 0}], size=T_SMALL)
    x = I(5.3)
    for k, (nm, what) in enumerate([("DE-DDQN  2019", "picks a DE operator for each point"),
                                    ("LDE  2021", "sets F and CR for each point"),
                                    ("GLEET  2024", "balances wide search and focusing"),
                                    ("RL-DAS  2024", "switches among DE algorithms during the run")]):
        y = BODY_T - I(0.05) + k * I(0.92)
        text(s, x, y, SW - MX - x, I(0.9), [[B(nm)], {"runs": [R(what, MUTED, size=T_SEC)], "gap": 2}])
    source(s, "Ma et al., IEEE TEVC 30(2), 2026.  Guo et al., IEEE TSMC, 2024.  Ma et al., NeurIPS 2023.")


def s_llm_loop():
    s = content("LLMs now write the optimizer's code",
                "さらに LLM に手法のコードそのものを書かせる研究が増えています。"
                "LLM がコードを書き、ベンチマークで採点し、成績とエラーをプロンプトに戻して改良させます。"
                "EoH と ReEvo は主に組合せ最適化で、LLaMEA は BBOB の連続最適化で手法を生成しました。")
    cx = I(4.0)
    node(s, MX, BODY_T - I(0.05), I(2.6), I(1.1), "LLM", fill=INK, color=WHITE, size=T_HEAD)
    node(s, I(4.3), BODY_T - I(0.05), I(3.0), I(1.1), "optimizer\ncode", fill=TINT, size=T_BODY)
    node(s, I(4.3), BODY_T + I(2.35), I(3.0), I(1.1), "score on\nbenchmarks", fill=TINT, size=T_BODY)
    arrow(s, MX + I(2.6), BODY_T + I(0.50), I(4.25), BODY_T + I(0.50), color=INK)
    arrow(s, I(5.8), BODY_T + I(1.07), I(5.8), BODY_T + I(2.30), color=INK)
    arrow(s, I(4.25), BODY_T + I(2.90), MX + I(1.3), BODY_T + I(2.90), color=INK)
    arrow(s, MX + I(1.3), BODY_T + I(2.90), MX + I(1.3), BODY_T + I(1.10), color=INK)
    text(s, MX + I(1.45), BODY_T + I(1.70), I(2.6), I(0.8), "score and errors\ngo into the prompt", size=T_SEC, color=MUTED)
    x = I(8.2)
    for k, (nm, what) in enumerate([("EoH  2024", "each candidate is an idea in words plus its code"),
                                    ("ReEvo  2024", "the LLM compares good and bad code and writes hints"),
                                    ("LLaMEA  2025", "writes continuous optimizers, scored on BBOB")]):
        y = BODY_T - I(0.05) + k * I(1.3)
        text(s, x, y, SW - MX - x, I(1.2), [[B(nm)], {"runs": [R(what, MUTED, size=T_SEC)], "gap": 2}])
    source(s, "Liu et al., ICML 2024.  Ye et al., NeurIPS 2024.  van Stein & Bäck, IEEE TEVC 29(2), 2025.")


def s_llamea():
    s = content("The LLM-written optimizer beats defaults, not tuned CMA-ES",
                "LLaMEA が生成した最良の手法は既定の CMA-ES や DE を上回りましたが、調整した CMA-ES には届きませんでした。"
                "中身は JADE に近い適応型 DE だと著者自身が述べています。"
                "Quantum Flux という名前も LLM が付けたものです。"
                "後続の研究は、生成コードが繰り返すうちに複雑になることと、公平に比べると単純な基準手法でも十分戦えることを指摘しています。")
    picture_centered(s, "llamea.png", (MX + I(8.6)) // 2, BODY_T - I(0.05), w=I(7.6))
    x = I(8.9)
    text(s, x, BODY_T - I(0.05), SW - MX - x, I(4.2), [
        [R("A JADE-like DE inside")],
        [R("Code keeps growing")],
        [R("Simple baselines hold up")],
    ], gap=24)
    source(s, "van Stein & Bäck, IEEE TEVC 29(2), 2025.")


# ── Summary ────────────────────────────────────────────────────────────────
def s_compare():
    sec("Summary")
    s = content("Cheap signals see little, richer ones cost more",
                "手がかりごとに見えるものと払うものが違います。"
                "成功の履歴は追加の評価が要らず探索の段階に追従できますが、短期的で雑音を含みます。"
                "特徴量は問題の形を見ますが、計算に評価を使い、見たことのない種類の問題では外れることがあります。"
                "学習した規則は両方を使えますが、訓練が重く、まだ人手の手法を明確には超えていません。"
                "LLM は手法全体を作り直せますが、中身は既存手法の組み替えであることが多いです。")
    cols = [("recent\nsuccess", "sig_success.png", "free and follows the search as it moves", "short-term and noisy"),
            ("problem\nfeatures", "sig_features.png", "sees the problem's shape", "costs samples and can miss on new problems"),
            ("learned\nrule", "sig_learned.png", "can use both signals", "costly to train and not yet ahead"),
            ("LLM-written\ncode", "sig_llm.png", "redesigns the whole method", "often recombines known methods")]
    w = (CW - 3 * I(0.3)) / 4; top = BODY_T - I(0.05); h = I(4.6)
    for k, (nm, icon, pro, con) in enumerate(cols):
        card(s, MX + k * (w + I(0.3)), top, w, h, icon, [
            *[{"runs": [B(ln)], "gap": 0} for ln in nm.split("\n")],
            {"runs": [B("+  ", BLUE, size=T_SEC)] + [R(pro, size=T_SEC)], "gap": 12},
            {"runs": [B("−  ", VERM, size=T_SEC)] + [R(con, size=T_SEC)], "gap": 10}], icon_w=I(2.1))



def s_agenda():
    s = content("Two building blocks and their combination",
                "今日の流れです。"
                "まず部品になる二つの手法、CMA-ES と DE の仕組みを、更新式と実際の動きで説明します。"
                "次に、この二つを一つの実行の中で組み合わせる方法を見ます。"
                "最後に、組み合わせた部品が本当に効いているかを調べた研究を紹介します。")
    w = (CW - 3 * I(0.3)) / 4; top = BODY_T - I(0.05); h = I(3.9)
    cards = [("CMA-ES", "flow_cma_update.png", "Covariance learning of a normal distribution", BLUE),
             ("DE", "flow_de_mut.png", "New points from differences in the population", VERM),
             ("Combination", "agenda_comb.png", "Allocation of new points, fixed or learned", INK),
             ("Component effects", "agenda_parts.png", "Comparison with components removed", INK)]
    for k, (nm, icon, what, col) in enumerate(cards):
        x = MX + k * (w + I(0.3))
        box(s, x, top, w, h, fill=TINT)
        picture_fit(s, icon, x + I(0.3), top + I(0.3), w - I(0.6), I(1.2))
        text(s, x + I(0.2), top + I(1.55), w - I(0.4), I(0.85), [[B(nm, col)]], anchor=MSO_ANCHOR.BOTTOM,
             align=PP_ALIGN.CENTER)
        text(s, x + I(0.3), top + I(2.6), w - I(0.6), I(1.2), what, size=T_SEC, align=PP_ALIGN.CENTER)


def s_summary():
    sec("Summary")
    s = content("Summary",
                "今日の要点を三つにまとめます。"
                "一つ目は研究の方向です。"
                "幅広い関数で最適解を見つけるために、研究は部品を新しく作る、改良する、組み合わせる、の三つの方向で進んでいます。"
                "改良は、親の選択、パラメータ制御、集団の大きさ、再スタートといった設計の選択肢の一つを変えます。組み合わせはその三つ目の方向で、今日の話題です。"
                "ただし CEC の優勝手法を見ると、2022 年より後は、2024 年の L-SRTDE のような一つの DE か、2025 年の RDEx のような DE の演算子の組み合わせです。"
                "CMA-ES のような手法をまるごと組み合わせた手法は勝っていません。"
                "二つ目は組み合わせ方です。"
                "評価をどの手法に配るかという配分と、手法の間で何を渡すかという協調の二つの問いがありました。"
                "配分は実行前に決める手法と実行中に学ぶ手法があり、LSHADE-SPACMA は細長い谷で序盤に CMA-ES へ多く配りました。"
                "協調では、集団全体から共分散を学ぶと、私たちの測定で谷の形をずっと早く学べました。固有ベクトル交叉は回転した谷で DE を大きく良くしました。"
                "三つ目は効果です。"
                "私たちの BBOB の測定で、LSHADE-SPACMA は 17 番の Schaffer F7 を 20 回中 15 回解き、部品はどちらも一度も解けませんでした。"
                "一方、CMA-ES が解く 12 番は解けなくなりました。"
                "CEC 2022 の問題では、EA4eig の 2 つの部品の組み合わせが 4 つすべてより強くなりました。部品を足せば良くなるとは限りません。")
    cols = [("Approaches", "Three directions of research", "sum_col1.png",
             [R("Combination of methods, next to new and improved components")]),
            ("Combining", "Allocation and cooperation", "sum_col2.png",
             [R("Evaluations to the better method, information shared between methods")]),
            ("Effects", "BBOB and CEC 2022", "sum_col3.png",
             [R("Hard functions solved, but more components not always better")])]
    gap = I(0.3); w = (CW - 2 * gap) // 3; top = BODY_T - I(0.05); h = I(4.75); pad = I(0.25)
    for k, (hd, ask, pic_, found) in enumerate(cols):
        x = MX + k * (w + gap)
        box(s, x, top, w, h, fill=TINT)
        text(s, x + pad, top + pad, w - 2 * pad, I(0.42), [[B(hd)]], size=T_BODY, align=PP_ALIGN.CENTER)
        tq = text(s, x + I(0.1), top + pad + I(0.48), w - I(0.2), I(0.36), ask, size=T_SEC, color=MUTED,
                  align=PP_ALIGN.CENTER)
        tq.text_frame.word_wrap = False
        pic = picture_fit(s, pic_, x + pad, top + I(1.45), w - 2 * pad, I(1.95))
        text(s, x + pad, top + I(3.62), w - 2 * pad, I(1.0), [found], size=T_SEC + 2, align=PP_ALIGN.CENTER,
             spacing=0.95)

def s_open():
    s = content("Open problems",
                "残された課題は三つです。"
                "一つ目は部品の寄与です。"
                "部品が多いほど不具合や不要な部品が隠れるので、部品を外して比べることを標準にすべきです。"
                "二つ目は報酬の測り方です。"
                "改善量は短期的で雑音を含み、大きく進める段階の方法に偏ります。"
                "三つ目は公平な比較です。"
                "調整の手間や順位の付け方で結論が変わります。"
                "一つ目と三つ目は、部品を外した比較と、同じ予算での調整で確かめられます。"
                "二つ目には、改善の大きさではなく順位で測るなど、雑音に強い報酬が提案されています。")
    w = (CW - 2 * I(0.4)) / 3; top = BODY_T - I(0.05); h = I(3.35)
    for k, (icon, hd, d, key) in enumerate([
            ("icon_parts.png", "Component effects", "Hidden bugs in large combinations",
             "biedrzycki"),
            ("sig_reward.png", "Reward signals", "Short-term, noisy improvement", "fialho"),
            ("icon_fair.png", "Fair comparison", "Equal tuning before comparison", "biedrzycki2024")]):
        card(s, MX + k * (w + I(0.4)), top, w, h, icon, [
            [B(hd), R(" " + mark([key]), MUTED, size=14, base=30000)], {"runs": [R(d, size=T_SEC)], "gap": 8}],
             icon_w=I(2.0))
    source(s, sorted(["biedrzycki", "fialho", "biedrzycki2024"], key=cite), headline=False)

def s_appendix():
    """Divider before the slides that left the main flow; they keep their chapter in the header."""
    global APPENDIX
    APPENDIX = True
    s = slide()
    text(s, MX, I(2.6), CW, I(0.9), "Appendix", size=T_TITLE, bold=True)
    text(s, MX, I(3.5), CW, I(0.5), "Further runs and details", size=T_SEC, color=MUTED)
    for sh in s.shapes:
        sh.name = "chrome"
    s.notes_slide.notes_text_frame.text = ("ここからは付録です。本編から外した追加の実行結果と細部の説明を、元の章の順に置いています。"
                                           "質問に応じて使います。")


def s_refs():
    """All references on one slide, in two columns (first half left), one per line."""
    REF_SHOWN.extend(ORDER)
    items = [f"[{k + 1}] {REFS[key]}" for k, key in enumerate(ORDER)]
    half = (len(items) + 1) // 2
    s = content("References", "参考文献です。スライドの番号に対応しています。")
    # numbers in their own right-aligned column, so every entry starts on one line; the block sits in the
    # middle of the body, and the right column ends at the right margin
    nums = [[f"[{k + 1}]" for k in range(len(ORDER))][:half], [f"[{k + 1}]" for k in range(len(ORDER))][half:]]
    ents = [[REFS[key] for key in ORDER][:half], [REFS[key] for key in ORDER][half:]]
    nw = I(text_width("[26]", 15) + 0.02); lh = I(15 * 1.05 / 72 + 2 / 72)   # tight rows keep 34 entries clear of the page number
    hgt = half * lh; top = (I(1.45) + I(6.85)) // 2 - hgt // 2
    right_w = I(max(text_width(e, 15) for e in ents[1]) + 0.1)
    xs = [MX, SW - MX - right_w - nw - I(0.08)]
    for c in range(2):
        text(s, xs[c], top, nw, hgt, nums[c], size=15, gap=2, color=MUTED, align=PP_ALIGN.RIGHT).name = "chrome"
        text(s, xs[c] + nw + I(0.08), top, right_w if c else xs[1] - xs[0] - nw - I(0.3), hgt, ents[c], size=15,
             gap=2).name = "chrome"

def s_examples():
    s = content("Examples of black-box optimization",
                "ブラックボックス最適化が実際に要る場面を、三つの例で示します。"
                "どの例も、こちらが選ぶ変数と、試すと返ってくる目的の値があり、1 回の評価に時間がかかります。"
                "ニューラルネットでは学習率などを選び、検証誤差を見ます。1 回の評価はネットワークを最後まで学習させることで、この例では 5 分から 30 分かかります。"
                "Loshchilov と Hutter はこれを CMA-ES で行い、30 台の GPU で並列に評価しました。"
                "アンテナでは針金の長さと角度を選び、時間のかかる電磁界シミュレーションで仕様に合うかを測ります。"
                "こうして設計したアンテナが 2006 年に NASA の ST5 衛星に載りました。"
                "ロボットでは制御器の重みを選び、物理シミュレータでどれだけ歩けたかを測ります。"
                "Salimans らは進化戦略で、シミュレーションの中の人型ロボットを歩かせました。"
                "どれも試せば値は返ってきますが、中の式は見えません。"
                "値だけで探す方法として、まず思いつくものを次に見ます。")
    cols = [("Network tuning", "ex_nn.png", ["Training settings", "Validation error", "Long training run"]),
            ("Antenna design", "ex_antenna.png", ["Wire shape", "Match to the specification", "Long antenna simulation"]),
            ("Robot walking", "ex_robot.png", ["Controller weights", "Distance walked", "Long physics simulation"])]
    rows = ["Variables", "Objective", "One evaluation"]
    lab_w = I(2.15); w = (CW - lab_w) / 3
    top = BODY_T - I(0.05); hh = I(1.75); rh = I(0.62)
    for k, (nm, icon, vals) in enumerate(cols):
        x = MX + lab_w + k * w
        picture_fit(s, icon, x + I(0.3), top, w - I(0.6), I(1.05))
        key = ["loshchilov", "hornby", "salimans"][k]
        # the name is centred on the column (as the values below it are); the marker hangs after it
        nw = I(text_width(nm, T_BODY, True))
        text(s, x + (w - nw) // 2, top + I(1.15), nw + I(0.6), I(0.45),
             [[B(nm), R(" " + mark([key]), MUTED, size=18, base=30000)]]).text_frame.word_wrap = False
    for r_, lab in enumerate(rows):
        y = top + hh + r_ * rh
        ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, MX, y, MX + CW, y)
        ln.line.color.rgb = BORDER; ln.line.width = Pt(1.25)
        text(s, MX + I(0.1), y, lab_w - I(0.1), rh, lab, size=T_SEC, bold=True,
             color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
        for k, (_, _, vals) in enumerate(cols):
            text(s, MX + lab_w + k * w, y, w, rh, vals[r_], size=T_SEC, align=PP_ALIGN.CENTER,
                 anchor=MSO_ANCHOR.MIDDLE)
    yb = top + hh + 3 * rh
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, MX, yb, MX + CW, yb)
    ln.line.color.rgb = BORDER; ln.line.width = Pt(1.25)
    source(s, ["loshchilov", "hornby", "salimans"], headline=False)


def s_hard():
    s = content("Limits of local search",
                "勾配がないとき、まず思いつくのは、今の点の近くを試して良ければ移るという方法です。"
                "図は縦横に一歩ずつ試し、良くならなければ歩幅を半分にする方法で、どちらも 100 回評価しました。"
                "左の小さな谷がたくさんある地形では、近くの局所解に入ると周りはすべて悪いので、そこから出られません。"
                "右の斜めに細長い谷では、試す向きが谷の向きとずれています。"
                "そのため階段のように細かく進むしかなく、100 回では最適解に届きません。"
                "しかもどちらの地形かは外からは分かりません。"
                "次に、一点ではなく点の集まりで探す方法を見ます。")
    picture_centered(s, "slope_fails.png", SW // 2, BODY_T - I(0.05), h=I(4.7))


def s_goal():
    s = content("Goal and problem",
                "ここまでの話をまとめて、この分野の目的と難しさを述べます。"
                "進化計算の研究の目的は、幅広い関数で最適解を見つけられる探し方を作ることです。"
                "すべての関数で一番良い探し方は存在しないので、どんな関数でもとは言いません。"
                "左の図のように、散らばった集団が世代を重ねて最適解に集まる探し方が理想です。そのために、前のスライドの 1 世代の手順の規則を工夫します。"
                "ところが、どの探し方にも効く関数と効かない関数があります。"
                "局所解がたくさんある地形では、点を広く散らす探し方が必要です。"
                "斜めに細長い谷では、その向きに沿って進む探し方が必要です。"
                "しかも新しい問題がどちらの地形かは、事前に分かりません。"
                "では、この分野はこれにどう取り組んでいるかを、次のスライドで見ます。")
    from figs import GP
    top = BODY_T - I(0.05)
    pic = picture(s, "goal_problem.png", MX, top + I(0.95), w=CW)
    sc = pic.width / I(GP["FW"])
    pad = I(0.2)
    heads = [("Goal", "Optimum on many functions"), ("Problem", "A different search for each landscape")]
    for (x0, x1), (hd, sub) in zip(GP["blocks"], heads):
        bx = pic.left + int(I(x0) * sc)
        b_ = box(s, bx, top - pad, int(I(x1 - x0) * sc), pic.top + pic.height + pad - (top - pad), fill=TINT)
        tree = s.shapes._spTree; tree.remove(b_._element); tree.insert(2, b_._element)   # behind the figure
        cx = bx + int(I(x1 - x0) * sc) // 2
        text(s, cx - I(2.5), top, I(5.0), I(0.45), [[B(hd)]], align=PP_ALIGN.CENTER)
        text(s, cx - I(2.5), top + I(0.45), I(5.0), I(0.4), sub, size=T_SEC, color=MUTED, align=PP_ALIGN.CENTER)


def s_approach():
    s = content("Approaches in evolutionary computation",
                "この問題に、進化計算の研究は大きく三つの方向で取り組んでいます。"
                "どの図も、進化計算の 1 世代のスライドと同じ地形と、同じ 6 つの灰色の親の点を使っています。"
                "一つ目は、新しい点を作る新しい規則を作る方向です。四つの例を並べました。"
                "左上は、良い点のまわりに正規分布を置き、そこから新しい点を引く規則で、CMA-ES の考え方です。"
                "右上は、2 点の差、黒い矢印を縮めて別の点に足す規則で、DE の考え方です。"
                "左下は粒子群最適化 PSO で、点が速度を持ち、自分がこれまでに見つけた一番良い点、白抜きの丸と、群れ全体の一番良い点に引き寄せられて動きます。"
                "右下は遺伝的アルゴリズム GA の交叉で、二つの親が作る箱の中、またはそのまわりに子を作ります。この図は blend crossover と呼ばれる形です。"
                "CMA-ES と DE は、このあと詳しく説明します。"
                "二つ目は、すでにある手法の一部を良くする方向です。"
                "図は同じ地形で CMA-ES を実際に走らせたものです。白い丸が出発点、線が分布の平均の通った道です。"
                "左の 1 世代 6 点の CMA-ES は、最適解の隣の局所解で止まります。"
                "右は、止まったら点の数を増やして始め直す改良、IPOP-CMA-ES の考え方で、24 点で始め直すと最適解に届きました。"
                "他にも、F と CR のような設定を実行の中で学ぶ SHADE、集団を小さくしていく L-SHADE、親の選び方を変える SPS などの改良があり、DE の改良は 2024 年の L-SRTDE まで続いています。"
                "三つ目が、いくつかの規則を一つの実行の中で組み合わせる方向で、今日の話題です。"
                "同じ親から、正規分布の点と差の点を一緒に作ります。"
                "右の棒は、新しい点をどちらの規則にどれだけ作らせるかの割合です。この割合をどう決めるかが配分の問題です。"
                "また、正規分布は朱色の点も含めた集団全体から作れるので、手法の間で情報をやり取りできます。これが協調です。"
                "一つの実行の中で手法を組み合わせる方法は、Talbi が 2002 年に分類しています。付録の Ways of combining がその分類です。"
                "問題ごとに手法を一つ選ぶ話は、Rice が 1976 年に定式化した手法選択問題で、今日の話は一つの実行の中で組み合わせる点が違います。"
                "このあと、部品になる CMA-ES と DE を説明します。")
    from figs import AP, _ap_layout
    keys = ["hansen2001", "storn", "kennedy1995", "holland1975", "auger2005", "talbi2002"]
    for k in keys:
        cite(k)                                   # numbered in reading order: cards left to right
    pic = picture(s, "approaches.png", MX, BODY_T - I(0.05), w=CW)
    sc = pic.width / I(AP["FW"])
    Y = lambda y: pic.top + int(I(AP["FH"] - y) * sc)
    X = lambda x: pic.left + int(I(x) * sc)
    sup = lambda k: R(" " + mark([k]), MUTED, size=14, base=30000)
    heads = [("New components", None, "A new rule for new points"),
             ("Improved components", None, "An existing method, improved"),
             ("Combination of methods", "talbi2002", "Several rules in one run")]
    for (x0, x1), (hd, key, sub) in zip(AP["cards"], heads):
        w = X(x1) - X(x0)
        text(s, X(x0), Y(AP["FH"] - 0.14), w, I(0.42), [[B(hd)] + ([sup(key)] if key else [])], size=20,
             align=PP_ALIGN.CENTER)
        text(s, X(x0), Y(AP["FH"] - 0.53), w, I(0.36), [[R(sub, MUTED)]], size=T_SEC, align=PP_ALIGN.CENTER)
    caps = [[[B("CMA-ES", BLUE), R(" 2001", MUTED), sup("hansen2001")]],
            [[B("DE", VERM), R(" 1997", MUTED), sup("storn")]],
            [[B("PSO"), R(" 1995", MUTED), sup("kennedy1995")]],
            [[B("GA"), R(" 1975", MUTED), sup("holland1975")]],
            [[B("CMA-ES", BLUE)]],
            [[B("Improved", BLUE)], [B("CMA-ES", BLUE), sup("auger2005")]],
            [[R("Two rules on")], [R("one population")]],
            [[R("Share of")], [R("new points")]]]
    for (card, x, y, P), lines in zip(_ap_layout(), caps):
        cx = X(x + P / 2)
        tb = text(s, cx - I(1.5), Y(y - 0.1), I(3.0), I(0.7), [{"runs": l_, "gap": 0} for l_ in lines], size=T_SEC,
                  align=PP_ALIGN.CENTER, spacing=1.0)
        tb.text_frame.word_wrap = False
    source(s, keys, headline=False)


def s_bbob():
    s = content("BBOB benchmark",
                "手法を比べるときの標準のテスト関数群が BBOB です。Black-Box Optimization Benchmarking の略です。"
                "24 個の関数が、性質によって五つの群に分かれています。図は各関数を 2 変数で描いたもので、濃いほど値が低く、星が最適解です。"
                "一つ目の群は変数分離可能な関数で、変数を一つずつ最適にすれば解けます。"
                "二つ目と三つ目は、谷の細長さ、つまり条件数が中くらいの関数と大きい関数です。三つ目は局所解のない単峰の関数です。"
                "四つ目と五つ目は局所解の多い多峰の関数です。"
                "四つ目は全体として一つの大きな谷の形があり、五つ目はその形が弱く、どこに最適解があるかの手がかりが少ない関数です。"
                "例えば 17 番は Schaffer の F7、20 番は Schwefel、21 番は 101 個の山を重ねた Gallagher の関数です。"
                "背景の目的で言った幅広い関数とは、こうした 24 個の関数のことです。特に四つ目と五つ目の群が難しい関数です。次のスライドで、この 24 関数で二つの組み合わせを部品と比べます。")
    picture_centered(s, "bbob_groups.png", SW // 2, BODY_T - I(0.05), w=I(11.6))
    source(s, ["hansen2009bbob"], "Note: Each function drawn in 2 variables, darker for lower values | "
                                  "Star at the optimum, functions from the ioh package used in our runs")


def s_ea():
    s = content("Evolutionary algorithms",
                "近くを試すだけでは閉じ込められるので、点の集まりで探す進化計算を使います。"
                "上の段は集団が世代ごとに変わる様子で、散らばった点が星の印の最適解のまわりに集まっていきます。"
                "矢印 1 本が 1 世代で、g は世代の番号です。"
                "下の枠は最初の矢印の中身で、1 世代は三つの段階でできています。"
                "1 は親の選択です。新しい点の元にする点を選びます。この例では 10 点のうち良い 5 点です。"
                "2 は新しい点の生成です。この例では、選んだ点のまわりに 2 点ずつ試します。"
                "3 は生存者の選択です。この例では、元の 10 点と新しい 10 点を合わせた 20 点から良い 10 点を残します。"
                "どの段階のやり方も手法ごとに違います。次に、この分野が何を目指し、何が難しいかを見ます。")
    picture_centered(s, "ea_cycle.png", SW // 2, BODY_T, h=I(4.95))      # leaves air under the headline and above the page number


def s_design():
    s = content("Design choices of evolutionary algorithms",
                "進化計算を作るときに決めることを、前のスライドの 1 世代の図の上に並べました。"
                "左が毎世代の三つの段階です。"
                "親の選択の例は SPS です。長い間良くならない点があると、変異と交叉の親を、成功した点をためた記録から取ります。"
                "新しい点の生成は、このあと説明する CMA-ES と DE がそれぞれの代表です。"
                "生存者の選択は、DE では新しい点と元の点の 1 対 1 の比較、CMA-ES では λ 個の新しい点のうち良い μ 個を使います。"
                "右は実行全体にわたる選択肢です。"
                "パラメータ制御は、設定を実行の中で学ぶことです。例は SHADE で、右の線は実際に走らせたときの CR の推移です。"
                "集団の大きさは、例えば L-SHADE のように、評価が進むにつれて点を減らします。"
                "再スタートは、止まったら新しく始め直すことです。IPOP-CMA-ES は始め直すたびに点の数を 2 倍にします。右の線は回転した Rastrigin 関数での実際の実行で、点線が再スタートです。"
                "研究は、こうした部品を新しく作るか、改良するか、組み合わせるかのどれかです。")
    pic = picture(s, "design_choices.png", MX, BODY_T - I(0.05), w=CW)
    from figs import DC, _dc_layout
    xs, py, ix, rows = _dc_layout()
    sc = pic.width / I(DC["FW"])
    Y = lambda y: pic.top + int(I(DC["FH"] - y) * sc)
    X = lambda x: pic.left + int(I(x) * sc)
    sup = lambda k: R(" " + mark([k]), MUTED, size=14, base=30000)
    S_ = DC["S"]
    ex_top = py - 0.1 - 0.68                       # under the two-line step names
    left = [[[B("SPS", VERM), R(" 2015", MUTED), sup("guo2015sps")]],
            [[B("CMA-ES", BLUE), R(" 2001", MUTED), sup("hansen2001")],
             [B("DE", VERM), R(" 1997", MUTED), sup("storn")]]]
    for k, lines in enumerate(left):
        cx = X(xs[k] + S_ / 2)
        text(s, cx - I(1.2), Y(ex_top), I(2.4), I(0.7), [{"runs": l_, "gap": 0} for l_ in lines], size=T_SEC,
             align=PP_ALIGN.CENTER, spacing=1.0)
    right = [("SHADE", VERM, " 2013", "tanabe2013"), ("L-SHADE", VERM, " 2014", "tanabe2014"),
             ("IPOP-CMA-ES", BLUE, " 2005", "auger2005")]
    for k, (nm, col, yr, key) in enumerate(right):
        text(s, X(ix + DC["icon"][0] + 0.3), Y(rows[k] - 0.64), I(3.0), I(0.35), [[B(nm, col), R(yr, MUTED), sup(key)]],
             size=T_SEC).text_frame.word_wrap = False
    source(s, sorted(["guo2015sps", "hansen2001", "storn", "tanabe2013", "tanabe2014", "auger2005"], key=cite),
           headline=False)


def _early(headline, note, items):
    """Three early methods as large cards: icon, name and year with its reference, one-line rule."""
    s = content(headline, note)
    gap = I(0.4); w = (CW - 2 * gap) / 3; h = I(3.3); used = []
    for k, (nm, yr, icon, what, key) in enumerate(items):
        x = MX + k * (w + gap); y = BODY_T - I(0.05)
        box(s, x, y, w, h, fill=TINT)
        picture_fit(s, icon, x + I(0.4), y + I(0.3), w - I(0.8), I(1.4))
        used.append(key)
        text(s, x + I(0.2), y + I(1.95), w - I(0.4), I(0.5),
             [[B(nm), R("  " + yr, MUTED, size=T_SEC), R(" " + mark([key]), MUTED, size=18, base=30000)]],
             align=PP_ALIGN.CENTER)
        text(s, x + I(0.2), y + I(2.5), w - I(0.4), I(0.5), what, size=T_SEC, align=PP_ALIGN.CENTER)
    source(s, used, headline=False)



def s_map():
    s = content("Allocation: fixed and learned methods",
                "組み合わせる手法を、各演算子に配る新しい点の割合をどう決めるかで分けます。"
                "上の段 Fixed は実行の前に決めておく手法、下の段 Learned は実行中に配分を変える手法です。横の位置は発表の年です。"
                "多くは実行中の成功から学びますが、RL-DAS は変え方の方策を実行の前に学び、実行中はそれに従って切り替えます。どちらも配分は実行中に変わります。"
                "どちらの考え方も 2009 年ごろからあり、2022 年より後の手法は Learned の段にあります。"
                "灰色の字は、それぞれの手法が何を固定しているか、そして手法の間で何を渡すかです。"
                "PAP は Population-based Algorithm Portfolio の略で、手法ごとに別の集団と予算を持たせ、一定の世代ごとに良い点をやり取りします。"
                "CoDE は Composite DE の略で、1 つの点から 3 つの演算子で 1 点ずつ作り、一番良いものを残します。"
                "HSES は Hybrid Sampling Evolution Strategy の略で、変数ごとに探す段階、CMA-ES の段階、もう一度変数ごとに探す段階を決まった順に行い、各段階は前の段階の集団から始めます。"
                "RL-DAS は、どの手法に切り替えるかを、多くの問題で前もって学習しておきます。切り替えるときに、各手法の記憶や成功の履歴を保存しておき、戻るときに戻します。"
                "次のスライドで、下の段の手法の報酬の測り方と、確率への変え方を見ます。")
    desc = {"Fixed": "Allocation set\nbefore the run", "Learned": "Allocation changed\nduring the run"}
    note_of = {"PAP": "Separate populations, best points exchanged", "CoDE": "Every operator on each point",
               "HSES": "Stages, each from the previous population",
               "RL-DAS": "Learned switching, each state kept"}   # what each fixes, and the cooperation of PAP, HSES, RL-DAS
    groups = [("Fixed", INK, TINT, [
                  ("Separate populations", [("PAP", 2010, "peng2010", False, "r")]),
                  ("Every operator on each point", [("CoDE", 2011, "wang2011", False, "r")]),
                  ("Stages in a fixed order", [("HSES", 2018, "zhang2018", True, "l")])]),
              ("Learned", INK, TINT, [            # one box type: both groups take the same tint
                  # rows are for legibility: the labels of close years go to different rows
                  ("Success rate or count", [("SaDE", 2009, "qin2009", False, "r"), ("EA4eig", 2022, "bujok", True, "l"),
                                             ("RDEx", 2025, "tao2026", True, "l")]),
                  ("Survivors", [("AMALGAM-SO", 2009, "vrugt2009", False, "r")]),
                  ("Switching", [("RL-DAS", 2024, "guo2024", False, "l")]),
                  ("Improvement", [("MOS", 2010, "latorre2010", False, "r"), ("IMODE", 2020, "sallam", True, "r")]),
                  ("Quality and spread", [("EBOwithCMAR", 2017, "kumar", True, "r")]),
                  ("Improvement", [("LSHADE-SPACMA", 2017, "mohamed", False, "l"),
                                   ("mLSHADE-RL", 2024, "chauhan2024", False, "l")])])]
    y0r, y1r = 2008.6, 2025.8
    xa, xb = MX + I(3.9), SW - MX - I(0.3)
    X = lambda yr: int(xa + (xb - xa) * (yr - y0r) / (y1r - y0r))
    rh, gap, y, pad = I(0.34), I(0.14), BODY_T - I(0.05), I(0.1)
    used = []
    for gname, gcol, tint, rows in groups:
        gh = len(rows) * rh + 2 * pad
        box(s, MX, y, CW, gh, fill=tint, line=None)
        # the group's name and, centred under it, what it means (no per-row labels)
        lw_ = I(3.0)
        # title, then its description: a clear gap after the title, the description's lines tight together
        text(s, MX + I(0.2), y, lw_, gh, [[B(gname, gcol, size=T_BODY)]] +
             [{"runs": [R(ln, MUTED, size=T_SMALL + 2)], "gap": 8 if k == 0 else 0}
              for k, ln in enumerate(desc[gname].split("\n"))],
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, spacing=0.95)
        for r_, (idea, items) in enumerate(rows):
            ry = y + pad + r_ * rh
            for nm, yr, key, win, side in items:
                cx, d = X(yr), I(0.18)
                shape(s, MSO_SHAPE.OVAL, cx - d // 2, ry + (rh - d) // 2, d, d, fill=gcol, line=gcol, lw=2.0)
                note = note_of.get(nm)
                if side == "r":
                    runs = [[B(nm, size=T_SEC), R(" " + mark([key]), MUTED, size=14, base=30000)] +
                            ([R("   " + note, MUTED, size=16)] if note else [])]
                    text(s, cx + I(0.14), ry, I(6.0), rh, runs, size=T_SEC, anchor=MSO_ANCHOR.MIDDLE)
                else:                                        # the note before the name, the name next to its dot
                    runs = [([R(note + "   ", MUTED, size=16)] if note else []) +
                            [B(nm, size=T_SEC), R(" " + mark([key]), MUTED, size=14, base=30000)]]
                    text(s, cx - I(6.14), ry, I(6.0), rh, runs, size=T_SEC, anchor=MSO_ANCHOR.MIDDLE,
                         align=PP_ALIGN.RIGHT)
                used.append(key)
        y += gh + gap
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, xa, y, xb, y)
    ln.line.color.rgb = LINE; ln.line.width = Pt(1.2)
    for yr in range(2009, 2026):                     # a tick every year, a label every four
        tk = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, X(yr), y, X(yr), y + I(0.1 if yr % 4 == 2 else 0.06))
        tk.line.color.rgb = LINE; tk.line.width = Pt(1.2)
    for yr in (2010, 2014, 2018, 2022):
        text(s, X(yr) - I(0.5), y + I(0.1), I(1.0), I(0.3), str(yr), size=T_SEC, color=MUTED, align=PP_ALIGN.CENTER)
    source(s, sorted(set(used), key=used.index), headline=False)


def s_fixed():
    s = content("Fixed methods",
                "実行前に配分を決める手法の 3 つの考え方を、新しい点のうち各演算子が作る割合の推移で描きました。"
                "PAP は Population-based Algorithm Portfolio の略です。手法ごとに別の集団と評価回数の予算を持たせ、ときどき良い点をやり取りします。"
                "CoDE は Composite DE の略です。1 つの点から 3 つの演算子で 1 点ずつ作り、一番良いものを残します。"
                "毎回 3 倍の評価回数を使います。"
                "HSES は Hybrid Sampling Evolution Strategy の略です。変数ごとに探す段階、CMA-ES の段階、もう一度変数ごとに探す段階を、決まった順に行います。"
                "どれも実行中の結果を見て割合を変えることはありません。"
                "図の割合は考え方を示すためのもので、論文の値ではありません。")
    pic = picture_centered(s, "fixed_shares.png", SW // 2, BODY_T + I(0.45), w=CW)
    names = [("PAP", "2010", "peng2010"), ("CoDE", "2011", "wang2011"), ("HSES", "2018", "zhang2018")]
    from figs import FIXED_GEOM
    x0, P, G = FIXED_GEOM; FW = 12.0                  # the figure's panel geometry, in its own inches
    sc = pic.width / I(FW)
    for k, (nm, yr, key) in enumerate(names):
        cx = pic.left + int(I(x0 + k * (P + G) + P / 2) * sc)
        text(s, cx - I(1.6), pic.top - I(0.56), I(3.2), I(0.4),      # TITLE_GAP above the panel
             [[B(nm, size=T_BODY), R("  " + yr, MUTED, size=T_SEC), R(" " + mark([key]), MUTED, size=14, base=30000)]],
             align=PP_ALIGN.CENTER)
    source(s, [k for _, _, k in names], "Note: Illustrative shares, not values from the papers",
           headline=False)


def s_reward_rule():
    s = content("Allocation: reward and operator choice",
                "実行中に配分を変える手法には、二つの焦点があります。各演算子の報酬をどう測るかと、報酬から演算子の選び方をどう決めるかです。"
                "左から、新しい点、報酬、演算子の選び方の三つの列で、左から右へ読みます。"
                "左の列は 1 世代に作った新しい点の例で、演算子ごとの帯です。塗りつぶした丸が改善した点、大きさが改善量です。真ん中の列の 3 つの報酬は、どれもこの同じ点から測ります。"
                "成功率で測ると DE 1 が一番です。自己適応型の DE である SaDE がこの測り方で、EA4eig は成功の回数を数えます。"
                "次の集団に生き残った点の数で測っても DE 1 です。AMALGAM-SO がこの測り方です。"
                "この例では親と比べて良ければ置き換えるので、生き残る点は改善した点と同じで、DE 1 は 10 点中 5 点、DE 2 は 10 点中 3 点、ES は 4 点中 1 点です。"
                "成功率は割合、生き残りは数なので、点を多く作った演算子ほど生き残りの数が増えます。"
                "改善量の合計で測ると、一度だけ大きく改善した ES が一番になります。MOS、LSHADE-SPACMA、IMODE がこの測り方です。"
                "同じ新しい点でも、何を成功とみなすかで多く配る演算子が変わります。"
                "右の列は、真ん中の一番上の成功率 0.50、0.30、0.25 を報酬 q_k にして、3 つの規則に通した結果です。矢印のとおり、3 つの規則とも同じ成功率を使います。名前が太字の演算子が、その規則で一番多く使われます。"
                "Probability matching は報酬にほぼ比例させるので、どの演算子にも点が配られます。"
                "K は演算子の数、p_min は確率の下限で、ここでは 0.1 です。報酬 0.50、0.30、0.25 から、0.43、0.30、0.27 になります。"
                "Adaptive pursuit は、いま最良の演算子の確率を上限 p_max に近づけ、他は下限に近づけます。棒は同じ報酬が続いたときに行き着く値です。"
                "UCB bandit は確率を出しません。平均の報酬に、あまり使っていない演算子ほど大きいボーナス、斜線の部分を足して、最大の演算子を一つ選びます。ここでは使った回数の少ない ES が選ばれました。"
                "UCB の t はそれまでに演算子を選んだ総回数、n_k は演算子 k を選んだ回数、c はボーナスの重みです。")
    picture_centered(s, "reward_rule.png", SW // 2, BODY_T - I(0.12), w=CW)
    source(s, ["thierens", "fialho"], "Note: Illustrative new points, lower bound 0.1, illustrative use counts for UCB",
           headline=True)


def s_early():
    _early("The first methods fixed the allocation in advance",
           "初期の手法の一つ目の系統は、配分を実行前に決めておく手法です。"
           "CoDE は 3 つの演算子で 1 点ずつ作り、最良を残します。"
           "PAP は手法ごとに集団と予算を先に決め、良い点をやり取りします。"
           "HSES は変数ごとの探索と CMA-ES を決まった順に行います。"
           "どれも実行中には何も学びません。",
           [("CoDE", "2011", "icon_code.png", "Best of three operators", "wang2011"),
            ("PAP", "2010", "icon_pap.png", "Own population and budget", "peng2010"),
            ("HSES", "2018", "icon_hses.png", "Stages in a fixed order", "zhang2018")])


def s_early2():
    _early("Later methods favour the operators that succeed",
           "二つ目の系統は、実行中に成功した演算子に多く配る手法です。"
           "SaDE は直近の成功率に比例した確率で演算子を選びます。"
           "AMALGAM-SO は生き残った点の数で、MOS は改善量で選択確率を動かします。"
           "後の競技会の手法は、このループを保って規則だけを変えます。",
           [("SaDE", "2009", "icon_sade.png", "Probability by success rate", "qin2009"),
            ("AMALGAM-SO", "2009", "icon_amalgam.png", "Probability by survivors", "vrugt2009"),
            ("MOS", "2010", "icon_mos.png", "Probability by improvement", "latorre2010")])

def s_imode():
    s = content("One IMODE generation turns improvement into new shares",
                "IMODE の規則を 1 世代分、数字で追います。"
                "今の選択確率が 40、35、25% なら、100 個の新しい点をその割合で 3 つの演算子に作らせます。"
                "評価して、演算子ごとに平均の改善率を求めます。ここでは 0.5、1.2、0.3% でした。"
                "これを合計で割ると 25、60、15% になり、10 から 90% の範囲に収めたものが次の選択確率です。"
                "良い点に向かう DE が改善したので、次の世代はその演算子に多く配られます。")
    picture_centered(s, "imode_step.png", SW // 2, BODY_T - I(0.05), h=I(3.8))


def ea4_page(s, stage):
    method_strip(s, "EA4eig", "Bujok & Kolenovský, 2022", f"ea4_page_{stage}.png", ["bujok"], HYB)


def s_ea4eig():
    s = content("EA4eig",
                "もう一つ、表の EA4eig を詳しく見ます。2022 年に発表された、4 つの手法を組み合わせた手法です。"
                "CoBiDE、IDEbd、CMA-ES、jSO の 4 つの部品が、一つの集団を進めます。"
                "毎世代、成功回数 s_h に比例した確率でルーレットを回し、当たった一つの部品だけがその世代を進めます。"
                "DE 系の 3 つでは、試行点が親に勝つたびに成功を 1 と数えます。"
                "CMA-ES では、生成した点が集団の最悪の点に勝つたびに 1 と数えます。"
                "右下は IDEbd が当たって 4 回成功した例で、回数が 9 から 13 に増え、次に当たる確率が上がります。"
                "図の回数は説明のための例です。")
    ea4_page(s, "intro")
    full_name(s, "Cooperative model of four evolutionary algorithms with eigen crossover")


def s_ea4_reset():
    s = content("EA4eig",
                "成功回数の戻し方です。"
                "条件は、4 つの部品の確率のうち一番低いものが 20 分の 1 を下回ることです。"
                "そのとき、全員の成功回数を初期値の 2 に戻します。"
                "一度うまくいかなかった部品にも、また試す機会が回ってきます。"
                "左は、この規則を仮定した成功率で 60 世代回したものです。EA4eig の実際の部品ではありません。"
                "成功率の高い部品の確率が育ち、低い部品が 20 分の 1 を割るたびに、三角の位置で全員が同じ確率に戻ります。")
    ea4_page(s, "reset")


def flow(s, steps, y, h=I(1.1), loop_label=None, fills=None, icons=None):
    """Boxes left to right joined by arrows, with an arrow looping back from the last to the first."""
    n = len(steps); gap = I(0.55)
    w = (CW - (n - 1) * gap) / n
    xs = [MX + k * (w + gap) for k in range(n)]
    for k, t_ in enumerate(steps):
        if icons:                                   # a small picture of the step above its box
            picture_fit(s, icons[k], xs[k], y - I(1.35), w, I(1.2))
        fill, col = (fills[k] if fills else (TINT, INK))
        node(s, xs[k], y, w, h, t_, fill=fill, color=col, size=T_SEC)
        if k < n - 1:
            arrow(s, xs[k] + w + I(0.05), y + h // 2, xs[k + 1] - I(0.05), y + h // 2, color=INK)
    yb = y + h + I(0.45)
    arrow(s, xs[-1] + w // 2, y + h + I(0.05), xs[-1] + w // 2, yb, color=INK, weight=2.5).line.fill.background() if False else None
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, xs[-1] + w // 2, y + h, xs[-1] + w // 2, yb)
    ln.line.color.rgb = INK; ln.line.width = Pt(2.5)
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, xs[-1] + w // 2, yb, xs[0] + w // 2, yb)
    ln.line.color.rgb = INK; ln.line.width = Pt(2.5)
    arrow(s, xs[0] + w // 2, yb, xs[0] + w // 2, y + h + I(0.05), color=INK, weight=2.5)
    if loop_label:
        label(s, (xs[0] + xs[-1] + w) // 2, yb + I(0.08), I(5), loop_label, size=T_SEC, color=MUTED)
    return xs, w


def s_de_flow():
    sec("DE")
    s = content("Differential evolution (DE)",
                "DE は集団から直接新しい点を作ります。"
                "今の点 x_i について、集団からランダムに 3 点を選びます。"
                "その 3 点から変異点 v を作り、v と x_i の座標を混ぜて試行点 u を作ります。"
                "u と x_i を比べて、良い方を i 番の席に戻します。"
                "これを全員について行い、次の世代に進みます。"
                "左の輪が 1 つの点についての 3 つの手順で、上の変異から時計回りに進みます。"
                "右の図が集団で、黒い点が今の点 x_i です。白抜きの丸が x_i の変異点 v、四角が試行点 u で、輪の中でも同じ印を使います。"
                "次の 3 枚では輪を回し、説明する手順を右に出して拡大します。")
    s_de_strip(s, "intro")

def s_de_strip(s, stage):
    method_strip(s, "Differential evolution (DE)", "Storn & Price, 1997", f"de_wheel_{stage}.png", ["storn"], VERM)

def s_de_mut():
    s = content("Differential evolution (DE)",
                "変異では、集団からランダムに 3 点を選びます。"
                "2 点 x_r2 と x_r3 の差を F 倍して、残りの 1 点 x_r1 に足します。"
                "黒い矢印が差、朱色の矢印がそれを F 倍して足したもので、その先が変異点 v です。図の F は 0.8 です。"
                "歩幅は集団の広がりで決まります。"
                "右下のように、集団が広がっていれば差は大きく、集まると差も小さくなります。"
                "同じ規則のまま、大きな探索から細かい探索に変わります。")
    s_de_strip(s, "mut")


def s_de_cx():
    s = content("Differential evolution (DE)",
                "交叉では、変異点 v と今の点 x_i の座標を混ぜて試行点 u を作ります。"
                "座標ごとに 0 から 1 の乱数 r_j を引き、CR より小さければ v から、そうでなければ x_i から取ります。"
                "式には書いていませんが、ランダムに選んだ 1 座標は必ず v から取ります。"
                "右下は 6 座標、CR が 0.6 の例です。棒が各座標の乱数 r_j で、点線の CR より低い 1、3、5 番目は v から、高い座標は x_i から取ります。下の行が出来上がった u です。"
                "2 次元で見ると、u は x_i と v が作る長方形の角になります。"
                "CR が小さいと座標を少しずつしか変えないので、座標軸に沿った探索になります。")
    s_de_strip(s, "cx")


def s_de_sel():
    s = content("Differential evolution (DE)",
                "選択では、試行点 u と今の点 x_i の値を比べ、u が良いか同じなら置き換えます。"
                "この例では u の値 4.0 が x_i の 8.5 より小さいので、u が i 番の席に入ります。"
                "右下の右のように u が悪ければ、u を捨てて x_i を残します。"
                "比べるのは同じ席の 1 対 1 だけなので、集団の中の良い点が失われることはありません。")
    s_de_strip(s, "sel")


def s_de_eq():
    s = content("Three short formulas make one DE step",
                "1 つの点について、3 つの式で新しい点を作ります。"
                "変異では、ランダムに選んだ 3 点のうち 2 点の差に F を掛け、残りの 1 点に足します。"
                "交叉では、各座標を確率 CR で変異点から、残りを元の点から取ります。"
                "選択では、新しい点が元の点より良いか等しければ置き換えます。"
                "差を使うので、集団が広がっているうちは大きく、集まると小さく動きます。")
    pic = picture_centered(s, "de_step.png", SW // 2, BODY_T - I(0.1), w=CW)
    pw = pic.width // 3; y = pic.top + pic.height + I(0.25)
    eqs = [r"v = x_{r1} + F\,(x_{r2} - x_{r3})",
           r"u_j = v_j\ \ \mathrm{with\ prob.}\ CR,\ \ \mathrm{else}\ x_{i,j}",
           r"x_i \leftarrow u\ \ \mathrm{if}\ f(u) \leq f(x_i)"]
    for k, e in enumerate(eqs):
        math(s, e, pic.left + k * pw + pw // 2, y, size=T_SEC + 2, anchor="center")



def s_shade_draw():
    s = content("SHADE",
                "SHADE は、F と CR を問題ごとに手で決めなくてよいようにした DE です。"
                "背景で見た設計の選択肢では、パラメータ制御を改良した部品にあたります。"
                "輪は DE と同じで、枠で囲んだ 3 つの手順が DE から変わったところです。"
                "1 では、うまくいった値を H 個ためた記憶から、席 r をランダムに選びます。"
                "その席の値のまわりから、点ごとに F と CR を引きます。"
                "F はコーシー分布なのでときどき大きな値が出て、CR は正規分布です。"
                "2 の変異は、上位の点の一つに向かう current-to-pbest という形に変わっています。右下の図では、今の点から星の上位の点 x_pbest へ引き寄せる矢印と、2 点の差を足す矢印の 2 本を順にたどった先が、変異点 v です。"
                "式の x_r2 は、集団と、選択で負けた親をためたアーカイブの両方から選びます。5 では、親より良くなった試行点で使った値だけを改善量で重みづけして平均し、記憶の次の席 t に書き込みます。右のカードは CR だけの例です。1 で塗りつぶした席 r の 0.84 のまわりから各点の CR を引き、試行点が改善した点の CR、つまり塗りつぶした丸の平均 0.85 を、5 で枠の席 t に書きます。F も同じ記憶で、コーシー分布から引きます。"
                "F の平均は二乗を使うので、大きめの値に寄ります。"
                "記憶の下の印は、塗りつぶした丸が改善した点、白抜きの丸が改善しなかった点です。")
    method_strip(s, "SHADE", "Tanabe & Fukunaga, 2013", "shade_wheel.png", ["tanabe2013"], VERM)
    full_name(s, "Success-History based Adaptive Differential Evolution")

def cma_page(s, stage):
    method_strip(s, "CMA-ES", "Hansen & Ostermeier, 2001", f"cma_wheel_{stage}.png", ["hansen2001", "hansen2016"],
                 BLUE)

def s_cma_sample():
    s = content("CMA-ES",
                "最初の手順は点の生成です。"
                "平均 m に、σ 倍した正規分布の乱数 y_k を足して、λ 個の点を作ります。"
                "最初の C は単位行列なので分布は円です。"
                "右下の 3 つは、σ が分布全体の大きさを、C が形を決めることを示します。"
                "生成した点はすべて評価します。")
    cma_page(s, "sample")

def s_cma_mean():
    s = content("CMA-ES",
                "2 番目の手順では、評価した λ 点のうち良い μ 点を選び、平均を更新します。灰色の点は選ばれなかった点です。"
                "良い順に大きな重み w_i をつけて平均を取り、それを新しい平均 m にします。"
                "拡大図の点の大きさが重みで、1 位の点が最も強く平均を引き寄せます。"
                "右下は μ が 6 のときの実際の重みで、丸の大きさが重みです。合計は 1 で、1 位が 0.40、6 位が 0.02 です。")
    cma_page(s, "mean")

def s_cma_cov():
    s = content("CMA-ES",
                "平均から良い点へのステップを σ で割ったものを y_i:λ とします。"
                "このステップの向きに分布が伸びるよう、共分散 C を更新します。"
                "c_μ は学習率で、古い C と新しい情報をどれだけ混ぜるかを決めます。"
                "式では省きましたが、実際の CMA-ES は平均が進んだ道を累積した p_c の向きにも C を伸ばします。"
                "拡大図は分かりやすさのため学習率を大きくしています。"
                "右下は同じ谷で実際に CMA-ES を走らせたときの分布で、各世代の分布に合わせて拡大しています。"
                "世代 0 では円ですが、6 世代で谷の向きに傾き、20 世代では谷と同じ細長さになります。")
    cma_page(s, "cov")

def s_cma_sigma():
    s = content("CMA-ES",
                "ステップ幅 σ は、平均が動いた道のりで調整します。"
                "図のように何世代も同じ向きに進んでいるなら、歩幅が小さすぎるので σ を大きくします。"
                "行ったり来たりしているなら、歩幅が大きすぎるので σ を小さくします。"
                "道のりは進化経路 p_σ として累積し、ランダムに動いたときの長さ ℓ と比べます。"
                "p_σ が ℓ より長ければ σ は大きくなり、短ければ小さくなります。"
                "カードの式は、減衰係数を省いた簡略版です。実際には指数の中に小さな係数 c_σ / d_σ が掛かり、σ がゆっくり変わります。ℓ は標準正規分布のベクトルの長さの期待値です。"
                "右下は同じ実走での、最初の 20 世代の σ の変化です。"
                "最適解から遠い最初の 3 世代は、同じ向きに進むので σ が大きくなります。"
                "最適解に近づくと行ったり来たりするようになり、σ は小さくなっていきます。"
                "このあと 45 世代目には 10 のマイナス 4 乗ほどまで小さくなります。")
    cma_page(s, "sigma")

def s_de_run():
    s = content("DE on many local minima",
                "背景で近くを試す方法が閉じ込められた、小さな谷がたくさんある地形で、DE を実際に走らせました。"
                "集団は 30 点で、左から 30、120、330、930 回の評価のあとの集団です。"
                "最初は地形全体に散らばっています。"
                "点は他の点との差を使って動くので、離れた谷の情報も新しい点に入ります。"
                "そのため集団は一つの局所解に止まらず、星の印の最適解のまわりの谷へ集まっていきます。"
                "930 回の評価では、ほとんどの点が最適解とそのすぐ隣の谷にいます。"
                "CMA-ES との比較は、両方の手法を説明し終えたあと、組み合わせの章の最初で見ます。")
    picture_centered(s, "de_only_strip.png", SW // 2, BODY_T + I(0.2), w=CW)
    source(s, "Setup: Basic DE with 30 points, 2 variables | F = 0.5, CR = 0.9")

def s_shade():
    s = content("SHADE’s memory of CR on two landscapes",
                "F と CR を 9 通り試したスライドと同じ 2 つの地形を使います。"
                "SHADE を 5 回ずつ走らせ、記憶にある CR の平均を描きました。"
                "点線は、F と CR を固定した DE で一番良かった CR です。"
                "小さな谷がたくさんある地形では、解いている途中の CR が 0.1 近くまで下がります。"
                "実行の後半には再び上がります。"
                "同じ実装で確かめると、上がり始めるのは 2 万回の評価のあたりで、最良の誤差が 1 を下回り、集団がほぼ全員最適解の谷に入ったころです。"
                "記憶の更新から改善量の重みを外すと、この再上昇は消えました。CR を 0 で切り捨てる代わりに引き直しても、再上昇は残りました。"
                "最適解の谷の中では、座標をまとめて変える大きな CR の点ほど一度に大きく改善するので、改善量で重みづけした平均が上がると考えられます。"
                "斜めに細長い谷では、すぐに 0.9 を超えます。"
                "手で選んだ値に近い値を、走らせながら自分で見つけています。"
                "線の終わりの点は、誤差が 10 のマイナス 8 乗を下回ったところです。")
    picture_centered(s, "shade_memory_run.png", SW // 2, BODY_T + I(0.05), h=I(4.6))
    source(s, "Setup: SHADE with 100 points, 10 variables | 5 runs on each landscape")


def s_de_tuning():
    s = content("Best CR of DE on two landscapes",
                "DE には F と CR の 2 つの設定があります。"
                "背景で見た 2 種類の地形を 10 変数にして、9 通りの組み合わせを試しました。"
                "棒は、各 CR で F を 3 通り試した中で一番良かった誤差で、低いほど良い結果です。縦軸は対数です。"
                "小さな谷がたくさんある地形では CR が 0.1 のときが良く、斜めに細長い谷では CR が 0.9 のときが良くなりました。"
                "図の下の注のとおり、小さな谷がたくさんある地形は Rastrigin 関数で、変数どうしが独立です。"
                "このような関数を変数分離可能と呼びます。一つの変数を最適にすれば、他の変数がどうであってもその変数の最適値は変わりません。"
                "そのため、CR を小さくして座標を一つずつ変える探し方が効きます。"
                "斜めに細長い谷は、細長い楕円の関数を回転したものです。回転すると変数どうしが絡み、一つの変数だけを動かすと谷の壁にぶつかります。"
                "そのため、CR を大きくして座標をまとめて変える必要があります。"
                "良い設定は問題によって逆になるので、問題ごとに調整が必要になります。")
    picture_centered(s, "de_tuning_bars.png", SW // 2, BODY_T + I(0.05), h=I(4.3))
    source(s, "Setup: Basic DE with 50 points, 10 variables, median of 5 runs | "
              "Rastrigin function for many local minima, independent variables | "
              "Rotated ellipsoid for the elongated valley, dependent variables")


def s_lshade_effect():
    s = content("Fixed and shrinking populations",
                "集団の大きさを固定すると、どちらにしても弱点があります。"
                "20 点と小さいと最初は速く進みますが、早く一か所に集まって止まります。"
                "180 点と大きいと広く探せますが、評価回数を使い切るまで詰め切れません。"
                "L-SHADE は 180 点から始めて 4 点まで減らすので、前半は広く、後半は細かく探せます。"
                "小さな谷がたくさんある地形を斜めに回した関数で、10 変数、7 回ずつ走らせ、誤差の中央値を描きました。"
                "3 つの列が 3 つの設定で、上が点の数、下が誤差です。色の線がその列の設定で、灰色の線は他の 2 つです。線の終わりの数字が最後の誤差で、L-SHADE が一番小さくなりました。")
    picture_centered(s, "lshade_effect.png", SW // 2, BODY_T + I(0.05), w=I(11.0))
    source(s, "Setup: Rotated Rastrigin, 10 variables | Median of 7 runs")


def s_cma_flow():
    sec("CMA-ES")
    s = content("CMA-ES",
                "CMA-ES は点の集まりではなく、正規分布を一つ持ちます。"
                "分布は平均 m、ステップ幅 σ、共分散 C の三つで決まります。"
                "毎世代、この分布から λ 個の点を生成し、評価します。λ は 1 世代に作る点の数です。"
                "そのうち良い μ 個を選び、それに合わせて m、σ、C を更新して分布に戻します。"
                "左の輪が 1 世代の 4 つの手順で、左上の 1 から時計回りに進みます。良い μ 個を選ぶことは、2 の平均の更新に含めています。"
                "右の図が分布で、十字が平均 m です。"
                "点線の円と横向きの矢印がステップ幅 σ で、分布全体の大きさを決めます。"
                "その円を共分散 C が谷の向きに伸ばしたものが、実線の楕円です。"
                "次の 4 枚では輪を回し、説明する手順を右に出して拡大します。")
    cma_page(s, "intro")
    full_name(s, "Covariance Matrix Adaptation Evolution Strategy")

def s_cma_eq():
    s = content("The mean moves and C stretches toward good steps",
                "更新を 3 段で見ます。"
                "まず今の分布から点を生成します。"
                "次に良い点を選び、中心からそこへのステップを見ます。"
                "最後に、平均を良い点の重み付き平均へ動かし、共分散 C を良いステップの方向に伸ばします。"
                "ステップ幅 σ も、進み具合を見て別の規則で調整します。")
    pic = picture_centered(s, "cma_steps.png", SW // 2, BODY_T - I(0.1), w=CW)
    pw = pic.width // 3; y = pic.top + pic.height + I(0.25)
    eqs = [(r"x_k = m + \sigma\, y_k", 0), (r"m \leftarrow \sum_{i=1}^{\mu} w_i\, x_{i:\lambda}", 1),
           (r"C \leftarrow (1 - c_\mu)\, C + c_\mu \sum_{i=1}^{\mu} w_i\, y_{i:\lambda}\, {y_{i:\lambda}}^{\top}", 2)]
    for e, k in eqs:
        math(s, e, pic.left + k * pw + pw // 2, y + I(0.35), size=T_SEC + 2, anchor="center", cy=True)


def spacma_page(s, stage):
    method_strip(s, "LSHADE-SPACMA", "Mohamed et al., 2017", f"spacma_page_{stage}.png", ["mohamed"], HYB)


def s_spacma_flow():
    s = content("LSHADE-SPACMA",
                "ここからは手法ごとに、配分と協調の仕組みを詳しく見ます。まず L-SHADE と CMA-ES を組み合わせた LSHADE-SPACMA です。"
                "SPA は、F と CR の片方だけを先に適応させる半パラメータ適応のことです。"
                "形は配分のところで見た共通のループと同じです。"
                "演算子が L-SHADE と CMA-ES の二つで、選択確率は L-SHADE に回す割合 FCP です。"
                "左は 1 世代の集団で、色がそれぞれの点の担当です。"
                "L-SHADE に回った点は、上位の点に向かう変異と交叉で試行点を作ります。"
                "CMA-ES に回った点は、正規分布から新しい点を引きます。"
                "CMA-ES が集団全体の上位から平均と共分散を学ぶ協調の工夫は、次のページで見ます。"
                "カードの N のとおり、集団は L-SHADE と同じく予算に比例して小さくします。")
    spacma_page(s, "intro")
    full_name(s, "L-SHADE with Semi-Parameter Adaptation, combined with CMA-ES")


def s_spacma_eq():
    s = content("LSHADE-SPACMA",
                "FCP の更新です。"
                "左は 1 世代のうち親より良くなった新しい点で、色が作った手法、大きさが改善量です。"
                "L-SHADE の点の改善量の合計を Δ1、CMA-ES の点の合計を Δ2 とします。"
                "FCP を、Δ1 が全体に占める割合に向けて 2 割だけ近づけます。"
                "例えば Δ1 が 3、Δ2 が 1 なら、比は 0.75 で、FCP が 0.5 なら次は 0.55 になります。"
                "どちらかに偏りすぎないよう、0.2 から 0.8 の範囲に収めます。"
                "この規則は著者の公開コードから読み取りました。図の点と数値は説明のための例です。")
    spacma_page(s, "fcp")


def s_spacma_run():
    s = content("LSHADE-SPACMA",
                "LSHADE-SPACMA の仕組みを再実装して 10 変数で走らせ、FCP の推移を見ました。"
                "CMA-ES の部分は共有の集団の良い点から平均と共分散を学びます。ステップ幅だけ簡単な規則にしています。"
                "点線は FCP の上限 0.8 と下限 0.2 です。"
                "左の小さな谷がたくさんある地形では、序盤のあと長い間、L-SHADE が上限に張りついています。終盤には CMA-ES の取り分が少し戻ります。"
                "右の斜めに細長い谷では、序盤に CMA-ES の取り分が増え、FCP が下限まで下がります。"
                "谷の形を学んだあとは、L-SHADE に移ります。"
                "FCP は改善量の合計で決まるので、大きく進める段階の方法に多く配られます。"
                "原著の実装とは細部が違うので、傾向として見てください。")
    method_head(s, "LSHADE-SPACMA", "Mohamed et al., 2017", HYB)
    subhead(s, [B("Allocation over a run", HYB)])
    picture_centered(s, "spacma_fcp.png", SW // 2, BODY_T + I(0.45), h=I(4.0))
    source(s, ["mohamed"], "Setup: Our LSHADE-SPACMA with a simpler step-size rule, 10 variables | Mean of 5 runs",
           headline=False)


# ══════════════════════════════════════════════════════════════════════════
title_slide()
s_problem(); s_examples(); s_hard(); s_ea(); s_goal(); s_approach()
s_cma_flow(); s_cma_sample(); s_cma_mean(); s_cma_cov(); s_cma_sigma(); s_cma_gif()
s_de_flow(); s_de_mut(); s_de_cx(); s_de_sel(); s_de_tuning(); s_shade_draw(); s_lpsr_gif()
s_dependence(); s_alloc_coop()
s_loop(); s_map(); s_reward_rule(); s_rules()
s_spacma_flow(); s_spacma_shared(); s_spacma_eq(); s_spacma_run(); s_ea4_both(); s_ea4_eig()
s_bbob(); s_combo_results()
s_biedrzycki(); s_hard_solved(); s_winners()
s_summary()
for k_ in ("coco", "rice", "guo2015sps"):     # named only in the notes: still on the References slide
    cite(k_)
s_refs()
MAIN_TOTAL = _PAGE                            # pages of the main flow, title to references
for tb, n in PAGE_BOXES:
    tb.text_frame.paragraphs[0].runs[0].text = f"{n}/{MAIN_TOTAL}"
# Appendix: the slides that left the main flow, in their original order, each under its chapter in the header
s_appendix()
SECTION = "Background"; s_design()
SECTION = "DE"; s_de_run(); s_shade(); s_lshade_effect()
SECTION = "Combination"; s_ways(); s_fixed(); s_coop_handover(); s_ea4_reset()

# Figure notes (conditions of a run, or that values are an illustration): centred under the slide's main picture,
# just below the lowest element of the body, so they read as part of the figure and not as a reference.
for sl in prs.slides:
    note = getattr(sl, "_fig_note", None)
    if not note:
        continue
    body = [sh for sh in sl.shapes if sh.name not in ("chrome", "source")]
    pics = [sh for sh in body if sh.shape_type == 13]
    main = max(pics, key=lambda p: p.width * p.height) if pics else None
    low = getattr(sl, "_fig_note_top", None) or max(sh.top + sh.height for sh in body)
    # an unboxed note list in light grey: one "* phrase" per line, left-aligned with the figure
    _, _, body_ = note.partition(": ")
    items = ["*  " + t for t in body_.split(" | ")]          # one short phrase per line
    lh = I(T_SMALL * 1.3 / 72)
    x_ = getattr(sl, "_fig_note_x", None) or (max(main.left, MX) if main is not None else MX); y_ = low + I(0.18)
    import re
    for t in items:
        parts = re.split(r"\^(\S+)", t)                   # "10^-8": the exponent as a superscript run
        runs = [SUP(p_, FOOT) if k % 2 else R(p_, FOOT) for k, p_ in enumerate(parts) if p_]
        tb = text(sl, x_, y_, I(text_width(t, T_SMALL) + 0.15), lh, [runs], size=T_SMALL, color=FOOT)
        tb.text_frame.word_wrap = False
        y_ += lh

# Vertical centring: center.py measures each rendered slide and stores how far its body must move.
OFFSETS = HERE / "center_offsets.json"
if not NOCENTER and OFFSETS.exists():
    import json
    for k, dy in json.loads(OFFSETS.read_text()).items():
        for sh in prs.slides[int(k)].shapes:
            if sh.name not in ("chrome", "source", "subhead"):
                sh.top = sh.top + int(I(dy))

# Connectors take the theme's effect style, which LibreOffice and PowerPoint draw as a soft shadow under every
# rule and arrow. The deck uses no shadows, so every line gets an empty effect list like the other shapes.
for sl in prs.slides:
    for sh in sl.shapes:
        if sh._element.tag == qn("p:cxnSp"):
            spPr = sh._element.spPr
            if spPr.find(qn("a:effectLst")) is None:
                spPr.append(spPr.makeelement(qn("a:effectLst"), {}))
            ref = sh._element.find(qn("p:style") + "/" + qn("a:effectRef"))
            if ref is not None:
                ref.set("idx", "0")

# python-pptx adds the notes master's relationship but not <p:notesMasterIdLst> in presentation.xml. PowerPoint
# tolerates that; Keynote refuses the whole file ("invalid file format"). Add the list after the slide masters.
_prs_el = prs.part._element
if _prs_el.find(qn("p:notesMasterIdLst")) is None:
    _nm = [r.rId for r in prs.part.rels.values() if r.reltype.endswith("/notesMaster")]
    if _nm:
        _lst = _prs_el.makeelement(qn("p:notesMasterIdLst"), {})
        _lst.append(_lst.makeelement(qn("p:notesMasterId"), {qn("r:id"): _nm[0]}))
        _prs_el.find(qn("p:sldMasterIdLst")).addnext(_lst)

out = (HERE / "render" / "20261204_static.pptx") if STATIC else (HERE.parent / "20261204.pptx")
out.parent.mkdir(exist_ok=True)
prs.save(str(out))
print("saved", out, "with", len(prs.slides), "slides")
missing = [k for k in ORDER if k not in REF_SHOWN]
if missing:
    print("CITED BUT NOT ON THE REFERENCES SLIDE:", missing)
