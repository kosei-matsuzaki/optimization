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
TINT = RGBColor(0xF2, 0xF2, 0xF2)
TINT_ES = RGBColor(0xE6, 0xF1, 0xF8)
TINT_DE = RGBColor(0xFB, 0xEE, 0xE5)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

# ── geometry / type scale ──────────────────────────────────────────────────
SW, SH = I(13.333), I(7.5)
MX = I(0.65)
CW = SW - 2 * MX
HEAD_T = I(0.78)
BODY_T = I(1.7)
NAV_T = I(0.2)           # section header (table of contents) on every slide
NAV = ["Introduction", "C1  Ill-conditioning", "C2  Parameters", "C3  Multimodality",
       "C4  No single winner", "Summary"]
FOOT_T = I(7.0)
SRC_T = I(6.55)
T_TITLE, T_BIG, T_HEAD, T_BODY, T_SEC, T_SMALL = 44, 36, 30, 22, 18, 14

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


def picture_centered(s, name, cx, t, w=None, h=None):
    pic = picture(s, name, 0, t, w=w, h=h)
    pic.left = int(cx) - pic.width // 2
    return pic


def fade(pic, amount=30000):
    blip = pic._element.find(".//" + qn("a:blip"))
    blip.append(blip.makeelement(qn("a:alphaModFix"), {"amt": str(amount)}))


def eq(s, name, cx, cy):
    pic = s.shapes.add_picture(str(FIG / f"{name}.png"), 0, 0)
    pic.left = int(cx) - pic.width // 2
    pic.top = int(cy) - pic.height // 2
    return pic


# ── chrome ─────────────────────────────────────────────────────────────────
def nav(s, current):
    """Table of contents across the top; the current section is bold and marked below."""
    widths = [I(1.7), I(2.25), I(1.85), I(2.15), I(2.4)]
    widths.append(CW - sum(widths, I(0)))
    y_line = NAV_T + I(0.36)
    line_ = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, MX, y_line, MX + CW, y_line)
    line_.line.color.rgb = LINE; line_.line.width = Pt(1)
    x = MX
    for k, (name, w) in enumerate(zip(NAV, widths)):
        on = k == current
        text(s, x, NAV_T, w - I(0.05), I(0.3), name, size=T_SMALL, bold=on,
             color=INK if on else FOOT)
        if on:
            box(s, x, y_line - I(0.03), w - I(0.3), I(0.06), fill=INK)
        x += w


def section_index():
    if SECTION.startswith("C"):
        return int(SECTION[1])
    return 0 if SECTION == "Introduction" else 5


def content(headline, note):
    s = slide()
    nav(s, section_index())
    text(s, MX, HEAD_T, CW, I(0.9), headline, size=T_HEAD, bold=True, spacing=1.0)
    text(s, SW - MX - I(1.5), FOOT_T, I(1.5), I(0.3), str(_PAGE), size=T_SMALL, color=FOOT,
         align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = note
    return s


def source(s, runs):
    text(s, MX, SRC_T, CW, I(0.35), [runs if isinstance(runs, list) else [R(runs, MUTED)]],
         size=T_SMALL, color=MUTED)


# ══════════════════════════════════════════════════════════════════════════
# Slides
# ══════════════════════════════════════════════════════════════════════════
ROAD = [("C1", "Ill-conditioning", "icon_c1.png"),
        ("C2", "Parameters", "icon_c2.png"),
        ("C3", "Multimodality", "icon_c3.png"),
        ("C4", "No single winner", "icon_c4.png")]


def title_slide():
    s = slide()
    nav(s, None)
    text(s, MX, I(1.95), I(11.5), I(0.5), "Survey seminar  ·  2026-12-04", size=T_SEC, color=MUTED)
    text(s, MX, I(2.45), I(11.8), I(1.8),
         "Evolutionary Algorithms for\nContinuous Black-Box Optimization",
         size=T_TITLE, bold=True, spacing=1.0)
    text(s, MX, I(4.4), I(11.8), I(0.6), [[
        R("How "), B("evolution strategies", BLUE), R(" and "), B("differential evolution", VERM),
        R(" met four difficulties")]])
    text(s, MX, I(5.9), I(11), I(0.9),
         ["Kosei Matsuzaki  (M1)", "Iba Laboratory, The University of Tokyo"],
         size=T_SEC, color=MUTED, gap=4)
    s.notes_slide.notes_text_frame.text = (
        "連続ブラックボックス最適化の進化計算手法についてのサーベイです。手法を並べるのではなく、"
        "何が難しくて、それに 2 つの系統がどう答えてきたか、という流れで紹介します。"
        "青を ES、オレンジを DE の色として全体で使います。")


def s_problem():
    s = content("We only see f(x), and every evaluation costs",
                "対象は、式も勾配も使えず、点を渡すと値だけが返ってくる関数の最小化です。"
                "シミュレーションや機械学習のハイパーパラメータ調整がその例で、1 回の評価に時間がかかります。"
                "なので、決められた評価回数でどこまで良い解に届くかで手法を比べます。")
    y = I(2.35); h = I(1.6)
    text(s, I(1.2), y, I(1.6), h, "x", size=48, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    arrow(s, I(2.8), y + h // 2, I(4.3), y + h // 2, weight=4)
    node(s, I(4.45), y, I(4.4), h, "f  ?", fill=INK, color=WHITE, size=48)
    arrow(s, I(9.0), y + h // 2, I(10.5), y + h // 2, weight=4)
    text(s, I(10.6), y, I(2.0), h, "f(x)", size=48, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    label(s, I(6.65), y + h + I(0.2), I(5.0), "no formula, no gradient", color=MUTED)
    yb = I(5.35)
    text(s, I(1.2), yb, I(2.2), I(0.45), "budget", size=T_BODY, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    for k in range(20):
        box(s, I(3.4) + k * I(0.42), yb, I(0.34), I(0.45), fill=INK if k < 13 else TINT)
    text(s, I(11.9), yb, I(1.2), I(0.45), "N evals", size=T_SEC, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    source(s, "Scope: one best solution, box constraints, about 100–10,000 × D evaluations")


def s_two():
    s = content("ES samples a distribution; DE adds a difference",
                "ES は分布、つまり平均と共分散を持っていて、そこから点を生成します。"
                "DE は分布を持たず、集団の 2 点の差をもう 1 点に足して新しい点を作ります。"
                "差の大きさは集団の広がりに従うので、集団が縮むとステップも自然に縮みます。")
    picture_centered(s, "es_vs_de.png", SW // 2, BODY_T, h=I(4.7))


def roadmap(current=None):
    global SECTION
    if current is None:
        SECTION = "Introduction"
        head = "Four difficulties organize this talk"
        note = ("今日は 4 つの困難で整理します。悪条件、パラメータ調整、多峰性、そして問題によって最良の手法が変わること。"
                "それぞれの答えが次の困難を浮かび上がらせる、という流れです。"
                "ただしこの順番は論理的な整理で、歴史の順番ではありません。")
    else:
        c, name, _ = ROAD[current]
        SECTION = f"{c}  {name}"
        head = ["C1  Narrow, rotated valleys", "C2  Who sets the parameters?",
                "C3  Many local optima", "C4  No algorithm wins everywhere"][current]
        note = f"{c} に進みます。"
    s = content(head, note)
    gap = I(0.4)
    w = (CW - 3 * gap) / 4
    top = BODY_T + I(0.45)
    for k, (c, name, icon) in enumerate(ROAD):
        x = MX + k * (w + gap)
        on = current is None or k == current
        box(s, x, top, w, I(3.7), fill=TINT if on else WHITE, line=None if on else LINE, lw=1.25)
        pic = picture_centered(s, icon, x + w // 2, top + I(0.3), h=I(1.7))
        if not on:
            fade(pic)
        text(s, x + I(0.25), top + I(2.2), w - I(0.5), I(0.6), c, size=T_BIG, bold=True,
             color=INK if on else FAINT)
        text(s, x + I(0.25), top + I(2.85), w - I(0.5), I(0.6), name, size=T_BODY, bold=True,
             color=INK if on else FAINT)
    if current is None:
        text(s, MX, I(5.95), CW, I(0.5), [[R("Ordered by logic, not by history", MUTED)]])
    return s


def s_timeline():
    s = content("In history, ES started from self-adaptation",
                "実際の歴史では、ES 系はまずステップ幅の自己適応から始まり、共分散の学習はその後です。"
                "DE 系はおおむね C1、C2、C3 の順に進みました。系統は独立ではなく、ES の自己適応の考え方が jDE に入り、"
                "CMA-ES は後に DE とのハイブリッドの部品になりました。")
    picture_centered(s, "timeline.png", SW // 2, BODY_T + I(0.1), w=CW)
    source(s, "Dashed arrows: an idea carried from one lineage to another")


# ── C1 ────────────────────────────────────────────────────────────────────
def s_cma_gif():
    s = content("CMA-ES stretches its distribution along the valley",
                "同じ場所から、同じ数の点で始めた 2 つの ES です。左はステップ幅だけを適応させる等方的な ES、右は CMA-ES です。"
                "左は谷の狭い方向に合わせて円が小さくなり、なかなか進みません。"
                "右は分布が谷の向きに伸びて、一気に最適解に近づきます。")
    picture_centered(s, "cma_vs_iso.gif", SW // 2, BODY_T, h=I(4.6))
    source(s, "Real runs (pycma): rotated quadratic, condition number 300, 10 samples per generation")


def s_cma_update():
    s = content("C is stretched toward the successful steps",
                "CMA-ES の 1 世代です。分布から点を生成し、良い点を選び、平均から良い点へのステップの方向に共分散を伸ばします。"
                "これを繰り返すと、分布の形が谷の形に合っていきます。実際の CMA-ES にはもう 1 つ、何世代も続けて進んでいる方向に伸ばす項と、"
                "ステップ幅を調整する仕組みがありますが、ここでは省略しています。")
    picture_centered(s, "cma_steps.png", SW // 2, BODY_T, h=I(3.5))
    eq(s, "eq_cma", SW // 2, I(5.85))
    source(s, "Simplified: rank-μ update only; the full update also uses an evolution path, "
              "and σ adapts separately")


def s_rotation():
    s = content("Rotating the problem breaks DE, not CMA-ES",
                "同じ悪条件の関数を、座標軸に沿った版と回転した版で比べました。CMA-ES は 2 本が重なり、回転の影響を受けません。"
                "交叉率の小さい DE は、軸に沿った版は解けますが、回転するとほとんど進まなくなります。"
                "DE の交叉が座標ごとに値を混ぜるためです。")
    picture(s, "rotation.png", MX, BODY_T, h=I(4.6))
    x = I(9.3)
    text(s, x, BODY_T + I(0.6), SW - MX - x, I(3.6), [
        [B("CMA-ES", BLUE)], {"runs": [R("learns the rotation")], "gap": 2},
        [B("DE", VERM)], {"runs": [R("crossover mixes coordinates one by one")], "gap": 2},
    ], gap=28)
    source(s, "Our runs: ellipsoid, D = 10, condition 10,000, median of 5;  "
              "DE rand/1/bin, F = 0.5, CR = 0.1;  dashed = rotated")


def s_eigen():
    s = content("Eigen crossover moves along the valley",
                "DE 側の答えが固有ベクトル交叉です。集団の共分散の固有ベクトルで座標系を回してから交叉します。"
                "左の二項交叉は軸の方向にしか動けませんが、右は谷の方向に動けます。"
                "CoBiDE、SPS-L-SHADE-EIG、そして EA4eig の eig がこれを使っています。")
    picture_centered(s, "crossover_frames.png", I(5.0), BODY_T, h=I(4.45))
    x = I(10.0)
    text(s, x, BODY_T + I(0.8), SW - MX - x, I(3.4), [
        [B("frame from the")], {"runs": [B("population's covariance", VERM)], "gap": 2},
        [R("used in", MUTED)], {"runs": [R("CoBiDE", MUTED)], "gap": 2},
        {"runs": [R("SPS-L-SHADE-EIG", MUTED)], "gap": 2}, {"runs": [R("EA4eig", MUTED)], "gap": 2},
    ], gap=22)


# ── C2 ────────────────────────────────────────────────────────────────────
def s_shade():
    s = content("SHADE remembers the settings that worked",
                "DE の性能は F と CR に強く依存します。DE 系の答えは、うまくいった設定を覚えて次も使うことでした。"
                "SHADE は、メモリから F と CR を引いて子を作り、親より良くなったらその値を記録し、世代の終わりにメモリを更新します。"
                "jDE、JADE、SHADE という順にこの仕組みが洗練されてきました。")
    cx, cy, rx, ry = I(4.4), I(4.05), I(2.6), I(1.65)
    nodes = [("memory of\nF and CR", 0, -1, TINT_DE), ("draw F, CR", 1, 0, TINT),
             ("make a trial", 0, 1, TINT), ("better?\nrecord it", -1, 0, TINT)]
    nw, nh = I(2.4), I(1.0)
    pos = []
    for t_, dx, dy, fill in nodes:
        x = int(cx + dx * rx - nw // 2); y = int(cy + dy * ry - nh // 2)
        node(s, x, y, nw, nh, t_, fill=fill, size=T_SEC, color=VERM if fill == TINT_DE else INK)
        pos.append((x, y))
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pos
    arrow(s, x0 + nw, y0 + nh // 2, x1 + nw // 2, y1, color=VERM)
    arrow(s, x1 + nw // 2, y1 + nh, x2 + nw, y2 + nh // 2, color=VERM)
    arrow(s, x2, y2 + nh // 2, x3 + nw // 2, y3 + nh, color=VERM)
    arrow(s, x3 + nw // 2, y3, x0, y0 + nh // 2, color=VERM)
    x = I(9.0)
    text(s, x, BODY_T + I(0.3), SW - MX - x, I(0.5), "how it evolved", size=T_SEC, color=MUTED)
    for k, (nm, yr, d) in enumerate([("jDE", "2006", "each member keeps its own"),
                                     ("JADE", "2009", "one running mean"),
                                     ("SHADE", "2013", "a memory of means")]):
        y = BODY_T + I(0.9) + k * I(1.3)
        text(s, x, y, I(3.8), I(1.0), [[B(nm, VERM), R(f"  {yr}", MUTED, size=T_SEC)],
                                       {"runs": [R(d, size=T_SEC)], "gap": 2}])
        if k < 2:
            arrow(s, x + I(0.25), y + I(0.8), x + I(0.25), y + I(1.22), color=LINE, weight=2)


def s_knob():
    s = content("Only one knob is left: the population size",
                "ES 系は学習率や重みを次元と集団サイズから決まる既定の式で与えました。DE 系は F と CR を実行中に適応させます。"
                "こうして両系統とも、ほとんどのパラメータは手法が自分で決めるようになりましたが、集団サイズだけが利用者に残りました。")
    rows = [("ES", BLUE, [("c", "1"), ("c", "μ"), ("c", "σ"), ("d", "σ"), ("w", "i")], "λ"),
            ("DE", VERM, [("F", ""), ("CR", ""), ("p", ""), ("H", "")], "N")]
    for r, (nm, col, auto, knob) in enumerate(rows):
        y = BODY_T + I(0.6) + r * I(1.9)
        text(s, MX, y, I(1.0), I(0.9), nm, size=T_BIG, bold=True, color=col, anchor=MSO_ANCHOR.MIDDLE)
        for k, (base, sub) in enumerate(auto):
            x = MX + I(1.3) + k * I(1.25)
            runs = [R(base, MUTED)] + ([SUB(sub, MUTED)] if sub else [])
            node(s, x, y, I(1.05), I(0.9), [runs], fill=TINT, size=T_BODY, bold=False)
        xk = MX + I(8.0)
        node(s, xk, y, I(1.6), I(0.9), knob, fill=col, color=WHITE, size=T_BIG)
        text(s, xk + I(1.85), y, I(2.3), I(0.9), "set by you", size=T_BODY, bold=True,
             anchor=MSO_ANCHOR.MIDDLE)
    text(s, MX + I(1.3), BODY_T + I(4.3), I(6.5), I(0.5),
         "gray: set by a formula or adapted during the run", size=T_SEC, color=MUTED)


# ── C3 ────────────────────────────────────────────────────────────────────
def s_popsize_gif():
    s = content("A larger population sees the big picture",
                "局所解がたくさんある Rastrigin 関数で、集団の小さい CMA-ES と大きい CMA-ES を比べます。"
                "小さい集団は近くの谷に落ちますが、大きい集団は凹凸をならして、大域的な傾きに沿って最適解に向かいます。"
                "100 回ずつ回すと、小さい集団は 15 回、大きい集団は 99 回最適解に届きました。")
    picture(s, "popsize.gif", MX, BODY_T, h=I(4.5))
    x = I(10.4)
    for k, (num, cap) in enumerate([("15", "λ = 6"), ("99", "λ = 100")]):
        y = BODY_T + I(0.5) + k * I(1.9)
        text(s, x, y, I(2.4), I(1.0), [[B(num, BLUE, size=54), R(" / 100", MUTED, size=T_SEC)]])
        text(s, x, y + I(0.95), I(2.4), I(0.5), cap, size=T_SEC, color=MUTED)
    text(s, x, BODY_T + I(4.2), I(2.5), I(0.6), "runs that reached the optimum", size=T_SMALL,
         color=MUTED)
    source(s, "Our runs: CMA-ES on 2-D Rastrigin, same start;  60 generations for λ = 6, 30 for λ = 100")


def s_restarts():
    s = content("IPOP doubles the population; BIPOP mixes in small ones",
                "ES 系の答えは再スタートです。IPOP は止まるたびに集団を 2 倍にしてやり直します。"
                "BIPOP は大きい集団の再スタートと、小さい集団で小さいステップの再スタートを、使った評価回数が少ない方から選びます。"
                "大域構造のある問題は大きい集団が、構造の乏しい問題は小さい試行がたくさんあることが効きます。")
    picture_centered(s, "restarts.png", SW // 2, BODY_T + I(0.15), h=I(4.0))
    text(s, MX, I(5.9), CW, I(0.5),
         "one bar = one restart;  width = evaluations used;  height = population size",
         size=T_SEC, color=MUTED)


def s_lpsr_gif():
    s = content("L-SHADE starts wide and narrows down",
                "DE 系は逆の方向に進みました。L-SHADE は、使った評価回数に比例して集団を減らします。"
                "最初は大きな集団で広く探し、終わりは少ない個体で一つの谷を詰めます。"
                "CEC 2014 で 1 位となり、その後の DE 系の多くの手法の土台になりました。")
    picture(s, "lpsr.gif", MX + I(0.3), BODY_T - I(0.1), h=I(4.8))
    x = I(6.0)
    eq(s, "eq_lpsr", x + I(3.3), BODY_T + I(0.6))
    text(s, x, BODY_T + I(1.6), SW - MX - x, I(3.2), [
        [R("N  from  18D  to  4")],
        [B("L-SHADE", VERM), R("  1st at CEC 2014")],
        [B("jSO", VERM), R("  its refinement, 2nd at CEC 2017")],
    ], gap=22)
    source(s, "Illustration: DE current-to-pbest/1 with linear size reduction, 2-D Rastrigin, 800 evaluations")


def s_opposite():
    s = content("Opposite schedules answer different questions",
                "二つを並べると正反対です。IPOP は必要な大きさが分からないので小さい方から試し、L-SHADE は最初に広く探して絞ります。"
                "ただし問いが違います。IPOP は総予算を知らなくても動き、L-SHADE は総予算が分かっている前提で配分します。"
                "どちらが良いかは問題と予算によって変わります。")
    picture(s, "population_schedules.png", MX, BODY_T, h=I(4.45))
    x = I(9.2)
    text(s, x, BODY_T + I(0.6), SW - MX - x, I(3.8), [
        [B("IPOP", BLUE)], {"runs": [R("budget unknown")], "gap": 2},
        {"runs": [R("start small, grow")], "gap": 2},
        [B("L-SHADE", VERM)], {"runs": [R("budget known")], "gap": 2},
        {"runs": [R("spread it, then shrink")], "gap": 2},
    ], gap=30)


# ── C4 ────────────────────────────────────────────────────────────────────
def s_dependence():
    s = content("No algorithm wins on every function",
                "BBOB の 24 関数で、IPOP-CMA-ES と L-SHADE の公開データを比べました。上に伸びる棒は IPOP が速い関数、下は L-SHADE が速い関数です。"
                "単峰の関数の多くと、大域構造のある多峰関数では IPOP が勝ち、15、16、19 は L-SHADE が解けません。"
                "一方で変数分離の Rastrigin、3 と 4 は L-SHADE だけが解けます。")
    picture_centered(s, "problem_dependence.png", SW // 2, BODY_T, w=CW)
    source(s, "Speed ratio to reach 1e-8, BBOB D = 10;  ▲▼ only one solved;  ○ neither;  "
              "COCO archive")


def s_hybrids():
    s = content("Hybrids share one population between DE and CMA-ES",
                "一つ目の答えがハイブリッドです。一つの集団を DE の演算子と CMA-ES で共有し、どちらに評価回数を配るかを実行中に決めます。"
                "配り方は手法によって違い、改善量の比、質と多様性、決まった段階、成功回数などがあります。")
    cy = I(4.0)
    node(s, MX, cy - I(0.75), I(2.9), I(1.5), "one\npopulation", fill=TINT)
    node(s, I(5.3), I(2.35), I(2.6), I(1.0), "DE operators", fill=TINT_DE, color=VERM)
    node(s, I(5.3), I(4.65), I(2.6), I(1.0), "CMA-ES", fill=TINT_ES, color=BLUE)
    arrow(s, MX + I(2.9), cy - I(0.25), I(5.25), I(2.85), color=VERM)
    arrow(s, MX + I(2.9), cy + I(0.25), I(5.25), I(5.15), color=BLUE)
    text(s, I(3.65), cy - I(0.25), I(1.6), I(0.5), "how much?", size=T_SEC, color=MUTED, bold=True,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    x = I(8.6)
    for k, (nm, rk, how) in enumerate([("LSHADE-SPACMA", "CEC 2017, 4th", "by improvement ratio"),
                                       ("EBOwithCMAR", "CEC 2017, 1st", "by quality + diversity"),
                                       ("HSES", "CEC 2018, 1st", "in fixed stages"),
                                       ("EA4eig", "CEC 2022, 1st", "by success counts")]):
        y = BODY_T + I(0.25) + k * I(1.15)
        text(s, x, y, SW - MX - x, I(1.0), [[B(nm)],
                                           {"runs": [R(how, size=T_SEC), R(f"  ·  {rk}", MUTED, size=T_SMALL)],
                                            "gap": 2}])


def s_two_paths():
    s = content("Since L-SHADE, two paths: combine or refine",
                "L-SHADE 以降、二つの流れが並走しています。一つは CMA-ES と組み合わせる流れ、もう一つは DE そのものを磨き込む流れで、"
                "2020 年以降の優勝手法はむしろ後者が多いです。また EA4eig を詳しく調べた研究では、CMA-ES と CoBiDE を外した単純な版の方が"
                "CEC 2022 で良く、元の実装には順位に影響する不具合もありました。")
    root_x, root_y = MX, I(3.42)
    node(s, root_x, root_y, I(2.4), I(1.0), "L-SHADE", fill=TINT_DE, color=VERM)
    for k, (title, col, fill, items) in enumerate([
            ("combine with CMA-ES", HYB, TINT,
             [("LSHADE-SPACMA", "2017"), ("EBOwithCMAR", "2017"), ("EA4eig", "2022")]),
            ("refine DE", VERM, TINT_DE,
             [("jSO", "2017"), ("NL-SHADE-RSP", "2021"), ("L-SRTDE", "2024")])]):
        y = I(2.3) + k * I(2.25)
        arrow(s, root_x + I(2.4), root_y + I(0.5), I(4.1), y + I(0.5), color=col)
        text(s, I(4.2), y - I(0.55), I(6), I(0.5), title, size=T_SEC, bold=True, color=col)
        for j, (nm, yr) in enumerate(items):
            x = I(4.2) + j * I(2.85)
            node(s, x, y, I(2.65), I(1.0), [[B(nm, size=T_SEC)],
                                            {"runs": [R(yr, MUTED, size=T_SMALL)], "gap": 0}],
                 fill=fill, size=T_SEC)
    text(s, MX, I(5.85), CW, I(0.5), [[B("Simpler can win: "),
                                       R("EA4eig without CMA-ES and CoBiDE did better on CEC 2022")]],
         size=T_SEC)
    source(s, "Biedrzycki, Evol. Comput. 34(2), 2026")


def s_when():
    s = content("Decide before the run, during it, or all along",
                "ハイブリッドとは別の答えが、問題の特徴を見て手法を選ぶことです。実行前に特徴量を測って選ぶ方法、"
                "実行の途中で軌跡から特徴を計算して切り替える方法があります。ハイブリッドは実行中ずっと、成功の履歴で配分を変えています。"
                "途中で切り替える方法の利得の見積もりは、引き継ぎを無視した理論上の上限である点に注意が必要です。")
    y = I(3.75); x0, x1 = I(2.5), I(12.0)
    box(s, x0, y - I(0.09), x1 - x0, I(0.18), fill=LINE)
    arrow(s, x1 - I(0.3), y, x1 + I(0.15), y, color=LINE, weight=6)
    text(s, x1 - I(1.6), y + I(0.25), I(1.8), I(0.5), "one run", size=T_SEC, color=MUTED,
         align=PP_ALIGN.RIGHT)
    for x, when, what, how, top in [(x0, "before", "select one algorithm", "landscape features + ML", I(1.8)),
                                    (I(7.2), "during", "switch once", "trajectory features", I(1.8))]:
        shape(s, MSO_SHAPE.OVAL, x - I(0.22), y - I(0.22), I(0.44), I(0.44), fill=INK)
        text(s, x - I(1.8), top, I(3.6), I(1.5), [[B(when)], {"runs": [R(what)], "gap": 2},
                                                  {"runs": [R(how, MUTED, size=T_SEC)], "gap": 2}],
             align=PP_ALIGN.CENTER)
        line_ = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x, top + I(1.45), x, y - I(0.25))
        line_.line.color.rgb = LINE; line_.line.width = Pt(2)
    text(s, I(5.25), y + I(0.45), I(4.0), I(1.5), [[B("all along")], {"runs": [R("re-allocate")], "gap": 2},
                                                  {"runs": [R("success history (hybrids)", MUTED, size=T_SEC)],
                                                   "gap": 2}], align=PP_ALIGN.CENTER)
    source(s, "Kerschke & Trautmann 2019;  Vermetten et al. 2020 (upper-bound gains);  Kostovska et al. 2022")


# ── summary ───────────────────────────────────────────────────────────────
def s_summary():
    global SECTION
    SECTION = "Summary"
    s = content("Each answer left the next question open",
                "まとめです。悪条件には CMA-ES が共分散の学習で、DE 系は固有ベクトル交叉で答えました。"
                "パラメータには ES は既定の式、DE は成功履歴で答え、集団サイズが残りました。"
                "集団サイズには ES は増やし、DE は減らすという正反対の答えが出て、どれも問題によって向き不向きがあるので、"
                "組み合わせる流れと磨き込む流れが並走しています。")
    w = I(2.5); gap = (CW - 4 * w) / 3
    top = BODY_T + I(0.15)
    answers = [("CMA-ES learns C", "eigen crossover"), ("default formulas", "SHADE memory"),
               ("IPOP grows λ", "L-SHADE shrinks N"), ("hybrids", "refined DE")]
    left = ["local search", "population size", "problem-dependent"]
    for k, (c, name, icon) in enumerate(ROAD):
        x = MX + k * (w + gap)
        box(s, x, top, w, I(3.5), fill=TINT)
        text(s, x + I(0.2), top + I(0.2), w - I(0.4), I(1.0), [[B(c, size=T_BIG)],
                                                              {"runs": [B(name, size=T_SEC)], "gap": 0}])
        es, de = answers[k]
        text(s, x + I(0.2), top + I(1.45), w - I(0.4), I(2.0), [
            [B("ES  ", BLUE, size=T_SMALL), R(es, size=T_SEC)],
            [B("DE  ", VERM, size=T_SMALL), R(de, size=T_SEC)]], gap=14)
        if k < 3:
            ax_ = x + w + I(0.06)
            arrow(s, ax_, top + I(1.75), ax_ + gap - I(0.12), top + I(1.75), color=INK, weight=3)
            label(s, ax_ + (gap - I(0.06)) // 2, top + I(3.65), w + gap, left[k], size=T_SEC,
                  color=MUTED)
    text(s, MX, I(5.95), CW, I(0.5), "gray under each arrow: what that answer left open",
         size=T_SMALL, color=MUTED)


def s_open():
    s = content("Three open problems",
                "残された課題は三つです。一つ目は予算の配り方で、最近の成功を指標にする方法は短期的で、問題の構造を直接見ていません。"
                "二つ目は部品の寄与で、複雑なハイブリッドほど分析が追いつかず、単純化した方が強い例もあります。"
                "三つ目は高次元で、共分散の学習は次元の 2 乗の量を推定するため遅くなります。"
                "新しい手法を見るときは、どの困難に答えていて何を残しているかを問うと読みやすくなる、というのが今日の結論です。")
    w = (CW - 2 * I(0.4)) / 3
    for k, (n, hd, d) in enumerate([
            ("1", "Allocation", [R("success is short-term;\nit does not see the structure")]),
            ("2", "Contribution", [R("which part of a hybrid\nactually works?")]),
            ("3", "Dimension", [R("covariance has D"), SUP("2"), R(" entries")])]):
        x = MX + k * (w + I(0.4))
        box(s, x, BODY_T + I(0.2), w, I(2.6), fill=TINT)
        text(s, x + I(0.3), BODY_T + I(0.4), w - I(0.6), I(2.3), [
            [B(n, MUTED, size=T_BIG)], {"runs": [B("" + hd)], "gap": 4},
            {"runs": [(t, dict(o, size=T_SEC)) for t, o in d], "gap": 6}])
    text(s, MX, I(4.95), CW, I(1.2),
         "Ask of any new method: which difficulty does it answer, and what does it leave open?",
         size=T_HEAD, bold=True, spacing=1.0)


def s_refs():
    global SECTION
    SECTION = "References"
    s = content("Key references", "主な参考文献です。全体は配布資料に載せています。")
    left = [
        "Hansen & Ostermeier, Evol. Comput. 9(2), 2001 — CMA-ES",
        "Hansen, arXiv:1604.00772, 2016 — CMA-ES tutorial",
        "Storn & Price, J. Global Optim. 11(4), 1997 — DE",
        "Guo & Yang, IEEE TEVC 19(1), 2015 — eigen crossover",
        "Brest et al., IEEE TEVC 10(6), 2006 — jDE",
        "Zhang & Sanderson, IEEE TEVC 13(5), 2009 — JADE",
        "Tanabe & Fukunaga, IEEE CEC 2013 — SHADE",
        "Tanabe & Fukunaga, IEEE CEC 2014 — L-SHADE",
        "Hansen & Kern, PPSN VIII, 2004 — population size",
    ]
    right = [
        "Auger & Hansen, IEEE CEC 2005 — IPOP-CMA-ES",
        "Hansen, GECCO 2009 — BIPOP-CMA-ES",
        "Mohamed et al., IEEE CEC 2017 — LSHADE-SPACMA",
        "Kumar et al., IEEE CEC 2017 — EBOwithCMAR",
        "Zhang & Shi, IEEE CEC 2018 — HSES",
        "Bujok & Kolenovský, IEEE CEC 2022 — EA4eig",
        "Biedrzycki, Evol. Comput. 34(2), 2026 — EA4eig analysis",
        "Kerschke & Trautmann, Evol. Comput. 27(1), 2019",
        "Hansen et al., Optim. Methods Softw. 36(1), 2021 — COCO",
    ]
    w = (CW - I(0.35)) / 2
    text(s, MX, BODY_T, w, I(4.8), left, size=T_SMALL, gap=8)
    text(s, MX + w + I(0.35), BODY_T, w, I(4.8), right, size=T_SMALL, gap=8)
    source(s, "Full list (52 items) in the handout")


# ══════════════════════════════════════════════════════════════════════════
title_slide()
s_problem()
s_two()
roadmap()
s_timeline()
roadmap(0)
s_cma_gif(); s_cma_update(); s_rotation(); s_eigen()
roadmap(1)
s_shade(); s_knob()
roadmap(2)
s_popsize_gif(); s_restarts(); s_lpsr_gif(); s_opposite()
roadmap(3)
s_dependence(); s_hybrids(); s_two_paths(); s_when()
s_summary(); s_open()
s_refs()

out = (HERE / "render" / "20261204_static.pptx") if STATIC else (HERE.parent / "20261204.pptx")
out.parent.mkdir(exist_ok=True)
prs.save(str(out))
print("saved", out, "with", len(prs.slides), "slides")
