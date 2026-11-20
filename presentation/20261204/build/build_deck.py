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
TINT = RGBColor(0xF2, 0xF2, 0xF2)
TINT_ES = RGBColor(0xE6, 0xF1, 0xF8)
TINT_DE = RGBColor(0xFB, 0xEE, 0xE5)
TAKE_T = I(5.75)         # the slide's closing claim
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

# ── geometry / type scale ──────────────────────────────────────────────────
SW, SH = I(13.333), I(7.5)
MX = I(0.65)
CW = SW - 2 * MX
HEAD_T = I(0.78)
BODY_T = I(1.7)
NAV_T = I(0.2)           # section header (table of contents) on every slide
NAV = ["Background", "DE", "CMA-ES", "Combining", "Do parts help?", "Summary"]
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
    text(s, x + I(0.3), ty, w - I(0.6), top + h - ty - I(0.2), paras)


# ── chrome ─────────────────────────────────────────────────────────────────
def nav(s, current):
    """Table of contents across the top; the current section is bold and marked below."""
    pad = 8                                   # characters of space after each label
    total = sum(len(n) + pad for n in NAV)
    widths = [int(CW * (len(n) + pad) / total) for n in NAV]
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
    return NAV.index(SECTION) if SECTION in NAV else len(NAV) - 1


def content(headline, note):
    s = slide()
    nav(s, section_index())
    text(s, MX, HEAD_T, CW, I(0.9), headline, size=T_HEAD, bold=True, spacing=1.0)
    text(s, SW - MX - I(1.5), FOOT_T, I(1.5), I(0.3), str(_PAGE), size=T_SMALL, color=FOOT,
         align=PP_ALIGN.RIGHT)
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


def takeaway(s, runs):
    text(s, MX, TAKE_T, CW, I(0.6), [runs if isinstance(runs, list) else [B(runs)]])


def source(s, runs):
    tb = text(s, MX, SRC_T, CW, I(0.35), [runs if isinstance(runs, list) else [R(runs, MUTED)]],
              size=T_SMALL, color=MUTED)
    tb.name = "source"


# ══════════════════════════════════════════════════════════════════════════
# Slides
# ══════════════════════════════════════════════════════════════════════════
def sec(name):
    global SECTION
    SECTION = name


def title_slide():
    s = slide()
    nav(s, None)
    text(s, MX, I(1.95), I(11.5), I(0.5), "Survey seminar, December 4, 2026", size=T_SEC, color=MUTED)
    text(s, MX, I(2.45), I(11.8), I(1.8),
         "Combining and Selecting Algorithms for\nContinuous Black-Box Optimization",
         size=T_TITLE, bold=True, spacing=1.0)
    text(s, MX, I(4.4), I(11.8), I(0.6), [[
        R("Who gets the next evaluation, and based on what?")]])
    text(s, MX, I(5.9), I(11), I(0.9),
         ["Kosei Matsuzaki", "M1, Iba Laboratory, The University of Tokyo"],
         size=T_SEC, color=MUTED, gap=4)
    s.notes_slide.notes_text_frame.text = (
        "連続ブラックボックス最適化で複数の手法をどう組み合わせて選ぶかを調べたサーベイです。"
        "次の評価を誰に配るか、何を手がかりにするか。この一つの問いで全体を整理します。")


# ── Introduction ───────────────────────────────────────────────────────────
def s_problem():
    s = content("Without a formula we cannot follow the gradient",
                "左は式が分かっている場合です。"
                "微分すれば下る方向が分かるので、勾配降下法で矢印に沿って最適解まで下れます。"
                "右がブラックボックスの場合です。"
                "同じ点で分かるのは f の値が一つだけで、どちらに進めば下るのかは分かりません。"
                "分かるのは実際に点を試して値を比べたときだけです。"
                "しかも 1 回の評価には時間がかかるので、むやみに試せません。"
                "そこで点の集まりを賢く動かす進化計算を使います。")
    picture_centered(s, "blackbox.png", SW // 2, BODY_T - I(0.05), h=I(4.7))

def s_dependence():
    sec("Combining")
    s = content("Neither algorithm wins on every function",
                "BBOB の 24 関数で IPOP-CMA-ES と L-SHADE の公開データを比べました。"
                "上向きの棒は IPOP が速い関数で、下向きは L-SHADE が速い関数です。"
                "細長い谷では CMA-ES が勝ち、変数が独立な多峰関数では DE が勝ちます。"
                "どちらか一つでは足りないというのが出発点です。")
    picture_centered(s, "problem_dependence.png", SW // 2, BODY_T, w=CW)
    source(s, "COCO data archive, BBOB in 10 variables.")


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
    s = content("In a narrow valley the learned shape makes the difference",
                "CMA-ES は良かったステップの方向に分布を伸ばして谷の形を学びます。"
                "左は形を学ばない ES で右が CMA-ES です。"
                "変数どうしが絡んだ細長い谷に強いのが特徴です。")
    picture_centered(s, "cma_vs_iso.gif", SW // 2, BODY_T, h=I(4.95))


def s_lpsr_gif():
    s = content("L-SHADE shrinks the population as the budget runs out",
                "L-SHADE は SHADE に、集団を小さくしていく仕組みを足したものです。"
                "評価回数に比例して、点の数を 18 × D 個から 4 個まで線形に減らします。"
                "最初は多くの点で広く探し、終わりは少ない点で一つの谷を詰めます。"
                "L-SHADE は 2014 年の競技会 CEC で優勝し、その後の DE 系の優勝手法の多くの土台になりました。")
    picture_centered(s, "lpsr.gif", (MX + I(6.0)) // 2, BODY_T - I(0.15), h=I(4.85))
    x = I(6.5)
    math(s, r"N = \mathrm{round}\left(N_{\mathrm{init}} + (N_{\min} - N_{\mathrm{init}})\,"
            r"\frac{\mathit{nfe}}{\mathit{nfe}_{\max}}\right)", (x + SW - MX) // 2, BODY_T + I(1.2),
         size=T_SEC + 4, anchor="center", cy=True)
    text(s, x, BODY_T + I(2.4), SW - MX - x, I(0.5), [[B("from 18 × D points down to 4", VERM)]])
    text(s, x, BODY_T + I(3.1), SW - MX - x, I(0.5), [[B("L-SHADE won CEC 2014")]])
    source(s, "Tanabe & Fukunaga, IEEE CEC 2014.")

def s_loop():
    s = content("Methods that combine operators share one loop",
                "一つの実行の中で演算子を組み合わせる手法はすべてこのループで書けます。"
                "配分を固定する手法は、下の矢印で取り分を変えない特別な場合です。"
                "各演算子が取り分に応じて新しい点を作ります。"
                "評価して良い点を残し、各演算子の働きを信用として測ります。"
                "その信用を次の取り分に変えます。"
                "手法ごとに違うのは信用の測り方と取り分への変え方と更新の頻度です。")
    cy = I(3.75)
    node(s, MX, cy - I(0.7), I(2.4), I(1.4), "shared\npopulation")
    ops = [("DE operator 1", TINT_DE, VERM), ("DE operator 2", TINT_DE, VERM), ("CMA-ES", TINT_ES, BLUE)]
    for k, (nm, fill, col) in enumerate(ops):
        y = I(2.0) + k * I(1.25)
        node(s, I(4.0), y, I(2.6), I(0.9), nm, fill=fill, color=col)
        arrow(s, MX + I(2.4), cy, I(3.95), y + I(0.45), color=LINE, weight=2.5)
        arrow(s, I(6.6), y + I(0.45), I(7.75), cy, color=LINE, weight=2.5)
    node(s, I(7.8), cy - I(0.6), I(2.2), I(1.2), "evaluate and\nkeep better")
    node(s, I(10.45), cy - I(0.6), I(2.2), I(1.2), "credit", fill=WHITE, line=INK)
    arrow(s, I(10.0), cy, I(10.4), cy, color=INK)
    # feedback
    yb = I(5.75)
    arrow(s, I(11.55), cy + I(0.6), I(11.55), yb - I(0.05), color=INK)
    node(s, I(4.9), yb - I(0.15), I(3.2), I(0.95), "shares", fill=WHITE, line=INK)
    arrow(s, I(11.55), yb + I(0.33), I(8.15), yb + I(0.33), color=INK)
    arrow(s, I(4.85), yb + I(0.33), MX + I(1.2), yb + I(0.33), color=INK)
    arrow(s, MX + I(1.2), yb + I(0.33), MX + I(1.2), cy + I(0.75), color=INK)
    text(s, I(8.1), yb + I(0.35), I(3.3), I(0.4), "selection rule", size=T_SEC, color=MUTED,
         align=PP_ALIGN.CENTER)


def s_aos():
    s = content("Same credit, three rules, different shares",
                "この問題は適応的演算子選択として研究されてきました。"
                "同じ信用を 3 つの規則に通すと取り分がこれだけ変わります。"
                "確率一致は信用にほぼ比例させるので取り分が分散します。"
                "adaptive pursuit は最良の演算子に大半を集め、残りには下限だけを配ります。"
                "UCB はあまり使っていない演算子にボーナスを足すので、ときどき C も試します。")
    picture_centered(s, "aos_rules.png", SW // 2, BODY_T - I(0.05), h=I(4.75))
    source(s, "Thierens, GECCO 2005.  Fialho et al., Ann. Math. Artif. Intell., 2010.")



def s_aos_eq():
    s = content("Each rule is one line of arithmetic",
                "三つの規則を式で見ます。"
                "q_k は演算子 k の信用で、K は演算子の数です。"
                "確率一致は、信用の割合に下限 p_min を足した取り分にします。"
                "adaptive pursuit は、いま最良の演算子 a* の確率を上限 p_max に向けて β ずつ近づけ、他は下限に近づけます。"
                "UCB は、平均の信用に、あまり使っていない演算子ほど大きいボーナスを足し、最大のものを選びます。")
    rows = [("probability\nmatching", r"p_k = p_{\min} + (1 - K\,p_{\min})\,\dfrac{q_k}{\sum_j q_j}",
             "share follows credit"),
            ("adaptive\npursuit", r"p_{a^*} \leftarrow p_{a^*} + \beta\,(p_{\max} - p_{a^*})",
             "most to the current best"),
            ("UCB bandit", r"k^* = \arg\max_k\ \hat{q}_k + C\sqrt{\dfrac{2 \ln \sum_j n_j}{n_k}}",
             "bonus for rarely used ones")]
    top, rh = BODY_T + I(0.1), I(1.35)
    for r_, (nm, e, what) in enumerate(rows):
        y = top + r_ * rh
        if r_ % 2 == 0:
            box(s, MX, y, CW, rh, fill=TINT)
        node(s, MX + I(0.1), y, I(2.6), rh, nm, fill=None if r_ % 2 else TINT, size=T_BODY)
        math(s, e, MX + I(3.0), y + rh // 2, size=T_BODY + 2, cy=True)
        text(s, I(9.6), y, SW - MX - I(9.7), rh, what, size=T_SEC, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    source(s, "Thierens, GECCO 2005.  Fialho et al., Ann. Math. Artif. Intell., 2010.")

def s_rules():
    s = content("Competition winners use the same loop with different rules",
                "競技会の上位手法も同じループで、配分の規則だけが違います。"
                "LSHADE-SPACMA は改善量の比で点ごとの確率を動かします。"
                "EBOwithCMAR は良さと広がりで部分集団を採点します。"
                "IMODE は改善率に比例して配り、EA4eig は成功回数でルーレットを回します。"
                "どれも取り分に下限を置き、どの部品にも評価を残しています。")
    rows = [("LSHADE-SPACMA", "CEC 2017, 4th", "L-SHADE + CMA-ES", "per point by each part's improvement"),
            ("EBOwithCMAR", "CEC 2017, 1st", "DE-like + CMA-ES", "quality + spread, every ~50 generations"),
            ("IMODE", "CEC 2020, 1st", "3 DE operators", "by improvement, every generation"),
            ("EA4eig", "CEC 2022, 1st*", "4 algorithms", "one algorithm per generation")]
    cw = [I(2.75), I(1.7), I(2.7), CW - I(7.15)]
    top = BODY_T - I(0.05)
    for k, cells in enumerate([("algorithm", "result", "parts", "how the shares are set")] + rows):
        h = I(0.64); y = top + k * h
        if k % 2 == 1:
            box(s, MX, y, CW, h, fill=TINT)
        x = MX
        for ci, (val, w) in enumerate(zip(cells, cw)):
            hdr = k == 0
            text(s, x + I(0.25), y, w - I(0.3), h, val, size=14 if ci == 1 else T_SEC,
                 bold=hdr or ci == 0, color=MUTED if hdr or ci == 1 else INK, anchor=MSO_ANCHOR.MIDDLE)
            x += w
    text(s, MX, I(5.5), I(2.4), I(0.6), "IMODE's rule", size=T_SEC, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    eq(s, "eq_imode", I(5.4), I(5.8))
    callout(s, I(9.0), I(5.3), SW - MX - I(9.0), I(0.95),
            [R("       each operator's gain")], tip=(I(8.0), I(5.8)))
    math(s, "q_k", I(9.2), I(5.77), size=T_SEC + 2, cy=True)
    source(s, "* 2nd after a bug fix, Biedrzycki 2026.")


def s_shares():
    s = content("Shares shift with the problem but stay noisy",
                "IMODE の規則で 3 つの演算子に配分させました。"
                "左の細長く傾いた谷では、良い点に向かう DE が約 6 割を安定して占めます。"
                "右の Rastrigin では取り分が揺れ続けます。"
                "配分は問題に応じて変わりますが、信用は短期的で雑音を含みます。")
    picture_centered(s, "alloc_shares.png", SW // 2, BODY_T, h=I(4.55))
    source(s, "Our runs.")


# ── Do parts help? ─────────────────────────────────────────────────────────
def s_biedrzycki():
    s = content("Two of EA4eig's four parts beat all four",
                "CEC 2022 の優勝手法 EA4eig を詳しく調べた研究です。"
                "4 つの部品すべてを使うより、IDEbd と jSO の 2 つだけの方がずっと良い成績でした。"
                "範囲外の点を評価する不具合を直すと EA4eig は 2 位に下がります。"
                "他の部品に隠れていた IDEbd の不具合を直すと、IDEbd 単独が最も強くなりました。"
                "最も効くパラメータ 2 つはコードに直接書かれていて調整されていませんでした。"
                "競技会でも組合せが勝ち続けてはいません。2024 年の優勝手法 L-SRTDE は単一戦略の DE です。")
    picture_centered(s, "biedrzycki.png", (MX + I(8.6)) // 2, BODY_T - I(0.05), w=I(7.6))
    x = I(8.9)
    text(s, x, BODY_T - I(0.05), SW - MX - x, I(4.0), [
        [R("Drops to 2nd after a fix")],
        [R("IDEbd alone wins")],
        [R("Key settings untuned")],
        [R("2024 winner is one DE")],
    ], gap=26)
    source(s, "Biedrzycki, Evol. Comput. 34(2), 2026.")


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
    s = content("Two building blocks first, then how to combine them",
                "今日の流れです。"
                "まず部品になる二つの手法、DE と CMA-ES の仕組みを、更新式と実際の動きで説明します。"
                "次に、この二つを一つの実行の中で組み合わせる方法を見ます。"
                "最後に、組み合わせた部品が本当に効いているかを調べた研究を紹介します。")
    w = (CW - 3 * I(0.3)) / 4; top = BODY_T - I(0.05); h = I(3.9)
    cards = [("DE", "flow_de_mut.png", "builds new points from differences in the population", VERM),
             ("CMA-ES", "flow_cma_update.png", "learns the shape of a normal distribution", BLUE),
             ("Combining", "sig_success.png", "splits one population between the two by recent success", INK),
             ("Do parts help?", "icon_code.png", "tests each part by removing it", INK)]
    for k, (nm, icon, what, col) in enumerate(cards):
        x = MX + k * (w + I(0.3))
        box(s, x, top, w, h, fill=TINT)
        picture_fit(s, icon, x + I(0.3), top + I(0.3), w - I(0.6), I(1.2))
        text(s, x + I(0.3), top + I(1.75), w - I(0.6), I(0.5), [[B(nm, col)]],
             align=PP_ALIGN.CENTER)
        text(s, x + I(0.3), top + I(2.4), w - I(0.6), I(1.3), what, size=T_SEC, align=PP_ALIGN.CENTER)


def s_summary():
    sec("Summary")
    s = content("Summary",
                "まとめです。"
                "DE と CMA-ES は得意な地形がほぼ逆です。DE は集団の差で多峰に強く、CMA-ES は分布の形を学んで細長い谷に強いです。"
                "組合せの手法は一つの集団を共有し、直近の改善量で次の評価を配ります。LSHADE-SPACMA の FCP がその例です。"
                "ただし部品を増やせば良くなるわけではなく、EA4eig では 4 つより 2 つの部品の方が強いことが示されました。")
    rows = [("DE and CMA-ES are good at opposite landscapes", "flow_de_mut.png", "flow_cma_update.png"),
            ("Combined methods share one population and split it by recent improvement", "sig_success.png", None),
            ("More parts is not better: test each part by removing it", "icon_code.png", None)]
    top, rh = BODY_T - I(0.05), I(1.45)
    for r_, (t_, ic1, ic2) in enumerate(rows):
        y = top + r_ * (rh + I(0.2))
        box(s, MX, y, CW, rh, fill=TINT)
        text(s, MX + I(0.3), y, I(0.6), rh, str(r_ + 1), size=T_BIG, bold=True, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
        if ic2:
            picture_fit(s, ic1, MX + I(1.0), y + I(0.15), I(1.8), rh - I(0.3))
            picture_fit(s, ic2, MX + I(2.9), y + I(0.15), I(1.8), rh - I(0.3))
        else:
            picture_fit(s, ic1, MX + I(1.0), y + I(0.15), I(3.7), rh - I(0.3))
        text(s, MX + I(5.0), y, CW - I(5.3), rh, t_, size=T_BODY, anchor=MSO_ANCHOR.MIDDLE)

def s_open():
    s = content("Open problems",
                "残された課題は三つです。"
                "一つ目は部品の寄与です。"
                "部品が多いほど不具合や不要な部品が隠れるので、部品を外して比べることを標準にすべきです。"
                "二つ目は手がかりの質です。"
                "改善量は短期的で雑音を含み、大きく進める段階の方法に偏ります。"
                "三つ目は公平な比較です。"
                "調整の手間や順位の付け方で結論が変わります。"
                "最後に、組み合わせた手法を見るときは、各部品が何を足しているかと、次の評価を誰に配るかを決めているものは何かを問うてください。")
    w = (CW - 2 * I(0.4)) / 3
    for k, (n, hd, d) in enumerate([
            ("1", "What each part adds", "bugs hide in big combinations,\nso compare with parts removed"),
            ("2", "Better signals", "improvement is short-term\nand noisy"),
            ("3", "Fair comparison", "tune every method equally\nbefore comparing")]):
        x = MX + k * (w + I(0.4))
        box(s, x, BODY_T - I(0.05), w, I(2.7), fill=TINT)
        text(s, x + I(0.3), BODY_T - I(0.05) + I(0.25), w - I(0.6), I(2.4), [
            [B(n, MUTED, size=T_BIG)], {"runs": [B(hd)], "gap": 4},
            {"runs": [R(d.replace("\n", " "), size=T_SEC)], "gap": 8}])


def s_refs():
    s = content("Key references", "主な参考文献です。全体は配布資料に載せています。")
    left = [
        "Loshchilov & Hutter, arXiv 1604.07269, 2016 — tuning with CMA-ES",
        "Hornby et al., Evol. Comput. 19(1), 2011 — evolved antenna",
        "Salimans et al., arXiv 1703.03864, 2017 — ES for control",
        "Rice, Advances in Computers 15, 1976 — algorithm selection",
        "Storn & Price, J. Glob. Optim. 11(4), 1997 — DE",
        "Tanabe & Fukunaga, IEEE CEC 2013 — SHADE",
        "Tanabe & Fukunaga, IEEE CEC 2014 — L-SHADE",
        "Hansen & Ostermeier, Evol. Comput. 9(2), 2001 — CMA-ES",
        "Hansen, arXiv 1604.00772, 2016 — CMA-ES tutorial",
    ]
    right = [
        "Qin, Huang, Suganthan, IEEE TEVC 13(2), 2009 — SaDE",
        "Thierens, GECCO 2005 — adaptive pursuit",
        "Fialho et al., Ann. Math. Artif. Intell. 60, 2010 — bandit AOS",
        "Mohamed et al., IEEE CEC 2017 — LSHADE-SPACMA",
        "Kumar et al., IEEE CEC 2017 — EBOwithCMAR",
        "Sallam et al., IEEE CEC 2020 — IMODE",
        "Bujok & Kolenovský, IEEE CEC 2022 — EA4eig",
        "Biedrzycki, Evol. Comput. 34(2), 2026 — EA4eig analysis",
        "Hansen et al., Optim. Methods Softw. 36(1), 2021 — COCO",
    ]
    def entry(line):                      # "citation — name" -> name in bold, then the citation
        cite, _, name = line.partition(" — ")
        return [B(name + "  "), R(cite)] if name else [R(cite)]
    w = (CW - I(0.35)) / 2
    text(s, MX, BODY_T - I(0.1), w, I(4.9), [entry(l) for l in left], size=T_SMALL, gap=5)
    text(s, MX + w + I(0.35), BODY_T - I(0.1), w, I(4.9), [entry(l) for l in right], size=T_SMALL, gap=5)


# ── beginner background ───────────────────────────────────────────────────
def s_examples():
    sec("Background")
    s = content("Many real problems can only be tried and scored",
                "なぜこういう最適化が要るのかを三つの例で示します。"
                "どの例も、こちらが選ぶ値 x と、試すと返ってくる点数 f(x) と、1 回試す手間があります。"
                "ニューラルネットでは学習率などを選び、検証誤差を見ます。1 回の評価は 5 分から 30 分の学習です。"
                "Loshchilov と Hutter はこれを CMA-ES で行い、30 台の GPU で並列に評価しました。"
                "アンテナでは針金の長さと角度を選び、電磁界シミュレーションで仕様に合うかを測ります。"
                "こうして設計したアンテナが 2006 年に NASA の ST5 衛星に載りました。"
                "ロボットでは制御器の重みを選び、物理シミュレータでどれだけ歩けたかを測ります。"
                "Salimans らは進化戦略で人型ロボットを歩かせました。"
                "どれも f は動かすことしかできず、中の式は見えません。しかも 1 回ごとに時間がかかります。")
    w = (CW - 2 * I(0.4)) / 3; top = BODY_T - I(0.05); h = I(3.5)
    cards = [("Tune a network", "ex_nn.png", "training settings", "validation error",
              "a 5 to 30 min run", "CMA-ES on 30 GPUs"),
             ("Design an antenna", "ex_antenna.png", "wire shape", "fit to the spec",
              "one simulation", "flew on NASA's ST5"),
             ("Teach a robot to walk", "ex_robot.png", "controller weights", "distance walked",
              "one simulated walk", "ES trained a humanoid")]
    lab_w = I(0.75)                           # label column, so every value starts at the same x
    for k, (nm, icon, x_, f_, cost, case) in enumerate(cards):
        x = MX + k * (w + I(0.4)); xl = x + I(0.3); xv = xl + lab_w
        box(s, x, top, w, h, fill=TINT)
        picture_fit(s, icon, xl, top + I(0.25), w - I(0.6), I(1.0))
        text(s, xl, top + I(1.45), w - I(0.6), I(0.45), nm, bold=True, align=PP_ALIGN.CENTER)
        for r_, (lab, val, col) in enumerate([("x", x_, BLUE), ("f(x)", f_, BLUE), ("cost", cost, VERM)]):
            y = top + I(2.05) + r_ * I(0.42)
            if lab == "cost":
                text(s, xl, y, lab_w, I(0.4), lab, size=T_SEC, bold=True, color=col)
            else:
                math(s, "f(x)" if lab == "f(x)" else "x", xl, y + I(0.2), size=T_SEC + 2, color=col, cy=True)
            text(s, xv, y, w - I(0.6) - lab_w, I(0.4), val, size=T_SEC)
    source(s, "Loshchilov & Hutter, arXiv 1604.07269, 2016.  Hornby et al., Evol. Comput. 19(1), 2011.  "
              "Salimans et al., arXiv 1703.03864, 2017.")


def s_hard():
    s = content("Trying nearby points gets stuck or crawls",
                "勾配がないとき、まず思いつくのは、今の点の近くを試して良ければ移るという方法です。"
                "左の小さな谷がたくさんある地形では、近くのくぼみに入ると周りはすべて悪いので、そこから出られません。"
                "右の細長く傾いた谷では、良くなる向きが谷の向きとずれているので、左右に振れながら少しずつしか進めません。"
                "しかもどちらの地形かは外からは分かりません。"
                "そこで、点の集まりを使い、試し方を工夫する進化計算を使います。")
    picture_centered(s, "slope_fails.png", SW // 2, BODY_T - I(0.05), h=I(4.7))


def s_purpose():
    s = content("The aim is to do well on problems we have not seen",
                "進化計算にはたくさんの種類があり、問題ごとに向き不向きがあります。"
                "この分野の目的です。"
                "新しい問題が来たとき、どの手法が向くかは事前に分かりません。"
                "今は専門家が経験で手法を選び、試しながら調整しています。"
                "これを、手法を自動で選んだり組み合わせたりすることで置き換えるのが目標です。"
                "選び方の影響は大きく、同じ問題でも手法によって 1000 倍の差がつくことがあります。"
                "しかも 1 回の評価に時間がかかるので、全部の手法を試すことはできません。"
                "この問いは Rice が 1976 年に手法選択問題として定式化したものにさかのぼります。")
    y, h = BODY_T + I(0.15), I(1.2)
    node(s, MX, y + I(0.35), I(2.6), h, "a new\nproblem", fill=TINT)
    arrow(s, MX + I(2.65), y + I(0.95), I(3.85), y + I(0.95), color=INK)
    node(s, I(3.9), y + I(0.35), I(3.4), h, "pick and combine\nautomatically", fill=INK, color=WHITE)
    for k, nm in enumerate(["method A", "method B", "method C"]):
        ya = y + k * I(0.68)
        node(s, I(8.25), ya, I(2.4), I(0.56), nm, fill=TINT, color=INK, size=T_SEC)
        arrow(s, I(7.35), y + I(0.95), I(8.2), ya + I(0.28), color=LINE, weight=2.5)
        arrow(s, I(10.7), ya + I(0.28), I(11.2), y + I(0.95), color=LINE, weight=2.5)
    node(s, I(11.25), y + I(0.35), SW - MX - I(11.25), h, "good result\nin budget", fill=WHITE, line=INK,
         size=T_SEC)
    w = (CW - I(0.4)) / 2; yt = BODY_T + I(2.45)
    cols = [("Goal", "replace an expert's trial and error"),
            ("Why it matters", "the right choice can be 1000 times faster, and every try costs time")]
    for k, (hd, d) in enumerate(cols):
        x = MX + k * (w + I(0.4))
        box(s, x, yt, w, I(1.6), fill=TINT)
        text(s, x + I(0.3), yt + I(0.25), w - I(0.6), I(1.9), [[B(hd)], {"runs": [R(d, size=T_SEC)], "gap": 8}])
    source(s, "Rice, Advances in Computers 15, 1976.")

def s_ea():
    s = content("Evolutionary algorithms improve a population of points",
                "近くを試すだけでは閉じ込められるので、点の集まりで探す進化計算を使います。"
                "上の段が 1 世代です。"
                "今の点の集まり、つまり集団から、値の良い半分を選びます。塗りつぶした点がそれです。"
                "その点のまわりに新しい点を試します。"
                "新しい点も評価し、古い点と合わせて良い 10 点を残します。"
                "下の段のように、これを繰り返すと集団が良い谷に集まります。"
                "新しい点の作り方が手法ごとに違い、次から代表的な DE と CMA-ES を見ます。")
    picture_centered(s, "ea_cycle.png", SW // 2 - I(0.4), BODY_T - I(0.15), h=I(5.2))

def s_early():
    s = content("The first methods fixed the split or followed success",
                "初期の手法は二種類です。"
                "上の段は配分を固定する手法です。CoDE は 3 つの演算子で 1 点ずつ作って最良を残します。"
                "PAP は手法ごとに集団と予算を先に決めて良い点をやり取りします。HSES は段階を決まった順に行い、CEC 2018 で優勝しました。"
                "下の段は成功した演算子に多く配る手法です。SaDE は成功率に比例した確率で選び、"
                "AMALGAM-SO は生き残った点の数で、MOS は改善量で取り分を動かします。"
                "どれも 2009 年から 2018 年の手法で、後の競技会の手法の土台です。")
    rows = [("fixed", [("CoDE  2011", "icon_code.png", "3 operators, keep the best"),
                       ("PAP  2010", "icon_pap.png", "own population and budget"),
                       ("HSES  2018", "icon_hses.png", "stages in a fixed order")]),
            ("follow\nsuccess", [("SaDE  2009", "icon_sade.png", "pick by success rate"),
                                 ("AMALGAM-SO  2009", "icon_amalgam.png", "share by survivors"),
                                 ("MOS  2010", "icon_mos.png", "share by improvement")])]
    lab_w = I(1.2); gap = I(0.2)
    w = (CW - lab_w - 2 * gap) / 3; h = I(1.8)
    for r_, (lab, items) in enumerate(rows):
        y = BODY_T - I(0.05) + r_ * (h + I(0.25))
        text(s, MX, y, lab_w, h, lab, size=T_SEC, bold=True, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
        for k, (nm, icon, what) in enumerate(items):
            x = MX + lab_w + k * (w + gap)
            box(s, x, y, w, h, fill=TINT)
            ib_w, ib_h = I(0.9), I(0.75)
            pic = picture_fit(s, icon, x + I(0.2), y, ib_w, ib_h)
            pic.top = y + (h - pic.height) // 2
            name, year = nm.split("  ")
            text(s, x + I(0.2) + ib_w + I(0.2), y, w - ib_w - I(0.6), h, [[B(name, size=T_SEC)],
                 {"runs": [R(year, MUTED, size=T_SEC)], "gap": 0},
                 {"runs": [R(what, size=T_SEC)], "gap": 4}], anchor=MSO_ANCHOR.MIDDLE)


def s_imode():
    s = content("One IMODE generation turns improvement into new shares",
                "IMODE の規則を 1 世代分、数字で追います。"
                "今の取り分が 40、35、25% なら、100 個の新しい点をその割合で 3 つの演算子に作らせます。"
                "評価して、演算子ごとに平均の改善率を求めます。ここでは 0.5、1.2、0.3% でした。"
                "これを合計で割ると 25、60、15% になり、10 から 90% の範囲に収めたものが次の取り分です。"
                "良い点に向かう DE が改善したので、次の世代はその演算子に多く配られます。")
    picture_centered(s, "imode_step.png", SW // 2, BODY_T - I(0.05), h=I(3.8))


def s_ea4eig():
    sec("Do parts help?")
    s = content("EA4eig hands each generation to one of four algorithms",
                "CEC 2022 の優勝手法 EA4eig の仕組みです。"
                "4 つの手法がそれぞれ成功回数を持ち、その割合でルーレットを回します。"
                "当たった手法が共有の集団で 1 世代を進めます。"
                "新しい点が親に勝つたびにその手法の成功回数が 1 増えます。"
                "どれかの割合が 20 分の 1 を下回ったら、全員の回数を 2 に戻します。"
                "次のスライドで、この 4 つの部品が本当に必要だったかを見ます。")
    picture_centered(s, "ea4eig_wheel.png", (MX + I(6.3)) // 2, BODY_T - I(0.1), h=I(4.2))
    x = I(6.6)
    steps = [("1", "spin a wheel sized by successes", ""),
             ("2", "the winner runs one generation", ""),
             ("3", "each success adds 1 to its slice", ""),
             ("4", "below 1/20, all slices reset", "")]
    for k, (n, hd, d) in enumerate(steps):
        y = BODY_T + k * I(1.02)
        text(s, x, y, I(0.5), I(0.9), n, size=T_BIG, bold=True, color=MUTED)
        text(s, x + I(0.6), y + I(0.02), SW - MX - x - I(0.6), I(0.95),
             [[B(hd)]], anchor=MSO_ANCHOR.MIDDLE)
    source(s, "Bujok & Kolenovský, IEEE CEC 2022.")


# ── method slides (narrowed talk, 2026-11-17) ───────────────────────────────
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
    s = content("DE builds each new point from the population itself",
                "DE は集団から直接新しい点を作ります。"
                "今の点 x_i について、集団からランダムに 3 点を選びます。"
                "その 3 点から変異点 v を作り、v と x_i の座標を混ぜて試行点 u を作ります。"
                "u と x_i を比べて、良い方を i 番の席に戻します。"
                "これを全員について行い、次の世代に進みます。"
                "次の 3 枚で、変異、交叉、選択を一つずつ見ます。")
    picture_centered(s, "de_flow.png", SW // 2, BODY_T - I(0.05), w=CW)
    source(s, "Storn & Price, J. Glob. Optim. 11(4), 1997.")


def s_de_mut():
    s = content("Mutation adds a scaled difference of two points",
                "変異では、ランダムに選んだ 3 点のうち 2 点の差を F 倍して、残りの 1 点に足します。"
                "左の図で、黒い矢印が差、朱色の矢印がそれを F 倍して x_r1 に足したもので、その先が変異点 v です。"
                "大事なのは歩幅が集団の広がりで決まることです。"
                "右のように集団が集まると差も小さくなり、同じ規則のまま細かい探索に変わります。"
                "歩幅を別に調整しなくてよいのが DE の強みです。")
    picture_centered(s, "de_mutation.png", SW // 2, BODY_T - I(0.15), h=I(5.05))


def s_de_cx():
    s = content("Crossover takes each coordinate from v with probability CR",
                "交叉では、変異点 v と今の点 x_i の座標を混ぜて試行点 u を作ります。"
                "座標ごとに 0 から 1 の乱数 r_j を引き、CR より小さければ v から、そうでなければ x_i から取ります。"
                "この例では 1、3、5 番目の座標を v から取りました。"
                "どの座標も v から取らないことがないよう、ランダムに選んだ 1 座標は必ず v から取ります。"
                "2 次元で見ると、u は x_i と v が作る長方形の角になります。"
                "CR が小さいと座標を少しずつしか変えないので、座標軸に沿った探索になります。")
    picture_centered(s, "de_crossover.png", SW // 2, BODY_T - I(0.15), h=I(5.05))


def s_de_sel():
    s = content("Selection keeps u only if it is at least as good",
                "選択では、試行点 u と今の点 x_i の値を比べ、u が良いか同じなら置き換えます。"
                "左では u の値 6.4 が x_i の 8.4 より小さいので、u が i 番の席に入ります。"
                "右では u が 9.0 と悪いので捨て、x_i を残します。"
                "比べるのは同じ席の 1 対 1 だけなので、集団の中の良い点が失われることはありません。")
    picture_centered(s, "de_selection.png", SW // 2, BODY_T - I(0.15), h=I(5.05))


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
    s = content("SHADE draws F and CR for each point from a memory",
                "DE の性能は F と CR の値で大きく変わります。"
                "SHADE は値を固定せず、過去にうまくいった値を H 個の記憶として持ちます。"
                "点ごとに記憶の 1 つの席 r をランダムに選び、その値のまわりから F と CR を引きます。"
                "F はコーシー分布から引くので、ときどき大きな値が出ます。"
                "CR は正規分布から引きます。"
                "こうして点ごとに違う設定を試せます。")
    picture_centered(s, "shade_draw.png", SW // 2, BODY_T - I(0.15), h=I(5.05))
    source(s, "Tanabe & Fukunaga, IEEE CEC 2013.")


def s_cma_sample():
    s = content("CMA-ES samples new points from a normal distribution",
                "CMA-ES は正規分布を一つ持ちます。"
                "中心が m、全体の大きさが σ、形が共分散 C です。"
                "最初の C は単位行列なので分布は円です。"
                "この分布から λ 個の点を生成して評価します。")
    picture_centered(s, "cma_sample.png", SW // 2, BODY_T - I(0.15), h=I(5.05))


def s_cma_mean():
    s = content("The mean moves to a weighted average of the best points",
                "評価した λ 点のうち良い μ 点を選びます。"
                "良い順に大きな重み w_i をつけて平均を取り、それを新しい中心 m にします。"
                "右の棒が重みで、1 位の点が最も強く中心を引き寄せます。"
                "重みの合計は 1 です。")
    picture_centered(s, "cma_mean.png", SW // 2, BODY_T - I(0.15), h=I(5.05))


def s_cma_cov():
    s = content("C stretches toward the steps that worked",
                "良い点への中心からのステップ y_i を見ます。"
                "このステップの向きに分布が伸びるよう、共分散 C を更新します。"
                "c_μ は学習率で、古い C と新しい情報をどれだけ混ぜるかを決めます。"
                "繰り返すと分布の形が谷の形に合っていきます。"
                "図はわかりやすさのため学習率を大きくしています。")
    picture_centered(s, "cma_cov.png", SW // 2, BODY_T - I(0.15), h=I(5.05))


def s_cma_sigma():
    s = content("The step size grows when steps keep the same direction",
                "全体の大きさ σ は、中心が動いた道のりで調整します。"
                "左のように何世代も同じ向きに進んでいるなら、歩幅が小さすぎるので σ を大きくします。"
                "右のように行ったり来たりしているなら、歩幅が大きすぎるので σ を小さくします。"
                "道のりは進化経路 p_σ として累積し、ランダムに動いたときの長さと比べます。")
    picture_centered(s, "cma_sigma.png", SW // 2, BODY_T - I(0.15), h=I(5.05))
    source(s, "Hansen & Ostermeier, Evol. Comput. 9(2), 2001.  Hansen, arXiv 1604.00772, 2016.")

def s_de_run():
    s = content("Comparing the whole population, DE escapes the small dips",
                "4 枚目で近くを試す方法が閉じ込められた、小さな谷がたくさんある地形で DE を走らせました。"
                "点は他の点との差を使って動くので、離れた谷の情報も新しい点に入ります。"
                "最初は全体に散らばっていた集団が、くぼみに閉じ込められずに中央の★の谷へ集まっていきます。"
                "点が集まると差も小さくなり、自然に細かい探索に移ります。")
    picture_centered(s, "de_run.gif", SW // 2, BODY_T - I(0.05), h=I(4.9))
    source(s, "Our run of DE with 30 points, F = 0.5, CR = 0.9.")

def s_shade():
    s = content("Values that improved update the memory",
                "世代の終わりに記憶を更新します。"
                "改善した試行で使った F だけを集め、改善量の大きさで重みをつけて平均します。"
                "図の灰色は改善しなかった値、朱色は改善した値で、大きいほど改善量が大きい値です。"
                "F には二乗を使う Lehmer 平均を使うので、大きめの値に寄ります。"
                "CR は同じ重みの普通の平均です。"
                "新しい値は記憶の次の席に書き込みます。")
    picture_centered(s, "shade_memory.png", SW // 2, BODY_T - I(0.05), h=I(2.6))
    y = BODY_T + I(3.35)
    math(s, r"M_F \leftarrow \dfrac{\sum_k w_k F_k^2}{\sum_k w_k F_k}", SW // 2 - I(3.0), y,
         size=T_BODY + 4, anchor="center", cy=True)
    math(s, r"M_{CR} \leftarrow \sum_k w_k\, CR_k", SW // 2 + I(1.1), y, size=T_BODY + 4, anchor="center", cy=True)
    math(s, r"w_k \propto \Delta f_k", SW // 2 + I(4.3), y, size=T_BODY + 2, color=MUTED, anchor="center", cy=True)
    source(s, "Tanabe & Fukunaga, IEEE CEC 2013.")

def s_cma_flow():
    sec("CMA-ES")
    s = content("CMA-ES keeps one distribution and reshapes it",
                "CMA-ES は点の集まりではなく、正規分布を一つ持ちます。"
                "分布は中心 m、大きさ σ、形 C の三つで決まります。"
                "毎世代、この分布から λ 個の点を生成し、評価します。"
                "濃い点ほど値が良い点です。"
                "良い μ 個を選び、それに合わせて m、σ、C を更新して分布に戻します。"
                "右端のように、分布が谷の向きに伸びて★に近づきます。"
                "次の 4 枚で、生成、平均、形、大きさの更新を一つずつ見ます。")
    picture_centered(s, "cma_flow.png", SW // 2, BODY_T - I(0.1), h=I(4.55))
    source(s, "Hansen & Ostermeier, Evol. Comput. 9(2), 2001.  Hansen, arXiv 1604.00772, 2016.")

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
           (r"C \leftarrow (1 - c_\mu)\, C + c_\mu \sum_{i=1}^{\mu} w_i\, y_{i:\lambda} y_{i:\lambda}^{\top}", 2)]
    for e, k in eqs:
        math(s, e, pic.left + k * pw + pw // 2, y + I(0.35), size=T_SEC + 2, anchor="center", cy=True)


def s_spacma_flow():
    s = content("LSHADE-SPACMA runs two methods on one population",
                "LSHADE-SPACMA の流れです。"
                "集団は一つで、各点は確率 FCP で L-SHADE の方法、残りで CMA-ES の分布から新しい点を作ります。"
                "CMA-ES の分布は共有の集団の良い点から学びます。"
                "評価して良ければ置き換え、二つの方法それぞれの改善量の合計から FCP を更新します。"
                "集団は L-SHADE と同じく、予算に比例して小さくします。")
    y = BODY_T + I(0.6); h = I(1.0)
    node(s, MX, y + I(0.55), I(2.4), h, "shared\npopulation", size=T_SEC)
    node(s, I(4.0), y, I(2.6), h * 0.85, "L-SHADE trial", fill=TINT_DE, color=VERM, size=T_SEC)
    node(s, I(4.0), y + I(1.25), I(2.6), h * 0.85, "CMA-ES sample", fill=TINT_ES, color=BLUE, size=T_SEC)
    arrow(s, MX + I(2.45), y + I(1.05), I(3.95), y + I(0.42), color=INK)
    arrow(s, MX + I(2.45), y + I(1.05), I(3.95), y + I(1.67), color=INK)
    math(s, r"\mathrm{FCP}", I(3.3), y + I(0.05), size=T_SEC + 2, color=VERM, anchor="center")
    math(s, r"1 - \mathrm{FCP}", I(3.3), y + I(2.0), size=T_SEC + 2, color=BLUE, anchor="center")
    node(s, I(7.3), y + I(0.55), I(2.3), h, "evaluate,\nkeep better", size=T_SEC)
    arrow(s, I(6.65), y + I(0.42), I(7.25), y + I(0.95), color=INK)
    arrow(s, I(6.65), y + I(1.67), I(7.25), y + I(1.15), color=INK)
    node(s, I(10.2), y + I(0.55), SW - MX - I(10.2), h, "update FCP,\nshrink population", fill=WHITE, line=INK,
         size=T_SEC)
    arrow(s, I(9.65), y + I(1.05), I(10.15), y + I(1.05), color=INK)
    yb = y + I(2.75)
    for x1, x2 in [((I(10.2) + SW - MX) // 2, (I(10.2) + SW - MX) // 2)]:
        ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y + I(0.55) + h, x1, yb)
        ln.line.color.rgb = INK; ln.line.width = Pt(2.5)
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, (I(10.2) + SW - MX) // 2, yb, MX + I(1.2), yb)
    ln.line.color.rgb = INK; ln.line.width = Pt(2.5)
    arrow(s, MX + I(1.2), yb, MX + I(1.2), y + I(0.55) + h + I(0.05), color=INK, weight=2.5)
    label(s, I(6.5), yb + I(0.08), I(9), "CMA-ES learns from the best points of the shared population",
          size=T_SEC, color=MUTED)
    source(s, "Mohamed, Hadi, Fattouh & Jambi, IEEE CEC 2017.")


def s_spacma_eq():
    s = content("FCP moves toward the method that improved more",
                "FCP の更新式です。"
                "1 世代のあいだに L-SHADE の点がもたらした改善量の合計を Δ1、CMA-ES の点の合計を Δ2 とします。"
                "その比に向けて、FCP を 2 割ずつ動かします。"
                "どちらかに偏りすぎないよう、0.2 から 0.8 の範囲に収めます。"
                "例えば Δ1 が 3、Δ2 が 1 なら、比は 0.75 で、FCP が 0.5 なら次は 0.55 になります。")
    y = BODY_T + I(0.35)
    math(s, r"\mathrm{FCP} \leftarrow 0.8\ \mathrm{FCP} + 0.2\ \frac{\Delta_1}{\Delta_1 + \Delta_2}",
         SW // 2, y + I(0.55), size=T_HEAD + 4, anchor="center", cy=True)
    math(s, r"\mathrm{then\ keep\ FCP\ in}\ [0.2,\ 0.8]", SW // 2, y + I(1.45), size=T_SEC + 2,
         color=MUTED, anchor="center", cy=True)
    yb = y + I(2.1); hb = I(0.55); unit = I(0.75)
    for k, (lab, val, fill, who) in enumerate([(r"\Delta_1 = 3", 3, VERM, "L-SHADE trials"),
                                              (r"\Delta_2 = 1", 1, BLUE, "CMA-ES samples")]):
        yy = yb + k * I(0.8)
        math(s, lab, I(5.0), yy + hb // 2, size=T_BODY + 2, anchor="right", cy=True)
        box(s, I(5.2), yy, unit * val, hb, fill=fill)
        text(s, I(5.3) + unit * val, yy, I(2.4), hb, who, size=T_SEC, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    math(s, r"\mathrm{FCP}:\ 0.5 \ \rightarrow\ 0.8 \times 0.5 + 0.2 \times \dfrac{3}{3+1} = 0.55",
         SW // 2, yb + I(2.05), size=T_BODY, anchor="center", cy=True)
    source(s, "Mohamed et al., IEEE CEC 2017.  The rule is read from the authors' code.")


def s_spacma_run():
    s = content("The split follows the problem as the run goes on",
                "LSHADE-SPACMA の仕組みを再実装して 10 変数で走らせ、FCP の推移を見ました。"
                "CMA-ES の部分は共有の集団の良い点から平均と共分散を学びます。ステップ幅だけ簡単な規則にしています。"
                "細長く傾いた谷では、序盤に CMA-ES の取り分が増え、谷の形を学んだあとは L-SHADE に移ります。"
                "小さな谷がたくさんある地形では、ほぼずっと L-SHADE が上限近くを占めます。"
                "FCP は改善量の合計で決まるので、大きく進める段階の方法に多く配られます。"
                "原著の実装とは細部が違うので、傾向として見てください。")
    picture_centered(s, "spacma_fcp.png", SW // 2, BODY_T - I(0.05), h=I(4.5))
    source(s, "Our re-implementation with a simplified step-size rule, 10 variables, mean of 5 runs.")


# ══════════════════════════════════════════════════════════════════════════
title_slide()
s_examples(); s_problem(); s_hard(); s_ea(); s_purpose(); s_agenda()
s_de_flow(); s_de_mut(); s_de_cx(); s_de_sel(); s_de_run(); s_shade_draw(); s_shade(); s_lpsr_gif()
s_cma_flow(); s_cma_sample(); s_cma_mean(); s_cma_cov(); s_cma_sigma(); s_cma_gif()
s_dependence(); s_loop(); s_early(); s_aos(); s_aos_eq(); s_rules()
s_spacma_flow(); s_spacma_eq(); s_spacma_run()
s_ea4eig(); s_biedrzycki()
s_summary(); s_open(); s_refs()

# Vertical centring: center.py measures each rendered slide and stores how far its body must move.
OFFSETS = HERE / "center_offsets.json"
if not NOCENTER and OFFSETS.exists():
    import json
    for k, dy in json.loads(OFFSETS.read_text()).items():
        for sh in prs.slides[int(k)].shapes:
            if sh.name not in ("chrome", "source"):
                sh.top = sh.top + int(I(dy))

out = (HERE / "render" / "20261204_static.pptx") if STATIC else (HERE.parent / "20261204.pptx")
out.parent.mkdir(exist_ok=True)
prs.save(str(out))
print("saved", out, "with", len(prs.slides), "slides")
