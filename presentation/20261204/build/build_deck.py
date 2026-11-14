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
TAKE_T = I(5.75)         # the slide's closing claim
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

# ── geometry / type scale ──────────────────────────────────────────────────
SW, SH = I(13.333), I(7.5)
MX = I(0.65)
CW = SW - 2 * MX
HEAD_T = I(0.78)
BODY_T = I(1.7)
NAV_T = I(0.2)           # section header (table of contents) on every slide
NAV = ["Background", "Combine in one run", "Do parts help?", "Select by features",
       "Learned & generated", "Summary"]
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


def card(s, x, top, w, h, icon, paras, icon_w=I(2.3)):
    """Tinted card with a pictogram centred at the top and text below it."""
    box(s, x, top, w, h, fill=TINT)
    pic = picture_centered(s, icon, x + w // 2, top + I(0.25), w=icon_w)
    ty = pic.top + pic.height + I(0.2)
    text(s, x + I(0.3), ty, w - I(0.6), top + h - ty - I(0.2), paras)


# ── chrome ─────────────────────────────────────────────────────────────────
def nav(s, current):
    """Table of contents across the top; the current section is bold and marked below."""
    widths = [I(1.75), I(2.5), I(1.95), I(2.2), I(2.35)]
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
    return NAV.index(SECTION) if SECTION in NAV else len(NAV) - 1


def content(headline, note):
    s = slide()
    nav(s, section_index())
    text(s, MX, HEAD_T, CW, I(0.9), headline, size=T_HEAD, bold=True, spacing=1.0)
    text(s, SW - MX - I(1.5), FOOT_T, I(1.5), I(0.3), str(_PAGE), size=T_SMALL, color=FOOT,
         align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = note
    return s


def takeaway(s, runs):
    text(s, MX, TAKE_T, CW, I(0.6), [runs if isinstance(runs, list) else [B(runs)]])


def source(s, runs):
    text(s, MX, SRC_T, CW, I(0.35), [runs if isinstance(runs, list) else [R(runs, MUTED)]],
         size=T_SMALL, color=MUTED)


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
    sec("Background")
    s = content("We only see f(x), and each evaluation is expensive",
                "式も勾配も使えず、点を渡すと値だけが返る関数を最小化します。"
                "左が実際の関数ですが手法からは見えません。"
                "見えるのは右の 13 個の値だけです。"
                "1 回の評価にはシミュレーションや学習 1 回分の時間がかかります。"
                "そのため決められた回数でどこまで良い解に届くかで手法を比べます。"
                "予算はあと 7 回です。"
                "これを誰に配るかが今日の問いです。")
    picture_centered(s, "blackbox.png", SW // 2, BODY_T - I(0.2), h=I(3.75))
    picture_centered(s, "budget.png", SW // 2, I(5.45), h=I(1.0))
    source(s, "One evaluation can mean a simulation or a training run that takes seconds to hours.")


def s_dependence():
    s = content("Neither algorithm wins on every function",
                "BBOB の 24 関数で IPOP-CMA-ES と L-SHADE の公開データを比べました。"
                "上向きの棒は IPOP が速い関数で、下向きは L-SHADE が速い関数です。"
                "細長い谷では CMA-ES が勝ち、変数が独立な多峰関数では DE が勝ちます。"
                "どちらか一つでは足りないというのが出発点です。")
    picture_centered(s, "problem_dependence.png", SW // 2, BODY_T, w=CW)
    source(s, "COCO data on BBOB in 10 variables, L-SHADE with restarts.  Bars show the speed-up to reach 1e-8.  "
              "▲▼ only one solved it.")


def s_question():
    s = content("So who gets the next evaluation, and based on what?",
                "そこで複数の手法を組み合わせたり選んだりします。"
                "今日はいつ決めるかと何を手がかりにするかでこれを整理します。"
                "表の上から順に話し、途中で組み合わせた部品が本当に効いているかの検証を挟みます。")
    rows = [("fixed split", "before the run", "nothing"),
            ("adapt during the run", "every generation", "recent success"),
            ("select by features", "before or during the run", "features of the problem"),
            ("learned rule", "every generation", "trained on other problems"),
            ("LLM-written algorithm", "when designing", "benchmark score")]
    x0, top = MX, BODY_T + I(0.1)
    cw = [I(3.6), I(3.9), CW - I(7.5)]
    for k, cells in enumerate([("approach", "decided when", "based on")] + rows):
        h = I(0.62)
        y = top + k * h
        if k % 2 == 1:
            box(s, x0, y, CW, h, fill=TINT)
        x = x0
        for ci, (val, w) in enumerate(zip(cells, cw)):
            hdr = k == 0
            text(s, x + I(0.3), y, w - I(0.3), h, val, size=T_SEC if hdr else T_BODY,
                 bold=hdr or ci == 0, color=MUTED if hdr else INK, anchor=MSO_ANCHOR.MIDDLE)
            x += w
    takeaway(s, "Along the way we check whether the combined parts help")


# ── Components ─────────────────────────────────────────────────────────────
def s_two():
    s = content("ES samples from a distribution, DE adds a difference",
                "組合せの部品として最もよく使われるのが CMA-ES と DE です。"
                "ES は分布から点を生成します。"
                "DE は集団の 2 点の差を別の点に足します。")
    picture_centered(s, "es_vs_de.png", SW // 2, BODY_T, h=I(4.6))
    source(s, "ES is an evolution strategy and DE is differential evolution.  ★ marks the optimum.")


def s_cma_gif():
    s = content("CMA-ES stretches its distribution along the valley",
                "CMA-ES は良かったステップの方向に分布を伸ばして谷の形を学びます。"
                "左は形を学ばない ES で右が CMA-ES です。"
                "変数どうしが絡んだ細長い谷に強いのが特徴です。")
    picture_centered(s, "cma_vs_iso.gif", SW // 2, BODY_T, h=I(4.6))
    source(s, "Real pycma runs from the same start with 10 points per generation, on a valley 300 times steeper across than along")


def s_lpsr_gif():
    s = content("SHADE-type DE tunes itself and shrinks the population",
                "DE 側の代表は SHADE 系です。"
                "DE には差の倍率 F と交叉率 CR という設定があります。"
                "CR は新しい点から受け継ぐ座標の割合です。"
                "SHADE は改善につながった F と CR を記録して次に使います。"
                "L-SHADE は評価回数に比例して集団を小さくします。"
                "最初は広く探し、終わりは少ない個体で一つの谷を詰めます。"
                "CEC は IEEE が毎年開く最適化手法の競技会です。"
                "L-SHADE は 2014 年に優勝し、その後の DE 系の優勝手法の多くがこれを土台にしています。")
    picture(s, "lpsr.gif", MX + I(0.3), BODY_T - I(0.15), h=I(4.85))
    x = I(6.3)
    text(s, x, BODY_T + I(0.3), SW - MX - x, I(4.2), [
        [B("Learns its settings", VERM)],
        {"runs": [R("reuses the step scale F and crossover rate CR that led to improvement", size=T_SEC)], "gap": 2},
        [B("Shrinks the population", VERM)],
        {"runs": [R("from 18 × D points down to 4, so it searches wide first and then focuses", size=T_SEC)], "gap": 2},
        [B("L-SHADE won CEC 2014")],
        {"runs": [R("and most later DE winners build on it", size=T_SEC)], "gap": 2},
    ], gap=22)
    source(s, "CR is the share of coordinates taken from the new point.  D is the number of variables.  "
              "CEC is a yearly IEEE contest.")


def s_rotation():
    s = content("DE depends on the axes and CMA-ES does not",
                "同じ細長い谷を座標軸に沿った版と傾けた版で比べました。"
                "CMA-ES は 2 本の線が重なり、傾きの影響を受けません。"
                "交叉率の小さい DE は軸に沿った版なら解けますが、傾けるとほとんど進みません。"
                "得意な問題がほぼ逆なので組み合わせたくなります。")
    picture(s, "rotation.png", MX, BODY_T, h=I(4.6))
    x = I(9.3)
    picture(s, "valleys.png", x, BODY_T - I(0.05), w=SW - MX - x)
    text(s, x, BODY_T + I(1.95), SW - MX - x, I(3.0), [
        [B("CMA-ES", BLUE)], {"runs": [R("same speed either way", size=T_SEC)], "gap": 2},
        [B("DE", VERM)], {"runs": [R("changes a few coordinates at a time, so it stalls once the valley is tilted",
                                     size=T_SEC)], "gap": 2},
    ], gap=20)
    source(s, "Our runs on one valley in 10 variables, median of 5.  Dashed lines are the rotated version.  DE uses CR = 0.1.")


# ── Online allocation ──────────────────────────────────────────────────────
def s_loop():
    s = content("To adapt during the run, methods share one loop",
                "実行中に配分を変える手法はすべてこのループで書けます。"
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
    node(s, I(10.45), cy - I(0.6), I(2.2), I(1.2), [[B("credit")], {"runs": [R("how well each did", MUTED, size=14)], "gap": 2}], fill=WHITE, line=INK)
    arrow(s, I(10.0), cy, I(10.4), cy, color=INK)
    # feedback
    yb = I(5.75)
    arrow(s, I(11.55), cy + I(0.6), I(11.55), yb - I(0.05), color=INK)
    node(s, I(4.9), yb - I(0.15), I(3.2), I(0.95), [[B("shares")], {"runs": [R("who makes the next points", MUTED, size=14)], "gap": 2}], fill=WHITE, line=INK)
    arrow(s, I(11.55), yb + I(0.33), I(8.15), yb + I(0.33), color=INK)
    arrow(s, I(4.85), yb + I(0.33), MX + I(1.2), yb + I(0.33), color=INK)
    arrow(s, MX + I(1.2), yb + I(0.33), MX + I(1.2), cy + I(0.75), color=INK)
    text(s, I(8.1), yb + I(0.35), I(3.3), I(0.4), "selection rule", size=T_SEC, color=MUTED,
         align=PP_ALIGN.CENTER)


def s_fixed():
    sec("Combine in one run")
    s = content("The simplest methods fix the split before the run",
                "最も単純なのは配分を固定する方法です。"
                "CoDE は 3 つの演算子で 1 点ずつ作って最良を残します。"
                "PAP は手法ごとに集団と予算を先に決め、良い点をやり取りします。"
                "HSES は変数ごとの探索と CMA-ES を決まった順に行い、CEC 2018 で優勝しました。"
                "どれも実行中には何も学びません。")
    w = (CW - 2 * I(0.4)) / 3; top = BODY_T - I(0.05); h = I(3.95)
    cards = [("CoDE", "2011", "icon_code.png", "3 DE operators each make a point and the best is kept",
              "3 evaluations per new point"),
             ("PAP", "2010", "icon_pap.png", "each algorithm has its own population and budget",
              "good points are copied between them"),
             ("HSES", "CEC 2018, 1st", "icon_hses.png", "one variable at a time → CMA-ES → one at a time",
              "the order of stages is fixed")]
    for k, (nm, tag, icon, what, note) in enumerate(cards):
        card(s, MX + k * (w + I(0.4)), top, w, h, icon, [
            [B(nm), R("   " + tag, MUTED, size=T_SEC)],
            {"runs": [R(what, size=T_SEC)], "gap": 8},
            {"runs": [R(note, MUTED, size=T_SEC)], "gap": 8}])
    takeaway(s, "Nothing is learned during the run, so the split is the designer's guess")


def s_success():
    s = content("Adaptive methods give more to whoever succeeded",
                "最初の系統は成功した演算子に多く配るものです。"
                "SaDE は直近の成功率に比例した確率で演算子を選びます。"
                "AMALGAM-SO は生き残った点の数で、MOS は区間ごとの改善量で取り分を動かします。")
    w = (CW - 2 * I(0.4)) / 3; top = BODY_T - I(0.05); h = I(3.95)
    cards = [("SaDE", "2009", "icon_sade.png", "picks one of 4 DE operators at random",
              "weights follow each one's recent success rate"),
             ("AMALGAM-SO", "2009", "icon_amalgam.png", "several algorithms in one population",
              "share follows how many of its new points survive"),
             ("MOS", "2010", "icon_mos.png", "DE and CMA-ES take turns",
              "share moves toward the one that improved more")]
    for k, (nm, yr, icon, what, rule) in enumerate(cards):
        card(s, MX + k * (w + I(0.4)), top, w, h, icon, [
            [B(nm), R("   " + yr, MUTED, size=T_SEC)],
            {"runs": [R(what, size=T_SEC)], "gap": 8},
            {"runs": [R(rule, MUTED, size=T_SEC)], "gap": 8}])
    takeaway(s, "What differs is the rule that turns success into shares")


def s_aos():
    s = content("Same credit, three rules, different shares",
                "この問題は適応的演算子選択として研究されてきました。"
                "同じ信用を 3 つの規則に通すと取り分がこれだけ変わります。"
                "確率一致は信用にほぼ比例させるので取り分が分散します。"
                "adaptive pursuit は最良の演算子に大半を集め、残りには下限だけを配ります。"
                "UCB はあまり使っていない演算子にボーナスを足すので、ときどき C も試します。")
    picture_centered(s, "aos_rules.png", SW // 2, BODY_T - I(0.05), h=I(4.75))
    source(s, "The numbers are only an example.  Pursuit is from Thierens 2005 and bandits from Da Costa et al. 2008 and Fialho et al. 2010.")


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
            ("EA4eig", "CEC 2022, 1st*", "4 algorithms", "one algorithm per generation by successes")]
    cw = [I(2.75), I(1.7), I(2.7), CW - I(7.15)]
    top = BODY_T + I(0.05)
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
    text(s, I(8.75), I(5.25), SW - MX - I(8.75), I(1.1), [
        [R("q", MUTED), SUB("k", MUTED), R(" = mean improvement made by operator k", MUTED)],
        {"runs": [R("every share stays within 10–90%", MUTED)], "gap": 2}], size=T_SEC,
        anchor=MSO_ANCHOR.MIDDLE)
    source(s, "* 2nd after a bug fix, Biedrzycki 2026.  The rules are read from the authors' competition code.")


def s_shares():
    s = content("Shares shift with the problem but stay noisy",
                "IMODE の規則で 3 つの演算子に配分させました。"
                "左の細長く傾いた谷では、良い点に向かう DE が約 6 割を安定して占めます。"
                "右の Rastrigin では取り分が揺れ続けます。"
                "配分は問題に応じて変わりますが、信用は短期的で雑音を含みます。")
    picture_centered(s, "alloc_shares.png", SW // 2, BODY_T, h=I(4.55))
    source(s, "Our runs of IMODE's rule with three operators in 10 variables, averaged over 5 runs")


# ── Do parts help? ─────────────────────────────────────────────────────────
def s_biedrzycki():
    sec("Do parts help?")
    s = content("Two of EA4eig's four parts beat all four",
                "CEC 2022 の優勝手法 EA4eig を詳しく調べた研究です。"
                "4 つの部品すべてを使うより、IDEbd と jSO の 2 つだけの方がずっと良い成績でした。"
                "範囲外の点を評価する不具合を直すと EA4eig は 2 位に下がります。"
                "他の部品に隠れていた IDEbd の不具合を直すと、IDEbd 単独が最も強くなりました。"
                "最も効くパラメータ 2 つはコードに直接書かれていて調整されていませんでした。")
    picture(s, "biedrzycki.png", MX, BODY_T + I(0.2), w=I(7.6))
    x = I(8.9)
    text(s, x, BODY_T + I(0.1), SW - MX - x, I(4.0), [
        [B("Fix one bug")], {"runs": [R("jSO evaluated points outside the bounds, and once fixed EA4eig drops to 2nd", size=T_SEC)], "gap": 2},
        [B("Fix a bug the others hid")], {"runs": [R("IDEbd alone becomes the best", size=T_SEC)], "gap": 2},
        [B("Key settings never tuned")], {"runs": [R("the two most influential were hard-coded", size=T_SEC)], "gap": 2},
    ], gap=20)
    takeaway(s, "More parts did not help here, so test each part by removing it")
    source(s, "Biedrzycki, Evol. Comput. 34(2), 2026.  CEC 2022 score in 10 and 20 variables, higher is better.")


def s_winners():
    s = content("Combined methods and single DEs take turns winning",
                "競技会の優勝手法を並べると、組合せの手法と単一の DE が交互に勝っています。"
                "2024 年の優勝手法 L-SRTDE も単一戦略の DE です。"
                "組み合わせれば勝てるわけではありません。")
    items = [("2014", "L-SHADE", False), ("2017", "EBOwithCMAR", True), ("2018", "HSES", True),
             ("2020", "IMODE", True), ("2021", "NL-SHADE-RSP", False), ("2022", "EA4eig*", True),
             ("2024", "L-SRTDE", False)]
    lab_w = I(1.9)
    n = len(items); w = (CW - lab_w - (n - 1) * I(0.12)) / n
    rows_y = {True: BODY_T + I(0.5), False: BODY_T + I(2.4)}
    text(s, MX, rows_y[True], lab_w, I(1.2), "combine\nmethods", size=T_BODY, bold=True, color=HYB,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, MX, rows_y[False], lab_w, I(1.2), "single DE", size=T_BODY, bold=True, color=VERM,
         anchor=MSO_ANCHOR.MIDDLE)
    for k, (yr, nm, combo) in enumerate(items):
        x = MX + lab_w + k * (w + I(0.12))
        label(s, x + w // 2, BODY_T, w, yr, size=T_SEC, color=MUTED, bold=True)
        node(s, x, rows_y[combo], w, I(1.2), nm.replace("NL-SHADE-RSP", "NL-\nSHADE-\nRSP").replace("EBOwithCMAR", "EBO-\nwith-\nCMAR"),
             fill=TINT if combo else TINT_DE, color=INK if combo else VERM, size=16)
    takeaway(s, [B("The 2024 winner L-SRTDE is a single-strategy DE")])
    source(s, "* 2nd after a bug fix.  2015 is left out because it allowed tuning per problem.")


# ── Select by features ─────────────────────────────────────────────────────
def s_ela():
    sec("Select by features")
    s = content("Landscape analysis turns a few samples into features",
                "ここからは成功の履歴ではなく問題の特徴で選ぶ方法です。"
                "ELA は 50D 点ほどのランダムな点から特徴量を計算します。"
                "使うのは値の分布と 2 次モデルへの当てはまり、凸性、短い局所探索の結果です。"
                "これで多峰性や変数の独立性を推定します。")
    cy = BODY_T + I(1.45)
    picture(s, "ela_samples.png", MX, BODY_T + I(0.1), w=I(2.6))
    label(s, MX + I(1.3), BODY_T + I(2.8), I(3.4), "about 50 × D random points", size=T_SEC, color=MUTED)
    arrow(s, MX + I(2.7), cy, I(3.75), cy)
    groups = ["spread of the f values", "fit of a quadratic model", "convexity checks",
              "short local searches"]
    for k, g in enumerate(groups):
        node(s, I(3.85), BODY_T + I(0.2) + k * I(0.68), I(3.4), I(0.56), g, fill=TINT, size=T_SEC, bold=False)
    arrow(s, I(7.35), cy, I(8.25), cy)
    for k, (icon, q) in enumerate([("ela_multi.png", "many local optima?"), ("ela_bowl.png", "one big bowl?"),
                                   ("ela_sep.png", "variables independent?")]):
        y = BODY_T + I(0.1) + k * I(0.98)
        picture(s, icon, I(8.4), y, w=I(0.85))
        text(s, I(9.45), y, SW - MX - I(9.45), I(0.85), q, anchor=MSO_ANCHOR.MIDDLE)
    takeaway(s, "A model trained on known problems then maps the features to an algorithm")
    source(s, "Exploratory landscape analysis, Mersmann et al. 2011.  flacco and pflacco offer over 300 features.  "
              "D is the number of variables.")


def s_select_before():
    s = content("Choosing before the run needs about half the evaluations",
                "ELA 特徴量と分類器で 12 手法から 1 つを実行前に選ぶと、単一で最良の手法のほぼ半分の評価回数で済みました。"
                "最近は部品を組み替えたモジュール型の CMA-ES や DE から選ぶ研究や、特徴量そのものを深層学習で作る Deep-ELA もあります。")
    text(s, MX, BODY_T, CW, I(0.5), "evaluations needed relative to the best choice for each problem, lower is better",
         size=T_SEC, color=MUTED)
    picture(s, "selection.png", MX, BODY_T + I(0.55), h=I(2.8))
    text(s, MX, I(5.2), CW, I(1.0), [
        [R("Newer work picks among modular CMA-ES and DE variants or learns the features with Deep-ELA",
           size=T_SEC)]])
    source(s, "Kerschke & Trautmann, Evol. Comput. 27(1), 2019.  BBOB in 2 to 10 variables with 12 algorithms.")


def s_switch():
    s = content("Switching once during the run can pay off",
                "実行の途中で手法を切り替える方法です。"
                "BBOB の過去の記録から計算すると、良い時点で 1 回切り替えるだけで中央値 1.49 倍速くなりえます。"
                "ただし切り替えのコストを無視した上限です。"
                "Kostovska らはこれを実際に動く手法にしました。"
                "まず CMA-ES を短く走らせ、評価済みの点から特徴を計算します。"
                "各手法の成績を予測し、CMA-ES の状態を引き継いで最良の手法に切り替えます。"
                "追加の評価は要りません。")
    text(s, MX, BODY_T + I(0.05), I(3.8), I(1.3), [[B("1.49×", BLUE, size=60)]])
    text(s, MX, BODY_T + I(1.3), I(3.8), I(1.2), "median speed-up computed from past runs, without the cost of switching",
         size=T_SEC, color=MUTED)
    text(s, I(4.9), BODY_T + I(0.35), I(7.8), I(1.2), [[B("Kostovska et al. made it work in 2022")],
        {"runs": [R("It reuses the points CMA-ES already evaluated and needs no extra evaluations", size=T_SEC)], "gap": 4}])
    y = BODY_T + I(2.9)
    steps = [("run CMA-ES\nbriefly", TINT_ES, BLUE), ("features from\nits samples", TINT, INK),
             ("predict how each\nalgorithm would do", TINT, INK), ("switch and keep\nCMA-ES's state", TINT_DE, VERM)]
    w = I(2.6)
    for k, (t_, fill, col) in enumerate(steps):
        x = MX + k * (w + I(0.55))
        node(s, x, y, w, I(1.2), t_, fill=fill, color=col, size=T_SEC)
        if k < 3:
            arrow(s, x + w + I(0.05), y + I(0.6), x + w + I(0.5), y + I(0.6), color=INK)
    source(s, "Vermetten et al., GECCO 2020, with 182 algorithms on BBOB.  Kostovska et al., PPSN 2022.")


# ── Learned & generated ───────────────────────────────────────────────────
def s_metabbo():
    sec("Learned & generated")
    s = content("Learning the rule itself from many problems",
                "配分や設定の規則を多くの問題で学習させる研究で、メタブラックボックス最適化と呼ばれます。"
                "下で DE などが問題を解き、上の規則が状態を見て演算子や設定を決めます。"
                "成績を報酬にして強化学習で鍛えます。"
                "DE-DDQN は演算子の選択を、LDE は F と CR を、GLEET は広く探すか詰めるかの配分を学びます。"
                "ただし MetaBox の比較では、標準的なテスト関数では CMA-ES など人手の手法がまだ強いです。")
    node(s, MX, BODY_T + I(0.2), I(3.3), I(1.1), "learned rule", fill=INK, color=WHITE)
    node(s, MX, BODY_T + I(2.6), I(3.3), I(1.1), "optimizer\nsuch as DE", fill=TINT_DE, color=VERM)
    arrow(s, MX + I(1.1), BODY_T + I(1.32), MX + I(1.1), BODY_T + I(2.55), color=INK)
    arrow(s, MX + I(2.2), BODY_T + I(2.55), MX + I(2.2), BODY_T + I(1.32), color=INK)
    text(s, MX - I(0.05), BODY_T + I(1.7), I(1.1), I(0.5), "action", size=T_SMALL, color=MUTED,
         align=PP_ALIGN.RIGHT)
    text(s, MX + I(2.35), BODY_T + I(1.55), I(1.6), I(0.8), "state and\nreward", size=T_SMALL, color=MUTED)
    x = I(5.0)
    for k, (nm, what) in enumerate([("DE-DDQN  2019", "picks a DE operator for each point"),
                                    ("LDE  2021", "sets F and CR for each point"),
                                    ("GLEET  2024", "balances wide search and focusing for each point")]):
        y = BODY_T + I(0.1) + k * I(1.1)
        text(s, x, y, SW - MX - x, I(1.0), [[B(nm)], {"runs": [R(what, MUTED, size=T_SEC)], "gap": 2}])
    text(s, x, BODY_T + I(3.3), SW - MX - x, I(0.5), [[R("all three are trained by reinforcement learning",
                                                          MUTED, size=T_SEC)]])
    takeaway(s, "On standard test functions hand-designed methods such as CMA-ES still win")
    source(s, "This line of work is called meta-black-box optimization.  Ma et al., IEEE TEVC 30(2), 2026.  MetaBox, NeurIPS 2023.")


def s_llm_loop():
    s = content("LLMs now write the optimizer's code",
                "さらに LLM に手法のコードそのものを書かせる研究が増えています。"
                "LLM がコードを書き、ベンチマークで採点し、成績とエラーをプロンプトに戻して改良させます。"
                "EoH と ReEvo は主に組合せ最適化で、LLaMEA は BBOB の連続最適化で手法を生成しました。")
    cx = I(4.0)
    node(s, MX, BODY_T + I(0.4), I(2.6), I(1.1), "LLM", fill=INK, color=WHITE, size=T_HEAD)
    node(s, I(4.3), BODY_T + I(0.4), I(3.0), I(1.1), "optimizer\ncode", fill=TINT, size=T_BODY)
    node(s, I(4.3), BODY_T + I(2.8), I(3.0), I(1.1), "score on\nbenchmarks", fill=TINT, size=T_BODY)
    arrow(s, MX + I(2.6), BODY_T + I(0.95), I(4.25), BODY_T + I(0.95), color=INK)
    arrow(s, I(5.8), BODY_T + I(1.52), I(5.8), BODY_T + I(2.75), color=INK)
    arrow(s, I(4.25), BODY_T + I(3.35), MX + I(1.3), BODY_T + I(3.35), color=INK)
    arrow(s, MX + I(1.3), BODY_T + I(3.35), MX + I(1.3), BODY_T + I(1.55), color=INK)
    text(s, MX + I(1.45), BODY_T + I(2.15), I(2.6), I(0.8), "score and errors\ngo into the prompt", size=T_SEC, color=MUTED)
    x = I(8.2)
    for k, (nm, what) in enumerate([("EoH  2024", "each candidate is an idea in words plus its code"),
                                    ("ReEvo  2024", "the LLM compares good and bad code and writes hints"),
                                    ("LLaMEA  2025", "writes continuous optimizers, scored on BBOB")]):
        y = BODY_T + I(0.2) + k * I(1.3)
        text(s, x, y, SW - MX - x, I(1.2), [[B(nm)], {"runs": [R(what, MUTED, size=T_SEC)], "gap": 2}])
    source(s, "Liu et al., ICML 2024.  Ye et al., NeurIPS 2024.  van Stein & Bäck, IEEE TEVC 29(2), 2025.")


def s_llamea():
    s = content("The LLM-written optimizer beats defaults, not tuned CMA-ES",
                "LLaMEA が生成した最良の手法は既定の CMA-ES や DE を上回りましたが、調整した CMA-ES には届きませんでした。"
                "中身は JADE に近い適応型 DE だと著者自身が述べています。"
                "Quantum Flux という名前も LLM が付けたものです。"
                "後続の研究は、生成コードが繰り返すうちに複雑になることと、公平に比べると単純な基準手法でも十分戦えることを指摘しています。")
    picture(s, "llamea.png", MX, BODY_T + I(0.1), w=I(7.9))
    x = I(8.9)
    text(s, x, BODY_T + I(0.1), SW - MX - x, I(4.2), [
        [B("A known DE inside")], {"runs": [R("It is close to JADE, and names like \"Quantum Flux\" were made up by the LLM", size=T_SEC)], "gap": 2},
        [B("Code keeps growing")], {"runs": [R("and the extra complexity can hurt", size=T_SEC)], "gap": 2},
        [B("Simple baselines hold up")], {"runs": [R("when compared on equal terms", size=T_SEC)], "gap": 2},
    ], gap=20)
    source(s, "BBOB in 5 variables.  The score is the area under the convergence curve, and the axis starts at 0.55.")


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


def s_open():
    s = content("Open problems",
                "残された課題は三つです。"
                "一つ目は部品の寄与です。"
                "部品が多いほど不具合や不要な部品が隠れるので、部品を外して比べることを標準にすべきです。"
                "二つ目は手がかりの質です。"
                "成功は短期的で、特徴量は評価を使います。"
                "三つ目は公平な比較です。"
                "調整の手間や順位の付け方で結論が変わります。"
                "学習や生成した手法では、訓練に使った問題と評価する問題を分ける必要もあります。")
    w = (CW - 2 * I(0.4)) / 3
    for k, (n, hd, d) in enumerate([
            ("1", "What each part adds", "bugs hide in big combinations,\nso compare with parts removed"),
            ("2", "Better signals", "success is short-term and\nfeatures cost samples"),
            ("3", "Fair comparison", "tune every method equally and\ntest on unseen problems")]):
        x = MX + k * (w + I(0.4))
        box(s, x, BODY_T + I(0.1), w, I(2.7), fill=TINT)
        text(s, x + I(0.3), BODY_T + I(0.3), w - I(0.6), I(2.4), [
            [B(n, MUTED, size=T_BIG)], {"runs": [B(hd)], "gap": 4},
            {"runs": [R(d.replace("\n", " "), size=T_SEC)], "gap": 8}])
    text(s, MX, I(4.95), CW, I(1.2),
         "For any combined method, ask what each part adds and what decides who gets the next evaluation",
         size=T_HEAD, bold=True, spacing=1.0)


def s_refs():
    s = content("Key references", "主な参考文献です。全体は配布資料に載せています。")
    left = [
        "Qin, Huang, Suganthan, IEEE TEVC 13(2), 2009 — SaDE",
        "Vrugt et al., IEEE TEVC 13(2), 2009 — AMALGAM-SO",
        "Thierens, GECCO 2005 — adaptive pursuit",
        "Fialho et al., Ann. Math. Artif. Intell. 60, 2010 — bandit AOS",
        "Mohamed et al., IEEE CEC 2017 — LSHADE-SPACMA",
        "Kumar et al., IEEE CEC 2017 — EBOwithCMAR",
        "Sallam et al., IEEE CEC 2020 — IMODE",
        "Bujok & Kolenovský, IEEE CEC 2022 — EA4eig",
        "Biedrzycki, Evol. Comput. 34(2), 2026 — EA4eig analysis",
    ]
    right = [
        "Mersmann et al., GECCO 2011 — ELA",
        "Kerschke & Trautmann, Evol. Comput. 27(1), 2019 — ELA selection",
        "Vermetten et al., GECCO 2020 — dynamic selection",
        "Kostovska et al., PPSN XVII, 2022 — per-run selection",
        "Ma et al., IEEE TEVC 30(2), 2026 — MetaBBO survey",
        "Ma et al., NeurIPS 2023 — MetaBox",
        "Liu et al., ICML 2024 — EoH",
        "Ye et al., NeurIPS 2024 — ReEvo",
        "van Stein & Bäck, IEEE TEVC 29(2), 2025 — LLaMEA",
        "Hansen et al., Optim. Methods Softw. 36(1), 2021 — COCO",
    ]
    def entry(line):                      # "citation — name" -> name in bold, then the citation
        cite, _, name = line.partition(" — ")
        return [B(name + "  "), R(cite)] if name else [R(cite)]
    w = (CW - I(0.35)) / 2
    text(s, MX, BODY_T, w, I(4.8), [entry(l) for l in left], size=T_SMALL, gap=8)
    text(s, MX + w + I(0.35), BODY_T, w, I(4.8), [entry(l) for l in right], size=T_SMALL, gap=8)
    source(s, "The handout has the full list.")


# ══════════════════════════════════════════════════════════════════════════
title_slide()
s_problem()
s_two(); s_cma_gif(); s_lpsr_gif(); s_rotation(); s_dependence(); s_question()
s_fixed(); s_loop(); s_success(); s_aos(); s_rules(); s_shares()
s_biedrzycki(); s_winners()
s_ela(); s_select_before(); s_switch()
s_metabbo(); s_llm_loop(); s_llamea()
s_compare(); s_open(); s_refs()

out = (HERE / "render" / "20261204_static.pptx") if STATIC else (HERE.parent / "20261204.pptx")
out.parent.mkdir(exist_ok=True)
prs.save(str(out))
print("saved", out, "with", len(prs.slides), "slides")
