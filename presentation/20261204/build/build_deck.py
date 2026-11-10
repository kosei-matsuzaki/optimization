"""Build the 2026-12-04 survey-seminar deck (輪講) with python-pptx.

Design rules (evidence-based; see DESIGN.md next to this file):
  * Assertion–evidence: every content slide has a full-sentence headline (<= 2 lines,
    left-aligned, same position) and visual evidence below it; text is short phrases only.
  * Type: Arial throughout; headline 30 pt bold; body >= 20 pt; secondary >= 18 pt;
    references 14 pt. No italics, no ALL CAPS; emphasis by bold.
  * One flat box type (light tint, no border, no shadow), used only to group meaning.
  * Colour-blind-safe Okabe–Ito colours with fixed meaning: ES = blue, DE = vermillion,
    hybrids = gray. No decorative rules, bars or punchline frames.
  * Sections are marked by repeating the roadmap slide with the current part highlighted.
Run figs.py first, then this script. Output: ../20261204.pptx
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figs"
OUTDIR = HERE.parent
FONT = "Arial"
I = Inches

# ── colours (Okabe–Ito for meaning; near-black / grays for text) ────────────
INK = RGBColor(0x1A, 0x1A, 0x1A)      # text
MUTED = RGBColor(0x59, 0x59, 0x59)    # secondary text  (7.0:1 on white)
FAINT = RGBColor(0x8C, 0x8C, 0x8C)    # de-emphasized roadmap items, footer
BLUE = RGBColor(0x00, 0x72, 0xB2)     # ES lineage      (5.1:1)
VERM = RGBColor(0xD5, 0x5E, 0x00)     # DE lineage      (3.9:1, used bold / >= 20 pt)
HYB = MUTED                           # hybrids
TINT = RGBColor(0xF2, 0xF2, 0xF2)     # neutral box
TINT_ES = RGBColor(0xE6, 0xF1, 0xF8)
TINT_DE = RGBColor(0xFB, 0xEE, 0xE5)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RULE = RGBColor(0xBF, 0xBF, 0xBF)

# ── geometry / type scale ──────────────────────────────────────────────────
SW, SH = I(13.333), I(7.5)
MX = I(0.65)                 # side margin
CW = SW - 2 * MX             # content width
HEAD_T, HEAD_H = I(0.42), I(1.05)
BODY_T = I(1.75)             # top of the evidence area on every content slide
FOOT_T = I(7.0)
H_SIZE, B_SIZE, S_SIZE, REF_SIZE = 30, 22, 18, 14
BOXR = 0.10                  # absolute corner radius (inches) for every box
GAP = I(0.35)                # gap between boxes

prs = Presentation()
prs.slide_width, prs.slide_height = SW, SH
BLANK = prs.slide_layouts[6]
_PAGE = 0
SECTION = ""


def slide():
    global _PAGE
    _PAGE += 1
    return prs.slides.add_slide(BLANK)


def _run(r, size, bold=False, color=INK):
    r.font.size = Pt(size); r.font.bold = bold; r.font.name = FONT
    r.font.color.rgb = color


def _frame(tb, anchor):
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    return tf


def text(s, l, t, w, h, content, size=B_SIZE, bold=False, color=INK,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, gap=10, spacing=1.1):
    """content: str | list of paragraphs; a paragraph is str or list of (text, opts) runs,
    opts = dict(size, bold, color)."""
    tb = s.shapes.add_textbox(l, t, w, h)
    tf = _frame(tb, anchor)
    paras = content if isinstance(content, list) else [content]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        if i:
            p.space_before = Pt(gap)
        runs = [(para, {})] if isinstance(para, str) else para
        for t_, o in runs:
            r = p.add_run(); r.text = t_
            _run(r, o.get("size", size), o.get("bold", bold), o.get("color", color))
    return tb


def B(t, color=INK, **kw):           # bold run
    return (t, dict(bold=True, color=color, **kw))


def R(t, color=INK, **kw):           # regular run
    return (t, dict(color=color, **kw))


def _noshadow(sp):
    """No shadow: empty effect list on the shape and effectRef 0 in its style
    (python-pptx autoshapes otherwise pick up the theme's shadow via effectRef idx=2)."""
    sp.shadow.inherit = False
    spPr = sp._element.spPr
    if spPr.find(qn("a:effectLst")) is None:
        spPr.append(spPr.makeelement(qn("a:effectLst"), {}))
    style = sp._element.find(qn("p:style"))
    if style is not None:
        ref = style.find(qn("a:effectRef"))
        if ref is not None:
            ref.set("idx", "0")


def box(s, l, t, w, h, fill=TINT):
    """The deck's only container: flat rounded rectangle, tint fill, no border, no shadow."""
    sp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, l, t, w, h)
    short = min(int(w), int(h))
    sp.adjustments[0] = min(0.5, int(I(BOXR)) / short)
    sp.fill.solid(); sp.fill.fore_color.rgb = fill
    sp.line.fill.background()
    _noshadow(sp)
    return sp


def arrow(s, x1, y1, x2, y2, color=MUTED, weight=2.0):
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
    ln.line.color.rgb = color; ln.line.width = Pt(weight)
    el = ln.line._get_or_add_ln()
    el.append(el.makeelement(qn("a:tailEnd"), {"type": "triangle"}))
    return ln


def picture(s, name, l, t, w=None, h=None):
    kw = {}
    if w is not None:
        kw["width"] = w
    if h is not None:
        kw["height"] = h
    return s.shapes.add_picture(str(FIG / name), l, t, **kw)


def eq(s, name, cx, top, h, max_w=None):
    pic = s.shapes.add_picture(str(FIG / f"{name}.png"), 0, top, height=h)
    if max_w is not None and pic.width > int(max_w):
        r = int(max_w) / pic.width
        nh = int(pic.height * r)
        pic.top = int(top) + (pic.height - nh) // 2
        pic.width, pic.height = int(max_w), nh
    pic.left = int(cx) - pic.width // 2
    return pic


def content(headline, note):
    """A content slide: sentence headline at a fixed position + small footer."""
    s = slide()
    text(s, MX, HEAD_T, CW, HEAD_H, headline, size=H_SIZE, bold=True, anchor=MSO_ANCHOR.TOP,
         spacing=1.0)
    text(s, MX, FOOT_T, I(8), I(0.3), SECTION, size=12, color=FAINT)
    text(s, SW - MX - I(1.5), FOOT_T, I(1.5), I(0.3), f"{_PAGE}", size=12, color=FAINT,
         align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = note
    return s


def source(s, t):
    """Data source / condition line: always directly under the evidence, left-aligned."""
    text(s, MX, I(6.45), CW, I(0.4), t, size=S_SIZE - 2, color=MUTED)


def panel(s, l, t, w, h, title, title_color, lines, fill=TINT, size=B_SIZE):
    """Tinted panel with a bold coloured title line and short phrases."""
    box(s, l, t, w, h, fill=fill)
    text(s, l + I(0.3), t + I(0.25), w - I(0.6), h - I(0.5),
         [[B(title, title_color)]] + lines, size=size, gap=12)


# ══════════════════════════════════════════════════════════════════════════
# Slides
# ══════════════════════════════════════════════════════════════════════════
ROAD = [("C1", "Ill-conditioning", "narrow, rotated valleys"),
        ("C2", "Parameter tuning", "who sets F, CR, σ?"),
        ("C3", "Multimodality", "how large a population?"),
        ("C4", "Problem dependence", "no single winner")]


def title_slide():
    s = slide()
    text(s, MX, I(1.9), I(11.5), I(0.5), "Survey seminar  ·  2026-12-04", size=20, color=MUTED)
    text(s, MX, I(2.45), I(11.8), I(1.8),
         "Evolutionary Algorithms for\nContinuous Black-Box Optimization",
         size=44, bold=True, spacing=1.0)
    text(s, MX, I(4.35), I(11.8), I(0.6),
         "How evolution strategies and differential evolution answered four difficulties",
         size=24, color=INK)
    text(s, MX, I(5.9), I(11), I(0.9),
         ["Kosei Matsuzaki  (M1)", "Iba Laboratory, The University of Tokyo"],
         size=20, color=MUTED, gap=4)
    s.notes_slide.notes_text_frame.text = (
        "連続ブラックボックス最適化の進化計算手法についてのサーベイです。手法を並べるのではなく、"
        "何が難しくて、それに 2 つの系統がどう答えてきたか、という流れで紹介します。")


def roadmap(current=None):
    """The four-difficulty map. current=None: overview; else highlight that part."""
    global SECTION
    if current is None:
        SECTION = "Introduction"
        head = "This talk follows four difficulties and how ES and DE answered each"
        note = ("今日は 4 つの困難で整理します。悪条件、パラメータ調整、多峰性、そして問題によって最良の手法が変わること。"
                "それぞれの答えが次の困難を浮かび上がらせる、という流れです。"
                "ただしこの順番は論理的な整理で、歴史の順番ではありません。")
    else:
        c, name, _ = ROAD[current]
        SECTION = f"{c}  {name}"
        head = ["Next: ", "Ill-conditioning — narrow, rotated valleys",
                "Parameter tuning — who sets F, CR and σ?",
                "Multimodality — how large should the population be?",
                "Problem dependence — no single winner"][current + 1]
        head = "Next: " + head if current is not None else head
        note = f"{c} に進みます。"
    s = content(head, note)
    w = (CW - 3 * GAP) / 4
    for k, (c, name, sub) in enumerate(ROAD):
        x = MX + k * (w + GAP)
        on = current is None or k == current
        box(s, x, BODY_T + I(0.4), w, I(3.0), fill=TINT if on else WHITE)
        col = INK if on else FAINT
        text(s, x + I(0.25), BODY_T + I(0.7), w - I(0.5), I(2.5),
             [[B(c, col, size=36)], [B(name, col, size=20)],
              [R(sub, MUTED if on else FAINT, size=S_SIZE)]], gap=10)
        if k < 3:
            arrow(s, x + w + I(0.05), BODY_T + I(1.9), x + w + GAP - I(0.05), BODY_T + I(1.9),
                  color=MUTED if on else RULE)
    if current is None:
        text(s, MX, I(5.65), CW, I(0.6),
             "The order C1 → C4 is a logical reconstruction, not a chronology",
             size=B_SIZE, bold=True)
    return s


SECTION = "Introduction"


def s_problem():
    s = content("Black-box optimization: minimize a function known only through its values",
                "対象は、式も勾配も使えず、点を渡すと値だけが返ってくる関数の最小化です。"
                "評価に時間がかかるので、決められた評価回数でどこまで良い解に届くかで手法を比べます。"
                "多目的、制約付き、すべての大域解を探す niching、評価が数十回しかできないベイズ最適化の領域は扱いません。")
    y = BODY_T + I(0.55)
    text(s, MX + I(0.3), y + I(0.25), I(1.2), I(0.8), "x", size=40, bold=True,
         align=PP_ALIGN.CENTER)
    arrow(s, MX + I(1.55), y + I(0.7), MX + I(2.65), y + I(0.7), weight=2.5)
    box(s, MX + I(2.75), y, I(2.6), I(1.4), fill=INK)
    text(s, MX + I(2.75), y, I(2.6), I(1.4), "f  ?", size=40, bold=True, color=WHITE,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    arrow(s, MX + I(5.45), y + I(0.7), MX + I(6.55), y + I(0.7), weight=2.5)
    text(s, MX + I(6.7), y + I(0.25), I(1.6), I(0.8), "f(x)", size=40, bold=True)
    text(s, MX, I(4.25), I(8.0), I(2.0), [
        [B("No formula, no gradient "), R("— only values at chosen points")],
        [B("Costly evaluations "), R("— seconds to hours each")],
        [B("Judged by a budget "), R("— how good within N evaluations")],
    ], gap=14)
    panel(s, I(9.0), BODY_T + I(0.55), SW - MX - I(9.0), I(2.4), "Scope", INK, [
        [R("one best solution", size=20)], [R("box constraints", size=20)],
        [R("budgets of 10²–10⁴ × D", size=20)]], size=20)


def s_two():
    s = content("ES samples from a learned distribution; DE combines population members",
                "ES は平均・ステップ幅・共分散という分布のパラメータを学習する手法、"
                "DE は集団の個体どうしの差から新しい点を作る手法です。差分ベクトルは集団の広がりに従うので、"
                "集団が縮むとステップも自然に縮みます。この違いから、同じ困難にも違う答えが出てきます。")
    w = (CW - GAP) / 2; h = I(4.3)
    for k, (title, col, fill, eqn, lines) in enumerate([
            ("Evolution strategies (ES)", BLUE, TINT_ES, "eq_es",
             ["learns mean m, step size σ, covariance C", "history: how to set σ and C automatically"]),
            ("Differential evolution (DE)", VERM, TINT_DE, "eq_de",
             ["step = difference of two members", "follows the spread of the population"])]):
        x = MX + k * (w + GAP)
        box(s, x, BODY_T, w, h, fill=fill)
        text(s, x + I(0.35), BODY_T + I(0.3), w - I(0.7), I(0.5), title, bold=True, color=col)
        eq(s, eqn, x + w // 2, BODY_T + I(1.15), I(0.75))
        text(s, x + I(0.35), BODY_T + I(2.35), w - I(0.7), I(1.8), lines, gap=12)


def s_timeline():
    s = content("In real history, ES began with self-adaptation, and ideas crossed lineages",
                "実際の歴史では、ES 系はまずステップ幅の自己適応から始まり、共分散の学習はその後です。"
                "DE 系はおおむね C1→C2→C3 の順に進みました。系統は独立ではなく、ES の自己適応の考え方が jDE に入り、"
                "CMA-ES は後に DE とのハイブリッドの部品になりました。")
    picture(s, "timeline.png", MX, BODY_T, w=CW)
    source(s, "Dashed arrows: ES self-adaptation → jDE;  CMA-ES → DE hybrids")


# ── C1 ────────────────────────────────────────────────────────────────────
def s_valley():
    s = content("Isotropic sampling crawls along a narrow, rotated valley",
                "細長く、しかも座標軸に対して斜めを向いた谷を考えます。等方的な正規分布で点を作ると、"
                "谷の狭い方向に合わせてステップを小さくせざるを得ず、長い方向にほとんど進めません。"
                "楕円体型の関数では、必要な評価回数は条件数にほぼ比例して増えます。")
    picture(s, "ill_conditioned.png", MX, BODY_T, w=I(7.5))
    text(s, I(8.85), BODY_T + I(0.6), SW - MX - I(8.85), I(4.0), [
        [B("Ill-conditioned: "), R("long, thin contours")],
        [B("Non-separable: "), R("axes rotated")],
        [B("Isotropic: "), R("σ fits the narrow side → slow")],
        [B("Goal: ", BLUE), R("learn C ∝ H⁻¹")],
    ], gap=18)
    source(s, "Rotated quadratic, condition number 30;  ★ optimum")


def s_cmaes():
    s = content("CMA-ES learns the valley's shape from its successful steps",
                "CMA-ES の中心は共分散行列 C の更新です。rank-μ の項は、その世代で良かった点へのステップの方向に分布を伸ばし、"
                "rank-1 の項は、何世代も続けて平均が動いている方向に伸ばします。ステップ幅は CSA で、"
                "連続するステップの向きが揃っていれば大きく、打ち消し合っていれば小さくします。"
                "凸 2 次関数では C は定数倍を除いてヘッセ行列の逆行列に近づきます。")
    box(s, MX, BODY_T, CW, I(1.35), fill=TINT_ES)
    eq(s, "eq_cma", SW // 2, BODY_T + I(0.2), I(0.95), max_w=CW - I(0.8))
    w = (CW - 2 * GAP) / 3
    for k, (hd, body) in enumerate([
            ("rank-1 term", "stretch C along the path the mean keeps moving"),
            ("rank-μ term", "stretch C toward this generation's best steps yᵢ"),
            ("step size σ (CSA)", "longer when steps align, shorter when they cancel")]):
        x = MX + k * (w + GAP)
        text(s, x, BODY_T + I(1.75), w, I(2.4), [[B(hd, BLUE)], [R(body)]], gap=8)
    text(s, MX, I(5.75), CW, I(0.6), [[B("On a convex quadratic, C → H⁻¹ (up to scale): "),
                                       R("the valley becomes a sphere")]])


def s_cma_why():
    s = content("CMA-ES became the reference: invariant to rotations and to monotone changes of f",
                "CMA-ES が基準になった理由は不変性です。探索空間を回転しても、f を単調変換しても挙動が変わりません。"
                "勾配を使わない準ニュートン法になぞらえられます。歴史的には 1/5 成功則、自己適応、"
                "決定的な適応を経て CMA-ES に至りました。ただし本質的に局所探索で、既定の集団は小さく、"
                "局所解の多い問題では近くの谷に捕まります。これが C3 につながります。")
    text(s, MX, BODY_T + I(0.1), I(5.9), I(3.6), [
        [B("Invariance  "), R("affine maps of x; monotone maps of f")],
        [B("Quasi-Newton-like  "), R("learns inverse-Hessian information without gradients")],
        [B("Limit  ", VERM), R("still a local search with a small population")],
    ], gap=22)
    x = I(7.15)
    text(s, x, BODY_T + I(0.1), I(5.5), I(0.5), "How ES got there", bold=True, color=BLUE)
    for k, (yr, d) in enumerate([("1973", "1/5 success rule"), ("1981", "self-adaptation"),
                                 ("1994", "derandomized adaptation"), ("2001", "CMA-ES")]):
        y = BODY_T + I(0.8) + k * I(0.92)
        box(s, x, y, I(1.25), I(0.62), fill=TINT_ES)
        text(s, x, y, I(1.25), I(0.62), yr, bold=True, color=BLUE, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, x + I(1.5), y, I(4.2), I(0.62), d, anchor=MSO_ANCHOR.MIDDLE)


def s_de_frame():
    s = content("DE's crossover is tied to the axes; eigenvector crossover rotates the frame",
                "DE の差分ベクトルも集団の形に沿うので、変異だけなら回転不変です。ところが二項交叉は座標ごとに値を混ぜるので、"
                "座標系に依存します。CR が小さいと分離可能な問題には強い一方、回転すると大きく性能が落ちます。"
                "DE 側の答えは、集団の共分散の固有ベクトルで座標系を回してから交叉する方法です。EA4eig の eig はこれを指します。")
    picture(s, "crossover_frames.png", MX, BODY_T, w=I(7.5))
    text(s, I(8.85), BODY_T + I(0.6), SW - MX - I(8.85), I(4.0), [
        [B("Binomial crossover "), R("mixes coordinate by coordinate")],
        [R("strong when separable, weak when rotated")],
        [B("Eigen crossover ", VERM), R("uses the population's covariance as the frame")],
        [R("CoBiDE, SPS-L-SHADE-EIG, EA4eig", MUTED, size=S_SIZE)],
    ], gap=16)


# ── C2 ────────────────────────────────────────────────────────────────────
def s_shade():
    s = content("DE learns its own F and CR from successful trials",
                "DE の性能は F と CR、そして戦略に強く依存します。DE 系の答えは、うまくいった設定を覚えて次も使う方向でした。"
                "jDE は ES の自己適応を DE に持ち込み、JADE は成功した値の平均を更新し、SHADE はそれを複数枠の履歴メモリにしました。"
                "改善量で重み付けしたレーマー平均を使うのは、小さな F ほど成功と数えられやすく平均が小さい方に偏るのを防ぐためです。")
    w = (CW - 2 * GAP) / 3; h = I(2.3)
    for k, (hd, body) in enumerate([("jDE  2006", "each member carries its own F, CR"),
                                    ("JADE  2009", "update the mean of successful values"),
                                    ("SHADE  2013", "keep a memory of past means")]):
        x = MX + k * (w + GAP)
        box(s, x, BODY_T, w, h, fill=TINT_DE)
        text(s, x + I(0.3), BODY_T + I(0.28), w - I(0.6), h - I(0.5), [[B(hd, VERM)], [R(body)]],
             gap=10)
        if k < 2:
            arrow(s, x + w + I(0.04), BODY_T + h // 2, x + w + GAP - I(0.04), BODY_T + h // 2)
    eq(s, "eq_lehmer", SW // 2, I(4.45), I(0.8), max_w=CW)
    text(s, MX, I(5.45), CW, I(0.9),
         "Weighted by improvement Δf; the Lehmer mean keeps F from drifting toward timid steps",
         size=20, color=MUTED, align=PP_ALIGN.CENTER)


def s_knob():
    s = content("Both lineages ended with one knob left: the population size",
                "ES 系は学習率や重みを次元と集団サイズから決まる既定の式で与え、利用者が決めるのは集団サイズと初期ステップ幅だけです。"
                "DE 系は F と CR を実行中に適応させます。こうして両系統とも、ほとんどのパラメータは手法が自分で決めるようになりましたが、"
                "集団サイズだけが残りました。")
    w = (CW - GAP) / 2; h = I(3.4)
    panel(s, MX, BODY_T, w, h, "ES: design good defaults", BLUE, [
        [R("learning rates and weights from formulas of D and λ")],
        [R("user sets only "), B("λ"), R(" and σ₀")]], fill=TINT_ES)
    panel(s, MX + w + GAP, BODY_T, w, h, "DE: adapt during the run", VERM, [
        [R("F and CR from success history")],
        [R("user still sets "), B("N")]], fill=TINT_DE)
    text(s, MX, I(5.6), CW, I(0.7), [[B("Left open: "), R("how large should the population be?  → C3")]])


# ── C3 ────────────────────────────────────────────────────────────────────
def s_global():
    s = content("A large population can see the global structure of a multimodal function",
                "多峰関数でも、局所解の配置に大域的な構造があることが多いです。Hansen と Kern は、"
                "CMA-ES の集団を大きくすると、こうした関数で大域解に届く確率が大きく上がることを示しました。"
                "多くの点の平均をとることで凹凸がならされるためです。ただし単純な問題では大きな集団は無駄になります。")
    picture(s, "rastrigin.png", MX, BODY_T, w=I(7.4))
    text(s, I(8.6), BODY_T + I(0.5), SW - MX - I(8.6), I(4.0), [
        [R("Larger λ reaches the global optimum far more often "), R("(Hansen & Kern 2004)", MUTED)],
        [R("Averaging many samples smooths the bumps")],
        [B("But ", VERM), R("large λ wastes evaluations on easy problems")],
    ], gap=18)
    source(s, "The right size differs by orders of magnitude and is unknown in advance")


def s_ipop():
    s = content("ES restarts CMA-ES with larger populations: IPOP and BIPOP",
                "ES 系の答えは再スタートです。IPOP は止まるたびに集団を 2 倍にしてやり直します。"
                "易しい問題は小さい集団ですぐ解け、難しい問題では必要な大きさまで増えていきます。総予算を知らなくても動きます。"
                "BIPOP は小さい集団と小さいステップの再スタートも混ぜ、それまでに使った評価回数が少ない方を選びます。")
    w = (CW - GAP) / 2; h = I(4.0)
    panel(s, MX, BODY_T, w, h, "IPOP-CMA-ES  (2005)", BLUE, [
        [R("stalled → restart with λ × 2")],
        [R("easy problems stay small; hard ones grow")],
        [R("needs no total budget")]], fill=TINT_ES)
    panel(s, MX + w + GAP, BODY_T, w, h, "BIPOP-CMA-ES  (2009)", BLUE, [
        [B("large: "), R("λ doubled, as IPOP")],
        [B("small: "), R("random small λ and σ")],
        [R("each restart picks the kind that used fewer evaluations")]], fill=TINT_ES)
    source(s, "BIPOP-CMA-ES ranked consistently near the top across BBOB-2009 function classes")


def s_lshade():
    s = content("DE shrinks the population linearly within one run: L-SHADE",
                "DE 系は反対の方向に進みました。L-SHADE は SHADE に線形の集団縮小を加え、使った評価回数に比例して集団を減らします。"
                "序盤は大きな集団で広く探し、終盤は小さな集団で一つの谷を詰めます。CEC 2014 で 1 位となり、"
                "その後の DE 系の多くの手法の土台になりました。jSO はその設定を詰めたもので CEC 2017 で 2 位です。")
    box(s, MX, BODY_T, CW, I(1.35), fill=TINT_DE)
    eq(s, "eq_lpsr", SW // 2, BODY_T + I(0.17), I(1.0), max_w=CW - I(0.8))
    text(s, MX, BODY_T + I(1.75), CW, I(3.0), [
        [R("N_init = 18D → N_min = 4:  "), B("explore wide early, finish one valley late")],
        [B("L-SHADE (2014) ", VERM), R("1st at CEC 2014;  base of most later DE winners")],
        [B("jSO (2017) ", VERM), R("tuned L-SHADE;  2nd at CEC 2017")],
    ], gap=18)
    source(s, "Earlier idea: population reduction in dynNP-jDE (2008)")


def s_opposite():
    s = content("The two schedules are opposite because they answer different questions",
                "二つの答えを並べると正反対です。IPOP は分からないので小さい方から試す、L-SHADE は最初に広く探して絞る。"
                "ただし答えている問いは少し違い、IPOP は総予算を知らなくても動き、L-SHADE は総予算を前提にそれを配分します。"
                "どちらが良いかは問題と予算によって変わります。これが最後の困難につながります。")
    picture(s, "population_schedules.png", MX, BODY_T, w=I(7.6))
    text(s, I(8.75), BODY_T + I(0.4), SW - MX - I(8.75), I(4.2), [
        [B("IPOP ", BLUE), R("size unknown → start small, grow")],
        [R("no total budget needed", MUTED, size=S_SIZE)],
        [B("L-SHADE ", VERM), R("explore wide → narrow")],
        [R("schedules the known budget", MUTED, size=S_SIZE)],
    ], gap=14)
    source(s, "D = 10, budget 10⁵ evaluations; IPOP restart lengths illustrative")


# ── C4 ────────────────────────────────────────────────────────────────────
def s_dependence():
    s = content("The best algorithm changes from function to function",
                "BBOB の公開データで IPOP-CMA-ES と L-SHADE を比べると、単峰の関数の多くでは IPOP が数倍速く、"
                "大域構造のある多峰関数の 15、16、19 は L-SHADE が解けません。一方、変数分離の Rastrigin、3 と 4 は "
                "IPOP がほとんど解けないのに対し、L-SHADE は全試行で解きます。DE の座標ごとの交叉が分離可能性を使えることと整合します。"
                "なお二つの提出は上限の評価回数が違います。")
    picture(s, "problem_dependence.png", MX + I(0.25), BODY_T - I(0.2), w=CW - I(0.5))
    source(s, "BBOB, D = 10, target 10⁻⁸, 15 runs;  COCO data archive (Ros 2010; Tanabe & Fukunaga 2015)")


def s_table():
    s = content("Each method's weakness is another method's strength",
                "ここまでの手法の強みと弱みをまとめると、どの手法の弱みも別の手法の強みになっています。"
                "それなら一つの手法の中で組み合わせよう、というのが次の流れです。")
    rows = [("CMA-ES", BLUE, "rotated, ill-conditioned", "local; small population"),
            ("IPOP-CMA-ES", BLUE, "global structure", "weak structure"),
            ("BIPOP-CMA-ES", BLUE, "robust across classes", "budget split in two"),
            ("SHADE", VERM, "almost no tuning", "N fixed by the user"),
            ("L-SHADE / jSO", VERM, "explore → exploit", "needs the total budget")]
    cw = [I(3.2), I(4.4), CW - I(7.6)]
    y = BODY_T
    for k, cells in enumerate([("", INK, "Strength", "Weakness")] + rows):
        h = I(0.62)
        if k and k % 2 == 1:
            box(s, MX, y, CW, h, fill=TINT)
        x = MX
        for ci, (val, cwid) in enumerate(zip([cells[0], cells[2], cells[3]], cw)):
            hdr = k == 0
            text(s, x + I(0.2), y, cwid - I(0.3), h, val, size=S_SIZE + 2 if not hdr else S_SIZE,
                 bold=hdr or ci == 0, color=(MUTED if hdr else (cells[1] if ci == 0 else INK)),
                 anchor=MSO_ANCHOR.MIDDLE)
            x += cwid
        y = y + h
    text(s, MX, I(5.85), CW, I(0.6), [[B("Next step: "), R("combine them in one algorithm")]])


def s_hybrids():
    s = content("Answer 1: hybrids share one population among DE operators and CMA-ES",
                "一つ目の答えがハイブリッドです。一つの集団を DE の演算子と CMA-ES などで共有し、どれに評価回数を配るかを実行中に決めます。"
                "LSHADE-SPACMA は個体ごとに確率で振り分け、EBOwithCMAR は二つの部分集団を解の質と多様性で採点し、"
                "HSES は段階を固定し、EA4eig は成功回数のルーレットで選びます。C1 から C3 の答えがそのまま部品として再利用されています。")
    w = (CW - 3 * GAP) / 4; h = I(4.0)
    for k, (nm, rk, alloc) in enumerate([
            ("LSHADE-SPACMA", "CEC 2017, 4th", "probability per member, from improvement ratio"),
            ("EBOwithCMAR", "CEC 2017, 1st", "two sub-populations scored by quality + diversity"),
            ("HSES", "CEC 2018, 1st", "fixed stages: separable part, then CMA-ES"),
            ("EA4eig", "CEC 2022, 1st", "roulette on success counts")]):
        x = MX + k * (w + GAP)
        box(s, x, BODY_T, w, h, fill=TINT)
        text(s, x + I(0.22), BODY_T + I(0.25), w - I(0.44), h - I(0.5), [
            [B(nm, size=19)], [R(rk, MUTED, size=S_SIZE)], [R(alloc, size=S_SIZE + 1)]], gap=12)
    source(s, "Parts reused from C1–C3: covariance learning, success-history adaptation, size reduction")


def s_parallel():
    s = content("Refined DE wins too, and simplified hybrids can be stronger",
                "ハイブリッドだけが勝っているわけではありません。2020 年以降、DE の演算子だけの IMODE や、"
                "SHADE 系を磨き込んだ NL-SHADE-RSP、L-SRTDE も総合 1 位をとっています。"
                "また EA4eig を詳しく調べた研究では、CMA-ES と CoBiDE を外した単純な版の方が CEC 2022 で良く、"
                "元の実装には順位に影響する不具合もありました。")
    w = (CW - GAP) / 2; h = I(4.0)
    panel(s, MX, BODY_T, w, h, "Refined DE: 1st overall at CEC", VERM, [
        [B("2020 "), R("IMODE")], [B("2021 "), R("NL-SHADE-RSP")], [B("2024 "), R("L-SRTDE")]],
        fill=TINT_DE)
    panel(s, MX + w + GAP, BODY_T, w, h, "EA4eig re-analysed (2026)", HYB, [
        [R("without CMA-ES and CoBiDE: better on CEC 2022")],
        [R("original code had rank-affecting bugs")]], fill=TINT)
    source(s, "Two paths run in parallel: combine ES and DE, or refine DE")


def s_features():
    s = content("Answers 2 and 3: choose the algorithm from features of the problem",
                "二つ目の答えは、問題の特徴を測ってから手法を選ぶことです。ELA で悪条件の度合いや多峰性などの特徴量を計算し、"
                "機械学習で手法を選びます。三つ目は実行の途中で特徴を見て切り替えることで、Kostovska らは CMA-ES の軌跡から"
                "特徴を計算し、予測した手法に状態を引き継いで続けます。Vermetten らの利得は引き継ぎを無視した理論上の見積もりです。")
    w = (CW - 2 * GAP) / 3; h = I(4.0)
    for k, (hd, col, by, body) in enumerate([
            ("1  Hybrid", HYB, "success history", "allocate to recently improving operators"),
            ("2  Select before", INK, "features measured first", "landscape features + ML pick one algorithm"),
            ("3  Switch during", INK, "features seen in the run", "CMA-ES trajectory → hand over to predicted best")]):
        x = MX + k * (w + GAP)
        box(s, x, BODY_T, w, h, fill=TINT)
        text(s, x + I(0.3), BODY_T + I(0.25), w - I(0.6), h - I(0.5), [
            [B(hd, col)], [R("decide by " + by, MUTED, size=S_SIZE)], [R(body)]], gap=12)
    source(s, "Kerschke & Trautmann 2019;  Vermetten et al. 2020 (upper-bound gains);  Kostovska et al. 2022")


# ── summary ───────────────────────────────────────────────────────────────
def s_summary():
    global SECTION
    SECTION = "Summary"
    s = content("Each answer exposed the next difficulty — in logic, not in history",
                "まとめです。悪条件には CMA-ES が共分散の学習で答え、パラメータ調整には DE 系が成功履歴で答えました。"
                "残った集団サイズには、ES は増やし、DE は減らすという正反対の答えが出ました。"
                "どれも問題によって向き不向きがあるので、組み合わせるハイブリッドと、DE を磨き込む流れが並走しています。"
                "これは論理的な整理で、歴史の順番ではありません。")
    w = (CW - 3 * GAP) / 4; h = I(3.9)
    for k, (c, es, de) in enumerate([("C1", "CMA-ES learns C", "eigen crossover"),
                                     ("C2", "default formulas", "SHADE memory"),
                                     ("C3", "IPOP grows λ", "L-SHADE shrinks N"),
                                     ("C4", "hybrids", "refined DE")]):
        x = MX + k * (w + GAP)
        box(s, x, BODY_T, w, h, fill=TINT)
        text(s, x + I(0.3), BODY_T + I(0.25), w - I(0.6), h - I(0.5), [
            [B(c, size=32)], [B(ROAD[k][1], size=20)],
            [B("ES  ", BLUE, size=S_SIZE), R(es, size=20)],
            [B("DE  ", VERM, size=S_SIZE), R(de, size=20)]], gap=12)
        if k < 3:
            arrow(s, x + w + I(0.04), BODY_T + h // 2, x + w + GAP - I(0.04), BODY_T + h // 2)


def s_open():
    s = content("Open problems: how to allocate, which part works, and high dimension",
                "残された課題は三つです。一つ目は演算子への予算の配り方で、最近の成功を指標にする方法は短期的で、問題の構造を直接見ていません。"
                "二つ目は部品の寄与で、複雑なハイブリッドほど分析が追いつかず、単純化した方が強い例もあります。"
                "三つ目は高次元で、共分散の学習は次元の 2 乗の量を推定するため遅くなります。"
                "新しい手法を見るときは、どの困難に答えていて、何を残しているかを問うと読みやすくなる、というのが今日の結論です。")
    text(s, MX, BODY_T, I(7.4), I(4.3), [
        [B("Allocation  "), R("success is short-term; it does not see the structure")],
        [B("Contribution  "), R("simplified hybrids can be stronger")],
        [B("Dimension  "), R("covariance learning estimates O(D²) values")],
    ], gap=26)
    panel(s, I(8.6), BODY_T, SW - MX - I(8.6), I(3.0), "Take-away", INK, [
        [R("Read a new method by asking which difficulty it answers — and what it leaves open")]])


def s_refs():
    global SECTION
    SECTION = "References"
    s = content("Key references", "主な参考文献です。全体は配布資料に載せています。")
    refs = [
        "N. Hansen, A. Ostermeier. Evol. Comput. 9(2), 2001 — CMA-ES;  N. Hansen, arXiv:1604.00772 — tutorial",
        "R. Storn, K. Price. J. Global Optim. 11(4), 1997 — DE;  S.-M. Guo, C.-C. Yang. IEEE TEVC 19(1), 2015 — eigen crossover",
        "J. Brest et al. IEEE TEVC 10(6), 2006 — jDE;  J. Zhang, A. C. Sanderson. IEEE TEVC 13(5), 2009 — JADE",
        "R. Tanabe, A. Fukunaga. IEEE CEC 2013 — SHADE;  IEEE CEC 2014 — L-SHADE",
        "N. Hansen, S. Kern. PPSN VIII, 2004;  A. Auger, N. Hansen. IEEE CEC 2005 — IPOP;  N. Hansen. GECCO 2009 — BIPOP",
        "A. W. Mohamed et al.;  A. Kumar et al. IEEE CEC 2017;  G. Zhang, Y. Shi. CEC 2018;  P. Bujok, P. Kolenovský. CEC 2022",
        "R. Biedrzycki. Evol. Comput. 34(2), 2026 — EA4eig analysis",
        "P. Kerschke, H. Trautmann. Evol. Comput. 27(1), 2019;  A. Kostovska et al. PPSN XVII, 2022",
        "N. Hansen et al. Optim. Methods Softw. 36(1), 2021 — COCO (data for the f1–f24 comparison)",
    ]
    text(s, MX, BODY_T - I(0.2), CW, I(4.8), refs, size=REF_SIZE + 1, gap=9)
    source(s, "Full list (52 items) in the handout")


# ══════════════════════════════════════════════════════════════════════════
# Assemble
# ══════════════════════════════════════════════════════════════════════════
title_slide()
s_problem()
s_two()
roadmap()
s_timeline()
roadmap(0)
s_valley(); s_cmaes(); s_cma_why(); s_de_frame()
roadmap(1)
s_shade(); s_knob()
roadmap(2)
s_global(); s_ipop(); s_lshade(); s_opposite()
roadmap(3)
s_dependence(); s_table(); s_hybrids(); s_parallel(); s_features()
s_summary(); s_open()
s_refs()

out = OUTDIR / "20261204.pptx"
prs.save(str(out))
print("saved", out, "with", len(prs.slides), "slides")
