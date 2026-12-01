"""Run every figure the deck uses and report, before each save: text cut by the canvas, text that straddles
the edge of a box or a panel, and texts that overlap each other."""
import sys, re
sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.transforms import Bbox
import figs

CUR = [""]
def inter(a, b):
    return Bbox.intersection(a, b)
def area(b):
    return 0 if b is None else max(0, b.width) * max(0, b.height)

def check(fig, tight):
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W, H = fig.bbox.width, fig.bbox.height
    hidden = set()
    for ax in fig.axes:
        if not ax.axison or not ax.xaxis.get_visible():
            hidden |= set(map(id, ax.xaxis.get_ticklabels() + ax.xaxis.get_ticklabels(minor=True)))
        if not ax.axison or not ax.yaxis.get_visible():
            hidden |= set(map(id, ax.yaxis.get_ticklabels() + ax.yaxis.get_ticklabels(minor=True)))
    canvas = Bbox([[0, 0], [W, H]])
    texts = [t for t in fig.findobj(plt.Text) if t.get_visible() and t.get_text().strip()
             and t.get_alpha() != 0 and id(t) not in hidden]
    tb = []
    for t in texts:
        try:
            b = t.get_window_extent(r)
        except Exception:
            continue
        if b.width < 1:
            continue
        tb.append((t, b))
        a = area(inter(b, canvas))
        if not tight and 0 < a < 0.97 * area(b):
            print(f"  [{CUR[0]}] cut by the canvas: '{t.get_text()[:40]}'")
    boxes = []
    for p in fig.findobj(lambda o: isinstance(o, (Rectangle, FancyBboxPatch))):
        if not p.get_visible() or p.axes is None:
            continue
        try:
            b = p.get_window_extent(r)
        except Exception:
            continue
        if b.width < 30 or b.height < 15 or b.width > 0.97 * W:
            continue
        if p.get_transform() == p.axes.transAxes:      # overlays and frames of a panel
            continue
        boxes.append(b)
    for ax in fig.axes:                              # panel borders (images, landscapes, charts)
        b = ax.get_window_extent(r)
        if b.width > 0.9 * W:
            continue
        boxes.append(b)
    for t, b in tb:
        for bx in boxes:
            a = area(inter(b, bx))
            if 0.06 * area(b) < a < 0.94 * area(b):
                print(f"  [{CUR[0]}] straddles a box edge: '{t.get_text()[:40]}'")
                break
    for i, (t1, b1) in enumerate(tb):
        for t2, b2 in tb[i + 1:]:
            a = area(inter(b1.shrunk(0.9, 0.8), b2.shrunk(0.9, 0.8)))
            if a > 0:
                print(f"  [{CUR[0]}] texts overlap: '{t1.get_text()[:25]}' / '{t2.get_text()[:25]}'")

_save = plt.Figure.savefig
def savefig(self, fname, *a, **k):
    CUR[0] = str(fname).split("/")[-1]
    import matplotlib as mpl
    bb = k.get("bbox_inches", mpl.rcParams["savefig.bbox"])
    check(self, bb == "tight")
    return _save(self, fname, *a, **k)
plt.Figure.savefig = savefig

calls = sys.argv[1:] or """blackbox slope_fails ea_cycle p7_body combine_flows lpsr_strip cma_vs_iso_strip de_run_strip
shade_wheel fixed_shares biedrzycki_bars summary_thumbs cma_de_table flow_icons de_tuning shade_memory_run lshade_effect
reward_kinds rule_kinds spacma_fcp example_icons card_icons signal_icons icon_fair
design_choices bbob_groups hard_functions eig_crossover shared_population handover summary_cols de_tuning_bars
reward_rule goal_problem approaches""".split()
for c in calls:
    getattr(figs, c)()
for st in ['intro','sample','mean','cov','sigma']: figs.cma_wheel(st)
for st in ['intro','mut','cx','sel']: figs.de_wheel(st)
for st in ['intro','fcp']: figs.spacma_page(st)
for st in ['intro','reset','both']: figs.ea4_page(st)
