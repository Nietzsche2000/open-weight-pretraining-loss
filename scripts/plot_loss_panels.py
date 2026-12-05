"""Three-panel 'Pretraining loss over time': Anthropic | OpenAI | Open-weight models.

The first two panels redraw Figure 1 of Anthropic's article of 4 Dec 2026 from the data published with it; the
third adds open-weight pretrain checkpoints scored on public code. Geometry is specified in the pixel grid of the
original image (2000 px wide for two cards). The third card keeps the same plot box and time scale and adds a
gutter on its right for a rail of labels.

Text is set in Inter (fonts/, SIL Open Font License). The original figure uses Anthropic's own typeface, which is
not distributed here; every font size is fitted so that reference strings have the widths measured on the
original, which keeps the layout the same with any font. Another font can be used with --font-dir and
--font-files.

Run:  python scripts/plot_loss_panels.py            # writes figure/loss_over_time_3panel.{png,pdf,svg}
      python scripts/plot_loss_panels.py --post hide --out figure/loss_over_time_3panel_strict
"""
import argparse
import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.transforms import ScaledTranslation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT_DIR = os.path.join(ROOT, "fonts")
# text regular, text medium, display semibold
FONT_FILES = ["Inter-Regular.ttf", "Inter-Medium.ttf", "InterDisplay-SemiBold.ttf"]
FOOTER = "Each panel is measured on different text, so heights and slopes are not comparable between panels"
FOOTER2 = ("Anthropic and OpenAI: their own codebases, as published by Anthropic, 4 Dec 2026. Open-weight: 960 public "
           "code files pushed in Oct 2026")
FOOTER2_RINGS = "; hollow rings are post-trained weights, not pretraining losses."
CREDIT = ("First two panels redrawn from data published by Anthropic; third panel and redrawing: "
          "github.com/Nietzsche2000/open-weight-pretraining-loss. Not an Anthropic or OpenAI figure.")

# ---- colours sampled from the original figure
IVORY = "#FAF9F5"     # page and card surface
INK = "#141413"       # titles, point labels, legend text
GRAY600 = "#5E5D59"   # figure title, tick labels, axis titles, footer
GRAY400 = "#B0AEA5"   # leader lines
GRAY350 = "#C2C0B6"   # axis lines
GRAY250 = "#DEDCD1"   # gridlines, card border
CLAY = "#D97757"      # Anthropic series
OAI_DOT = "#D1CFC5"   # OpenAI points (gray 300)
OAI_LINE = "#BCBAB1"  # OpenAI line
OPEN_BLUE = "#4A7FB5" # open-weight series: distinct from both lab series, also for colour-blind readers

CARD_W, CARD_H, CARD_TOP, CARD_GAP, MARGIN = 939, 842, 107, 28, 47
PLOT_L, PLOT_R, PLOT_T, PLOT_B = 146, 898, 276, 825   # plot box: x relative to the card's left edge, y absolute
GUTTER = 244          # extra width of the open-weight card, used for the label rail
H = 1076              # the original image is 1050 high; the extra strip holds the credit line
DPI = 100
PX = 72.0 / DPI       # points per design pixel
RAIL_STEP = 26        # minimum vertical distance between rail labels
UP = 2.2              # centre-anchored text sits this many px higher, to match the original

# sizes measured on the original image (design px)
DOT_D, DOT_RING, LINE_W = 14.9, 3.4, 4.1
RING_OUT, RING_IN, RING_LW = 23.5, 15.3, 1.7


def fp(name, size_px):
    """Font by role ("regular", "medium", "display"); falls back to matplotlib's DejaVu Sans if the file is missing."""
    path = os.path.join(FONT_DIR, FONT_FILES[("regular", "medium", "display").index(name)])
    if os.path.exists(path):
        return font_manager.FontProperties(fname=path, size=size_px * PX)
    return font_manager.FontProperties(family="DejaVu Sans", size=size_px * PX)


def load_points(path):
    pts = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["x"] = float(r["date_decimal"])
            r["y"] = float(r["loss"])
            pts.append(r)
    return pts


# ---- label placement -------------------------------------------------------------------------------------
# manual placements for the two original panels, copied from the published image: (dx px, dy px, ha)
R, L = (18, 0, "left"), (-20, 0, "right")
MANUAL = {
    "Anthropic": {
        "Claude 1": R, "Claude 2": R, "Claude 3 Opus": R, "3.5 Sonnet": L, "3.6 Sonnet": (7, -26, "left"),
        "3.7 Sonnet": R, "Opus 4": L, "Sonnet 4.5": R, "Opus 4.5": (-10, 27, "right"), "Opus 5": R,
        "Mythos Preview": L, "Fable 5.1": R, "Opus 5.5": R, "Fable 5.2": R,
    },
    "OpenAI": {
        "GPT-3.5": R, "GPT-4": (-10, 24.7, "right"), "GPT-4 Turbo": (0, -29.5, "center"),
        "GPT-4o / o1": (-9, 26, "right"), "GPT-4.5": (0, 29, "center"), "GPT-4.1 / o3": (0, -29, "center"),
        "GPT-5 / 5.1": (7, -27, "left"), "GPT-5.2": R, "GPT-5.3-Codex / 5.4": R, "GPT-5.5": L,
        "GPT-5.6 Sol": L, "GPT-6 Astra": L, "GPT-6.2 Astra": L,
    },
}
# candidate anchors for automatic placement, in order of preference: (dx, dy, ha, leader?)
DIRECT = [
    (18, 0, "left", False), (-20, 0, "right", False),
    (9, -26, "left", False), (-9, 26, "right", False), (9, 26, "left", False), (-9, -26, "right", False),
    (0, -28, "center", False), (0, 28, "center", False),
    (9, -31, "left", False), (-9, 31, "right", False), (9, 31, "left", False), (-9, -31, "right", False),
    (0, -33, "center", False), (0, 33, "center", False),
]
# hand placements for crowded spots of the open-weight panel: label -> (dx px, dy px, ha, leader?)
# Convention in the crowded 2024-2025 stretch: checkpoints on the line are named below-left of it, the hatched
# ones above it are named to their right.
OPEN_MANUAL = {
    "Llama 2 70B": (9, -30, "left", False),
    "DeepSeek LLM 67B Base / Mixtral 8x7B": (12, -20, "left", False),
    "Mixtral 8x22B / Llama 3 70B": (-20, 15, "right", False),
    "DeepSeek V2 / Qwen2 72B": (18, 0, "left", False),
    "Qwen2.5 72B": (18, 0, "left", False),
    "Qwen3 14B Base": (18, 0, "left", False),
    "Llama 3.1 405B": (-20, 0, "right", False),
    "DeepSeek V3 Base": (-22, 6, "right", False),
    "Kimi K2 Base / GLM-4.5 Base": (-9, 26, "right", False),
    "DeepSeek V4 Pro Base": (-9, 26, "right", False),
    # two hatched markers six weeks apart at almost the same loss: one label to the right of the pair
    "DeepSeek V3.1 Base / V3.2 Exp Base": (18, 0, "left", False),
}
# Two markers that nearly coincide share one label "A / B", as the original does for "GPT-4.1 / o3":
# (marker that carries the joint label, the other marker, the label; names in date order).
OPEN_MERGE = [("Mixtral 8x7B", "DeepSeek LLM 67B Base", "DeepSeek LLM 67B Base / Mixtral 8x7B"),
              ("Mixtral 8x22B", "Llama 3 70B", "Mixtral 8x22B / Llama 3 70B"),
              ("Qwen2 72B", "DeepSeek V2", "DeepSeek V2 / Qwen2 72B"),
              ("Kimi K2 Base", "GLM-4.5 Base", "Kimi K2 Base / GLM-4.5 Base"),
              ("DeepSeek V3.2 Exp Base", "DeepSeek V3.1 Base", "DeepSeek V3.1 Base / V3.2 Exp Base")]
# released one day apart with almost the same loss, so their rings overlap: label both in the rail, one above the other
OPEN_RAIL_ONLY = {"Muse Spark Open", "Beam 1.0"}
WITH_LEADER = []
for dist in (44, 66, 92, 124):
    for dy in (-28, 28, -52, 52, -76, 76, -100, 100):
        WITH_LEADER.append((dist, dy, "left", True))
        WITH_LEADER.append((-dist, dy, "right", True))


def seg_hits_box(p, q, box, pad=2):
    """Does the segment p-q cross the rectangle box (x0, y0, x1, y1)?  (Liang-Barsky)"""
    x0, y0, x1, y1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    (ax_, ay_), (bx_, by_) = p, q
    dx, dy = bx_ - ax_, by_ - ay_
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, ax_ - x0), (dx, x1 - ax_), (-dy, ay_ - y0), (dy, y1 - ay_)):
        if pp == 0:
            if qq < 0:
                return False
        else:
            t = qq / pp
            if pp < 0:
                if t > t1:
                    return False
                t0 = max(t0, t)
            else:
                if t < t0:
                    return False
                t1 = min(t1, t)
    return True


def segments_cross(a0, a1, b0, b1):
    """Proper intersection of segments a0-a1 and b0-b1 (shared end points do not count)."""
    def orient(p, q, r):
        v = float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
        return int(v > 1e-9) - int(v < -1e-9)
    if a1 == b1:
        return False
    return (orient(a0, a1, b0) * orient(a0, a1, b1) < 0) and (orient(b0, b1, a0) * orient(b0, b1, a1) < 0)


def point_seg_dist(p, a, b):
    (px_, py_), (ax_, ay_), (bx_, by_) = p, a, b
    dx, dy = bx_ - ax_, by_ - ay_
    if dx == 0 and dy == 0:
        return math.hypot(px_ - ax_, py_ - ay_)
    t = max(0.0, min(1.0, ((px_ - ax_) * dx + (py_ - ay_) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px_ - (ax_ + t * dx), py_ - (ay_ + t * dy))


def samples(path, step=8.0):
    out = []
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(math.dist(a, b) // step))
        out.extend((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1))
    return out


def boxes_overlap(a, b, pad=0):
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def spread(desired, step, lo, hi):
    """Positions as close as possible to `desired` (sorted ascending) with at least `step` between them,
    kept inside [lo, hi]: merge overlapping neighbours into blocks centred on their mean."""
    out = []
    for d in desired:
        out.append({"sum": d, "n": 1})
        while len(out) > 1:
            a, b = out[-2], out[-1]
            a_start = a["sum"] / a["n"] - step * (a["n"] - 1) / 2
            b_start = b["sum"] / b["n"] - step * (b["n"] - 1) / 2
            if a_start + step * a["n"] > b_start:
                out[-2] = {"sum": a["sum"] + b["sum"], "n": a["n"] + b["n"]}
                out.pop()
            else:
                break
    pos = []
    for b in out:
        start = b["sum"] / b["n"] - step * (b["n"] - 1) / 2
        pos.extend(start + step * k for k in range(b["n"]))
    if pos:
        if pos[-1] > hi:
            pos = [p - (pos[-1] - hi) for p in pos]
        if pos[0] < lo:
            pos = [p + (lo - pos[0]) for p in pos]
        for i in range(1, len(pos)):
            pos[i] = max(pos[i], pos[i - 1] + step)
    return pos


class Panel:
    def __init__(self, fig, ov, left, cfg, pts, fonts, W):
        self.fig, self.ov, self.cfg, self.pts, self.W, self.F = fig, ov, cfg, pts, W, fonts
        self.left = left
        self.card_w = cfg.get("card_w", CARD_W)
        self.x0, self.x1 = self.left + PLOT_L, self.left + PLOT_R
        self.ax = fig.add_axes([self.x0 / W, 1 - PLOT_B / H, (self.x1 - self.x0) / W, (PLOT_B - PLOT_T) / H])
        self.ax.set_facecolor("none")
        self.ax.set_zorder(1)                      # gridlines and ticks sit under the overlay with the marks

    def px(self, x, y):
        """Design-pixel position of a data point."""
        xl, yl = self.cfg["xlim"], self.cfg["ylim"]
        fx = (x - xl[0]) / (xl[1] - xl[0])
        fy = (math.log(yl[1]) - math.log(y)) / (math.log(yl[1]) - math.log(yl[0]))
        return self.x0 + fx * (self.x1 - self.x0), PLOT_T + fy * (PLOT_B - PLOT_T)

    def chrome(self):
        ov, c, F = self.ov, self.cfg, self.F
        ov.add_patch(FancyBboxPatch((self.left, CARD_TOP), self.card_w, CARD_H,
                                    boxstyle="round,pad=0,rounding_size=7", fc="none", ec=GRAY250,
                                    lw=1.6 * PX, zorder=1))
        ov.text(self.left + 42, 182, c["title"], fontproperties=F["card"], color=INK, ha="left", va="baseline",
                zorder=5)
        x = self.left + 48
        for kind, text in c["legend"]:
            draw_marker(ov, x, 222, kind, c, legend=True)
            t = ov.text(x + 21.5, 222 - UP, text, fontproperties=F["legend"], color=INK, ha="left",
                        va="center_baseline", zorder=5)
            x = text_box(self.fig, t)[2] + 36
        self.legend_right = x - 36
        ax = self.ax
        ax.set_yscale("log")
        ax.set_xlim(*c["xlim"])
        ax.set_ylim(*c["ylim"])
        ax.set_xticks(c["xticks"])
        ax.set_xticklabels([str(t) for t in c["xticks"]], fontproperties=F["tick"])
        ax.set_yticks(c["yticks"])
        ax.set_yticklabels(["%.2f" % t for t in c["yticks"]], fontproperties=F["tick"])
        ax.minorticks_off()
        ax.tick_params(axis="both", length=0, labelcolor=GRAY600)
        ax.tick_params(axis="x", pad=17 * PX)
        ax.tick_params(axis="y", pad=14 * PX)
        lift = ScaledTranslation(0, UP * PX / 72.0, self.fig.dpi_scale_trans)
        for lab in ax.get_yticklabels():
            lab.set_transform(lab.get_transform() + lift)
        for t in c["yticks"]:
            ax.axhline(t, color=GRAY250, lw=1.5 * PX, zorder=0, clip_on=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRAY350)
            ax.spines[s].set_linewidth(1.6 * PX)
        ov.text((self.x0 + self.x1) / 2, 904, c["xlabel"], fontproperties=F["axis"], color=GRAY600, ha="center",
                va="center", zorder=5)
        ov.text(self.left + 45, (PLOT_T + PLOT_B) / 2, c["ylabel"], fontproperties=F["axis"], color=GRAY600,
                ha="center", va="center", rotation=90, zorder=5)
        if c.get("note"):
            g = sorted(self.px(c["xlim"][0], t)[1] for t in c["yticks"])
            ny = (g[0] + g[1]) / 2                       # between the two highest gridlines, right-aligned
            t = ov.text(self.x1 - 12, ny, c["note"], fontproperties=F["note"], color=GRAY600, ha="right",
                        va="center", zorder=5)
            b = text_box(self.fig, t)
            self.note_box = (b[0] - 8, b[1] - 6, b[2] + 8, b[3] + 6)

    def marks(self):
        c, ov = self.cfg, self.ov
        fr = sorted([p for p in self.pts if p["series"] == "frontier"], key=lambda p: p["x"])
        if len(fr) > 1:
            xs, ys = zip(*[self.px(p["x"], p["y"]) for p in fr])
            ov.add_line(Line2D(xs, ys, color=c["line"], lw=LINE_W * PX, solid_capstyle="round",
                               solid_joinstyle="round", zorder=3))
        self.frontier_px = [self.px(p["x"], p["y"]) for p in fr]
        order = {"post": -1, "other": 0, "internal": 1, "frontier": 2}
        for p in sorted(self.pts, key=lambda p: order[p["series"]]):
            X, Y = self.px(p["x"], p["y"])
            p["px"] = (X, Y)
            draw_marker(ov, X, Y, p["series"], c)

    def put(self, x, y, s, ha):
        t = self.ov.text(x, y - UP, s, fontproperties=self.F["label"], color=INK, ha=ha, va="center_baseline",
                         zorder=6)
        t.set_path_effects([pe.withStroke(linewidth=4.0 * PX, foreground=IVORY)])
        return t

    def try_place(self, p, cands, placed, dots, segs, bounds):
        """First candidate position for p's label that touches nothing; draws its leader if it has one."""
        fig = self.fig
        X, Y = p["px"]
        for dx, dy, ha, leader in cands:
            t = self.put(X + dx, Y + dy, p["label"], ha)
            bb = text_box(fig, t)
            ok = bb[0] >= bounds[0] and bb[2] <= bounds[2] and bb[1] >= bounds[1] and bb[3] <= bounds[3]
            ok = ok and not any(boxes_overlap(bb, q, pad=3) for q in placed)
            ok = ok and not any(boxes_overlap(bb, d, pad=1) for d in dots)
            ok = ok and not any(seg_hits_box(a, b, bb, pad=3) for a, b in segs)
            if ok and leader:
                end = (bb[2] + 5, (bb[1] + bb[3]) / 2) if ha == "right" else (bb[0] - 5, (bb[1] + bb[3]) / 2)
                dist = math.hypot(end[0] - X, end[1] - Y) or 1.0      # the leader leaves the marker towards the label
                rr = DOT_D / 2 + DOT_RING + 1
                start = (X + (end[0] - X) * rr / dist, Y + (end[1] - Y) * rr / dist)
                others = [d for d, q in zip(dots, self.pts) if q is not p]
                ok = not any(seg_hits_box(start, end, d, pad=1) for d in others)
                ok = ok and not any(seg_hits_box(start, end, q, pad=2) for q in placed)
                ok = ok and not any(segments_cross(start, end, a, b) for a, b in segs)
                if ok:
                    self.ov.add_line(Line2D([start[0], end[0]], [start[1], end[1]], color=GRAY400,
                                            lw=1.3 * PX, zorder=2.5))
                    segs.append((start, end))
            if ok:
                placed.append(bb)
                return True
            t.remove()
        return False

    def force_place(self, p, dx, dy, ha, leader, placed, segs):
        """Label p at a fixed offset from its marker (hand placement for crowded spots), with an optional leader."""
        X, Y = p["px"]
        t = self.put(X + dx, Y + dy, p["label"], ha)
        bb = text_box(self.fig, t)
        if leader:
            mid = (bb[1] + bb[3]) / 2
            if ha == "right":
                end = (bb[2] + 5, mid)
            elif ha == "left":
                end = (bb[0] - 5, mid)
            else:
                end = ((bb[0] + bb[2]) / 2, bb[3] + 2 if dy < 0 else bb[1] - 2)
            dist = math.hypot(end[0] - X, end[1] - Y) or 1.0
            rr = DOT_D / 2 + DOT_RING + 1
            start = (X + (end[0] - X) * rr / dist, Y + (end[1] - Y) * rr / dist)
            r = DOT_D / 2 + DOT_RING
            for q in self.pts:
                if q is not p and seg_hits_box(start, end, (q["px"][0] - r, q["px"][1] - r, q["px"][0] + r,
                                                            q["px"][1] + r), pad=0):
                    print("WARNING: the leader of %r runs over the marker of %r" % (p["label"], q["label"]))
            self.ov.add_line(Line2D([start[0], end[0]], [start[1], end[1]], color=GRAY400, lw=1.3 * PX,
                                    zorder=2.5))
            segs.append((start, end))
        placed.append(bb)

    def labels(self):
        c, fig = self.cfg, self.fig
        manual = MANUAL.get(c["key"])
        skipped = []
        if manual is not None:
            for p in self.pts:
                if p["label"] in manual:
                    dx, dy, ha = manual[p["label"]]
                    self.put(p["px"][0] + dx, p["px"][1] + dy, p["label"], ha)
            return skipped

        placed = []                                   # occupied boxes (x0, y0, x1, y1) in design px
        if getattr(self, "note_box", None):
            placed.append(self.note_box)
        r = DOT_D / 2 + DOT_RING
        dots = [(p["px"][0] - r, p["px"][1] - r, p["px"][0] + r, p["px"][1] + r) for p in self.pts]
        segs = list(zip(self.frontier_px[:-1], self.frontier_px[1:]))
        bounds = (self.x0 + 4, PLOT_T - 24, self.x1 - 4, PLOT_B - 6)
        grid_y = [self.px(c["xlim"][0], t)[1] for t in c["yticks"]]
        rail_from = c.get("rail_from")
        # post-trained weights are context: label only the lowest few of them, if any
        posts = sorted([p for p in self.pts if p["series"] == "post"], key=lambda p: p["y"])
        unlabeled = {id(p) for p in posts[c.get("post_labels", len(posts)):]}
        todo = [p for p in self.pts if p["series"] != "internal" and id(p) not in unlabeled
                and not p.get("nolabel")]
        todo.sort(key=lambda p: (p["series"] != "frontier", -p["x"]))
        forced = c.get("manual_labels") or {}
        for p in todo:
            if p["label"] in forced:
                self.force_place(p, *forced[p["label"]], placed, segs)
        todo = [p for p in todo if p["label"] not in forced]

        # 1. points on the line get a label beside them wherever one fits
        rail = []
        for p in [q for q in todo if q["series"] == "frontier"]:
            if not self.try_place(p, DIRECT, placed, dots, segs, bounds):
                if rail_from is not None and p["x"] >= rail_from:
                    rail.append(p)
                elif not self.try_place(p, WITH_LEADER, placed, dots, segs, bounds):
                    skipped.append(p["label"])

        # 2. the other recent points go to the rail in the gutter; a rail label is never dropped
        rest = [q for q in todo if q["series"] != "frontier"]
        direct_done = set()
        for q in sorted([q for q in rest if rail_from is not None and q["x"] >= rail_from],
                        key=lambda q: q["y"])[:c.get("rail_max", 99)]:
            if q["label"] in c.get("rail_only", ()):      # near-coincident markers: label both in the rail
                continue
            if self.try_place(q, DIRECT[:2], placed, dots, segs, bounds):
                direct_done.add(id(q))
        recent = sorted([q for q in rest if rail_from is not None and q["x"] >= rail_from
                         and id(q) not in direct_done], key=lambda q: q["y"])
        keep = max(0, c.get("rail_max", 99) - len(direct_done))
        rail += recent[:keep]
        skipped += [q["label"] for q in recent[keep:]]
        cap = int((PLOT_B - PLOT_T - 16) // RAIL_STEP)
        if len(rail) > cap:                           # too many: keep the lowest losses, drop the rest
            rail.sort(key=lambda p: (p["series"] != "frontier", p["y"]))
            skipped += [p["label"] for p in rail[cap:]]
            rail = rail[:cap]
        rail.sort(key=lambda p: (p["px"][1], p["px"][0]))
        if rail:
            rx = self.x1 + 26
            elbow = self.x1 + 4
            ys = spread([p["px"][1] for p in rail], RAIL_STEP, PLOT_T + 6, PLOT_B - 14)
            # shift the block a few px if that takes its slots off the gridlines
            near = lambda sh: sum(1 for y in ys for g in grid_y if abs(y + sh - g) < 6.5)
            ok = [sh for sh in sorted(range(-9, 10), key=abs)
                  if ys[0] + sh >= PLOT_T + 6 and ys[-1] + sh <= PLOT_B - 14]
            if ok:
                shift = min(ok, key=lambda sh: (near(sh), abs(sh)))
                ys = [y + shift for y in ys]
            centres = [q["px"] for q in self.pts]
            placed_before = [b for b in placed if b is not getattr(self, "note_box", None)]

            def routes(p, y):
                """Candidate leader paths from a point to its rail slot at height y."""
                X, Y = p["px"]
                d = abs(y - Y)
                ways = [[(elbow, y), (rx - 6, y)]]                                 # straight to the edge
                if X + r + 1 + d < elbow - 6:
                    ways.append([(X + d, y), (rx - 6, y)])                         # 45 degrees first
                    ways.append([(elbow - d, Y), (elbow, y), (rx - 6, y)])         # level first
                out = []
                for w in ways:                              # each leader leaves the marker towards its first turn
                    dist = math.hypot(w[0][0] - X, w[0][1] - Y) or 1.0
                    start = (X + (w[0][0] - X) * (r + 1) / dist, Y + (w[0][1] - Y) * (r + 1) / dist)
                    out.append([start] + w)
                return out

            def hits(path, p):
                n = 0
                for q, (cx, cy) in zip(self.pts, centres):
                    if q is p:
                        continue
                    box = (cx - r - 1, cy - r - 1, cx + r + 1, cy + r + 1)
                    n += any(seg_hits_box(a, b, box, pad=0) for a, b in zip(path[:-1], path[1:]))
                for a, b in segs:                                                  # the series line
                    n += any(segments_cross(a, b, u, v) for u, v in zip(path[:-1], path[1:]))
                for box in placed_before:                                          # labels already in the plot
                    n += any(seg_hits_box(a, b, box, pad=2) for a, b in zip(path[:-1], path[1:]))
                return n

            def near_grid(path):
                """Length of level leader run lying within 5 px of a gridline (reads as a doubled gridline)."""
                n = 0.0
                for a, b in zip(path[:-1], path[1:]):
                    if abs(a[1] - b[1]) < 1.5 and min(a[0], b[0]) < elbow:
                        if any(abs(a[1] - g) < 5 for g in grid_y):
                            n += abs(min(b[0], elbow) - min(a[0], elbow))
                return n

            def layout(slots):
                paths = []
                for p, y in zip(rail, slots):
                    paths.append(min(routes(p, y), key=lambda q: (hits(q, p), near_grid(q))))
                n_hits = sum(hits(q, p) for q, p in zip(paths, rail))
                n_cross, n_near = 0, 0
                inner = [[pt for pt in samples(q[:-1]) if pt[0] < elbow - 2] for q in paths]
                for i in range(len(paths)):
                    for j in range(i + 1, len(paths)):
                        n_cross += any(segments_cross(a0, a1, b0, b1)
                                       for a0, a1 in zip(paths[i][:-1], paths[i][1:])
                                       for b0, b1 in zip(paths[j][:-1], paths[j][1:]))
                        # two leaders running side by side closer than 9 px fuse at small sizes
                        n_near += sum(1 for pt in inner[i]
                                      if min(point_seg_dist(pt, a, b) for a, b in
                                             zip(paths[j][:-2], paths[j][1:-1])) < 9)
                n_grid = sum(near_grid(q) for q in paths)
                length = sum(math.dist(a, b) for q in paths for a, b in zip(q[:-1], q[1:]))
                return (n_hits, n_cross, n_near, round(n_grid / 20), length), paths

            best, paths = layout(ys)
            for _ in range(60):
                improved = False
                for i in range(len(rail)):
                    for j in range(i + 1, len(rail)):
                        trial = list(ys)
                        trial[i], trial[j] = trial[j], trial[i]
                        score, trial_paths = layout(trial)
                        if score[:4] < best[:4] or (score[:4] == best[:4] and score[4] < best[4] - 1e-6):
                            ys, best, paths, improved = trial, score, trial_paths, True
                if not improved:
                    break
            self.rail_score = best
            for p, y, path in zip(rail, ys, paths):
                t = self.put(rx, y, p["label"], "left")
                placed.append(text_box(fig, t))
                self.ov.add_line(Line2D([q[0] for q in path], [q[1] for q in path], color=GRAY400,
                                        lw=1.3 * PX, solid_joinstyle="round", zorder=2.5))
                segs.extend(zip(path[:-2], path[1:-1]))

        # 3. older points off the line: a label only where there is clean room for one
        for p in [q for q in rest if not (rail_from is not None and q["x"] >= rail_from)]:
            if p["label"] in c.get("no_label", ()):
                continue
            # these are placed last, so a label may run past the plot edge into free card space, as in the original
            wide = (bounds[0], bounds[1], self.left + self.card_w - 12, bounds[3])
            if not self.try_place(p, DIRECT + WITH_LEADER, placed, dots, segs, wide):
                skipped.append(p["label"])
        return skipped


def text_box(fig, t):
    """Text extent in design pixels (y down)."""
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    s = fig.dpi / DPI
    return (bb.x0 / s, H - bb.y1 / s, bb.x1 / s, H - bb.y0 / s)


def fit_size(fig, ov, text, name, target_px, start_px):
    """Font size (design px) at which `text` is `target_px` wide."""
    t = ov.text(0, 0, text, fontproperties=fp(name, start_px))
    b = text_box(fig, t)
    t.remove()
    return start_px * target_px / (b[2] - b[0])


def draw_marker(ov, x, y, kind, c, legend=False):
    """kind: frontier (solid) | other (hatched) | internal (double ring) | post (hollow ring)."""
    k = 0.86 if legend else 1.0
    d, ring = (DOT_D + DOT_RING) * k, DOT_RING * k        # path diameter; the ring is centred on the path
    s = (d * PX) ** 2
    if kind == "frontier":
        ov.scatter([x], [y], s=s, marker="o", fc=c["dot"], ec=IVORY, lw=ring * PX, zorder=4.2)
    elif kind == "other":
        ov.scatter([x], [y], s=s, marker="o", fc=c["hatch_fill"], ec=IVORY, lw=ring * PX,
                   hatch="///" if legend else "////", zorder=4.0)
    elif kind == "post":
        ov.scatter([x], [y], s=((DOT_D - 1.5) * k * PX) ** 2, marker="o", fc=IVORY, ec=c["dot"],
                   lw=2.2 * PX * k, zorder=3.9)
    elif kind == "internal":
        ov.scatter([x], [y], s=((RING_OUT - RING_LW) * k * PX) ** 2, marker="o", fc=IVORY, ec=INK,
                   lw=RING_LW * PX, zorder=4.1)
        ov.scatter([x], [y], s=((RING_IN - RING_LW) * k * PX) ** 2, marker="o", fc="none", ec=INK,
                   lw=RING_LW * PX, zorder=4.15)


def open_axis(vals):
    """Log-axis range and ticks for the open-weight panel; the top tick is the top of the axis."""
    hi_needed = max(vals) * 1.03
    tops = [0.33, 0.34, 0.36, 0.38, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90, 1.00, 1.20, 1.50, 2.00]
    top = next(t for t in tops if t >= hi_needed)
    base = [0.22, 0.24, 0.26, 0.28, 0.30, 0.32] if top <= 0.36 else [0.22, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60,
                                                                    0.70, 0.80, 1.00, 1.20, 1.50]
    ticks = [t for t in base if t < top / 1.06] + [top]
    return (0.21, top), ticks


def main():
    global FONT_DIR, FONT_FILES
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data/loss_points.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "figure/loss_over_time_3panel"),
                    help="output path without extension; .png, .pdf and .svg are written")
    ap.add_argument("--font-dir", default=FONT_DIR)
    ap.add_argument("--font-files", default=",".join(FONT_FILES),
                    help="three TrueType files in --font-dir: text regular, text medium, display semibold")
    ap.add_argument("--open-ylim", default="auto")
    ap.add_argument("--open-yticks", default="")
    ap.add_argument("--rail-from", type=float, default=2026.0,
                    help="open-weight points released from this date on are labelled in the right-hand rail")
    ap.add_argument("--rail-max", type=int, default=12,
                    help="how many recent off-line checkpoints get a label (lowest loss first); the rest stay unlabelled")
    ap.add_argument("--models", choices=["frontier", "all"], default="frontier",
                    help="open-weight panel: the line plus frontier models' checkpoints, or every scored checkpoint")
    ap.add_argument("--post", choices=["show", "hide"], default="show",
                    help="open models with post-trained weights only: hollow context markers, or left out")
    ap.add_argument("--post-labels", type=int, default=99, help="label only this many of them, lowest loss first")
    ap.add_argument("--offscale", type=float, default=1.08,
                    help="leave out off-line points whose loss is above this multiple of the line's highest point")
    ap.add_argument("--footer", default=FOOTER)
    ap.add_argument("--footer2", default="", help="right-hand footer; the default depends on --post")
    ap.add_argument("--credit", default=CREDIT, help="last line of the image: who made it and what it is not")
    ap.add_argument("--note", default="Public GitHub code, bits per byte. Not the labs’ scale.")
    ap.add_argument("--png-dpi", type=int, default=200)
    ap.add_argument("--manual-json", default="",
                    help='hand placements for open-weight labels, e.g. {"Qwen2 72B": [44, -52, "left", true]}; '
                         "merged over OPEN_MANUAL")
    ap.add_argument("--dump-px", action="store_true", help="print the design-pixel position of every open-weight point")
    ap.add_argument("--no-merge", action="store_true", help="do not join the labels of near-coincident markers")
    a = ap.parse_args()
    FONT_DIR, FONT_FILES = a.font_dir, a.font_files.split(",")
    if not a.footer2:
        a.footer2 = FOOTER2 + (FOOTER2_RINGS if a.post != "hide" else ".")
    assert len(FONT_FILES) == 3, "--font-files takes three file names"

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "loss-figure",
                         "hatch.linewidth": 1.6 * PX, "axes.unicode_minus": False})
    pts = [q for q in load_points(a.data) if q["series"] != "removed"]   # left off the figure, see OFF_FIGURE in build_data.py
    if a.post == "hide":
        pts = [q for q in pts if q["series"] != "post"]
    if a.models == "frontier":
        # the open-weight panel shows the line plus the checkpoints of frontier models; the rest stay in the table
        pts = [q for q in pts if q["panel"] != "Open-weight" or q["series"] == "frontier"
               or q.get("tier") == "frontier_model"]
    # off-line open-weight points far above the start of the line would stretch the axis: leave them out
    line_top = max([q["y"] for q in pts if q["panel"] == "Open-weight" and q["series"] == "frontier"] or [1e9])
    dropped = [q for q in pts if q["panel"] == "Open-weight" and q["series"] != "frontier"
               and q["y"] > a.offscale * line_top]
    pts = [q for q in pts if q not in dropped]

    W = MARGIN + 2 * (CARD_W + CARD_GAP) + (CARD_W + GUTTER) + MARGIN
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=IVORY)
    ov = fig.add_axes([0, 0, 1, 1])
    ov.set_xlim(0, W)
    ov.set_ylim(H, 0)
    ov.axis("off")
    ov.set_zorder(5)                                # marks and labels are drawn above the panels' gridlines

    # Font sizes are fitted so that reference strings have fixed widths in design px, which keeps the layout the
    # same with any font. The first five widths were measured on the published image; the last four set the sizes
    # of the point labels, tick labels, in-panel note and right-hand footer.
    def fit(role, text, width_px, start_px):
        return fp(role, fit_size(fig, ov, text, role, width_px, start_px))
    fonts = {
        "title": fit("medium", "Pretraining loss over time", 396.6, 33),
        "card": fit("display", "Anthropic", 205.8, 45),
        "legend": fit("regular", "Released, lowest loss so far", 275.0, 21),
        "axis": fit("regular", "Date", 45.9, 19.5),
        "footer": fit("regular", "Datasets and units differ, so heights are not comparable between OpenAI and "
                                 "Anthropic", 956.6, 23),
        "label": fit("regular", "DeepSeek V4.1 Flash 1017", 241.0, 20),
        "tick": fit("regular", "2026", 48.0, 20),
        "note": fit("regular", "Public GitHub code, bits per byte. Not the labs’ scale.", 441.1, 18),
        "footer2": fit("regular", "Anthropic and OpenAI: their own codebases, as published by Anthropic, 4 Dec 2026.",
                       822.3, 21),
    }

    by_label = {q["label"]: q for q in pts if q["panel"] == "Open-weight"}
    for carrier, other, text in ([] if a.no_merge else OPEN_MERGE):
        if carrier in by_label and other in by_label:
            by_label[carrier]["label"] = text
            by_label[other]["nolabel"] = True
    manual_labels = dict(OPEN_MANUAL)
    if a.manual_json:
        manual_labels.update({k: tuple(v) for k, v in json.loads(a.manual_json).items()})
    xlim, xticks = (2022, 2027.5), [2022, 2023, 2024, 2025, 2026, 2027]
    if a.open_ylim == "auto":
        open_ylim, open_yticks = open_axis([q["y"] for q in pts if q["panel"] == "Open-weight"])
    else:
        open_ylim = tuple(float(v) for v in a.open_ylim.split(","))
        open_yticks = [float(v) for v in a.open_yticks.split(",")]
    panels = [
        dict(key="Anthropic", title="Anthropic", xlim=xlim, xticks=xticks, ylim=(0.21, 0.32),
             yticks=[0.22, 0.24, 0.26, 0.28, 0.30, 0.32], xlabel="Date",
             ylabel="Loss on Anthropic’s codebase (log scale)", line=CLAY, dot=CLAY, hatch_fill=CLAY,
             legend=[("frontier", "Released, lowest loss so far"), ("other", "Other released models"),
                     ("internal", "Internal models")]),
        dict(key="OpenAI", title="OpenAI", xlim=xlim, xticks=xticks, ylim=(0.70, 1.00),
             yticks=[0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00], xlabel="Release or evaluation date",
             ylabel="Loss on OpenAI’s codebase (log scale)", line=OAI_LINE, dot=OAI_DOT, hatch_fill=OAI_DOT,
             legend=[("frontier", "Released models"), ("internal", "Unreleased internal model")]),
        dict(key="Open-weight", title="Frontier open-weight models", xlim=xlim, xticks=xticks, ylim=open_ylim,
             yticks=open_yticks, xlabel="Date the weights were released",
             ylabel="Loss on public GitHub code, bits per byte (log scale)", line=OPEN_BLUE, dot=OPEN_BLUE,
             hatch_fill=OPEN_BLUE, rail_from=a.rail_from, card_w=CARD_W + GUTTER, post_labels=a.post_labels,
             rail_max=a.rail_max, manual_labels=manual_labels, rail_only=OPEN_RAIL_ONLY,
             note=a.note,
             legend=[("frontier", "Pretrain checkpoint, lowest loss so far"), ("other", "Other pretrain checkpoints")]
                    + ([("post", "Post-trained weights only")] if a.post != "hide" else [])),
    ]

    ov.text(MARGIN + 2, 75, "Pretraining loss over time", fontproperties=fonts["title"], color=GRAY600,
            ha="left", va="baseline", zorder=5)
    report, left = {}, MARGIN
    for cfg in panels:
        p = Panel(fig, ov, left, cfg, [q for q in pts if q["panel"] == cfg["key"]], fonts, W)
        p.chrome()
        p.marks()
        report[cfg["key"]] = dict(skipped=p.labels(), legend_right=p.legend_right, card_right=left + p.card_w,
                                  rail=getattr(p, "rail_score", None))
        if a.dump_px and cfg["key"] == "Open-weight":
            for q in sorted(p.pts, key=lambda q: q["x"]):
                print("   px %-26s %-8s x %7.1f  y %6.1f   (%s, %.4f)" % (
                    q["label"], q["series"], q["px"][0], q["px"][1], q["date_iso"], q["y"]))
        left += p.card_w + CARD_GAP

    ov.text(MARGIN + 2, 1001, a.footer, fontproperties=fonts["footer"], color=GRAY600, ha="left",
            va="baseline", zorder=5)
    if a.footer2:
        ov.text(W - MARGIN, 1001, a.footer2, fontproperties=fonts["footer2"], color=GRAY600, ha="right",
                va="baseline", zorder=5)
    if a.credit:
        ov.text(MARGIN + 2, 1038, a.credit, fontproperties=fonts["footer2"], color=GRAY600, ha="left",
                va="baseline", zorder=5)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    # no timestamps in the files, so that re-running gives the same bytes with the same library versions
    fig.savefig(a.out + ".png", dpi=a.png_dpi, facecolor=IVORY)
    fig.savefig(a.out + ".pdf", facecolor=IVORY, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(a.out + ".svg", facecolor=IVORY, metadata={"Date": None})
    for k, v in report.items():
        print("%-12s unlabeled: %s | legend ends at %.0f px, card ends at %.0f%s" % (
            k, v["skipped"] or "none", v["legend_right"], v["card_right"],
            "" if not v["rail"] else " | rail: %d marks or lines touched, %d crossings, %d close runs" % v["rail"][:3]))
    if dropped:
        print("left out as off scale:", ", ".join("%s (%.3f)" % (q["label"], q["y"]) for q in dropped))
    print("open-weight axis %s ticks %s" % (open_ylim, open_yticks))
    print("canvas %d x %d design px; saved %s.png/.pdf/.svg" % (W, H, os.path.relpath(a.out)))


if __name__ == "__main__":
    main()
