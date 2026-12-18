"""Draw the README charts from results/results.json (no numbers typed by hand).

    python scripts/make_figures.py [folder with Archivo-400/600/700.ttf]

Writes docs/eer.png and docs/phone.png.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "docs")
os.makedirs(OUT, exist_ok=True)

PAPER, INK, MUTED, GRID = "#f5f3ee", "#1e1f1c", "#6b6a63", "#dcd8ce"
CONTEXT = "#b3aea2"  # baseline: grey, context only
BLUE, ORANGE = "#257de0", "#f47230"       # categorical slots 1 and 2

family = "sans-serif"
if len(sys.argv) > 1:
    for w in (400, 600, 700):
        p = os.path.join(sys.argv[1], f"Archivo-{w}.ttf")
        if os.path.exists(p):
            font_manager.fontManager.addfont(p)
    family = "Archivo"
plt.rcParams.update({"font.family": family, "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID})

R = json.load(open(os.path.join(ROOT, "results", "results.json")))


def ov(model, test):
    return R[model]["tests"][test]["overall"]


def frame(ax):
    ax.set_facecolor(PAPER)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def title(fig, main, sub):
    fig.text(0.025, 0.93, main, fontsize=14, fontweight=700, va="top")
    fig.text(0.025, 0.835, sub, fontsize=9.5, color=MUTED, va="top")


# ---------- 1: equal error rate, baseline vs Voice Guard ----------
tests = [("asv19_eval", "Lab fakes, mostly new systems\nASVspoof 2019 · 24,000 clips"),
         ("asv5", "Newer systems incl. voice cloning\nASVspoof 5 · 12,159 clips"),
         ("itw", "Real deepfakes posted online\nIn-the-Wild · 6,000 clips")]
fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
fig.patch.set_facecolor(PAPER)
frame(ax)
h = 0.32
for i, (key, label) in enumerate(tests):
    y = len(tests) - 1 - i
    b, v = 100 * ov("baseline_lfcc", key)["eer"], 100 * ov("ssl_phone", key)["eer"]
    ax.barh(y + h / 2 + 0.02, b, height=h, color=CONTEXT)
    ax.barh(y - h / 2 - 0.02, v, height=h, color=BLUE)
    ax.text(b + 0.8, y + h / 2 + 0.02, f"{b:.1f}%", va="center", fontsize=9, color=MUTED)
    ax.text(v + 0.8, y - h / 2 - 0.02, f"{v:.1f}%", va="center", fontsize=9, fontweight=700, color=INK)
ax.set_yticks(range(len(tests)))
ax.set_yticklabels([t[1] for t in tests][::-1], fontsize=9, linespacing=1.4)
ax.set_xlim(0, 65)
ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
ax.set_xticklabels([f"{x}%" for x in ax.get_xticks()], fontsize=8.5)
ax.axvline(50, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
ax.text(50.6, len(tests) - 0.55, "coin flip", fontsize=8.5, color=MUTED, va="center")
# legend
lx = 0.62
fig.patches.append(plt.Rectangle((lx, 0.735), 0.014, 0.03, color=BLUE, transform=fig.transFigure))
fig.text(lx + 0.02, 0.75, "Voice Guard", fontsize=9, va="center")
fig.patches.append(plt.Rectangle((lx + 0.15, 0.735), 0.014, 0.03, color=CONTEXT, transform=fig.transFigure))
fig.text(lx + 0.17, 0.75, "Simple baseline (LFCC)", fontsize=9, va="center", color=MUTED)
title(fig, "Error rate on audio it never trained on",
      "Equal error rate, lower is better. Every test set scored once, after all settings were fixed.")
fig.subplots_adjust(left=0.33, right=0.97, top=0.7, bottom=0.1)
fig.savefig(os.path.join(OUT, "eer.png"), facecolor=PAPER)
plt.close(fig)

# ---------- 2: phone audio, fakes caught vs real voices flagged ----------
conds = [("clean", "Clean recording"), ("landline", "Landline"), ("mobile", "Mobile call"),
         ("mobile_noisy", "Noisy mobile call")]
fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
fig.patch.set_facecolor(PAPER)
frame(ax)
for i, (key, label) in enumerate(conds):
    y = len(conds) - 1 - i
    o = ov("ssl_phone", f"itw_sub:{key}")
    c, f = 100 * o["fakes_caught"], 100 * o["reals_flagged"]
    ax.barh(y + h / 2 + 0.02, c, height=h, color=BLUE)
    ax.barh(y - h / 2 - 0.02, max(f, 0.4), height=h, color=ORANGE)
    ax.text(c + 1.2, y + h / 2 + 0.02, f"{c:.0f}%", va="center", fontsize=9, fontweight=700)
    ax.text(max(f, 0.4) + 1.2, y - h / 2 - 0.02, f"{f:.0f}%", va="center", fontsize=9)
ax.set_yticks(range(len(conds)))
ax.set_yticklabels([c[1] for c in conds][::-1], fontsize=9.5)
ax.set_xlim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xticklabels([f"{x}%" for x in ax.get_xticks()], fontsize=8.5)
lx = 0.55
fig.patches.append(plt.Rectangle((lx, 0.735), 0.014, 0.03, color=BLUE, transform=fig.transFigure))
fig.text(lx + 0.02, 0.75, "Fakes caught", fontsize=9, va="center")
fig.patches.append(plt.Rectangle((lx + 0.15, 0.735), 0.014, 0.03, color=ORANGE, transform=fig.transFigure))
fig.text(lx + 0.17, 0.75, "Real voices wrongly flagged", fontsize=9, va="center")
title(fig, "Through a phone line it stays careful, but misses more fakes",
      "Real deepfakes posted online (In-the-Wild, 2,000 clips) sent through simulated phone codecs.")
fig.subplots_adjust(left=0.22, right=0.97, top=0.7, bottom=0.1)
fig.savefig(os.path.join(OUT, "phone.png"), facecolor=PAPER)
plt.close(fig)
print("wrote docs/eer.png, docs/phone.png")
