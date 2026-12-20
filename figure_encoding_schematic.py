"""Schematic of how each encoding tokenizes a template duplex and sums token vectors.

Writes paper_figures/figure_encoding_schematic.{png,pdf}. Tokens come from the repo's own
tokenizers; vector entries are random and purely illustrative (d = 8 shown instead of 32).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

from biovec.models.criss_cross_vec import generate_criss_cross_tokens
from biovec.models.duplex_vec import generate_duplex_tokens
from biovec.models.mismatch_vec import generate_mismatch_ngrams, to_mismatch_symbols
from biovec.models.naive_vec import split_ngrams

TOP, BOTTOM, N, D = "ATCGA", "TAACT", 3, 8  # bottom strand 3'->5'; C/A mismatch at position 2
MISMATCH_POS = {i for i, (a, b) in enumerate(zip(TOP, BOTTOM)) if a + b not in {"AT", "TA", "CG", "GC"}}

INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
TOKEN_FILL, TOKEN_EDGE = "#f0efec", "#c3c2b7"
MISMATCH_FILL = "#fbd3c2"  # light step of the orange categorical hue; text stays in ink
VEC_CMAP = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
rng = np.random.default_rng(7)

# x layout (data units; the axes spans 0..100 across the figure width)
X_LABEL, X_TOK, X_ARROW0, X_ARROW1, X_VEC = 0.5, 30, 63.5, 70.5, 72
CW, CELL, ROW, SUB = 1.25, 2.6, 4.2, 3.0  # char width, vector cell width, row and sub-line heights


def segments_strand(start, n):
    """(char, is_mismatch) for a single-strand window starting at `start`."""
    return [(c, start + k in MISMATCH_POS) for k, c in enumerate(TOP[start:start + n])]


def draw_token(ax, x, y, segs):
    """Rounded token box with monospace characters; mismatch characters get a tinted cell."""
    w = len(segs) * CW + 0.8
    ax.add_patch(FancyBboxPatch((x, y - 1.05), w, 2.1, boxstyle="round,pad=0,rounding_size=0.5",
                                fc=TOKEN_FILL, ec=TOKEN_EDGE, lw=0.6))
    for k, (ch, mm) in enumerate(segs):
        cx = x + 0.4 + k * CW
        if mm:
            ax.add_patch(Rectangle((cx, y - 0.85), CW, 1.7, fc=MISMATCH_FILL, ec="none"))
        ax.text(cx + CW / 2, y, ch, ha="center", va="center", family="monospace", fontsize=8.5, color=INK)
    return x + w


def draw_tokens(ax, y, tokens, prefix=None):
    x = X_TOK
    if prefix:
        ax.text(x - 0.6, y, prefix, ha="right", va="center", fontsize=7.5, color=INK_2)
    for segs in tokens:
        x = draw_token(ax, x, y, segs) + 1.0
    return x


def draw_vector(ax, x, y, values, vmax=2.5):
    for k, v in enumerate(values):
        ax.add_patch(Rectangle((x + k * CELL, y - 0.9), CELL - 0.25, 1.8,
                               fc=VEC_CMAP((np.clip(v, -vmax, vmax) + vmax) / (2 * vmax)), ec="none"))
    return x + len(values) * CELL


def arrow(ax, y0, y1=None, label=r"$\Sigma\,\varphi(\cdot)$"):
    y1 = y0 if y1 is None else y1
    ax.annotate("", xy=(X_ARROW1, y1), xytext=(X_ARROW0, y0),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, shrinkA=0, shrinkB=0))
    if label:
        ax.text((X_ARROW0 + X_ARROW1) / 2, (y0 + y1) / 2 + 0.9, label, ha="center", va="bottom",
                fontsize=7.5, color=INK_2)


def summed(n_tokens, d=D):
    return rng.normal(size=(n_tokens, d)).sum(axis=0) / np.sqrt(n_tokens)


def row_label(ax, y, title, subtitle):
    ax.text(X_LABEL, y + 0.55, title, ha="left", va="center", fontsize=8.5, color=INK, weight="bold")
    ax.text(X_LABEL, y - 0.95, subtitle, ha="left", va="center", fontsize=7, color=INK_2)


# ---- tokens from the repo's tokenizers, with per-character mismatch flags ----
naive_top = [segments_strand(i, N) for i in range(len(TOP) - N + 1)]
naive_bot = [[(c, i + k in MISMATCH_POS) for k, c in enumerate(BOTTOM[i:i + N])] for i in range(len(BOTTOM) - N + 1)]
assert ["".join(c for c, _ in t) for t in naive_top] == split_ngrams(TOP, N)
assert ["".join(c for c, _ in t) for t in naive_bot] == split_ngrams(BOTTOM, N)

cross = [[(c, i + k in MISMATCH_POS) for k in range(N) for c in TOP[i + k] + BOTTOM[i + k]]
         for i in range(len(TOP) - N + 1)]
assert ["".join(c for c, _ in t) for t in cross] == generate_criss_cross_tokens(TOP, BOTTOM, N)

duplex = [t + [("-", False)] + b for t, b in zip(naive_top, naive_bot)]
assert ["".join(c for c, _ in t) for t in duplex] == generate_duplex_tokens(TOP, BOTTOM, N)

symbols = to_mismatch_symbols(TOP, BOTTOM)
mismatch = [[(c, len(s) > 1) for s in symbols[i:i + N] for c in s] for i in range(len(symbols) - N + 1)]
assert ["".join(c for c, _ in t) for t in mismatch] == generate_mismatch_ngrams(TOP, BOTTOM, N)

protvec = [[segments_strand(p + N * i, N) for i in range((len(TOP) - p) // N)] for p in range(3)]

# ---- figure ----
fig = plt.figure(figsize=(7.0, 5.6))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(-39.5, 5)
ax.axis("off")

# Template duplex
y = 2.2
ax.text(X_LABEL, y - 1.4, "Template duplex", ha="left", va="center", fontsize=8.5, color=INK, weight="bold")
for k in range(len(TOP)):
    cx = X_TOK + 3.0 + k * 2.4
    if k in MISMATCH_POS:
        ax.add_patch(FancyBboxPatch((cx - 1.0, y - 4.0), 2.0, 5.2, boxstyle="round,pad=0,rounding_size=0.5",
                                    fc=MISMATCH_FILL, ec="none"))
    ax.text(cx, y, TOP[k], ha="center", va="center", family="monospace", fontsize=10, color=INK)
    ax.text(cx, y - 2.8, BOTTOM[k], ha="center", va="center", family="monospace", fontsize=10, color=INK)
    ax.text(cx, y - 1.4, "·" if k in MISMATCH_POS else "|", ha="center", va="center", fontsize=7, color=MUTED)
ax.text(X_TOK, y, "5'", ha="right", va="center", fontsize=7.5, color=INK_2)
ax.text(X_TOK, y - 2.8, "3'", ha="right", va="center", fontsize=7.5, color=INK_2)
end = X_TOK + 3.0 + (len(TOP) - 1) * 2.4 + 1.6
ax.text(end, y, "3'", ha="left", va="center", fontsize=7.5, color=INK_2)
ax.text(end, y - 2.8, "5'", ha="left", va="center", fontsize=7.5, color=INK_2)
ax.text(end + 4, y - 1.4, "C·A mismatch at position 2\n$n = 3$; vectors shown with $d = 8$",
        ha="left", va="center", fontsize=7, color=INK_2)
ax.plot([X_LABEL, 99.5], [-3.3, -3.3], color=TOKEN_EDGE, lw=0.6)

# Color legend for vector elements, aligned with the vector column
LEG_X0, LEG_X1, LEG_Y = X_VEC, X_VEC + D * CELL - 0.25, 1.6
ax.imshow(np.linspace(0, 1, 256)[None, :], cmap=VEC_CMAP, aspect="auto",
          extent=(LEG_X0, LEG_X1, LEG_Y - 0.6, LEG_Y + 0.6), zorder=2)
ax.add_patch(Rectangle((LEG_X0, LEG_Y - 0.6), LEG_X1 - LEG_X0, 1.2, fc="none", ec=TOKEN_EDGE, lw=0.5, zorder=3))
ax.text((LEG_X0 + LEG_X1) / 2, LEG_Y + 1.0, "vector element value", ha="center", va="bottom",
        fontsize=7, color=INK_2)
for xx, lab in [(LEG_X0, "−"), ((LEG_X0 + LEG_X1) / 2, "0"), (LEG_X1, "+")]:
    ax.text(xx, LEG_Y - 1.0, lab, ha="center", va="top", fontsize=7.5, color=INK_2)

# ProtVec: three non-overlapping frames of the top strand, one vector each
y = -6.4
row_label(ax, y - SUB, "ProtVec", "top strand only; 3 frames")
for p, frame in enumerate(protvec):
    yy = y - p * SUB
    draw_tokens(ax, yy, frame, prefix=f"$p={p}$")
    arrow(ax, yy, label=r"$\Sigma\,\varphi(\cdot)$" if p == 0 else None)
    draw_vector(ax, X_VEC, yy, summed(len(frame)))

# Baseline (Naive): each strand windowed and summed separately (d/2 each), then concatenated
y = -17.0
row_label(ax, y - SUB / 2, "Baseline (Naive)", "each strand separately; $d/2$ each")
draw_tokens(ax, y, naive_top, prefix="$S$")
draw_tokens(ax, y - SUB, naive_bot, prefix="$S'$")
vy = y - SUB / 2
arrow(ax, y, vy + 0.5)
arrow(ax, y - SUB, vy - 0.5, label=None)
x = draw_vector(ax, X_VEC, vy, summed(len(naive_top), D // 2))
draw_vector(ax, x, vy, summed(len(naive_bot), D // 2))
ax.plot([x - 0.12, x - 0.12], [vy - 1.3, vy + 1.3], color=INK, lw=0.8)
ax.text(X_VEC + D * CELL / 4, vy - 1.9, "$S$", ha="center", va="center", fontsize=7, color=INK_2)
ax.text(X_VEC + 3 * D * CELL / 4, vy - 1.9, "$S'$", ha="center", va="center", fontsize=7, color=INK_2)

# Cross-strand, Duplex-aware, Mismatch character: one token sequence per duplex
for y, title, subtitle, toks in [
    (-25.4, "Cross-strand", "paired bases interleaved", cross),
    (-31.4, "Duplex-aware", "strand $n$-grams joined by –", duplex),
    (-37.4, "Mismatch character", "mismatch = one 2-letter symbol", mismatch),
]:
    row_label(ax, y, title, subtitle)
    draw_tokens(ax, y, toks)
    arrow(ax, y)
    draw_vector(ax, X_VEC, y, summed(len(toks)))

for yy in (-14.6, -22.6, -28.4, -34.4):
    ax.plot([X_LABEL, 99.5], [yy, yy], color=TOKEN_FILL, lw=0.6)

out = Path("paper_figures")
out.mkdir(exist_ok=True)
fig.savefig(out / "figure_encoding_schematic.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(out / "figure_encoding_schematic.pdf", bbox_inches="tight", facecolor="white")
print("wrote", out / "figure_encoding_schematic.png")
