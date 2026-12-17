"""Draws every figure in ../figures except the screenshots.  Run:  python make_figures.py

Accuracy numbers are copied from the paper (Tables 1 and H.4). Everything else is
computed by cope_core.py.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from cope_core import decode_p_frame, encode_p_frame, token_budget, M, N

OUT = Path(__file__).resolve().parent.parent / "figures"
INK, MUTE, LINE = "#1c1c1a", "#6b6b66", "#d9d9d2"
BLUE, ORANGE, GRAY, RED = "#2b6cb0", "#d9822b", "#8a8a84", "#c0392b"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 12,
                     "text.color": INK, "axes.edgecolor": LINE, "axes.labelcolor": MUTE,
                     "xtick.color": MUTE, "ytick.color": MUTE, "figure.facecolor": "white"})


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=(0, w), ylim=(0, h)); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, sub="", color=LINE, fill="white", size=12.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.09",
                                fc=fill, ec=color, lw=1.6))
    ax.text(x + w / 2, y + h / 2 + (0.14 if sub else 0), title, ha="center", va="center",
            fontsize=size, fontweight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.17, sub, ha="center", va="center", fontsize=10, color=MUTE)


def arrow(ax, x0, y0, x1, y1, color=MUTE):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5,
                                                      shrinkA=2, shrinkB=2))


def pipeline():
    fig, ax = canvas(12.4, 5.6)
    ax.text(0, 5.3, "Standard VideoLM (LLaVA-Video)", fontsize=14, fontweight="bold")
    box(ax, 0, 4.0, 2.1, 0.9, "Compressed video")
    box(ax, 2.8, 4.0, 2.5, 0.9, "Decode to images", "a fixed 64 frames")
    box(ax, 6.0, 4.0, 2.7, 0.9, "Vision encoder", "runs on every frame", BLUE)
    box(ax, 9.4, 4.0, 1.5, 0.9, "64 × 196", "tokens", BLUE, "#eaf1f9")
    box(ax, 11.4, 4.0, 1.0, 0.9, "LLM")
    for a, b in ((2.1, 2.8), (5.3, 6.0), (8.7, 9.4), (10.9, 11.4)):
        arrow(ax, a, 4.45, b, 4.45)
    ax.plot([0, 12.4], [3.55, 3.55], color=LINE, lw=1)
    ax.text(0, 3.1, "CoPE-VideoLM", fontsize=14, fontweight="bold")
    box(ax, 0, 0.95, 2.1, 0.9, "Compressed video", "kept as it is stored")
    box(ax, 2.8, 1.75, 2.5, 0.9, "I-frame", "full image", BLUE)
    box(ax, 2.8, 0.15, 2.5, 0.9, "P-frames", "motion vectors + residuals", ORANGE)
    box(ax, 6.0, 1.75, 2.7, 0.9, "Vision encoder", "same one, I-frames only", BLUE)
    box(ax, 6.0, 0.15, 2.7, 0.9, "Δ-Encoder", "the new part", ORANGE, "#fdf3e8")
    box(ax, 9.4, 1.75, 1.5, 0.9, "196", "tokens", BLUE, "#eaf1f9")
    box(ax, 9.4, 0.15, 1.5, 0.9, "8", "tokens each", ORANGE, "#fdf3e8")
    box(ax, 11.4, 0.95, 1.0, 0.9, "LLM", "unchanged")
    arrow(ax, 2.1, 1.5, 2.8, 2.15); arrow(ax, 2.1, 1.3, 2.8, 0.65)
    for y in (2.2, 0.6):
        arrow(ax, 5.3, y, 6.0, y); arrow(ax, 8.7, y, 9.4, y)
    arrow(ax, 10.9, 2.1, 11.4, 1.6); arrow(ax, 10.9, 0.7, 11.4, 1.2)
    save(fig, "pipeline.png")


def delta_encoder():
    fig, ax = canvas(12.6, 3.7)
    rows = ((2.35, "Motion vectors", "where things moved", "MLP", "on 16×16 patches", "4 motion tokens"),
            (0.75, "Residual", "what is left to correct", "ResNet-18", "to the same grid", "4 residual tokens"))
    for y, a, a2, b, b2, c in rows:
        box(ax, 0, y, 2.3, 0.95, a, a2, ORANGE)
        box(ax, 3.0, y, 2.1, 0.95, b, b2)
        box(ax, 5.8, y, 2.9, 0.95, "4-layer transformer", "grid + 4 learned queries")
        box(ax, 9.4, y, 1.9, 0.95, c, "", ORANGE, "#fdf3e8", 11.5)
        for p, q in ((2.3, 3.0), (5.1, 5.8), (8.7, 9.4)):
            arrow(ax, p, y + .475, q, y + .475)
    box(ax, 11.75, 1.55, 0.85, 0.95, "8", "Δ-tokens", ORANGE, "#fdf3e8", 16)
    arrow(ax, 11.3, 2.75, 11.75, 2.25); arrow(ax, 11.3, 1.3, 11.75, 1.8)
    ax.text(0, 0.15, "The queries sit in the same sequence as the grid features, so ordinary self-attention lets "
            "them read the whole frame. Only the 4 query outputs are kept.", fontsize=11, color=MUTE)
    save(fig, "delta_encoder.png")


def one_group():
    fig, ax = plt.subplots(figsize=(12, 2.9))
    for i in range(8):
        ax.barh(1, M - 6, left=i * M, color=BLUE, height=.5)
        ax.text(i * M + M / 2 - 3, 1, "196", ha="center", va="center", color="white", fontsize=12)
    ax.barh(0, M - 6, color=BLUE, height=.5); ax.text(M / 2 - 3, 0, "196", ha="center", va="center", color="white")
    for i in range(7):
        ax.barh(0, N - 2.5, left=M + i * N, color=ORANGE, height=.5)
    ax.text(M + 7 * N + 14, 0, "+ 7 × 8  =  252 tokens", va="center", fontsize=13, fontweight="bold")
    ax.text(8 * M + 8, 1, "= 1,568", va="center", fontsize=13, fontweight="bold")
    ax.set_yticks([1, 0], ["One full image\nper second", "CoPE"], fontsize=12, color=INK)
    ax.set(xlim=(0, 8 * M + 160), ylim=(-.75, 1.55)); ax.set_xticks([]); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.text(0, -.62, "■", color=BLUE, fontsize=12); ax.text(24, -.62, "I-frame (full image)", fontsize=11, color=MUTE)
    ax.text(330, -.62, "■", color=ORANGE, fontsize=12); ax.text(354, -.62, "P-frame (motion + residual)", fontsize=11, color=MUTE)
    ax.set_title("One 8-second group, widths proportional to tokens", loc="left", fontsize=14, fontweight="bold")
    save(fig, "one_group.png")


def codec_example():
    """A real run of our toy codec on a drawn scene."""
    size = 160
    y, x = np.mgrid[0:size, 0:size]
    rng = np.random.default_rng(3)
    back = 150 + 22 * np.sin(x / 13) + 18 * np.cos(y / 17) + rng.integers(-9, 10, (size, size))
    def frame(cx, cy, light):
        f = back + light
        ball = (x - cx) ** 2 + (y - cy) ** 2 < 26 ** 2
        f[ball] = (70 + 25 * np.sin((x - cx) / 4) * np.cos((y - cy) / 5))[ball]
        return f.round().astype(int)
    prev, cur = frame(60, 90, 0), frame(67, 84, 4)
    tau, delta = encode_p_frame(prev, cur, search=9)
    moved, rebuilt = decode_p_frame(prev, tau, 0), decode_p_frame(prev, tau, delta)
    assert np.array_equal(rebuilt, cur)
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.5))
    kw = dict(cmap="gray", vmin=20, vmax=215)
    axes[0].imshow(prev, **kw); axes[0].set_title("Previous frame")
    axes[1].imshow(np.full_like(prev, 245), cmap="gray", vmin=0, vmax=255)
    c = np.arange(8, size, 16); v = tau[np.ix_(c, c)]
    still = (v == 0).all(-1); gx, gy = np.meshgrid(c, c)
    axes[1].scatter(gx[still], gy[still], s=5, color=GRAY)
    axes[1].quiver(gx[~still], gy[~still], v[..., 1][~still], v[..., 0][~still], color=ORANGE, angles="xy",
                   scale_units="xy", scale=.55, width=.011)
    axes[1].set_title("Motion vectors  τ")
    axes[2].imshow(moved, **kw); axes[2].set_title("Previous frame, moved")
    axes[3].imshow(delta, cmap="RdBu_r", vmin=-90, vmax=90); axes[3].set_title("Residual  δ")
    axes[4].imshow(rebuilt, **kw); axes[4].set_title("Moved + residual = next frame")
    for a in axes:
        a.set(xticks=[], yticks=[], xlim=(0, size), ylim=(size, 0))
    fig.tight_layout(); save(fig, "codec_example.png")


def cost_vs_length():
    t = np.unique(np.concatenate([np.arange(1, 64), np.arange(64, 1201, 8)]))
    b = [token_budget(int(s)) for s in t]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(t / 60, [v["dense"] for v in b], color=RED, lw=2, ls=(0, (5, 2)))
    ax.plot(t / 60, [v["standard"] for v in b], color=GRAY, lw=2.4)
    ax.plot(t / 60, [v["cope"] for v in b], color=BLUE, lw=2.4)
    ax.axhline(32768, color=INK, lw=1, ls=":")
    ax.text(20, 33500, "32K context window", ha="right", fontsize=11, color=MUTE)
    ax.text(3.7, 37000, "Full image every second", color=INK, fontsize=12)
    ax.text(20.2, 12544, "Standard, 64 frames\n12,544", va="center", fontsize=11.5)
    ax.text(20.2, 17300, "CoPE, 1 keyframe/group\n16,128", va="center", fontsize=11.5)
    ax.annotate("CoPE passes the baseline\nat about 6.6 minutes", (6.6, 12544), (7.4, 4200), fontsize=11, color=MUTE,
                arrowprops=dict(arrowstyle="-", color=MUTE))
    ax.set(xlim=(0, 20), ylim=(0, 42000), xlabel="Video length (minutes)")
    ax.set_xticks(range(0, 21, 4))
    ax.set_yticks([0, 10000, 20000, 30000, 40000], ["0", "10K", "20K", "30K", "40K"])
    ax.grid(axis="y", color="#eeeeea"); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Visual tokens for one video", loc="left", fontsize=14, fontweight="bold")
    save(fig, "cost_vs_length.png")


def accuracy():
    data = (("PerceptionTest", (64, 72), [("LLaVA-Video, all 64 frames", "100%", 67.9, GRAY), ("CoPE, 1 keyframe", "6.9%", 65.5, BLUE),
                                          ("CoPE, 2 keyframes", "11.3%", 68.7, BLUE), ("CoPE, 4 keyframes", "20.1%", 70.3, BLUE)]),
            ("NExT-QA", (77, 85), [("LLaVA-Video, all 64 frames", "100%", 83.2, GRAY), ("CoPE, 1 keyframe", "11.2%", 78.3, BLUE),
                                   ("CoPE, 2 keyframes", "18.6%", 80.4, BLUE), ("CoPE, 4 keyframes", "33.5%", 82.1, BLUE)]))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 3.5), gridspec_kw={"wspace": .62})
    for ax, (name, lim, rows) in zip(axes, data):
        ax.axvline(rows[0][2], color=GRAY, ls=(0, (4, 3)), lw=1.3)
        for i, (label, share, v, c) in enumerate(rows):
            ax.scatter(v, -i, s=95, color=c, zorder=3); ax.text(v + .22, -i, f"{v}", va="center", fontweight="bold",
                       bbox=dict(fc="white", ec="none", pad=1), zorder=2)
        ax.set_yticks([-i for i in range(4)], [f"{r[0]}\n{r[1]} of the tokens" for r in rows], color=INK, fontsize=11)
        ax.set(xlim=lim, ylim=(-3.5, .5), xlabel="Accuracy, % (axis does not start at zero)")
        ax.grid(axis="x", color="#eeeeea"); ax.set_axisbelow(True); ax.tick_params(length=0)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.set_title(name, loc="left", fontsize=14, fontweight="bold")
    save(fig, "accuracy.png")


def gain_split():
    # LLaVA-Video, CoPE without its P-frame tokens, CoPE.  4 keyframes per group.
    rows = (("PerceptionTest", 63.6, 68.1, 70.3), ("NExT-QA", 80.5, 80.8, 82.1))
    fig, ax = plt.subplots(figsize=(11, 2.9))
    for i, (name, base, no_p, full) in enumerate(rows):
        a, b = no_p - base, full - no_p
        ax.barh(-i, a, color=GRAY, height=.5); ax.barh(-i, b - .03, left=a + .03, color=ORANGE, height=.5)
        ax.text(a / 2, -i + (0 if a > 1 else .42), f"+{a:.1f}", ha="center", va="center", fontweight="bold", color="white" if a > 1 else INK)
        ax.text(a + b / 2, -i, f"+{b:.1f}", ha="center", va="center", fontweight="bold", color=INK)
        ax.text(a + b + .1, -i, f"+{a + b:.1f} total", va="center")
    ax.set_yticks([0, -1], [r[0] for r in rows], color=INK, fontsize=12.5)
    ax.set(xlim=(0, 7.7), ylim=(-1.95, .6)); ax.set_xticks([]); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    for x, c, t in ((0, GRAY, "Still there without the P-frame tokens (extra training)"), (3.9, ORANGE, "Added by the P-frame tokens")):
        ax.text(x, -1.8, "■", color=c, fontsize=13); ax.text(x + .16, -1.8, t, fontsize=11.5, color=MUTE)
    ax.set_title("CoPE's lead over LLaVA-Video, same 4 keyframes per group (points of accuracy)", loc="left", fontsize=13.5, fontweight="bold")
    save(fig, "gain_split.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for draw in (pipeline, delta_encoder, one_group, codec_example, cost_vs_length, accuracy, gain_split):
        draw(); print("drew", draw.__name__)
