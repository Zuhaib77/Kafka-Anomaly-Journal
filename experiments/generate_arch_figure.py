"""
Generate the system architecture block diagram for the IEEE paper.
Output: results/figures/system_architecture.pdf
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUTPUT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "results", "figures", "system_architecture.pdf"
)

C_FACE  = "#F3F3F3"
C_KAFKA = "#DDE9F5"
C_EDGE  = "#333333"
C_DIM   = "#666666"
C_DASH  = "#999999"


def solid_box(ax, cx, cy, bw, bh, label, fill=C_FACE):
    r = patches.FancyBboxPatch(
        (cx - bw / 2, cy - bh / 2), bw, bh,
        boxstyle="round,pad=0,rounding_size=0.012",
        linewidth=0.8, edgecolor=C_EDGE, facecolor=fill, zorder=3,
    )
    ax.add_patch(r)
    ax.text(cx, cy, label, ha="center", va="center",
            fontsize=6.5, fontweight="bold", linespacing=1.35, zorder=4)


def horiz_arrow(ax, x0, x1, y):
    """Solid filled arrow patch — avoids annotate head-length overflow."""
    dx = x1 - x0
    hw = 0.062   # head width
    hl = 0.022   # head length (kept < dx)
    ax.add_patch(patches.FancyArrow(
        x0, y, dx, 0,
        width=0.008, head_width=hw, head_length=hl,
        length_includes_head=True,
        color=C_EDGE, zorder=2,
    ))


def main():
    fig, ax = plt.subplots(figsize=(3.5, 1.55))
    ax.set_xlim(0.00, 1.00)
    ax.set_ylim(0.00, 1.00)
    ax.axis("off")

    # ── Geometry ──────────────────────────────────────────────────────────────
    BW  = 0.145    # box width  (0.145 × 3.5" = 0.508")
    BH  = 0.34     # box height (0.34  × 1.55" = 0.527")
    RY  = 0.62
    PAD = 0.018    # gap between box edge and arrow tip

    # Evenly distribute 5 boxes across [0.025, 0.975]
    SP  = (0.95 - 5 * BW) / 4      # inter-box spacing ≈ 0.069
    XS  = [0.025 + BW / 2 + i * (BW + SP) for i in range(5)]

    labels = [
        ("IIoT\nSensors",        C_FACE),
        ("Kafka KRaft\nCluster",  C_KAFKA),
        ("Feature\nExtractor",   C_FACE),
        ("Anomaly\nDetector",    C_FACE),
        ("Output\nTopic",        C_FACE),
    ]

    for (lbl, fill), cx in zip(labels, XS):
        solid_box(ax, cx, RY, BW, BH, lbl, fill)

    for i in range(len(XS) - 1):
        x0 = XS[i] + BW / 2 + PAD
        x1 = XS[i + 1] - BW / 2 - PAD
        horiz_arrow(ax, x0, x1, RY)

    # ── Kafka cluster boundary ─────────────────────────────────────────────────
    kx = XS[1]
    ax.add_patch(patches.FancyBboxPatch(
        (kx - BW / 2 - 0.014, RY - BH / 2 - 0.014),
        BW + 0.028, BH + 0.028,
        boxstyle="round,pad=0,rounding_size=0.020",
        linewidth=0.55, edgecolor=C_DASH,
        facecolor="none", linestyle="--", zorder=1,
    ))

    # Annotations (non-overlapping y positions)
    ax.text(kx, RY + BH / 2 + 0.055,
            "KRaft (no ZooKeeper)",
            ha="center", va="bottom", fontsize=5.0, color=C_DIM, style="italic")

    ax.text(kx, RY - BH / 2 - 0.055,
            "topic: iiot-sensor-windows  ·  3 partitions, RF=3",
            ha="center", va="top", fontsize=4.5, color=C_DIM, style="italic")

    # ── Sub-labels inside boxes ───────────────────────────────────────────────
    for (lbl, sub, cx) in [
        (None, "11 stats/ch.",  XS[2]),
        (None, "score > label", XS[3]),
        (None, "3 brokers",     XS[1]),
    ]:
        ax.text(cx, RY - BH / 2 + 0.045, sub,
                ha="center", va="bottom",
                fontsize=4.8, color=C_DIM, zorder=4)

    fig.tight_layout(pad=0.05)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    fig.savefig(OUTPUT_PATH, format="pdf", bbox_inches="tight", dpi=300)
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
