"""Render a clean, minimal editorial benchmark comparison table PNG for Blot-PII."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle


def render_benchmarks(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Warm parchment + calm sage highlight palette (editorial minimal)
    BG = "#FAF9F5"
    HEADER_BG = "#F3F1EA"
    BLOT_HEADER_BG = "#D7E1CC"
    BLOT_CELL_BG = "#E9EFE3"
    BLOT_ACCENT = "#486B3E"
    BORDER = "#E5E2D8"
    TEXT_PRIMARY = "#191918"
    TEXT_MUTED = "#6E6B63"
    TEXT_BLOT = "#1A2E14"
    PILL_BG = "#EFECE4"
    PILL_ACTIVE_BG = "#FFFFFF"

    columns = [
        "Blot-PII",
        "OpenAI\nPrivacy Filter",
        "Perplexity\nPII-Tracer",
        "OpenMed",
        "Fastino\nGLiNER2",
        "NVIDIA\nGLiNER-PII",
    ]

    # Each cell: (value_str, subtle_note, is_row_best)
    # Strict discipline: ONE clean number per cell; short plain-English note only when clarifying a variant/policy.
    rows = [
        (
            "Multilingual PII masking",
            "PIIMB (Avg F2 ↑)",
            [
                ("84.2%", "Broad policy", True),
                ("66.2%", "", False),
                ("–", "", False),
                ("83.6%", "v2", False),
                ("80.0%", "", False),
                ("79.9%", "", False),
            ],
        ),
        (
            "Public-entity false alarms",
            "PII-Zero (False-alarm rate ↓)",
            [
                ("45.0%", "", True),
                ("77.6%", "", False),
                ("92.0%", "", False),
                ("98.1%", "v2", False),
                ("94.2%", "", False),
                ("96.1%", "", False),
            ],
        ),
        (
            "Structured & enterprise",
            "ScienceSoft PIIBench (Avg F1 ↑)",
            [
                ("86.7%", "Broad policy", True),
                ("51.8%", "", False),
                ("–", "", False),
                ("66.0%", "Large", False),
                ("–", "", False),
                ("75.3%", "", False),
            ],
        ),
        (
            "Long enterprise documents",
            "RedactionBench (R-Score ↑)",
            [
                ("61.0%", "", True),
                ("53.3%", "", False),
                ("60.1%", "", False),
                ("38.1%", "Large", False),
                ("44.5%", "", False),
                ("33.9%", "", False),
            ],
        ),
        (
            "Legal & medical NER",
            "SPY (Exact Span F1 ↑)",
            [
                ("63.8%", "", True),
                ("38.0%", "", False),
                ("–", "", False),
                ("–", "", False),
                ("47.7%", "", False),
                ("40.0%", "", False),
            ],
        ),
        (
            "Chinese formal & chat",
            "PIIBench-ZH (Exact Span F1 ↑)",
            [
                ("94.5%", "", True),
                ("56.2%", "", False),
                ("–", "", False),
                ("–", "", False),
                ("46.1%", "", False),
                ("18.6%", "", False),
            ],
        ),
        (
            "Multilingual synthetic PII",
            "ai4privacy-300k (Token F1 ↑)",
            [
                ("90.2%", "", False),
                ("96.0%", "", True),
                ("–", "", False),
                ("–", "", False),
                ("–", "", False),
                ("–", "", False),
            ],
        ),
        (
            "Codebase secrets",
            "CredData (Span F1 ↑)",
            [
                ("38.3%", "", False),
                ("52.9%", "", True),
                ("–", "", False),
                ("–", "", False),
                ("–", "", False),
                ("–", "", False),
            ],
        ),
    ]

    fig_w = 13.8
    header_h = 0.88
    row_h = 0.84
    top_pad = 0.96
    bot_pad = 0.56
    fig_h = top_pad + header_h + len(rows) * row_h + bot_pad

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=240, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")

    plt.rcParams["font.family"] = "DejaVu Sans"

    left_x = 0.48
    right_x = fig_w - 0.48
    table_w = right_x - left_x

    # Quiet top pill bar (matching reference aesthetic)
    pill_box = FancyBboxPatch(
        (left_x, fig_h - 0.72),
        4.35,
        0.44,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=PILL_BG,
        edgecolor=BORDER,
        linewidth=0.85,
    )
    ax.add_patch(pill_box)

    active_pill = FancyBboxPatch(
        (left_x + 0.04, fig_h - 0.68),
        1.48,
        0.36,
        boxstyle="round,pad=0.01,rounding_size=0.08",
        facecolor=PILL_ACTIVE_BG,
        edgecolor="#DFDBD0",
        linewidth=0.75,
    )
    ax.add_patch(active_pill)

    ax.text(
        left_x + 0.78,
        fig_h - 0.50,
        "Blot-PII",
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    ax.text(
        left_x + 2.90,
        fig_h - 0.50,
        "607M  ·  Apache 2.0",
        ha="center",
        va="center",
        fontsize=9.4,
        color=TEXT_MUTED,
    )

    ax.text(
        right_x,
        fig_h - 0.50,
        "Pure neural inference · Default thresholds",
        ha="right",
        va="center",
        fontsize=9.2,
        color=TEXT_MUTED,
    )

    table_top = fig_h - top_pad
    table_bottom = table_top - header_h - len(rows) * row_h

    # Balanced column proportions
    col_widths = [3.40, 1.66, 1.66, 1.56, 1.48, 1.54, 1.54]
    scale = table_w / sum(col_widths)
    col_widths = [w * scale for w in col_widths]
    col_x = [left_x]
    for w in col_widths:
        col_x.append(col_x[-1] + w)

    # Outer white card (also used as clip path for crisp rounded corners)
    outer_clip = FancyBboxPatch(
        (left_x, table_bottom),
        table_w,
        table_top - table_bottom,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor="#FFFFFF",
        edgecolor="none",
        zorder=1,
    )
    ax.add_patch(outer_clip)

    # Header strip (clipped to outer rounded card)
    hdr_rect = Rectangle(
        (left_x, table_top - header_h),
        table_w,
        header_h,
        facecolor=HEADER_BG,
        edgecolor="none",
        zorder=2,
    )
    hdr_rect.set_clip_path(outer_clip)
    ax.add_patch(hdr_rect)

    # Highlight Blot-PII column
    bx0, bw = col_x[1], col_widths[1]
    for r in (
        Rectangle((bx0, table_top - header_h), bw, header_h, facecolor=BLOT_HEADER_BG, edgecolor="none", zorder=3),
        Rectangle((bx0, table_bottom), bw, table_top - header_h - table_bottom, facecolor=BLOT_CELL_BG, edgecolor="none", zorder=2),
        Rectangle((bx0, table_top - 0.045), bw, 0.045, facecolor=BLOT_ACCENT, edgecolor="none", zorder=5),
    ):
        r.set_clip_path(outer_clip)
        ax.add_patch(r)

    # Header titles (clean model names only)
    for ci, cname in enumerate(columns, start=1):
        x_pad = col_x[ci] + 0.20
        is_blot = ci == 1
        ax.text(
            x_pad,
            table_top - header_h * 0.50,
            cname,
            ha="left",
            va="center",
            fontsize=11.0 if is_blot else 10.2,
            fontweight="bold",
            color=TEXT_BLOT if is_blot else TEXT_PRIMARY,
            linespacing=1.22,
            zorder=6,
        )

    # Horizontal & vertical dividers
    for r_i in range(len(rows) + 1):
        y = table_top - header_h - r_i * row_h
        ax.plot([left_x, right_x], [y, y], color=BORDER, linewidth=0.9, zorder=4)
    for c_i in range(1, len(col_x) - 1):
        x = col_x[c_i]
        ax.plot([x, x], [table_bottom, table_top], color=BORDER, linewidth=0.85, zorder=4)

    # Crisp outer border
    ax.add_patch(
        FancyBboxPatch(
            (left_x, table_bottom),
            table_w,
            table_top - table_bottom,
            boxstyle="round,pad=0.0,rounding_size=0.14",
            facecolor="none",
            edgecolor=BORDER,
            linewidth=1.1,
            zorder=7,
        )
    )

    # Rows
    for ri, (title, subtitle, vals) in enumerate(rows):
        y_top = table_top - header_h - ri * row_h
        y_hi = y_top - 0.30
        y_lo = y_top - 0.57

        ax.text(
            col_x[0] + 0.24,
            y_hi,
            title,
            ha="left",
            va="center",
            fontsize=10.6,
            fontweight="bold",
            color=TEXT_PRIMARY,
            zorder=6,
        )
        ax.text(
            col_x[0] + 0.24,
            y_lo,
            subtitle,
            ha="left",
            va="center",
            fontsize=8.8,
            color=TEXT_MUTED,
            zorder=6,
        )

        for ci, (v_str, note, is_best) in enumerate(vals, start=1):
            x_pad = col_x[ci] + 0.20
            is_blot = ci == 1
            if v_str == "–":
                fg = TEXT_MUTED
            elif is_blot and is_best:
                fg = TEXT_BLOT
            else:
                fg = TEXT_PRIMARY

            # Align all scores on the same top baseline across each row (matching editorial reference)
            y_val = y_hi

            ax.text(
                x_pad,
                y_val,
                v_str,
                ha="left",
                va="center",
                fontsize=11.2 if is_best else 10.6,
                fontweight="bold" if is_best else "normal",
                color=fg,
                zorder=6,
            )
            if note:
                ax.text(
                    x_pad,
                    y_lo,
                    note,
                    ha="left",
                    va="center",
                    fontsize=8.3,
                    color=BLOT_ACCENT if is_blot else TEXT_MUTED,
                    zorder=6,
                )

    # Single calm footnote line
    ax.text(
        left_x + 0.04,
        table_bottom - 0.28,
        "Bold = top score per row (lower is better on PII-Zero). "
        "Broad policy matches benchmarks that annotate organizations and public entities.",
        ha="left",
        va="center",
        fontsize=8.3,
        color=TEXT_MUTED,
    )

    fig.savefig(str(out_path), dpi=240, facecolor=BG)
    plt.close(fig)
    print(f"Rendered clean editorial benchmark card -> {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    render_benchmarks(Path("assets/benchmarks.png"))
