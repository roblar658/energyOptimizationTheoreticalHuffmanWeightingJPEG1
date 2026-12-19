"""
Høykontrast fargetemaer (WCAG AAA-tilpasset Lys og Mørk modus) og
overlappsfrie Matplotlib-visualiseringer for JPEG-1 + Golin-Rote DP.
"""

from __future__ import annotations

import textwrap
from typing import Dict, List, Sequence, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

from .experiments import ExperimentRow, format_weight_label
from .jpeg_pipeline import JpegGolinRoteResult

THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "name": "Høykontrast Lys",
        "window_bg": "#F1F5F9",
        "panel_bg": "#FFFFFF",
        "card_bg": "#F8FAFC",
        "header_bg": "#0F172A",
        "header_fg": "#FFFFFF",
        "header_sub": "#E2E8F0",
        "fg": "#0F172A",
        "fg_secondary": "#334155",
        "border": "#94A3B8",
        "border_soft": "#CBD5E1",
        "accent": "#1D4ED8",
        "accent_hover": "#1E40AF",
        "accent_fg": "#FFFFFF",
        "btn_bg": "#E2E8F0",
        "btn_hover": "#CBD5E1",
        "btn_fg": "#0F172A",
        "tab_bg": "#E2E8F0",
        "tab_fg": "#0F172A",
        "tab_active_bg": "#1D4ED8",
        "tab_active_fg": "#FFFFFF",
        "entry_bg": "#FFFFFF",
        "entry_fg": "#0F172A",
        "tree_bg": "#FFFFFF",
        "tree_alt": "#F1F5F9",
        "tree_fg": "#0F172A",
        "tree_head_bg": "#1E293B",
        "tree_head_fg": "#FFFFFF",
        "tree_sel_bg": "#DBEAFE",
        "tree_sel_fg": "#0F172A",
        "ok_fg": "#047857",
        "warn_fg": "#B45309",
        "err_fg": "#B91C1C",
        # Matplotlib
        "fig_bg": "#FFFFFF",
        "ax_bg": "#FFFFFF",
        "grid": "#CBD5E1",
        "spine": "#334155",
        "ref_line": "#475569",
        "legend_bg": "#F8FAFC",
        "legend_edge": "#94A3B8",
    },
    "dark": {
        "name": "Høykontrast Mørk",
        "window_bg": "#0B1120",
        "panel_bg": "#111827",
        "card_bg": "#1E293B",
        "header_bg": "#020617",
        "header_fg": "#FFFFFF",
        "header_sub": "#CBD5E1",
        "fg": "#F8FAFC",
        "fg_secondary": "#CBD5E1",
        "border": "#64748B",
        "border_soft": "#334155",
        "accent": "#2563EB",
        "accent_hover": "#3B82F6",
        "accent_fg": "#FFFFFF",
        "btn_bg": "#1E293B",
        "btn_hover": "#334155",
        "btn_fg": "#F8FAFC",
        "tab_bg": "#1E293B",
        "tab_fg": "#E2E8F0",
        "tab_active_bg": "#2563EB",
        "tab_active_fg": "#FFFFFF",
        "entry_bg": "#0F172A",
        "entry_fg": "#F8FAFC",
        "tree_bg": "#111827",
        "tree_alt": "#1E293B",
        "tree_fg": "#F8FAFC",
        "tree_head_bg": "#020617",
        "tree_head_fg": "#F8FAFC",
        "tree_sel_bg": "#1D4ED8",
        "tree_sel_fg": "#FFFFFF",
        "ok_fg": "#34D399",
        "warn_fg": "#FBBF24",
        "err_fg": "#F87171",
        # Matplotlib
        "fig_bg": "#0F172A",
        "ax_bg": "#111827",
        "grid": "#334155",
        "spine": "#94A3B8",
        "ref_line": "#CBD5E1",
        "legend_bg": "#1E293B",
        "legend_edge": "#64748B",
    },
}

# Fargeblind-vennlige høykontrast-linjefarger (Okabe-Ito utvidet)
LINE_PALETTE_LIGHT = [
    "#1D4ED8",  # Sterk blå
    "#D97706",  # Dyp rav/oransje
    "#059669",  # Smaragdgrønn
    "#DC2626",  # Klar rød
    "#7C3AED",  # Fiolett
    "#0891B2",  # Mørk cyan
    "#BE185D",  # Magenta
    "#4D7C0F",  # Olivengrønn
    "#9A3412",  # Terrakotta
    "#334155",  # Skifer
    "#0F766E",  # Petrol
]

LINE_PALETTE_DARK = [
    "#60A5FA",  # Lys blå
    "#FBBF24",  # Klar gul-oransje
    "#34D399",  # Lys smaragd
    "#F87171",  # Klar korallrød
    "#C084FC",  # Lys fiolett
    "#22D3EE",  # Lys cyan
    "#F472B6",  # Rosa
    "#A3E635",  # Lime
    "#FB923C",  # Oransje
    "#E2E8F0",  # Lys skifer
    "#2DD4BF",  # Turkis
]

MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">"]

HEATMAP_METRICS: List[Tuple[str, str, str, str]] = [
    ("Kompresjonsrate (CR)", "compression_ratio", "viridis", "{:.2f}x"),
    ("Bits per piksel (BPP)", "bpp", "magma_r", "{:.3f}"),
    ("Andel 0-biter i prefikskode (%)", "prefix_zero_ratio_pct", "coolwarm", "{:.1f}%"),
    ("Vektet kostnadsbesparelse vs. Huffman (%)", "weighted_cost_saving_pct", "YlGn", "{:.1f}%"),
    ("CR-endring vs. Huffman (%)", "cr_delta_vs_huffman_pct", "RdYlGn", "{:+.2f}%"),
    ("PSNR (dB)", "psnr_db", "cividis", "{:.1f}"),
]


def wcag_contrast_text_color(rgba: Tuple[float, float, float, float]) -> str:
    """
    Velger rent sort (#000000) eller rent hvitt (#FFFFFF) for maksimal
    WCAG 2.1 kontrast mot en gitt RGBA-bakgrunnsfarge.
    """
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    lum = 0.2126 * _lin(float(rgba[0])) + 0.7152 * _lin(float(rgba[1])) + 0.0722 * _lin(float(rgba[2]))
    contrast_black = (lum + 0.05) / 0.05
    contrast_white = 1.05 / (lum + 0.05)
    return "#000000" if contrast_black >= contrast_white else "#FFFFFF"


def _style_axis(ax: plt.Axes, theme: Dict[str, str]) -> None:
    ax.set_facecolor(theme["ax_bg"])
    ax.tick_params(colors=theme["fg"], labelsize=9)
    ax.xaxis.label.set_color(theme["fg"])
    ax.yaxis.label.set_color(theme["fg"])
    ax.title.set_color(theme["fg"])
    for spine in ax.spines.values():
        spine.set_color(theme["spine"])
        spine.set_linewidth(1.0)
    ax.grid(True, color=theme["grid"], linestyle="--", linewidth=0.8, alpha=0.85)


def _wrap_label(text: str, width: int = 20) -> str:
    if len(text) <= width:
        return text
    return textwrap.fill(text, width=width, break_long_words=True)


def render_lines_figure(
    fig: Figure,
    rows: Sequence[ExperimentRow],
    theme_key: str = "light",
) -> None:
    """Tegner fane 1: Kompresjonsrate (CR) og vektet besparelse mot 0/1-vekting uten overlapp."""
    theme = THEMES[theme_key]
    palette = LINE_PALETTE_LIGHT if theme_key == "light" else LINE_PALETTE_DARK
    fig.clear()
    fig.patch.set_facecolor(theme["fig_bg"])

    if not rows:
        ax = fig.add_subplot(111)
        ax.set_facecolor(theme["ax_bg"])
        ax.text(0.5, 0.5, "Ingen eksperimentdata ennå.", ha="center", va="center", color=theme["fg"], fontsize=12)
        ax.axis("off")
        return

    weight_labels = list(dict.fromkeys(r.weight_label for r in rows))
    contexts = list(dict.fromkeys((r.context_label, r.context_short) for r in rows))
    x_idx = np.arange(len(weight_labels))

    # Bruk GridSpec med rikelig plass til venstre og en dedikert bunn-legend uten kollisjon
    gs = fig.add_gridspec(2, 1, left=0.09, right=0.97, top=0.93, bottom=0.22, hspace=0.34)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    _style_axis(ax1, theme)
    _style_axis(ax2, theme)

    handles = []
    labels = []

    for i, (ctx_label, ctx_short) in enumerate(contexts):
        sub = {r.weight_label: r for r in rows if r.context_label == ctx_label}
        cr_vals = [sub[w].compression_ratio if w in sub else np.nan for w in weight_labels]
        sav_vals = [sub[w].weighted_cost_saving_pct if w in sub else np.nan for w in weight_labels]
        color = palette[i % len(palette)]
        marker = MARKERS[i % len(MARKERS)]
        lw = 2.4 if ctx_short.startswith("Testbilde") else 1.9
        line, = ax1.plot(
            x_idx, cr_vals, marker=marker, linewidth=lw, markersize=6.0,
            color=color, label=ctx_short,
        )
        ax2.plot(
            x_idx, sav_vals, marker=marker, linewidth=lw, markersize=5.5,
            color=color,
        )
        handles.append(line)
        labels.append(ctx_short)

    if "1:1" in weight_labels:
        huff_x = weight_labels.index("1:1")
        ref_line = ax1.axvline(
            huff_x, color=theme["ref_line"], linestyle=":", linewidth=1.8, label="Huffman (1:1)"
        )
        ax2.axvline(huff_x, color=theme["ref_line"], linestyle=":", linewidth=1.8)
        handles.append(ref_line)
        labels.append("Huffman (1:1)")

    ax1.set_title("Kompresjonsrate (CR) opp mot 0/1-vekting for ulike fargekontekster", fontweight="bold", fontsize=11, pad=8)
    ax1.set_ylabel("Kompresjonsrate (CR)", fontweight="bold", fontsize=9.5)
    plt.setp(ax1.get_xticklabels(), visible=False)

    ax2.set_title("Vektet kostnadsbesparelse med Golin-Rote DP mot standard Huffman (%)", fontweight="bold", fontsize=11, pad=8)
    ax2.set_ylabel("Spart vektkost (%)", fontweight="bold", fontsize=9.5)
    ax2.set_xlabel("Bokstavvekting w0 : w1  (kostnad for '0' : kostnad for '1')", fontweight="bold", fontsize=9.5, labelpad=6)
    ax2.set_xticks(x_idx)
    rot = 25 if len(weight_labels) > 9 else 0
    ax2.set_xticklabels(weight_labels, rotation=rot, ha="right" if rot else "center", fontweight="bold")
    ax2.axhline(0.0, color=theme["ref_line"], linewidth=1.0, alpha=0.7)

    # Felles fler-kolonne legend pent plassert under x-aksen -> 0% risiko for overlapp
    ncol = min(4, max(2, (len(labels) + 2) // 3))
    leg = fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.01),
        ncol=ncol,
        frameon=True,
        facecolor=theme["legend_bg"],
        edgecolor=theme["legend_edge"],
        fontsize=8.8,
        columnspacing=1.2,
        handlelength=2.2,
    )
    for txt in leg.get_texts():
        txt.set_color(theme["fg"])


def render_heatmap_figure(
    fig: Figure,
    rows: Sequence[ExperimentRow],
    chosen_metric_label: str,
    theme_key: str = "light",
) -> None:
    """Tegner fane 2: 2D-varmekart med eksakt WCAG-kontrast på hver eneste celle og null overlapp."""
    theme = THEMES[theme_key]
    fig.clear()
    fig.patch.set_facecolor(theme["fig_bg"])

    if not rows:
        ax = fig.add_subplot(111)
        ax.set_facecolor(theme["ax_bg"])
        ax.text(0.5, 0.5, "Ingen eksperimentdata ennå.", ha="center", va="center", color=theme["fg"], fontsize=12)
        ax.axis("off")
        return

    metric_spec = next((m for m in HEATMAP_METRICS if m[0] == chosen_metric_label), HEATMAP_METRICS[0])
    title, attr, cmap_name, fmt = metric_spec

    weight_labels = list(dict.fromkeys(r.weight_label for r in rows))
    contexts = list(dict.fromkeys((r.context_label, r.context_short) for r in rows))
    lookup = {(r.context_label, r.weight_label): getattr(r, attr) for r in rows}

    n_rows = len(contexts)
    n_cols = len(weight_labels)
    mat = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for i, (ctx_label, _) in enumerate(contexts):
        for j, w in enumerate(weight_labels):
            if (ctx_label, w) in lookup:
                mat[i, j] = lookup[(ctx_label, w)]

    # Dynamisk venstremarg basert på lengste kortnavn
    y_labels = [short for _, short in contexts]
    max_lbl_len = max((len(s) for s in y_labels), default=10)
    left_margin = min(0.28, max(0.16, 0.08 + max_lbl_len * 0.0085))

    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=left_margin, right=0.87, top=0.90, bottom=0.14)
    ax.set_facecolor(theme["ax_bg"])

    finite_vals = mat[np.isfinite(mat)]
    vmin = float(np.min(finite_vals)) if finite_vals.size else 0.0
    vmax = float(np.max(finite_vals)) if finite_vals.size else 1.0
    if abs(vmax - vmin) < 1e-12:
        vmax = vmin + 1.0

    cmap = plt.get_cmap(cmap_name)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm)

    cbar = fig.colorbar(im, ax=ax, pad=0.025, fraction=0.04)
    cbar.set_label(title, color=theme["fg"], fontweight="bold", fontsize=9.5, labelpad=8)
    cbar.ax.tick_params(colors=theme["fg"], labelsize=8.8)
    cbar.outline.set_edgecolor(theme["spine"])

    ax.set_xticks(np.arange(n_cols))
    rot = 25 if n_cols > 9 else 0
    ax.set_xticklabels(weight_labels, rotation=rot, ha="right" if rot else "center", fontweight="bold", fontsize=9.2, color=theme["fg"])
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(y_labels, fontweight="bold", fontsize=9.2, color=theme["fg"])
    ax.set_xlabel("Bokstavvekting w0 : w1", fontweight="bold", fontsize=10, color=theme["fg"], labelpad=8)
    ax.set_ylabel("Fargekontekst", fontweight="bold", fontsize=10, color=theme["fg"], labelpad=8)
    ax.set_title(f"Varmekart: {title}", fontweight="bold", fontsize=11.5, color=theme["fg"], pad=12)

    for spine in ax.spines.values():
        spine.set_color(theme["spine"])
        spine.set_linewidth(1.1)

    # Tynne celle-skillelinjer for sylskarp lesbarhet
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color=theme["fig_bg"], linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Tilpass tekststørrelse i cellene til antall rader/kolonner for 0% overlapp
    cell_fs = 9.0 if (n_rows <= 10 and n_cols <= 8) else (8.0 if (n_rows <= 12 and n_cols <= 10) else 7.2)
    for i in range(n_rows):
        for j in range(n_cols):
            val = mat[i, j]
            if np.isfinite(val):
                rgba = cmap(norm(val))
                txt_color = wcag_contrast_text_color(rgba)
                ax.text(
                    j, i, fmt.format(val),
                    ha="center", va="center",
                    color=txt_color, fontsize=cell_fs, fontweight="bold",
                )


def render_bits_channels_figure(
    fig: Figure,
    rows: Sequence[ExperimentRow],
    selected_ctx_label: str,
    theme_key: str = "light",
) -> None:
    """Tegner fane 3: Andel 0-biter per fargekontekst (øverst) og kanalvis CR (nederst)."""
    theme = THEMES[theme_key]
    palette = LINE_PALETTE_LIGHT if theme_key == "light" else LINE_PALETTE_DARK
    fig.clear()
    fig.patch.set_facecolor(theme["fig_bg"])

    if not rows:
        ax = fig.add_subplot(111)
        ax.set_facecolor(theme["ax_bg"])
        ax.text(0.5, 0.5, "Ingen eksperimentdata ennå.", ha="center", va="center", color=theme["fg"], fontsize=12)
        ax.axis("off")
        return

    weight_labels = list(dict.fromkeys(r.weight_label for r in rows))
    contexts = list(dict.fromkeys((r.context_label, r.context_short) for r in rows))
    x_idx = np.arange(len(weight_labels))

    gs = fig.add_gridspec(2, 1, left=0.09, right=0.77, top=0.93, bottom=0.11, hspace=0.38)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    _style_axis(ax1, theme)
    _style_axis(ax2, theme)

    for i, (ctx_label, ctx_short) in enumerate(contexts):
        sub = {r.weight_label: r for r in rows if r.context_label == ctx_label}
        z_vals = [sub[w].prefix_zero_ratio_pct if w in sub else np.nan for w in weight_labels]
        color = palette[i % len(palette)]
        marker = MARKERS[i % len(MARKERS)]
        ax1.plot(x_idx, z_vals, marker=marker, linewidth=2.0, markersize=5.5, label=ctx_short, color=color)

    ax1.axhline(50.0, color=theme["ref_line"], linestyle="--", linewidth=1.3, label="50% balanse")
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Andel 0-biter (%)", fontweight="bold", fontsize=9.5)
    ax1.set_title("Tilpasning av 0-bit-andel i Golin-Rote prefikskode ved ulik vekting", fontweight="bold", fontsize=10.8, pad=8)
    plt.setp(ax1.get_xticklabels(), visible=False)
    leg1 = ax1.legend(
        loc="upper left", bbox_to_anchor=(1.02, 1.02),
        frameon=True, facecolor=theme["legend_bg"], edgecolor=theme["legend_edge"],
        fontsize=8.2, labelspacing=0.35,
    )
    for txt in leg1.get_texts():
        txt.set_color(theme["fg"])

    sel_ctx = selected_ctx_label or contexts[0][0]
    sel_short = next((short for lbl, short in contexts if lbl == sel_ctx), sel_ctx)
    ctx_rows = {r.weight_label: r for r in rows if r.context_label == sel_ctx}
    if ctx_rows:
        sample_row = next(iter(ctx_rows.values()))
        ch_names = list(sample_row.channel_cr.keys())
        ch_colors = (
            {"Y": "#0F172A", "Cb": "#1D4ED8", "Cr": "#DC2626", "R": "#DC2626", "G": "#059669", "B": "#1D4ED8"}
            if theme_key == "light"
            else {"Y": "#F8FAFC", "Cb": "#60A5FA", "Cr": "#F87171", "R": "#F87171", "G": "#34D399", "B": "#60A5FA"}
        )
        ch_markers = {"Y": "o", "Cb": "s", "Cr": "^", "R": "o", "G": "s", "B": "^"}
        for ch in ch_names:
            vals = [ctx_rows[w].channel_cr.get(ch, np.nan) if w in ctx_rows else np.nan for w in weight_labels]
            ax2.plot(
                x_idx, vals,
                marker=ch_markers.get(ch, "^"),
                linewidth=2.3, markersize=6.2,
                label=f"Kanal {ch}",
                color=ch_colors.get(ch, theme["accent"]),
            )
        ax2.set_title(f"Kanalvis kompresjonsrate (Y / Cb / Cr) for «{sel_short}»", fontweight="bold", fontsize=10.8, pad=8)
        ax2.set_ylabel("Kanal-CR", fontweight="bold", fontsize=9.5)
        ax2.set_xlabel("Bokstavvekting w0 : w1", fontweight="bold", fontsize=9.5, labelpad=6)
        ax2.set_xticks(x_idx)
        rot = 25 if len(weight_labels) > 9 else 0
        ax2.set_xticklabels(weight_labels, rotation=rot, ha="right" if rot else "center", fontweight="bold")
        leg2 = ax2.legend(
            loc="upper left", bbox_to_anchor=(1.02, 1.0),
            frameon=True, facecolor=theme["legend_bg"], edgecolor=theme["legend_edge"],
            fontsize=8.8,
        )
        for txt in leg2.get_texts():
            txt.set_color(theme["fg"])


def render_reconstruction_figure(
    fig: Figure,
    orig_rgb: np.ndarray | None,
    res: JpegGolinRoteResult | None,
    theme_key: str = "light",
) -> None:
    """Tegner fane 4: Original, rekonstruert bilde, 5x feilkart og kanalplaner med rene titler."""
    theme = THEMES[theme_key]
    fig.clear()
    fig.patch.set_facecolor(theme["fig_bg"])

    if orig_rgb is None or res is None:
        ax = fig.add_subplot(111)
        ax.set_facecolor(theme["ax_bg"])
        ax.text(0.5, 0.5, "Kjør en enkeltkomprimering for å inspisere bildet.", ha="center", va="center", color=theme["fg"], fontsize=12)
        ax.axis("off")
        return

    w_lbl = format_weight_label(*res.weights)
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.91, bottom=0.04, wspace=0.14, hspace=0.30)

    def _frame_img_ax(ax: plt.Axes, title: str) -> None:
        ax.set_title(title, fontweight="bold", fontsize=9.5, color=theme["fg"], pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(theme["border"])
            sp.set_linewidth(1.0)

    axes[0, 0].imshow(orig_rgb)
    _frame_img_ax(axes[0, 0], f"Originalbilde ({orig_rgb.shape[1]}×{orig_rgb.shape[0]})")

    axes[0, 1].imshow(res.reconstructed_rgb)
    _frame_img_ax(axes[0, 1], f"JPEG-1 + Golin-Rote ({w_lbl})\nPSNR = {res.psnr_db:.2f} dB")

    diff = np.abs(orig_rgb.astype(np.float64) - res.reconstructed_rgb.astype(np.float64))
    diff_vis = np.clip(diff * 5.0, 0, 255).astype(np.uint8)
    axes[0, 2].imshow(diff_vis)
    _frame_img_ax(axes[0, 2], f"Feilkart (|Orig - Rek| × 5)\nMSE = {res.mse:.2f}")

    plane_items = list(res.channel_planes_orig.items())
    cmaps = {"Y": "gray", "Cb": "coolwarm", "Cr": "coolwarm", "R": "Reds", "G": "Greens", "B": "Blues"}
    for idx in range(3):
        ax = axes[1, idx]
        if idx < len(plane_items):
            ch_name, plane = plane_items[idx]
            ch_data = res.channels[ch_name]
            ax.imshow(plane, cmap=cmaps.get(ch_name, "gray"), vmin=0, vmax=255)
            z_pct = (ch_data.prefix_zeros / max(1, ch_data.prefix_zeros + ch_data.prefix_ones)) * 100.0
            _frame_img_ax(ax, f"Kanal {ch_name}\nCR: {ch_data.compression_ratio:.2f}x | 0-bit: {z_pct:.1f}%")
        else:
            ax.set_facecolor(theme["fig_bg"])
            ax.axis("off")
