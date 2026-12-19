"""
Automatisk layout- og kontrasttest for Matplotlib-figurene.
Verifiserer at ingen tekst-elementer (titler, aksetekster, tick-labels, legender, varmekart-celler)
overlapper hverandre i verken Høykontrast Lys eller Høykontrast Mørk modus.
"""

import unittest
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text

from src.color_contexts import COLOR_CONTEXT_SPECS, generate_color_context
from src.experiments import DEFAULT_WEIGHT_PAIRS, run_context_weight_sweep
from src.jpeg_pipeline import compress_and_decompress_jpeg_golin_rote
from src.plotting import (
    HEATMAP_METRICS,
    render_bits_channels_figure,
    render_heatmap_figure,
    render_lines_figure,
    render_reconstruction_figure,
    wcag_contrast_text_color,
)


def _find_text_overlaps(fig: Figure, min_overlap_px: float = 2.0) -> List[Tuple[str, str, float, float]]:
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()

    boxes = []
    for txt in fig.findobj(Text):
        if not txt.get_visible():
            continue
        s = txt.get_text().strip()
        if not s:
            continue
        bb = txt.get_window_extent(renderer=renderer)
        if bb.width < 1.0 or bb.height < 1.0:
            continue
        boxes.append((s, bb))

    overlaps = []
    for i in range(len(boxes)):
        s1, b1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            s2, b2 = boxes[j]
            ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ix > min_overlap_px and iy > min_overlap_px:
                overlaps.append((s1, s2, ix, iy))
    return overlaps


class TestPlottingNoOverlapAndContrast(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        all_keys = [s.key for s in COLOR_CONTEXT_SPECS]
        cls.rows = run_context_weight_sweep(
            context_keys=all_keys,
            weight_pairs=DEFAULT_WEIGHT_PAIRS,
            quality=75,
            color_mode="YCbCr 4:2:0",
            image_size=128,
        )
        cls.photo_img = generate_color_context(COLOR_CONTEXT_SPECS[0].key, size=192)
        cls.photo_res = compress_and_decompress_jpeg_golin_rote(
            cls.photo_img, w0=1, w1=3, quality=75, color_mode="YCbCr 4:2:0"
        )

    def test_wcag_contrast_selection(self) -> None:
        self.assertEqual(wcag_contrast_text_color((0.0, 0.0, 0.0, 1.0)), "#FFFFFF")
        self.assertEqual(wcag_contrast_text_color((1.0, 1.0, 1.0, 1.0)), "#000000")
        self.assertEqual(wcag_contrast_text_color((0.95, 0.90, 0.20, 1.0)), "#000000")
        self.assertEqual(wcag_contrast_text_color((0.10, 0.12, 0.35, 1.0)), "#FFFFFF")

    def test_zero_text_overlap_in_all_figures_both_themes(self) -> None:
        for theme_key in ("light", "dark"):
            # 1. Linjegraf
            fig1 = Figure(figsize=(9.8, 6.8), dpi=100)
            render_lines_figure(fig1, self.rows, theme_key=theme_key)
            ov1 = _find_text_overlaps(fig1)
            self.assertEqual(ov1, [], f"Overlapp i linjegraf ({theme_key}): {ov1}")

            # 2. Varmekart
            fig2 = Figure(figsize=(9.8, 6.5), dpi=100)
            render_heatmap_figure(fig2, self.rows, HEATMAP_METRICS[0][0], theme_key=theme_key)
            ov2 = _find_text_overlaps(fig2)
            self.assertEqual(ov2, [], f"Overlapp i varmekart ({theme_key}): {ov2}")

            # 3. 0/1-bitfordeling & kanaler
            fig3 = Figure(figsize=(9.8, 6.5), dpi=100)
            render_bits_channels_figure(fig3, self.rows, self.rows[0].context_label, theme_key=theme_key)
            ov3 = _find_text_overlaps(fig3)
            self.assertEqual(ov3, [], f"Overlapp i bit/kanal-graf ({theme_key}): {ov3}")

            # 4. Rekonstruksjon
            fig4 = Figure(figsize=(9.8, 6.0), dpi=100)
            render_reconstruction_figure(fig4, self.photo_img, self.photo_res, theme_key=theme_key)
            ov4 = _find_text_overlaps(fig4)
            self.assertEqual(ov4, [], f"Overlapp i rekonstruksjonsgraf ({theme_key}): {ov4}")


if __name__ == "__main__":
    unittest.main()
