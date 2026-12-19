"""
Entry point for the JPEG-1 + Golin-Rote DP project (English GUI edition).

Usage:
    python main.py                                  # Launch high-contrast English Tkinter GUI
    python main.py --cli                            # Run CLI sweep across test photos & synthetic contexts
    python main.py --cli --quality 80 --size 224 --csv results.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.color_contexts import COLOR_CONTEXT_SPECS
from src.experiments import (
    DEFAULT_WEIGHT_PAIRS,
    export_rows_to_csv,
    parse_weight_pairs,
    run_context_weight_sweep,
)


def run_cli(args: argparse.Namespace) -> None:
    weight_pairs = parse_weight_pairs(args.weights) if args.weights else DEFAULT_WEIGHT_PAIRS
    keys = [s.key for s in COLOR_CONTEXT_SPECS]
    print(f"Running JPEG-1 + Golin-Rote DP sweep (Q={args.quality}, mode={args.mode}, max_size={args.size}px)...")
    rows = run_context_weight_sweep(
        context_keys=keys,
        weight_pairs=weight_pairs,
        quality=args.quality,
        color_mode=args.mode,
        image_size=args.size,
    )
    print(f"{'Color Context':<29} {'Weight':<7} {'CR':>7} {'HuffCR':>7} {'dCR%':>7} {'0-bit%':>7} {'Saved%':>8} {'PSNR':>7}")
    print("-" * 89)
    for r in rows:
        print(
            f"{r.context_label:<29} {r.weight_label:<7} "
            f"{r.compression_ratio:>6.2f}x {r.huffman_compression_ratio:>6.2f}x "
            f"{r.cr_delta_vs_huffman_pct:>+6.2f}% {r.prefix_zero_ratio_pct:>6.1f}% "
            f"{r.weighted_cost_saving_pct:>+7.2f}% {r.psnr_db:>6.2f}"
        )
    if args.csv:
        out = Path(args.csv)
        export_rows_to_csv(rows, out)
        print(f"\nResults saved to: {out.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="JPEG-1 with Golin-Rote DP and High-Contrast Tkinter GUI")
    parser.add_argument("--cli", action="store_true", help="Run experiment in CLI mode without GUI")
    parser.add_argument("--quality", type=int, default=75, help="JPEG quality (1-100, default 75)")
    parser.add_argument("--mode", type=str, default="YCbCr 4:2:0", help="Color mode (default 'YCbCr 4:2:0')")
    parser.add_argument("--size", type=int, default=224, help="Max image size for sweep (default 224)")
    parser.add_argument("--weights", type=str, default="", help="Comma-separated weight pairs w0:w1, e.g. '3:1,1:1,1:3'")
    parser.add_argument("--csv", type=str, default="jpeg_golin_rote_results.csv", help="Output CSV path for CLI mode")
    args = parser.parse_args()

    if args.cli:
        run_cli(args)
    else:
        from src.gui import launch_gui
        launch_gui()


if __name__ == "__main__":
    main()
