"""
Inngangspunkt for JPEG-1 + Golin-Rote DP prosjektet (v2).

Bruk:
    python main.py                                  # Starter høykontrast Tkinter GUI
    python main.py --cli                            # Kjører sveip over testbilder + syntetiske scener i terminal
    python main.py --cli --quality 80 --size 224 --csv resultater.csv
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
    print(f"Kjører JPEG-1 + Golin-Rote DP sveip (Q={args.quality}, modus={args.mode}, maks-str={args.size}px)...")
    rows = run_context_weight_sweep(
        context_keys=keys,
        weight_pairs=weight_pairs,
        quality=args.quality,
        color_mode=args.mode,
        image_size=args.size,
    )
    print(f"{'Fargekontekst':<29} {'Vekt':<6} {'CR':>7} {'HuffCR':>7} {'ΔCR%':>7} {'0-bit%':>7} {'Spart%':>8} {'PSNR':>7}")
    print("-" * 88)
    for r in rows:
        print(
            f"{r.context_label:<29} {r.weight_label:<6} "
            f"{r.compression_ratio:>6.2f}x {r.huffman_compression_ratio:>6.2f}x "
            f"{r.cr_delta_vs_huffman_pct:>+6.2f}% {r.prefix_zero_ratio_pct:>6.1f}% "
            f"{r.weighted_cost_saving_pct:>+7.2f}% {r.psnr_db:>6.2f}"
        )
    if args.csv:
        out = Path(args.csv)
        export_rows_to_csv(rows, out)
        print(f"\nResultater lagret til: {out.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="JPEG-1 med Golin-Rote DP og høykontrast Tkinter GUI")
    parser.add_argument("--cli", action="store_true", help="Kjør eksperiment i kommandolinje uten GUI")
    parser.add_argument("--quality", type=int, default=75, help="JPEG-kvalitet (1-100, standard 75)")
    parser.add_argument("--mode", type=str, default="YCbCr 4:2:0", help="Fargemodus (standard 'YCbCr 4:2:0')")
    parser.add_argument("--size", type=int, default=224, help="Maks bildestørrelse i sveip (standard 224)")
    parser.add_argument("--weights", type=str, default="", help="Kommaseparerte vektpar w0:w1, f.eks. '3:1,1:1,1:3'")
    parser.add_argument("--csv", type=str, default="jpeg_golin_rote_resultater.csv", help="CSV-fil for CLI-eksport")
    args = parser.parse_args()

    if args.cli:
        run_cli(args)
    else:
        from src.gui import launch_gui
        launch_gui()


if __name__ == "__main__":
    main()
