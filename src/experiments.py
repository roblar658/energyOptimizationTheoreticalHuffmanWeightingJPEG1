"""
Experiment engine for systematic sweeps across color contexts, color space modes,
and binary letter cost pairs (w0, w1) in JPEG-1 + Golin-Rote DP.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .color_contexts import COLOR_CONTEXT_MAP, generate_color_context
from .jpeg_pipeline import JpegGolinRoteResult, compress_and_decompress_jpeg_golin_rote

DEFAULT_WEIGHT_PAIRS: List[Tuple[float, float]] = [
    (3.0, 1.0),
    (2.0, 1.0),
    (3.0, 2.0),
    (1.0, 1.0),
    (2.0, 3.0),
    (1.0, 2.0),
    (1.0, 3.0),
    (1.0, 4.0),
]


def parse_weight_pairs(text: str) -> List[Tuple[float, float]]:
    """Parse a comma-separated string of weight pairs, e.g. '3:1, 2:1, 1:1, 1:2, 1:3, 1:4'."""
    pairs: List[Tuple[float, float]] = []
    for raw_item in text.replace(";", ",").split(","):
        item = raw_item.strip()
        if not item:
            continue
        sep = ":" if ":" in item else "/"
        parts = item.split(sep)
        if len(parts) != 2:
            raise ValueError(f"Invalid weight pair '{item}'. Use format 'w0:w1', e.g. '1:3'.")
        w0 = float(parts[0].strip())
        w1 = float(parts[1].strip())
        if w0 <= 0 or w1 <= 0:
            raise ValueError(f"Weights must be > 0, got '{item}'.")
        pairs.append((w0, w1))
    if not pairs:
        raise ValueError("At least one weight pair must be provided.")
    return pairs


def format_weight_label(w0: float, w1: float) -> str:
    def _fmt(v: float) -> str:
        return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.2g}"
    return f"{_fmt(w0)}:{_fmt(w1)}"


@dataclass
class ExperimentRow:
    """Single data row from a (Color Context x Weighting) sweep."""

    context_key: str
    context_label: str
    context_short: str
    color_mode: str
    quality: int
    w0: float
    w1: float
    weight_label: str
    weight_ratio_w1_over_w0: float
    compression_ratio: float
    huffman_compression_ratio: float
    cr_delta_vs_huffman_pct: float
    bpp: float
    huffman_bpp: float
    weighted_bpp: float
    prefix_bits: int
    vli_bits: int
    total_bits: int
    prefix_zero_ratio_pct: float
    total_zero_ratio_pct: float
    weighted_prefix_cost: float
    huffman_weighted_prefix_cost: float
    weighted_cost_saving_pct: float
    psnr_db: float
    exact_roundtrip: bool
    all_codebooks_exact: bool
    channel_cr: Dict[str, float]
    channel_zero_pct: Dict[str, float]


def run_context_weight_sweep(
    context_keys: Sequence[str],
    weight_pairs: Sequence[Tuple[float, float]],
    quality: int = 75,
    color_mode: str = "YCbCr 4:2:0",
    image_size: int = 256,
    custom_image: Optional[Tuple[str, np.ndarray]] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> List[ExperimentRow]:
    images: List[Tuple[str, str, str, np.ndarray]] = []
    for key in context_keys:
        if key == "__custom__" and custom_image is not None:
            cname, arr = custom_image
            short_c = f"Custom ({Path(cname).stem[:10]})"
            images.append(("__custom__", f"Custom Image ({cname})", short_c, arr))
        elif key in COLOR_CONTEXT_MAP:
            spec = COLOR_CONTEXT_MAP[key]
            images.append((key, spec.name, spec.short_name, generate_color_context(key, size=image_size)))

    rows: List[ExperimentRow] = []
    total_jobs = len(images) * len(weight_pairs)
    done = 0

    for ctx_key, ctx_label, ctx_short, img in images:
        for w0, w1 in weight_pairs:
            w_lbl = format_weight_label(w0, w1)
            if progress_cb is not None:
                progress_cb(done, total_jobs, f"Running {ctx_short} | weights {w_lbl} ({done + 1}/{total_jobs})...")
            res = compress_and_decompress_jpeg_golin_rote(
                rgb_image=img,
                w0=w0,
                w1=w1,
                quality=quality,
                color_mode=color_mode,
            )
            rows.append(_result_to_row(ctx_key, ctx_label, ctx_short, res))
            done += 1
            if progress_cb is not None:
                progress_cb(done, total_jobs, f"Finished {ctx_short} | weights {w_lbl} ({done}/{total_jobs})")

    return rows


def run_colormode_weight_sweep(
    image: np.ndarray,
    image_label: str,
    color_modes: Sequence[str],
    weight_pairs: Sequence[Tuple[float, float]],
    quality: int = 75,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> List[ExperimentRow]:
    rows: List[ExperimentRow] = []
    total_jobs = len(color_modes) * len(weight_pairs)
    done = 0

    for cm in color_modes:
        for w0, w1 in weight_pairs:
            w_lbl = format_weight_label(w0, w1)
            if progress_cb is not None:
                progress_cb(done, total_jobs, f"Running {cm} ({image_label}) | weights {w_lbl} ({done + 1}/{total_jobs})...")
            res = compress_and_decompress_jpeg_golin_rote(
                rgb_image=image,
                w0=w0,
                w1=w1,
                quality=quality,
                color_mode=cm,
            )
            rows.append(_result_to_row(cm, cm, cm, res))
            done += 1
            if progress_cb is not None:
                progress_cb(done, total_jobs, f"Finished {cm} | weights {w_lbl} ({done}/{total_jobs})")

    return rows


def _result_to_row(ctx_key: str, ctx_label: str, ctx_short: str, res: JpegGolinRoteResult) -> ExperimentRow:
    ch_cr = {name: ch.compression_ratio for name, ch in res.channels.items()}
    ch_zero = {
        name: (ch.prefix_zeros / max(1, ch.prefix_zeros + ch.prefix_ones)) * 100.0
        for name, ch in res.channels.items()
    }
    return ExperimentRow(
        context_key=ctx_key,
        context_label=ctx_label,
        context_short=ctx_short,
        color_mode=res.color_mode,
        quality=res.quality,
        w0=res.weights[0],
        w1=res.weights[1],
        weight_label=format_weight_label(res.weights[0], res.weights[1]),
        weight_ratio_w1_over_w0=res.weights[1] / res.weights[0],
        compression_ratio=res.compression_ratio,
        huffman_compression_ratio=res.huffman_compression_ratio,
        cr_delta_vs_huffman_pct=res.cr_delta_vs_huffman_pct,
        bpp=res.bpp,
        huffman_bpp=res.huffman_bpp,
        weighted_bpp=res.weighted_bpp,
        prefix_bits=res.prefix_bits,
        vli_bits=res.vli_bits,
        total_bits=res.total_bits,
        prefix_zero_ratio_pct=res.prefix_zero_ratio_pct,
        total_zero_ratio_pct=res.total_zero_ratio_pct,
        weighted_prefix_cost=res.weighted_prefix_cost,
        huffman_weighted_prefix_cost=res.huffman_weighted_prefix_cost,
        weighted_cost_saving_pct=res.weighted_cost_saving_pct,
        psnr_db=res.psnr_db,
        exact_roundtrip=res.exact_entropy_roundtrip,
        all_codebooks_exact=res.all_codebooks_exact,
        channel_cr=ch_cr,
        channel_zero_pct=ch_zero,
    )


def export_rows_to_csv(rows: Sequence[ExperimentRow], filepath: str | Path) -> None:
    """Export the experiment table to a CSV file."""
    path = Path(filepath)
    fieldnames = [
        "context_label",
        "color_mode",
        "quality",
        "weight_label",
        "w0",
        "w1",
        "weight_ratio_w1_over_w0",
        "compression_ratio",
        "huffman_compression_ratio",
        "cr_delta_vs_huffman_pct",
        "bpp",
        "huffman_bpp",
        "weighted_bpp",
        "prefix_bits",
        "vli_bits",
        "total_bits",
        "prefix_zero_ratio_pct",
        "total_zero_ratio_pct",
        "weighted_prefix_cost",
        "huffman_weighted_prefix_cost",
        "weighted_cost_saving_pct",
        "psnr_db",
        "exact_roundtrip",
        "all_codebooks_exact",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "context_label": r.context_label,
                    "color_mode": r.color_mode,
                    "quality": r.quality,
                    "weight_label": r.weight_label,
                    "w0": r.w0,
                    "w1": r.w1,
                    "weight_ratio_w1_over_w0": f"{r.weight_ratio_w1_over_w0:.4f}",
                    "compression_ratio": f"{r.compression_ratio:.4f}",
                    "huffman_compression_ratio": f"{r.huffman_compression_ratio:.4f}",
                    "cr_delta_vs_huffman_pct": f"{r.cr_delta_vs_huffman_pct:.4f}",
                    "bpp": f"{r.bpp:.4f}",
                    "huffman_bpp": f"{r.huffman_bpp:.4f}",
                    "weighted_bpp": f"{r.weighted_bpp:.4f}",
                    "prefix_bits": r.prefix_bits,
                    "vli_bits": r.vli_bits,
                    "total_bits": r.total_bits,
                    "prefix_zero_ratio_pct": f"{r.prefix_zero_ratio_pct:.2f}",
                    "total_zero_ratio_pct": f"{r.total_zero_ratio_pct:.2f}",
                    "weighted_prefix_cost": f"{r.weighted_prefix_cost:.1f}",
                    "huffman_weighted_prefix_cost": f"{r.huffman_weighted_prefix_cost:.1f}",
                    "weighted_cost_saving_pct": f"{r.weighted_cost_saving_pct:.3f}",
                    "psnr_db": f"{r.psnr_db:.2f}",
                    "exact_roundtrip": r.exact_roundtrip,
                    "all_codebooks_exact": r.all_codebooks_exact,
                }
            )
