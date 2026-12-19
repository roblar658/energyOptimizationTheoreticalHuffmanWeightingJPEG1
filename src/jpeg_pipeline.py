"""
Standard JPEG-1 (ITU-T T.81 / ISO/IEC 10918-1 Baseline Sequential DCT) pipeline i Python 3,
der standard Huffman-entropikoding er erstattet med Golin-Rote DP for ulike bokstavkostnader (w0, w1).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from .golin_rote import (
    CodebookResult,
    build_golin_rote_codebook,
    build_huffman_codebook,
    decode_symbols,
    encode_symbols,
)

# Standard JPEG-1 Annex K.1 Luminans-kvantiseringstabell
Q_LUMA_BASE = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)

# Standard JPEG-1 Annex K.2 Krominans-kvantiseringstabell
Q_CHROMA_BASE = np.array(
    [
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ],
    dtype=np.float64,
)

ZIGZAG_ORDER = np.array(
    [
        0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63,
    ],
    dtype=np.int32,
)

INV_ZIGZAG_ORDER = np.argsort(ZIGZAG_ORDER)


def _build_dct_matrix(n: int = 8) -> np.ndarray:
    """Forhåndsberegner ortonormal 8x8 DCT-II transformasjonsmatrise."""
    mat = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        alpha = np.sqrt(1.0 / n) if k == 0 else np.sqrt(2.0 / n)
        for i in range(n):
            mat[k, i] = alpha * np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    return mat


DCT_MATRIX = _build_dct_matrix(8)

COLOR_MODES = [
    "YCbCr 4:2:0",
    "YCbCr 4:2:2",
    "YCbCr 4:4:4",
    "RGB (direkte)",
    "Gråtone (Y)",
]


def scale_quant_table(base_table: np.ndarray, quality: int) -> np.ndarray:
    """Standard IJG/JPEG-1 skalering av kvantiseringstabell for kvalitet Q i [1, 100]."""
    q = int(np.clip(quality, 1, 100))
    scale = (5000.0 / q) if q < 50 else (200.0 - 2.0 * q)
    scaled = np.floor((base_table * scale + 50.0) / 100.0)
    return np.clip(scaled, 1.0, 255.0)


def rgb_to_ycbcr(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ITU-R BT.601 full-range JPEG RGB -> YCbCr."""
    arr = rgb.astype(np.float64)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return y, cb, cr


def ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 full-range JPEG YCbCr -> RGB uint8."""
    cb_s = cb - 128.0
    cr_s = cr - 128.0
    r = y + 1.402 * cr_s
    g = y - 0.344136 * cb_s - 0.714136 * cr_s
    b = y + 1.772 * cb_s
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def _pad_channel(ch: np.ndarray, mult_h: int = 8, mult_w: int = 8) -> np.ndarray:
    h, w = ch.shape
    pad_h = (mult_h - (h % mult_h)) % mult_h
    pad_w = (mult_w - (w % mult_w)) % mult_w
    if pad_h == 0 and pad_w == 0:
        return ch.copy()
    return np.pad(ch, ((0, pad_h), (0, pad_w)), mode="edge")


def _downsample(ch: np.ndarray, mode: str) -> np.ndarray:
    if mode == "4:4:4":
        return ch
    if mode == "4:2:2":
        return 0.5 * (ch[:, 0::2] + ch[:, 1::2])
    if mode == "4:2:0":
        return 0.25 * (ch[0::2, 0::2] + ch[0::2, 1::2] + ch[1::2, 0::2] + ch[1::2, 1::2])
    raise ValueError(f"Ukjent undersampling: {mode}")


def _upsample(ch: np.ndarray, target_h: int, target_w: int, mode: str) -> np.ndarray:
    if mode == "4:4:4":
        return ch[:target_h, :target_w]
    if mode == "4:2:2":
        return np.repeat(ch, 2, axis=1)[:target_h, :target_w]
    if mode == "4:2:0":
        return np.repeat(np.repeat(ch, 2, axis=0), 2, axis=1)[:target_h, :target_w]
    raise ValueError(f"Ukjent undersampling: {mode}")


def _bit_category(val: int) -> int:
    return abs(int(val)).bit_length()


def _vli_encode(val: int, category: int) -> str:
    """Standard JPEG-1 Variable Length Integer (VLI) binærrepresentasjon."""
    if category == 0:
        return ""
    if val > 0:
        return format(val, f"0{category}b")
    encoded = val + (1 << category) - 1
    return format(encoded, f"0{category}b")


def _vli_decode(bits: str, category: int) -> int:
    if category == 0:
        return 0
    val = int(bits, 2)
    threshold = 1 << (category - 1)
    if val < threshold:
        val -= (1 << category) - 1
    return val


@dataclass
class ChannelEncodedData:
    """Kodet datastrøm og detaljert statistikk for én bildekanal (f.eks. Y, Cb eller Cr)."""

    name: str
    padded_shape: Tuple[int, int]
    num_blocks: int
    q_table: np.ndarray
    dc_codebook: CodebookResult
    ac_codebook: CodebookResult
    dc_huffman: CodebookResult
    ac_huffman: CodebookResult
    dc_freq: Counter
    ac_freq: Counter
    dc_prefix_bits: str
    dc_vli_bits: str
    ac_prefix_bits: str
    ac_vli_bits: str
    dc_symbol_count: int
    ac_symbol_count: int
    raw_channel_bits: int
    prefix_bits_len: int
    vli_bits_len: int
    total_bits_len: int
    huffman_prefix_bits_len: int
    huffman_total_bits_len: int
    prefix_zeros: int
    prefix_ones: int
    total_zeros: int
    total_ones: int
    weighted_prefix_cost: float
    weighted_total_cost: float
    huffman_weighted_prefix_cost: float
    compression_ratio: float
    huffman_compression_ratio: float
    _orig_quantized_flat: np.ndarray = field(repr=False)


@dataclass
class JpegGolinRoteResult:
    """Fullstendig resultat fra en JPEG-1 + Golin-Rote DP kjøring (koding + dekoding)."""

    color_mode: str
    quality: int
    weights: Tuple[float, float]
    int_weights: Tuple[int, int]
    orig_shape: Tuple[int, int]
    channels: Dict[str, ChannelEncodedData]
    reconstructed_rgb: np.ndarray
    channel_planes_orig: Dict[str, np.ndarray]
    raw_bits: int
    prefix_bits: int
    vli_bits: int
    total_bits: int
    huffman_prefix_bits: int
    huffman_total_bits: int
    compression_ratio: float
    huffman_compression_ratio: float
    cr_delta_vs_huffman_pct: float
    bpp: float
    huffman_bpp: float
    prefix_zeros: int
    prefix_ones: int
    prefix_zero_ratio_pct: float
    total_zeros: int
    total_ones: int
    total_zero_ratio_pct: float
    weighted_prefix_cost: float
    weighted_total_cost: float
    huffman_weighted_prefix_cost: float
    weighted_cost_saving_pct: float
    weighted_bpp: float
    mse: float
    psnr_db: float
    exact_entropy_roundtrip: bool
    all_codebooks_exact: bool


def _encode_single_channel(
    name: str,
    channel: np.ndarray,
    q_table: np.ndarray,
    w0: float,
    w1: float,
    raw_channel_bits: int,
) -> ChannelEncodedData:
    padded = _pad_channel(channel, 8, 8)
    h, w = padded.shape
    num_blocks_h, num_blocks_w = h // 8, w // 8
    blocks = (
        padded.reshape(num_blocks_h, 8, num_blocks_w, 8)
        .transpose(0, 2, 1, 3)
        .reshape(-1, 8, 8)
        - 128.0
    )

    dct_blocks = np.einsum("ij,njk,lk->nil", DCT_MATRIX, blocks, DCT_MATRIX)
    q_blocks = np.round(dct_blocks / q_table).astype(np.int32)
    flat_zz = q_blocks.reshape(-1, 64)[:, ZIGZAG_ORDER]
    num_blocks = flat_zz.shape[0]

    dc_symbols: List[int] = []
    dc_vli_list: List[str] = []
    ac_symbols: List[Tuple[int, int]] = []
    ac_vli_list: List[str] = []

    prev_dc = 0
    for row in flat_zz:
        dc_val = int(row[0])
        diff = dc_val - prev_dc
        prev_dc = dc_val
        cat = _bit_category(diff)
        dc_symbols.append(cat)
        if cat > 0:
            dc_vli_list.append(_vli_encode(diff, cat))

        run = 0
        for idx in range(1, 64):
            v = int(row[idx])
            if v == 0:
                run += 1
            else:
                while run >= 16:
                    ac_symbols.append((15, 0))
                    run -= 16
                ac_cat = _bit_category(v)
                ac_symbols.append((run, ac_cat))
                ac_vli_list.append(_vli_encode(v, ac_cat))
                run = 0
        if run > 0:
            ac_symbols.append((0, 0))

    dc_freq = Counter(dc_symbols)
    ac_freq = Counter(ac_symbols)

    dc_gr = build_golin_rote_codebook(dc_freq, w0=w0, w1=w1)
    ac_gr = build_golin_rote_codebook(ac_freq, w0=w0, w1=w1)

    dc_huff = build_huffman_codebook(dc_freq)
    ac_huff = build_huffman_codebook(ac_freq)

    dc_prefix_bits = encode_symbols(dc_symbols, dc_gr.codebook)
    ac_prefix_bits = encode_symbols(ac_symbols, ac_gr.codebook)
    dc_vli_bits = "".join(dc_vli_list)
    ac_vli_bits = "".join(ac_vli_list)

    prefix_zeros = dc_prefix_bits.count("0") + ac_prefix_bits.count("0")
    prefix_ones = dc_prefix_bits.count("1") + ac_prefix_bits.count("1")
    vli_zeros = dc_vli_bits.count("0") + ac_vli_bits.count("0")
    vli_ones = dc_vli_bits.count("1") + ac_vli_bits.count("1")

    total_zeros = prefix_zeros + vli_zeros
    total_ones = prefix_ones + vli_ones

    prefix_len = len(dc_prefix_bits) + len(ac_prefix_bits)
    vli_len = len(dc_vli_bits) + len(ac_vli_bits)
    total_len = prefix_len + vli_len

    huff_dc_bits = encode_symbols(dc_symbols, dc_huff.codebook)
    huff_ac_bits = encode_symbols(ac_symbols, ac_huff.codebook)
    huff_prefix_len = len(huff_dc_bits) + len(huff_ac_bits)
    huff_total_len = huff_prefix_len + vli_len
    huff_zeros = huff_dc_bits.count("0") + huff_ac_bits.count("0")
    huff_ones = huff_dc_bits.count("1") + huff_ac_bits.count("1")
    huff_w_prefix = huff_zeros * w0 + huff_ones * w1

    w_prefix = prefix_zeros * w0 + prefix_ones * w1
    w_total = total_zeros * w0 + total_ones * w1

    cr = raw_channel_bits / max(1, total_len)
    huff_cr = raw_channel_bits / max(1, huff_total_len)

    return ChannelEncodedData(
        name=name,
        padded_shape=(h, w),
        num_blocks=num_blocks,
        q_table=q_table,
        dc_codebook=dc_gr,
        ac_codebook=ac_gr,
        dc_huffman=dc_huff,
        ac_huffman=ac_huff,
        dc_freq=dc_freq,
        ac_freq=ac_freq,
        dc_prefix_bits=dc_prefix_bits,
        dc_vli_bits=dc_vli_bits,
        ac_prefix_bits=ac_prefix_bits,
        ac_vli_bits=ac_vli_bits,
        dc_symbol_count=len(dc_symbols),
        ac_symbol_count=len(ac_symbols),
        raw_channel_bits=raw_channel_bits,
        prefix_bits_len=prefix_len,
        vli_bits_len=vli_len,
        total_bits_len=total_len,
        huffman_prefix_bits_len=huff_prefix_len,
        huffman_total_bits_len=huff_total_len,
        prefix_zeros=prefix_zeros,
        prefix_ones=prefix_ones,
        total_zeros=total_zeros,
        total_ones=total_ones,
        weighted_prefix_cost=w_prefix,
        weighted_total_cost=w_total,
        huffman_weighted_prefix_cost=huff_w_prefix,
        compression_ratio=cr,
        huffman_compression_ratio=huff_cr,
        _orig_quantized_flat=flat_zz,
    )


def _decode_single_channel(enc: ChannelEncodedData) -> Tuple[np.ndarray, bool]:
    dc_syms = decode_symbols(enc.dc_prefix_bits, enc.dc_codebook.decode_tree, enc.dc_symbol_count)
    ac_syms = decode_symbols(enc.ac_prefix_bits, enc.ac_codebook.decode_tree, enc.ac_symbol_count)

    flat_rec = np.zeros((enc.num_blocks, 64), dtype=np.int32)

    dc_vli_pos = 0
    prev_dc = 0
    for b_idx in range(enc.num_blocks):
        cat = int(dc_syms[b_idx])
        if cat > 0:
            bits = enc.dc_vli_bits[dc_vli_pos : dc_vli_pos + cat]
            dc_vli_pos += cat
            diff = _vli_decode(bits, cat)
        else:
            diff = 0
        prev_dc += diff
        flat_rec[b_idx, 0] = prev_dc

    ac_sym_idx = 0
    ac_vli_pos = 0
    for b_idx in range(enc.num_blocks):
        coeff_pos = 1
        while coeff_pos < 64 and ac_sym_idx < len(ac_syms):
            run, cat = ac_syms[ac_sym_idx]
            ac_sym_idx += 1
            if run == 0 and cat == 0:
                break
            if run == 15 and cat == 0:
                coeff_pos += 16
                continue
            coeff_pos += run
            if coeff_pos >= 64:
                break
            bits = enc.ac_vli_bits[ac_vli_pos : ac_vli_pos + cat]
            ac_vli_pos += cat
            flat_rec[b_idx, coeff_pos] = _vli_decode(bits, cat)
            coeff_pos += 1

    exact_roundtrip = bool(np.array_equal(flat_rec, enc._orig_quantized_flat))

    q_blocks = flat_rec[:, INV_ZIGZAG_ORDER].reshape(-1, 8, 8).astype(np.float64)
    deq_blocks = q_blocks * enc.q_table
    rec_blocks = np.einsum("ji,njk,kl->nil", DCT_MATRIX, deq_blocks, DCT_MATRIX) + 128.0

    h, w = enc.padded_shape
    nh, nw = h // 8, w // 8
    channel_rec = rec_blocks.reshape(nh, nw, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)
    return channel_rec, exact_roundtrip


def compress_and_decompress_jpeg_golin_rote(
    rgb_image: np.ndarray,
    w0: float = 1.0,
    w1: float = 1.0,
    quality: int = 75,
    color_mode: str = "YCbCr 4:2:0",
) -> JpegGolinRoteResult:
    """Kjører fullstendig JPEG-1 koding og dekoding med Golin-Rote DP for bokstavvekter (w0, w1)."""
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError("Forventet et RGB-bilde med form (H, W, 3).")

    orig_h, orig_w, _ = rgb_image.shape
    q_luma = scale_quant_table(Q_LUMA_BASE, quality)
    q_chroma = scale_quant_table(Q_CHROMA_BASE, quality)

    channels_in: Dict[str, Tuple[np.ndarray, np.ndarray, int]] = {}
    planes_orig: Dict[str, np.ndarray] = {}

    if color_mode.startswith("YCbCr"):
        subsampling = color_mode.split()[1]
        y, cb, cr = rgb_to_ycbcr(rgb_image)
        planes_orig = {"Y": y, "Cb": cb, "Cr": cr}

        mult_h = 16 if subsampling == "4:2:0" else 8
        mult_w = 16 if subsampling in ("4:2:0", "4:2:2") else 8
        y_pad = _pad_channel(y, mult_h, mult_w)
        cb_pad = _pad_channel(cb, mult_h, mult_w)
        cr_pad = _pad_channel(cr, mult_h, mult_w)

        cb_sub = _downsample(cb_pad, subsampling)
        cr_sub = _downsample(cr_pad, subsampling)

        raw_per_ch = orig_h * orig_w * 8
        channels_in["Y"] = (y_pad, q_luma, raw_per_ch)
        channels_in["Cb"] = (cb_sub, q_chroma, raw_per_ch)
        channels_in["Cr"] = (cr_sub, q_chroma, raw_per_ch)
        raw_bits = orig_h * orig_w * 24

    elif color_mode == "RGB (direkte)":
        subsampling = "4:4:4"
        arr = rgb_image.astype(np.float64)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        planes_orig = {"R": r, "G": g, "B": b}
        raw_per_ch = orig_h * orig_w * 8
        channels_in["R"] = (r, q_luma, raw_per_ch)
        channels_in["G"] = (g, q_luma, raw_per_ch)
        channels_in["B"] = (b, q_luma, raw_per_ch)
        raw_bits = orig_h * orig_w * 24

    elif color_mode == "Gråtone (Y)":
        subsampling = "4:4:4"
        y, _, _ = rgb_to_ycbcr(rgb_image)
        planes_orig = {"Y": y}
        raw_bits = orig_h * orig_w * 8
        channels_in["Y"] = (y, q_luma, raw_bits)

    else:
        raise ValueError(f"Ukjent fargemodus: {color_mode}")

    encoded_channels: Dict[str, ChannelEncodedData] = {}
    decoded_planes: Dict[str, np.ndarray] = {}
    all_roundtrip_ok = True
    all_cb_exact = True

    for ch_name, (ch_data, qt, ch_raw_bits) in channels_in.items():
        enc = _encode_single_channel(ch_name, ch_data, qt, w0, w1, ch_raw_bits)
        encoded_channels[ch_name] = enc
        rec_plane, ok = _decode_single_channel(enc)
        decoded_planes[ch_name] = rec_plane
        all_roundtrip_ok = all_roundtrip_ok and ok
        all_cb_exact = all_cb_exact and enc.dc_codebook.exact and enc.ac_codebook.exact

    if color_mode.startswith("YCbCr"):
        y_rec = decoded_planes["Y"][:orig_h, :orig_w]
        cb_rec = _upsample(decoded_planes["Cb"], orig_h, orig_w, subsampling)
        cr_rec = _upsample(decoded_planes["Cr"], orig_h, orig_w, subsampling)
        rec_rgb = ycbcr_to_rgb(y_rec, cb_rec, cr_rec)
        ref_for_psnr = rgb_image.astype(np.float64)
        rec_for_psnr = rec_rgb.astype(np.float64)
    elif color_mode == "RGB (direkte)":
        rec_rgb = np.stack(
            [
                decoded_planes["R"][:orig_h, :orig_w],
                decoded_planes["G"][:orig_h, :orig_w],
                decoded_planes["B"][:orig_h, :orig_w],
            ],
            axis=-1,
        )
        rec_rgb = np.clip(np.round(rec_rgb), 0, 255).astype(np.uint8)
        ref_for_psnr = rgb_image.astype(np.float64)
        rec_for_psnr = rec_rgb.astype(np.float64)
    else:
        y_rec = np.clip(np.round(decoded_planes["Y"][:orig_h, :orig_w]), 0, 255).astype(np.uint8)
        rec_rgb = np.stack([y_rec, y_rec, y_rec], axis=-1)
        ref_for_psnr = planes_orig["Y"]
        rec_for_psnr = decoded_planes["Y"][:orig_h, :orig_w]

    mse = float(np.mean((ref_for_psnr - rec_for_psnr) ** 2))
    psnr = float("inf") if mse < 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse))

    prefix_bits = sum(c.prefix_bits_len for c in encoded_channels.values())
    vli_bits = sum(c.vli_bits_len for c in encoded_channels.values())
    total_bits = prefix_bits + vli_bits

    huff_prefix_bits = sum(c.huffman_prefix_bits_len for c in encoded_channels.values())
    huff_total_bits = sum(c.huffman_total_bits_len for c in encoded_channels.values())

    prefix_zeros = sum(c.prefix_zeros for c in encoded_channels.values())
    prefix_ones = sum(c.prefix_ones for c in encoded_channels.values())
    total_zeros = sum(c.total_zeros for c in encoded_channels.values())
    total_ones = sum(c.total_ones for c in encoded_channels.values())

    w_prefix_cost = sum(c.weighted_prefix_cost for c in encoded_channels.values())
    w_total_cost = sum(c.weighted_total_cost for c in encoded_channels.values())
    huff_w_prefix_cost = sum(c.huffman_weighted_prefix_cost for c in encoded_channels.values())

    num_pixels = orig_h * orig_w
    cr = raw_bits / max(1, total_bits)
    huff_cr = raw_bits / max(1, huff_total_bits)
    cr_delta_pct = ((cr - huff_cr) / max(1e-9, huff_cr)) * 100.0
    w_saving_pct = ((huff_w_prefix_cost - w_prefix_cost) / max(1e-9, huff_w_prefix_cost)) * 100.0

    first_cb = next(iter(encoded_channels.values())).dc_codebook

    return JpegGolinRoteResult(
        color_mode=color_mode,
        quality=quality,
        weights=(float(w0), float(w1)),
        int_weights=first_cb.int_weights,
        orig_shape=(orig_h, orig_w),
        channels=encoded_channels,
        reconstructed_rgb=rec_rgb,
        channel_planes_orig=planes_orig,
        raw_bits=raw_bits,
        prefix_bits=prefix_bits,
        vli_bits=vli_bits,
        total_bits=total_bits,
        huffman_prefix_bits=huff_prefix_bits,
        huffman_total_bits=huff_total_bits,
        compression_ratio=cr,
        huffman_compression_ratio=huff_cr,
        cr_delta_vs_huffman_pct=cr_delta_pct,
        bpp=total_bits / num_pixels,
        huffman_bpp=huff_total_bits / num_pixels,
        prefix_zeros=prefix_zeros,
        prefix_ones=prefix_ones,
        prefix_zero_ratio_pct=(prefix_zeros / max(1, prefix_zeros + prefix_ones)) * 100.0,
        total_zeros=total_zeros,
        total_ones=total_ones,
        total_zero_ratio_pct=(total_zeros / max(1, total_zeros + total_ones)) * 100.0,
        weighted_prefix_cost=w_prefix_cost,
        weighted_total_cost=w_total_cost,
        huffman_weighted_prefix_cost=huff_w_prefix_cost,
        weighted_cost_saving_pct=w_saving_pct,
        weighted_bpp=w_total_cost / num_pixels,
        mse=mse,
        psnr_db=psnr,
        exact_entropy_roundtrip=all_roundtrip_ok,
        all_codebooks_exact=all_cb_exact,
    )
