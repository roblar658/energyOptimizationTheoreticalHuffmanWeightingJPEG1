"""
Generatorer for ulike fargekontekster (både innebygde ekte testbilder i
assets/test_images/ og 8 syntetiske testscener) samt innlasting av egne bilder.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_IMAGES_DIR = PROJECT_ROOT / "assets" / "test_images"
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class ColorContextSpec:
    key: str
    name: str
    short_name: str
    description: str
    is_photo: bool = False
    image_path: Optional[Path] = None


def _discover_bundled_test_images() -> List[ColorContextSpec]:
    """Finner og registrerer ekte testbilder i assets/test_images/."""
    specs: List[ColorContextSpec] = []
    if not TEST_IMAGES_DIR.exists():
        return specs

    known_meta = {
        "WIN_20261107_13_21_02_Pro.jpg": (
            "photo_win_20261107",
            "Testbilde 1 (WIN_20261107)",
            "Testbilde 1",
            "Ekte testbilde (WIN_20261107_13_21_02_Pro.jpg): kjøligere lys, lys vegg og mørk genser.",
        ),
        "bilde.jpg": (
            "photo_bilde",
            "Testbilde 2 (bilde.jpg)",
            "Testbilde 2",
            "Ekte testbilde (bilde.jpg): varmere rombelysning, hudtoner og mørk bakgrunn/gardin.",
        ),
    }

    files = sorted(
        p for p in TEST_IMAGES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    )
    # Sørg for stabil rekkefølge med de to kjente testbildene først
    ordered: List[Path] = []
    for preferred in ("WIN_20261107_13_21_02_Pro.jpg", "bilde.jpg"):
        for f in files:
            if f.name == preferred:
                ordered.append(f)
    for f in files:
        if f not in ordered:
            ordered.append(f)

    extra_idx = 3
    for fpath in ordered:
        if fpath.name in known_meta:
            key, name, short_name, desc = known_meta[fpath.name]
        else:
            stem_clean = "".join(ch if ch.isalnum() else "_" for ch in fpath.stem.lower()).strip("_")
            key = f"photo_{stem_clean or extra_idx}"
            short_name = f"Testbilde {extra_idx}"
            name = f"Testbilde {extra_idx} ({fpath.stem[:14]})"
            desc = f"Ekte testbilde lastet fra assets/test_images/{fpath.name}."
            extra_idx += 1
        specs.append(
            ColorContextSpec(
                key=key,
                name=name,
                short_name=short_name,
                description=desc,
                is_photo=True,
                image_path=fpath,
            )
        )
    return specs


SYNTHETIC_CONTEXT_SPECS: List[ColorContextSpec] = [
    ColorContextSpec(
        key="natural",
        name="Naturlig (Balansert)",
        short_name="Naturlig",
        description="Balansert luminans og krominans med myke gradienter og moderat tekstur.",
    ),
    ColorContextSpec(
        key="high_chroma",
        name="Høy krominans (Fargerik)",
        short_name="Høy krominans",
        description="Sterke, mettede fargeoverganger med høy energi i både Cb- og Cr-kanalene.",
    ),
    ColorContextSpec(
        key="dark_low_key",
        name="Mørk (Lav-key)",
        short_name="Mørk (Lav-key)",
        description="Mørk scene med lav gjennomsnittlig luminans (Y) og dempede fargetoner.",
    ),
    ColorContextSpec(
        key="bright_high_key",
        name="Lys (Høy-key)",
        short_name="Lys (Høy-key)",
        description="Lys pastellscene med høy luminans og myke overganger.",
    ),
    ColorContextSpec(
        key="warm_cr",
        name="Varm (Rød/Oransje - Cr)",
        short_name="Varm (Cr)",
        description="Rød- og oransjedominert fargekontekst med høy Cr-energi og lav Cb-varians.",
    ),
    ColorContextSpec(
        key="cool_cb",
        name="Kald (Blå/Cyan - Cb)",
        short_name="Kald (Cb)",
        description="Blå- og cyandominert fargekontekst med høy Cb-energi og lav Cr-varians.",
    ),
    ColorContextSpec(
        key="monochrome",
        name="Monokrom (Lav metning)",
        short_name="Monokrom",
        description="Akromatisk bilde (R=G=B) med rik Y-tekstur og null krominansvarians.",
    ),
    ColorContextSpec(
        key="high_texture",
        name="Høy tekstur (Kanter)",
        short_name="Høy tekstur",
        description="Skarpe geometriske kanter, sjakkmønster og høyfrekvente detaljer.",
    ),
]

BUNDLED_PHOTO_SPECS: List[ColorContextSpec] = _discover_bundled_test_images()
COLOR_CONTEXT_SPECS: List[ColorContextSpec] = BUNDLED_PHOTO_SPECS + SYNTHETIC_CONTEXT_SPECS
COLOR_CONTEXT_MAP: Dict[str, ColorContextSpec] = {s.key: s for s in COLOR_CONTEXT_SPECS}


def _to_uint8_rgb(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    img = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def load_custom_image(filepath: str | Path, max_size: int = 384) -> Tuple[np.ndarray, str]:
    """
    Laster et valgfritt bilde (PNG/JPG/BMP/TIFF) som RGB uint8 numpy-array.
    Skalerer proporsjonalt ned dersom lengste side overstiger max_size.
    """
    path = Path(filepath)
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max_size > 0 and max(w, h) > max_size:
            scale = max_size / float(max(w, h))
            new_w = max(16, int(round(w * scale)))
            new_h = max(16, int(round(h * scale)))
            im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.uint8)
    return arr, path.name


def generate_color_context(key: str, size: int = 256, seed: int = 42) -> np.ndarray:
    """
    Returnerer et RGB uint8-bilde for valgt fargekontekst.
    For innebygde ekte testbilder lastes filen fra assets/test_images/ og skaleres
    proporsjonalt til maks lengde = max(size, 224) (eller size hvis spesifisert).
    """
    spec = COLOR_CONTEXT_MAP.get(key)
    if spec is not None and spec.is_photo and spec.image_path is not None:
        arr, _ = load_custom_image(spec.image_path, max_size=max(128, int(size)))
        return arr

    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    xn = x / max(1.0, size - 1.0)
    yn = y / max(1.0, size - 1.0)

    if key == "natural":
        sky = 1.0 - yn
        hills = 0.5 + 0.5 * np.sin(6.0 * xn + 0.8 * np.cos(4.0 * yn))
        sun = np.exp(-((xn - 0.72) ** 2 + (yn - 0.25) ** 2) / 0.025)
        tex = rng.normal(0.0, 5.5, (size, size))
        r = 65 + 110 * sky + 55 * hills + 70 * sun + tex
        g = 95 + 85 * sky + 45 * np.sin(5.0 * yn) + 55 * sun + tex * 0.8
        b = 120 + 95 * sky - 40 * hills + 20 * sun + tex * 0.7
        return _to_uint8_rgb(r, g, b)

    if key == "high_chroma":
        angle = 2.0 * np.pi * (xn * 1.5 + 0.35 * np.sin(6.0 * yn))
        checker = ((np.floor(xn * 8) + np.floor(yn * 8)) % 2) * 0.35
        r = 128 + 122 * np.sin(angle) + 30 * np.cos(14.0 * yn) - 40 * checker
        g = 128 + 122 * np.sin(angle + 2.0 * np.pi / 3.0) + 30 * np.sin(12.0 * xn) + 35 * checker
        b = 128 + 122 * np.sin(angle + 4.0 * np.pi / 3.0) - 30 * np.cos(10.0 * (xn + yn))
        return _to_uint8_rgb(r, g, b)

    if key == "dark_low_key":
        glow1 = np.exp(-((xn - 0.35) ** 2 + (yn - 0.45) ** 2) / 0.03)
        glow2 = np.exp(-((xn - 0.70) ** 2 + (yn - 0.65) ** 2) / 0.02)
        wave = 14.0 * np.sin(8.0 * xn) * np.cos(6.0 * yn)
        noise = rng.normal(0.0, 2.5, (size, size))
        r = 18 + 95 * glow1 + 40 * glow2 + wave * 0.5 + noise
        g = 22 + 65 * glow1 + 75 * glow2 + wave * 0.4 + noise
        b = 32 + 45 * glow1 + 115 * glow2 + wave * 0.6 + noise
        return _to_uint8_rgb(r, g, b)

    if key == "bright_high_key":
        soft1 = 0.5 + 0.5 * np.sin(4.0 * xn + 2.0 * yn)
        soft2 = 0.5 + 0.5 * np.cos(5.0 * yn - 3.0 * xn)
        noise = rng.normal(0.0, 3.0, (size, size))
        r = 205 + 42 * soft1 + 8 * soft2 + noise
        g = 200 + 30 * soft2 + 18 * (1.0 - soft1) + noise
        b = 210 + 36 * (0.5 * soft1 + 0.5 * soft2) + noise
        return _to_uint8_rgb(r, g, b)

    if key == "warm_cr":
        rad = np.sqrt((xn - 0.5) ** 2 + (yn - 0.55) ** 2)
        rings = 0.5 + 0.5 * np.cos(18.0 * rad)
        tex = 15.0 * np.sin(10.0 * xn) * np.cos(9.0 * yn) + rng.normal(0.0, 4.0, (size, size))
        r = 185 + 65 * (1.0 - yn) + 25 * rings + tex
        g = 75 + 95 * (1.0 - rad) + 25 * np.sin(8.0 * xn) + tex * 0.6
        b = 28 + 30 * rings + 15 * yn + tex * 0.3
        return _to_uint8_rgb(r, g, b)

    if key == "cool_cb":
        ripples = np.sin(14.0 * xn + 4.0 * np.sin(8.0 * yn)) * np.cos(10.0 * yn)
        depth = 0.5 + 0.5 * np.cos(3.5 * (xn + yn))
        tex = rng.normal(0.0, 4.0, (size, size))
        r = 25 + 45 * depth + 20 * ripples + tex * 0.4
        g = 95 + 85 * (1.0 - yn) + 35 * ripples + tex * 0.7
        b = 175 + 75 * depth + 30 * np.cos(12.0 * xn) + tex
        return _to_uint8_rgb(r, g, b)

    if key == "monochrome":
        zones = np.sin(35.0 * (xn - 0.5) ** 2 + 35.0 * (yn - 0.5) ** 2)
        bars = np.sin(24.0 * xn) * np.cos(16.0 * yn)
        grad = 128 + 55 * (xn - yn) + 45 * zones + 30 * bars + rng.normal(0.0, 6.0, (size, size))
        return _to_uint8_rgb(grad, grad, grad)

    if key == "high_texture":
        c1 = ((np.floor(x / 12.0) + np.floor(y / 12.0)) % 2) * 140.0
        stripes = (np.sin(x * 0.75) > 0).astype(np.float64) * 70.0
        diag = (np.cos((x + y) * 0.55) > 0).astype(np.float64) * 65.0
        noise = rng.normal(0.0, 14.0, (size, size))
        r = 35 + c1 + stripes * 0.8 + noise
        g = 30 + (140.0 - c1) * 0.8 + diag + noise
        b = 40 + stripes * 0.6 + diag * 0.9 + noise
        return _to_uint8_rgb(r, g, b)

    raise ValueError(f"Ukjent fargekontekst: {key}")
