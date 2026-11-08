"""Extract RGB statistics from a Pillow image."""

import numpy as np
from PIL import Image, ImageOps


def _entropy(values: np.ndarray, bins: int = 16) -> float:
    hist, _ = np.histogram(values, bins=bins, range=(0, 255))
    hist = hist.astype(np.float64)
    total = hist.sum()

    if total <= 0:
        return 0.0

    p = hist / total
    p = p[p > 0]
    entropy = -np.sum(p * np.log2(p))
    max_entropy = np.log2(bins)

    if max_entropy <= 0:
        return 0.0

    return float(entropy / max_entropy)


def _safe_resize(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    w, h = image.size
    max_side = max(w, h)

    if max_side <= 700:
        return image

    scale = 700 / max_side
    return image.resize((max(1, int(w * scale)), max(1, int(h * scale))))


def extract_rgb_features(image: Image.Image) -> dict:
    image = _safe_resize(image)
    arr = np.asarray(image).astype(np.float32)
    pixels = arr.reshape(-1, 3)

    r = pixels[:, 0]
    g = pixels[:, 1]
    b = pixels[:, 2]

    brightness_px = (r + g + b) / 3.0
    max_rgb = np.max(pixels, axis=1)
    min_rgb = np.min(pixels, axis=1)
    chroma = max_rgb - min_rgb

    mean_r = float(np.mean(r))
    mean_g = float(np.mean(g))
    mean_b = float(np.mean(b))

    std_r = float(np.std(r))
    std_g = float(np.std(g))
    std_b = float(np.std(b))

    brightness = float(np.mean(brightness_px))
    contrast = float(np.std(brightness_px))
    saturation = float(np.mean(chroma / np.maximum(max_rgb, 1.0)))

    q05 = float(np.quantile(brightness_px, 0.05))
    q10 = float(np.quantile(brightness_px, 0.10))
    q25 = float(np.quantile(brightness_px, 0.25))
    q50 = float(np.quantile(brightness_px, 0.50))
    q75 = float(np.quantile(brightness_px, 0.75))
    q90 = float(np.quantile(brightness_px, 0.90))
    q95 = float(np.quantile(brightness_px, 0.95))

    bright_pixel_ratio = float(np.mean(brightness_px > 185.0))
    dark_pixel_ratio = float(np.mean(brightness_px < 70.0))
    mid_pixel_ratio = float(np.mean((brightness_px >= 85.0) & (brightness_px <= 175.0)))

    warm_ratio = float(np.mean((r > g + 8.0) & (r > b + 8.0)))
    cool_ratio = float(np.mean((b > r + 8.0) & (b > g + 8.0)))
    green_ratio = float(np.mean((g > r + 8.0) & (g > b + 8.0)))

    vivid_ratio = float(np.mean(chroma > 78.0))
    muted_ratio = float(np.mean(chroma < 26.0))

    color_balance = float(
        1.0 - (
            abs(mean_r - mean_g)
            + abs(mean_r - mean_b)
            + abs(mean_g - mean_b)
        ) / (3.0 * 255.0)
    )

    rg = r - g
    yb = 0.5 * (r + g) - b

    colorfulness = float(
        (
            np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2)
            + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
            + 0.6 * np.mean(chroma)
        ) / 255.0
    )

    entropy_r = _entropy(r)
    entropy_g = _entropy(g)
    entropy_b = _entropy(b)
    palette_entropy = float((entropy_r + entropy_g + entropy_b) / 3.0)

    q = np.floor(pixels / 32.0).astype(np.int32)
    packed = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    counts = np.bincount(packed, minlength=512).astype(np.float64)

    dominant_color_share = float(counts.max() / max(1.0, counts.sum()))
    coarse_unique_ratio = float(np.count_nonzero(counts) / 512.0)

    dynamic_range = float((q90 - q10) / 255.0)
    extreme_range = float((q95 - q05) / 255.0)
    shadow_pressure = float((70.0 - min(q25, 70.0)) / 70.0)
    highlight_pressure = float(max(q75 - 185.0, 0.0) / 70.0)

    gray = arr.mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1)).mean() if gray.shape[1] > 1 else 0.0
    gy = np.abs(np.diff(gray, axis=0)).mean() if gray.shape[0] > 1 else 0.0
    edge_density = float((gx + gy) / (2.0 * 255.0))

    dominant_channel = "R"
    if mean_g >= mean_r and mean_g >= mean_b:
        dominant_channel = "G"
    elif mean_b >= mean_r and mean_b >= mean_g:
        dominant_channel = "B"

    return {
        "mean_r": round(mean_r, 2),
        "mean_g": round(mean_g, 2),
        "mean_b": round(mean_b, 2),
        "std_r": round(std_r, 2),
        "std_g": round(std_g, 2),
        "std_b": round(std_b, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "saturation": round(saturation, 4),
        "bright_pixel_ratio": round(bright_pixel_ratio, 4),
        "dark_pixel_ratio": round(dark_pixel_ratio, 4),
        "mid_pixel_ratio": round(mid_pixel_ratio, 4),
        "warm_ratio": round(warm_ratio, 4),
        "cool_ratio": round(cool_ratio, 4),
        "green_ratio": round(green_ratio, 4),
        "vivid_ratio": round(vivid_ratio, 4),
        "muted_ratio": round(muted_ratio, 4),
        "color_balance": round(color_balance, 4),
        "colorfulness": round(colorfulness, 4),
        "palette_entropy": round(palette_entropy, 4),
        "dominant_color_share": round(dominant_color_share, 4),
        "coarse_unique_ratio": round(coarse_unique_ratio, 4),
        "dynamic_range": round(dynamic_range, 4),
        "extreme_range": round(extreme_range, 4),
        "edge_density": round(edge_density, 4),
        "q05_brightness": round(q05, 2),
        "q10_brightness": round(q10, 2),
        "q25_brightness": round(q25, 2),
        "q50_brightness": round(q50, 2),
        "q75_brightness": round(q75, 2),
        "q90_brightness": round(q90, 2),
        "q95_brightness": round(q95, 2),
        "shadow_pressure": round(shadow_pressure, 4),
        "highlight_pressure": round(highlight_pressure, 4),
        "dominant_channel": dominant_channel,
    }


