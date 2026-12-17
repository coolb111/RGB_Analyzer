"""Extract RGB statistics from a Pillow image."""


from hashlib import sha256

import numpy as np
from PIL import Image, ImageOps


RGB_FEATURE_COLUMNS = [
    'mean_r', 'mean_g', 'mean_b', 'std_r', 'std_g', 'std_b', 'brightness',
    'contrast', 'saturation', 'bright_pixel_ratio', 'dark_pixel_ratio',
    'mid_pixel_ratio', 'warm_ratio', 'cool_ratio', 'green_ratio', 'vivid_ratio',
    'muted_ratio', 'color_balance', 'colorfulness', 'palette_entropy',
    'dominant_color_share', 'coarse_unique_ratio', 'dynamic_range',
    'extreme_range', 'edge_density', 'q05_brightness', 'q10_brightness',
    'q25_brightness', 'q50_brightness', 'q75_brightness', 'q90_brightness',
    'q95_brightness', 'shadow_pressure', 'highlight_pressure', 'dominant_channel',
]

RGB_PARAMETERS = {
    'dark_threshold': 70.0, 'bright_threshold': 185.0,
    'vivid_threshold': 78.0, 'muted_threshold': 26.0,
    'entropy_bins': 16, 'color_quantization_bins': 8, 'max_image_side': 700,
}


def _entropy(values: np.ndarray, bins: int = 16) -> float:
    hist, _ = np.histogram(values, bins=bins, range=(0, 255))
    hist = hist.astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)) / np.log2(bins))


def pixel_digest(image):
    """Hash the prepared size and RGB pixels without including file metadata."""
    digest = sha256(str(image.size).encode())
    digest.update(image.tobytes())
    return digest


def prepare_rgb(image: Image.Image) -> Image.Image:
    """Read-only RGB preparation; reuse pixels already oriented and converted."""
    image.load()
    if image.getexif().get(274) in (2, 3, 4, 5, 6, 7, 8):
        image = ImageOps.exif_transpose(image)
    return image if image.mode == "RGB" else image.convert("RGB")


def letterbox_geometry(source, target):
    """Return the source dimensions and centered content rectangle (x, y, w, h)."""
    scale = min(t / s for s, t in zip(source, target, strict=True))
    width, height = (max(1, round(length * scale)) for length in source)
    return (*source, (target[0] - width) // 2, (target[1] - height) // 2, width, height)


def letterbox_mask(geometry, target):
    _, _, x, y, width, height = geometry
    mask = np.zeros(target[::-1], dtype=bool)
    mask[y:y+height, x:x+width] = True
    return mask


def letterbox(image, target, *, fill=0, geometry=None):
    geometry = geometry or letterbox_geometry(image.size, target)
    _, _, x, y, width, height = geometry
    canvas = Image.new(image.mode, target, fill)
    canvas.paste(image.resize((width, height), Image.Resampling.BILINEAR), (x, y))
    return canvas, geometry, letterbox_mask(geometry, target)


def _safe_resize(image: Image.Image, max_image_side: int = 700) -> Image.Image:
    image = prepare_rgb(image)
    w, h = image.size
    max_side = max(w, h)

    if max_side <= max_image_side:
        return image

    scale = max_image_side / max_side
    return image.resize((max(1, int(w * scale)), max(1, int(h * scale))))


def extract_rgb_features(image: Image.Image) -> dict:
    image = _safe_resize(image, RGB_PARAMETERS['max_image_side'])
    arr = np.asarray(image, dtype=np.float32)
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

    q05, q10, q25, q50, q75, q90, q95 = map(float, np.quantile(
        brightness_px, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]))

    bright_pixel_ratio = float(np.mean(brightness_px > RGB_PARAMETERS['bright_threshold']))
    dark_pixel_ratio = float(np.mean(brightness_px < RGB_PARAMETERS['dark_threshold']))
    mid_pixel_ratio = float(np.mean((brightness_px >= 85.0) & (brightness_px <= 175.0)))

    warm_ratio = float(np.mean((r > g + 8.0) & (r > b + 8.0)))
    cool_ratio = float(np.mean((b > r + 8.0) & (b > g + 8.0)))
    green_ratio = float(np.mean((g > r + 8.0) & (g > b + 8.0)))

    vivid_ratio = float(np.mean(chroma > RGB_PARAMETERS['vivid_threshold']))
    muted_ratio = float(np.mean(chroma < RGB_PARAMETERS['muted_threshold']))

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

    entropy_r = _entropy(r, RGB_PARAMETERS['entropy_bins'])
    entropy_g = _entropy(g, RGB_PARAMETERS['entropy_bins'])
    entropy_b = _entropy(b, RGB_PARAMETERS['entropy_bins'])
    palette_entropy = float((entropy_r + entropy_g + entropy_b) / 3.0)

    bins = RGB_PARAMETERS['color_quantization_bins']
    q = np.floor(pixels * (bins / 256.0)).astype(np.int32)
    packed = q[:, 0] * bins * bins + q[:, 1] * bins + q[:, 2]
    counts = np.bincount(packed, minlength=bins ** 3).astype(np.float64)

    dominant_color_share = float(counts.max() / max(1.0, counts.sum()))
    coarse_unique_ratio = float(np.count_nonzero(counts) / float(bins ** 3))

    dynamic_range = float((q90 - q10) / 255.0)
    extreme_range = float((q95 - q05) / 255.0)
    shadow_pressure = float((RGB_PARAMETERS['dark_threshold'] - min(q25, RGB_PARAMETERS['dark_threshold'])) / RGB_PARAMETERS['dark_threshold']) if RGB_PARAMETERS['dark_threshold'] else 0.0
    highlight_pressure = float(max(q75 - RGB_PARAMETERS['bright_threshold'], 0.0) / (255.0 - RGB_PARAMETERS['bright_threshold'])) if RGB_PARAMETERS['bright_threshold'] < 255 else 0.0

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


RGB_DELTA = 8.0


def rgb_metadata():
    return {'features': list(RGB_FEATURE_COLUMNS),
            'rgb_feature_config': dict(RGB_PARAMETERS),
            'mid_brightness': [85, 175], 'channel_margin': 8,
            'pixel_preparation': 'EXIF -> RGB8 -> max side 700, Pillow resize'}


def greater(values, threshold, delta):
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError('Ширина мягкого порога должна быть положительной.')
    return np.clip((values - threshold + delta) / (2 * delta), 0., 1.)


def rgb_soft_overrides(rgb):
    r, g, b = np.asarray(rgb, dtype=np.float32).reshape(-1, 3).T
    intensity = (r + g + b) / 3.
    chroma = np.maximum.reduce((r, g, b)) - np.minimum.reduce((r, g, b))
    above = lambda x, t: greater(x, t, RGB_DELTA)
    below = lambda x, t: 1 - above(x, t)
    weights = {
        'dark_pixel_ratio': below(intensity, 70), 'bright_pixel_ratio': above(intensity, 185),
        'mid_pixel_ratio': np.minimum(above(intensity, 85), below(intensity, 175)),
        'warm_ratio': np.minimum(above(r-g, 8), above(r-b, 8)),
        'cool_ratio': np.minimum(above(b-r, 8), above(b-g, 8)),
        'green_ratio': np.minimum(above(g-r, 8), above(g-b, 8)),
        'vivid_ratio': above(chroma, 78), 'muted_ratio': below(chroma, 26),
    }
    return {name: round(float(value.mean()), 4) for name, value in weights.items()}
