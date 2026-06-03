from __future__ import annotations

from PIL import Image, ImageOps
import numpy as np


def _clip(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def _clip01(value: float) -> float:
    return _clip(value, 0.0, 1.0)


def _mid_pref(x: float, center: float, width: float) -> float:
    if width <= 0.0:
        return 0.0
    return _clip01(1.0 - abs(x - center) / width)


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


def _weighted_mean(items: list[tuple[float, float]]) -> float:
    total = sum(weight for _, weight in items)

    if total <= 0:
        return 0.0

    return _clip01(sum(_clip01(value) * weight for value, weight in items) / total)


def _weighted_geo(items: list[tuple[float, float]]) -> float:
    total = sum(weight for _, weight in items)

    if total <= 0:
        return 0.0

    eps = 1e-6
    value = np.exp(sum(weight * np.log(max(eps, _clip01(item))) for item, weight in items) / total)
    return _clip01(float(value))


def _score(positive: float, negative: float, base: float, gain: float, damping: float) -> float:
    positive = _clip01(positive)
    negative = _clip01(negative)
    value = 100.0 * (base + gain * positive * (1.0 - damping * negative))
    return round(_clip(value, 0.0, 100.0), 1)


def _safe_resize(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    w, h = image.size
    max_side = max(w, h)

    if max_side <= 700:
        return image

    scale = 700 / max_side
    return image.resize((max(1, int(w * scale)), max(1, int(h * scale))))


def _compute_features(image: Image.Image) -> dict:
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


def _score_personality(f: dict) -> tuple[dict, dict]:
    brightness = _clip01(f["brightness"] / 255.0)
    contrast = _clip01(f["contrast"] / 90.0)
    saturation = _clip01(f["saturation"])
    balance = _clip01(f["color_balance"])
    warm = _clip01(f["warm_ratio"])
    cool = _clip01(f["cool_ratio"])
    green = _clip01(f["green_ratio"])
    vivid = _clip01(f["vivid_ratio"])
    muted = _clip01(f["muted_ratio"])
    colorfulness = _clip01(f["colorfulness"])
    entropy = _clip01(f["palette_entropy"])
    dominant = _clip01(f["dominant_color_share"])
    unique = _clip01(f["coarse_unique_ratio"] / 0.32)
    dynamic = _clip01(f["dynamic_range"])
    edge = _clip01(f["edge_density"] / 0.20)
    bright = _clip01(f["bright_pixel_ratio"])
    dark = _clip01(f["dark_pixel_ratio"])
    mid = _clip01(f["mid_pixel_ratio"])
    shadow = _clip01(f["shadow_pressure"])
    highlight = _clip01(f["highlight_pressure"])

    warm_bias = _clip01((warm - cool + 1.0) / 2.0)
    cold_bias = _clip01((cool - warm + 1.0) / 2.0)

    color_activity = _weighted_mean([
        (colorfulness, 0.34),
        (vivid, 0.23),
        (saturation, 0.18),
        (dynamic, 0.15),
        (1.0 - muted, 0.10),
    ])

    palette_variety = _weighted_mean([
        (entropy, 0.34),
        (unique, 0.26),
        (colorfulness, 0.18),
        (dynamic, 0.12),
        (1.0 - dominant, 0.10),
    ])

    visual_order = _weighted_mean([
        (balance, 0.30),
        (mid, 0.20),
        (_mid_pref(brightness, 0.56, 0.38), 0.20),
        (_mid_pref(contrast, 0.28, 0.35), 0.16),
        (1.0 - edge, 0.14),
    ])

    softness = _weighted_mean([
        (balance, 0.28),
        (warm_bias, 0.24),
        (muted, 0.14),
        (_mid_pref(contrast, 0.26, 0.35), 0.17),
        (_mid_pref(brightness, 0.58, 0.42), 0.17),
    ])

    tension = _weighted_mean([
        (dark, 0.24),
        (cool, 0.20),
        (contrast, 0.18),
        (edge, 0.14),
        (1.0 - balance, 0.12),
        (shadow, 0.12),
    ])

    low_information = _weighted_mean([
        (muted, 0.26),
        (dominant, 0.22),
        (1.0 - entropy, 0.20),
        (1.0 - unique, 0.14),
        (1.0 - dynamic, 0.12),
        (1.0 - colorfulness, 0.06),
    ])

    harshness = _weighted_mean([
        (contrast, 0.26),
        (edge, 0.24),
        (cold_bias, 0.18),
        (dark, 0.16),
        (1.0 - balance, 0.16),
    ])

    openness_positive = _weighted_mean([
        (palette_variety, 0.42),
        (dynamic, 0.18),
        (color_activity, 0.16),
        (green, 0.08),
        (1.0 - dominant, 0.16),
    ])
    openness_negative = _weighted_mean([
        (low_information, 0.58),
        (dominant, 0.20),
        (muted, 0.14),
        (1.0 - dynamic, 0.08),
    ])

    conscientiousness_positive = _weighted_geo([
        (visual_order, 0.42),
        (balance, 0.20),
        (1.0 - edge, 0.16),
        (1.0 - shadow, 0.12),
        (_mid_pref(vivid, 0.30, 0.48), 0.10),
    ])
    conscientiousness_negative = _weighted_mean([
        (edge, 0.25),
        (shadow, 0.20),
        (abs(contrast - 0.30) / 0.70, 0.18),
        (1.0 - balance, 0.18),
        (dark, 0.12),
        (low_information, 0.07),
    ])

    extraversion_positive = _weighted_mean([
        (brightness, 0.25),
        (color_activity, 0.25),
        (warm_bias, 0.18),
        (1.0 - dark, 0.14),
        (bright, 0.09),
        (highlight, 0.09),
    ])
    extraversion_negative = _weighted_mean([
        (dark, 0.28),
        (muted, 0.20),
        (cold_bias, 0.18),
        (1.0 - color_activity, 0.16),
        (1.0 - brightness, 0.12),
        (shadow, 0.06),
    ])

    agreeableness_positive = _weighted_geo([
        (softness, 0.40),
        (warm_bias, 0.20),
        (balance, 0.16),
        (1.0 - edge, 0.14),
        (1.0 - contrast, 0.10),
    ])
    agreeableness_negative = _weighted_mean([
        (harshness, 0.42),
        (cold_bias, 0.18),
        (dark, 0.14),
        (1.0 - balance, 0.12),
        (edge, 0.10),
        (shadow, 0.04),
    ])

    neuroticism_positive = _weighted_mean([
        (1.0 - softness, 0.22),
        (1.0 - visual_order, 0.20),
        (tension, 0.16),
        (1.0 - balance, 0.13),
        (1.0 - brightness, 0.10),
        (low_information, 0.08),
        (cold_bias, 0.05),
        (shadow, 0.04),
        (edge, 0.02),
    ])
    neuroticism_negative = _weighted_mean([
        (softness, 0.24),
        (visual_order, 0.18),
        (warm_bias, 0.15),
        (balance, 0.11),
        (brightness, 0.07),
        (color_activity, 0.06),
        (bright, 0.05),
        (_mid_pref(contrast, 0.28, 0.35), 0.04),
    ])

    signal_reliability = _weighted_mean([
        (color_activity, 0.22),
        (palette_variety, 0.22),
        (dynamic, 0.18),
        (contrast, 0.14),
        (1.0 - low_information, 0.14),
        (1.0 - dominant, 0.10),
    ])

    weak_signal = 1.0 - signal_reliability
    stable_base = 0.18 - 0.04 * weak_signal

    scores = {
        "openness": _score(openness_positive, openness_negative, stable_base, 0.80, 0.45),
        "conscientiousness": _score(conscientiousness_positive, conscientiousness_negative, 0.09, 0.72, 0.66),
        "extraversion": _score(extraversion_positive, extraversion_negative, stable_base, 0.84, 0.44),
        "agreeableness": _score(agreeableness_positive, agreeableness_negative, 0.13, 0.70, 0.58),
        "neuroticism": _score(neuroticism_positive, neuroticism_negative, 0.11, 1.24, 0.18),
    }

    explanations = {
        "openness": "Выше при более разнообразной, нестандартной и визуально сложной RGB-палитре.",
        "conscientiousness": "Выше при сбалансированных каналах, умеренной яркости, аккуратной палитре и отсутствии резкого визуального шума.",
        "extraversion": "Выше при ярких, тёплых, насыщенных и визуально энергичных RGB-сочетаниях.",
        "agreeableness": "Выше при мягкой, тёплой и гармоничной палитре с умеренным контрастом.",
        "neuroticism": "Выше при тёмных, более резких, холодных или визуально напряжённых RGB-сочетаниях.",
    }

    return scores, explanations


def analyze_image(image: Image.Image) -> dict:
    features = _compute_features(image)
    scores, explanations = _score_personality(features)

    rgb_statistics = {
        "mean_r": features["mean_r"],
        "mean_g": features["mean_g"],
        "mean_b": features["mean_b"],
        "std_r": features["std_r"],
        "std_g": features["std_g"],
        "std_b": features["std_b"],
        "brightness": features["brightness"],
        "contrast": features["contrast"],
        "saturation": features["saturation"],
        "bright_pixel_ratio": features["bright_pixel_ratio"],
        "dark_pixel_ratio": features["dark_pixel_ratio"],
        "dominant_channel": features["dominant_channel"],
    }

    parts = [
        f"Доминирующий канал: {features['dominant_channel']}.",
        f"Средняя яркость: {features['brightness']}.",
        f"Контраст: {features['contrast']}.",
    ]

    if features["palette_entropy"] > 0.70 and features["coarse_unique_ratio"] > 0.10:
        parts.append("Палитра выглядит разнообразной и неоднородной.")
    elif features["dominant_color_share"] > 0.20:
        parts.append("В палитре заметно доминирует один цветовой диапазон.")

    if features["warm_ratio"] > features["cool_ratio"] + 0.08:
        parts.append("В изображении преобладают более тёплые RGB-сочетания.")
    elif features["cool_ratio"] > features["warm_ratio"] + 0.08:
        parts.append("В изображении преобладают более холодные RGB-сочетания.")

    return {
        "summary": " ".join(parts),
        "rgb_statistics": rgb_statistics,
        "personality_scores": scores,
        "personality_explanations": explanations,
        "important_note": "Оценка личностных особенностей основана только на RGB-характеристиках изображения и не является психологическим диагнозом.",
    }
