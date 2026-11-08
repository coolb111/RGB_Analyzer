"""Feature sets derived from the existing RGB export."""

import numpy as np
import pandas as pd


RGB_NUMERIC = [
    "mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b",
    "brightness", "contrast", "saturation", "dark_pixel_ratio", "bright_pixel_ratio",
]


def expand_rgb(frame: pd.DataFrame, additional_categories: bool = False) -> pd.DataFrame:
    """Use only values from the current row and fixed RGB thresholds."""
    r, g, b = (frame[column] for column in ("mean_r", "mean_g", "mean_b"))
    rgb = frame[["mean_r", "mean_g", "mean_b"]]
    total = (r + g + b).replace(0, 1)
    expanded = frame.assign(
        red_share=r / total,
        blue_share=b / total,
        channel_spread=rgb.max(axis=1) - rgb.min(axis=1),
        warm_cool_gap=r - b,
        extreme_pixel_ratio=frame["dark_pixel_ratio"] + frame["bright_pixel_ratio"],
        brightness_band=_band(frame["brightness"], 85, 170),
        contrast_band=_band(frame["contrast"], 25, 60),
        saturation_band=_band(frame["saturation"], 0.25, 0.60),
        color_bias=np.select([r - b > 12, b - r > 12], ["warm", "cool"], default="neutral"),
    )
    if not additional_categories:
        return expanded
    # Ties within 3/255 are deliberately grouped instead of arbitrary ordering.
    values = rgb.to_numpy()
    order = np.argsort(-values, axis=1, kind='stable')
    sorted_values = np.take_along_axis(values, order, axis=1)
    ties = ((sorted_values[:, 0] - sorted_values[:, 1] <= 3) |
            (sorted_values[:, 1] - sorted_values[:, 2] <= 3))
    names = np.array(['R', 'G', 'B'])
    channel_order = np.array(['>'.join(names[indices]) for indices in order])
    spread = rgb.max(axis=1) - rgb.min(axis=1)
    return expanded.assign(
        channel_order=np.where(ties, 'tie', channel_order),
        palette_diversity=_band(frame['palette_entropy'], 1/3, 2/3),
        dominant_intensity=np.select([frame['dominant_color_share'] < .2, frame['dominant_color_share'] > .5], ['weak', 'strong'], default='moderate'),
        rgb_balance=np.select([spread <= 12, (sorted_values[:, 0] - sorted_values[:, 1]) <= 3],
                              ['balanced', 'mixed'], default=frame['dominant_channel'].astype(str) + '-dominant'),
    )


def _band(values: pd.Series, low: float, high: float) -> np.ndarray:
    return np.select([values < low, values > high], ["low", "high"], default="medium")
