"""What makes an image hard to match, measured on its pixels alone.

All four measures are taken on a copy reduced to a quarter, so that they compare within a
survey; between surveys only their ratio to the survey's median means something.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

# FAST corners on an image whose contrast was equalised tile by tile: without it the count
# follows the global contrast (a spread of ×249 over Mermaid) more than the texture (×8).
FAST_THRESHOLD = 20
CLAHE_CLIP = 2.0
CLAHE_TILES = (8, 8)
# Below this share of the survey's median, a measure explains a weak stretch.
LOW_RATIO = 0.7


@dataclass(frozen=True)
class ImageQuality:
    """`sharpness`: variance of the Laplacian, low when blurred. `brightness`: mean grey level,
    0 to 255. `contrast`: spread of the grey levels, low in hazy water. `texture`: corners per
    thousand pixels, low on uniform sand."""

    sharpness: float
    brightness: float
    contrast: float
    texture: float


MEASURES = ("sharpness", "brightness", "contrast", "texture")
EXPLANATIONS = {
    "sharpness": "blurred",
    "brightness": "dark",
    "contrast": "hazy, little contrast",
    "texture": "little texture",
}


def measure_quality(grey: np.ndarray) -> ImageQuality:
    """Measures of one greyscale image, already reduced."""
    equalised = cv2.createCLAHE(CLAHE_CLIP, CLAHE_TILES).apply(grey)
    corners = cv2.FastFeatureDetector.create(FAST_THRESHOLD).detect(equalised)
    return ImageQuality(
        sharpness=float(cv2.Laplacian(grey, cv2.CV_64F).var()),
        brightness=float(grey.mean()),
        contrast=float(grey.std()),
        texture=1000.0 * len(corners) / grey.size,
    )


def survey_medians(qualities: Sequence[ImageQuality]) -> ImageQuality:
    return ImageQuality(
        *(
            float(np.median([getattr(quality, name) for quality in qualities]))
            for name in MEASURES
        )
    )


def ratios(quality: ImageQuality, medians: ImageQuality) -> dict[str, float]:
    """Each measure divided by the survey's median: 1 is a typical image."""
    return {
        name: getattr(quality, name) / getattr(medians, name)
        if getattr(medians, name)
        else 1.0
        for name in MEASURES
    }


def explain(
    positions: Sequence[int],
    qualities: Mapping[int, ImageQuality],
    medians: ImageQuality,
) -> list[str]:
    """What the images at `positions` lack, as the median of their ratios to the survey's
    median, for the measures below LOW_RATIO. Empty when nothing stands out."""
    measured = [
        ratios(qualities[position], medians)
        for position in positions
        if position in qualities
    ]
    if not measured:
        return []
    typical = {
        name: float(np.median([ratio[name] for ratio in measured])) for name in MEASURES
    }
    return [
        f"{EXPLANATIONS[name]} (×{typical[name]:.2f})"
        for name in MEASURES
        if typical[name] < LOW_RATIO
    ]


def weaker_link_inliers(
    neighbour_inliers: Mapping[int, int], image_count: int
) -> np.ndarray:
    """For each image, the agreeing matches of its weaker link to a neighbour."""
    links = np.array(
        [neighbour_inliers.get(link, 0) for link in range(image_count - 1)], float
    )
    if image_count < 2:
        return np.zeros(image_count)
    before = np.concatenate([[links[0]], links])
    after = np.concatenate([links, [links[-1]]])
    return np.minimum(before, after)


def rank_correlation(first: Sequence[float], second: Sequence[float]) -> float:
    """Spearman's rank correlation: does one grow when the other does, whatever the scale."""
    if len(first) < 3:
        return float("nan")
    ranks = [np.argsort(np.argsort(np.asarray(values))) for values in (first, second)]
    return float(np.corrcoef(ranks[0], ranks[1])[0, 1])
