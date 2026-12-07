"""The quality of the images along the dive, and what makes the weak stretches weak."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from dataset_automation.report.selection import image_range, image_stretches
from dataset_automation.survey.diagnosis import Diagnosis
from dataset_automation.survey.image_quality import (
    MEASURES,
    ImageQuality,
    explain,
    rank_correlation,
    ratios,
    survey_medians,
    weaker_link_inliers,
)

QUALITY = "quality.png"
QUALITY_CSV = "image_quality.csv"
QUALITY_DPI = 120
PLOTTED = (("sharpness", "#1f77b4"), ("contrast", "#ff7f0e"), ("texture", "#2ca02c"))
# An image this far below the survey's median sharpness is worth a look.
BLURRED_RATIO = 0.25
LISTED = 10
SMOOTHING = 9


def quality_figure(
    image_count: int, qualities: Mapping[int, ImageQuality], diagnosis: Diagnosis
) -> Figure:
    medians = survey_medians(list(qualities.values()))
    figure = Figure(figsize=(14, 3.8))
    axis = figure.add_subplot()
    for first, last in image_stretches(diagnosis.weak_stretches):
        axis.axvspan(first, last + 1, color="#6a3d9a", alpha=0.15, linewidth=0)
    positions = np.array(sorted(qualities))
    for name, colour in PLOTTED:
        values = np.array([ratios(qualities[p], medians)[name] for p in positions])
        # A running median: one blurred image should not hide the trend.
        smooth = np.array(
            [
                np.median(values[max(0, i - SMOOTHING // 2) : i + SMOOTHING // 2 + 1])
                for i in range(len(values))
            ]
        )
        axis.plot(positions, smooth, color=colour, linewidth=1, label=name)
    axis.axhline(1.0, color="0.5", linewidth=0.8)
    axis.set_xlim(0, image_count)
    axis.set_yscale("log")
    axis.set_ylabel("against the survey's median")
    axis.set_xlabel("image")
    axis.legend(loc="upper right", fontsize=8)
    axis.set_title(
        "Image quality along the dive (running median of 9 images); weak stretches in purple"
    )
    figure.tight_layout()
    return figure


def quality_sections(
    paths: Sequence[Path], qualities: Mapping[int, ImageQuality], diagnosis: Diagnosis
) -> list[list[str]]:
    medians = survey_medians(list(qualities.values()))
    follows = _follows_matches(qualities, diagnosis)
    meaning = {
        "sharpness": "variance of the Laplacian: low when blurred",
        "brightness": "mean grey level, out of 255",
        "contrast": "spread of the grey levels: low in hazy water",
        "texture": "corners per thousand pixels, contrast equalised: low on uniform sand",
    }
    summary = [
        "## Image quality",
        "",
        f"![Image quality along the dive]({QUALITY})",
        "",
        "| Measure | Survey median | What it says | Follows the matches with neighbours |",
        "|---|---|---|---|",
        *[
            f"| {name} | {getattr(medians, name):.1f} | {meaning[name]} | {follows[name]:+.2f} |"
            for name in MEASURES
        ],
        "",
        (
            "The last column is the rank correlation, over the survey, between a measure and "
            "the matches of an image with its neighbours: near +1, poor images are what weakens "
            "the links; near 0 or below, the way the camera was flown weakens them more (a "
            "camera flying low sees sharp images but overlaps its neighbours less)."
        ),
        "",
        f"Measured on images reduced to a quarter; every value is in `{QUALITY_CSV}`.",
    ]
    return [
        summary,
        _why_weak(paths, qualities, medians, diagnosis),
        _blurred(paths, qualities, medians),
    ]


def _why_weak(
    paths: Sequence[Path],
    qualities: Mapping[int, ImageQuality],
    medians: ImageQuality,
    diagnosis: Diagnosis,
) -> list[str]:
    lines = [
        "## What makes the weak stretches weak",
        "",
        (
            "The overlap with the next image over the stretch, against the survey's; then "
            "the image measures below 70 % of the survey's median."
        ),
        "",
    ]
    stretches = image_stretches(diagnosis.weak_stretches)
    if not stretches:
        return [*lines, "No weak stretch."]
    known = [value for value in diagnosis.neighbour_overlaps if value is not None]
    typical = float(np.median(known)) if known else float("nan")
    for first, last in stretches:
        reasons = [_overlap_reason(diagnosis, first, last, typical)]
        reasons += explain(range(first, last + 1), qualities, medians)
        lines.append(f"- {image_range(paths, first, last)}: {'; '.join(reasons)}")
    return lines


def _overlap_reason(diagnosis: Diagnosis, first: int, last: int, typical: float) -> str:
    links = diagnosis.neighbour_overlaps[first:last]
    unknown = sum(value is None for value in links)
    known = [value for value in links if value is not None]
    if unknown:
        return f"{unknown} of {len(links)} neighbours could not be related"
    if not known:
        return "no overlap measured"
    return f"overlap with the next image {np.median(known):.2f} (survey {typical:.2f})"


def _follows_matches(
    qualities: Mapping[int, ImageQuality], diagnosis: Diagnosis
) -> dict[str, float]:
    weaker = weaker_link_inliers(diagnosis.neighbour_inliers, diagnosis.image_count)
    positions = sorted(qualities)
    return {
        name: rank_correlation(
            [getattr(qualities[position], name) for position in positions],
            [weaker[position] for position in positions],
        )
        for name in MEASURES
    }


def _blurred(
    paths: Sequence[Path], qualities: Mapping[int, ImageQuality], medians: ImageQuality
) -> list[str]:
    blurred = sorted(
        (ratios(quality, medians)["sharpness"], position)
        for position, quality in qualities.items()
        if ratios(quality, medians)["sharpness"] < BLURRED_RATIO
    )
    lines = [
        "## The most blurred images",
        "",
        (
            f"Sharpness below {BLURRED_RATIO:.0%} of the survey's median: "
            f"{len(blurred)} image{'s' if len(blurred) != 1 else ''}."
        ),
    ]
    if not blurred:
        return lines
    lines.append("")
    lines += [
        f"- image {position} (`{paths[position].name}`): ×{ratio:.2f}"
        for ratio, position in blurred[:LISTED]
    ]
    if len(blurred) > LISTED:
        lines.append(f"- … and {len(blurred) - LISTED} more in `{QUALITY_CSV}`")
    return lines


def preference_section(
    default_kept: Sequence[int],
    sharpest_kept: Sequence[int],
    qualities: Mapping[int, ImageQuality],
) -> list[str]:
    """What keeping the sharpest reachable image changed, against the furthest."""
    medians = survey_medians(list(qualities.values()))

    def median_sharpness(kept: Sequence[int]) -> float:
        values = [
            ratios(qualities[p], medians)["sharpness"] for p in kept if p in qualities
        ]
        return float(np.median(values)) if values else float("nan")

    def least_sharp(kept: Sequence[int]) -> float:
        values = [
            ratios(qualities[p], medians)["sharpness"] for p in kept if p in qualities
        ]
        return float(np.percentile(values, 10)) if values else float("nan")

    return [
        "## Sharper images preferred",
        "",
        (
            "Each jump of the selection landed on the sharpest image it could reach, not the "
            "furthest: the same overlap between kept images, with shorter jumps."
        ),
        "",
        "| | Furthest image (default) | Sharpest image |",
        "|---|---|---|",
        f"| Images kept | {len(default_kept):,} | {len(sharpest_kept):,} |",
        (
            f"| Sharpness of the kept images, median | ×{median_sharpness(default_kept):.2f} "
            f"| ×{median_sharpness(sharpest_kept):.2f} |"
        ),
        (
            f"| … one in ten below | ×{least_sharp(default_kept):.2f} "
            f"| ×{least_sharp(sharpest_kept):.2f} |"
        ),
        "",
        (
            "Sharpness against the survey's median. Whether a reconstruction gains from it is not "
            "measured here: compare the two with COLMAP."
        ),
    ]
