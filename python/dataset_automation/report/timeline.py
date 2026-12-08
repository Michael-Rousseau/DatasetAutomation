"""The whole dive on one figure: how much each image overlaps the next, what was kept, and the
stretches worth a look. Readable at 1,244 images where a list of stretches is not."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from dataset_automation.report.selection import image_range, image_stretches
from dataset_automation.survey.coverage import MIN_SURVEY_OVERLAP, STATIONARY_OVERLAP
from dataset_automation.survey.diagnosis import Diagnosis

TIMELINE = "timeline.png"
TIMELINE_DPI = 120
REMOVED, KEPT, PROTECTED = 0, 1, 2
STATUS_COLOURS = ListedColormap(["#d9d9d9", "#2ca02c", "#6a3d9a"])
SPANS = {
    "breaks": ("#d62728", "could not be related to the next image"),
    "thin_stretches": ("#ff7f0e", f"overlap below {MIN_SURVEY_OVERLAP:.0%}"),
    "stationary_stretches": (
        "#1f77b4",
        f"camera holding still (overlap above {STATIONARY_OVERLAP:.0%})",
    ),
}


def timeline_figure(diagnosis: Diagnosis) -> Figure:
    figure = Figure(figsize=(14, 4.8))
    overlap_axis, status_axis = figure.subplots(
        2, 1, sharex=True, gridspec_kw={"height_ratios": [4, 1]}
    )
    _overlap_panel(overlap_axis, diagnosis)
    _status_strip(status_axis, diagnosis)
    figure.tight_layout()
    return figure


def timeline_sections(paths: Sequence[Path], diagnosis: Diagnosis) -> list[list[str]]:
    """Markdown sections for the report: the figure, then the stretches it shows."""
    return [
        [
            "## The dive at a glance",
            "",
            f"![The dive at a glance]({TIMELINE})",
            "",
            (
                "Top: share of each image seen by the next one. Bottom: kept images in green, "
                "kept to hold a weak stretch in purple, removed ones in grey."
            ),
        ],
        _stretch_section(
            f"## Where the survey overlaps less than {MIN_SURVEY_OVERLAP:.0%}",
            "Photogrammetry practice asks 60 to 80 % of overlap between consecutive images. "
            "Below, the survey is thin whatever is removed: the camera moved fast for its "
            "height there.",
            paths,
            diagnosis.thin_stretches,
        ),
        _stretch_section(
            "## Where the camera held still",
            f"Consecutive images overlapping by more than {STATIONARY_OVERLAP:.0%} over several "
            "images: a diver stopping, a robot waiting. The selection removes most of them.",
            paths,
            diagnosis.stationary_stretches,
        ),
    ]


def _overlap_panel(axis: Axes, diagnosis: Diagnosis) -> None:
    for name, (colour, _) in SPANS.items():
        for first, last in getattr(diagnosis, name):
            axis.axvspan(first, last + 2, color=colour, alpha=0.25, linewidth=0)
    for first, last in image_stretches(diagnosis.weak_stretches):
        axis.axvspan(first, last + 1, ymin=0.0, ymax=0.05, color="#6a3d9a", linewidth=0)
    overlaps = np.array(
        [np.nan if value is None else value for value in diagnosis.neighbour_overlaps]
    )
    axis.plot(np.arange(len(overlaps)) + 1, overlaps, color="0.2", linewidth=0.7)
    axis.axhline(diagnosis.threshold, color="#2ca02c", linestyle="--", linewidth=1)
    axis.axhline(MIN_SURVEY_OVERLAP, color="#ff7f0e", linestyle=":", linewidth=1)
    axis.set_ylim(0, 1.02)
    axis.set_ylabel("overlap with the next image")
    handles = [
        Patch(color=colour, alpha=0.4, label=label) for colour, label in SPANS.values()
    ]
    handles.append(
        Patch(color="#6a3d9a", label="weak stretch, kept whatever its overlap")
    )
    axis.legend(handles=handles, loc="lower left", fontsize=8, ncol=2, framealpha=0.9)
    axis.set_title(f"The dive, {diagnosis.image_count:,} images in capture order")


def _status_strip(axis: Axes, diagnosis: Diagnosis) -> None:
    status = np.full(diagnosis.image_count, REMOVED)
    status[diagnosis.kept] = KEPT
    status[sorted(diagnosis.protected & set(diagnosis.kept))] = PROTECTED
    axis.imshow(
        status[None],
        aspect="auto",
        cmap=STATUS_COLOURS,
        vmin=REMOVED,
        vmax=PROTECTED,
        extent=(0, diagnosis.image_count, 0, 1),
        interpolation="nearest",
    )
    axis.set_yticks([])
    axis.set_xlabel("image")


def _stretch_section(
    title: str,
    explanation: str,
    paths: Sequence[Path],
    link_stretches: Sequence[tuple[int, int]],
) -> list[str]:
    lines = [title, "", explanation, ""]
    if not link_stretches:
        return [*lines, "None."]
    return lines + [
        f"- {image_range(paths, first, last)}"
        for first, last in image_stretches(link_stretches)
    ]
