"""What a survey's overlaps say: how many images a chosen overlap removes, and where it is weak.

Pure: it works on overlaps already measured, whatever measured them.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from dataset_automation.survey.coverage import (
    neighbour_overlaps,
    stationary_stretches,
    thin_stretches,
)
from dataset_automation.survey.overlap_selection import (
    CurvePoint,
    SelectionRow,
    WeakLinks,
    count_weak_links,
    extract_subset,
    extraction_curve,
    selection_rows,
)
from dataset_automation.survey.weak_links import (
    images_of_links,
    stretches,
    weakest_links,
)

DEFAULT_OVERLAP = 0.80
DEFAULT_PROTECTED_SHARE = 0.05
DEFAULT_CURVE_THRESHOLDS = (0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50)

Pair = tuple[int, int]


@dataclass(frozen=True)
class Diagnosis:
    """Positions are those of the images compared, in capture order.

    `breaks` are stretches of links (named by their first image) whose overlap is unknown: the
    images there could not be related to the next one. `weak_stretches` are stretches of the
    weakest links, whose images are kept whatever their overlap (`protected`).
    `neighbour_overlaps` is the share of each image seen by the next one; `thin_stretches` and
    `stationary_stretches` are links below the usual survey overlap and above 95 %.
    """

    image_count: int
    threshold: float
    protected_share: float
    kept: list[int]
    rows: list[SelectionRow]
    protected: frozenset[int]
    curve: list[CurvePoint]
    breaks: list[tuple[int, int]]
    weak_stretches: list[tuple[int, int]]
    links_below_threshold: WeakLinks
    neighbour_overlaps: list[float | None]
    neighbour_inliers: dict[int, int]
    thin_stretches: list[tuple[int, int]]
    stationary_stretches: list[tuple[int, int]]

    @property
    def removed_count(self) -> int:
        return self.image_count - len(self.kept)

    @property
    def removed_share(self) -> float:
        return self.removed_count / self.image_count if self.image_count else 0.0


def diagnose(
    image_count: int,
    earlier_in_later: Mapping[Pair, float],
    neighbour_inliers: Mapping[int, int],
    threshold: float = DEFAULT_OVERLAP,
    protected_share: float = DEFAULT_PROTECTED_SHARE,
    curve_thresholds: Sequence[float] = DEFAULT_CURVE_THRESHOLDS,
    preference: Mapping[int, float] | None = None,
) -> Diagnosis:
    """`earlier_in_later[(i, j)]` is the known share of image i seen by the later image j;
    `neighbour_inliers[i]` the agreeing matches between images i and i + 1. With
    `preference`, a score per image, each jump of the selection lands on the best scored image
    it can reach instead of the furthest."""
    weak = weakest_links(neighbour_inliers, protected_share)
    protected = frozenset(images_of_links(weak))
    kept = extract_subset(
        image_count, earlier_in_later, threshold, protected, preference
    )
    rows = selection_rows(image_count, earlier_in_later, kept)
    overlaps = neighbour_overlaps(image_count, earlier_in_later)
    unknown = [link for link, overlap in enumerate(overlaps) if overlap is None]
    return Diagnosis(
        image_count=image_count,
        threshold=threshold,
        protected_share=protected_share,
        kept=kept,
        rows=rows,
        protected=protected,
        curve=extraction_curve(
            image_count, earlier_in_later, curve_thresholds, protected, preference
        ),
        breaks=stretches(unknown),
        weak_stretches=stretches(weak),
        links_below_threshold=count_weak_links(rows, threshold),
        neighbour_overlaps=overlaps,
        neighbour_inliers=dict(neighbour_inliers),
        thin_stretches=thin_stretches(overlaps),
        stationary_stretches=stationary_stretches(overlaps),
    )
