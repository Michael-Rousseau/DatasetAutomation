"""How the survey was flown, read from the overlap of each image with the next one.

Photogrammetry practice asks 60 to 80 % of forward overlap between consecutive images: below,
the survey itself is thin there, whatever is removed later. Above 95 %, the camera hardly moves:
a diver stopping, a robot waiting, images that add nothing.
"""

from collections.abc import Mapping, Sequence

from dataset_automation.survey.weak_links import stretches

Pair = tuple[int, int]

MIN_SURVEY_OVERLAP = 0.60
STATIONARY_OVERLAP = 0.95
# A pair of near-identical images is common; the camera holding still is a run of them.
MIN_STATIONARY_LINKS = 2


def neighbour_overlaps(
    image_count: int, earlier_in_later: Mapping[Pair, float]
) -> list[float | None]:
    """Share of each image seen by the next one, None where it is unknown; one value per link,
    named by its first image."""
    return [earlier_in_later.get((link, link + 1)) for link in range(image_count - 1)]


def thin_stretches(
    overlaps: Sequence[float | None], minimum: float = MIN_SURVEY_OVERLAP
) -> list[tuple[int, int]]:
    """Stretches of links whose known overlap is below `minimum`."""
    return stretches(
        link
        for link, overlap in enumerate(overlaps)
        if overlap is not None and overlap < minimum
    )


def stationary_stretches(
    overlaps: Sequence[float | None],
    threshold: float = STATIONARY_OVERLAP,
    min_links: int = MIN_STATIONARY_LINKS,
) -> list[tuple[int, int]]:
    """Stretches of at least `min_links` links where the camera hardly moved."""
    still = stretches(
        link
        for link, overlap in enumerate(overlaps)
        if overlap is not None and overlap >= threshold
    )
    return [(first, last) for first, last in still if last - first + 1 >= min_links]
