"""Where consecutive images are tied by few matches: the stretches a reconstruction holds worst.

On Mermaid the cameras COLMAP placed worst are where the camera flew highest and neighbours
shared a tenth of the usual matches (docs/overlap_journal.md, 2026-11-27). A fixed number of
matches does not carry from one survey to another: 300 protected 6 % of Mermaid's images and
half of the second dataset's. The weakest share of a survey's own links does.
"""

from collections.abc import Iterable, Mapping


def weakest_links(inlier_counts: Mapping[int, int], share: float) -> set[int]:
    """The weakest `share` of the links, each named by its first image.

    `inlier_counts[i]` is the number of matches that agree between images i and i + 1, unknown
    overlaps included: they are the weakest of all. Ties go to the earlier link.
    """
    if not 0 <= share <= 1:
        raise ValueError(f"share must be in [0, 1], got {share}")
    count = round(share * len(inlier_counts))
    ranked = sorted(inlier_counts, key=lambda link: (inlier_counts[link], link))
    return set(ranked[:count])


def images_of_links(links: Iterable[int]) -> set[int]:
    """Both images of each link."""
    return {image for link in links for image in (link, link + 1)}


def stretches(positions: Iterable[int]) -> list[tuple[int, int]]:
    """Consecutive positions grouped into (first, last) stretches, in order."""
    grouped: list[tuple[int, int]] = []
    for position in sorted(set(positions)):
        if grouped and position == grouped[-1][1] + 1:
            grouped[-1] = (grouped[-1][0], position)
        else:
            grouped.append((position, position))
    return grouped
