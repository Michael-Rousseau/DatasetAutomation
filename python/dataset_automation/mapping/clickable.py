"""The maps of the report made clickable: every placed camera opens its image.

The report is Markdown turned into one HTML page by pandoc (scripts/demo/open_report.sh). Pandoc
embeds an `<img>` in the page but leaves the links of an inline `<svg>` as they are, so a map
stays the picture it was, with a transparent layer of links laid over it and scaled with it.
Pandoc must read the HTML block as it is (`markdown-markdown_in_html_blocks`): read as
Markdown, the `<title>` of each link breaks the block apart.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from dataset_automation.mapping.figures import Trajectory

# In pixels of the saved map: wider than the dot drawn, so that a dot is easy to hit.
LINK_RADIUS_PX = 8
# Of the width of the saved map. Every map shows at the width of the page, so the number
# shown on hover reads the same size on each.
TAG_SIZE_SHARE = 1 / 45
# A number with its status ("1243, removed") is about this many times its font size wide.
TAG_WIDTH_IN_SIZES = 8


@dataclass(frozen=True)
class SurveyImages:
    """Where the links lead: the image names in capture order, their folder, and the
    positions of the kept ones."""

    names: Sequence[str]
    root: Path
    kept: frozenset[int]


@dataclass(frozen=True)
class MapLink:
    """A camera on a saved map, in pixels from its top left corner: the number shown when
    hovering it, the name of its image, and the image it opens."""

    x_px: float
    y_px: float
    tag: str
    title: str
    target: str


def pixel_positions(
    figure: Figure, axis: Axes, points: np.ndarray, dpi: float
) -> np.ndarray:
    """Where `points`, in the data coordinates of `axis`, fall on the image that
    `figure.savefig(path, dpi=dpi)` writes: (N, 2) pixels from the top left. A figure saved
    with a tight bounding box is cropped, and these positions no longer match it."""
    # An equal aspect only settles where the axes stand when the figure is drawn; a figure
    # drawn since its last change needs no other draw.
    if figure.stale:
        figure.draw_without_rendering()
    display = axis.transData.transform(points) * (dpi / figure.dpi)
    return np.column_stack(
        [display[:, 0], saved_size_px(figure, dpi)[1] - display[:, 1]]
    )


def saved_size_px(figure: Figure, dpi: float) -> tuple[float, float]:
    width, height = figure.get_size_inches()
    return float(width * dpi), float(height * dpi)


def camera_links(
    figure: Figure,
    axis: Axes,
    trajectory: Trajectory,
    shown: np.ndarray,
    images: SurveyImages,
    dpi: float,
) -> list[MapLink]:
    """A link from each camera of the trajectory that `axis` shows (`shown`, a mask over
    the trajectory) to its image file."""
    pixels = pixel_positions(figure, axis, trajectory.on_map[shown], dpi)
    links = []
    for (x_px, y_px), position in zip(pixels, trajectory.positions[shown], strict=True):
        name = images.names[int(position)]
        status = "kept" if position in images.kept else "removed"
        links.append(
            MapLink(
                x_px=float(x_px),
                y_px=float(y_px),
                tag=f"{position}, {status}",
                title=f"image {position}: {name}, {status}",
                target=(images.root / name).resolve().as_uri(),
            )
        )
    return links


def clickable_figure(
    image_file: str,
    figure: Figure,
    panels: Sequence[tuple[Axes, np.ndarray]],
    trajectory: Trajectory,
    images: SurveyImages,
    dpi: float,
) -> list[str]:
    """The saved `figure` with a link over every camera of each panel: (axis, mask over the
    trajectory of the cameras it shows)."""
    links = [
        link
        for axis, shown in panels
        for link in camera_links(figure, axis, trajectory, shown, images, dpi)
    ]
    return clickable_image(image_file, saved_size_px(figure, dpi), links)


def clickable_image(
    image_file: str, size_px: tuple[float, float], links: Sequence[MapLink]
) -> list[str]:
    """Raw HTML lines for the Markdown report: the image, a link over each camera. Hovering
    a camera shows its number at once, and its image name after a moment; clicking opens
    the image in a new tab."""
    width, height = size_px
    tag_size = width * TAG_SIZE_SHARE
    lines = [
        '<div class="clickable-map" style="position: relative">',
        # Pandoc wraps the image and the layer in a paragraph: its margin would shift the image
        # under the layer, which is placed from the paragraph once the paragraph is positioned.
        (
            "<style>.clickable-map p { position: relative; max-width: none; margin: 0 } "
            ".clickable-map text { display: none; font-family: sans-serif; "
            "font-weight: bold; fill: white; stroke: black; paint-order: stroke } "
            ".clickable-map a:hover text { display: inline } "
            ".clickable-map a:hover circle { stroke: white; stroke-width: 3 }</style>"
        ),
        f'<img src="{escape(image_file)}" alt="" style="display: block; width: 100%">',
        (
            f'<svg viewBox="0 0 {width:.1f} {height:.1f}" font-size="{tag_size:.0f}" '
            f'stroke-width="{tag_size / 5:.0f}" '
            'style="position: absolute; left: 0; top: 0; width: 100%; height: 100%">'
        ),
    ]
    lines += [
        f'<a href="{escape(link.target)}" target="_blank">'
        f"<title>{escape(link.title)}</title>"
        f'<circle cx="{link.x_px:.1f}" cy="{link.y_px:.1f}" r="{LINK_RADIUS_PX}" '
        f'fill="black" fill-opacity="0"/>{_tag(link, width, tag_size)}</a>'
        for link in links
    ]
    lines += ["</svg>", "</div>"]
    return lines


def _tag(link: MapLink, width: float, tag_size: float) -> str:
    # Beside the dot, turned inwards near the right edge and the top so that it stays on
    # the map.
    near_right = link.x_px > width - TAG_WIDTH_IN_SIZES * tag_size
    x_px = link.x_px - LINK_RADIUS_PX if near_right else link.x_px + LINK_RADIUS_PX
    y_px = (
        link.y_px + tag_size if link.y_px < 2 * tag_size else link.y_px - LINK_RADIUS_PX
    )
    anchor = "end" if near_right else "start"
    return (
        f'<text x="{x_px:.1f}" y="{y_px:.1f}" text-anchor="{anchor}">'
        f"{escape(link.tag)}</text>"
    )
