"""The map of the report made clickable: every placed camera opens its image.

The report is Markdown turned into one HTML page by pandoc (scripts/demo/open_report.sh). Pandoc
embeds an `<img>` in the page but leaves the links of an inline `<svg>` as they are, so the map
stays the picture it was, with a transparent layer of links laid over it and scaled with it.
Pandoc must read the HTML block as it is (`markdown-markdown_in_html_blocks`): read as
Markdown, the `<title>` of each link breaks the block apart.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from dataset_automation.mapping.figures import Trajectory

# In pixels of the saved map: wider than the dot drawn, so that a dot is easy to hit.
LINK_RADIUS_PX = 8


@dataclass(frozen=True)
class MapLink:
    """A camera on the saved map, in pixels from its top left corner, and what it opens."""

    x_px: float
    y_px: float
    target: str
    label: str


def pixel_positions(
    figure: Figure, axis: Axes, points: np.ndarray, dpi: float
) -> np.ndarray:
    """Where `points`, in the data coordinates of `axis`, fall on the image that
    `figure.savefig(path, dpi=dpi)` writes: (N, 2) pixels from the top left. A figure saved
    with a tight bounding box is cropped, and these positions no longer match it."""
    # An equal aspect only settles where the axes stand when the figure is drawn.
    figure.draw_without_rendering()
    display = axis.transData.transform(points) * (dpi / figure.dpi)
    return np.column_stack(
        [display[:, 0], saved_size_px(figure, dpi)[1] - display[:, 1]]
    )


def saved_size_px(figure: Figure, dpi: float) -> tuple[float, float]:
    width, height = figure.get_size_inches()
    return float(width * dpi), float(height * dpi)


def trajectory_links(
    figure: Figure,
    trajectory: Trajectory,
    names: Sequence[str],
    image_root: Path,
    kept: Collection[int],
    dpi: float,
) -> list[MapLink]:
    """A link from each placed camera of the trajectory map to its image file. `names` are
    the image names of the whole folder in capture order, `kept` positions in it."""
    pixels = pixel_positions(figure, figure.axes[0], trajectory.on_map, dpi)
    kept_positions = set(kept)
    links = []
    for (x_px, y_px), position in zip(pixels, trajectory.positions, strict=True):
        name = names[int(position)]
        status = "kept" if position in kept_positions else "removed"
        links.append(
            MapLink(
                x_px=float(x_px),
                y_px=float(y_px),
                target=(image_root / name).resolve().as_uri(),
                label=f"image {position}: {name}, {status}",
            )
        )
    return links


def clickable_image(
    image_file: str,
    size_px: tuple[float, float],
    links: Sequence[MapLink],
    description: str,
) -> list[str]:
    """Raw HTML lines for the Markdown report: the image, a link over each camera. Hovering
    a camera names its image; clicking opens it in a new tab."""
    width, height = size_px
    lines = [
        '<div class="clickable-map" style="position: relative">',
        # Pandoc wraps the image and the layer in a paragraph: its margin would shift the image
        # under the layer, which is placed from the paragraph once the paragraph is positioned.
        (
            "<style>.clickable-map p { position: relative; margin: 0 } "
            ".clickable-map a:hover circle { stroke: white; stroke-width: 3 }</style>"
        ),
        (
            f'<img src="{escape(image_file)}" alt="{escape(description)}" '
            'style="display: block; width: 100%">'
        ),
        (
            f'<svg viewBox="0 0 {width:.1f} {height:.1f}" '
            'style="position: absolute; left: 0; top: 0; width: 100%; height: 100%">'
        ),
    ]
    lines += [
        f'<a href="{escape(link.target)}" target="_blank">'
        f'<circle cx="{link.x_px:.1f}" cy="{link.y_px:.1f}" r="{LINK_RADIUS_PX}" '
        f'fill="black" fill-opacity="0"><title>{escape(link.label)}</title></circle></a>'
        for link in links
    ]
    lines += ["</svg>", "</div>"]
    return lines
