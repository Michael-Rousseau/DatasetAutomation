import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from matplotlib.figure import Figure

from dataset_automation.mapping.clickable import (
    MapLink,
    clickable_image,
    pixel_positions,
    saved_size_px,
    trajectory_links,
)
from dataset_automation.mapping.figures import Trajectory

DPI = 80


def figure_with_points(points: np.ndarray) -> Figure:
    # An equal aspect on a wider figure than the data moves the axes only when drawn.
    figure = Figure(figsize=(4, 3))
    axis = figure.add_subplot()
    axis.scatter(points[:, 0], points[:, 1], color="red", s=40)
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 5)
    axis.set_aspect("equal")
    figure.tight_layout()
    return figure


def test_each_link_lands_on_its_dot_in_the_saved_map(tmp_path: Path) -> None:
    points = np.array([[1.0, 1.0], [8.0, 4.0], [5.0, 2.5]])
    figure = figure_with_points(points)
    figure.savefig(tmp_path / "map.png", dpi=DPI)

    pixels = pixel_positions(figure, figure.axes[0], points, DPI)

    image = cv2.imread(str(tmp_path / "map.png"))
    assert image is not None
    width, height = saved_size_px(figure, DPI)
    assert image.shape[1] == pytest.approx(width, abs=1)
    assert image.shape[0] == pytest.approx(height, abs=1)
    for x_px, y_px in pixels:
        blue, green, red = image[round(y_px), round(x_px)]
        assert red > 200 and green < 80 and blue < 80


def test_each_placed_camera_links_to_its_image_and_says_if_it_is_kept(
    tmp_path: Path,
) -> None:
    trajectory = Trajectory(
        positions=np.array([0, 2]),
        on_map=np.array([[1.0, 1.0], [8.0, 4.0]]),
        heights=np.array([1.0, 1.0]),
        image_count=3,
    )
    figure = figure_with_points(trajectory.on_map)

    links = trajectory_links(
        figure, trajectory, ["a.jpg", "b.jpg", "c d.jpg"], tmp_path, [0, 1], DPI
    )

    assert [link.label for link in links] == [
        "image 0: a.jpg, kept",
        "image 2: c d.jpg, removed",
    ]
    assert links[1].target == (tmp_path / "c d.jpg").resolve().as_uri()
    assert links[1].target.endswith("c%20d.jpg")


def test_the_map_names_and_links_every_camera_with_paths_escaped() -> None:
    link = MapLink(10.0, 20.0, "file:///survey/a&b.jpg", "image 0: a&b.jpg, kept")

    html = "\n".join(clickable_image("map.png", (100.0, 50.0), [link], "Map"))

    assert 'viewBox="0 0 100.0 50.0"' in html
    assert '<a href="file:///survey/a&amp;b.jpg" target="_blank">' in html
    assert "<title>image 0: a&amp;b.jpg, kept</title>" in html
    assert html.count("<circle") == 1


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="pandoc not installed")
def test_pandoc_keeps_the_links_and_their_names_whole(tmp_path: Path) -> None:
    links = [
        MapLink(
            10.0,
            20.0,
            f"file:///survey/{index}.jpg",
            f"image {index}: {index}.jpg, kept",
        )
        for index in range(3)
    ]
    report = tmp_path / "report.md"
    report.write_text(
        "# Report\n\n"
        + "\n".join(clickable_image("map.png", (100.0, 50.0), links, "Map"))
    )
    cv2.imwrite(str(tmp_path / "map.png"), np.zeros((50, 100, 3), np.uint8))

    # The same reading as scripts/demo/open_report.sh.
    subprocess.run(
        [
            "pandoc",
            "report.md",
            "--from",
            "markdown-markdown_in_html_blocks",
            "--wrap=preserve",
            "--standalone",
            "--embed-resources",
            "--metadata",
            "pagetitle=Report",
            "-o",
            "report.html",
        ],
        cwd=tmp_path,
        check=True,
    )

    html = (tmp_path / "report.html").read_text()
    svg = html[html.index("<svg") : html.index("</svg>")]
    assert svg.count('<a href="file:///survey/') == 3
    assert "<title>image 2: 2.jpg, kept</title>" in svg
    assert "<p>" not in svg
