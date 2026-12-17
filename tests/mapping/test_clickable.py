import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from matplotlib.figure import Figure

from dataset_automation.mapping.clickable import (
    MapLink,
    SurveyImages,
    camera_links,
    clickable_image,
    pixel_positions,
    saved_size_px,
)
from dataset_automation.mapping.figures import Trajectory, slice_panels, slices_figure
from dataset_automation.mapping.mosaic import Mosaic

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


def trajectory_of_points(points: np.ndarray, positions: list[int]) -> Trajectory:
    return Trajectory(
        positions=np.array(positions),
        on_map=points,
        heights=np.ones(len(points)),
        image_count=max(positions) + 1,
    )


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


def test_each_camera_shown_links_to_its_image_and_says_if_it_is_kept(
    tmp_path: Path,
) -> None:
    points = np.array([[1.0, 1.0], [5.0, 2.5], [8.0, 4.0]])
    trajectory = trajectory_of_points(points, [0, 1, 2])
    figure = figure_with_points(points)
    images = SurveyImages(["a.jpg", "b.jpg", "c d.jpg"], tmp_path, frozenset({0, 1}))

    links = camera_links(
        figure, figure.axes[0], trajectory, np.array([True, False, True]), images, DPI
    )

    assert [link.tag for link in links] == ["0, kept", "2, removed"]
    assert links[1].title == "image 2: c d.jpg, removed"
    assert links[1].target == (tmp_path / "c d.jpg").resolve().as_uri()
    assert links[1].target.endswith("c%20d.jpg")


def test_each_slice_panel_shows_the_cameras_of_its_sixth_of_the_dive() -> None:
    mosaic = Mosaic(pixels=np.zeros((20, 20, 3), np.uint8), low=np.zeros(2), cell=0.5)
    positions = list(range(12))
    points = np.column_stack([np.linspace(1, 9, 12), np.linspace(1, 9, 12)])
    trajectory = trajectory_of_points(points, positions)
    figure = slices_figure(mosaic, trajectory, kept=positions)

    panels = slice_panels(figure, trajectory)

    assert [axis for axis, _ in panels] == figure.axes
    assert [np.flatnonzero(shown).tolist() for _, shown in panels] == [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
        [8, 9],
        [10, 11],
    ]


def test_the_map_names_and_links_every_camera_with_paths_escaped() -> None:
    link = MapLink(10.0, 20.0, "0, kept", "image 0: a&b.jpg, kept", "file:///s/a&b.jpg")

    html = "\n".join(clickable_image("map.png", (900.0, 450.0), [link]))

    assert 'viewBox="0 0 900.0 450.0"' in html
    assert '<a href="file:///s/a&amp;b.jpg" target="_blank">' in html
    assert "<title>image 0: a&amp;b.jpg, kept</title>" in html
    assert re.search(r"<text [^>]*>0, kept</text>", html)
    assert html.count("<circle") == 1


def test_the_number_shown_on_hover_stays_on_the_map_near_its_right_edge() -> None:
    inside = MapLink(100.0, 200.0, "1, kept", "", "file:///s/1.jpg")
    near_right = MapLink(890.0, 200.0, "2, kept", "", "file:///s/2.jpg")

    html = "\n".join(clickable_image("map.png", (900.0, 450.0), [inside, near_right]))

    anchors = re.findall(r'<text x="([\d.]+)" [^>]*text-anchor="(\w+)"', html)
    assert anchors[0][1] == "start" and float(anchors[0][0]) > 100.0
    assert anchors[1][1] == "end" and float(anchors[1][0]) < 890.0


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="pandoc not installed")
def test_pandoc_keeps_the_links_and_their_names_whole(tmp_path: Path) -> None:
    links = [
        MapLink(
            10.0,
            20.0,
            f"{index}, kept",
            f"image {index}: {index}.jpg, kept",
            f"file:///survey/{index}.jpg",
        )
        for index in range(3)
    ]
    report = tmp_path / "report.md"
    report.write_text(
        "# Report\n\n" + "\n".join(clickable_image("map.png", (100.0, 50.0), links))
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
