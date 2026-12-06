from pathlib import Path

import cv2
import numpy as np
import pytest

from dataset_automation.colmap.files import Camera, Pose
from dataset_automation.mapping.mosaic import build_mosaic, footprint
from dataset_automation.mapping.seafloor import Seafloor

WIDTH, HEIGHT, FOCAL = 400, 300, 200.0
CAMERA = Camera(
    WIDTH,
    HEIGHT,
    np.array([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1.0]]),
    np.zeros(4),
)
FLOOR = Seafloor(
    origin=np.zeros(3),
    normal=np.array([0.0, 0.0, 1.0]),
    across=np.array([1.0, 0.0, 0.0]),
    along=np.array([0.0, 1.0, 0.0]),
)
# Looking straight down: the camera's z axis is the world's −z, its y axis the world's −y.
DOWN = np.diag([1.0, -1.0, -1.0])


def looking_down_from(x: float, height: float) -> Pose:
    centre = np.array([x, 0.0, height])
    return Pose(DOWN, -DOWN @ centre)


def test_footprint_of_a_vertical_view_is_the_frame_scaled_by_height() -> None:
    outline = footprint(CAMERA, looking_down_from(0.0, 2.0), FLOOR)

    assert outline is not None
    np.testing.assert_allclose(outline.min(axis=0), [-2.0, -1.5], atol=1e-6)
    np.testing.assert_allclose(outline.max(axis=0), [2.0, 1.5], atol=1e-6)


def test_a_camera_looking_up_has_no_footprint() -> None:
    up = Pose(np.eye(3), -np.array([0.0, 0.0, 2.0]))

    assert footprint(CAMERA, up, FLOOR) is None


def test_mosaic_puts_each_image_where_its_camera_sees(tmp_path: Path) -> None:
    left, right = (
        np.full((HEIGHT, WIDTH, 3), 60, np.uint8),
        np.full((HEIGHT, WIDTH, 3), 200, np.uint8),
    )
    left[..., 2], right[..., 0] = 220, 220  # red on the left, blue on the right (BGR)
    cv2.imwrite(str(tmp_path / "a.png"), left)
    cv2.imwrite(str(tmp_path / "b.png"), right)
    poses = {
        "a.png": looking_down_from(-3.0, 2.0),
        "b.png": looking_down_from(3.0, 2.0),
    }

    mosaic = build_mosaic(FLOOR, CAMERA, poses, tmp_path)

    def colour_at(x: float, y: float) -> np.ndarray:
        column = int((x - mosaic.low[0]) / mosaic.cell)
        row = int((y - mosaic.low[1]) / mosaic.cell)
        return mosaic.pixels[row, column]

    assert colour_at(-3.0, 0.0)[2] == pytest.approx(220, abs=3)
    assert colour_at(3.0, 0.0)[0] == pytest.approx(220, abs=3)
    assert colour_at(0.0, 0.0).tolist() == [0, 0, 0]
