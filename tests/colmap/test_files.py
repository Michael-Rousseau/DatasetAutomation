import io
from pathlib import Path

import numpy as np
import pytest

from dataset_automation.colmap.files import (
    read_camera,
    read_camera_centres,
    read_point_errors,
    read_points,
    read_poses,
    write_match_list,
)

HEADER = (
    "# Image list with two lines of data per image:\n"
    "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
    "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
    "# Number of images: 3, mean observations per image: 1\n"
)


def test_match_list_has_one_pair_of_names_per_line() -> None:
    file = io.StringIO()

    count = write_match_list(file, [("a/1.jpg", "a/2.jpg"), ("a/1.jpg", "b/7.jpg")])

    assert count == 2
    assert file.getvalue() == "a/1.jpg a/2.jpg\na/1.jpg b/7.jpg\n"


def test_centre_is_where_the_camera_is_not_its_translation(tmp_path: Path) -> None:
    images = tmp_path / "images.txt"
    half = np.sqrt(0.5)
    images.write_text(
        HEADER
        # No rotation: the camera sits at −t.
        + "1 1 0 0 0 1 2 3 1 line/0001.JPG\n"
        + "10.5 20.5 -1 30.0 40.0 7\n"
        # World-to-camera rotation of 90° about z, and no 2D point at all.
        + f"2 {half} 0 0 {half} 1 0 0 1 line/0002.JPG\n"
        + "\n"
        + "3 1 0 0 0 0 0 0 1 name with spaces.jpg\n"
        + "1.0 2.0 5\n"
    )

    centres = read_camera_centres(images)

    assert list(centres) == ["line/0001.JPG", "line/0002.JPG", "name with spaces.jpg"]
    np.testing.assert_allclose(centres["line/0001.JPG"], [-1.0, -2.0, -3.0])
    # Rᵀ turns t = (1, 0, 0) into (0, −1, 0); the centre is its opposite.
    np.testing.assert_allclose(centres["line/0002.JPG"], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(centres["name with spaces.jpg"], [0.0, 0.0, 0.0])


def test_model_without_any_image_gives_no_centre(tmp_path: Path) -> None:
    images = tmp_path / "images.txt"
    images.write_text(HEADER)

    assert read_camera_centres(images) == {}


def test_file_that_is_not_a_model_is_refused(tmp_path: Path) -> None:
    images = tmp_path / "images.txt"
    images.write_text("1 2 3\n\n")

    with pytest.raises(ValueError):
        read_camera_centres(images)


def test_points_come_with_their_colour(tmp_path: Path) -> None:
    points = tmp_path / "points3D.txt"
    points.write_text(
        "# 3D point list with one line of data per point:\n"
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        "7 1.5 -2.0 0.25 10 200 30 0.81 1 5 2 9\n"
        "9 0.0 0.0 4.0 255 0 0 1.2 3 1 4 2 5 3\n"
    )

    positions, colours = read_points(points)

    np.testing.assert_allclose(positions, [[1.5, -2.0, 0.25], [0.0, 0.0, 4.0]])
    np.testing.assert_array_equal(colours, [[10, 200, 30], [255, 0, 0]])


def test_model_without_any_point(tmp_path: Path) -> None:
    points = tmp_path / "points3D.txt"
    points.write_text("# empty\n")

    positions, colours = read_points(points)

    assert positions.shape == (0, 3)
    assert colours.shape == (0, 3)


def test_pose_maps_the_centre_to_the_camera_origin(tmp_path: Path) -> None:
    images = tmp_path / "images.txt"
    half = np.sqrt(0.5)
    images.write_text(HEADER + f"2 {half} 0 0 {half} 1 0 0 1 line/0002.JPG\n\n")

    pose = read_poses(images)["line/0002.JPG"]

    np.testing.assert_allclose(
        pose.rotation @ pose.centre + pose.translation, 0, atol=1e-12
    )
    np.testing.assert_allclose(np.linalg.det(pose.rotation), 1.0)


def test_reads_an_opencv_camera(tmp_path: Path) -> None:
    cameras = tmp_path / "cameras.txt"
    cameras.write_text(
        "# Camera list with one line of data per camera:\n"
        "1 OPENCV 3840 2880 2306.4 2316.0 1920 1440 -0.198 0.226 -0.0005 0.0001\n"
    )

    camera = read_camera(cameras)

    assert (camera.width, camera.height) == (3840, 2880)
    np.testing.assert_allclose(camera.matrix[0], [2306.4, 0, 1920])
    np.testing.assert_allclose(camera.distortion, [-0.198, 0.226, -0.0005, 0.0001])


def test_refuses_another_camera_model(tmp_path: Path) -> None:
    cameras = tmp_path / "cameras.txt"
    cameras.write_text("1 SIMPLE_RADIAL 640 480 500 320 240 0.01\n")

    with pytest.raises(ValueError, match="OPENCV"):
        read_camera(cameras)


def test_reads_the_reprojection_error_of_each_point(tmp_path: Path) -> None:
    points = tmp_path / "points3D.txt"
    points.write_text(
        "# header\n7 1.5 -2.0 0.25 10 200 30 0.81 1 5 2 9\n9 0 0 4 255 0 0 1.2 3 1\n"
    )

    np.testing.assert_allclose(read_point_errors(points), [0.81, 1.2])
