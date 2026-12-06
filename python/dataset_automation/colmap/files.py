"""Text files exchanged with COLMAP: the pairs to match, the cameras it placed, its points.

Formats are COLMAP's own (https://colmap.github.io/format.html). Images are named by their
path relative to the image folder given to COLMAP.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np

# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
IMAGE_LINE_FIELDS = 10
# POINT3D_ID, X, Y, Z, R, G, B, ERROR, then the track, which is not read.
POINT_LINE_FIELDS = 8
# CAMERA_ID, MODEL, WIDTH, HEIGHT, fx, fy, cx, cy, k1, k2, p1, p2
OPENCV_CAMERA_FIELDS = 12


@dataclass(frozen=True, eq=False)
class Pose:
    """World to camera: a world point X is at `rotation @ X + translation` in the camera."""

    rotation: np.ndarray
    translation: np.ndarray

    @property
    def centre(self) -> np.ndarray:
        return -self.rotation.T @ self.translation


@dataclass(frozen=True, eq=False)
class Camera:
    """Pinhole matrix and OpenCV distortion (k1, k2, p1, p2), in pixels of the full image."""

    width: int
    height: int
    matrix: np.ndarray
    distortion: np.ndarray


def write_match_list(file: TextIO, pairs: Iterable[tuple[str, str]]) -> int:
    """One pair of image names per line, the list COLMAP matches instead of every pair.

    Returns the number of pairs written.
    """
    count = 0
    for first, second in pairs:
        file.write(f"{first} {second}\n")
        count += 1
    return count


def read_poses(images_file: Path) -> dict[str, Pose]:
    """Pose of each registered image of a text model (`images.txt`), by image name, in the
    order of the file. Images COLMAP could not place are absent."""
    poses: dict[str, Pose] = {}
    lines = [
        line
        for line in images_file.read_text().splitlines()
        if not line.startswith("#")
    ]
    # Two lines per image: its pose, then its 2D points, which may be an empty line.
    for line in lines[::2]:
        fields = line.split(maxsplit=IMAGE_LINE_FIELDS - 1)
        if len(fields) != IMAGE_LINE_FIELDS:
            raise ValueError(f"not an image line of a COLMAP text model: {line!r}")
        quaternion = np.array(fields[1:5], dtype=float)
        poses[fields[9]] = Pose(
            _rotation(quaternion), np.array(fields[5:8], dtype=float)
        )
    return poses


def read_camera_centres(images_file: Path) -> dict[str, np.ndarray]:
    """Centre of each registered camera of a text model, by image name.

    COLMAP stores the world-to-camera rotation (a quaternion, w first) and translation: the
    centre is −Rᵀt.
    """
    return {name: pose.centre for name, pose in read_poses(images_file).items()}


def read_camera(cameras_file: Path) -> Camera:
    """The camera of a model calibrated with a single OPENCV camera (`cameras.txt`)."""
    lines = [
        line
        for line in cameras_file.read_text().splitlines()
        if line and not line.startswith("#")
    ]
    if len(lines) != 1:
        raise ValueError(f"expected one camera in {cameras_file}, found {len(lines)}")
    fields = lines[0].split()
    if fields[1] != "OPENCV" or len(fields) != OPENCV_CAMERA_FIELDS:
        raise ValueError(f"expected an OPENCV camera, got {lines[0]!r}")
    fx, fy, cx, cy, k1, k2, p1, p2 = (float(value) for value in fields[4:])
    return Camera(
        width=int(fields[2]),
        height=int(fields[3]),
        matrix=np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]),
        distortion=np.array([k1, k2, p1, p2]),
    )


def read_points(points_file: Path) -> tuple[np.ndarray, np.ndarray]:
    """Positions, (N, 3), and colours, (N, 3) in 0-255, of the 3D points of a text model
    (`points3D.txt`)."""
    positions: list[list[float]] = []
    colours: list[list[int]] = []
    for line in points_file.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split(maxsplit=POINT_LINE_FIELDS)
        if len(fields) < POINT_LINE_FIELDS:
            raise ValueError(f"not a point line of a COLMAP text model: {line!r}")
        positions.append([float(value) for value in fields[1:4]])
        colours.append([int(value) for value in fields[4:7]])
    return (
        np.array(positions, dtype=float).reshape(-1, 3),
        np.array(colours, dtype=np.uint8).reshape(-1, 3),
    )


def read_point_errors(points_file: Path) -> np.ndarray:
    """Mean reprojection error of each 3D point of a text model, in pixels."""
    return np.array(
        [
            float(line.split(maxsplit=POINT_LINE_FIELDS)[7])
            for line in points_file.read_text().splitlines()
            if line and not line.startswith("#")
        ]
    )


def _rotation(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
