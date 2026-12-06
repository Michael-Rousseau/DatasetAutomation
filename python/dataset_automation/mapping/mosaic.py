"""A picture of the seafloor from above: every image projected on the fitted plane.

Each cell of the map takes its colour from the image that sees it most vertically: least
parallax from the relief. Oblique surveys (the second dataset looks at a slope at about 45°)
contribute the part of each image that meets the seafloor nearby.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from dataset_automation.colmap.files import Camera, Pose
from dataset_automation.mapping.seafloor import Seafloor

# A cell seen more obliquely than this is left to another image, or to none.
MAX_VIEW_ANGLE_DEG = 55.0
# Rays meeting the seafloor farther than this many camera heights do not outline a footprint.
MAX_REACH = 4.0
# A sampled pixel this dark is the black ring of a lens housing, not seafloor.
DARK = 25
# Images are decoded at a quarter of their size: a map does not need more.
REDUCTION = 4
BORDER_SAMPLES = 20
# Cells: fine enough to see the seafloor at the typical camera height, the canvas bounded.
CELLS_PER_HEIGHT = 300
MAX_CANVAS = 4000


@dataclass(frozen=True, eq=False)
class Mosaic:
    """`pixels` are BGR, row 0 at the lowest `along` coordinate; `low` is the map coordinate
    of the corner of cell (0, 0)."""

    pixels: np.ndarray
    low: np.ndarray
    cell: float

    @property
    def extent(self) -> tuple[float, float, float, float]:
        rows, columns = self.pixels.shape[:2]
        return (
            float(self.low[0]),
            float(self.low[0] + columns * self.cell),
            float(self.low[1]),
            float(self.low[1] + rows * self.cell),
        )


def build_mosaic(
    seafloor: Seafloor,
    camera: Camera,
    poses: Mapping[str, Pose],
    image_root: Path,
) -> Mosaic:
    """Mosaic of the images named in `poses`, read from `image_root`, over the area flown."""
    centres = np.array([pose.centre for pose in poses.values()])
    on_map = seafloor.on_map(centres)
    typical_height = float(np.median(seafloor.height(centres)))
    # The map covers where the camera went, with one typical height around it.
    low = on_map.min(axis=0) - typical_height
    high = on_map.max(axis=0) + typical_height
    cell = max(
        typical_height / CELLS_PER_HEIGHT, float((high - low).max()) / MAX_CANVAS
    )
    columns, rows = np.ceil((high - low) / cell).astype(int)
    canvas = np.zeros((rows, columns, 3), np.uint8)
    best = np.full((rows, columns), np.inf, np.float32)
    small = camera.matrix.copy()
    small[:2] /= REDUCTION
    for name, pose in poses.items():
        outline = footprint(camera, pose, seafloor)
        if outline is None:
            continue
        first = np.maximum(np.floor((outline.min(axis=0) - low) / cell).astype(int), 0)
        last = np.minimum(
            np.ceil((outline.max(axis=0) - low) / cell).astype(int), [columns, rows]
        )
        if (last <= first).any():
            continue
        image = cv2.imread(str(image_root / name), cv2.IMREAD_REDUCED_COLOR_4)
        if image is None:
            continue
        _paint(
            canvas,
            best,
            image,
            small,
            camera.distortion,
            pose,
            seafloor,
            low,
            cell,
            first,
            last,
        )
    return Mosaic(canvas, low, cell)


def footprint(camera: Camera, pose: Pose, seafloor: Seafloor) -> np.ndarray | None:
    """Map coordinates where the rays through the image border meet the seafloor nearby;
    None when too few of them do (a camera looking at the horizon)."""
    width, height = camera.width, camera.height
    steps = np.linspace(0, 1, BORDER_SAMPLES)
    border = np.concatenate(
        [
            np.column_stack([steps * width, np.zeros_like(steps)]),
            np.column_stack([np.full_like(steps, width), steps * height]),
            np.column_stack([(1 - steps) * width, np.full_like(steps, height)]),
            np.column_stack([np.zeros_like(steps), (1 - steps) * height]),
        ]
    )
    normalised = cv2.undistortPoints(
        border.reshape(-1, 1, 2), camera.matrix, camera.distortion
    ).reshape(-1, 2)
    # Directions in the world: Rᵀ d for each ray d = (x, y, 1), written row-wise.
    rays = np.column_stack([normalised, np.ones(len(normalised))]) @ pose.rotation
    centre = pose.centre
    camera_height = float(seafloor.height(centre[None])[0])
    towards_floor = rays @ seafloor.normal
    with np.errstate(divide="ignore", invalid="ignore"):
        reach = -camera_height / towards_floor
    meets = (towards_floor < 0) & (
        reach * np.linalg.norm(rays, axis=1) <= MAX_REACH * camera_height
    )
    if meets.sum() < 3:
        return None
    return seafloor.on_map(centre + reach[meets, None] * rays[meets])


def _paint(
    canvas: np.ndarray,
    best: np.ndarray,
    image: np.ndarray,
    matrix: np.ndarray,
    distortion: np.ndarray,
    pose: Pose,
    seafloor: Seafloor,
    low: np.ndarray,
    cell: float,
    first: np.ndarray,
    last: np.ndarray,
) -> None:
    """Copy into `canvas` the cells this image sees more vertically than any image before."""
    across = low[0] + (np.arange(first[0], last[0]) + 0.5) * cell
    along = low[1] + (np.arange(first[1], last[1]) + 0.5) * cell
    grid_across, grid_along = np.meshgrid(across, along)
    world = seafloor.point(grid_across, grid_along).reshape(-1, 3)
    in_camera = world @ pose.rotation.T + pose.translation
    pixels, _ = cv2.projectPoints(
        world, cv2.Rodrigues(pose.rotation)[0], pose.translation, matrix, distortion
    )
    pixels = pixels.reshape(grid_across.shape + (2,)).astype(np.float32)
    height, width = image.shape[:2]
    towards_camera = pose.centre - world
    cosine = (towards_camera @ seafloor.normal) / np.linalg.norm(towards_camera, axis=1)
    cosine = cosine.reshape(grid_across.shape)
    visible = (
        (in_camera[:, 2].reshape(grid_across.shape) > 0)
        & (pixels[..., 0] >= 0)
        & (pixels[..., 0] < width - 1)
        & (pixels[..., 1] >= 0)
        & (pixels[..., 1] < height - 1)
        & (cosine > np.cos(np.radians(MAX_VIEW_ANGLE_DEG)))
    )
    region = (slice(first[1], last[1]), slice(first[0], last[0]))
    score = (1 - cosine).astype(np.float32)
    candidate = visible & (score < best[region])
    if not candidate.any():
        return
    sampled = cv2.remap(image, pixels[..., 0], pixels[..., 1], cv2.INTER_LINEAR)
    better = candidate & (sampled.max(axis=-1) > DARK)
    canvas[region][better] = sampled[better]
    best[region][better] = score[better]
