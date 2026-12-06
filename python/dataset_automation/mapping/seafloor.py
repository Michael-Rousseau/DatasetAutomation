"""The seafloor as a plane fitted to a reconstruction's points, and the map drawn in it.

No reference pose is needed: the plane comes from the 3D points, its axes from the trajectory.
A flat seafloor is wrong near relief (2.7 m on Mermaid); it is good enough to draw where the
camera went, not to measure.
"""

from dataclasses import dataclass

import numpy as np

# Share of the points farthest from a first plane left out of the second fit: fish, divers
# and mistriangulated points would tilt it.
TRIMMED_SHARE = 0.1


@dataclass(frozen=True, eq=False)
class Seafloor:
    """`normal` points towards the cameras; `across` is the main direction of the trajectory,
    `along` completes a right-handed frame. All are unit vectors in reconstruction units."""

    origin: np.ndarray
    normal: np.ndarray
    across: np.ndarray
    along: np.ndarray

    def on_map(self, points: np.ndarray) -> np.ndarray:
        """(N, 3) points to (N, 2) map coordinates."""
        offsets = points - self.origin
        return np.column_stack([offsets @ self.across, offsets @ self.along])

    def height(self, points: np.ndarray) -> np.ndarray:
        """Signed distance of (N, 3) points above the plane."""
        return (points - self.origin) @ self.normal

    def point(self, across: np.ndarray, along: np.ndarray) -> np.ndarray:
        """Points of the plane at map coordinates, any shape, with a last axis of 3."""
        return (
            self.origin
            + np.asarray(across)[..., None] * self.across
            + np.asarray(along)[..., None] * self.along
        )


def fit_seafloor(points: np.ndarray, camera_centres: np.ndarray) -> Seafloor:
    """Least-squares plane of (N, 3) `points`, fitted twice to leave the far ones out."""
    if len(points) < 3 or len(camera_centres) < 2:
        raise ValueError("need at least 3 points and 2 cameras to fit a seafloor")
    origin, normal = _plane(points)
    distance = np.abs((points - origin) @ normal)
    origin, normal = _plane(
        points[distance <= np.quantile(distance, 1 - TRIMMED_SHARE)]
    )
    if np.median((camera_centres - origin) @ normal) < 0:
        normal = -normal
    offsets = camera_centres - origin
    in_plane = offsets - np.outer(offsets @ normal, normal)
    _, _, directions = np.linalg.svd(
        in_plane - in_plane.mean(axis=0), full_matrices=False
    )
    across = directions[0] - (directions[0] @ normal) * normal
    across /= np.linalg.norm(across)
    return Seafloor(origin, normal, across, np.cross(normal, across))


def _plane(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    origin = points.mean(axis=0)
    _, _, directions = np.linalg.svd(points - origin, full_matrices=False)
    return origin, directions[2]
