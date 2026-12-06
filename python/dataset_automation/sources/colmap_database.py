"""Our overlaps from the matches COLMAP verified: no matching of our own.

COLMAP keeps, for every pair it compared, the indices of the matches that agree with one
geometry (`two_view_geometries`), and the keypoints of every image in pixels of the full image.
Our homography estimate on those matches gives the same overlaps as our own chain, within
0.01 in median on Mermaid, in seconds instead of minutes (docs/overlap_journal.md, 2026-12-06).
"""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dataset_automation.features.interface import Features, Matches
from dataset_automation.survey.deduplication import mutual_overlap
from dataset_automation.survey.pairwise import estimate_homography_overlap

# COLMAP numbers a pair as image_id1 * MAX_IMAGE_ID + image_id2, image_id1 < image_id2.
MAX_IMAGE_ID = 2147483647

Pair = tuple[int, int]


@dataclass(frozen=True)
class ColmapOverlaps:
    """Images of the database in capture order (the order of their names), and what their
    verified matches say. Keys are positions, as in `StoredSequence`."""

    names: list[str]
    earlier_in_later: dict[Pair, float]
    mutual_overlaps: dict[Pair, float]
    neighbour_inliers: dict[int, int]
    compared_pair_count: int
    unknown_pair_count: int


def read_colmap_overlaps(database_path: Path) -> ColmapOverlaps:
    connection = sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)
    try:
        return _overlaps(connection)
    finally:
        connection.close()


def _overlaps(connection: sqlite3.Connection) -> ColmapOverlaps:
    images = connection.execute(
        "SELECT images.image_id, images.name, cameras.width, cameras.height "
        "FROM images JOIN cameras USING (camera_id)"
    ).fetchall()
    images.sort(key=lambda image: image[1])
    position = {image_id: index for index, (image_id, *_) in enumerate(images)}
    size = {image_id: (width, height) for image_id, _, width, height in images}
    keypoints = _keypoints(connection)

    earlier_in_later: dict[Pair, float] = {}
    mutual_overlaps: dict[Pair, float] = {}
    inliers: dict[Pair, int] = {}
    unknown = 0
    pairs = connection.execute("SELECT pair_id, rows, data FROM two_view_geometries")
    for pair_id, count, data in pairs:
        first_id, second_id = _image_ids(pair_id)
        first, second = position[first_id], position[second_id]
        key = (min(first, second), max(first, second))
        inliers[key] = count
        estimate = _estimate(
            keypoints, first_id, second_id, size[first_id], size[second_id], count, data
        )
        if estimate is None:
            unknown += 1
            continue
        first_in_second, second_in_first = estimate
        earlier_in_later[key] = first_in_second if first < second else second_in_first
        mutual_overlaps[key] = mutual_overlap(first_in_second, second_in_first)
    return ColmapOverlaps(
        names=[name for _, name, _, _ in images],
        earlier_in_later=earlier_in_later,
        mutual_overlaps=mutual_overlaps,
        # A neighbour pair COLMAP never verified shares no agreeing match.
        neighbour_inliers={
            link: inliers.get((link, link + 1), 0) for link in range(len(images) - 1)
        },
        compared_pair_count=len(inliers),
        unknown_pair_count=unknown,
    )


def _keypoints(connection: sqlite3.Connection) -> dict[int, np.ndarray]:
    """Pixel positions only: COLMAP stores 2, 4 or 6 values per keypoint (position, then
    scale and orientation or an affine shape)."""
    return {
        image_id: np.frombuffer(data, np.float32).reshape(rows, cols)[:, :2]
        for image_id, rows, cols, data in connection.execute(
            "SELECT image_id, rows, cols, data FROM keypoints WHERE rows > 0"
        )
    }


def _image_ids(pair_id: int) -> tuple[int, int]:
    second = pair_id % MAX_IMAGE_ID
    return (pair_id - second) // MAX_IMAGE_ID, second


def _estimate(
    keypoints: dict[int, np.ndarray],
    first_id: int,
    second_id: int,
    first_size: tuple[int, int],
    second_size: tuple[int, int],
    count: int,
    data: bytes | None,
) -> tuple[float, float] | None:
    """(share of the first image seen by the second, the reverse), None when unknown."""
    if count == 0 or data is None:
        return None
    indices = np.frombuffer(data, np.uint32).reshape(count, 2).astype(np.int64)
    estimate = estimate_homography_overlap(
        _features(keypoints[first_id]),
        _features(keypoints[second_id]),
        Matches(indices, np.ones(count)),
        first_size,
        second_size,
    )
    if estimate.a_in_b is None or estimate.b_in_a is None:
        return None
    return estimate.a_in_b, estimate.b_in_a


def _features(points: np.ndarray) -> Features:
    # The overlap estimate reads positions only; descriptors stay in COLMAP's database.
    return Features(
        keypoints=points.astype(float),
        descriptors=np.zeros((len(points), 1), np.float32),
        scores=np.zeros(len(points)),
    )
