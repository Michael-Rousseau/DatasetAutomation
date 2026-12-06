import sqlite3
from pathlib import Path

import numpy as np
import pytest

from dataset_automation.features.matching import RatioTestMatcher
from dataset_automation.features.sift import SiftExtractor
from dataset_automation.sources.colmap_database import (
    MAX_IMAGE_ID,
    read_colmap_overlaps,
)
from tests.survey.scenes import HEIGHT, STEP_PX, WIDTH, scene, sliding_views

EXTRACTOR = SiftExtractor(scale=1.0)
# Only the columns the reader uses; COLMAP's own tables have more.
SCHEMA = """
CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, width INTEGER, height INTEGER);
CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER);
CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);
CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, data BLOB);
"""


def colmap_database(
    path: Path, image_count: int, failed_pairs=(), missing_pairs=()
) -> Path:
    """A database as COLMAP leaves it after matching a camera sliding over a flat scene.

    Image ids are given in the reverse of the name order, as parallel extraction can.
    """
    views = sliding_views(image_count, scene())
    features = [EXTRACTOR.extract(view) for view in views]
    connection = sqlite3.connect(path)
    connection.executescript(SCHEMA)
    connection.execute("INSERT INTO cameras VALUES (1, ?, ?)", (WIDTH, HEIGHT))
    image_id = {position: image_count - position for position in range(image_count)}
    for position, found in enumerate(features):
        keypoints = np.zeros((len(found), 6), np.float32)
        keypoints[:, :2] = found.keypoints
        connection.execute(
            "INSERT INTO images VALUES (?, ?, 1)",
            (image_id[position], f"dive/{position:02d}.png"),
        )
        connection.execute(
            "INSERT INTO keypoints VALUES (?, ?, 6, ?)",
            (image_id[position], len(found), keypoints.tobytes()),
        )
    for first in range(image_count):
        for second in range(first + 1, min(first + 3, image_count)):
            if (first, second) in missing_pairs:
                continue
            low, high = sorted((image_id[first], image_id[second]))
            pair = (first, second) if image_id[first] == low else (second, first)
            matches = RatioTestMatcher().match(features[pair[0]], features[pair[1]])
            indices = matches.index_pairs.astype(np.uint32)
            count = 0 if (first, second) in failed_pairs else len(indices)
            connection.execute(
                "INSERT INTO two_view_geometries VALUES (?, ?, ?)",
                (
                    low * MAX_IMAGE_ID + high,
                    count,
                    indices.tobytes() if count else None,
                ),
            )
    connection.commit()
    connection.close()
    return path


def test_overlaps_follow_the_order_of_the_names(tmp_path: Path) -> None:
    overlaps = read_colmap_overlaps(colmap_database(tmp_path / "database.db", 4))

    assert overlaps.names == [f"dive/{position:02d}.png" for position in range(4)]
    assert overlaps.earlier_in_later[(0, 1)] == pytest.approx(
        1 - STEP_PX / WIDTH, abs=0.01
    )
    assert overlaps.earlier_in_later[(1, 3)] == pytest.approx(
        1 - 2 * STEP_PX / WIDTH, abs=0.01
    )
    assert overlaps.compared_pair_count == 5
    assert overlaps.unknown_pair_count == 0


def test_a_pair_colmap_could_not_verify_is_unknown(tmp_path: Path) -> None:
    database = colmap_database(tmp_path / "database.db", 4, failed_pairs={(1, 2)})

    overlaps = read_colmap_overlaps(database)

    assert (1, 2) not in overlaps.earlier_in_later
    assert overlaps.unknown_pair_count == 1
    assert overlaps.neighbour_inliers[1] == 0
    assert overlaps.neighbour_inliers[0] > 100


def test_a_neighbour_pair_never_compared_has_no_agreeing_match(tmp_path: Path) -> None:
    database = colmap_database(tmp_path / "database.db", 4, missing_pairs={(2, 3)})

    overlaps = read_colmap_overlaps(database)

    assert overlaps.neighbour_inliers[2] == 0
    assert overlaps.compared_pair_count == 4
