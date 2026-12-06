"""Loop closure candidates from the descriptors COLMAP extracted: our image resemblance, without
matching anything.

COLMAP's sequential matching ties each image to the next ones and to images 1, 2, 4, 8 … apart.
On a survey that goes out and back, an image and the one taken over the same place on the way
back are not a fixed number of images apart, and the passes are never tied: on the second
dataset the reconstruction folded. These candidates, verified by COLMAP, unfold it
(docs/overlap_journal.md, 2026-12-06).
"""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dataset_automation.features.vlad import root_sift, train_codebook, vlad
from dataset_automation.sources.colmap_database import MAX_IMAGE_ID
from dataset_automation.survey.loop_candidates import propose_far_pairs

CANDIDATES_PER_IMAGE = 10
# Images this close in time are already tied by the sequential matching.
MIN_GAP = 30
CODEBOOK_SAMPLES_PER_IMAGE = 120
SEED = 0


@dataclass(frozen=True)
class LoopCandidates:
    """Pairs of image names, as COLMAP names them, for it to match and verify."""

    pairs: list[tuple[str, str]]


def propose_loop_pairs(
    database_path: Path,
    candidates_per_image: int = CANDIDATES_PER_IMAGE,
    min_gap: int = MIN_GAP,
) -> LoopCandidates:
    """For each image, the `candidates_per_image` images more than `min_gap` apart in capture
    order that resemble it most. The codebook is learnt from the survey itself."""
    connection = sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)
    try:
        images = sorted(
            connection.execute("SELECT image_id, name FROM images"),
            key=lambda image: image[1],
        )
        if len(images) <= min_gap + 1:
            return LoopCandidates(pairs=[])
        # The descriptors of a dive do not fit in memory together: a sample of each image for
        # the codebook, then one image at a time for its vector.
        random = np.random.default_rng(SEED)
        samples = []
        for image_id, _ in images:
            descriptors = _descriptors(connection, image_id)
            count = min(CODEBOOK_SAMPLES_PER_IMAGE, len(descriptors))
            samples.append(
                descriptors[random.choice(len(descriptors), count, replace=False)]
            )
        codebook = train_codebook(np.vstack(samples), seed=SEED)
        vectors = np.stack(
            [
                vlad(_descriptors(connection, image_id), codebook)
                for image_id, _ in images
            ]
        )
    finally:
        connection.close()
    candidates = propose_far_pairs(vectors, candidates_per_image, min_gap)
    return LoopCandidates(
        pairs=[
            (images[pair.index_a][1], images[pair.index_b][1]) for pair in candidates
        ]
    )


def count_verified(database_path: Path, pairs: list[tuple[str, str]]) -> int:
    """How many of `pairs` COLMAP verified: links between passes it will use."""
    connection = sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)
    try:
        image_id = dict(connection.execute("SELECT name, image_id FROM images"))
        verified = {
            pair_id
            for (pair_id,) in connection.execute(
                "SELECT pair_id FROM two_view_geometries WHERE rows > 0"
            )
        }
    finally:
        connection.close()
    return sum(
        _pair_id(image_id[first], image_id[second]) in verified
        for first, second in pairs
    )


def _descriptors(connection: sqlite3.Connection, image_id: int) -> np.ndarray:
    row = connection.execute(
        "SELECT rows, cols, data FROM descriptors WHERE image_id = ?", (image_id,)
    ).fetchone()
    if row is None or row[0] == 0:
        return np.zeros((0, 128), np.float32)
    rows, cols, data = row
    return root_sift(np.frombuffer(data, np.uint8).reshape(rows, cols))


def _pair_id(first: int, second: int) -> int:
    low, high = min(first, second), max(first, second)
    return low * MAX_IMAGE_ID + high
