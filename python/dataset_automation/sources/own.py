"""Our own chain on a folder of images: register the files, match each image with the next
ones, and keep the result so that another selection does not match again.

Needs Python and OpenCV only. About 13 minutes for Mermaid's 1,244 images.
"""

import json
import logging
import sqlite3
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path

from dataset_automation.features.interface import FeatureExtractor, FeatureMatcher
from dataset_automation.sources.pipeline import (
    MODULE,
    SequenceFile,
    record_file_sequence,
)
from dataset_automation.sources.stored_pairs import (
    StoredSequence,
    load_neighbour_inliers,
    load_stored_sequence,
)
from dataset_automation.storage.database import RunId, start_run
from dataset_automation.storage.images import (
    register_image_files,
    registered_images_under,
)
from dataset_automation.survey.pairwise import (
    MIN_INLIER_SPREAD,
    MIN_INLIERS,
    RANSAC_THRESHOLD_PX,
    SPREAD_INLIER_SHARE,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MeasuredFolder:
    """`files` are the image files of the folder in capture order; `sequence` holds the ones
    that could be compared. `reused` says the overlaps come from an earlier run."""

    run_id: RunId
    reused: bool
    files: list[Path]
    sequence: StoredSequence
    neighbour_inliers: dict[int, int]

    @property
    def not_compared(self) -> list[Path]:
        compared = {path.resolve() for path in self.sequence.paths}
        return [path for path in self.files if path.resolve() not in compared]


def files_in_capture_order(
    connection: sqlite3.Connection, image_root: Path
) -> list[SequenceFile]:
    """Registered image files under `image_root` that still exist, in the order of their paths:
    the capture order until ingestion fills `images.timestamp_s`."""
    return sorted(
        (
            SequenceFile(image.image_id, image.path)
            for image in registered_images_under(connection, image_root)
            if image.path.exists()
        ),
        key=lambda file: file.path,
    )


def chain_parameters(
    image_root: Path,
    neighbour_count: int,
    extractor: FeatureExtractor,
    matcher: FeatureMatcher,
    calibration: str | None = None,
) -> dict[str, object]:
    """What decides the overlaps of a run: two runs with the same parameters agree."""
    return {
        "mode": "sequential",
        "image_root": str(image_root.resolve()),
        "neighbour_count": neighbour_count,
        "extractor": _settings(extractor),
        "matcher": _settings(matcher),
        "method": "homography",
        "calibration": calibration,
        "min_inliers": MIN_INLIERS,
        "ransac_threshold_px": RANSAC_THRESHOLD_PX,
        "min_inlier_spread": MIN_INLIER_SPREAD,
        "spread_inlier_share": SPREAD_INLIER_SHARE,
    }


def find_complete_run(
    connection: sqlite3.Connection,
    parameters: dict[str, object],
    files: list[SequenceFile],
) -> RunId | None:
    """Latest run with these parameters that reached the last file of the folder.

    Pairs are recorded in capture order, so a run that has a pair with the last file went to
    the end. A folder whose last file cannot be read is matched again every time.
    """
    if not files:
        return None
    wanted = json.loads(json.dumps(parameters))
    runs = connection.execute(
        "SELECT id, parameters FROM runs WHERE module = ? ORDER BY id DESC", (MODULE,)
    )
    last_image = files[-1].image_id
    for run_id, stored in runs.fetchall():
        if json.loads(stored) != wanted:
            continue
        reached_the_end = connection.execute(
            "SELECT 1 FROM pairs WHERE run_id = ? AND (image_a_id = ? OR image_b_id = ?) "
            "LIMIT 1",
            (run_id, last_image, last_image),
        ).fetchone()
        if reached_the_end:
            return RunId(run_id)
    return None


def measure_folder(
    connection: sqlite3.Connection,
    image_root: Path,
    extractor: FeatureExtractor,
    matcher: FeatureMatcher,
    neighbour_count: int,
) -> MeasuredFolder:
    """Overlaps of each image with the next `neighbour_count` ones, from an earlier complete
    run with the same parameters when there is one."""
    register_image_files(connection, image_root, f"{MODULE}-register")
    files = files_in_capture_order(connection, image_root)
    if not files:
        raise ValueError(f"no JPEG or PNG image under {image_root}")
    parameters = chain_parameters(image_root, neighbour_count, extractor, matcher)
    run_id = find_complete_run(connection, parameters, files)
    reused = run_id is not None
    if run_id is None:
        run_id = start_run(connection, MODULE, parameters)
        logger.info(
            "matching %d images, %d neighbours each", len(files), neighbour_count
        )
        record_file_sequence(
            connection, run_id, files, extractor, matcher, neighbour_count
        )
    sequence = load_stored_sequence(connection, run_id)
    return MeasuredFolder(
        run_id=run_id,
        reused=reused,
        files=[file.path for file in files],
        sequence=sequence,
        neighbour_inliers=load_neighbour_inliers(
            connection, run_id, sequence.image_ids
        ),
    )


def _settings(component: object) -> object:
    """Extractors and matchers are dataclasses: their fields are their settings."""
    if is_dataclass(component) and not isinstance(component, type):
        return asdict(component)
    return getattr(component, "name", type(component).__name__)
