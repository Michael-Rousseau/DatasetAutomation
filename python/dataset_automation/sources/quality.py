"""Image quality of every image of a survey, read once and kept in a file next to the results."""

import csv
import logging
from collections.abc import Sequence
from dataclasses import astuple
from pathlib import Path

import cv2
import numpy as np

from dataset_automation.survey.image_quality import (
    MEASURES,
    ImageQuality,
    measure_quality,
)

PROGRESS_EVERY = 200

logger = logging.getLogger(__name__)


def measure_images(paths: Sequence[Path], cache: Path) -> dict[int, ImageQuality]:
    """Quality of each readable image, by position in `paths`. An image already measured with
    the same size and modification time is read from `cache` instead."""
    known = _read_cache(cache)
    qualities: dict[int, ImageQuality] = {}
    rows = []
    measured = 0
    for position, path in enumerate(paths):
        stamp = _stamp(path)
        if stamp is None:
            continue
        quality = known.get((str(path.resolve()), stamp))
        if quality is None:
            grey = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
            if grey is None:
                continue
            quality = measure_quality(np.asarray(grey))
            measured += 1
            if measured % PROGRESS_EVERY == 0:
                logger.info("%d images measured", measured)
        qualities[position] = quality
        rows.append([str(path.resolve()), *stamp, *astuple(quality)])
    _write_cache(cache, rows)
    return qualities


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        status = path.stat()
    except OSError:
        return None
    return status.st_size, status.st_mtime_ns


def _read_cache(cache: Path) -> dict[tuple[str, tuple[int, int]], ImageQuality]:
    if not cache.exists():
        return {}
    with cache.open(newline="") as file:
        return {
            (row["path"], (int(row["size"]), int(row["modified_ns"]))): ImageQuality(
                *(float(row[name]) for name in MEASURES)
            )
            for row in csv.DictReader(file)
        }


def _write_cache(cache: Path, rows: list[list[object]]) -> None:
    with cache.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "size", "modified_ns", *MEASURES])
        writer.writerows(rows)
