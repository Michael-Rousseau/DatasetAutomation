import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest

from dataset_automation.features.interface import Features
from dataset_automation.features.matching import RatioTestMatcher
from dataset_automation.features.sift import SiftExtractor
from dataset_automation.sources.own import measure_folder
from dataset_automation.storage.database import open_database
from tests.survey.scenes import STEP_PX, WIDTH, scene, sliding_views


class CountingExtractor:
    name = "counting-sift"

    def __init__(self) -> None:
        self.calls = 0
        self.sift = SiftExtractor(scale=1.0)

    def extract(self, image: np.ndarray, mask: np.ndarray | None = None) -> Features:
        self.calls += 1
        return self.sift.extract(image, mask)


@pytest.fixture
def database(tmp_path: Path) -> sqlite3.Connection:
    return open_database(tmp_path / "survey.sqlite")


def folder_of_views(folder: Path, count: int) -> Path:
    folder.mkdir()
    for position, view in enumerate(sliding_views(count, scene())):
        cv2.imwrite(str(folder / f"{position:02d}.png"), view)
    return folder


def test_measures_the_overlap_of_each_image_with_the_next(
    database: sqlite3.Connection, tmp_path: Path
) -> None:
    folder = folder_of_views(tmp_path / "dive", 4)

    measured = measure_folder(
        database, folder, CountingExtractor(), RatioTestMatcher(), neighbour_count=2
    )

    assert not measured.reused
    assert [path.name for path in measured.sequence.paths] == [
        "00.png",
        "01.png",
        "02.png",
        "03.png",
    ]
    assert measured.sequence.earlier_in_later[(0, 1)] == pytest.approx(
        1 - STEP_PX / WIDTH, abs=0.01
    )
    assert set(measured.neighbour_inliers) == {0, 1, 2}
    assert measured.not_compared == []


def test_a_second_run_reuses_the_measurements(
    database: sqlite3.Connection, tmp_path: Path
) -> None:
    folder = folder_of_views(tmp_path / "dive", 4)
    extractor = CountingExtractor()
    first = measure_folder(database, folder, extractor, RatioTestMatcher(), 2)
    calls = extractor.calls

    second = measure_folder(database, folder, extractor, RatioTestMatcher(), 2)

    assert second.reused
    assert second.run_id == first.run_id
    assert extractor.calls == calls
    assert second.sequence.earlier_in_later == first.sequence.earlier_in_later


def test_other_settings_are_measured_again(
    database: sqlite3.Connection, tmp_path: Path
) -> None:
    folder = folder_of_views(tmp_path / "dive", 4)
    first = measure_folder(database, folder, CountingExtractor(), RatioTestMatcher(), 2)

    second = measure_folder(
        database, folder, CountingExtractor(), RatioTestMatcher(), 3
    )

    assert not second.reused
    assert second.run_id != first.run_id


def test_an_image_added_to_the_folder_is_measured_again(
    database: sqlite3.Connection, tmp_path: Path
) -> None:
    folder = folder_of_views(tmp_path / "dive", 4)
    measure_folder(database, folder, CountingExtractor(), RatioTestMatcher(), 2)
    (folder / "04.png").write_bytes((folder / "03.png").read_bytes())

    again = measure_folder(database, folder, CountingExtractor(), RatioTestMatcher(), 2)

    assert not again.reused
    assert len(again.sequence.paths) == 5


def test_an_unreadable_file_is_reported_not_compared(
    database: sqlite3.Connection, tmp_path: Path
) -> None:
    folder = folder_of_views(tmp_path / "dive", 3)
    (folder / "01b.png").write_bytes(b"not an image")

    measured = measure_folder(
        database, folder, CountingExtractor(), RatioTestMatcher(), 2
    )

    assert [path.name for path in measured.not_compared] == ["01b.png"]
    assert len(measured.sequence.paths) == 3


def test_a_folder_without_images_is_refused(
    database: sqlite3.Connection, tmp_path: Path
) -> None:
    (tmp_path / "empty").mkdir()

    with pytest.raises(ValueError, match="no JPEG or PNG"):
        measure_folder(
            database, tmp_path / "empty", CountingExtractor(), RatioTestMatcher(), 2
        )
