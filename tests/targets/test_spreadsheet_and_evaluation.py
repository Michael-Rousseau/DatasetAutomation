from pathlib import Path

import pytest
from openpyxl import Workbook

from dataset_automation.targets.evaluation import compare, describe
from dataset_automation.targets.spreadsheet import ListedImage, read_mire_sheet

SHEET = "NI202409_CAP-EC_D04"


@pytest.fixture
def spreadsheet(tmp_path: Path) -> Path:
    """Laid out as the hand-made file: a title row, a stats row, the header, then images, with
    summary cells to the right that must not be read."""
    book = Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = SHEET
    sheet.append(["The Nice Cape East Cove", "Département :"])
    sheet.append(["Stats", "Img avec mire(s) :", 2])
    sheet.append(
        ["Images name", "Mire ?", "Quantité", "M1", "M10", "M13", "M1 occ:", 4]
    )
    sheet.append(["a.jpg", "YES", 1, None, 10, None, None, None, 1, 9])
    sheet.append(["b.jpg", "YES", 2, 1, None, 13])
    sheet.append(["c.jpg", "NO"])
    sheet.append(["d.jpg", "TRASH"])
    path = tmp_path / "mires.xlsx"
    book.save(path)
    return path


def test_sheet_lists_the_mires_of_each_image(spreadsheet: Path) -> None:
    listed = read_mire_sheet(spreadsheet, SHEET)

    assert listed == {
        "a.jpg": ListedImage("YES", frozenset({"M10"})),
        "b.jpg": ListedImage("YES", frozenset({"M1", "M13"})),
        "c.jpg": ListedImage("NO", frozenset()),
        "d.jpg": ListedImage("TRASH", frozenset()),
    }


LISTED = {
    "a.jpg": ListedImage("YES", frozenset({"M10"})),
    "b.jpg": ListedImage("YES", frozenset({"M1", "M13"})),
    "c.jpg": ListedImage("NO", frozenset()),
    "e.jpg": ListedImage("YES", frozenset({"M9"})),
}


def test_comparison_counts_images_plates_and_reads() -> None:
    reads = {
        "a.jpg": ["M10"],
        "b.jpg": ["M13", "M2", None],  # one plate beyond the two listed
        "c.jpg": ["M9"],
        "e.jpg": [],
        "not-listed.jpg": ["M1"],
    }

    result = compare(reads, LISTED)

    assert (result.images_with_mires, result.images_with_mires_found) == (3, 2)
    assert (result.images_without_mires, result.images_without_mires_flagged) == (1, 1)
    assert (result.mires_listed, result.mires_found) == (4, 3)
    assert result.plates_beyond_list == 2  # b's third plate, c's plate
    assert (result.reads_listed, result.reads_unlisted) == (2, 1)
    assert (result.single_checked, result.single_right) == (1, 1)
    assert result.read_per_id == {"M10": 1, "M13": 1}
    assert result.listed_per_id == {"M10": 1, "M1": 1, "M13": 1, "M9": 1}


def test_wrong_single_reads_are_listed_as_confusions() -> None:
    result = compare({"a.jpg": ["M13"], "e.jpg": [None]}, LISTED)

    assert result.single_right == 0
    assert result.single_confusions == {("M10", "M13"): 1, ("M9", "unread"): 1}
    assert any("M10 read M13" in line for line in describe(result))
