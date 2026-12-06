from pathlib import Path

from dataset_automation.report.selection import (
    CURVE_PLOT,
    CURVE_TABLE,
    IMAGES,
    KEPT_IMAGES,
    REPORT,
    Measurement,
    render_report,
    write_selection,
)
from dataset_automation.survey.diagnosis import diagnose

PATHS = [Path(f"dive/img_{position:02d}.jpg") for position in range(9)]
OVERLAPS = {
    (first, first + gap): overlap
    for first in range(9)
    for gap, overlap in ((1, 0.9), (2, 0.82), (3, 0.7))
    if first + gap < 9
}
MEASUREMENT = Measurement("test chain", 7, False, 12.0, Path("survey.sqlite"))


def diagnosis_with_weak_link_and_break():
    inliers = dict.fromkeys(range(8), 1000) | {4: 30}
    overlaps = {pair: overlap for pair, overlap in OVERLAPS.items() if pair != (6, 7)}
    return diagnose(9, overlaps, inliers, 0.80, protected_share=0.125)


def test_report_gives_the_numbers_a_person_asks_first() -> None:
    diagnosis = diagnose(9, OVERLAPS, dict.fromkeys(range(8), 1000), 0.80, 0.0)

    report = render_report(
        Path("dive"), PATHS, [Path("dive/broken.jpg")], diagnosis, MEASUREMENT
    )

    assert "| Images in the folder | 10 |" in report
    assert "| Images compared | 9 |" in report
    assert "| Images removed | 4 (44.4%) |" in report
    assert "| 0.80 | 5 | 44.4% |" in report
    assert "## Weak stretches\n\nWhere" in report
    assert report.count("None.") == 2


def test_report_names_the_images_of_weak_stretches_and_breaks() -> None:
    report = render_report(
        Path("dive"), PATHS, [], diagnosis_with_weak_link_and_break(), MEASUREMENT
    )

    assert "- images 4 to 5 (`img_04.jpg` to `img_05.jpg`)" in report
    assert "- images 6 to 7 (`img_06.jpg` to `img_07.jpg`)" in report


def test_writes_every_file_of_a_selection(tmp_path: Path) -> None:
    diagnosis = diagnose(9, OVERLAPS, dict.fromkeys(range(8), 1000), 0.80, 0.0)

    write_selection(tmp_path / "out", Path("dive"), PATHS, [], diagnosis, MEASUREMENT)

    kept = (tmp_path / "out" / KEPT_IMAGES).read_text().splitlines()
    assert kept == [str(PATHS[position]) for position in (0, 2, 4, 6, 8)]
    rows = (tmp_path / "out" / IMAGES).read_text().splitlines()
    assert rows[0] == "image,status,compared_with,overlap,protected"
    assert len(rows) == 10
    for name in (CURVE_TABLE, CURVE_PLOT, REPORT):
        assert (tmp_path / "out" / name).stat().st_size > 0


def test_stretches_that_touch_read_as_one() -> None:
    inliers = dict.fromkeys(range(8), 1000) | {1: 10, 2: 10, 4: 10}

    diagnosis = diagnose(9, OVERLAPS, inliers, 0.80, protected_share=0.375)
    report = render_report(Path("dive"), PATHS, [], diagnosis, MEASUREMENT)

    assert diagnosis.weak_stretches == [(1, 2), (4, 4)]
    assert "- images 1 to 5 (`img_01.jpg` to `img_05.jpg`)" in report


def test_one_break_is_not_written_in_the_plural() -> None:
    overlaps = {pair: overlap for pair, overlap in OVERLAPS.items() if pair != (6, 7)}
    diagnosis = diagnose(9, overlaps, dict.fromkeys(range(8), 1000), 0.80, 0.0)

    report = render_report(Path("dive"), PATHS, [], diagnosis, MEASUREMENT)

    assert "| Neighbours that could not be related | 1 link in 1 stretch |" in report


def test_title_names_the_folder_with_its_parent(tmp_path: Path) -> None:
    folder = tmp_path / "mermaid" / "images"
    diagnosis = diagnose(9, OVERLAPS, dict.fromkeys(range(8), 1000), 0.80, 0.0)

    report = render_report(folder, PATHS, [], diagnosis, MEASUREMENT)

    assert report.startswith("# Selection of mermaid/images\n")
