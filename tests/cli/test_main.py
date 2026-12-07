from pathlib import Path

import cv2
import pytest

from dataset_automation.cli.main import main
from dataset_automation.report.selection import KEPT_IMAGES, REPORT
from tests.survey.scenes import scene, sliding_views


def folder_of_views(folder: Path, count: int) -> Path:
    folder.mkdir()
    for position, view in enumerate(sliding_views(count, scene())):
        cv2.imwrite(str(folder / f"{position:02d}.png"), view)
    return folder


def test_select_writes_the_images_to_keep_and_a_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = folder_of_views(tmp_path / "dive", 5)

    main(["select", str(folder), "--output", str(tmp_path / "out")])

    kept = (tmp_path / "out" / KEPT_IMAGES).read_text().splitlines()
    assert 2 <= len(kept) <= 5
    assert kept[0].endswith("00.png")
    assert kept[-1].endswith("04.png")
    assert (
        (tmp_path / "out" / REPORT)
        .read_text()
        .startswith(f"# Selection of {tmp_path.name}/dive")
    )
    assert "5 images compared" in capsys.readouterr().out


def test_select_again_reuses_the_measurements(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = folder_of_views(tmp_path / "dive", 4)
    main(["select", str(folder), "--output", str(tmp_path / "out")])
    capsys.readouterr()

    main(["select", str(folder), "--output", str(tmp_path / "out"), "--overlap", "0.6"])

    assert "measurements reused" in capsys.readouterr().out
    assert "reused" in (tmp_path / "out" / REPORT).read_text()


@pytest.mark.parametrize(
    ("option", "value"),
    [("--overlap", "1.5"), ("--protect-weakest", "-0.1"), ("--neighbours", "0")],
)
def test_select_refuses_a_bad_setting_before_matching(
    tmp_path: Path, option: str, value: str
) -> None:
    folder = folder_of_views(tmp_path / "dive", 2)

    with pytest.raises(SystemExit, match=option):
        main(["select", str(folder), option, value])


def test_select_refuses_something_that_is_not_a_folder(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="not a folder"):
        main(["select", str(tmp_path / "missing")])


def test_colmap_says_when_colmap_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = folder_of_views(tmp_path / "dive", 2)
    monkeypatch.setattr("shutil.which", lambda program: None)

    with pytest.raises(SystemExit, match="COLMAP is not installed"):
        main(["colmap", str(folder), "--output", str(tmp_path / "out")])


def test_colmap_refuses_a_bad_setting_before_anything(tmp_path: Path) -> None:
    folder = folder_of_views(tmp_path / "dive", 2)

    with pytest.raises(SystemExit, match="--overlap"):
        main(["colmap", str(folder), "--overlap", "0"])


def test_select_adds_the_timeline_when_asked(tmp_path: Path) -> None:
    folder = folder_of_views(tmp_path / "dive", 4)

    main(["select", str(folder), "--output", str(tmp_path / "out"), "--timeline"])

    assert (tmp_path / "out" / "timeline.png").exists()
    assert "## The dive at a glance" in (tmp_path / "out" / REPORT).read_text()


def test_select_report_has_no_timeline_by_default(tmp_path: Path) -> None:
    folder = folder_of_views(tmp_path / "dive", 4)

    main(["select", str(folder), "--output", str(tmp_path / "out")])

    assert not (tmp_path / "out" / "timeline.png").exists()


def test_select_measures_image_quality_when_asked(tmp_path: Path) -> None:
    folder = folder_of_views(tmp_path / "dive", 4)

    main(["select", str(folder), "--output", str(tmp_path / "out"), "--quality"])

    report = (tmp_path / "out" / REPORT).read_text()
    assert "## Image quality" in report
    assert (tmp_path / "out" / "image_quality.csv").exists()
    assert (tmp_path / "out" / "quality.png").exists()
