from pathlib import Path

from dataset_automation.report.timeline import timeline_figure, timeline_sections
from dataset_automation.survey.diagnosis import diagnose

PATHS = [Path(f"dive/img_{position:02d}.jpg") for position in range(10)]


def diagnosis_of(neighbour_overlap: dict[int, float]):
    overlaps = {(link, link + 1): value for link, value in neighbour_overlap.items()}
    return diagnose(10, overlaps, dict.fromkeys(range(9), 1000), 0.80, 0.0)


def test_sections_name_the_thin_and_the_still_stretches() -> None:
    diagnosis = diagnosis_of(
        {0: 0.9, 1: 0.5, 2: 0.55, 3: 0.9, 4: 0.97, 5: 0.98, 6: 0.99, 7: 0.9, 8: 0.9}
    )

    text = "\n".join(
        line for section in timeline_sections(PATHS, diagnosis) for line in section
    )

    assert "- images 1 to 3 (`img_01.jpg` to `img_03.jpg`)" in text
    assert "- images 4 to 7 (`img_04.jpg` to `img_07.jpg`)" in text
    assert "![The dive at a glance](timeline.png)" in text


def test_a_regular_survey_has_nothing_to_report() -> None:
    diagnosis = diagnosis_of(dict.fromkeys(range(9), 0.85))

    sections = timeline_sections(PATHS, diagnosis)

    assert [section[-1] for section in sections[1:]] == ["None.", "None."]


def test_figure_draws_a_survey_with_unknown_links(tmp_path: Path) -> None:
    diagnosis = diagnosis_of({0: 0.9, 1: 0.5, 3: 0.97, 4: 0.98})

    timeline_figure(diagnosis).savefig(tmp_path / "timeline.png")

    assert (tmp_path / "timeline.png").stat().st_size > 0
