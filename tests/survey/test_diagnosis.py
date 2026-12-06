import pytest

from dataset_automation.survey.diagnosis import diagnose


def line(
    image_count: int, overlap_by_gap: dict[int, float]
) -> dict[tuple[int, int], float]:
    return {
        (first, first + gap): overlap
        for first in range(image_count)
        for gap, overlap in overlap_by_gap.items()
        if first + gap < image_count
    }


def strong(image_count: int) -> dict[int, int]:
    return dict.fromkeys(range(image_count - 1), 1000)


def test_removes_the_images_a_chosen_overlap_does_not_need() -> None:
    overlaps = line(9, {1: 0.9, 2: 0.82, 3: 0.7})

    diagnosis = diagnose(9, overlaps, strong(9), threshold=0.80, protected_share=0.0)

    assert diagnosis.kept == [0, 2, 4, 6, 8]
    assert diagnosis.removed_count == 4
    assert diagnosis.removed_share == pytest.approx(4 / 9)


def test_keeps_both_images_of_the_weakest_links() -> None:
    overlaps = line(9, {1: 0.9, 2: 0.82, 3: 0.7})
    inliers = strong(9) | {4: 30}

    diagnosis = diagnose(9, overlaps, inliers, threshold=0.80, protected_share=0.125)

    assert diagnosis.protected == {4, 5}
    assert {4, 5} <= set(diagnosis.kept)
    assert diagnosis.weak_stretches == [(4, 4)]


def test_reports_where_neighbours_could_not_be_related() -> None:
    overlaps = line(8, {1: 0.9})
    for link in (2, 3):
        del overlaps[(link, link + 1)]

    diagnosis = diagnose(8, overlaps, strong(8), protected_share=0.0)

    assert diagnosis.breaks == [(2, 3)]


def test_curve_follows_the_same_rule_as_the_selection() -> None:
    overlaps = line(9, {1: 0.9, 2: 0.82, 3: 0.7})

    diagnosis = diagnose(9, overlaps, strong(9), threshold=0.80, protected_share=0.0)

    at_threshold = next(p for p in diagnosis.curve if p.threshold == 0.80)
    assert at_threshold.kept_count == len(diagnosis.kept)


def test_nothing_to_diagnose_without_images() -> None:
    diagnosis = diagnose(0, {}, {})

    assert diagnosis.kept == []
    assert diagnosis.removed_share == 0.0
