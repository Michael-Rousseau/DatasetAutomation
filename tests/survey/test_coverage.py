from dataset_automation.survey.coverage import (
    neighbour_overlaps,
    stationary_stretches,
    thin_stretches,
)


def test_one_overlap_per_link_none_where_unknown() -> None:
    known = {(0, 1): 0.9, (1, 2): 0.8, (0, 2): 0.7, (3, 4): 0.5}

    assert neighbour_overlaps(5, known) == [0.9, 0.8, None, 0.5]


def test_links_below_the_usual_survey_overlap() -> None:
    overlaps = [0.9, 0.55, 0.4, 0.8, None, 0.3]

    assert thin_stretches(overlaps) == [(1, 2), (5, 5)]


def test_a_single_near_copy_is_not_the_camera_holding_still() -> None:
    overlaps = [0.97, 0.8, 0.96, 0.98, 0.99, 0.7, None, 0.97]

    assert stationary_stretches(overlaps) == [(2, 4)]
