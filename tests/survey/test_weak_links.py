import pytest

from dataset_automation.survey.weak_links import (
    images_of_links,
    stretches,
    weakest_links,
)


def test_takes_the_links_with_fewest_matches() -> None:
    inliers = {
        0: 900,
        1: 40,
        2: 800,
        3: 60,
        4: 700,
        5: 1000,
        6: 650,
        7: 500,
        8: 750,
        9: 950,
    }

    assert weakest_links(inliers, 0.2) == {1, 3}


def test_ties_go_to_the_earlier_link() -> None:
    assert weakest_links({0: 100, 1: 50, 2: 50, 3: 100}, 0.25) == {1}


def test_no_share_protects_nothing() -> None:
    assert weakest_links({0: 1, 1: 2}, 0.0) == set()


def test_rejects_a_share_outside_zero_one() -> None:
    with pytest.raises(ValueError):
        weakest_links({0: 1}, 1.5)


def test_a_link_protects_both_its_images() -> None:
    assert images_of_links([3, 7]) == {3, 4, 7, 8}


def test_consecutive_positions_form_one_stretch() -> None:
    assert stretches([9, 3, 4, 5, 12, 10]) == [(3, 5), (9, 10), (12, 12)]


def test_no_position_no_stretch() -> None:
    assert stretches([]) == []
