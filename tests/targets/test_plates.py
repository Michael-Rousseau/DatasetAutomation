import numpy as np
import pytest

from dataset_automation.targets.plates import (
    MIN_EDGE_SHARPNESS,
    MIN_PATTERN,
    border_measures,
    find_plates,
    grid_pattern,
    order_corners,
)
from tests.targets.scenes import (
    colour_chart,
    place,
    plate_picture,
    seafloor,
    to_colour,
)

# The 3 x 3 background levels of a printed mire, upright.
MIRE = np.array([[115.0, 205, 195], [205, 115, 205], [160, 205, 115]])
TILTED = np.array([[900.0, 700], [1080, 740], [1050, 860], [880, 830]])


def test_a_clean_grid_scores_one_whatever_its_quarter_turn() -> None:
    for turns in range(4):
        assert grid_pattern(np.rot90(MIRE, turns)) == pytest.approx(1.0)


def test_grid_with_a_light_centre_is_not_a_mire() -> None:
    levels = MIRE.copy()
    levels[1, 1] = 205

    assert grid_pattern(levels) <= 0


def test_grid_without_contrast_is_noise() -> None:
    assert grid_pattern(np.full((3, 3), 150.0) + np.eye(3)) == -1.0


def test_blur_does_not_lower_the_pattern_score() -> None:
    # Blur pulls light and dark cells together: the score follows the plate's own contrast.
    washed = 150 + (MIRE - 150) * 0.3

    assert grid_pattern(washed) == pytest.approx(grid_pattern(MIRE))


def test_corners_run_clockwise_from_the_top_left() -> None:
    square = np.array([[10.0, 10], [0, 10], [10, 0], [0, 0]])

    assert order_corners(square).tolist() == [[0, 0], [10, 0], [10, 10], [0, 10]]


def test_plate_on_the_seafloor_is_found_at_its_corners() -> None:
    scene = to_colour(place(seafloor(), plate_picture("13"), TILTED))

    plates = find_plates(scene)

    assert len(plates) == 1
    found = order_corners(plates[0].corners)
    assert np.abs(found - order_corners(TILTED)).max() < 8
    assert plates[0].pattern >= MIN_PATTERN


def test_two_plates_are_found_once_each() -> None:
    other = TILTED + [-600, 200]
    background = place(seafloor(seed=3), plate_picture("9"), other)
    scene = to_colour(place(background, plate_picture("2"), TILTED))

    centres = sorted(plate.centre[0] for plate in find_plates(scene))

    assert len(centres) == 2
    assert centres[0] == pytest.approx(other.mean(axis=0)[0], abs=8)
    assert centres[1] == pytest.approx(TILTED.mean(axis=0)[0], abs=8)


def test_bare_seafloor_has_no_plate() -> None:
    assert find_plates(to_colour(seafloor(seed=5))) == []


def test_colour_chart_is_not_taken_for_a_mire() -> None:
    corners = np.array([[700.0, 400], [860, 400], [860, 640], [700, 640]])
    scene = to_colour(place(seafloor(seed=7), colour_chart(), corners))

    assert find_plates(scene) == []


def test_sharp_bright_square_has_a_step_and_sharp_sides() -> None:
    grey = np.full((300, 300), 80, np.uint8)
    grey[100:200, 100:200] = 200
    square = np.array([[100.0, 100], [199, 100], [199, 199], [100, 199]])

    step, sharpness = border_measures(grey, square)

    assert step > 100
    assert sharpness > MIN_EDGE_SHARPNESS
