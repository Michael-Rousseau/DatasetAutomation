import cv2
import numpy as np
import pytest

from dataset_automation.targets.numbers import (
    CELL_INSIDE_PX,
    SITE_NUMBERS,
    NumberReader,
    on_cell,
    upright,
)
from dataset_automation.targets.plates import STRAIGHT_SIDE_PX
from tests.targets.scenes import place, plate_picture, seafloor

NICE = SITE_NUMBERS["cap-de-nice"]
TURNS = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)


@pytest.fixture(scope="module")
def reader() -> NumberReader:
    return NumberReader(NICE)


def straight(number: str, turn: int | None = None) -> np.ndarray:
    plate = cv2.resize(plate_picture(number), (STRAIGHT_SIDE_PX, STRAIGHT_SIDE_PX))
    plate = cv2.GaussianBlur(plate, (0, 0), 1.0)
    return plate if turn is None else cv2.rotate(plate, turn)


def test_every_quarter_turn_comes_back_upright() -> None:
    reference = straight("10")

    for turn in TURNS:
        assert np.array_equal(upright(straight("10", turn)), reference)


@pytest.mark.parametrize("number", NICE)
def test_each_number_is_read_whatever_the_turn(
    reader: NumberReader, number: str
) -> None:
    for turn in TURNS:
        read = reader.read(straight(number, turn))
        assert read.number == number
        assert read.margin > 0


def test_number_is_read_after_straightening_a_tilted_plate(
    reader: NumberReader,
) -> None:
    corners = np.array([[300.0, 200], [460, 230], [440, 330], [290, 310]])
    scene = place(seafloor(800, 600), plate_picture("15"), corners)
    square = np.array([[0, 0], [96, 0], [96, 96], [0, 96]], dtype=np.float32)
    homography = cv2.getPerspectiveTransform(corners.astype(np.float32), square)

    read = reader.read(cv2.warpPerspective(scene, homography, (96, 96)))

    assert read.number == "15"


def test_no_number_is_read_from_bare_texture(reader: NumberReader) -> None:
    texture = cv2.resize(seafloor(200, 200), (STRAIGHT_SIDE_PX, STRAIGHT_SIDE_PX))

    assert reader.read(texture).number is None


def test_wide_numbers_are_shrunk_into_the_cell() -> None:
    glyph = np.full((10, 60), 255, np.uint8)

    cell = on_cell(glyph)

    assert cell.shape == (CELL_INSIDE_PX, CELL_INSIDE_PX)
    assert cell[:, 0].max() == 0  # a margin is left on each side


def test_reading_needs_at_least_two_numbers() -> None:
    with pytest.raises(ValueError):
        NumberReader(["10"])
