"""Read the number printed in the centre of a straightened mire plate.

No examples are needed: the possible numbers are drawn with DejaVu Sans (shipped with
matplotlib, free licence), centred on a dark square the size of the centre cell, and each
plate's centre is compared with every drawing by normalised correlation, a few pixels of shift
allowed. Drawing on the whole cell matters: a bare "1" would also fit inside "13".

The plate is first turned upright (M top-left, A top-right) from its corner levels; as the A
and R corners can be hard to tell apart on a blurred plate, the half turn is tried as well.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dataset_automation.targets.plates import GRID_PERCENTILE

# Numbers on the mires of the two surveyed sites: Cap de Nice (NI202409) and Mermaid (SR202204).
SITE_NUMBERS: dict[str, tuple[str, ...]] = {
    "cap-de-nice": ("1", "2", "9", "10", "13", "15"),
    "mermaid": ("26", "28", "29", "30", "33"),
}
FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
# On a plate straightened to 96 px, a cell is 32 px; its inside, without the borders, 26 px.
CELL_INSIDE_PX = 26
SEARCH_MARGIN_PX = 8
DIGIT_HEIGHTS_PX = (10, 12, 14, 16)
# Corner errors stretch a straightened plate: the numbers are drawn at three widths.
WIDTH_STRETCHES = (0.8, 1.0, 1.25)
BLUR_SIGMA_PX = 1.0
# Below this correlation, what sits in the centre is not a number (measured: 0.32 for a
# texture taken for a plate, 0.6 to 0.85 for real ones).
MIN_SIMILARITY = 0.5


@dataclass(frozen=True)
class NumberRead:
    """`number` is None when nothing matched well enough. `margin`: similarity of the best
    number minus that of the second, small when two numbers were close."""

    number: str | None
    similarity: float
    margin: float


class NumberReader:
    def __init__(self, numbers: Sequence[str], font: Path = FONT) -> None:
        if len(numbers) < 2:
            raise ValueError("at least two possible numbers are needed to read one")
        self.numbers = tuple(numbers)
        self._drawings = {number: _drawings(number, font) for number in self.numbers}

    def read(self, plate_grey: np.ndarray) -> NumberRead:
        """Number of a grey plate straightened square (`plates.straighten`), any orientation."""
        best = dict.fromkeys(self.numbers, -1.0)
        upright_plate = upright(plate_grey)
        for view in (upright_plate, cv2.rotate(upright_plate, cv2.ROTATE_180)):
            centre = _normalised(_centre_cell(view))
            for number, drawings in self._drawings.items():
                for drawing in drawings:
                    similarity = cv2.matchTemplate(
                        centre, drawing, cv2.TM_CCOEFF_NORMED
                    )
                    best[number] = max(best[number], float(similarity.max()))
        ranked = sorted(best.items(), key=lambda item: -item[1])
        (number, similarity), (_, second) = ranked[0], ranked[1]
        return NumberRead(
            number if similarity >= MIN_SIMILARITY else None,
            similarity,
            similarity - second,
        )


def upright(plate_grey: np.ndarray) -> np.ndarray:
    """Turned so that the dark M/E corners are top-left and bottom-right, and the lighter of
    the two others (A, lighter than R) top-right."""
    top_left, top_right, bottom_left, bottom_right = _corner_levels(plate_grey)
    if max(top_left, bottom_right) > max(top_right, bottom_left):
        plate_grey = cv2.rotate(plate_grey, cv2.ROTATE_90_CLOCKWISE)
        _, top_right, bottom_left, _ = _corner_levels(plate_grey)
    if bottom_left > top_right:
        plate_grey = cv2.rotate(plate_grey, cv2.ROTATE_180)
    return plate_grey


def draw_number(number: str, height_px: int, font: Path = FONT) -> np.ndarray:
    """White digits on black, cropped to the ink, about `height_px` tall."""
    face = ImageFont.truetype(str(font), int(height_px * 1.4))
    left, top, right, bottom = face.getbbox(number)
    canvas = Image.new("L", (int(right - left) + 8, int(bottom - top) + 8), 0)
    ImageDraw.Draw(canvas).text((4 - left, 4 - top), number, fill=255, font=face)
    ink = np.array(canvas)
    rows, cols = np.nonzero(ink > 40)
    return ink[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]


def on_cell(glyph: np.ndarray, side_px: int = CELL_INSIDE_PX) -> np.ndarray:
    """`glyph` centred on a black square of `side_px`, shrunk to fit if wider."""
    height, width = glyph.shape
    if width > side_px - 2:
        new_height = max(1, round(height * (side_px - 2) / width))
        glyph = cv2.resize(
            glyph, (side_px - 2, new_height), interpolation=cv2.INTER_AREA
        )
        height, width = glyph.shape
    height = min(height, side_px)
    cell = np.zeros((side_px, side_px), np.uint8)
    top, left = (side_px - height) // 2, (side_px - width) // 2
    cell[top : top + height, left : left + width] = glyph[:height]
    return cell


def _drawings(number: str, font: Path) -> list[np.ndarray]:
    drawings = []
    for height in DIGIT_HEIGHTS_PX:
        glyph = draw_number(number, height, font)
        for stretch in WIDTH_STRETCHES:
            width = max(1, round(glyph.shape[1] * stretch))
            stretched = cv2.resize(
                glyph, (width, glyph.shape[0]), interpolation=cv2.INTER_AREA
            )
            cell = cv2.GaussianBlur(on_cell(stretched), (0, 0), BLUR_SIGMA_PX)
            drawings.append(_normalised(cell))
    return drawings


def _centre_cell(plate: np.ndarray) -> np.ndarray:
    cell = plate.shape[0] // 3
    low, high = cell - SEARCH_MARGIN_PX, 2 * cell + SEARCH_MARGIN_PX
    return plate[low:high, low:high]


def _corner_levels(plate: np.ndarray) -> list[float]:
    cell = plate.shape[0] // 3
    origins = ((0, 0), (0, 2 * cell), (2 * cell, 0), (2 * cell, 2 * cell))
    return [
        float(np.percentile(plate[row : row + cell, col : col + cell], GRID_PERCENTILE))
        for row, col in origins
    ]


def _normalised(patch: np.ndarray) -> np.ndarray:
    values = patch.astype(np.float32)
    return (values - values.mean()) / (values.std() + 1e-3)
