"""Synthetic mires: a plate drawn as the real ones are printed, placed on a textured seafloor."""

import cv2
import numpy as np

from dataset_automation.targets.numbers import draw_number

# Grey levels as measured on the real plates: the dark cells are about the seafloor's level.
LIGHT, DARK, GREY_R, LIGHT_A, FRAME = 205, 115, 160, 195, 235


def plate_picture(number: str, side_px: int = 240) -> np.ndarray:
    """Grey plate, upright (M top-left, A top-right), white frame, number in the centre."""
    cell = side_px // 3
    levels = [[DARK, LIGHT, LIGHT_A], [LIGHT, DARK, LIGHT], [GREY_R, LIGHT, DARK]]
    plate = np.zeros((3 * cell, 3 * cell), np.uint8)
    for row in range(3):
        for col in range(3):
            plate[row * cell : (row + 1) * cell, col * cell : (col + 1) * cell] = (
                levels[row][col]
            )
    glyph = draw_number(number, int(cell * 0.45))
    glyph = glyph[:, : cell - 8]
    top = cell + (cell - glyph.shape[0]) // 2
    left = cell + (cell - glyph.shape[1]) // 2
    region = plate[top : top + glyph.shape[0], left : left + glyph.shape[1]]
    np.maximum(region, glyph, out=region)
    cv2.rectangle(plate, (0, 0), (3 * cell - 1, 3 * cell - 1), FRAME, 4)
    return plate


def seafloor(width: int = 1600, height: int = 1200, seed: int = 0) -> np.ndarray:
    """Grey texture of blurred noise, mid grey, no straight edges."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, (height, width)).astype(np.float32)
    texture = (
        cv2.GaussianBlur(noise, (0, 0), 6) * 45
        + cv2.GaussianBlur(noise, (0, 0), 2) * 25
    )
    return np.clip(110 + texture, 0, 255).astype(np.uint8)


def place(
    background: np.ndarray, picture: np.ndarray, corners: np.ndarray
) -> np.ndarray:
    """`picture` warped onto `corners` (4, 2: its top-left, top-right, bottom-right,
    bottom-left) of a copy of `background`, then slightly blurred as underwater."""
    height, width = picture.shape
    source = np.array(
        [[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32
    )
    homography = cv2.getPerspectiveTransform(source, corners.astype(np.float32))
    size = (background.shape[1], background.shape[0])
    warped = cv2.warpPerspective(picture, homography, size)
    mask = cv2.warpPerspective(np.full_like(picture, 255), homography, size)
    scene = np.where(mask > 127, warped, background)
    return cv2.GaussianBlur(scene, (0, 0), 1.2)


def to_colour(grey: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def colour_chart(
    rows: int = 6, cols: int = 4, cell_px: int = 40, seed: int = 1
) -> np.ndarray:
    """A chart of patches of random grey levels, like the colour charts laid next to mires."""
    rng = np.random.default_rng(seed)
    levels = rng.integers(120, 240, (rows, cols)).astype(np.uint8)
    chart = np.kron(levels, np.ones((cell_px, cell_px), np.uint8))
    cv2.rectangle(chart, (0, 0), (chart.shape[1] - 1, chart.shape[0] - 1), 60, 6)
    return chart
