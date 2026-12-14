"""Find mire plates in an underwater image.

A mire is a square plate printed as a 3 × 3 grid: the four edge cells light, the centre dark
with the number in white, the corners M and E dark, R grey and A light. Underwater it is the
brightest flat thing around, with sharp straight sides.

Three steps, all on grey levels (the red channel is lost a few metres down):

1. Candidates: bright regions of an adaptive threshold whose outline is a quadrilateral, at
   several window sizes and contrast levels, at half resolution. The dark M–centre–E diagonal
   splits a plate's light cells in two, so each threshold is also closed at a few sizes to
   join the halves back.
2. Refinement: the best candidates are segmented again with a threshold of their own window
   only, which fits the plate's outline much better than any global threshold.
3. Checks on each quadrilateral, straightened: the 3 × 3 pattern, the brightness step to a ring
   around it, and the sharpness of its four sides. Textures and rocks pass one or two of them,
   plates all three. Colour charts (4 × 6 patches) fail the pattern.
"""

from dataclasses import dataclass

import cv2
import numpy as np

SCALE = 0.5
STRAIGHT_SIDE_PX = 96
CLAHE_CLIP = 2.0
CLAHE_TILES = (16, 16)
# Adaptive threshold windows (px at half resolution) and how far above the local mean a pixel
# must be: small windows separate small plates, large ones keep large plates whole.
THRESHOLD_WINDOWS = (51, 101, 201)
THRESHOLD_OFFSETS = (15, 25, 35)
CLOSINGS_PX = (0, 7, 13, 21)
HULL_AREA_PX = (150, 30000)
# A quadrilateral must cover most of its region's hull, and its sides must not be too uneven
# (a plate seen at a steep angle is still at least a third as tall as it is wide).
MIN_QUAD_SHARE = 0.85
MIN_SIDE_RATIO = 0.3
REFINED_CANDIDATES = 40
# A candidate may be a single light cell of a plate whose dark cells split it: its own window
# must hold the whole plate (two more cells on any side) and accept up to the plate's area.
REFINE_WINDOW_GROWTH = 1.1
REFINED_AREA_RANGE = (0.3, 12.0)
# Acceptance, measured on the 328 images of Cap de Nice D04 (docs/targets.md).
MIN_PATTERN = 0.3
MIN_BRIGHTNESS_STEP = 20.0
MIN_EDGE_SHARPNESS = 1.2
# Below this difference between light and dark cells (grey levels) the pattern is noise.
MIN_GRID_CONTRAST = 12.0
GRID_PERCENTILE = 30
RING_GROWTH = 1.35


@dataclass(frozen=True, eq=False)
class Plate:
    """`corners` (4, 2) in pixels of the full image, clockwise from the one nearest the image's
    top-left. `pattern`: 1 for a perfect 3 × 3 grid, 0 or less when broken. `brightness_step`:
    grey levels between the plate and a ring around it. `edge_sharpness`: gradient across its
    sides over the typical gradient around it."""

    corners: np.ndarray
    pattern: float
    brightness_step: float
    edge_sharpness: float

    @property
    def centre(self) -> np.ndarray:
        return self.corners.mean(axis=0)

    @property
    def size_px(self) -> float:
        return float(np.sqrt(cv2.contourArea(self.corners.astype(np.float32))))


def find_plates(image: np.ndarray) -> list[Plate]:
    """Plates of a BGR image, best pattern first, at most one per place."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    first = [(pattern_score(grey, quad), quad) for quad in candidate_quads(grey)]
    pool = [quad for _, quad in first]
    for quad in _places_to_refine(grey, first):
        pool += refined_quads(grey, quad)
    scored = sorted(((pattern_score(grey, quad), quad) for quad in pool), key=_first)
    plates: list[Plate] = []
    for pattern, quad in scored:
        if pattern < MIN_PATTERN:
            break
        if any(_same_place(quad, plate.corners) for plate in plates):
            continue
        plate = _accepted(grey, quad, pattern)
        if plate is not None:
            plates.append(_sharpened(grey, plate))
    return plates


def _places_to_refine(
    grey: np.ndarray, scored: list[tuple[float, np.ndarray]]
) -> list[np.ndarray]:
    """The best candidate of each of the most promising places. A plate yields many candidates
    at one place: refining the best candidates would spend the budget on the first plate. A
    place whose candidates show no pattern (single light cells of a plate) comes after those
    that do, by how much brighter it is than its surroundings."""
    places: list[tuple[float, float, np.ndarray]] = []
    for pattern, quad in sorted(scored, key=_first):
        if any(_same_place(quad, other) for _, _, other in places):
            continue
        step = border_measures(grey, quad)[0] if pattern < MIN_PATTERN else 0.0
        places.append((pattern, step, quad))
    with_pattern = [quad for pattern, _, quad in places if pattern >= MIN_PATTERN]
    without = sorted(
        (item for item in places if item[0] < MIN_PATTERN), key=lambda item: -item[1]
    )
    ranked = with_pattern + [quad for _, _, quad in without]
    return ranked[:REFINED_CANDIDATES]


def _accepted(grey: np.ndarray, quad: np.ndarray, pattern: float) -> Plate | None:
    step, sharpness = border_measures(grey, quad)
    if step >= MIN_BRIGHTNESS_STEP and sharpness >= MIN_EDGE_SHARPNESS:
        return Plate(quad, pattern, step, sharpness)
    return None


def _sharpened(grey: np.ndarray, plate: Plate) -> Plate:
    """The plate outlined at full resolution, when that outline passes the checks too: a
    half-resolution candidate can score as well with its corners a few pixels off."""
    refined = [
        (pattern_score(grey, quad), quad)
        for quad in refined_quads(grey, plate.corners)
        if _same_place(quad, plate.corners)
    ]
    for pattern, quad in sorted(refined, key=_first):
        if pattern < MIN_PATTERN:
            break
        accepted = _accepted(grey, quad, pattern)
        if accepted is not None:
            return accepted
    return plate


def candidate_quads(grey: np.ndarray) -> list[np.ndarray]:
    small = cv2.resize(grey, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    equalised = cv2.createCLAHE(CLAHE_CLIP, CLAHE_TILES).apply(small)
    quads = []
    for window in THRESHOLD_WINDOWS:
        for offset in THRESHOLD_OFFSETS:
            binary = cv2.adaptiveThreshold(
                equalised,
                255,
                cv2.ADAPTIVE_THRESH_MEAN_C,
                cv2.THRESH_BINARY,
                window,
                -offset,
            )
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            for closing in CLOSINGS_PX:
                quads += [
                    quad / SCALE
                    for quad in _region_quads(_closed(binary, closing), HULL_AREA_PX)
                ]
    return quads


def refined_quads(grey: np.ndarray, quad: np.ndarray) -> list[np.ndarray]:
    """Outlines of the bright region around `quad`, thresholded within its own window."""
    x, y, width, height = cv2.boundingRect(quad.astype(np.float32))
    pad = int(REFINE_WINDOW_GROWTH * max(width, height)) + 4
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    window = grey[y0 : y + height + pad, x0 : x + width + pad]
    if window.size == 0:
        return []
    window = cv2.GaussianBlur(window, (5, 5), 0)
    otsu, _ = cv2.threshold(window, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    centre = quad.mean(axis=0) - (x0, y0)
    area = width * height
    quads = []
    for level in (otsu - 10, otsu, otsu + 10):
        binary = (window > level).astype(np.uint8) * 255
        for closing in (0, 5, 11):
            for local in _region_quads(
                _closed(binary, closing),
                (REFINED_AREA_RANGE[0] * area, REFINED_AREA_RANGE[1] * area),
                inside=centre,
            ):
                quads.append(local + (x0, y0))
    return quads


def straighten(
    image: np.ndarray, corners: np.ndarray, side_px: int = STRAIGHT_SIDE_PX
) -> np.ndarray:
    """The plate seen square, `side_px` wide, its first corner top-left."""
    square = np.array(
        [[0, 0], [side_px, 0], [side_px, side_px], [0, side_px]], dtype=np.float32
    )
    homography = cv2.getPerspectiveTransform(corners.astype(np.float32), square)
    return cv2.warpPerspective(image, homography, (side_px, side_px))


def grid_levels(plate: np.ndarray) -> np.ndarray:
    """Background grey level (a low percentile, below the printed glyphs) of each of the 3 × 3
    cells of a straightened grey plate, leaving out the cell borders."""
    side = plate.shape[0]
    margin, step = side // 12, side / 3
    return np.array(
        [
            [
                np.percentile(
                    plate[
                        int(row * step) + margin : int((row + 1) * step) - margin,
                        int(col * step) + margin : int((col + 1) * step) - margin,
                    ],
                    GRID_PERCENTILE,
                )
                for col in range(3)
            ]
            for row in range(3)
        ]
    )


def grid_pattern(levels: np.ndarray) -> float:
    """How cleanly a 3 × 3 grid of levels shows the mire: the four edge cells lighter than the
    centre and than both cells of the darker corner diagonal (M and E). The gap is measured
    against the plate's own contrast, so a blurred plate scores as well as a sharp one: 1 when
    every edge cell is as light as their mean and the three dark cells as dark as theirs."""
    edges = np.array([levels[0, 1], levels[1, 0], levels[1, 2], levels[2, 1]])
    diagonals = [(levels[0, 0], levels[2, 2]), (levels[0, 2], levels[2, 0])]
    dark_corners = min(diagonals, key=max)
    dark = np.array([levels[1, 1], *dark_corners])
    contrast = edges.mean() - dark.mean()
    if contrast < MIN_GRID_CONTRAST:
        return -1.0
    return float((edges.min() - dark.max()) / contrast)


def pattern_score(grey: np.ndarray, quad: np.ndarray) -> float:
    return grid_pattern(grid_levels(straighten(grey, quad)))


def border_measures(grey: np.ndarray, quad: np.ndarray) -> tuple[float, float]:
    """Brightness step from a ring around the plate to the plate, and gradient across its sides
    (median over points along them) over the median gradient of the window."""
    corners = quad.astype(np.float32)
    middle = corners.mean(axis=0)
    outer = (corners - middle) * RING_GROWTH + middle
    x, y, width, height = cv2.boundingRect(outer)
    x0, y0 = max(x, 0), max(y, 0)
    window = grey[
        y0 : min(y + height, grey.shape[0]), x0 : min(x + width, grey.shape[1])
    ]
    window = window.astype(np.float32)
    inside = np.zeros(window.shape, np.uint8)
    ring = np.zeros(window.shape, np.uint8)
    cv2.fillConvexPoly(inside, (corners - (x0, y0)).astype(np.int32), 1)
    cv2.fillConvexPoly(ring, (outer - (x0, y0)).astype(np.int32), 1)
    ring &= 1 - inside
    if inside.sum() < 20 or ring.sum() < 20:
        return 0.0, 0.0
    step = float(window[inside > 0].mean() - window[ring > 0].mean())

    gradient_x = cv2.Sobel(window, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(window, cv2.CV_32F, 0, 1, ksize=3)
    across = []
    for index in range(4):
        start = corners[index] - (x0, y0)
        side = corners[(index + 1) % 4] - corners[index]
        normal = np.array([-side[1], side[0]]) / (np.linalg.norm(side) + 1e-6)
        for fraction in np.linspace(0.15, 0.85, 12):
            px, py = (start + fraction * side).astype(int)
            if 0 <= px < window.shape[1] and 0 <= py < window.shape[0]:
                across.append(
                    abs(gradient_x[py, px] * normal[0] + gradient_y[py, px] * normal[1])
                )
    if not across:
        return step, 0.0
    typical = float(np.median(np.hypot(gradient_x, gradient_y))) + 1.0
    return step, float(np.median(across)) / typical


def order_corners(quad: np.ndarray) -> np.ndarray:
    """Clockwise in image coordinates (y down), starting nearest the image's top-left."""
    middle = quad.mean(axis=0)
    angles = np.arctan2(quad[:, 1] - middle[1], quad[:, 0] - middle[0])
    around = quad[np.argsort(angles)]
    return np.roll(around, -int(np.argmin(around.sum(axis=1))), axis=0)


def _region_quads(
    binary: np.ndarray,
    hull_area: tuple[float, float],
    inside: np.ndarray | None = None,
) -> list[np.ndarray]:
    quads = []
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        hull = cv2.convexHull(contour)
        area = cv2.contourArea(hull)
        if not hull_area[0] < area < hull_area[1]:
            continue
        if inside is not None and (
            cv2.pointPolygonTest(hull, (float(inside[0]), float(inside[1])), False) < 0
        ):
            continue
        quad = _quadrilateral(hull)
        if quad is None or cv2.contourArea(quad) / area < MIN_QUAD_SHARE:
            continue
        sides = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)
        if sides.min() / sides.max() < MIN_SIDE_RATIO:
            continue
        quads.append(order_corners(quad))
    return quads


def _quadrilateral(hull: np.ndarray) -> np.ndarray | None:
    """Four-corner approximation of a hull, from the tightest tolerance that gives one."""
    for tolerance in (0.02, 0.03, 0.04, 0.06, 0.08):
        approx = cv2.approxPolyDP(hull, tolerance * cv2.arcLength(hull, True), True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
        if len(approx) < 4:
            return None
    return None


def _closed(binary: np.ndarray, size: int) -> np.ndarray:
    if size == 0:
        return binary
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def _same_place(quad: np.ndarray, other: np.ndarray) -> bool:
    size = max(
        np.sqrt(cv2.contourArea(quad.astype(np.float32))),
        np.sqrt(cv2.contourArea(other.astype(np.float32))),
    )
    return bool(np.linalg.norm(quad.mean(axis=0) - other.mean(axis=0)) <= 0.5 * size)


def _first(item: tuple[float, np.ndarray]) -> float:
    return -item[0]
