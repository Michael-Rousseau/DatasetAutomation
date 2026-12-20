"""Maps of a survey: the trajectory over the mosaic, its time slices, and the camera height."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1 import make_axes_locatable

from dataset_automation.colmap.files import Pose
from dataset_automation.mapping.mosaic import Mosaic
from dataset_automation.mapping.seafloor import Seafloor

SLICES = 6
FIGURE_WIDTH = 12.0
REMOVED_GREY = "#9a9a9a"
FLAGGED_RED = "#d62728"
# Dark to bright: the highest cameras, where the reconstruction holds worst, stand out.
HEIGHT_COLOURS = "plasma"
# A few cameras far higher or lower than the others would squeeze the scale of the rest;
# beyond these percentiles the colour saturates, and the colour bar shows it.
HEIGHT_RANGE_PERCENTILES = (2, 98)
# Grey and darkened, the seafloor stays readable under the coloured cameras.
SEAFLOOR_SHADE = 0.55


@dataclass(frozen=True, eq=False)
class Trajectory:
    """Placed cameras in capture order. `positions` are their places in the whole folder,
    `on_map` their (N, 2) map coordinates, `heights` their height above the seafloor."""

    positions: np.ndarray
    on_map: np.ndarray
    heights: np.ndarray
    image_count: int

    def slices(self) -> np.ndarray:
        """Which sixth of the dive each placed image belongs to."""
        return np.minimum(
            self.positions * SLICES // max(self.image_count, 1), SLICES - 1
        )


def trajectory_figure(
    mosaic: Mosaic,
    trajectory: Trajectory,
    kept: Collection[int],
    flagged: Collection[int] = (),
    title: str = "",
) -> Figure:
    """Kept images coloured by time slice, removed ones in grey, `flagged` ones (positions
    in the folder) circled in red."""
    figure = Figure(figsize=_size(mosaic))
    axis = figure.add_subplot()
    _draw(
        axis,
        mosaic,
        trajectory,
        np.ones(len(trajectory.positions), bool),
        kept,
        flagged,
    )
    axis.set_title(
        title
        or f"{len(trajectory.positions)} of {trajectory.image_count} images placed; "
        "removed ones in grey"
    )
    figure.tight_layout()
    return figure


def slices_figure(
    mosaic: Mosaic, trajectory: Trajectory, kept: Collection[int]
) -> Figure:
    """One panel per sixth of the dive, as the time passes."""
    figure = Figure(figsize=(15, 9))
    slice_of = trajectory.slices()
    for index in range(SLICES):
        selected = slice_of == index
        axis = figure.add_subplot(2, (SLICES + 1) // 2, index + 1)
        _draw(axis, mosaic, trajectory, selected, kept, ())
        if selected.any():
            positions = trajectory.positions[selected]
            axis.set_title(f"images {positions.min()} to {positions.max()}")
    figure.tight_layout()
    return figure


def slice_panels(
    figure: Figure, trajectory: Trajectory
) -> list[tuple[Axes, np.ndarray]]:
    """The panels of a `slices_figure`, in order, each with the mask over the trajectory of
    the cameras it shows."""
    slice_of = trajectory.slices()
    return [(axis, slice_of == index) for index, axis in enumerate(figure.axes)]


def height_figure(mosaic: Mosaic, trajectory: Trajectory) -> Figure:
    """Where the camera flew high: few matches, hazy images, a fragile reconstruction."""
    figure = Figure(figsize=_size(mosaic))
    axis = figure.add_subplot()
    grey = cv2.cvtColor(mosaic.pixels, cv2.COLOR_BGR2GRAY) * SEAFLOOR_SHADE
    axis.imshow(
        grey, cmap="gray", vmin=0, vmax=255, extent=mosaic.extent, origin="lower"
    )
    low, high = (
        np.percentile(trajectory.heights, HEIGHT_RANGE_PERCENTILES)
        if len(trajectory.heights)
        else (None, None)
    )
    dots = axis.scatter(
        trajectory.on_map[:, 0],
        trajectory.on_map[:, 1],
        c=trajectory.heights,
        s=12,
        cmap=HEIGHT_COLOURS,
        vmin=low,
        vmax=high,
        edgecolors="white",
        linewidths=0.3,
        zorder=3,
    )
    # A colour bar as high as the map, beside it.
    bar_axis = make_axes_locatable(axis).append_axes("right", size="2.5%", pad=0.15)
    figure.colorbar(
        dots,
        cax=bar_axis,
        extend="both",
        label="camera height above the seafloor (reconstruction units)",
    )
    _frame(axis, mosaic)
    axis.set_title("Camera height: the higher, the fewer matches between neighbours")
    figure.tight_layout()
    return figure


def _draw(
    axis: Axes,
    mosaic: Mosaic,
    trajectory: Trajectory,
    selected: np.ndarray,
    kept: Collection[int],
    flagged: Collection[int],
) -> None:
    axis.imshow(_rgb(mosaic), extent=mosaic.extent, origin="lower")
    on_map, positions = trajectory.on_map[selected], trajectory.positions[selected]
    axis.plot(on_map[:, 0], on_map[:, 1], color="black", linewidth=0.5, alpha=0.6)
    is_kept = np.isin(positions, list(kept))
    axis.scatter(
        on_map[~is_kept, 0], on_map[~is_kept, 1], color=REMOVED_GREY, s=4, zorder=3
    )
    palette = colormaps["turbo"](np.linspace(0.05, 0.95, SLICES))
    axis.scatter(
        on_map[is_kept, 0],
        on_map[is_kept, 1],
        c=palette[trajectory.slices()[selected][is_kept]],
        s=7,
        edgecolors="white",
        linewidths=0.2,
        zorder=4,
    )
    is_flagged = np.isin(positions, list(flagged))
    axis.scatter(
        on_map[is_flagged, 0],
        on_map[is_flagged, 1],
        facecolors="none",
        edgecolors=FLAGGED_RED,
        s=60,
        linewidths=1.2,
        zorder=5,
    )
    label_every = 100 if trajectory.image_count >= 600 else 50
    for place, position in zip(on_map, positions, strict=True):
        if position % label_every == 0:
            axis.annotate(
                str(position),
                place,
                color="white",
                fontsize=7,
                fontweight="bold",
                zorder=6,
            )
    _frame(axis, mosaic)


def _frame(axis: Axes, mosaic: Mosaic) -> None:
    left, right, bottom, top = mosaic.extent
    axis.set_xlim(left, right)
    axis.set_ylim(bottom, top)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])


def _size(mosaic: Mosaic) -> tuple[float, float]:
    left, right, bottom, top = mosaic.extent
    # Room for the title and, on the height map, the colour bar.
    return FIGURE_WIDTH, min(
        FIGURE_WIDTH, FIGURE_WIDTH * (top - bottom) / (right - left)
    ) + 1.0


def _rgb(mosaic: Mosaic) -> np.ndarray:
    return cv2.cvtColor(mosaic.pixels, cv2.COLOR_BGR2RGB)


def trajectory_of(
    poses: Mapping[str, Pose], names_in_capture_order: Sequence[str], seafloor: Seafloor
) -> Trajectory:
    """The placed images of `poses`, in capture order, on the map of `seafloor`."""
    position = {name: index for index, name in enumerate(names_in_capture_order)}
    placed = sorted(
        (name for name in poses if name in position), key=position.__getitem__
    )
    centres = np.array([poses[name].centre for name in placed]).reshape(-1, 3)
    return Trajectory(
        positions=np.array([position[name] for name in placed], dtype=int),
        on_map=seafloor.on_map(centres),
        heights=seafloor.height(centres),
        image_count=len(names_in_capture_order),
    )
