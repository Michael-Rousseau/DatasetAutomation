"""`dataset-automation colmap`: the selection from COLMAP's matching, then the reconstruction of
the kept images and a map of the survey.

COLMAP matches every image once; our overlaps are read from its database in seconds; only the
kept images are reconstructed; the removed ones are then placed into that reconstruction, for
the map only.
"""

import argparse
import json
import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dataset_automation.cli.common import (
    check_settings,
    optional_sections,
    output_folder,
    print_summary,
)
from dataset_automation.colmap.files import (
    read_camera,
    read_point_errors,
    read_points,
    read_poses,
    write_match_list,
)
from dataset_automation.colmap.runner import (
    ALL_MODEL,
    DATABASE,
    FAR_PAIR_DOUBLINGS,
    KEPT_MODELS,
    MAX_IMAGE_SIZE,
    ColmapError,
    colmap_program,
    export_text,
    extract_features,
    map_images,
    match_far_pairs,
    match_listed_pairs,
    match_neighbours,
    register_images,
)
from dataset_automation.mapping.clickable import SurveyImages, clickable_figure
from dataset_automation.mapping.figures import (
    height_figure,
    slice_panels,
    slices_figure,
    trajectory_figure,
    trajectory_of,
)
from dataset_automation.mapping.mosaic import build_mosaic
from dataset_automation.mapping.seafloor import fit_seafloor
from dataset_automation.report.selection import Measurement, write_selection
from dataset_automation.sources.colmap_database import read_colmap_overlaps
from dataset_automation.sources.colmap_loops import (
    CANDIDATES_PER_IMAGE,
    MIN_GAP,
    count_verified,
    propose_loop_pairs,
)
from dataset_automation.storage.images import image_files
from dataset_automation.survey.diagnosis import Diagnosis, diagnose

WORKSPACE = "colmap"
MATCHING_RECORD = "matching.json"
LOOP_PAIRS = "loop_pairs.txt"
MATCHING_STEPS = (
    "feature extraction",
    "matching neighbours",
    "matching far pairs",
    "loop candidates",
    "verifying loop candidates",
)
KEPT_LIST = "kept_names.txt"
MODEL_KEPT = "model_kept"
MODEL_ALL = "model_all"
MAP = "map.png"
MAP_SLICES = "map_slices.png"
MAP_HEIGHT = "map_height.png"
MAP_DPI = 130

logger = logging.getLogger(__name__)


@dataclass
class StepTimes:
    """Seconds of each step, each logged as it starts and when it ends: the command runs
    for ten minutes or more, and COLMAP prints only to its log files. A step run twice adds
    up."""

    seconds: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        logger.info("%s…", name)
        start = time.perf_counter()
        yield
        elapsed = time.perf_counter() - start
        self.seconds[name] = self.seconds.get(name, 0.0) + elapsed
        logger.info("%s: %.0f s", name, elapsed)


@dataclass(frozen=True)
class Matching:
    """Seconds of each matching step, as first measured, and the loop closure candidates
    proposed and verified; `reused` when this run did not repeat them."""

    seconds: dict[str, float]
    loops_proposed: int
    loops_verified: int
    reused: bool


@dataclass(frozen=True)
class Reconstruction:
    """The largest piece reconstructed from the kept images, and the same piece with the
    removed images placed into it (`all_images`, None if COLMAP could not place them)."""

    kept_model: Path
    piece_sizes: list[int]
    point_count: int
    mean_error_px: float
    all_images: Path | None


def run_colmap(arguments: argparse.Namespace) -> None:
    check_settings(arguments)
    try:
        colmap_program()
    except ColmapError as error:
        raise SystemExit(str(error)) from error
    output = output_folder(arguments, "_colmap")
    workspace = output / WORKSPACE
    workspace.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    try:
        matching = match_once(workspace, arguments.image_root, arguments.neighbours)
        times = StepTimes(dict(matching.seconds))
        with times.step("overlaps and selection"):
            overlaps = read_colmap_overlaps(workspace / DATABASE)
            diagnosis = diagnose(
                len(overlaps.names),
                overlaps.earlier_in_later,
                overlaps.neighbour_inliers,
                arguments.overlap,
                arguments.protect_weakest,
            )
        kept_names = [overlaps.names[position] for position in diagnosis.kept]
        reconstruction = reconstruct(
            workspace, output, arguments.image_root, kept_names, times
        )
    except ColmapError as error:
        raise SystemExit(str(error)) from error
    with times.step("maps"):
        clickable_maps = draw_maps(
            output,
            arguments.image_root,
            overlaps.names,
            kept_names,
            diagnosis,
            reconstruction,
        )

    paths = [arguments.image_root / name for name in overlaps.names]
    measurement = Measurement(
        method=(
            f"COLMAP SIFT features (images at most {MAX_IMAGE_SIZE} px wide), each image "
            f"matched with the next {arguments.neighbours}, with images 1, 2, 4, 8 … "
            f"apart, and with its {CANDIDATES_PER_IMAGE} most resembling images more than "
            f"{MIN_GAP} apart (our VLAD loop closures); our homography overlap on the "
            "matches COLMAP verified"
        ),
        run_id=None,
        reused=matching.reused,
        seconds=time.perf_counter() - start,
        database=workspace / DATABASE,
    )
    write_selection(
        output,
        arguments.image_root,
        paths,
        not_in(arguments.image_root, overlaps.names),
        diagnosis,
        measurement,
        extra_sections=[
            *optional_sections(arguments, output, paths, diagnosis),
            reconstruction_section(diagnosis, reconstruction, kept_names, matching),
            map_section(clickable_maps),
            time_section(times.seconds, matching.reused),
        ],
        extra_files=[
            (
                f"`{MODEL_KEPT}/`: the reconstruction of the kept images, as COLMAP text "
                "files, and `points.ply` for MeshLab or CloudCompare."
            ),
            f"`{MODEL_ALL}/`: the same with the removed images placed into it, for the map.",
            f"`{MAP}`, `{MAP_SLICES}`, `{MAP_HEIGHT}`: maps of the survey.",
            f"`{WORKSPACE}/`: COLMAP's database and logs; delete it to match again.",
        ],
    )
    print_summary(diagnosis, measurement.seconds, matching.reused, output)


def match_once(workspace: Path, image_root: Path, neighbour_count: int) -> Matching:
    """Extract and match every image, unless the workspace holds a complete matching of the
    same folder with the same settings: another overlap must not cost minutes again."""
    settings = {
        "image_root": str(image_root.resolve()),
        "image_count": len(image_files(image_root)),
        "neighbour_count": neighbour_count,
        "max_image_size": MAX_IMAGE_SIZE,
        "far_pair_doublings": FAR_PAIR_DOUBLINGS,
        "loop_candidates_per_image": CANDIDATES_PER_IMAGE,
        "loop_min_gap": MIN_GAP,
    }
    record = workspace / MATCHING_RECORD
    database = workspace / DATABASE
    if record.exists() and database.exists():
        stored = json.loads(record.read_text())
        if stored["settings"] == settings:
            logger.info("matching reused from %s", workspace)
            return Matching(
                seconds=stored["seconds"],
                loops_proposed=stored["loops"]["proposed"],
                loops_verified=stored["loops"]["verified"],
                reused=True,
            )
    record.unlink(missing_ok=True)
    for suffix in ("", "-shm", "-wal"):
        Path(f"{database}{suffix}").unlink(missing_ok=True)
    times = StepTimes()
    with times.step("feature extraction"):
        extract_features(workspace, image_root)
    with times.step("matching neighbours"):
        match_neighbours(workspace, neighbour_count)
    with times.step("matching far pairs"):
        match_far_pairs(workspace)
    with times.step("loop candidates"):
        loops = propose_loop_pairs(database)
        with (workspace / LOOP_PAIRS).open("w") as file:
            write_match_list(file, loops.pairs)
    with times.step("verifying loop candidates"):
        match_listed_pairs(workspace, workspace / LOOP_PAIRS)
    verified = count_verified(database, loops.pairs)
    record.write_text(
        json.dumps(
            {
                "settings": settings,
                "seconds": times.seconds,
                "loops": {"proposed": len(loops.pairs), "verified": verified},
            },
            indent=2,
        )
    )
    return Matching(
        seconds=times.seconds,
        loops_proposed=len(loops.pairs),
        loops_verified=verified,
        reused=False,
    )


def reconstruct(
    workspace: Path,
    output: Path,
    image_root: Path,
    kept_names: Sequence[str],
    times: StepTimes,
) -> Reconstruction:
    """Reconstruct the kept images, export the largest piece, and place the removed images
    into it. Each step is timed in `times`."""
    image_list = workspace / KEPT_LIST
    image_list.write_text("".join(f"{name}\n" for name in kept_names))
    with times.step("reconstruction of the kept images"):
        map_images(workspace, image_root, image_list)
    pieces = sorted(
        path for path in (workspace / KEPT_MODELS).iterdir() if path.is_dir()
    )
    if not pieces:
        raise ColmapError(f"COLMAP reconstructed nothing, see {workspace}/log_map.txt")
    sizes = {}
    with times.step("exports"):
        for piece in pieces:
            export_text(workspace, piece, output / MODEL_KEPT / piece.name)
            sizes[piece] = len(
                read_poses(output / MODEL_KEPT / piece.name / "images.txt")
            )
    largest = max(pieces, key=sizes.__getitem__)
    kept_model = output / MODEL_KEPT / largest.name
    errors = read_point_errors(kept_model / "points3D.txt")
    all_images: Path | None = output / MODEL_ALL
    try:
        with times.step("placing the removed images"):
            register_images(workspace, largest)
        with times.step("exports"):
            export_text(workspace, workspace / ALL_MODEL, output / MODEL_ALL)
    except ColmapError:
        # The kept reconstruction stands without them; the map then shows the kept images.
        logger.warning(
            "COLMAP could not place the removed images: the map shows the kept ones"
        )
        all_images = None
    return Reconstruction(
        kept_model=kept_model,
        piece_sizes=sorted(sizes.values(), reverse=True),
        point_count=len(errors),
        mean_error_px=float(errors.mean()) if len(errors) else float("nan"),
        all_images=all_images,
    )


def draw_maps(
    output: Path,
    image_root: Path,
    names: Sequence[str],
    kept_names: Sequence[str],
    diagnosis: Diagnosis,
    reconstruction: Reconstruction,
) -> dict[str, list[str]]:
    """Mosaic of the kept images on the seafloor, with every placed image on it. Returns
    each map for the report, by file name, every camera a link to its image."""
    model = reconstruction.all_images or reconstruction.kept_model
    poses = read_poses(model / "images.txt")
    points, _ = read_points(model / "points3D.txt")
    seafloor = fit_seafloor(points, np.array([pose.centre for pose in poses.values()]))
    kept = set(kept_names)
    mosaic = build_mosaic(
        seafloor,
        read_camera(model / "cameras.txt"),
        {name: pose for name, pose in poses.items() if name in kept},
        image_root,
    )
    trajectory = trajectory_of(poses, names, seafloor)
    flagged = {
        image for first, last in diagnosis.breaks for image in range(first, last + 2)
    }
    figures = {
        MAP: trajectory_figure(mosaic, trajectory, diagnosis.kept, flagged),
        MAP_SLICES: slices_figure(mosaic, trajectory, diagnosis.kept),
        MAP_HEIGHT: height_figure(mosaic, trajectory),
    }
    for name, figure in figures.items():
        figure.savefig(output / name, dpi=MAP_DPI)
    every_camera = np.ones(len(trajectory.positions), bool)
    # A map is the first axes of its figure: the colour bar of the height map comes after.
    panels = {
        MAP: [(figures[MAP].axes[0], every_camera)],
        MAP_SLICES: slice_panels(figures[MAP_SLICES], trajectory),
        MAP_HEIGHT: [(figures[MAP_HEIGHT].axes[0], every_camera)],
    }
    images = SurveyImages(names, image_root, frozenset(diagnosis.kept))
    return {
        name: clickable_figure(name, figure, panels[name], trajectory, images, MAP_DPI)
        for name, figure in figures.items()
    }


def not_in(image_root: Path, names: Sequence[str]) -> list[Path]:
    """Image files of the folder COLMAP did not take in: unreadable, most likely."""
    known = set(names)
    return [
        path
        for path in image_files(image_root)
        if path.relative_to(image_root).as_posix() not in known
    ]


def reconstruction_section(
    diagnosis: Diagnosis,
    reconstruction: Reconstruction,
    kept_names: Sequence[str],
    matching: Matching,
) -> list[str]:
    placed = reconstruction.piece_sizes[0]
    pieces = (
        "in 1 piece"
        if len(reconstruction.piece_sizes) == 1
        else f"in {len(reconstruction.piece_sizes)} pieces "
        f"({', '.join(str(size) for size in reconstruction.piece_sizes)} images); "
        "the largest is used"
    )
    lines = [
        "## Reconstruction of the kept images",
        "",
        "| | |",
        "|---|---|",
        f"| Images kept | {len(kept_names):,} |",
        (
            f"| Links between passes (loop closures) | {matching.loops_verified:,} "
            f"verified of {matching.loops_proposed:,} far pairs proposed |"
        ),
        f"| Placed by COLMAP | {placed:,} ({placed / len(kept_names):.1%}), {pieces} |",
        f"| 3D points | {reconstruction.point_count:,} |",
        f"| Mean reprojection error | {reconstruction.mean_error_px:.2f} px |",
    ]
    if reconstruction.all_images is None:
        lines.append(
            "| Removed images placed afterwards | COLMAP could not place them |"
        )
    else:
        all_placed = len(read_poses(reconstruction.all_images / "images.txt"))
        lines.append(
            f"| Removed images placed afterwards, for the map | "
            f"{all_placed - placed:,} of {diagnosis.removed_count:,} |"
        )
    return [
        *lines,
        "",
        (
            "Sparse reconstruction: camera positions and a cloud of points. The dense surface "
            "needs COLMAP with CUDA, or another program, from the same kept images."
        ),
    ]


def map_section(clickable_maps: dict[str, list[str]]) -> list[str]:
    return [
        "## Map of the survey",
        "",
        (
            "In the HTML report, hovering a camera on these three maps shows its number and "
            "whether it was kept; clicking it opens its image."
        ),
        "",
        *clickable_maps[MAP],
        "",
        (
            "Kept images coloured by sixth of the dive, removed ones in grey; circled in red, "
            "neighbours that could not be related. The seafloor is drawn as a plane fitted to "
            "the 3D points: images do not join well near relief. No scale: the units are the "
            "reconstruction's."
        ),
        "",
        *clickable_maps[MAP_SLICES],
        "",
        "The dive in six slices, in the order it was flown.",
        "",
        *clickable_maps[MAP_HEIGHT],
        "",
        (
            "Camera height above the seafloor. Where the camera flew high, neighbours share "
            "few matches and the images are hazy: the reconstruction is most fragile there."
        ),
    ]


def time_section(seconds: dict[str, float], matching_reused: bool) -> list[str]:
    matching_steps = set(MATCHING_STEPS)
    lines = ["## Time", "", "| Step | Seconds |", "|---|---|"]
    for step, value in seconds.items():
        note = (
            " (earlier run, reused)"
            if matching_reused and step in matching_steps
            else ""
        )
        lines.append(f"| {step}{note} | {value:.0f} |")
    return lines
