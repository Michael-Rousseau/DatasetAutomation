"""The `dataset-automation` command.

    dataset-automation select <images> [--overlap 0.80] [--output <folder>]

`select` needs Python and OpenCV only: it matches each image with the next ones itself.
"""

import argparse
import logging
import time
from collections.abc import Sequence
from pathlib import Path

from dataset_automation.features.matching import RatioTestMatcher
from dataset_automation.features.sift import SiftExtractor
from dataset_automation.report.selection import (
    KEPT_IMAGES,
    REPORT,
    Measurement,
    survey_name,
    write_selection,
)
from dataset_automation.sources.own import measure_folder
from dataset_automation.storage.database import open_database
from dataset_automation.survey.diagnosis import (
    DEFAULT_OVERLAP,
    DEFAULT_PROTECTED_SHARE,
    Diagnosis,
    diagnose,
)

OUTPUT_ROOT = Path("outputs/survey")
DATABASE = "survey.sqlite"
DEFAULT_NEIGHBOURS = 5


def main(argv: Sequence[str] | None = None) -> None:
    arguments = parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    arguments.run(arguments)


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dataset-automation",
        description="Which images of an underwater survey can be removed, and where the "
        "survey is weak.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser(
        "select",
        help="diagnose a folder of images and choose the ones to keep, without COLMAP",
        description="Match each image with the next ones, then keep the images needed for "
        "consecutive kept images to overlap by --overlap. Nothing is deleted.",
    )
    select.add_argument(
        "image_root",
        type=Path,
        help="folder of JPEG or PNG images, at any depth; capture order is path order",
    )
    select.add_argument(
        "--overlap",
        type=float,
        default=DEFAULT_OVERLAP,
        help=f"overlap kept between consecutive kept images (default {DEFAULT_OVERLAP})",
    )
    select.add_argument(
        "--protect-weakest",
        type=float,
        default=DEFAULT_PROTECTED_SHARE,
        help="share of the links between neighbours, the ones with fewest matches, whose "
        f"images are always kept (default {DEFAULT_PROTECTED_SHARE}, 0 to turn off)",
    )
    select.add_argument(
        "--neighbours",
        type=int,
        default=DEFAULT_NEIGHBOURS,
        help=f"images each image is matched with (default {DEFAULT_NEIGHBOURS})",
    )
    select.add_argument(
        "--output",
        type=Path,
        help=f"folder for the results (default {OUTPUT_ROOT}/<parent>_<folder>); measurements "
        "kept there are reused by the next run",
    )
    select.set_defaults(run=run_select)
    return parser.parse_args(argv)


def run_select(arguments: argparse.Namespace) -> None:
    check_settings(arguments)
    output = arguments.output or OUTPUT_ROOT / survey_name(
        arguments.image_root
    ).replace("/", "_")
    output.mkdir(parents=True, exist_ok=True)
    database = output / DATABASE
    start = time.perf_counter()
    measured = measure_folder(
        open_database(database),
        arguments.image_root,
        SiftExtractor(),
        RatioTestMatcher(),
        arguments.neighbours,
    )
    sequence = measured.sequence
    diagnosis = diagnose(
        len(sequence.paths),
        sequence.earlier_in_later,
        measured.neighbour_inliers,
        arguments.overlap,
        arguments.protect_weakest,
    )
    measurement = Measurement(
        method=(
            f"SIFT features, each image matched with the next {arguments.neighbours}, "
            "one homography per pair (our own chain, no COLMAP)"
        ),
        run_id=measured.run_id,
        reused=measured.reused,
        seconds=time.perf_counter() - start,
        database=database,
    )
    write_selection(
        output,
        arguments.image_root,
        sequence.paths,
        measured.not_compared,
        diagnosis,
        measurement,
    )
    print_summary(diagnosis, measurement, output)


def check_settings(arguments: argparse.Namespace) -> None:
    """Refuse a bad setting before minutes of matching, not after."""
    if not arguments.image_root.is_dir():
        raise SystemExit(f"{arguments.image_root} is not a folder")
    if not 0 < arguments.overlap <= 1:
        raise SystemExit(f"--overlap must be in (0, 1], got {arguments.overlap}")
    if not 0 <= arguments.protect_weakest <= 1:
        raise SystemExit(
            f"--protect-weakest must be in [0, 1], got {arguments.protect_weakest}"
        )
    if arguments.neighbours < 1:
        raise SystemExit(f"--neighbours must be at least 1, got {arguments.neighbours}")


def print_summary(diagnosis: Diagnosis, measurement: Measurement, output: Path) -> None:
    reused = " (measurements reused)" if measurement.reused else ""
    print(
        f"{diagnosis.image_count} images compared in {measurement.seconds:.0f} s{reused}; "
        f"at an overlap of {diagnosis.threshold:.2f}, {len(diagnosis.kept)} kept and "
        f"{diagnosis.removed_count} removed ({diagnosis.removed_share:.1%})"
    )
    print(f"images to keep: {output / KEPT_IMAGES}")
    print(f"report: {output / REPORT}")


if __name__ == "__main__":
    main()
