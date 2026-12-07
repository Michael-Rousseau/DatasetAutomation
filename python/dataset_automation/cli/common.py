"""What both commands share: their settings and where they write."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from dataset_automation.report.quality import (
    QUALITY,
    QUALITY_CSV,
    QUALITY_DPI,
    preference_section,
    quality_figure,
    quality_sections,
)
from dataset_automation.report.selection import KEPT_IMAGES, REPORT, survey_name
from dataset_automation.report.timeline import (
    TIMELINE,
    TIMELINE_DPI,
    timeline_figure,
    timeline_sections,
)
from dataset_automation.sources.quality import measure_images
from dataset_automation.survey.diagnosis import (
    DEFAULT_OVERLAP,
    DEFAULT_PROTECTED_SHARE,
    Diagnosis,
)
from dataset_automation.survey.image_quality import ImageQuality
from dataset_automation.survey.overlap_selection import extract_subset

OUTPUT_ROOT = Path("outputs/survey")
DEFAULT_NEIGHBOURS = 5


def add_selection_arguments(
    parser: argparse.ArgumentParser, output_suffix: str
) -> None:
    parser.add_argument(
        "image_root",
        type=Path,
        help="folder of JPEG or PNG images, at any depth; capture order is path order",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=DEFAULT_OVERLAP,
        help=f"overlap kept between consecutive kept images (default {DEFAULT_OVERLAP})",
    )
    parser.add_argument(
        "--protect-weakest",
        type=float,
        default=DEFAULT_PROTECTED_SHARE,
        help="share of the links between neighbours, the ones with fewest matches, whose "
        f"images are always kept (default {DEFAULT_PROTECTED_SHARE}, 0 to turn off)",
    )
    parser.add_argument(
        "--neighbours",
        type=int,
        default=DEFAULT_NEIGHBOURS,
        help=f"images each image is matched with (default {DEFAULT_NEIGHBOURS})",
    )
    parser.add_argument(
        "--timeline",
        action="store_true",
        help="add to the report the whole dive on one figure, and where the survey overlaps "
        "less than 60 %% or the camera held still",
    )
    parser.add_argument(
        "--quality",
        action="store_true",
        help="measure each image (sharpness, brightness, contrast, texture) and say what "
        "makes the weak stretches weak; reads every image once more, kept for the next run",
    )
    parser.add_argument(
        "--prefer-sharp",
        action="store_true",
        help="land each jump of the selection on the sharpest image it can reach instead of "
        "the furthest: sharper images, a few more of them; measures the images as --quality",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=f"folder for the results (default {OUTPUT_ROOT}/<parent>_<folder>"
        f"{output_suffix}); measurements kept there are reused by the next run",
    )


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


def output_folder(arguments: argparse.Namespace, suffix: str) -> Path:
    if arguments.output is not None:
        return arguments.output
    return OUTPUT_ROOT / (survey_name(arguments.image_root).replace("/", "_") + suffix)


def print_summary(
    diagnosis: Diagnosis, seconds: float, reused: bool, output: Path
) -> None:
    note = " (measurements reused)" if reused else ""
    print(
        f"{diagnosis.image_count} images compared in {seconds:.0f} s{note}; "
        f"at an overlap of {diagnosis.threshold:.2f}, {len(diagnosis.kept)} kept and "
        f"{diagnosis.removed_count} removed ({diagnosis.removed_share:.1%})"
    )
    print(f"images to keep: {output / KEPT_IMAGES}")
    print(f"report: {output / REPORT}")


def image_qualities(
    arguments: argparse.Namespace, output: Path, paths: Sequence[Path]
) -> dict[int, ImageQuality] | None:
    """The quality of every image when an option needs it, None otherwise."""
    if not (arguments.quality or arguments.prefer_sharp):
        return None
    return measure_images(paths, output / QUALITY_CSV)


def sharpness_preference(
    arguments: argparse.Namespace, qualities: dict[int, ImageQuality] | None
) -> dict[int, float] | None:
    if not arguments.prefer_sharp or not qualities:
        return None
    return {position: quality.sharpness for position, quality in qualities.items()}


def optional_sections(
    arguments: argparse.Namespace,
    output: Path,
    paths: Sequence[Path],
    diagnosis: Diagnosis,
    qualities: dict[int, ImageQuality] | None,
    earlier_in_later: dict[tuple[int, int], float],
) -> list[list[str]]:
    """Report sections the options ask for, their figures written into `output`."""
    sections: list[list[str]] = []
    if arguments.timeline:
        timeline_figure(diagnosis).savefig(output / TIMELINE, dpi=TIMELINE_DPI)
        sections += timeline_sections(paths, diagnosis)
    if arguments.quality and qualities:
        quality_figure(len(paths), qualities, diagnosis).savefig(
            output / QUALITY, dpi=QUALITY_DPI
        )
        sections += quality_sections(paths, qualities, diagnosis)
    if arguments.prefer_sharp and qualities:
        default_kept = extract_subset(
            diagnosis.image_count,
            earlier_in_later,
            diagnosis.threshold,
            diagnosis.protected,
        )
        sections.append(preference_section(default_kept, diagnosis.kept, qualities))
    return sections
