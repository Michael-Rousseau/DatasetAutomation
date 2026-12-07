"""`dataset-automation select`: a survey diagnosed with our own chain, without COLMAP."""

import argparse
import time

from dataset_automation.cli.common import (
    check_settings,
    image_qualities,
    optional_sections,
    output_folder,
    print_summary,
    sharpness_preference,
)
from dataset_automation.features.matching import RatioTestMatcher
from dataset_automation.features.sift import SiftExtractor
from dataset_automation.report.selection import Measurement, write_selection
from dataset_automation.sources.own import measure_folder
from dataset_automation.storage.database import open_database
from dataset_automation.survey.diagnosis import diagnose

DATABASE = "survey.sqlite"


def run_select(arguments: argparse.Namespace) -> None:
    check_settings(arguments)
    output = output_folder(arguments, "")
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
    qualities = image_qualities(arguments, output, sequence.paths)
    diagnosis = diagnose(
        len(sequence.paths),
        sequence.earlier_in_later,
        measured.neighbour_inliers,
        arguments.overlap,
        arguments.protect_weakest,
        preference=sharpness_preference(arguments, qualities),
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
        extra_sections=[
            *optional_sections(
                arguments,
                output,
                sequence.paths,
                diagnosis,
                qualities,
                sequence.earlier_in_later,
            ),
            [
                (
                    "No map of the survey here: it needs the positions of the cameras, which "
                    "`dataset-automation colmap` reconstructs."
                )
            ],
        ],
    )
    print_summary(diagnosis, measurement.seconds, measurement.reused, output)
