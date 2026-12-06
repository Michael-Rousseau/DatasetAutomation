"""The `dataset-automation` command.

dataset-automation select <images>   without COLMAP: images to keep and a report
dataset-automation colmap <images>   with COLMAP: the same, a reconstruction and a map
"""

import argparse
import logging
from collections.abc import Sequence

from dataset_automation.cli.colmap_command import run_colmap
from dataset_automation.cli.common import add_selection_arguments
from dataset_automation.cli.select_command import run_select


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
    add_selection_arguments(select, "")
    select.set_defaults(run=run_select)
    colmap = commands.add_parser(
        "colmap",
        help="the same selection from COLMAP's matching, then a reconstruction of the kept "
        "images and a map of the survey",
        description="Needs COLMAP. Match every image once with COLMAP, select the images as "
        "`select` does, reconstruct the kept ones, place the removed ones into that "
        "reconstruction and draw the survey. Nothing is deleted.",
    )
    add_selection_arguments(colmap, "_colmap")
    colmap.set_defaults(run=run_colmap)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
