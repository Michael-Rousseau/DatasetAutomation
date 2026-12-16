"""Find the mires in a folder of images and read their numbers.

    uv run python scripts/targets/find_mires.py data_test_roman/data/set_003 --site cap-de-nice \\
        --spreadsheet "Underwater Dataset_Mires.xlsx" --sheet NI202409_CAP-EC_D04

About 4 s per image and per worker (328 images: about 3 min 40 s on 7 workers). Writes to
outputs/targets/<folder name>/:

    mires.csv    one row per plate: image, ID read (empty when unreadable), similarity, margin,
                 centre and size in pixels, the four corners, the three detection measures
    images.csv   one row per image: the IDs read, sorted, to sort the images by mire
    plates.png   every plate found, straightened, with the number read
    report.md    plates found and numbers read, the gallery, and with --spreadsheet the
                 comparison with the hand-made list (scripts/demo/open_report.sh shows it)

`--site` sets the numbers that can be read (see targets/numbers.py), `--numbers` lists them.
"""

import argparse
import csv
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from dataset_automation.storage.images import image_files
from dataset_automation.targets.evaluation import compare, describe
from dataset_automation.targets.numbers import SITE_NUMBERS, NumberReader
from dataset_automation.targets.plates import find_plates, straighten
from dataset_automation.targets.spreadsheet import read_mire_sheet

OUTPUT_ROOT = Path("outputs/targets")
GALLERY_TILE_PX = 96
GALLERY_COLUMNS = 16


@dataclass(frozen=True)
class FoundMire:
    image: str
    mire: str | None
    similarity: float
    margin: float
    corners: np.ndarray
    pattern: float
    brightness_step: float
    edge_sharpness: float
    straight: np.ndarray


def main() -> None:
    arguments = parse_arguments()
    numbers = arguments.numbers or SITE_NUMBERS[arguments.site]
    files = image_files(arguments.folder)
    output = arguments.output or OUTPUT_ROOT / arguments.folder.name
    output.mkdir(parents=True, exist_ok=True)
    print(
        f"{len(files)} images, numbers {', '.join(numbers)}, {arguments.workers} workers"
    )

    found: dict[str, list[FoundMire]] = {}
    with ProcessPoolExecutor(arguments.workers, initializer=_quiet_opencv) as pool:
        jobs = pool.map(_find_in_file, files, [tuple(numbers)] * len(files))
        for done, (path, mires) in enumerate(zip(files, jobs, strict=True), start=1):
            found[path.name] = mires
            if done % 25 == 0 or done == len(files):
                plates = sum(len(m) for m in found.values())
                print(f"  {done} / {len(files)} images, {plates} plates")

    write_mires(output / "mires.csv", found)
    write_images(output / "images.csv", found)
    write_gallery(output / "plates.png", found)
    print(f"written to {output}")

    lines = [f"# Mires of {arguments.folder.name}", "", *summary(found)]
    if arguments.spreadsheet:
        listed = read_mire_sheet(arguments.spreadsheet, arguments.sheet)
        reads = {image: [m.mire for m in mires] for image, mires in found.items()}
        missing = sum(image not in listed for image in reads)
        lines += [
            "",
            "## Against the hand-made list",
            "",
            (
                f"Sheet `{arguments.sheet}` of `{arguments.spreadsheet.name}`; "
                f"{len(reads) - missing} images compared, {missing} not in the sheet."
            ),
            "",
            *describe(compare(reads, listed)),
        ]
    print("\n".join(lines))
    lines += [
        "",
        "## Plates found",
        "",
        "Each plate straightened, with the number read (? when unreadable), image by image.",
        "",
        "![Every plate found, straightened, with the number read](plates.png)",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")


def summary(found: dict[str, list[FoundMire]]) -> list[str]:
    plates = [mire for mires in found.values() for mire in mires]
    with_plates = sum(bool(mires) for mires in found.values())
    per_id = Counter(mire.mire for mire in plates if mire.mire)
    read = ", ".join(
        f"{mire} ×{count}"
        for mire, count in sorted(per_id.items(), key=lambda item: int(item[0][1:]))
    )
    unread = sum(mire.mire is None for mire in plates)
    return [
        f"- {len(found)} images, {len(plates)} plates found in {with_plates} of them",
        f"- Numbers read: {read or 'none'}; {unread} plates unreadable",
    ]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--site", choices=sorted(SITE_NUMBERS), default="cap-de-nice")
    parser.add_argument("--numbers", nargs="+", help="numbers that can be read")
    parser.add_argument(
        "--spreadsheet", type=Path, help="hand-made list to compare with"
    )
    parser.add_argument("--sheet", help="sheet of the dive in --spreadsheet")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1)
    )
    arguments = parser.parse_args()
    if arguments.spreadsheet and not arguments.sheet:
        parser.error("--spreadsheet needs --sheet")
    return arguments


def _quiet_opencv() -> None:
    # One image per process: OpenCV's own threads would only compete.
    cv2.setNumThreads(1)


_readers: dict[tuple[str, ...], NumberReader] = {}


def _find_in_file(path: Path, numbers: tuple[str, ...]) -> list[FoundMire]:
    reader = _readers.get(numbers)
    if reader is None:
        reader = _readers[numbers] = NumberReader(numbers)
    image = cv2.imread(str(path))
    if image is None:
        print(f"  unreadable image, skipped: {path}")
        return []
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mires = []
    for plate in find_plates(image):
        straight = straighten(grey, plate.corners)
        read = reader.read(straight)
        mires.append(
            FoundMire(
                image=path.name,
                mire=None if read.number is None else f"M{read.number}",
                similarity=read.similarity,
                margin=read.margin,
                corners=plate.corners,
                pattern=plate.pattern,
                brightness_step=plate.brightness_step,
                edge_sharpness=plate.edge_sharpness,
                straight=straight,
            )
        )
    return mires


def write_mires(path: Path, found: dict[str, list[FoundMire]]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "image",
                "mire",
                "similarity",
                "margin",
                "x",
                "y",
                "size_px",
                "corners",
                "pattern",
                "brightness_step",
                "edge_sharpness",
            ]
        )
        for image in sorted(found):
            for mire in found[image]:
                centre = mire.corners.mean(axis=0)
                size = np.sqrt(cv2.contourArea(mire.corners.astype(np.float32)))
                writer.writerow(
                    [
                        image,
                        mire.mire or "",
                        f"{mire.similarity:.3f}",
                        f"{mire.margin:.3f}",
                        f"{centre[0]:.0f}",
                        f"{centre[1]:.0f}",
                        f"{size:.0f}",
                        " ".join(f"{v:.1f}" for v in mire.corners.ravel()),
                        f"{mire.pattern:.3f}",
                        f"{mire.brightness_step:.1f}",
                        f"{mire.edge_sharpness:.2f}",
                    ]
                )


def write_images(path: Path, found: dict[str, list[FoundMire]]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "plates", "mires"])
        for image in sorted(found):
            ids = sorted(
                {m.mire for m in found[image] if m.mire}, key=lambda m: int(m[1:])
            )
            writer.writerow([image, len(found[image]), " ".join(ids)])


def write_gallery(path: Path, found: dict[str, list[FoundMire]]) -> None:
    tiles = [_tile(mire) for image in sorted(found) for mire in found[image]]
    if not tiles:
        return
    blank = np.zeros_like(tiles[0])
    tiles += [blank] * (-len(tiles) % GALLERY_COLUMNS)
    rows = [
        np.hstack(tiles[start : start + GALLERY_COLUMNS])
        for start in range(0, len(tiles), GALLERY_COLUMNS)
    ]
    cv2.imwrite(str(path), np.vstack(rows))


def _tile(mire: FoundMire) -> np.ndarray:
    tile = cv2.cvtColor(
        cv2.resize(mire.straight, (GALLERY_TILE_PX, GALLERY_TILE_PX)),
        cv2.COLOR_GRAY2BGR,
    )
    label = mire.mire or "?"
    cv2.rectangle(tile, (0, 0), (GALLERY_TILE_PX - 1, 14), (0, 0, 0), -1)
    cv2.putText(tile, label, (2, 11), cv2.FONT_HERSHEY_PLAIN, 0.9, (0, 255, 255), 1)
    return tile


if __name__ == "__main__":
    main()
