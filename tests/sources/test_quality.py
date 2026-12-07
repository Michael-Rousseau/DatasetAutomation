import csv
from pathlib import Path

import cv2

from dataset_automation.sources.quality import measure_images
from tests.features.textures import textured_image


def images(folder: Path, count: int) -> list[Path]:
    folder.mkdir()
    paths = []
    for position in range(count):
        path = folder / f"{position}.png"
        cv2.imwrite(str(path), textured_image(240, 320, seed=position))
        paths.append(path)
    return paths


def test_measures_every_readable_image(tmp_path: Path) -> None:
    paths = images(tmp_path / "dive", 3)
    (tmp_path / "dive" / "broken.png").write_bytes(b"not an image")

    qualities = measure_images(
        [*paths, tmp_path / "dive" / "broken.png"], tmp_path / "q.csv"
    )

    assert sorted(qualities) == [0, 1, 2]
    assert all(quality.sharpness > 0 for quality in qualities.values())


def test_an_unchanged_image_is_read_from_the_cache(tmp_path: Path) -> None:
    paths = images(tmp_path / "dive", 2)
    cache = tmp_path / "q.csv"
    measure_images(paths, cache)
    with cache.open(newline="") as file:
        rows = list(csv.DictReader(file))
    rows[0]["sharpness"] = "12345"
    with cache.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    qualities = measure_images(paths, cache)

    assert qualities[0].sharpness == 12345
