"""COLMAP's command-line steps, run on the CPU, each timed and logged to a file.

COLMAP is an external program (https://colmap.github.io/install.html), not a Python
dependency. Every step writes into one workspace folder:

    database.db        features and verified matches of every image
    loop_pairs.txt     far pairs proposed by resemblance, for COLMAP to verify
    sparse_kept/<n>/   reconstruction of the kept images (one folder per piece)
    sparse_all/        the largest piece, with the removed images registered into it
    log_<step>.txt     what COLMAP printed
"""

import shutil
import subprocess
import time
from pathlib import Path

DATABASE = "database.db"
KEPT_MODELS = "sparse_kept"
ALL_MODEL = "sparse_all"
# Features on a copy at most this wide: the full 3840 px of Mermaid triple the time for the
# same camera positions within a centimetre (docs/overlap_journal.md, 2026-11-27).
MAX_IMAGE_SIZE = 1920
# Far pairs COLMAP adds on top of the neighbours, 1, 2, 4, 8 ... images apart: its default,
# which placed every camera of Mermaid within 0.2 m with no loop detection.
FAR_PAIR_DOUBLINGS = 10


class ColmapError(RuntimeError):
    pass


def colmap_program() -> str:
    program = shutil.which("colmap")
    if program is None:
        raise ColmapError(
            "COLMAP is not installed or not on the PATH: https://colmap.github.io/install.html"
        )
    return program


def extract_features(workspace: Path, image_root: Path) -> float:
    """SIFT features of every image of `image_root`, one OPENCV camera for all of them,
    calibrated by COLMAP itself. Returns the seconds it took."""
    return _run(
        workspace,
        "extract",
        "feature_extractor",
        "--database_path", str(workspace / DATABASE),
        "--image_path", str(image_root),
        "--ImageReader.single_camera", "1",
        "--ImageReader.camera_model", "OPENCV",
        "--FeatureExtraction.use_gpu", "0",
        "--FeatureExtraction.max_image_size", str(MAX_IMAGE_SIZE),
    )  # fmt: skip


def match_neighbours(workspace: Path, neighbour_count: int) -> float:
    """Each image with the next `neighbour_count`, every one of them: the overlaps the
    selection reads."""
    return _run(
        workspace,
        "match_neighbours",
        "sequential_matcher",
        "--database_path", str(workspace / DATABASE),
        "--FeatureMatching.use_gpu", "0",
        "--SequentialMatching.overlap", str(neighbour_count),
        "--SequentialMatching.quadratic_overlap", "0",
    )  # fmt: skip


def match_far_pairs(workspace: Path) -> float:
    """Pairs 1, 2, 4, 8 … images apart, which tie the survey lines together. Pairs already
    matched are not matched again."""
    return _run(
        workspace,
        "match_far",
        "sequential_matcher",
        "--database_path", str(workspace / DATABASE),
        "--FeatureMatching.use_gpu", "0",
        "--SequentialMatching.overlap", str(FAR_PAIR_DOUBLINGS),
        "--SequentialMatching.quadratic_overlap", "1",
    )  # fmt: skip


def match_listed_pairs(workspace: Path, pairs_file: Path) -> float:
    """Match and verify the pairs of `pairs_file`, two image names per line."""
    return _run(
        workspace,
        "match_loops",
        "matches_importer",
        "--database_path", str(workspace / DATABASE),
        "--match_list_path", str(pairs_file),
        "--match_type", "pairs",
        "--FeatureMatching.use_gpu", "0",
    )  # fmt: skip


def map_images(workspace: Path, image_root: Path, image_list: Path) -> float:
    """Reconstruct the images named in `image_list` only, with the global mapper: three times
    faster than the incremental one on Mermaid for the same positions."""
    output = workspace / KEPT_MODELS
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)
    return _run(
        workspace,
        "map",
        "global_mapper",
        "--database_path", str(workspace / DATABASE),
        "--image_path", str(image_root),
        "--output_path", str(output),
        "--GlobalMapper.image_list_path", str(image_list),
    )  # fmt: skip


def register_images(workspace: Path, model: Path) -> float:
    """Add to `model` every image of the database it does not hold yet, without
    reconstructing again: the removed images, placed for the map."""
    output = workspace / ALL_MODEL
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)
    return _run(
        workspace,
        "register",
        "image_registrator",
        "--database_path", str(workspace / DATABASE),
        "--input_path", str(model),
        "--output_path", str(output),
    )  # fmt: skip


def export_text(workspace: Path, model: Path, output: Path) -> float:
    """The model as text files (cameras, images, points3D) and as a PLY point cloud."""
    output.mkdir(parents=True, exist_ok=True)
    seconds = _run(
        workspace,
        f"export_{output.name}",
        "model_converter",
        "--input_path", str(model),
        "--output_path", str(output),
        "--output_type", "TXT",
    )  # fmt: skip
    return seconds + _run(
        workspace,
        f"export_{output.name}_ply",
        "model_converter",
        "--input_path", str(model),
        "--output_path", str(output / "points.ply"),
        "--output_type", "PLY",
    )  # fmt: skip


def _run(workspace: Path, step: str, command: str, *arguments: str) -> float:
    log = workspace / f"log_{step}.txt"
    start = time.perf_counter()
    with log.open("w") as output:
        finished = subprocess.run(
            [colmap_program(), command, *arguments],
            stdout=output,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if finished.returncode != 0:
        raise ColmapError(f"COLMAP {command} failed, see {log}")
    return time.perf_counter() - start
