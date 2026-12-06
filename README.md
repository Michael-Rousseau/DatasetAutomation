# DatasetAutomation

From a folder of underwater images, with no pose and no position: how much the images overlap,
which ones can be removed, and which far-apart images see the same place (loop closures
between survey lines and passes). The aim is the smallest set of images that keeps the same 3D
reconstruction quality.

Where the work stands, with the measured results: [`docs/overlap_status.md`](docs/overlap_status.md).
Decisions and measurements in order: [`docs/overlap_journal.md`](docs/overlap_journal.md).

The project started wider, with three people ([`docs/00_project.md`](docs/00_project.md),
[`CONTRIBUTING.md`](CONTRIBUTING.md)); it is now one person's work on the scope above. Code
outside that scope is in [`archive/`](archive/README.md).

## Requirements

- [uv](https://docs.astral.sh/uv/)
- [COLMAP](https://colmap.github.io/), only for the reconstruction scripts

## Setup

```sh
uv sync                                    # .venv and Python deps
uv run python scripts/fetch_mermaid.py     # Mermaid poses and reports into data/mermaid/ (~5 MB)
uv run python scripts/fetch_mermaid.py --images   # + the images (3.69 GB)
```

## Usage

```sh
uv run python scripts/overlap/run_sequential.py <folder> --register   # overlap between neighbours, ~10 min for 1,244 images
uv run python scripts/overlap/find_loops.py <folder>                  # loop closures, ~20 min for 1,244 images
uv run python scripts/overlap/select_images.py --overlap 0.80         # images to keep + curve, 1 s
uv run python scripts/overlap/select_images.py --min-views 5          # the other rule, reads the loop closures
uv run python scripts/overlap/find_duplicates.py --threshold 0.95     # near-copies, 1 s
```

The first two commands match images and are the long ones; the others read their results from
`outputs/shared.sqlite`. Nothing is ever deleted: a selection is a list of images to keep.
Each script documents its options and outputs at the top of its file.

## Checks (the same ones CI runs on every pull request)

```sh
uv run ruff check . && uv run ruff format --check .
uv run pyright
uv run pytest
```

## Layout

```
python/dataset_automation/
  survey/          the core, no I/O: overlap of a pair, camera displacement, the two selection
                   rules, near-duplicates
  sources/         where the overlaps come from: our own chain (sequential matching), stored runs
  colmap/          files exchanged with COLMAP
  features/        SIFT and Harris, matching, VLAD image vectors, features on disk
  camera/          camera model (Metashape convention), undistortion
  storage/         SQLite schema, run traceability, image registration
  research/        what the decisions rest on: loop closures, alignment on a reference, and
                   reference/ (Mermaid poses, footprints, the judge of a selection)
tests/<package>/   tests, mirroring the package layout
scripts/           runnable entry points; scripts/research/ for the evaluations and explorations
docs/              status, journal, and the original project sheets
archive/           code set aside, not installed, linted or tested (see archive/README.md)
data/, outputs/    local only, gitignored
```
