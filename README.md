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
uv sync    # .venv and Python deps
```

## Usage

```sh
uv run dataset-automation select <folder>                 # images to keep at an overlap of 0.80, and a report
uv run dataset-automation select <folder> --overlap 0.70  # another overlap: the measurements are reused, 1 s
uv run dataset-automation colmap <folder>                 # the same with COLMAP, plus a reconstruction and a map
```

Options of both commands: `--timeline` adds the whole dive on one figure, with where the
overlap falls below 60 % and where the camera held still; `--quality` measures each image
(sharpness, brightness, contrast, texture) and says what makes the weak stretches weak.

`select` needs no COLMAP. It matches each image with the next five (about 3 min for 328
images, 13 min for 1,244), then writes to `outputs/survey/<folder name>/`: `kept_images.txt`
(one path per line, for the reconstruction software), `images.csv`, `curve.csv`, `curve.png`
and `report.md`, which says how many images can be removed and where the survey is weak.
The images of the weakest 5 % of the links between neighbours are always kept
(`--protect-weakest`). Nothing is ever deleted.

`colmap` needs [COLMAP](https://colmap.github.io/) installed. COLMAP extracts and matches
every image once (kept in `<output>/colmap/`, reused by the next run), the overlaps are read
from its database, only the kept images are reconstructed, then the removed ones are placed
into that reconstruction for the map. It writes the same files as `select` into
`outputs/survey/<parent>_<folder>_colmap/`, plus `model_kept/` (the reconstruction, with
`points.ply`), `model_all/`, and three maps: the trajectory over a mosaic of the seafloor with
kept and removed images, the dive in six slices, and the camera height. In the report as
`scripts/demo/open_report.sh <output>` shows it, every camera of the trajectory map is a
link: hovering names its image, clicking opens it. Sparse reconstruction only: the dense
surface needs CUDA.

The scripts below are the steps the commands are built from, and the research around them:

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

Mires (numbered plates laid on the seafloor): find them in each image and read their numbers,
optionally compared with the hand-made list ([`docs/targets.md`](docs/targets.md)).

```sh
uv run python scripts/targets/find_mires.py <folder> --site cap-de-nice \
    --spreadsheet "Underwater Dataset_Mires.xlsx" --sheet NI202409_CAP-EC_D04
```

## Example data

To try it on a public survey: Mermaid (SEANOE, 1,244 images, licence CC BY-NC-ND, never
committed). Its reference camera poses are only used to evaluate a selection, never by the
commands.

```sh
uv run python scripts/fetch_mermaid.py --images   # into data/mermaid/ (3.69 GB)
uv run dataset-automation select data/mermaid/images
```

## Checks (the same ones CI runs on every pull request)

```sh
uv run ruff check . && uv run ruff format --check .
uv run pyright
uv run pytest
```

## Layout

```
python/dataset_automation/
  cli/             the two commands, select and colmap
  survey/          the core, no I/O: overlap of a pair, camera displacement, the selection
                   rules and the diagnosis, near-duplicates
  sources/         where the overlaps come from: our own chain, COLMAP's database and our loop
                   closures on it, stored runs; the image measures
  colmap/          COLMAP's steps, and the files exchanged with it
  report/          the report: selection, timeline, image quality
  mapping/         seafloor plane, mosaic and maps from a COLMAP model
  features/        SIFT and Harris, matching, VLAD image vectors, features on disk
  camera/          camera model (Metashape convention), undistortion
  storage/         SQLite schema, run traceability, image registration
  targets/         mires: finding the plates, reading their numbers, the hand-made list
  research/        what the decisions rest on: loop closures, alignment on a reference, and
                   reference/ (Mermaid poses, footprints, the judge of a selection)
tests/<package>/   tests, mirroring the package layout
scripts/           runnable entry points; scripts/research/ for the evaluations and explorations
docs/              status, journal, and the original project sheets
archive/           code set aside, not installed, linted or tested (see archive/README.md)
data/, outputs/    local only, gitignored
```

The packages and what each command runs, as diagrams: [`docs/architecture.md`](docs/architecture.md).
