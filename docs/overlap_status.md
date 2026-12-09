# Overlap engine — where it stands

Person A's part of the project, as of 2026-11-19. Short on purpose: the measurements, their
method and the dead ends are in [`overlap_journal.md`](overlap_journal.md).

## What it does

From a folder of images, with no pose and no position:

1. measures how much each image overlaps the ones that follow it, and answers "unknown" rather
   than a number it cannot support;
2. selects the images to keep, for a chosen overlap between kept neighbours or for a chosen
   number of kept images that must still see each image, and draws the curve of images
   removed against that setting;
3. with a camera calibration, measures how far the camera moved between two images, as an
   angle;
4. proposes, for each image, the far-apart images that look like it: candidates for loop
   closures (links between survey lines and between passes).

Nothing is ever deleted: the output is a list of images to keep. Every run records its
parameters and the version of the code.

## How to run it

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
kept and removed images, the dive in six slices, and the camera height. Sparse
reconstruction only: the dense surface needs CUDA.

The scripts below are the steps the commands are built from, and the research around them:

```sh
uv run python scripts/overlap/run_sequential.py <folder> --register   # overlaps, ~10 min for 1,244 images
uv run python scripts/overlap/select_images.py --overlap 0.80         # images to keep + curve, 1 s
uv run python scripts/overlap/select_images.py --min-views 5          # the other rule, reads the loop closures
uv run python scripts/overlap/find_duplicates.py --threshold 0.95     # near-copies, 1 s
uv run python scripts/overlap/find_loops.py <folder>                  # loop closures, ~25 min for 1,244 images
```

The first and the last commands are the long ones. The two in between read the result of the
first from `outputs/shared.sqlite`, so another threshold costs nothing. `find_loops.py` writes
its links to the same `pairs` table under a run of its own, and keeps the features of each
image on disk, so a second run does not extract them again. `select_images.py` writes
`kept_images.txt`, `images.csv`, `curve.csv`, `curve.png` and `summary.txt`.

On Mermaid only, where a calibration and reference poses exist:

```sh
uv run python scripts/overlap/run_sequential.py data/mermaid/images --mermaid-calibration
uv run python scripts/overlap/select_images.py --overlap 0.80 --mermaid-poses data/mermaid/107177.xml
```

The first adds the camera displacement of each pair; the second judges the selection against
the poses.

## What is measured

On Mermaid (1,244 images of a diver's survey grid), against the reference poses.

| Question | Result |
|---|---|
| Overlap between neighbours | known for 100 %, off by 0.025 in median |
| Overlap 5 images apart | known for 87 %, off by 0.054 |
| Images removed at 0.80 of overlap | 385 of 1,244 (31 %) |
| … at 0.70, 0.60, 0.50 | 55 %, 68 %, 75 % |
| What that selection costs | reconstructible area intact inside, 28 % of a 1 m rim lost; depth noise ×1.22 |
| Camera displacement between neighbours | known for all pairs, off by 0.13° in median for 3.6° |
| Far images proposed by resemblance (10 per image) | nearly half are true revisits; 85 % of the images get one |
| Proposed pairs confirmed by matching | 95 % of the images linked to another line or pass; no false link among 982 candidates that do not overlap |
| Reconstruction with COLMAP from our pairs, all 1,244 images | all placed but one, 1.7 cm from the reference positions in median, 20 min |
| … with half the images (606 to 622) | 1.8 to 1.9 cm in median, 7 to 8 min |
| `dataset-automation colmap` on Mermaid | 362 of 1,244 images removed at 0.80; kept ones placed 2.1 cm from the reference in median; 27 min end to end |
| Reconstruction of an out-and-back survey with COLMAP's sequential matching only | folded: passes 1.7 units apart from where they belong; with our loop closures 0.19 |
| … in the stretch where the camera flies highest | worst camera at 0.25 m with all images, 0.34 m with `--min-inliers 300`, 0.8 to 1.4 m without |
| Overlap of a confirmed far pair | off by 0.056 in median, by more than 0.2 for 2 % |
| Fewest images that still place the cameras | about a quarter on Mermaid (311 of 1,244), about half on the second dataset (164 of 328); one image in k does as well as the selector at equal size |

On a second dataset without poses or calibration (`data_test_roman/data/set_003`, 328 images)
the first two commands run unchanged: 98 % of the neighbours are estimated, the only unknown
ones being where a diver passes in front of the camera.

## What was learned

- **The relief breaks the flat-scene model.** A homography is reliable between neighbours, not
  below about 40 % of overlap. The camera displacement does not assume a flat scene and is
  unknown three times less often (83 pairs against 279).
- **Between neighbours, no rule beats another on precision.** Depth precision follows the
  number of images kept, whatever the rule. Measured on the poses, the overlap rule keeps the
  images chained where one image in k or a random subset does not; reconstructed by COLMAP,
  one image in k places the cameras as well as the selector down to the breaking point.
- **The fewest images that reconstruct depend on the survey**: a quarter of Mermaid, half of
  the second dataset. Placing cameras needs far less than 80 % of overlap; the 80 % is for the
  dense surface, not measured.
- **A revisit is almost never the same view again.** Between survey lines, 91 % of the revisits
  are seen 10° apart or more. They are the wide baselines a reconstruction needs, not
  duplicates to remove.
- **Loop closures do not let more images go.** A rule asking that every image stays seen by k
  kept images keeps 15 to 20 points more of the rim than the overlap rule for the same number
  of images, with or without the loops; depth noise still follows the number of images.
- **Loop closures are feasible from the images alone**: about a minute to propose, 20 min to confirm, for
  1,244 images instead of a day for all pairs.
- **Identical target plates trap the matching.** Two filters handle it; the second was added
  after a false link got through.

## Known limits

- **One dataset with ground truth.** Every threshold was set on Mermaid.
- **The reference is approximate**: a flat seafloor under at least 2.7 m of relief.
- **No calibration file format**: the displacement works on Mermaid only, through an option
  named after it.
- **The judge of 3D quality is a model.** Sparse reconstructions with COLMAP place the cameras
  of the reduced sets 2 cm from the reference, but the dense surface, where depth precision
  shows, cannot be computed without an NVIDIA card.
- **The comparison of the selection by support with the other rules was done by hand**; the
  loop closures are judged by `scripts/research/evaluate_loops.py`.
- **Sequential numbers predate the last fix** of the inlier spread filter (2026-11-19) and were
  not measured again; the loop closure numbers were, on 2026-11-27.
- Features are extracted again at every sequential run, and an interrupted run cannot resume.

## Next

The product is two commands: `select`, ours from end to end, and `colmap`, which takes the camera
positions from COLMAP and adds the reconstruction and the map. COLMAP is also the tool that
checks a selection.

1. A small UI over the two commands.
2. Optional: our own 2D adjustment for a map without COLMAP (a first try failed, see the journal).

## Where the code is

| Package | Content |
|---|---|
| `survey/` | the core, no I/O: overlap of a pair, camera displacement, the two selection rules, near-duplicates |
| `sources/` | our own chain (sequential matching into the `pairs` table) and reading stored runs back |
| `colmap/` | files exchanged with COLMAP |
| `features/` | SIFT, matching, VLAD image vectors, features on disk |
| `research/` | loop closures, alignment on a reference, and `reference/`: Mermaid poses, footprints, revisits, the judge of a selection |
| `scripts/overlap/` | the commands above |
| `scripts/reconstruction/` | sparse reconstruction with COLMAP from our pairs |
| `scripts/research/` | the evaluations behind the numbers, and the explorations |
