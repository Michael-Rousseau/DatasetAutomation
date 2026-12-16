# Demo run-sheet

The commands of the defence, in order, from the repository root. Times measured on this
laptop, plugged in; never run two of the long ones at the same time (the laptop heats and both
slow down).

## Before the defence

Check the tools:

```sh
uv sync
colmap -h | head -n 1          # COLMAP 4.2.1
pandoc --version | head -n 1   # to show the reports in a browser
```

The `colmap` runs, launched in advance. Their earlier matching is reused (same folders, same
settings), so only the reconstruction, the maps and the report are done again; delete
`<output>/colmap/` to match again (27 and 11 min).

```sh
caffeinate -i uv run dataset-automation colmap data/mermaid/images --timeline --quality            # about 8 min
caffeinate -i uv run dataset-automation colmap data_test_roman/data/set_003 --timeline --quality   # about 4 min
scripts/demo/open_report.sh outputs/survey/mermaid_images_colmap   # check them once
scripts/demo/open_report.sh outputs/survey/data_set_003_colmap
```

The mires of the second dataset, also in advance (about 3 min 40 s; not during another run):

```sh
caffeinate -i uv run python scripts/targets/find_mires.py data_test_roman/data/set_003 --site cap-de-nice \
    --spreadsheet "Underwater Dataset_Mires.xlsx" --sheet NI202409_CAP-EC_D04
scripts/demo/open_report.sh outputs/targets/set_003   # check it once
```

Rehearse the live part below once, timed, and open every report once.

## At the start of the talk

A terminal at the repository root, large font. The second dataset runs live: 328 images, about
3 min, so it is done long before the demo. A new output folder each time, so nothing is reused
and the run is real; it prints `100 images read` as it goes, then a summary.

```sh
IMAGES=data_test_roman/data/set_003
LIVE=outputs/demo/roman_$(date +%H%M)
caffeinate -i uv run dataset-automation select $IMAGES --timeline --quality --output $LIVE
```

Mermaid is shown from its outputs only: its `select` takes about 13 min 30 s with
`--quality`, the whole of a 15 min defence.

## The demo

1. The summary the run printed: 328 images compared, only 4 removed at 0.80. Its neighbours
   overlap 0.74 already; the same rule removes 31 % of Mermaid. The rate follows the survey.
2. Its report: the dive on one figure (where it is thin, where the camera held still), the
   image quality and why the weak stretches are weak, the curve of images removed against the
   overlap kept.

   ```sh
   scripts/demo/open_report.sh $LIVE
   ```

3. Another overlap, live, in a second: the measurements are reused. At 0.60 it loses 89
   images (27 %); selections of that size still reconstructed in the sweep of 2026-12-08
   (down to 161 images, docs/overlap_journal.md).

   ```sh
   uv run dataset-automation select $IMAGES --overlap 0.60 --timeline --quality --output $LIVE
   scripts/demo/open_report.sh $LIVE
   ```

4. Mermaid, from its outputs: 392 of 1,244 images removed at 0.80, the first half of the dive
   flown faster; then the kept images reconstructed by `colmap` and the map.

   ```sh
   scripts/demo/open_report.sh outputs/survey/mermaid
   scripts/demo/open_report.sh outputs/survey/mermaid_images_colmap
   ```

5. The second dataset's map from `colmap`: the out-and-back passes lie over one strip because
   of our loop closures; without them the survey folds (1.71 against 0.19).

   ```sh
   scripts/demo/open_report.sh outputs/survey/data_set_003_colmap
   ```

6. The mires, from their outputs (one minute). Numbered plates laid on the seafloor, printed
   as a 3 × 3 grid, not ArUco markers. Found and read with no hand labelling; the team's
   spreadsheet of the mires seen in each image is only used to measure: plates found in 102
   of the 166 images listing mires, 3 false alarms in 162, 94 % of the numbers read are listed
   for their image (49 % by chance). Missed: the far, edge-on plates (M1, M2). Their corners
   are what will put the reconstruction at real scale (docs/targets.md).

   ```sh
   scripts/demo/open_report.sh outputs/targets/set_003
   ```

## If something fails

- The live run stopped, or the laptop slept: the second dataset's report computed earlier.

  ```sh
  scripts/demo/open_report.sh outputs/survey/data_set_003
  ```

- A browser will not open: the reports are `report.md` in each folder, figures beside them.
