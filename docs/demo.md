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

Rehearse the live part below once, timed.

## At the start of the talk

A terminal at the repository root, large font. A new output folder each time, so nothing is
reused and the run is real; it prints `100 images read` as it goes, then a summary.

Mermaid, 1,244 images, about 13 min: 392 images removed at 0.80. Needs 15 min of talk or more
before the demo.

```sh
IMAGES=data/mermaid/images
LIVE=outputs/demo/mermaid_$(date +%H%M)
caffeinate -i uv run dataset-automation select $IMAGES --timeline --quality --output $LIVE
```

Or the second dataset, 328 images, about 3 min: only 4 images removed at 0.80, its neighbours
overlap 0.74 already. That is the point to make with it: the same rule removes 31 % of one
survey and 1 % of the other.

```sh
IMAGES=data_test_roman/data/set_003
LIVE=outputs/demo/roman_$(date +%H%M)
caffeinate -i uv run dataset-automation select $IMAGES --timeline --quality --output $LIVE
```

## The demo

1. The summary the run printed: images compared, kept, removed, time.
2. The report: the dive on one figure (where it is thin, where the camera held still), the
   image quality and why the weak stretches are weak, the curve of images removed against the
   overlap kept.

   ```sh
   scripts/demo/open_report.sh $LIVE
   ```

3. Another overlap, live, in a second: the measurements are reused.

   ```sh
   uv run dataset-automation select $IMAGES --overlap 0.60 --timeline --quality --output $LIVE
   scripts/demo/open_report.sh $LIVE
   ```

   At 0.60 the second dataset loses 89 images (27 %), Mermaid 826 (66 %). Selections of that
   size still reconstructed in the sweep of 2026-12-08, made with the overlaps read from
   COLMAP's database: down to 161 images on the second dataset, 312 on Mermaid
   (docs/overlap_journal.md).

4. The `colmap` runs made before: the kept images reconstructed, the removed ones placed
   afterwards, the map. On the second dataset the out-and-back passes lie over one strip
   because of our loop closures; without them the survey folds (1.71 against 0.19).

   ```sh
   scripts/demo/open_report.sh outputs/survey/mermaid_images_colmap
   scripts/demo/open_report.sh outputs/survey/data_set_003_colmap
   ```

## If something fails

- The live run stopped, or the laptop slept: the same reports, computed earlier.

  ```sh
  scripts/demo/open_report.sh outputs/survey/mermaid
  scripts/demo/open_report.sh outputs/survey/data_set_003
  ```

- A browser will not open: the reports are `report.md` in each folder, figures beside them.
