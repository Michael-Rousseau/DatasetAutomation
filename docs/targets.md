# Mires: finding them and reading their numbers

The mires of Cap de Nice are square plates printed as a 3 × 3 grid: the four edge cells light,
the centre dark with the mire's number in white, the corners M and E dark, R grey and A light.
They are not ArUco or AprilTag markers (OpenCV's ArUco detector finds nothing with four common
dictionaries). Colour charts (4 × 6 patches) lie next to some of them.

```sh
uv run python scripts/targets/find_mires.py <folder> --site cap-de-nice \
    --spreadsheet "Underwater Dataset_Mires.xlsx" --sheet NI202409_CAP-EC_D04
```

No hand labelling was needed: the hand-made spreadsheet already lists, image by image, which
mires each image shows (not where). It is only used to measure, never to tune per image.

## Method

**Finding plates** (`targets/plates.py`), on grey levels: underwater the red channel is gone a
few metres down, and the plate's colours with it.

1. Candidates: bright regions of an adaptive threshold whose outline is a quadrilateral, at
   three window sizes and three contrast levels, at half resolution. The dark M–centre–E
   diagonal splits a plate's light cells in two, so each threshold is also closed at four
   sizes to join the halves.
2. Refinement: the 40 most promising places are thresholded again within their own window
   (Otsu), which outlines the plate much better than any global threshold. The plate kept is
   outlined at full resolution.
3. Three checks, each removing what the others let through:
   - the pattern, on the plate straightened to a square: every edge cell lighter than the
     centre and than both cells of the darker corner diagonal, measured against the plate's
     own contrast so that a blurred plate scores as well as a sharp one (≥ 0.3, 1 is perfect);
     each cell is measured by a low percentile of its grey levels, below the printed glyphs;
   - the brightness step from a ring around the plate to the plate (≥ 20 grey levels);
   - the sharpness of its four sides, against the typical gradient around (≥ 1.2).

**Reading the number** (`targets/numbers.py`): the plate is turned upright from its corners
(M/E diagonal dark, A lighter than R; the half turn is also tried). Its centre cell is compared
by normalised correlation, a few pixels of shift allowed, with the possible numbers drawn in
DejaVu Sans (shipped with matplotlib) at four heights and three widths, centred on a dark
square the size of the cell. Drawing on the whole cell is what keeps a "1" from fitting inside
"13". Below a correlation of 0.5 the plate is left unread.

## Results on Cap de Nice D04 (328 images, `data_test_roman/data/set_003`)

Against sheet `NI202409_CAP-EC_D04`: 166 images list at least one mire (421 in all), 162 list
none (151 NO, 11 TRASH).

| | |
|---|---|
| Images listing mires where at least one plate was found | 102 / 166 (61 %) |
| Images listing none where a plate was found | 3 / 162 |
| Mires found, per image up to the number listed | 127 / 421 (30 %) |
| Plates found beyond the list | 3 |
| Numbers read that are listed for their image | 118 / 125 (94 %) |
| Same, a random ID / always "M9" (the most listed) | 49 % / 69 % |
| Images listing one mire with one plate found: number right | 25 / 26 (one left unread) |

About 3 min 40 s for the 328 images on 7 processes.

What the counts hide, seen on the plates found (`outputs/targets/set_003/plates.png`):

- Two or three colour charts and two dark textures pass the checks.
- Sharp plates are read right. Blurred ones are mostly read "M9", which the list check
  rewards since M9 is listed in 93 of the 166 images: the margin between the best and the
  second number tells them apart (reads with a margin of 0.05 or more: 78, 97 % listed;
  0.10 or more: 27, all listed).
- M1 is never read and M2 once, though each is listed in more than 50 images: they lie where
  the plates are far, small and seen almost edge-on, and are not found at all.

The 30 % of mires found is a lower bound on what is visible: the sheet lists every mire seen,
including distant ones a person spots knowing where to look.

## What was tried and set aside

| Idea | Why it failed |
|---|---|
| ArUco / AprilTag detection | Not that kind of marker |
| Bright blobs in the red channel | Red is nearly black on deeper, bluer images |
| White = low saturation | The plate's cells are cyan, not white |
| Closed white frame (ArUco-style) | The frame is thin and broken in most images |
| SIFT against a reference plate | No match at all, even for the same number: plates are small and blurred among ~60 000 seafloor keypoints |
| Templates of the number averaged from labelled plates | Misaligned crops average to mush; labels inferred from the image lists were wrong for 2 and 9 |
| Hershey (OpenCV) digits | 66 % listed: too far from the printed font |

## Limits and next steps

- **Small and edge-on plates** are the main loss. A trained detector would do better there;
  the plates found here (127, with corners) can serve as pre-filled boxes, so hand labelling
  would only add the missed ones.
- **Thresholds were chosen on this same dive.** They should be checked on another (Mermaid's
  sheet lists 926 images with mires M26–M33, `--site mermaid`).
- **Scale (GSD)** needs the plate's real side and the camera calibration; the corners found
  here are the input for it.
