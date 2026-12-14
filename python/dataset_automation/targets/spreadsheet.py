"""Read the hand-made list of the mires seen in each image (`Underwater Dataset_Mires.xlsx`).

One sheet per dive. Row 3 holds the headers: image name, "Mire ?" (YES, NO or TRASH), count,
then one column per mire ID ("M1", "M10"…). Each image is a row from row 4 on, with a value in
the column of every mire it shows. The cells to the right (occurrence counts, combinations)
are summaries and are not read.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from openpyxl import load_workbook

HEADER_ROW = 3
FIRST_MIRE_COLUMN = 4  # 1-based: D
MIRE_ID = re.compile(r"^M\d+$")


@dataclass(frozen=True)
class ListedImage:
    """`status`: YES, NO or TRASH as written. `mires`: IDs such as "M10"."""

    status: str
    mires: frozenset[str]


def read_mire_sheet(path: Path, sheet: str) -> dict[str, ListedImage]:
    """Listed images of one dive, by file name."""
    worksheet = load_workbook(path, read_only=True, data_only=True)[sheet]
    rows = worksheet.iter_rows(min_row=HEADER_ROW, values_only=True)
    header = next(rows)
    mire_ids = []
    for value in header[FIRST_MIRE_COLUMN - 1 :]:
        if not (isinstance(value, str) and MIRE_ID.match(value)):
            break
        mire_ids.append(value)
    listed = {}
    for row in rows:
        if not row or not row[0]:
            continue
        cells = row[FIRST_MIRE_COLUMN - 1 : FIRST_MIRE_COLUMN - 1 + len(mire_ids)]
        present = frozenset(
            mire for mire, value in zip(mire_ids, cells, strict=False) if value
        )
        listed[str(row[0])] = ListedImage(str(row[1] or "").strip(), present)
    return listed
