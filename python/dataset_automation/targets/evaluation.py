"""Compare the mires found in each image with the hand-made list.

The list says which mires each image shows, not where: a plate found is matched to the list by
count only, and a number read is right when that ID is listed for its image. In an image
listing several mires this cannot tell two listed IDs apart, so the strict check is on the
images listing exactly one mire where exactly one plate was found.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from dataset_automation.targets.spreadsheet import ListedImage


@dataclass(frozen=True)
class Comparison:
    images_with_mires: int
    images_with_mires_found: int
    images_without_mires: int
    images_without_mires_flagged: int
    mires_listed: int
    mires_found: int
    plates_beyond_list: int
    plates_read: int
    reads_listed: int
    reads_unlisted: int
    single_checked: int
    single_right: int
    # Per mire ID: images listing it, and among them the ones where it was read.
    listed_per_id: Mapping[str, int]
    read_per_id: Mapping[str, int]
    # (listed, read) for the single-mire images read wrong.
    single_confusions: Mapping[tuple[str, str], int]


def compare(
    reads: Mapping[str, Sequence[str | None]], listed: Mapping[str, ListedImage]
) -> Comparison:
    """`reads`: per image file name, one entry per plate found, the ID read ("M10") or None.
    Only images present in both are compared."""
    images = [image for image in reads if image in listed]
    with_mires = [image for image in images if listed[image].mires]
    without = [image for image in images if not listed[image].mires]

    def count_found(image: str) -> int:
        return min(len(reads[image]), len(listed[image].mires))

    listed_per_id: Counter[str] = Counter()
    read_per_id: Counter[str] = Counter()
    reads_listed = reads_unlisted = 0
    for image in with_mires:
        ids = listed[image].mires
        read_ids = {mire for mire in reads[image] if mire is not None}
        listed_per_id.update(ids)
        read_per_id.update(ids & read_ids)
        for mire in reads[image]:
            if mire is not None:
                reads_listed += mire in ids
                reads_unlisted += mire not in ids

    single_confusions: Counter[tuple[str, str]] = Counter()
    single_checked = single_right = 0
    for image in with_mires:
        if len(listed[image].mires) == 1 and len(reads[image]) == 1:
            truth = next(iter(listed[image].mires))
            read = reads[image][0] or "unread"
            single_checked += 1
            single_right += read == truth
            if read != truth:
                single_confusions[(truth, read)] += 1

    return Comparison(
        images_with_mires=len(with_mires),
        images_with_mires_found=sum(bool(reads[image]) for image in with_mires),
        images_without_mires=len(without),
        images_without_mires_flagged=sum(bool(reads[image]) for image in without),
        mires_listed=sum(len(listed[image].mires) for image in with_mires),
        mires_found=sum(count_found(image) for image in with_mires),
        plates_beyond_list=sum(
            len(reads[image]) - count_found(image) for image in images
        ),
        plates_read=sum(mire is not None for image in images for mire in reads[image]),
        reads_listed=reads_listed,
        reads_unlisted=reads_unlisted,
        single_checked=single_checked,
        single_right=single_right,
        listed_per_id=dict(listed_per_id),
        read_per_id=dict(read_per_id),
        single_confusions=dict(single_confusions),
    )


def describe(comparison: Comparison) -> list[str]:
    """Lines of Markdown."""
    c = comparison
    lines = [
        (
            f"- Images listing mires where at least one plate was found: "
            f"{c.images_with_mires_found} / {c.images_with_mires} ({_share(c.images_with_mires_found, c.images_with_mires)})"
        ),
        (
            f"- Images listing no mire where a plate was found: "
            f"{c.images_without_mires_flagged} / {c.images_without_mires}"
        ),
        (
            f"- Mires found, counted per image up to the number listed: "
            f"{c.mires_found} / {c.mires_listed} ({_share(c.mires_found, c.mires_listed)}); "
            f"{c.plates_beyond_list} plates beyond the list"
        ),
        (
            f"- Numbers read: {c.plates_read}; listed for their image: {c.reads_listed}, "
            f"not listed: {c.reads_unlisted} ({_share(c.reads_listed, c.reads_listed + c.reads_unlisted)} listed)"
        ),
        (
            f"- Images listing one mire, one plate found: number right in "
            f"{c.single_right} / {c.single_checked}"
        ),
    ]
    if c.single_confusions:
        wrong = ", ".join(
            f"{truth} read {read} ×{count}"
            for (truth, read), count in sorted(c.single_confusions.items())
        )
        lines.append(f"  - wrong: {wrong}")
    lines += ["", "| Mire | Images listing it | Read in them |", "|---|---|---|"]
    for mire in sorted(c.listed_per_id, key=_id_order):
        listed, read = c.listed_per_id[mire], c.read_per_id.get(mire, 0)
        lines.append(f"| {mire} | {listed} | {read} ({_share(read, listed)}) |")
    return lines


def _share(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f} %" if whole else "n/a"


def _id_order(mire: str) -> int:
    return int(mire.lstrip("M"))
