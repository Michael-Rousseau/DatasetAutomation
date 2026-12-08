"""The files a selection is delivered in: images to keep, one line per image, the curve, and a
report a person reads."""

import csv
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

from matplotlib.figure import Figure

from dataset_automation.survey.diagnosis import Diagnosis
from dataset_automation.survey.overlap_selection import CurvePoint, SelectionRow

KEPT_IMAGES = "kept_images.txt"
IMAGES = "images.csv"
CURVE_TABLE = "curve.csv"
CURVE_PLOT = "curve.png"
REPORT = "report.md"
CURVE_DPI = 110


@dataclass(frozen=True)
class Measurement:
    """How the overlaps were obtained, for the report."""

    method: str
    run_id: int | None
    reused: bool
    seconds: float
    database: Path


def write_selection(
    output: Path,
    image_root: Path,
    paths: Sequence[Path],
    not_compared: Sequence[Path],
    diagnosis: Diagnosis,
    measurement: Measurement,
    extra_sections: Sequence[Sequence[str]] = (),
    extra_files: Sequence[str] = (),
) -> None:
    """Write every file of a selection into `output`; `paths` are the compared images.

    `extra_sections` (Markdown lines) go after the summary, `extra_files` at the end of the
    list of files: the command with COLMAP adds its reconstruction and its maps.
    """
    output.mkdir(parents=True, exist_ok=True)
    write_kept_images(output / KEPT_IMAGES, paths, diagnosis.kept)
    write_images(output / IMAGES, paths, diagnosis.rows, diagnosis.protected)
    write_curve(output / CURVE_TABLE, diagnosis.curve, "overlap")
    plot_curve(diagnosis.curve, diagnosis.threshold, "overlap").savefig(
        output / CURVE_PLOT, dpi=CURVE_DPI
    )
    (output / REPORT).write_text(
        render_report(
            image_root,
            paths,
            not_compared,
            diagnosis,
            measurement,
            extra_sections,
            extra_files,
        )
    )


def write_kept_images(path: Path, paths: Sequence[Path], kept: Sequence[int]) -> None:
    """One image path per line: the list Metashape or COLMAP takes."""
    path.write_text("".join(f"{paths[position]}\n" for position in kept))


def write_images(
    path: Path,
    paths: Sequence[Path],
    rows: Sequence[SelectionRow],
    protected: Collection[int] = (),
) -> None:
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "status", "compared_with", "overlap", "protected"])
        for row in rows:
            writer.writerow(
                [
                    paths[row.position],
                    "kept" if row.is_kept else "removed",
                    "" if row.reference is None else paths[row.reference],
                    ""
                    if row.overlap_with_reference is None
                    else f"{row.overlap_with_reference:.4f}",
                    "yes" if row.position in protected else "",
                ]
            )


def write_curve(path: Path, curve: Sequence[CurvePoint], setting_label: str) -> None:
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([setting_label, "images", "kept", "removed", "removed_share"])
        for point in curve:
            writer.writerow(
                [
                    point.threshold,
                    point.image_count,
                    point.kept_count,
                    point.removed_count,
                    f"{point.removed_share:.4f}",
                ]
            )


def plot_curve(
    curve: Sequence[CurvePoint], chosen_setting: float, setting_label: str
) -> Figure:
    """`setting_label` is "overlap" (a share, shown in %) or "min_views" (a count)."""
    by_overlap = setting_label == "overlap"
    scale = 100 if by_overlap else 1
    figure = Figure(figsize=(7, 4.5))
    axis = figure.add_subplot()
    axis.plot(
        [scale * point.threshold for point in curve],
        [100 * point.removed_share for point in curve],
        "o-",
    )
    axis.axvline(scale * chosen_setting, color="grey", linestyle=":", linewidth=1)
    # Strictest setting on the left: the curve then reads "removing more" from left to right.
    axis.invert_xaxis()
    axis.set_xlabel(
        "overlap kept between consecutive selected images (%)"
        if by_overlap
        else "kept images that must still see each image"
    )
    axis.set_ylabel("images removed (%)")
    image_count = curve[0].image_count if curve else 0
    axis.set_title(f"Images removed by the selection ({image_count} images)")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    return figure


def render_report(
    image_root: Path,
    paths: Sequence[Path],
    not_compared: Sequence[Path],
    diagnosis: Diagnosis,
    measurement: Measurement,
    extra_sections: Sequence[Sequence[str]] = (),
    extra_files: Sequence[str] = (),
) -> str:
    """The report in Markdown: what can be removed, where the survey is weak, how it was
    measured."""
    extra = [line for section in extra_sections for line in [*section, ""]]
    return "\n".join(
        [
            f"# Selection of {survey_name(image_root)}",
            "",
            *_summary(paths, not_compared, diagnosis, measurement),
            "",
            *extra,
            *_curve_section(diagnosis),
            "",
            *_weak_section(paths, diagnosis),
            "",
            *_breaks_section(paths, diagnosis),
            "",
            *_files_section(),
            *[f"- {line}" for line in extra_files],
            "",
            *_method_section(image_root, measurement),
            "",
        ]
    )


def _summary(
    paths: Sequence[Path],
    not_compared: Sequence[Path],
    diagnosis: Diagnosis,
    measurement: Measurement,
) -> list[str]:
    time = (
        f"{measurement.seconds:.0f} s, earlier measurements reused"
        if measurement.reused
        else f"{measurement.seconds:.0f} s"
    )
    break_links = sum(last - first + 1 for first, last in diagnosis.breaks)
    return [
        "| | |",
        "|---|---|",
        f"| Images in the folder | {len(paths) + len(not_compared):,} |",
        f"| Images compared | {len(paths):,} |",
        f"| Overlap kept between consecutive selected images | {diagnosis.threshold:.2f} |",
        f"| Images kept | {len(diagnosis.kept):,} |",
        f"| Images removed | {diagnosis.removed_count:,} ({diagnosis.removed_share:.1%}) |",
        (
            f"| Images kept to hold weak stretches | {len(diagnosis.protected):,}"
            f" (both images of the weakest {diagnosis.protected_share:.0%} of the links) |"
        ),
        (
            f"| Neighbours that could not be related | {_count(break_links, 'link')} in"
            f" {_count(len(diagnosis.breaks), 'stretch')} |"
        ),
        f"| Time | {time} |",
    ]


def _curve_section(diagnosis: Diagnosis) -> list[str]:
    lines = [
        "## Images removed against the overlap kept",
        "",
        "The same rule at other overlaps, from the same measurements:",
        "",
        "| Overlap kept | Images kept | Removed |",
        "|---|---|---|",
    ]
    lines += [
        f"| {point.threshold:.2f} | {point.kept_count:,} | {point.removed_share:.1%} |"
        for point in diagnosis.curve
    ]
    return [*lines, "", f"![Images removed against the overlap kept]({CURVE_PLOT})"]


def _weak_section(paths: Sequence[Path], diagnosis: Diagnosis) -> list[str]:
    lines = [
        "## Weak stretches",
        "",
        (
            "Where an image and the next one share the fewest matches: hazy water, a camera too "
            "high, little texture. A reconstruction holds worst there, so these images are kept "
            "whatever their overlap."
        ),
        "",
    ]
    if not diagnosis.weak_stretches:
        return [*lines, "None."]
    return lines + [
        f"- {image_range(paths, first, last)}"
        for first, last in image_stretches(diagnosis.weak_stretches)
    ]


def _breaks_section(paths: Sequence[Path], diagnosis: Diagnosis) -> list[str]:
    lines = [
        "## Where neighbours could not be related",
        "",
        (
            "Consecutive images whose overlap could not be measured: something crossed the view, "
            "the camera turned fast, or the images do not overlap. The selection keeps the image "
            "after such a link."
        ),
        "",
    ]
    if not diagnosis.breaks:
        return [*lines, "None."]
    return lines + [
        f"- {image_range(paths, first, last)}"
        for first, last in image_stretches(diagnosis.breaks)
    ]


def _files_section() -> list[str]:
    return [
        "## Files",
        "",
        (
            f"- `{KEPT_IMAGES}`: the images to keep, one path per line, for the reconstruction "
            "software."
        ),
        f"- `{IMAGES}`: every image, kept or removed, with the overlap it was judged on.",
        f"- `{CURVE_TABLE}`, `{CURVE_PLOT}`: images removed against the overlap kept.",
    ]


def _method_section(image_root: Path, measurement: Measurement) -> list[str]:
    return [
        "## How it was measured",
        "",
        (
            f"{measurement.method}. Folder `{image_root.resolve()}`; measurements in "
            f"`{measurement.database}`"
            + ("" if measurement.run_id is None else f", run {measurement.run_id}")
            + ". Nothing was deleted."
        ),
    ]


def survey_name(image_root: Path) -> str:
    """The folder with its parent: image folders are often just called "images"."""
    resolved = image_root.resolve()
    return f"{resolved.parent.name}/{resolved.name}"


def image_stretches(
    link_stretches: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Images of stretches of links, stretches that touch merged: links 189 to 190 and 192 to
    200 are images 189 to 201, one stretch to a reader."""
    merged: list[tuple[int, int]] = []
    for first_link, last_link in link_stretches:
        first, last = first_link, last_link + 1
        if merged and first <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(last, merged[-1][1]))
        else:
            merged.append((first, last))
    return merged


def _count(number: int, noun: str) -> str:
    plural = noun + ("es" if noun.endswith("ch") else "s")
    return f"{number:,} {noun if number == 1 else plural}"


def image_range(paths: Sequence[Path], first: int, last: int) -> str:
    if first == last:
        return f"image {first} (`{paths[first].name}`)"
    return f"images {first} to {last} (`{paths[first].name}` to `{paths[last].name}`)"
