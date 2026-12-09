#!/bin/sh
# Show a report of dataset-automation in the browser: report.md as one HTML page, figures
# embedded, written next to it. Needs pandoc; `open` is macOS's.
#
#     scripts/demo/open_report.sh <output folder>
set -eu
folder=${1:?usage: scripts/demo/open_report.sh <output folder>}
if [ ! -f "$folder/report.md" ]; then
    echo "no report.md in $folder" >&2
    exit 1
fi
title=$(head -n 1 "$folder/report.md" | sed 's/^# //')
cd "$folder"
pandoc report.md --standalone --embed-resources --metadata pagetitle="$title" -o report.html
open report.html
