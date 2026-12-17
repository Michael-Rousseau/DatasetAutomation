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
# The clickable map is an HTML block to keep as it is, its link titles on one line each.
pandoc report.md --from markdown-markdown_in_html_blocks --wrap=preserve --standalone \
    --embed-resources --metadata pagetitle="$title" -o report.html
open report.html
