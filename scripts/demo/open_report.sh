#!/bin/sh
# Show a report of dataset-automation in the browser: report.md as one HTML page, figures and
# style embedded, written next to it. Needs pandoc; `open` is macOS's.
#
#     scripts/demo/open_report.sh <output folder>
set -eu
folder=${1:?usage: scripts/demo/open_report.sh <output folder>}
if [ ! -f "$folder/report.md" ]; then
    echo "no report.md in $folder" >&2
    exit 1
fi
style="$(cd "$(dirname "$0")" && pwd)/report.css"
cd "$folder"
# The first heading becomes the page title and the others its sections, listed on the side.
# The clickable maps are HTML blocks to keep as they are, their link titles on one line each.
pandoc report.md --from markdown-markdown_in_html_blocks --wrap=preserve \
    --shift-heading-level-by=-1 --toc --toc-depth=1 \
    --metadata subtitle="dataset-automation report" \
    --css "$style" --standalone --embed-resources -o report.html
open report.html
