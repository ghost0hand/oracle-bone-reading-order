#!/usr/bin/env bash
# Regenerate the README demo preview (GIF) from the full recording.
# usage: bash docs/media/make_demo_media.sh [seconds]
set -euo pipefail

SRC=docs/media/grmt_demo_1080p.mp4
DUR=${1:-30}

ffmpeg -y -loglevel error -ss 0 -t "$DUR" -i "$SRC" \
  -vf "fps=10,scale=720:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3" \
  -loop 0 docs/media/grmt_demo_preview.gif

echo "wrote docs/media/grmt_demo_preview.gif (${DUR}s)"
