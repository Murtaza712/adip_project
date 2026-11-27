#!/bin/bash
# Render all 6 DRdiag scenes with ManimGX and assemble the final video.
#
# Usage:
#   ./render.sh            -> final 1920x1080 @ 60 fps
#   ./render.sh preview    -> fast 1280x720 @ 30 fps draft
#
# The assembled cut is written to:
#   renders/drdiag_presentation_<resolution>.mp4

set -euo pipefail
cd "$(dirname "$0")"

MANIMX="${MANIMX:-manimgx}"

QUALITY="${1:-final}"
if [ "$QUALITY" = "preview" ]; then
    RES="1280x720"
    TAG="720p"
    FPS=30
    CRF=23
else
    RES="1920x1080"
    TAG="1080p"
    FPS=60
    CRF=20
fi

OUT="renders/$TAG"
mkdir -p "$OUT"

SCENES=(
    Scene1Intro
    Scene2CNN
    Scene3Node
    Scene4Graph
    Scene5Fusion
    Scene6Critique
)

echo "Rendering $QUALITY quality ($RES @ ${FPS}fps)..."

for SCENE in "${SCENES[@]}"; do
    echo "  -> $SCENE"
    "$MANIMX" render drdiag_video.py "$SCENE" \
        -r "$RES" --fps "$FPS" --preset fast --crf "$CRF" \
        -o "$OUT/$SCENE.mp4"
done

# Concatenate in narration order and re-encode once so scene boundaries
# keep monotonic timestamps.
LIST="$OUT/concat_list.txt"
: > "$LIST"
for SCENE in "${SCENES[@]}"; do
    echo "file '$PWD/$OUT/$SCENE.mp4'" >> "$LIST"
done

FINAL="renders/drdiag_presentation_${TAG}.mp4"
echo "Assembling $FINAL..."
ffmpeg -y -f concat -safe 0 -i "$LIST" \
    -c:v libx264 -crf "$CRF" -preset fast -pix_fmt yuv420p \
    -r "$FPS" -movflags +faststart "$FINAL"

echo "Done: $FINAL"
