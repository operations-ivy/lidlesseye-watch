#!/bin/bash
# The stop motion of each sunrise and sunset (the user, 2026-12-11): every
# finished window's minutes (its 0 EV still each minute) one after another
# at FPS frames a second, as DATA/timelapse/<date>-<kind>.mp4, which the
# gallery shows first. A window is finished once the collector has written
# its window.json; a video older than its window.json is made again (a
# window re-collected, or this script changed FPS and the old ones deleted).
set -uo pipefail

DATA=${DATA:-/data}
FPS=${FPS:-6}
WIDTH=${WIDTH:-1920}
# x264 buffers frames per thread: on all of bricktop's 16 it outgrew 1 GiB
# (OOMKilled, 2026-12-11). Four keep it small and still take seconds.
THREADS=${THREADS:-4}
OUT=$DATA/timelapse
mkdir -p "$OUT"
# Each still's time on screen, 1/FPS s, in the concat list's seconds (no bc in the image).
ms=$((1000 / FPS))
duration=$(printf '%d.%03d' $((ms / 1000)) $((ms % 1000)))

failed=0
for window in "$DATA"/raw/*/*/window.json; do
    [ -e "$window" ] || continue  # no windows yet: the glob matched nothing
    dir=$(dirname "$window")
    kind=$(basename "$dir")
    day=$(basename "$(dirname "$dir")")
    video=$OUT/$day-$kind.mp4
    [ "$video" -nt "$window" ] && continue

    # The concat demuxer's list: each minute's first 0 EV still for 1/FPS s
    # (the last one twice: concat drops the final entry's duration).
    list=$(mktemp)
    frames=0
    last=
    for minute in "$dir"/[0-9][0-9][0-9][0-9]; do
        frames0=("$minute"/*-ev+0.jpg)
        frame=${frames0[0]}
        [ -e "$frame" ] || continue
        printf "file '%s'\nduration %s\n" "$frame" "$duration" >> "$list"
        last=$frame
        frames=$((frames + 1))
    done
    if [ "$frames" -lt 2 ]; then
        echo "$day $kind: $frames frames, too few for a video"
        rm -f "$list"
        continue
    fi
    printf "file '%s'\n" "$last" >> "$list"

    # H.264 at a constant 24 fps (each still repeated: the browser seeks and
    # loops smoothly), even dimensions, the TV range every player expects (the
    # JPEGs are full range), faststart so it plays while it loads.
    if ffmpeg -nostdin -loglevel warning -y -f concat -safe 0 -i "$list" \
        -vf "scale=$WIDTH:-2:flags=lanczos:out_range=tv,fps=24" -pix_fmt yuv420p \
        -c:v libx264 -preset slow -crf 20 -threads "$THREADS" -movflags +faststart -f mp4 "$video.part"; then
        mv "$video.part" "$video"
        echo "$day $kind: $frames frames -> $(basename "$video") ($(du -h "$video" | cut -f1))"
    else
        echo "$day $kind: ffmpeg failed" >&2
        rm -f "$video.part"
        failed=1
    fi
    rm -f "$list"
done
exit $failed
