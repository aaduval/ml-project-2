#!/bin/zsh
# R54 part 1: downloads for the three new weeks (one acras download-* at a time), then passes, slots and the quality report.
# Flights and meteo start on the Sunday before each Monday, so labels after 00:00 see the lead-in tracks.
set -e
set -o pipefail
cd /Users/anthonin/Developer/ml-project-2
export ACRAS_DATA_DIR=/Users/anthonin/Developer/ml-project-2/data
LOG=${LOG:-results/kuma_r54/logs}
step() {
  local name=$1; shift
  echo "$(date '+%H:%M:%S') start $name"
  local start=$(date +%s)
  uv run acras "$@" > "$LOG/$name.log" 2>&1
  echo "$(date '+%H:%M:%S') done  $name in $(( $(date +%s) - start )) s"
}
for w in "2026-04-12 2026-04-20" "2026-05-24 2026-06-01" "2026-09-13 2026-09-21"; do
  set -- ${=w}
  step "flights_$1" download-flights --start $1 --end $2
done
for w in "2026-04-12 2026-04-20" "2026-05-24 2026-06-01" "2026-09-13 2026-09-21"; do
  set -- ${=w}
  step "meteo_$1" download-meteo --start $1 --end $2
done
step build_passes build-passes
step plan_slots plan-slots
step download_sound download-sound
step download_eval download-eval
echo "$(date '+%H:%M:%S') start quality"
uv run acras quality > "$LOG/quality.log" 2>&1 && echo "quality rc=0" || echo "quality rc=$? (failing val station-days listed in quality.log)"
echo "$(date '+%H:%M:%S') part 1 done"
