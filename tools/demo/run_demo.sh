#!/usr/bin/env bash
# Download a selected AV2 log and run native reconstruction.
set -euo pipefail
cd "$(dirname "$0")/../.."
LOG_ID=${1:?usage: run_demo.sh LOG_ID [extra capture flags]}
shift
DATA=${DATA:-$HOME/data/av2}
PY=${PY:-python}
[ -d "$DATA/$LOG_ID/sensors" ] || "$PY" -m reality_view download-av2 --log-id "$LOG_ID" --output "$DATA"
exec "$PY" -m reality_view capture --config configs/reality_view_av2.yaml --log_path "$DATA/$LOG_ID" --headless --tour --name "demo_${LOG_ID:0:8}" "$@"
