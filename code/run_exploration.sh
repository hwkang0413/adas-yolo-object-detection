#!/bin/bash
# Run the full comparison of inference settings for one or more models.
# Usage: code/run_exploration.sh <image_folder_or_video> <model> [<model> ...]
set -u

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <image_folder_or_video> <model> [<model> ...]" >&2
    exit 1
fi

data_path=$1
shift
status=0
for model_path in "$@"; do
    python3 "$(dirname "$0")/exploration.py" --mode full --model_path "$model_path" --data_path "$data_path" || status=1
done
exit $status
