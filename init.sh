#!/bin/bash
# Create a virtual environment, install the packages, and optionally link shared folders.
# Usage: ./init.sh [shared_folder]    shared_folder contains data/, exp/ and model/
set -eu
cd "$(dirname "$0")"

if [ "$#" -ge 1 ]; then
    for name in data exp model; do
        if [ -e "$name" ] || [ -L "$name" ]; then
            echo "Skipped $name: it already exists."
        else
            ln -s "$1/$name" "$name"
        fi
    done
fi

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
echo "Done. Run: source .venv/bin/activate"
