#!/usr/bin/env bash
# capture_gui_screenshots.sh
# Captures deterministic Light/Dark EN/RU and Split Before/After UI screenshots
# from the Release DustGone.app bundle into docs/screenshots/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

OUT_DIR="${1:-docs/screenshots}"
APP_BIN="build/Release/DustGone.app/Contents/MacOS/DustGone"

if [[ ! -x "${APP_BIN}" ]]; then
    echo "Release DustGone.app not found; building via scripts/build_app.sh..."
    ./scripts/build_app.sh
fi

mkdir -p "${OUT_DIR}"
"${APP_BIN}" --capture-ui-screenshots "${OUT_DIR}"
ls -lh "${OUT_DIR}"/*.png
