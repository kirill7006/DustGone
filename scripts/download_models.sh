#!/usr/bin/env bash
# download_models.sh
# Downloads (or installs from a local release zip) the compiled DustSegANE.mlmodelc
# Core ML model bundle into DustGone's Model Support directory (or build/models),
# verifying exact SHA-256 integrity of weights/weight.bin and installing the
# CC BY-NC-SA 4.0 model license notice.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

REPO="${DUSTGONE_GITHUB_REPO:-kirill7006/DustGone}"
RELEASE_TAG="${DUSTGONE_MODEL_RELEASE:-v1.3.0}"
ARCHIVE_NAME="DustSegANE-v0.6.0-mlmodelc.zip"
MODEL_URL="${DUSTGONE_MODEL_URL:-}"
EXPECTED_WEIGHTS_SHA256="cab5403c3f1203299c236713efa86fa3e47cd9498ff1296df9a30e85a5352651"
EXPECTED_ZIP_SHA256=""
FROM_FILE=""
DEST_DIR="${HOME}/Library/Application Support/DustGone/Models"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Installs DustSegANE v0.6.0 (.mlmodelc, CC BY-NC-SA 4.0 Non-Commercial weights).

Options:
  --from-file <path>   Install & verify from a local DustSegANE zip archive
  --dest <dir>         Target directory (default: "${DEST_DIR}")
  --repo <owner/name>  GitHub repo slug (default: "${REPO}")
  --release <tag>      GitHub Release tag (default: "${RELEASE_TAG}")
  --url <url>          Direct URL to DustSegANE zip archive
  --sha256 <hex>       Optional expected SHA-256 of the downloaded zip archive
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --from-file)
            FROM_FILE="${2:?Missing path after --from-file}"
            shift 2
            ;;
        --dest)
            DEST_DIR="${2:?Missing directory after --dest}"
            shift 2
            ;;
        --repo)
            REPO="${2:?Missing owner/repo after --repo}"
            shift 2
            ;;
        --release)
            RELEASE_TAG="${2:?Missing tag after --release}"
            shift 2
            ;;
        --url)
            MODEL_URL="${2:?Missing URL after --url}"
            shift 2
            ;;
        --sha256)
            EXPECTED_ZIP_SHA256="${2:?Missing checksum after --sha256}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "${MODEL_URL}" ]]; then
    MODEL_URL="https://github.com/${REPO}/releases/download/${RELEASE_TAG}/${ARCHIVE_NAME}"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

ARCHIVE_PATH="${TMP_DIR}/${ARCHIVE_NAME}"
if [[ -n "${FROM_FILE}" ]]; then
    if [[ ! -f "${FROM_FILE}" ]]; then
        echo "error: archive not found at ${FROM_FILE}" >&2
        exit 1
    fi
    cp -f "${FROM_FILE}" "${ARCHIVE_PATH}"
    echo "[download_models] Using local archive: ${FROM_FILE}"
else
    echo "[download_models] Downloading DustSegANE v0.6.0 (CC BY-NC-SA 4.0) from:"
    echo "  ${MODEL_URL}"
    curl --fail --location --retry 3 --connect-timeout 20 -o "${ARCHIVE_PATH}" "${MODEL_URL}"
fi

ACTUAL_ZIP_SHA256="$(shasum -a 256 "${ARCHIVE_PATH}" | awk '{print $1}')"
if [[ -n "${EXPECTED_ZIP_SHA256}" && "${ACTUAL_ZIP_SHA256}" != "${EXPECTED_ZIP_SHA256}" ]]; then
    echo "error: archive SHA-256 mismatch!" >&2
    echo "  expected: ${EXPECTED_ZIP_SHA256}" >&2
    echo "  actual:   ${ACTUAL_ZIP_SHA256}" >&2
    exit 1
fi
echo "[download_models] Archive SHA-256: ${ACTUAL_ZIP_SHA256}"

UNPACK_DIR="${TMP_DIR}/unpacked"
mkdir -p "${UNPACK_DIR}"
ditto -x -k "${ARCHIVE_PATH}" "${UNPACK_DIR}"

FOUND_MODEL=""
if [[ -d "${UNPACK_DIR}/DustSegANE.mlmodelc" ]]; then
    FOUND_MODEL="${UNPACK_DIR}/DustSegANE.mlmodelc"
else
    FOUND_MODEL="$(find "${UNPACK_DIR}" -maxdepth 3 -type d -name "DustSegANE.mlmodelc" | head -n 1 || true)"
fi

if [[ -z "${FOUND_MODEL}" || ! -f "${FOUND_MODEL}/weights/weight.bin" ]]; then
    echo "error: unpacked archive does not contain valid DustSegANE.mlmodelc/weights/weight.bin" >&2
    exit 1
fi

ACTUAL_WEIGHTS_SHA256="$(shasum -a 256 "${FOUND_MODEL}/weights/weight.bin" | awk '{print $1}')"
if [[ "${ACTUAL_WEIGHTS_SHA256}" != "${EXPECTED_WEIGHTS_SHA256}" ]]; then
    echo "error: DustSegANE weight.bin SHA-256 mismatch!" >&2
    echo "  expected: ${EXPECTED_WEIGHTS_SHA256}" >&2
    echo "  actual:   ${ACTUAL_WEIGHTS_SHA256}" >&2
    exit 1
fi

mkdir -p "${DEST_DIR}"
TARGET_PATH="${DEST_DIR}/DustSegANE.mlmodelc"
STAGE_PATH="${DEST_DIR}/.DustSegANE.mlmodelc.staging.$$"
rm -rf "${STAGE_PATH}"
ditto "${FOUND_MODEL}" "${STAGE_PATH}"
rm -rf "${TARGET_PATH}"
mv "${STAGE_PATH}" "${TARGET_PATH}"

if [[ -f "${ROOT_DIR}/MODEL_LICENSE.md" ]]; then
    cp -f "${ROOT_DIR}/MODEL_LICENSE.md" "${DEST_DIR}/CC-BY-NC-SA-4.0-DUSTSEG-NOTICE.txt"
else
    cat > "${DEST_DIR}/CC-BY-NC-SA-4.0-DUSTSEG-NOTICE.txt" <<EOF
DustSegANE v0.6.0 pretrained weights are licensed under CC BY-NC-SA 4.0 (Non-Commercial).
Legal text: https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode
Verified weight.bin SHA-256: ${EXPECTED_WEIGHTS_SHA256}
EOF
fi

echo "[download_models] Installed DustSegANE.mlmodelc -> ${TARGET_PATH}"
echo "[download_models] Verified weight.bin SHA-256: ${ACTUAL_WEIGHTS_SHA256}"
echo "[download_models] License notice written: ${DEST_DIR}/CC-BY-NC-SA-4.0-DUSTSEG-NOTICE.txt"
