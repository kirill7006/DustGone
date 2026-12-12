#!/usr/bin/env bash
# install_optional_lama_coreml.sh
#
# Optional installer for DustGone's Float32 Core ML Big-LaMa restoration model.
# Installs LaMaFP32.mlmodelc into:
#   ~/Library/Application Support/DustGone/Models/LaMaFP32.mlmodelc
#
# Upstream Model & License Notice:
#   Model : Big-LaMa (FFCResNetGenerator, 512x512 Float32 Tensor I/O)
#   Source: https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt
#   Origin: saic-mdal/lama ("Resolution-robust Large Mask Inpainting with Fourier Convolutions")
#   License: Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
#   DustGone itself remains private/proprietary; this script only fetches and
#   compiles the optional Apache-2.0 Big-LaMa weights locally on user request.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LAMA_URL="https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
PINNED_PT_MD5="e3aa4aaa15225a33ec84f9f4bc47e500"
PINNED_PT_SHA256="344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"

DEST_DIR="${DUSTGONE_MODELS_DIR:-${HOME}/Library/Application Support/DustGone/Models}"
BUILD_MODELS_DIR="${REPO_ROOT}/build/models"
PYTHON_BIN="${DUSTGONE_PYTHON:-${REPO_ROOT}/.bench-venv/bin/python}"
REBUILD=0
VERIFY_ONLY=0
ACCEPT_NOTICE=0

usage() {
    cat <<'EOF'
Usage: install_optional_lama_coreml.sh [options]

Options:
  --dest DIR       Install directory (default: ~/Library/Application Support/DustGone/Models)
  --rebuild        Force re-conversion and re-compilation from big-lama.pt
  --verify-only    Verify installed LaMaFP32.mlmodelc hashes against manifest
  --yes            Non-interactive acknowledgement of Apache-2.0 model notice
  -h, --help       Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dest)
            DEST_DIR="$2"
            shift 2
            ;;
        --rebuild)
            REBUILD=1
            shift
            ;;
        --verify-only)
            VERIFY_ONLY=1
            shift
            ;;
        --yes)
            ACCEPT_NOTICE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

verify_pt_hashes() {
    local pt_file="$1"
    local actual_sha256 actual_md5
    actual_sha256="$(shasum -a 256 "${pt_file}" | awk '{print $1}')"
    actual_md5="$(md5 -q "${pt_file}")"
    if [[ "${actual_sha256}" != "${PINNED_PT_SHA256}" ]]; then
        echo "ERROR: SHA-256 mismatch for ${pt_file}" >&2
        echo "  expected: ${PINNED_PT_SHA256}" >&2
        echo "  actual  : ${actual_sha256}" >&2
        return 1
    fi
    if [[ "${actual_md5}" != "${PINNED_PT_MD5}" ]]; then
        echo "ERROR: MD5 mismatch for ${pt_file}" >&2
        echo "  expected: ${PINNED_PT_MD5}" >&2
        echo "  actual  : ${actual_md5}" >&2
        return 1
    fi
    echo "Verified big-lama.pt SHA-256 (${actual_sha256}) and MD5 (${actual_md5})."
}

compute_dir_sha256_manifest() {
    local target_dir="$1"
    (cd "${target_dir}" && find . -type f ! -name '.DS_Store' | LC_ALL=C sort | xargs shasum -a 256)
}

if [[ "${VERIFY_ONLY}" -eq 1 ]]; then
    ABS_DEST_DIR="$(cd "${DEST_DIR}" && pwd)"
    installed_model="${ABS_DEST_DIR}/LaMaFP32.mlmodelc"
    manifest_sha="${ABS_DEST_DIR}/LaMaFP32.mlmodelc.sha256"
    if [[ ! -d "${installed_model}" || ! -f "${manifest_sha}" ]]; then
        echo "ERROR: Installed model or checksum manifest missing in ${DEST_DIR}" >&2
        exit 1
    fi
    (cd "${installed_model}" && shasum -a 256 -c "${manifest_sha}")
    echo "Verified installed ${installed_model}."
    exit 0
fi

cat <<'EOF'
========================================================================
DustGone Optional Core ML Float32 LaMa Model Installer
========================================================================
This installs the optional Big-LaMa (512x512 Float32 Tensor I/O) Core ML
compiled bundle (LaMaFP32.mlmodelc, ~200 MB).

Notice: The Big-LaMa weights and network architecture originate from
SAIC-MDAL LaMa (saic-mdal/lama) and Sanster's Big-LaMa release, licensed
under the Apache License, Version 2.0.
========================================================================
EOF

if [[ "${ACCEPT_NOTICE}" -ne 1 && -t 0 ]]; then
    read -r -p "Proceed with installation to '${DEST_DIR}'? [y/N] " reply
    case "${reply}" in
        [yY]|[yY][eE][sS]) ;;
        *) echo "Cancelled."; exit 1 ;;
    esac
fi

mkdir -p "${BUILD_MODELS_DIR}"
PT_PATH="${BUILD_MODELS_DIR}/big-lama.pt"
MLPACKAGE_PATH="${BUILD_MODELS_DIR}/LaMaFP32.mlpackage"
MLMODELC_PATH="${BUILD_MODELS_DIR}/LaMaFP32.mlmodelc"

if [[ "${REBUILD}" -eq 1 || ! -d "${MLMODELC_PATH}" ]]; then
    if [[ ! -f "${PT_PATH}" ]]; then
        echo "Downloading big-lama.pt from ${LAMA_URL}..."
        tmp_pt="${PT_PATH}.download"
        rm -f "${tmp_pt}"
        curl -L --fail --progress-bar -o "${tmp_pt}" "${LAMA_URL}"
        if ! verify_pt_hashes "${tmp_pt}"; then
            rm -f "${tmp_pt}"
            exit 1
        fi
        mv "${tmp_pt}" "${PT_PATH}"
    else
        verify_pt_hashes "${PT_PATH}"
    fi

    if [[ ! -x "${PYTHON_BIN}" ]]; then
        echo "ERROR: Python environment not found at ${PYTHON_BIN}." >&2
        echo "Create .bench-venv with torch, coremltools, numpy, scipy, pillow, tifffile or set DUSTGONE_PYTHON." >&2
        exit 1
    fi

    echo "Converting and compiling Core ML Float32 model..."
    "${PYTHON_BIN}" "${SCRIPT_DIR}/lama_experiment.py" \
        --pt-path "${PT_PATH}" \
        --mlpackage-path "${MLPACKAGE_PATH}" \
        --coreml-path "${MLMODELC_PATH}" \
        --dft-mode matmul \
        --export-coreml
elif [[ -f "${PT_PATH}" ]]; then
    verify_pt_hashes "${PT_PATH}"
fi

if [[ ! -d "${MLMODELC_PATH}" ]]; then
    echo "ERROR: Compiled Core ML bundle not found at ${MLMODELC_PATH}" >&2
    exit 1
fi

mkdir -p "${DEST_DIR}"
ABS_DEST_DIR="$(cd "${DEST_DIR}" && pwd)"
DEST_MODEL="${ABS_DEST_DIR}/LaMaFP32.mlmodelc"
rm -rf "${DEST_MODEL}"
cp -R "${MLMODELC_PATH}" "${DEST_MODEL}"

compute_dir_sha256_manifest "${DEST_MODEL}" > "${ABS_DEST_DIR}/LaMaFP32.mlmodelc.sha256"

cat > "${ABS_DEST_DIR}/APACHE-2.0-LAMA-NOTICE.txt" <<EOF
Big-LaMa (LaMa: Resolution-robust Large Mask Inpainting with Fourier Convolutions)
Upstream Repository : https://github.com/saic-mdal/lama
Weights Source      : ${LAMA_URL}
Pinned Checkpoint   : big-lama.pt
  MD5               : ${PINNED_PT_MD5}
  SHA-256           : ${PINNED_PT_SHA256}
License             : Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

Core ML Conversion:
  Format            : MLProgram Float32 (compute_precision=FLOAT32, CPU_AND_GPU)
  Inputs            : image float32[1,3,512,512], mask float32[1,1,512,512]
  Output            : output float32[1,3,512,512]
EOF

(cd "${DEST_MODEL}" && shasum -a 256 -c "${ABS_DEST_DIR}/LaMaFP32.mlmodelc.sha256" >/dev/null)
echo "Installed and verified LaMaFP32.mlmodelc at: ${DEST_MODEL}"
du -sh "${DEST_MODEL}"
