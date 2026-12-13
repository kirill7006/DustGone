#!/usr/bin/env bash
# install_v3_models.sh
#
# Installs and compiles DustGone v0.3.0 Core ML models into:
#   ~/Library/Application Support/DustGone/Models/
#
# Currently installs:
#   1. SAM 2.1 Tiny (apple/coreml-sam2.1-tiny, Apache License 2.0)
#      -> SAM2_1Tiny/SAM2_1TinyImageEncoderFLOAT16.mlmodelc
#      -> SAM2_1Tiny/SAM2_1TinyPromptEncoderFLOAT16.mlmodelc
#      -> SAM2_1Tiny/SAM2_1TinyMaskDecoderFLOAT16.mlmodelc
#
# Upstream Model & License Notice:
#   Model  : SAM 2.1 Tiny Core ML (apple/coreml-sam2.1-tiny)
#   Origin : facebook/sam2.1-hiera-tiny (FAIR / Meta)
#   License: Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DEST_DIR="${DUSTGONE_MODELS_DIR:-${HOME}/Library/Application Support/DustGone/Models}"
PYTHON_BIN="${DUSTGONE_PYTHON:-${REPO_ROOT}/.v3-venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    if command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="$(command -v python3)"
    fi
fi

SAM2_REPO_ID="apple/coreml-sam2.1-tiny"
SAM2_COMPONENTS=(
    "SAM2_1TinyImageEncoderFLOAT16"
    "SAM2_1TinyPromptEncoderFLOAT16"
    "SAM2_1TinyMaskDecoderFLOAT16"
)

REBUILD=0
VERIFY_ONLY=0
ACCEPT_NOTICE=0
KEEP_MLPACKAGE=0

usage() {
    cat <<'EOF'
Usage: install_v3_models.sh [options]

Options:
  --dest DIR         Install directory (default: ~/Library/Application Support/DustGone/Models)
  --rebuild          Force re-download and re-compile SAM 2.1 Tiny models
  --verify-only      Verify installed SAM2_1Tiny .mlmodelc SHA-256 manifests and Core ML load
  --keep-mlpackage   Keep downloaded .mlpackage intermediates after compiling .mlmodelc
  --yes              Non-interactive acknowledgement of Apache-2.0 model notice
  -h, --help         Show this help message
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
        --keep-mlpackage)
            KEEP_MLPACKAGE=1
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

compute_dir_sha256_manifest() {
    local target_dir="$1"
    (cd "${target_dir}" && find . -type f ! -name '.DS_Store' ! -name '*.sha256' | LC_ALL=C sort | xargs shasum -a 256)
}

run_swift_mlcomputeplan_verify() {
    local sam2_dir="$1"
    local tmp_dir
    tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/dustgone_sam2_verify.XXXXXX")"
    local tmp_swift="${tmp_dir}/verify.swift"
    local tmp_bin="${tmp_dir}/verify_bin"
    trap 'rm -rf "'"${tmp_dir}"'"' RETURN

    cat > "${tmp_swift}" <<'SWIFT'
import Foundation
import CoreML

func dataTypeName(_ dt: MLMultiArrayDataType) -> String {
    switch dt {
    case .float16: return "Float16"
    case .float32: return "Float32"
    case .float64: return "Float64"
    case .int32: return "Int32"
    case .int8: return "Int8"
    @unknown default: return "raw(\(dt.rawValue))"
    }
}

func formatFeature(_ name: String, _ d: MLFeatureDescription) -> String {
    if let mc = d.multiArrayConstraint {
        return "\(name):\(dataTypeName(mc.dataType))\(mc.shape)"
    } else if let ic = d.imageConstraint {
        return "\(name):Image(\(ic.pixelsWide)x\(ic.pixelsHigh),fmt=\(ic.pixelFormatType))"
    }
    return "\(name):type(\(d.type.rawValue))"
}

@main
struct VerifySAM2 {
    static func main() async {
        let dir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        let names = [
            "SAM2_1TinyImageEncoderFLOAT16.mlmodelc",
            "SAM2_1TinyPromptEncoderFLOAT16.mlmodelc",
            "SAM2_1TinyMaskDecoderFLOAT16.mlmodelc",
        ]
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all

        for name in names {
            let url = dir.appendingPathComponent(name, isDirectory: true)
            do {
                let model = try MLModel(contentsOf: url, configuration: cfg)
                let desc = model.modelDescription
                let ins = desc.inputDescriptionsByName.keys.sorted().map { k in
                    formatFeature(k, desc.inputDescriptionsByName[k]!)
                }.joined(separator: ", ")
                let outs = desc.outputDescriptionsByName.keys.sorted().map { k in
                    formatFeature(k, desc.outputDescriptionsByName[k]!)
                }.joined(separator: ", ")

                var totalOps = 0
                var aneOps = 0
                var gpuOps = 0
                var cpuOps = 0
                if #available(macOS 15.0, *) {
                    let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
                    if case .program(let program) = plan.modelStructure,
                       let mainFn = program.functions["main"] {
                        for op in mainFn.block.operations {
                            totalOps += 1
                            if let usage = plan.deviceUsage(for: op) {
                                let dev = String(describing: usage.preferred)
                                if dev.contains("NeuralEngine") {
                                    aneOps += 1
                                } else if dev.contains("GPU") {
                                    gpuOps += 1
                                } else {
                                    cpuOps += 1
                                }
                            }
                        }
                    }
                }
                let anePct = totalOps > 0 ? (Double(aneOps) * 100.0 / Double(totalOps)) : 0.0
                print(String(format: "[OK] %@ | ops=%d ANE=%d (%.1f%%) GPU=%d CPU=%d", name, totalOps, aneOps, anePct, gpuOps, cpuOps))
                print("     inputs : \(ins)")
                print("     outputs: \(outs)")
            } catch {
                fputs("[FAIL] \(name): \(error)\n", stderr)
                exit(1)
            }
        }
    }
}
SWIFT

    swiftc -parse-as-library "${tmp_swift}" -o "${tmp_bin}"
    "${tmp_bin}" "${sam2_dir}"
}

SAM2_DIR="${DEST_DIR}/SAM2_1Tiny"

if [[ "${VERIFY_ONLY}" -eq 1 ]]; then
    if [[ ! -d "${SAM2_DIR}" || ! -f "${SAM2_DIR}/SAM2_1Tiny.mlmodelc.sha256" ]]; then
        echo "ERROR: SAM2_1Tiny or SHA-256 manifest missing in ${SAM2_DIR}" >&2
        exit 1
    fi
    (cd "${SAM2_DIR}" && shasum -a 256 -c "SAM2_1Tiny.mlmodelc.sha256" >/dev/null)
    echo "Verified SAM2_1Tiny SHA-256 manifest."
    run_swift_mlcomputeplan_verify "${SAM2_DIR}"
    exit 0
fi

cat <<'EOF'
========================================================================
DustGone v0.3.0 Core ML Model Installer (SAM 2.1 Tiny)
========================================================================
Installs Apple Core ML SAM 2.1 Tiny (ImageEncoder, PromptEncoder, MaskDecoder)
compiled to .mlmodelc (~80 MB) into:
  ~/Library/Application Support/DustGone/Models/SAM2_1Tiny/

Notice: apple/coreml-sam2.1-tiny is licensed under the Apache License, Version 2.0.
========================================================================
EOF

if [[ "${ACCEPT_NOTICE}" -ne 1 && -t 0 ]]; then
    read -r -p "Proceed with installation to '${SAM2_DIR}'? [y/N] " reply
    case "${reply}" in
        [yY]|[yY][eE][sS]) ;;
        *) echo "Cancelled."; exit 1 ;;
    esac
fi

mkdir -p "${SAM2_DIR}"
ABS_SAM2_DIR="$(cd "${SAM2_DIR}" && pwd)"

NEED_BUILD=0
if [[ "${REBUILD}" -eq 1 ]]; then
    NEED_BUILD=1
else
    for comp in "${SAM2_COMPONENTS[@]}"; do
        if [[ ! -d "${ABS_SAM2_DIR}/${comp}.mlmodelc" ]]; then
            NEED_BUILD=1
            break
        fi
    done
fi

if [[ "${NEED_BUILD}" -eq 1 ]]; then
    TMP_DL_DIR="${ABS_SAM2_DIR}/.download_tmp"
    rm -rf "${TMP_DL_DIR}"
    mkdir -p "${TMP_DL_DIR}"

    echo "Downloading ${SAM2_REPO_ID} via huggingface_hub..."
    "${PYTHON_BIN}" - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="${SAM2_REPO_ID}",
    local_dir="${TMP_DL_DIR}",
    allow_patterns=["*.mlpackage/*", "README.md"],
)
PY

    for comp in "${SAM2_COMPONENTS[@]}"; do
        pkg="${TMP_DL_DIR}/${comp}.mlpackage"
        if [[ ! -d "${pkg}" ]]; then
            echo "ERROR: Expected mlpackage missing: ${pkg}" >&2
            exit 1
        fi
        rm -rf "${ABS_SAM2_DIR}/${comp}.mlmodelc"
        echo "Compiling ${comp}.mlpackage -> ${comp}.mlmodelc ..."
        xcrun coremlcompiler compile "${pkg}" "${ABS_SAM2_DIR}"
        if [[ "${KEEP_MLPACKAGE}" -eq 1 ]]; then
            rm -rf "${ABS_SAM2_DIR}/${comp}.mlpackage"
            mv "${pkg}" "${ABS_SAM2_DIR}/${comp}.mlpackage"
        fi
    done

    if [[ -f "${TMP_DL_DIR}/README.md" ]]; then
        cp "${TMP_DL_DIR}/README.md" "${ABS_SAM2_DIR}/UPSTREAM_README.md"
    fi
    rm -rf "${TMP_DL_DIR}"
fi

cat > "${ABS_SAM2_DIR}/APACHE-2.0-SAM2-NOTICE.txt" <<EOF
SAM 2.1 Tiny Core ML (apple/coreml-sam2.1-tiny)
Upstream Repository : https://huggingface.co/${SAM2_REPO_ID}
Paper / Origin      : facebook/sam2.1-hiera-tiny (arXiv:2408.00714)
License             : Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

Compiled Components (.mlmodelc, FLOAT16):
  - SAM2_1TinyImageEncoderFLOAT16.mlmodelc
  - SAM2_1TinyPromptEncoderFLOAT16.mlmodelc
  - SAM2_1TinyMaskDecoderFLOAT16.mlmodelc
EOF

echo "Verifying compiled .mlmodelc bundles with Swift MLModel + MLComputePlan..."
run_swift_mlcomputeplan_verify "${ABS_SAM2_DIR}"

# Compute SHA-256 manifest after verification and without any .mlpackage duplicates
if [[ "${KEEP_MLPACKAGE}" -eq 0 ]]; then
    for comp in "${SAM2_COMPONENTS[@]}"; do
        rm -rf "${ABS_SAM2_DIR}/${comp}.mlpackage"
    done
fi

compute_dir_sha256_manifest "${ABS_SAM2_DIR}" > "${ABS_SAM2_DIR}/SAM2_1Tiny.mlmodelc.sha256"
(cd "${ABS_SAM2_DIR}" && shasum -a 256 -c "SAM2_1Tiny.mlmodelc.sha256" >/dev/null)

echo "Installed and verified SAM 2.1 Tiny at: ${ABS_SAM2_DIR}"
du -sh "${ABS_SAM2_DIR}"
