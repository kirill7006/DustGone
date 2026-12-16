#!/usr/bin/env bash
# package_release.sh
# Packages DustGone.app and standalone DustSegANE v0.6.0 weights into build/dist/
# with SHA256SUMS.txt and GitHub-ready RELEASE_NOTES markdown.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

DO_BUILD=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --build)
            DO_BUILD=1
            shift
            ;;
        -h|--help)
            echo "Usage: $(basename "$0") [--build]"
            echo "  --build   Run ./scripts/build_app.sh before packaging"
            exit 0
            ;;
        *)
            echo "error: unknown option '$1'" >&2
            exit 2
            ;;
    esac
done

if [[ "${DO_BUILD}" -eq 1 ]]; then
    ./scripts/build_app.sh
fi

APP_BUNDLE="${ROOT_DIR}/build/Release/DustGone.app"
INFO_PLIST="${APP_BUNDLE}/Contents/Info.plist"
DUSTSEG_BUNDLE="${APP_BUNDLE}/Contents/Resources/DustSegANE.mlmodelc"
EXPECTED_WEIGHTS_SHA256="cab5403c3f1203299c236713efa86fa3e47cd9498ff1296df9a30e85a5352651"

if [[ ! -d "${APP_BUNDLE}" || ! -f "${INFO_PLIST}" ]]; then
    echo "error: Release app bundle not found at ${APP_BUNDLE}. Run ./scripts/build_app.sh or pass --build." >&2
    exit 1
fi

echo "[package_release] Verifying ad-hoc code signature & Info.plist..."
plutil -lint "${INFO_PLIST}" >/dev/null
codesign --verify --deep --strict "${APP_BUNDLE}"

VERSION="$(defaults read "${INFO_PLIST}" CFBundleShortVersionString)"
BUILD_NUM="$(defaults read "${INFO_PLIST}" CFBundleVersion)"

if [[ ! -f "${DUSTSEG_BUNDLE}/weights/weight.bin" ]]; then
    echo "error: ${DUSTSEG_BUNDLE}/weights/weight.bin not found in Release app bundle." >&2
    exit 1
fi
ACTUAL_WEIGHTS_SHA256="$(shasum -a 256 "${DUSTSEG_BUNDLE}/weights/weight.bin" | awk '{print $1}')"
if [[ "${ACTUAL_WEIGHTS_SHA256}" != "${EXPECTED_WEIGHTS_SHA256}" ]]; then
    echo "error: bundled DustSegANE weight.bin SHA-256 mismatch: ${ACTUAL_WEIGHTS_SHA256}" >&2
    exit 1
fi

DIST_DIR="${ROOT_DIR}/build/dist"
rm -rf "${DIST_DIR}"
mkdir -p "${DIST_DIR}"

APP_ZIP="DustGone-v${VERSION}-macos-arm64.zip"
MODEL_ZIP="DustSegANE-v0.6.0-mlmodelc.zip"

echo "[package_release] Creating ${APP_ZIP} via ditto..."
ditto -c -k --sequesterRsrc --keepParent "${APP_BUNDLE}" "${DIST_DIR}/${APP_ZIP}"

echo "[package_release] Creating ${MODEL_ZIP} via ditto..."
ditto -c -k --sequesterRsrc --keepParent "${DUSTSEG_BUNDLE}" "${DIST_DIR}/${MODEL_ZIP}"

(
    cd "${DIST_DIR}"
    shasum -a 256 "${APP_ZIP}" "${MODEL_ZIP}" > SHA256SUMS.txt
)

APP_SHA256="$(awk -v f="${APP_ZIP}" '$2 == f {print $1}' "${DIST_DIR}/SHA256SUMS.txt")"
MODEL_SHA256="$(awk -v f="${MODEL_ZIP}" '$2 == f {print $1}' "${DIST_DIR}/SHA256SUMS.txt")"
APP_SIZE="$(du -sh "${DIST_DIR}/${APP_ZIP}" | awk '{print $1}')"
MODEL_SIZE="$(du -sh "${DIST_DIR}/${MODEL_ZIP}" | awk '{print $1}')"

cat > "${DIST_DIR}/RELEASE_NOTES_v${VERSION}.md" <<EOF
# DustGone v${VERSION} (Build ${BUILD_NUM}) — Apple Silicon macOS 15+

Native 16-bit product & macro photography dust, lint, hair, and smudge removal utility built strictly on Apple frameworks (\`ImageIO\`, \`CoreGraphics\`, \`ColorSync\`, \`Accelerate\`, \`Metal\`, \`CoreML\`, \`Vision\`, \`AppKit\`, \`SwiftUI\`) with bit-exact background invariance (\`outsideMaskDiffCount == 0\`).

## Downloads

| Artifact | Size | License | SHA-256 |
| :--- | :---: | :--- | :--- |
| \`${APP_ZIP}\` | ${APP_SIZE} | App/Code \`Apache-2.0\` + bundled \`DustSegANE\` \`CC BY-NC-SA 4.0\` | \`${APP_SHA256}\` |
| \`${MODEL_ZIP}\` | ${MODEL_SIZE} | \`CC BY-NC-SA 4.0\` (Non-Commercial standalone Core ML bundle) | \`${MODEL_SHA256}\` |

## Installation (macOS Gatekeeper Note)

This release bundle is **ad-hoc signed** (\`codesign --force --deep --sign -\`) without a paid Apple Developer ID certificate or notarization:

1. Unzip \`${APP_ZIP}\` and move \`DustGone.app\` to \`/Applications/\`.
2. Clear the macOS download quarantine attribute before first launch:
   \`\`\`bash
   xattr -cr /Applications/DustGone.app
   \`\`\`
3. Open \`DustGone.app\` (or CLI: \`/Applications/DustGone.app/Contents/Helpers/dustgone --help\`).

## Split Licensing & Commercial Use

- **Source Code, CLI, \`DustClassifierANE\`, and CC0 test photos:** **Apache License 2.0** (\`LICENSE\`).
- **Pretrained \`DustSegANE v0.6.0\` weights:** **CC BY-NC-SA 4.0** (\`MODEL_LICENSE.md\`) because training incorporated MVTec AD and VisA non-commercial tiles.
- **Pure Apache-2.0 / Commercial Usage:** Omit \`DustSegANE.mlmodelc\` (when building from source) or remove \`DustGone.app/Contents/Resources/DustSegANE.mlmodelc\` (and \`DustGone_DustGoneCore.bundle/Contents/Resources/DustSegANE.mlmodelc\`) to run purely on Apache-2.0 \`classicalPhysics\` + \`DustClassifierANE\`.
EOF

echo "[package_release] Done:"
ls -lh "${DIST_DIR}"
cat "${DIST_DIR}/SHA256SUMS.txt"
