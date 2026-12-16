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
APP_SIZE="$(ls -lh "${DIST_DIR}/${APP_ZIP}" | awk '{print $5}')"
MODEL_SIZE="$(ls -lh "${DIST_DIR}/${MODEL_ZIP}" | awk '{print $5}')"

cat > "${DIST_DIR}/RELEASE_NOTES_v${VERSION}.md" <<EOF
# DustGone v${VERSION} (Build ${BUILD_NUM}) — Apple Silicon macOS 15+

Native 16-bit product & macro photography dust, lint, hair, and smudge removal utility built strictly on Apple frameworks (\`ImageIO\`, \`CoreGraphics\`, \`ColorSync\`, \`Accelerate\`, \`Metal\`, \`CoreML\`, \`Vision\`, \`AppKit\`, \`SwiftUI\`) with bit-exact background invariance (\`outsideMaskDiffCount == 0\`).

> **Русская версия описания ниже / Russian release notes below.**

## Highlights (EN)

- **Left-Gallery "Clean Unprocessed":** Pre-clean only unprepared gallery items cleanly from the left sidebar with per-row badges and cancel support.
- **Ephemeral \`SparseDelta16\` Session Cache & Zero-Recompute Export:** Instant preview switching and fast batch export (LZFSE pixel deltas, 1.5 GB LRU cap, automatically deleted on quit) with 0 outside-mask diffs.
- **Zero-Quality-Loss Speedups:** Parallelized multi-scale detection & protection shields (\`-10.8%\` warm 24 MP runtime, \`-12.3%\` batch runtime) + actor re-entrancy hardening.

## Downloads / Файлы для скачивания

| Artifact | Size | License | SHA-256 |
| :--- | :---: | :--- | :--- |
| \`${APP_ZIP}\` | ${APP_SIZE} | App/Code \`Apache-2.0\` + bundled \`DustSegANE\` \`CC BY-NC-SA 4.0\` | \`${APP_SHA256}\` |
| \`${MODEL_ZIP}\` | ${MODEL_SIZE} | \`CC BY-NC-SA 4.0\` (Non-Commercial standalone Core ML bundle for source builds) | \`${MODEL_SHA256}\` |

## Installation / Установка (macOS Gatekeeper Note)

This release bundle is **ad-hoc signed** (\`codesign --force --deep --sign -\`) without a paid Apple Developer ID certificate or Apple notarization.
Релиз подписан локальной **ad-hoc** подписью без платного сертификата Apple Developer ID.

1. Unzip \`${APP_ZIP}\` and move \`DustGone.app\` to \`/Applications/\`.
   Распакуйте \`${APP_ZIP}\` и перенесите \`DustGone.app\` в \`/Applications/\`.
2. Clear the macOS download quarantine attribute once before first launch / Снимите карантин macOS перед первым запуском:
   \`\`\`bash
   xattr -cr /Applications/DustGone.app
   \`\`\`
3. Open \`DustGone.app\` (or CLI: \`/Applications/DustGone.app/Contents/Helpers/dustgone --help\`).

---

## Что нового в v${VERSION} (RU)

- **Предочистка галереи («Очистить необработанные»):** в левую панель добавлена кнопка последовательной подготовки только ещё не обработанных фото со статусами и отменой.
- **Эфемерный сессионный кэш \`SparseDelta16\`:** мгновенное переключение между обработанными кадрами и пакетный экспорт без повторного пересчёта (сжатие LZFSE, лимит 1.5 ГБ LRU, автоочистка при выходе из приложения, \`0\` отличий вне маски).
- **Ускорение без потери качества и защита от гонок:** оптимизированы многомасштабные детекторы и защитные карты (\`-10.8%\` на 24 Мп кадре, \`-12.3%\` на пакете из 13 фото) и усилена потокобезопасность \`RetouchSession\`.

## Split Licensing / Раздельное лицензирование

- **Source Code, CLI, \`DustClassifierANE\`, and CC0 samples:** **Apache License 2.0** (\`LICENSE\`).
- **Pretrained \`DustSegANE v0.6.0\` weights:** **CC BY-NC-SA 4.0** (\`MODEL_LICENSE.md\`, Non-Commercial).
- **Commercial / Pure Apache-2.0 Usage:** Omit \`DustSegANE.mlmodelc\` when building from source or remove \`DustGone.app/Contents/Resources/DustSegANE.mlmodelc\` (and \`DustGone_DustGoneCore.bundle/Contents/Resources/DustSegANE.mlmodelc\`) to run strictly in Apache-2.0 \`classicalPhysics\` + \`DustClassifierANE\` mode.
EOF

echo "[package_release] Done:"
ls -lh "${DIST_DIR}"
cat "${DIST_DIR}/SHA256SUMS.txt"
