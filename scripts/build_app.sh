#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/6] Building DustGoneApp and dustgone CLI in Release mode..."
swift build -j 3 -c release --product DustGoneApp
swift build -j 3 -c release --product dustgone

BIN_DIR="$(swift build -c release --show-bin-path)"
APP_BIN="$BIN_DIR/DustGoneApp"
CLI_BIN="$BIN_DIR/dustgone"

if [[ ! -x "$APP_BIN" ]]; then
    echo "error: Release DustGoneApp binary not found at $APP_BIN" >&2
    exit 1
fi
if [[ ! -x "$CLI_BIN" ]]; then
    echo "error: Release dustgone binary not found at $CLI_BIN" >&2
    exit 1
fi

APP_OUT_DIR="$ROOT_DIR/build/Release"
APP_BUNDLE="$APP_OUT_DIR/DustGone.app"
CONTENTS_DIR="$APP_BUNDLE/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
HELPERS_DIR="$CONTENTS_DIR/Helpers"
RESOURCES_DIR="$CONTENTS_DIR/Resources"

echo "[2/6] Assembling DustGone.app bundle at $APP_BUNDLE..."
rm -rf "$APP_BUNDLE"
mkdir -p "$MACOS_DIR" "$HELPERS_DIR" "$RESOURCES_DIR"

cp -f "$APP_BIN" "$MACOS_DIR/DustGone"
cp -f "$CLI_BIN" "$HELPERS_DIR/dustgone"
chmod +x "$MACOS_DIR/DustGone" "$HELPERS_DIR/dustgone"

cp -f "$ROOT_DIR/Sources/DustGoneApp/Resources/Info.plist" "$CONTENTS_DIR/Info.plist"
printf "APPL????" > "$CONTENTS_DIR/PkgInfo"

echo "[3/6] Copying localization, SwiftPM resource bundles, and compiling/bundling CoreML ANE models..."
cp -R "$ROOT_DIR/Sources/DustGoneApp/Resources/en.lproj" "$RESOURCES_DIR/"
cp -R "$ROOT_DIR/Sources/DustGoneApp/Resources/ru.lproj" "$RESOURCES_DIR/"

if [[ -d "$BIN_DIR/DustGone_DustGoneApp.bundle" ]]; then
    cp -R "$BIN_DIR/DustGone_DustGoneApp.bundle" "$RESOURCES_DIR/"
fi

MLPACKAGE_SRC="$ROOT_DIR/Sources/DustGoneCore/Resources/DustClassifierANE.mlpackage"
if [[ -d "$MLPACKAGE_SRC" ]]; then
    xcrun coremlcompiler compile "$MLPACKAGE_SRC" "$RESOURCES_DIR"
fi

DUSTSEG_PKG="$ROOT_DIR/build/models/DustSegANE.mlpackage"
DUSTSEG_BUILD_C="$ROOT_DIR/build/models/DustSegANE.mlmodelc"
DUSTSEG_APPSUPPORT_C="${HOME}/Library/Application Support/DustGone/Models/DustSegANE.mlmodelc"
if [[ -d "$DUSTSEG_PKG" ]]; then
    xcrun coremlcompiler compile "$DUSTSEG_PKG" "$RESOURCES_DIR"
elif [[ -d "$DUSTSEG_BUILD_C" ]]; then
    cp -R "$DUSTSEG_BUILD_C" "$RESOURCES_DIR/DustSegANE.mlmodelc"
elif [[ -d "$DUSTSEG_APPSUPPORT_C" ]]; then
    cp -R "$DUSTSEG_APPSUPPORT_C" "$RESOURCES_DIR/DustSegANE.mlmodelc"
else
    echo "warning: DustSegANE model not found; standalone .app will run purely in 100% Apache-2.0 classicalPhysics + DustClassifierANE mode. Run ./scripts/download_models.sh to install DustSegANE (CC BY-NC-SA 4.0)." >&2
fi

if [[ -d "$BIN_DIR/DustGone_DustGoneCore.bundle" ]]; then
    cp -R "$BIN_DIR/DustGone_DustGoneCore.bundle" "$RESOURCES_DIR/"
    CORE_BUNDLE_RES="$RESOURCES_DIR/DustGone_DustGoneCore.bundle/Contents/Resources"
    if [[ -d "$RESOURCES_DIR/DustClassifierANE.mlmodelc" && -d "$CORE_BUNDLE_RES" ]]; then
        rm -rf "$CORE_BUNDLE_RES/DustClassifierANE.mlpackage"
        cp -R "$RESOURCES_DIR/DustClassifierANE.mlmodelc" "$CORE_BUNDLE_RES/"
    fi
    if [[ -d "$RESOURCES_DIR/DustSegANE.mlmodelc" && -d "$CORE_BUNDLE_RES" ]]; then
        rm -rf "$CORE_BUNDLE_RES/DustSegANE.mlmodelc" "$CORE_BUNDLE_RES/DustSegANE.mlpackage"
        cp -R "$RESOURCES_DIR/DustSegANE.mlmodelc" "$CORE_BUNDLE_RES/"
    fi
    # Allow Contents/Helpers/dustgone to resolve SwiftPM Bundle.module without fatalError
    ln -s ../Resources/DustGone_DustGoneCore.bundle "$HELPERS_DIR/DustGone_DustGoneCore.bundle"
fi

# Explicitly ensure MicroInpaintANE.mlmodelc stays unbundled (Wave 2 A/B showed PatchMatch v2 outperforms it)
rm -rf "$RESOURCES_DIR"/MicroInpaintANE* "$RESOURCES_DIR"/DustGone_DustGoneCore.bundle/Contents/Resources/MicroInpaintANE*
echo "    Bundled ANE models: DustSegANE.mlmodelc + DustClassifierANE.mlmodelc (MicroInpaintANE excluded)."

echo "[4/6] Generating AppIcon.icns via CoreGraphics + sips + iconutil..."
ICON_TMP="$(mktemp -d)"
trap 'rm -rf "$ICON_TMP"' EXIT
ICONSET_DIR="$ICON_TMP/AppIcon.iconset"
BASE_PNG="$ICON_TMP/AppIcon_1024.png"
mkdir -p "$ICONSET_DIR"

swift - "$BASE_PNG" <<'SWIFT'
import AppKit
import CoreGraphics
import Foundation

let outPath = CommandLine.arguments[1]
let size = 1024
let cs = CGColorSpace(name: CGColorSpace.sRGB)!
guard let ctx = CGContext(
    data: nil,
    width: size,
    height: size,
    bitsPerComponent: 8,
    bytesPerRow: size * 4,
    space: cs,
    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
) else { exit(1) }

let rect = CGRect(x: 0, y: 0, width: size, height: size)
let squircle = CGPath(roundedRect: rect.insetBy(dx: 72, dy: 72), cornerWidth: 196, cornerHeight: 196, transform: nil)

ctx.saveGState()
ctx.addPath(squircle)
ctx.clip()

let gradColors = [
    CGColor(srgbRed: 0.10, green: 0.14, blue: 0.22, alpha: 1.0),
    CGColor(srgbRed: 0.06, green: 0.08, blue: 0.13, alpha: 1.0)
] as CFArray
if let grad = CGGradient(colorsSpace: cs, colors: gradColors, locations: [0.0, 1.0]) {
    ctx.drawLinearGradient(grad, start: CGPoint(x: 0, y: 1024), end: CGPoint(x: 1024, y: 0), options: [])
}

// Studio lens / ring motif
let center = CGPoint(x: 512, y: 512)
ctx.setStrokeColor(CGColor(srgbRed: 0.32, green: 0.72, blue: 1.0, alpha: 0.35))
ctx.setLineWidth(14)
ctx.strokeEllipse(in: CGRect(x: 212, y: 212, width: 600, height: 600))

ctx.setStrokeColor(CGColor(srgbRed: 0.92, green: 0.96, blue: 1.0, alpha: 0.85))
ctx.setLineWidth(24)
ctx.strokeEllipse(in: CGRect(x: 272, y: 272, width: 480, height: 480))

// Clean sparkle star inside lens
func drawSparkle(cx: CGFloat, cy: CGFloat, r: CGFloat, color: CGColor) {
    let p = CGMutablePath()
    p.move(to: CGPoint(x: cx, y: cy + r))
    p.addQuadCurve(to: CGPoint(x: cx + r, y: cy), control: CGPoint(x: cx + r * 0.18, y: cy + r * 0.18))
    p.addQuadCurve(to: CGPoint(x: cx, y: cy - r), control: CGPoint(x: cx + r * 0.18, y: cy - r * 0.18))
    p.addQuadCurve(to: CGPoint(x: cx - r, y: cy), control: CGPoint(x: cx - r * 0.18, y: cy - r * 0.18))
    p.addQuadCurve(to: CGPoint(x: cx, y: cy + r), control: CGPoint(x: cx - r * 0.18, y: cy + r * 0.18))
    p.closeSubpath()
    ctx.setFillColor(color)
    ctx.addPath(p)
    ctx.fillPath()
}

drawSparkle(cx: 500, cy: 500, r: 150, color: CGColor(srgbRed: 0.38, green: 0.82, blue: 1.0, alpha: 1.0))
drawSparkle(cx: 650, cy: 645, r: 58, color: CGColor(srgbRed: 1.0, green: 0.76, blue: 0.25, alpha: 1.0))
drawSparkle(cx: 365, cy: 365, r: 36, color: CGColor(srgbRed: 0.95, green: 0.98, blue: 1.0, alpha: 0.92))
ctx.restoreGState()

guard let cgImg = ctx.makeImage() else { exit(1) }
let rep = NSBitmapImageRep(cgImage: cgImg)
guard let pngData = rep.representation(using: .png, properties: [:]) else { exit(1) }
try pngData.write(to: URL(fileURLWithPath: outPath))
SWIFT

sips -z 16 16     "$BASE_PNG" --out "$ICONSET_DIR/icon_16x16.png" >/dev/null
sips -z 32 32     "$BASE_PNG" --out "$ICONSET_DIR/icon_16x16@2x.png" >/dev/null
sips -z 32 32     "$BASE_PNG" --out "$ICONSET_DIR/icon_32x32.png" >/dev/null
sips -z 64 64     "$BASE_PNG" --out "$ICONSET_DIR/icon_32x32@2x.png" >/dev/null
sips -z 128 128   "$BASE_PNG" --out "$ICONSET_DIR/icon_128x128.png" >/dev/null
sips -z 256 256   "$BASE_PNG" --out "$ICONSET_DIR/icon_128x128@2x.png" >/dev/null
sips -z 256 256   "$BASE_PNG" --out "$ICONSET_DIR/icon_256x256.png" >/dev/null
sips -z 512 512   "$BASE_PNG" --out "$ICONSET_DIR/icon_256x256@2x.png" >/dev/null
sips -z 512 512   "$BASE_PNG" --out "$ICONSET_DIR/icon_512x512.png" >/dev/null
sips -z 1024 1024 "$BASE_PNG" --out "$ICONSET_DIR/icon_512x512@2x.png" >/dev/null

iconutil -c icns "$ICONSET_DIR" -o "$RESOURCES_DIR/AppIcon.icns"

echo "[5/6] Signing DustGone.app ad-hoc..."
codesign --force --deep --sign - "$APP_BUNDLE"

echo "[6/6] Verifying signature..."
codesign --verify --deep --strict "$APP_BUNDLE"

echo "Built and signed: $APP_BUNDLE"
