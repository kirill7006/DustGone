# DustGone MCP Server Integration Guide (Codex & Antigravity)

DustGone includes a lightweight, local-only **Model Context Protocol (MCP)** server (`dustgone mcp`) operating over **stdio JSON-RPC 2.0** (`protocolVersion: "2024-11-05"`).

**No global daemon or system-wide registration is required.** You can point Codex or Antigravity directly at the `dustgone` binary inside the installed app bundle or local build output, either globally or per-project.

---

## 1. Binary Paths

Choose the binary path that matches your installation:

- **Installed Application Bundle (recommended):**
  `/Applications/DustGone.app/Contents/MacOS/dustgone`
- **Local Release App Build (from source checkout):**
  `./build/Release/DustGone.app/Contents/MacOS/dustgone`
- **SwiftPM CLI Build (from source checkout):**
  `./.build/release/dustgone` (or `./.build/debug/dustgone` after `make cli`)

> Make sure the binary is executable and verify it locally with:
> ```bash
> /Applications/DustGone.app/Contents/MacOS/dustgone doctor --json
> ```

---

## 2. Configuration Snippets

### Antigravity (`mcp_config.json`)

Add `dustgone` to your Antigravity MCP configuration (workspace or user `mcp_config.json`):

```json
{
  "mcpServers": {
    "dustgone": {
      "command": "/Applications/DustGone.app/Contents/MacOS/dustgone",
      "args": ["mcp"]
    }
  }
}
```

If running from a local repository build instead of `/Applications`:

```json
{
  "mcpServers": {
    "dustgone": {
      "command": "./build/Release/DustGone.app/Contents/MacOS/dustgone",
      "args": ["mcp"]
    }
  }
}
```

### Codex (`config.toml`)

Add `dustgone` to your project `.codex/config.toml` or `~/.codex/config.toml`:

```toml
[mcp_servers.dustgone]
command = "/Applications/DustGone.app/Contents/MacOS/dustgone"
args = ["mcp"]
```

Or for a local Release build inside the repository:

```toml
[mcp_servers.dustgone]
command = "./build/Release/DustGone.app/Contents/MacOS/dustgone"
args = ["mcp"]
```

---

## 3. Available MCP Tools

`dustgone mcp` implements `initialize`, `ping`, `tools/list`, and `tools/call` with the following 5 tools calling `DustGoneCore` directly:

### `dustgone_analyze`
Analyze a 16-bit or 8-bit image for dust, hairs/lint, and smudges without modifying any files on disk.

- **Arguments:**
  - `path` *(string, required)* — Absolute path to input image.
  - `profile` *(string, optional)* — Material profile: `mattePlastic`, `glossyPlastic`, `metal`, `brushedMetal`, `fdmPrint`, `complexTexture`, `custom` (default: `mattePlastic`).
  - `mode` *(string, optional)* — Processing mode: `automatic`, `semiAutomatic`, `manual` (default: `automatic`).
- **Returns:** JSON summary with dimensions, `sourceBitDepth`, candidate counts (`confirmedCount`, `uncertainCount`, `brightDustCount`, `darkDustCount`, `hairOrLintCount`, `smudgeCount`), `totalDetectedPixels`, and per-candidate metadata (`bounds`, `confidence`, `area`, `recommendedAlgorithm`).

### `dustgone_clean`
Detect and non-destructively clean dust, lint, and hairs from a single image, preserving 16-bit depth, embedded ICC profile, and metadata.

- **Arguments:**
  - `inputPath` *(string, required)* — Absolute path to source image.
  - `outputPath` *(string, optional)* — Non-destructive output file path. If omitted (and `dryRun` is `false`), writes `<stem>_cleaned.<ext>` alongside the input.
  - `profile` *(string, optional)* — Material profile (default: `mattePlastic`).
  - `mode` *(string, optional)* — Processing mode (default: `automatic`).
  - `algorithm` *(string, optional)* — Override restoration algorithm: `adaptive`, `harmonic`, `directional`, `telea`, `navierStokes`, `patchTexture`, `lamaCoreML`.
  - `allowML` *(boolean, optional)* — Allow optional Core ML `LaMaFP32.mlmodelc` when installed (default: `false`).
  - `format` *(string, optional)* — Output format: `tiff-lzw`, `tiff-uncompressed`, `tiff-packbits`, `png`, `jpeg`.
  - `dryRun` *(boolean, optional)* — Run detection and in-memory restoration without writing an output file (default: `false`).
- **Returns:** JSON summary (`outputPath`, `sourceBitDepth`, `detectedCount`, `appliedCount`, `changedPixelCount`, `usedLaMa`, `elapsedSeconds`).

### `dustgone_batch`
Process a directory or explicit list of images with adaptive bounded concurrency (`ResourceGovernor`) and automatic Core ML memory unloading on completion.

- **Arguments:**
  - `outputDir` *(string, required)* — Destination directory for cleaned files (`<stem>_cleaned.<ext>`).
  - `inputDir` *(string, optional)* — Directory of supported images (`.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`).
  - `inputPaths` *(string[], optional)* — Explicit array of input file paths (provide `inputDir` and/or `inputPaths`).
  - `profile`, `mode`, `algorithm`, `allowML`, `format` *(optional)* — Same options as `dustgone_clean` (default `format`: `tiff-lzw`).
  - `concurrency` *(integer, optional)* — Maximum concurrent workers (bounded automatically under memory/thermal pressure).
  - `dryRun` *(boolean, optional)* — Analyze/simulate without writing files (default: `false`).
- **Returns:** `BatchSummary` JSON (`totalCount`, `completedCount`, `failedCount`, `cancelledCount`, `elapsedSeconds`, `peakFootprintBytes`, per-item `items`).

### `dustgone_profiles`
List all available `MaterialProfile` presets (`mattePlastic`, `glossyPlastic`, `metal`, `brushedMetal`, `fdmPrint`, `complexTexture`, `custom`) along with their tuned `RetouchSettings` defaults.

- **Arguments:** `{}` (none).

### `dustgone_verify_16bit`
Verify 16-bit depth preservation, embedded ICC profile byte equality, dimensions, color space equivalence, and bit-exact pixel preservation outside the defect mask.

- **Arguments:**
  - `originalPath` *(string, required)* — Path to original input image.
  - `exportedPath` *(string, required)* — Path to exported cleaned image.
  - `maskPath` *(string, optional)* — Optional path to defect mask image (pixels > 32767 in 16-bit or > 127 in 8-bit treated as masked).
- **Returns:** `ExportVerificationReport` JSON (`outsideMaskDiffCount`, `sourceBitDepth`, `exportedBitDepth`, `bitDepthMatch`, `iccProfileByteMatch`, `dimensionsMatch`, `colorSpaceEquivalent`, `passed`).

---

## 4. Security & Non-Destructive Guarantees

- **Zero network exposure:** `dustgone mcp` communicates strictly over local `stdin`/`stdout` JSON-RPC 2.0. No HTTP ports, background daemons, or telemetry are used.
- **No global registration required:** Remove the server entry from `mcp_config.json` or `config.toml` at any time to disconnect.
- **Source overwrite protection:** `PrecisionImageIO` resolves symlinks and standardizes paths before export, refusing any write where the destination equals the source (`cannotOverwriteSource`).
- **Safe dry-run inspection:** Both `dustgone_clean` and `dustgone_batch` support `dryRun: true` to inspect detection counts and runtime behavior before writing any files.
- **Bit-exact background invariance:** Pixels where `featherAlpha == 0` are never modified (`outsideMaskDiffCount == 0`), and `dustgone_verify_16bit` lets agents programmatically verify every export.
- **Bounded ML memory:** Optional Core ML `LaMaFP32` inference is opt-in (`allowML: true`), runs locally on Apple Silicon CPU/GPU, and automatically unloads on batch completion or after 30 seconds of inactivity.
