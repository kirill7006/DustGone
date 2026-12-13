#!/usr/bin/env bash
# run_benchmarks.sh
# Reproducible Release performance & footprint benchmark suite for DustGone.
# Runs sequentially to prevent memory contention on 16 GB Apple Silicon systems.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

WARM_RUNS=3
INCLUDE_BATCH=0
JSON_OUT=""

usage() {
    cat <<'EOF'
Usage: scripts/run_benchmarks.sh [options]

Options:
  --warm-runs N     Number of warm runs per resolution (default: 3)
  --include-batch   Also run 10 / 20 / 50 image batch throughput benchmarks
  --json-out PATH   Write structured JSON benchmark summary to PATH
  -h, --help        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --warm-runs)
            WARM_RUNS="$2"
            shift 2
            ;;
        --include-batch)
            INCLUDE_BATCH=1
            shift
            ;;
        --json-out)
            JSON_OUT="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

CLI_BIN="${DUSTGONE_CLI:-build/Release/DustGone.app/Contents/Helpers/dustgone}"
if [[ ! -x "${CLI_BIN}" ]]; then
    CLI_BIN=".build/release/dustgone"
fi
TESTGEN_BIN=".build/release/dustgone-testgen"
APP_BIN="build/Release/DustGone.app/Contents/MacOS/DustGone"
PERF_DIR="testdata/generated/perf"

if [[ ! -x "${CLI_BIN}" ]]; then
    echo "Building Release dustgone..."
    swift build -c release --product dustgone
fi

if [[ ! -x "${TESTGEN_BIN}" ]]; then
    echo "Building Release dustgone-testgen..."
    swift build -c release --product dustgone-testgen
fi

if [[ ! -f "${PERF_DIR}/perf_60MP_9504x6336/dirty_input.tiff" ]]; then
    echo "Generating 12/24/45/60 MP 16-bit TIFF benchmark frames..."
    "${TESTGEN_BIN}" --perf-resolutions --out "${PERF_DIR}"
fi

WORK_TMP="$(mktemp -d /tmp/dg_bench_XXXXXX)"
cleanup() {
    rm -rf "${WORK_TMP}"
}
trap cleanup EXIT

echo "=== 1. System & Idle Footprint ==="
"${CLI_BIN}" doctor --json > "${WORK_TMP}/doctor.json"

APP_IDLE_FOOTPRINT_MB="null"
if [[ -x "${APP_BIN}" ]]; then
    "${APP_BIN}" >/dev/null 2>&1 &
    APP_PID=$!
    sleep 2
    if kill -0 "${APP_PID}" 2>/dev/null; then
        APP_FP_LINE="$(/usr/bin/footprint "${APP_PID}" 2>/dev/null | grep -E "Footprint:" | head -n 1 || true)"
        APP_IDLE_FOOTPRINT_MB="$(python3 -c '
import re, sys
s = sys.argv[1]
m = re.search(r"Footprint:\s*([0-9.]+)\s*(MB|GB|KB)", s)
if not m:
    print("null")
else:
    v, u = float(m.group(1)), m.group(2)
    if u == "GB": v *= 1024.0
    elif u == "KB": v /= 1024.0
    print(f"{v:.2f}")
' "${APP_FP_LINE}")"
        kill "${APP_PID}" 2>/dev/null || true
        wait "${APP_PID}" 2>/dev/null || true
    fi
fi

echo "Idle DustGone.app footprint: ${APP_IDLE_FOOTPRINT_MB} MB"

# Format: label|path|profile
SCALING_SPECS=(
    "12MP|${PERF_DIR}/perf_12MP_4242x2828/dirty_input.tiff|brushedMetal"
    "24MP|${PERF_DIR}/perf_24MP_6000x4000/dirty_input.tiff|fdmPrint"
    "45MP|${PERF_DIR}/perf_45MP_8256x5504/dirty_input.tiff|metal"
    "60MP|${PERF_DIR}/perf_60MP_9504x6336/dirty_input.tiff|mattePlastic"
)

SCALING_RECORDS="${WORK_TMP}/scaling_records.jsonl"
: > "${SCALING_RECORDS}"

echo "=== 2. Resolution Scaling Benchmarks (Cold + ${WARM_RUNS} Warm Runs) ==="
for spec in "${SCALING_SPECS[@]}"; do
    IFS='|' read -r label img_path profile <<< "${spec}"
    echo "--- ${label} (${profile}): ${img_path} ---"

    # Analyze run (load + detect)
    /usr/bin/time -l "${CLI_BIN}" analyze "${img_path}" --profile "${profile}" --backend hybrid --auto-subject --auto-zones --json \
        > "${WORK_TMP}/${label}_analyze.json" 2> "${WORK_TMP}/${label}_analyze.time"

    # Cold clean run
    out_tiff="${WORK_TMP}/${label}_out.tiff"
    rm -f "${out_tiff}"
    /usr/bin/time -l "${CLI_BIN}" clean "${img_path}" --out "${out_tiff}" --profile "${profile}" --backend hybrid --auto-subject --auto-zones --json \
        > "${WORK_TMP}/${label}_cold.json" 2> "${WORK_TMP}/${label}_cold.time"
    rm -f "${out_tiff}"

    # Warm clean runs
    for w in $(seq 1 "${WARM_RUNS}"); do
        rm -f "${out_tiff}"
        /usr/bin/time -l "${CLI_BIN}" clean "${img_path}" --out "${out_tiff}" --profile "${profile}" --backend hybrid --auto-subject --auto-zones --json \
            > "${WORK_TMP}/${label}_warm_${w}.json" 2> "${WORK_TMP}/${label}_warm_${w}.time"
        rm -f "${out_tiff}"
    done

    python3 - "${label}" "${profile}" "${WORK_TMP}" "${WARM_RUNS}" >> "${SCALING_RECORDS}" <<'PY'
import json, math, os, re, sys

label, profile, tmp_dir, warm_n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])

def parse_time(path):
    txt = open(path).read()
    real_m = re.search(r"([0-9.]+)\s+real", txt)
    fp_m = re.search(r"([0-9]+)\s+peak memory footprint", txt)
    rss_m = re.search(r"([0-9]+)\s+maximum resident set size", txt)
    return {
        "real_s": float(real_m.group(1)) if real_m else 0.0,
        "peak_footprint_mb": (int(fp_m.group(1)) / (1024 * 1024)) if fp_m else 0.0,
        "max_rss_mb": (int(rss_m.group(1)) / (1024 * 1024)) if rss_m else 0.0,
    }

def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)

an_j = json.load(open(os.path.join(tmp_dir, f"{label}_analyze.json")))
an_t = parse_time(os.path.join(tmp_dir, f"{label}_analyze.time"))
cold_j = json.load(open(os.path.join(tmp_dir, f"{label}_cold.json")))
cold_t = parse_time(os.path.join(tmp_dir, f"{label}_cold.time"))

warm_times = []
warm_restore = []
warm_fp = []
for w in range(1, warm_n + 1):
    wj = json.load(open(os.path.join(tmp_dir, f"{label}_warm_{w}.json")))
    wt = parse_time(os.path.join(tmp_dir, f"{label}_warm_{w}.time"))
    warm_times.append(wt["real_s"])
    warm_restore.append(wj["elapsedSeconds"])
    warm_fp.append(wt["peak_footprint_mb"])

warm_sorted = sorted(warm_times)
rec = {
    "label": label,
    "width": cold_j["width"],
    "height": cold_j["height"],
    "profile": profile,
    "detectedCount": cold_j["detectedCount"],
    "appliedCount": cold_j["appliedCount"],
    "changedPixelCount": cold_j["changedPixelCount"],
    "analyzeWallSeconds": an_t["real_s"],
    "analyzePeakFootprintMB": round(an_t["peak_footprint_mb"], 2),
    "coldWallSeconds": cold_t["real_s"],
    "warmWallSecondsAll": warm_times,
    "warmMedianWallSeconds": round(percentile(warm_sorted, 0.5), 3),
    "warmP95WallSeconds": round(percentile(warm_sorted, 0.95), 3),
    "warmMedianRestoreOnlySeconds": round(percentile(sorted(warm_restore), 0.5), 4),
    "peakFootprintMB": round(max([cold_t["peak_footprint_mb"]] + warm_fp), 2),
    "peakRSSMB": round(cold_t["max_rss_mb"], 2),
}
print(json.dumps(rec))
PY
done

BATCH_RECORDS="${WORK_TMP}/batch_records.jsonl"
: > "${BATCH_RECORDS}"

if [[ "${INCLUDE_BATCH}" -eq 1 ]]; then
    echo "=== 3. Batch Throughput Benchmarks (10 / 20 / 50 images) ==="
    BATCH_SRC="testdata/generated/cal/cal_01_mattePlastic_sRGB/dirty_input.tiff"
    if [[ ! -f "${BATCH_SRC}" ]]; then
        BATCH_SRC="testdata/generated/evaluation/eval_01_mattePlastic_sRGB/dirty_input.tiff"
    fi
    if [[ ! -f "${BATCH_SRC}" ]]; then
        BATCH_SRC="${PERF_DIR}/perf_12MP_4242x2828/dirty_input.tiff"
    fi
    for n in 10 20 50; do
        b_in="${WORK_TMP}/batch_${n}_in"
        b_out="${WORK_TMP}/batch_${n}_out"
        mkdir -p "${b_in}" "${b_out}"
        for i in $(seq -w 1 "${n}"); do
            cp "${BATCH_SRC}" "${b_in}/img_${i}.tiff"
        done
        /usr/bin/time -l "${CLI_BIN}" batch "${b_in}" --out-dir "${b_out}" --profile mattePlastic --mode automatic --backend hybrid --auto-subject --auto-zones --format tiff-lzw --json \
            > "${WORK_TMP}/batch_${n}.json" 2> "${WORK_TMP}/batch_${n}.time"
        python3 - "${n}" "${WORK_TMP}" >> "${BATCH_RECORDS}" <<'PY'
import json, os, re, sys
n, tmp_dir = int(sys.argv[1]), sys.argv[2]
j = json.load(open(os.path.join(tmp_dir, f"batch_{n}.json")))
txt = open(os.path.join(tmp_dir, f"batch_{n}.time")).read()
fp_m = re.search(r"([0-9]+)\s+peak memory footprint", txt)
rec = {
    "count": n,
    "completedCount": j["completedCount"],
    "failedCount": j["failedCount"],
    "elapsedSeconds": round(j["elapsedSeconds"], 3),
    "perImageSeconds": round(j["elapsedSeconds"] / max(1, j["completedCount"]), 3),
    "batchSummaryPeakFootprintMB": round(j["peakFootprintBytes"] / (1024 * 1024), 2),
    "processPeakFootprintMB": round((int(fp_m.group(1)) / (1024 * 1024)) if fp_m else 0.0, 2),
}
print(json.dumps(rec))
PY
        rm -rf "${b_in}" "${b_out}"
    done
fi

python3 - "${WORK_TMP}/doctor.json" "${APP_IDLE_FOOTPRINT_MB}" "${SCALING_RECORDS}" "${BATCH_RECORDS}" "${JSON_OUT}" <<'PY'
import json, sys

doctor = json.load(open(sys.argv[1]))
app_idle = None if sys.argv[2] == "null" else float(sys.argv[2])
scaling = [json.loads(line) for line in open(sys.argv[3]) if line.strip()]
batch = [json.loads(line) for line in open(sys.argv[4]) if line.strip()]
json_out = sys.argv[5]

summary = {
    "doctor": doctor,
    "appIdleFootprintMB": app_idle,
    "scaling": scaling,
    "batch": batch,
}

print("\n=== Resolution Scaling Summary ===")
print(f"{'Res':<6} {'Dims':<12} {'Profile':<14} {'Analyze(s)':>10} {'Cold(s)':>9} {'WarmMed(s)':>10} {'WarmP95(s)':>10} {'PeakFP(MB)':>11}")
for r in scaling:
    dims = f"{r['width']}x{r['height']}"
    print(f"{r['label']:<6} {dims:<12} {r['profile']:<14} {r['analyzeWallSeconds']:>10.2f} {r['coldWallSeconds']:>9.2f} {r['warmMedianWallSeconds']:>10.3f} {r['warmP95WallSeconds']:>10.3f} {r['peakFootprintMB']:>11.1f}")

if batch:
    print("\n=== Batch Throughput Summary ===")
    print(f"{'Count':>6} {'Done':>6} {'Wall(s)':>9} {'Sec/Img':>9} {'BatchPeak(MB)':>14} {'ProcPeak(MB)':>13}")
    for b in batch:
        print(f"{b['count']:>6} {b['completedCount']:>6} {b['elapsedSeconds']:>9.2f} {b['perImageSeconds']:>9.3f} {b['batchSummaryPeakFootprintMB']:>14.1f} {b['processPeakFootprintMB']:>13.1f}")

if json_out:
    with open(json_out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved JSON summary to {json_out}")
PY
