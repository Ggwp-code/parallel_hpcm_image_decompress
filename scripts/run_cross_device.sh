#!/usr/bin/env bash
# Cross-device exactness on a second GPU host (Colab T4, or any Linux GPU VM over SSH), from the bundle made by
# scripts/build_colab_bundle.py: hash verification -> install -> native build -> decode the laptop-encoded files
# with every exact backend and candidate -> reverse encode on this host -> results zip.
# Usage: run_cross_device.sh BUNDLE_DIR OUTPUT_DIR [--skip-install]
#   --skip-install uses PYTHON=<interpreter that already has the pinned packages> instead of installing.
# Writes only inside OUTPUT_DIR (a new directory); the results zip is OUTPUT_DIR/cross-device-results.zip,
# written even when a step fails, so partial results and the log can be returned.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ( $# -eq 3 && $3 != --skip-install ) ]]; then
    echo "usage: $0 BUNDLE_DIR OUTPUT_DIR [--skip-install]" >&2
    exit 2
fi
BUNDLE=$(realpath -e "$1")
mkdir "$2"  # refuses an existing directory: never overwrite an earlier run
OUT=$(realpath "$2")
RESULTS=$OUT/results
mkdir "$RESULTS" "$OUT/home" "$OUT/tmp" "$OUT/cache"
trap 'cd "$OUT" && python3 -m zipfile -c cross-device-results.zip results && echo "results zip: $OUT/cross-device-results.zip"' EXIT

# Every cache and temporary file stays inside OUTPUT_DIR.
export HOME=$OUT/home TMPDIR=$OUT/tmp XDG_CACHE_HOME=$OUT/cache PIP_CACHE_DIR=$OUT/cache/pip UV_CACHE_DIR=$OUT/cache/uv \
    UV_PYTHON_INSTALL_DIR=$OUT/python TORCHINDUCTOR_CACHE_DIR=$OUT/cache/inductor TRITON_CACHE_DIR=$OUT/cache/triton \
    CUDA_CACHE_PATH=$OUT/cache/nv PYTHONDONTWRITEBYTECODE=1

run() {
    echo "== bundle hash verification"
    (cd "$BUNDLE" && sha256sum --quiet --strict -c SHA256SUMS) || { echo "ERROR: bundle hash mismatch" >&2; exit 1; }
    echo "all $(wc -l < "$BUNDLE/SHA256SUMS") bundle files match SHA256SUMS"
    nvidia-smi || { echo "ERROR: no NVIDIA GPU visible" >&2; exit 1; }
    cp -a "$BUNDLE/." "$OUT/work"  # native builds and git status write here, never into the bundle
    cd "$OUT/work"

    if [[ ${1:-} == --skip-install ]]; then
        PY=${PYTHON:?--skip-install needs PYTHON=<interpreter with the pinned packages>}
    else
        echo "== install (uv-managed CPython 3.10.22, the laptop baseline's version)"
        python3 -m pip install --quiet --target "$OUT/tools" uv==0.13.7
        UV=$OUT/tools/bin/uv
        "$UV" venv --python 3.10.22 "$OUT/venv"
        PY=$OUT/venv/bin/python
        grep -v tensorrt requirements-research.txt > "$OUT/tmp/core.txt"
        grep tensorrt requirements-research.txt > "$OUT/tmp/tensorrt.txt"
        "$UV" pip install --python "$PY" --index-strategy unsafe-best-match \
            --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements-hpcm.txt -r "$OUT/tmp/core.txt"
        # A TensorRT install failure is recorded; its candidates are then "not run" and everything else continues.
        "$UV" pip install --python "$PY" --index-strategy unsafe-best-match --extra-index-url https://pypi.nvidia.com \
            --extra-index-url https://download.pytorch.org/whl/cu124 -r "$OUT/tmp/tensorrt.txt" \
            > "$RESULTS/tensorrt-install.log" 2>&1 || echo "WARNING: TensorRT install failed (results/tensorrt-install.log)"
    fi
    if [[ -n ${UV:-} ]]; then "$UV" pip freeze --python "$PY"; else "$PY" -m pip freeze; fi > "$RESULTS/pip-freeze.txt"

    echo "== native coder build"
    { env -u DEBUG_BUILD "$PY" third_party/lic-hpcm/src/entropy_models/entropy_coders/unbounded_rans/setup.py build_ext \
          --build-lib .runtime/hpcm-native --build-temp .runtime/hpcm-build \
      && "$PY" scripts/build_stage_ans.py; } > "$RESULTS/native-build.log" 2>&1 \
        || { tail -40 "$RESULTS/native-build.log"; echo "ERROR: native coder build failed" >&2; exit 1; }
    # Built here, so these differ from the laptop binaries; recorded, not hidden.
    sha256sum .runtime/hpcm-native/*.so .runtime/stage-ans/*.so | tee "$RESULTS/native-sha256.txt"

    { uname -a; sed -n 1,4p /etc/os-release; ldd --version 2>&1 | sed -n 1p; c++ --version | sed -n 1p; nvidia-smi
      "$PY" -VV; "$PY" -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())'
    } > "$RESULTS/host.txt" 2>&1
    cat "$RESULTS/host.txt"

    echo "== decode the laptop-encoded files on this GPU"
    "$PY" scripts/cross_device_exactness.py decode --input laptop-encode --output "$RESULTS/decode-cuda" --device cuda
    echo "== reverse direction: encode on this GPU (decoded on the laptop later)"
    read -ra CHECKPOINTS < <("$PY" -c 'import json, sys; print(*json.load(open(sys.argv[1]))["checkpoint_ids"])' laptop-encode/manifest.json)
    "$PY" scripts/cross_device_exactness.py encode --output "$RESULTS/encode" --checkpoints "${CHECKPOINTS[@]}" --dataset kodak
    echo "== done"
}

run "${3:-}" 2>&1 | tee "$RESULTS/run.log"
