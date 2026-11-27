# Isolated research environment

The research interpreter is `.runtime/research-venv/bin/python` (Python 3.10).
Its own site-packages comes before the preserved `.venv/lib/python3.10/site-packages`,
which is appended by `baseline-readonly.pth`. The name describes intended usage;
the `.pth` file is not an operating-system write barrier. Research installation
commands target only the new environment. Use `PYTHONDONTWRITEBYTECODE=1` to avoid
creating bytecode in inherited package directories.

The baseline supplies `torch==2.5.1+cu124`, `numpy==1.26.4`, and its existing CUDA
libraries. All baseline distributions are pinned in the installation constraint
snapshot. Do not run research package installation against `.venv`, or upgrade
its packages to accommodate a new runtime.

## Package choices

| Package | Pinned version | Purpose |
| --- | --- | --- |
| CompressAI | 1.2.8 | Separate pretrained codec family |
| pytorch-msssim | 1.0.0 | Image-quality metrics |
| torchvision | 0.20.1+cu124 | Compatible CompressAI dependency |
| Torch-TensorRT | 2.5.0+cu124 | Generic compiler comparison |
| TensorRT CUDA 12, bindings, libraries | 10.3.0 | Torch-TensorRT runtime |

[Torch-TensorRT's v2.5.0 release](https://github.com/pytorch/TensorRT/releases/tag/v2.5.0)
targets PyTorch 2.5, CUDA 12.4, and TensorRT 10.3. Its
[versioned package metadata](https://github.com/pytorch/TensorRT/blob/v2.5.0/pyproject.toml)
requires PyTorch >=2.5.0,<2.6.0 and TensorRT 10.3.0. The
[CompressAI v1.2.8 metadata](https://github.com/InterDigitalInc/CompressAI/blob/v1.2.8/pyproject.toml)
supports Python >=3.8, PyTorch >=1.13.1, and NumPy >=1.21,<2.0.
These declarations permit the preserved versions; actual import checks are
recorded separately from any model correctness or performance measurements.

## Installation and provenance

`results/research-environment-20261111/` holds the initial package metadata
hashes, baseline constraints, baseline artifact/checkpoint integrity results,
resolver reports, installation logs, and installation reports. Pip reports
include download URLs and archive hashes. The initial sandbox-only resolver
attempt failed because package-index DNS was unavailable; its log is retained.
Subsequent downloads used the approved network-enabled command execution.

The environment was created with `.venv/bin/python -m venv
.runtime/research-venv`, then an absolute path to the baseline site-packages was
written into the overlay's `baseline-readonly.pth`. The baseline constraints were
generated using baseline `importlib.metadata.distributions()`. Installation uses:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PIP_CACHE_DIR="$PWD/.runtime/research-pip-cache" \
.runtime/research-venv/bin/python -m pip install --no-compile --timeout 300 \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  -c results/research-environment-20261111/baseline-constraints.txt \
  -r requirements-research.txt
```

For a future setup, use a fresh environment and a fresh results directory, and
capture `--dry-run --report` before installation. Verify the report does not
replace inherited PyTorch, NumPy, or CUDA libraries. Capture the actual install
with `--report` and a new log. Never overwrite these historical setup records.

### TensorRT (2026-11-20)

The first resolver attempt failed on a SHA-256 mismatch inside NVIDIA's placeholder
`tensorrt-cu12-libs` download, so Torch-TensorRT stayed absent. It was installed later
into the same overlay with `--extra-index-url https://pypi.nvidia.com` added to the
command above. The dry-run report listed only `torch_tensorrt 2.5.0+cu124` and
`tensorrt-cu12`, `-bindings` and `-libs` 10.3.0. Afterward, all 80 baseline METADATA/RECORD
hashes were unchanged, `pip check` passed, and torch and numpy still imported from
`.venv`. The checkpoint and baseline digests were verified. The records are in
`results/research-environment-20261120-tensorrt/`.

Engine builds fail on this host. TensorRT 10.3's `libnvinfer_builder_resource.so.10.3.0`
requests an executable stack (`GNU_STACK RWE`), and glibc 2.44 refuses to load such a
library. One unrecorded diagnostic run with `GLIBC_TUNABLES=glibc.rtld.execstack=2` got
past the builder error, which points to this cause; it is not evidence of anything else.
Both that tunable and clearing the library's flag relax a loader security check and are
pending a user decision (`execstack-note.md` in the same directory). Until then, TensorRT
candidates are recorded as build failures.

## Validation scope

The CompressAI, pytorch-msssim, and torchvision imports passed with CUDA hidden;
`torch.cuda.is_initialized()` remained false. The recorded module paths prove
that PyTorch and NumPy came from the preserved baseline and research packages
came from the overlay. `pip check` passed. All 80 baseline distribution METADATA
and RECORD files matched their pre-install hashes. The checkpoint digest and all
files pinned by `docs/baseline-reference.json` also matched.

Torch-TensorRT 2.5 calls `Device._current_device()` in function defaults during
import. Coordinate its import check with GPU workloads; importing it cannot be
treated as a guaranteed CPU-only operation.

Environment setup performs package metadata checks and imports only. It does
not establish TensorRT conversion support, exact codec reconstruction, or any
speedup. Real-image encoding, saved bitstreams, decoding, exact internal checks,
and repeated rotating same-session controls remain required for model/runtime
comparisons. The original HPCM checkpoint remains fixed; other-family weights
must be stored and identified separately.

## Research integration command

The CompressAI family is absent from the baseline `.venv`, so its real-photograph
integration lives in a separate directory and runs under the research interpreter.
It fails, rather than skips, on a missing package, CUDA, checkpoint or registry entry:

```bash
PYTHONDONTWRITEBYTECODE=1 .runtime/research-venv/bin/python -m unittest discover -s tests/integration_research -v
```

`HPCM_RESEARCH_COMPRESSAI=ready` widens it from two qualities to every frozen
CompressAI checkpoint; `HPCM_RESEARCH_CHECKPOINTS=ready` does the same for the HPCM
research-session test in the HPCM integration suite:

```bash
.venv/bin/python -m unittest discover -s tests/integration -v
```

The same command also audits the generic runtime candidates (`hpcm_research/variants.py`)
on saved full-Kodak files for HPCM-Base MSE 0.0067 and CompressAI quality 1. Its TensorRT
test fails on this host until the executable-stack issue above is resolved. That is a
real build failure, not a skip.
