# Research asset preparation

The separate inventory is `docs/research-assets.json`. Its `ready` statuses mean
asset integrity verified, not model compatibility, real-bitstream correctness,
or performance proved. The acquisition log is
`results/research-assets-20261111/acquisition.log`; entries not marked `ready`
(including partial transfers) are not usable assets.

The [official HPCM release README](https://github.com/lyq133/LIC-HPCM/blob/master/README.md)
lists 24 core checkpoints: HPCM-Base and HPCM-Large, each with six MSE and six
MS-SSIM rates. `HPCM_Phi_Context` (MSE lambda 0.013) and `HPCM_1B` (MSE lambda
0.0483) are ancillary architecture releases, retained in the inventory but excluded
from the default core download and evaluation scope. They require separate model
support and resource assessment. The exact README snapshot and its locally
computed SHA-256 are recorded in the inventory. Checkpoint SHA-256 values are
locally computed; no publisher checkpoint hash is claimed.

The preserved Base MSE 0.0067 checkpoint is reused only after verifying the
baseline-pinned artifact manifest and its checkpoint SHA-256. New checkpoints are
stored under `checkpoints/research-hpcm/`; the pinned upstream checkout, existing
checkpoint, historical manifests, and prior measurements are unchanged.

Kodak reuses all 24 records from `docs/kodak-manifest.json`. CLIC reuses all 41
records from `docs/clic2020-native-manifest.json`, including every historical
selection label; full evaluation must ignore those labels for selection and must
not reinterpret a historical reporting split as the full dataset. Every image
was read at its supplied resolution and checked against its existing digest.

Tecnick targets the complete historical `RGB_OR_1200x1200` set: 100 RGB photographs
at 1200 x 1200, without resizing or cropping. The [official archive](https://sourceforge.net/projects/testimages/files/OLD/OLD_SAMPLING/testimages.zip/download)
is `OLD/OLD_SAMPLING/testimages.zip`, not the newer 40-image SAMPLING collection.
SourceForge publishes archive SHA-256
`2f536fb8f892ce57f5c138adf52ec441c3fd388a1247d5f77349bd07bf89298a`.
The preparation script requires that exact digest, all filenames 001 through 100,
valid RGB PNG data, and exact dimensions before declaring the set ready. The
archive contains additional image groups; the named complete 100-image benchmark
is an explicitly selected released group, not a sample of that group.

The [current TESTIMAGES license page](https://testimages.org/license/) states
CC BY-NC-SA 4.0. Archive license/readme files are preserved separately on extraction
because this original archive predates that license version. Retain attribution
to Nicola Asuni / Tecnick.com and the dataset papers linked by the official site.

Reproduction: `.venv/bin/python scripts/prepare_research_assets.py --download`.
This command returns failure if any core checkpoint or requested dataset is missing
or invalid, rejects HTML/error payloads, checks checkpoint ZIP structure and CRC,
and freezes existing recorded hashes. Legacy checkpoint inspection uses
`torch.load(..., map_location='cpu', weights_only=True)` only. It does not run GPU
work, modify runtime packages, or establish integration/performance claims.
