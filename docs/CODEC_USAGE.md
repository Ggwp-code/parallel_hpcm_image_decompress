# File-to-file codec

The ordinary codec and evaluation share `hpcm_codec.CodecSession`. Model weights, upstream source and native extensions are the runtime prerequisites; ordinary encoding/decoding does not require research datasets or historical results.

## Install in the prepared environment

After the README setup installs the fixed checkpoint, pinned upstream and both native coders:

```bash
env UV_CACHE_DIR="$PWD/.cache/uv" .runtime/tools/uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e .
```

The editable install provides `.venv/bin/hpcm-codec`. From another directory, use the executable's absolute path. Runtime paths default to this project's artifacts; `--checkpoint`, `--upstream`, `--native` and `--stage-native` accept explicit locations on both commands.

## Use real files

```bash
.venv/bin/hpcm-codec encode /path/to/photo.jpg /path/to/photo.hpcm
.venv/bin/hpcm-codec decode /path/to/photo.hpcm /path/to/reconstructed.png
```

Each command prints JSON metadata. Existing output files are refused. Decoding requires the compressed file and declared model/native prerequisites, not the source photograph or a previous encode in the same process. Decode output is PNG.

The default decoder is `native-overlap` with binary CDF lookup. The alternatives are `--backend native-serial` and `--backend upstream`. They use the same checkpoint and saved file. All three modes require the bounded stage coder. Before a new file reaches the preserved upstream coder, the session performs a bounded native decode and caches one successful file identity. It never caches the decoded image: every upstream request still runs the complete original decode. This avoids the original coder's unbounded reads on malformed entropy streams. The first upstream decode includes this validation cost; repeated-file benchmark warm-ups include it before clean measurement. There is no automatic fallback to another backend.

`setup_ms` covers session/model initialization and preparation. `table_preparation_ms` is its native-table portion. `operation_ms` includes file I/O, data conversion, codec work and output serialization, excluding setup. Decode also reports `decode_ms`: synchronized shared-runtime decoding, including header parsing and backend dispatch, excluding file I/O and PNG conversion. A single command's timing is diagnostic, not a performance claim.

## Reuse one prepared session

```python
from hpcm_codec import CodecSession

codec = CodecSession()
codec.encode_file("photo.jpg", "photo.hpcm")
metadata = codec.decode_file("photo.hpcm", "reconstructed.png")

# The evaluation adapter uses this same path on bytes read from a saved file.
result = codec.decode(open("photo.hpcm", "rb").read(), backend="native-serial")
```

`result.image` is a cropped CUDA float tensor. A measuring caller must synchronize CUDA at its timing boundaries. `audit=True` also captures the actual 12 entropy steps, main latents and padded reconstruction; auditing is excluded from clean performance measurements.

The current session rejects concurrent/reentrant codec operations in the process because activation temporarily changes a module-level native factory. Use one operation at a time. Contexts and the gate restore after failure.

## Image semantics

Input photographs are converted to RGB raster pixels and symmetrically zero-padded to multiples of 256. Decoding crops to original dimensions. PNG conversion clamps floats to [0, 1], multiplies by 255, rounds to nearest with ties to even, then converts to uint8 RGB. Exact backend comparisons occur before PNG conversion and separately on saved pixels.

This is lossy compression relative to the input photograph. Exactness means parity with the fixed original HPCM decoder.

## Restore research fixtures explicitly

Ordinary codec use does not need these fixtures. The legacy regression/evaluation suite does. The foundation source commit tracks their exact sizes/digests in `docs/baselines/2026-11-06-foundation.json`; the local baseline directory holds `evidence.tar.gz`.

```bash
python3 scripts/restore_baseline.py --bundle /path/to/hpcm-foundation-2026-11-06
python3 scripts/restore_baseline.py --bundle /path/to/hpcm-foundation-2026-11-06 --verify-only
```

Restoration uses the standard library and restores the 334 evidence/native/photograph/corpus files at their declared project-relative paths. It verifies the archive hash first, refuses changed existing files, and rejects destinations outside the root. It never restores old application source over newer revisions. The checkpoint, upstream checkout and Python/CUDA environment remain separate declared prerequisites. Native binaries require the recorded compatible ABI; rebuilding a new environment requires fresh provenance rather than relabeling old results.

A new clone must obtain this evidence archive from the local baseline backup or the project owner. It is not hosted remotely. Missing fixtures are errors in the explicit integration suite.

## Evaluate the same decoder

```bash
env OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE .venv/bin/python -m hpcm_bench.native_evaluate --dataset kodak --output results/shared-codec-kodak-repeat
env OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE .venv/bin/python -m hpcm_bench.native_evaluate --dataset clic --output results/shared-codec-clic-repeat
```

The evaluator uses `CodecSession.encode_file` and `CodecSession.decode` for actual saved-file usage, audits and timed decodes. It compares all three backends with 10 warm-ups and six rotated rounds of five samples each. A current source commit and matching runtime sources are required before timing; both packages are included in namespaced source snapshots. The optional `--study` records a historical binary-lookup selection without making ordinary decoding depend on it. Old studies/reports keep their original meaning.

Timers include container parsing, the operation gate and scoped backend dispatch, plus synchronized model decoding/cropping. They exclude input/output file I/O, encoding, model/table setup, audits and profiling. Full file operation timings are available from the ordinary file commands. Clean integrated runs do not produce instrumented traces; the separate development profiling script retains that role.
