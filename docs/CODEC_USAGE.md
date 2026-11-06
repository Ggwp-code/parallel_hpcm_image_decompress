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

The default decoder is `native-overlap` with binary CDF lookup. The alternatives are `--backend native-serial` and `--backend upstream`. They use the same checkpoint and saved file. Upstream-only use does not require the separate stage coder. There is no automatic fallback to another backend.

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
