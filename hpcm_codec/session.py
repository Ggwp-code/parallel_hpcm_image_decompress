"""Shared model session for ordinary codec use and measured evaluation."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import threading
import time

import numpy as np
from PIL import Image
import torch

from hpcm_bench.baseline import crop_image, load_model, pad_image
from hpcm_bench.bitstream import pack_bitstream, unpack_bitstream
from hpcm_bench.native_runtime import NativeRuntime, native_backend
from hpcm_bench.protocol import sha256_file
from hpcm_bench.validation import decode_evidence
from hpcm_bench.variants import decoder_variant

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_SHA256 = '72ebae1ad25bc895d48f958847d867d5a6779a6738989bb69dc2a6d32d83e379'
BACKENDS = ('upstream', 'native-serial', 'native-overlap')
_OPERATION = threading.Lock()


@dataclass(frozen=True)
class CodecPaths:
    upstream: Path = ROOT / 'third_party/lic-hpcm'
    checkpoint: Path = ROOT / 'checkpoints/hpcm-base-mse-0.0067.pth.tar'
    native: Path = ROOT / '.runtime/hpcm-native'
    stage_native: Path = ROOT / '.runtime/stage-ans'


@dataclass
class DecodedImage:
    image: torch.Tensor
    original_hw: tuple[int, int]
    padded_hw: tuple[int, int]
    evidence: dict | None = None


def _backend(name):
    if name not in BACKENDS:
        raise ValueError(f'Unknown decoder backend: {name}')
    return name


@contextmanager
def _operation():
    # Native activation temporarily changes a process-wide decoder factory.
    # Reject concurrent/reentrant use instead of racing or deadlocking.
    if not _OPERATION.acquire(blocking=False):
        raise RuntimeError('Another codec operation is active in this process')
    try:
        yield
    finally:
        _OPERATION.release()


def _stage_extension(directory):
    paths = list(Path(directory).glob('stage_ans*.so'))
    if len(paths) != 1:
        raise RuntimeError(f'Build exactly one stage_ans extension in {directory}')
    path = paths[0].resolve()
    if 'stage_ans' in sys.modules:
        module = sys.modules['stage_ans']
        if Path(module.__file__).resolve() != path:
            raise RuntimeError('A different stage_ans native binary is already loaded')
        return module
    spec = importlib.util.spec_from_file_location('stage_ans', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules['stage_ans'] = module
    return module


def _write_new(path, write):
    # Exclusive creation prevents accidental replacement of a user file.
    stream = Path(path).open('xb')
    try:
        with stream:
            write(stream)
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise


class CodecSession:
    """Own the fixed model and prepared tables; use one operation at a time.

    Initialization and file methods report setup/operation costs separately.
    decode() includes header parsing and scoped dispatch, and returns a CUDA
    tensor. Its caller owns synchronization when measuring decoder latency.
    Audit mode captures real entropy evidence and is excluded from clean timing.
    """

    def __init__(self, paths=None, backend='native-overlap'):
        start = time.perf_counter_ns()
        self.paths = paths or CodecPaths()
        self.backend = _backend(backend)
        self.checkpoint_sha256 = sha256_file(self.paths.checkpoint)
        if self.checkpoint_sha256 != CHECKPOINT_SHA256:
            raise ValueError('Unsupported checkpoint: expected fixed HPCM-Base MSE 0.0067 weights')
        torch.set_num_threads(1)
        self.runtime = None
        self.table_preparation_ms = 0.0
        self._verified_upstream_blob = None
        with _operation():
            for name in ['_CXX', 'unbounded_ans']:
                loaded = sys.modules.get(f'src.entropy_models.{name}')
                if loaded is not None and Path(loaded.__file__).resolve().parent != self.paths.native.resolve():
                    raise RuntimeError('A different reference native binary is already loaded')
            self.model = load_model(self.paths.upstream, self.paths.checkpoint, self.paths.native)
            self._prepare_native()
            torch.cuda.synchronize()
        self.setup_ms = (time.perf_counter_ns() - start) / 1_000_000

    def _prepare_native(self):
        if self.runtime is None:
            start = time.perf_counter_ns()
            extension = _stage_extension(self.paths.stage_native)
            self.runtime = NativeRuntime(self.model, 'binary', backend=extension)
            torch.cuda.synchronize()
            self.table_preparation_ms = (time.perf_counter_ns() - start) / 1_000_000

    def decode(self, blob, *, backend=None, audit=False):
        name = _backend(self.backend if backend is None else backend)
        blob = bytes(blob)
        encoded = unpack_bitstream(blob, self.checkpoint_sha256)
        with _operation(), torch.inference_mode():
            # The preserved reference coder has unbounded reads. Validate a new
            # immutable file through the bounded native decoder before letting
            # it reach that coder. Cache one successful file identity, never its
            # decoded image: repeated upstream calls still perform full decoding.
            if name == 'upstream' and blob != self._verified_upstream_blob:
                with native_backend(self.model, self.runtime):
                    self.model.decompress(encoded['strings'], encoded['shape'])
                self._verified_upstream_blob = blob
            native = native_backend(self.model, self.runtime) if name != 'upstream' else nullcontext()
            overlap = decoder_variant(self.model, 'fusion-overlap') if name == 'native-overlap' else nullcontext()
            with native, overlap:
                evidence = decode_evidence(self.model, encoded) if audit else None
                reconstruction = evidence['reconstruction'] if audit else self.model.decompress(encoded['strings'], encoded['shape'])['x_hat']
        return DecodedImage(crop_image(reconstruction, encoded['original_hw']),
                            encoded['original_hw'], encoded['padded_hw'], evidence)

    def encode_file(self, source, output):
        start = time.perf_counter_ns()
        if Path(output).exists():
            raise FileExistsError(f'Output already exists: {output}')
        with Image.open(source) as photograph:
            array = np.array(photograph.convert('RGB'), copy=True)
        with _operation(), torch.inference_mode():
            image = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
            padded = pad_image(image)
            encoded = self.model.compress(padded)
            blob = pack_bitstream(encoded, image.shape[-2:], padded.shape[-2:], self.checkpoint_sha256)
        _write_new(output, lambda stream: stream.write(blob))
        return {'operation': 'encode', 'backend': self.backend, 'lookup': 'binary' if self.backend != 'upstream' else None,
                'original_hw': list(image.shape[-2:]), 'padded_hw': list(padded.shape[-2:]),
                'container_bytes': len(blob), 'payload_bytes': sum(map(len, encoded['strings'])),
                'checkpoint_sha256': self.checkpoint_sha256,
                'operation_ms': (time.perf_counter_ns() - start) / 1_000_000}

    def decode_file(self, source, output, *, backend=None):
        start = time.perf_counter_ns()
        if Path(output).exists():
            raise FileExistsError(f'Output already exists: {output}')
        if Path(output).suffix.lower() != '.png':
            raise ValueError('Decoded image output must use a .png filename')
        blob = Path(source).read_bytes()
        torch.cuda.synchronize()
        decode_start = time.perf_counter_ns()
        decoded = self.decode(blob, backend=backend)
        torch.cuda.synchronize()
        decode_ms = (time.perf_counter_ns() - decode_start) / 1_000_000
        pixels = decoded.image.clamp(0, 1).mul(255).round().byte()[0].permute(1, 2, 0).cpu().numpy()
        _write_new(output, lambda stream: Image.fromarray(pixels).save(stream, format='PNG'))
        name = self.backend if backend is None else backend
        return {'operation': 'decode', 'backend': name, 'lookup': 'binary' if name != 'upstream' else None,
                'original_hw': list(decoded.original_hw), 'padded_hw': list(decoded.padded_hw),
                'container_bytes': len(blob), 'checkpoint_sha256': self.checkpoint_sha256,
                'decode_ms': decode_ms, 'operation_ms': (time.perf_counter_ns() - start) / 1_000_000}
