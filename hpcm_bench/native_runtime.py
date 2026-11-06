"""Scoped strong serial controls for the unchanged HPCM model and bitstream.

Lookup strategy and CPU CDF caches are routine implementation controls, not a
claimed research contribution. Prepared tables are reused across decodes.
"""

from contextlib import contextmanager
import sys

from .stage_corpus import load_native


class NativeRuntime:
    def __init__(self, model, lookup='lut', *, backend=None):
        self.model = model
        self.backend = load_native() if backend is None else backend
        self.lookup = lookup
        self.buffers = {}
        self.tables = {}
        for kind, calls in [('y', 11), ('z', 1)]:
            arrays = []
            for name in [f'quantized_cdf_{kind}', f'cdf_length_{kind}', f'offset_{kind}']:
                cpu = getattr(model, name).detach().cpu()
                self.buffers[name] = cpu
                arrays.append(cpu.numpy())
            signature = tuple(tuple(array.shape) for array in arrays)
            if signature in self.tables:
                raise RuntimeError('CDF signatures are ambiguous for this model')
            self.tables[signature] = (self.backend.CdfTable(*arrays, lookup), calls)


@contextmanager
def native_backend(model, runtime):
    if runtime.model is not model:
        raise RuntimeError('Prepared native tables belong to another model')
    entropy = sys.modules['src.entropy_models']
    if '_hpcm_native_backend' in entropy.__dict__:
        raise RuntimeError('Only one native-backend context may be active')
    original_factory = entropy.ubransDecoder
    original_buffers = {}
    adapters = []

    class Adapter:
        def __init__(self):
            self.decoder = None
            self.role = None
            self.calls = 0
            adapters.append(self)

        def set_stream(self, payload):
            self.decoder = runtime.backend.Decoder(payload)
            self.role = None
            self.calls = 0

        def decode_stream(self, indexes, cdfs, lengths, offsets):
            signature = tuple(tuple(array.shape) for array in [cdfs, lengths, offsets])
            if signature not in runtime.tables:
                raise RuntimeError('Unexpected HPCM coding table shape')
            table, maximum_calls = runtime.tables[signature]
            if self.role is not None and self.role != signature:
                raise RuntimeError('An rANS stream changed coding table roles')
            self.role = signature
            self.calls += 1
            if self.calls > maximum_calls:
                raise RuntimeError('Too many entropy stages consumed')
            result = self.decoder.decode(indexes, table)
            if self.calls == maximum_calls and not self.decoder.finished():
                raise RuntimeError('HPCM entropy stream not fully consumed')
            return result

    entropy._hpcm_native_backend = runtime.lookup
    try:
        # Keep quantized_cdf_z on CUDA: upstream uses its device for z outputs.
        # Other coding tables are constants used only through .cpu().numpy().
        for name, cpu in runtime.buffers.items():
            if name != 'quantized_cdf_z':
                original_buffers[name] = getattr(model, name)
                setattr(model, name, cpu)
        entropy.ubransDecoder = Adapter
        yield model
        if any(adapter.decoder is None or not adapter.decoder.finished() for adapter in adapters):
            raise RuntimeError('Native context ended with incomplete decoder state')
    finally:
        entropy.ubransDecoder = original_factory
        for name, value in original_buffers.items():
            setattr(model, name, value)
        entropy.__dict__.pop('_hpcm_native_backend', None)
