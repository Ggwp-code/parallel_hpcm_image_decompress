"""Generic runtime candidates: the baselines selective terminal synthesis must beat.

A candidate swaps converted copies of decode-time neural modules (or the decode
entrypoint) into a research session's model for one decode, then restores the
originals. The native CPU entropy coder, the checkpoint and the session's own
modules are never converted. Nothing here is assumed valid: a candidate counts
only after `audit` shows every residual symbol, table index and latent of a real
saved file equal to the exact decoder (scripts/audit_generic_candidates.py).
Terminal-only TF32/FP16 copies reuse `Synthesis`, so they match `synthesis=`.
"""
from contextlib import contextmanager, nullcontext
import copy
import time

import torch
from torch._dynamo import convert_frame

from hpcm_research.synthesis import Synthesis

# Dynamo checks both recompile limits here (torch 2.5); a frame over either one is skipped for good
# and runs eagerly. Fail at import if torch moves it, rather than missing fallbacks.
assert callable(convert_frame.exceeds_cache_size_limit)

# Every neural network a decode calls; the rest is index/mask bookkeeping or the native coder.
NEURAL = {'hpcm': ('h_s', 'y_spatial_prior_adaptor_list_s1', 'y_spatial_prior_adaptor_list_s2',
                   'y_spatial_prior_adaptor_list_s3', 'y_spatial_prior_s1_s2', 'y_spatial_prior_s3',
                   'attn_s1', 'attn_s2', 'attn_s3', 'context_net', 'g_s'),
          'compressai': ('h_s', 'g_s')}

# name -> (what it converts, method, scope, g_s precision). Entropy networks always stay FP32 with TF32
# off, except under whole-tf32, which exists to audit exactly that.
CANDIDATES = {
    'whole-tf32': ('every decode-time network incl. entropy networks, eager, TF32 convolutions and matmuls',
                   'eager', 'neural', 'fp32'),
    'whole-channels-last': ('every decode-time network incl. entropy networks, channels-last copies, FP32',
                            'channels-last', 'neural', 'fp32'),
    'compile-entrypoint': ('complete decode entrypoint model.decompress incl. native entropy calls, '
                           'torch.compile (inductor, default mode), FP32', 'compile', 'entrypoint', 'fp32'),
    'compile-neural': ('neural partitions, eager native entropy: each decode-time network torch.compile '
                       '(inductor, default mode), FP32', 'compile', 'neural', 'fp32'),
    'tensorrt-entrypoint': ('complete decode entrypoint via torch.compile(backend="tensorrt"), FP32 TF32 off',
                            'tensorrt', 'entrypoint', 'fp32'),
    'tensorrt-neural': ('TensorRT neural partitions with the original CPU entropy coder: each decode-time '
                        'network one static-shape TensorRT program, FP32 TF32 off', 'tensorrt', 'neural', 'fp32'),
    'eager-g_s-tf32': ('terminal g_s only, eager TF32 (same as synthesis="tf32")', 'eager', 'g_s', 'tf32'),
    'eager-g_s-fp16': ('terminal g_s only, eager FP16 (same as synthesis="fp16")', 'eager', 'g_s', 'fp16'),
    'channels-last-g_s': ('terminal g_s only, channels-last FP32', 'channels-last', 'g_s', 'fp32'),
    'compile-g_s-fp32': ('terminal g_s only, torch.compile FP32', 'compile', 'g_s', 'fp32'),
    'compile-g_s-tf32': ('terminal g_s only, torch.compile TF32', 'compile', 'g_s', 'tf32'),
    'compile-g_s-fp16': ('terminal g_s only, torch.compile FP16', 'compile', 'g_s', 'fp16'),
    'tensorrt-g_s-fp32': ('terminal g_s only, TensorRT FP32 TF32 off', 'tensorrt', 'g_s', 'fp32'),
    'tensorrt-g_s-tf32': ('terminal g_s only, TensorRT FP32 with TF32', 'tensorrt', 'g_s', 'tf32'),
    'tensorrt-g_s-fp16': ('terminal g_s only, TensorRT FP16', 'tensorrt', 'g_s', 'fp16'),
}


class TensorrtPerShape(torch.nn.Module):
    """Build one static-shape Torch-TensorRT program per distinct input shape, on first use."""

    def __init__(self, module, precision):
        super().__init__()
        self.module = module
        self.precision = precision
        self.programs = {}  # plain dict: compiled programs are not parameters of this module
        self.failures = {}  # a failed build is not retried for the same shape
        self.builds = []

    def forward(self, *inputs):
        key = tuple(tuple(value.shape) for value in inputs)
        if key in self.failures:
            raise self.failures[key]
        if key not in self.programs:
            import torch_tensorrt
            start = time.perf_counter_ns()
            try:
                with torch.inference_mode(False):  # torch.export rejects inference tensors
                    examples = [value.clone() for value in inputs]
                    program = torch_tensorrt.compile(
                        self.module, ir='dynamo', inputs=examples, min_block_size=1,
                        enabled_precisions={torch.float16 if self.precision == 'fp16' else torch.float32},
                        disable_tf32=self.precision != 'tf32')
            except Exception as error:
                self.failures[key] = error
                raise
            torch.cuda.synchronize()
            children = [name for name, _ in program.named_children()]
            self.builds.append({'input_shapes': key, 'build_ms': (time.perf_counter_ns() - start) / 1e6,
                                'tensorrt_engines': sum(name.startswith('_run_on_acc') for name in children),
                                'pytorch_fallback_subgraphs': sum(name.startswith('_run_on_gpu') for name in children)})
            self.programs[key] = program
        return self.programs[key](*inputs)


def _convert(module, method, precision):
    if isinstance(module, torch.nn.ModuleList):
        return torch.nn.ModuleList(_convert(item, method, precision) for item in module)
    if method == 'channels-last':
        return copy.deepcopy(module).to(memory_format=torch.channels_last)
    if method == 'compile':
        return torch.compile(module, dynamic=False)
    if method == 'tensorrt':
        return TensorrtPerShape(module, precision)
    return module


def _g_s(module, method, precision):
    if precision == 'fp32':
        return _convert(module, method, precision)
    wrapper = Synthesis(module, precision)  # deep copy, cast, TF32 scoped to the call
    wrapper.synthesis = _convert(wrapper.synthesis, method, precision)
    return wrapper


@contextmanager
def _tf32():
    matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=True):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul


class Candidate:
    """One named candidate bound to a session (ResearchHpcmSession or CompressaiSession)."""

    def __init__(self, session, name):
        start = time.perf_counter_ns()
        self.converts, method, scope, precision = CANDIDATES[name]
        self.session, self.name = session, name
        model = session.model
        family = 'hpcm' if hasattr(model, 'decompress_hpcm') else 'compressai'
        if scope == 'entrypoint':
            if family != 'hpcm':
                raise ValueError('Entrypoint candidates need a model decode entrypoint; CompressAI decodes in session code')
            options = {'enabled_precisions': {torch.float32}, 'disable_tf32': True, 'min_block_size': 1}
            backend = {'backend': 'tensorrt', 'options': options} if method == 'tensorrt' else {}
            if method == 'tensorrt':
                import torch_tensorrt  # noqa: F401  registers the backend
            self.replacements = {'decompress': torch.compile(model.decompress, dynamic=False, **backend)}
        elif scope == 'g_s':
            self.replacements = {'g_s': _g_s(model.g_s, method, precision)}
        else:
            self.replacements = {attribute: _convert(getattr(model, attribute), method, precision)
                                 for attribute in NEURAL[family] if method != 'eager'}
        self.context = _tf32 if name == 'whole-tf32' else nullcontext
        self.eager_fallbacks = []  # dynamo recompile-limit hits seen in this candidate's decodes
        self.setup_ms = (time.perf_counter_ns() - start) / 1e6

    def decode(self, blob, *, audit=False):
        model = self.session.model
        originals = {attribute: getattr(model, attribute) for attribute in self.replacements}
        limit = convert_frame.exceeds_cache_size_limit

        def checked(cache_size, compile_id):
            exceeded, kind = limit(cache_size, compile_id)
            if exceeded:
                self.eager_fallbacks.append(f'{kind} (frame {compile_id})')
            return exceeded, kind

        convert_frame.exceeds_cache_size_limit = checked  # structural, independent of dynamo log levels
        try:
            for attribute, replacement in self.replacements.items():
                setattr(model, attribute, replacement)
            with self.context():
                return self.session.decode(blob, audit=audit)
        finally:
            convert_frame.exceeds_cache_size_limit = limit
            for attribute, original in originals.items():
                if isinstance(original, torch.nn.Module):
                    setattr(model, attribute, original)
                else:
                    model.__dict__.pop(attribute, None)  # a bound method: drop the instance override

    def tensorrt_builds(self):
        return [build for replacement in self.replacements.values() if isinstance(replacement, torch.nn.Module)
                for module in replacement.modules() if isinstance(module, TensorrtPerShape) for build in module.builds]


def entropy_difference(expected, actual):
    """First entropy decision or latent that differs from the exact decode, or None if all are equal."""
    if 'steps' in expected:  # HPCM: 12 (residual symbols, table indices) steps
        if len(actual['steps']) != len(expected['steps']):
            return f"entropy step count {len(actual['steps'])}"
        for step, ((symbols, indices), (other_symbols, other_indices)) in enumerate(zip(expected['steps'], actual['steps'])):
            if not torch.equal(indices, other_indices):
                return f'step {step} table indices'
            if not torch.equal(symbols, other_symbols):
                return f'step {step} residual symbols'
        keys = ('latents',)
    else:  # CompressAI
        keys = ('hyper', 'indexes', 'symbols', 'latents')
    return next((key for key in keys if not torch.equal(expected[key], actual[key])), None)


def _failed_step(candidate, blob, expected):
    """Diagnostic rerun of a decode that raised: first HPCM y step whose table indices differ."""
    if 'steps' not in expected:
        return None
    model, seen = candidate.session.model, []
    original = model.build_indexes_conditional
    model.build_indexes_conditional = lambda scales: seen.append(original(scales)) or seen[-1]
    try:
        candidate.decode(blob)
    except Exception:
        pass  # the failure itself is already recorded
    finally:
        model.__dict__.pop('build_indexes_conditional', None)
    return next((f'step {step} table indices' for step, (actual, (_, indices)) in enumerate(zip(seen, expected['steps'][1:]), 1)
                 if not torch.equal(actual.reshape(-1).int().cpu(), indices)), None)


def audit(candidate, blob, expected):
    """Real audited decode, then a plain decode that must reproduce its pixels; never raises for a candidate.

    `expected` is the exact decode's evidence. Returns (record, audited DecodedImage or None).
    Once dynamo has fallen back to eager for any frame of the candidate, that frame stays eager, so
    no later decode audits the candidate as converted: valid is then False even if entropy is exact.
    """
    try:
        audited = candidate.decode(blob, audit=True)
        difference = entropy_difference(expected, audited.evidence)
        if difference is None and not torch.equal(candidate.decode(blob).image, audited.image):
            difference = 'plain decode differs from audited decode'
    except Exception as error:  # a candidate that cannot decode a real file is invalid, not skipped
        fallbacks = len(candidate.eager_fallbacks)  # before the diagnostic rerun adds its own
        return {'valid': False, 'difference': _failed_step(candidate, blob, expected),
                'error': f'{type(error).__name__}: {error}', 'eager_fallbacks': fallbacks}, None
    fallbacks = len(candidate.eager_fallbacks)
    return {'valid': difference is None and not fallbacks, 'difference': difference, 'error': None,
            'eager_fallbacks': fallbacks}, audited
