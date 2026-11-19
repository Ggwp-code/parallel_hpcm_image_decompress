"""Digest-verified research sessions for released HPCM Base/Large checkpoints."""

from dataclasses import replace
import importlib
import json
import math
from pathlib import Path
import time

import torch

from hpcm_bench.protocol import sha256_file
from hpcm_bench.validation import verify_checkpoint
from hpcm_codec.session import CHECKPOINT_SHA256, CodecPaths, CodecSession, ROOT
from hpcm_research.synthesis import VARIANTS, Synthesis

REGISTRY = ROOT / 'docs/research-assets.json'


class ResearchHpcmSession(CodecSession):
    """Reuse the public file/decoder path with an explicit research model identity.

    The checkpoint is looked up by id in the frozen registry and must match its
    digest; there is no arbitrary-checkpoint fallback.
    Parent initialization verifies the immutable baseline and loads the original
    native modules/configuration. Additional loading is setup, never timed decode.
    """

    def __init__(self, checkpoint_id, backend='native-overlap', registry=REGISTRY):
        start = time.perf_counter_ns()
        entries = [e for e in json.loads(Path(registry).read_text())['checkpoints'] if e['id'] == checkpoint_id]
        if len(entries) != 1:
            raise ValueError(f'Research checkpoint is not in the frozen registry: {checkpoint_id}')
        entry = entries[0]
        architecture = entry.get('architecture')
        if architecture not in ('HPCM_Base', 'HPCM_Large'):
            raise ValueError(f'Unsupported research architecture: {architecture}')
        if entry.get('family') != 'hpcm' or entry.get('status') != 'ready':
            raise ValueError('Research checkpoint must be a ready HPCM registry entry')
        path = Path(entry['path'])
        if not path.is_absolute():
            path = ROOT / path
        digest = sha256_file(path)
        if digest != entry.get('sha256'):
            raise ValueError('Research checkpoint digest differs from frozen registry')
        verify_checkpoint(ROOT, CodecPaths().checkpoint)
        super().__init__(backend=backend)
        self.entry = dict(entry)
        if digest != CHECKPOINT_SHA256 or architecture != 'HPCM_Base':
            model_class = importlib.import_module(f'src.models.{architecture}').HPCM
            model = model_class().eval()
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
            model.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
            self.model = model.cuda()
            self.runtime = None
            self._prepare_native()
            self._verified_upstream_blob = None
        self._synthesis = {}
        self.paths = replace(self.paths, checkpoint=path)
        self.checkpoint_sha256 = digest
        torch.cuda.synchronize()
        self.setup_ms = (time.perf_counter_ns() - start) / 1e6

    def decode(self, blob, *, backend=None, audit=False, synthesis='exact'):
        """Decode with exact entropy; `synthesis` may select a non-bit-exact g_s copy."""
        if synthesis == 'exact':
            return super().decode(blob, backend=backend, audit=audit)
        if synthesis not in VARIANTS:
            raise ValueError(f'Unknown synthesis variant: {synthesis}')
        if (self.backend if backend is None else backend) == 'upstream':
            raise ValueError('Synthesis variants apply to native backends; upstream stays the exact reference')
        if synthesis not in self._synthesis:
            self._synthesis[synthesis] = Synthesis(self.model.g_s, synthesis).cuda()
        exact = self.model.g_s
        self.model.g_s = self._synthesis[synthesis]
        try:
            return super().decode(blob, backend=backend, audit=audit)
        finally:
            self.model.g_s = exact
