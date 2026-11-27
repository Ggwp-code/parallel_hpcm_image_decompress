"""Second model family: released CompressAI scale-hyperprior (bmshj2018) checkpoints.

Needs the research environment (.runtime/research-venv); the baseline .venv has
no CompressAI. Entropy coding is CompressAI's own native rANS, unchanged. Files
use the separate LICR0001 container, never the HPCM format.
"""
import json
from pathlib import Path
import time

from compressai.models import ScaleHyperprior
from compressai.ops import compute_padding
from compressai.zoo.pretrained import load_pretrained
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from hpcm_bench.protocol import sha256_file
from hpcm_codec.session import DecodedImage, ROOT, _operation, _write_new
from hpcm_research.container import pack, unpack
from hpcm_research.synthesis import VARIANTS, Synthesis

REGISTRY = ROOT / 'docs/compressai-research-checkpoints.json'


class CompressaiSession:
    """One digest-verified scale-hyperprior model; one operation at a time."""

    def __init__(self, checkpoint_id, registry=REGISTRY):
        start = time.perf_counter_ns()
        entries = [e for e in json.loads(Path(registry).read_text())['checkpoints'] if e['id'] == checkpoint_id]
        if len(entries) != 1:
            raise ValueError(f'CompressAI checkpoint is not in the frozen registry: {checkpoint_id}')
        self.entry = entries[0]
        if self.entry.get('architecture') != 'bmshj2018-hyperprior' or self.entry.get('status') != 'ready':
            raise ValueError('Research checkpoint must be a ready bmshj2018-hyperprior registry entry')
        path = ROOT / self.entry['path']
        self.checkpoint_sha256 = sha256_file(path)
        if self.checkpoint_sha256 != self.entry.get('sha256'):
            raise ValueError('CompressAI checkpoint digest differs from frozen registry')
        if not torch.cuda.is_available():
            raise RuntimeError('CompressAI research session requires CUDA')
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        state = load_pretrained(torch.load(path, map_location='cpu', weights_only=True))
        # The released state carries its quantized CDF tables; they are not rebuilt here.
        self.model = ScaleHyperprior.from_state_dict(state).eval().cuda()
        self._synthesis = {}
        torch.cuda.synchronize()
        self.setup_ms = (time.perf_counter_ns() - start) / 1e6

    def encode(self, image):
        """Return (container bytes, encoder evidence) for a [1,3,H,W] image in [0,1]."""
        model = self.model
        pad, _ = compute_padding(*image.shape[-2:], min_div=64)
        with _operation(), torch.inference_mode():
            padded = F.pad(image, pad, mode='constant', value=0)
            y = model.g_a(padded)
            z = model.h_a(torch.abs(y))
            hyper = model.entropy_bottleneck.compress(z)
            z_hat = model.entropy_bottleneck.decompress(hyper, z.size()[-2:])
            indexes = model.gaussian_conditional.build_indexes(model.h_s(z_hat))
            main = model.gaussian_conditional.compress(y, indexes)
            evidence = {'indexes': indexes.int().cpu(), 'hyper': z_hat.cpu(),
                        'symbols': model.gaussian_conditional.quantize(y, 'symbols').int().cpu()}
        blob = pack([main[0], hyper[0]], tuple(image.shape[-2:]), tuple(padded.shape[-2:]),
                    tuple(z.shape[-2:]), self.checkpoint_sha256)
        return blob, evidence

    def encode_file(self, source, output):
        start = time.perf_counter_ns()
        if Path(output).exists():
            raise FileExistsError(f'Output already exists: {output}')
        with Image.open(source) as photograph:
            array = np.array(photograph.convert('RGB'), copy=True)
        image = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
        blob, evidence = self.encode(image)
        _write_new(output, lambda stream: stream.write(blob))
        return {'operation': 'encode', 'original_hw': list(image.shape[-2:]), 'container_bytes': len(blob),
                'payload_bytes': len(blob) - 112, 'checkpoint_sha256': self.checkpoint_sha256,
                'evidence': evidence, 'operation_ms': (time.perf_counter_ns() - start) / 1e6}

    def decode(self, blob, *, audit=False, synthesis='exact'):
        """Decode a container; `synthesis` may select a non-bit-exact g_s copy."""
        if synthesis != 'exact' and synthesis not in VARIANTS:
            raise ValueError(f'Unknown synthesis variant: {synthesis}')
        # shortcut: integrity relies on the container SHA-256; CompressAI's rANS reader is not
        # bounds-checked, upgrade before decoding files from an untrusted writer.
        encoded = unpack(bytes(blob), self.checkpoint_sha256)
        model = self.model
        if synthesis != 'exact' and synthesis not in self._synthesis:
            self._synthesis[synthesis] = Synthesis(model.g_s, synthesis).cuda()
        g_s = model.g_s if synthesis == 'exact' else self._synthesis[synthesis]
        main, hyper = encoded['strings']
        with _operation(), torch.inference_mode():
            # Same steps as ScaleHyperprior.decompress, with the entropy results kept for audit.
            z_hat = model.entropy_bottleneck.decompress([hyper], encoded['shape'])
            indexes = model.gaussian_conditional.build_indexes(model.h_s(z_hat))
            y_hat = model.gaussian_conditional.decompress([main], indexes, z_hat.dtype)
            x_hat = g_s(y_hat).clamp_(0, 1)
            _, unpad = compute_padding(*encoded['original_hw'], min_div=64)
            image = F.pad(x_hat, unpad)
        if tuple(image.shape[-2:]) != encoded['original_hw']:
            raise ValueError('Decoded geometry differs from the container')
        evidence = {'indexes': indexes.int().cpu(), 'hyper': z_hat.cpu(), 'symbols': y_hat.int().cpu(),
                    'latents': y_hat.clone(), 'reconstruction': x_hat} if audit else None
        return DecodedImage(image, encoded['original_hw'], encoded['padded_hw'], evidence)
